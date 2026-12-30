/* bir_licm.c -- loop-invariant code motion.
 *
 * An instruction inside a loop whose operands do not change from one
 * trip to the next is doing the same work every time. Lift it into the
 * block just outside the loop (the header's immediate dominator) and
 * point the loop's uses at the lifted copy; DCE then drops the original
 * once nothing outside the loop still reads it.
 *
 * The analysis is the ordinary natural-loop one. A back edge is an edge
 * whose target dominates its source, the loop body is the header plus
 * everything that reaches a back edge without passing the header again,
 * and dominance is the CSE pass's iterative computation. Nothing here
 * is clever enough to need more than that.
 *
 * Hoisting is only sound when the new site runs whenever the old one
 * did, or when the instruction is safe to run speculatively. Pure
 * arithmetic is; a divide, a load or anything that can fault is not, so
 * those only move when the instruction dominates every exit of the loop
 * and the insertion block is a preheader (its only successor is the
 * header). A load additionally needs the loop to write no memory at
 * all. */

#include "bir_licm.h"
#include "bir_prim.h"
#include "bir_insert.h"
#include "kauri.h"
#include <string.h>

#define LC_NONE 0xFFFFFFFFu
#define LC_EMAX (2u * (BIR_FUNC_MAX_BLOCKS + 1) + BIR_MAX_EXTRA_OPS)
#define LC_CMAX (1u << 16)

/* ---- Instruction helpers ---- */

static uint32_t nops(const bir_inst_t *I)
{
    return I->num_operands == BIR_OPERANDS_OVERFLOW ? I->operands[1]
                                                   : I->num_operands;
}

/* Is operand j of this instruction something other than a value?
 * Same classification as the printer, CSE and DCE use. */
static int notval(uint16_t op, uint32_t j)
{
    switch (op) {
    case BIR_BR:         return 1;
    case BIR_BR_COND:    return j >= 1;
    case BIR_SWITCH:     return j == 1 || (j >= 3 && j % 2 == 1);
    case BIR_CALL:       return j == 0;
    case BIR_FNREF:      return j == 0;
    case BIR_GLOBAL_REF: return j == 0;
    case BIR_PHI:        return j % 2 == 0;
    default:             return 0;
    }
}

static int isterm(const bir_inst_t *I)
{
    return I->op == BIR_BR || I->op == BIR_BR_COND || I->op == BIR_SWITCH
        || I->op == BIR_RET || I->op == BIR_UNREACHABLE;
}

/* Writable view of operand j, for the passes that rewrite in place. */
static uint32_t *oslot(bir_module_t *M, bir_inst_t *I, uint32_t j)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW) {
        uint32_t s = I->operands[0];
        if (j >= I->operands[1] || s + j >= M->num_extra_ops) return NULL;
        return &M->extra_operands[s + j];
    }
    return j < I->num_operands && j < BIR_OPERANDS_INLINE ? &I->operands[j]
                                                         : NULL;
}

typedef struct {
    bir_module_t *M;
    uint32_t bb, nb, base, n;

    /* CFG: predecessor lists, then the dominator tree over RPO. */
    uint32_t npred[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t pst[BIR_FUNC_MAX_BLOCKS + 2];
    uint32_t pl[LC_EMAX];
    uint32_t nes;

    uint32_t rpo[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t rnum[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t nrpo;
    uint32_t idom[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t pre[BIR_FUNC_MAX_BLOCKS + 1], post[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t kst[BIR_FUNC_MAX_BLOCKS + 2], kid[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t stk[BIR_FUNC_MAX_BLOCKS + 1], sit[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t walk[BIR_FUNC_MAX_BLOCKS + 1], nwalk;
    uint32_t pord[BIR_FUNC_MAX_BLOCKS + 1], npord;

    /* One natural loop at a time: member list, membership marks. */
    uint32_t lm[BIR_FUNC_MAX_BLOCKS + 1], nl;
    uint8_t  inl[BIR_FUNC_MAX_BLOCKS + 1];
    uint8_t  seen[BIR_FUNC_MAX_BLOCKS + 1];
    uint8_t  ish[BIR_FUNC_MAX_BLOCKS + 1];

    /* Candidates for the loop being hoisted, and their copies. */
    uint32_t cl[LC_CMAX];
    bir_inst_t ins[LC_CMAX];
} lc_t;

static lc_t G;

/* ---- CFG ---- */

static uint32_t nsuc(const lc_t *S, uint32_t b)
{
    const bir_block_t *B = &S->M->blocks[S->bb + b];
    const bir_inst_t *I;
    if (B->num_insts == 0) return 0;
    I = &S->M->insts[B->first_inst + B->num_insts - 1];
    if (I->op == BIR_BR) return 1;
    if (I->op == BIR_BR_COND) return 2;
    if (I->op == BIR_SWITCH) {
        uint32_t c = nops(I);
        return c >= 2 ? 1 + (c - 1) / 2 : 0;
    }
    return 0;
}

/* Successor k of block b, as a local block number, or LC_NONE when the
 * target is not in this function. */
static uint32_t scat(const lc_t *S, uint32_t b, uint32_t k)
{
    const bir_block_t *B = &S->M->blocks[S->bb + b];
    const bir_inst_t *I = &S->M->insts[B->first_inst + B->num_insts - 1];
    uint32_t t;
    if (I->op == BIR_BR) t = bir_oper(S->M, I, 0);
    else if (I->op == BIR_BR_COND) t = bir_oper(S->M, I, 1 + k);
    else t = bir_oper(S->M, I, k == 0 ? 1 : 2 * k + 1);
    return (t >= S->bb && t < S->bb + S->nb) ? t - S->bb : LC_NONE;
}

static int preds(lc_t *S)
{
    uint32_t nb = S->nb;
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    S->nes = 0;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t c = nsuc(S, b);
        S->nes += c;
        for (uint32_t k = 0; k < c; k++) {
            uint32_t t = scat(S, b, k);
            if (t != LC_NONE) S->npred[t]++;
        }
    }
    S->pst[0] = 0;
    for (uint32_t b = 0; b < nb; b++) S->pst[b + 1] = S->pst[b] + S->npred[b];
    if (S->pst[nb] > LC_EMAX) return 0;
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t k = 0, c = nsuc(S, b); k < c; k++) {
            uint32_t t = scat(S, b, k);
            if (t != LC_NONE) S->pl[S->pst[t] + S->npred[t]++] = b;
        }
    return 1;
}

/* Reverse postorder from the entry block, iteratively: the project
 * holds itself to no recursion. */
static int rpo(lc_t *S)
{
    uint32_t nb = S->nb, sp = 0, np = 0;
    memset(S->seen, 0, nb);
    S->stk[sp] = 0; S->sit[sp] = 0; sp++; S->seen[0] = 1;
    KA_GUARD(g, nb + S->nes);
    while (sp > 0 && g--) {
        uint32_t b = S->stk[sp - 1];
        if (S->sit[sp - 1] < nsuc(S, b)) {
            uint32_t c = scat(S, b, S->sit[sp - 1]++);
            if (c != LC_NONE && !S->seen[c]) {
                S->seen[c] = 1; S->stk[sp] = c; S->sit[sp] = 0; sp++;
            }
        } else {
            S->rpo[np++] = b; sp--;
        }
    }
    if (sp > 0) return 0;
    S->nrpo = np;
    for (uint32_t i = 0; i < np / 2; i++) {
        uint32_t t = S->rpo[i];
        S->rpo[i] = S->rpo[np - 1 - i];
        S->rpo[np - 1 - i] = t;
    }
    for (uint32_t b = 0; b < nb; b++) S->rnum[b] = LC_NONE;
    for (uint32_t i = 0; i < np; i++) S->rnum[S->rpo[i]] = i;
    return 1;
}

/* Cooper/Harvey/Kennedy: iterate to a fixpoint, intersect by walking
 * both nodes up the tree by RPO number. Bounded, no recursion. */
static int idoms(lc_t *S)
{
    uint32_t np = S->nrpo;
    int chg = 1;
    for (uint32_t b = 0; b < S->nb; b++) S->idom[b] = LC_NONE;
    S->idom[0] = 0;
    KA_GUARD(g, np + 4);
    while (chg && g--) {
        chg = 0;
        for (uint32_t i = 1; i < np; i++) {
            uint32_t b = S->rpo[i], nd = LC_NONE;
            for (uint32_t q = S->pst[b]; q < S->pst[b + 1]; q++) {
                uint32_t p = S->pl[q];
                if (S->idom[p] == LC_NONE) continue;
                if (nd == LC_NONE) { nd = p; continue; }
                uint32_t a = p, c = nd;
                KA_GUARD(h, 2 * np);
                while (a != c && h--) {
                    if (S->rnum[a] > S->rnum[c]) a = S->idom[a];
                    else c = S->idom[c];
                }
                if (a != c) return 0;
                nd = a;
            }
            if (nd != LC_NONE && S->idom[b] != nd) { S->idom[b] = nd; chg = 1; }
        }
    }
    return !chg;
}

/* Children of each dominator, then a preorder walk (for instruction
 * order) and a postorder one (for inner loops before outer). */
static int dtree(lc_t *S)
{
    uint32_t nb = S->nb, t = 0, sp = 0;
    memset(S->kst, 0, (nb + 2) * sizeof S->kst[0]);
    for (uint32_t b = 1; b < nb; b++)
        if (S->idom[b] != LC_NONE) S->kst[S->idom[b] + 1]++;
    for (uint32_t b = 0; b < nb; b++) S->kst[b + 1] += S->kst[b];
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    for (uint32_t i = 0; i < S->nrpo; i++) {
        uint32_t b = S->rpo[i];
        if (b == 0 || S->idom[b] == LC_NONE) continue;
        uint32_t d = S->idom[b];
        S->kid[S->kst[d] + S->npred[d]++] = b;
    }
    S->nwalk = 0; S->npord = 0;
    S->stk[sp] = 0; S->sit[sp] = 0; sp++;
    S->pre[0] = t++; S->walk[S->nwalk++] = 0;
    KA_GUARD(g, 2 * S->nrpo);
    while (sp > 0 && g--) {
        uint32_t b = S->stk[sp - 1], nk = S->kst[b + 1] - S->kst[b];
        if (S->sit[sp - 1] < nk) {
            uint32_t c = S->kid[S->kst[b] + S->sit[sp - 1]++];
            S->pre[c] = t++; S->walk[S->nwalk++] = c;
            S->stk[sp] = c; S->sit[sp] = 0; sp++;
        } else {
            S->post[b] = t++; S->pord[S->npord++] = b; sp--;
        }
    }
    return sp == 0;
}

/* a dominates b, from the pre/post intervals. */
static int bdom(const lc_t *S, uint32_t a, uint32_t b)
{
    if (S->idom[a] == LC_NONE || S->idom[b] == LC_NONE) return 0;
    return S->pre[a] <= S->pre[b] && S->post[b] <= S->post[a];
}

/* Local block holding absolute instruction ix. Blocks own increasing,
 * disjoint ranges, so this is a binary search. */
static int blkix(const lc_t *S, uint32_t ix, uint32_t *out)
{
    uint32_t lo = 0, hi = S->nb;
    KA_GUARD(g, 32);
    while (lo < hi && g--) {
        uint32_t mid = lo + (hi - lo) / 2;
        const bir_block_t *B = &S->M->blocks[S->bb + mid];
        if (ix < B->first_inst) hi = mid;
        else if (ix >= B->first_inst + B->num_insts) lo = mid + 1;
        else { *out = mid; return 1; }
    }
    return 0;
}

/* ---- Natural loops ---- */

/* A block is a loop header when some edge into it comes from a block
 * it dominates: that edge is a back edge. */
static void hdrs(lc_t *S)
{
    memset(S->ish, 0, S->nb);
    for (uint32_t b = 0; b < S->nb; b++)
        for (uint32_t k = 0, c = nsuc(S, b); k < c; k++) {
            uint32_t t = scat(S, b, k);
            if (t != LC_NONE && bdom(S, t, b)) S->ish[t] = 1;
        }
}

/* Header plus every block that reaches a back edge without passing the
 * header again. The header is marked first, so the walk stops there. */
static void lbody(lc_t *S, uint32_t h)
{
    uint32_t sp = 0;
    memset(S->inl, 0, S->nb);
    S->inl[h] = 1;
    S->lm[0] = h;
    S->nl = 1;
    for (uint32_t p = 0; p < S->nb; p++) {
        int back = 0;
        for (uint32_t k = 0, c = nsuc(S, p); k < c; k++)
            if (scat(S, p, k) == h) back = 1;
        if (!back || S->inl[p] || !bdom(S, h, p)) continue;
        S->inl[p] = 1;
        S->lm[S->nl++] = p;
        S->stk[sp++] = p;
    }
    KA_GUARD(g, S->nb);
    while (sp > 0 && g--) {
        uint32_t x = S->stk[--sp];
        for (uint32_t q = S->pst[x]; q < S->pst[x + 1]; q++) {
            uint32_t p = S->pl[q];
            if (S->inl[p]) continue;
            S->inl[p] = 1;
            S->lm[S->nl++] = p;
            S->stk[sp++] = p;
        }
    }
}

/* ---- What may move ---- */

/* 0: never, 1: safe to speculate, 2: must dominate every exit,
 * 3: a load, which needs 2 and no writes in the loop. */
static int hkind(const bir_inst_t *I)
{
    if (I->op == BIR_PRIM) return bir_ppur(I);
    switch (I->op) {
    case BIR_ADD: case BIR_SUB: case BIR_MUL:
    case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FDIV: case BIR_FREM:
    case BIR_AND: case BIR_OR: case BIR_XOR:
    case BIR_SHL: case BIR_LSHR: case BIR_ASHR:
    case BIR_ICMP: case BIR_FCMP:
    case BIR_TRUNC: case BIR_ZEXT: case BIR_SEXT:
    case BIR_FPTRUNC: case BIR_FPEXT:
    case BIR_FPTOSI: case BIR_FPTOUI: case BIR_SITOFP: case BIR_UITOFP:
    case BIR_PTRTOINT: case BIR_INTTOPTR: case BIR_BITCAST:
    case BIR_SQRT: case BIR_RSQ: case BIR_RCP:
    case BIR_EXP2: case BIR_LOG2:
    case BIR_SIN: case BIR_COS:
    case BIR_FABS: case BIR_FLOOR: case BIR_CEIL:
    case BIR_FTRUNC: case BIR_RNDNE:
    case BIR_FMAX: case BIR_FMIN:
    case BIR_GEP: case BIR_SELECT:
    case BIR_UMULHI: case BIR_POPCOUNT: case BIR_CTZ: case BIR_CLZ: case BIR_BREV:
    case BIR_THREAD_ID: case BIR_BLOCK_ID:
    case BIR_BLOCK_DIM: case BIR_GRID_DIM:
        return 1;
    /* A divide can fault, so it only moves somewhere it is certain
     * to run: the loop must be entered and the instruction must run
     * on the way out. */
    case BIR_SDIV: case BIR_UDIV: case BIR_SREM: case BIR_UREM:
        return 2;
    case BIR_LOAD:
        return I->subop == 0 ? 3 : 0;
    default:
        return 0;
    }
}

/* Does this instruction leave memory alone? Used to decide whether a
 * load may move at all: anything not on this list is treated as a
 * write, including opcodes this pass has never heard of. */
static int calm(const bir_inst_t *I)
{
    if (I->op == BIR_LOAD) return I->subop == 0;
    if (I->op == BIR_PHI || I->op == BIR_BR || I->op == BIR_BR_COND
        || I->op == BIR_SWITCH || I->op == BIR_RET
        || I->op == BIR_UNREACHABLE) return 1;
    if (I->op == BIR_ALLOCA || I->op == BIR_SHARED_ALLOC
        || I->op == BIR_GLOBAL_REF || I->op == BIR_FNREF
        || I->op == BIR_PARAM) return 1;
    return hkind(I) == 1 || hkind(I) == 2;
}

/* Every exit of the loop leaves from a block the candidate's block
 * dominates, so the candidate has run by then. A loop with no exit is
 * refused rather than treated as vacuously fine: a divide that would
 * never have run inside an endless loop must not run early and trap. */
static int dexit(const lc_t *S, uint32_t ib)
{
    uint32_t nex = 0;
    for (uint32_t x = 0; x < S->nl; x++) {
        uint32_t b = S->lm[x];
        for (uint32_t k = 0, c = nsuc(S, b); k < c; k++) {
            uint32_t t = scat(S, b, k);
            if (t != LC_NONE && S->inl[t]) continue;
            nex++;
            if (!bdom(S, ib, b)) return 0;
        }
    }
    return nex > 0;
}

static int nomem(const lc_t *S)
{
    for (uint32_t x = 0; x < S->nl; x++) {
        const bir_block_t *B = &S->M->blocks[S->bb + S->lm[x]];
        for (uint32_t i = 0; i < B->num_insts; i++)
            if (!calm(&S->M->insts[B->first_inst + i])) return 0;
    }
    return 1;
}

/* ---- Invariance ---- */

static int incand(const lc_t *S, uint32_t x, uint32_t k)
{
    for (uint32_t i = 0; i < k; i++)
        if (S->cl[i] == x) return 1;
    return 0;
}

/* Every value operand is a constant, an already-chosen candidate, or
 * something defined outside the loop that dominates the insertion
 * point. A def in the insertion block itself must sit before it. */
static int invar(lc_t *S, const bir_inst_t *I, uint32_t D, uint32_t pos,
                 uint32_t k)
{
    uint32_t at = S->M->blocks[S->bb + D].first_inst + pos;

    for (uint32_t j = 0, c = nops(I); j < c; j++) {
        uint32_t r, x, xb;
        if (notval(I->op, j)) continue;
        r = bir_oper(S->M, I, j);
        if (r == BIR_VAL_NONE || BIR_VAL_IS_CONST(r)) continue;
        x = BIR_VAL_INDEX(r);
        if (incand(S, x, k)) continue;
        if (!blkix(S, x, &xb)) return 0;
        if (S->inl[xb]) return 0;
        if (xb == D) {
            if (x >= at) return 0;
        } else if (!bdom(S, xb, D)) return 0;
    }
    return 1;
}

/* ---- Hoisting ---- */

/* Fill S->cl with the instructions of this loop that may move to D.
 * Instruction order along the dominator tree is a def-before-use order,
 * so an earlier candidate can be an operand of a later one. */
static uint32_t pick(lc_t *S, uint32_t D, uint32_t pos, int pre)
{
    bir_module_t *M = S->M;
    uint32_t k = 0, dcb = LC_NONE;
    int full = 0, dcr = 0, nm = -1;

    for (uint32_t w = 0; w < S->nwalk && !full; w++) {
        uint32_t b = S->walk[w];
        const bir_block_t *B;
        if (!S->inl[b]) continue;
        B = &M->blocks[S->bb + b];
        for (uint32_t i = 0; i < B->num_insts; i++) {
            uint32_t ix = B->first_inst + i;
            const bir_inst_t *I = &M->insts[ix];
            int hk;
            if (I->op == BIR_PHI || isterm(I)) continue;
            /* Overflow-form operands live in a shared slab; a verbatim
             * copy would alias the original's. Nothing this pass moves
             * needs more than six operands, so leave those be. */
            if (I->num_operands == BIR_OPERANDS_OVERFLOW) continue;
            hk = hkind(I);
            if (hk == 0) continue;
            if (k >= LC_CMAX) { full = 1; break; }
            if (!invar(S, I, D, pos, k)) continue;
            if (hk >= 2) {
                if (dcb != b) { dcb = b; dcr = dexit(S, b); }
                if (!pre || !dcr) continue;
                if (hk == 3) {
                    if (nm < 0) nm = nomem(S);
                    if (!nm) continue;
                }
            }
            S->cl[k++] = ix;
        }
    }
    return k;
}

/* Rewrite the value operand at o, if it names candidate i's original,
 * as the copy at at + i. */
static void retarget(lc_t *S, uint32_t *o, uint32_t at, uint32_t lim)
{
    uint32_t x;
    if (*o == BIR_VAL_NONE || BIR_VAL_IS_CONST(*o)) return;
    x = BIR_VAL_INDEX(*o);
    for (uint32_t i = 0; i < lim; i++)
        if (S->cl[i] == x) { *o = BIR_MAKE_VAL(at + i); return; }
}

/* Insert the k candidates into D and point the loop at the copies. */
static uint32_t move(lc_t *S, uint32_t D, uint32_t pos, uint32_t k)
{
    bir_module_t *M = S->M;
    uint32_t at;

    for (uint32_t j = 0; j < k; j++) S->ins[j] = M->insts[S->cl[j]];
    at = bir_insert(M, S->bb + D, pos, S->ins, k);
    if (at == BIR_VAL_NONE) return 0;

    /* bir_insert slid everything at or past `at`, our originals included. */
    for (uint32_t j = 0; j < k; j++)
        if (S->cl[j] >= at) S->cl[j] += k;

    /* bir_insert blanks the line of what it writes; keep the source
     * location with the code that moved. */
    for (uint32_t j = 0; j < k; j++)
        M->inst_lines[at + j] = M->inst_lines[S->cl[j]];

    /* The copies still name the originals. Chain them to each other so
     * the originals fall dead instead of keeping each other alive. */
    for (uint32_t j = 0; j < k; j++) {
        bir_inst_t *C = &M->insts[at + j];
        for (uint32_t q = 0, c = nops(C); q < c; q++) {
            uint32_t *o = oslot(M, C, q);
            if (o != NULL && !notval(C->op, q)) retarget(S, o, at, j);
        }
    }

    /* Point the loop's readers at the copies. Uses outside the loop keep
     * the original, which still dominates them. */
    for (uint32_t x = 0; x < S->nl; x++) {
        const bir_block_t *B = &M->blocks[S->bb + S->lm[x]];
        for (uint32_t i = 0; i < B->num_insts; i++) {
            bir_inst_t *I = &M->insts[B->first_inst + i];
            for (uint32_t q = 0, c = nops(I); q < c; q++) {
                uint32_t *o = oslot(M, I, q);
                if (o != NULL && !notval(I->op, q)) retarget(S, o, at, k);
            }
        }
    }
    return k;
}

static uint32_t hoist(lc_t *S, uint32_t h)
{
    uint32_t D = S->idom[h];
    const bir_block_t *BD;
    uint32_t pos, k;
    int pre;

    if (D == LC_NONE || D == h) return 0;
    BD = &S->M->blocks[S->bb + D];
    if (BD->num_insts == 0) return 0;
    pos = BD->num_insts;
    if (isterm(&S->M->insts[BD->first_inst + BD->num_insts - 1])) pos--;
    pre = (nsuc(S, D) == 1 && scat(S, D, 0) == h);

    k = pick(S, D, pos, pre);
    return k == 0 ? 0 : move(S, D, pos, k);
}

/* ---- Per-function driver ---- */

static int load(lc_t *S, bir_module_t *M, uint32_t fi)
{
    const bir_func_t *F = &M->funcs[fi];
    if (F->num_blocks == 0 || F->total_insts == 0) return 0;
    S->M = M;
    S->bb = F->first_block;
    S->nb = F->num_blocks;
    S->base = M->blocks[F->first_block].first_inst;
    S->n = F->total_insts;
    if (S->nb > BIR_FUNC_MAX_BLOCKS) return 0;
    if (S->base + S->n > M->num_insts) return 0;
    for (uint32_t b = 0; b < S->nb; b++) {
        const bir_block_t *B = &M->blocks[S->bb + b];
        if (B->first_inst < S->base
            || B->first_inst + B->num_insts > S->base + S->n) return 0;
    }
    return 1;
}

int bir_licm(bir_module_t *M)
{
    lc_t *S = &G;
    int total = 0;

    for (uint32_t fi = 0; fi < M->num_funcs; fi++) {
        if (!load(S, M, fi)) continue;
        if (!preds(S) || !rpo(S) || !idoms(S) || !dtree(S)) continue;
        hdrs(S);
        /* Postorder puts an inner loop's header before its parent's,
         * so what the inner loop lifts is visible to the outer one. */
        for (uint32_t pi = 0; pi < S->npord; pi++) {
            uint32_t h = S->pord[pi];
            if (!S->ish[h]) continue;
            lbody(S, h);
            total += (int)hoist(S, h);
        }
    }
    return total;
}
