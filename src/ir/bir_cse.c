#include "bir_cse.h"
#include "bir_prim.h"
#include "kauri.h"
#include <string.h>

#define CS_NONE   0xFFFFFFFFu
#define CS_WIN    8u
#define CS_HMAX   (2u * BIR_MAX_INSTS)
#define CS_EMAX   (2u * (BIR_FUNC_MAX_BLOCKS + 1) + BIR_MAX_EXTRA_OPS)

typedef struct {
    bir_module_t *M;
    uint32_t base, n, bb, nb;

    uint32_t repl[BIR_MAX_INSTS];
    uint32_t iblk[BIR_MAX_INSTS];
    uint32_t seq[BIR_MAX_INSTS];
    uint32_t lh[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t lsz[BIR_FUNC_MAX_BLOCKS + 1], lm[BIR_FUNC_MAX_BLOCKS + 1];

    uint32_t npred[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t pst[BIR_FUNC_MAX_BLOCKS + 2];
    uint32_t pl[CS_EMAX];
    uint32_t nslot;
    uint32_t rpo[BIR_FUNC_MAX_BLOCKS + 1], rnum[BIR_FUNC_MAX_BLOCKS + 1], nrpo;
    uint32_t idom[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t pre[BIR_FUNC_MAX_BLOCKS + 1], post[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t kst[BIR_FUNC_MAX_BLOCKS + 2], kid[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t stk[BIR_FUNC_MAX_BLOCKS + 1], sit[BIR_FUNC_MAX_BLOCKS + 1];
    uint32_t walk[BIR_FUNC_MAX_BLOCKS + 1], nwalk;
    uint8_t  seen[BIR_FUNC_MAX_BLOCKS + 1];

    uint32_t ht[CS_HMAX], hmask;
    uint8_t  uc[BIR_MAX_INSTS];
} cs_t;

static cs_t G;

static uint32_t nops(const bir_inst_t *I)
{
    return I->num_operands == BIR_OPERANDS_OVERFLOW ? I->operands[1] : I->num_operands;
}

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

static uint32_t *oslot(bir_module_t *M, bir_inst_t *I, uint32_t j)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW) {
        uint32_t s = I->operands[0];
        if (j >= I->operands[1] || s + j >= M->num_extra_ops) return NULL;
        return &M->extra_operands[s + j];
    }
    return j < I->num_operands && j < BIR_OPERANDS_INLINE ? &I->operands[j] : NULL;
}

static int pure(uint16_t op)
{
    switch (op) {
    case BIR_ADD: case BIR_SUB: case BIR_MUL:
    case BIR_SDIV: case BIR_UDIV: case BIR_SREM: case BIR_UREM:
    case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FDIV: case BIR_FREM:
    case BIR_AND: case BIR_OR: case BIR_XOR: case BIR_SHL: case BIR_LSHR: case BIR_ASHR:
    case BIR_ICMP: case BIR_FCMP:
    case BIR_TRUNC: case BIR_ZEXT: case BIR_SEXT: case BIR_FPTRUNC: case BIR_FPEXT:
    case BIR_FPTOSI: case BIR_FPTOUI: case BIR_SITOFP: case BIR_UITOFP:
    case BIR_PTRTOINT: case BIR_INTTOPTR: case BIR_BITCAST:
    case BIR_SQRT: case BIR_RSQ: case BIR_RCP: case BIR_EXP2: case BIR_LOG2:
    case BIR_SIN: case BIR_COS: case BIR_FABS: case BIR_FLOOR: case BIR_CEIL:
    case BIR_FTRUNC: case BIR_RNDNE: case BIR_FMAX: case BIR_FMIN:
    case BIR_GEP: case BIR_SELECT:
    case BIR_UMULHI: case BIR_POPCOUNT: case BIR_CTZ: case BIR_CLZ: case BIR_BREV:
    case BIR_PRIM:
        return 1;
    default:
        return 0;
    }
}

static int cgep(const bir_inst_t *I)
{
    if (I->op != BIR_GEP) return 0;
    for (uint32_t j = 1; j < I->num_operands && j < BIR_OPERANDS_INLINE; j++)
        if (!BIR_VAL_IS_CONST(I->operands[j])) return 0;
    return 1;
}

static int comm(uint16_t op)
{
    return op == BIR_ADD || op == BIR_MUL || op == BIR_AND || op == BIR_OR || op == BIR_XOR;
}

static const bir_inst_t *term(const cs_t *S, uint32_t b)
{
    const bir_block_t *B = &S->M->blocks[S->bb + b];
    return B->num_insts ? &S->M->insts[B->first_inst + B->num_insts - 1] : NULL;
}

static uint32_t nsc(const cs_t *S, uint32_t b)
{
    const bir_inst_t *I = term(S, b);
    if (I == NULL) return 0;
    if (I->op == BIR_BR) return 1;
    if (I->op == BIR_BR_COND) return 2;
    if (I->op == BIR_SWITCH) { uint32_t c = nops(I); return c >= 2 ? 1 + (c - 1) / 2 : 0; }
    return 0;
}

static uint32_t scat(const cs_t *S, uint32_t b, uint32_t k)
{
    const bir_inst_t *I = term(S, b);
    if (I == NULL) return CS_NONE;
    uint32_t t = I->op == BIR_BR ? I->operands[0]
               : I->op == BIR_BR_COND ? I->operands[1 + k]
               : bir_oper(S->M, I, k == 0 ? 1 : 2 * k + 1);
    return (t >= S->bb && t < S->bb + S->nb) ? t - S->bb : CS_NONE;
}

static int load(cs_t *S, bir_module_t *M, uint32_t fi)
{
    const bir_func_t *F = &M->funcs[fi];
    if (F->num_blocks == 0 || F->total_insts == 0) return 0;
    S->M = M;
    S->bb = F->first_block; S->nb = F->num_blocks;
    S->base = M->blocks[F->first_block].first_inst; S->n = F->total_insts;
    if (S->base + S->n > M->num_insts || S->nb > BIR_FUNC_MAX_BLOCKS) return 0;
    for (uint32_t b = 0; b < S->nb; b++) {
        const bir_block_t *B = &M->blocks[S->bb + b];
        if (B->first_inst < S->base || B->first_inst + B->num_insts > S->base + S->n) return 0;
    }
    return 1;
}

static int preds(cs_t *S)
{
    uint32_t nb = S->nb;
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    S->nslot = 0;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t n = nsc(S, b);
        S->nslot += n;
        for (uint32_t k = 0; k < n; k++) {
            uint32_t t = scat(S, b, k);
            if (t != CS_NONE) S->npred[t]++;
        }
    }
    S->pst[0] = 0;
    for (uint32_t b = 0; b < nb; b++) S->pst[b + 1] = S->pst[b] + S->npred[b];
    if (S->pst[nb] > CS_EMAX) return 0;
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t k = 0, n = nsc(S, b); k < n; k++) {
            uint32_t t = scat(S, b, k);
            if (t != CS_NONE) S->pl[S->pst[t] + S->npred[t]++] = b;
        }
    return 1;
}

static int rpo(cs_t *S)
{
    uint32_t nb = S->nb, sp = 0, np = 0;
    memset(S->seen, 0, nb);
    S->stk[sp] = 0; S->sit[sp] = 0; sp++; S->seen[0] = 1;
    KA_GUARD(g, nb + S->nslot);
    while (sp > 0 && g--) {
        uint32_t b = S->stk[sp - 1];
        if (S->sit[sp - 1] < nsc(S, b)) {
            uint32_t c = scat(S, b, S->sit[sp - 1]++);
            if (c != CS_NONE && !S->seen[c]) { S->seen[c] = 1; S->stk[sp] = c; S->sit[sp] = 0; sp++; }
        } else {
            S->rpo[np++] = b; sp--;
        }
    }
    if (sp > 0) return 0;
    S->nrpo = np;
    for (uint32_t i = 0; i < np / 2; i++) { uint32_t t = S->rpo[i]; S->rpo[i] = S->rpo[np - 1 - i]; S->rpo[np - 1 - i] = t; }
    for (uint32_t b = 0; b < nb; b++) S->rnum[b] = CS_NONE;
    for (uint32_t i = 0; i < np; i++) S->rnum[S->rpo[i]] = i;
    return 1;
}

static int idoms(cs_t *S)
{
    uint32_t np = S->nrpo;
    int chg = 1;
    for (uint32_t b = 0; b < S->nb; b++) S->idom[b] = CS_NONE;
    S->idom[0] = 0;
    KA_GUARD(g, np + 4);
    while (chg && g--) {
        chg = 0;
        for (uint32_t i = 1; i < np; i++) {
            uint32_t b = S->rpo[i], nd = CS_NONE;
            for (uint32_t q = S->pst[b]; q < S->pst[b + 1]; q++) {
                uint32_t p = S->pl[q];
                if (S->idom[p] == CS_NONE) continue;
                if (nd == CS_NONE) { nd = p; continue; }
                uint32_t a = p, c = nd;
                KA_GUARD(h, 2 * np);
                while (a != c && h--) {
                    if (S->rnum[a] > S->rnum[c]) a = S->idom[a];
                    else c = S->idom[c];
                }
                if (a != c) return 0;
                nd = a;
            }
            if (nd != CS_NONE && S->idom[b] != nd) { S->idom[b] = nd; chg = 1; }
        }
    }
    return !chg;
}

static int dtree(cs_t *S)
{
    uint32_t nb = S->nb, t = 0, sp = 0;
    memset(S->kst, 0, (nb + 2) * sizeof S->kst[0]);
    for (uint32_t b = 1; b < nb; b++) if (S->idom[b] != CS_NONE) S->kst[S->idom[b] + 1]++;
    for (uint32_t b = 0; b < nb; b++) S->kst[b + 1] += S->kst[b];
    memset(S->npred, 0, nb * sizeof S->npred[0]);
    for (uint32_t i = 0; i < S->nrpo; i++) {
        uint32_t b = S->rpo[i];
        if (b == 0 || S->idom[b] == CS_NONE) continue;
        uint32_t d = S->idom[b];
        S->kid[S->kst[d] + S->npred[d]++] = b;
    }
    S->nwalk = 0;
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
            S->post[b] = t++; sp--;
        }
    }
    return sp == 0;
}

static int doms(cs_t *S)
{
    return preds(S) && rpo(S) && idoms(S) && dtree(S);
}

static int bdom(const cs_t *S, uint32_t a, uint32_t b)
{
    return S->pre[a] <= S->pre[b] && S->post[b] <= S->post[a];
}

static uint32_t res(const cs_t *S, uint32_t ref)
{
    if (ref == BIR_VAL_NONE || BIR_VAL_IS_CONST(ref)) return ref;
    uint32_t i = BIR_VAL_INDEX(ref);
    if (i < S->base || i >= S->base + S->n || S->repl[i - S->base] == CS_NONE) return ref;
    return BIR_MAKE_VAL(S->repl[i - S->base]);
}

static void kops(const bir_inst_t *I, uint32_t *a, uint32_t *b)
{
    *a = I->num_operands > 0 ? I->operands[0] : CS_NONE;
    *b = I->num_operands > 1 ? I->operands[1] : CS_NONE;
    if (comm(I->op) && I->num_operands == 2 && *a > *b) { uint32_t t = *a; *a = *b; *b = t; }
}

static uint32_t khash(const bir_inst_t *I)
{
    uint32_t a, b, h = 2166136261u;
    kops(I, &a, &b);
    uint32_t w[10] = { I->op, I->subop, I->type, I->num_operands, a, b, 0, 0, 0, 0 };
    for (uint32_t j = 2; j < I->num_operands && j < BIR_OPERANDS_INLINE; j++) w[4 + j] = I->operands[j];
    for (int j = 0; j < 10; j++) { h ^= w[j]; h *= 16777619u; }
    return h;
}

static int ksame(const bir_inst_t *A, const bir_inst_t *B)
{
    uint32_t a0, a1, b0, b1;
    if (A->op != B->op || A->subop != B->subop || A->type != B->type
        || A->num_operands != B->num_operands) return 0;
    kops(A, &a0, &a1); kops(B, &b0, &b1);
    if (a0 != b0 || a1 != b1) return 0;
    for (uint32_t j = 2; j < A->num_operands && j < BIR_OPERANDS_INLINE; j++)
        if (A->operands[j] != B->operands[j]) return 0;
    return 1;
}

static uint32_t body(cs_t *S, uint32_t h)
{
    uint32_t n = 0, sp = 0;
    int head = 0;
    S->seen[h] = 1; S->lm[n++] = h;
    for (uint32_t q = S->pst[h]; q < S->pst[h + 1]; q++) {
        uint32_t p = S->pl[q];
        if (S->idom[p] == CS_NONE || !bdom(S, h, p)) continue;
        head = 1;
        if (!S->seen[p]) { S->seen[p] = 1; S->lm[n++] = p; S->stk[sp++] = p; }
    }
    KA_GUARD(g, S->nb);
    while (sp > 0 && g--) {
        uint32_t x = S->stk[--sp];
        for (uint32_t q = S->pst[x]; q < S->pst[x + 1]; q++) {
            uint32_t p = S->pl[q];
            if (S->seen[p] || S->idom[p] == CS_NONE) continue;
            S->seen[p] = 1; S->lm[n++] = p; S->stk[sp++] = p;
        }
    }
    for (uint32_t k = 0; k < n; k++) S->seen[S->lm[k]] = 0;
    return head ? n : 0;
}

static void loops(cs_t *S)
{
    for (uint32_t b = 0; b < S->nb; b++) S->lh[b] = S->lsz[b] = CS_NONE;
    memset(S->seen, 0, S->nb);
    for (uint32_t h = 0; h < S->nb; h++) {
        if (S->idom[h] == CS_NONE) continue;
        uint32_t sz = body(S, h);
        for (uint32_t k = 0; k < sz; k++) {
            uint32_t b = S->lm[k];
            if (S->lsz[b] == CS_NONE || sz < S->lsz[b]) { S->lh[b] = h; S->lsz[b] = sz; }
        }
    }
}

static int fits(const cs_t *S, uint32_t L, uint32_t ix, uint32_t b)
{
    uint32_t lb = S->iblk[L - S->base];
    int dom = (lb == b) ? (L < ix) : (S->idom[lb] != CS_NONE && bdom(S, lb, b));
    int near = S->seq[ix - S->base] - S->seq[L - S->base] <= CS_WIN;
    int same = S->lh[lb] != CS_NONE && S->lh[lb] == S->lh[b];
    return dom && (near || same);
}

static uint32_t look(cs_t *S, const bir_inst_t *I, uint32_t ix, uint32_t b)
{
    const bir_module_t *M = S->M;
    uint32_t h = khash(I) & S->hmask;
    KA_GUARD(g, S->hmask + 1);
    while (g--) {
        uint32_t L = S->ht[h];
        if (L != CS_NONE && !ksame(&M->insts[L], I)) { h = (h + 1) & S->hmask; continue; }
        if (L != CS_NONE && fits(S, L, ix, b)) return L;
        S->ht[h] = ix;
        return CS_NONE;
    }
    return CS_NONE;
}

static void reops(cs_t *S, bir_inst_t *I)
{
    uint32_t c = nops(I);
    for (uint32_t j = 0; j < c; j++) {
        uint32_t *o = oslot(S->M, I, j);
        if (o != NULL && !notval(I->op, j)) *o = res(S, *o);
    }
}

static int cs_func(cs_t *S)
{
    bir_module_t *M = S->M;
    int found = 0;
    uint32_t at = 0;

    if (!doms(S)) return 0;
    loops(S);
    for (uint32_t v = 0; v < S->n; v++) S->repl[v] = CS_NONE;
    for (uint32_t b = 0; b < S->nb; b++) {
        const bir_block_t *B = &M->blocks[S->bb + b];
        for (uint32_t i = 0; i < B->num_insts; i++) S->iblk[B->first_inst + i - S->base] = b;
    }
    S->hmask = 1;
    while (S->hmask < 2 * S->n && S->hmask < CS_HMAX) S->hmask <<= 1;
    memset(S->ht, 0xFF, S->hmask * sizeof S->ht[0]);
    S->hmask--;

    for (uint32_t w = 0; w < S->nwalk; w++) {
        uint32_t b = S->walk[w];
        const bir_block_t *B = &M->blocks[S->bb + b];
        for (uint32_t i = 0; i < B->num_insts; i++) {
            uint32_t ix = B->first_inst + i;
            bir_inst_t *I = &M->insts[ix];
            S->seq[ix - S->base] = at++;
            if (I->op == BIR_PHI) continue;
            reops(S, I);
            if (!pure(I->op) || !bir_ppur(I) || I->num_operands == BIR_OPERANDS_OVERFLOW || cgep(I)) continue;
            uint32_t L = look(S, I, ix, b);
            if (L != CS_NONE) { S->repl[ix - S->base] = L; found++; }
        }
    }
    if (found)
        for (uint32_t v = 0; v < S->n; v++) reops(S, &M->insts[S->base + v]);
    return found;
}

int bir_cse(bir_module_t *M)
{
    cs_t *S = &G;
    int total = 0;
    for (uint32_t fi = 0; fi < M->num_funcs; fi++)
        if (load(S, M, fi)) total += cs_func(S);
    return total;
}

static void readers(cs_t *S)
{
    const bir_module_t *M = S->M;
    memset(S->uc, 0, S->n);
    for (uint32_t v = 0; v < S->n; v++) {
        const bir_inst_t *I = &M->insts[S->base + v];
        for (uint32_t j = 0, c = nops(I); j < c; j++) {
            uint32_t r = bir_oper(M, I, j);
            if (notval(I->op, j) || r == BIR_VAL_NONE || BIR_VAL_IS_CONST(r)) continue;
            uint32_t x = BIR_VAL_INDEX(r);
            if (x >= S->base && x < S->base + S->n && S->uc[x - S->base] < 2) S->uc[x - S->base]++;
        }
    }
}

static int phadd(cs_t *S, bir_inst_t *P, uint32_t blk, uint32_t val)
{
    bir_module_t *M = S->M;
    if (!BIR_VAL_IS_CONST(val) && val != BIR_VAL_NONE) {
        uint32_t x = BIR_VAL_INDEX(val);
        if (x >= S->base && x < S->base + S->n && S->uc[x - S->base] < 2) S->uc[x - S->base]++;
    }
    if (P->num_operands != BIR_OPERANDS_OVERFLOW && P->num_operands + 2 <= BIR_OPERANDS_INLINE) {
        P->operands[P->num_operands] = blk;
        P->operands[P->num_operands + 1] = val;
        P->num_operands = (uint8_t)(P->num_operands + 2);
        return 1;
    }
    uint32_t c = nops(P), s = M->num_extra_ops;
    if (s + c + 2 > BIR_MAX_EXTRA_OPS) return 0;
    for (uint32_t j = 0; j < c; j++) M->extra_operands[s + j] = bir_oper(M, P, j);
    M->extra_operands[s + c] = blk;
    M->extra_operands[s + c + 1] = val;
    M->num_extra_ops = s + c + 2;
    P->num_operands = BIR_OPERANDS_OVERFLOW;
    P->operands[0] = s;
    P->operands[1] = c + 2;
    return 1;
}

/* Extra-operand room phadd would need to append one pair to every phi at
 * the head of `blk`. Conservative: an inline append costs nothing but is
 * counted anyway, so a refusal is a missed threading, never a half one. */
static uint32_t phneed(const bir_module_t *M, uint32_t blk)
{
    const bir_block_t *B = &M->blocks[blk];
    uint32_t need = 0;
    for (uint32_t i = 0; i < B->num_insts; i++) {
        const bir_inst_t *X = &M->insts[B->first_inst + i];
        if (X->op != BIR_PHI) break;
        need += nops(X) + 2;
    }
    return need;
}

static void phdel(bir_module_t *M, bir_inst_t *P, uint32_t blk)
{
    uint32_t c = nops(P), w = 0;
    for (uint32_t j = 0; j + 1 < c; j += 2) {
        uint32_t b = bir_oper(M, P, j), v = bir_oper(M, P, j + 1);
        if (b == blk) continue;
        uint32_t *ob = oslot(M, P, w), *ov = oslot(M, P, w + 1);
        if (ob == NULL || ov == NULL) return;
        *ob = b; *ov = v; w += 2;
    }
    if (P->num_operands == BIR_OPERANDS_OVERFLOW) P->operands[1] = w;
    else P->num_operands = (uint8_t)w;
}

static uint32_t phin(const bir_module_t *M, const bir_inst_t *P, uint32_t blk)
{
    uint32_t c = nops(P);
    for (uint32_t j = 0; j + 1 < c; j += 2)
        if (bir_oper(M, P, j) == blk) return bir_oper(M, P, j + 1);
    return BIR_VAL_NONE;
}

static int jt_one(cs_t *S, uint32_t am, bir_inst_t *P, uint32_t pb, uint32_t v)
{
    bir_module_t *M = S->M;
    const bir_inst_t *Q = P + 1;
    uint32_t ci = BIR_VAL_INDEX(v);
    if (ci >= M->num_consts || (M->consts[ci].kind != BIR_CONST_INT
        && M->consts[ci].kind != BIR_CONST_ZERO)) return 0;
    uint32_t tg = (M->consts[ci].kind == BIR_CONST_INT && M->consts[ci].d.ival != 0)
                ? Q->operands[1] : Q->operands[2];
    bir_block_t *Bp = &M->blocks[pb];
    if (Bp->num_insts == 0) return 0;
    bir_inst_t *E = &M->insts[Bp->first_inst + Bp->num_insts - 1];
    if (E->op != BIR_BR && E->op != BIR_BR_COND) return 0;
    if ((E->op == BIR_BR && E->operands[0] == tg)
        || (E->op == BIR_BR_COND && (E->operands[1] == tg || E->operands[2] == tg))) return 0;

    const bir_block_t *Bt = &M->blocks[tg];
    uint32_t need = 0, nph = 0;
    for (uint32_t i = 0; i < Bt->num_insts; i++) {
        const bir_inst_t *X = &M->insts[Bt->first_inst + i];
        if (X->op != BIR_PHI) break;
        nph++;
        if (phin(M, X, am) == BIR_VAL_NONE) return 0;
        need += nops(X) + 2;
    }
    if (M->num_extra_ops + need > BIR_MAX_EXTRA_OPS) return 0;
    for (uint32_t i = 0; i < nph; i++) {
        bir_inst_t *X = &M->insts[Bt->first_inst + i];
        (void)phadd(S, X, pb, phin(M, X, am));
    }
    if (E->op == BIR_BR) E->operands[0] = tg;
    else {
        if (E->operands[1] == am) E->operands[1] = tg;
        if (E->operands[2] == am) E->operands[2] = tg;
    }
    phdel(M, P, pb);
    return 1;
}

/* The value a predecessor feeds the phi is a real bool (a compare), not a
 * constant. pb can branch on it directly instead of materialising 0/1 for
 * the phi to test again: pb's `br am` becomes `br_cond v, t, f`, and each
 * target's phis take from pb what they took from am. Only an unconditional
 * pb qualifies: a conditional edge would gain a second edge to a target
 * that already has one, which a (block, value) phi cannot tell apart. */
static int jt_bool(cs_t *S, uint32_t am, bir_inst_t *P, uint32_t pb, uint32_t v)
{
    bir_module_t *M = S->M;
    bir_inst_t *Q = P + 1;
    uint32_t t = Q->operands[1], f = Q->operands[2];
    uint32_t need;

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) return 0;
    if (pb < S->bb || pb >= S->bb + S->nb) return 0;
    bir_block_t *Bp = &M->blocks[pb];
    if (Bp->num_insts == 0) return 0;
    bir_inst_t *E = &M->insts[Bp->first_inst + Bp->num_insts - 1];
    if (E->op != BIR_BR || E->operands[0] != am) return 0;
    if (t == am || f == am) return 0;

    /* every target phi must know what to take from am, and the module
       must have room for the entries this will add */
    for (uint32_t i = 0; i < M->blocks[t].num_insts; i++) {
        const bir_inst_t *X = &M->insts[M->blocks[t].first_inst + i];
        if (X->op != BIR_PHI) break;
        if (phin(M, X, am) == BIR_VAL_NONE) return 0;
    }
    need = phneed(M, t);
    if (f != t) {
        for (uint32_t i = 0; i < M->blocks[f].num_insts; i++) {
            const bir_inst_t *X = &M->insts[M->blocks[f].first_inst + i];
            if (X->op != BIR_PHI) break;
            if (phin(M, X, am) == BIR_VAL_NONE) return 0;
        }
        need += phneed(M, f);
    }
    if (M->num_extra_ops + need > BIR_MAX_EXTRA_OPS) return 0;

    if (t == f) {
        E->operands[0] = t;
    } else {
        E->op = BIR_BR_COND;
        E->operands[0] = v;
        E->operands[1] = t;
        E->operands[2] = f;
        E->num_operands = 3;
    }
    for (uint32_t i = 0; i < M->blocks[t].num_insts; i++) {
        bir_inst_t *X = &M->insts[M->blocks[t].first_inst + i];
        if (X->op != BIR_PHI) break;
        (void)phadd(S, X, pb, phin(M, X, am));
    }
    if (f != t) {
        for (uint32_t i = 0; i < M->blocks[f].num_insts; i++) {
            bir_inst_t *X = &M->insts[M->blocks[f].first_inst + i];
            if (X->op != BIR_PHI) break;
            (void)phadd(S, X, pb, phin(M, X, am));
        }
    }
    phdel(M, P, pb);
    return 1;
}

static int jt_func(cs_t *S)
{
    bir_module_t *M = S->M;
    int done = 0;

    readers(S);
    for (uint32_t m = 0; m < S->nb; m++) {
        uint32_t am = S->bb + m;
        const bir_block_t *Bm = &M->blocks[am];
        if (Bm->num_insts != 2) continue;
        uint32_t px = Bm->first_inst;
        bir_inst_t *P = &M->insts[px];
        const bir_inst_t *Q = P + 1;
        if (P->op != BIR_PHI || Q->op != BIR_BR_COND || Q->operands[0] != BIR_MAKE_VAL(px)) continue;
        if (S->uc[px - S->base] != 1 || Q->operands[1] == am || Q->operands[2] == am) continue;
        KA_GUARD(g, nops(P) / 2);
        for (uint32_t j = 0; j + 1 < nops(P) && g--; ) {
            uint32_t pb = bir_oper(M, P, j), v = bir_oper(M, P, j + 1);
            if (pb >= S->bb && pb < S->bb + S->nb && pb != am) {
                if (BIR_VAL_IS_CONST(v) && jt_one(S, am, P, pb, v)) { done++; continue; }
                if (jt_bool(S, am, P, pb, v)) { done++; continue; }
            }
            j += 2;
        }
    }
    return done;
}

int bir_jthr(bir_module_t *M)
{
    cs_t *S = &G;
    int total = 0;
    for (uint32_t fi = 0; fi < M->num_funcs; fi++)
        if (load(S, M, fi)) total += jt_func(S);
    return total;
}
