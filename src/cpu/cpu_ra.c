/* cpu_ra.c -- register allocation over BIR values, for the CPU backends.
 *
 * The CPU emitters read BIR directly, so a value and its home are the same
 * thing here and there is no machine IR to rewrite. The allocator decides,
 * per value, between a register and the frame slot it always had. A value
 * keeps one home for its whole life, which means the all-slots answer is
 * always a valid one and running out of room in here only costs speed.
 *
 * The emitter runs a kernel's body once per thread, in a loop. That loop
 * shows up here as two extra blocks, one before the body and one after.
 * A value that comes out the same for every thread is computed once, in
 * the block before.
 *
 * Made with inspiration from:
 *   Hack, Grund and Goos, Register Allocation for Programs in SSA-Form,
 *     CC 2006
 *   Brandner, Boissinot, Darte, Dupont de Dinechin and Rastello,
 *     Computing Liveness Sets for SSA-Form Programs, INRIA RR-7503, 2011
 *   Cooper, Harvey and Kennedy, A Simple, Fast Dominance Algorithm, 2001
 *   Chaitin, Register Allocation and Spilling via Graph Coloring,
 *     SIGPLAN 1982
 *  - Zane. H :-) 
 */

#include "cpu.h"
#include "barracuda.h"
#include <string.h>

/* ---- Limits ---- */

#define RA_MAXB 4096u
#define RA_MAXV 32768u
#define RA_NB   (RA_MAXB + 2u)
#define RA_NE   (RA_NB * 4u)
#define RA_POOL (1u << 21)
#define RA_NOV  0xFFFFFFFFu
#define RA_NOC  0xFFu
#define RA_NOB  0xFFFFu
#define RA_DMAX 8u

#define VF_SPIL 1u
#define VF_XCAL 2u
#define VF_PRE  4u

/* ---- Working state ---- */

static struct {
    const bir_module_t *M;
    const bir_func_t   *F;
    const ra_tgt_t     *T;
    uint32_t lo, nv, nw;
    uint32_t nb, tb, pre, cont;
    uint32_t tid, ntid;
    uint32_t npre, nrpo;
    int      kern;

    uint16_t succ[RA_NE], pred[RA_NE];
    uint32_t soff[RA_NB + 1u], poff[RA_NB + 1u], ne;
    uint16_t rord[RA_NB], rpo[RA_NB], idom[RA_NB], stk[RA_NB];
    uint16_t sidx[RA_NB];
    uint8_t  ldep[RA_NB], mark[RA_NB];

    uint16_t dblk[RA_MAXV];
    uint8_t  fil[RA_MAXV], col[RA_MAXV], flg[RA_MAXV];
    uint32_t cost[RA_MAXV], nuse[RA_MAXV], cnt[RA_MAXV];
    uint32_t hint[RA_MAXV], prel[RA_MAXV];
    uint32_t live[RA_MAXV / 32u];
    uint32_t occ[RA_NFILE][32];
    uint32_t used[RA_NFILE];
    uint32_t bits[RA_POOL];
} R;

/* ---- Bit sets ---- */

static uint32_t *ra_lin(uint32_t b)  { return &R.bits[b * R.nw]; }
static uint32_t *ra_lout(uint32_t b) { return &R.bits[(R.tb + b) * R.nw]; }
static void ra_bst(uint32_t *s, uint32_t v) { s[v >> 5] |= 1u << (v & 31u); }
static void ra_bcl(uint32_t *s, uint32_t v) { s[v >> 5] &= ~(1u << (v & 31u)); }
static int  ra_bts(const uint32_t *s, uint32_t v) { return (int)((s[v >> 5] >> (v & 31u)) & 1u); }

/* ---- Reading BIR ---- */

static uint8_t ra_fil(uint32_t ty)
{
    if (ty >= R.M->num_types) return RA_NOC;
    switch (R.M->types[ty].kind) {
    case BIR_TYPE_INT: case BIR_TYPE_PTR:      return RA_INT;
    case BIR_TYPE_FLOAT: case BIR_TYPE_BFLOAT: return RA_FLT;
    default:                                   return RA_NOC;
    }
}

static uint32_t ra_nop(const bir_inst_t *I)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW) return I->operands[1];
    return I->num_operands < BIR_OPERANDS_INLINE ? I->num_operands
                                                 : BIR_OPERANDS_INLINE;
}

/* Operand j names a block, a function or a global, not a value. Same table
 * as bir_dce.c keeps. */
static int ra_ref(const bir_inst_t *I, uint32_t j)
{
    int ovf = I->num_operands == BIR_OPERANDS_OVERFLOW;
    switch (I->op) {
    case BIR_BR:      return j == 0u;
    case BIR_BR_COND: return j >= 1u && j <= 3u;
    case BIR_SWITCH:  return j == 1u || (ovf && j >= 3u && (j & 1u));
    case BIR_PHI:     return (j & 1u) == 0u;
    case BIR_CALL: case BIR_FNREF: case BIR_GLOBAL_REF: return j == 0u;
    default:          return 0;
    }
}

/* In a kernel the thread index and the block size are the loop's own counter
 * and bound, so every thread_id and block_dim is one of those two under
 * another name and never gets a home of its own. */
static uint32_t ra_vid(uint32_t v)
{
    uint32_t i, id;
    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) return RA_NOV;
    i = BIR_VAL_INDEX(v);
    if (i < R.lo || i - R.lo >= R.nv - 2u || i >= R.M->num_insts) return RA_NOV;
    if (R.kern) {
        if (R.M->insts[i].op == BIR_THREAD_ID) return R.tid;
        if (R.M->insts[i].op == BIR_BLOCK_DIM) return R.ntid;
    }
    id = i - R.lo;
    return R.fil[id] == RA_NOC ? RA_NOV : id;
}

/* Safe to run early and whether or not the thread that wanted it ever
 * runs. So nothing that reads memory, and no integer divide, which traps
 * on a zero the kernel may well have been guarding against. */
static int ra_pure(uint16_t op)
{
    switch (op) {
    case BIR_ADD: case BIR_SUB: case BIR_MUL: case BIR_UMULHI:
    case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FDIV: case BIR_FREM:
    case BIR_AND: case BIR_OR: case BIR_XOR:
    case BIR_SHL: case BIR_LSHR: case BIR_ASHR:
    case BIR_ICMP: case BIR_FCMP: case BIR_SELECT:
    case BIR_TRUNC: case BIR_ZEXT: case BIR_SEXT:
    case BIR_FPTRUNC: case BIR_FPEXT:
    case BIR_FPTOSI: case BIR_FPTOUI: case BIR_SITOFP: case BIR_UITOFP:
    case BIR_PTRTOINT: case BIR_INTTOPTR: case BIR_BITCAST:
    case BIR_SQRT: case BIR_RSQ: case BIR_RCP:
    case BIR_EXP2: case BIR_LOG2: case BIR_SIN: case BIR_COS:
    case BIR_FABS: case BIR_FLOOR: case BIR_CEIL: case BIR_FTRUNC:
    case BIR_RNDNE: case BIR_FMAX: case BIR_FMIN:
    case BIR_POPCOUNT: case BIR_CTZ: case BIR_CLZ: case BIR_BREV:
    case BIR_GEP: case BIR_BLOCK_ID: case BIR_GRID_DIM:
        return 1;
    default:
        return 0;
    }
}

/* ---- Walking a block ---- */

/* The block ahead of the loop holds the parameters and the hoisted
 * instructions, which sit elsewhere in BIR, so it is walked from a list.
 * Every other block is walked in place, stepping over what was hoisted
 * out of it. */
static uint32_t ra_bn(uint32_t b)
{
    if (b == R.pre) return R.npre;
    if (b >= R.nb) return 0u;
    return R.M->blocks[R.F->first_block + b].num_insts;
}

static uint32_t ra_bi(uint32_t b, uint32_t i)
{
    uint32_t ix;
    if (b == R.pre) return R.prel[i];
    ix = R.M->blocks[R.F->first_block + b].first_inst + i;
    if (R.flg[ix - R.lo] & VF_PRE) return RA_NOV;
    return ix;
}

/* ---- Flow graph ---- */

/* The successors of b are succ[soff[b]] up to soff[b + 1], so b's edges all
 * go in before the next block's. Returns 0 when there is no room. */
static int ra_edge(uint32_t b, uint32_t t)
{
    uint32_t k;
    if (t >= R.tb) return 1;
    for (k = R.soff[b]; k < R.ne; k++) if (R.succ[k] == t) return 1;
    if (R.ne >= RA_NE) return 0;
    R.succ[R.ne++] = (uint16_t)t;
    return 1;
}

static int ra_cfg(void)
{
    uint32_t b, k;
    uint32_t fb = R.F->first_block;
    int ok = 1;

    R.ne = 0;
    for (b = 0; b < R.nb; b++) {
        const bir_block_t *B = &R.M->blocks[fb + b];
        const bir_inst_t *I;
        R.soff[b] = R.ne;
        if (B->num_insts == 0u) continue;
        I = &R.M->insts[B->first_inst + B->num_insts - 1u];
        if (I->op == BIR_BR) {
            if (I->operands[0] - fb < R.nb) ok &= ra_edge(b, I->operands[0] - fb);
        } else if (I->op == BIR_BR_COND) {
            if (I->operands[1] - fb < R.nb) ok &= ra_edge(b, I->operands[1] - fb);
            if (I->operands[2] - fb < R.nb) ok &= ra_edge(b, I->operands[2] - fb);
        } else if (I->op == BIR_SWITCH) {
            uint32_t n = ra_nop(I);
            for (k = 1; k < n; k++) {
                uint32_t t = bir_oper(R.M, I, k) - fb;
                if (ra_ref(I, k) && t < R.nb) ok &= ra_edge(b, t);
            }
        } else if (I->op == BIR_RET && R.kern) ok &= ra_edge(b, R.cont);
    }
    R.soff[R.pre] = R.ne;
    ok &= ra_edge(R.pre, 0u);
    if (R.kern) { R.soff[R.cont] = R.ne; ok &= ra_edge(R.cont, 0u); }
    R.soff[R.tb] = R.ne;
    if (!ok) return 0;

    memset(R.poff, 0, (R.tb + 1u) * sizeof R.poff[0]);
    for (k = 0; k < R.ne; k++) R.poff[R.succ[k] + 1u]++;
    for (b = 0; b < R.tb; b++) R.poff[b + 1u] += R.poff[b];
    memset(R.sidx, 0, R.tb * sizeof R.sidx[0]);
    for (b = 0; b < R.tb; b++) {
        for (k = R.soff[b]; k < R.soff[b + 1u]; k++) {
            uint32_t t = R.succ[k];
            R.pred[R.poff[t] + R.sidx[t]++] = (uint16_t)b;
        }
    }
    return 1;
}

static void ra_rpo(void)
{
    uint32_t top = 0, pos = R.tb, b;
    uint32_t g = R.tb + R.ne + 8u;

    memset(R.mark, 0, R.tb);
    memset(R.sidx, 0, R.tb * sizeof R.sidx[0]);
    for (b = 0; b < R.tb; b++) R.rpo[b] = RA_NOB;
    R.stk[top++] = (uint16_t)R.pre;
    R.mark[R.pre] = 1;
    while (top > 0u && g--) {
        uint32_t x = R.stk[top - 1u];
        if (R.soff[x] + R.sidx[x] < R.soff[x + 1u]) {
            uint32_t s = R.succ[R.soff[x] + R.sidx[x]++];
            if (!R.mark[s] && top < RA_NB) { R.mark[s] = 1; R.stk[top++] = (uint16_t)s; }
        } else {
            top--;
            R.rord[--pos] = (uint16_t)x;
        }
    }
    R.nrpo = R.tb - pos;
    if (pos > 0u) memmove(R.rord, R.rord + pos, R.nrpo * sizeof R.rord[0]);
    for (b = 0; b < R.nrpo; b++) R.rpo[R.rord[b]] = (uint16_t)b;
}

/* Cooper, Harvey and Kennedy, the two-finger intersection of their
 * figure 3, over reverse postorder. */
static void ra_dom(void)
{
    uint32_t ri, k, b;
    int ch = 1;
    uint32_t g = R.tb * 4u + 8u;

    for (b = 0; b < R.tb; b++) R.idom[b] = RA_NOB;
    R.idom[R.pre] = (uint16_t)R.pre;
    while (ch && g--) {
        ch = 0;
        for (ri = 1; ri < R.nrpo; ri++) {
            uint32_t ni = RA_NOB;
            b = R.rord[ri];
            for (k = R.poff[b]; k < R.poff[b + 1u]; k++) {
                uint32_t p = R.pred[k], f1, f2;
                uint32_t ig = R.tb * 2u + 8u;
                if (R.idom[p] == RA_NOB) continue;
                if (ni == RA_NOB) { ni = p; continue; }
                f1 = p; f2 = ni;
                while (f1 != f2 && ig--) {
                    if (R.rpo[f1] > R.rpo[f2]) f1 = R.idom[f1];
                    else                        f2 = R.idom[f2];
                }
                ni = f1;
            }
            if (ni != RA_NOB && R.idom[b] != ni) { R.idom[b] = (uint16_t)ni; ch = 1; }
        }
    }
}

static int ra_doms(uint32_t h, uint32_t b)
{
    uint32_t g = R.tb + 2u;
    while (g--) {
        if (b == h) return 1;
        if (b == R.pre || R.idom[b] == RA_NOB) return 0;
        b = R.idom[b];
    }
    return 0;
}

/* A loop is counted once per back edge, and the thread loop is one of
 * them, so a kernel's whole body starts at depth one. */
static void ra_loop(void)
{
    uint32_t ri, k, j;

    memset(R.ldep, 0, R.tb);
    for (ri = 0; ri < R.nrpo; ri++) {
        uint32_t b = R.rord[ri];
        for (k = R.soff[b]; k < R.soff[b + 1u]; k++) {
            uint32_t h = R.succ[k], top = 0;
            if (R.rpo[h] == RA_NOB || !ra_doms(h, b)) continue;
            memset(R.mark, 0, R.tb);
            R.mark[h] = 1;
            if (!R.mark[b]) { R.mark[b] = 1; R.stk[top++] = (uint16_t)b; }
            while (top > 0u) {
                uint32_t x = R.stk[--top];
                for (j = R.poff[x]; j < R.poff[x + 1u]; j++) {
                    uint32_t p = R.pred[j];
                    if (!R.mark[p] && top < RA_NB) { R.mark[p] = 1; R.stk[top++] = (uint16_t)p; }
                }
            }
            for (j = 0; j < R.tb; j++)
                if (R.mark[j] && R.ldep[j] < RA_DMAX) R.ldep[j]++;
        }
    }
}

/* ---- Files, definitions and hoisting ---- */

static void ra_clas(void)
{
    uint32_t b, i, ri, j;

    R.npre = 0;
    for (b = 0; b < R.nb; b++) {
        const bir_block_t *B = &R.M->blocks[R.F->first_block + b];
        for (i = 0; i < B->num_insts; i++) {
            uint32_t ix = B->first_inst + i, id = ix - R.lo;
            const bir_inst_t *I = &R.M->insts[ix];
            R.fil[id] = ra_fil(I->type);
            R.dblk[id] = (uint16_t)b;
            if (R.kern && (I->op == BIR_THREAD_ID || I->op == BIR_BLOCK_DIM))
                R.fil[id] = RA_NOC;
            if (I->op == BIR_PARAM) {
                R.dblk[id] = (uint16_t)R.pre;
                R.flg[id] |= VF_PRE;
                R.prel[R.npre++] = ix;
            }
        }
    }
    R.fil[R.tid] = R.fil[R.ntid] = R.kern ? RA_INT : RA_NOC;
    R.dblk[R.tid] = R.dblk[R.ntid] = (uint16_t)R.pre;
    R.flg[R.tid] |= VF_PRE;
    R.flg[R.ntid] |= VF_PRE;
    if (!R.kern) return;

    /* A definition dominates its uses and a dominator comes first in
     * reverse postorder, so one pass in that order sees every operand
     * settled before the instruction that reads it. */
    for (ri = 0; ri < R.nrpo; ri++) {
        const bir_block_t *B;
        b = R.rord[ri];
        if (b >= R.nb) continue;
        B = &R.M->blocks[R.F->first_block + b];
        for (i = 0; i < B->num_insts; i++) {
            uint32_t ix = B->first_inst + i, id = ix - R.lo, n;
            const bir_inst_t *I = &R.M->insts[ix];
            int ok = 1;
            if (!ra_pure(I->op) || R.fil[id] == RA_NOC) continue;
            n = ra_nop(I);
            for (j = 0; j < n && ok; j++) {
                uint32_t o = bir_oper(R.M, I, j), u;
                if (o == BIR_VAL_NONE) { ok = 0; break; }
                if (BIR_VAL_IS_CONST(o)) continue;
                u = ra_vid(o);
                if (u == RA_NOV || u == R.tid || !(R.flg[u] & VF_PRE)) ok = 0;
            }
            if (!ok) continue;
            R.dblk[id] = (uint16_t)R.pre;
            R.flg[id] |= VF_PRE;
            R.prel[R.npre++] = ix;
        }
    }
}

/* ---- Liveness ---- */

/* Each loop level counts ten times, after Chaitin 1982 section 5, "each
 * instruction in a loop is executed ten more times than it would be if it
 * were outside the loop". */
static uint32_t ra_wgt(uint32_t b)
{
    static const uint32_t t[RA_DMAX + 1u] = {
        1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u, 100000000u
    };
    uint32_t d = R.ldep[b];
    return t[d > RA_DMAX ? RA_DMAX : d];
}

static void ra_cadd(uint32_t v, uint32_t w)
{
    R.cost[v] = (R.cost[v] + w < R.cost[v]) ? 0xFFFFFFFFu : R.cost[v] + w;
}

/* Brandner et al. algorithm 5, Up_and_Mark, with the recursion unrolled
 * onto a stack. A block goes on the stack when its live-in bit is first
 * set, so it goes on once. Their algorithm counts a phi result as live
 * into its own block and here it is defined at the head instead, which is
 * the "other phi-semantics" their section 3.3 allows for. */
static void ra_up(uint32_t b, uint32_t v)
{
    uint32_t top = 0, k;

    if (R.dblk[v] == b || ra_bts(ra_lin(b), v)) return;
    ra_bst(ra_lin(b), v);
    R.stk[top++] = (uint16_t)b;
    while (top > 0u) {
        uint32_t x = R.stk[--top];
        for (k = R.poff[x]; k < R.poff[x + 1u]; k++) {
            uint32_t p = R.pred[k];
            ra_bst(ra_lout(p), v);
            if (R.dblk[v] == p || ra_bts(ra_lin(p), v)) continue;
            ra_bst(ra_lin(p), v);
            if (top < RA_NB) R.stk[top++] = (uint16_t)p;
        }
    }
}

static void ra_live(void)
{
    uint32_t b, i, j, v;

    memset(R.bits, 0, (size_t)2u * R.tb * R.nw * sizeof R.bits[0]);
    for (b = 0; b < R.nb; b++) {
        const bir_block_t *B = &R.M->blocks[R.F->first_block + b];
        for (i = 0; i < B->num_insts; i++) {
            uint32_t ix = B->first_inst + i, id = ix - R.lo;
            const bir_inst_t *I = &R.M->insts[ix];
            uint32_t n = ra_nop(I);
            uint32_t at = (R.flg[id] & VF_PRE) ? R.pre : b;

            if (I->op == BIR_PARAM) continue;
            if (I->op == BIR_PHI) {
                /* Brandner et al. algorithm 4 lines 3 to 5: a phi operand
                 * is live out of the predecessor it arrives from. */
                for (j = 0; j + 1u < n; j += 2u) {
                    uint32_t p = bir_oper(R.M, I, j) - R.F->first_block;
                    uint32_t u = ra_vid(bir_oper(R.M, I, j + 1u));
                    if (p >= R.nb || u == RA_NOV) continue;
                    R.nuse[u]++;
                    ra_cadd(u, ra_wgt(p));
                    ra_bst(ra_lout(p), u);
                    ra_up(p, u);
                    if (R.fil[id] == RA_NOC) continue;
                    if (R.hint[u] == RA_NOV) R.hint[u] = id;
                    if (R.hint[id] == RA_NOV) R.hint[id] = u;
                }
                continue;
            }
            for (j = 0; j < n; j++) {
                uint32_t u;
                if (ra_ref(I, j)) continue;
                u = ra_vid(bir_oper(R.M, I, j));
                if (u == RA_NOV) continue;
                R.nuse[u]++;
                ra_cadd(u, ra_wgt(at));
                ra_up(at, u);
            }
        }
    }
    for (v = 0; v < R.nv; v++)
        if (R.fil[v] != RA_NOC) ra_cadd(v, ra_wgt(R.dblk[v]));
    if (R.kern) {
        /* The loop tests the counter against the bound, then bumps it. */
        R.nuse[R.tid] += 3u;  ra_cadd(R.tid, 3u * ra_wgt(R.cont));
        R.nuse[R.ntid] += 1u; ra_cadd(R.ntid, ra_wgt(R.cont));
        ra_up(R.cont, R.tid);
        ra_up(R.cont, R.ntid);
    }
}

/* A value still wanted after a call has to sit somewhere the callee
 * leaves alone. Find them now so colouring can keep them to the
 * callee-saved registers. */
static void ra_xcal(void)
{
    uint32_t b, w, j;

    for (b = 0; b < R.tb; b++) {
        uint32_t n = ra_bn(b), i;
        memcpy(R.live, ra_lout(b), R.nw * sizeof R.live[0]);
        for (i = n; i > 0u; i--) {
            uint32_t ix = ra_bi(b, i - 1u), id, m;
            const bir_inst_t *I;
            if (ix == RA_NOV) continue;
            I = &R.M->insts[ix];
            id = ix - R.lo;
            if (R.fil[id] != RA_NOC) ra_bcl(R.live, id);
            if (I->op < BIR_OP_COUNT && R.T->call[I->op]) {
                for (w = 0; w < R.nw; w++) {
                    uint32_t x = R.live[w];
                    for (j = 0; x != 0u && j < 32u; j++, x >>= 1)
                        if (x & 1u) R.flg[w * 32u + j] |= VF_XCAL;
                }
            }
            if (I->op == BIR_PHI || I->op == BIR_PARAM) continue;
            m = ra_nop(I);
            for (j = 0; j < m; j++) {
                uint32_t u;
                if (ra_ref(I, j)) continue;
                u = ra_vid(bir_oper(R.M, I, j));
                if (u != RA_NOV) ra_bst(R.live, u);
            }
        }
    }
}

/* ---- Colouring --- */

static int ra_okay(uint32_t v, uint32_t r)
{
    const ra_file_t *f = &R.T->f[R.fil[v]];
    return !(R.flg[v] & VF_XCAL) || ((f->csav >> r) & 1u);
}

static void ra_take(uint32_t v, uint32_t r)
{
    uint8_t f = R.fil[v];
    R.col[v] = (uint8_t)r;
    R.occ[f][r] = v;
    R.used[f] |= 1u << r;
}

/* No register free, so somebody goes to the frame for good. The cheapest
 * goes, by the cost Chaitin 1982 section 5 gives, "the number of
 * definition points plus the number of uses of that computation, where
 * each definition and use is weighted by its estimated execution
 * frequency". */
static void ra_aloc(uint32_t v)
{
    const ra_file_t *f;
    uint32_t k, h, vic = v, vr = 0;
    uint8_t fi = R.fil[v];

    if (fi == RA_NOC || R.nuse[v] == 0u) return;
    if (R.col[v] != RA_NOC || (R.flg[v] & VF_SPIL)) return;
    f = &R.T->f[fi];

    h = R.hint[v];
    if (h != RA_NOV && R.fil[h] == fi && R.col[h] != RA_NOC
        && !(R.flg[h] & VF_SPIL) && R.occ[fi][R.col[h]] == RA_NOV
        && ra_okay(v, R.col[h])) {
        ra_take(v, R.col[h]);
        return;
    }
    for (k = 0; k < f->n; k++) {
        uint32_t r = f->reg[k];
        if (R.occ[fi][r] == RA_NOV && ra_okay(v, r)) { ra_take(v, r); return; }
    }
    for (k = 0; k < f->n; k++) {
        uint32_t r = f->reg[k], w = R.occ[fi][r];
        if (w == RA_NOV || !ra_okay(v, r)) continue;
        if (R.cost[w] < R.cost[vic]) { vic = w; vr = r; }
    }
    R.flg[vic] |= VF_SPIL;
    if (vic == v) return;
    R.col[vic] = RA_NOC;
    ra_take(v, vr);
}

static void ra_free(uint32_t v)
{
    uint8_t f = R.fil[v];
    if (f == RA_NOC || R.col[v] == RA_NOC) return;
    if (R.occ[f][R.col[v]] == v) R.occ[f][R.col[v]] = RA_NOV;
}

/* Hack, Grund and Goos section 4: "obtaining an optimal k-coloring is
 * trivial. All one has to do is to obey the coloring sequence induced by
 * the dominance relation." Reverse postorder is such a sequence. What is
 * live into a block was defined in a block that dominates it, so its
 * colour is already known and the registers in use on the way in can be
 * read straight off the live-in set. */
static void ra_colr(void)
{
    uint32_t ri, i, j, w, f;

    for (ri = 0; ri < R.nrpo; ri++) {
        uint32_t b = R.rord[ri], n = ra_bn(b);
        const uint32_t *in = ra_lin(b), *out = ra_lout(b);

        for (f = 0; f < RA_NFILE; f++)
            for (j = 0; j < 32u; j++) R.occ[f][j] = RA_NOV;
        for (w = 0; w < R.nw; w++) {
            uint32_t x = in[w];
            for (j = 0; x != 0u && j < 32u; j++, x >>= 1) {
                uint32_t v = w * 32u + j;
                if (!(x & 1u) || R.col[v] == RA_NOC) continue;
                R.occ[R.fil[v]][R.col[v]] = v;
            }
        }

        for (i = 0; i < n; i++) {
            uint32_t ix = ra_bi(b, i), m;
            const bir_inst_t *I;
            if (ix == RA_NOV) continue;
            I = &R.M->insts[ix];
            if (I->op == BIR_PHI || I->op == BIR_PARAM) continue;
            m = ra_nop(I);
            for (j = 0; j < m; j++) {
                uint32_t u;
                if (ra_ref(I, j)) continue;
                u = ra_vid(bir_oper(R.M, I, j));
                if (u != RA_NOV) R.cnt[u]++;
            }
        }

        if (b == R.pre && R.kern) { ra_aloc(R.tid); ra_aloc(R.ntid); }

        /* The result is given its register while the operands still hold
         * theirs, so the two never share one. An emitter that writes a
         * result before it has finished reading stays correct that way. */
        for (i = 0; i < n; i++) {
            uint32_t ix = ra_bi(b, i), m;
            const bir_inst_t *I;
            if (ix == RA_NOV) continue;
            I = &R.M->insts[ix];
            ra_aloc(ix - R.lo);
            if (I->op == BIR_PHI || I->op == BIR_PARAM) continue;
            m = ra_nop(I);
            for (j = 0; j < m; j++) {
                uint32_t u;
                if (ra_ref(I, j)) continue;
                u = ra_vid(bir_oper(R.M, I, j));
                if (u == RA_NOV) continue;
                if (R.cnt[u] > 0u) R.cnt[u]--;
                if (R.cnt[u] == 0u && !ra_bts(out, u)) ra_free(u);
            }
        }
    }
}

/* ---- Entry ---- */

static uint8_t ra_home(uint32_t v)
{
    if (R.fil[v] == RA_NOC || R.col[v] == RA_NOC || (R.flg[v] & VF_SPIL)) return 0;
    return (uint8_t)(RA_HREG | (R.fil[v] == RA_FLT ? RA_HXMM : 0u) | R.col[v]);
}

int cpu_ra(const bir_module_t *M, const bir_func_t *F, const ra_tgt_t *T,
           uint8_t *home, uint32_t *hst, uint32_t hcap, ra_res_t *res)
{
    uint32_t b, lo = 0xFFFFFFFFu, hi = 0, i, v, span, nh = 0;

    memset(res, 0, sizeof *res);
    if (F->num_blocks == 0u || F->num_blocks > RA_MAXB) return 0;
    if (F->first_block + F->num_blocks > M->num_blocks) return 0;
    for (b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        if (B->num_insts == 0u) continue;
        if (B->first_inst + B->num_insts > M->num_insts) return 0;
        if (B->first_inst < lo) lo = B->first_inst;
        if (B->first_inst + B->num_insts > hi) hi = B->first_inst + B->num_insts;
    }
    if (hi <= lo) return 0;
    span = hi - lo;
    if (span + 2u > RA_MAXV) return 0;

    R.M = M; R.F = F; R.T = T;
    R.kern = (F->cuda_flags & CUDA_GLOBAL) != 0;
    R.lo = lo;
    R.nv = span + 2u;
    R.nw = (R.nv + 31u) / 32u;
    R.nb = F->num_blocks;
    R.pre = R.nb;
    R.cont = R.nb + 1u;
    R.tb = R.nb + (R.kern ? 2u : 1u);
    R.tid = span;
    R.ntid = span + 1u;
    if ((uint64_t)2u * R.tb * R.nw > RA_POOL) return 0;

    memset(R.fil, RA_NOC, R.nv);
    memset(R.col, RA_NOC, R.nv);
    memset(R.flg, 0, R.nv);
    memset(R.cost, 0, R.nv * sizeof R.cost[0]);
    memset(R.nuse, 0, R.nv * sizeof R.nuse[0]);
    memset(R.cnt, 0, R.nv * sizeof R.cnt[0]);
    memset(R.hint, 0xFF, R.nv * sizeof R.hint[0]);
    memset(R.dblk, 0xFF, R.nv * sizeof R.dblk[0]);
    memset(R.used, 0, sizeof R.used);

    if (!ra_cfg()) return 0;
    ra_rpo();
    ra_dom();
    ra_loop();
    ra_clas();

    /* More to hoist than the emitter has room to remember, so hoist
     * nothing and let it all be worked out in place. */
    for (i = 0; i < R.npre; i++)
        if (M->insts[R.prel[i]].op != BIR_PARAM) nh++;
    if (nh > hcap) {
        uint32_t k = 0;
        for (i = 0; i < R.npre; i++) {
            uint32_t ix = R.prel[i], id = ix - R.lo;
            if (M->insts[ix].op == BIR_PARAM) { R.prel[k++] = ix; continue; }
            R.flg[id] &= (uint8_t)~VF_PRE;
        }
        R.npre = k;
        for (b = 0; b < R.nb; b++) {
            const bir_block_t *B = &M->blocks[F->first_block + b];
            for (i = 0; i < B->num_insts; i++)
                if (M->insts[B->first_inst + i].op != BIR_PARAM)
                    R.dblk[B->first_inst + i - R.lo] = (uint16_t)b;
        }
        nh = 0;
    }

    ra_live();
    ra_xcal();
    ra_colr();

    nh = 0;
    for (i = 0; i < R.npre; i++)
        if (M->insts[R.prel[i]].op != BIR_PARAM) hst[nh++] = R.prel[i];
    for (v = 0; v < span; v++) {
        uint32_t ix = lo + v;
        const bir_inst_t *I = &M->insts[ix];
        uint8_t h = ra_home(v);
        if (R.dblk[v] == RA_NOB) continue;
        if (R.kern && I->op == BIR_THREAD_ID) h = ra_home(R.tid);
        if (R.kern && I->op == BIR_BLOCK_DIM) h = ra_home(R.ntid);
        if ((R.flg[v] & VF_PRE) && I->op != BIR_PARAM) h |= RA_HOIST;
        home[ix] = h;
        if (h & RA_HREG) res->nreg++; else if (R.fil[v] != RA_NOC && R.nuse[v]) res->nspl++;
    }
    res->tid = ra_home(R.tid);
    res->ntid = ra_home(R.ntid);
    res->nhst = nh;
    for (i = 0; i < RA_NFILE; i++) res->used[i] = R.used[i];
    return 1;
}
