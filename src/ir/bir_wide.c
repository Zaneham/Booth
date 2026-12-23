/* Splits every i64 value into a low and a high i32, for targets whose
 * registers are 32 bits wide. The same job as LLVM's integer type
 * legaliser (LegalizeIntegerTypes.cpp) and GCC's lower-subreg pass.
 * The add, subtract and shift sequences follow Warren, Hacker's Delight,
 * 2nd ed., chapter 2, double-length add/subtract and double-length shifts. */

#include "bir_wide.h"
#include <stdlib.h>
#include <string.h>

enum { WD_PLN, WD_RES, WD_BIN, WD_SHF, WD_SEL, WD_PHI, WD_EXT, WD_TRN,
       WD_CMP, WD_LD, WD_ST, WD_GEP };

typedef struct {
    bir_module_t *M;
    bir_inst_t   *out;
    uint32_t     *oln;
    uint32_t     *lo, *hi, *pos;
    uint32_t      n, cur, cap, line;
    uint32_t      tv, t1, t32, t64;
    uint32_t      z0, k1, k31, k32, w32;
    int           dry, bad, chg, ix;
} wd_t;

static int wd_iw(const bir_module_t *M, uint32_t ty)
{
    if (ty >= M->num_types || M->types[ty].kind != BIR_TYPE_INT) return 0;
    return M->types[ty].width;
}

static uint32_t wd_vty(const wd_t *W, uint32_t v)
{
    const bir_module_t *M = W->M;
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    if (BIR_VAL_IS_CONST(v)) {
        uint32_t c = BIR_VAL_INDEX(v);
        return c < M->num_consts ? M->consts[c].type : BIR_VAL_NONE;
    }
    return v < W->n ? M->insts[v].type : BIR_VAL_NONE;
}

static int wd_wv(const wd_t *W, uint32_t v)
{
    return wd_iw(W->M, wd_vty(W, v)) == 64;
}

static uint32_t wd_half(wd_t *W, uint32_t v, int top)
{
    bir_module_t *M = W->M;
    uint32_t r;
    if (v == BIR_VAL_NONE) return v;
    if (BIR_VAL_IS_CONST(v)) {
        uint32_t c = BIR_VAL_INDEX(v);
        uint64_t x;
        if (c >= M->num_consts || wd_iw(M, M->consts[c].type) != 64) return v;
        x = M->consts[c].kind == BIR_CONST_INT ? (uint64_t)M->consts[c].d.ival : 0u;
        if (top) x >>= 32;
        return BIR_MAKE_CONST(bir_const_int(M, W->t32, (int64_t)(int32_t)(uint32_t)x));
    }
    if (v >= W->n) return v;
    if (W->lo == NULL) return BIR_VAL_NONE;
    r = top ? W->hi[v] : W->lo[v];
    if (r == BIR_VAL_NONE && !W->dry) W->bad = 1;
    return r;
}

static uint32_t wd_put(wd_t *W, const bir_inst_t *I)
{
    uint32_t at = W->cur++;
    if (W->dry) return at;
    if (at >= W->cap) { W->bad = 1; return at; }
    W->out[at] = *I;
    W->oln[at] = W->line;
    return at;
}

static uint32_t wd_em(wd_t *W, int op, int sub, uint32_t ty, int n,
                      uint32_t a, uint32_t b, uint32_t c)
{
    bir_inst_t I;
    memset(&I, 0, sizeof I);
    I.op = (uint16_t)op;
    I.subop = (uint8_t)sub;
    I.num_operands = (uint8_t)n;
    I.type = ty;
    I.operands[0] = a;
    I.operands[1] = b;
    I.operands[2] = c;
    return wd_put(W, &I);
}

static void wd_set(wd_t *W, uint32_t i, uint32_t l, uint32_t h)
{
    if (!W->dry || W->lo == NULL) return;
    W->lo[i] = l;
    W->hi[i] = h;
}

static uint32_t wd_cnt(const bir_inst_t *I)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW) return I->operands[1];
    return I->num_operands > BIR_OPERANDS_INLINE ? BIR_OPERANDS_INLINE
                                                 : I->num_operands;
}

static uint32_t *wd_slot(bir_module_t *M, bir_inst_t *I, uint32_t j)
{
    if (I->num_operands != BIR_OPERANDS_OVERFLOW) return &I->operands[j];
    if (I->operands[0] >= BIR_MAX_EXTRA_OPS
        || j >= BIR_MAX_EXTRA_OPS - I->operands[0]) return NULL;
    return &M->extra_operands[I->operands[0] + j];
}

static int wd_isv(const bir_inst_t *I, uint32_t j)
{
    switch (I->op) {
    case BIR_BR:         return 0;
    case BIR_BR_COND:
    case BIR_SWITCH:     return j == 0;
    case BIR_PHI:        return (j & 1u) != 0;
    case BIR_GLOBAL_REF:
    case BIR_FNREF:
    case BIR_CALL:       return j != 0;
    default:             return 1;
    }
}

static int wd_anyw(wd_t *W, bir_inst_t *I, int all)
{
    uint32_t n = wd_cnt(I), any = 0, every = 1;
    if (n > BIR_MAX_EXTRA_OPS) return 0;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t *p;
        if (!wd_isv(I, j)) continue;
        p = wd_slot(W->M, I, j);
        if (p != NULL && wd_wv(W, *p)) any = 1; else every = 0;
    }
    return all ? (int)every : (int)any;
}

int bir_wtch(const bir_module_t *M, uint32_t i)
{
    wd_t W;
    bir_inst_t C;

    if (M == NULL || i >= M->num_insts) return 0;
    memset(&W, 0, sizeof W);
    W.M = (bir_module_t *)(uintptr_t)M;
    W.n = M->num_insts;
    C = M->insts[i];
    return wd_iw(M, C.type) == 64 || wd_anyw(&W, &C, 0);
}

static int wd_isp(const wd_t *W, uint32_t v)
{
    uint32_t ty = wd_vty(W, v);
    if (BIR_VAL_IS_CONST(v) || ty >= W->M->num_types) return 0;
    return W->M->types[ty].kind == BIR_TYPE_PTR;
}

static int wd_kind(wd_t *W, bir_inst_t *I)
{
    const bir_module_t *M = W->M;
    int rw = wd_iw(M, I->type) == 64;
    int n = I->num_operands;
    uint32_t a = I->operands[0], b = I->operands[1], c = I->operands[2];
    int w;

    switch (I->op) {
    case BIR_ADD: case BIR_SUB: case BIR_MUL:
    case BIR_AND: case BIR_OR:  case BIR_XOR:
        if (rw && n == 2 && wd_wv(W, a) && wd_wv(W, b)) return WD_BIN;
        break;
    case BIR_SHL: case BIR_LSHR: case BIR_ASHR:
        w = wd_iw(M, wd_vty(W, b));
        if (rw && n == 2 && wd_wv(W, a) && (w == 32 || w == 64)) return WD_SHF;
        break;
    case BIR_SELECT:
        if (rw && n == 3 && wd_wv(W, b) && wd_wv(W, c)) return WD_SEL;
        break;
    case BIR_PHI:
        if (rw) return WD_PHI;
        break;
    case BIR_ZEXT: case BIR_SEXT:
        w = wd_iw(M, wd_vty(W, a));
        if (rw && n == 1 && w >= 1 && w <= 32) return WD_EXT;
        break;
    case BIR_TRUNC:
        w = wd_iw(M, I->type);
        if (n == 1 && wd_wv(W, a) && w >= 1 && w <= 32) return WD_TRN;
        break;
    case BIR_ICMP:
        if (n == 2 && wd_wv(W, a) && wd_wv(W, b) && I->subop <= BIR_ICMP_UGE)
            return WD_CMP;
        break;
    case BIR_LOAD:
        if (rw && n == 1 && wd_isp(W, a)) return WD_LD;
        break;
    case BIR_STORE:
        if (n == 2 && wd_wv(W, a) && wd_isp(W, b)) return WD_ST;
        break;
    case BIR_GEP:
        if (W->ix && wd_anyw(W, I, 0)) return WD_GEP;
        break;
    default:
        break;
    }
    return (rw || wd_anyw(W, I, 0)) ? WD_RES : WD_PLN;
}

static int wd_ali(wd_t *W, bir_inst_t *I, int k)
{
    if (k == WD_EXT) return wd_iw(W->M, wd_vty(W, I->operands[0])) == 32;
    if (k == WD_TRN) return wd_iw(W->M, I->type) == 32;
    return 0;
}

static void wd_bin(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    uint32_t t = W->t32;
    uint32_t al = wd_half(W, C->operands[0], 0), ah = wd_half(W, C->operands[0], 1);
    uint32_t bl = wd_half(W, C->operands[1], 0), bh = wd_half(W, C->operands[1], 1);
    uint32_t l, h, x, y, z;

    switch (C->op) {
    case BIR_ADD:
        l = wd_em(W, BIR_ADD, 0, t, 2, al, bl, 0);
        x = wd_em(W, BIR_ICMP, BIR_ICMP_ULT, W->t1, 2, l, al, 0);
        y = wd_em(W, BIR_ZEXT, 0, t, 1, x, 0, 0);
        z = wd_em(W, BIR_ADD, 0, t, 2, ah, bh, 0);
        h = wd_em(W, BIR_ADD, 0, t, 2, z, y, 0);
        break;
    case BIR_SUB:
        l = wd_em(W, BIR_SUB, 0, t, 2, al, bl, 0);
        x = wd_em(W, BIR_ICMP, BIR_ICMP_ULT, W->t1, 2, al, bl, 0);
        y = wd_em(W, BIR_ZEXT, 0, t, 1, x, 0, 0);
        z = wd_em(W, BIR_SUB, 0, t, 2, ah, bh, 0);
        h = wd_em(W, BIR_SUB, 0, t, 2, z, y, 0);
        break;
    case BIR_MUL:
        l = wd_em(W, BIR_MUL, 0, t, 2, al, bl, 0);
        x = wd_em(W, BIR_UMULHI, 0, t, 2, al, bl, 0);
        y = wd_em(W, BIR_MUL, 0, t, 2, al, bh, 0);
        z = wd_em(W, BIR_MUL, 0, t, 2, ah, bl, 0);
        x = wd_em(W, BIR_ADD, 0, t, 2, x, y, 0);
        h = wd_em(W, BIR_ADD, 0, t, 2, x, z, 0);
        break;
    default:
        l = wd_em(W, C->op, 0, t, 2, al, bl, 0);
        h = wd_em(W, C->op, 0, t, 2, ah, bh, 0);
        break;
    }
    wd_set(W, i, l, h);
}

static void wd_shf(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    uint32_t t = W->t32;
    uint32_t al = wd_half(W, C->operands[0], 0), ah = wd_half(W, C->operands[0], 1);
    uint32_t n = wd_half(W, C->operands[1], 0);
    uint32_t m, big, p, q, r, s, l, h, fill;

    m   = wd_em(W, BIR_AND, 0, t, 2, n, W->k31, 0);
    s   = wd_em(W, BIR_AND, 0, t, 2, n, W->k32, 0);
    big = wd_em(W, BIR_ICMP, BIR_ICMP_NE, W->t1, 2, s, W->z0, 0);
    s   = wd_em(W, BIR_XOR, 0, t, 2, m, W->k31, 0);

    if (C->op == BIR_SHL) {
        p = wd_em(W, BIR_SHL, 0, t, 2, al, m, 0);
        q = wd_em(W, BIR_SHL, 0, t, 2, ah, m, 0);
        r = wd_em(W, BIR_LSHR, 0, t, 2, al, W->k1, 0);
        r = wd_em(W, BIR_LSHR, 0, t, 2, r, s, 0);
        q = wd_em(W, BIR_OR, 0, t, 2, q, r, 0);
        l = wd_em(W, BIR_SELECT, 0, t, 3, big, W->z0, p);
        h = wd_em(W, BIR_SELECT, 0, t, 3, big, p, q);
        wd_set(W, i, l, h);
        return;
    }
    p = wd_em(W, C->op, 0, t, 2, ah, m, 0);
    q = wd_em(W, BIR_LSHR, 0, t, 2, al, m, 0);
    r = wd_em(W, BIR_SHL, 0, t, 2, ah, W->k1, 0);
    r = wd_em(W, BIR_SHL, 0, t, 2, r, s, 0);
    q = wd_em(W, BIR_OR, 0, t, 2, q, r, 0);
    fill = W->z0;
    if (C->op == BIR_ASHR) fill = wd_em(W, BIR_ASHR, 0, t, 2, ah, W->k31, 0);
    h = wd_em(W, BIR_SELECT, 0, t, 3, big, fill, p);
    l = wd_em(W, BIR_SELECT, 0, t, 3, big, p, q);
    wd_set(W, i, l, h);
}

static void wd_cmp(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    static const uint8_t ulo[10] = {
        0, 0, BIR_ICMP_ULT, BIR_ICMP_ULE, BIR_ICMP_UGT, BIR_ICMP_UGE,
        BIR_ICMP_ULT, BIR_ICMP_ULE, BIR_ICMP_UGT, BIR_ICMP_UGE };
    static const uint8_t shi[10] = {
        0, 0, BIR_ICMP_SLT, BIR_ICMP_SLT, BIR_ICMP_SGT, BIR_ICMP_SGT,
        BIR_ICMP_ULT, BIR_ICMP_ULT, BIR_ICMP_UGT, BIR_ICMP_UGT };
    uint32_t t = W->t32;
    uint32_t al = wd_half(W, C->operands[0], 0), ah = wd_half(W, C->operands[0], 1);
    uint32_t bl = wd_half(W, C->operands[1], 0), bh = wd_half(W, C->operands[1], 1);
    uint32_t x, y, e, r;

    if (C->subop == BIR_ICMP_EQ || C->subop == BIR_ICMP_NE) {
        x = wd_em(W, BIR_XOR, 0, t, 2, al, bl, 0);
        y = wd_em(W, BIR_XOR, 0, t, 2, ah, bh, 0);
        x = wd_em(W, BIR_OR, 0, t, 2, x, y, 0);
        r = wd_em(W, BIR_ICMP, C->subop, W->t1, 2, x, W->z0, 0);
    } else {
        e = wd_em(W, BIR_ICMP, BIR_ICMP_EQ, W->t1, 2, ah, bh, 0);
        x = wd_em(W, BIR_ICMP, ulo[C->subop], W->t1, 2, al, bl, 0);
        y = wd_em(W, BIR_ICMP, shi[C->subop], W->t1, 2, ah, bh, 0);
        r = wd_em(W, BIR_SELECT, 0, W->t1, 3, e, x, y);
    }
    wd_set(W, i, r, BIR_VAL_NONE);
}

static void wd_ext(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    uint32_t t = W->t32, l, h;
    int thin = wd_iw(W->M, wd_vty(W, C->operands[0])) < 32;

    if (thin) l = wd_em(W, C->op, 0, t, 1, wd_half(W, C->operands[0], 0), 0, 0);
    else      l = W->dry ? BIR_VAL_NONE : W->lo[i];
    h = W->z0;
    if (C->op == BIR_SEXT) h = wd_em(W, BIR_ASHR, 0, t, 2, l, W->k31, 0);
    wd_set(W, i, l, h);
}

static void wd_mem(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    bir_module_t *M = W->M;
    int st = C->op == BIR_STORE;
    uint32_t ptr = C->operands[st ? 1 : 0];
    uint32_t pty = wd_vty(W, ptr);
    uint32_t pt = bir_type_ptr(M, W->t32, M->types[pty].addrspace);
    uint32_t p, q, l = BIR_VAL_NONE, h = BIR_VAL_NONE;

    p = wd_em(W, BIR_BITCAST, 0, pt, 1, wd_half(W, ptr, 0), 0, 0);
    if (st) (void)wd_em(W, BIR_STORE, C->subop, W->tv, 2, wd_half(W, C->operands[0], 0), p, 0);
    else    l = wd_em(W, BIR_LOAD, C->subop, W->t32, 1, p, 0, 0);
    q = wd_em(W, BIR_GEP, 0, pt, 2, p, W->k1, 0);
    if (st) (void)wd_em(W, BIR_STORE, C->subop, W->tv, 2, wd_half(W, C->operands[0], 1), q, 0);
    else    h = wd_em(W, BIR_LOAD, C->subop, W->t32, 1, q, 0, 0);
    wd_set(W, i, l, h);
}

static void wd_phi(wd_t *W, uint32_t i, const bir_inst_t *C)
{
    bir_module_t *M = W->M;
    bir_inst_t L = *C, H = *C;
    uint32_t n = wd_cnt(C), l, h;

    L.type = H.type = W->t32;
    if (C->num_operands == BIR_OPERANDS_OVERFLOW) {
        uint32_t s = C->operands[0], d = M->num_extra_ops;
        if (s >= BIR_MAX_EXTRA_OPS || n > BIR_MAX_EXTRA_OPS - s
            || n > BIR_MAX_EXTRA_OPS - d) {
            bir_pfull(M, BIR_P_EXTRAOPS);
            W->bad = 1;
            n = 0;
        }
        if (!W->dry && n > 0) {
            for (uint32_t j = 0; j < n; j++) {
                uint32_t v = M->extra_operands[s + j];
                M->extra_operands[d + j] = (j & 1u) ? wd_half(W, v, 1) : v;
                M->extra_operands[s + j] = (j & 1u) ? wd_half(W, v, 0) : v;
            }
            M->num_extra_ops += n;
            H.operands[0] = d;
        }
    } else {
        for (uint32_t j = 1; j < n; j += 2) {
            L.operands[j] = wd_half(W, C->operands[j], 0);
            H.operands[j] = wd_half(W, C->operands[j], 1);
        }
    }
    l = wd_put(W, &L);
    h = wd_put(W, &H);
    wd_set(W, i, l, h);
}

static uint32_t wd_join(wd_t *W, uint32_t v)
{
    uint32_t a, b;
    if (BIR_VAL_IS_CONST(v)) return v;
    a = wd_em(W, BIR_ZEXT, 0, W->t64, 1, wd_half(W, v, 0), 0, 0);
    b = wd_em(W, BIR_ZEXT, 0, W->t64, 1, wd_half(W, v, 1), 0, 0);
    b = wd_em(W, BIR_SHL, 0, W->t64, 2, b, W->w32, 0);
    return wd_em(W, BIR_OR, 0, W->t64, 2, a, b, 0);
}

static void wd_rest(wd_t *W, uint32_t i, bir_inst_t *C, int res)
{
    uint32_t n = wd_cnt(C), r, l, h, x;

    if (n > BIR_MAX_EXTRA_OPS) n = 0;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t *p, v;
        if (!wd_isv(C, j)) continue;
        p = wd_slot(W->M, C, j);
        if (p == NULL) continue;
        v = (res && wd_wv(W, *p)) ? wd_join(W, *p) : wd_half(W, *p, 0);
        if (!W->dry) *p = v;
    }
    r = wd_put(W, C);
    if (wd_iw(W->M, C->type) != 64) { wd_set(W, i, r, BIR_VAL_NONE); return; }
    l = wd_em(W, BIR_TRUNC, 0, W->t32, 1, r, 0, 0);
    x = wd_em(W, BIR_LSHR, 0, W->t64, 2, r, W->w32, 0);
    h = wd_em(W, BIR_TRUNC, 0, W->t32, 1, x, 0, 0);
    wd_set(W, i, l, h);
}

static void wd_exp(wd_t *W, uint32_t i)
{
    bir_module_t *M = W->M;
    bir_inst_t C = M->insts[i];
    int k = wd_kind(W, &C);
    uint32_t l;

    W->line = M->inst_lines[i];
    if (k != WD_PLN) W->chg = 1;
    switch (k) {
    case WD_BIN: wd_bin(W, i, &C); break;
    case WD_SHF: wd_shf(W, i, &C); break;
    case WD_CMP: wd_cmp(W, i, &C); break;
    case WD_EXT: wd_ext(W, i, &C); break;
    case WD_LD:
    case WD_ST:  wd_mem(W, i, &C); break;
    case WD_PHI: wd_phi(W, i, &C); break;
    case WD_SEL:
        l = wd_em(W, BIR_SELECT, 0, W->t32, 3, wd_half(W, C.operands[0], 0),
                  wd_half(W, C.operands[1], 0), wd_half(W, C.operands[2], 0));
        wd_set(W, i, l, wd_em(W, BIR_SELECT, 0, W->t32, 3,
                              wd_half(W, C.operands[0], 0),
                              wd_half(W, C.operands[1], 1),
                              wd_half(W, C.operands[2], 1)));
        break;
    case WD_TRN:
        if (wd_iw(M, C.type) == 32) { wd_set(W, i, BIR_VAL_NONE, BIR_VAL_NONE); break; }
        wd_set(W, i, wd_em(W, BIR_TRUNC, 0, C.type, 1,
                           wd_half(W, C.operands[0], 0), 0, 0), BIR_VAL_NONE);
        break;
    default:
        wd_rest(W, i, &C, k == WD_RES);
        break;
    }
}

static int wd_alis(wd_t *W)
{
    bir_module_t *M = W->M;
    uint32_t left = 1;

    for (int r = 0; r < 16 && left > 0; r++) {
        left = 0;
        for (uint32_t i = 0; i < W->n; i++) {
            bir_inst_t *I = &M->insts[i];
            uint32_t s;
            if (W->lo[i] != BIR_VAL_NONE) continue;
            if (!wd_ali(W, I, wd_kind(W, I))) continue;
            s = wd_half(W, I->operands[0], 0);
            if (s == BIR_VAL_NONE) { left++; continue; }
            W->lo[i] = s;
        }
    }
    return left == 0;
}

static void wd_done(wd_t *W, uint32_t tot)
{
    bir_module_t *M = W->M;

    for (uint32_t b = 0; b < M->num_blocks; b++) {
        bir_block_t *B = &M->blocks[b];
        uint32_t f = B->first_inst, e;
        if (f > W->n || B->num_insts > W->n - f) continue;
        e = f + B->num_insts;
        B->first_inst = W->pos[f];
        B->num_insts = W->pos[e] - W->pos[f];
    }
    for (uint32_t f = 0; f < M->num_funcs; f++) {
        bir_func_t *F = &M->funcs[f];
        uint32_t sum = 0;
        if (F->first_block >= M->num_blocks) continue;
        for (uint32_t b = 0; b < F->num_blocks
             && F->first_block + b < M->num_blocks; b++)
            sum += M->blocks[F->first_block + b].num_insts;
        F->total_insts = sum;
    }
    memcpy(M->insts, W->out, (size_t)tot * sizeof(bir_inst_t));
    memcpy(M->inst_lines, W->oln, (size_t)tot * sizeof(uint32_t));
    M->num_insts = tot;
}

static void wd_init(wd_t *W, bir_module_t *M)
{
    memset(W, 0, sizeof *W);
    W->M   = M;
    W->n   = M->num_insts;
    W->tv  = bir_type_void(M);
    W->t1  = bir_type_int(M, 1);
    W->t32 = bir_type_int(M, 32);
    W->t64 = bir_type_int(M, 64);
    W->z0  = BIR_MAKE_CONST(bir_const_int(M, W->t32, 0));
    W->k1  = BIR_MAKE_CONST(bir_const_int(M, W->t32, 1));
    W->k31 = BIR_MAKE_CONST(bir_const_int(M, W->t32, 31));
    W->k32 = BIR_MAKE_CONST(bir_const_int(M, W->t32, 32));
    W->w32 = BIR_MAKE_CONST(bir_const_int(M, W->t64, 32));
}

static uint32_t wd_walk(wd_t *W, int dry)
{
    W->dry = dry;
    W->cur = 0;
    for (uint32_t i = 0; i < W->n; i++) {
        if (dry) { if (W->pos != NULL) W->pos[i] = W->cur; }
        else if (W->cur != W->pos[i]) W->bad = 1;
        wd_exp(W, i);
    }
    if (dry && W->pos != NULL) W->pos[W->n] = W->cur;
    return W->cur;
}

static int wd_body(wd_t *W, uint32_t tot)
{
    for (uint32_t i = 0; i <= W->n; i++) W->lo[i] = W->hi[i] = BIR_VAL_NONE;
    if (wd_walk(W, 1) != tot || W->bad || !wd_alis(W)) return BC_ERR_VERIFY;
    W->cap = tot;
    if (wd_walk(W, 0) != tot || W->bad) return BC_ERR_VERIFY;
    wd_done(W, tot);
    return bir_vchk(W->M);
}

int bir_wide(bir_module_t *M, int ix32)
{
    wd_t W;
    uint32_t tot, *buf;
    size_t n1;
    int rc;

    if (M == NULL || M->num_insts == 0) return BC_OK;
    wd_init(&W, M);
    W.ix = ix32;
    tot = wd_walk(&W, 1);
    if (!W.chg) return BC_OK;
    if (tot > BIR_MAX_INSTS) { bir_pfull(M, BIR_P_INSTS); return BC_ERR_OVERFLOW; }

    n1 = (size_t)W.n + 1;
    buf = malloc((3 * n1 + (size_t)tot * 9) * sizeof(uint32_t));
    if (buf == NULL) return BC_ERR_OVERFLOW;
    W.lo  = buf;
    W.hi  = buf + n1;
    W.pos = buf + 2 * n1;
    W.oln = buf + 3 * n1;
    W.out = (bir_inst_t *)(void *)(buf + 3 * n1 + tot);
    rc = wd_body(&W, tot);
    free(buf);
    return rc;
}
