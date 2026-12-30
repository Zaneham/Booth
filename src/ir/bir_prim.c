/* Primitives, and a plain version of each for a backend that
 * hasn't got its own. */

#include "bir_prim.h"
#include "bir_insert.h"
#include <string.h>

/* per TAL Reference Manual 526371-001, chapter 14, page 14-44 */
/* Divide keeps its own opcodes so constant folding still sees it. */
const bir_prow_t bir_ptab[BIR_PT_NROW] = {
    { "udiv32", BIR_UDIV, 0,            2, 0, 1, 32, BIR_PC_DIV   },
    { "sdiv32", BIR_SDIV, 0,            2, 0, 1, 32, BIR_PC_DIV   },
    { "urem32", BIR_UREM, 0,            2, 0, 1, 32, BIR_PC_DIV   },
    { "srem32", BIR_SREM, 0,            2, 0, 1, 32, BIR_PC_DIV   },
    { "tanh",   BIR_PRIM, BIR_PN_TANH,  1, 0, 1, 32, BIR_PC_TANH  },
    { "pow",    BIR_PRIM, BIR_PN_POW,   2, 0, 1, 32, BIR_PC_POW   },
    { "expm1",  BIR_PRIM, BIR_PN_EXPM1, 1, 0, 1, 32, BIR_PC_EXPM1 },
    { "log1p",  BIR_PRIM, BIR_PN_LOG1P, 1, 0, 1, 32, BIR_PC_LOG1P },
    { "mld",    BIR_PRIM, BIR_PN_MLD,   3, 1, 0,  0, BIR_PC_MLD   },
    { "mst",    BIR_PRIM, BIR_PN_MST,   3, 1, 0,  0, BIR_PC_MST   },
};

#define PM_NONE BIR_VAL_NONE
#define PM_MAXN 512u

typedef struct {
    bir_module_t *M;
    uint32_t      at, k, line;
    uint32_t      t32, t1, tf, z0, k1, k31;
    int           dry;
} pm_t;

uint32_t bir_pclm(const char *name)
{
    if (name == NULL) return 0u;
    if (strcmp(name, "div") == 0) return BIR_PC_DIV;
    for (int k = 0; k < BIR_PT_NROW; k++)
        if (strcmp(bir_ptab[k].name, name) == 0) return bir_ptab[k].clm;
    return 0u;
}

static const bir_prow_t *pm_byn(unsigned num)
{
    for (int k = 0; k < BIR_PT_NROW; k++)
        if (bir_ptab[k].op == BIR_PRIM && bir_ptab[k].num == num)
            return &bir_ptab[k];
    return NULL;
}

const char *bir_pnam(unsigned num)
{
    const bir_prow_t *R = pm_byn(num);
    return R != NULL ? R->name : "?";
}

int bir_pnum(const char *name)
{
    if (name == NULL) return -1;
    for (int k = 0; k < BIR_PT_NROW; k++)
        if (bir_ptab[k].op == BIR_PRIM && strcmp(bir_ptab[k].name, name) == 0)
            return bir_ptab[k].num;
    return -1;
}

int bir_parg(unsigned num)
{
    const bir_prow_t *R = pm_byn(num);
    return R != NULL ? R->narg : 0;
}

int bir_ppur(const bir_inst_t *I)
{
    const bir_prow_t *R;
    if (I == NULL) return 0;
    if (I->op != BIR_PRIM) return 1;
    R = pm_byn(I->subop);
    return R != NULL && R->pure;
}

static uint32_t pm_k(pm_t *P, int64_t v)
{
    if (P->dry) return PM_NONE;
    return BIR_MAKE_CONST(bir_const_int(P->M, P->t32, v));
}

static uint32_t pm_em(pm_t *P, int op, int sub, uint32_t ty,
                      uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t i = P->at + P->k++;
    bir_inst_t I;
    if (P->dry) return PM_NONE;
    memset(&I, 0, sizeof I);
    I.op = (uint16_t)op;
    I.subop = (uint8_t)sub;
    I.num_operands = (uint8_t)(c != PM_NONE ? 3 : b != PM_NONE ? 2 : 1);
    I.type = ty;
    I.operands[0] = a;
    I.operands[1] = b;
    I.operands[2] = c;
    P->M->insts[i] = I;
    P->M->inst_lines[i] = P->line;
    return BIR_MAKE_VAL(i);
}

static uint32_t pm_bin(pm_t *P, int op, uint32_t a, uint32_t b)
{
    return pm_em(P, op, 0, P->t32, a, b, PM_NONE);
}

/* per PowerPC Compiler Writer's Guide, chapter 3, page 64 */
static void pm_step(pm_t *P, uint32_t ua, uint32_t ub, uint32_t i,
                    uint32_t *q, uint32_t *r)
{
    uint32_t s, c, g, t, m;
    s = i != 0u ? pm_bin(P, BIR_LSHR, ua, pm_k(P, (int64_t)i)) : ua;
    s = pm_bin(P, BIR_AND, s, P->k1);
    c = pm_bin(P, BIR_LSHR, *r, P->k31);
    *r = pm_bin(P, BIR_SHL, *r, P->k1);
    *r = pm_bin(P, BIR_OR, *r, s);
    g = pm_em(P, BIR_ICMP, BIR_ICMP_UGE, P->t1, *r, ub, PM_NONE);
    g = pm_em(P, BIR_ZEXT, 0, P->t32, g, PM_NONE, PM_NONE);
    t = pm_bin(P, BIR_OR, c, g);
    m = pm_bin(P, BIR_SUB, P->z0, t);
    m = pm_bin(P, BIR_AND, ub, m);
    *r = pm_bin(P, BIR_SUB, *r, m);
    *q = pm_bin(P, BIR_SHL, *q, P->k1);
    *q = pm_bin(P, BIR_OR, *q, t);
}

static uint32_t pm_abs(pm_t *P, uint32_t v, uint32_t s)
{
    return pm_bin(P, BIR_SUB, pm_bin(P, BIR_XOR, v, s), s);
}

static void pm_body(pm_t *P, int op, uint32_t a, uint32_t b)
{
    int sg = (op == BIR_SDIV || op == BIR_SREM);
    int rm = (op == BIR_UREM || op == BIR_SREM);
    uint32_t sa = PM_NONE, fx = PM_NONE, q = P->z0, r = P->z0, z, v;
    if (sg) {
        uint32_t sb;
        sa = pm_bin(P, BIR_SUB, P->z0, pm_bin(P, BIR_LSHR, a, P->k31));
        sb = pm_bin(P, BIR_SUB, P->z0, pm_bin(P, BIR_LSHR, b, P->k31));
        a = pm_abs(P, a, sa);
        b = pm_abs(P, b, sb);
        fx = rm ? sa : pm_bin(P, BIR_XOR, sa, sb);
    }
    for (uint32_t i = 32u; i-- > 0u; )
        pm_step(P, a, b, i, &q, &r);
    z = pm_em(P, BIR_ICMP, BIR_ICMP_EQ, P->t1, b, P->z0, PM_NONE);
    v = pm_em(P, BIR_SELECT, 0, P->t32, z, P->z0, rm ? r : q);
    if (sg) (void)pm_abs(P, v, fx);
}

static uint32_t pm_kf(pm_t *P, double v)
{
    if (P->dry) return PM_NONE;
    return BIR_MAKE_CONST(bir_const_float(P->M, P->tf, v));
}

static uint32_t pm_f1(pm_t *P, int op, uint32_t a)
{
    return pm_em(P, op, 0, P->tf, a, PM_NONE, PM_NONE);
}

static uint32_t pm_fb(pm_t *P, int op, uint32_t a, uint32_t b)
{
    return pm_em(P, op, 0, P->tf, a, b, PM_NONE);
}

static uint32_t pm_pick(pm_t *P, int pred, uint32_t a, uint32_t b,
                        uint32_t t, uint32_t f)
{
    uint32_t c = pm_em(P, BIR_FCMP, pred, P->t1, a, b, PM_NONE);
    return pm_em(P, BIR_SELECT, 0, P->tf, c, t, f);
}

static uint32_t pm_exp(pm_t *P, uint32_t x)
{
    return pm_f1(P, BIR_EXP2, pm_fb(P, BIR_FMUL, x, pm_kf(P, 1.4426950408889634)));
}

static uint32_t pm_log(pm_t *P, uint32_t x)
{
    return pm_fb(P, BIR_FMUL, pm_f1(P, BIR_LOG2, x), pm_kf(P, 0.6931471805599453));
}

/* I gottah confirm my sources on this one :-) */
static uint32_t pm_l1p(pm_t *P, uint32_t x)
{
    uint32_t one = pm_kf(P, 1.0);
    uint32_t u = pm_fb(P, BIR_FADD, x, one);
    uint32_t lg = pm_log(P, u);
    uint32_t d = pm_fb(P, BIR_FSUB, u, one);
    uint32_t r = pm_fb(P, BIR_FMUL, lg, x);
    r = pm_fb(P, BIR_FDIV, r, d);
    r = pm_pick(P, BIR_FCMP_OEQ, u, one, x, r);
    return pm_pick(P, BIR_FCMP_OEQ, u, x, lg, r);
}

static uint32_t pm_em1(pm_t *P, uint32_t x)
{
    uint32_t one = pm_kf(P, 1.0);
    uint32_t u = pm_exp(P, x);
    uint32_t um = pm_fb(P, BIR_FSUB, u, one);
    uint32_t lg = pm_log(P, u);
    uint32_t r = pm_fb(P, BIR_FMUL, um, x);
    r = pm_fb(P, BIR_FDIV, r, lg);
    r = pm_pick(P, BIR_FCMP_OEQ, um, pm_kf(P, -1.0), um, r);
    r = pm_pick(P, BIR_FCMP_OEQ, u, one, x, r);
    return pm_pick(P, BIR_FCMP_OEQ, u, um, u, r);
}

static uint32_t pm_tanh(pm_t *P, uint32_t x)
{
    uint32_t z = pm_kf(P, 0.0);
    uint32_t a = pm_f1(P, BIR_FABS, x);
    uint32_t em = pm_em1(P, pm_fb(P, BIR_FMUL, a, pm_kf(P, -2.0)));
    uint32_t n = pm_fb(P, BIR_FSUB, z, em);
    uint32_t d = pm_fb(P, BIR_FADD, em, pm_kf(P, 2.0));
    uint32_t t = pm_fb(P, BIR_FDIV, n, d);
    uint32_t ng = pm_fb(P, BIR_FSUB, z, t);
    uint32_t r = pm_pick(P, BIR_FCMP_OLT, x, z, ng, t);
    return pm_pick(P, BIR_FCMP_OEQ, a, z, x, r);
}

static uint32_t pm_pow(pm_t *P, uint32_t x, uint32_t y)
{
    uint32_t z = pm_kf(P, 0.0), one = pm_kf(P, 1.0);
    uint32_t pn = pm_fb(P, BIR_FMUL, y, pm_f1(P, BIR_LOG2, x));
    uint32_t pa = pm_f1(P, BIR_LOG2, pm_f1(P, BIR_FABS, x));
    uint32_t fy = pm_f1(P, BIR_FLOOR, y);
    uint32_t h = pm_fb(P, BIR_FMUL, y, pm_kf(P, 0.5));
    uint32_t fh = pm_f1(P, BIR_FLOOR, h);
    uint32_t ng, r;
    pn = pm_f1(P, BIR_EXP2, pn);
    pa = pm_f1(P, BIR_EXP2, pm_fb(P, BIR_FMUL, y, pa));
    ng = pm_fb(P, BIR_FSUB, z, pa);
    r = pm_pick(P, BIR_FCMP_ONE, fh, h, ng, pa);
    r = pm_pick(P, BIR_FCMP_OEQ, fy, y, r, pn);
    r = pm_pick(P, BIR_FCMP_OLT, x, z, r, pn);
    r = pm_pick(P, BIR_FCMP_OEQ, y, z, one, r);
    return pm_pick(P, BIR_FCMP_OEQ, x, one, one, r);
}

static void pm_exp1(pm_t *P, int k, uint32_t a, uint32_t b)
{
    const bir_prow_t *R = &bir_ptab[k];
    if (R->op != BIR_PRIM)             pm_body(P, R->op, a, b);
    else if (R->num == BIR_PN_TANH)    (void)pm_tanh(P, a);
    else if (R->num == BIR_PN_POW)     (void)pm_pow(P, a, b);
    else if (R->num == BIR_PN_EXPM1)   (void)pm_em1(P, a);
    else if (R->num == BIR_PN_LOG1P)   (void)pm_l1p(P, a);
}

static uint32_t pm_len(int k)
{
    pm_t P;
    memset(&P, 0, sizeof P);
    P.dry = 1;
    pm_exp1(&P, k, PM_NONE, PM_NONE);
    return P.k;
}

static int pm_row(const bir_module_t *M, const bir_inst_t *I, uint32_t claims,
                  int early)
{
    for (int k = 0; k < BIR_PT_NROW; k++) {
        const bir_prow_t *R = &bir_ptab[k];
        int kind = R->op == BIR_PRIM ? BIR_TYPE_FLOAT : BIR_TYPE_INT;
        if (I->op != R->op || (claims & R->clm) != 0u) continue;
        if (R->early != (early != 0)) continue;
        if (R->op == BIR_PRIM && I->subop != R->num) continue;
        if (R->wid == 0) return k;
        if (I->type >= M->num_types) continue;
        if (M->types[I->type].kind != kind) continue;
        if (M->types[I->type].width != R->wid) continue;
        return k;
    }
    return -1;
}

static int pm_one(pm_t *P, int k, uint32_t b, uint32_t pos, uint32_t n)
{
    static const bir_inst_t pad[PM_MAXN];
    bir_module_t *M = P->M;
    bir_inst_t D;
    uint32_t at;
    if (n < 2u || n - 1u > PM_MAXN) return 0;
    at = bir_insert(M, b, pos, pad, n - 1u);
    if (at == BIR_VAL_NONE) return 0;
    D = M->insts[at + n - 1u];
    P->at = at;
    P->k = 0u;
    P->line = M->inst_lines[at + n - 1u];
    pm_exp1(P, k, D.operands[0], D.operands[1]);
    return P->k == n;
}

static void pm_raw(pm_t *P, int op, uint32_t ty, int n,
                   uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint32_t i = P->at + P->k++;
    bir_inst_t I;
    memset(&I, 0, sizeof I);
    for (int j = 0; j < BIR_OPERANDS_INLINE; j++) I.operands[j] = BIR_VAL_NONE;
    I.op = (uint16_t)op;
    I.num_operands = (uint8_t)n;
    I.type = ty;
    I.operands[0] = a;
    if (n > 1) I.operands[1] = b;
    if (n > 2) I.operands[2] = c;
    if (n > 3) I.operands[3] = d;
    P->M->insts[i] = I;
    P->M->inst_lines[i] = P->line;
}

static void pm_edge(bir_module_t *M, uint32_t from, uint32_t to)
{
    for (uint32_t i = 0; i < M->num_insts; i++) {
        bir_inst_t *I = &M->insts[i];
        if (I->op != BIR_PHI) continue;
        if (I->num_operands == BIR_OPERANDS_OVERFLOW) {
            for (uint32_t j = 0; j < I->operands[1]; j += 2)
                if (M->extra_operands[I->operands[0] + j] == from)
                    M->extra_operands[I->operands[0] + j] = to;
            continue;
        }
        for (uint8_t j = 0; j < I->num_operands && j < BIR_OPERANDS_INLINE; j += 2)
            if (I->operands[j] == from) I->operands[j] = to;
    }
}

static int pm_mask(pm_t *P, int k, uint32_t b, uint32_t pos)
{
    static const bir_inst_t pad[3];
    bir_module_t *M = P->M;
    int ld = (bir_ptab[k].num == BIR_PN_MLD);
    uint32_t np = ld ? 3u : 2u, tv = bir_type_void(M);
    uint32_t n0 = M->blocks[b].num_insts, at, mb, eb;
    bir_inst_t D;
    at = bir_insert(M, b, pos, pad, np);
    if (at == BIR_VAL_NONE) return 0;
    mb = bir_bins(M, b, 2u);
    if (mb == BIR_VAL_NONE) return 0;
    eb = mb + 1u;
    D = M->insts[at + np];
    P->at = at;
    P->k = 0u;
    P->line = M->inst_lines[at + np];
    pm_edge(M, b, eb);
    pm_raw(P, BIR_BR_COND, tv, 4, D.operands[0], mb, eb, eb);
    if (ld) {
        pm_raw(P, BIR_LOAD, D.type, 1, D.operands[1], 0, 0, 0);
        pm_raw(P, BIR_BR, tv, 1, eb, 0, 0, 0);
        pm_raw(P, BIR_PHI, D.type, 4, mb, BIR_MAKE_VAL(at + 1u), b, D.operands[2]);
    } else {
        pm_raw(P, BIR_STORE, tv, 2, D.operands[1], D.operands[2], 0, 0);
        pm_raw(P, BIR_BR, tv, 1, eb, 0, 0, 0);
    }
    M->blocks[b].num_insts = pos + 1u;
    M->blocks[mb].name = bir_add_string(M, ld ? "mask.load" : "mask.store",
                                        ld ? 9u : 10u);
    M->blocks[mb].first_inst = at + 1u;
    M->blocks[mb].num_insts = 2u;
    M->blocks[eb].name = bir_add_string(M, "mask.end", 8u);
    M->blocks[eb].first_inst = at + 3u;
    M->blocks[eb].num_insts = n0 + np - (pos + 3u);
    return 1;
}

int bir_prim(bir_module_t *M, uint32_t claims, int early)

{
    pm_t P;
    int done = 0;
    if (M == NULL) return 0;
    memset(&P, 0, sizeof P);
    P.M = M;
    P.t32 = bir_type_int(M, 32);
    P.t1 = bir_type_int(M, 1);
    P.tf = bir_type_float(M, 32);
    P.z0 = pm_k(&P, 0);
    P.k1 = pm_k(&P, 1);
    P.k31 = pm_k(&P, 31);
    for (uint32_t b = 0; b < M->num_blocks; b++) {
        uint32_t pos = 0u;
        while (pos < M->blocks[b].num_insts) {
            const bir_inst_t *I = &M->insts[M->blocks[b].first_inst + pos];
            int k = pm_row(M, I, claims, early);
            uint32_t n;
            if (k < 0) { pos++; continue; }
            if (bir_ptab[k].early) {
                if (!pm_mask(&P, k, b, pos)) return -1;
                done++;
                break;
            }
            n = pm_len(k);
            if (!pm_one(&P, k, b, pos, n)) return -1;
            pos += n;
            done++;
        }
    }
    return done;
}
