#include "nvidia.h"
#include "backend.h"
#include "bc_err.h"
#include "lt_nv.h"
#include <stdio.h>
#include <string.h>

#define SA_NBB   LT_MAX_NVBB
#define SA_NV    32768u
#define SA_RBAS  LT_NV_NSCR
#define SA_RLOW  24u
#define SA_RSAV  2u
#define SA_IMM0  0u
#define SA_IMM1  2u
#define SA_IMM2  4u
#define SA_TMP0  6u
#define SA_TMP1  8u
#define SA_TMP2  10u
#define SA_PLO   2u
#define SA_NPR   LT_NV_PT
#define SA_PREG  1u
#define SA_PHOM  2u
#define SA_NOIX  0xFFFFu
#define SA_MAT   12u
#define SA_MREG  10u
#define SA_STK   0x028u
#define SA_NVW   (SA_NV / 64u)
#define SA_NIW   1024u
#define SA_NSEG  262144u
#define SA_NOSG  0xFFFFFFFFu

typedef struct {
    lt_ncf_t cf;
    lt_nvk_t k;
    uint8_t  code[LT_MAX_NVCODE];
    uint32_t clen;
    lt_nrm_t brs[LT_NV_NBAR];
    uint8_t  bkd[LT_NV_NBAR];
    uint32_t pend;
    uint8_t  gate;
    lt_nfx_t fx[LT_MAX_NVFIX];
    uint32_t nfx;
    uint32_t lat[SA_NBB + 1u];
    uint16_t bmap[SA_NBB + 1u];
    uint32_t ist[SA_NBB + 1u];
    uint16_t rmap[SA_NV];
    uint8_t  vwd[SA_NV];
    uint8_t  vpr[SA_NV];
    uint32_t vseg[SA_NV];
    uint16_t sopn[SA_NV];
    uint16_t sslot[SA_NV];
    uint16_t vuse[SA_NV];
    uint64_t sbit[SA_NIW];
    uint32_t nspl;
    uint32_t nphm;
    uint32_t rlo;
    uint32_t fbas;
    uint32_t ktop;
    uint32_t rcap;
    uint32_t kcap;
    uint32_t ltop;
    uint32_t nmop;
    uint32_t vbad;
    uint16_t sglo[SA_NSEG];
    uint16_t sghi[SA_NSEG];
    uint32_t sgnx[SA_NSEG];
    uint32_t nseg;
    uint32_t lchg;
    uint64_t lcur[SA_NVW];
    uint64_t lvin[SA_NBB][SA_NVW];
    uint64_t rocc[LT_MAX_NVREG][SA_NIW];
    uint64_t pocc[SA_NPR][SA_NIW];
    uint32_t rbas[NV_RF_COUNT];
    uint32_t nvr;
    uint32_t mbas;
    uint32_t nreg;
    uint32_t npr;
    uint32_t f0;
    uint32_t fn;
    uint32_t nerr;
    uint32_t nbad;
    char     name[LT_MAX_NVNAME];
    const nv_module_t *M;
    const nv_mfunc_t  *F;
    uint32_t pofs[NV_MAX_PARAMS];
    uint8_t  img[LT_MAX_NVIMG];
    uint32_t ilen;
    uint8_t  pool[LT_MAX_NVIMG];
    uint32_t plen;
    lt_nvk_t kt[LT_MAX_NVKRN];
    uint32_t nk;
    uint16_t cop;
    uint16_t src[LT_MAX_NVCODE / 16u];
    lt_nvrl_t rlp[LT_MAX_NVREL];
    uint32_t rltot;
    uint32_t rlbase;
    uint32_t nrl;
    uint32_t fmap[NV_MAX_MFUNC];
    uint16_t fofm[BIR_MAX_FUNCS];
    uint8_t  kcall;
    uint8_t  isfn;
    uint8_t  low;
    uint8_t  cpg;
    lt_nvg_t gtab[LT_MAX_NVGLB];
    uint32_t ng;
    uint8_t  gby[LT_MAX_NVGBY];
    uint32_t gtot;
} sass_t;

static sass_t sast;

static uint32_t sawhy;
static uint32_t sawa;
static uint32_t sawb;

lt_res_t
lt_nvwhy(uint32_t w, lt_res_t r, const char *s, uint32_t l,
         uint32_t a, uint32_t b)
{
    (void)s;
    (void)l;
    sawhy = w;
    sawa  = a;
    sawb  = b;
    return r;
}

static const char *const saopn[NV_OP_COUNT] = {
    "NV_ADD_U32", "NV_ADD_U64", "NV_ADD_S32", "NV_SUB_U32", "NV_SUB_S32",
    "NV_SUB_S64", "NV_MUL_LO_U32", "NV_MUL_LO_S32", "NV_MUL_LO_U64", "NV_MUL_HI_U32",
    "NV_MUL_HI_S32", "NV_MUL_HI_U64", "NV_MAD_LO_U64", "NV_DIV_U32", "NV_DIV_S32",
    "NV_REM_U32", "NV_REM_S32", "NV_NEG_S32", "NV_ADD_F32", "NV_ADD_F64",
    "NV_SUB_F32", "NV_SUB_F64", "NV_MUL_F32", "NV_MUL_F64", "NV_DIV_F32",
    "NV_DIV_F64", "NV_FMA_F32", "NV_FMA_F64", "NV_NEG_F32", "NV_NEG_F64",
    "NV_ABS_F32", "NV_ABS_F64", "NV_AND_B32", "NV_AND_B64", "NV_OR_B32",
    "NV_OR_B64", "NV_XOR_B32", "NV_XOR_B64", "NV_NOT_B32", "NV_NOT_B64",
    "NV_SHL_B32", "NV_SHL_B64", "NV_SHR_U32", "NV_SHR_S32", "NV_SHR_U64",
    "NV_POPC_B32", "NV_POPC_B64", "NV_CLZ_B32", "NV_CLZ_B64", "NV_BREV_B32",
    "NV_BREV_B64", "NV_SETP_EQ_U32", "NV_SETP_NE_U32", "NV_SETP_LT_U32", "NV_SETP_LE_U32",
    "NV_SETP_GT_U32", "NV_SETP_GE_U32", "NV_SETP_LT_S32", "NV_SETP_LE_S32", "NV_SETP_GT_S32",
    "NV_SETP_GE_S32", "NV_SETP_EQ_F32", "NV_SETP_NE_F32", "NV_SETP_LT_F32", "NV_SETP_LE_F32",
    "NV_SETP_GT_F32", "NV_SETP_GE_F32", "NV_SETP_EQ_F64", "NV_SETP_NE_F64", "NV_SETP_LT_F64",
    "NV_SETP_LE_F64", "NV_SETP_GT_F64", "NV_SETP_GE_F64", "NV_SETP_EQ_U64", "NV_SETP_NE_U64",
    "NV_SELP_U32", "NV_SELP_U64", "NV_SELP_F32", "NV_SELP_F64", "NV_MOV_U32",
    "NV_MOV_U64", "NV_MOV_F32", "NV_MOV_F64", "NV_MOV_PRED", "NV_CVT_U32_F32",
    "NV_CVT_S32_F32", "NV_CVT_U32_F64", "NV_CVT_S32_F64", "NV_CVT_F32_U32", "NV_CVT_F32_S32",
    "NV_CVT_F32_F64", "NV_CVT_F64_F32", "NV_CVT_U64_U32", "NV_CVT_S64_S32", "NV_CVT_U32_U64",
    "NV_CVT_U64_F64", "NV_CVT_S64_F64", "NV_CVT_F64_U64", "NV_CVT_F64_S64", "NV_CVT_F64_U32",
    "NV_CVT_F64_S32", "NV_CVT_F32_F16", "NV_CVT_F16_F32", "NV_LD_GLB_U32", "NV_LD_GLB_U64",
    "NV_LD_GLB_F32", "NV_LD_GLB_F64", "NV_LD_GLB_U8", "NV_LD_GLB_U16", "NV_LD_GLB_B16",
    "NV_ST_GLB_U32", "NV_ST_GLB_U64", "NV_ST_GLB_F32", "NV_ST_GLB_F64", "NV_ST_GLB_U8",
    "NV_ST_GLB_U16", "NV_ST_GLB_B16", "NV_LD_SHR_U32", "NV_LD_SHR_F32", "NV_LD_SHR_U8",
    "NV_LD_SHR_U16", "NV_LD_SHR_B16", "NV_ST_SHR_U32", "NV_ST_SHR_F32", "NV_ST_SHR_U8",
    "NV_ST_SHR_U16", "NV_ST_SHR_B16", "NV_LD_LOC_U32", "NV_LD_LOC_U64", "NV_LD_LOC_F32",
    "NV_LD_LOC_F64", "NV_LD_LOC_U8", "NV_LD_LOC_U16", "NV_LD_LOC_B16", "NV_ST_LOC_U32",
    "NV_ST_LOC_U64", "NV_ST_LOC_F32", "NV_ST_LOC_F64", "NV_ST_LOC_U8", "NV_ST_LOC_U16",
    "NV_ST_LOC_B16", "NV_LD_PARAM_U32", "NV_LD_PARAM_U64", "NV_LD_PARAM_F32", "NV_LD_PARAM_F64",
    "NV_ATOM_ADD_U32", "NV_ATOM_ADD_F32", "NV_ATOM_MIN_U32", "NV_ATOM_MAX_U32", "NV_ATOM_AND_B32",
    "NV_ATOM_OR_B32", "NV_ATOM_XOR_B32", "NV_ATOM_XCHG_B32", "NV_ATOM_CAS_B32", "NV_ATOM_ADD_U64",
    "NV_ATOM_ADD_F64", "NV_ATOM_AND_B64", "NV_ATOM_OR_B64", "NV_ATOM_XOR_B64", "NV_ATOM_XCHG_B64",
    "NV_ATOM_CAS_B64", "NV_BRA", "NV_BRA_PRED", "NV_BAR_SYNC", "NV_MEMBAR",
    "NV_NANOSLP", "NV_BARRED_OR", "NV_BARRED_AND", "NV_BARRED_POPC", "NV_SHFL_IDX",
    "NV_SHFL_UP", "NV_SHFL_DOWN", "NV_SHFL_XOR", "NV_VOTE_BALLOT", "NV_VOTE_ANY",
    "NV_VOTE_ALL", "NV_SQRT_F32", "NV_SQRT_F64", "NV_RSQ_F32", "NV_RCP_F32",
    "NV_SIN_F32", "NV_COS_F32", "NV_EX2_F32", "NV_LG2_F32", "NV_FLOOR_F32",
    "NV_CEIL_F32", "NV_TRUNC_F32", "NV_ROUND_F32", "NV_MIN_F32", "NV_MAX_F32",
    "NV_MIN_U32", "NV_MAX_U32", "NV_MIN_S32", "NV_MAX_S32", "NV_RET",
    "NV_EXIT", "NV_MOV_F64_LIT", "NV_LEA_LOCAL", "NV_LEA_GLB", "NV_LEA_DSH",
    "NV_MOV_PK16", "NV_MMA", "NV_WLD", "NV_WST", "NV_WMMA",
    "NV_ASM", "NV_BARWARP", "NV_TRAP", "NV_CVTA_GLB", "NV_CVTA_LOC",
    "NV_CVTA_SHR",
    "NV_CALL", "NV_ST_RETP", "NV_CVT_U32_U16", "NV_SETP_LT_S64", "NV_SETP_LE_S64",
    "NV_SETP_GT_S64", "NV_SETP_GE_S64", "NV_SETP_LT_U64", "NV_SETP_LE_U64", "NV_SETP_GT_U64",
    "NV_SETP_GE_U64", "NV_DIV_U64", "NV_DIV_S64", "NV_REM_U64", "NV_REM_S64",
    "NV_NEG_S64", "NV_SHR_S64", "NV_MOV_B16", "NV_MOV_B32", "NV_MOV_B64",
    "NV_CVT_S32_S16", "NV_CVT_U16_U32", "NV_CVT_F32_U64", "NV_CVT_F32_S64", "NV_CVT_U64_F32",
    "NV_CVT_S64_F32", "NV_CVT_F16_F64", "NV_CVT_F64_F16", "NV_CVT_F32_BF16", "NV_CVT_BF16_F32",
    "NV_LD_PARAM_B16", "NV_LD_SHR_U64", "NV_LD_SHR_F64", "NV_ST_SHR_U64", "NV_ST_SHR_F64",
    "NV_MIN_U64", "NV_MAX_U64", "NV_MIN_S64", "NV_MAX_S64", "NV_GBAR",
};

static const char *saonm(uint16_t op)
{
    if (op >= (uint16_t)NV_OP_COUNT || saopn[op] == NULL)
        return "an unknown machine op";
    return saopn[op];
}

static void samsr(lt_nrm_t *s, uint32_t r, uint32_t n)
{
    for (uint32_t k = 0; k < n; k++) {
        uint32_t x = r + k;

        if (x >= LT_MAX_NVREG) continue;
        s->w[x >> 6] |= 1ull << (x & 63u);
    }
}

static int sahit(const lt_nrm_t *a, const lt_nrm_t *b)
{
    for (uint32_t k = 0; k < 4u; k++)
        if ((a->w[k] & b->w[k]) != 0ull) return 1;
    return 0;
}

static void saput(const uint64_t *w)
{
    if (sast.clen + 16u > LT_MAX_NVCODE) {
        sast.nbad++;
        return;
    }
    sast.src[sast.clen >> 4] = sast.cop;
    memcpy(sast.code + sast.clen, w, 16u);
    sast.clen += 16u;
}

static uint32_t salive(void)
{
    uint32_t msk = 0u;

    for (uint32_t k = 0; k < LT_NV_NBAR; k++)
        if (sast.bkd[k] != 0u) msk |= 1u << k;
    return msk;
}

static void sadrn(void)
{
    sast.pend |= salive();
    memset(sast.bkd, 0, sizeof sast.bkd);
}

static uint32_t sahaz(const lt_nrw_t *x)
{
    uint32_t msk = 0u;

    for (uint32_t k = 0; k < LT_NV_NBAR; k++) {
        if (sast.bkd[k] == 1u
            && (sahit(&sast.brs[k], &x->rd) || sahit(&sast.brs[k], &x->wr)))
            msk |= 1u << k;
        else if (sast.bkd[k] == 2u && sahit(&sast.brs[k], &x->wr))
            msk |= 1u << k;
    }
    return msk;
}

static uint32_t safre(uint32_t msk)
{
    uint32_t n = 0u;

    for (uint32_t k = 0; k < LT_NV_NBAR; k++)
        if (sast.bkd[k] == 0u || (msk & (1u << k)) != 0u) n++;
    return n;
}

static uint32_t satake(const lt_nrm_t *s, uint32_t kind)
{
    uint32_t k = 0u;

    while (k < LT_NV_NBAR && sast.bkd[k] != 0u) k++;
    if (k >= LT_NV_NBAR) k = 0u;
    sast.bkd[k] = (uint8_t)kind;
    sast.brs[k] = *s;
    return k;
}

static void safire(uint64_t *w, const lt_nrw_t *x, uint32_t dec)
{
    uint32_t msk = sast.pend | sahaz(x);
    uint32_t need = ((dec & 1u) != 0u ? 1u : 0u) + ((dec & 2u) != 0u ? 1u : 0u);

    sast.pend = 0u;
    if (safre(msk) < need) msk |= salive();
    for (uint32_t k = 0; k < LT_NV_NBAR; k++)
        if ((msk & (1u << k)) != 0u) sast.bkd[k] = 0u;

    if ((dec & 2u) != 0u) lt_nvrb(w, satake(&x->rd, 2u));
    if ((dec & 1u) != 0u) lt_nvbar(w, satake(&x->wr, 1u));
    if (msk != 0u) lt_nvwait(w, msk);
    lt_nvput(w, 14u, 12u, sast.gate);
    saput(w);
}

static void sablk(const lt_nvsr_t *r)
{
    uint32_t msk = sast.pend | salive();

    sast.pend = 0u;
    memset(sast.bkd, 0, sizeof sast.bkd);
    for (uint32_t i = 0; i < r->n; i++) {
        uint64_t w[2] = { r->w[2u * i], r->w[2u * i + 1u] };

        if (i == 0u) w[1] |= (uint64_t)msk << 52;
        saput(w);
    }
}

static void safix(uint32_t kind, int32_t ref)
{
    if (sast.nfx >= LT_MAX_NVFIX) {
        sast.nbad++;
        return;
    }
    sast.fx[sast.nfx].at   = sast.clen;
    sast.fx[sast.nfx].lb   = ref;
    sast.fx[sast.nfx].kind = (uint8_t)kind;
    sast.nfx++;
}

static uint32_t satgt(const nv_opnd_t *o)
{
    uint32_t g;

    if (o->kind != (uint8_t)NV_MOP_LABEL || o->imm < 0) return SA_NOIX;
    g = (uint32_t)o->imm;
    if (g < sast.F->first_blk) return SA_NOIX;
    g -= sast.F->first_blk;
    if (g >= sast.F->num_blks) return SA_NOIX;
    return sast.bmap[g];
}

static uint32_t saterm(const nv_minst_t *I)
{
    if (I->op == (uint16_t)NV_BRA) return TBR;
    if (I->op == (uint16_t)NV_BRA_PRED) return TBRC;
    if (I->op == (uint16_t)NV_RET || I->op == (uint16_t)NV_EXIT) return TEXIT;
    return TFALL;
}

static int sasplit(void)
{
    const nv_module_t *M = sast.M;
    uint32_t n = 0u;

    for (uint32_t bi = 0; bi < sast.F->num_blks; bi++) {
        const nv_mblk_t *B = &M->mblks[sast.F->first_blk + bi];
        uint32_t s = B->first_inst - sast.f0;
        uint32_t e = s + B->num_insts;

        if (n + 2u >= SA_NBB) return 1;
        sast.bmap[bi] = (uint16_t)n;
        sast.ist[n] = s;
        n++;
        for (uint32_t i = s; i + 1u < e; i++) {
            if (M->minsts[sast.f0 + i].op != (uint16_t)NV_BRA_PRED) continue;
            if (n + 2u >= SA_NBB) return 1;
            sast.ist[n] = i + 1u;
            n++;
        }
    }
    sast.ist[n] = sast.fn;
    sast.cf.nbb = n;
    for (uint32_t k = 0; k <= n; k++) sast.cf.bs[k] = (uint16_t)sast.ist[k];
    return 0;
}

static int sahcl(uint32_t k)
{
    for (uint32_t i = sast.ist[k]; i < sast.ist[k + 1u]; i++)
        if (sast.M->minsts[sast.f0 + i].op == (uint16_t)NV_CALL) return 1;
    return 0;
}

static int sasucc(void)
{
    const nv_module_t *M = sast.M;
    lt_ncf_t *c = &sast.cf;

    for (uint32_t k = 0; k < c->nbb; k++) {
        uint32_t nx = (k + 1u < c->nbb) ? k + 1u : LT_NV_BEXIT;
        uint32_t z  = sast.ist[k + 1u];
        const nv_minst_t *T;
        uint32_t kind;

        c->s0[k] = (uint16_t)LT_NV_NOIX;
        c->s1[k] = (uint16_t)LT_NV_NOIX;
        c->v0[k] = (uint16_t)k;
        c->v1[k] = (uint16_t)k;
        c->tk[k] = (uint8_t)TFALL;
        c->cv[k] = (uint8_t)sahcl(k);
        if (z == sast.ist[k]) { c->s0[k] = (uint16_t)nx; continue; }
        T = &M->minsts[sast.f0 + z - 1u];
        kind = saterm(T);
        c->tk[k] = (uint8_t)kind;
        if (kind == TBR) {
            if (satgt(&T->ops[0]) == SA_NOIX) return 1;
            c->s0[k] = (uint16_t)satgt(&T->ops[0]);
        } else if (kind == TBRC) {
            if (satgt(&T->ops[1]) == SA_NOIX) return 1;
            c->s0[k] = (uint16_t)satgt(&T->ops[1]);
            c->s1[k] = (uint16_t)nx;
        } else if (kind == TFALL) {
            c->s0[k] = (uint16_t)nx;
        }
    }
    return 0;
}

static const nv_call_t *sacof(const nv_minst_t *I)
{
    if (I->op != (uint16_t)NV_CALL) return NULL;
    return &sast.M->calls[I->flags % NV_MAX_CALL];
}

static const nv_asm_t *saaof(const nv_minst_t *I)
{
    if (I->op != (uint16_t)NV_ASM) return NULL;
    return &sast.M->asms[I->flags % NV_MAX_ASM];
}

static uint32_t sanop(const nv_minst_t *I)
{
    const nv_call_t *C = sacof(I);
    const nv_asm_t *A = saaof(I);

    if (A != NULL) return (uint32_t)A->nops;
    if (C == NULL) return (uint32_t)I->num_defs + (uint32_t)I->num_uses;
    return (uint32_t)C->hasret + (uint32_t)C->nargs;
}

static uint32_t sandf(const nv_minst_t *I)
{
    const nv_call_t *C = sacof(I);
    const nv_asm_t *A = saaof(I);

    if (A != NULL) return (uint32_t)A->nout;
    if (C == NULL) return (uint32_t)I->num_defs;
    return (uint32_t)C->hasret;
}

static const nv_opnd_t *saopd(const nv_minst_t *I, uint32_t k)
{
    const nv_call_t *C = sacof(I);
    const nv_asm_t *A = saaof(I);

    if (A != NULL)
        return (k < A->nops && k < NV_MAX_ASMOP) ? &A->ops[k] : NULL;
    if (C == NULL) return (k < NV_MAX_OPS) ? &I->ops[k] : NULL;
    if (C->hasret != 0u) {
        if (k == 0u) return &C->ret;
        k--;
    }
    return (k < C->nargs && k < NV_MAX_CARG) ? &C->args[k] : NULL;
}

static uint32_t savw(uint8_t rf)
{
    return (rf == (uint8_t)NV_RF_U64 || rf == (uint8_t)NV_RF_F64) ? 2u : 1u;
}

static uint32_t safra(void)
{
    return (sast.F->lcl_alg > 16u) ? sast.F->lcl_alg : 0u;
}

static uint32_t safrl(void)
{
    uint32_t a = (safra() != 0u) ? safra() : 16u;
    uint32_t t = (sast.isfn != 0u) ? sast.ltop : 0u;

    return ((sast.F->lcl_bytes + a - 1u) & ~(a - 1u))
         + ((t + a - 1u) & ~(a - 1u));
}

static uint32_t safrm(void)
{
    return safrl() + safra();
}

static uint32_t savx(const nv_opnd_t *o)
{
    uint32_t v;

    if (o->rfile >= (uint8_t)NV_RF_COUNT) return SA_NOIX;
    v = sast.rbas[o->rfile] + o->reg_num;
    return (v < SA_NV) ? v : SA_NOIX;
}

static int sabase(void)
{
    uint32_t t = 0u;

    for (uint32_t f = 0; f < (uint32_t)NV_RF_COUNT; f++) {
        sast.rbas[f] = t;
        t += (uint32_t)sast.F->rc[f] + 1u;
        if (t > SA_NV) return 1;
    }
    sast.nvr = t;
    return 0;
}

static int sascan(void)
{
    for (uint32_t i = 0; i < sast.fn; i++) {
        const nv_minst_t *I = &sast.M->minsts[sast.f0 + i];
        uint32_t n = sanop(I);
        uint32_t m = 0u;

        for (uint32_t k = 0; k < n; k++) {
            const nv_opnd_t *o = saopd(I, k);
            uint32_t v;

            if (o == NULL || o->kind != (uint8_t)NV_MOP_REG) continue;
            v = savx(o);
            if (v == SA_NOIX) return 1;
            sast.vwd[v] = (uint8_t)savw(o->rfile);
            sast.vpr[v] = (o->rfile == (uint8_t)NV_RF_PRED) ? SA_PREG : 0u;
            m++;
            if (saterm(I) != TFALL && sast.vpr[v] == 0u)
                sast.vuse[v] = 0xFFFFu;
            else if (sast.vuse[v] < 0xFFFEu) sast.vuse[v]++;
        }
        if (m > sast.nmop) sast.nmop = m;
    }
    return 0;
}

static void sabset(uint64_t *s, uint32_t v)
{
    s[v >> 6] |= 1ull << (v & 63u);
}

static void sabclr(uint64_t *s, uint32_t v)
{
    s[v >> 6] &= ~(1ull << (v & 63u));
}

static int sabhas(const uint64_t *s, uint32_t v)
{
    return (int)((s[v >> 6] >> (v & 63u)) & 1ull);
}

static int saseg(uint32_t v, uint32_t lo, uint32_t hi)
{
    uint32_t h = sast.vseg[v];

    if (h != SA_NOSG && hi + 1u >= sast.sglo[h]) {
        if (lo < sast.sglo[h]) sast.sglo[h] = (uint16_t)lo;
        return 0;
    }
    if (sast.nseg >= SA_NSEG) {
        if (h == SA_NOSG) return 1;
        sast.sglo[h] = (uint16_t)lo;
        return 0;
    }
    sast.sglo[sast.nseg] = (uint16_t)lo;
    sast.sghi[sast.nseg] = (uint16_t)hi;
    sast.sgnx[sast.nseg] = h;
    sast.vseg[v] = sast.nseg++;
    return 0;
}

static int saends(uint32_t at, int open)
{
    uint32_t nw = (sast.nvr + 63u) / 64u;

    for (uint32_t q = 0; q < nw; q++) {
        uint64_t m = sast.lcur[q];

        for (uint32_t g = 0; g < 64u && m != 0ull; g++) {
            uint32_t b = 0u;
            uint32_t v;

            while (b < 63u && ((m >> b) & 1ull) == 0ull) b++;
            m &= m - 1ull;
            v = q * 64u + b;
            if (open != 0) sast.sopn[v] = (uint16_t)at;
            else if (saseg(v, at, sast.sopn[v]) != 0) return 1;
        }
    }
    return 0;
}

static int sawalk(uint32_t k, int gen)
{
    const lt_ncf_t *c = &sast.cf;
    uint32_t nw = (sast.nvr + 63u) / 64u;
    uint32_t lo = sast.ist[k], hi = sast.ist[k + 1u];

    memset(sast.lcur, 0, (size_t)nw * 8u);
    for (uint32_t e = 0; e < 2u; e++) {
        uint32_t s = (e == 0u) ? c->s0[k] : c->s1[k];

        if (s >= c->nbb) continue;
        for (uint32_t q = 0; q < nw; q++) sast.lcur[q] |= sast.lvin[s][q];
    }
    gen = gen && lo < hi;
    if (gen && saends(hi - 1u, 1) != 0) return 1;
    for (uint32_t i = hi; i > lo; i--) {
        const nv_minst_t *I = &sast.M->minsts[sast.f0 + i - 1u];
        uint32_t n = sanop(I);

        for (uint32_t d = 0; d < n; d++) {
            const nv_opnd_t *o = saopd(I, d);
            uint32_t v;

            if (o == NULL || o->kind != (uint8_t)NV_MOP_REG) continue;
            v = savx(o);
            if (v == SA_NOIX) return 1;
            if (d < sandf(I)) {
                if (gen && saseg(v, i - 1u, sabhas(sast.lcur, v)
                                 ? sast.sopn[v] : i - 1u) != 0) return 1;
                sabclr(sast.lcur, v);
            } else if (sabhas(sast.lcur, v) == 0) {
                sabset(sast.lcur, v);
                sast.sopn[v] = (uint16_t)(i - 1u);
            }
        }
    }
    if (gen && saends(lo, 0) != 0) return 1;
    if (memcmp(sast.lcur, sast.lvin[k], (size_t)nw * 8u) != 0) {
        memcpy(sast.lvin[k], sast.lcur, (size_t)nw * 8u);
        sast.lchg = 1u;
    }
    return 0;
}

static int salvin(void)
{
    uint32_t nw = (sast.nvr + 63u) / 64u;
    uint32_t nb = sast.cf.nbb;

    for (uint32_t k = 0; k < nb; k++)
        memset(sast.lvin[k], 0, (size_t)nw * 8u);
    for (uint32_t g = 0; g < 4u * nb + 8u; g++) {
        sast.lchg = 0u;
        for (uint32_t k = nb; k > 0u; k--)
            if (sawalk(k - 1u, 0) != 0) return 1;
        if (sast.lchg != 0u) continue;
        for (uint32_t k = nb; k > 0u; k--)
            if (sawalk(k - 1u, 1) != 0) return 1;
        return 0;
    }
    return 1;
}

static int saocc(uint64_t *o, uint32_t v, int pin)
{
    uint32_t s = sast.vseg[v];

    for (uint32_t g = 0; g < SA_NSEG && s != SA_NOSG; g++) {
        uint32_t a = sast.sglo[s], b = sast.sghi[s];

        for (uint32_t q = a >> 6; q <= b >> 6 && q < SA_NIW; q++) {
            uint64_t m = ~0ull;

            if (q == a >> 6) m &= ~0ull << (a & 63u);
            if (q == b >> 6) m &= ~0ull >> (63u - (b & 63u));
            if (pin != 0) o[q] |= m;
            else if ((o[q] & m) != 0ull) return 1;
        }
        s = sast.sgnx[s];
    }
    return 0;
}

static int sarsv(uint32_t r, uint32_t w)
{
    if (sast.kcall == 0u) return 0;
    return (r <= LT_NV_R21 && r + w > LT_NV_R20);
}

static uint32_t sapick(uint32_t w, uint32_t v)
{
    for (uint32_t r = sast.rlo; r + w <= sast.rcap; r += w) {
        if (sarsv(r, w)) continue;
        if (saocc(sast.rocc[r], v, 0) != 0) continue;
        if (w == 2u && saocc(sast.rocc[r + 1u], v, 0) != 0) continue;
        return r;
    }
    return LT_MAX_NVREG;
}

static uint32_t sappik(uint32_t v)
{
    for (uint32_t r = SA_PLO; r < SA_NPR; r++)
        if (saocc(sast.pocc[r], v, 0) == 0) return r;
    return SA_NPR;
}

static int saall(void)
{
    uint32_t top = sast.rlo;

    for (uint32_t i = 0; i < sast.fn; i++) {
        const nv_minst_t *I = &sast.M->minsts[sast.f0 + i];
        uint32_t n = sanop(I);

        for (uint32_t k = 0; k < n; k++) {
            const nv_opnd_t *o = saopd(I, k);
            uint32_t v, w, r;

            if (o == NULL || o->kind != (uint8_t)NV_MOP_REG) continue;
            v = savx(o);
            if (v == SA_NOIX) return 1;
            if (sast.rmap[v] != (uint16_t)SA_NOIX) continue;
            if (sast.sslot[v] != (uint16_t)SA_NOIX) continue;
            sast.vbad = v;
            if (sast.vpr[v] == SA_PREG) {
                r = sappik(v);
                if (r >= SA_NPR) return 1;
                sast.rmap[v] = (uint16_t)r;
                (void)saocc(sast.pocc[r], v, 1);
                continue;
            }
            w = sast.vwd[v];
            r = sapick(w, v);
            if (r >= sast.rcap) return 1;
            sast.rmap[v] = (uint16_t)r;
            (void)saocc(sast.rocc[r], v, 1);
            if (w == 2u) (void)saocc(sast.rocc[r + 1u], v, 1);
            if (r + w > top) top = r + w;
        }
    }
    if (sast.kcall != 0u && top < LT_NV_R21 + 1u) top = LT_NV_R21 + 1u;
    sast.nreg = top;
    return 0;
}

static uint32_t salen(uint32_t v)
{
    uint32_t s = sast.vseg[v], n = 0u;

    for (uint32_t g = 0; g < SA_NSEG && s != SA_NOSG; g++) {
        n += (uint32_t)sast.sghi[s] - (uint32_t)sast.sglo[s] + 1u;
        s = sast.sgnx[s];
    }
    return n;
}

static uint32_t savict(void)
{
    uint32_t best = SA_NOIX;
    uint64_t bl = 0u, bu = 1u;
    uint8_t  cls = (sast.vpr[sast.vbad] == SA_PREG) ? SA_PREG : 0u;

    memset(sast.sbit, 0, sizeof sast.sbit);
    (void)saocc(sast.sbit, sast.vbad, 1);
    for (uint32_t u = 0; u < sast.nvr; u++) {
        uint64_t l, n = sast.vuse[u];

        if (n == 0u || n == 0xFFFFu || sast.vpr[u] != cls) continue;
        if (sast.sslot[u] != (uint16_t)SA_NOIX) continue;
        if (saocc(sast.sbit, u, 0) == 0) continue;
        l = salen(u);
        if (best != SA_NOIX && l * bu <= bl * n) continue;
        best = u;
        bl = l;
        bu = n;
    }
    return best;
}

/* I have run out of predicates, so this one sleeps on a register's sofa. */
static void sahome(uint32_t v)
{
    sast.vpr[v] = SA_PHOM;
    sast.nphm++;
}

static void sapcal(void)
{
    uint32_t n = 0u;

    memset(sast.sbit, 0, sizeof sast.sbit);
    for (uint32_t i = 0; i < sast.fn; i++) {
        if (sast.M->minsts[sast.f0 + i].op != (uint16_t)NV_CALL) continue;
        sabset(sast.sbit, i);
        n++;
    }
    if (n == 0u) return;
    for (uint32_t v = 0; v < sast.nvr; v++)
        if (sast.vpr[v] == SA_PREG && saocc(sast.sbit, v, 0) != 0) sahome(v);
}

static uint32_t sansv(void)
{
    uint32_t t = (sast.nreg < sast.ktop) ? sast.nreg : sast.ktop;

    return (sast.low != 0u && t > SA_RLOW) ? t - SA_RLOW : 0u;
}

static int salow(void)
{
    if (sast.isfn == 0u || sast.low != 0u || sast.fbas <= SA_RLOW) return 0;
    if (sast.vpr[sast.vbad] == SA_PREG) return 0;
    sast.low  = 1u;
    sast.fbas = SA_RLOW;
    sast.rlo  = SA_RLOW;
    if (sast.mbas != 0u) {
        sast.mbas = sast.rlo;
        sast.rlo += SA_MREG;
    }
    return 1;
}

static uint32_t sacap(void)
{
    uint32_t t = sast.F->launch_max, c;

    if (sast.isfn != 0u) return sast.kcap;
    if (t == 0u || t > 1024u) t = 1024u;
    c = ((65536u / t) & ~7u) - 2u;
    return c < LT_MAX_NVREG ? c : LT_MAX_NVREG;
}

static int saspil(void)
{
    uint32_t nw = (sast.fn >> 6) + 1u;

    sapcal();
    for (uint32_t g = 0; g <= sast.nvr; g++) {
        uint32_t u;

        for (uint32_t r = 0; r < LT_MAX_NVREG; r++)
            memset(sast.rocc[r], 0, (size_t)nw * 8u);
        for (uint32_t r = 0; r < SA_NPR; r++)
            memset(sast.pocc[r], 0, (size_t)nw * 8u);
        memset(sast.rmap, 0xFF, sizeof sast.rmap);
        if (saall() == 0) return 0;
        if (sast.nspl == 0u && salow() != 0) continue;
        u = savict();
        if (sast.vpr[sast.vbad] == SA_PREG) {
            if (u == SA_NOIX) { sast.npr = 1u; return 1; }
            sahome(u);
            continue;
        }
        if (u == SA_NOIX
            || safrm() + 8u * (sast.nspl + 1u) > NV_MAX_FRAME)
            return 1;
        sast.sslot[u] = (uint16_t)sast.nspl++;
        sast.rlo = sast.fbas + 2u + 2u * sast.nmop;
        if (sast.mbas != 0u) {
            sast.mbas = (sast.rlo + 7u) & ~7u;
            sast.rlo = sast.mbas + SA_MREG;
        }
        if (sast.rlo > sast.rcap) return 1;
    }
    return 1;
}

static void sacfp(uint64_t *w)
{
    lt_nrw_t x;
    uint8_t  g = sast.gate;
    uint16_t c = sast.cop;

    memset(&x, 0, sizeof x);
    sast.gate = (uint8_t)LT_NV_PT;
    sast.cop  = 0xFFFEu;
    safire(w, &x, 0u);
    sast.cop  = c;
    sast.gate = g;
}

static void sabsy(uint32_t r)
{
    uint64_t w[2];

    safix(LT_NV_FRG, (int32_t)r);
    lt_nvbsy(w, sast.cf.rg[r].slot, 0);
    sacfp(w);
}

static void sabsn(uint32_t r)
{
    uint64_t w[2];

    sast.cf.jat[r] = sast.clen;
    lt_nvbsn(w, sast.cf.rg[r].slot);
    sacfp(w);
}

static void sabrk(uint32_t via, uint32_t taken, uint32_t p)
{
    uint64_t w[2];

    for (uint32_t i = 0; i < sast.cf.nbk; i++) {
        if (sast.cf.bk[i].via != via) continue;
        if (sast.cf.bk[i].taken != (uint8_t)taken) continue;
        lt_nvbrk(w, sast.cf.rg[sast.cf.bk[i].rg].slot, p, 0u);
        sacfp(w);
    }
}

static void sahead(uint32_t k)
{
    lt_ncf_t *c = &sast.cf;

    c->bat[k] = sast.clen;
    for (uint32_t r = 0; r < c->nrg; r++)
        if (c->rg[r].j == k) sabsn(r);
    c->bla[k] = sast.clen;
    for (uint32_t kind = 0; kind <= LT_NV_KCONT; kind++) {
        for (uint32_t r = 0; r < c->nrg; r++) {
            if (c->rg[r].at != k || c->rg[r].kind != kind) continue;
            sabsy(r);
        }
        if (kind == LT_NV_KLOOP) c->bla[k] = sast.clen;
    }
}

static void sastub(void)
{
    lt_ncf_t *c = &sast.cf;
    uint64_t  w[2];

    for (uint32_t s = 0; s < c->nst; s++) {
        c->sat[s] = sast.clen;
        sabsn(c->st[s].rg);
        safix(LT_NV_FBLA, (int32_t)c->st[s].to);
        lt_nvbrp(w, 0, LT_NV_PT, 0u);
        sacfp(w);
    }
}

static void sajmp(int32_t lb)
{
    lt_ncf_t *c = &sast.cf;

    if (c->rd[c->cur] != (uint16_t)LT_NV_NOIX)
        safix(LT_NV_FST, (int32_t)c->rd[c->cur]);
    else if (c->back[c->cur] != 0u)
        safix(LT_NV_FBLA, (int32_t)c->tgt[c->cur]);
    else
        safix(LT_NV_FLBL, lb);
}

static int64_t sadest(const lt_nfx_t *f)
{
    uint32_t r = (f->lb < 0) ? SA_NBB : (uint32_t)f->lb;

    switch (f->kind) {
    case LT_NV_FLBL: return r < sast.cf.nbb ? (int64_t)sast.lat[r] : -1;
    case LT_NV_FRG:  return r < sast.cf.nrg ? (int64_t)sast.cf.jat[r] + 16 : -1;
    case LT_NV_FST:  return r < sast.cf.nst ? (int64_t)sast.cf.sat[r] : -1;
    case LT_NV_FBLA: return r < sast.cf.nbb ? (int64_t)sast.cf.bla[r] : -1;
    default:         return -1;
    }
}

static void sapat(void)
{
    uint64_t w[2];

    for (uint32_t k = 0; k < sast.nfx; k++) {
        uint32_t at = sast.fx[k].at;
        int64_t  to = sadest(&sast.fx[k]);
        int64_t  rl;

        if (at + 16u > sast.clen || to < 0) continue;
        rl = (to - (int64_t)at - 16) / 4;
        memcpy(w, sast.code + at, 16u);
        if (sast.fx[k].kind == (uint8_t)LT_NV_FRG)
            lt_nvput(w, 63u, 34u, (uint64_t)rl & (uint64_t)0x3FFFFFFF);
        else
            lt_nvput(w, 81u, 34u, (uint64_t)rl & (uint64_t)0xFFFFFFFFFFFF);
        memcpy(sast.code + at, w, 16u);
    }
}

static int sawchk(const nv_minst_t *I, uint32_t want)
{
    uint32_t n = (uint32_t)I->num_defs + (uint32_t)I->num_uses;

    for (uint32_t k = 0; k < n && k < NV_MAX_OPS; k++) {
        if (I->ops[k].kind != (uint8_t)NV_MOP_REG) continue;
        if (I->ops[k].rfile == (uint8_t)NV_RF_PRED) continue;
        if (savw(I->ops[k].rfile) != want) return 1;
    }
    return 0;
}

static uint32_t sadw(const nv_minst_t *I)
{
    if (I->num_defs == 0u || I->ops[0].kind != (uint8_t)NV_MOP_REG) return 1u;
    return savw(I->ops[0].rfile);
}

static void sabad(uint16_t op, int eid)
{
    (void)be_fail(eid, "nvptx", saonm(op));
    sast.nbad++;
}

static uint32_t sarg(const nv_opnd_t *o)
{
    uint32_t v = savx(o);

    if (v == SA_NOIX || sast.rmap[v] == (uint16_t)SA_NOIX) return LT_NV_RZ;
    return sast.rmap[v];
}

static void samat(uint32_t r, int32_t v, uint32_t w)
{
    lt_nrw_t y;
    uint64_t q[2];

    memset(&y, 0, sizeof y);
    samsr(&y.wr, r, w);
    lt_nvmovi(q, r, (uint32_t)v);
    safire(q, &y, 0u);
    if (w != 2u) return;
    lt_nvmovi(q, r + 1u, (v < 0) ? 0xFFFFFFFFu : 0u);
    safire(q, &y, 0u);
}

static uint32_t sasrc(uint16_t op, const nv_opnd_t *o, uint32_t scr,
                      uint32_t w, lt_nrw_t *x)
{
    if (o->kind == (uint8_t)NV_MOP_REG) {
        uint32_t r = sarg(o);

        samsr(&x->rd, r, savw(o->rfile));
        return r;
    }
    if (o->kind == (uint8_t)NV_MOP_IMM) {
        samat(scr, o->imm, w);
        samsr(&x->rd, scr, w);
        return scr;
    }
    sabad(op, BC_E609);
    return LT_NV_RZ;
}

static uint32_t sadef(const nv_minst_t *I, lt_nrw_t *x)
{
    uint32_t r;

    if (I->num_defs == 0u || I->ops[0].kind != (uint8_t)NV_MOP_REG)
        return LT_NV_RZ;
    r = sarg(&I->ops[0]);
    samsr(&x->wr, r, savw(I->ops[0].rfile));
    return r;
}

static uint32_t sapd(const nv_minst_t *I)
{
    uint32_t v;

    if (I->num_defs == 0u || I->ops[0].kind != (uint8_t)NV_MOP_REG)
        return LT_NV_PT;
    v = savx(&I->ops[0]);
    if (v == SA_NOIX || sast.rmap[v] == (uint16_t)SA_NOIX) return LT_NV_PT;
    if (sast.vpr[v] == SA_PHOM) return LT_NV_P0;
    return sast.rmap[v];
}

static uint32_t saprd(const nv_opnd_t *o)
{
    uint32_t v;

    if (o->kind != (uint8_t)NV_MOP_REG) return LT_NV_PT;
    v = savx(o);
    if (v == SA_NOIX || sast.rmap[v] == (uint16_t)SA_NOIX) return LT_NV_PT;
    if (sast.vpr[v] == SA_PHOM) return LT_NV_P1;
    return sast.rmap[v];
}

/* per nak-mesa-90320e129e94e2dd68868db068c7625f4054e547 tables/sass_sreg.c */
static const uint8_t sasr[13] = {
    0x21u, 0x22u, 0x23u, 0x25u, 0x26u, 0x27u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u
};

/* per probed-driver-sm89 tables/sass_cbank.c */
static const uint16_t sacb[13] = {
    0u, 0u, 0u, 0u, 0u, 0u,
    0x00u, 0x04u, 0x08u, 0x0Cu, 0x10u, 0x14u, 0u
};

static int saspec(const nv_minst_t *I, int32_t id, uint32_t d)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    samsr(&x.wr, d, 1u);
    if (id < 0 || id > NV_SPEC_LANEID) {
        (void)be_fail(BC_E610, "nvptx", (unsigned)id);
        sast.nbad++;
        return 1;
    }
    if (id >= NV_SPEC_NTID_X && id <= NV_SPEC_NCTAID_Z) {
        lt_nvmovc(w, d, 0u, sacb[id]);
        safire(w, &x, 0u);
        return 0;
    }
    (void)I;
    lt_nvs2r(w, d, sasr[id]);
    safire(w, &x, 1u);
    return 0;
}

static void samov(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, n;

    memset(&x, 0, sizeof x);
    d = sadef(I, &x);
    n = sadw(I);
    if (I->ops[1].kind == (uint8_t)NV_MOP_SPEC) {
        if (n != 1u) { sabad(I->op, BC_E611); return; }
        (void)saspec(I, I->ops[1].imm, d);
        return;
    }
    if (I->ops[1].kind == (uint8_t)NV_MOP_REG
        && savw(I->ops[1].rfile) != n) {
        sabad(I->op, BC_E611);
        return;
    }
    if (I->ops[1].kind == (uint8_t)NV_MOP_IMM) {
        lt_nvmovi(w, d, (uint32_t)I->ops[1].imm);
        safire(w, &x, 0u);
        if (n != 2u) return;
        lt_nvmovi(w, d + 1u, (I->ops[1].imm < 0) ? 0xFFFFFFFFu : 0u);
        safire(w, &x, 0u);
        return;
    }
    if (I->ops[1].kind != (uint8_t)NV_MOP_REG) {
        sabad(I->op, BC_E609);
        return;
    }
    samsr(&x.rd, sarg(&I->ops[1]), savw(I->ops[1].rfile));
    lt_nvmov(w, d, sarg(&I->ops[1]));
    safire(w, &x, 0u);
    if (n != 2u) return;
    lt_nvmov(w, d + 1u, sarg(&I->ops[1]) + 1u);
    safire(w, &x, 0u);
}

static void sadlit(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d;

    memset(&x, 0, sizeof x);
    if (sadw(I) != 2u) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    lt_nvmovi(w, d, (uint32_t)I->ops[2].imm);
    safire(w, &x, 0u);
    lt_nvmovi(w, d + 1u, (uint32_t)I->ops[1].imm);
    safire(w, &x, 0u);
}

static uint32_t salut(uint16_t op)
{
    if (op == (uint16_t)NV_AND_B32 || op == (uint16_t)NV_AND_B64) return 0xC0u;
    if (op == (uint16_t)NV_OR_B32 || op == (uint16_t)NV_OR_B64) return 0xFCu;
    if (op == (uint16_t)NV_XOR_B32 || op == (uint16_t)NV_XOR_B64) return 0x3Cu;
    return 0x0Fu;
}

static void sabit(const nv_minst_t *I, int un, int wide)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b, l = salut(I->op);

    memset(&x, 0, sizeof x);
    if (sawchk(I, wide ? 2u : 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, wide ? 2u : 1u, &x);
    b = un ? LT_NV_RZ
           : sasrc(I->op, &I->ops[2], SA_IMM1, wide ? 2u : 1u, &x);
    lt_nvlop(w, d, a, b, LT_NV_RZ, l);
    safire(w, &x, 0u);
    if (!wide) return;
    lt_nvlop(w, d + 1u, a + 1u, un ? LT_NV_RZ : b + 1u, LT_NV_RZ, l);
    safire(w, &x, 0u);
}

static void saal32(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    b = (I->num_uses > 1u) ? sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x)
                           : LT_NV_RZ;
    switch (I->op) {
    case NV_ADD_U32: case NV_ADD_S32:
        lt_nvadd(w, d, a, b, 0u); break;
    case NV_SUB_U32: case NV_SUB_S32:
        lt_nvadd(w, d, a, b, 1u); break;
    case NV_NEG_S32:
        lt_nvadd(w, d, LT_NV_RZ, a, 1u); break;
    case NV_MUL_LO_U32:
        lt_nvmad(w, d, a, b, LT_NV_RZ, 0u, 0u); break;
    case NV_MUL_LO_S32:
        lt_nvmad(w, d, a, b, LT_NV_RZ, 0u, 1u); break;
    case NV_MUL_HI_U32:
        lt_nvmad(w, d, a, b, LT_NV_RZ, 1u, 0u); break;
    case NV_MUL_HI_S32:
        lt_nvmad(w, d, a, b, LT_NV_RZ, 1u, 1u); break;
    case NV_SHL_B32:
        lt_nvshf(w, d, a, b, LT_NV_RZ, 3u, 0u, 0u); break;
    case NV_SHR_U32:
        lt_nvshf(w, d, LT_NV_RZ, b, a, 3u, 1u, 1u); break;
    case NV_SHR_S32:
        lt_nvshf(w, d, LT_NV_RZ, b, a, 2u, 1u, 1u); break;
    case NV_ADD_F32:
        lt_nvfad(w, d, a, b, 0u); break;
    case NV_SUB_F32:
        lt_nvfad(w, d, a, b, 1u); break;
    case NV_MUL_F32:
        lt_nvfmu(w, d, a, b); break;
    case NV_NEG_F32:
        lt_nvlpi(w, d, a, 0x80000000u, 0x3Cu); break;
    case NV_ABS_F32:
        lt_nvlpi(w, d, a, 0x7FFFFFFFu, 0xC0u); break;
    case NV_POPC_B32:
        lt_nvpop(w, d, a); safire(w, &x, 1u); return;
    case NV_BREV_B32:
        lt_nvbrv(w, d, a); safire(w, &x, 1u); return;
    default:
        sabad(I->op, BC_E601); return;
    }
    safire(w, &x, 0u);
}

static void sash64(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b, rt, sg, ty;

    memset(&x, 0, sizeof x);
    if (I->ops[1].kind != (uint8_t)NV_MOP_REG
        || savw(I->ops[1].rfile) != 2u) {
        sabad(I->op, BC_E611);
        return;
    }
    d  = sadef(I, &x);
    a  = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    b  = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    rt = (I->op == (uint16_t)NV_SHL_B64) ? 0u : 1u;
    sg = (I->op == (uint16_t)NV_SHR_S32
       || I->op == (uint16_t)NV_SHR_S64) ? 1u : 0u;
    ty = 1u - sg;
    if (rt != 0u) lt_nvshf(w, d, a, b, a + 1u, ty, 1u, 0u);
    else          lt_nvshf(w, d, a, b, LT_NV_RZ, 1u, 0u, 0u);
    safire(w, &x, 0u);
    if (rt != 0u) lt_nvshf(w, d + 1u, LT_NV_RZ, b, a + 1u, ty, 1u, 1u);
    else          lt_nvshf(w, d + 1u, a, b, a + 1u, 1u, 0u, 1u);
    safire(w, &x, 0u);
}

static void saclz(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    lt_nvflo(w, d, a);
    safire(w, &x, 1u);
    lt_nvadi(w, d, d, 31u, 1u);
    safire(w, &x, 0u);
}

static void safma(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b, c;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    c = sasrc(I->op, &I->ops[3], SA_IMM2, 1u, &x);
    lt_nvffm(w, d, a, b, c);
    safire(w, &x, 0u);
}

static void sasel(const nv_minst_t *I, int wide)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b, p;

    memset(&x, 0, sizeof x);
    if (sawchk(I, wide ? 2u : 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, wide ? 2u : 1u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, wide ? 2u : 1u, &x);
    p = saprd(&I->ops[3]);
    lt_nvsel(w, d, a, b, p, 0u);
    safire(w, &x, 0u);
    if (!wide) return;
    lt_nvsel(w, d + 1u, a + 1u, b + 1u, p, 0u);
    safire(w, &x, 0u);
}

static void saad64(uint32_t d, uint32_t a, uint32_t b, const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvadc(w, d, a, b, 0u);
    safire(w, x, 0u);
    lt_nvadx(w, d + 1u, a + 1u, b + 1u, 0u);
    safire(w, x, 0u);
}

static void sang64(uint32_t d, uint32_t s, const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvadd(w, d, LT_NV_RZ, s, 1u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, s, LT_NV_RZ, 2u, 0u);
    safire(w, x, 0u);
    lt_nvlop(w, d + 1u, s + 1u, LT_NV_RZ, LT_NV_RZ, 0x0Fu);
    safire(w, x, 0u);
    lt_nvsei(w, SA_TMP2, LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvadd(w, d + 1u, d + 1u, SA_TMP2, 0u);
    safire(w, x, 0u);
}

static void samu64(uint32_t d, uint32_t a, uint32_t b, const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvmad(w, d, a, b, LT_NV_RZ, 0u, 0u);
    safire(w, x, 0u);
    lt_nvmad(w, d + 1u, a, b, LT_NV_RZ, 1u, 0u);
    safire(w, x, 0u);
    lt_nvmad(w, d + 1u, a, b + 1u, d + 1u, 0u, 0u);
    safire(w, x, 0u);
    lt_nvmad(w, d + 1u, a + 1u, b, d + 1u, 0u, 0u);
    safire(w, x, 0u);
}

static void saal64(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint32_t d, a, b;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 2u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 2u, &x);
    samsr(&x.wr, SA_TMP0, 4u);
    samsr(&x.rd, SA_TMP0, 4u);
    samsr(&x.wr, SA_TMP2, 1u);
    samsr(&x.rd, SA_TMP2, 1u);
    if (I->op == (uint16_t)NV_ADD_U64) { saad64(d, a, b, &x); return; }
    if (I->op == (uint16_t)NV_SUB_S64) {
        sang64(SA_TMP0, b, &x);
        saad64(d, a, SA_TMP0, &x);
        return;
    }
    if (I->op == (uint16_t)NV_MUL_LO_U64) { samu64(d, a, b, &x); return; }
    sabad(I->op, BC_E601);
}

static void samad64(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint32_t d, a, b, c;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 2u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 2u, &x);
    c = sasrc(I->op, &I->ops[3], SA_IMM2, 2u, &x);
    samsr(&x.wr, SA_TMP0, 2u);
    samsr(&x.rd, SA_TMP0, 2u);
    samu64(SA_TMP0, a, b, &x);
    saad64(d, SA_TMP0, c, &x);
}

static void sacvt(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a;

    memset(&x, 0, sizeof x);
    if (I->ops[1].kind != (uint8_t)NV_MOP_REG
        || sadw(I) + savw(I->ops[1].rfile) != 3u
        || (I->op == (uint16_t)NV_CVT_U32_U64) != (sadw(I) == 1u)) {
        sabad(I->op, BC_E611);
        return;
    }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    if (I->op == (uint16_t)NV_CVT_U32_U64) {
        lt_nvmov(w, d, a);
        safire(w, &x, 0u);
        return;
    }
    lt_nvmov(w, d, a);
    safire(w, &x, 0u);
    if (I->op == (uint16_t)NV_CVT_U64_U32) {
        lt_nvmov(w, d + 1u, LT_NV_RZ);
        safire(w, &x, 0u);
        return;
    }
    lt_nvshi(w, d + 1u, LT_NV_RZ, 31u, a, 2u, 1u, 1u);
    safire(w, &x, 0u);
}

static uint32_t sacc(uint16_t op)
{
    switch (op) {
    case NV_SETP_EQ_U32: case NV_SETP_EQ_F32:
    case NV_SETP_EQ_F64: case NV_SETP_EQ_U64: return 2u;
    case NV_SETP_NE_U32: case NV_SETP_NE_F32:
    case NV_SETP_NE_F64: case NV_SETP_NE_U64: return 5u;
    case NV_SETP_LT_U32: case NV_SETP_LT_S32:
    case NV_SETP_LT_F32: case NV_SETP_LT_F64:
    case NV_SETP_LT_S64: case NV_SETP_LT_U64: return 1u;
    case NV_SETP_LE_U32: case NV_SETP_LE_S32:
    case NV_SETP_LE_F32: case NV_SETP_LE_F64:
    case NV_SETP_LE_S64: case NV_SETP_LE_U64: return 3u;
    case NV_SETP_GT_U32: case NV_SETP_GT_S32:
    case NV_SETP_GT_F32: case NV_SETP_GT_F64:
    case NV_SETP_GT_S64: case NV_SETP_GT_U64: return 4u;
    default: return 6u;
    }
}

static uint32_t sasg(uint16_t op)
{
    switch (op) {
    case NV_SETP_LT_S32: case NV_SETP_LE_S32:
    case NV_SETP_GT_S32: case NV_SETP_GE_S32: return 1u;
    default: return 0u;
    }
}

static void satp32(const nv_minst_t *I, int flt)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t p, a, b;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    p = sapd(I);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    if (flt) lt_nvftp(w, p, a, b, sacc(I->op));
    else     lt_nvstp(w, p, a, b, sacc(I->op), sasg(I->op));
    safire(w, &x, 0u);
}

static uint32_t sats64(uint16_t op)
{
    switch (op) {
    case NV_SETP_LT_S64: case NV_SETP_LE_S64:
    case NV_SETP_GT_S64: case NV_SETP_GE_S64: return 1u;
    default: return 0u;
    }
}

static void satp64(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t p, a, b, cmp = sacc(I->op), sg = sats64(I->op);

    memset(&x, 0, sizeof x);
    if (sawchk(I, 2u) != 0) { sabad(I->op, BC_E611); return; }
    p = sapd(I);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 2u, &x);
    lt_nvstp(w, p, a, b, cmp, 0u);
    safire(w, &x, 0u);
    lt_nvstx(w, p, a + 1u, b + 1u, cmp, sg, p);
    safire(w, &x, 0u);
}

static int sacvk(uint16_t op, uint32_t *sgn, uint32_t *dsz, uint32_t *ssz)
{
    switch (op) {
    case NV_CVT_F32_S32: *sgn = 1u; *dsz = 2u; *ssz = 2u; return 0;
    case NV_CVT_F32_U32: *sgn = 0u; *dsz = 2u; *ssz = 2u; return 0;
    case NV_CVT_F64_S32: *sgn = 1u; *dsz = 3u; *ssz = 2u; return 0;
    case NV_CVT_F64_U32: *sgn = 0u; *dsz = 3u; *ssz = 2u; return 0;
    case NV_CVT_F32_S64: *sgn = 1u; *dsz = 2u; *ssz = 3u; return 0;
    case NV_CVT_F32_U64: *sgn = 0u; *dsz = 2u; *ssz = 3u; return 0;
    case NV_CVT_F64_S64: *sgn = 1u; *dsz = 3u; *ssz = 3u; return 0;
    case NV_CVT_F64_U64: *sgn = 0u; *dsz = 3u; *ssz = 3u; return 0;
    case NV_CVT_S32_F32: *sgn = 1u; *dsz = 2u; *ssz = 2u; return 1;
    case NV_CVT_U32_F32: *sgn = 0u; *dsz = 2u; *ssz = 2u; return 1;
    case NV_CVT_S32_F64: *sgn = 1u; *dsz = 2u; *ssz = 3u; return 1;
    case NV_CVT_U32_F64: *sgn = 0u; *dsz = 2u; *ssz = 3u; return 1;
    case NV_CVT_S64_F32: *sgn = 1u; *dsz = 3u; *ssz = 2u; return 1;
    case NV_CVT_U64_F32: *sgn = 0u; *dsz = 3u; *ssz = 2u; return 1;
    case NV_CVT_S64_F64: *sgn = 1u; *dsz = 3u; *ssz = 3u; return 1;
    case NV_CVT_U64_F64: *sgn = 0u; *dsz = 3u; *ssz = 3u; return 1;
    case NV_CVT_F32_F64: *sgn = 0u; *dsz = 2u; *ssz = 3u; return 2;
    case NV_CVT_F64_F32: *sgn = 0u; *dsz = 3u; *ssz = 2u; return 2;
    default:             *sgn = 0u; *dsz = 0u; *ssz = 0u; return -1;
    }
}

static void sacvtf(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, sgn, dsz, ssz, dw, aw;
    int kind = sacvk(I->op, &sgn, &dsz, &ssz);

    memset(&x, 0, sizeof x);
    dw = (dsz >= 3u) ? 2u : 1u;
    aw = (ssz >= 3u) ? 2u : 1u;
    if (kind < 0 || I->ops[1].kind != (uint8_t)NV_MOP_REG
        || sadw(I) != dw || savw(I->ops[1].rfile) != aw) {
        sabad(I->op, BC_E611);
        return;
    }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, aw, &x);
    if (kind == 0)      lt_nvi2f(w, d, a, sgn, dsz, ssz);
    else if (kind == 1) lt_nvf2i(w, d, a, sgn, dsz, ssz);
    else                lt_nvf2f(w, d, a, dsz, ssz, 0u);
    safire(w, &x, 1u);
}

static uint32_t samfu(uint16_t op)
{
    switch (op) {
    case NV_COS_F32:  return 0u;
    case NV_SIN_F32:  return 1u;
    case NV_EX2_F32:  return 2u;
    case NV_LG2_F32:  return 3u;
    case NV_RCP_F32:  return 4u;
    case NV_RSQ_F32:  return 5u;
    case NV_SQRT_F32: return 8u;
    default:          return 64u;
    }
}

static uint32_t saturn(uint32_t a, lt_nrw_t *x)
{
    lt_nrw_t y = *x;
    uint64_t w[2];

    samat(SA_IMM1, 0x3E22F983u, 1u);
    samsr(&y.rd, SA_IMM1, 1u);
    samsr(&y.wr, SA_IMM1, 1u);
    lt_nvfmu(w, SA_IMM1, a, SA_IMM1);
    safire(w, &y, 0u);
    samsr(&x->rd, SA_IMM1, 1u);
    return SA_IMM1;
}

static void samuf(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, f = samfu(I->op);

    memset(&x, 0, sizeof x);
    if (f >= 64u || sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    if (f < 2u) a = saturn(a, &x);
    lt_nvmuf(w, d, a, f);
    safire(w, &x, 1u);
}

#define SA_DW  1u
#define SCT(k) ((uint32_t)(k))
#define SCD(k) ((uint32_t)(LT_NV_D0 + 2u * (k)))

static void sadcon(const lt_nrw_t *x, uint32_t d, uint32_t hi)
{
    uint64_t w[2];

    lt_nvmovi(w, d, 0u);
    safire(w, x, 0u);
    lt_nvmovi(w, d + 1u, hi);
    safire(w, x, 0u);
}

static void sadld(const lt_nrw_t *x, uint32_t d, const nv_opnd_t *o)
{
    uint64_t w[2];

    if (o->kind == (uint8_t)NV_MOP_REG) lt_nvmov(w, d, sarg(o));
    else                                lt_nvmovi(w, d, (uint32_t)o->imm);
    safire(w, x, 0u);
}

static int saiop(const nv_opnd_t *o)
{
    return o->kind == (uint8_t)NV_MOP_REG || o->kind == (uint8_t)NV_MOP_IMM;
}

static void sadiv32(const nv_minst_t *I, const lt_nvsr_t *r)
{
    lt_nrw_t y;
    uint64_t w[2];
    const nv_opnd_t *ox = &I->ops[1], *oy = &I->ops[2];
    uint32_t d;

    if (!saiop(ox) || !saiop(oy)) {
        sabad(I->op, BC_E609);
        return;
    }
    d = sarg(&I->ops[0]);
    memset(&y, 0, sizeof y);
    samsr(&y.rd, 0u, LT_NV_NSCR);
    samsr(&y.wr, 0u, LT_NV_NSCR);
    if (ox->kind == (uint8_t)NV_MOP_REG) samsr(&y.rd, sarg(ox), 1u);
    if (oy->kind == (uint8_t)NV_MOP_REG) samsr(&y.rd, sarg(oy), 1u);
    samsr(&y.wr, d, 1u);
    sadld(&y, SCD(5u), ox);
    sadld(&y, SCD(5u) + 1u, oy);
    sablk(r);
    lt_nvmov(w, d, SCT(3u));
    safire(w, &y, 0u);
}

static void safdiv(const nv_minst_t *I)
{
    lt_nrw_t y;
    uint64_t w[2];
    uint32_t d;

    if (!saiop(&I->ops[1]) || !saiop(&I->ops[2])) {
        sabad(I->op, BC_E609);
        return;
    }
    d = sarg(&I->ops[0]);
    memset(&y, 0, sizeof y);
    samsr(&y.rd, 0u, LT_NV_NSCR);
    samsr(&y.wr, 0u, LT_NV_NSCR);
    if (I->ops[1].kind == (uint8_t)NV_MOP_REG)
        samsr(&y.rd, sarg(&I->ops[1]), 1u);
    if (I->ops[2].kind == (uint8_t)NV_MOP_REG)
        samsr(&y.rd, sarg(&I->ops[2]), 1u);
    samsr(&y.wr, d, 1u);
    sadld(&y, SCD(5u), &I->ops[1]);
    sadld(&y, SCD(5u) + 1u, &I->ops[2]);
    sablk(&lt_nvfdiv);
    lt_nvmov(w, d, SCT(3u));
    safire(w, &y, 0u);
}

static void sadpick(const lt_nrw_t *x, uint32_t d, uint32_t a, uint32_t b,
                    uint32_t p, uint32_t nt)
{
    uint32_t ah = (a == LT_NV_RZ) ? LT_NV_RZ : a + 1u;
    uint32_t bh = (b == LT_NV_RZ) ? LT_NV_RZ : b + 1u;
    uint64_t w[2];

    lt_nvsel(w, d, a, b, p, nt);
    safire(w, x, 0u);
    lt_nvsel(w, d + 1u, ah, bh, p, nt);
    safire(w, x, 0u);
}

static void saq64abs(const lt_nrw_t *x, uint32_t d, uint32_t s, uint32_t sh)
{
    uint64_t w[2];

    lt_nvadc(w, SCT(0u), LT_NV_RZ, s, 1u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), sh, LT_NV_RZ, LT_NV_RZ, 0x0Fu);
    safire(w, x, 0u);
    lt_nvadx(w, SCT(1u), LT_NV_RZ, SCT(1u), 0u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, sh, LT_NV_RZ, 1u, 1u);
    safire(w, x, 0u);
    lt_nvsel(w, d, SCT(0u), s, LT_NV_P0, 0u);
    safire(w, x, 0u);
    lt_nvsel(w, d + 1u, SCT(1u), sh, LT_NV_P0, 0u);
    safire(w, x, 0u);
}

static void saq64stp(const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvshi(w, SCT(0u), LT_NV_RZ, 31u, SCD(0u) + 1u, 3u, 1u, 1u);
    safire(w, x, 0u);
    lt_nvshi(w, SCD(0u) + 1u, SCD(0u), 1u, SCD(0u) + 1u, 1u, 0u, 1u);
    safire(w, x, 0u);
    lt_nvshi(w, SCD(0u), SCD(1u) + 1u, 1u, SCD(0u), 1u, 0u, 1u);
    safire(w, x, 0u);
    lt_nvshi(w, SCD(1u) + 1u, SCD(1u), 1u, SCD(1u) + 1u, 1u, 0u, 1u);
    safire(w, x, 0u);
    lt_nvshi(w, SCD(1u), SCD(1u), 1u, LT_NV_RZ, 3u, 0u, 0u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P1, SCD(0u), SCD(5u), 6u, 0u);
    safire(w, x, 0u);
    lt_nvstx(w, LT_NV_P0, SCD(0u) + 1u, SCD(5u) + 1u, 6u, 0u, LT_NV_P1);
    safire(w, x, 0u);
    lt_nvsei(w, SCT(1u), LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), SCT(0u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(1u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCD(1u), SCD(1u), SCT(1u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvsel(w, SCT(0u), SCD(5u), LT_NV_RZ, LT_NV_P0, 0u);
    safire(w, x, 0u);
    lt_nvsel(w, SCT(1u), SCD(5u) + 1u, LT_NV_RZ, LT_NV_P0, 0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), LT_NV_RZ, LT_NV_RZ, 0x0Fu);
    safire(w, x, 0u);
    lt_nvadc(w, SCD(0u), SCD(0u), SCT(0u), 1u);
    safire(w, x, 0u);
    lt_nvadx(w, SCD(0u) + 1u, SCD(0u) + 1u, SCT(1u), 0u);
    safire(w, x, 0u);
}

static void saq64lop(const lt_nrw_t *x)
{
    uint8_t  g = sast.gate;
    uint32_t hd;
    uint64_t w[2];

    lt_nvmovi(w, SCT(3u), 64u);
    safire(w, x, 0u);
    sadrn();
    hd = sast.clen;
    saq64stp(x);
    sast.gate = (uint8_t)LT_NV_PT;
    lt_nvadi(w, SCT(3u), SCT(3u), 0xFFFFFFFFu, 0u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P1, SCT(3u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    sadrn();
    lt_nvbrp(w, ((int32_t)hd - (int32_t)sast.clen - 16) / 4, LT_NV_P1, 0u);
    safire(w, x, 0u);
    sast.gate = g;
}

static void saq64sgn(const lt_nrw_t *x, uint32_t d, uint32_t s, uint32_t sa,
                     uint32_t sb)
{
    uint64_t w[2];

    lt_nvadc(w, SCT(0u), LT_NV_RZ, s, 1u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), s + 1u, LT_NV_RZ, LT_NV_RZ, 0x0Fu);
    safire(w, x, 0u);
    lt_nvadx(w, SCT(1u), LT_NV_RZ, SCT(1u), 0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(2u), sa, sb, LT_NV_RZ, 0x3Cu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(2u), LT_NV_RZ, 1u, 1u);
    safire(w, x, 0u);
    lt_nvsel(w, d, SCT(0u), s, LT_NV_P0, 0u);
    safire(w, x, 0u);
    lt_nvsel(w, d + 1u, SCT(1u), s + 1u, LT_NV_P0, 0u);
    safire(w, x, 0u);
}

static uint32_t saq64in(const lt_nrw_t *x, const nv_opnd_t *o, uint32_t r)
{
    uint64_t w[2];

    if (o->kind == (uint8_t)NV_MOP_REG) return sarg(o);
    lt_nvmovi(w, r, (uint32_t)o->imm);
    safire(w, x, 0u);
    lt_nvmovi(w, r + 1u, (o->imm < 0) ? 0xFFFFFFFFu : 0u);
    safire(w, x, 0u);
    return r;
}

static void sadiv64(const nv_minst_t *I, int sg, int rem)
{
    lt_nrw_t y;
    uint64_t w[2];
    uint32_t d, a0, a1, b0, b1;

    if (!saiop(&I->ops[1]) || !saiop(&I->ops[2])) {
        sabad(I->op, BC_E609);
        return;
    }
    d  = sarg(&I->ops[0]);
    memset(&y, 0, sizeof y);
    samsr(&y.rd, 0u, LT_NV_NSCR);
    samsr(&y.wr, 0u, LT_NV_NSCR);
    a0 = saq64in(&y, &I->ops[1], SCD(3u)); a1 = a0 + 1u;
    b0 = saq64in(&y, &I->ops[2], SCD(4u)); b1 = b0 + 1u;
    samsr(&y.rd, a0, 2u);
    samsr(&y.rd, b0, 2u);
    samsr(&y.wr, d, 2u);
    if (sg != 0) {
        saq64abs(&y, SCD(1u), a0, a1);
        saq64abs(&y, SCD(5u), b0, b1);
    } else {
        lt_nvmov(w, SCD(1u), a0);
        safire(w, &y, 0u);
        lt_nvmov(w, SCD(1u) + 1u, a1);
        safire(w, &y, 0u);
        lt_nvmov(w, SCD(5u), b0);
        safire(w, &y, 0u);
        lt_nvmov(w, SCD(5u) + 1u, b1);
        safire(w, &y, 0u);
    }
    lt_nvmovi(w, SCD(0u), 0u);
    safire(w, &y, 0u);
    lt_nvmovi(w, SCD(0u) + 1u, 0u);
    safire(w, &y, 0u);
    saq64lop(&y);
    if (sg != 0)
        saq64sgn(&y, SCD(2u), rem ? SCD(0u) : SCD(1u), a1,
                 rem ? LT_NV_RZ : b1);
    else
        sadpick(&y, SCD(2u), rem ? SCD(0u) : SCD(1u), LT_NV_RZ,
                LT_NV_PT, 0u);
    lt_nvlop(w, SCT(0u), b0, b1, LT_NV_RZ, 0xFCu);
    safire(w, &y, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(0u), LT_NV_RZ, 5u, 0u);
    safire(w, &y, 0u);
    sadpick(&y, d, SCD(2u), LT_NV_RZ, LT_NV_P0, 0u);
}

static void sadexp(const lt_nrw_t *x, uint32_t d, uint32_t hi)
{
    uint64_t w[2];

    lt_nvshi(w, d, LT_NV_RZ, 20u, hi, 3u, 1u, 1u);
    safire(w, x, 0u);
    lt_nvlpi(w, d, d, 0x7FFu, 0xC0u);
    safire(w, x, 0u);
}

static void sadnrm(const lt_nrw_t *x, uint32_t d, uint32_t s, uint32_t e)
{
    uint64_t w[2];

    sadexp(x, SCT(0u), s + 1u);
    lt_nvstp(w, LT_NV_P0, SCT(0u), LT_NV_RZ, 2u, 0u);
    safire(w, x, 0u);
    lt_nvdmu(w, d, s, SCD(4u));
    safire(w, x, SA_DW);
    sadpick(x, d, d, s, LT_NV_P0, 0u);
    lt_nvsei(w, SCT(1u), LT_NV_RZ, 54u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    sadexp(x, SCT(0u), d + 1u);
    lt_nvadi(w, e, SCT(0u), 0xFFFFFC01u, 0u);
    safire(w, x, 0u);
    lt_nvadd(w, e, e, SCT(1u), 1u);
    safire(w, x, 0u);
    lt_nvlpi(w, d + 1u, d + 1u, 0x000FFFFFu, 0xC0u);
    safire(w, x, 0u);
    lt_nvlpi(w, d + 1u, d + 1u, 0x3FF00000u, 0xFCu);
    safire(w, x, 0u);
}

static void sadfst(const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvmovi(w, SCD(2u), 1u);
    safire(w, x, 0u);
    lt_nvmuf(w, SCD(2u) + 1u, SCD(1u) + 1u, 6u);
    safire(w, x, SA_DW);
    sadcon(x, SCD(3u), 0x3FF00000u);
    lt_nvdfm(w, SCD(4u), SCD(1u), SCD(2u), SCD(3u), 1u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(4u), SCD(4u), SCD(4u), SCD(4u), 0u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(2u), SCD(2u), SCD(4u), SCD(2u), 0u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(4u), SCD(1u), SCD(2u), SCD(3u), 1u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(2u), SCD(2u), SCD(4u), SCD(2u), 0u);
    safire(w, x, SA_DW);
    lt_nvdmu(w, SCD(4u), SCD(0u), SCD(2u));
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(5u), SCD(1u), SCD(4u), SCD(0u), 1u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(3u), SCD(2u), SCD(5u), SCD(4u), 0u);
    safire(w, x, SA_DW);
    lt_nvdfm(w, SCD(5u), SCD(1u), SCD(3u), SCD(0u), 1u);
    safire(w, x, SA_DW);
}

static void sadtrn(const lt_nrw_t *x)
{
    uint64_t w[2];

    lt_nvmovi(w, SCT(0u), 1u);
    safire(w, x, 0u);
    lt_nvmovi(w, SCT(1u), 0xFFFFFFFFu);
    safire(w, x, 0u);
    lt_nvadc(w, SCD(1u), SCD(3u), SCT(0u), 1u);
    safire(w, x, 0u);
    lt_nvadx(w, SCD(1u) + 1u, SCD(3u) + 1u, SCT(1u), 0u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P1, SCD(5u) + 1u, LT_NV_RZ, 1u, 1u);
    safire(w, x, 0u);
    sadpick(x, SCD(2u), SCD(1u), SCD(3u), LT_NV_P1, 0u);
    lt_nvlpi(w, SCT(2u), SCD(5u) + 1u, 0x7FFFFFFFu, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(2u), SCT(2u), SCD(5u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvlpi(w, SCD(2u) + 1u, SCD(2u) + 1u, 0x000FFFFFu, 0xC0u);
    safire(w, x, 0u);
    lt_nvlpi(w, SCD(2u) + 1u, SCD(2u) + 1u, 0x00100000u, 0xFCu);
    safire(w, x, 0u);
}

static void sadsub(const lt_nrw_t *x, uint32_t eb)
{
    uint64_t w[2];

    sadtrn(x);
    lt_nvadi(w, SCT(3u), eb, 1u, 1u);
    safire(w, x, 0u);
    lt_nvsti(w, LT_NV_P0, SCT(3u), 54u, 4u, 1u);
    safire(w, x, 0u);
    lt_nvsei(w, SCT(3u), SCT(3u), 54u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvshf(w, SCD(0u), SCD(2u), SCT(3u), SCD(2u) + 1u, 1u, 1u, 0u);
    safire(w, x, 0u);
    lt_nvshf(w, SCD(0u) + 1u, SCD(2u), SCT(3u), SCD(2u) + 1u, 1u, 1u, 1u);
    safire(w, x, 0u);
    lt_nvadi(w, SCT(0u), SCT(3u), 64u, 1u);
    safire(w, x, 0u);
    lt_nvshf(w, SCD(1u), SCD(2u), SCT(0u), SCD(2u) + 1u, 1u, 0u, 0u);
    safire(w, x, 0u);
    lt_nvshf(w, SCD(1u) + 1u, SCD(2u), SCT(0u), SCD(2u) + 1u, 1u, 0u, 1u);
    safire(w, x, 0u);
    lt_nvlpi(w, SCT(1u), SCD(1u) + 1u, 0x7FFFFFFFu, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), SCD(1u), SCT(2u), 0xFEu);
    safire(w, x, 0u);
    lt_nvlpi(w, SCT(0u), SCD(0u), 1u, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), SCT(0u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(1u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    lt_nvsei(w, SCT(1u), LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvshi(w, SCT(0u), LT_NV_RZ, 31u, SCD(1u) + 1u, 3u, 1u, 1u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), SCT(0u), LT_NV_RZ, 0xC0u);
    safire(w, x, 0u);
    lt_nvadc(w, SCD(0u), SCD(0u), SCT(1u), 0u);
    safire(w, x, 0u);
    lt_nvadx(w, SCD(0u) + 1u, SCD(0u) + 1u, LT_NV_RZ, 0u);
    safire(w, x, 0u);
}

static void sadscl(const lt_nrw_t *x, uint32_t d)
{
    uint64_t w[2];

    sadexp(x, SCT(0u), SCD(3u) + 1u);
    lt_nvadd(w, d, SCT(0u), SCT(2u), 0u);
    safire(w, x, 0u);
    lt_nvshi(w, SCT(3u), SCT(2u), 20u, LT_NV_RZ, 3u, 0u, 0u);
    safire(w, x, 0u);
    lt_nvmov(w, SCD(4u), SCD(3u));
    safire(w, x, 0u);
    lt_nvadd(w, SCD(4u) + 1u, SCD(3u) + 1u, SCT(3u), 0u);
    safire(w, x, 0u);
    sadsub(x, d);
    lt_nvstp(w, LT_NV_P0, d, LT_NV_RZ, 3u, 1u);
    safire(w, x, 0u);
    sadpick(x, SCD(4u), SCD(0u), SCD(4u), LT_NV_P0, 0u);
    lt_nvsti(w, LT_NV_P0, d, 2046u, 4u, 1u);
    safire(w, x, 0u);
    sadcon(x, SCD(5u), 0x7FF00000u);
    sadpick(x, SCD(4u), SCD(5u), SCD(4u), LT_NV_P0, 0u);
}

static void sadflg(const lt_nrw_t *x, uint32_t s, uint32_t z, uint32_t i,
                   uint32_t n)
{
    uint64_t w[2];

    lt_nvlpi(w, SCT(0u), s + 1u, 0x7FFFFFFFu, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(0u), s, LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(1u), LT_NV_RZ, 2u, 0u);
    safire(w, x, 0u);
    lt_nvsei(w, z, LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvlpi(w, SCT(1u), SCT(0u), 0x7FF00000u, 0x3Cu);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCT(1u), s, LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(1u), LT_NV_RZ, 2u, 0u);
    safire(w, x, 0u);
    lt_nvsei(w, i, LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvmovi(w, SCT(1u), 0x7FF00000u);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P1, s, LT_NV_RZ, 4u, 0u);
    safire(w, x, 0u);
    lt_nvstx(w, LT_NV_P0, SCT(0u), SCT(1u), 4u, 0u, LT_NV_P1);
    safire(w, x, 0u);
    lt_nvsei(w, SCT(0u), LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, x, 0u);
    lt_nvlop(w, n, n, SCT(0u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
}

static void sadspc(const lt_nrw_t *x, uint32_t d, uint32_t a, uint32_t b)
{
    uint64_t w[2];

    lt_nvmovi(w, SCD(2u), 0u);
    safire(w, x, 0u);
    sadflg(x, a, SCD(0u), SCD(0u) + 1u, SCD(2u));
    lt_nvlop(w, SCD(2u) + 1u, a + 1u, b + 1u, LT_NV_RZ, 0x3Cu);
    safire(w, x, 0u);
    lt_nvlpi(w, SCD(2u) + 1u, SCD(2u) + 1u, 0x80000000u, 0xC0u);
    safire(w, x, 0u);
    sadflg(x, b, SCD(1u), SCD(1u) + 1u, SCD(2u));
    lt_nvlop(w, SCT(0u), SCD(0u), SCD(1u), LT_NV_RZ, 0x30u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCD(1u) + 1u, SCD(0u) + 1u, LT_NV_RZ, 0x30u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(0u), SCT(0u), SCT(1u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(0u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    sadpick(x, SCD(4u), LT_NV_RZ, SCD(4u), LT_NV_P0, 0u);
    lt_nvlop(w, SCT(0u), SCD(1u), SCD(0u), LT_NV_RZ, 0x30u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCD(0u) + 1u, SCD(1u) + 1u, LT_NV_RZ, 0x30u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(0u), SCT(0u), SCT(1u), LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(0u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    sadcon(x, SCD(5u), 0x7FF00000u);
    sadpick(x, SCD(4u), SCD(5u), SCD(4u), LT_NV_P0, 0u);
    lt_nvlop(w, SCD(4u) + 1u, SCD(4u) + 1u, SCD(2u) + 1u, LT_NV_RZ, 0xFCu);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(0u), SCD(0u), SCD(1u), LT_NV_RZ, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(1u), SCD(0u) + 1u, SCD(1u) + 1u, LT_NV_RZ, 0xC0u);
    safire(w, x, 0u);
    lt_nvlop(w, SCT(0u), SCT(0u), SCT(1u), SCD(2u), 0xFEu);
    safire(w, x, 0u);
    lt_nvstp(w, LT_NV_P0, SCT(0u), LT_NV_RZ, 5u, 0u);
    safire(w, x, 0u);
    sadcon(x, SCD(5u), 0x7FF80000u);
    sadpick(x, d, SCD(5u), SCD(4u), LT_NV_P0, 0u);
}

static void safd64(const nv_minst_t *I)
{
    lt_nrw_t y;
    uint64_t w[2];
    uint32_t d, a, b;

    if (I->ops[1].kind != (uint8_t)NV_MOP_REG
        || I->ops[2].kind != (uint8_t)NV_MOP_REG) {
        sabad(I->op, BC_E609);
        return;
    }
    if (sawchk(I, 2u) != 0) { sabad(I->op, BC_E611); return; }
    d = sarg(&I->ops[0]);
    a = sarg(&I->ops[1]);
    b = sarg(&I->ops[2]);
    memset(&y, 0, sizeof y);
    samsr(&y.rd, 0u, LT_NV_NSCR);
    samsr(&y.wr, 0u, LT_NV_NSCR);
    samsr(&y.rd, a, 2u);
    samsr(&y.rd, b, 2u);
    samsr(&y.rd, d, 2u);
    samsr(&y.wr, d, 2u);
    sadcon(&y, SCD(4u), 0x43500000u);
    sadnrm(&y, SCD(0u), a, SCT(2u));
    sadnrm(&y, SCD(1u), b, SCT(3u));
    lt_nvadd(w, SCT(2u), SCT(2u), SCT(3u), 1u);
    safire(w, &y, 0u);
    sadfst(&y);
    sadscl(&y, d);
    sadspc(&y, d, a, b);
}

static uint32_t sasmd(uint16_t op)
{
    switch (op) {
    case NV_SHFL_UP:   return 1u;
    case NV_SHFL_DOWN: return 2u;
    case NV_SHFL_XOR:  return 3u;
    default:           return 0u;
    }
}

static void sashf(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, l;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    l = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    lt_nvsfl(w, d, LT_NV_PT, a, l, I->flags, sasmd(I->op));
    safire(w, &x, 1u);
}

static void salea(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, f = safrl();

    memset(&x, 0, sizeof x);
    if (sadw(I) != 2u) { sabad(I->op, BC_E611); return; }
    if (I->ops[1].kind != (uint8_t)NV_MOP_IMM || I->ops[1].imm < 0
        || (uint32_t)I->ops[1].imm > sast.F->lcl_bytes) {
        sabad(I->op, BC_E609);
        return;
    }
    d = sadef(I, &x);
    lt_nvmovc(w, d, 0u, SA_STK);
    safire(w, &x, 0u);
    if (safra() != 0u) {
        lt_nvlpi(w, d, d, ~(safra() - 1u), 0xC0u);
        safire(w, &x, 0u);
    }
    lt_nvadi(w, d, d, (uint32_t)I->ops[1].imm - f, 0u);
    safire(w, &x, 0u);
    lt_nvmovi(w, d + 1u, 0u);
    safire(w, &x, 0u);
}

static void sacvl(const nv_minst_t *I, uint32_t at)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, s;

    memset(&x, 0, sizeof x);
    if (sadw(I) != 2u || sawchk(I, 2u) != 0) {
        sabad(I->op, BC_E611);
        return;
    }
    d = sadef(I, &x);
    s = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    samsr(&x.wr, SA_TMP0, 2u);
    samsr(&x.rd, SA_TMP0, 2u);
    lt_nvmovc(w, SA_TMP0, 0u, at);
    safire(w, &x, 0u);
    lt_nvmovc(w, SA_TMP0 + 1u, 0u, at + 4u);
    safire(w, &x, 0u);
    saad64(d, s, SA_TMP0, &x);
}

static void samnx(const nv_minst_t *I, int mx)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a, b;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    b = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    lt_nvftp(w, LT_NV_P0, a, b, mx ? 4u : 1u);
    safire(w, &x, 0u);
    lt_nvsel(w, d, a, b, LT_NV_P0, 0u);
    safire(w, &x, 0u);
    lt_nvftp(w, LT_NV_P0, a, b, 8u);
    safire(w, &x, 0u);
    lt_nvsei(w, d, d, 0x7FC00000u, LT_NV_P0, 1u);
    safire(w, &x, 0u);
}

static void savote(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    if (I->ops[0].kind != (uint8_t)NV_MOP_REG
        || I->ops[0].rfile != (uint8_t)NV_RF_PRED
        || I->ops[1].kind != (uint8_t)NV_MOP_REG
        || I->ops[1].rfile != (uint8_t)NV_RF_PRED) {
        sabad(I->op, BC_E611);
        return;
    }
    lt_nvvot(w, LT_NV_RZ, sapd(I), saprd(&I->ops[1]), 0u,
             I->op == (uint16_t)NV_VOTE_ANY ? 1u : 0u);
    safire(w, &x, 0u);
}

static void satrap(void)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    lt_nvbpt(w);
    safire(w, &x, 0u);
}

static void sadsh(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, base;

    memset(&x, 0, sizeof x);
    if (sadw(I) != 2u) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    base = (sast.F->lds_bytes + 15u) & ~15u;
    lt_nvmovi(w, d, base);
    safire(w, &x, 0u);
    lt_nvmovi(w, d + 1u, 0u);
    safire(w, &x, 0u);
}

static uint32_t saaop(uint16_t op)
{
    switch (op) {
    case NV_ATOM_ADD_U32:  return 0u;
    case NV_ATOM_AND_B32:  return 5u;
    case NV_ATOM_OR_B32:   return 6u;
    case NV_ATOM_XOR_B32:  return 7u;
    case NV_ATOM_XCHG_B32: return 8u;
    default:               return 0xFFu;
    }
}

static uint32_t saord(int at)
{
    if (sast.M->sm < 80u) return at ? 0xAu : 0x7u;
    return at ? 0x7u : 0x0u;
}

static void saatom(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, ra, rv, aop = saaop(I->op);

    memset(&x, 0, sizeof x);
    if (aop == 0xFFu) { sabad(I->op, BC_E601); return; }
    if (I->ops[1].kind != (uint8_t)NV_MOP_REG
        || I->ops[1].rfile != (uint8_t)NV_RF_U64
        || I->ops[2].kind != (uint8_t)NV_MOP_REG) {
        sabad(I->op, BC_E611);
        return;
    }
    d  = sadef(I, &x);
    ra = sasrc(I->op, &I->ops[1], SA_IMM0, 2u, &x);
    rv = sasrc(I->op, &I->ops[2], SA_IMM1, 1u, &x);
    lt_nvatg(w, d, ra, rv, 0u, aop, 0u, saord(1));
    safire(w, &x, 3u);
}

static void sarelc(uint32_t at, uint32_t gi, uint32_t kind, uint8_t hi,
                   uint32_t add)
{
    if (sast.rltot >= LT_MAX_NVREL) { sast.nbad++; return; }
    sast.rlp[sast.rltot].at = at;
    sast.rlp[sast.rltot].gi = gi;
    sast.rlp[sast.rltot].add = add;
    sast.rlp[sast.rltot].hi = hi;
    sast.rlp[sast.rltot].kind = (uint8_t)kind;
    sast.rltot++;
    sast.nrl++;
}

static void sarel(uint32_t at, uint32_t gi, uint8_t hi)
{
    sarelc(at, gi, LT_NV_RGLB, hi, 0u);
}

static void saglb(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, gi;

    memset(&x, 0, sizeof x);
    if (sadw(I) != 2u || I->ops[1].kind != (uint8_t)NV_MOP_IMM
        || I->ops[1].imm < 0) { sabad(I->op, BC_E611); return; }
    gi = (uint32_t)I->ops[1].imm;
    if (gi >= sast.ng || sast.rltot + 2u > LT_MAX_NVREL) {
        sabad(I->op, BC_E609);
        return;
    }
    d = sadef(I, &x);
    sarel(sast.clen, gi, 0u);
    lt_nvmovi(w, d, 0u);
    safire(w, &x, 0u);
    sarel(sast.clen, gi, 1u);
    lt_nvmovi(w, d + 1u, 0u);
    safire(w, &x, 0u);
}

static uint32_t saslot(uint8_t rf)
{
    return (rf == (uint8_t)NV_RF_U64 || rf == (uint8_t)NV_RF_F64) ? 2u : 1u;
}

static uint32_t saaoff(const nv_call_t *C, uint32_t k)
{
    uint32_t o = 0u;

    for (uint32_t i = 0; i <= k; i++) {
        uint32_t n = saslot(C->args[i].rfile);

        o = (o + n - 1u) & ~(n - 1u);
        if (i < k) o += n;
    }
    return o;
}

static void samove(uint32_t r, const nv_opnd_t *o, uint32_t n, lt_nrw_t *x)
{
    uint64_t w[2];

    samsr(&x->wr, r, n);
    if (o->kind == (uint8_t)NV_MOP_REG) {
        uint32_t s = sarg(o);

        samsr(&x->rd, s, n);
        lt_nvmov(w, r, s);
        safire(w, x, 0u);
        if (n == 2u) { lt_nvmov(w, r + 1u, s + 1u); safire(w, x, 0u); }
        return;
    }
    lt_nvmovi(w, r, (uint32_t)o->imm);
    safire(w, x, 0u);
    if (n == 2u) {
        lt_nvmovi(w, r + 1u, (o->imm < 0) ? 0xFFFFFFFFu : 0u);
        safire(w, x, 0u);
    }
}

static int saargs(const nv_call_t *C, lt_nrw_t *x)
{
    for (uint32_t k = 0; k < C->nargs && k < NV_MAX_CARG; k++) {
        uint32_t n = saslot(C->args[k].rfile);
        uint32_t o = saaoff(C, k);

        if (o + n > LT_NV_NARG) {
            (void)be_fail(BC_E545, "nvptx", "device call argument registers",
                          (unsigned)(LT_NV_NARG * 4u));
            sast.nbad++;
            return 1;
        }
        if (C->args[k].kind != (uint8_t)NV_MOP_REG
            && C->args[k].kind != (uint8_t)NV_MOP_IMM) {
            sabad((uint16_t)NV_CALL, BC_E609);
            return 1;
        }
        samove(LT_NV_ARG0 + o, &C->args[k], n, x);
    }
    return 0;
}

static void sacret(const nv_call_t *C)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, n;

    if (C->hasret == 0u || C->ret.kind != (uint8_t)NV_MOP_REG) return;
    memset(&x, 0, sizeof x);
    d = sarg(&C->ret);
    n = saslot(C->ret.rfile);
    samsr(&x.rd, LT_NV_ARG0, n);
    samsr(&x.wr, d, n);
    lt_nvmov(w, d, LT_NV_ARG0);
    safire(w, &x, 0u);
    if (n == 2u) { lt_nvmov(w, d + 1u, LT_NV_ARG0 + 1u); safire(w, &x, 0u); }
}

static void sastkp(void)
{
    uint64_t w[2];

    lt_nvmovc(w, LT_NV_R1, 0u, SA_STK);
    sacfp(w);
    lt_nvadi(w, LT_NV_R1, LT_NV_R1, 0u - sast.k.lmem, 0u);
    sacfp(w);
}

static void sacall(const nv_minst_t *I)
{
    const nv_call_t *C = &sast.M->calls[I->flags % NV_MAX_CALL];
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t g, ci = 0u, at;
    uint32_t kd = (C->vprt != 0u) ? LT_NV_RVPF : LT_NV_RTGT;

    memset(&x, 0, sizeof x);
    if (sast.isfn != 0u) {
        (void)be_fail(BC_E541, "nvptx",
                      "a device function that itself calls, whose return "
                      "address has nowhere to spill");
        sast.nbad++;
        return;
    }
    if (C->vprt == 0u) {
        if (C->fn >= BIR_MAX_FUNCS) { sabad(I->op, BC_E609); return; }
        g = sast.fofm[C->fn];
        if (g >= sast.M->num_mfunc) { sabad(I->op, BC_E609); return; }
        ci = sast.fmap[g];
    }
    if (ci == SA_NOIX || sast.rltot + 3u > LT_MAX_NVREL) {
        sabad(I->op, BC_E609);
        return;
    }
    if (saargs(C, &x) != 0) return;

    sast.gate = (uint8_t)LT_NV_PT;
    sadrn();
    if (C->vprt != 0u) sastkp();
    at = sast.clen + 48u;
    samsr(&x.wr, LT_NV_R20, 2u);
    sarelc(sast.clen, ci, LT_NV_RRET, 0u, at);
    lt_nvmovi(w, LT_NV_R20, 0u);
    safire(w, &x, 0u);
    sarelc(sast.clen, ci, LT_NV_RRET, 1u, at);
    lt_nvmovi(w, LT_NV_R21, 0u);
    safire(w, &x, 0u);
    sarelc(sast.clen, ci, kd, 0u, 0u);
    lt_nvcall(w);
    sacfp(w);
    sacret(C);
}

static void saretp(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint32_t n;

    memset(&x, 0, sizeof x);
    if (I->ops[0].kind != (uint8_t)NV_MOP_REG
        && I->ops[0].kind != (uint8_t)NV_MOP_IMM) {
        sabad(I->op, BC_E609);
        return;
    }
    n = savw(I->ops[0].rfile);
    samove(LT_NV_ARG0, &I->ops[0], n, &x);
}

static uint32_t sarm(uint16_t op)
{
    switch (op) {
    case NV_FLOOR_F32: return 1u;
    case NV_CEIL_F32:  return 2u;
    case NV_TRUNC_F32: return 3u;
    default:           return 0u;
    }
}

static void sarnd(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    lt_nvfrn(w, d, a, sarm(I->op));
    safire(w, &x, 1u);
    lt_nvftp(w, LT_NV_P0, d, d, 8u);
    safire(w, &x, 0u);
    lt_nvsei(w, d, d, 0x7FC00000u, LT_NV_P0, 1u);
    safire(w, &x, 0u);
}

static void sahalf(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, s;

    memset(&x, 0, sizeof x);
    if (I->ops[1].kind != (uint8_t)NV_MOP_REG
        || savw(I->ops[1].rfile) != 1u
        || sadw(I) != (I->op == (uint16_t)NV_CVT_F64_F16 ? 2u : 1u)) {
        sabad(I->op, BC_E611);
        return;
    }
    d = sadef(I, &x);
    s = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    switch (I->op) {
    case NV_CVT_F32_F16:  lt_nvh2f(w, d, s); break;
    case NV_CVT_F16_F32:
        if (sast.M->sm < 80u) lt_nvf2f(w, d, s, 1u, 2u, 0u);
        else                  lt_nvf2h(w, d, s, 0u);
        break;
    case NV_CVT_BF16_F32: lt_nvf2h(w, d, s, 1u); break;
    case NV_CVT_F32_BF16: lt_nvshi(w, d, s, 16u, LT_NV_RZ, 3u, 0u, 0u); break;
    default:
        samsr(&x.rd, SA_TMP0, 1u);
        samsr(&x.wr, SA_TMP0, 1u);
        lt_nvh2f(w, SA_TMP0, s);
        safire(w, &x, 0u);
        lt_nvf2f(w, d, SA_TMP0, 3u, 2u, 0u);
        safire(w, &x, 1u);
        return;
    }
    safire(w, &x, 0u);
}

static void sacv16(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, a;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    d = sadef(I, &x);
    a = sasrc(I->op, &I->ops[1], SA_IMM0, 1u, &x);
    if (I->op != (uint16_t)NV_CVT_S32_S16) {
        lt_nvlpi(w, d, a, 0xFFFFu, 0xC0u);
        safire(w, &x, 0u);
        return;
    }
    lt_nvshi(w, d, a, 16u, LT_NV_RZ, 3u, 0u, 0u);
    safire(w, &x, 0u);
    lt_nvshi(w, d, LT_NV_RZ, 16u, d, 2u, 1u, 1u);
    safire(w, &x, 0u);
}

static uint32_t sats(uint16_t op)
{
    switch (op) {
    case NV_LD_GLB_U8:  case NV_ST_GLB_U8:
    case NV_LD_SHR_U8:  case NV_ST_SHR_U8:
    case NV_LD_LOC_U8:  case NV_ST_LOC_U8:  return 0u;
    case NV_LD_GLB_U16: case NV_ST_GLB_U16:
    case NV_LD_GLB_B16: case NV_ST_GLB_B16:
    case NV_LD_SHR_U16: case NV_ST_SHR_U16:
    case NV_LD_SHR_B16: case NV_ST_SHR_B16:
    case NV_LD_LOC_U16: case NV_ST_LOC_U16:
    case NV_LD_LOC_B16: case NV_ST_LOC_B16: return 2u;
    case NV_LD_GLB_U64: case NV_ST_GLB_U64:
    case NV_LD_GLB_F64: case NV_ST_GLB_F64:
    case NV_LD_LOC_U64: case NV_ST_LOC_U64:
    case NV_LD_LOC_F64: case NV_ST_LOC_F64: return 5u;
    default: return 4u;
    }
}

static void samem(const nv_minst_t *I, int sp, int st)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t t = sats(I->op);
    const nv_opnd_t *ao = st ? &I->ops[0] : &I->ops[1];
    const nv_opnd_t *vo = st ? &I->ops[1] : &I->ops[0];
    uint32_t ra, rv;

    memset(&x, 0, sizeof x);
    if (ao->kind != (uint8_t)NV_MOP_REG || vo->kind != (uint8_t)NV_MOP_REG) {
        sabad(I->op, BC_E609);
        return;
    }
    if (sp == 0 && ao->rfile != (uint8_t)NV_RF_U64) {
        sabad(I->op, BC_E611);
        return;
    }
    if (sp != 0 && ao->rfile != (uint8_t)NV_RF_U64
        && ao->rfile != (uint8_t)NV_RF_U32) {
        sabad(I->op, BC_E611);
        return;
    }
    if ((t == 5u) != (savw(vo->rfile) == 2u)) {
        sabad(I->op, BC_E611);
        return;
    }
    ra = sarg(ao);
    rv = sarg(vo);
    samsr(&x.rd, ra, savw(ao->rfile));
    if (st) samsr(&x.rd, rv, savw(vo->rfile));
    else    samsr(&x.wr, rv, savw(vo->rfile));
    if (sp == 1 && st)       lt_nvsts(w, ra, rv, 0u, t);
    else if (sp == 1)        lt_nvlds(w, rv, ra, 0u, t);
    else if (sp == 2 && st)  lt_nvstl(w, ra, rv, 0u, t);
    else if (sp == 2)        lt_nvldl(w, rv, ra, 0u, t);
    else if (st)         lt_nvstg(w, ra, rv, 0u, t, saord(0));
    else                 lt_nvldg(w, rv, ra, 0u, t, saord(0));
    if (sp == 0 && I->flags != 0u) lt_nvgen(w, st);
    safire(w, &x, st ? 2u : 3u);
}

static void sapld(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t d, o, n, po;

    memset(&x, 0, sizeof x);
    n = sadw(I);
    if ((I->op == (uint16_t)NV_LD_PARAM_U64
         || I->op == (uint16_t)NV_LD_PARAM_F64) != (n == 2u)) {
        sabad(I->op, BC_E611);
        return;
    }
    d = sadef(I, &x);
    if (I->ops[1].kind != (uint8_t)NV_MOP_IMM || I->ops[1].imm < 0
        || (uint32_t)I->ops[1].imm >= sast.k.np) {
        sabad(I->op, BC_E609);
        return;
    }
    po = (I->num_uses >= 2u && I->ops[2].kind == (uint8_t)NV_MOP_IMM
          && I->ops[2].imm > 0) ? (uint32_t)I->ops[2].imm : 0u;

    if (sast.isfn != 0u) {
        uint32_t s = LT_NV_ARG0 + (sast.pofs[I->ops[1].imm] + po) / 4u;

        lt_nvmov(w, d, s);
        safire(w, &x, 0u);
        if (n == 2u) { lt_nvmov(w, d + 1u, s + 1u); safire(w, &x, 0u); }
        return;
    }
    o = LT_NV_PBASE + sast.pofs[I->ops[1].imm] + po;
    lt_nvmovc(w, d, 0u, o & ~3u);
    safire(w, &x, 0u);
    if ((o & 3u) != 0u) {
        lt_nvshi(w, d, LT_NV_RZ, (o & 3u) * 8u, d, 3u, 1u, 1u);
        safire(w, &x, 0u);
    }
    if (I->op == (uint16_t)NV_LD_PARAM_B16 || I->flags != 0u) {
        lt_nvlpi(w, d, d, I->flags != 0u ? 0xFFu : 0xFFFFu, 0xC0u);
        safire(w, &x, 0u);
    }
    if (n != 2u) return;
    lt_nvmovc(w, d + 1u, 0u, o + 4u);
    safire(w, &x, 0u);
}

static int sabkvia(uint32_t via)
{
    for (uint32_t i = 0; i < sast.cf.nbk; i++)
        if (sast.cf.bk[i].via == via) return 1;
    return 0;
}

static void sactl(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t p = LT_NV_PT;
    int32_t  lb;

    memset(&x, 0, sizeof x);
    if (I->op == (uint16_t)NV_BRA_PRED) p = saprd(&I->ops[0]);
    lb = (int32_t)satgt(I->op == (uint16_t)NV_BRA_PRED ? &I->ops[1]
                                                       : &I->ops[0]);
    if (I->op == (uint16_t)NV_BRA && sast.cf.cur + 1u == (uint32_t)lb &&
        sast.cf.rd[sast.cf.cur] == (uint16_t)LT_NV_NOIX &&
        sast.cf.back[sast.cf.cur] == 0u && !sabkvia(sast.cf.cur)) return;
    sast.gate = (uint8_t)LT_NV_PT;
    sabrk(sast.cf.cur, 1u, p);
    sadrn();
    sajmp(lb);
    lt_nvbrp(w, 0, p, 0u);
    safire(w, &x, 0u);
}

static void sabar(void)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    lt_nvsyn(w);
    sadrn();
    safire(w, &x, 0u);
}

static void sawsy(void)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    lt_nvwsy(w);
    sadrn();
    safire(w, &x, 0u);
}

static void sabrd(const nv_minst_t *I)
{
    int      cnt = I->op == (uint16_t)NV_BARRED_POPC;
    uint32_t op = cnt ? 0u : (I->op == (uint16_t)NV_BARRED_AND) ? 1u : 2u;
    lt_nrw_t x;
    uint64_t w[2];

    if (I->ops[0].kind != (uint8_t)NV_MOP_REG
        || I->ops[1].kind != (uint8_t)NV_MOP_REG
        || I->ops[1].rfile != (uint8_t)NV_RF_PRED
        || (I->ops[0].rfile == (uint8_t)NV_RF_PRED) == cnt) {
        sabad(I->op, BC_E611);
        return;
    }
    memset(&x, 0, sizeof x);
    lt_nvbrd(w, op, saprd(&I->ops[1]));
    sadrn();
    safire(w, &x, 0u);
    lt_nvbrr(w, cnt ? sadef(I, &x) : LT_NV_RZ, cnt ? LT_NV_PT : sapd(I));
    safire(w, &x, 1u);
    sadrn();
}

static void sasave(int st);

static void saquit(void)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    if (sast.isfn != 0u) {
        sasave(0);
        samsr(&x.rd, LT_NV_R20, 2u);
        lt_nvret(w, LT_NV_R20);
    } else {
        lt_nvexit(w);
    }
    safire(w, &x, 0u);
}

static void samb(const nv_minst_t *I)
{
    static const uint8_t sc[3] = { 0u, 2u, 3u };
    lt_nrw_t x;
    uint64_t w[2];
    uint8_t  g = sast.gate;

    memset(&x, 0, sizeof x);
    sast.gate = (uint8_t)LT_NV_PT;
    lt_nvmbr(w, sc[I->flags % 3u]);
    sadrn();
    safire(w, &x, 0u);
    sast.gate = g;
}

static void sansl(const nv_minst_t *I)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t s;

    memset(&x, 0, sizeof x);
    if (sawchk(I, 1u) != 0) { sabad(I->op, BC_E611); return; }
    s = sasrc(I->op, &I->ops[0], SA_IMM0, 1u, &x);
    lt_nvnsl(w, s);
    sadrn();
    safire(w, &x, 0u);
}

static int sapfx(const char *t, const char *p)
{
    uint32_t i = 0u;

    while (i < (uint32_t)BIR_ASM_TMPLZ && p[i] != '\0') {
        if (t[i] != p[i]) return 0;
        i++;
    }
    return 1;
}

static const char *saawhy(const char *t)
{
    if (sapfx(t, "mma.sync"))
        return "a warp matrix multiply in inline asm, whose SASS shape field "
               "no encoding source here records";
    if (sapfx(t, "cp.async"))
        return "a form of cp.async with no SASS form here";
    if (sapfx(t, "ldmatrix"))
        return "an ldmatrix shape with no SASS form here";
    return "an inline asm template with no SASS form here";
}

static int saaok(const nv_asm_t *A, uint32_t n)
{
    if (A->nops != n + 1u || (uint32_t)A->nout != n) return 0;
    for (uint32_t k = 0; k < n; k++) {
        if (A->ops[k].kind != (uint8_t)NV_MOP_REG) return 0;
        if (savw(A->ops[k].rfile) != 1u) return 0;
    }
    return A->ops[n].kind == (uint8_t)NV_MOP_REG;
}

static void saldsm(const nv_minst_t *I, const nv_asm_t *A, uint32_t n,
                   uint32_t tr)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t ra;

    memset(&x, 0, sizeof x);
    if (saaok(A, n) == 0) { sabad(I->op, BC_E609); return; }
    ra = sarg(&A->ops[n]);
    samsr(&x.rd, ra, savw(A->ops[n].rfile));
    samsr(&x.wr, SA_MAT, n);
    lt_nvldsm(w, SA_MAT, ra, 0u, n, tr);
    safire(w, &x, 3u);
    for (uint32_t k = 0; k < n; k++) {
        lt_nrw_t y;
        uint32_t d = sarg(&A->ops[k]);

        memset(&y, 0, sizeof y);
        samsr(&y.rd, SA_MAT + k, 1u);
        samsr(&y.wr, d, 1u);
        lt_nvmov(w, d, SA_MAT + k);
        safire(w, &y, 0u);
    }
}

/* ---- mma.sync: the forms ptxas output in the corpus pins down ---- */

typedef struct { uint8_t na, nb, nd, msz, dty, sty, imm; } samm_t;

static int samsh(const char *t, samm_t *m)
{
    static const struct { const char *p; samm_t m; } tab[] = {
        { "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
          { 4u, 2u, 4u, 1u, 1u, 0u, 0u } },
        { "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
          { 4u, 2u, 2u, 1u, 0u, 0u, 0u } },
        { "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
          { 4u, 2u, 4u, 1u, 1u, 1u, 0u } },
        { "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
          { 4u, 2u, 4u, 0u, 1u, 2u, 0u } },
        { "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32",
          { 2u, 1u, 4u, 0u, 0u, 0u, 1u } },
        { "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
          { 4u, 2u, 4u, 0u, 0u, 0u, 2u } },
    };

    for (uint32_t i = 0; i < sizeof tab / sizeof tab[0]; i++)
        if (sapfx(t, tab[i].p)) { *m = tab[i].m; return 1; }
    return 0;
}

/* a frame that holds one of these needs somewhere to stage the runs, and
   the block is reserved once for the whole function rather than per call. */
static int samany(const nv_module_t *M)
{
    for (uint32_t i = 0; i < sast.fn; i++) {
        const nv_minst_t *I = &M->minsts[sast.f0 + i];
        const nv_asm_t *A;
        samm_t m;

        if (I->op != (uint16_t)NV_ASM) continue;
        A = saaof(I);
        if (A == NULL || M->bir == NULL || A->tmpl >= M->bir->string_len)
            continue;
        if (samsh(M->bir->strings + A->tmpl, &m)) return 1;
    }
    return 0;
}

/* every operand arrives as its own value, so each run is copied into the
   staging block the frame reserved, the same way the AMD host stages a
   matmul before it can name one register for the run. */
static void samcp(uint32_t d, uint32_t sr, uint32_t n)
{
    uint64_t w[2];

    for (uint32_t k = 0; k < n; k++) {
        lt_nrw_t y;

        memset(&y, 0, sizeof y);
        samsr(&y.rd, sr + k, 1u);
        samsr(&y.wr, d + k, 1u);
        lt_nvmov(w, d + k, sr + k);
        safire(w, &y, 0u);
    }
}

static void samma(const nv_minst_t *I, const nv_asm_t *A, const samm_t *m)
{
    uint32_t b = sast.mbas, ab = b, bb = b + 8u, cb = b + 4u;
    uint32_t n = (uint32_t)m->na + m->nb + m->nd;
    uint64_t w[2];
    lt_nrw_t x;

    if (sast.M->sm < 80u) { sabad(I->op, BC_E601); return; }
    if (sast.mbas == 0u || (uint32_t)A->nout != m->nd
        || (uint32_t)A->nops != n) { sabad(I->op, BC_E609); return; }
    for (uint32_t k = 0; k < (uint32_t)A->nops; k++)
        if (A->ops[k].kind != (uint8_t)NV_MOP_REG) { sabad(I->op, BC_E609); return; }

    for (uint32_t k = 0; k < m->na; k++)
        samcp(ab + k, sarg(&A->ops[m->nd + k]), 1u);
    for (uint32_t k = 0; k < m->nb; k++)
        samcp(bb + k, sarg(&A->ops[m->nd + m->na + k]), 1u);
    for (uint32_t k = 0; k < m->nd; k++)
        samcp(cb + k, sarg(&A->ops[k]), 1u);

    memset(&x, 0, sizeof x);
    samsr(&x.rd, ab, m->na);
    samsr(&x.rd, bb, m->nb);
    samsr(&x.rd, cb, m->nd);
    samsr(&x.wr, cb, m->nd);
    if (m->imm != 0u) lt_nvimma(w, cb, ab, bb, cb, m->imm == 2u ? 1u : 0u);
    else              lt_nvhmma(w, cb, ab, bb, cb, m->msz, m->dty, m->sty);
    safire(w, &x, 0u);
    lt_nvmov(w, LT_NV_RZ, LT_NV_RZ);
    sacfp(w);
    for (uint32_t k = 0; k < m->nd; k++)
        samcp(sarg(&A->ops[k]), cb + k, 1u);
}

typedef struct { uint8_t ca, pf, ty, d, s; } sacp_t;

static int saeat(const char **t, const char *p)
{
    if (sapfx(*t, p) == 0) return 0;
    *t += strlen(p);
    return 1;
}

static int saref(const char **t, uint8_t *k)
{
    if (saeat(t, "[%") == 0 || **t < '0' || **t > '9') return 0;
    *k = (uint8_t)(**t - '0');
    (*t)++;
    return saeat(t, "], ");
}

static int sacps(const char *t, sacp_t *c)
{
    memset(c, 0, sizeof *c);
    if (saeat(&t, "cp.async.ca.shared"))      c->ca = 1u;
    else if (saeat(&t, "cp.async.cg.shared") == 0) return 0;
    (void)saeat(&t, "::cta");
    if (saeat(&t, ".global") == 0) return 0;
    if (saeat(&t, ".L2::64B"))       c->pf = 1u;
    else if (saeat(&t, ".L2::128B")) c->pf = 2u;
    else if (saeat(&t, ".L2::256B")) c->pf = 3u;
    if (saeat(&t, " ") == 0 || saref(&t, &c->d) == 0
        || saref(&t, &c->s) == 0) return 0;
    if (saeat(&t, "16"))                     c->ty = 6u;
    else if (c->ca != 0u && saeat(&t, "8")) c->ty = 5u;
    else if (c->ca != 0u && saeat(&t, "4")) c->ty = 4u;
    else return 0;
    return saeat(&t, ";") && *t == '\0';
}

static void sacpy(const nv_minst_t *I, const nv_asm_t *A, const sacp_t *c)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t rs, ra;

    if (sast.M->sm < 80u) { sabad(I->op, BC_E601); return; }
    if (A->nout != 0u || c->d >= A->nops || c->s >= A->nops
        || A->ops[c->d].kind != (uint8_t)NV_MOP_REG
        || A->ops[c->s].kind != (uint8_t)NV_MOP_REG
        || savw(A->ops[c->d].rfile) != 1u
        || savw(A->ops[c->s].rfile) != 2u) { sabad(I->op, BC_E609); return; }
    rs = sarg(&A->ops[c->d]);
    ra = sarg(&A->ops[c->s]);
    for (uint32_t k = 0; k < 3u && sast.cpg == 0u; k++) {
        lt_nvlds(w, LT_NV_RZ, LT_NV_RZ, 0u, 4u);
        lt_nvput(w, 15u, 15u, 1u);
        sacfp(w);
    }
    sast.cpg = 1u;
    memset(&x, 0, sizeof x);
    samsr(&x.rd, rs, 1u);
    samsr(&x.rd, ra, 2u);
    lt_nvcpa(w, rs, ra, c->ty, c->ca, c->pf);
    safire(w, &x, 2u);
}

static int sacpw(const nv_minst_t *I, const char *t)
{
    lt_nrw_t x;
    uint64_t w[2];

    if (saeat(&t, "cp.async.wait_all") == 0) {
        if (saeat(&t, "cp.async.wait_group ") == 0) return 0;
        if (*t < '0' || *t > '9') return 0;
        while (*t >= '0' && *t <= '9') t++;
    }
    if (strcmp(t, ";") != 0) return 0;
    if (sast.M->sm < 80u) { sabad(I->op, BC_E601); return 1; }
    memset(&x, 0, sizeof x);
    if (sast.bkd[0] != 0u) sast.pend |= 1u;
    lt_nvcpc(w);
    lt_nvbar(w, 0u);
    safire(w, &x, 0u);
    lt_nvcpw(w);
    safire(w, &x, 0u);
    return 1;
}

static void saasm(const nv_minst_t *I)
{
    const nv_asm_t *A = saaof(I);
    const char *t;

    if (A == NULL || sast.M->bir == NULL
        || A->tmpl >= sast.M->bir->string_len) {
        sabad(I->op, BC_E609);
        return;
    }
    t = sast.M->bir->strings + A->tmpl;
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x1.b16")) {
        saldsm(I, A, 1u, 0u); return;
    }
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x2.b16")) {
        saldsm(I, A, 2u, 0u); return;
    }
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x4.b16")) {
        saldsm(I, A, 4u, 0u); return;
    }
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x1.trans.b16")) {
        saldsm(I, A, 1u, 1u); return;
    }
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x2.trans.b16")) {
        saldsm(I, A, 2u, 1u); return;
    }
    if (sapfx(t, "ldmatrix.sync.aligned.m8n8.x4.trans.b16")) {
        saldsm(I, A, 4u, 1u); return;
    }
    {
        samm_t m;

        if (samsh(t, &m)) { samma(I, A, &m); return; }
    }
    {
        sacp_t c;

        if (sacps(t, &c)) { sacpy(I, A, &c); return; }
        if (sacpw(I, t) || strcmp(t, "cp.async.commit_group;") == 0) return;
    }
    (void)be_fail(BC_E541, "nvptx", saawhy(t));
    sast.nbad++;
}

static void samemc(const nv_minst_t *I)
{
    switch (I->op) {
    case NV_LD_GLB_U32: case NV_LD_GLB_U64:
    case NV_LD_GLB_F32: case NV_LD_GLB_F64:
    case NV_LD_GLB_U8:  case NV_LD_GLB_U16:
    case NV_LD_GLB_B16:                 samem(I, 0, 0); return;
    case NV_ST_GLB_U32: case NV_ST_GLB_U64:
    case NV_ST_GLB_F32: case NV_ST_GLB_F64:
    case NV_ST_GLB_U8:  case NV_ST_GLB_U16:
    case NV_ST_GLB_B16:                 samem(I, 0, 1); return;
    case NV_LD_SHR_U32: case NV_LD_SHR_F32:
    case NV_LD_SHR_U8:  case NV_LD_SHR_U16:
    case NV_LD_SHR_B16:                 samem(I, 1, 0); return;
    case NV_ST_SHR_U32: case NV_ST_SHR_F32:
    case NV_ST_SHR_U8:  case NV_ST_SHR_U16:
    case NV_ST_SHR_B16:                 samem(I, 1, 1); return;
    case NV_LD_LOC_U32: case NV_LD_LOC_U64:
    case NV_LD_LOC_F32: case NV_LD_LOC_F64:
    case NV_LD_LOC_U8:  case NV_LD_LOC_U16:
    case NV_LD_LOC_B16:                 samem(I, 2, 0); return;
    case NV_ST_LOC_U32: case NV_ST_LOC_U64:
    case NV_ST_LOC_F32: case NV_ST_LOC_F64:
    case NV_ST_LOC_U8:  case NV_ST_LOC_U16:
    case NV_ST_LOC_B16:                 samem(I, 2, 1); return;
    case NV_LD_PARAM_U32: case NV_LD_PARAM_U64:
    case NV_LD_PARAM_F32: case NV_LD_PARAM_F64:
    case NV_LD_PARAM_B16:               sapld(I); return;
    case NV_VOTE_ANY: case NV_VOTE_ALL: savote(I); return;
    case NV_BRA: case NV_BRA_PRED:      sactl(I); return;
    case NV_BAR_SYNC:                   sabar(); return;
    case NV_BARWARP:                    sawsy(); return;
    case NV_BARRED_OR: case NV_BARRED_AND:
    case NV_BARRED_POPC:                sabrd(I); return;
    case NV_MEMBAR:                     samb(I); return;
    case NV_NANOSLP:                    sansl(I); return;
    case NV_RET: case NV_EXIT:          saquit(); return;
    case NV_CALL:                       sacall(I); return;
    case NV_ASM:                        saasm(I); return;
    case NV_ST_RETP:                    saretp(I); return;
    case NV_SHFL_IDX: case NV_SHFL_UP:
    case NV_SHFL_DOWN: case NV_SHFL_XOR: sashf(I); return;
    case NV_LEA_LOCAL:                  salea(I); return;
    case NV_LEA_GLB:                    saglb(I); return;
    case NV_LEA_DSH:                    sadsh(I); return;
    case NV_CVTA_SHR:
        if (I->flags != 0u) { sacvl(I, 0x018u); return; }
        samov(I);
        return;
    case NV_CVTA_GLB:                   samov(I); return;
    case NV_CVTA_LOC:                   sacvl(I, 0x020u); return;
    case NV_TRAP:                       satrap(); return;
    case NV_ATOM_ADD_U32: case NV_ATOM_AND_B32: case NV_ATOM_OR_B32:
    case NV_ATOM_XOR_B32: case NV_ATOM_XCHG_B32: saatom(I); return;
    default:                            sabad(I->op, BC_E601); return;
    }
}

static void saext(const nv_minst_t *I)
{
    switch (I->op) {
    case NV_CVT_F32_S32: case NV_CVT_F32_U32:
    case NV_CVT_F64_S32: case NV_CVT_F64_U32:
    case NV_CVT_F32_S64: case NV_CVT_F32_U64:
    case NV_CVT_F64_S64: case NV_CVT_F64_U64:
    case NV_CVT_S32_F32: case NV_CVT_U32_F32:
    case NV_CVT_S32_F64: case NV_CVT_U32_F64:
    case NV_CVT_S64_F32: case NV_CVT_U64_F32:
    case NV_CVT_S64_F64: case NV_CVT_U64_F64:
    case NV_CVT_F32_F64: case NV_CVT_F64_F32: sacvtf(I); return;
    case NV_SQRT_F32: case NV_RSQ_F32: case NV_RCP_F32:
    case NV_SIN_F32: case NV_COS_F32:
    case NV_EX2_F32: case NV_LG2_F32:  samuf(I); return;
    case NV_DIV_U32:                    sadiv32(I, &lt_nvudiv); return;
    case NV_DIV_S32:                    sadiv32(I, &lt_nvsdiv); return;
    case NV_REM_U32:                    sadiv32(I, &lt_nvurem); return;
    case NV_REM_S32:                    sadiv32(I, &lt_nvsrem); return;
    case NV_DIV_U64:                    sadiv64(I, 0, 0); return;
    case NV_DIV_S64:                    sadiv64(I, 1, 0); return;
    case NV_REM_U64:                    sadiv64(I, 0, 1); return;
    case NV_REM_S64:                    sadiv64(I, 1, 1); return;
    case NV_DIV_F32:                    safdiv(I); return;
    case NV_DIV_F64:                    safd64(I); return;
    case NV_MAX_F32:                    samnx(I, 1); return;
    case NV_MIN_F32:                    samnx(I, 0); return;
    case NV_FLOOR_F32: case NV_CEIL_F32:
    case NV_TRUNC_F32: case NV_ROUND_F32: sarnd(I); return;
    case NV_CVT_F32_F16: case NV_CVT_F16_F32:
    case NV_CVT_F32_BF16: case NV_CVT_BF16_F32:
    case NV_CVT_F64_F16:                sahalf(I); return;
    case NV_CVT_U16_U32: case NV_CVT_U32_U16:
    case NV_CVT_S32_S16:                sacv16(I); return;
    default:                            samemc(I); return;
    }
}

static void sastep(const nv_minst_t *I)
{
    sast.cop = I->op;
    switch (I->op) {
    case NV_MOV_U32: case NV_MOV_U64:
    case NV_MOV_F32: case NV_MOV_F64:  samov(I); return;
    case NV_MOV_F64_LIT:               sadlit(I); return;
    case NV_AND_B32: case NV_OR_B32:
    case NV_XOR_B32:                   sabit(I, 0, 0); return;
    case NV_NOT_B32:                   sabit(I, 1, 0); return;
    case NV_AND_B64: case NV_OR_B64:
    case NV_XOR_B64:                   sabit(I, 0, 1); return;
    case NV_NOT_B64:                   sabit(I, 1, 1); return;
    case NV_ADD_U32: case NV_ADD_S32:
    case NV_SUB_U32: case NV_SUB_S32:
    case NV_NEG_S32:
    case NV_MUL_LO_U32: case NV_MUL_LO_S32:
    case NV_MUL_HI_U32: case NV_MUL_HI_S32:
    case NV_ADD_F32: case NV_SUB_F32: case NV_MUL_F32:
    case NV_NEG_F32: case NV_ABS_F32:
    case NV_POPC_B32: case NV_BREV_B32: saal32(I); return;
    case NV_SHL_B32: case NV_SHR_U32: case NV_SHR_S32:
        if (sadw(I) == 2u) sash64(I); else saal32(I);
        return;
    case NV_SHL_B64: case NV_SHR_U64:
    case NV_SHR_S64:                    sash64(I); return;
    case NV_CLZ_B32:                    saclz(I); return;
    case NV_FMA_F32:                    safma(I); return;
    case NV_SELP_U32: case NV_SELP_F32: sasel(I, 0); return;
    case NV_SELP_U64: case NV_SELP_F64: sasel(I, 1); return;
    case NV_ADD_U64: case NV_SUB_S64:
    case NV_MUL_LO_U64:                 saal64(I); return;
    case NV_MAD_LO_U64:                 samad64(I); return;
    case NV_CVT_U64_U32: case NV_CVT_S64_S32:
    case NV_CVT_U32_U64:                sacvt(I); return;
    case NV_SETP_EQ_U32: case NV_SETP_NE_U32:
    case NV_SETP_LT_U32: case NV_SETP_LE_U32:
    case NV_SETP_GT_U32: case NV_SETP_GE_U32:
    case NV_SETP_LT_S32: case NV_SETP_LE_S32:
    case NV_SETP_GT_S32: case NV_SETP_GE_S32: satp32(I, 0); return;
    case NV_SETP_EQ_F32: case NV_SETP_NE_F32:
    case NV_SETP_LT_F32: case NV_SETP_LE_F32:
    case NV_SETP_GT_F32: case NV_SETP_GE_F32: satp32(I, 1); return;
    case NV_SETP_EQ_U64: case NV_SETP_NE_U64:
    case NV_SETP_LT_S64: case NV_SETP_LE_S64:
    case NV_SETP_GT_S64: case NV_SETP_GE_S64:
    case NV_SETP_LT_U64: case NV_SETP_LE_U64:
    case NV_SETP_GT_U64: case NV_SETP_GE_U64: satp64(I); return;
    case NV_MOV_B16: case NV_MOV_B32: case NV_MOV_B64: samov(I); return;
    default:                            saext(I); return;
    }
}

static void saxfer(uint32_t v, int st)
{
    lt_nrw_t x;
    uint64_t w[2];
    uint32_t a = sast.fbas, h = sast.rmap[v], n = sast.vwd[v];
    uint32_t t = (n == 2u) ? 5u : 4u;
    uint32_t f = safrm() + 8u * sast.nspl;

    memset(&x, 0, sizeof x);
    samsr(&x.wr, a, 2u);
    lt_nvmovc(w, a, 0u, SA_STK);
    safire(w, &x, 0u);
    lt_nvadi(w, a, a, 8u * (uint32_t)sast.sslot[v] - f, 0u);
    safire(w, &x, 0u);
    lt_nvmovi(w, a + 1u, 0u);
    safire(w, &x, 0u);
    memset(&x, 0, sizeof x);
    samsr(&x.rd, a, 2u);
    if (st) samsr(&x.rd, h, n);
    else    samsr(&x.wr, h, n);
    if (st) lt_nvstl(w, a, h, 0u, t);
    else    lt_nvldl(w, h, a, 0u, t);
    safire(w, &x, st ? 2u : 3u);
}

static void sasave(int st)
{
    uint32_t n = sansv(), f = safrm() + 8u * sast.nspl + 4u * n;
    lt_nrw_t x;
    uint64_t w[2];

    if (n == 0u) return;
    memset(&x, 0, sizeof x);
    samsr(&x.wr, SA_RSAV, 2u);
    lt_nvmovc(w, SA_RSAV, 0u, SA_STK);
    safire(w, &x, 0u);
    lt_nvadi(w, SA_RSAV, SA_RSAV, 0u - f, 0u);
    safire(w, &x, 0u);
    lt_nvmovi(w, SA_RSAV + 1u, 0u);
    safire(w, &x, 0u);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t h = SA_RLOW + i;

        memset(&x, 0, sizeof x);
        samsr(&x.rd, SA_RSAV, 2u);
        samsr(st ? &x.rd : &x.wr, h, 1u);
        if (st) lt_nvstl(w, SA_RSAV, h, 4u * i, 4u);
        else    lt_nvldl(w, h, SA_RSAV, 4u * i, 4u);
        safire(w, &x, st ? 2u : 3u);
    }
    sadrn();
}

static uint32_t saspv(const nv_minst_t *I, uint32_t k)
{
    const nv_opnd_t *o = saopd(I, k);
    uint32_t v;

    if (o == NULL || o->kind != (uint8_t)NV_MOP_REG) return SA_NOIX;
    v = savx(o);
    if (v == SA_NOIX || sast.sslot[v] == (uint16_t)SA_NOIX) return SA_NOIX;
    return v;
}

static void saspst(const nv_minst_t *I)
{
    uint32_t n = sanop(I);
    uint32_t h = sast.fbas + 2u, v;

    if (sast.nspl == 0u) { sastep(I); return; }
    sast.cop = I->op;
    for (uint32_t k = 0; k < n; k++) {
        v = saspv(I, k);
        if (v == SA_NOIX || sast.rmap[v] != (uint16_t)SA_NOIX) continue;
        sast.rmap[v] = (uint16_t)h;
        h += 2u;
        for (uint32_t j = sandf(I); j < n; j++)
            if (saspv(I, j) == v) { saxfer(v, 0); break; }
    }
    sastep(I);
    for (uint32_t k = 0; k < sandf(I); k++) {
        v = saspv(I, k);
        if (v == SA_NOIX || sast.rmap[v] == (uint16_t)SA_NOIX) continue;
        saxfer(v, 1);
        sast.rmap[v] = (uint16_t)SA_NOIX;
    }
    for (uint32_t k = 0; k < n; k++)
        if ((v = saspv(I, k)) != SA_NOIX) sast.rmap[v] = (uint16_t)SA_NOIX;
}

static void sapsav(const nv_minst_t *I, uint32_t v)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    sast.cop = I->op;
    samsr(&x.wr, sast.rmap[v], 1u);
    lt_nvsei(w, sast.rmap[v], LT_NV_RZ, 1u, LT_NV_P0, 1u);
    safire(w, &x, 0u);
}

static void sapget(const nv_minst_t *I, uint32_t v)
{
    lt_nrw_t x;
    uint64_t w[2];

    memset(&x, 0, sizeof x);
    sast.cop = I->op;
    samsr(&x.rd, sast.rmap[v], 1u);
    lt_nvstp(w, LT_NV_P1, sast.rmap[v], LT_NV_RZ, 5u, 0u);
    safire(w, &x, 0u);
}

static uint32_t saphv(const nv_minst_t *I, uint32_t k)
{
    const nv_opnd_t *o = saopd(I, k);
    uint32_t v;

    if (o == NULL || o->kind != (uint8_t)NV_MOP_REG) return SA_NOIX;
    v = savx(o);
    if (v == SA_NOIX || sast.vpr[v] != SA_PHOM) return SA_NOIX;
    return v;
}

static void sapst(const nv_minst_t *I)
{
    uint32_t n = sanop(I), nd = sandf(I);
    uint32_t got = SA_NOIX, v;

    if (sast.nphm == 0u) { saspst(I); return; }
    for (uint32_t k = nd; k < n; k++) {
        v = saphv(I, k);
        if (v == SA_NOIX || v == got) continue;
        if (got != SA_NOIX) { sabad(I->op, BC_E609); return; }
        sapget(I, v);
        got = v;
    }
    saspst(I);
    for (uint32_t k = 0; k < nd; k++)
        if ((v = saphv(I, k)) != SA_NOIX) sapsav(I, v);
}

static uint32_t sapsz(const nv_param_t *P)
{
    if (P->size != 0u) return P->size;
    if (NV_PBYT(P)) return 1u;
    return NV_RFSZ(P->rfile);
}

static uint32_t sapal(const nv_param_t *P)
{
    uint32_t z = sapsz(P);
    uint32_t a = P->algn;

    if (a == 0u || (a & (a - 1u)) != 0u) a = z;
    if (P->size != 0u && a < 4u && (z & 3u) == 0u) a = 4u;
    return a > 16u ? 16u : a;
}

static void sapar(void)
{
    uint32_t o = 0u;

    sast.k.np = sast.F->num_params;
    for (uint32_t i = 0; i < sast.k.np && i < LT_MAX_NVPRM; i++) {
        uint32_t z = sapsz(&sast.F->params[i]);
        uint32_t a = sapal(&sast.F->params[i]);

        if (sast.isfn != 0u && z < 4u) { z = 4u; a = 4u; }
        o = (o + a - 1u) & ~(a - 1u);
        sast.pofs[i] = o;
        sast.k.psz[i] = (uint16_t)z;
        sast.k.palg[i] = (uint8_t)a;
        o += z;
    }
}

static void sazero(void)
{
    memset(&sast.cf, 0, sizeof sast.cf);
    memset(&sast.k, 0, sizeof sast.k);
    memset(sast.bkd, 0, sizeof sast.bkd);
    memset(sast.brs, 0, sizeof sast.brs);
    memset(sast.rmap, 0xFF, sizeof sast.rmap);
    memset(sast.vwd, 0, sizeof sast.vwd);
    memset(sast.vpr, 0, sizeof sast.vpr);
    memset(sast.vseg, 0xFF, sizeof sast.vseg);
    memset(sast.sslot, 0xFF, sizeof sast.sslot);
    memset(sast.vuse, 0, sizeof sast.vuse);
    sast.nspl = 0u;
    sast.nphm = 0u;
    sast.fbas = SA_RBAS;
    sast.rlo  = SA_RBAS;
    sast.nmop = 0u;
    sast.clen = 0u;
    sast.nfx  = 0u;
    sast.rlbase = sast.rltot;
    sast.nrl  = 0u;
    sast.pend = 0u;
    sast.nseg = 0u;
    sast.nerr = 0u;
    sast.nbad = 0u;
    sast.npr  = 0u;
    sast.kcall = 0u;
    sast.isfn = 0u;
    sast.low  = 0u;
    sast.gate = (uint8_t)LT_NV_PT;
    sast.cop  = 0xFFFEu;
}

static void sarun(void)
{
    uint64_t w[2];

    sast.cop = 0xFFFEu;
    sasave(1);
    for (uint32_t k = 0; k < sast.cf.nbb; k++) {
        sast.cop = 0xFFFEu;
        sast.cpg = 0u;
        if (k != 0u) sabrk(k - 1u, 0u, LT_NV_PT);
        sast.cf.cur = k;
        sast.lat[k] = sast.clen;
        sadrn();
        sahead(k);
        for (uint32_t i = sast.ist[k]; i < sast.ist[k + 1u]; i++)
            sapst(&sast.M->minsts[sast.f0 + i]);
    }
    sast.cop = 0xFFFEu;
    sast.lat[sast.cf.nbb] = sast.clen;
    if (sast.isfn != 0u) lt_nvret(w, LT_NV_R20); else lt_nvexit(w);
    saput(w);
    lt_nvbra(w, -4);
    saput(w);
    sastub();
    while (sast.clen < 128u) { lt_nvnop(w); saput(w); }
    sapat();
}

static int sakern(const nv_module_t *M)
{
    uint32_t n = M->num_mfunc;

    if (n <= LT_MAX_NVKRN) return 0;
    (void)be_fail(BC_E600, "nvptx", (unsigned)LT_MAX_NVKRN, (unsigned)n);
    return 1;
}

static int saname(void)
{
    const char *s;
    uint32_t    o = sast.F->name;

    if (sast.M->bir == NULL || o >= sast.M->bir->string_len) return 1;
    s = &sast.M->bir->strings[o];
    if (strlen(s) + 1u > LT_MAX_NVNAME) return 1;
    memcpy(sast.name, s, strlen(s) + 1u);
    sast.k.name = sast.name;
    return 0;
}

static int sabld(const nv_module_t *M, uint32_t fi)
{
    const nv_mfunc_t *F = &M->mfuncs[fi];
    uint32_t last;

    sazero();
    sast.M = M;
    sast.F = F;
    sast.isfn = (uint8_t)(F->is_kern == 0u);
    sast.kcall = sast.isfn;
    sast.cf.leaf = sast.isfn;
    sast.fbas = (sast.isfn != 0u && sast.ktop > SA_RBAS) ? sast.ktop
                                                         : SA_RBAS;
    sast.rlo = sast.fbas;
    sast.mbas = 0u;
    if (F->num_blks == 0u || F->num_params > LT_MAX_NVPRM) {
        (void)be_fail(BC_E600, "nvptx", (unsigned)LT_MAX_NVKRN, 0u);
        return 1;
    }
    last = F->first_blk + F->num_blks - 1u;
    sast.f0 = M->mblks[F->first_blk].first_inst;
    sast.fn = M->mblks[last].first_inst + M->mblks[last].num_insts - sast.f0;
    if (saname() != 0) {
        (void)be_fail(BC_E600, "nvptx", (unsigned)LT_MAX_NVKRN, 1u);
        return 1;
    }
    for (uint32_t i = 0; i < sast.fn; i++)
        if (M->minsts[sast.f0 + i].op == (uint16_t)NV_CALL) {
            sast.kcall = 1u;
            break;
        }
    if (samany(M) != 0) {
        sast.mbas = sast.rlo;
        sast.rlo += SA_MREG;
    }
    if (sast.fn >= 0xFFFFu || F->num_blks >= SA_NBB) {
        (void)be_fail(BC_E602, "nvptx", sast.name, (unsigned)F->num_blks,
                      (unsigned)SA_NBB);
        return 1;
    }
    if (sabase() != 0) {
        (void)be_fail(BC_E606, "nvptx", sast.name, (unsigned)SA_NV);
        return 1;
    }
    sapar();
    if (sasplit() != 0) {
        (void)be_fail(BC_E602, "nvptx", sast.name, (unsigned)F->num_blks,
                      (unsigned)SA_NBB);
        return 1;
    }
    if (sasucc() != 0) {
        (void)be_fail(BC_E605, "nvptx", sast.name, 0u, 0u);
        return 1;
    }
    return 0;
}

static int sarega(void)
{
    uint32_t nw = (sast.fn >> 6) + 1u;

    if (nw > SA_NIW || sascan() != 0 || salvin() != 0) {
        (void)be_fail(BC_E606, "nvptx", sast.name, (unsigned)SA_NV);
        return 1;
    }
    sast.rcap = sacap();
    if (sast.isfn == 0u && sast.rcap < sast.kcap) sast.kcap = sast.rcap;
    if (saspil() != 0) {
        if (sast.npr != 0u)
            (void)be_fail(BC_E604, "nvptx", sast.name, (unsigned)(SA_NPR - SA_PLO));
        else
            (void)be_fail(BC_E603, "nvptx", sast.name,
                          (unsigned)(sast.rcap - SA_RBAS));
        return 1;
    }
    return 0;
}

static uint32_t satxt(char *out, uint32_t max);

static int sagbuild(const nv_module_t *nv)
{
    const bir_module_t *M = nv->bir;
    uint32_t n = (M != NULL) ? M->num_globals : 0u;
    uint32_t off = 0u;

    sast.ng = 0u;
    sast.gtot = 0u;
    if (n == 0u && nv->gbar == 0u) return 0;
    if (n + (nv->gbar != 0u ? 1u : 0u) > LT_MAX_NVGLB) return 1;
    for (uint32_t gi = 0; gi < n; gi++) {
        uint32_t sz  = bir_bsz(M, M->globals[gi].type, 8);
        uint32_t no  = M->globals[gi].name;

        if (sz == 0u) sz = 1u;
        off = (off + 7u) & ~7u;
        if (off > LT_MAX_NVGBY - sz) return 1;
        if (bir_ginit(M, gi, sast.gby + off, sz) != 0) return 1;
        sast.gtab[gi].name = (no < M->string_len) ? &M->strings[no] : "g";
        sast.gtab[gi].off  = off;
        sast.gtab[gi].size = sz;
        off += sz;
    }
    if (nv->gbar != 0u) {
        off = (off + 7u) & ~7u;
        if (off > LT_MAX_NVGBY - 8u) return 1;
        memset(sast.gby + off, 0, 8u);
        sast.gtab[n].name = "$bgbar";
        sast.gtab[n].off  = off;
        sast.gtab[n].size = 8u;
        off += 8u;
        n++;
    }
    sast.ng   = n;
    sast.gtot = off;
    return 0;
}

static int saone(nv_module_t *nv, uint32_t fi, int text)
{
    lt_nvk_t *K;
    lt_res_t rc;

    if (sabld(nv, fi) != 0) return 1;
    if (sarega() != 0) return 1;

    sawhy = 0u;
    rc = lt_nvcf(&sast.cf);
    if (rc != LT_OK) {
        (void)be_fail(BC_E605, "nvptx", sast.name, (unsigned)sawb,
                      (unsigned)sawa);
        return 1;
    }
    sast.k.lmem = (safrm() + 8u * sast.nspl + 4u * sansv() + 15u) & ~15u;
    sarun();
    if (sast.clen == 0u || (sast.nbad != 0u && sast.clen + 16u > LT_MAX_NVCODE))
        (void)be_fail(BC_E607, "nvptx", sast.name, (unsigned)LT_MAX_NVCODE);
    if (sast.clen == 0u || sast.nbad != 0u) return 1;
    sast.k.nreg = sast.nreg + 2u;
    sast.k.isfn = sast.isfn;
    if (sast.isfn == 0u && sast.k.nreg > sast.ktop) sast.ktop = sast.k.nreg;
    if (sast.isfn == 0u && sast.k.lmem > sast.ltop) sast.ltop = sast.k.lmem;
    sast.k.smem = (sast.M->dyn_alg != 0u)
                ? ((sast.F->lds_bytes + 15u) & ~15u) : sast.F->lds_bytes;
    if (sast.nk >= LT_MAX_NVKRN || sast.clen > LT_MAX_NVIMG - sast.plen) {
        (void)be_fail(BC_E608, "nvptx", sast.name);
        return 1;
    }
    if (text != 0)
        sast.ilen += satxt((char *)sast.img + sast.ilen,
                           LT_MAX_NVIMG - sast.ilen);
    K = &sast.kt[sast.nk++];
    *K = sast.k;
    K->name = &nv->bir->strings[sast.F->name];
    K->code = sast.pool + sast.plen;
    K->clen = sast.clen;
    K->rel  = &sast.rlp[sast.rlbase];
    K->nrel = sast.nrl;
    memcpy(sast.pool + sast.plen, sast.code, sast.clen);
    sast.plen += sast.clen;
    return 0;
}

static int sahasc(const nv_module_t *nv, uint32_t f, const uint8_t *out)
{
    const nv_mfunc_t *F = &nv->mfuncs[f];

    for (uint32_t b = 0; b < F->num_blks; b++) {
        const nv_mblk_t *B = &nv->mblks[F->first_blk + b];

        for (uint32_t i = 0; i < B->num_insts; i++) {
            const nv_minst_t *I = &nv->minsts[B->first_inst + i];
            uint32_t cf, g;

            if (I->op != (uint16_t)NV_CALL) continue;
            if (nv->calls[I->flags % NV_MAX_CALL].vprt != 0u) continue;
            cf = nv->calls[I->flags % NV_MAX_CALL].fn;
            if (cf >= BIR_MAX_FUNCS) continue;
            g = sast.fofm[cf];
            if (g < nv->num_mfunc && out[g] == 0u) return 1;
        }
    }
    return 0;
}

static int sacyc(const nv_module_t *nv)
{
    static uint8_t out[NV_MAX_MFUNC];
    uint32_t n = nv->num_mfunc;

    memset(out, 0, sizeof out);
    for (uint32_t pass = 0; pass <= n; pass++) {
        int drop = 0;

        for (uint32_t f = 0; f < n; f++) {
            if (out[f] != 0u || sahasc(nv, f, out) != 0) continue;
            out[f] = 1u;
            drop = 1;
        }
        if (drop == 0) break;
    }
    for (uint32_t f = 0; f < n; f++)
        if (out[f] == 0u) {
            (void)be_fail(BC_E541, "nvptx",
                          "a recursive device call, which has no second "
                          "return address to hold");
            return 1;
        }
    return 0;
}

static int saplan(const nv_module_t *nv)
{
    uint32_t n = 0u;

    memset(sast.fofm, 0xFF, sizeof sast.fofm);
    for (uint32_t fi = 0; fi < nv->num_mfunc; fi++) {
        sast.fmap[fi] = SA_NOIX;
        if (nv->mfuncs[fi].bir_func < BIR_MAX_FUNCS)
            sast.fofm[nv->mfuncs[fi].bir_func] = (uint16_t)fi;
    }
    for (uint32_t fi = 0; fi < nv->num_mfunc; fi++)
        if (nv->mfuncs[fi].is_kern != 0u) sast.fmap[fi] = n++;
    for (uint32_t fi = 0; fi < nv->num_mfunc; fi++)
        if (nv->mfuncs[fi].is_kern == 0u) sast.fmap[fi] = n++;
    return sacyc(nv);
}

static void sanreg(void)
{
    uint32_t g = 0u, m = 0u;

    for (uint32_t i = 0; i < sast.nk; i++) {
        if (sast.kt[i].nreg > g) g = sast.kt[i].nreg;
        if (sast.kt[i].isfn != 0u && sast.kt[i].lmem > m) m = sast.kt[i].lmem;
    }
    for (uint32_t i = 0; i < sast.nk; i++) {
        if (sast.kt[i].isfn != 0u) continue;
        sast.kt[i].nreg = g;
        if (sast.kt[i].lmem < m) sast.kt[i].lmem = m;
    }
}

static int sacomp(nv_module_t *nv, int text)
{
    lt_nvgd_t gd;

    sast.nk    = 0u;
    sast.plen  = 0u;
    sast.ilen  = 0u;
    sast.rltot = 0u;
    sast.ktop  = 0u;
    sast.kcap  = LT_MAX_NVREG;
    sast.ltop  = 0u;
    if (sakern(nv) != 0) return 1;
    if (sagbuild(nv) != 0) {
        (void)be_fail(BC_E608, "nvptx", "globals");
        return 1;
    }
    if (saplan(nv) != 0) return 1;
    for (uint32_t fi = 0; fi < nv->num_mfunc; fi++)
        if (nv->mfuncs[fi].is_kern != 0u && saone(nv, fi, text) != 0) return 1;
    for (uint32_t fi = 0; fi < nv->num_mfunc; fi++)
        if (nv->mfuncs[fi].is_kern == 0u && saone(nv, fi, text) != 0) return 1;
    sanreg();
    if (text != 0) return 0;
    gd.g     = sast.gtab;
    gd.ng    = sast.ng;
    gd.bytes = sast.gby;
    gd.gtot  = sast.gtot;
    if (lt_nvcub(sast.img, LT_MAX_NVIMG, &sast.ilen, sast.kt,
                 sast.nk, sast.ng ? &gd : NULL, nv->sm) != LT_OK) {
        (void)be_fail(BC_E608, "nvptx", sast.name);
        return 1;
    }
    return 0;
}

static int sawrit(const char *path, const void *p, uint32_t n)
{
    FILE *fp = fopen(path, "wb");
    size_t got;

    if (fp == NULL) {
        fprintf(stderr, "error: cannot open '%s' for writing\n", path);
        return 1;
    }
    got = fwrite(p, 1u, n, fp);
    fclose(fp);
    return (got == (size_t)n) ? 0 : 1;
}

static uint32_t satxt(char *out, uint32_t max)
{
    uint32_t n = 0;
    int      k;

    k = snprintf(out, max, "// Booth SASS listing for %s, sm_%u\n"
                 "// %u registers, %u bytes shared, %u bytes local\n\n",
                 sast.name, (unsigned)sast.M->sm, (unsigned)sast.k.nreg,
                 (unsigned)sast.k.smem, (unsigned)sast.k.lmem);
    if (k < 0 || (uint32_t)k >= max) return 0;
    n = (uint32_t)k;
    for (uint32_t o = 0; o + 16u <= sast.clen; o += 16u) {
        uint64_t w[2];
        uint16_t c = sast.src[o >> 4];

        memcpy(w, sast.code + o, 16u);
        k = snprintf(out + n, max - n, "%04x  %016llx %016llx  %s\n",
                     (unsigned)o, (unsigned long long)w[0],
                     (unsigned long long)w[1],
                     (c == 0xFFFEu) ? "(sass)" : saonm(c));
        if (k < 0 || (uint32_t)k >= max - n) return n;
        n += (uint32_t)k;
    }
    return n;
}

int nv_sass(nv_module_t *nv, const char *path, int text)
{
    if (sacomp(nv, text) != 0) return BC_ERR_NVIDIA;
    if (sawrit(path, sast.img, sast.ilen) != 0) return BC_ERR_IO;
    printf("wrote %s (%u bytes%s, %u kernel%s, %u instructions)\n",
           path, (unsigned)sast.ilen, text != 0 ? "" : " cubin",
           (unsigned)sast.nk, sast.nk == 1u ? "" : "s",
           (unsigned)(sast.plen / 16u));
    return BC_OK;
}
