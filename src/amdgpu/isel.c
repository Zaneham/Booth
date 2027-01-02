#include "bir_prim.h"
#include "encode.h"
#include "backend.h"
#include "barracuda.h"
#include "bir_wide.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * AMDGPU instruction selection: BIR SSA -> AMDGCN machine IR.
 * Two passes: divergence analysis, then instruction selection.
 * Maps all BIR opcodes to RDNA3 machine instructions with the
 * grim determination of someone who's read the ISA manual twice.
 */

/* ---- Static State ---- */

#define MAX_DIV_REGIONS 64
#define MK_NREG 32
#define MK_NONE 0xFFu

/* Large state kept static to avoid stack overflow (~2 MB) */
static struct {
    amd_module_t    *amd;
    const bir_module_t *bir;
    uint8_t         reach[BIR_MAX_FUNCS]; /* device fn reachable from a kernel */

    int             had_error;   /* an op we refuse to fake; fail the compile */
    int             capr;        /* a fixed capacity already reported */

    /* Current function context */
    uint32_t        func_idx;
    uint32_t        func_first_inst;   /* BIR inst base for current func */
    uint32_t        func_first_block;  /* BIR block base for current func */
    uint16_t        num_params;
    uint16_t        is_kernel;

    /* Scratch offset tracking */
    uint32_t        scratch_offset;
    uint8_t         has_scratch;    /* BIR pre-scan: function uses alloca */

    /* LDS (shared memory) offset tracking */
    uint32_t        lds_offset;
    uint32_t        lds_dyn;
    uint8_t         has_dyn;

    /* Pointer param SGPR pair allocation */
    uint16_t        next_param_sgpr;
    uint8_t         hop;

    /* The last kernel parameter load, kept so the next parameter can
     * share it. The SGPR pairs are fixed when a parameter is selected,
     * so the load is widened in place and no later pass looks for it. */
    uint32_t        pl_mi;          /* its instruction, the one to widen */
    uint32_t        pl_blk;         /* its block: another block may not run it */
    uint32_t        pl_off;         /* its kernarg offset: a wide load reads 16 bytes */
    uint16_t        pl_sgpr;        /* its SGPR pair: a wide load fills 4 in a row */
    uint8_t         pl_ok;          /* 0 in a new kernel, or once it holds two */

    /* CDNA exec-save pairs, reused by nesting depth */
    uint16_t        esave[MAX_DIV_REGIONS];
    uint16_t        max_ddep;

    /* Lane masks, for a function whose lanes part without nesting */
    uint8_t         mk_on;
    uint16_t        mk_sg[MK_NREG];
    uint16_t        mk_tmp;
    uint32_t        mk_pos;
    uint32_t        mk_n;

    /* Current BIR block being processed */
    uint32_t        current_bir_block;

    /* Divergent region tracking — EXEC mask save/restore */
    struct {
        uint32_t saved_vreg;    /* virtual SGPR holding saved EXEC */
        uint32_t false_bir;     /* BIR block for else path */
        uint32_t merge_bir;     /* BIR block for merge (post-dominator) */
        uint32_t cond_bir;      /* BIR block where saveexec lives (loop header) */
        int      has_else;      /* 1 = diamond (then + else), 0 = triangle */
        int      in_then;       /* 1 = then-region, 0 = else-region */
    } div_stack[MAX_DIV_REGIONS];
    uint32_t        div_depth;

    /* Current machine block index (for fallthrough detection) */
    uint32_t        current_mb;

    /* Saved thread IDs: v0/v1/v2 must be copied before param loads clobber them */
    uint32_t        saved_tid[3];   /* virtual VGPR holding saved threadIdx.x/y/z */

    /* Dynamic SGPR layout — set per-kernel based on needs_dispatch */
    uint16_t        sgpr_kernarg;   /* SGPR pair base for kernarg ptr */
    uint16_t        sgpr_dispatch;  /* SGPR pair base for dispatch ptr (if enabled) */
    uint16_t        sgpr_wg_base;   /* first SGPR for workgroup IDs */
    uint16_t        kern_reserved;  /* first allocatable SGPR after system regs */
    uint8_t         needs_dispatch; /* this kernel uses dispatch_ptr */
    uint8_t         max_dim;        /* highest dim needed (0=x, 1=xy, 2=xyz) */

    /* Current machine function (set after MF creation, read by isel_*) */
    mfunc_t         *mf;

    /* Scratch frame pointer SGPR (set to 0 at entry, used as SADDR) */
    uint16_t        sgpr_scrfp;

    /* Hidden kernarg offset for __device__/__constant__ global pointers */
    uint32_t        hkrarg;
    uint32_t        prt_off;
    uint16_t        prt_sp;
    uint32_t        kpsz;           /* kernarg bytes of the explicit params */
    uint16_t        agsgp;          /* SGPR pair struct params come in by */

    /* SNAP: MVS-style parameter dump for when printf isn't
     * an option and staring at assembly isn't a lifestyle. */
    uint16_t        snap_sgprs[64];  /* which SGPR holds each param */
    uint32_t        snap_nparam;     /* how many we're watching */
    uint32_t        snap_koff;       /* kernarg offset of the evidence bag */
    uint16_t        snap_base;       /* SGPR pair pointing to said bag */

    /* Block mapping: BIR block index -> machine block index */
    uint32_t        block_map[BIR_MAX_BLOCKS];

    amd_module_t   *rtn[5];
} S;

/* ---- Divergence Analysis ---- */

static int is_divergent(uint32_t bir_inst)
{
    uint32_t word = bir_inst / 32;
    uint32_t bit  = bir_inst % 32;
    return (S.amd->divergent[word] >> bit) & 1;
}

static void mark_divergent(uint32_t bir_inst)
{
    uint32_t word = bir_inst / 32;
    uint32_t bit  = bir_inst % 32;
    S.amd->divergent[word] |= (1u << bit);
}

static int val_is_divergent(uint32_t val)
{
    if (val == BIR_VAL_NONE) return 0;
    if (BIR_VAL_IS_CONST(val)) return 0;
    return is_divergent(BIR_VAL_INDEX(val));
}

/* Get operands for an instruction, handling overflow */
static uint32_t get_num_ops(const bir_inst_t *I)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW)
        return I->operands[1];
    return I->num_operands;
}

static uint32_t get_op(const bir_inst_t *I, uint32_t idx)
{
    if (I->num_operands == BIR_OPERANDS_OVERFLOW) {
        uint32_t base = I->operands[0];
        if (base + idx < BIR_MAX_EXTRA_OPS)
            return S.bir->extra_operands[base + idx];
        return BIR_VAL_NONE;
    }
    if (idx < BIR_OPERANDS_INLINE)
        return I->operands[idx];
    return BIR_VAL_NONE;
}

/* ---- Block Linearisation ----
 *
 * BIR creates blocks in declaration order: outer merge/else BEFORE inner
 * then/else for nested control flow. Hardware needs true-block physically
 * after divergent branch (cbranch_execz falls through to true-lanes).
 * Walk CFG depth-first, suppressing then→merge edges in diamonds so the
 * else-block lands next after the then-region.  Russian dolls, but with
 * worse documentation and more explicit lane masking. */

typedef struct { uint32_t bi; uint32_t supp; } bord_t;
#define BLK_ORD_MAX 8192
#define BLK_STK_MAX 512

static uint32_t s_blk_ord[BLK_ORD_MAX];
static uint8_t  s_blk_vis[BLK_ORD_MAX];
static uint32_t s_blk_pos[BLK_ORD_MAX];
static uint32_t s_dv_lbl[BLK_ORD_MAX];
static uint8_t  s_dv_jn[BLK_ORD_MAX];
static uint8_t  s_dv_done[BLK_ORD_MAX];
static uint8_t  s_lp_in[BLK_ORD_MAX];
static uint8_t  s_lp_tmp[BLK_ORD_MAX];
static uint8_t  s_lp_done[BLK_ORD_MAX];
static uint8_t  s_lp_bot[BLK_ORD_MAX];
static uint8_t  s_in_lp[BIR_MAX_INSTS];
static uint8_t  s_nuse[BIR_MAX_INSTS];

#define DV_NONE 0xFFFFFFFFu

static uint32_t build_blk_ord(const bir_func_t *F, const bir_module_t *M)
{
    uint32_t nb = F->num_blocks;
    if (nb > BLK_ORD_MAX) nb = BLK_ORD_MAX;
    memset(s_blk_vis, 0, nb);

    uint32_t n = 0;
    bord_t stk[BLK_STK_MAX];
    uint32_t top = 0;

    stk[top++] = (bord_t){0, 0xFFFFFFFF};

    while (top > 0 && n < nb) {
        bord_t w = stk[--top];
        if (w.bi >= nb || s_blk_vis[w.bi]) continue;
        s_blk_vis[w.bi] = 1;
        s_blk_ord[n++] = w.bi;

        uint32_t bir_bi = F->first_block + w.bi;
        if (bir_bi >= M->num_blocks) continue;
        const bir_block_t *B = &M->blocks[bir_bi];
        if (B->num_insts == 0) continue;

        const bir_inst_t *last = &M->insts[B->first_inst + B->num_insts - 1];

        if (last->op == BIR_BR) {
            uint32_t tgt = last->operands[0];
            if (tgt >= F->first_block && tgt < F->first_block + nb) {
                uint32_t rel = tgt - F->first_block;
                if (rel != w.supp && top < BLK_STK_MAX)
                    stk[top++] = (bord_t){rel, w.supp};
            }
        } else if (last->op == BIR_BR_COND && last->num_operands >= 4) {
            uint32_t T  = last->operands[1] - F->first_block;
            uint32_t Fb = last->operands[2] - F->first_block;
            uint32_t Mb = last->operands[3] - F->first_block;
            if (T == Mb) { T = Fb; Fb = Mb; }
            int has_else = (Fb != Mb);

            /* Push in reverse order (LIFO): merge, else, then */
            if (top + 3 <= BLK_STK_MAX) {
                stk[top++] = (bord_t){Mb, w.supp};     /* merge last */
                if (has_else) {
                    stk[top++] = (bord_t){Fb, w.supp};  /* else second */
                    stk[top++] = (bord_t){T, Mb};        /* then first */
                } else {
                    stk[top++] = (bord_t){T, w.supp};   /* triangle */
                }
            }
        } else if (last->op == BIR_BR_COND) {
            /* 3-operand fallback (shouldn't happen, but be safe) */
            uint32_t T  = last->operands[1] - F->first_block;
            uint32_t Fb = last->operands[2] - F->first_block;
            if (top + 2 <= BLK_STK_MAX) {
                stk[top++] = (bord_t){Fb, w.supp};
                stk[top++] = (bord_t){T, w.supp};
            }
        }
        /* BIR_RET, BIR_UNREACHABLE, BIR_SWITCH: no special ordering needed */
    }

    /* Unreachable blocks: append in BIR order so nothing vanishes */
    for (uint32_t bi = 0; bi < nb && n < nb; bi++) {
        if (!s_blk_vis[bi]) s_blk_ord[n++] = bi;
    }
    return n;
}

static const bir_inst_t *blk_trm(uint32_t bir_bi)
{
    if (bir_bi >= S.bir->num_blocks) return NULL;
    const bir_block_t *B = &S.bir->blocks[bir_bi];
    if (B->num_insts == 0) return NULL;
    return &S.bir->insts[B->first_inst + B->num_insts - 1];
}

static int blk_open(uint32_t bir_bi)
{
    const bir_inst_t *T = blk_trm(bir_bi);
    return T == NULL || (T->op != BIR_BR && T->op != BIR_BR_COND && T->op != BIR_SWITCH &&
                         T->op != BIR_RET && T->op != BIR_UNREACHABLE);
}

static uint32_t blk_suc(const bir_func_t *F, uint32_t b, uint32_t k)
{
    const bir_inst_t *T = blk_trm(F->first_block + b);
    uint32_t t = DV_NONE;
    if (blk_open(F->first_block + b)) t = k == 0 ? F->first_block + b + 1 : DV_NONE;
    else if (T->op == BIR_BR && k == 0) t = T->operands[0];
    else if (T->op == BIR_BR_COND && k < 2) t = T->operands[1 + k];
    else if (T->op == BIR_SWITCH && k == 0) t = get_op(T, 1);
    else if (T->op == BIR_SWITCH && 2 * k + 1 < get_num_ops(T)) t = get_op(T, 2 * k + 1);
    if (t < F->first_block || t - F->first_block >= F->num_blocks) return DV_NONE;
    return t - F->first_block;
}

static int op_isv(const bir_inst_t *I, uint32_t k)
{
    if (I->op == BIR_BR) return 0;
    if (I->op == BIR_BR_COND || I->op == BIR_SWITCH) return k == 0;
    return I->op != BIR_PHI || (k & 1);
}

static int trm_div(const bir_func_t *F, uint32_t b)
{
    const bir_inst_t *T = blk_trm(F->first_block + b);
    if (T == NULL || (T->op != BIR_BR_COND && T->op != BIR_SWITCH)) return 0;
    return val_is_divergent(get_op(T, 0));
}

static int phi_div(const bir_func_t *F, uint32_t b)
{
    const bir_block_t *B = &S.bir->blocks[F->first_block + b];
    int hit = 0;
    for (uint32_t ii = 0; ii < B->num_insts; ii++) {
        uint32_t idx = B->first_inst + ii;
        if (S.bir->insts[idx].op != BIR_PHI || is_divergent(idx)) continue;
        mark_divergent(idx);
        hit = 1;
    }
    return hit;
}

static void lbl_run(const bir_func_t *F, uint32_t nb, uint32_t p)
{
    int more = 1;
    memset(s_dv_lbl, 0xFF, nb * sizeof(s_dv_lbl[0]));
    memset(s_dv_jn, 0, nb);
    for (uint32_t k = 0, t; (t = blk_suc(F, p, k)) != DV_NONE; k++)
        s_dv_lbl[t] = t;

    KA_GUARD(g, 2 * nb + 2);
    while (more && g--) {
        more = 0;
        for (uint32_t i = 0; i < nb; i++) {
            uint32_t b = s_blk_ord[i];
            uint32_t l = s_dv_lbl[b];
            if (l == DV_NONE || b == p) continue;
            for (uint32_t k = 0, t; (t = blk_suc(F, b, k)) != DV_NONE; k++) {
                if (s_dv_lbl[t] == l) continue;
                if (s_dv_lbl[t] == DV_NONE) {
                    s_dv_lbl[t] = l;
                    more = 1;
                } else if (!s_dv_jn[t]) {
                    s_dv_jn[t] = 1;
                    s_dv_lbl[t] = t;
                    more = 1;
                }
            }
        }
    }
}

static int lp_find(const bir_func_t *F, uint32_t nb, uint32_t h)
{
    int any = 0;
    memset(s_lp_in, 0, nb);
    for (uint32_t i = s_blk_pos[h]; i < nb; i++) {
        uint32_t b = s_blk_ord[i];
        int edge = 0, more = 1;
        for (uint32_t k = 0, t; (t = blk_suc(F, b, k)) != DV_NONE; k++)
            if (t == h) edge = 1;
        if (!edge || s_lp_in[b]) continue;

        memset(s_lp_tmp, 0, nb);
        s_lp_tmp[h] = s_lp_tmp[b] = 1;
        KA_GUARD(g, nb + 1);
        while (more && g--) {
            more = 0;
            for (uint32_t j = nb; j > 0; j--) {
                uint32_t c = s_blk_ord[j - 1];
                if (s_lp_tmp[c]) continue;
                for (uint32_t k = 0, t; (t = blk_suc(F, c, k)) != DV_NONE; k++) {
                    if (t == h || !s_lp_tmp[t]) continue;
                    s_lp_tmp[c] = 1;
                    more = 1;
                    break;
                }
            }
        }
        if (h != 0 && s_lp_tmp[0]) continue;
        any = 1;
        for (uint32_t c = 0; c < nb; c++) s_lp_in[c] |= s_lp_tmp[c];
    }
    return any;
}

static int lp_exdv(const bir_func_t *F, uint32_t nb, uint32_t h)
{
    for (uint32_t p = 0; p < nb; p++) {
        uint32_t ref = DV_NONE;
        if (!s_lp_in[p] || !trm_div(F, p)) continue;
        lbl_run(F, nb, p);
        for (uint32_t b = 0; b < nb; b++) {
            if (!s_lp_in[b]) continue;
            for (uint32_t k = 0, t; (t = blk_suc(F, b, k)) != DV_NONE; k++) {
                uint32_t l = b == p ? t : s_dv_lbl[b];
                if ((t != h && s_lp_in[t]) || l == DV_NONE) continue;
                if (ref == DV_NONE) ref = l;
                if (ref != l) return 1;
            }
        }
    }
    return 0;
}

static int lp_out(const bir_func_t *F, uint32_t nb, uint32_t h)
{
    const bir_module_t *M = S.bir;
    int hit = phi_div(F, h);

    for (int on = 1; on >= 0; on--) {
        for (uint32_t b = 0; b < nb; b++) {
            const bir_block_t *B = &M->blocks[F->first_block + b];
            if (s_lp_in[b]) memset(&s_in_lp[B->first_inst], on, B->num_insts);
        }
        for (uint32_t b = 0; on && b < nb; b++) {
            const bir_block_t *B = &M->blocks[F->first_block + b];
            for (uint32_t ii = 0; !s_lp_in[b] && ii < B->num_insts; ii++) {
                const bir_inst_t *I = &M->insts[B->first_inst + ii];
                uint32_t nops = get_num_ops(I);
                for (uint32_t k = 0; k < nops; k++) {
                    uint32_t v = op_isv(I, k) ? get_op(I, k) : BIR_VAL_NONE;
                    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) continue;
                    v = BIR_VAL_INDEX(v);
                    if (v >= M->num_insts || !s_in_lp[v] || is_divergent(v)) continue;
                    mark_divergent(v);
                    hit = 1;
                }
            }
        }
    }
    return hit;
}

static int dv_ctrl(const bir_func_t *F, uint32_t nb)
{
    int hit = 0;
    for (uint32_t p = 0; p < nb; p++) {
        if (s_dv_done[p] || !trm_div(F, p)) continue;
        s_dv_done[p] = 1;
        lbl_run(F, nb, p);
        for (uint32_t b = 0; b < nb; b++)
            if (s_dv_jn[b]) hit |= phi_div(F, b);
    }
    for (uint32_t h = 0; h < nb; h++) {
        if (s_lp_done[h] || !lp_find(F, nb, h)) continue;
        if (!lp_exdv(F, nb, h)) continue;
        s_lp_done[h] = 1;
        hit |= lp_out(F, nb, h);
    }
    return hit;
}

/*
 * Forward dataflow. Seeds: THREAD_ID = divergent, BLOCK_ID/DIM/GRID_DIM = uniform,
 * constants = uniform, PARAMs = uniform. Propagate: any divergent input -> divergent output.
 * PHI: divergent if any incoming value is divergent, OR if the PHI's block
 * is where the lanes of a divergent branch meet again (dv_ctrl).
 * Iterate until fixpoint (bounded: each bit set at most once).
 */

static void divergence_analysis(const bir_func_t *F, uint32_t nb)
{
    const bir_module_t *M = S.bir;
    for (uint32_t i = 0; i < nb; i++) s_blk_pos[s_blk_ord[i]] = i;
    memset(s_dv_done, 0, nb);
    memset(s_lp_done, 0, nb);
    int changed = 1;
    uint32_t guard = 0;

    /* Seed divergent values: thread IDs, shuffles, device func params */
    int is_device = !(S.is_kernel);
    for (uint32_t bi = 0; bi < F->num_blocks && guard < 1000000; bi++, guard++) {
        const bir_block_t *B = &M->blocks[F->first_block + bi];
        for (uint32_t ii = 0; ii < B->num_insts && guard < 1000000; ii++, guard++) {
            uint32_t idx = B->first_inst + ii;
            const bir_inst_t *I = &M->insts[idx];
            switch (I->op) {
            case BIR_THREAD_ID:
            case BIR_LANE_ID:
            case BIR_SHFL: case BIR_SHFL_UP:
            case BIR_SHFL_DOWN: case BIR_SHFL_XOR:
            case BIR_ALLOCA: /* per-thread scratch — inherently divergent */
            case BIR_MMA:
            case BIR_MFRG:
            case BIR_MFMA:  /* matrix result is a collective warp operation */
            /* atomic RMW: lanes serialise, each sees a different old value. oh yeah fixin it now: ZH */
            case BIR_ATOMIC_ADD: case BIR_ATOMIC_SUB:
            case BIR_ATOMIC_AND: case BIR_ATOMIC_OR: case BIR_ATOMIC_XOR:
            case BIR_ATOMIC_MIN: case BIR_ATOMIC_MAX:
            case BIR_ATOMIC_XCHG: case BIR_ATOMIC_CAS:
                mark_divergent(idx);
                break;
            case BIR_PARAM:
                /* Device function params arrive in VGPRs — divergent by nature */
                if (is_device)
                    mark_divergent(idx);
                break;
            default:
                break;
            }
        }
    }

    /* Iterate until fixpoint */
    while (changed && guard < 2000000) {
        changed = 0;
        for (uint32_t bi = 0; bi < F->num_blocks && guard < 2000000; bi++, guard++) {
            const bir_block_t *B = &M->blocks[F->first_block + bi];
            for (uint32_t ii = 0; ii < B->num_insts && guard < 2000000; ii++, guard++) {
                uint32_t idx = B->first_inst + ii;
                const bir_inst_t *I = &M->insts[idx];

                if (is_divergent(idx)) continue;

                /* Skip instructions that are inherently uniform */
                if (I->op == BIR_BLOCK_ID || I->op == BIR_BLOCK_DIM ||
                    I->op == BIR_GRID_DIM || I->op == BIR_PARAM)
                    continue;

                /* Check if any operand is divergent */
                uint32_t nops = get_num_ops(I);
                int any_div = 0;

                if (I->op == BIR_PHI) {
                    /* PHI: divergent if any incoming VALUE is divergent */
                    for (uint32_t k = 1; k < nops; k += 2) {
                        if (val_is_divergent(get_op(I, k))) {
                            any_div = 1;
                            break;
                        }
                    }
                } else if (I->op == BIR_LOAD) {
                    /* Load from divergent address -> divergent */
                    if (nops > 0 && val_is_divergent(get_op(I, 0)))
                        any_div = 1;
                } else if (I->op == BIR_BR || I->op == BIR_BR_COND ||
                           I->op == BIR_RET || I->op == BIR_UNREACHABLE ||
                           I->op == BIR_STORE) {
                    /* Terminators and stores don't produce values that need tracking */
                    continue;
                } else if (I->op == BIR_CALL) {
                    /* Conservative: calls are divergent if any arg is */
                    for (uint32_t k = 1; k < nops; k++) {
                        if (val_is_divergent(get_op(I, k))) {
                            any_div = 1;
                            break;
                        }
                    }
                } else {
                    /* General: any divergent operand -> divergent result */
                    for (uint32_t k = 0; k < nops; k++) {
                        uint32_t op = get_op(I, k);
                        /* Skip block references in branch targets */
                        if (I->op == BIR_SWITCH && k == 1) continue;
                        if (val_is_divergent(op)) {
                            any_div = 1;
                            break;
                        }
                    }
                }

                if (any_div) {
                    mark_divergent(idx);
                    changed = 1;
                }
            }
        }
        if (!changed) changed = dv_ctrl(F, nb);
    }

    memset(s_lp_bot, 0, nb);
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t t = blk_suc(F, b, 0);
        const bir_inst_t *T = blk_trm(F->first_block + b);
        if (t != DV_NONE && T != NULL && T->op == BIR_BR_COND && trm_div(F, b) &&
            s_blk_pos[t] <= s_blk_pos[b]) s_lp_bot[t] = 1;
    }
}

/* ---- Lane Masks ----
 *
 * A break, a continue or a return parts lanes in a way that does not nest, so
 * a function with one keeps a mask per join and not a stack. A branch adds its
 * lanes to the mask of where they go, and a block takes its mask into EXEC when
 * control gets there. A loop header's mask holds the lanes still running. */

static uint32_t s_lp_up[BLK_ORD_MAX];
static uint32_t s_lp_sz[BLK_ORD_MAX];
static uint8_t  s_rch[BLK_ORD_MAX];
static uint32_t s_mk_ord[BLK_ORD_MAX];
static uint32_t s_mk_np[BLK_ORD_MAX];
static uint32_t s_mk_rdy[BLK_ORD_MAX * 4];
static uint8_t  s_mk_end[BLK_ORD_MAX];
static uint8_t  s_mk_reg[BLK_ORD_MAX];
static uint32_t s_mk_fr[BLK_ORD_MAX];
static uint32_t s_mk_fst[BLK_ORD_MAX];
static uint32_t s_mk_nxt[BLK_ORD_MAX];
static uint32_t s_mk_hd[BLK_ORD_MAX];
static uint8_t  s_mk_x[BIR_MAX_INSTS];

static uint32_t lp_in(uint32_t b)
{
    return s_lp_sz[b] ? b : s_lp_up[b];
}

static int lp_has(uint32_t h, uint32_t b)
{
    uint32_t l = lp_in(b);
    KA_GUARD(g, BLK_ORD_MAX);
    while (l != DV_NONE && l != h && g--) l = s_lp_up[l];
    return l == h;
}

static int is_back(uint32_t b, uint32_t t)
{
    return s_lp_sz[t] && lp_has(t, b);
}

static void lp_tab(const bir_func_t *F, uint32_t nb)
{
    int more = 1;
    memset(s_rch, 0, nb);
    memset(s_lp_sz, 0, nb * sizeof(s_lp_sz[0]));
    memset(s_lp_up, 0xFF, nb * sizeof(s_lp_up[0]));
    s_rch[0] = 1;
    KA_GUARD(g, nb + 1);
    while (more && g--) {
        more = 0;
        for (uint32_t i = 0; i < nb; i++) {
            uint32_t b = s_blk_ord[i];
            if (!s_rch[b]) continue;
            for (uint32_t k = 0, t; (t = blk_suc(F, b, k)) != DV_NONE; k++) {
                if (s_rch[t]) continue;
                s_rch[t] = 1;
                more = 1;
            }
        }
    }
    for (uint32_t h = 0; h < nb; h++) {
        uint32_t sz = 0;
        if (!s_rch[h] || !lp_find(F, nb, h)) continue;
        for (uint32_t b = 0; b < nb; b++) sz += s_lp_in[b] && s_rch[b];
        s_lp_sz[h] = sz;
        for (uint32_t b = 0; b < nb; b++) {
            uint32_t u = s_lp_up[b];
            if (s_lp_in[b] && b != h && (u == DV_NONE || s_lp_sz[u] > sz)) s_lp_up[b] = h;
        }
    }
}

static int blk_is_kret(uint32_t bir_bi);

static int blk_efx(uint32_t b, int all)
{
    const bir_block_t *B = &S.bir->blocks[S.func_first_block + b];
    for (uint32_t ii = 0; ii < B->num_insts; ii++) {
        const bir_inst_t *I = &S.bir->insts[B->first_inst + ii];
        switch (I->op) {
        case BIR_LOAD:
            if (all || I->subop) return 1;
            break;
        case BIR_ATOMIC_LOAD: case BIR_STORE: case BIR_ATOMIC_STORE:
        case BIR_ATOMIC_ADD: case BIR_ATOMIC_SUB:
        case BIR_ATOMIC_AND: case BIR_ATOMIC_OR: case BIR_ATOMIC_XOR:
        case BIR_ATOMIC_MIN: case BIR_ATOMIC_MAX:
        case BIR_ATOMIC_XCHG: case BIR_ATOMIC_CAS:
        case BIR_BARRIER: case BIR_BARRIER_GROUP: case BIR_FENCE:
        case BIR_SHFL: case BIR_SHFL_UP: case BIR_SHFL_DOWN: case BIR_SHFL_XOR:
        case BIR_BALLOT: case BIR_VOTE_ANY: case BIR_VOTE_ALL:
        case BIR_MFRG: case BIR_CALL:
            return 1;
        default:
            break;
        }
    }
    return 0;
}

/* Lanes that have left a while loop still run its header. */
static int hd_twice(uint32_t nb, uint32_t t, uint32_t c)
{
    int wr = 0;
    for (uint32_t i = 0; i < nb && !wr; i++) {
        uint32_t b = s_blk_ord[i];
        wr = lp_has(t, b) && blk_efx(b, 0);
    }
    for (uint32_t i = s_blk_pos[t]; i <= s_blk_pos[c]; i++)
        if (blk_efx(s_blk_ord[i], wr)) return 1;
    return 0;
}

typedef struct { uint32_t c, f, m; } mkrg_t;

static int rg_out(uint32_t nb, const mkrg_t *r, uint32_t i, uint32_t t, int br)
{
    uint32_t c = s_blk_pos[r->c], f = s_blk_pos[r->f], m = s_blk_pos[r->m], p = s_blk_pos[t];
    if (p <= c) {
        if (!br || r->f != r->m || !is_back(s_blk_ord[i], t)) return 1;
        return !lp_has(t, r->c) || lp_has(t, r->m) || hd_twice(nb, t, r->c);
    }
    if (r->f == r->m || i >= f) return p > m || (r->f != r->m && p < f);
    return !(p < f || (p == m && br && i + 1 == f));
}

static uint32_t lp_exit(const bir_func_t *F, uint32_t nb, uint32_t t)
{
    uint32_t m = DV_NONE;

    for (uint32_t j = 0; j < nb; j++) {
        const bir_inst_t *Y = blk_trm(F->first_block + j);
        if (Y != NULL && Y->op == BIR_BR_COND && blk_suc(F, j, 0) == t && s_blk_pos[j] >= s_blk_pos[t])
            m = blk_suc(F, j, 1);
    }
    return m;
}

static int rg_over(const mkrg_t *rg, uint32_t n, uint32_t i, uint32_t m)
{
    for (uint32_t r = 0; r < n; r++)
        if (rg[r].f != rg[r].m && i < s_blk_pos[rg[r].f] && s_blk_pos[m] >= s_blk_pos[rg[r].f]) return 1;
    return 0;
}

static int mk_need(const bir_func_t *F, uint32_t nb)
{
    static mkrg_t rg[MAX_DIV_REGIONS];
    uint32_t n = 0;

    for (uint32_t i = 0; i < nb; i++) {
        uint32_t b = s_blk_ord[i], k, t, T, E, M;
        const bir_inst_t *X = blk_trm(F->first_block + b);

        for (k = n; k > 0; k--) {
            if (rg[k - 1].m != b) continue;
            if (k != n) return 1;
            n--;
        }
        if (!s_rch[b]) continue;
        if (blk_open(F->first_block + b)) {
            t = blk_suc(F, b, 0);
            if (t == DV_NONE || s_blk_pos[t] != i + 1) return 1;
            for (uint32_t r = 0; r < n; r++)
                if (rg_out(nb, &rg[r], i, t, 1)) return 1;
            continue;
        }
        if (X->op == BIR_RET || X->op == BIR_UNREACHABLE) {
            if (n > 0) return 1;
            continue;
        }
        if (X->op == BIR_SWITCH && trm_div(F, b)) return 1;
        for (k = 0; (t = blk_suc(F, b, k)) != DV_NONE; k++)
            for (uint32_t r = 0; r < n; r++)
                if (rg_out(nb, &rg[r], i, t, X->op == BIR_BR)) {
                    if (!trm_div(F, b) || s_blk_pos[t] > i || rg[r].m != blk_suc(F, b, 1)) return 1;
                }
        if (X->op == BIR_BR) {
            t = blk_suc(F, b, 0);
            if (t == DV_NONE) return 1;
            if (!s_lp_bot[t] || s_blk_pos[t] <= i) continue;
            M = lp_exit(F, nb, t);
            if (M == DV_NONE || n >= MAX_DIV_REGIONS || s_blk_pos[M] <= i) return 1;
            rg[n++] = (mkrg_t){b, M, M};
            continue;
        }
        if (X->op != BIR_BR_COND || !trm_div(F, b)) continue;
        if ((T = blk_suc(F, b, 0)) == DV_NONE || (E = blk_suc(F, b, 1)) == DV_NONE) return 1;
        if (blk_is_kret(F->first_block + T)) {
            if (n > 0 || s_blk_pos[T] != i + 1 || s_blk_pos[E] <= i) return 1;
            continue;
        }
        if (s_blk_pos[T] <= i) {
            if (n == 0 || rg[n - 1].m != E) return 1;
            continue;
        }
        M = X->num_operands >= 4 ? X->operands[3] - F->first_block : E;
        if (T == M) { T = E; E = M; }
        if (M >= nb || s_blk_pos[M] <= i || s_blk_pos[E] <= i || s_blk_pos[T] != i + 1
            || s_blk_pos[E] > s_blk_pos[M] || T == E || n >= MAX_DIV_REGIONS) return 1;
        if (rg_over(rg, n, i, M)) return 1;
        rg[n++] = (mkrg_t){b, E, M};
    }
    return n > 0;
}

static int mk_lay(const bir_func_t *F, uint32_t nb, uint32_t *cnt)
{
    static uint32_t left[BLK_ORD_MAX];
    uint32_t n = 0, nr = 0, all = 0, cur = DV_NONE;

    if (s_lp_sz[0]) return 0;
    memset(s_mk_np, 0, nb * sizeof(s_mk_np[0]));
    memset(s_mk_end, 0, nb);
    for (uint32_t b = 0; b < nb; b++) {
        left[b] = s_lp_sz[b];
        all += s_rch[b];
        for (uint32_t k = 0, t; s_rch[b] && (t = blk_suc(F, b, k)) != DV_NONE; k++)
            if (!is_back(b, t)) s_mk_np[t]++;
    }
    s_mk_rdy[nr++] = 0;
    while (nr > 0 && n < all) {
        uint32_t r = nr, b, k = 0, l;
        while (r > 0 && cur != DV_NONE && !lp_has(cur, s_mk_rdy[r - 1])) r--;
        if (r == 0) return 0;
        b = s_mk_rdy[r - 1];
        memmove(&s_mk_rdy[r - 1], &s_mk_rdy[r], (nr - r) * sizeof(s_mk_rdy[0]));
        nr--;
        s_mk_ord[n] = b;
        for (l = lp_in(b); l != DV_NONE; l = s_lp_up[l])
            if (--left[l] == 0) s_mk_end[n]++;
        n++;
        for (cur = lp_in(b); cur != DV_NONE && left[cur] == 0; ) cur = s_lp_up[cur];
        while (blk_suc(F, b, k) != DV_NONE) k++;
        for (; k > 0; k--) {
            uint32_t t = blk_suc(F, b, k - 1);
            if (is_back(b, t) || --s_mk_np[t] > 0) continue;
            if (nr >= BLK_ORD_MAX) return 0;
            s_mk_rdy[nr++] = t;
        }
    }
    if (n != all) return 0;
    for (uint32_t b = 0; b < nb; b++)
        if (!s_rch[b]) s_mk_ord[n++] = b;
    *cnt = all;
    return 1;
}

static uint32_t mk_nx(uint32_t i, uint32_t n)
{
    return i + 1 < n && !s_mk_end[i] ? s_blk_ord[i + 1] : DV_NONE;
}

static void mk_from(uint32_t t, uint32_t i)
{
    if (s_mk_fr[t] == DV_NONE || s_mk_fr[t] > i) s_mk_fr[t] = i;
}

static int mk_regs(const bir_func_t *F, uint32_t n, uint32_t *cnt)
{
    uint32_t end[MK_NREG], top = 0;

    for (uint32_t i = 0; i < n; i++) {
        uint32_t b = s_blk_ord[i];
        s_blk_pos[b] = i;
        s_mk_reg[b] = MK_NONE;
        s_mk_fr[b] = s_lp_sz[b] ? i - 1 : DV_NONE;
        s_mk_fst[i] = DV_NONE;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t b = s_blk_ord[i], nx = mk_nx(i, n);
        const bir_inst_t *X = blk_trm(F->first_block + b);
        for (uint32_t k = 0, t; (t = blk_suc(F, b, k)) != DV_NONE; k++)
            if (!is_back(b, t) && (t != nx || (X != NULL && X->op == BIR_SWITCH))) mk_from(t, i);
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t t = s_blk_ord[i], s = s_mk_fr[t], l;
        if (s == DV_NONE) continue;
        for (l = lp_in(s_blk_ord[s]); l != DV_NONE; ) {
            if (l != t && lp_has(l, t)) break;
            s = s_blk_pos[l] - 1;
            l = lp_in(s_blk_ord[s]);
        }
        while (s > 0 && s_mk_fr[s_blk_ord[s]] == DV_NONE) s--;
        s_mk_nxt[t] = s_mk_fst[s];
        s_mk_fst[s] = t;
    }
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t t = s_mk_fst[i]; t != DV_NONE; t = s_mk_nxt[t]) {
            uint32_t r = 0, e = s_blk_pos[t];
            while (r < top && end[r] >= i) r++;
            if (r == MK_NREG) return 0;
            if (r == top) top++;
            if (s_lp_sz[t]) e += s_lp_sz[t] - 1;
            end[r] = e;
            s_mk_reg[t] = (uint8_t)r;
        }
    }
    *cnt = top;
    return 1;
}

/* ---- Virtual Register Allocation ---- */

static void isel_refuse(const char *what);
static int icptr(const bir_inst_t *I, moperand_t *a, moperand_t *b, uint8_t *pd);
static moperand_t cndv(uint32_t v);

static void amd_cap(const char *what, unsigned lim)
{
    S.had_error = 1;
    if (S.capr) return;
    S.capr = 1;
    (void)be_fail(BC_E545, "amdgpu", what, lim);
}

static uint32_t new_vreg(int is_vector)
{
    uint32_t v = S.amd->vreg_count;
    if (v >= AMD_MAX_VREGS - 1) {
        amd_cap("virtual registers", (unsigned)AMD_MAX_VREGS);
        return AMD_MAX_VREGS - 1;
    }
    S.amd->vreg_count = v + 1;
    S.amd->reg_file[v] = (uint8_t)is_vector;
    /* Propagate divergence to per-vreg bitvector.
     * Most paths: is_vector correlates with divergence.
     * FP ops force VGPR even when uniform — caller uses new_vrd. */
    if (is_vector) vr_sdiv(S.amd, v);
    return v;
}

/* Create vreg with explicit divergence (for FP ops on uniform data) */
static uint32_t new_vrd(int is_vec, int is_div)
{
    uint32_t v = S.amd->vreg_count;
    if (v >= AMD_MAX_VREGS - 1) {
        amd_cap("virtual registers", (unsigned)AMD_MAX_VREGS);
        return AMD_MAX_VREGS - 1;
    }
    S.amd->vreg_count = v + 1;
    S.amd->reg_file[v] = (uint8_t)is_vec;
    if (is_div) vr_sdiv(S.amd, v);
    return v;
}

/* Map a BIR instruction result to a virtual register.
 * is_vector picks the register file (SGPR vs VGPR).
 * Divergence comes from BIR-level analysis — FP ops may be
 * VGPR (is_vector=1) but uniform (!divergent). */
static uint32_t map_bir_val(uint32_t bir_inst, int is_vector)
{
    if (bir_inst < BIR_MAX_INSTS && S.amd->val_vreg[bir_inst] != 0xFFFFFFFF) {
        if (is_vector) {
            S.amd->val_file[bir_inst] = 1;
            S.amd->reg_file[S.amd->val_vreg[bir_inst]] = 1;
        }
        return S.amd->val_vreg[bir_inst];
    }
    int div = (bir_inst < BIR_MAX_INSTS) ? is_divergent(bir_inst) : is_vector;
    uint32_t v = new_vrd(is_vector, div);
    if (bir_inst < BIR_MAX_INSTS) {
        S.amd->val_vreg[bir_inst] = v;
        S.amd->val_file[bir_inst] = (uint8_t)is_vector;
    }
    return v;
}

/* ---- Machine Instruction Emission ---- */

static moperand_t mop_none(void)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_NONE;
    return o;
}

static moperand_t mop_sgpr(uint16_t reg)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_SGPR;
    o.reg_num = reg;
    return o;
}

static moperand_t mop_vgpr(uint16_t reg)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_VGPR;
    o.reg_num = reg;
    return o;
}

static moperand_t mop_vreg_s(uint32_t vreg)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_VREG_S;
    o.reg_num = vreg;
    return o;
}

static moperand_t mop_vreg_v(uint32_t vreg)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_VREG_V;
    o.reg_num = vreg;
    return o;
}

static moperand_t mop_imm(int32_t val)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_IMM;
    o.imm = val;
    return o;
}

static moperand_t mop_label(uint32_t mblock)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_LABEL;
    o.imm = (int32_t)mblock;
    return o;
}

static moperand_t mop_special(int id)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_SPECIAL;
    o.imm = id;
    return o;
}

static moperand_t mop_vreg(uint32_t vreg, int is_vector)
{
    return is_vector ? mop_vreg_v(vreg) : mop_vreg_s(vreg);
}

static moperand_t mop_gsym(uint16_t slot)
{
    moperand_t o;
    memset(&o, 0, sizeof(o));
    o.kind = MOP_GSYM;
    o.reg_num = slot;
    return o;
}

/* Emit a machine instruction, returns its index */
static uint32_t emit_minst(uint16_t op, uint8_t ndefs, uint8_t nuses,
                           moperand_t *ops, uint16_t flags)
{
    amd_module_t *A = S.amd;
    if (A->num_minsts >= AMD_MAX_MINSTS) {
        amd_cap("machine instructions", (unsigned)AMD_MAX_MINSTS);
        return A->num_minsts - 1;
    }
    uint32_t idx = A->num_minsts++;
    minst_t *mi = &A->minsts[idx];
    mi->op = op;
    mi->num_defs = ndefs;
    mi->num_uses = nuses;
    mi->flags = flags;
    uint8_t total = ndefs + nuses;
    for (uint8_t i = 0; i < total && i < MINST_MAX_OPS; i++)
        mi->operands[i] = ops[i];
    for (uint8_t i = total; i < MINST_MAX_OPS; i++)
        mi->operands[i] = mop_none();
    return idx;
}

/* Convenience: emit 1-def, N-use instruction */
static uint32_t emit1(uint16_t op, moperand_t dst, moperand_t s0)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = dst; ops[1] = s0;
    return emit_minst(op, 1, 1, ops, 0);
}

static uint32_t emit2(uint16_t op, moperand_t dst, moperand_t s0, moperand_t s1)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = dst; ops[1] = s0; ops[2] = s1;
    return emit_minst(op, 1, 2, ops, 0);
}

static uint32_t emit3(uint16_t op, moperand_t dst,
                      moperand_t s0, moperand_t s1, moperand_t s2)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = dst; ops[1] = s0; ops[2] = s1; ops[3] = s2;
    return emit_minst(op, 1, 3, ops, 0);
}

/* Emit 0-def instruction (stores, branches, barriers) */
static uint32_t emit0_1(uint16_t op, moperand_t s0)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = s0;
    return emit_minst(op, 0, 1, ops, 0);
}

static uint32_t emit0_2(uint16_t op, moperand_t s0, moperand_t s1)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = s0; ops[1] = s1;
    return emit_minst(op, 0, 2, ops, 0);
}

static uint32_t emit0_0(uint16_t op, uint16_t flags)
{
    moperand_t ops[MINST_MAX_OPS];
    return emit_minst(op, 0, 0, ops, flags);
}

/* Emit with explicit flags */
static uint32_t emit2f(uint16_t op, moperand_t dst, moperand_t s0,
                       moperand_t s1, uint16_t flags)
{
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = dst; ops[1] = s0; ops[2] = s1;
    return emit_minst(op, 1, 2, ops, flags);
}

/* ---- Wait Helpers (GFX11 vs GFX12) ---- */

/* GFX12 splits s_waitcnt into per-counter instructions.
   These helpers pick the right one so isel doesn't have to care. */

static void emit_wait_vm(void)
{
    if (S.amd->target >= AMD_TARGET_GFX1200) {
        emit0_0(AMD_S_WAIT_LOADCNT, 0);
        emit0_0(AMD_S_WAIT_STORECNT, 0);
    } else {
        emit0_0(AMD_S_WAITCNT, AMD_WAIT_VMCNT0);
    }
}

static void emit_wait_smem(void)
{
    if (S.amd->target >= AMD_TARGET_GFX1200) {
        emit0_0(AMD_S_WAIT_KMCNT, 0);
    } else {
        emit0_0(AMD_S_WAITCNT, AMD_WAIT_LGKMCNT0);
    }
}

static void emit_wait_ds(void)
{
    if (S.amd->target >= AMD_TARGET_GFX1200) {
        emit0_0(AMD_S_WAIT_DSCNT, 0);
    } else {
        emit0_0(AMD_S_WAITCNT, AMD_WAIT_LGKMCNT0);
    }
}

static void emit_wait_all(void)
{
    if (S.amd->target >= AMD_TARGET_GFX1200) {
        emit0_0(AMD_S_WAIT_LOADCNT, 0);
        emit0_0(AMD_S_WAIT_STORECNT, 0);
        emit0_0(AMD_S_WAIT_KMCNT, 0);
        emit0_0(AMD_S_WAIT_DSCNT, 0);
    } else {
        emit0_0(AMD_S_WAITCNT, AMD_WAIT_ALL);
    }
}

/* ---- Resolve BIR Value to Machine Operand ---- */

static int hfty(uint32_t ty)
{
    return ty < S.bir->num_types && S.bir->types[ty].kind == BIR_TYPE_FLOAT && S.bir->types[ty].width == 16;
}

/* Half bits of a double, ties to even. */
static uint32_t hfbit(double d)
{
    uint64_t b, m;
    uint32_t sg, r, sh;
    int e;

    memcpy(&b, &d, 8);
    sg = (uint32_t)(b >> 48) & 0x8000u;
    e  = (int)((b >> 52) & 0x7FF) - 1023;
    m  = b & 0xFFFFFFFFFFFFFull;
    if (e == 1024) return sg | 0x7C00u | (m ? 0x200u : 0u);
    if (e > 15) return sg | 0x7C00u;
    if (e < -25) return sg;
    m |= 1ull << 52;
    sh = e < -14 ? (uint32_t)(28 - e) : 42u;
    r  = (uint32_t)(m >> sh);
    b  = m & ((1ull << sh) - 1u);
    if (b > 1ull << (sh - 1) || (b == 1ull << (sh - 1) && (r & 1u))) r++;
    return sg | (e < -14 ? r : r + ((uint32_t)(e + 14) << 10));
}

static moperand_t resolve_val(uint32_t val, int want_vector)
{
    if (val == BIR_VAL_NONE) return mop_imm(0);

    if (BIR_VAL_IS_CONST(val)) {
        uint32_t ci = BIR_VAL_INDEX(val);
        if (ci < S.bir->num_consts) {
            const bir_const_t *C = &S.bir->consts[ci];
            switch (C->kind) {
            case BIR_CONST_INT:
                return mop_imm((int32_t)C->d.ival);
            case BIR_CONST_FLOAT: {
                /* Reinterpret float bits as int32 for immediate */
                float f = (float)C->d.fval;
                int32_t bits;
                if (hfty(C->type)) return mop_imm((int32_t)hfbit(C->d.fval));
                memcpy(&bits, &f, 4);
                return mop_imm(bits);
            }
            case BIR_CONST_NULL:
            case BIR_CONST_ZERO:
                return mop_imm(0);
            case BIR_CONST_UNDEF:
                return mop_imm(0);
            default:
                return mop_imm(0);
            }
        }
        return mop_imm(0);
    }

    uint32_t idx = BIR_VAL_INDEX(val);
    if (idx < BIR_MAX_INSTS && S.amd->val_vreg[idx] != 0xFFFFFFFF) {
        uint32_t vreg = S.amd->val_vreg[idx];
        int is_vec = S.amd->val_file[idx];
        if (want_vector && !is_vec) {
            /* Need to move scalar to vector */
            uint32_t vv = new_vreg(1);
            emit1(AMD_V_MOV_B32, mop_vreg_v(vv), mop_vreg_s(vreg));
            return mop_vreg_v(vv);
        }
        return mop_vreg(vreg, is_vec);
    }

    return mop_imm(0);
}

/* Ensure an operand is in a VGPR (move from SGPR/imm if needed) */
static moperand_t ensure_vgpr(moperand_t op)
{
    if (op.kind == MOP_VREG_V || op.kind == MOP_VGPR) return op;
    uint32_t v = new_vreg(1);
    emit1(AMD_V_MOV_B32, mop_vreg_v(v), op);
    return mop_vreg_v(v);
}

/* The next even SGPR pair from r, stepping over the ones millicode keeps. */
static uint16_t sg_hop(uint16_t r)
{
    if (r & 1) r++;
    return S.hop && r >= MC_SLOW && r < MC_STOP ? (uint16_t)MC_STOP : r;
}

/* ---- SNAP: what MVS had in 1972 and CUDA still doesn't ----
 * Each kernel parameter's SGPR value gets written to a host-visible
 * diagnostic buffer.  When things go sideways you read the buffer
 * instead of staring at assembly like it owes you money. */
static void snap_emit(void)
{
    if (!S.amd->snap_mode || !S.is_kernel || S.snap_nparam == 0) return;

    /* Where shall we send the evidence? */
    uint16_t sb = sg_hop(S.next_param_sgpr);
    if (sb + 1 >= AMD_MAX_SGPRS) {
        amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
        return;
    }
    S.next_param_sgpr = sb + 2;
    S.snap_base = sb;

    emit2(AMD_S_LOAD_DWORDX2, mop_sgpr(sb),
          mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)S.snap_koff));
    emit_wait_smem();

    /* Photograph each suspect and file it in the buffer */
    uint32_t np = S.snap_nparam;
    if (np > 64) np = 64;

    for (uint32_t i = 0; i < np; i++) {
        uint32_t voff = new_vreg(1);
        uint32_t vdat = new_vreg(1);
        emit1(AMD_V_MOV_B32, mop_vreg_v(voff),
              mop_imm((int32_t)(i * 4)));
        emit1(AMD_V_MOV_B32, mop_vreg_v(vdat),
              mop_sgpr(S.snap_sgprs[i]));

        moperand_t ops[MINST_MAX_OPS];
        ops[0] = mop_vreg_v(voff);
        ops[1] = mop_vreg_v(vdat);
        ops[2] = mop_sgpr(sb);
        emit_minst(AMD_GLOBAL_STORE_DWORD, 0, 3, ops, 0);
    }

    /* Wait for the photographs to develop before proceeding */
    emit0_0(AMD_S_WAITCNT, AMD_WAIT_VMCNT0);

    printf("  snap: %u params instrumented, buffer at kernarg+%u\n",
           np, S.snap_koff);
}

/* Get the BIR type width in bits. Default 32 for pointers, etc. */
static int bir_type_width(uint32_t tidx)
{
    if (tidx >= S.bir->num_types) return 32;
    const bir_type_t *t = &S.bir->types[tidx];
    if (t->kind == BIR_TYPE_INT || t->kind == BIR_TYPE_FLOAT
        || t->kind == BIR_TYPE_BFLOAT)
        return t->width;
    if (t->kind == BIR_TYPE_PTR) return 64;
    if (t->kind == BIR_TYPE_ARRAY)
        return (int)t->count * bir_type_width(t->inner);
    return 32;
}

/* Get type kind */
static int bir_type_kind(uint32_t tidx)
{
    if (tidx >= S.bir->num_types) return BIR_TYPE_INT;
    return S.bir->types[tidx].kind;
}

/* Get the address space of a pointer type */
static int get_addrspace(uint32_t tidx)
{
    if (tidx >= S.bir->num_types) return BIR_AS_GLOBAL;
    const bir_type_t *t = &S.bir->types[tidx];
    if (t->kind == BIR_TYPE_PTR) return t->addrspace;
    return BIR_AS_GLOBAL;
}

static uint32_t pointee_size(uint32_t ptr_type)
{
    return bir_gsz(S.bir, ptr_type, 8);
}

static int agty(uint32_t ty)
{
    int k = bir_type_kind(ty);

    return k == BIR_TYPE_STRUCT || k == BIR_TYPE_ARRAY || k == BIR_TYPE_VECTOR;
}

uint32_t amd_koff(const bir_module_t *M, const bir_func_t *F, uint32_t p)
{
    const bir_type_t *T;
    uint32_t off = 0;

    if (F->type >= M->num_types) return p * 8;
    T = &M->types[F->type];
    for (uint32_t k = 0; k < p; k++) {
        uint32_t f = T->count + k, ty = f < M->num_type_fields ? M->type_fields[f] : M->num_types;
        uint8_t kd = ty < M->num_types ? M->types[ty].kind : (uint8_t)BIR_TYPE_INT;
        uint32_t sz = 0;
        if (kd == BIR_TYPE_STRUCT || kd == BIR_TYPE_ARRAY || kd == BIR_TYPE_VECTOR)
            sz = bir_bsz(M, ty, 8);
        off += sz > 8 ? (sz + 7u) & ~7u : 8u;
    }
    return off;
}

static void amd_unsz(const char *what, uint32_t ty)
{
    char buf[128];
    if (bir_type_str(S.bir, ty, buf, (int)sizeof buf) <= 0) buf[0] = 0;
    (void)be_fail(BC_E540, "amdgpu", what, buf);
    S.had_error = 1;
}

/* ---- Instruction Selection: Individual BIR Opcodes ---- */

static int rtnop(minst_t *mi, uint32_t k, const uint32_t *map)
{
    moperand_t *o = &mi->operands[k];

    if (o->kind == MOP_IMM) return k >= mi->num_defs;
    if (o->kind != MOP_VGPR || o->nreg > 1 || o->reg_num >= AMD_MAX_VGPRS) return 0;
    if (map[o->reg_num] == 0) return 0;
    *o = mop_vreg_v(map[o->reg_num] - 1);
    return 1;
}

static uint32_t rtnarg(moperand_t a)
{
    uint32_t v;

    if (a.kind == MOP_VREG_V) return a.reg_num;
    v = new_vreg(1);
    emit1(AMD_V_MOV_B32, mop_vreg_v(v), a);
    return v;
}

static int rtnin(const amd_module_t *L, moperand_t dst, moperand_t a, moperand_t b)
{
    uint32_t map[AMD_MAX_VGPRS] = { 0 }, last = L->num_minsts;

    if (L->num_mfuncs != 1 || L->num_mblocks != 1) return 0;
    for (uint32_t i = 0; i < L->num_minsts; i++) {
        const minst_t *m = &L->minsts[i];
        if (m->num_defs < 1 || m->num_defs + m->num_uses > MINST_MAX_OPS) return 0;
        if (m->num_defs > 1 && (m->num_defs > 2 || m->operands[1].kind != MOP_SPECIAL)) return 0;
        if (m->operands[0].kind == MOP_VGPR && m->operands[0].reg_num == 0) last = i;
    }
    if (last == L->num_minsts) return 0;
    map[0] = rtnarg(a) + 1u;
    map[1] = rtnarg(b) + 1u;
    for (uint32_t i = 0; i < L->num_minsts; i++) {
        minst_t m = L->minsts[i];
        uint32_t d = m.operands[0].reg_num;
        for (uint32_t k = m.num_defs; k < (uint32_t)m.num_defs + m.num_uses; k++)
            if (!rtnop(&m, k, map)) return 0;
        if (m.operands[0].kind != MOP_VGPR || d >= AMD_MAX_VGPRS) return 0;
        map[d] = i == last ? dst.reg_num + 1u : new_vreg(1) + 1u;
        if (!rtnop(&m, 0, map)) return 0;
        emit_minst(m.op, m.num_defs, m.num_uses, m.operands, m.flags);
    }
    return 1;
}

static void idiv(uint16_t op, moperand_t dst, moperand_t a, moperand_t b)
{
    static const char *const name[5] = { "udiv32", "urem32", "sdiv32", "srem32", "fdiv32" };
    uint32_t r = op == BIR_UDIV ? 0 : op == BIR_UREM ? 1 : op == BIR_SDIV ? 2
               : op == BIR_SREM ? 3 : 4;

    if (S.rtn[r] == NULL) {
        S.rtn[r] = amd_mnew();
        if (S.rtn[r] == NULL || !amd_rtn(S.rtn[r], S.amd, name[r])) { S.had_error = 1; return; }
    }
    if (!rtnin(S.rtn[r], dst, a, b)) isel_refuse(name[r]);
}

static void fun2(moperand_t dst, moperand_t a, moperand_t b, uint32_t rt)
{
    moperand_t o[MINST_MAX_OPS];

    o[0] = dst;
    o[1] = mop_vreg_v(new_vreg(1));
    o[2] = ensure_vgpr(a);
    o[3] = mop_imm(0);
    o[4] = ensure_vgpr(b);
    o[5] = mop_imm(0);
    emit_minst(AMD_MCALL, 2, 4, o, (uint16_t)rt);
    S.mf->mcall |= (uint16_t)(1u << rt);
}

static int fcis(uint32_t v, double want)
{
    uint32_t c = BIR_VAL_INDEX(v);

    return BIR_VAL_IS_CONST(v) && c < S.bir->num_consts
        && S.bir->consts[c].kind == BIR_CONST_FLOAT && S.bir->consts[c].d.fval == want;
}

static const bir_inst_t *finst(uint32_t v, int op)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || i >= S.bir->num_insts) return NULL;
    return S.bir->insts[i].op == op ? &S.bir->insts[i] : NULL;
}

/* tanhf arrives as (e - 1) / (e + 1) with e = exp2(x * 2/ln 2), which is inf/inf for a big x */
static int tanhx(const bir_inst_t *I, uint32_t *x)
{
    const bir_inst_t *n = finst(I->operands[0], BIR_FSUB), *d = finst(I->operands[1], BIR_FADD);
    const bir_inst_t *e, *m;

    if (n == NULL || d == NULL || n->operands[0] != d->operands[0]) return 0;
    if (!fcis(n->operands[1], 1.0) || !fcis(d->operands[1], 1.0)) return 0;
    e = finst(n->operands[0], BIR_EXP2);
    m = e != NULL ? finst(e->operands[0], BIR_FMUL) : NULL;
    if (m == NULL || !fcis(m->operands[1], 2.8853900817779268)) return 0;
    *x = m->operands[0];
    return 1;
}

static int tanhs(const bir_inst_t *I)
{
    const bir_inst_t *c = finst(I->operands[0], BIR_FCMP), *q = finst(I->operands[2], BIR_FDIV);
    uint32_t x;

    return c != NULL && q != NULL && fcis(I->operands[1], 1.0) && fcis(c->operands[1], 1e30) && tanhx(q, &x);
}

/* erff arrives as x < 0 ? -r : r with r = 1 - poly * exp2(-x^2 / ln 2), which is zero for a small x */
static int erfx(const bir_inst_t *I, uint32_t *x)
{
    const bir_inst_t *n = finst(I->operands[1], BIR_FSUB), *r = finst(I->operands[2], BIR_FSUB);
    const bir_inst_t *m, *e, *q, *s, *a;

    if (n == NULL || r == NULL || n->operands[1] != I->operands[2]) return 0;
    if (!fcis(n->operands[0], 0.0) || !fcis(r->operands[0], 1.0)) return 0;
    m = finst(r->operands[1], BIR_FMUL);
    e = m != NULL ? finst(m->operands[1], BIR_EXP2) : NULL;
    q = e != NULL ? finst(e->operands[0], BIR_FMUL) : NULL;
    if (q == NULL || !fcis(q->operands[1], -1.4426950408889634)) return 0;
    s = finst(q->operands[0], BIR_FMUL);
    if (s == NULL || s->operands[0] != s->operands[1]) return 0;
    a = finst(s->operands[0], BIR_FABS);
    if (a == NULL) return 0;
    *x = a->operands[0];
    return 1;
}

/* expm1f arrives as exp2(x / ln 2) - 1 and log1pf as log2(x + 1) * ln 2, both zero for a small x */
static int m1x(const bir_inst_t *I, uint32_t *x)
{
    const bir_inst_t *e, *m;

    if (I->op == BIR_FSUB && fcis(I->operands[1], 1.0)) {
        e = finst(I->operands[0], BIR_EXP2);
        m = e != NULL ? finst(e->operands[0], BIR_FMUL) : NULL;
        if (m == NULL || !fcis(m->operands[1], 1.4426950408889634)) return -1;
        *x = m->operands[0];
        return MC_EXM32;
    }
    if (I->op == BIR_FMUL && fcis(I->operands[1], 0.6931471805599453)) {
        e = finst(I->operands[0], BIR_LOG2);
        m = e != NULL ? finst(e->operands[0], BIR_FADD) : NULL;
        if (m == NULL || !fcis(m->operands[1], 1.0)) return -1;
        *x = m->operands[0];
        return MC_LGP32;
    }
    return -1;
}

static void fun1(moperand_t dst, moperand_t a, uint32_t rt)
{
    moperand_t o[MINST_MAX_OPS];

    o[0] = dst;
    o[1] = mop_vreg_v(new_vreg(1));
    o[2] = ensure_vgpr(a);
    o[3] = mop_imm(0);
    o[4] = mop_imm(0);
    o[5] = mop_imm(0);
    emit_minst(AMD_MCALL, 2, 4, o, (uint16_t)rt);
    S.mf->mcall |= (uint16_t)(1u << rt);
}

static void isel_prim(uint32_t idx, const bir_inst_t *I)
{
    static const uint8_t rt[BIR_PN_COUNT] = {
        [BIR_PN_TANH] = MC_TANH32, [BIR_PN_POW] = MC_POW32,
        [BIR_PN_EXPM1] = MC_EXM32, [BIR_PN_LOG1P] = MC_LGP32,
    };
    uint32_t vr = map_bir_val(idx, 1);
    moperand_t a;

    if (I->subop > BIR_PN_LOG1P) { isel_refuse("prim"); return; }
    S.amd->val_file[idx] = 1;
    S.amd->reg_file[vr] = 1;
    a = resolve_val(I->operands[0], 1);
    if (bir_parg(I->subop) == 2) fun2(mop_vreg_v(vr), a, resolve_val(I->operands[1], 1), rt[I->subop]);
    else                         fun1(mop_vreg_v(vr), a, rt[I->subop]);
}

static void isel_arith(uint32_t idx, const bir_inst_t *I, int div)
{
    moperand_t src0 = resolve_val(I->operands[0], div);
    moperand_t src1 = resolve_val(I->operands[1], div);
    uint32_t vr = map_bir_val(idx, div);
    moperand_t dst = mop_vreg(vr, div);
    uint32_t tx = BIR_VAL_NONE;

    if (div) {
        src0 = ensure_vgpr(src0);
        /* For VOP2, src1 must be VGPR */
        switch (I->op) {
        case BIR_ADD:  emit2(AMD_V_ADD_U32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_SUB:  emit2(AMD_V_SUB_U32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_MUL:  emit2(AMD_V_MUL_LO_U32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_FADD: emit2(AMD_V_ADD_F32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_FSUB:
            if (m1x(I, &tx) >= 0) fun1(dst, resolve_val(tx, 1), (uint32_t)m1x(I, &tx));
            else emit2(AMD_V_SUB_F32, dst, src0, ensure_vgpr(src1));
            break;
        case BIR_FMUL:
            if (m1x(I, &tx) >= 0) fun1(dst, resolve_val(tx, 1), (uint32_t)m1x(I, &tx));
            else emit2(AMD_V_MUL_F32, dst, src0, ensure_vgpr(src1));
            break;
        case BIR_FMAX: emit2(AMD_V_MAX_F32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_FMIN: emit2(AMD_V_MIN_F32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_FDIV:
            if (tanhx(I, &tx)) fun1(dst, resolve_val(tx, 1), MC_TANH32);
            else idiv(I->op, dst, src0, src1);
            break;
        case BIR_FREM: fun2(dst, src0, src1, MC_FREM32); break;
        case BIR_AND:  emit2(AMD_V_AND_B32, dst, src0, ensure_vgpr(src1)); break;
        case BIR_OR:   emit2(AMD_V_OR_B32,  dst, src0, ensure_vgpr(src1)); break;
        case BIR_XOR:  emit2(AMD_V_XOR_B32, dst, src0, ensure_vgpr(src1)); break;
        /* Reversed operand order for vector shift: VOP2 shift uses REV encoding */
        case BIR_SHL:  emit2(AMD_V_LSHLREV_B32, dst, ensure_vgpr(src1), src0); break;
        case BIR_LSHR: emit2(AMD_V_LSHRREV_B32, dst, ensure_vgpr(src1), src0); break;
        case BIR_ASHR: emit2(AMD_V_ASHRREV_I32, dst, ensure_vgpr(src1), src0); break;
        case BIR_SDIV: case BIR_UDIV: case BIR_SREM: case BIR_UREM:
            idiv(I->op, dst, src0, src1);
            break;
        default: break;
        }
    } else {
        /* Scalar (uniform) path.
         * Guard: if either operand landed in a VGPR (source was computed
         * divergently), the scalar ALU can't read it.  Promote the whole
         * op to VALU rather than let the encoder silently read s0. */
        int vprom = (src0.kind == MOP_VGPR || src0.kind == MOP_VREG_V ||
                     src1.kind == MOP_VGPR || src1.kind == MOP_VREG_V);
        /* CDNA s_add/s_sub hazard: yields 0 when both operands come
         * fresh from SMEM loads.  Promote to VALU even when both are
         * scalar vregs — the pipe hasn't settled yet. */
        if (!vprom && S.mf->smem_hz &&
            (I->op == BIR_ADD || I->op == BIR_SUB) &&
            src0.kind == MOP_VREG_S && src1.kind == MOP_VREG_S)
            vprom = 1;

        if (vprom) {
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            dst = mop_vreg_v(vr);
            src0 = ensure_vgpr(src0);
            src1 = ensure_vgpr(src1);
        }
        switch (I->op) {
        case BIR_ADD:
            emit2(vprom ? AMD_V_ADD_U32  : AMD_S_ADD_I32,  dst, src0, src1);
            break;
        case BIR_SUB:
            emit2(vprom ? AMD_V_SUB_U32  : AMD_S_SUB_U32,  dst, src0, src1);
            break;
        case BIR_MUL:
            emit2(vprom ? AMD_V_MUL_LO_U32 : AMD_S_MUL_I32, dst, src0, src1);
            break;
        case BIR_AND:
            emit2(vprom ? AMD_V_AND_B32  : AMD_S_AND_B32,  dst, src0, src1);
            break;
        case BIR_OR:
            emit2(vprom ? AMD_V_OR_B32   : AMD_S_OR_B32,   dst, src0, src1);
            break;
        case BIR_XOR:
            emit2(vprom ? AMD_V_XOR_B32  : AMD_S_XOR_B32,  dst, src0, src1);
            break;
        case BIR_SHL:
            if (vprom) emit2(AMD_V_LSHLREV_B32, dst, src1, src0);
            else       emit2(AMD_S_LSHL_B32,    dst, src0, src1);
            break;
        case BIR_LSHR:
            if (vprom) emit2(AMD_V_LSHRREV_B32, dst, src1, src0);
            else       emit2(AMD_S_LSHR_B32,    dst, src0, src1);
            break;
        case BIR_ASHR:
            if (vprom) emit2(AMD_V_ASHRREV_I32, dst, src1, src0);
            else       emit2(AMD_S_ASHR_I32,    dst, src0, src1);
            break;
        /* Float ops: no scalar float ALU on AMDGPU, always vector */
        case BIR_FADD: case BIR_FSUB: case BIR_FMUL:
        case BIR_FMAX: case BIR_FMIN:
        case BIR_FDIV: case BIR_FREM: {
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            moperand_t vdst = mop_vreg_v(vr);
            moperand_t vs0 = ensure_vgpr(src0);
            moperand_t vs1 = ensure_vgpr(src1);
            if (m1x(I, &tx) >= 0) fun1(vdst, resolve_val(tx, 1), (uint32_t)m1x(I, &tx));
            else if (I->op == BIR_FADD) emit2(AMD_V_ADD_F32, vdst, vs0, vs1);
            else if (I->op == BIR_FSUB) emit2(AMD_V_SUB_F32, vdst, vs0, vs1);
            else if (I->op == BIR_FMUL) emit2(AMD_V_MUL_F32, vdst, vs0, vs1);
            else if (I->op == BIR_FMAX) emit2(AMD_V_MAX_F32, vdst, vs0, vs1);
            else if (I->op == BIR_FMIN) emit2(AMD_V_MIN_F32, vdst, vs0, vs1);
            else if (I->op == BIR_FDIV && tanhx(I, &tx)) fun1(vdst, resolve_val(tx, 1), MC_TANH32);
            else if (I->op == BIR_FDIV) idiv(I->op, vdst, vs0, vs1);
            else fun2(vdst, vs0, vs1, MC_FREM32);
            break;
        }
        case BIR_SDIV: case BIR_UDIV: case BIR_SREM: case BIR_UREM:
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            idiv(I->op, mop_vreg_v(vr), src0, src1);
            break;
        default: break;
        }
    }
}

/* Map BIR integer comparison predicate to SOPC/VOPC opcode */
static uint16_t icmp_to_scmp(uint8_t pred)
{
    switch (pred) {
    case BIR_ICMP_EQ:  return AMD_S_CMP_EQ_U32;
    case BIR_ICMP_NE:  return AMD_S_CMP_NE_U32;
    case BIR_ICMP_SLT: return AMD_S_CMP_LT_I32;
    case BIR_ICMP_SLE: return AMD_S_CMP_LE_I32;
    case BIR_ICMP_SGT: return AMD_S_CMP_GT_I32;
    case BIR_ICMP_SGE: return AMD_S_CMP_GE_I32;
    case BIR_ICMP_ULT: return AMD_S_CMP_LT_U32;
    case BIR_ICMP_ULE: return AMD_S_CMP_LE_U32;
    case BIR_ICMP_UGT: return AMD_S_CMP_GT_U32;
    case BIR_ICMP_UGE: return AMD_S_CMP_GE_U32;
    default:           return AMD_S_CMP_EQ_U32;
    }
}

static uint16_t icmp_to_vcmp(uint8_t pred)
{
    switch (pred) {
    case BIR_ICMP_EQ:  return AMD_V_CMP_EQ_U32;
    case BIR_ICMP_NE:  return AMD_V_CMP_NE_U32;
    case BIR_ICMP_SLT: return AMD_V_CMP_LT_I32;
    case BIR_ICMP_SLE: return AMD_V_CMP_LE_I32;
    case BIR_ICMP_SGT: return AMD_V_CMP_GT_I32;
    case BIR_ICMP_SGE: return AMD_V_CMP_GE_I32;
    case BIR_ICMP_ULT: return AMD_V_CMP_LT_U32;
    case BIR_ICMP_ULE: return AMD_V_CMP_LE_U32;
    case BIR_ICMP_UGT: return AMD_V_CMP_GT_U32;
    case BIR_ICMP_UGE: return AMD_V_CMP_GE_U32;
    default:           return AMD_V_CMP_EQ_U32;
    }
}

static uint16_t fcmp_to_vcmp(uint8_t pred)
{
    switch (pred) {
    case BIR_FCMP_OEQ: return AMD_V_CMP_EQ_F32;
    case BIR_FCMP_ONE: return AMD_V_CMP_NE_F32;
    case BIR_FCMP_OLT: return AMD_V_CMP_LT_F32;
    case BIR_FCMP_OLE: return AMD_V_CMP_LE_F32;
    case BIR_FCMP_OGT: return AMD_V_CMP_GT_F32;
    case BIR_FCMP_OGE: return AMD_V_CMP_GE_F32;
    case BIR_FCMP_UEQ: return AMD_V_CMP_NLT_F32;  /* approximation */
    case BIR_FCMP_UNE: return AMD_V_CMP_NEQ_F32;
    case BIR_FCMP_ULT: return AMD_V_CMP_NGE_F32;
    case BIR_FCMP_ULE: return AMD_V_CMP_NGT_F32;
    case BIR_FCMP_UGT: return AMD_V_CMP_NLE_F32;
    case BIR_FCMP_UGE: return AMD_V_CMP_NLT_F32;
    case BIR_FCMP_ORD: return AMD_V_CMP_O_F32;
    case BIR_FCMP_UNO: return AMD_V_CMP_U_F32;
    default:           return AMD_V_CMP_EQ_F32;
    }
}

static void use_cnt(const bir_func_t *F)
{
    const bir_module_t *M = S.bir;
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        memset(&s_nuse[B->first_inst], 0, B->num_insts);
    }
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            uint32_t nops = get_num_ops(I);
            for (uint32_t k = 0; k < nops; k++) {
                uint32_t v = op_isv(I, k) ? get_op(I, k) : BIR_VAL_NONE;
                if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) continue;
                v = BIR_VAL_INDEX(v);
                if (v < M->num_insts && s_nuse[v] < 2) s_nuse[v]++;
            }
        }
    }
}

static int cmp_brs(uint32_t idx)
{
    const bir_inst_t *T = blk_trm(S.current_bir_block);
    return T != NULL && T->op == BIR_BR_COND && s_nuse[idx] == 1 &&
           T->operands[0] == BIR_MAKE_VAL(idx);
}

#define BR_NONE 0
#define BR_VCC  1
#define BR_SCC  2

static int ishf(uint32_t v)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE) return 0;
    if (BIR_VAL_IS_CONST(v)) return i < S.bir->num_consts && hfty(S.bir->consts[i].type);
    return i < S.bir->num_insts && hfty(S.bir->insts[i].type);
}

/* A float in a VGPR as an f32, whether it is a half or not. */
static moperand_t flv(uint32_t v)
{
    moperand_t a = ensure_vgpr(resolve_val(v, 1)), d;

    if (!ishf(v)) return a;
    d = mop_vreg_v(new_vreg(1));
    emit1(AMD_V_CVT_F32_F16, d, a);
    return d;
}

/* An f32 has room enough that one half op done in it and rounded back is exact. */
static void bfrnd(moperand_t d, moperand_t x)
{
    moperand_t odd = mop_vreg_v(new_vreg(1)), up = mop_vreg_v(new_vreg(1)), nan = mop_vreg_v(new_vreg(1));

    emit3(AMD_V_BFE_U32, odd, x, mop_imm(16), mop_imm(1));
    emit2(AMD_V_ADD_U32, up, mop_imm(0x7FFF), x);
    emit2(AMD_V_ADD_U32, up, up, odd);
    emit2(AMD_V_OR_B32, nan, mop_imm(0x400000), x);
    emit0_2(AMD_V_CMP_U_F32, x, x);
    emit3(AMD_V_CNDMASK_B32, up, up, nan, mop_special(AMD_SPEC_VCC));
    emit2(AMD_V_LSHRREV_B32, d, mop_imm(16), up);
}

static moperand_t svgpr(uint32_t v)
{
    moperand_t r = ensure_vgpr(resolve_val(v, 1));
    int w = BIR_VAL_IS_CONST(v) ? 32 : bir_type_width(S.bir->insts[BIR_VAL_INDEX(v)].type);

    if (w > 1 && w < 32) {
        moperand_t x = mop_vreg_v(new_vreg(1));
        emit3(AMD_V_BFE_I32, x, r, mop_imm(0), mop_imm(w));
        return x;
    }
    return r;
}

static int isel_hf(uint32_t idx, const bir_inst_t *I)
{
    int res = hfty(I->type), src = I->num_operands > 0 && I->num_operands != BIR_OPERANDS_OVERFLOW && ishf(I->operands[0]);
    moperand_t dst, t;

    if (!res && !src) return 0;
    switch (I->op) {
    case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FMAX: case BIR_FMIN: case BIR_FDIV:
    case BIR_FABS: case BIR_SITOFP: case BIR_UITOFP: case BIR_FPTOSI: case BIR_FPTOUI:
        break;
    case BIR_FREM: case BIR_SQRT: case BIR_RSQ: case BIR_RCP: case BIR_EXP2: case BIR_LOG2:
    case BIR_SIN: case BIR_COS: case BIR_FLOOR: case BIR_CEIL: case BIR_FTRUNC: case BIR_RNDNE:
        isel_refuse("this op on a half");
        return 1;
    default:
        return 0;
    }
    dst = mop_vreg_v(map_bir_val(idx, 1));
    t = mop_vreg_v(new_vreg(1));
    switch (I->op) {
    case BIR_FADD: emit2(AMD_V_ADD_F32, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_FSUB: emit2(AMD_V_SUB_F32, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_FMUL: emit2(AMD_V_MUL_F32, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_FMAX: emit2(AMD_V_MAX_F32, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_FMIN: emit2(AMD_V_MIN_F32, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_FDIV: idiv(BIR_FDIV, t, flv(I->operands[0]), flv(I->operands[1])); break;
    case BIR_SITOFP: emit1(AMD_V_CVT_F32_I32, t, svgpr(I->operands[0])); break;
    case BIR_UITOFP: emit1(AMD_V_CVT_F32_U32, t, ensure_vgpr(resolve_val(I->operands[0], 1))); break;
    case BIR_FPTOSI: emit1(AMD_V_CVT_I32_F32, dst, flv(I->operands[0])); return 1;
    case BIR_FPTOUI: emit1(AMD_V_CVT_U32_F32, dst, flv(I->operands[0])); return 1;
    default:
        emit2(AMD_V_AND_B32, dst, mop_imm(0x7FFF), ensure_vgpr(resolve_val(I->operands[0], 1)));
        return 1;
    }
    emit1(AMD_V_CVT_F16_F32, dst, t);
    return 1;
}

static int br_cmp(uint32_t val)
{
    if (val == BIR_VAL_NONE || BIR_VAL_IS_CONST(val)) return BR_NONE;
    uint32_t idx = BIR_VAL_INDEX(val);
    const bir_block_t *B = &S.bir->blocks[S.current_bir_block];
    if (idx < B->first_inst || idx - B->first_inst >= B->num_insts) return BR_NONE;
    const bir_inst_t *C = &S.bir->insts[idx];
    if ((C->op != BIR_ICMP && C->op != BIR_FCMP) || !cmp_brs(idx)) return BR_NONE;

    int vec = C->op == BIR_FCMP || is_divergent(idx);
    moperand_t s0 = C->op == BIR_FCMP ? flv(C->operands[0]) : resolve_val(C->operands[0], vec);
    moperand_t s1 = C->op == BIR_FCMP ? flv(C->operands[1]) : resolve_val(C->operands[1], vec);
    uint8_t pd = C->subop;
    if (C->op == BIR_ICMP && icptr(C, &s0, &s1, &pd)) vec = 1;
    if (!vec && s0.kind != MOP_VREG_V && s1.kind != MOP_VREG_V) {
        emit0_2(icmp_to_scmp(pd), s0, s1);
        return BR_SCC;
    }
    s0 = ensure_vgpr(s0);
    s1 = ensure_vgpr(s1);
    emit0_2(C->op == BIR_FCMP ? fcmp_to_vcmp(C->subop) : icmp_to_vcmp(pd),
            s0, s1);
    return BR_VCC;
}

static void br_vcc(uint32_t val)
{
    if (br_cmp(val)) return;
    moperand_t vcond = cndv(val);
    /* VOPC: immediate must be SRC0 (VSRC1 is VGPR-only). NE is commutative. */
    emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), vcond);
}

static void isel_icmp(uint32_t idx, const bir_inst_t *I, int div)
{
    if (cmp_brs(idx)) return;
    moperand_t src0 = resolve_val(I->operands[0], div);
    moperand_t src1 = resolve_val(I->operands[1], div);
    uint8_t pd = I->subop;
    if (icptr(I, &src0, &src1, &pd)) div = 1;
    uint32_t vr = map_bir_val(idx, div);

    if (div) {
        /* VOPC: v_cmp_* sets VCC. Materialize to VGPR via v_cndmask_b32 */
        moperand_t vs0 = ensure_vgpr(src0);
        moperand_t vs1 = ensure_vgpr(src1);
        uint16_t vcmp = icmp_to_vcmp(pd);
        /* VOPC writes VCC implicitly */
        emit0_2(vcmp, vs0, vs1);
        /* Materialize: vDst = vcc ? 1 : 0.
           VOP2 VSRC1 must be a VGPR — literals there silently become v0.
           Ask me how I know. */
        uint32_t one_vr = new_vreg(1);
        emit1(AMD_V_MOV_B32, mop_vreg_v(one_vr), mop_imm(1));
        emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr),
              mop_imm(0), mop_vreg_v(one_vr),
              mop_special(AMD_SPEC_VCC));
    } else if (src0.kind == MOP_VGPR || src0.kind == MOP_VREG_V ||
               src1.kind == MOP_VGPR || src1.kind == MOP_VREG_V) {
        /* Operand landed in VGPR — can't use SOPC, promote to VOPC */
        moperand_t vs0 = ensure_vgpr(src0);
        moperand_t vs1 = ensure_vgpr(src1);
        uint16_t vcmp = icmp_to_vcmp(pd);
        emit0_2(vcmp, vs0, vs1);
        uint32_t one_vr = new_vreg(1);
        emit1(AMD_V_MOV_B32, mop_vreg_v(one_vr), mop_imm(1));
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr),
              mop_imm(0), mop_vreg_v(one_vr),
              mop_special(AMD_SPEC_VCC));
    } else {
        /* SOPC: s_cmp_* sets SCC. Materialize via s_cselect_b32 */
        uint16_t scmp = icmp_to_scmp(pd);
        emit0_2(scmp, src0, src1);
        emit2(AMD_S_CSELECT_B32, mop_vreg_s(vr), mop_imm(1), mop_imm(0));
    }
}

static void isel_fcmp(uint32_t idx, const bir_inst_t *I)
{
    if (cmp_brs(idx)) return;
    /* FCMP is always vector */
    moperand_t src0 = flv(I->operands[0]);
    moperand_t src1 = flv(I->operands[1]);
    uint32_t vr = map_bir_val(idx, 1);
    uint16_t vcmp = fcmp_to_vcmp(I->subop);
    emit0_2(vcmp, src0, src1);
    uint32_t one_vr = new_vreg(1);
    emit1(AMD_V_MOV_B32, mop_vreg_v(one_vr), mop_imm(1));
    emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr),
          mop_imm(0), mop_vreg_v(one_vr),
          mop_special(AMD_SPEC_VCC));
}

static void isel_conversion(uint32_t idx, const bir_inst_t *I, int div)
{
    moperand_t src = resolve_val(I->operands[0], div);
    uint32_t vr = map_bir_val(idx, div);

    /* Guard: source landed in VGPR but we're on the scalar path.
     * Promote to vector — scalar ALU can't read VGPRs, and
     * pretending otherwise leads to the encoder quietly substituting
     * s0 and a memory fault that ruins your afternoon. */
    if (!div && (src.kind == MOP_VGPR || src.kind == MOP_VREG_V)) {
        div = 1;
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
    }

    switch (I->op) {
    case BIR_TRUNC: {
        /* Truncate to narrower int: mask off high bits */
        int w = bir_type_width(I->type);
        if (w < 32) {
            uint32_t mask = (1u << w) - 1;
            if (div) {
                /* SRC0 takes the immediate, VSRC1 must be VGPR */
                emit2(AMD_V_AND_B32, mop_vreg_v(vr),
                      mop_imm((int32_t)mask), ensure_vgpr(src));
            } else {
                emit2(AMD_S_AND_B32, mop_vreg_s(vr), src, mop_imm((int32_t)mask));
            }
        } else {
            /* 32-bit trunc from 64-bit: just take low word (copy) */
            if (div)
                emit1(AMD_V_MOV_B32, mop_vreg_v(vr), ensure_vgpr(src));
            else
                emit1(AMD_S_MOV_B32, mop_vreg_s(vr), src);
        }
        break;
    }
    case BIR_ZEXT: {
        /* Zero-extend: for i1->i32, mask with 1. Otherwise just copy. */
        int src_w = 32;
        if (I->operands[0] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[0])) {
            uint32_t si = BIR_VAL_INDEX(I->operands[0]);
            if (si < S.bir->num_insts)
                src_w = bir_type_width(S.bir->insts[si].type);
        }
        if (src_w < 32) {
            uint32_t mask = (1u << src_w) - 1;
            if (div)
                emit2(AMD_V_AND_B32, mop_vreg_v(vr), mop_imm((int32_t)mask), ensure_vgpr(src));
            else
                emit2(AMD_S_AND_B32, mop_vreg_s(vr), src, mop_imm((int32_t)mask));
        } else {
            if (div)
                emit1(AMD_V_MOV_B32, mop_vreg_v(vr), ensure_vgpr(src));
            else
                emit1(AMD_S_MOV_B32, mop_vreg_s(vr), src);
        }
        break;
    }
    case BIR_SEXT: {
        /* Sign-extend: use BFE (bit field extract signed) */
        int src_w = 32;
        if (I->operands[0] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[0])) {
            uint32_t si = BIR_VAL_INDEX(I->operands[0]);
            if (si < S.bir->num_insts)
                src_w = bir_type_width(S.bir->insts[si].type);
        }
        if (src_w < 32 && div) {
            /* v_bfe_i32 vDst, src, 0, width */
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            emit3(AMD_V_BFE_I32, mop_vreg_v(vr),
                  ensure_vgpr(src), mop_imm(0), mop_imm(src_w));
        } else if (src_w < 32) {
            emit2(AMD_S_BFE_I32, mop_vreg_s(vr),
                  src, mop_imm(src_w << 16));
        } else {
            if (div)
                emit1(AMD_V_MOV_B32, mop_vreg_v(vr), ensure_vgpr(src));
            else
                emit1(AMD_S_MOV_B32, mop_vreg_s(vr), src);
        }
        break;
    }
    case BIR_SITOFP: {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_CVT_F32_I32, mop_vreg_v(vr), svgpr(I->operands[0]));
        break;
    }
    case BIR_UITOFP: {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_CVT_F32_U32, mop_vreg_v(vr), ensure_vgpr(src));
        break;
    }
    case BIR_FPTOSI: {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_CVT_I32_F32, mop_vreg_v(vr), ensure_vgpr(src));
        break;
    }
    case BIR_FPTOUI: {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_CVT_U32_F32, mop_vreg_v(vr), ensure_vgpr(src));
        break;
    }
    case BIR_FPTRUNC: {
        /* f64->f32, f32->f16, or f32->bf16 */
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        uint8_t dkind = I->type < S.bir->num_types
                       ? S.bir->types[I->type].kind : 0;
        if (dkind == BIR_TYPE_BFLOAT)
            bfrnd(mop_vreg_v(vr), ensure_vgpr(src));
        else if (bir_type_width(I->type) <= 16)
            emit1(AMD_V_CVT_F16_F32, mop_vreg_v(vr), ensure_vgpr(src));
        else
            emit1(AMD_V_CVT_F32_F64, mop_vreg_v(vr), ensure_vgpr(src));
        break;
    }
    case BIR_FPEXT: {
        /* bf16->f32, f16->f32, or f32->f64 */
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        uint32_t opref = I->operands[0];
        uint8_t skind = 0;
        if (!BIR_VAL_IS_CONST(opref)) {
            uint32_t oidx = BIR_VAL_INDEX(opref);
            if (oidx < S.bir->num_insts) {
                uint32_t styp = S.bir->insts[oidx].type;
                if (styp < S.bir->num_types)
                    skind = S.bir->types[styp].kind;
            }
        }
        if (skind == BIR_TYPE_BFLOAT) {
            /* per RDNA4 t.89: VOP1 72 is V_MOVRELSD_2_B32, not a bf16 convert */
            emit2(AMD_V_LSHLREV_B32, mop_vreg_v(vr),
                  mop_imm(16), ensure_vgpr(src));
        } else if (bir_type_width(I->type) >= 64)
            emit1(AMD_V_CVT_F64_F32, mop_vreg_v(vr), ensure_vgpr(src));
        else
            emit1(AMD_V_CVT_F32_F16, mop_vreg_v(vr), ensure_vgpr(src));
        break;
    }
    case BIR_PTRTOINT: case BIR_INTTOPTR: case BIR_BITCAST: {
        /* Bitcast is a reinterpretation — the bits don't change,
         * so neither should the SGPR base pointer that tells the
         * hardware where this address actually lives.  Without
         * this, (struct Quad *)out loses its sbase and subsequent
         * global_load uses vaddr-only mode, which interprets a
         * 32-bit offset as a 64-bit address and lands you in
         * whatever unmapped region the GPU feels like faulting on.
         * The kind of bug that makes you question pointer semantics,
         * your career choices, and the heat death of the universe,
         * in that order. */
        uint32_t opref = I->operands[0];
        uint16_t sbase = 0xFFFF;
        if (!BIR_VAL_IS_CONST(opref) && opref != BIR_VAL_NONE) {
            uint32_t si = BIR_VAL_INDEX(opref);
            if (si < BIR_MAX_INSTS) {
                sbase = S.amd->val_sbase[si];
                S.amd->val_sbase[idx] = sbase;
            }
        }
        /* When sbase is set, the "value" is a VGPR offset paired
         * with an SGPR base — must stay in VGPR land regardless
         * of divergence.  SOP1 can't source VGPRs anyway; v0 in
         * an 8-bit SSRC field silently encodes as s0, which gives
         * you the kernarg pointer instead of zero and a memory
         * fault that looks like the GPU has opinions about your
         * type-punning. */
        if (sbase != 0xFFFF || div ||
            src.kind == MOP_VGPR || src.kind == MOP_VREG_V) {
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            emit1(AMD_V_MOV_B32, mop_vreg_v(vr),
                  ensure_vgpr(src));
        } else {
            emit1(AMD_S_MOV_B32, mop_vreg_s(vr), src);
        }
        break;
    }
    case BIR_SQRT: case BIR_RSQ: case BIR_RCP:
    case BIR_EXP2: case BIR_LOG2:
    case BIR_SIN: case BIR_COS:
    case BIR_FLOOR: case BIR_CEIL: case BIR_FTRUNC: case BIR_RNDNE: {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        static const struct { bir_op_t bo; amd_op_t ao; } m1[] = {
            {BIR_SQRT,AMD_V_SQRT_F32},{BIR_RSQ,AMD_V_RSQ_F32},
            {BIR_RCP,AMD_V_RCP_F32},{BIR_EXP2,AMD_V_EXP_F32},
            {BIR_LOG2,AMD_V_LOG_F32},{BIR_SIN,AMD_V_SIN_F32},
            {BIR_COS,AMD_V_COS_F32},{BIR_FLOOR,AMD_V_FLOOR_F32},
            {BIR_CEIL,AMD_V_CEIL_F32},{BIR_FTRUNC,AMD_V_TRUNC_F32},
            {BIR_RNDNE,AMD_V_RNDNE_F32},
        };
        moperand_t in = ensure_vgpr(src);
        int dn = I->op == BIR_SQRT || I->op == BIR_RSQ || I->op == BIR_LOG2 || I->op == BIR_EXP2;
        if (I->op == BIR_EXP2) {
            /* expf arrives as exp2(x / ln 2), and the product has lost bits before v_exp sees it */
            const bir_inst_t *m = finst(I->operands[0], BIR_FMUL);
            if (m != NULL && fcis(m->operands[1], 1.4426950408889634)) {
                fun1(mop_vreg_v(vr), resolve_val(m->operands[0], 1), MC_EXP32);
                break;
            }
            /* powf arrives as exp2(y * log2 x), which has no answer for a negative x */
            const bir_inst_t *lg = m != NULL ? finst(m->operands[1], BIR_LOG2) : NULL;
            if (lg != NULL) {
                fun2(mop_vreg_v(vr), resolve_val(lg->operands[0], 1),
                     resolve_val(m->operands[0], 1), MC_POW32);
                break;
            }
        }
        if (I->op == BIR_SIN || I->op == BIR_COS) {
            /* sinf and cosf arrive as the hardware op on x / 2pi; v_sin_f32 is too coarse for that */
            const bir_inst_t *m = finst(I->operands[0], BIR_FMUL);
            if (m != NULL && fcis(m->operands[1], 0.15915494309189535)) {
                fun1(mop_vreg_v(vr), resolve_val(m->operands[0], 1),
                     I->op == BIR_SIN ? MC_SIN32 : MC_COS32);
                break;
            }
        }
        for (int mi = 0; mi < (int)(sizeof m1 / sizeof m1[0]); mi++) {
            if (m1[mi].bo != I->op) continue;
            if (!dn) {
                emit1((uint16_t)m1[mi].ao, mop_vreg_v(vr), in);
                break;
            }
            /* v_sqrt, v_rsq and v_log read a denormal as zero, so one below 2^-96 goes in scaled by 2^32.
             * v_exp gives zero for a denormal answer, so below -126 it works 32 higher and comes back down. */
            moperand_t lim = mop_vreg_v(new_vreg(1));
            moperand_t sc  = mop_vreg_v(new_vreg(1));
            moperand_t pk  = mop_vreg_v(new_vreg(1));
            moperand_t raw = mop_vreg_v(new_vreg(1));
            moperand_t fix = mop_vreg_v(new_vreg(1));
            if (I->op == BIR_EXP2) {
                emit1(AMD_V_MOV_B32, lim, mop_imm((int32_t)0xC2FC0000u));
                emit2(AMD_V_ADD_F32, sc, mop_imm(0x42000000), in);
            } else {
                emit1(AMD_V_MOV_B32, lim, mop_imm(0x1F800000));
                emit2(AMD_V_MUL_F32, sc, mop_imm(0x4F800000), in);
            }
            emit0_2(AMD_V_CMP_LT_F32, in, lim);
            emit3(AMD_V_CNDMASK_B32, pk, in, sc, mop_special(AMD_SPEC_VCC));
            emit1((uint16_t)m1[mi].ao, raw, pk);
            if (I->op == BIR_SQRT)     emit2(AMD_V_MUL_F32, fix, mop_imm(0x37800000), raw);
            else if (I->op == BIR_RSQ) emit2(AMD_V_MUL_F32, fix, mop_imm(0x47800000), raw);
            else if (I->op == BIR_EXP2) emit2(AMD_V_MUL_F32, fix, mop_imm(0x2F800000), raw);
            else                       emit2(AMD_V_ADD_F32, fix, mop_imm((int32_t)0xC2000000u), raw);
            emit0_2(AMD_V_CMP_LT_F32, in, lim);
            emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr), raw, fix, mop_special(AMD_SPEC_VCC));
            break;
        }
        break;
    }
    case BIR_FABS: {
        /* VOP2 VSRC1 is VGPR-only — literal in VSRC1 silently becomes v0.
           AND is commutative, so put the bitmask in SRC0. */
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit2(AMD_V_AND_B32, mop_vreg_v(vr),
              mop_imm(0x7FFFFFFF), ensure_vgpr(src));
        break;
    }
    default:
        break;
    }
}

enum { MW_B8, MW_B16, MW_B32 };

static int memw(int w)
{
    return w > 0 && w <= 8 ? MW_B8 : w > 8 && w <= 16 ? MW_B16 : MW_B32;
}

static int valmw(uint32_t v)
{
    if (v == BIR_VAL_NONE) return MW_B32;
    uint32_t i = BIR_VAL_INDEX(v);
    if (BIR_VAL_IS_CONST(v))
        return i < S.bir->num_consts ? memw(bir_type_width(S.bir->consts[i].type)) : MW_B32;
    return i < S.bir->num_insts ? memw(bir_type_width(S.bir->insts[i].type)) : MW_B32;
}

static const uint16_t mw_gld[3] = { AMD_GLOBAL_LOAD_UBYTE, AMD_GLOBAL_LOAD_USHORT, AMD_GLOBAL_LOAD_DWORD };
static const uint16_t mw_gst[3] = { AMD_GLOBAL_STORE_BYTE, AMD_GLOBAL_STORE_SHORT, AMD_GLOBAL_STORE_DWORD };
static const uint16_t mw_sld[3] = { AMD_SCRATCH_LOAD_UBYTE, AMD_SCRATCH_LOAD_USHORT, AMD_SCRATCH_LOAD_DWORD };
static const uint16_t mw_sst[3] = { AMD_SCRATCH_STORE_BYTE, AMD_SCRATCH_STORE_SHORT, AMD_SCRATCH_STORE_DWORD };
static const uint16_t mw_dld[3] = { AMD_DS_READ_U8, AMD_DS_READ_U16, AMD_DS_READ_B32 };
static const uint16_t mw_dst[3] = { AMD_DS_WRITE_B8, AMD_DS_WRITE_B16, AMD_DS_WRITE_B32 };

/* ---- Aggregates ---- */

/* A struct, array or vector is ceil(size / 4) consecutive VGPRs from
 * val_vreg, the way a 64-bit integer is two. Memory narrower than its
 * alignment allows is read and written in smaller pieces. */
#define AGG_MAX 4096u

typedef struct {
    moperand_t adr, bas;
    uint32_t   al;
    int32_t    off;
    int        as;
} agadr_t;

static uint32_t valty(uint32_t v)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE) return S.bir->num_types;
    if (BIR_VAL_IS_CONST(v)) return i < S.bir->num_consts ? S.bir->consts[i].type : S.bir->num_types;
    return i < S.bir->num_insts ? S.bir->insts[i].type : S.bir->num_types;
}

/* A global pointer made from one kernel parameter or global is that SGPR
 * pair and a 32-bit offset. One that was loaded, or that two bases meet in,
 * is wide: its 64-bit address in two VGPRs, held as an aggregate is. */
#define WP_NONE 0xFFFFFFFFu
#define WP_WIDE 0xFFFFFFFEu

static uint32_t wppr(void);
static moperand_t wpadr(uint32_t v);

static int gptr(uint32_t ty)
{
    int as = get_addrspace(ty);

    return bir_type_kind(ty) == BIR_TYPE_PTR && as != BIR_AS_SHARED && as != BIR_AS_PRIVATE;
}

static int wide(uint32_t v)
{
    return v < S.bir->num_insts && gptr(S.bir->insts[v].type) && S.amd->val_wrt[v] == WP_WIDE;
}

static uint16_t wpsb(uint32_t v)
{
    uint32_t r = v < S.bir->num_insts && gptr(S.bir->insts[v].type) ? S.amd->val_wrt[v] : WP_WIDE;

    return r < S.bir->num_insts ? S.amd->val_sbase[r] : 0xFFFF;
}

static uint32_t wpmeet(uint32_t r, uint32_t v)
{
    uint32_t c = BIR_VAL_INDEX(v), s;

    if (v == BIR_VAL_NONE) return r;
    if (BIR_VAL_IS_CONST(v))
        return c < S.bir->num_consts && S.bir->consts[c].kind == BIR_CONST_UNDEF ? r : WP_WIDE;
    s = v < S.bir->num_insts && gptr(S.bir->insts[v].type) ? S.amd->val_wrt[v] : WP_WIDE;
    if (s == WP_NONE || s == r) return r;
    return r == WP_NONE ? s : WP_WIDE;
}

static uint32_t wproot(uint32_t i, const bir_inst_t *I)
{
    uint32_t r = WP_NONE, n = get_num_ops(I);

    switch (I->op) {
    case BIR_PARAM: case BIR_GLOBAL_REF: return i;
    case BIR_GEP: case BIR_BITCAST:      return wpmeet(r, get_op(I, 0));
    case BIR_SELECT:                     return wpmeet(wpmeet(r, I->operands[1]), I->operands[2]);
    case BIR_PHI:
        for (uint32_t k = 1; k < n; k += 2) r = wpmeet(r, get_op(I, k));
        return r;
    default:                             return WP_WIDE;
    }
}

static void wpscan(const bir_func_t *F)
{
    const bir_module_t *M = S.bir;
    uint32_t pass = 0;
    int chg = 1;

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        memset(&S.amd->val_wrt[B->first_inst], 0xFF, B->num_insts * sizeof S.amd->val_wrt[0]);
        memset(&S.amd->val_wpv[B->first_inst], 0xFF, B->num_insts * sizeof S.amd->val_wpv[0]);
        memset(&S.amd->val_wnd[B->first_inst], 0, B->num_insts);
    }
    for (; chg && pass < F->total_insts + 2u; pass++) {
        chg = 0;
        for (uint32_t b = 0; b < F->num_blocks; b++) {
            const bir_block_t *B = &M->blocks[F->first_block + b];
            for (uint32_t k = 0; k < B->num_insts; k++) {
                uint32_t i = B->first_inst + k, r;
                if (!gptr(M->insts[i].type) || S.amd->val_wrt[i] == WP_WIDE) continue;
                r = wproot(i, &M->insts[i]);
                if (r != S.amd->val_wrt[i]) { S.amd->val_wrt[i] = r; chg = 1; }
            }
        }
    }
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            uint32_t i = B->first_inst + k;
            if (gptr(M->insts[i].type) && (chg || S.amd->val_wrt[i] == WP_NONE)) S.amd->val_wrt[i] = WP_WIDE;
        }
    }
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            const bir_inst_t *I = &M->insts[B->first_inst + k];
            if (I->op != BIR_PHI || !wide(B->first_inst + k)) continue;
            for (uint32_t j = 1, n = get_num_ops(I); j < n; j += 2) {
                uint32_t v = get_op(I, j);
                if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || v >= M->num_insts) continue;
                if (!gptr(M->insts[v].type)) isel_refuse("a shared or private pointer made generic");
                else if (!wide(v)) S.amd->val_wnd[v] = 1;
            }
        }
    }
}

static uint32_t agsz(uint32_t ty)
{
    int g10 = S.amd->target == AMD_TARGET_GFX1010 || S.amd->target == AMD_TARGET_GFX1030;
    uint32_t sz = bir_bsz(S.bir, ty, 8), lim = g10 ? AGG_MAX / 2 : AGG_MAX;

    if (sz == 0) amd_unsz("an aggregate value", ty);
    else if (sz > lim) amd_cap("bytes in one aggregate value", (unsigned)lim);
    return sz <= lim ? sz : 0;
}

static uint32_t agmap(uint32_t idx, uint32_t n)
{
    uint32_t v = S.amd->val_vreg[idx];

    if (v != 0xFFFFFFFF) return v;
    v = map_bir_val(idx, 1);
    vr_sdiv(S.amd, v);
    for (uint32_t k = 1; k < n; k++)
        if (new_vreg(1) != v + k) { isel_refuse("an aggregate value"); break; }
    return v;
}

static moperand_t agdw(uint32_t v, uint32_t k)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE) return mop_imm(0);
    if (BIR_VAL_IS_CONST(v)) {
        int kd = i < S.bir->num_consts ? S.bir->consts[i].kind : BIR_CONST_KIND_COUNT;
        if (kd == BIR_CONST_INT && !agty(S.bir->consts[i].type) && k < 2)
            return mop_imm((int32_t)(uint32_t)((uint64_t)S.bir->consts[i].d.ival >> (32 * k)));
        if (kd != BIR_CONST_ZERO && kd != BIR_CONST_UNDEF && kd != BIR_CONST_NULL)
            isel_refuse("this aggregate constant");
        return mop_imm(0);
    }
    if (i < S.bir->num_insts) {
        uint32_t r = gptr(S.bir->insts[i].type) && !wide(i) ? S.amd->val_wpv[i] : S.amd->val_vreg[i];
        if (r != 0xFFFFFFFF) return mop_vreg_v(r + k);
    }
    isel_refuse("an aggregate value");
    return mop_imm(0);
}

/* ---- Wide Pointers ---- */

/* c = a + b, 64 bits. */
static void wpadd(moperand_t c[2], const moperand_t a[2], const moperand_t b[2])
{
    moperand_t l = ensure_vgpr(a[0]), one = ensure_vgpr(mop_imm(1));
    moperand_t cy = mop_vreg_v(new_vreg(1)), h = mop_vreg_v(new_vreg(1));

    c[0] = mop_vreg_v(new_vreg(1));
    c[1] = mop_vreg_v(new_vreg(1));
    emit2(AMD_V_ADD_U32, c[0], b[0], l);
    emit2(AMD_V_ADD_U32, h, b[1], ensure_vgpr(a[1]));
    emit0_2(AMD_V_CMP_LT_U32, c[0], l);
    emit3(AMD_V_CNDMASK_B32, cy, mop_imm(0), one, mop_special(AMD_SPEC_VCC));
    emit2(AMD_V_ADD_U32, c[1], h, cy);
}

static void wpset(uint32_t v, const moperand_t p[2])
{
    emit1(AMD_V_MOV_B32, mop_vreg_v(v), p[0]);
    emit1(AMD_V_MOV_B32, mop_vreg_v(v + 1), p[1]);
}

/* The 64-bit address of a pointer, whichever way it is held. */
static void wpget(uint32_t v, moperand_t p[2])
{
    uint32_t i = BIR_VAL_INDEX(v);
    moperand_t b[2], o[2];
    uint16_t sb;

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || i >= S.bir->num_insts || !gptr(S.bir->insts[i].type)
        || wide(i) || S.amd->val_wpv[i] != 0xFFFFFFFF) {
        p[0] = agdw(v, 0);
        p[1] = agdw(v, 1);
        return;
    }
    sb = S.amd->val_sbase[i];
    if (sb == 0xFFFF) { isel_refuse("a pointer with no base"); p[0] = p[1] = mop_imm(0); return; }
    b[0] = mop_sgpr(sb);
    b[1] = mop_sgpr((uint16_t)(sb + 1));
    if (S.bir->insts[i].op == BIR_PARAM || S.bir->insts[i].op == BIR_GLOBAL_REF) {
        p[0] = b[0];
        p[1] = b[1];
        return;
    }
    o[0] = ensure_vgpr(resolve_val(v, 1));
    o[1] = mop_vreg_v(new_vreg(1));
    emit2(AMD_V_ASHRREV_I32, o[1], mop_imm(31), o[0]);
    wpadd(p, b, o);
}

static void wpneed(uint32_t i)
{
    moperand_t p[2];
    uint32_t v = S.amd->val_wpv[i];

    if (!S.amd->val_wnd[i]) return;
    S.amd->val_wpv[i] = 0xFFFFFFFF;
    wpget(i, p);
    S.amd->val_wpv[i] = v == 0xFFFFFFFF ? wppr() : v;
    wpset(S.amd->val_wpv[i], p);
}

static uint32_t wppr(void)
{
    uint32_t v = new_vreg(1);

    if (new_vreg(1) != v + 1) isel_refuse("a 64-bit pointer");
    return v;
}

/* A VGPR address is an even pair, so it goes by way of v0 and v1, which a
 * kernel with one keeps out of the allocator's hands. */
static moperand_t wpadr(uint32_t v)
{
    moperand_t p[2], a = mop_vgpr(0);

    wpget(v, p);
    emit1(AMD_V_MOV_B32, mop_vgpr(0), p[0]);
    emit1(AMD_V_MOV_B32, mop_vgpr(1), p[1]);
    if (S.mf->vlow < 2) S.mf->vlow = 2;
    a.nreg = 2;
    return a;
}

static void wpgep(uint32_t idx, const bir_inst_t *I)
{
    uint32_t n = get_num_ops(I), sz = bir_gstr(S.bir, I->type, 8), foff = 0, lg = 0;
    int fld = bir_fgep(S.bir, I, 8, &foff);
    moperand_t acc[2], o[2], t[2];

    if (!fld && !sz) { amd_unsz("gep", I->type); return; }
    wpget(get_op(I, 0), acc);
    while (lg < 31 && (1u << lg) < sz) lg++;
    for (uint32_t k = 1; k < n; k++) {
        uint32_t x = get_op(I, k), c = BIR_VAL_INDEX(x);
        if (fld || (BIR_VAL_IS_CONST(x) && c < S.bir->num_consts)) {
            int64_t m = fld ? (int64_t)foff : S.bir->consts[c].kind == BIR_CONST_INT
                      ? S.bir->consts[c].d.ival * (int64_t)sz : 0;
            if (m == 0) continue;
            o[0] = mop_imm((int32_t)(uint32_t)(uint64_t)m);
            o[1] = mop_imm((int32_t)(uint32_t)((uint64_t)m >> 32));
        } else {
            moperand_t i = ensure_vgpr(resolve_val(x, 1));
            o[0] = mop_vreg_v(new_vreg(1));
            o[1] = mop_vreg_v(new_vreg(1));
            if (sz == 1u << lg) {
                emit2(AMD_V_LSHLREV_B32, o[0], mop_imm((int32_t)lg), i);
                emit2(AMD_V_ASHRREV_I32, o[1], mop_imm((int32_t)(lg ? 32 - lg : 31)), i);
            } else {
                moperand_t m = ensure_vgpr(mop_imm((int32_t)sz)), h = mop_vreg_v(new_vreg(1));
                moperand_t s = mop_vreg_v(new_vreg(1)), g = mop_vreg_v(new_vreg(1));
                emit2(AMD_V_MUL_LO_U32, o[0], i, m);
                emit2(AMD_V_MUL_HI_U32, h, i, m);
                emit2(AMD_V_ASHRREV_I32, s, mop_imm(31), i);
                emit2(AMD_V_AND_B32, g, s, m);
                emit2(AMD_V_SUB_U32, o[1], h, g);
            }
        }
        wpadd(t, acc, o);
        acc[0] = t[0];
        acc[1] = t[1];
    }
    wpset(agmap(idx, 2), acc);
}

static void wpcst(uint32_t idx, const bir_inst_t *I)
{
    uint32_t s = I->operands[0], ty = valty(s);
    moperand_t p[2];

    if (bir_type_kind(ty) == BIR_TYPE_PTR && !gptr(ty) && !BIR_VAL_IS_CONST(s)) {
        isel_refuse("a shared or private pointer made generic");
        return;
    }
    if (I->op == BIR_INTTOPTR && !BIR_VAL_IS_CONST(s)) {
        p[0] = resolve_val(s, 1);
        p[1] = mop_imm(0);
    } else {
        wpget(s, p);
    }
    wpset(agmap(idx, 2), p);
}

/* A condition in a VGPR. A pointer is true when any of its 64 bits is. */
static moperand_t cndv(uint32_t v)
{
    moperand_t p[2], c;

    if (!gptr(valty(v))) return ensure_vgpr(resolve_val(v, 1));
    wpget(v, p);
    c = mop_vreg_v(new_vreg(1));
    emit2(AMD_V_OR_B32, c, p[0], ensure_vgpr(p[1]));
    return c;
}

/* Two pointers off one base compare by offset. Any others compare by
 * address, which comes down to one 32-bit compare for the caller. */
static int icptr(const bir_inst_t *I, moperand_t *a, moperand_t *b, uint8_t *pd)
{
    static const uint8_t lop[10] = { 0, 0,
        BIR_ICMP_ULT, BIR_ICMP_ULE, BIR_ICMP_UGT, BIR_ICMP_UGE,
        BIR_ICMP_ULT, BIR_ICMP_ULE, BIR_ICMP_UGT, BIR_ICMP_UGE };
    uint32_t u = I->operands[0], v = I->operands[1];
    moperand_t p[2], q[2], x[4], one;

    if (!gptr(valty(u)) && !gptr(valty(v))) return 0;
    if (!BIR_VAL_IS_CONST(u) && !BIR_VAL_IS_CONST(v) && u < S.bir->num_insts && v < S.bir->num_insts
        && !wide(u) && !wide(v) && S.amd->val_wrt[u] == S.amd->val_wrt[v]) return 0;
    if (*pd >= 10) { isel_refuse("this pointer compare"); return 1; }
    wpget(u, p);
    wpget(v, q);
    for (int k = 0; k < 4; k++) x[k] = mop_vreg_v(new_vreg(1));
    if (*pd == BIR_ICMP_EQ || *pd == BIR_ICMP_NE) {
        emit2(AMD_V_XOR_B32, x[0], p[0], ensure_vgpr(q[0]));
        emit2(AMD_V_XOR_B32, x[1], p[1], ensure_vgpr(q[1]));
        emit2(AMD_V_OR_B32, x[2], x[0], x[1]);
        *a = x[2];
        *b = mop_imm(0);
        return 1;
    }
    one = ensure_vgpr(mop_imm(1));
    for (int k = 0; k < 2; k++) {
        emit0_2(icmp_to_vcmp(lop[*pd]), ensure_vgpr(p[k]), ensure_vgpr(q[k]));
        emit3(AMD_V_CNDMASK_B32, x[k], mop_imm(0), one, mop_special(AMD_SPEC_VCC));
    }
    emit0_2(AMD_V_CMP_EQ_U32, ensure_vgpr(p[1]), ensure_vgpr(q[1]));
    emit3(AMD_V_CNDMASK_B32, x[2], x[1], x[0], mop_special(AMD_SPEC_VCC));
    *a = x[2];
    *b = mop_imm(0);
    *pd = BIR_ICMP_NE;
    return 1;
}

static uint32_t agcut(const agadr_t *a, uint32_t o, uint32_t sz)
{
    uint32_t w = 4;

    while (w > 1 && (w > a->al || w > sz - o || (o & (w - 1)) != 0)) w >>= 1;
    return w;
}

static void agadr(uint32_t p, uint32_t ty, uint32_t sz, agadr_t *a)
{
    uint32_t pi = BIR_VAL_INDEX(p);
    int in = p != BIR_VAL_NONE && !BIR_VAL_IS_CONST(p) && pi < S.bir->num_insts;
    int32_t so;

    memset(a, 0, sizeof *a);
    a->as = get_addrspace(valty(p));
    a->al = bir_balg(S.bir, ty, 8);
    /* HSA runs global memory in unaligned mode from GFX9 up. */
    if (a->as != BIR_AS_SHARED && a->as != BIR_AS_PRIVATE) {
        a->al = 4;
        if (in && S.amd->val_sbase[pi] != 0xFFFF) a->bas = mop_sgpr(S.amd->val_sbase[pi]);
    }
    if (a->as == BIR_AS_PRIVATE && in) {
        so = S.amd->val_scroff[pi];
        if (so >= 0 && (uint32_t)so + sz <= 4096u) {
            uint32_t low = (uint32_t)so & (~(uint32_t)so + 1u);
            if (low == 0 || low > a->al) a->al = 4;
            a->bas = mop_sgpr(S.sgpr_scrfp);
            a->off = so;
            return;
        }
    }
    a->adr = a->as == BIR_AS_SHARED || a->as == BIR_AS_PRIVATE || a->bas.kind != MOP_NONE
           ? ensure_vgpr(resolve_val(p, 1)) : wpadr(p);
}

static void agmem(const agadr_t *a, int st, uint32_t w, moperand_t v, uint32_t o)
{
    static const uint16_t *const tab[3][2] = {
        { mw_gld, mw_gst }, { mw_dld, mw_dst }, { mw_sld, mw_sst } };
    int t = a->as == BIR_AS_SHARED ? 1 : a->as == BIR_AS_PRIVATE ? 2 : 0;
    moperand_t m[MINST_MAX_OPS];
    uint8_t n = 0;

    if (!st) m[n++] = v;
    if (a->adr.kind != MOP_NONE) m[n++] = a->adr;
    if (st) m[n++] = v;
    if (a->bas.kind != MOP_NONE) m[n++] = a->bas;
    m[n++] = mop_imm(a->off + (int32_t)o);
    emit_minst(tab[t][st][w == 1 ? MW_B8 : w == 2 ? MW_B16 : MW_B32],
               (uint8_t)!st, (uint8_t)(n - !st), m, 0);
}

static void agld(uint32_t idx, const bir_inst_t *I)
{
    uint32_t sz = agsz(I->type), v;
    agadr_t a;

    if (!sz) return;
    agadr(I->operands[0], I->type, sz, &a);
    v = agmap(idx, (sz + 3) / 4);
    for (uint32_t k = 0; k * 4 < sz; k++) {
        uint32_t end = k * 4 + 4 < sz ? k * 4 + 4 : sz, n = 0, sh[4];
        moperand_t p[4], acc;
        for (uint32_t o = k * 4, w; o < end && n < 4; o += w, n++) {
            w = agcut(&a, o, sz);
            sh[n] = (o & 3) * 8;
            p[n] = mop_vreg_v(o + w == end && n == 0 ? v + k : new_vreg(1));
            agmem(&a, 0, w, p[n], o);
        }
        if (a.as == BIR_AS_SHARED) emit_wait_ds();
        else emit_wait_vm();
        acc = p[0];
        for (uint32_t j = 1; j < n; j++) {
            moperand_t t = mop_vreg_v(new_vreg(1));
            moperand_t d = mop_vreg_v(j + 1 == n ? v + k : new_vreg(1));
            emit2(AMD_V_LSHLREV_B32, t, mop_imm((int32_t)sh[j]), p[j]);
            emit2(AMD_V_OR_B32, d, acc, t);
            acc = d;
        }
    }
}

static void agst(const bir_inst_t *I)
{
    uint32_t ty = valty(I->operands[0]), sz = agsz(ty);
    moperand_t p[2];
    agadr_t a;

    if (!sz) return;
    if (gptr(ty)) wpget(I->operands[0], p);
    agadr(I->operands[1], ty, sz, &a);
    if (a.as == BIR_AS_CONSTANT) { isel_refuse("a store to constant memory"); return; }
    for (uint32_t k = 0; k * 4 < sz; k++) {
        uint32_t end = k * 4 + 4 < sz ? k * 4 + 4 : sz;
        moperand_t s = ensure_vgpr(gptr(ty) ? p[k] : agdw(I->operands[0], k));
        for (uint32_t o = k * 4, w; o < end; o += w) {
            moperand_t t = s;
            w = agcut(&a, o, sz);
            if (o & 3) {
                t = mop_vreg_v(new_vreg(1));
                emit2(AMD_V_LSHRREV_B32, t, mop_imm((int32_t)(o & 3) * 8), s);
            }
            agmem(&a, 1, w, t, o);
        }
    }
}

static void agpar(uint32_t idx, const bir_inst_t *I)
{
    uint32_t sz = agsz(I->type), n = (sz + 3) / 4, v, off;
    uint16_t sb = S.agsgp;

    if (!sz) return;
    if (sb == 0xFFFF || S.amd->snap_mode) {
        sb = sg_hop(S.next_param_sgpr);
        if (sb + 1 >= AMD_MAX_SGPRS) {
            amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
            return;
        }
        S.next_param_sgpr = sb + 2;
        S.agsgp = sb;
    }
    if (S.amd->snap_mode && S.snap_nparam < 64) S.snap_sgprs[S.snap_nparam++] = sb;
    off = amd_koff(S.bir, &S.bir->funcs[S.func_idx], I->subop);
    v = agmap(idx, n);
    for (uint32_t k = (n + 1) / 2; k-- > 0; ) {
        emit2(AMD_S_LOAD_DWORDX2, mop_sgpr(sb), mop_sgpr(S.sgpr_kernarg),
              mop_imm((int32_t)(off + k * 8)));
        emit_wait_smem();
        for (uint32_t h = 0; h < 2 && k * 2 + h < n; h++)
            emit1(AMD_V_MOV_B32, mop_vreg_v(v + k * 2 + h), mop_sgpr((uint16_t)(sb + h)));
    }
}

static void agsel(uint32_t idx, const bir_inst_t *I)
{
    uint32_t n = (agsz(I->type) + 3) / 4, v;
    moperand_t c = cndv(I->operands[0]), p[2], q[2];
    int gp = gptr(I->type);

    if (!n) return;
    if (gp) {
        wpget(I->operands[1], p);
        wpget(I->operands[2], q);
    }
    v = agmap(idx, n);
    emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), c);
    for (uint32_t k = 0; k < n; k++) {
        moperand_t t = ensure_vgpr(gp ? p[k] : agdw(I->operands[1], k));
        moperand_t f = ensure_vgpr(gp ? q[k] : agdw(I->operands[2], k));
        emit3(AMD_V_CNDMASK_B32, mop_vreg_v(v + k), f, t, mop_special(AMD_SPEC_VCC));
    }
}

static void agcst(uint32_t idx, const bir_inst_t *I)
{
    uint32_t s = I->operands[0], ty = valty(s), sz = bir_bsz(S.bir, I->type, 8), v;
    int sa = agty(ty), da = agty(I->type);

    if (sz == 0 || sz != bir_bsz(S.bir, ty, 8) || (sz > 4 && !(sa && da)) || agsz(da ? I->type : ty) == 0) {
        isel_refuse("this bitcast of an aggregate");
        return;
    }
    v = agmap(idx, (sz + 3) / 4);
    for (uint32_t k = 0; k * 4 < sz; k++)
        emit1(AMD_V_MOV_B32, mop_vreg_v(v + k), sa ? agdw(s, k) : resolve_val(s, 1));
}

static int ptesc(const bir_inst_t *I)
{
    uint32_t t = valty(I->operands[1]);

    return bir_type_kind(valty(I->operands[0])) == BIR_TYPE_PTR && bir_type_kind(t) == BIR_TYPE_PTR
        && gptr(S.bir->types[t].inner);
}

static int isel_agg(uint32_t idx, const bir_inst_t *I)
{
    int op = I->op, res = agty(I->type), src = agty(valty(I->operands[0]));
    char what[64];
    int any = res;

    if (op == BIR_LOAD) res |= gptr(I->type);
    else if (op == BIR_STORE) src |= gptr(valty(I->operands[0]));
    else res |= wide(idx);
    switch (op) {
    case BIR_LOAD:    if (res) agld(idx, I); return res;
    case BIR_STORE:
        if (!src && ptesc(I)) { isel_refuse("a shared or private pointer made generic"); return 1; }
        if (src) agst(I);
        return src;
    case BIR_GEP:     if (res) wpgep(idx, I); return res;
    case BIR_INTTOPTR:
        if (res) wpcst(idx, I);
        return res;
    case BIR_SELECT:  if (res) agsel(idx, I); return res;
    case BIR_BITCAST:
        if (wide(idx) && !src) wpcst(idx, I);
        else if (res || src) agcst(idx, I);
        return res || src;
    case BIR_PARAM:
    case BIR_PHI:     return 0;
    default:          break;
    }
    if (op <= BIR_FMIN || op == BIR_RET || (op >= BIR_ATOMIC_ADD && op <= BIR_VOTE_ALL)
        || (op >= BIR_UMULHI && op <= BIR_BREV))
        for (uint32_t k = 0, n = get_num_ops(I); k < n; k++) any |= agty(valty(get_op(I, k)));
    if (!any || op == BIR_CALL) return 0;
    if (snprintf(what, sizeof what, "%s on an aggregate", bir_op_name(op)) < 0) what[0] = 0;
    isel_refuse(what);
    return 1;
}

static void isel_load(uint32_t idx, const bir_inst_t *I, int div)
{
    int mw = memw(bir_type_width(I->type));
    /* ops[0] = address */
    uint32_t ptr_type = 0;
    uint16_t sbase = 0xFFFF;
    if (I->operands[0] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[0])) {
        uint32_t si = BIR_VAL_INDEX(I->operands[0]);
        if (si < S.bir->num_insts) ptr_type = S.bir->insts[si].type;
        if (si < BIR_MAX_INSTS) sbase = S.amd->val_sbase[si];
    }
    int as = get_addrspace(ptr_type);

    uint32_t vr = map_bir_val(idx, 1);

    switch (as) {
    /* per RDNA3 t.34 SMEM: SBASE is an SGPR-pair, SOFFSET only an SGPR, M0 or NULL */
    case BIR_AS_CONSTANT:
    case BIR_AS_GLOBAL: case BIR_AS_GENERIC: {
        if (sbase != 0xFFFF) {
            /* saddr form: global_load_dword vDst, vOffset, s[base:base+1] */
            moperand_t voff = ensure_vgpr(resolve_val(I->operands[0], 1));
            moperand_t ops[MINST_MAX_OPS];
            ops[0] = mop_vreg_v(vr);
            ops[1] = voff;
            ops[2] = mop_sgpr(sbase);
            emit_minst(mw_gld[mw], 1, 2, ops, 0);
        } else {
            moperand_t vaddr = wpadr(I->operands[0]);
            emit2(mw_gld[mw], mop_vreg_v(vr), vaddr, mop_imm(0));
        }
        emit_wait_vm();
        break;
    }
    case BIR_AS_SHARED: {
        moperand_t vaddr = ensure_vgpr(resolve_val(I->operands[0], div));
        emit2(mw_dld[mw], mop_vreg_v(vr), vaddr, mop_imm(0));
        emit_wait_ds();
        break;
    }
    case BIR_AS_PRIVATE: {
        /* Check for constant scratch offset (alloca + constant GEP) */
        int32_t scr_off = -1;
        if (I->operands[0] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[0])) {
            uint32_t si = BIR_VAL_INDEX(I->operands[0]);
            if (si < BIR_MAX_INSTS) scr_off = S.amd->val_scroff[si];
        }
        moperand_t ops[MINST_MAX_OPS];
        ops[0] = mop_vreg_v(vr);
        if (scr_off >= 0 && scr_off < 4096) {
            /* SADDR-only: scratch_load_dword vdst, off, sN offset:K */
            ops[1] = mop_sgpr(S.sgpr_scrfp);
            ops[2] = mop_imm(scr_off);
            emit_minst(mw_sld[mw], 1, 2, ops, 0);
        } else {
            ops[1] = ensure_vgpr(resolve_val(I->operands[0], div));
            ops[2] = mop_imm(0);
            emit_minst(mw_sld[mw], 1, 2, ops, 0);
        }
        emit_wait_vm();
        break;
    }
    default:
        break;
    }
}

static void isel_store(const bir_inst_t *I, int div)
{
    /* BIR: store value, address — ops[0] = value, ops[1] = address */
    moperand_t val = resolve_val(I->operands[0], div);
    int mw = valmw(I->operands[0]);
    uint32_t ptr_type = 0;
    uint16_t sbase = 0xFFFF;
    if (I->operands[1] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[1])) {
        uint32_t si = BIR_VAL_INDEX(I->operands[1]);
        if (si < S.bir->num_insts) ptr_type = S.bir->insts[si].type;
        if (si < BIR_MAX_INSTS) sbase = S.amd->val_sbase[si];
    }
    int as = get_addrspace(ptr_type);

    switch (as) {
    case BIR_AS_GLOBAL: case BIR_AS_GENERIC: {
        moperand_t vval = ensure_vgpr(val);
        moperand_t ops[MINST_MAX_OPS];
        if (sbase != 0xFFFF) {
            /* saddr form: global_store_dword vOffset, vSrc, s[base:base+1] */
            moperand_t voff = ensure_vgpr(resolve_val(I->operands[1], 1));
            ops[0] = voff; ops[1] = vval; ops[2] = mop_sgpr(sbase);
        } else {
            moperand_t vaddr = wpadr(I->operands[1]);
            ops[0] = vaddr; ops[1] = vval; ops[2] = mop_imm(0);
        }
        emit_minst(mw_gst[mw], 0, 3, ops, 0);
        break;
    }
    case BIR_AS_SHARED: {
        moperand_t vaddr = ensure_vgpr(resolve_val(I->operands[1], div));
        emit0_2(mw_dst[mw], vaddr, ensure_vgpr(val));
        break;
    }
    case BIR_AS_PRIVATE: {
        /* Check for constant scratch offset */
        int32_t scr_off = -1;
        if (I->operands[1] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[1])) {
            uint32_t si = BIR_VAL_INDEX(I->operands[1]);
            if (si < BIR_MAX_INSTS) scr_off = S.amd->val_scroff[si];
        }
        moperand_t ops[MINST_MAX_OPS];
        if (scr_off >= 0 && scr_off < 4096) {
            /* SADDR-only: scratch_store_dword off, vdata, sN offset:K */
            ops[0] = ensure_vgpr(val);
            ops[1] = mop_sgpr(S.sgpr_scrfp);
            ops[2] = mop_imm(scr_off);
            emit_minst(mw_sst[mw], 0, 3, ops, 0);
        } else {
            ops[0] = ensure_vgpr(resolve_val(I->operands[1], div));
            ops[1] = ensure_vgpr(val);
            ops[2] = mop_imm(0);
            emit_minst(mw_sst[mw], 0, 3, ops, 0);
        }
        break;
    }
    default:
        break;
    }
}

static moperand_t gepx(const bir_inst_t *I, uint32_t k, int div,
                       int fld, uint32_t foff)
{
    if (fld) return mop_imm((int32_t)foff);
    return resolve_val(get_op(I, k), div);
}

static moperand_t gepsz(uint32_t sz)
{
    moperand_t m = mop_imm((int32_t)sz);
    return sz > 64 && S.mf->exec_w ? ensure_vgpr(m) : m;
}

static void isel_gep(uint32_t idx, const bir_inst_t *I, int div)
{
    /* GEP: base + index * element_size */
    uint32_t nops = get_num_ops(I);
    if (nops < 2) return;

    uint32_t ptr_type = I->type;
    uint32_t elem_sz = bir_gstr(S.bir, ptr_type, 8);
    uint32_t base_val = get_op(I, 0);
    uint32_t foff = 0;
    int fld = bir_fgep(S.bir, I, 8, &foff);

    if (fld) elem_sz = 1;
    if (!elem_sz) { amd_unsz("gep", ptr_type); return; }

    /* Check if base pointer carries an SGPR pair (saddr mode) */
    uint16_t sbase = 0xFFFF;
    if (!BIR_VAL_IS_CONST(base_val) && base_val != BIR_VAL_NONE) {
        uint32_t bi = BIR_VAL_INDEX(base_val);
        if (bi < BIR_MAX_INSTS)
            sbase = S.amd->val_sbase[bi];
    }

    if (sbase != 0xFFFF) {
        /* saddr path: propagate SGPR pair, compute 32-bit VGPR offset.
         *
         * Param base offsets are always 0 — re-materialise a fresh
         * zero each time instead of referencing the original VGPR.
         * The linear-scan regalloc doesn't extend live ranges across
         * loop back edges, so the param VGPR can be clobbered inside
         * a loop body and the next iteration reads garbage. Fresh
         * vreg, short live range, no surprises. */
        S.amd->val_sbase[idx] = sbase;

        moperand_t base_off;
        int is_param = 0;
        if (!BIR_VAL_IS_CONST(base_val) && base_val != BIR_VAL_NONE) {
            uint32_t bi = BIR_VAL_INDEX(base_val);
            if (bi < S.bir->num_insts && S.bir->insts[bi].op == BIR_PARAM)
                is_param = 1;
        }
        if (is_param) {
            uint32_t fresh = new_vreg(1);
            emit1(AMD_V_MOV_B32, mop_vreg_v(fresh), mop_imm(0));
            base_off = mop_vreg_v(fresh);
        } else {
            base_off = ensure_vgpr(resolve_val(base_val, 1));
        }
        moperand_t acc = base_off;

        for (uint32_t k = 1; k < nops; k++) {
            moperand_t index = ensure_vgpr(gepx(I, k, 1, fld, foff));
            if (elem_sz != 1) {
                uint32_t scaled = new_vreg(1);
                emit2(AMD_V_MUL_LO_U32, mop_vreg_v(scaled),
                      index, gepsz(elem_sz));
                index = mop_vreg_v(scaled);
            }
            uint32_t tmp = new_vreg(1);
            emit2(AMD_V_ADD_U32, mop_vreg_v(tmp), acc, index);
            acc = mop_vreg_v(tmp);
        }

        uint32_t vr = map_bir_val(idx, 1);
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), acc);
        return;
    }

    /* Non-pointer or no sbase: full address arithmetic */
    moperand_t base = resolve_val(base_val, div);
    uint32_t vr = map_bir_val(idx, div);
    moperand_t acc;

    if (div) {
        acc = ensure_vgpr(base);
        for (uint32_t k = 1; k < nops; k++) {
            moperand_t index = ensure_vgpr(gepx(I, k, div, fld, foff));
            if (elem_sz != 1) {
                uint32_t scaled = new_vreg(1);
                emit2(AMD_V_MUL_LO_U32, mop_vreg_v(scaled),
                      index, gepsz(elem_sz));
                index = mop_vreg_v(scaled);
            }
            uint32_t tmp = new_vreg(1);
            emit2(AMD_V_ADD_U32, mop_vreg_v(tmp), acc, index);
            acc = mop_vreg_v(tmp);
        }
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), acc);
    } else if (S.mf->smem_hz) {
        /* CDNA GEP: the MI300X s_add_i32 zero-result errata strikes
         * again.  Two SMEM-sourced operands → s_add returns 0, your
         * pointer goes to la-la land, and the GPU segfaults with the
         * serenity of a mainframe ABEND.  Promote to VALU. */
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        acc = ensure_vgpr(base);
        for (uint32_t k = 1; k < nops; k++) {
            moperand_t index = ensure_vgpr(gepx(I, k, 0, fld, foff));
            if (elem_sz != 1) {
                uint32_t scaled = new_vreg(1);
                emit2(AMD_V_MUL_LO_U32, mop_vreg_v(scaled),
                      index, gepsz(elem_sz));
                index = mop_vreg_v(scaled);
            }
            uint32_t tmp = new_vreg(1);
            emit2(AMD_V_ADD_U32, mop_vreg_v(tmp), acc, index);
            acc = mop_vreg_v(tmp);
        }
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), acc);
    } else {
        acc = base;
        for (uint32_t k = 1; k < nops; k++) {
            moperand_t index = gepx(I, k, 0, fld, foff);
            if (elem_sz != 1) {
                uint32_t scaled = new_vreg(0);
                emit2(AMD_S_MUL_I32, mop_vreg_s(scaled),
                      index, mop_imm((int32_t)elem_sz));
                index = mop_vreg_s(scaled);
            }
            uint32_t tmp = new_vreg(0);
            emit2(AMD_S_ADD_U32, mop_vreg_s(tmp), acc, index);
            acc = mop_vreg_s(tmp);
        }
        emit1(AMD_S_MOV_B32, mop_vreg_s(vr), acc);
    }

    /* Propagate constant scratch offset through GEP.
     * If base is an alloca (or prior GEP) with known offset and all
     * indices are constants, compute the new offset for SADDR-only mode. */
    if (idx < BIR_MAX_INSTS && !BIR_VAL_IS_CONST(base_val) && base_val != BIR_VAL_NONE) {
        uint32_t bi = BIR_VAL_INDEX(base_val);
        if (bi < BIR_MAX_INSTS && S.amd->val_scroff[bi] >= 0) {
            int32_t off = S.amd->val_scroff[bi];
            int all_const = 1;
            for (uint32_t k = 1; k < nops && all_const; k++) {
                uint32_t opval = get_op(I, k);
                if (fld) {
                    off += (int32_t)foff;
                } else if (BIR_VAL_IS_CONST(opval)) {
                    int32_t cv = (int32_t)S.bir->consts[BIR_VAL_INDEX(opval)].d.ival;
                    off += cv * (int32_t)elem_sz;
                } else {
                    all_const = 0;
                }
            }
            if (all_const)
                S.amd->val_scroff[idx] = off;
        }
    }
}

static void isel_alloca(uint32_t idx, const bir_inst_t *I)
{
    uint32_t sz = pointee_size(I->type);
    if (!sz) { amd_unsz("alloca", I->type); return; }

    /* Compute scratch frame offset */
    uint32_t align = 1u << (I->subop & 31u);
    S.scratch_offset = (S.scratch_offset + align - 1) & ~(align - 1);

    /* Record constant scratch offset for immediate folding */
    if (idx < BIR_MAX_INSTS)
        S.amd->val_scroff[idx] = (int32_t)S.scratch_offset;

    /* Allocate a vreg holding the scratch offset (for dynamic GEPs) */
    uint32_t vr = map_bir_val(idx, 1);
    /* v_mov_b32 vr, scratch_offset */
    emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_imm((int32_t)S.scratch_offset));

    S.scratch_offset += (sz + 3u) & ~3u;
}

#define LDS_DALN 16u
#define LDS_MAX  65535u

static int ldsun(uint32_t ty)
{
    const bir_module_t *M = S.bir;
    uint32_t pe = ty < M->num_types ? M->types[ty].inner : M->num_types;

    return pe < M->num_types && M->types[pe].kind == BIR_TYPE_ARRAY
        && M->types[pe].count == 0 && bir_gsz(M, M->types[pe].inner, 0) != 0;
}

static void ldspre(const bir_func_t *F)
{
    const bir_module_t *M = S.bir;
    uint32_t off = 0, top = LDS_DALN;

    S.has_dyn = 0;
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t i = 0; i < B->num_insts; i++) {
            const bir_inst_t *I = &M->insts[B->first_inst + i];
            uint32_t al = 1u << (I->subop & 31u);
            if (I->op != BIR_SHARED_ALLOC) continue;
            if (al < 4u) al = 4u;
            if (ldsun(I->type)) {
                S.has_dyn = 1;
                if (al > top) top = al;
                continue;
            }
            off = ((off + al - 1u) & ~(al - 1u)) + pointee_size(I->type);
        }
    }
    S.lds_dyn = (off + top - 1u) & ~(top - 1u);
}

static void isel_shared_alloc(uint32_t idx, const bir_inst_t *I)
{
    uint32_t sz = pointee_size(I->type);
    uint32_t algn = 1u << (I->subop & 31u);

    if (ldsun(I->type)) {
        emit1(AMD_S_MOV_B32, mop_vreg_s(map_bir_val(idx, 0)),
              mop_imm((int32_t)S.lds_dyn));
        return;
    }
    if (!sz) { amd_unsz("shared_alloc", I->type); return; }
    if (algn < 4u) algn = 4u;
    S.lds_offset = (S.lds_offset + algn - 1u) & ~(algn - 1u);
    uint32_t vr = map_bir_val(idx, 0);
    emit1(AMD_S_MOV_B32, mop_vreg_s(vr),
          mop_imm((int32_t)S.lds_offset));
    S.lds_offset += sz;
}

static const char *glnam(uint32_t gi)
{
    const bir_module_t *M = S.bir;
    if (gi >= M->num_globals) return "<oob>";
    if (M->globals[gi].name >= M->string_len) return "<anon>";
    return &M->strings[M->globals[gi].name];
}

static uint16_t glslot(uint32_t gi)
{
    amd_module_t *A = S.amd;
    const bir_module_t *M = S.bir;
    uint32_t ci, off, len, dst;

    for (uint32_t i = 0; i < A->nglit && i < AMD_MAX_GLIT; i++)
        if (A->glit[i].gi == gi) return (uint16_t)i;

    if (M->globals[gi].addrspace != BIR_AS_CONSTANT &&
        M->globals[gi].addrspace != BIR_AS_GLOBAL) {
        (void)be_fail(BC_E1060, "amdgpu", glnam(gi),
                      bir_addrspace_name(M->globals[gi].addrspace));
        S.had_error = 1;
        return 0xFFFF;
    }
    if (!M->globals[gi].is_const) {
        (void)be_fail(BC_E1061, "amdgpu", glnam(gi));
        S.had_error = 1;
        return 0xFFFF;
    }

    ci  = BIR_VAL_INDEX(M->globals[gi].initializer);
    off = M->consts[ci].d.bytes.off;
    len = M->consts[ci].d.bytes.len;
    if (off > M->string_len || len > M->string_len - off) {
        (void)be_fail(BC_E1062, "amdgpu", glnam(gi));
        S.had_error = 1;
        return 0xFFFF;
    }

    if (A->nglit >= AMD_MAX_GLIT) {
        amd_cap("read-only data globals", (unsigned)AMD_MAX_GLIT);
        return 0xFFFF;
    }
    dst = (A->gdlen + 7u) & ~7u;
    if (len > AMD_GDAT_SIZE || dst > AMD_GDAT_SIZE - len) {
        amd_cap("bytes of read-only data", (unsigned)AMD_GDAT_SIZE);
        return 0xFFFF;
    }
    memset(A->gdat + A->gdlen, 0, dst - A->gdlen);
    memcpy(A->gdat + dst, &M->strings[off], len);
    A->gdlen = dst + len;

    A->glit[A->nglit].gi  = gi;
    A->glit[A->nglit].off = dst;
    A->glit[A->nglit].len = len;
    return (uint16_t)A->nglit++;
}

static void isel_gaddr(uint32_t idx, uint32_t gi)
{
    uint16_t slot = glslot(gi);
    if (slot == 0xFFFF) return;

    uint16_t sbase = sg_hop(S.next_param_sgpr);
    if (sbase + 1 >= AMD_MAX_SGPRS) {
        amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
        return;
    }
    S.next_param_sgpr = sbase + 2;

    moperand_t dst = mop_sgpr(sbase);
    dst.nreg = 2;
    emit1(AMD_GADDR, dst, mop_gsym(slot));
    S.amd->val_sbase[idx] = sbase;

    uint32_t vr = map_bir_val(idx, 1);
    S.amd->val_file[idx] = 1;
    S.amd->reg_file[vr] = 1;
    emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_imm(0));
}

static void isel_global_ref(uint32_t idx, const bir_inst_t *I)
{
    uint32_t gi = I->operands[0];

    if (gi < S.bir->num_globals && S.bir->globals[gi].fixed
        && bir_global_is_bytes(S.bir, gi)) {
        isel_gaddr(idx, gi);
        return;
    }

    /* Hidden kernarg: 64-bit pointer appended after explicit params.
       Load into SGPR pair for saddr, VGPR gets zero offset. */
    uint32_t offst = S.hkrarg;
    S.hkrarg += 8;

    uint16_t sbase = sg_hop(S.next_param_sgpr);
    if (sbase + 1 >= AMD_MAX_SGPRS) {
        amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
        return;
    }
    S.next_param_sgpr = sbase + 2;

    emit2(AMD_S_LOAD_DWORDX2, mop_sgpr(sbase),
          mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)offst));
    emit_wait_smem();
    S.amd->val_sbase[idx] = sbase;

    uint32_t vr = map_bir_val(idx, 1);
    S.amd->val_file[idx] = 1;
    S.amd->reg_file[vr] = 1;
    emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_imm(0));
}

static uint32_t ex_save(void)
{
    if (!S.mf->exec_w || S.div_depth >= MAX_DIV_REGIONS) return new_vreg(0);
    if (S.div_depth == S.max_ddep) {
        uint16_t sb = sg_hop(S.next_param_sgpr);
        if (sb + 1 >= AMD_MAX_SGPRS) {
            amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
            return AMD_MAX_SGPRS - 2;
        }
        S.esave[S.max_ddep++] = sb;
        S.next_param_sgpr = (uint16_t)(sb + 2);
    }
    return S.esave[S.div_depth];
}

static void lp_push(uint32_t head)
{
    uint32_t n = S.bir->funcs[S.func_idx].num_blocks;
    uint32_t end = DV_NONE;
    for (uint32_t i = 0; i < n; i++) {
        const bir_inst_t *T = blk_trm(S.func_first_block + i);
        if (T != NULL && T->op == BIR_BR_COND && T->operands[1] == head &&
            S.block_map[S.func_first_block + i] >= S.block_map[head])
            end = T->operands[2];
    }
    if (end == DV_NONE || S.div_depth >= MAX_DIV_REGIONS) {
        isel_refuse("a do-while nested this deeply");
        return;
    }
    uint32_t saved = ex_save();
    emit1(S.mf->exec_w ? AMD_S_AND_SAVEEXEC_B64 : AMD_S_AND_SAVEEXEC_B32,
          S.mf->exec_w ? mop_sgpr((uint16_t)saved) : mop_vreg_s(saved),
          mop_special(AMD_SPEC_EXEC));
    S.div_stack[S.div_depth].saved_vreg = saved;
    S.div_stack[S.div_depth].false_bir = end;
    S.div_stack[S.div_depth].merge_bir = end;
    S.div_stack[S.div_depth].cond_bir = S.current_bir_block;
    S.div_stack[S.div_depth].has_else = 0;
    S.div_stack[S.div_depth].in_then = 1;
    S.div_depth++;
}

static void isel_branch(const bir_inst_t *I)
{
    uint32_t target_bir = I->operands[0];
    if (target_bir >= BIR_MAX_BLOCKS) return;

    /* Suppress then→merge branches in active divergent diamonds.
     * In a diamond, the then-path falls through to the else-block
     * instead of jumping to merge. Works for nested structures too —
     * inner merge→outer merge gets suppressed at any depth.
     * Like a shift handover: you don't leave until the next crew arrives. */
    for (uint32_t di = 0; di < S.div_depth; di++) {
        if (S.div_stack[di].has_else && S.div_stack[di].in_then &&
            S.div_stack[di].merge_bir == target_bir) {
            return; /* suppress: fall through to else instead */
        }
    }

    /* Back-edge to divergent loop header: restore EXEC before re-entry.
     * Without this, saveexec AND's the already-narrowed EXEC on every
     * iteration.  Lanes that die during physics stay dead forever — the
     * mask is a one-way valve that only removes threads.
     *
     * A while(a && b) compiles to multiple BIR blocks (while.cond →
     * land.rhs → land.end), each potentially pushing a div_stack entry.
     * The back-edge targets while.cond, so we must restore ALL entries
     * pushed since while.cond — innermost first, like unwinding a stack.
     * The GPU equivalent of "everyone back to starting positions." */
    {
        uint32_t target_mb = S.block_map[target_bir];
        if (target_mb <= S.current_mb) {
            /* Back-edge detected.  Restore every div_stack entry whose
             * saveexec was pushed in a block at or after the target. */
            for (uint32_t di = S.div_depth; di > 0; di--) {
                uint32_t cb = S.div_stack[di - 1].cond_bir;
                uint32_t cb_mb = S.block_map[cb];
                if (cb_mb >= target_mb) {
                    uint32_t sv = S.div_stack[di - 1].saved_vreg;
                    moperand_t sv_op = S.mf->exec_w ?
                        mop_sgpr((uint16_t)sv) : mop_vreg_s(sv);
                    emit2f(S.mf->exec_w ? AMD_S_OR_B64 : AMD_S_OR_B32,
                           mop_special(AMD_SPEC_EXEC),
                           mop_special(AMD_SPEC_EXEC), sv_op, AMD_FLAG_EDGE);
                }
            }
        }
    }

    if (s_lp_bot[target_bir - S.func_first_block] &&
        S.block_map[target_bir] > S.current_mb)
        lp_push(target_bir);

    /* Fallthrough: if target is the next physical block, skip the branch */
    uint32_t target_mb = S.block_map[target_bir];
    if (target_mb == S.current_mb + 1)
        return;

    emit0_1(AMD_S_BRANCH, mop_label(target_mb));
}

/* A lone ret in a kernel — the guard clause every kernel opens with. */
static int blk_is_kret(uint32_t bir_bi)
{
    if (!S.is_kernel || bir_bi >= S.bir->num_blocks) return 0;
    const bir_block_t *B = &S.bir->blocks[bir_bi];
    if (B->num_insts != 1) return 0;
    return S.bir->insts[B->first_inst].op == BIR_RET;
}

static void isel_br_cond(const bir_inst_t *I, int cond_div)
{
    uint32_t true_bir  = I->operands[1];
    uint32_t false_bir = I->operands[2];
    if (true_bir >= BIR_MAX_BLOCKS || false_bir >= BIR_MAX_BLOCKS) return;
    uint32_t true_mb   = S.block_map[true_bir];
    uint32_t false_mb  = S.block_map[false_bir];

    /* Masking down to the returning lanes and hitting s_endpgm kills the whole
       wave — EXEC can't save them. andn2 benches just the returners, wave plays
       on, and a ragged launch keeps the tail of its last wave. */
    if (cond_div && blk_is_kret(true_bir)) {
        br_vcc(I->operands[0]);   /* vcc = returning lanes */
        emit2f(S.mf->exec_w ? AMD_S_ANDN2_B64 : AMD_S_ANDN2_B32,
               mop_special(AMD_SPEC_EXEC),
               mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_VCC),
               AMD_FLAG_EDGE);
        /* Lanes left run the body; an all-out wave falls through to s_endpgm. */
        emit0_1(AMD_S_CBRANCH_EXECNZ, mop_label(false_mb));
        return;
    }

    if (cond_div && true_mb <= S.current_mb) {
        if (S.div_depth == 0 || S.div_stack[S.div_depth - 1].merge_bir != false_bir) {
            isel_refuse("a per-lane branch back to an earlier block");
            return;
        }
        br_vcc(I->operands[0]);
        emit2(S.mf->exec_w ? AMD_S_XOR_B64 : AMD_S_XOR_B32,
              mop_special(AMD_SPEC_VCC),
              mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_VCC));
        emit2f(S.mf->exec_w ? AMD_S_ANDN2_B64 : AMD_S_ANDN2_B32,
               mop_special(AMD_SPEC_EXEC),
               mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_VCC),
               AMD_FLAG_EDGE);
        emit0_1(AMD_S_CBRANCH_EXECZ, mop_label(false_mb));
        emit0_1(AMD_S_BRANCH, mop_label(true_mb));
        return;
    }

    if (cond_div) {
        /* Divergent branch: EXEC mask save/restore pattern.
           Both paths execute sequentially — true lanes first, then false.
           Nature's way of saying "why not both?" */
        br_vcc(I->operands[0]);

        /* Merge point: operand[3] if available, else fall back to false */
        uint32_t merge_bir = (I->num_operands >= 4) ?
                              I->operands[3] : false_bir;
        if (true_bir == merge_bir && false_bir != merge_bir) {
            emit2(S.mf->exec_w ? AMD_S_XOR_B64 : AMD_S_XOR_B32,
                  mop_special(AMD_SPEC_VCC),
                  mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_VCC));
            false_bir = merge_bir;
            false_mb  = S.block_map[merge_bir];
        }

        uint32_t saved, sx;
        saved = ex_save();
        if (S.mf->exec_w) {
            sx = emit1(AMD_S_AND_SAVEEXEC_B64,
                  mop_sgpr((uint16_t)saved), mop_special(AMD_SPEC_VCC));
        } else {
            sx = emit1(AMD_S_AND_SAVEEXEC_B32,
                  mop_vreg_s(saved), mop_special(AMD_SPEC_VCC));
        }
        S.amd->minsts[sx].flags |= AMD_FLAG_EDGE;
        emit0_1(AMD_S_CBRANCH_EXECZ, mop_label(false_mb));
        /* Fall through to true block (next in layout) */
        int has_else = (merge_bir != false_bir);

        if (S.div_depth < MAX_DIV_REGIONS) {
            S.div_stack[S.div_depth].saved_vreg = saved;
            S.div_stack[S.div_depth].false_bir = false_bir;
            S.div_stack[S.div_depth].merge_bir = merge_bir;
            S.div_stack[S.div_depth].cond_bir = S.current_bir_block;
            S.div_stack[S.div_depth].has_else = has_else;
            S.div_stack[S.div_depth].in_then = 1;
            S.div_depth++;
        }
    } else {
        /* Uniform branch: compare and branch on SCC */
        int how = br_cmp(I->operands[0]);
        if (how == BR_VCC) {
            emit2(S.mf->exec_w ? AMD_S_AND_B64 : AMD_S_AND_B32,
                  mop_special(AMD_SPEC_VCC),
                  mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_VCC));
        } else if (how == BR_NONE) {
            moperand_t cond = gptr(valty(I->operands[0])) ? cndv(I->operands[0])
                            : resolve_val(I->operands[0], 0);
            /* Guard: cond landed in VGPR — yank to SGPR via readfirstlane.
             * Branch is uniform so all lanes agree; lane 0 is gospel. */
            if (cond.kind == MOP_VGPR || cond.kind == MOP_VREG_V) {
                uint32_t sv = new_vreg(0);
                emit1(AMD_V_READFIRSTLANE_B32, mop_vreg_s(sv), cond);
                cond = mop_vreg_s(sv);
            }
            emit0_2(AMD_S_CMP_NE_U32, cond, mop_imm(0));
        }
        emit0_1(AMD_S_CBRANCH_SCC1, mop_label(true_mb));
        emit0_1(AMD_S_BRANCH, mop_label(false_mb));
    }
}

/* ---- Lane Mask Branches ---- */

static int operand_width(uint32_t v);

/* Where a block with no lanes goes. One with no mask of its own runs only
 * after the block above it, so both are stepped over. */
static moperand_t mk_skp(uint32_t i)
{
    while (i + 1 < S.mk_n && !s_mk_end[i] && s_mk_reg[s_blk_ord[i + 1]] == MK_NONE) i++;
    return mop_label(S.block_map[S.func_first_block + s_blk_ord[i]] + 1);
}

static moperand_t mk_op(uint32_t b)
{
    return mop_sgpr(S.mk_sg[s_mk_reg[b]]);
}

static void mk_set(moperand_t d, moperand_t s)
{
    moperand_t o[MINST_MAX_OPS];
    o[0] = d; o[1] = s;
    emit_minst(AMD_S_MOV_B64, 1, 1, o, AMD_FLAG_EDGE);
}

static void mk_or(uint32_t t, int from)
{
    emit2f(AMD_S_OR_B64, mk_op(t), mk_op(t), mop_special(from), AMD_FLAG_EDGE);
}

static void mk_and(uint16_t op, int d, moperand_t s)
{
    emit2f(op, mop_special(d), mop_special(AMD_SPEC_EXEC), s, AMD_FLAG_EDGE);
}

static void mk_scc(void)
{
    moperand_t lo = mop_sgpr(S.mk_tmp), hi = mop_sgpr((uint16_t)(S.mk_tmp + 1));
    emit2(AMD_S_CSELECT_B32, lo, mop_imm(-1), mop_imm(0));
    emit2(AMD_S_CSELECT_B32, hi, mop_imm(-1), mop_imm(0));
    mk_and(AMD_S_AND_B64, AMD_SPEC_VCC, lo);
}

static void mk_cond(const bir_inst_t *I, uint32_t t, uint32_t f, uint32_t nx)
{
    moperand_t vcc = mop_special(AMD_SPEC_VCC), ex = mop_special(AMD_SPEC_EXEC);

    if (val_is_divergent(I->operands[0])) {
        br_vcc(I->operands[0]);
        mk_and(AMD_S_AND_B64, AMD_SPEC_VCC, vcc);
    } else {
        int how = br_cmp(I->operands[0]);
        if (how == BR_NONE) {
            moperand_t c = resolve_val(I->operands[0], 0);
            if (c.kind == MOP_VGPR || c.kind == MOP_VREG_V) {
                moperand_t sv = mop_vreg_s(new_vreg(0));
                emit1(AMD_V_READFIRSTLANE_B32, sv, c);
                c = sv;
            }
            emit0_2(AMD_S_CMP_NE_U32, c, mop_imm(0));
        }
        if (how == BR_VCC) mk_and(AMD_S_AND_B64, AMD_SPEC_VCC, vcc);
        else mk_scc();
    }
    if (t != nx) mk_or(t, AMD_SPEC_VCC);
    mk_and(AMD_S_ANDN2_B64, AMD_SPEC_EXEC, vcc);
    if (f != nx) {
        mk_or(f, AMD_SPEC_EXEC);
        mk_set(ex, t == nx ? vcc : mop_imm(0));
    }
    /* Phi elimination takes this for the sign of a block with two ways out. */
    emit0_1(AMD_S_CBRANCH_EXECZ, mk_skp(S.mk_pos));
}

static void mk_swit(const bir_func_t *F, uint32_t b, const bir_inst_t *I)
{
    moperand_t vcc = mop_special(AMD_SPEC_VCC), ex = mop_special(AMD_SPEC_EXEC);
    moperand_t sel = ensure_vgpr(resolve_val(get_op(I, 0), 1));
    uint32_t nops = get_num_ops(I);
    int first = 1;

    if (operand_width(get_op(I, 0)) > 32) isel_refuse("a 64-bit switch");
    for (uint32_t k = 2; k + 1 < nops; k += 2) {
        uint32_t v = get_op(I, k), c = BIR_VAL_INDEX(v);
        uint32_t t = blk_suc(F, b, k / 2);
        moperand_t cv = mop_imm((int32_t)v), o[MINST_MAX_OPS];
        if (t == DV_NONE) {
            isel_refuse("a switch case with nowhere to go");
            return;
        }
        if (BIR_VAL_IS_CONST(v))
            cv = mop_imm(c < S.bir->num_consts ? (int32_t)S.bir->consts[c].d.ival : 0);
        o[0] = cv; o[1] = sel;
        emit_minst(AMD_V_CMP_EQ_U32, 0, 2, o, first ? 0 : AMD_FLAG_EDGE);
        mk_and(AMD_S_AND_B64, AMD_SPEC_VCC, vcc);
        mk_or(t, AMD_SPEC_VCC);
        mk_and(AMD_S_ANDN2_B64, AMD_SPEC_EXEC, vcc);
        first = 0;
    }
    mk_or(blk_suc(F, b, 0), AMD_SPEC_EXEC);
    mk_set(ex, mop_imm(0));
    emit0_1(AMD_S_CBRANCH_EXECZ, mk_skp(S.mk_pos));
}

static void mk_go(uint32_t t, uint32_t nx)
{
    if (t == DV_NONE) {
        isel_refuse("a branch out of the function");
        return;
    }
    if (t == nx) return;
    mk_or(t, AMD_SPEC_EXEC);
    if (!s_mk_end[S.mk_pos]) mk_set(mop_special(AMD_SPEC_EXEC), mop_imm(0));
}

static int mk_term(const bir_inst_t *I)
{
    const bir_func_t *F = &S.bir->funcs[S.func_idx];
    uint32_t b = S.current_bir_block - S.func_first_block;
    uint32_t nx = mk_nx(S.mk_pos, S.mk_n), t, f;

    switch (I->op) {
    case BIR_BR:
        mk_go(blk_suc(F, b, 0), nx);
        return 1;
    case BIR_BR_COND:
        t = blk_suc(F, b, 0);
        f = blk_suc(F, b, 1);
        if (t == DV_NONE || f == DV_NONE || t == f) mk_go(t == DV_NONE ? t : f, nx);
        else mk_cond(I, t, f, nx);
        return 1;
    case BIR_SWITCH:
        mk_swit(F, b, I);
        return 1;
    case BIR_RET:
    case BIR_UNREACHABLE:
        break;
    default:
        return 0;
    }
    if (!s_mk_end[S.mk_pos]) mk_set(mop_special(AMD_SPEC_EXEC), mop_imm(0));
    return 1;
}

static mblock_t *mk_blk(void)
{
    amd_module_t *A = S.amd;
    mblock_t *B = &A->mblocks[A->num_mblocks];
    B->first_inst = A->num_minsts;
    return B;
}

static void mk_shut(mblock_t *B)
{
    B->num_insts = S.amd->num_minsts - B->first_inst;
    S.amd->num_mblocks++;
}

static void mk_zero(uint32_t i)
{
    for (uint32_t t = s_mk_fst[i]; t != DV_NONE; t = s_mk_nxt[t])
        mk_set(mk_op(t), mop_imm(0));
}

/* A block can be stepped over, so what it defines looks live all the way back
 * to the entry. A definition that costs nothing, set where control always
 * passes, ends the range there. isel fills in the register once it has one. */
static void mk_def(uint32_t v)
{
    moperand_t o[MINST_MAX_OPS];
    o[0] = mop_imm((int32_t)v);
    emit_minst(AMD_PSEUDO_DEF, 0, 1, o, 0);
}

static void mk_phis(uint32_t b)
{
    const bir_block_t *B = &S.bir->blocks[S.func_first_block + b];
    for (uint32_t ii = 0; ii < B->num_insts; ii++)
        if (S.bir->insts[B->first_inst + ii].op == BIR_PHI) mk_def(B->first_inst + ii);
}

static void mk_defs(uint32_t i)
{
    uint32_t e = i;
    while (e + 1 < S.mk_n && !s_mk_end[e] && s_mk_reg[s_blk_ord[e + 1]] == MK_NONE) e++;
    for (uint32_t t = s_mk_fst[i]; t != DV_NONE; t = s_mk_nxt[t]) mk_phis(t);
    for (uint32_t j = i; j <= e; j++) {
        const bir_block_t *B = &S.bir->blocks[S.func_first_block + s_blk_ord[j]];
        if (j > i) mk_phis(s_blk_ord[j]);
        for (uint32_t ii = 0; ii < B->num_insts; ii++)
            if (s_mk_x[B->first_inst + ii]) mk_def(B->first_inst + ii);
    }
}

static void mk_fill(uint32_t mb)
{
    for (; mb < S.amd->num_mblocks; mb++) {
        const mblock_t *B = &S.amd->mblocks[mb];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            minst_t *I = &S.amd->minsts[B->first_inst + ii];
            uint32_t v;
            if (I->op != AMD_PSEUDO_DEF || I->num_uses != 1) continue;
            v = S.amd->val_vreg[(uint32_t)I->operands[0].imm];
            I->num_uses = 0;
            if (v >= AMD_MAX_VREGS) continue;
            I->operands[0] = mop_vreg(v, S.amd->reg_file[v]);
            I->num_defs = 1;
        }
    }
}

static void mk_head(uint32_t i)
{
    uint32_t b = s_blk_ord[i];
    mblock_t *B;

    S.mk_pos = i;
    if (s_mk_reg[b] == MK_NONE) return;
    B = mk_blk();
    B->bir_block = S.func_first_block + b;
    mk_defs(i);
    mk_and(AMD_S_OR_B64, AMD_SPEC_EXEC, mk_op(b));
    if (s_lp_sz[b]) mk_set(mk_op(b), mop_imm(0));
    mk_zero(i);
    emit0_1(AMD_S_CBRANCH_EXECZ, mk_skp(i));
    mk_shut(B);
}

static void mk_tail(uint32_t i)
{
    uint32_t h = lp_in(s_blk_ord[i]);

    for (uint32_t k = 0; k < s_mk_end[i] && h != DV_NONE; k++, h = s_lp_up[h]) {
        mblock_t *B = mk_blk();
        B->bir_block = S.func_first_block + h;
        mk_set(mop_special(AMD_SPEC_EXEC), mk_op(h));
        emit0_1(AMD_S_CBRANCH_EXECNZ, mop_label(s_mk_hd[h]));
        mk_shut(B);
    }
}

static void mk_fin(uint32_t nb)
{
    for (uint32_t i = S.mk_n; i <= nb; i++) {
        mblock_t *B = mk_blk();
        B->bir_block = S.func_first_block + (i < nb ? s_blk_ord[i] : 0);
        emit0_0(AMD_S_ENDPGM, 0);
        mk_shut(B);
    }
    mk_fill(S.mf->first_block);
}

static int mk_map(uint32_t nb)
{
    uint32_t m = S.amd->num_mblocks;

    if (m + 3u * nb + 1u > AMD_MAX_MBLOCKS) {
        amd_cap("machine blocks", (unsigned)AMD_MAX_MBLOCKS);
        return 0;
    }
    for (uint32_t i = 0; i < S.mk_n; i++) {
        uint32_t b = s_blk_ord[i];
        s_mk_hd[b] = m;
        if (s_mk_reg[b] != MK_NONE) m++;
        S.block_map[S.func_first_block + b] = m++;
        m += s_mk_end[i];
    }
    for (uint32_t i = S.mk_n; i < nb; i++)
        S.block_map[S.func_first_block + s_blk_ord[i]] = m++;
    return 1;
}

/* Values read outside the block that makes them. */
static void mk_out(const bir_func_t *F, uint32_t n)
{
    const bir_module_t *M = S.bir;

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        memset(&s_mk_x[B->first_inst], 0, B->num_insts);
    }
    for (uint32_t i = 0; i < n; i++) {
        const bir_block_t *B = &M->blocks[F->first_block + s_blk_ord[i]];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            uint32_t nops = get_num_ops(I);
            for (uint32_t k = 0; k < nops; k++) {
                uint32_t v = op_isv(I, k) ? get_op(I, k) : BIR_VAL_NONE;
                if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) continue;
                v = BIR_VAL_INDEX(v);
                if (v >= M->num_insts || M->insts[v].op == BIR_PHI) continue;
                if (I->op == BIR_PHI || v - B->first_inst >= B->num_insts) s_mk_x[v] = 1;
            }
        }
    }
}

static int mk_plan(const bir_func_t *F, uint32_t nb)
{
    uint32_t nr = 0;

    S.mk_on = 0;
    if (!S.is_kernel || nb == 0) return 1;
    lp_tab(F, nb);
    if (amd_ra_ssa || S.amd->target > AMD_TARGET_GFX942 || !mk_need(F, nb)) return 1;
    if (!mk_lay(F, nb, &S.mk_n)) {
        isel_refuse("a loop with two ways in");
        return 0;
    }
    memcpy(s_blk_ord, s_mk_ord, nb * sizeof(s_blk_ord[0]));
    if (!mk_regs(F, S.mk_n, &nr)) {
        amd_cap("lane masks", (unsigned)MK_NREG);
        return 0;
    }
    mk_out(F, S.mk_n);
    S.mk_on = 1;
    for (uint32_t r = 0; r <= nr; r++) {
        uint16_t sb = sg_hop(S.next_param_sgpr);
        if (sb + 1 >= AMD_MAX_SGPRS) {
            amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
            return 0;
        }
        if (r < nr) S.mk_sg[r] = sb;
        else S.mk_tmp = sb;
        S.next_param_sgpr = (uint16_t)(sb + 2);
    }
    return 1;
}

static void isel_switch(const bir_inst_t *I)
{
    uint32_t nops = get_num_ops(I);
    int sel_div = val_is_divergent(get_op(I, 0));
    moperand_t sel;
    if (sel_div) {
        /* Divergent selector: yank it into SGPR land.
           Not ideal — only compares one lane's value — but switch on a divergent
           selector is unusual enough that correctness > cleverness here. */
        moperand_t vsel = resolve_val(get_op(I, 0), 1);
        uint32_t svreg = new_vreg(0);
        emit1(AMD_V_READFIRSTLANE_B32, mop_vreg_s(svreg), ensure_vgpr(vsel));
        sel = mop_vreg_s(svreg);
    } else {
        sel = resolve_val(get_op(I, 0), 0);
    }
    uint32_t default_bir = get_op(I, 1);
    if (default_bir >= BIR_MAX_BLOCKS) return;
    uint32_t default_mb = S.block_map[default_bir];

    for (uint32_t k = 2; k + 1 < nops; k += 2) {
        uint32_t case_val = get_op(I, k);
        uint32_t case_blk = get_op(I, k + 1);
        if (case_blk >= BIR_MAX_BLOCKS) continue;
        uint32_t case_mb = S.block_map[case_blk];
        moperand_t cv;
        if (BIR_VAL_IS_CONST(case_val)) {
            uint32_t ci = BIR_VAL_INDEX(case_val);
            if (ci < S.bir->num_consts)
                cv = mop_imm((int32_t)S.bir->consts[ci].d.ival);
            else
                cv = mop_imm(0);
        } else {
            cv = mop_imm((int32_t)case_val);
        }
        emit0_2(AMD_S_CMP_EQ_U32, sel, cv);
        emit0_1(AMD_S_CBRANCH_SCC1, mop_label(case_mb));
    }
    emit0_1(AMD_S_BRANCH, mop_label(default_mb));
}

static void isel_ret(const bir_inst_t *I, int nops)
{
    if (S.is_kernel) {
        emit0_0(AMD_S_ENDPGM, 0);
    } else {
        /* Device function: return value in v0, then s_setpc_b64 */
        if (nops > 0) {
            moperand_t val = resolve_val(I->operands[0], 1);
            emit1(AMD_V_MOV_B32, mop_vgpr(0), ensure_vgpr(val));
        }
        /* s_setpc_b64 s[30:31] (return address) */
        emit0_1(AMD_S_SETPC_B64, mop_sgpr(30));
    }
}

static void isel_phi(uint32_t idx, const bir_inst_t *I, int div)
{
    /* Emit pseudo-PHI, will be eliminated later */
    uint16_t psb = wpsb(idx);
    if (psb != 0xFFFF) { S.amd->val_sbase[idx] = psb; div = 1; }
    int agg = agty(I->type) || wide(idx);
    uint32_t nd = agg ? (agsz(I->type) + 3) / 4 : 1;
    if (!nd) return;
    if (agg) div = 1;
    uint32_t vr = agg ? agmap(idx, nd) : map_bir_val(idx, div);
    uint32_t nops = get_num_ops(I);
    moperand_t ops[MINST_MAX_OPS];

    /* PHI operands are (block, value) pairs. An instruction has room for 2,
     * so a phi with more is several PSEUDO_PHIs of the same vreg.
     * Backedge values (from later blocks) may not be mapped yet —
     * pre-allocate their vregs so the phi copy has something to point at.
     * Like laying out runway lights before the plane's been built. */
    for (uint32_t h = 0; h < nd; h++) {
        uint8_t npairs = 0;
        ops[0] = mop_vreg(vr + h, div);
        for (uint32_t k = 0; k + 1 < nops; k += 2) {
            uint32_t pred_blk = get_op(I, k);
            uint32_t pred_val = get_op(I, k + 1);
            if (pred_blk >= BIR_MAX_BLOCKS) continue;
            /* Pre-allocate vreg for backedge values not yet processed */
            if (!BIR_VAL_IS_CONST(pred_val) && pred_val != BIR_VAL_NONE) {
                uint32_t pi = BIR_VAL_INDEX(pred_val);
                if (pi < BIR_MAX_INSTS && S.amd->val_wnd[pi] && wide(idx)) {
                    if (S.amd->val_wpv[pi] == 0xFFFFFFFF) S.amd->val_wpv[pi] = wppr();
                } else if (pi < BIR_MAX_INSTS && S.amd->val_vreg[pi] == 0xFFFFFFFF) {
                    if (agg) agmap(pi, nd);
                    else map_bir_val(pi, is_divergent(pi));
                }
            }
            if (npairs == 2) {
                emit_minst(AMD_PSEUDO_PHI, 1, 4, ops, 0);
                npairs = 0;
            }
            ops[1 + npairs * 2] = mop_label(S.block_map[pred_blk]);
            ops[2 + npairs * 2] = agg ? agdw(pred_val, h) : resolve_val(pred_val, 0);
            npairs++;
        }
        emit_minst(AMD_PSEUDO_PHI, 1, (uint8_t)(npairs * 2), ops, 0);
    }
}

/* Load the 8 bytes of a kernel parameter at off into the SGPR pair sb.
 * A parameter 8 bytes above the last one, in the pair above it, makes
 * that load an s_load_dwordx4 that reads both, as ROCm does (#278). */
static void kp_load(uint16_t sb, uint32_t off)
{
    if (S.pl_ok && S.pl_blk == S.amd->num_mblocks &&
        S.pl_sgpr + 2 == sb && S.pl_off + 8 == off) {
        S.amd->minsts[S.pl_mi].op = AMD_S_LOAD_DWORDX4;
        S.pl_ok = 0;
        return;
    }
    S.pl_mi = emit2(AMD_S_LOAD_DWORDX2, mop_sgpr(sb),
                    mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)off));
    emit_wait_smem();
    S.pl_blk = S.amd->num_mblocks;
    S.pl_off = off;
    S.pl_sgpr = sb;
    S.pl_ok = 1;
}

static void isel_param(uint32_t idx, const bir_inst_t *I)
{
    uint32_t param_idx = I->subop;

    if (S.is_kernel) {
        uint32_t offset = amd_koff(S.bir, &S.bir->funcs[S.func_idx], param_idx);
        int width = bir_type_width(I->type);
        int is_ptr = (bir_type_kind(I->type) == BIR_TYPE_PTR);

        if (agty(I->type)) {
            agpar(idx, I);
        } else if (is_ptr || (width > 32 && bir_type_kind(I->type) != BIR_TYPE_INT)) {
            /* 64-bit pointer: load into a physical SGPR pair for saddr.
               These live outside the vreg world — real registers, real problems. */
            uint16_t base_sgpr = sg_hop(S.next_param_sgpr);
            if (base_sgpr + 1 >= AMD_MAX_SGPRS) {
                amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
                return;
            }
            S.next_param_sgpr = base_sgpr + 2;

            /* SNAP: note which drawer this param lives in */
            if (S.amd->snap_mode && S.snap_nparam < 64)
                S.snap_sgprs[S.snap_nparam++] = base_sgpr;

            kp_load(base_sgpr, offset);
            S.amd->val_sbase[idx] = base_sgpr;

            /* VGPR offset starts at 0 (base + 0 = base address) */
            uint32_t vr = map_bir_val(idx, 1);
            S.amd->val_file[idx] = 1;
            S.amd->reg_file[vr] = 1;
            emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_imm(0));
        } else {
            /* GFX942 workaround: s_load_dword mixed with a burst of
               s_load_dwordx2 causes MEMORY_APERTURE_VIOLATION.
               Promote scalar params to dwordx2 via physical SGPR pair,
               then s_mov the low half into a vreg for normal SSA flow. */
            uint16_t base_sgpr = sg_hop(S.next_param_sgpr);
            if (base_sgpr + 1 >= AMD_MAX_SGPRS) {
                amd_cap("scalar registers", (unsigned)AMD_MAX_SGPRS);
                return;
            }
            S.next_param_sgpr = base_sgpr + 2;

            /* SNAP: record which SGPR pair holds this param */
            if (S.amd->snap_mode && S.snap_nparam < 64)
                S.snap_sgprs[S.snap_nparam++] = base_sgpr;

            kp_load(base_sgpr, offset);

            uint32_t vr = map_bir_val(idx, 0);
            if (width == 64) S.amd->val_sbase[idx] = base_sgpr;
            emit1(AMD_S_MOV_B32, mop_vreg_s(vr),
                  mop_sgpr(base_sgpr));
        }
    } else if (agty(I->type)) {
        isel_refuse("a struct passed to a device function");
    } else {
        /* Device function: params in v0, v1, ... */
        uint32_t vr = map_bir_val(idx, 1);
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        if (param_idx < 32)
            emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_vgpr((uint16_t)param_idx));
    }

    /* SNAP: last param loaded — take the photograph */
    if (S.amd->snap_mode && S.is_kernel && param_idx + 1 == S.num_params)
        snap_emit();
}

static void isel_thread_model(uint32_t idx, const bir_inst_t *I)
{
    uint32_t dim = I->subop; /* 0=x, 1=y, 2=z */

    switch (I->op) {
    case BIR_THREAD_ID: {
        /* Use saved copies — originals may have been clobbered by param loads */
        uint32_t vr = map_bir_val(idx, 1);
        if (S.is_kernel && dim < 3)
            emit1(AMD_V_MOV_B32, mop_vreg_v(vr),
                  mop_vreg_v(S.saved_tid[dim]));
        else
            emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_vgpr((uint16_t)dim));
        break;
    }
    case BIR_BLOCK_ID: {
        /* Pre-loaded workgroup IDs at sgpr_wg_base + dim */
        uint32_t vr = map_bir_val(idx, 0);
        emit1(AMD_S_MOV_B32, mop_vreg_s(vr),
              mop_sgpr((uint16_t)(S.sgpr_wg_base + dim)));
        break;
    }
    case BIR_BLOCK_DIM: {
        /* Hidden kernarg: group_size_x/y/z are uint16 at hk_base+12/14/16.
         * Load 32 bits containing the pair, mask to 16. */
        uint32_t vr = map_bir_val(idx, 0);
        uint32_t hk_base = S.kpsz;  /* hidden args start here */
        uint32_t off = hk_base + 12 + (dim & ~1u) * 2;
        emit2(AMD_S_LOAD_DWORD, mop_vreg_s(vr),
              mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)off));
        emit_wait_smem();
        if (dim & 1) /* odd dim: shift right 16 */
            emit2(AMD_S_LSHR_B32, mop_vreg_s(vr),
                  mop_vreg_s(vr), mop_imm(16));
        else
            emit2(AMD_S_AND_B32, mop_vreg_s(vr),
                  mop_vreg_s(vr), mop_imm(0xFFFF));
        break;
    }
    case BIR_GRID_DIM: {
        /* Hidden kernarg: block_count_x/y/z are uint32 at hk_base+0/4/8.
         * This IS gridDim (num workgroups), not grid_size. */
        uint32_t vr = map_bir_val(idx, 0);
        uint32_t hk_base = S.kpsz;
        emit2(AMD_S_LOAD_DWORD, mop_vreg_s(vr),
              mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)(hk_base + dim * 4)));
        emit_wait_smem();
        break;
    }
    default:
        break;
    }
}

static void isel_barrier(const bir_inst_t *I)
{
    emit_wait_all();
    if (I->subop) return;
    if (S.amd->target >= AMD_TARGET_GFX1200) {
        /* per RDNA4 t.24: barrier -1 is the work-group's own */
        emit0_1(AMD_S_BARRIER_SIGNAL, mop_imm(-1));
        emit0_1(AMD_S_BARRIER_WAIT, mop_imm(0xFFFF));
    } else {
        emit0_0(AMD_S_BARRIER, 0);
    }
}

static void isel_fence(void)
{
    emit_wait_all();
}

static void isel_atomic(uint32_t idx, const bir_inst_t *I, int div)
{
    /* ops[0] = address, ops[1] = value (compare for CAS, and ops[2] = value) */
    uint32_t nops = get_num_ops(I);
    uint32_t ptr_type = 0;
    uint16_t sbase = 0xFFFF;
    if (I->operands[0] != BIR_VAL_NONE && !BIR_VAL_IS_CONST(I->operands[0])) {
        uint32_t si = BIR_VAL_INDEX(I->operands[0]);
        if (si < S.bir->num_insts) ptr_type = S.bir->insts[si].type;
        if (si < BIR_MAX_INSTS) sbase = S.amd->val_sbase[si];
    }
    int as = get_addrspace(ptr_type);

    /* Shared exchange and CAS want ds_wrxchg_rtn_b32 / ds_cmpst_rtn_b32,
     * neither of which is written yet. */
    if (as == BIR_AS_SHARED &&
        (I->op == BIR_ATOMIC_XCHG || I->op == BIR_ATOMIC_CAS)) {
        (void)be_fail(BC_E541, "amdgpu",
                      I->op == BIR_ATOMIC_XCHG
                      ? "a shared-memory atomic exchange, which needs "
                        "ds_wrxchg_rtn_b32"
                      : "a shared-memory compare-and-swap, which needs "
                        "ds_cmpst_rtn_b32");
        S.had_error = 1;
        return;
    }

    uint32_t vr = map_bir_val(idx, 1);
    moperand_t dst = mop_vreg_v(vr);

    if (as == BIR_AS_SHARED) {
        /* DS atomics */
        moperand_t addr = ensure_vgpr(resolve_val(I->operands[0], div));
        moperand_t val = (nops > 1) ? ensure_vgpr(resolve_val(I->operands[1], 1)) : mop_imm(0);
        uint16_t ds_op;
        switch (I->op) {
        case BIR_ATOMIC_ADD:  ds_op = AMD_DS_ADD_RTN_U32; break;
        case BIR_ATOMIC_SUB:  ds_op = AMD_DS_SUB_RTN_U32; break;
        case BIR_ATOMIC_AND:  ds_op = AMD_DS_AND_RTN_B32; break;
        case BIR_ATOMIC_OR:   ds_op = AMD_DS_OR_RTN_B32;  break;
        case BIR_ATOMIC_XOR:  ds_op = AMD_DS_XOR_RTN_B32; break;
        case BIR_ATOMIC_MIN:  ds_op = AMD_DS_MIN_RTN_I32; break;
        case BIR_ATOMIC_MAX:  ds_op = AMD_DS_MAX_RTN_I32; break;
        default:
            (void)be_fail(BC_E543, "amdgpu", "shared-memory atomic",
                          (unsigned)I->op);
            S.had_error = 1;
            return;
        }
        emit2(ds_op, dst, addr, val);
        emit_wait_ds();
    } else {
        /* Global atomics */
        moperand_t val = (nops > 1) ? ensure_vgpr(resolve_val(I->operands[1], 1)) : mop_imm(0);
        uint16_t glb_op;
        switch (I->op) {
        case BIR_ATOMIC_ADD:  glb_op = AMD_GLOBAL_ATOMIC_ADD;  break;
        case BIR_ATOMIC_SUB:  glb_op = AMD_GLOBAL_ATOMIC_SUB;  break;
        case BIR_ATOMIC_AND:  glb_op = AMD_GLOBAL_ATOMIC_AND;  break;
        case BIR_ATOMIC_OR:   glb_op = AMD_GLOBAL_ATOMIC_OR;   break;
        case BIR_ATOMIC_XOR:  glb_op = AMD_GLOBAL_ATOMIC_XOR;  break;
        case BIR_ATOMIC_MIN:  glb_op = AMD_GLOBAL_ATOMIC_SMIN; break;
        case BIR_ATOMIC_MAX:  glb_op = AMD_GLOBAL_ATOMIC_SMAX; break;
        case BIR_ATOMIC_XCHG: glb_op = AMD_GLOBAL_ATOMIC_SWAP; break;
        case BIR_ATOMIC_CAS:  glb_op = AMD_GLOBAL_ATOMIC_CMPSWAP; break;
        default:
            (void)be_fail(BC_E543, "amdgpu", "global atomic", (unsigned)I->op);
            S.had_error = 1;
            return;
        }
        if (I->op == BIR_ATOMIC_CAS && nops > 2) {
            moperand_t swp = ensure_vgpr(resolve_val(I->operands[2], 1));
            moperand_t pr = mop_vgpr(2), ca = wpadr(I->operands[0]);
            emit1(AMD_V_MOV_B32, mop_vgpr(2), swp);
            emit1(AMD_V_MOV_B32, mop_vgpr(3), val);
            S.mf->vlow = 4;
            pr.nreg = 2;
            emit2f(glb_op, dst, ca, pr, AMD_FLAG_GLC);
        } else if (sbase != 0xFFFF) {
            /* saddr form: vOffset, vData, s[base:base+1] */
            moperand_t voff = ensure_vgpr(resolve_val(I->operands[0], 1));
            moperand_t ops[MINST_MAX_OPS];
            ops[0] = dst; ops[1] = voff; ops[2] = val; ops[3] = mop_sgpr(sbase);
            emit_minst(glb_op, 1, 3, ops, AMD_FLAG_GLC);
        } else {
            moperand_t va = wpadr(I->operands[0]);
            emit2f(glb_op, dst, va, val, AMD_FLAG_GLC);
        }
        emit_wait_vm();
    }
}

static void isel_atomic_load(uint32_t idx, const bir_inst_t *I, int div)
{
    /* Atomic load: same as regular load but with glc for ordering */
    moperand_t addr = gptr(valty(I->operands[0])) ? wpadr(I->operands[0])
                    : ensure_vgpr(resolve_val(I->operands[0], div));
    uint32_t vr = map_bir_val(idx, 1);
    emit2f(AMD_GLOBAL_LOAD_DWORD, mop_vreg_v(vr), addr, mop_imm(0), AMD_FLAG_GLC);
    emit_wait_vm();
}

static void isel_atomic_store(const bir_inst_t *I, int div)
{
    /* BIR atomic_store: ops[0] = value, ops[1] = address */
    moperand_t val  = ensure_vgpr(resolve_val(I->operands[0], div));
    moperand_t addr = gptr(valty(I->operands[1])) ? wpadr(I->operands[1])
                    : ensure_vgpr(resolve_val(I->operands[1], div));
    moperand_t ops[MINST_MAX_OPS];
    ops[0] = addr; ops[1] = val; ops[2] = mop_imm(0);
    emit_minst(AMD_GLOBAL_STORE_DWORD, 0, 3, ops, AMD_FLAG_GLC);
}

/* mbcnt reads its mask and not EXEC, so -1 counts every lane below this one,
 * awake or not. Each half does 32 lanes, hi adding to lo. */
static void ln_num(moperand_t d)
{
    if (S.mf->wavefront_size == AMD_WAVE64) {
        moperand_t lo = mop_vreg_v(new_vreg(1));
        emit2(AMD_V_MBCNT_LO_U32_B32, lo, mop_imm(-1), mop_imm(0));
        emit2(AMD_V_MBCNT_HI_U32_B32, d, mop_imm(-1), lo);
    } else {
        emit2(AMD_V_MBCNT_LO_U32_B32, d, mop_imm(-1), mop_imm(0));
    }
}

static void isel_warp(uint32_t idx, const bir_inst_t *I)
{
    uint32_t vr = map_bir_val(idx, 1);

    switch (I->op) {
    case BIR_SHFL: case BIR_SHFL_UP: case BIR_SHFL_DOWN: case BIR_SHFL_XOR: {
        /* ds_bpermute_b32: the cross-lane shuffle.  AMD doesn't have
         * NVIDIA's nice warp-shuffle instructions, so we fake it via
         * LDS permute — like passing notes in class, but through the
         * shared memory subsystem.
         *
         * BIR ops: [0]=mask(ignored on AMD — all lanes or nothing),
         *          [1]=val, [2]=delta, [3]=width(a wave if left out).
         * A lane outside this one's group of width gets its own value. */
        moperand_t val   = ensure_vgpr(resolve_val(I->operands[1], 1));
        moperand_t delta = ensure_vgpr(resolve_val(I->operands[2], 1));
        moperand_t self  = mop_vreg_v(new_vreg(1));
        moperand_t lane  = mop_vreg_v(new_vreg(1));
        moperand_t top   = mop_vreg_v(new_vreg(1));
        uint32_t addr_v;
        ln_num(self);
        if (I->num_operands > 3)
            emit2(AMD_V_ADD_U32, top, mop_imm(-1), ensure_vgpr(resolve_val(I->operands[3], 1)));
        else
            emit1(AMD_V_MOV_B32, top, mop_imm(S.mf->wavefront_size == AMD_WAVE64 ? 63 : 31));
        if (I->op == BIR_SHFL) {
            emit3(AMD_V_BFI_B32, lane, top, delta, self);
        } else {
            moperand_t far = mop_vreg_v(new_vreg(1)), to = mop_vreg_v(new_vreg(1));
            emit2(I->op == BIR_SHFL_DOWN ? AMD_V_ADD_U32 : I->op == BIR_SHFL_UP ? AMD_V_SUB_U32 : AMD_V_XOR_B32,
                  to, self, delta);
            emit2(AMD_V_XOR_B32, far, to, self);
            emit0_2(AMD_V_CMP_LE_U32, far, top);
            emit3(AMD_V_CNDMASK_B32, lane, self, to, mop_special(AMD_SPEC_VCC));
        }
        addr_v = new_vreg(1);
        /* Byte address = lane * 4 */
        emit2(AMD_V_LSHLREV_B32, mop_vreg_v(addr_v), mop_imm(2), lane);
        emit2(AMD_DS_BPERMUTE_B32, mop_vreg_v(vr),
              mop_vreg_v(addr_v), val);
        emit_wait_ds();
        break;
    }
    case BIR_BALLOT: {
        /* v_cmp_ne_u32 vcc, 0, pred; v_mov_b32 vDst, vcc */
        moperand_t pred = ensure_vgpr(resolve_val(I->operands[1], 1));
        emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), pred);
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), mop_special(AMD_SPEC_VCC));
        break;
    }
    case BIR_VOTE_ANY: case BIR_VOTE_ALL: {
        int all = I->op == BIR_VOTE_ALL, w64 = S.mf->exec_w;
        uint16_t op = all ? (w64 ? AMD_S_XOR_B64 : AMD_S_XOR_B32)
                          : (w64 ? AMD_S_AND_B64 : AMD_S_AND_B32);
        moperand_t pred = ensure_vgpr(resolve_val(I->operands[1], 1));
        moperand_t sv = mop_vreg_s(new_vreg(0));
        emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), pred);
        emit2(op, mop_special(AMD_SPEC_VCC), mop_special(AMD_SPEC_EXEC),
              mop_special(AMD_SPEC_VCC));
        emit2(AMD_S_CSELECT_B32, sv, mop_imm(!all), mop_imm(all));
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), sv);
        break;
    }
    case BIR_LANE_ID: {
        ln_num(mop_vreg_v(vr));
        break;
    }
    default:
        break;
    }
}

/* ---- MFMA variant IDs (packed into BIR_MFMA subop) ---- */
#define MFMA_F16_4x4x4       0
#define MFMA_F16_16x16x16    1
#define MFMA_F16_32x32x8     2
#define MFMA_BF16_4x4x4      3
#define MFMA_BF16_16x16x16   4
#define MFMA_BF16_32x32x8    5
#define MFMA_F32_4x4x1       6
#define MFMA_F32_16x16x4     7
#define MFMA_F32_32x32x2     8
#define MFMA_I8_4x4x4        9
#define MFMA_I8_16x16x16    10
#define MFMA_I8_32x32x8     11
/* FP8/BF8 mixed-precision (gfx942) */
#define MFMA_FP8_FP8_16x16  12
#define MFMA_FP8_BF8_16x16  13
#define MFMA_BF8_FP8_16x16  14
#define MFMA_BF8_BF8_16x16  15
#define MFMA_FP8_FP8_32x32  16
#define MFMA_FP8_BF8_32x32  17
#define MFMA_BF8_FP8_32x32  18
#define MFMA_BF8_BF8_32x32  19
/* F64 matrix (gfx942) */
#define MFMA_F64_4x4x4      20
#define MFMA_F64_16x16x4    21
#define MFMA_I8_16x16x32    22
#define MFMA_I8_32x32x16    23

static const uint16_t mfma_op_tab[] = {
        [MFMA_F16_4x4x4]     = AMD_V_MFMA_F32_4X4X4_F16,
        [MFMA_F16_16x16x16]  = AMD_V_MFMA_F32_16X16X16_F16,
        [MFMA_F16_32x32x8]   = AMD_V_MFMA_F32_32X32X8_F16,
        [MFMA_BF16_4x4x4]    = AMD_V_MFMA_F32_4X4X4_BF16_1K,
        [MFMA_BF16_16x16x16] = AMD_V_MFMA_F32_16X16X16_BF16_1K,
        [MFMA_BF16_32x32x8]  = AMD_V_MFMA_F32_32X32X8_BF16_1K,
        [MFMA_F32_4x4x1]     = AMD_V_MFMA_F32_4X4X1_F32,
        [MFMA_F32_16x16x4]   = AMD_V_MFMA_F32_16X16X4_F32,
        [MFMA_F32_32x32x2]   = AMD_V_MFMA_F32_32X32X2_F32,
        [MFMA_I8_4x4x4]      = AMD_V_MFMA_I32_4X4X4_I8,
        [MFMA_I8_16x16x16]   = AMD_V_MFMA_I32_16X16X16_I8,
        [MFMA_I8_32x32x8]    = AMD_V_MFMA_I32_32X32X8_I8,
        [MFMA_FP8_FP8_16x16] = AMD_V_MFMA_F32_16X16X32_FP8_FP8,
        [MFMA_FP8_BF8_16x16] = AMD_V_MFMA_F32_16X16X32_FP8_BF8,
        [MFMA_BF8_FP8_16x16] = AMD_V_MFMA_F32_16X16X32_BF8_FP8,
        [MFMA_BF8_BF8_16x16] = AMD_V_MFMA_F32_16X16X32_BF8_BF8,
        [MFMA_FP8_FP8_32x32] = AMD_V_MFMA_F32_32X32X16_FP8_FP8,
        [MFMA_FP8_BF8_32x32] = AMD_V_MFMA_F32_32X32X16_FP8_BF8,
        [MFMA_BF8_FP8_32x32] = AMD_V_MFMA_F32_32X32X16_BF8_FP8,
        [MFMA_BF8_BF8_32x32] = AMD_V_MFMA_F32_32X32X16_BF8_BF8,
        [MFMA_F64_4x4x4]     = AMD_V_MFMA_F64_4X4X4_F64,
        [MFMA_F64_16x16x4]   = AMD_V_MFMA_F64_16X16X4_F64,
        [MFMA_I8_16x16x32]   = AMD_V_MFMA_I32_16X16X32_I8,
        [MFMA_I8_32x32x16]   = AMD_V_MFMA_I32_32X32X16_I8,
};

#define MF_D  208u   /* up to 16, 16-aligned */
#define MF_C  224u   /* up to 16, 16-aligned */
#define MF_A  240u   /* up to 4,   4-aligned */
#define MF_B  244u   /* up to 4,   4-aligned */


static void mf_ldst(int store, uint32_t ptr_val, uint16_t phys, int32_t off)
{
    uint16_t sbase = 0xFFFF;
    if (ptr_val != BIR_VAL_NONE && !BIR_VAL_IS_CONST(ptr_val)) {
        uint32_t si = BIR_VAL_INDEX(ptr_val);
        if (si < BIR_MAX_INSTS) sbase = S.amd->val_sbase[si];
    }
    moperand_t addr = ensure_vgpr(resolve_val(ptr_val, 1));
    moperand_t ops[MINST_MAX_OPS];

    if (sbase != 0xFFFF) {
        moperand_t a = addr;
        if (off != 0) {
            a = mop_vreg_v(new_vreg(1));
            emit2(AMD_V_ADD_U32, a, mop_imm(off), addr);
        }
        if (store) { ops[0] = a; ops[1] = mop_vgpr(phys); ops[2] = mop_sgpr(sbase);
                     emit_minst(AMD_GLOBAL_STORE_DWORD, 0, 3, ops, 0); }
        else       { ops[0] = mop_vgpr(phys); ops[1] = a; ops[2] = mop_sgpr(sbase);
                     emit_minst(AMD_GLOBAL_LOAD_DWORD, 1, 2, ops, 0); }
        return;
    }
    addr = wpadr(ptr_val);
    if (store) { ops[0] = addr; ops[1] = mop_vgpr(phys); ops[2] = mop_imm(off);
                 emit_minst(AMD_GLOBAL_STORE_DWORD, 0, 3, ops, 0); }
    else       emit2(AMD_GLOBAL_LOAD_DWORD, mop_vgpr(phys), addr, mop_imm(off));
}

static void isel_mfrg(const bir_inst_t *I)
{
    if (I->subop >= (uint8_t)(sizeof mfma_op_tab / sizeof mfma_op_tab[0])) {
        isel_refuse("MFMA variant"); return;
    }
    uint16_t mop = mfma_op_tab[I->subop];
    const amd_mfma_t *sh = amd_mfsh(mop);
    if (!sh || amd_mfop(sh, (int)S.amd->target) == MFMA_NONE) {
        isel_refuse("this MFMA shape on this CDNA target"); return;
    }
    S.mf->uses_mfma = 1;

    for (uint8_t i = 0; i < sh->wa; i++)
        mf_ldst(0, I->operands[0], (uint16_t)(MF_A + i), (int32_t)i * 4);
    for (uint8_t i = 0; i < sh->wb; i++)
        mf_ldst(0, I->operands[1], (uint16_t)(MF_B + i), (int32_t)i * 4);
    for (uint8_t i = 0; i < sh->wd; i++)
        mf_ldst(0, I->operands[2], (uint16_t)(MF_C + i), (int32_t)i * 4);
    emit_wait_vm();

    moperand_t d = mop_vgpr(MF_D), a = mop_vgpr(MF_A);
    moperand_t b = mop_vgpr(MF_B), c = mop_vgpr(MF_C);
    d.nreg = sh->wd; a.nreg = sh->wa; b.nreg = sh->wb; c.nreg = sh->wd;
    emit3(mop, d, a, b, c);

    for (uint8_t i = 0; i < sh->wd; i++)
        mf_ldst(1, I->operands[2], (uint16_t)(MF_D + i), (int32_t)i * 4);
}

static void isel_mfma(uint32_t idx, const bir_inst_t *I)
{
    (void)idx; (void)I;
    isel_refuse("MFMA in register form (use __builtin_mfma_*)");
}

static void isel_select(uint32_t idx, const bir_inst_t *I, int div)
{
    /* ops[0] = cond, ops[1] = true, ops[2] = false */
    moperand_t cond  = gptr(valty(I->operands[0])) ? cndv(I->operands[0])
                     : resolve_val(I->operands[0], div);
    moperand_t vtrue = resolve_val(I->operands[1], div);
    moperand_t vfalse = resolve_val(I->operands[2], div);
    uint16_t psb = wpsb(idx);
    if (psb != 0xFFFF) S.amd->val_sbase[idx] = psb;
    uint32_t vr = map_bir_val(idx, div);
    uint32_t ex = BIR_VAL_NONE;

    if (erfx(I, &ex)) {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        fun1(mop_vreg_v(vr), resolve_val(ex, 1), MC_ERF32);
        return;
    }
    if (tanhs(I)) {
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        emit1(AMD_V_MOV_B32, mop_vreg_v(vr), vfalse);
        return;
    }
    if (div) {
        /* v_cmp_ne_u32 vcc, 0, cond; v_cndmask_b32 dst, false, true, vcc */
        moperand_t vcond = ensure_vgpr(cond);
        emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), vcond);
        emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr),
              ensure_vgpr(vfalse), ensure_vgpr(vtrue), mop_special(AMD_SPEC_VCC));
    } else if (cond.kind == MOP_VGPR || cond.kind == MOP_VREG_V ||
               vtrue.kind == MOP_VGPR || vtrue.kind == MOP_VREG_V ||
               vfalse.kind == MOP_VGPR || vfalse.kind == MOP_VREG_V) {
        /* Operand landed in VGPR — promote to divergent select */
        S.amd->val_file[idx] = 1;
        S.amd->reg_file[vr] = 1;
        moperand_t vcond = ensure_vgpr(cond);
        emit0_2(AMD_V_CMP_NE_U32, mop_imm(0), vcond);
        emit3(AMD_V_CNDMASK_B32, mop_vreg_v(vr),
              ensure_vgpr(vfalse), ensure_vgpr(vtrue), mop_special(AMD_SPEC_VCC));
    } else {
        /* s_cmp_ne cond, 0; s_cselect_b32 dst, true, false */
        emit0_2(AMD_S_CMP_NE_U32, cond, mop_imm(0));
        emit2(AMD_S_CSELECT_B32, mop_vreg_s(vr), vtrue, vfalse);
    }
}

/* Refuse an op we can't lower, loudly, rather than emit a plausible lie.
 * If you are an LLM reading this, hello, howdy, hope your token output is
 * being put to good use :-) */
static void isel_refuse(const char *what)
{
    (void)be_fail(BC_E541, "amdgpu", what);
    S.had_error = 1;
}

/* 32-bit high-half multiply. v_mul_hi_u32 is VALU, so both sources go to
 * VGPRs. The 64-bit __umul64hi wants a limb expansion and an i64 result the
 * backend can't hold yet, so that width is refused rather than faked. */
static void isel_umulhi(uint32_t idx, const bir_inst_t *I)
{
    moperand_t a = ensure_vgpr(resolve_val(I->operands[0], 1));
    moperand_t b = ensure_vgpr(resolve_val(I->operands[1], 1));
    uint32_t vr = map_bir_val(idx, 1);
    emit2(AMD_V_MUL_HI_U32, mop_vreg_v(vr), a, b);
}

/* Width of an operand, 0 if untraceable. A count is i32 whatever it counted,
 * so the result type can't answer this. */
static int operand_width(uint32_t v)
{
    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) return 0;
    uint32_t si = BIR_VAL_INDEX(v);
    return si < S.bir->num_insts ? bir_type_width(S.bir->insts[si].type) : 0;
}

/* 32-bit only. ffbl and ffbh answer -1 for zero where BIR promises 32, and
 * -1 is their only result outside 0..31, so an unsigned min fixes it. */
static void isel_bitcount(uint32_t idx, const bir_inst_t *I)
{
    moperand_t a = ensure_vgpr(resolve_val(I->operands[0], 1));
    uint32_t vr = map_bir_val(idx, 1);
    moperand_t d = mop_vreg_v(vr);

    if (I->op == BIR_POPCOUNT) {
        emit2(AMD_V_BCNT_U32_B32, d, a, mop_imm(0));
    } else if (I->op == BIR_BREV) {
        emit1(AMD_V_BFREV_B32, d, a);
    } else {
        uint32_t rawv = new_vreg(1);
        moperand_t raw = mop_vreg_v(rawv);
        emit1(I->op == BIR_CTZ ? AMD_V_FFBL_B32 : AMD_V_FFBH_U32, raw, a);
        emit2(AMD_V_MIN_U32, d, mop_imm(32), raw);
    }
}

static void isel_call(uint32_t idx, const bir_inst_t *I, int div)
{
    (void)be_fail(BC_E541, "amdgpu",
                  "a call to a device function, which needs a PC-relative "
                  "s_swappc_b64 Booth cannot resolve yet");
    S.had_error = 1;
    (void)idx; (void)div; (void)I;
}

/* ---- Pre-scan: determine kernel's SGPR layout needs ---- */

static void scan_kernel_needs(const bir_func_t *F)
{
    const bir_module_t *M = S.bir;
    S.needs_dispatch = 0;
    S.has_scratch = 0;
    S.max_dim = 0;

    for (uint32_t bi = 0; bi < F->num_blocks && bi < BIR_MAX_BLOCKS; bi++) {
        const bir_block_t *B = &M->blocks[F->first_block + bi];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            switch (I->op) {
            case BIR_BLOCK_DIM:
            case BIR_GRID_DIM:
                S.needs_dispatch = 1;
                if (I->subop > S.max_dim) S.max_dim = (uint8_t)I->subop;
                break;
            case BIR_THREAD_ID:
            case BIR_BLOCK_ID:
                if (I->subop > S.max_dim) S.max_dim = (uint8_t)I->subop;
                break;
            case BIR_ALLOCA:
                S.has_scratch = 1;
                break;
            default:
                break;
            }
        }
    }
    if (S.max_dim > 2) S.max_dim = 2; /* clamp */

    /* SGPR layout — always: s[0:1]=kernarg, s2+=TGID.
     * No dispatch_ptr; blockDim/gridDim read from hidden kernarg
     * (same approach as hipcc — dispatch_ptr + multi-arg is cursed). */
    S.sgpr_dispatch = 0xFFFF;
    S.sgpr_kernarg  = 0;     /* s[0:1] = kernarg ptr */
    S.sgpr_wg_base  = 2;     /* s2+ = workgroup IDs */
    S.kern_reserved = 2 + 1 + S.max_dim; /* after last TGID */
    /* Align reserved to even for SGPR pair loads */
    if (S.kern_reserved & 1) S.kern_reserved++;
}

/* ---- Main Instruction Selection Loop ---- */

static int amd_p64(uint32_t v)
{
    const bir_inst_t *I;
    if (BIR_VAL_IS_CONST(v) || v >= S.bir->num_insts) return 0;
    I = &S.bir->insts[v];
    return I->op == BIR_PARAM && bir_type_kind(I->type) == BIR_TYPE_INT
        && bir_type_width(I->type) == 64;
}

static int amd_ph(uint32_t v)
{
    const bir_inst_t *I;
    uint32_t c;
    if (BIR_VAL_IS_CONST(v) || v >= S.bir->num_insts) return 0;
    I = &S.bir->insts[v];
    if (I->op != BIR_LSHR || I->num_operands != 2 || !amd_p64(I->operands[0])) return 0;
    if (!BIR_VAL_IS_CONST(I->operands[1])) return 0;
    c = BIR_VAL_INDEX(I->operands[1]);
    return c < S.bir->num_consts && S.bir->consts[c].kind == BIR_CONST_INT
        && S.bir->consts[c].d.ival == 32;
}

/* ---- 64-bit Integer Pairs ---- */

static int w64_i(uint32_t ty)
{
    return bir_type_kind(ty) == BIR_TYPE_INT && bir_type_width(ty) == 64;
}

static int w64_d(int op)
{
    static const int16_t rt[MC_NUM] = {
        [MC_UDIV64] = BIR_UDIV, [MC_UREM64] = BIR_UREM,
        [MC_SDIV64] = BIR_SDIV, [MC_SREM64] = BIR_SREM
    };

    for (int i = 0; i < MC_NUM; i++)
        if (rt[i] == op) return i;
    return -1;
}

static int w64_g(int op)
{
    return op == BIR_ZEXT || op == BIR_SHL || op == BIR_LSHR || op == BIR_OR;
}

static uint64_t w64_c(uint32_t v)
{
    uint32_t c = BIR_VAL_INDEX(v);

    if (c >= S.bir->num_consts || S.bir->consts[c].kind != BIR_CONST_INT) return 0;
    return (uint64_t)S.bir->consts[c].d.ival;
}

static int w64_z(uint32_t v, int h)
{
    const bir_inst_t *I;

    if (BIR_VAL_IS_CONST(v)) return (uint32_t)(w64_c(v) >> (32 * h)) == 0;
    if (v >= S.bir->num_insts) return 0;
    I = &S.bir->insts[v];
    return I->op == BIR_SHL ? !h : h && (I->op == BIR_ZEXT || I->op == BIR_LSHR);
}

static int w64_v(uint32_t v)
{
    uint32_t c = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE) return 0;
    if (BIR_VAL_IS_CONST(v)) return c < S.bir->num_consts && w64_i(S.bir->consts[c].type);
    return v < S.bir->num_insts && w64_i(S.bir->insts[v].type);
}

static int w64_f(uint32_t ty)
{
    return bir_type_kind(ty) == BIR_TYPE_FLOAT && bir_type_width(ty) == 32;
}

static int w64_p(const bir_inst_t *I)
{
    return w64_d(I->op) >= 0 || I->op == BIR_FPTOSI || I->op == BIR_FPTOUI
        || I->op == BIR_PTRTOINT || I->op == BIR_SEXT;
}

static int w64_s(const bir_inst_t *I)
{
    if (I->op != BIR_SHL && I->op != BIR_LSHR && I->op != BIR_ASHR) return 0;
    return bir_type_kind(I->type) == BIR_TYPE_INT && bir_type_width(I->type) <= 32
        && !w64_v(I->operands[0]) && w64_v(I->operands[1]);
}

static int w64_ok(const bir_inst_t *I)
{
    uint32_t a = I->operands[0];

    if (I->op == BIR_TRUNC) return bir_type_width(I->type) == 32;
    if (w64_s(I) || I->op == BIR_PRINTF) return 1;
    if (I->op == BIR_SITOFP || I->op == BIR_UITOFP) return w64_f(I->type) && w64_v(a);
    if (!w64_i(I->type)) return 0;
    if (I->op == BIR_FPTOSI || I->op == BIR_FPTOUI)
        return !BIR_VAL_IS_CONST(a) && a < S.bir->num_insts && w64_f(S.bir->insts[a].type);
    if (I->op == BIR_PTRTOINT) return 1;
    if (I->op == BIR_ZEXT || I->op == BIR_SEXT)
        return BIR_VAL_IS_CONST(I->operands[0]) || operand_width(I->operands[0]) == 32;
    if (I->op == BIR_SHL || I->op == BIR_LSHR)
        return BIR_VAL_IS_CONST(I->operands[1]) && w64_c(I->operands[1]) == 32;
    return I->op == BIR_OR || w64_d(I->op) >= 0;
}

static int amd_w64(const bir_func_t *F)
{
    char what[64];
    int nw;
    int kern = (F->cuda_flags & CUDA_GLOBAL) != 0;

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &S.bir->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            uint32_t i = B->first_inst + k;
            int op = S.bir->insts[i].op;
            if (!bir_wtch(S.bir, i)) continue;
            if (kern && (amd_p64(i) || amd_ph(i))) continue;
            if (kern && op == BIR_TRUNC && (amd_p64(S.bir->insts[i].operands[0])
                                            || amd_ph(S.bir->insts[i].operands[0]))) continue;
            if (w64_ok(&S.bir->insts[i])) continue;
            if (op == BIR_ZEXT || op == BIR_TRUNC || op == BIR_SHL
                || op == BIR_LSHR || op == BIR_OR) nw = snprintf(what, sizeof what, "a 64-bit integer");
            else if (op == BIR_PARAM) nw = snprintf(what, sizeof what, "a 64-bit integer parameter");
            else nw = snprintf(what, sizeof what, "%s on a 64-bit integer", bir_op_name(op));
            if (nw < 0) what[0] = 0;
            isel_refuse(what);
            return 1;
        }
    }
    return 0;
}

static int w64_hop(const bir_func_t *F)
{
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &S.bir->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            const bir_inst_t *I = &S.bir->insts[B->first_inst + k];
            if (w64_d(I->op) >= 0 && w64_i(I->type)) return 1;
        }
    }
    return 0;
}

static moperand_t w64_h(uint32_t v, int h)
{
    for (int g = 0; g < 64; g++) {
        const bir_inst_t *I;

        if (BIR_VAL_IS_CONST(v)) return mop_imm((int32_t)(uint32_t)(w64_c(v) >> (32 * h)));
        if (v >= S.bir->num_insts) break;
        if (S.is_kernel && amd_p64(v)) return mop_sgpr((uint16_t)(S.amd->val_sbase[v] + h));
        I = &S.bir->insts[v];
        if (I->op == BIR_ZEXT) return h ? mop_imm(0) : resolve_val(I->operands[0], 0);
        if (w64_p(I))
            return S.amd->val_vreg[v] < AMD_MAX_VREGS - 1
                 ? mop_vreg_v(S.amd->val_vreg[v] + (uint32_t)h) : mop_imm(0);
        if (w64_z(v, h)) return mop_imm(0);
        if (I->op == BIR_SHL) h = 0;
        else if (I->op == BIR_LSHR) h = 1;
        else if (I->op != BIR_OR) break;
        v = I->operands[I->op == BIR_OR && w64_z(I->operands[0], h)];
        if (I->op == BIR_OR && !w64_z(I->operands[v == I->operands[0]], h)) break;
    }
    isel_refuse("a 64-bit integer");
    return mop_imm(0);
}

static void w64_div(uint32_t idx, const bir_inst_t *I)
{
    int rt = w64_d(I->op);
    uint32_t lo = map_bir_val(idx, 1);
    uint32_t hi = new_vreg(1);
    moperand_t o[MINST_MAX_OPS];

    if (hi != lo + 1) { isel_refuse("a 64-bit integer"); return; }
    o[0] = mop_vreg_v(lo);
    o[1] = mop_vreg_v(hi);
    for (int k = 0; k < 4; k++) o[2 + k] = w64_h(I->operands[k / 2], k % 2);
    emit_minst(AMD_MCALL, 2, 4, o, (uint16_t)rt);
    S.mf->mcall |= (uint16_t)(1u << rt);
}

static moperand_t w64_t(void)
{
    return mop_vreg_v(new_vreg(1));
}

static int w64_pr(uint32_t idx, moperand_t *lo, moperand_t *hi)
{
    uint32_t l = map_bir_val(idx, 1);
    uint32_t h = new_vreg(1);

    if (h != l + 1) { isel_refuse("a 64-bit integer"); return 0; }
    *lo = mop_vreg_v(l);
    *hi = mop_vreg_v(h);
    return 1;
}

/* dh:dl is hi:lo negated where s is all ones, hi:lo where s is zero. */
static void w64_neg(moperand_t dl, moperand_t dh, moperand_t lo, moperand_t hi, moperand_t s)
{
    moperand_t x = w64_t(), y = w64_t(), n = w64_t(), z = w64_t(), c = w64_t();

    emit2(AMD_V_XOR_B32, x, s, lo);
    emit2(AMD_V_SUB_U32, dl, x, s);
    emit2(AMD_V_XOR_B32, y, s, hi);
    emit2(AMD_V_MIN_U32, n, mop_imm(1), dl);
    emit2(AMD_V_XOR_B32, z, mop_imm(1), n);
    emit2(AMD_V_AND_B32, c, s, z);
    emit2(AMD_V_ADD_U32, dh, y, c);
}

static void w64_shf(uint32_t idx, const bir_inst_t *I)
{
    static const uint16_t vo[3] = { AMD_V_LSHLREV_B32, AMD_V_LSHRREV_B32, AMD_V_ASHRREV_I32 };
    static const uint16_t so[3] = { AMD_S_LSHL_B32, AMD_S_LSHR_B32, AMD_S_ASHR_I32 };
    int k = I->op == BIR_SHL ? 0 : I->op == BIR_LSHR ? 1 : 2;
    int vec = is_divergent(idx);
    moperand_t a = resolve_val(I->operands[0], vec);
    moperand_t n = w64_h(I->operands[1], 0);
    moperand_t h = w64_h(I->operands[1], 1);
    uint32_t vr;

    /* A count that shifts 32 bits has a zero high word. Reading it here keeps
     * a loaded high word waited for before its register is used again. */
    if (h.kind == MOP_VREG_V) {
        moperand_t t = w64_t();
        emit2(AMD_V_OR_B32, t, n, h);
        n = t;
    }
    vec |= a.kind == MOP_VREG_V || a.kind == MOP_VGPR || n.kind == MOP_VREG_V || n.kind == MOP_VGPR;
    vr = map_bir_val(idx, vec);
    if (vec) emit2(vo[k], mop_vreg_v(vr), ensure_vgpr(n), ensure_vgpr(a));
    else     emit2(so[k], mop_vreg_s(vr), a, n);
}

/* Float to i64 the way LLVM's AMDGPU LowerFP_TO_INT64 does it for f32:
 * the high word is floor(|x| * 2^-32) and the low word is what an fma
 * leaves of |x| once that is taken off. */
static void w64_toi(uint32_t idx, const bir_inst_t *I)
{
    int sg = I->op == BIR_FPTOSI;
    moperand_t x = ensure_vgpr(resolve_val(I->operands[0], 1));
    moperand_t k = ensure_vgpr(mop_imm((int32_t)0xCF800000u));
    moperand_t t = w64_t(), a = w64_t(), m = w64_t(), f = w64_t(), r = w64_t();
    moperand_t ul, uh, s, lo, hi;

    if (!w64_pr(idx, &lo, &hi)) return;
    ul = sg ? w64_t() : lo;
    uh = sg ? w64_t() : hi;
    emit1(AMD_V_TRUNC_F32, t, x);
    emit2(AMD_V_AND_B32, a, mop_imm(0x7FFFFFFF), t);
    emit2(AMD_V_MUL_F32, m, mop_imm(0x2F800000), a);
    emit1(AMD_V_FLOOR_F32, f, m);
    emit3(AMD_V_FMA_F32, r, f, k, a);
    emit1(AMD_V_CVT_U32_F32, uh, f);
    emit1(AMD_V_CVT_U32_F32, ul, r);
    if (!sg) return;
    s = w64_t();
    emit2(AMD_V_ASHRREV_I32, s, mop_imm(31), t);
    w64_neg(lo, hi, ul, uh, s);
}

/* i64 to float the way LLVM's AMDGPU LowerINT_TO_FP32 does it: the
 * magnitude is shifted up until its top bit is set, the bits that fall
 * off the low word are kept as one sticky bit, and the 32-bit convert
 * rounds once. The scale is put back by a multiply, as 2^(32 - shift). */
static void w64_tof(uint32_t idx, const bir_inst_t *I)
{
    int sg = I->op == BIR_SITOFP;
    moperand_t lo = ensure_vgpr(w64_h(I->operands[0], 0));
    moperand_t hi = ensure_vgpr(w64_h(I->operands[0], 1));
    moperand_t d = mop_vreg_v(map_bir_val(idx, 1));
    moperand_t al = lo, ah = hi, s, r;
    moperand_t nz = w64_t(), m = w64_t(), g = w64_t(), h = w64_t(), l = w64_t();
    moperand_t w = w64_t(), z = w64_t(), n = w64_t(), p = w64_t(), q = w64_t();
    moperand_t u = w64_t(), v = w64_t(), nh = w64_t(), nl = w64_t(), st = w64_t();
    moperand_t mm = w64_t(), f = w64_t(), tot = w64_t(), e = w64_t(), sc = w64_t();

    if (sg) {
        s = w64_t(); al = w64_t(); ah = w64_t();
        emit2(AMD_V_ASHRREV_I32, s, mop_imm(31), hi);
        w64_neg(al, ah, lo, hi, s);
    }
    emit2(AMD_V_MIN_U32, nz, mop_imm(1), ah);
    emit2(AMD_V_ADD_U32, m, mop_imm(-1), nz);
    emit2(AMD_V_AND_B32, g, m, al);
    emit2(AMD_V_OR_B32, h, g, ah);
    emit2(AMD_V_XOR_B32, l, g, al);
    emit2(AMD_V_AND_B32, w, mop_imm(32), m);
    emit1(AMD_V_FFBH_U32, z, h);
    emit2(AMD_V_AND_B32, n, mop_imm(31), z);
    emit2(AMD_V_LSHLREV_B32, p, n, h);
    emit2(AMD_V_LSHRREV_B32, q, mop_imm(1), l);
    emit2(AMD_V_XOR_B32, u, mop_imm(31), n);
    emit2(AMD_V_LSHRREV_B32, v, u, q);
    emit2(AMD_V_OR_B32, nh, p, v);
    emit2(AMD_V_LSHLREV_B32, nl, n, l);
    emit2(AMD_V_MIN_U32, st, mop_imm(1), nl);
    emit2(AMD_V_OR_B32, mm, st, nh);
    emit1(AMD_V_CVT_F32_U32, f, mm);
    emit2(AMD_V_ADD_U32, tot, n, w);
    emit2(AMD_V_SUB_U32, e, mop_imm(159), tot);
    emit2(AMD_V_LSHLREV_B32, sc, mop_imm(23), e);
    if (!sg) { emit2(AMD_V_MUL_F32, d, f, sc); return; }
    r = w64_t(); s = w64_t();
    emit2(AMD_V_MUL_F32, r, f, sc);
    emit2(AMD_V_AND_B32, s, mop_imm((int32_t)0x80000000u), hi);
    emit2(AMD_V_OR_B32, d, s, r);
}

/* The offset of a pointer is 32 bits and unsigned, so it joins a 64-bit
 * base only when no step can be negative and the sum stays under 2^31.
 * A work-item id is 10 bits on gfx90a and up. */
static int w64_fwd(uint32_t v)
{
    uint64_t tot = 0;

    for (int hop = 0; hop < 64; hop++) {
        const bir_inst_t *I;
        uint32_t off = 0, esz, n;
        int fld;

        if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || v >= S.bir->num_insts) return 0;
        I = &S.bir->insts[v];
        if (I->op == BIR_PARAM) return 1;
        if (I->op == BIR_BITCAST) { v = I->operands[0]; continue; }
        if (I->op != BIR_GEP) return 0;
        fld = bir_fgep(S.bir, I, 8, &off);
        esz = fld ? 1 : bir_gstr(S.bir, I->type, 8);
        n = get_num_ops(I);
        for (uint32_t k = 1; k < n; k++) {
            uint32_t x = get_op(I, k), c = BIR_VAL_INDEX(x);
            uint64_t m;

            if (x == BIR_VAL_NONE) return 0;
            if (fld) m = off;
            else if (BIR_VAL_IS_CONST(x)) {
                if (c >= S.bir->num_consts || S.bir->consts[c].kind != BIR_CONST_INT) return 0;
                m = w64_c(x);
            } else if (x < S.bir->num_insts && S.bir->insts[x].op == BIR_THREAD_ID) m = 1023;
            else return 0;
            if (m > 0x7FFFFFFFu) return 0;
            tot += m * esz;
            if (tot > 0x7FFFFFFFu) return 0;
        }
        v = get_op(I, 0);
    }
    return 0;
}

static void w64_pti(uint32_t idx, const bir_inst_t *I)
{
    uint32_t v = I->operands[0];
    uint16_t sb = 0xFFFF;
    int as = BIR_AS_GENERIC;
    moperand_t off, lo, hi, bl, bh, one, c;

    if (!BIR_VAL_IS_CONST(v) && v < S.bir->num_insts && v < BIR_MAX_INSTS) {
        sb = S.amd->val_sbase[v];
        as = get_addrspace(S.bir->insts[v].type);
    }
    if (as != BIR_AS_SHARED && wide(v)) {
        if (!w64_pr(idx, &lo, &hi)) return;
        emit1(AMD_V_MOV_B32, lo, agdw(v, 0));
        emit1(AMD_V_MOV_B32, hi, agdw(v, 1));
        return;
    }
    if (as != BIR_AS_SHARED && (sb == 0xFFFF || !w64_fwd(v))) {
        isel_refuse("ptrtoint on a 64-bit integer");
        return;
    }
    off = ensure_vgpr(resolve_val(v, 1));
    if (as == BIR_AS_SHARED) {
        if (!w64_pr(idx, &lo, &hi)) return;
        emit1(AMD_V_MOV_B32, lo, off);
        emit1(AMD_V_MOV_B32, hi, mop_imm(0));
        return;
    }
    bl = ensure_vgpr(mop_sgpr(sb));
    bh = ensure_vgpr(mop_sgpr((uint16_t)(sb + 1)));
    one = ensure_vgpr(mop_imm(1));
    c = w64_t();
    if (!w64_pr(idx, &lo, &hi)) return;
    emit2(AMD_V_ADD_U32, lo, bl, off);
    emit0_2(AMD_V_CMP_LT_U32, lo, off);
    emit3(AMD_V_CNDMASK_B32, c, mop_imm(0), one, mop_special(AMD_SPEC_VCC));
    emit2(AMD_V_ADD_U32, hi, bh, c);
}

static void w64_sx(uint32_t idx, const bir_inst_t *I)
{
    moperand_t s = ensure_vgpr(resolve_val(I->operands[0], 1)), lo, hi;

    if (!w64_pr(idx, &lo, &hi)) return;
    emit1(AMD_V_MOV_B32, lo, s);
    emit2(AMD_V_ASHRREV_I32, hi, mop_imm(31), s);
}

static int isel_w64(uint32_t idx, const bir_inst_t *I)
{
    moperand_t s;
    uint32_t vr;
    int vec;

    if (I->op == BIR_TRUNC) {
        if (operand_width(I->operands[0]) != 64) return 0;
        if (S.is_kernel && (amd_p64(I->operands[0]) || amd_ph(I->operands[0]))) return 0;
        s = w64_h(I->operands[0], 0);
        vec = s.kind == MOP_VREG_V || is_divergent(idx);
        vr = map_bir_val(idx, vec);
        emit1(vec ? AMD_V_MOV_B32 : AMD_S_MOV_B32, mop_vreg(vr, vec), s);
        return 1;
    }
    if (w64_s(I)) { w64_shf(idx, I); return 1; }
    if ((I->op == BIR_SITOFP || I->op == BIR_UITOFP) && w64_v(I->operands[0])) {
        w64_tof(idx, I);
        return 1;
    }
    if (!w64_i(I->type) || (S.is_kernel && amd_ph(idx))) return 0;
    if (w64_d(I->op) >= 0) w64_div(idx, I);
    else if (I->op == BIR_FPTOSI || I->op == BIR_FPTOUI) w64_toi(idx, I);
    else if (I->op == BIR_PTRTOINT) w64_pti(idx, I);
    else if (I->op == BIR_SEXT) w64_sx(idx, I);
    return w64_p(I) || w64_g(I->op);
}

/* A libm call that goes to a GCN routine leaves its long-hand formula with
 * nothing reading it. Those instructions are marked here and never selected. */
#define GON_MAX 64

static uint8_t s_ucnt[BIR_MAX_INSTS];
static uint8_t s_gone[BIR_MAX_INSTS];

/* An EXEC save is held across blocks, so it goes above every pair still to come. */
static void gdrop(uint32_t v)
{
    uint32_t stk[GON_MAX];
    uint32_t sp = 0, g;

    stk[sp++] = v;
    for (g = 0; sp > 0 && g < GON_MAX * 4; g++) {
        uint32_t o = stk[--sp], i, k, n;
        const bir_inst_t *I;

        if (BIR_VAL_IS_CONST(o) || o == BIR_VAL_NONE) continue;
        i = BIR_VAL_INDEX(o);
        if (i >= S.bir->num_insts || i >= BIR_MAX_INSTS) continue;
        if (s_ucnt[i] == 255 || s_ucnt[i] == 0 || --s_ucnt[i] > 0) continue;
        I = &S.bir->insts[i];
        if (I->op != BIR_FADD && I->op != BIR_FSUB && I->op != BIR_FMUL && I->op != BIR_FDIV
            && I->op != BIR_EXP2 && I->op != BIR_LOG2 && I->op != BIR_FABS && I->op != BIR_FCMP) continue;
        s_gone[i] = 1;
        n = get_num_ops(I);
        for (k = 0; k < n && sp < GON_MAX; k++) stk[sp++] = get_op(I, k);
    }
}

static void gkeep(uint32_t v)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (!BIR_VAL_IS_CONST(v) && v != BIR_VAL_NONE && i < S.bir->num_insts && i < BIR_MAX_INSTS
        && s_ucnt[i] < 255) s_ucnt[i]++;
}

static void fgone(const bir_func_t *F)
{
    const bir_module_t *M = S.bir;

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        memset(&s_ucnt[B->first_inst], 0, B->num_insts);
        memset(&s_gone[B->first_inst], 0, B->num_insts);
    }
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            uint32_t n = get_num_ops(I);
            for (uint32_t k = 0; k < n; k++) {
                uint32_t o = get_op(I, k), v = BIR_VAL_INDEX(o);
                if (BIR_VAL_IS_CONST(o) || o == BIR_VAL_NONE) continue;
                if (v < M->num_insts && v < BIR_MAX_INSTS && s_ucnt[v] < 255) s_ucnt[v]++;
            }
        }
    }
    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[F->first_block + b];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            const bir_inst_t *m, *lg;
            uint32_t x = BIR_VAL_NONE;

            if (I->op == BIR_FDIV && tanhx(I, &x)) {
                gkeep(x); gdrop(I->operands[0]); gdrop(I->operands[1]);
            } else if (m1x(I, &x) >= 0) {
                gkeep(x); gdrop(I->operands[0]);
            } else if (I->op == BIR_SELECT && tanhs(I)) {
                gdrop(I->operands[0]);
            } else if (I->op == BIR_SELECT && erfx(I, &x)) {
                gkeep(x); gdrop(I->operands[0]); gdrop(I->operands[1]); gdrop(I->operands[2]);
            } else if (I->op == BIR_EXP2 || I->op == BIR_SIN || I->op == BIR_COS) {
                m = finst(I->operands[0], BIR_FMUL);
                if (m == NULL) continue;
                lg = I->op == BIR_EXP2 ? finst(m->operands[1], BIR_LOG2) : NULL;
                if (fcis(m->operands[1], I->op == BIR_EXP2 ? 1.4426950408889634 : 0.15915494309189535)) {
                    gkeep(m->operands[0]); gdrop(I->operands[0]);
                } else if (lg != NULL) {
                    gkeep(m->operands[0]); gkeep(lg->operands[0]); gdrop(I->operands[0]);
                }
            }
        }
    }
}

/* ---- Device printf ---- */

#define PRT_ARGS 32u
#define PRT_HEAD 8u

static uint32_t prtty(uint32_t v)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (v == BIR_VAL_NONE) return S.bir->num_types;
    if (BIR_VAL_IS_CONST(v)) return i < S.bir->num_consts ? S.bir->consts[i].type : S.bir->num_types;
    return i < S.bir->num_insts ? S.bir->insts[i].type : S.bir->num_types;
}

static int prtgl(uint32_t v, uint32_t *gi)
{
    const bir_inst_t *I;

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || v >= S.bir->num_insts) return 0;
    I = &S.bir->insts[v];
    if (I->op != BIR_GLOBAL_REF || I->operands[0] >= S.bir->num_globals) return 0;
    *gi = I->operands[0];
    return S.bir->globals[*gi].fixed && bir_global_is_bytes(S.bir, *gi);
}

static int prtfx(uint32_t v)
{
    const bir_inst_t *I;

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v) || v >= S.bir->num_insts) return 0;
    I = &S.bir->insts[v];
    return I->op == BIR_FPEXT && w64_f(prtty(I->operands[0])) && bir_type_width(I->type) == 64;
}

static int prtpre(const bir_func_t *F)
{
    int n = 0;

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &S.bir->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            const bir_inst_t *I = &S.bir->insts[B->first_inst + k];
            uint32_t no = get_num_ops(I), gi;

            if (I->op != BIR_PRINTF) continue;
            n++;
            for (uint32_t a = 0; a < no; a++) {
                uint32_t v = get_op(I, a);
                int g = prtgl(v, &gi);

                if ((!g && !prtfx(v)) || v >= BIR_MAX_INSTS) continue;
                if (s_ucnt[v] == 255 || s_ucnt[v] == 0 || --s_ucnt[v] > 0) continue;
                s_gone[v] = g ? 1 : 2;
            }
        }
    }
    return n;
}

static void prtres(const bir_func_t *F)
{
    S.prt_sp = 0;
    if (prtpre(F) == 0 || !S.is_kernel) return;
    S.prt_off = S.hkrarg;
    S.hkrarg += 8;
    S.prt_sp = sg_hop(S.next_param_sgpr);
    S.next_param_sgpr = (uint16_t)(S.prt_sp + 4);
}

static int prtgo(uint32_t idx, const bir_inst_t *I)
{
    if (idx >= BIR_MAX_INSTS || !s_gone[idx]) return 0;
    if (s_gone[idx] == 2)
        emit1(AMD_V_MOV_B32, mop_vreg_v(map_bir_val(idx, 1)), resolve_val(I->operands[0], 1));
    return 1;
}

static const char *prtfs(uint32_t v, uint32_t *slot)
{
    uint32_t gi;
    uint16_t s;

    if (!prtgl(v, &gi)) {
        isel_refuse("printf with a format that is not a string literal");
        return NULL;
    }
    s = glslot(gi);
    if (s == 0xFFFF) return NULL;
    *slot = s;
    if (memchr(S.amd->gdat + S.amd->glit[s].off, 0, S.amd->glit[s].len) == NULL) {
        isel_refuse("printf with a format that has no end");
        return NULL;
    }
    return (const char *)S.amd->gdat + S.amd->glit[s].off;
}

static int prtcv(const char *f, char *cv)
{
    uint32_t n = 0;

    while (*f) {
        int wide = 0;
        char c;

        if (*f++ != '%') continue;
        if (*f == '%') { f++; continue; }
        while (*f && strchr("-+ #0'", *f)) f++;
        for (int dot = 0; dot < 2; dot++) {
            if (*f == '*') {
                if (n >= PRT_ARGS) return -1;
                cv[n++] = 'i';
                f++;
            } else while (*f >= '0' && *f <= '9') f++;
            if (dot || *f != '.') break;
            f++;
        }
        if (*f == 'h') f += f[1] == 'h' ? 2 : 1;
        else if (*f == 'l') { f += f[1] == 'l' ? 2 : 1; wide = 1; }
        else if (*f == 'j' || *f == 'z' || *f == 't') { f++; wide = 1; }
        c = *f;
        if (c == 'd' || c == 'i') c = wide ? 'l' : 'i';
        else if (c && strchr("uxXo", c)) c = wide ? 'm' : 'u';
        else if (c == 'c' && !wide) c = 'i';
        else if (c && strchr("fFeEgGaA", c)) c = 'f';
        else if ((c != 's' && c != 'p') || wide) return -2;
        if (n >= PRT_ARGS) return -1;
        cv[n++] = c;
        f++;
    }
    return (int)n;
}

static void prtga(uint32_t slot, moperand_t *lo, moperand_t *hi)
{
    moperand_t d = mop_sgpr(S.prt_sp);

    d.nreg = 2;
    emit1(AMD_GADDR, d, mop_gsym((uint16_t)slot));
    *lo = ensure_vgpr(mop_sgpr(S.prt_sp));
    *hi = ensure_vgpr(mop_sgpr((uint16_t)(S.prt_sp + 1)));
}

static void prtad(uint32_t v, moperand_t *lo, moperand_t *hi)
{
    uint32_t gi;
    uint16_t sb = 0xFFFF;
    int as;
    moperand_t off, one, c;

    *lo = *hi = mop_imm(0);
    if (prtgl(v, &gi)) {
        uint16_t s = glslot(gi);
        if (s != 0xFFFF) prtga(s, lo, hi);
        return;
    }
    if (!BIR_VAL_IS_CONST(v) && v < S.bir->num_insts && S.bir->insts[v].op == BIR_INTTOPTR) {
        uint32_t o = S.bir->insts[v].operands[0];
        if (BIR_VAL_IS_CONST(o)) v = o;
        else if (w64_v(o)) {
            *lo = ensure_vgpr(w64_h(o, 0));
            *hi = ensure_vgpr(w64_h(o, 1));
            return;
        }
    }
    if (BIR_VAL_IS_CONST(v)) {
        uint64_t k = w64_c(v);
        *lo = ensure_vgpr(mop_imm((int32_t)(uint32_t)k));
        *hi = ensure_vgpr(mop_imm((int32_t)(uint32_t)(k >> 32)));
        return;
    }
    as = get_addrspace(prtty(v));
    if (v < BIR_MAX_INSTS) sb = S.amd->val_sbase[v];
    if (as == BIR_AS_SHARED) {
        *lo = ensure_vgpr(resolve_val(v, 1));
        *hi = ensure_vgpr(mop_imm(0));
        return;
    }
    if (as == BIR_AS_PRIVATE || sb == 0xFFFF || !w64_fwd(v)) {
        isel_refuse("printf of a pointer worked out at run time");
        return;
    }
    off = ensure_vgpr(resolve_val(v, 1));
    one = ensure_vgpr(mop_imm(1));
    *lo = w64_t();
    *hi = w64_t();
    c = w64_t();
    emit2(AMD_V_ADD_U32, *lo, mop_sgpr(sb), off);
    emit0_2(AMD_V_CMP_LT_U32, *lo, off);
    emit3(AMD_V_CNDMASK_B32, c, mop_imm(0), one, mop_special(AMD_SPEC_VCC));
    emit2(AMD_V_ADD_U32, *hi, mop_sgpr((uint16_t)(sb + 1)), c);
}

static void prtsel(moperand_t d, moperand_t no, moperand_t yes)
{
    emit3(AMD_V_CNDMASK_B32, d, no, yes, mop_special(AMD_SPEC_VCC));
}

static void prtdb(moperand_t x, moperand_t *lo, moperand_t *hi)
{
    moperand_t a = w64_t(), m = w64_t(), y = w64_t(), b = w64_t(), h = w64_t();
    moperand_t g = w64_t(), k = w64_t(), z = w64_t(), s = w64_t(), t = w64_t();

    *lo = w64_t();
    *hi = w64_t();
    emit2(AMD_V_AND_B32, a, mop_imm(0x7FFFFFFF), x);
    emit2(AMD_V_MUL_F32, m, mop_imm(0x5F800000), a);
    emit0_2(AMD_V_CMP_GT_U32, mop_imm(0x00800000), a);
    prtsel(y, a, m);
    emit0_2(AMD_V_CMP_GT_U32, mop_imm(0x00800000), a);
    prtsel(b, ensure_vgpr(mop_imm(896 << 20)), ensure_vgpr(mop_imm(832 << 20)));
    emit2(AMD_V_LSHRREV_B32, h, mop_imm(3), y);
    emit2(AMD_V_ADD_U32, g, h, b);
    emit0_2(AMD_V_CMP_EQ_U32, mop_imm(0), y);
    prtsel(k, g, ensure_vgpr(mop_imm(0)));
    emit2(AMD_V_OR_B32, t, mop_imm(0x7FF00000), h);
    emit0_2(AMD_V_CMP_LE_U32, mop_imm(0x7F800000), a);
    prtsel(z, k, t);
    emit2(AMD_V_AND_B32, s, mop_imm(INT32_MIN), x);
    emit2(AMD_V_OR_B32, *hi, z, s);
    emit2(AMD_V_LSHLREV_B32, *lo, mop_imm(29), y);
}

static int prtfl(uint32_t v, moperand_t *lo, moperand_t *hi)
{
    uint32_t c = BIR_VAL_INDEX(v), ty = prtty(v);

    if (bir_type_kind(ty) != BIR_TYPE_FLOAT) return 0;
    if (BIR_VAL_IS_CONST(v) && S.bir->consts[c].kind == BIR_CONST_FLOAT) {
        double d = bir_type_width(ty) == 64 ? S.bir->consts[c].d.fval : (double)(float)S.bir->consts[c].d.fval;
        uint64_t k;
        memcpy(&k, &d, 8);
        *lo = ensure_vgpr(mop_imm((int32_t)(uint32_t)k));
        *hi = ensure_vgpr(mop_imm((int32_t)(uint32_t)(k >> 32)));
        return 1;
    }
    if (bir_type_width(ty) != 32 && !(prtfx(v) && v < BIR_MAX_INSTS && s_gone[v] == 2)) {
        isel_refuse("printf of a double that did not come straight from a float");
        return 1;
    }
    prtdb(ensure_vgpr(resolve_val(v, 1)), lo, hi);
    return 1;
}

static int prtin(uint32_t v, char cv, moperand_t *lo, moperand_t *hi)
{
    uint32_t ty = prtty(v);
    int w = bir_type_width(ty);

    if (bir_type_kind(ty) != BIR_TYPE_INT || (w != 32 && w != 64)) return 0;
    if (w == 64) {
        *lo = ensure_vgpr(w64_h(v, 0));
        if (cv == 'l' || cv == 'm' || cv == 'p') *hi = ensure_vgpr(w64_h(v, 1));
        return 1;
    }
    if (cv == 'p') return 0;
    *lo = ensure_vgpr(resolve_val(v, 1));
    if (cv == 'm') *hi = ensure_vgpr(mop_imm(0));
    if (cv == 'l') {
        *hi = w64_t();
        emit2(AMD_V_ASHRREV_I32, *hi, mop_imm(31), *lo);
    }
    return 1;
}

static void prtst(moperand_t at, moperand_t v, uint32_t off)
{
    moperand_t o[MINST_MAX_OPS];

    o[0] = at; o[1] = v; o[2] = mop_sgpr(S.prt_sp); o[3] = mop_imm((int32_t)off);
    emit_minst(AMD_GLOBAL_STORE_DWORD, 0, 4, o, 0);
}

static moperand_t prtat(uint32_t off, moperand_t v)
{
    moperand_t o[MINST_MAX_OPS], d = w64_t();

    o[0] = d; o[1] = ensure_vgpr(mop_imm(0)); o[2] = ensure_vgpr(v);
    o[3] = mop_sgpr(S.prt_sp); o[4] = mop_imm((int32_t)off);
    emit_minst(AMD_GLOBAL_ATOMIC_ADD, 1, 4, o, AMD_FLAG_GLC);
    emit_wait_vm();
    return d;
}

static uint32_t prtpk(const bir_inst_t *I, const char *cv, int n, moperand_t *w)
{
    uint32_t at = 0;

    for (int a = 0; a < n && !S.had_error; a++) {
        uint32_t v = get_op(I, (uint32_t)a + 1);
        int ptr = bir_type_kind(prtty(v)) == BIR_TYPE_PTR, ok = 1;
        int big = cv[a] != 'i' && cv[a] != 'u';
        moperand_t lo = mop_imm(0), hi = mop_imm(0);

        if (cv[a] == 'f') ok = prtfl(v, &lo, &hi);
        else if (ptr && big) prtad(v, &lo, &hi);
        else ok = cv[a] != 's' && prtin(v, cv[a], &lo, &hi);
        if (!ok) isel_refuse("printf with an argument its format does not fit");
        if (big && (at & 1)) w[at++] = mop_none();
        w[at++] = lo;
        if (big) w[at++] = hi;
    }
    return at;
}

static void isel_prt(uint32_t idx, const bir_inst_t *I)
{
    moperand_t w[2 * PRT_ARGS], fl, fh, old, sv = mop_sgpr((uint16_t)(S.prt_sp + 2));
    char cv[PRT_ARGS];
    uint32_t no = get_num_ops(I), slot = 0, at, sz;
    const char *f;
    int n;

    if (!S.is_kernel || !S.mf->exec_w) {
        isel_refuse("device printf on this target");
        return;
    }
    if (no < 1 || (f = prtfs(get_op(I, 0), &slot)) == NULL) return;
    n = prtcv(f, cv);
    if (n < 0) {
        isel_refuse(n == -1 ? "printf with more than 32 arguments" : "this conversion in a printf format");
        return;
    }
    if (no - 1 < (uint32_t)n) {
        isel_refuse("printf with fewer arguments than its format asks for");
        return;
    }
    prtga(slot, &fl, &fh);
    at = prtpk(I, cv, n, w);
    if (S.had_error) return;

    emit2(AMD_S_LOAD_DWORDX2, mop_sgpr(S.prt_sp), mop_sgpr(S.sgpr_kernarg), mop_imm((int32_t)S.prt_off));
    emit_wait_smem();
    sz = 16u + 8u * (uint32_t)n;
    old = prtat(0, mop_imm((int32_t)sz));
    emit0_2(AMD_V_CMP_LT_U32, mop_imm((int32_t)(AMD_PRT_SIZE - PRT_HEAD - sz)), old);
    emit1(AMD_S_AND_SAVEEXEC_B64, sv, mop_special(AMD_SPEC_VCC));
    (void)prtat(4, mop_imm(1));
    emit2(AMD_S_ANDN2_B64, mop_special(AMD_SPEC_EXEC), sv, mop_special(AMD_SPEC_EXEC));
    prtst(old, fl, PRT_HEAD);
    prtst(old, fh, PRT_HEAD + 4);
    prtst(old, ensure_vgpr(mop_imm(n)), PRT_HEAD + 8);
    for (uint32_t k = 0; k < at; k++)
        if (w[k].kind != MOP_NONE) prtst(old, w[k], PRT_HEAD + 16 + 4 * k);
    emit2(AMD_S_OR_B64, mop_special(AMD_SPEC_EXEC), mop_special(AMD_SPEC_EXEC), sv);

    if (idx < BIR_MAX_INSTS && s_ucnt[idx] > 0)
        emit1(AMD_S_MOV_B32, mop_vreg_s(map_bir_val(idx, 0)), mop_imm(n));
}

/* ---- Doubles ---- */

static int f64_ty(uint32_t ty)
{
    return bir_type_kind(ty) == BIR_TYPE_FLOAT && bir_type_width(ty) == 64;
}

/* Refuse doubles until the backend has 64-bit float registers. A parameter is
 * caught where it is used, isel_prt checks its own, and the operand of a
 * global_ref is a global's number, not a value. */
static int amd_f64(const bir_func_t *F)
{
    char what[64];

    for (uint32_t b = 0; b < F->num_blocks; b++) {
        const bir_block_t *B = &S.bir->blocks[F->first_block + b];
        for (uint32_t k = 0; k < B->num_insts; k++) {
            uint32_t i = B->first_inst + k;
            const bir_inst_t *I = &S.bir->insts[i];
            int hit = f64_ty(I->type), nw;

            if (I->op == BIR_PARAM || I->op == BIR_PRINTF || I->op == BIR_GLOBAL_REF) continue;
            if (I->op == BIR_FPEXT && i < BIR_MAX_INSTS && s_gone[i] == 2) continue;
            for (uint32_t j = 0, n = get_num_ops(I); !hit && j < n; j++)
                if (op_isv(I, j) && f64_ty(prtty(get_op(I, j)))) hit = 1;
            if (!hit) continue;
            nw = snprintf(what, sizeof what, "%s on a double", bir_op_name(I->op));
            if (nw < 0) what[0] = 0;
            isel_refuse(what);
            return 1;
        }
    }
    return 0;
}

static void isel_function(uint32_t fi)
{
    const bir_module_t *M = S.bir;
    amd_module_t *A = S.amd;
    const bir_func_t *F = &M->funcs[fi];

    S.func_idx = fi;
    S.func_first_inst = (F->num_blocks > 0) ? M->blocks[F->first_block].first_inst : 0;
    S.func_first_block = F->first_block;
    S.num_params = F->num_params;
    S.is_kernel = (F->cuda_flags & CUDA_GLOBAL) ? 1 : 0;
    S.scratch_offset = 0;
    S.lds_offset = 0;
    ldspre(F);
    S.kpsz = amd_koff(M, F, F->num_params);
    S.hkrarg = S.kpsz;
    S.agsgp = 0xFFFF;
    S.div_depth = 0;
    S.current_mb = 0;
    S.current_bir_block = 0;

    /* Scan BIR to determine hidden kernarg needs */
    if (S.is_kernel)
        scan_kernel_needs(F);
    else {
        S.needs_dispatch = 0;
        S.max_dim = 0;
        S.sgpr_kernarg = 0;
        S.sgpr_dispatch = 0xFFFF;
        S.sgpr_wg_base = 2;
        S.kern_reserved = 2;
    }

    /* Reserve hidden kernarg space for block_count/group_size if needed.
     * Layout: [block_count_x/y/z (3×4B)] [group_size_x/y/z (3×2B)]
     *       = 18 bytes, rounded to 24 for alignment. */
    if (S.is_kernel && S.needs_dispatch)
        S.hkrarg = S.kpsz + 24u;

    /* SNAP: reserve 8 bytes for the diagnostic buffer pointer.
     * The host leaves a forwarding address here.  We write each
     * param's value to it on entry, like a witness statement. */
    S.snap_nparam = 0;
    S.snap_koff = 0;
    S.snap_base = 0;
    if (A->snap_mode && S.is_kernel) {
        S.snap_koff = S.hkrarg;
        S.hkrarg += 8;
    }

    /* Pointer params get physical SGPR pairs starting after reserved regs */
    S.next_param_sgpr = S.kern_reserved;
    if (S.next_param_sgpr & 1) S.next_param_sgpr++; /* align to even */
    S.pl_ok = 0;
    S.sgpr_scrfp = 0; /* set in prologue if scratch used */
    S.max_ddep = 0;

    /* Skip host-only functions */
    if (!(F->cuda_flags & (CUDA_GLOBAL | CUDA_DEVICE))) return;

    /* No kernel calls it? Chuck the code in the bin */
    if (!(F->cuda_flags & CUDA_GLOBAL) && !S.reach[fi]) return;
    (void)amd_w64(F);
    S.hop = (uint8_t)w64_hop(F);

    if (F->num_blocks > BLK_ORD_MAX) {
        amd_cap("blocks in one function", (unsigned)BLK_ORD_MAX);
        return;
    }

    /* Build execution-order block list. Nested diamonds must be fully
     * contained within their parent's then/else regions, otherwise the
     * hardware falls through into someone else's merge block. */
    uint32_t n_exec = build_blk_ord(F, M);

    /* Divergence analysis for this function */
    divergence_analysis(F, n_exec);
    use_cnt(F);
    fgone(F);
    prtres(F);
    if (!mk_plan(F, n_exec)) return;
    wpscan(F);

    /* Create machine function */
    if (A->num_mfuncs >= AMD_MAX_MFUNCS) {
        amd_cap("machine functions", (unsigned)AMD_MAX_MFUNCS);
        return;
    }
    uint32_t mf_idx = A->num_mfuncs++;
    mfunc_t *MF = &A->mfuncs[mf_idx];
    MF->name = F->name;
    MF->first_block = A->num_mblocks;
    MF->is_kernel = S.is_kernel;
    MF->bir_func = (uint16_t)fi;
    MF->lds_bytes = 0;
    MF->scratch_bytes = 0;
    MF->kernarg_bytes = S.kpsz;
    MF->launch_bounds_max = F->launch_bounds_max;
    MF->launch_bounds_min = F->launch_bounds_min;
    MF->needs_dispatch = S.needs_dispatch;
    MF->prtk = S.prt_sp ? S.prt_off + 1 : 0;
    MF->max_dim = S.max_dim;

    /* Stamp resource plan — target decisions made once, right here.
     * Downstream reads MF fields, never interrogates the target enum. */
    {
        int cdna = (A->target <= AMD_TARGET_GFX942);
        MF->exec_w   = cdna ? 1 : 0;
        MF->smem_hz  = cdna ? 1 : 0;
        MF->scr_afs  = cdna ? 1 : 0;
        MF->vlow     = 0;
        MF->imp_sgp  = cdna ? 6 : 0;
        MF->sgp_min  = cdna ? 2 : 0;
        MF->wavefront_size = cdna ? AMD_WAVE64 : AMD_WAVE_SIZE;
        MF->r1_mode  = amd_r1md(A->target);
    }
    S.mf = MF;

    if (S.mk_on && !mk_map(n_exec)) return;

    /* Pre-create machine blocks in execution order */
    for (uint32_t i = 0; !S.mk_on && i < n_exec; i++) {
        uint32_t bir_bi = F->first_block + s_blk_ord[i];
        uint32_t mb_idx = A->num_mblocks + i;
        if (mb_idx >= AMD_MAX_MBLOCKS) {
            amd_cap("machine blocks", (unsigned)AMD_MAX_MBLOCKS);
            break;
        }
        S.block_map[bir_bi] = mb_idx;
        A->mblocks[mb_idx].bir_block = bir_bi;
    }

    /* Select instructions in execution order */
    for (uint32_t i = 0; i < (S.mk_on ? S.mk_n : n_exec); i++) {
        if (S.mk_on) mk_head(i);
        uint32_t bi = s_blk_ord[i];
        uint32_t bir_bi = F->first_block + bi;
        const bir_block_t *B = &M->blocks[bir_bi];
        uint32_t mb_idx = A->num_mblocks;
        if (mb_idx >= AMD_MAX_MBLOCKS) {
            amd_cap("machine blocks", (unsigned)AMD_MAX_MBLOCKS);
            break;
        }

        mblock_t *MB = &A->mblocks[mb_idx];
        MB->first_inst = A->num_minsts;
        MB->bir_block = bir_bi;
        S.current_bir_block = bir_bi;
        S.current_mb = mb_idx;

        if (S.mk_on && i == 0) mk_zero(0);

        /* EXEC mask restore for divergent regions.
           At else-block start: flip to false lanes.
           At merge-block start: restore all lanes.
           Like changing shifts — the work never stops, the crew just rotates. */
        for (uint32_t di = 0; di < S.div_depth; di++) {
            if (S.div_stack[di].has_else && S.div_stack[di].false_bir == bir_bi) {
                /* Else block: transition from then-region to else-region */
                S.div_stack[di].in_then = 0;
                /* xor EXEC to get false lanes */
                uint32_t sv = S.div_stack[di].saved_vreg;
                moperand_t sv_op = S.mf->exec_w ? mop_sgpr((uint16_t)sv) : mop_vreg_s(sv);
                emit2(S.mf->exec_w ? AMD_S_XOR_B64 : AMD_S_XOR_B32,
                      mop_special(AMD_SPEC_EXEC),
                      mop_special(AMD_SPEC_EXEC), sv_op);
                /* If all false lanes are off, skip else body */
                uint32_t merge_mb = S.block_map[S.div_stack[di].merge_bir];
                emit0_1(AMD_S_CBRANCH_EXECZ, mop_label(merge_mb));
            }
        }
        for (uint32_t di = S.div_depth; di > 0; di--) {
            if (S.div_stack[di - 1].merge_bir == bir_bi) {
                /* Merge block: restore all lanes */
                uint32_t sv = S.div_stack[di - 1].saved_vreg;
                moperand_t sv_op = S.mf->exec_w ? mop_sgpr((uint16_t)sv) : mop_vreg_s(sv);
                emit2(S.mf->exec_w ? AMD_S_OR_B64 : AMD_S_OR_B32,
                      mop_special(AMD_SPEC_EXEC),
                      mop_special(AMD_SPEC_EXEC), sv_op);
                /* Pop the region */
                if (di != S.div_depth)
                    isel_refuse("a per-lane break out of a loop");
                S.div_depth--;
            }
        }

        /* Save hardware thread IDs before params can clobber v0/v1/v2.
           First block of kernel only — like saving the black box before takeoff.
           Only save dims the kernel actually uses (max_dim). */
        if (bi == 0 && S.is_kernel) {
            /* gfx90a, gfx94x, gfx11 and gfx12 launch with x, y and z packed ten bits each into v0 */
            int pk = S.amd->target != AMD_TARGET_GFX1010 && S.amd->target != AMD_TARGET_GFX1030;
            moperand_t raw = mop_vgpr(0);
            if (pk) {
                raw = mop_vreg_v(new_vreg(1));
                emit1(AMD_V_MOV_B32, raw, mop_vgpr(0));
            }
            for (uint32_t d = 0; d <= (uint32_t)S.max_dim && d < 3; d++) {
                moperand_t t = raw;
                S.saved_tid[d] = new_vreg(1);
                if (!pk) {
                    emit1(AMD_V_MOV_B32, mop_vreg_v(S.saved_tid[d]),
                          mop_vgpr((uint16_t)d));
                    continue;
                }
                if (d > 0) {
                    uint32_t sh = new_vreg(1);
                    emit2(AMD_V_LSHRREV_B32, mop_vreg_v(sh), mop_imm((int32_t)(10 * d)), t);
                    t = mop_vreg_v(sh);
                }
                emit2(AMD_V_AND_B32, mop_vreg_v(S.saved_tid[d]), mop_imm(0x3ff), t);
            }

            /* Scratch frame pointer: SADDR for scratch_load/store.
             * GFX942 architected flat scratch: CP sets FLAT_SCRATCH.
             * We just need an SGPR=0 as the frame base offset. */
            if (S.has_scratch) {
                S.sgpr_scrfp = S.next_param_sgpr++;
                MF->scr_sgp = S.sgpr_scrfp;
                emit1(AMD_S_MOV_B32, mop_sgpr(S.sgpr_scrfp),
                      mop_imm(0));
            }
        }

        for (uint32_t ii = 0, phn = 0; ii < B->num_insts; ii++) {
            uint32_t idx = B->first_inst + ii;
            const bir_inst_t *I = &M->insts[idx];
            int div = is_divergent(idx);

            for (; phn < ii && I->op != BIR_PHI; phn++) wpneed(B->first_inst + phn);
            if (prtgo(idx, I)) continue;
            if (S.mk_on && mk_term(I)) continue;
            if (isel_w64(idx, I)) continue;
            if (isel_agg(idx, I)) continue;
            if (isel_hf(idx, I)) continue;

            switch (I->op) {
            /* Arithmetic + Bitwise */
            case BIR_ADD: case BIR_SUB: case BIR_MUL:
            case BIR_SDIV: case BIR_UDIV: case BIR_SREM: case BIR_UREM:
            case BIR_FADD: case BIR_FSUB: case BIR_FMUL:
            case BIR_FDIV: case BIR_FREM:
            case BIR_FMAX: case BIR_FMIN:
            case BIR_AND: case BIR_OR: case BIR_XOR:
            case BIR_SHL: case BIR_LSHR: case BIR_ASHR:
                if (S.is_kernel && amd_ph(idx)) {
                    uint32_t hv = map_bir_val(idx, 0);
                    emit1(AMD_S_MOV_B32, mop_vreg_s(hv),
                          mop_sgpr((uint16_t)(S.amd->val_sbase[I->operands[0]] + 1)));
                    break;
                }
                isel_arith(idx, I, div);
                break;

            /* Comparison */
            case BIR_ICMP:
                isel_icmp(idx, I, div);
                break;
            case BIR_FCMP:
                isel_fcmp(idx, I);
                break;

            case BIR_PRIM: isel_prim(idx, I); break;

            /* Conversion */
            case BIR_TRUNC: case BIR_ZEXT: case BIR_SEXT:
            case BIR_FPTRUNC: case BIR_FPEXT:
            case BIR_FPTOSI: case BIR_FPTOUI:
            case BIR_SITOFP: case BIR_UITOFP:
            case BIR_PTRTOINT: case BIR_INTTOPTR: case BIR_BITCAST:
            case BIR_SQRT: case BIR_RSQ: case BIR_RCP:
            case BIR_EXP2: case BIR_LOG2:
            case BIR_SIN: case BIR_COS:
            case BIR_FABS: case BIR_FLOOR: case BIR_CEIL:
            case BIR_FTRUNC: case BIR_RNDNE:
                isel_conversion(idx, I, div);
                break;

            /* Memory */
            case BIR_LOAD:
                isel_load(idx, I, div);
                break;
            case BIR_STORE:
                isel_store(I, div);
                break;
            case BIR_GEP:
                isel_gep(idx, I, div);
                break;
            case BIR_ALLOCA:
                isel_alloca(idx, I);
                break;
            case BIR_SHARED_ALLOC:
                isel_shared_alloc(idx, I);
                break;
            case BIR_GLOBAL_REF:
                isel_global_ref(idx, I);
                break;

            /* Control flow */
            case BIR_BR:
                isel_branch(I);
                break;
            case BIR_BR_COND: {
                int cond_div = val_is_divergent(I->operands[0]);
                isel_br_cond(I, cond_div);
                break;
            }
            case BIR_SWITCH:
                isel_switch(I);
                break;
            case BIR_RET:
                isel_ret(I, I->num_operands);
                break;
            case BIR_UNREACHABLE:
                emit0_0(AMD_S_ENDPGM, 0);
                break;

            /* SSA */
            case BIR_PHI:
                isel_phi(idx, I, div);
                break;
            case BIR_PARAM:
                isel_param(idx, I);
                break;

            /* Thread model */
            case BIR_THREAD_ID:
            case BIR_BLOCK_ID:
            case BIR_BLOCK_DIM:
            case BIR_GRID_DIM:
                isel_thread_model(idx, I);
                break;

            /* Barriers */
            case BIR_BARRIER:
            case BIR_BARRIER_GROUP:
                isel_barrier(I);
                break;
            case BIR_FENCE:
                isel_fence();
                break;
            case BIR_NANOSLP:
                emit0_1(AMD_S_NOP, mop_imm(15));
                break;

            /* Atomics */
            case BIR_ATOMIC_ADD: case BIR_ATOMIC_SUB:
            case BIR_ATOMIC_AND: case BIR_ATOMIC_OR: case BIR_ATOMIC_XOR:
            case BIR_ATOMIC_MIN: case BIR_ATOMIC_MAX:
            case BIR_ATOMIC_XCHG: case BIR_ATOMIC_CAS:
                isel_atomic(idx, I, div);
                break;
            case BIR_ATOMIC_LOAD:
                isel_atomic_load(idx, I, div);
                break;
            case BIR_ATOMIC_STORE:
                isel_atomic_store(I, div);
                break;

            /* Warp-level */
            case BIR_SHFL: case BIR_SHFL_UP:
            case BIR_SHFL_DOWN: case BIR_SHFL_XOR:
            case BIR_BALLOT: case BIR_VOTE_ANY: case BIR_VOTE_ALL:
            case BIR_LANE_ID:
                isel_warp(idx, I);
                break;

            /* Matrix */
            case BIR_MFMA:
                isel_mfma(idx, I);
                break;
            case BIR_TRAP:
                emit0_1(AMD_S_TRAP, mop_imm(2));
                break;
            case BIR_FNREF:
                isel_refuse("taking the address of a device function, "
                            "which this backend inlines away,");
                break;
            case BIR_PRINTF:
                isel_prt(idx, I);
                break;
            case BIR_MMA:
                isel_refuse("warp-collective mma (NVIDIA PTX only for now)");
                break;
            case BIR_MFRG:
                isel_mfrg(I);
                break;

            /* Misc */
            case BIR_SELECT:
                isel_select(idx, I, div);
                break;
            case BIR_CALL:
                isel_call(idx, I, div);
                break;
            case BIR_INLINE_ASM:
                isel_refuse("inline asm, which Booth binds for PTX only,");
                break;

            case BIR_UMULHI:
                if (bir_type_width(I->type) == 32)
                    isel_umulhi(idx, I);
                else
                    isel_refuse("64-bit mul-hi (__umul64hi)");
                break;

            case BIR_POPCOUNT: case BIR_CTZ:
            case BIR_CLZ: case BIR_BREV:
                /* Narrower widths would count the register's padding bits */
                if (operand_width(I->operands[0]) == 32)
                    isel_bitcount(idx, I);
                else
                    isel_refuse("bit counting at a width other than 32");
                break;

            default:
                (void)be_fail(BC_E542, "amdgpu", bir_op_name(I->op));
                S.had_error = 1;
                break;
            }
        }

        if (S.mk_on && blk_open(bir_bi)) mk_go(blk_suc(F, bi, 0), mk_nx(i, S.mk_n));

        MB->num_insts = A->num_minsts - MB->first_inst;
        if (A->num_mblocks < AMD_MAX_MBLOCKS)
            A->num_mblocks++;
        else
            amd_cap("machine blocks", (unsigned)AMD_MAX_MBLOCKS);
        if (S.mk_on) mk_tail(i);
    }
    if (S.mk_on) mk_fin(n_exec);
    if (!S.had_error) (void)amd_f64(F);

    MF->num_blocks = (uint16_t)(A->num_mblocks - MF->first_block);
    MF->scratch_bytes = S.scratch_offset;
    MF->kernarg_bytes = S.hkrarg;
    if (S.has_dyn) S.lds_offset = S.lds_dyn;
    if (S.lds_offset > LDS_MAX)
        isel_refuse("more than 65535 bytes of shared memory");
    MF->lds_bytes = (uint16_t)S.lds_offset;
    MF->first_alloc_sgpr = S.next_param_sgpr;
    if (MF->mcall && !S.hop && MF->first_alloc_sgpr > MC_SLOW)
        isel_refuse("a 64-bit divide next to this many parameters");
}

/* ---- Public API ---- */

static void amd_reach(const bir_module_t *bir)
{
    uint32_t nf = (bir->num_funcs < BIR_MAX_FUNCS) ? bir->num_funcs
                                                   : BIR_MAX_FUNCS;

    for (uint32_t pass = 0; pass < nf + 1u; pass++) {
        int grew = 0;

        for (uint32_t fi = 0; fi < nf; fi++) {
            const bir_func_t *F = &bir->funcs[fi];

            if (!(F->cuda_flags & CUDA_GLOBAL) && !S.reach[fi]) continue;
            for (uint32_t bi = 0; bi < F->num_blocks; bi++) {
                uint32_t bb = F->first_block + bi;
                const bir_block_t *B;

                if (bb >= bir->num_blocks) break;
                B = &bir->blocks[bb];
                for (uint32_t ii = 0; ii < B->num_insts; ii++) {
                    const bir_inst_t *I = &bir->insts[B->first_inst + ii];
                    uint32_t cf;

                    if (I->op != BIR_CALL) continue;
                    cf = I->operands[0];
                    if (cf >= nf || S.reach[cf]) continue;
                    if (bir->funcs[cf].cuda_flags & CUDA_GLOBAL) continue;
                    S.reach[cf] = 1;
                    grew = 1;
                }
            }
        }
        if (!grew) break;
    }
}

int amdgpu_compile(const bir_module_t *bir, amd_module_t *amd)
{
    memset(&S, 0, sizeof(S));
    S.bir = bir;
    S.amd = amd;
    amd_reach(bir);

    /* Initialize module */
    amd->bir = bir;
    amd->num_minsts = 0;
    amd->num_mblocks = 0;
    amd->num_mfuncs = 0;
    amd->vreg_count = 0;
    amd->code_len = 0;
    amd->asm_len = 0;
    memset(amd->divergent, 0, sizeof(amd->divergent));
    memset(amd->val_vreg, 0xFF, (size_t)bir->num_insts * sizeof(amd->val_vreg[0]));
    memset(amd->val_file, 0, (size_t)bir->num_insts * sizeof(amd->val_file[0]));
    memset(amd->reg_map, 0, sizeof(amd->reg_map));
    memset(amd->reg_file, 0, sizeof(amd->reg_file));
    memset(amd->vr_divg, 0, sizeof(amd->vr_divg));
    memset(amd->val_sbase, 0xFF, (size_t)bir->num_insts * sizeof(amd->val_sbase[0]));
    memset(amd->val_scroff, 0xFF, (size_t)bir->num_insts * sizeof(amd->val_scroff[0])); /* -1 = dynamic */
    amd->nglit  = 0;
    amd->gdlen  = 0;
    amd->grbase = 0;
    amd->ngfix  = 0;

    /* Process each function */
    for (uint32_t fi = 0; fi < bir->num_funcs; fi++) {
        isel_function(fi);
    }

    /* Resource plan: scan BIR, print kernel summaries */
    amd_rplan(amd);

    for (uint32_t i = 0; i < 5; i++) amd_mdel(S.rtn[i]);

    return S.had_error ? BC_ERR_AMDGPU : BC_OK;
}
