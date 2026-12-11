/* bir_mma.c -- scalar expansion of BIR_MMA for targets without tensor cores.
 *
 * The new instructions are built with placeholder operand slots so that
 * bir_insert() can do its one job -- shifting the flat instruction array
 * and remapping references that point past the insertion point -- without
 * us having to second-guess its value/block classification. Internal
 * references are patched afterwards, once the final indices are known.
 */

#include "bir_mma.h"
#include "bir_insert.h"
#include <string.h>

#define EX_MAX_INSTS  16384u
#define EX_MAX_MMAS    4096u

/* Expansion scratch lives in BSS rather than the heap: kath is a
 * single-threaded compiler, and a static buffer keeps the pass free of
 * allocation sites (tests/rules.tbl ratchets them). */
static bir_inst_t ex_buf[EX_MAX_INSTS];
static uint32_t   ex_dep[EX_MAX_INSTS * 6u];

/* Placeholder for a reference to another instruction in the expansion.
 * Kept out of the emitted operands (replaced with BIR_VAL_NONE before
 * bir_insert sees them), so it cannot collide with real BIR value
 * encodings. */
#define EX_REF(i)      (0xFE000000u | (uint32_t)(i))
#define EX_ISREF(v)    (((v) & 0xFF000000u) == 0xFE000000u)
#define EX_REFIDX(v)   ((v) & 0x00FFFFFFu)

typedef struct {
    bir_module_t *M;
    bir_inst_t   *buf;          /* EX_MAX_INSTS templates */
    uint32_t     *dep;          /* 6 slots per template */
    uint32_t      n;

    uint32_t      t_void;
    uint32_t      t_i32;
    uint32_t      t_f32;
    uint32_t      t_elem;       /* f16 or bf16 */
    uint32_t      t_ptr_elem;
    uint32_t      t_ptr_f32;
} ex_t;

static uint32_t ex_cst(ex_t *E, int v)
{
    return BIR_MAKE_CONST(bir_const_int(E->M, E->t_i32, (int64_t)v));
}

static uint32_t ex_emit(ex_t *E, uint16_t op, uint32_t ty, uint32_t nops,
                        const uint32_t *ops)
{
    uint32_t i = E->n;
    bir_inst_t *I;
    uint32_t k;

    if (E->n >= EX_MAX_INSTS) return BIR_VAL_NONE;
    E->n++;
    I = &E->buf[i];
    memset(I, 0, sizeof(*I));
    I->op = op;
    I->type = ty;
    I->num_operands = (uint8_t)nops;
    for (k = 0; k < nops; k++) {
        if (EX_ISREF(ops[k])) {
            E->dep[i * 6u + k] = EX_REFIDX(ops[k]);
            I->operands[k] = BIR_VAL_NONE;
        } else {
            E->dep[i * 6u + k] = BIR_VAL_NONE;
            I->operands[k] = ops[k];
        }
    }
    return i;
}

/* Emit base + (row * ld + col) as a typed GEP. `ld` may be a value
 * reference or a constant; row/col are compile-time tile coordinates. */
static uint32_t ex_addr(ex_t *E, uint32_t base, uint32_t ld,
                        int row, int col, uint32_t ptrty)
{
    uint32_t ops[4];
    uint32_t rowoff, idx, gep;

    ops[0] = ex_cst(E, row);
    ops[1] = ld;
    rowoff = ex_emit(E, BIR_MUL, E->t_i32, 2, ops);
    if (rowoff == BIR_VAL_NONE) return BIR_VAL_NONE;

    ops[0] = EX_REF(rowoff);
    ops[1] = ex_cst(E, col);
    idx = ex_emit(E, BIR_ADD, E->t_i32, 2, ops);
    if (idx == BIR_VAL_NONE) return BIR_VAL_NONE;

    ops[0] = base;
    ops[1] = EX_REF(idx);
    gep = ex_emit(E, BIR_GEP, ptrty, 2, ops);
    return gep;
}

/* One expansion. `at` is the absolute index of the BIR_MMA being replaced. */
static int ex_expand_one(ex_t *E, uint32_t at, const bir_inst_t *I)
{
    (void)at;
    uint32_t ap = I->operands[0], la = I->operands[1];
    uint32_t bp = I->operands[2], lb = I->operands[3];
    uint32_t dp = I->operands[4], ld = I->operands[5];
    uint32_t a_vals[16 * 16], b_vals[16 * 16];
    uint32_t M, N, K, m, n, k;
    uint32_t ops[4], ld_inst, gep, lv, fv, mul, add, st;
    int f32in = ((I->subop & 0x80u) != 0u);
    uint32_t elemty = f32in ? E->t_f32 : E->t_elem;
    uint32_t ptrty  = f32in ? E->t_ptr_f32 : E->t_ptr_elem;

    switch (I->subop & 3u) {
    case 0: case 1: M = 16u; N = 16u; K = 16u; break;   /* m16n8k16 x2 */
    case 2: case 3: M = 16u; N = 16u; K =  8u; break;   /* m16n8k8  x2 */
    default:        return 0;
    }

    E->n = 0;

    /* A[M,K] and B[K,N] as f32 values. is_mma() consumes f16/bf16 in
     * memory; the Triton bridge stores converted halves there, and the
     * scalar path widens them back before multiplying. */
    for (m = 0; m < M; m++) {
        for (k = 0; k < K; k++) {
            gep = ex_addr(E, ap, la, (int)m, (int)k, ptrty);
            if (gep == BIR_VAL_NONE) return -1;
            ops[0] = EX_REF(gep);
            lv = ex_emit(E, BIR_LOAD, elemty, 1, ops);
            if (lv == BIR_VAL_NONE) return -1;
            if (f32in) {
                a_vals[m * K + k] = EX_REF(lv);
            } else {
                ops[0] = EX_REF(lv);
                fv = ex_emit(E, BIR_FPEXT, E->t_f32, 1, ops);
                if (fv == BIR_VAL_NONE) return -1;
                a_vals[m * K + k] = EX_REF(fv);
            }
        }
    }
    for (k = 0; k < K; k++) {
        for (n = 0; n < N; n++) {
            gep = ex_addr(E, bp, lb, (int)k, (int)n, ptrty);
            if (gep == BIR_VAL_NONE) return -1;
            ops[0] = EX_REF(gep);
            lv = ex_emit(E, BIR_LOAD, elemty, 1, ops);
            if (lv == BIR_VAL_NONE) return -1;
            if (f32in) {
                b_vals[k * N + n] = EX_REF(lv);
            } else {
                ops[0] = EX_REF(lv);
                fv = ex_emit(E, BIR_FPEXT, E->t_f32, 1, ops);
                if (fv == BIR_VAL_NONE) return -1;
                b_vals[k * N + n] = EX_REF(fv);
            }
        }
    }

    /* D[M,N] += A @ B, one scalar element at a time. */
    for (m = 0; m < M; m++) {
        for (n = 0; n < N; n++) {
            gep = ex_addr(E, dp, ld, (int)m, (int)n, E->t_ptr_f32);
            if (gep == BIR_VAL_NONE) return -1;
            ops[0] = EX_REF(gep);
            ld_inst = ex_emit(E, BIR_LOAD, E->t_f32, 1, ops);
            if (ld_inst == BIR_VAL_NONE) return -1;
            for (k = 0; k < K; k++) {
                ops[0] = a_vals[m * K + k];
                ops[1] = b_vals[k * N + n];
                mul = ex_emit(E, BIR_FMUL, E->t_f32, 2, ops);
                if (mul == BIR_VAL_NONE) return -1;
                ops[0] = EX_REF(ld_inst);
                ops[1] = EX_REF(mul);
                add = ex_emit(E, BIR_FADD, E->t_f32, 2, ops);
                if (add == BIR_VAL_NONE) return -1;
                ld_inst = add;
            }
            ops[0] = EX_REF(ld_inst);
            ops[1] = EX_REF(gep);
            st = ex_emit(E, BIR_STORE, E->t_void, 2, ops);
            if (st == BIR_VAL_NONE) return -1;
        }
    }
    return 0;
}

/* Locate the block holding instruction `at` and its local position. */
static int ex_locate(const bir_module_t *M, uint32_t at,
                     uint32_t *block, uint32_t *pos)
{
    uint32_t b;
    for (b = 0; b < M->num_blocks; b++) {
        const bir_block_t *B = &M->blocks[b];
        if (at >= B->first_inst && at < B->first_inst + B->num_insts) {
            *block = b;
            *pos = at - B->first_inst;
            return 0;
        }
    }
    return -1;
}

/* Patch placeholder references in the n instructions now living at
 * [first, first+n). External operands that pointed past the insertion
 * point were already shifted by bir_insert; placeholders were left as
 * BIR_VAL_NONE and are filled with final absolute indices here. */
static void ex_patch(bir_module_t *M, ex_t *E, uint32_t first, uint32_t at)
{
    uint32_t i, k, shift = E->n - 1u;

    for (i = 0; i < E->n; i++) {
        bir_inst_t *I = &M->insts[first + i];
        for (k = 0; k < (uint32_t)I->num_operands; k++) {
            uint32_t d = E->dep[i * 6u + k];
            if (d != BIR_VAL_NONE) {
                I->operands[k] = BIR_MAKE_VAL(first + d);
            } else if (I->operands[k] != BIR_VAL_NONE
                   && !BIR_VAL_IS_CONST(I->operands[k])) {
                uint32_t v = BIR_VAL_INDEX(I->operands[k]);
                /* Only the in-place first template missed bir_insert. */
                if (i == 0u && v >= at + 1u) I->operands[k] = BIR_MAKE_VAL(v + shift);
            }
        }
    }
}

int bir_expand_mma(bir_module_t *M)
{
    uint32_t sites[EX_MAX_MMAS];
    uint32_t nsites = 0, i, j;
    ex_t E;
    int bf16, rc = 0;

    if (M == NULL) return 0;
    for (i = 0; i < M->num_insts; i++)
        /* Only the Triton form is staged as f32 (bit 0x80). CUDA's
         * builtin form stages real f16 fragments, which the scalar
         * backends still refuse; leave those alone. */
        if (M->insts[i].op == BIR_MMA && (M->insts[i].subop & 0x80u) != 0u) {
            if (nsites >= EX_MAX_MMAS) return -1;
            sites[nsites++] = i;
        }
    if (nsites == 0u) return 0;

    E.M = M;
    E.buf = ex_buf;
    E.dep = ex_dep;
    E.t_void = bir_type_void(M);
    E.t_i32 = bir_type_int(M, 32);
    E.t_f32 = bir_type_float(M, 32);
    E.t_ptr_f32 = bir_type_ptr(M, E.t_f32, BIR_AS_GLOBAL);

    /* Highest index first: an insertion below it cannot move it. */
    for (j = nsites; j > 0u; j--) {
        uint32_t at = sites[j - 1u];
        bir_inst_t orig = M->insts[at];
        uint32_t block = 0, pos = 0, first;

        bf16 = (orig.subop & 1u) != 0;
        E.t_elem = bf16 ? bir_type_bfloat(M) : bir_type_float(M, 16);
        E.t_ptr_elem = bir_type_ptr(M, E.t_elem, BIR_AS_GLOBAL);

        if (ex_expand_one(&E, at, &orig) != 0) { rc = -1; break; }
        if (E.n < 2u) { rc = -1; break; }
        if (ex_locate(M, at, &block, &pos) != 0) { rc = -1; break; }

        /* Insert templates 1..n-1 after the MMA, then replace the MMA
         * itself with template 0. bir_insert shifts and remaps the tail;
         * the in-place replacement is patched by ex_patch below. */
        first = bir_insert(M, block, pos + 1u, &E.buf[1], E.n - 1u);
        if (first == BIR_VAL_NONE) { rc = -1; break; }
        M->insts[at] = E.buf[0];
        ex_patch(M, &E, at, at);
    }

    return rc;
}
