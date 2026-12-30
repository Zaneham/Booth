/* cx_loop.c -- spot a loop that is only a dot product
 *
 * It must hold nothing but s += a[x + i] * b[y + i] with i going up by one
 * to n. Anything else at all in the loop and we leave it alone. */

#include "cpu.h"

#define DL_BLKS 4
#define DL_SEEN 16

typedef struct {
    const bir_module_t *M;
    uint32_t blk[DL_BLKS];
    uint32_t seen[DL_SEEN];
    uint32_t nblk, nsee;
} dl_t;

/* Count v once. Two loads can share an index, or be the same load. */
static void dl_see(dl_t *D, uint32_t v)
{
    for (uint32_t k = 0; k < D->nsee; k++)
        if (D->seen[k] == v) return;
    if (D->nsee < DL_SEEN) D->seen[D->nsee++] = v;
}

static const bir_inst_t *dl_ins(const dl_t *D, uint32_t v)
{
    if (BIR_VAL_IS_CONST(v) || BIR_VAL_INDEX(v) >= D->M->num_insts) return NULL;
    return &D->M->insts[BIR_VAL_INDEX(v)];
}

static int dl_in(const dl_t *D, uint32_t v)
{
    uint32_t i = BIR_VAL_INDEX(v);

    if (BIR_VAL_IS_CONST(v)) return 0;
    for (uint32_t k = 0; k < D->nblk; k++) {
        const bir_block_t *B = &D->M->blocks[D->blk[k]];
        if (i >= B->first_inst && i < B->first_inst + B->num_insts) return 1;
    }
    return 0;
}

static int dl_i1(const dl_t *D, uint32_t v)
{
    uint32_t c = BIR_VAL_INDEX(v);

    return BIR_VAL_IS_CONST(v) && c < D->M->num_consts
        && D->M->consts[c].kind == BIR_CONST_INT && D->M->consts[c].d.ival == 1;
}

static int dl_ty(const dl_t *D, uint32_t ty, int kind, int w)
{
    return ty < D->M->num_types && D->M->types[ty].kind == kind
        && D->M->types[ty].width == w;
}

/* The value a two-way phi takes from inside the loop. */
static uint32_t dl_back(const dl_t *D, const bir_inst_t *P)
{
    uint32_t last = D->blk[D->nblk - 1];

    if (P->num_operands != 4) return BIR_VAL_NONE;
    if (P->operands[0] == last) return P->operands[1];
    if (P->operands[2] == last) return P->operands[3];
    return BIR_VAL_NONE;
}

/* load f32 of base[x + i], where base and x come from outside the loop. */
static int dl_load(dl_t *D, uint32_t v, uint32_t iv, cx_ref_t *R)
{
    const bir_inst_t *L = dl_ins(D, v), *G, *A;
    uint32_t x;

    if (L == NULL || !dl_in(D, v) || L->op != BIR_LOAD || L->subop != 0) return 0;
    if (!dl_ty(D, L->type, BIR_TYPE_FLOAT, 32)) return 0;
    dl_see(D, v);
    G = dl_ins(D, L->operands[0]);
    if (G == NULL || !dl_in(D, L->operands[0])) return 0;
    if (G->op != BIR_GEP || G->num_operands != 2) return 0;
    if (dl_in(D, G->operands[0]) || bir_gstr(D->M, G->type, 8) != 4u) return 0;
    dl_see(D, L->operands[0]);
    R->base = G->operands[0];
    x = G->operands[1];
    A = dl_ins(D, x);
    if (A != NULL && dl_in(D, x) && A->op == BIR_SEXT) {
        dl_see(D, x);
        x = A->operands[0];
        A = dl_ins(D, x);
    }
    R->off = BIR_VAL_NONE;
    if (x == iv) return 1;
    if (A == NULL || !dl_in(D, x) || A->op != BIR_ADD) return 0;
    dl_see(D, x);
    if (A->operands[0] == iv) R->off = A->operands[1];
    else if (A->operands[1] == iv) R->off = A->operands[0];
    else return 0;
    return !dl_in(D, R->off);
}

/* Blocks from the head round to the branch back to it. */
static int dl_walk(dl_t *D, const bir_func_t *F, uint32_t head, uint32_t b)
{
    for (D->nblk = 1; b != head; D->nblk++) {
        const bir_block_t *B;
        const bir_inst_t *T;

        if (D->nblk >= DL_BLKS || b < F->first_block
            || b >= F->first_block + F->num_blocks) return 0;
        B = &D->M->blocks[b];
        if (B->num_insts == 0) return 0;
        T = &D->M->insts[B->first_inst + B->num_insts - 1u];
        if (T->op != BIR_BR) return 0;
        D->blk[D->nblk] = b;
        b = T->operands[0];
    }
    return D->nblk > 1;
}

int cx_loop(const bir_module_t *M, const bir_func_t *F, uint32_t head,
            cx_dl_t *out)
{
    dl_t D = { .M = M };
    const bir_block_t *H = &M->blocks[head];
    const bir_inst_t *I = &M->insts[H->first_inst], *S, *P, *N;
    uint32_t iv, sv, a, tot = 0;

    if (H->num_insts != 4 || I[0].op != BIR_PHI || I[1].op != BIR_PHI
        || I[2].op != BIR_ICMP || I[2].subop != BIR_ICMP_SLT
        || I[3].op != BIR_BR_COND
        || I[3].operands[0] != BIR_MAKE_VAL(H->first_inst + 2u)) return 0;
    D.blk[0] = head;
    if (!dl_walk(&D, F, head, I[3].operands[1])) return 0;

    iv = I[2].operands[0];
    sv = BIR_MAKE_VAL(H->first_inst);
    if (iv == sv) sv = BIR_MAKE_VAL(H->first_inst + 1u);
    else if (iv != BIR_MAKE_VAL(H->first_inst + 1u)) return 0;
    if (dl_in(&D, I[2].operands[1])) return 0;
    P = dl_ins(&D, iv);
    S = dl_ins(&D, sv);
    if (P == NULL || S == NULL) return 0;
    if (!dl_ty(&D, S->type, BIR_TYPE_FLOAT, 32)) return 0;
    if (!dl_ty(&D, P->type, BIR_TYPE_INT, 32)
        && !dl_ty(&D, P->type, BIR_TYPE_INT, 64)) return 0;

    a = dl_back(&D, P);
    N = dl_ins(&D, a);
    if (N == NULL || !dl_in(&D, a) || N->op != BIR_ADD) return 0;
    if (!(N->operands[0] == iv && dl_i1(&D, N->operands[1]))
        && !(N->operands[1] == iv && dl_i1(&D, N->operands[0]))) return 0;

    a = dl_back(&D, S);
    N = dl_ins(&D, a);
    if (N == NULL || !dl_in(&D, a) || N->op != BIR_FADD) return 0;
    if (N->operands[0] == sv) a = N->operands[1];
    else if (N->operands[1] == sv) a = N->operands[0];
    else return 0;
    N = dl_ins(&D, a);
    if (N == NULL || !dl_in(&D, a) || N->op != BIR_FMUL) return 0;

    /* Four in the head, a branch per other block, i + 1, fadd and fmul, and
     * whatever the two loads needed. One more than that and it does not match. */
    if (!dl_load(&D, N->operands[0], iv, &out->a)) return 0;
    if (!dl_load(&D, N->operands[1], iv, &out->b)) return 0;
    for (uint32_t k = 0; k < D.nblk; k++) tot += M->blocks[D.blk[k]].num_insts;
    if (tot != 4u + (D.nblk - 1u) + 3u + D.nsee) return 0;

    out->iv = iv;
    out->sum = sv;
    out->n = I[2].operands[1];
    return 1;
}
