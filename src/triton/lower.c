/* Triton frontend BIR lowering.
 *
 * Walks the sema-annotated AST and produces BIR, the same target the
 * CUDA frontend lowers into. Once a Triton kernel reaches BIR, every
 * backend (AMD, NVIDIA, Tensix, Metal, Intel, x86 CPU) consumes it.
 *
 * Handled:
 *   - Module skeleton: each @triton.jit FuncDef becomes a __global__
 *     function with one BIR_PARAM per parameter and a BIR_RET.
 *   - Statements: Assign, ExprStmt, Return, AugAssign, and
 *     `for k in range(...)`, `tl.range(...)` or `tl.static_range(...)`
 *     as a counted loop.
 *   - if/elif/else on a scalar test, with a phi for each name the arms
 *     leave different values in. A test known here picks its arm at once.
 *   - Scalar expressions: int/float literals, params and locals, BinOp
 *     arithmetic, unary negation, comparisons, and the scalar
 *     intrinsics (program_id, num_programs, arange, cdiv).
 *   - Tiles: 2-D shapes from [:,None]/[None,:] broadcasts, tl.load,
 *     tl.store, tl.zeros, and tl.dot. A kernel with rank-2 tiles
 *     materialises and unrolls them; a K-loop sweeps the contraction.
 *
 * Not yet: multi-block grids (one block per call), masks on 2-D tiles, while
 * loops, break and continue, rank-2 reductions.
 *
 * A parameter takes its type from how the kernel uses it. One with no use
 * that says anything is f32* if its name ends in _ptr and i32 otherwise. */

#include "triton.h"
#include "backend.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* ---- Helpers: diagnostic ---- */

static void l_err(tn_lower_t *L, uint16_t eid,
                  const tn_tok_t *t, const char *msg)
{
    if (L->num_errors >= BC_MAX_ERRORS) return;
    bc_error_t *e = &L->errors[L->num_errors++];
    e->eid = eid;
    e->loc.line = t ? t->line : 0;
    e->loc.col  = t ? t->col  : 0;
    snprintf(e->msg, sizeof(e->msg), "%s", msg);
}

static const tn_tok_t *l_tok(tn_lower_t *L, uint32_t node_idx)
{
    const tn_parse_t *P = L->parser;
    if (node_idx >= P->num_nodes) return NULL;
    uint32_t t = P->nodes[node_idx].tok_off;
    if (t >= P->lex->num_tokens) return NULL;
    return &P->lex->tokens[t];
}

/* ---- Helpers: BIR construction ---- */

static uint32_t l_kid(const tn_lower_t *L, uint32_t node_idx, uint32_t i)
{
    const tn_node_t *n = &L->parser->nodes[node_idx];
    if (n->num_kids == TN_NODE_KIDS_OVERFLOW) {
        return L->parser->extra_kids[n->kids[0] + i];
    }
    return n->kids[i];
}

static uint32_t l_nkids(const tn_node_t *n)
{
    return (n->num_kids == TN_NODE_KIDS_OVERFLOW)
           ? n->kids[1]
           : n->num_kids;
}

/* Emit a BIR instruction with the given opcode, subop, and result
 * type. Operands are appended via l_op afterwards. Returns the BIR
 * value reference for the instruction's result, or BIR_VAL_NONE on
 * overflow. The block's instruction count is bumped so block scanners
 * pick up the new instruction immediately. */

static uint32_t l_emit(tn_lower_t *L, int op, uint32_t type, int subop)
{
    bir_module_t *M = L->bir;
    if (M->num_insts >= BIR_MAX_INSTS) {
        bir_pfull(M, BIR_P_INSTS);
        return BIR_VAL_NONE;
    }
    uint32_t idx = M->num_insts++;
    bir_inst_t *I = &M->insts[idx];
    I->op = (uint16_t)op;
    I->num_operands = 0;
    I->subop = (uint8_t)subop;
    I->type  = type;
    for (int k = 0; k < BIR_OPERANDS_INLINE; k++) I->operands[k] = BIR_VAL_NONE;
    /* Maintain the host block's instruction count so subsequent
     * scanners count the new instruction. */
    M->blocks[L->cur_block].num_insts++;
    return BIR_MAKE_VAL(idx);
}

/* Append an operand to the last-emitted instruction. Inline up to
 * BIR_OPERANDS_INLINE slots; overflow is not handled because operand
 * counts here stay well below six. */

static void l_op(tn_lower_t *L, uint32_t inst_val, uint32_t operand)
{
    if (inst_val == BIR_VAL_NONE) return;
    if (BIR_VAL_IS_CONST(inst_val)) return;
    uint32_t idx = BIR_VAL_INDEX(inst_val);
    if (idx >= L->bir->num_insts) return;
    bir_inst_t *I = &L->bir->insts[idx];
    if (I->num_operands < BIR_OPERANDS_INLINE) {
        I->operands[I->num_operands++] = operand;
    }
}

/* Create a new BIR block as a child of the current function. The name is not
 * decoration: string offset 0 is a live string rather than a sentinel, so a
 * block left nameless is printed with whatever went into the table first,
 * which is the function's own name. */

static uint32_t l_new_block(tn_lower_t *L, const char *name)
{
    bir_module_t *M = L->bir;
    /* Block 0 is a real block, so answering a refusal with it hands the caller
     * somebody else's block. Record it and let bir_pchk stop the compile. */
    if (M->num_blocks >= BIR_MAX_BLOCKS) {
        bir_pfull(M, BIR_P_BLOCKS);
        return 0;
    }
    uint32_t idx = M->num_blocks++;
    M->blocks[idx].name = bir_add_string(M, name, (uint32_t)strlen(name));
    M->blocks[idx].first_inst = M->num_insts;
    M->blocks[idx].num_insts = 0;
    /* Attach to the current function. */
    bir_func_t *F = &M->funcs[L->cur_func];
    if (F->num_blocks == 0) F->first_block = idx;
    F->num_blocks++;
    return idx;
}

/* ---- Type bootstrap ---- */

static void l_types_init(tn_lower_t *L)
{
    bir_module_t *M = L->bir;
    L->t_void    = bir_type_void(M);
    L->t_i32     = bir_type_int(M, 32);
    L->t_f32     = bir_type_float(M, 32);
    L->t_ptr_i32 = bir_type_ptr(M, L->t_i32, BIR_AS_GLOBAL);
    L->t_ptr_f32 = bir_type_ptr(M, L->t_f32, BIR_AS_GLOBAL);
}

/* ---- Literal parsing ----
 * The token text for a literal is whatever the source spelled. Accepts
 * decimal integers with optional underscores, hex/octal/binary integers
 * with the corresponding prefix, and floats with optional exponent.
 * An integer past int64 saturates, so it still reads as too big. */

static int64_t l_parse_int(const char *s, uint32_t len)
{
    int64_t v = 0;
    if (len == 0) return 0;

    uint32_t p = 0;
    int base = 10;

    if (len > 2 && s[0] == '0') {
        if (s[1] == 'x' || s[1] == 'X') { base = 16; p = 2; }
        else if (s[1] == 'o' || s[1] == 'O') { base = 8;  p = 2; }
        else if (s[1] == 'b' || s[1] == 'B') { base = 2;  p = 2; }
    }
    for (; p < len; p++) {
        char c = s[p];
        if (c == '_') continue;
        int d = -1;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        if (d < 0 || d >= base) break;
        if (v > (INT64_MAX - d) / base) return INT64_MAX;
        v = v * base + d;
    }
    return v;
}

static int l_ilit(tn_lower_t *L, uint32_t node_idx, int *out)
{
    const tn_tok_t *t = l_tok(L, node_idx);
    if (!t) return 0;
    int64_t v = l_parse_int(L->parser->lex->src + t->off, t->len);
    if (v > INT32_MAX) {
        l_err(L, BC_E030, t,
              "unsupported: integer literal does not fit in 32 bits");
        return 0;
    }
    *out = (int)v;
    return 1;
}

/* -2147483648 fits, though its digits alone do not. */
static int l_is_imin(tn_lower_t *L, uint32_t node_idx)
{
    const tn_node_t *n = &L->parser->nodes[node_idx];
    if (n->kind != TN_NK_UNOP || n->flags != TN_UOP_NEG) return 0;
    uint32_t kid = l_kid(L, node_idx, 0);
    const tn_node_t *kn = &L->parser->nodes[kid];
    const tn_tok_t *t = l_tok(L, kid);
    return t && kn->kind == TN_NK_LITERAL && kn->flags == TN_LIT_INT &&
           l_parse_int(L->parser->lex->src + t->off, t->len) ==
               -(int64_t)INT32_MIN;
}

/* Every int literal under a node that is read but never lowered. */
static int l_ifit(tn_lower_t *L, uint32_t root)
{
    uint32_t stk[256];
    uint32_t sp = 0;
    int ok = 1, v;
    stk[sp++] = root;
    KA_GUARD(g, TN_MAX_NODES);
    while (sp > 0 && g--) {
        uint32_t x = stk[--sp];
        const tn_node_t *n = &L->parser->nodes[x];
        uint32_t nk = l_nkids(n);
        if (l_is_imin(L, x)) continue;
        if (n->kind == TN_NK_LITERAL && n->flags == TN_LIT_INT &&
            !l_ilit(L, x, &v))
            ok = 0;
        if (nk > 256 - sp) {
            l_err(L, BC_E030, l_tok(L, x), "unsupported: expression too big");
            return 0;
        }
        for (uint32_t i = 0; i < nk; i++) stk[sp++] = l_kid(L, x, i);
    }
    return ok;
}

static double l_parse_float(const char *s, uint32_t len)
{
    /* Small stack buffer to feed strtod a null-terminated string
     * without malloc. Anything longer than the buffer gets zero. */
    char buf[64];
    uint32_t n = len < 63 ? len : 63;
    memcpy(buf, s, n);
    buf[n] = '\0';
    /* Strip underscores in place; strtod does not know about them. */
    uint32_t w = 0;
    for (uint32_t r = 0; r < n; r++) {
        if (buf[r] != '_') buf[w++] = buf[r];
    }
    buf[w] = '\0';
    return strtod(buf, NULL);
}

/* ---- Expression lowering ----
 * Each expression node either yields a BIR value or, for constructs not
 * yet handled, emits a diagnostic and returns BIR_VAL_NONE. The walker
 * recurses over child nodes; recursion stays shallow because Triton
 * kernels are shallow trees. */

static uint32_t l_expr(tn_lower_t *L, uint32_t node_idx);

static int l_tile_is_float(tn_lower_t *L, uint32_t node);
static uint32_t l_const_i32(tn_lower_t *L, int v);

/* Refuse to lower expressions whose inferred shape is rank-2 or higher.
 * The shape annotation comes from sema; matrix-instruction codegen
 * (MFMA on AMD, mma.sync on NVIDIA) does not yet exist, so lowering a
 * rank-2 tile would produce silent wrong code. */

static int l_shape_supported(tn_lower_t *L, uint32_t node_idx)
{
    if (node_idx >= TN_MAX_NODES) return 1;
    tn_shape_t sh = L->sema->node_shape[node_idx];
    if (sh.rank < 2) return 1;
    char sbuf[64];
    tn_shape_format(sh, sbuf, sizeof(sbuf));
    char msg[256];
    snprintf(msg, sizeof(msg),
             "rank-2 tile (%s) needs matrix codegen "
             "(MFMA / mma.sync), not yet lowered", sbuf);
    l_err(L, 138, l_tok(L, node_idx), msg);
    return 0;
}

static uint32_t l_lit(tn_lower_t *L, uint32_t node_idx)
{
    const tn_parse_t *P = L->parser;
    const tn_node_t *n = &P->nodes[node_idx];
    if (n->tok_off >= P->lex->num_tokens) return BIR_VAL_NONE;
    const tn_tok_t *t = &P->lex->tokens[n->tok_off];
    const char *s = P->lex->src + t->off;
    switch (n->flags) {
    case TN_LIT_INT: {
        int v;
        if (!l_ilit(L, node_idx, &v)) return BIR_VAL_NONE;
        L->pyint[node_idx] = 1;
        return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, v));
    }
    case TN_LIT_FLOAT: {
        double v = l_parse_float(s, t->len);
        return BIR_MAKE_CONST(bir_const_float(L->bir, L->t_f32, v));
    }
    case TN_LIT_TRUE:
        return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, 1));
    case TN_LIT_FALSE:
    case TN_LIT_NONE:
        return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, 0));
    case TN_LIT_STRING:
        l_err(L, 129, t, "string literals are not lowerable in sitting one");
        return BIR_VAL_NONE;
    default:
        return BIR_VAL_NONE;
    }
}

/* The value of parameter p. A constexpr param with a default was folded in
 * the function header and has no BIR_PARAM, so its constant comes back. */
static uint32_t l_param(tn_lower_t *L, uint32_t p, uint8_t *pyint)
{
    *pyint = 0;
    if (p < 32 && L->param_remap[p] == 0xFF) {
        *pyint = 1;
        return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32,
                                            L->param_const[p]));
    }
    uint32_t bir_idx = (p < 32) ? L->param_remap[p] : (uint8_t)p;
    return BIR_MAKE_VAL(L->cur_param_base + bir_idx);
}

static const tn_tok_t *l_ident(const tn_lower_t *L, uint32_t node)
{
    const tn_lex_t *X = L->parser->lex;
    uint32_t t = L->parser->nodes[node].tok_off;
    while (t < X->num_tokens && X->tokens[t].kind != TN_TOK_IDENT) t++;
    return t < X->num_tokens ? &X->tokens[t] : NULL;
}

/* `n = 4` on a parameter n makes a local of the same name. Until that
 * assignment has run, n is still the parameter, so hand that back. */
static uint32_t l_shadow(tn_lower_t *L, uint32_t decl, uint8_t *pyint)
{
    const tn_node_t *d = &L->parser->nodes[decl];
    *pyint = 0;
    if (d->kind != TN_NK_ASSIGN && d->kind != TN_NK_AUG_ASSIGN &&
        d->kind != TN_NK_NAME)
        return BIR_VAL_NONE;
    uint32_t tgt = d->kind == TN_NK_NAME ? decl : l_kid(L, decl, 0);
    if (L->parser->nodes[tgt].kind != TN_NK_NAME) return BIR_VAL_NONE;
    const tn_tok_t *t = l_ident(L, tgt);
    uint32_t nk = l_nkids(&L->parser->nodes[L->cur_def]);
    const char *s = L->parser->lex->src;
    for (uint32_t i = 0; t && i < nk && i < 32; i++) {
        uint32_t kid = l_kid(L, L->cur_def, i);
        if (L->parser->nodes[kid].kind != TN_NK_PARAM) continue;
        const tn_tok_t *p = l_ident(L, kid);
        if (p && p->len == t->len && memcmp(s + p->off, s + t->off, t->len) == 0)
            return l_param(L, i, pyint);
    }
    return BIR_VAL_NONE;
}

static uint32_t l_name(tn_lower_t *L, uint32_t node_idx)
{
    int kind = L->sema->node_sym_kind[node_idx];
    uint32_t aux = L->sema->node_sym_aux[node_idx];

    switch (kind) {
    case TN_SYM_PARAM:
        return l_param(L, aux, &L->pyint[node_idx]);
    case TN_SYM_LOCAL:
    case TN_SYM_LOOPVAR: {
        /* aux holds the declaring node (Assign or For). The value
         * the RHS produced was stashed in node_val under that
         * declaring node's index. */
        if (aux < TN_MAX_NODES) {
            uint32_t v = L->node_val[aux];
            L->pyint[node_idx] = L->pyint[aux];
            if (v == BIR_VAL_NONE && L->node_tile[aux] < 0)
                v = l_shadow(L, aux, &L->pyint[node_idx]);
            if (v != BIR_VAL_NONE) return v;
        }
        l_err(L, 130, l_tok(L, node_idx),
              "local referenced before it produced a BIR value");
        return BIR_VAL_NONE;
    }
    case TN_SYM_MODULE:
    case TN_SYM_INTRINSIC:
    case TN_SYM_TYPE:
        /* Bare module / intrinsic / type names should not appear as
         * value expressions on their own; usually means the kernel
         * uses something not yet lowered. Report and continue. */
        l_err(L, 131, l_tok(L, node_idx),
              "bare module or intrinsic name in expression position");
        return BIR_VAL_NONE;
    case TN_SYM_UNBOUND:
    default:
        return BIR_VAL_NONE;
    }
}

/* Look up the BIR type of a value reference. Constants read the type
 * from the consts pool; instructions read it from the result type slot.
 * Lets BinOp dispatch between integer and floating-point operations and
 * lets pointer-plus-integer lower as a GEP. */

static uint32_t l_val_type(const tn_lower_t *L, uint32_t v)
{
    if (v == BIR_VAL_NONE) return L->t_i32;
    if (BIR_VAL_IS_CONST(v)) {
        uint32_t ci = BIR_VAL_INDEX(v);
        if (ci >= L->bir->num_consts) return L->t_i32;
        return L->bir->consts[ci].type;
    }
    uint32_t ii = BIR_VAL_INDEX(v);
    if (ii >= L->bir->num_insts) return L->t_i32;
    return L->bir->insts[ii].type;
}

static int l_type_kind(const tn_lower_t *L, uint32_t type_idx)
{
    if (type_idx >= L->bir->num_types) return -1;
    return L->bir->types[type_idx].kind;
}

static int l_is_int(const tn_lower_t *L, uint32_t v)
{
    return l_type_kind(L, l_val_type(L, v)) == BIR_TYPE_INT;
}

static uint32_t l_tjoin(tn_lower_t *L, uint32_t a, uint32_t b)
{
    if (a == b) return a;
    if ((a == L->t_i32 && b == L->t_f32) ||
        (a == L->t_f32 && b == L->t_i32))
        return L->t_f32;
    return BIR_VAL_NONE;
}

static uint32_t l_cast(tn_lower_t *L, uint32_t v, uint32_t dst)
{
    uint32_t src = l_val_type(L, v);
    if (src == dst) return v;
    if (src != L->t_i32 || dst != L->t_f32)
        return BIR_VAL_NONE;
    uint32_t inst = l_emit(L, BIR_SITOFP, dst, 0);
    l_op(L, inst, v);
    return inst;
}

/* Map a Triton BinOp subcode onto the matching BIR opcode, choosing
 * integer or floating-point flavour based on the operand types. The
 * pointer-plus-int case is handled separately because it lowers to
 * BIR_GEP rather than to BIR_ADD. */

static int l_bop_int(int bop)
{
    switch (bop) {
    case TN_BOP_ADD:    return BIR_ADD;
    case TN_BOP_SUB:    return BIR_SUB;
    case TN_BOP_MUL:    return BIR_MUL;
    case TN_BOP_FDIV:   return BIR_SDIV;
    case TN_BOP_MOD:    return BIR_SREM;
    case TN_BOP_AND:    return BIR_AND;
    case TN_BOP_OR:     return BIR_OR;
    case TN_BOP_XOR:    return BIR_XOR;
    case TN_BOP_SHL:    return BIR_SHL;
    case TN_BOP_SHR:    return BIR_ASHR;
    default:            return -1;
    }
}

static int l_bop_float(int bop)
{
    switch (bop) {
    case TN_BOP_ADD:    return BIR_FADD;
    case TN_BOP_SUB:    return BIR_FSUB;
    case TN_BOP_MUL:    return BIR_FMUL;
    case TN_BOP_DIV:    return BIR_FDIV;
    case TN_BOP_FDIV:   return BIR_FDIV;
    case TN_BOP_MOD:    return BIR_FREM;
    default:            return -1;
    }
}

/* Value-level binop: ptr+int -> GEP, float -> FADD..., int -> ADD... Shared
 * by l_binop, the per-element tile path and `x op= y`. As in Python, `/` is
 * a float divide whatever goes in and `//` rounds down. */
static uint32_t l_emit_binop(tn_lower_t *L, int bop, uint32_t lhs, uint32_t rhs)
{
    if (lhs == BIR_VAL_NONE || rhs == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t lt = l_val_type(L, lhs), rt = l_val_type(L, rhs);
    int lk = l_type_kind(L, lt), rk = l_type_kind(L, rt);

    if (lk == BIR_TYPE_PTR || rk == BIR_TYPE_PTR) {
        uint32_t base = (lk == BIR_TYPE_PTR) ? lhs : rhs;
        uint32_t idx  = (lk == BIR_TYPE_PTR) ? rhs : lhs;
        uint32_t bt   = (lk == BIR_TYPE_PTR) ? lt  : rt;
        if (!l_is_int(L, idx)) return BIR_VAL_NONE;
        if (bop == TN_BOP_SUB && lk == BIR_TYPE_PTR) {
            /* ptr - n is ptr + (-n), so n is scaled like any other offset */
            uint32_t neg = l_emit(L, BIR_SUB, L->t_i32, 0);
            l_op(L, neg, l_const_i32(L, 0)); l_op(L, neg, idx);
            idx = neg;
        } else if (bop != TN_BOP_ADD) {
            return BIR_VAL_NONE;
        }
        uint32_t inst = l_emit(L, BIR_GEP, bt, 0);
        l_op(L, inst, base); l_op(L, inst, idx);
        return inst;
    }
    if (lk == BIR_TYPE_FLOAT || rk == BIR_TYPE_FLOAT || bop == TN_BOP_DIV) {
        int op = l_bop_float(bop);
        if (op < 0) return BIR_VAL_NONE;
        /* x * n with an int n: convert it, or the float op reads its bits */
        lhs = l_cast(L, lhs, L->t_f32);
        rhs = l_cast(L, rhs, L->t_f32);
        if (lhs == BIR_VAL_NONE || rhs == BIR_VAL_NONE) return BIR_VAL_NONE;
        uint32_t inst = l_emit(L, op, L->t_f32, 0);
        l_op(L, inst, lhs); l_op(L, inst, rhs);
        if (bop != TN_BOP_FDIV) return inst;
        uint32_t fl = l_emit(L, BIR_FLOOR, L->t_f32, 0);
        l_op(L, fl, inst);
        return fl;
    }
    int op = l_bop_int(bop);
    if (op < 0) return BIR_VAL_NONE;
    uint32_t inst = l_emit(L, op, L->t_i32, 0);
    l_op(L, inst, lhs); l_op(L, inst, rhs);
    return inst;
}

static void l_bop_err(tn_lower_t *L, uint32_t node, uint32_t a, uint32_t b)
{
    int ptr = l_type_kind(L, l_val_type(L, a)) == BIR_TYPE_PTR ||
              l_type_kind(L, l_val_type(L, b)) == BIR_TYPE_PTR;
    l_err(L, 132, l_tok(L, node),
          ptr ? "a pointer only takes + or - with an int offset"
              : "binop not yet lowered");
}

/* Both x op y and x op= y can be Python integer expressions. Rank alone
 * can't tell them apart from a kernel argument or a program id. Tile
 * elements go straight to l_emit_binop, even when unrolled to constants. */
static uint32_t l_binop(tn_lower_t *L, uint32_t node, int bop)
{
    if (l_nkids(&L->parser->nodes[node]) < 2) return BIR_VAL_NONE;
    uint32_t lhs = l_kid(L, node, 0), rhs = l_kid(L, node, 1);
    uint32_t a = l_expr(L, lhs);
    uint32_t b = l_expr(L, rhs);
    if (a == BIR_VAL_NONE || b == BIR_VAL_NONE) return BIR_VAL_NONE;

    uint32_t val = l_emit_binop(L, bop, a, b);
    if (val == BIR_VAL_NONE) {
        l_bop_err(L, node, a, b);
        return BIR_VAL_NONE;
    }
    L->pyint[node] = L->pyint[lhs] && L->pyint[rhs] && bop != TN_BOP_DIV;
    if (!L->pyint[node] || (bop != TN_BOP_FDIV && bop != TN_BOP_MOD))
        return val;

    /* Python rounds down if the nonzero remainder and divisor differ in sign. */
    uint32_t rem = bop == TN_BOP_MOD ? val : l_emit_binop(L, TN_BOP_MOD, a, b);
    uint32_t zero = l_const_i32(L, 0);
    uint32_t sign = l_emit_binop(L, TN_BOP_XOR, rem, b);
    uint32_t neg = l_emit(L, BIR_ICMP, L->t_i32, BIR_ICMP_SLT);
    l_op(L, neg, sign); l_op(L, neg, zero);
    uint32_t nz = l_emit(L, BIR_ICMP, L->t_i32, BIR_ICMP_NE);
    l_op(L, nz, rem); l_op(L, nz, zero);
    uint32_t adj = l_emit_binop(L, TN_BOP_AND, neg, nz);
    if (bop == TN_BOP_FDIV)
        return l_emit_binop(L, TN_BOP_SUB, val, adj);

    uint32_t add = l_emit(L, BIR_SELECT, L->t_i32, 0);
    l_op(L, add, adj); l_op(L, add, b); l_op(L, add, zero);
    return l_emit_binop(L, TN_BOP_ADD, rem, add);
}

/* Comparison nodes lower to BIR_ICMP or BIR_FCMP with the predicate
 * encoded in the instruction's subop slot. */

static uint32_t l_cmpv(tn_lower_t *L, uint32_t node_idx,
                       uint32_t lhs, uint32_t rhs)
{
    const tn_node_t *n = &L->parser->nodes[node_idx];
    if (lhs == BIR_VAL_NONE || rhs == BIR_VAL_NONE) return BIR_VAL_NONE;

    int lhs_kind = l_type_kind(L, l_val_type(L, lhs));
    int rhs_kind = l_type_kind(L, l_val_type(L, rhs));
    int is_float = (lhs_kind == BIR_TYPE_FLOAT || rhs_kind == BIR_TYPE_FLOAT);
    int pred;

    if (is_float) {
        switch (n->flags) {
        case TN_CMP_LT: pred = BIR_FCMP_OLT; break;
        case TN_CMP_LE: pred = BIR_FCMP_OLE; break;
        case TN_CMP_GT: pred = BIR_FCMP_OGT; break;
        case TN_CMP_GE: pred = BIR_FCMP_OGE; break;
        case TN_CMP_EQ: pred = BIR_FCMP_OEQ; break;
        case TN_CMP_NE: pred = BIR_FCMP_UNE; break;
        default:
            l_err(L, 135, l_tok(L, node_idx),
                  "comparison predicate not yet lowered for floats");
            return BIR_VAL_NONE;
        }
        lhs = l_cast(L, lhs, L->t_f32);  /* x < n with an int n */
        rhs = l_cast(L, rhs, L->t_f32);
        if (lhs == BIR_VAL_NONE || rhs == BIR_VAL_NONE) return BIR_VAL_NONE;
        uint32_t inst = l_emit(L, BIR_FCMP, L->t_i32, pred);
        l_op(L, inst, lhs);
        l_op(L, inst, rhs);
        return inst;
    }

    switch (n->flags) {
    case TN_CMP_LT: pred = BIR_ICMP_SLT; break;
    case TN_CMP_LE: pred = BIR_ICMP_SLE; break;
    case TN_CMP_GT: pred = BIR_ICMP_SGT; break;
    case TN_CMP_GE: pred = BIR_ICMP_SGE; break;
    case TN_CMP_EQ: pred = BIR_ICMP_EQ;  break;
    case TN_CMP_NE: pred = BIR_ICMP_NE;  break;
    default:
        l_err(L, 135, l_tok(L, node_idx),
              "comparison predicate not yet lowered");
        return BIR_VAL_NONE;
    }
    uint32_t inst = l_emit(L, BIR_ICMP, L->t_i32, pred);
    l_op(L, inst, lhs);
    l_op(L, inst, rhs);
    return inst;
}

static uint32_t l_compare(tn_lower_t *L, uint32_t node_idx)
{
    if (l_nkids(&L->parser->nodes[node_idx]) < 2) return BIR_VAL_NONE;
    uint32_t lhs = l_expr(L, l_kid(L, node_idx, 0));
    uint32_t rhs = l_expr(L, l_kid(L, node_idx, 1));
    return l_cmpv(L, node_idx, lhs, rhs);
}

static int l_is_mask(const tn_lower_t *L, uint32_t v)
{
    uint32_t stk[8];
    uint32_t sp = 0;
    int cmp = 0;
    stk[sp++] = v;
    KA_GUARD(g, 16);
    while (sp > 0 && g--) {
        uint32_t x = stk[--sp];
        if (x == BIR_VAL_NONE) return 0;
        if (BIR_VAL_IS_CONST(x)) {
            uint32_t ci = BIR_VAL_INDEX(x);
            if (ci >= L->bir->num_consts) return 0;
            const bir_const_t *C = &L->bir->consts[ci];
            if (l_type_kind(L, C->type) != BIR_TYPE_INT) return 0;
            if (C->d.ival != 0 && C->d.ival != 1) return 0;
            continue;
        }
        uint32_t ii = BIR_VAL_INDEX(x);
        if (ii >= L->bir->num_insts) return 0;
        const bir_inst_t *I = &L->bir->insts[ii];
        if (I->op == BIR_ICMP || I->op == BIR_FCMP) {
            cmp = 1;
            continue;
        }
        if (I->op != BIR_AND && I->op != BIR_OR && I->op != BIR_XOR)
            return 0;
        if (I->num_operands != 2 || sp + 2 > 8) return 0;
        stk[sp++] = I->operands[0];
        stk[sp++] = I->operands[1];
    }
    return sp == 0 && cmp;
}

static uint32_t l_unop(tn_lower_t *L, uint32_t node_idx)
{
    const tn_node_t *n = &L->parser->nodes[node_idx];
    if (l_is_imin(L, node_idx)) {
        L->pyint[node_idx] = 1;
        return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, INT32_MIN));
    }
    uint32_t kid = l_kid(L, node_idx, 0);
    uint32_t operand = l_expr(L, kid);
    if (operand == BIR_VAL_NONE) return BIR_VAL_NONE;
    L->pyint[node_idx] = L->pyint[kid];

    switch (n->flags) {
    case TN_UOP_POS:
        return operand;
    case TN_UOP_NEG: {
        /* Lower -x as 0 - x; BIR does not have a dedicated negate. */
        uint32_t ty = l_val_type(L, operand);
        if (l_type_kind(L, ty) == BIR_TYPE_FLOAT) {
            uint32_t fz = BIR_MAKE_CONST(bir_const_float(L->bir, ty, 0.0));
            uint32_t inst = l_emit(L, BIR_FSUB, ty, 0);
            l_op(L, inst, fz);
            l_op(L, inst, operand);
            return inst;
        }
        uint32_t zero = BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, 0));
        uint32_t inst = l_emit(L, BIR_SUB, L->t_i32, 0);
        l_op(L, inst, zero);
        l_op(L, inst, operand);
        return inst;
    }
    case TN_UOP_INV: {
        /* ~x as x XOR -1, or x XOR 1 on a mask. */
        int64_t bits = l_is_mask(L, operand) ? 1 : -1;
        uint32_t mone = BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, bits));
        uint32_t inst = l_emit(L, BIR_XOR, L->t_i32, 0);
        l_op(L, inst, operand);
        l_op(L, inst, mone);
        return inst;
    }
    default:
        l_err(L, 133, l_tok(L, node_idx),
              "unary operator not yet lowered");
        return BIR_VAL_NONE;
    }
}

static uint32_t l_pos_arg(tn_lower_t *L, uint32_t call_idx, int want)
{
    const tn_node_t *n = &L->parser->nodes[call_idx];
    uint32_t nk = l_nkids(n);
    int pos = 0;

    for (uint32_t i = 1; i < nk; i++) {
        uint32_t kid = l_kid(L, call_idx, i);
        if (L->parser->nodes[kid].kind == TN_NK_KEYWORD)
            continue;
        if (pos == want)
            return kid;
        pos++;
    }
    return 0;
}

static uint32_t l_math_type(tn_lower_t *L, uint32_t v)
{
    uint32_t ty = l_val_type(L, v);
    return l_type_kind(L, ty) == BIR_TYPE_FLOAT ? ty : L->t_f32;
}

/* BIR carries fabs, fmax and fmin but no int flavour of them, so an int
 * tl.abs, tl.maximum or tl.minimum lowers to the compare and select a C
 * compiler would spell it with and keeps its type. */
static uint32_t l_int_sel(tn_lower_t *L, uint32_t a, uint32_t b, int pred)
{
    uint32_t cmp = l_emit(L, BIR_ICMP, L->t_i32, pred);
    l_op(L, cmp, a);
    l_op(L, cmp, b);
    uint32_t r = l_emit(L, BIR_SELECT, L->t_i32, 0);
    l_op(L, r, cmp);
    l_op(L, r, a);
    l_op(L, r, b);
    return r;
}

static uint32_t l_math1(tn_lower_t *L, uint32_t call_idx, int op)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t ty = l_math_type(L, v);
    v = l_cast(L, v, ty);               /* an int argument is converted */
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t r = l_emit(L, op, ty, 0);
    l_op(L, r, v);
    return r;
}

/* tl.abs on an int is max(x, -x). */
static uint32_t l_abs(tn_lower_t *L, uint32_t call_idx)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    if (l_type_kind(L, l_val_type(L, v)) == BIR_TYPE_INT) {
        uint32_t zero = BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, 0));
        uint32_t neg = l_emit(L, BIR_SUB, L->t_i32, 0);
        l_op(L, neg, zero);
        l_op(L, neg, v);
        return l_int_sel(L, neg, v, BIR_ICMP_SGT);
    }
    uint32_t ty = l_math_type(L, v);
    v = l_cast(L, v, ty);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t r = l_emit(L, BIR_FABS, ty, 0);
    l_op(L, r, v);
    return r;
}

/* ipred selects the int path: -1 for float-only ops like fdiv. */
static uint32_t l_math2(tn_lower_t *L, uint32_t call_idx, int op, int ipred)
{
    uint32_t a0n = l_pos_arg(L, call_idx, 0);
    uint32_t a1n = l_pos_arg(L, call_idx, 1);
    if (a0n == 0 || a1n == 0) return BIR_VAL_NONE;
    uint32_t a0 = l_expr(L, a0n);
    uint32_t a1 = l_expr(L, a1n);
    if (a0 == BIR_VAL_NONE || a1 == BIR_VAL_NONE) return BIR_VAL_NONE;
    if (ipred >= 0 &&
        l_type_kind(L, l_val_type(L, a0)) == BIR_TYPE_INT &&
        l_type_kind(L, l_val_type(L, a1)) == BIR_TYPE_INT)
        return l_int_sel(L, a0, a1, ipred);
    uint32_t ty = l_math_type(L, a0);
    a0 = l_cast(L, a0, ty);             /* int arguments are converted */
    a1 = l_cast(L, a1, ty);
    if (a0 == BIR_VAL_NONE || a1 == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t r = l_emit(L, op, ty, 0);
    l_op(L, r, a0);
    l_op(L, r, a1);
    return r;
}

static uint32_t l_fmul_k(tn_lower_t *L, uint32_t v, double k)
{
    uint32_t c = BIR_MAKE_CONST(bir_const_float(L->bir, L->t_f32, k));
    uint32_t r = l_emit(L, BIR_FMUL, L->t_f32, 0);
    l_op(L, r, v);
    l_op(L, r, c);
    return r;
}

static uint32_t l_exp_nat(tn_lower_t *L, uint32_t call_idx)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    /* log2(e): implement exp(x) through BIR_EXP2. */
    uint32_t x = l_fmul_k(L, v, 1.4426950408889634);
    uint32_t r = l_emit(L, BIR_EXP2, L->t_f32, 0);
    l_op(L, r, x);
    return r;
}

static uint32_t l_log_nat(tn_lower_t *L, uint32_t call_idx)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t lg = l_emit(L, BIR_LOG2, L->t_f32, 0);
    l_op(L, lg, v);
    /* ln(2): convert BIR_LOG2 output back to natural log. */
    return l_fmul_k(L, lg, 0.6931471805599453);
}

static uint32_t l_sincos(tn_lower_t *L, uint32_t call_idx, int op)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    /* 1/(2*pi): convert radians to turns for BIR_SIN/BIR_COS. */
    uint32_t t = l_fmul_k(L, v, 0.15915494309189535);
    uint32_t r = l_emit(L, op, L->t_f32, 0);
    l_op(L, r, t);
    return r;
}

static uint32_t l_tan(tn_lower_t *L, uint32_t call_idx)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    /* 1/(2*pi): convert radians to turns for BIR_SIN/BIR_COS. */
    uint32_t t = l_fmul_k(L, v, 0.15915494309189535);
    uint32_t s = l_emit(L, BIR_SIN, L->t_f32, 0);
    l_op(L, s, t);
    uint32_t c = l_emit(L, BIR_COS, L->t_f32, 0);
    l_op(L, c, t);
    uint32_t r = l_emit(L, BIR_FDIV, L->t_f32, 0);
    l_op(L, r, s);
    l_op(L, r, c);
    return r;
}

static uint32_t l_tanh(tn_lower_t *L, uint32_t call_idx)
{
    uint32_t an = l_pos_arg(L, call_idx, 0);
    if (an == 0) return BIR_VAL_NONE;
    uint32_t v = l_expr(L, an);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    /* 2*log2(e): scale for tanh(x) = (exp(2x) - 1) / (exp(2x) + 1). */
    uint32_t x = l_fmul_k(L, v, 2.8853900817779268);
    uint32_t e2 = l_emit(L, BIR_EXP2, L->t_f32, 0);
    l_op(L, e2, x);
    uint32_t one = BIR_MAKE_CONST(bir_const_float(L->bir, L->t_f32, 1.0));
    uint32_t nm = l_emit(L, BIR_FSUB, L->t_f32, 0);
    l_op(L, nm, e2);
    l_op(L, nm, one);
    uint32_t dn = l_emit(L, BIR_FADD, L->t_f32, 0);
    l_op(L, dn, e2);
    l_op(L, dn, one);
    uint32_t r = l_emit(L, BIR_FDIV, L->t_f32, 0);
    l_op(L, r, nm);
    l_op(L, r, dn);
    return r;
}

/* The fill value of tl.full(shape, value, ...): the 2nd positional arg,
 * evaluated once and converted to the element type et. */

static uint32_t l_fill_val(tn_lower_t *L, uint32_t call, uint32_t et)
{
    uint32_t nk = l_nkids(&L->parser->nodes[call]);
    uint32_t vn = 0; int npos = 0;
    for (uint32_t i = 1; i < nk; i++) {
        uint32_t k = l_kid(L, call, i);
        if (L->parser->nodes[k].kind == TN_NK_KEYWORD) continue;
        if (++npos == 2) { vn = k; break; }
    }
    if (!vn) {
        l_err(L, 95, l_tok(L, call), "tl.full needs a positional fill value");
        return BIR_VAL_NONE;
    }
    uint32_t v = l_expr(L, vn);
    if (v == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t z = l_cast(L, v, et);
    if (z == BIR_VAL_NONE)
        l_err(L, 95, l_tok(L, call),
              "tl.full fill value does not match the tile dtype");
    return z;
}

/* tl.zeros and tl.full take the shape as a tuple and the dtype as dtype=;
 * sema reads nothing else, so any other spelling would lower as an int32
 * without a word. Refuse it instead. */
static int l_fill_args(tn_lower_t *L, uint32_t call, int id)
{
    uint32_t nk = l_nkids(&L->parser->nodes[call]);
    uint32_t want = (id == TN_TLI_FULL) ? 2u : 1u;
    uint32_t npos = 0;
    for (uint32_t i = 1; i < nk; i++) {
        uint32_t k = l_kid(L, call, i);
        if (L->parser->nodes[k].kind == TN_NK_KEYWORD) continue;
        if (npos == 0 && L->parser->nodes[k].kind != TN_NK_TUPLE) {
            l_err(L, 95, l_tok(L, call),
                  "tl.zeros/tl.full shape must be a tuple");
            return -1;
        }
        npos++;
    }
    if (npos > want) {
        l_err(L, 95, l_tok(L, call),
              "tl.zeros/tl.full dtype must be passed as dtype=");
        return -1;
    }
    return 0;
}

static uint32_t l_kwarg(tn_lower_t *L, uint32_t call, const char *name)
{
    uint32_t nk = l_nkids(&L->parser->nodes[call]);
    size_t len = strlen(name);
    for (uint32_t i = 1; i < nk; i++) {
        uint32_t kid = l_kid(L, call, i);
        const tn_node_t *kn = &L->parser->nodes[kid];
        const tn_tok_t *kt = l_tok(L, kid);
        if (kn->kind != TN_NK_KEYWORD || kt == NULL || l_nkids(kn) == 0)
            continue;
        if (kt->len == len &&
            memcmp(L->parser->lex->src + kt->off, name, len) == 0)
            return l_kid(L, kid, 0);
    }
    return 0;
}

static uint32_t l_argn(tn_lower_t *L, uint32_t call, const char *name, int pos)
{
    uint32_t k = l_kwarg(L, call, name);
    return k != 0 ? k : l_pos_arg(L, call, pos);
}

static uint32_t l_mcond(tn_lower_t *L, uint32_t call, uint32_t m)
{
    if (m == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t mty = l_val_type(L, m);
    if (l_type_kind(L, mty) != BIR_TYPE_INT) {
        l_err(L, 134, l_tok(L, call), "mask= must be an integer or bool");
        return BIR_VAL_NONE;
    }
    if (!BIR_VAL_IS_CONST(m)) {
        uint16_t mop = L->bir->insts[BIR_VAL_INDEX(m)].op;
        if (mop == BIR_ICMP || mop == BIR_FCMP) return m;
    }
    uint32_t c = l_emit(L, BIR_ICMP, L->t_i32, BIR_ICMP_NE);
    l_op(L, c, m);
    l_op(L, c, BIR_MAKE_CONST(bir_const_int(L->bir, mty, 0)));
    return c;
}

static uint32_t l_mld(tn_lower_t *L, uint32_t cond, uint32_t ptr,
                      uint32_t ety, uint32_t alt)
{
    uint32_t pre = L->cur_block;
    uint32_t brc = l_emit(L, BIR_BR_COND, L->t_void, 0);
    l_op(L, brc, cond);
    uint32_t ldb = l_new_block(L, "mask.load");
    l_op(L, brc, ldb);
    L->cur_block = ldb;
    uint32_t ld = l_emit(L, BIR_LOAD, ety, 0);
    l_op(L, ld, ptr);
    uint32_t br = l_emit(L, BIR_BR, L->t_void, 0);
    uint32_t end = l_new_block(L, "mask.end");
    l_op(L, br, end);
    l_op(L, brc, end);
    l_op(L, brc, end);
    L->cur_block = end;
    uint32_t phi = l_emit(L, BIR_PHI, ety, 0);
    l_op(L, phi, ldb); l_op(L, phi, ld);
    l_op(L, phi, pre); l_op(L, phi, alt);
    return phi;
}

static uint32_t l_mst(tn_lower_t *L, uint32_t cond, uint32_t val, uint32_t ptr)
{
    uint32_t brc = l_emit(L, BIR_BR_COND, L->t_void, 0);
    l_op(L, brc, cond);
    uint32_t stb = l_new_block(L, "mask.store");
    l_op(L, brc, stb);
    L->cur_block = stb;
    uint32_t st = l_emit(L, BIR_STORE, L->t_void, 0);
    l_op(L, st, val);
    l_op(L, st, ptr);
    uint32_t br = l_emit(L, BIR_BR, L->t_void, 0);
    uint32_t end = l_new_block(L, "mask.end");
    l_op(L, br, end);
    l_op(L, brc, end);
    l_op(L, brc, end);
    L->cur_block = end;
    return st;
}

static uint32_t l_zero(tn_lower_t *L, uint32_t ty)
{
    if (l_type_kind(L, ty) == BIR_TYPE_FLOAT)
        return BIR_MAKE_CONST(bir_const_float(L->bir, ty, 0.0));
    return BIR_MAKE_CONST(bir_const_int(L->bir, ty, 0));
}

static uint32_t l_load(tn_lower_t *L, uint32_t call)
{
    uint32_t pn = l_argn(L, call, "pointer", 0);
    uint32_t mn = l_argn(L, call, "mask", 1);
    uint32_t on = l_argn(L, call, "other", 2);
    uint32_t ptr = pn != 0 ? l_expr(L, pn) : BIR_VAL_NONE;
    if (ptr == BIR_VAL_NONE) return BIR_VAL_NONE;
    uint32_t pty = l_val_type(L, ptr);
    uint32_t ety = (l_type_kind(L, pty) == BIR_TYPE_PTR)
                   ? L->bir->types[pty].inner : L->t_i32;
    if (mn == 0) {
        uint32_t ld = l_emit(L, BIR_LOAD, ety, 0);
        l_op(L, ld, ptr);
        return ld;
    }
    uint32_t alt = l_zero(L, ety);
    if (on != 0) {
        uint32_t ov = l_expr(L, on);
        alt = (ov == BIR_VAL_NONE) ? BIR_VAL_NONE : l_cast(L, ov, ety);
        if (alt == BIR_VAL_NONE) {
            l_err(L, 134, l_tok(L, call),
                  "other= does not convert to the loaded type");
            return BIR_VAL_NONE;
        }
    }
    uint32_t cond = l_mcond(L, call, l_expr(L, mn));
    if (cond == BIR_VAL_NONE) return BIR_VAL_NONE;
    return l_mld(L, cond, ptr, ety, alt);
}

static uint32_t l_store(tn_lower_t *L, uint32_t call)
{
    uint32_t pn = l_argn(L, call, "pointer", 0);
    uint32_t vn = l_argn(L, call, "value", 1);
    uint32_t mn = l_argn(L, call, "mask", 2);
    uint32_t ptr = pn != 0 ? l_expr(L, pn) : BIR_VAL_NONE;
    uint32_t val = vn != 0 ? l_expr(L, vn) : BIR_VAL_NONE;
    if (ptr == BIR_VAL_NONE || val == BIR_VAL_NONE) return BIR_VAL_NONE;
    if (mn == 0) {
        uint32_t st = l_emit(L, BIR_STORE, L->t_void, 0);
        l_op(L, st, val);
        l_op(L, st, ptr);
        return st;
    }
    uint32_t cond = l_mcond(L, call, l_expr(L, mn));
    if (cond == BIR_VAL_NONE) return BIR_VAL_NONE;
    return l_mst(L, cond, val, ptr);
}

/* The start of tl.arange(start, end), positional or start=. */
static uint32_t l_arange_lo(tn_lower_t *L, uint32_t call)
{
    const tn_parse_t *P = L->parser;
    uint32_t nk = l_nkids(&P->nodes[call]);
    uint32_t lo = (nk >= 3) ? l_pos_arg(L, call, 0) : 0;
    for (uint32_t i = 1; i < nk; i++) {
        uint32_t kid = l_kid(L, call, i);
        const tn_node_t *kn = &P->nodes[kid];
        if (kn->kind != TN_NK_KEYWORD || l_nkids(kn) == 0) continue;
        const tn_tok_t *t = l_tok(L, kid);
        if (t && t->len == 5 && memcmp(P->lex->src + t->off, "start", 5) == 0)
            lo = l_kid(L, kid, 0);
    }
    return lo ? l_expr(L, lo) : l_const_i32(L, 0);
}

/* Lower a Call where the callee is an Attr that sema resolved to a
 * tl.* intrinsic. Scalar math lands here; rank-2 tile calls take the
 * materialised tile path below. */

static uint32_t l_intrinsic_call(tn_lower_t *L, uint32_t call_idx,
                                 int intrinsic_id)
{
    uint32_t nk = l_nkids(&L->parser->nodes[call_idx]);
    /* kids[0] is the callee (the Attr). Positional args start at index
     * 1. Keyword args appear as TN_NK_KEYWORD nodes. */
    if ((intrinsic_id == TN_TLI_MINIMUM || intrinsic_id == TN_TLI_MAXIMUM) && nk != 3) {
        char msg[80];
        (void)snprintf(msg, sizeof msg, "%s takes two arguments",
                       tn_intrinsic_name(intrinsic_id));
        l_err(L, 134, l_tok(L, call_idx), msg);
        return BIR_VAL_NONE;
    }
    if (intrinsic_id == TN_TLI_ABS && nk != 2) {
        l_err(L, 134, l_tok(L, call_idx), "abs takes one argument");
        return BIR_VAL_NONE;
    }
    switch (intrinsic_id) {
    case TN_TLI_PROGRAM_ID: {
        /* tl.program_id(axis=N) -> BIR_BLOCK_ID with subop=N. The axis
         * is positional or keyword; read the value from an integer
         * literal child either way. */
        int axis = 0;
        for (uint32_t i = 1; i < nk; i++) {
            uint32_t kid = l_kid(L, call_idx, i);
            const tn_node_t *kn = &L->parser->nodes[kid];
            uint32_t value = kid;
            if (kn->kind == TN_NK_KEYWORD && l_nkids(kn) > 0) {
                value = l_kid(L, kid, 0);
                kn = &L->parser->nodes[value];
            }
            if (!l_ifit(L, value)) return BIR_VAL_NONE;
            if (kn->kind == TN_NK_LITERAL && kn->flags == TN_LIT_INT)
                (void)l_ilit(L, value, &axis);
        }
        if (axis < 0) axis = 0;
        if (axis > 2) axis = 2;
        return l_emit(L, BIR_BLOCK_ID, L->t_i32, axis);
    }
    case TN_TLI_NUM_PROGRAMS: {
        int axis = 0;
        for (uint32_t i = 1; i < nk; i++) {
            uint32_t kid = l_kid(L, call_idx, i);
            const tn_node_t *kn = &L->parser->nodes[kid];
            uint32_t value = kid;
            if (kn->kind == TN_NK_KEYWORD && l_nkids(kn) > 0) {
                value = l_kid(L, kid, 0);
                kn = &L->parser->nodes[value];
            }
            if (!l_ifit(L, value)) return BIR_VAL_NONE;
            if (kn->kind == TN_NK_LITERAL && kn->flags == TN_LIT_INT)
                (void)l_ilit(L, value, &axis);
        }
        if (axis < 0) axis = 0;
        if (axis > 2) axis = 2;
        return l_emit(L, BIR_GRID_DIM, L->t_i32, axis);
    }

    case TN_TLI_ARANGE: {
        /* tl.arange(start, stop) produces the tile of indices. The
         * Triton-to-CUDA mapping is one thread per lane, so each thread
         * sees start plus its own lane id, BIR_THREAD_ID(0). */
        uint32_t lo = l_arange_lo(L, call_idx);
        if (lo == BIR_VAL_NONE) return BIR_VAL_NONE;
        uint32_t tid = l_emit(L, BIR_THREAD_ID, L->t_i32, 0);
        if (lo == l_const_i32(L, 0)) return tid;
        return l_emit_binop(L, TN_BOP_ADD, lo, tid);
    }

    case TN_TLI_LOAD:  return l_load(L, call_idx);
    case TN_TLI_STORE: return l_store(L, call_idx);

    case TN_TLI_CDIV: {
        /* cdiv(a, b) is ceiling division (a + b - 1) / b. Inlined
         * rather than given a dedicated BIR op; the existing
         * optimisation passes fold it. */
        if (nk < 3) return BIR_VAL_NONE;
        uint32_t a = l_expr(L, l_kid(L, call_idx, 1));
        uint32_t b = l_expr(L, l_kid(L, call_idx, 2));
        if (a == BIR_VAL_NONE || b == BIR_VAL_NONE) return BIR_VAL_NONE;
        if (!l_is_int(L, a) || !l_is_int(L, b)) {
            l_err(L, 134, l_tok(L, call_idx), "tl.cdiv arguments must be ints");
            return BIR_VAL_NONE;
        }
        uint32_t one = BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, 1));
        uint32_t bm1 = l_emit(L, BIR_SUB, L->t_i32, 0);
        l_op(L, bm1, b); l_op(L, bm1, one);
        uint32_t sum = l_emit(L, BIR_ADD, L->t_i32, 0);
        l_op(L, sum, a); l_op(L, sum, bm1);
        uint32_t div = l_emit(L, BIR_SDIV, L->t_i32, 0);
        l_op(L, div, sum); l_op(L, div, b);
        return div;
    }

    case TN_TLI_WHERE: {
        /* tl.where(cond, a, b) is the Triton spelling of a predicated
         * elementwise select. Rank-1 tiles lower through the scalar lane
         * model here; rank-2 fan-out belongs to the materialised tile path
         * and is deliberately not smuggled into this scalar lowerer. */
        uint32_t cn = l_pos_arg(L, call_idx, 0);
        uint32_t tn = l_pos_arg(L, call_idx, 1);
        uint32_t fn = l_pos_arg(L, call_idx, 2);
        if (cn == 0 || tn == 0 || fn == 0) {
            l_err(L, 134, l_tok(L, call_idx),
                  "tl.where expects condition, true value, false value");
            return BIR_VAL_NONE;
        }

        uint32_t cond = l_expr(L, cn);
        if (cond == BIR_VAL_NONE) return BIR_VAL_NONE;
        int ck = l_type_kind(L, l_val_type(L, cond));
        if (ck != BIR_TYPE_INT) {
            l_err(L, 134, l_tok(L, call_idx),
                  "tl.where condition must lower to an integer/bool mask");
            return BIR_VAL_NONE;
        }

        uint32_t tv = l_expr(L, tn);
        uint32_t fv = l_expr(L, fn);
        if (tv == BIR_VAL_NONE || fv == BIR_VAL_NONE) return BIR_VAL_NONE;

        uint32_t tty = l_val_type(L, tv);
        uint32_t fty = l_val_type(L, fv);
        uint32_t sty = l_tjoin(L, tty, fty);
        if (sty == BIR_VAL_NONE) {
            l_err(L, 134, l_tok(L, call_idx),
                  "tl.where value types not yet lowerable");
            return BIR_VAL_NONE;
        }
        tv = l_cast(L, tv, sty);
        fv = l_cast(L, fv, sty);
        if (tv == BIR_VAL_NONE || fv == BIR_VAL_NONE) return BIR_VAL_NONE;

        uint32_t inst = l_emit(L, BIR_SELECT, sty, 0);
        l_op(L, inst, cond);
        l_op(L, inst, tv);
        l_op(L, inst, fv);
        return inst;
    }

    case TN_TLI_EXP:     return l_exp_nat(L, call_idx);
    case TN_TLI_EXP2:    return l_math1(L, call_idx, BIR_EXP2);
    case TN_TLI_LOG:     return l_log_nat(L, call_idx);
    case TN_TLI_LOG2:    return l_math1(L, call_idx, BIR_LOG2);
    case TN_TLI_SIN:     return l_sincos(L, call_idx, BIR_SIN);
    case TN_TLI_COS:     return l_sincos(L, call_idx, BIR_COS);
    case TN_TLI_TAN:     return l_tan(L, call_idx);
    case TN_TLI_TANH:    return l_tanh(L, call_idx);
    case TN_TLI_SQRT:    return l_math1(L, call_idx, BIR_SQRT);
    case TN_TLI_RSQRT:   return l_math1(L, call_idx, BIR_RSQ);
    case TN_TLI_ABS:     return l_abs(L, call_idx);
    case TN_TLI_FLOOR:   return l_math1(L, call_idx, BIR_FLOOR);
    case TN_TLI_CEIL:    return l_math1(L, call_idx, BIR_CEIL);
    case TN_TLI_MAXIMUM: return l_math2(L, call_idx, BIR_FMAX, BIR_ICMP_SGT);
    case TN_TLI_MINIMUM: return l_math2(L, call_idx, BIR_FMIN, BIR_ICMP_SLT);
    case TN_TLI_FDIV:    return l_math2(L, call_idx, BIR_FDIV, -1);
    case TN_TLI_ZEROS:
    case TN_TLI_ZEROS_LIKE:
    case TN_TLI_FULL: {
        /* One thread is one lane, so a 1D zeros, zeros_like or full is
         * just its fill value: no buffer, no per-element stores. */
        if (intrinsic_id != TN_TLI_ZEROS_LIKE &&
            l_fill_args(L, call_idx, intrinsic_id))
            return BIR_VAL_NONE;
        int isf = l_tile_is_float(L, call_idx);
        uint32_t et = isf ? L->t_f32 : L->t_i32;
        if (intrinsic_id == TN_TLI_FULL) return l_fill_val(L, call_idx, et);
        return isf ? BIR_MAKE_CONST(bir_const_float(L->bir, L->t_f32, 0.0))
                   : l_const_i32(L, 0);
    }

    case TN_TLI_ASSUME:     /* hint: the condition is never lowered */
        if (nk != 2)
            l_err(L, 134, l_tok(L, call_idx), "tl.assume takes one condition");
        return BIR_VAL_NONE;

    case TN_TLI_DEBUG_BARRIER:
        if (nk != 1)
            l_err(L, 134, l_tok(L, call_idx), "tl.debug_barrier takes no arguments");
        return BIR_VAL_NONE;

    default: {
        /* Everything else is not yet lowered. The diagnostic includes
         * the intrinsic name so the missing one is clear. An id the
         * table does not name is a Python builtin the lowerer has no
         * intrinsic for (len, and range outside a for), and "tl.?"
         * names nothing, so report the builtin's own spelling there. */
        const char *nm = tn_intrinsic_name(intrinsic_id);
        char bname[64];
        int builtin = strcmp(nm, "?") == 0;
        if (builtin &&
            tn_tok_text(L->parser->lex, l_tok(L, l_kid(L, call_idx, 0)),
                        bname, (int)sizeof(bname)) > 0)
            nm = bname;
        char msg[128];
        snprintf(msg, sizeof(msg),
                 builtin ? "builtin '%s' not yet lowered"
                         : "intrinsic tl.%s not yet lowered in sitting one",
                 nm);
        l_err(L, 134, l_tok(L, call_idx), msg);
        return BIR_VAL_NONE;
    }
    }
}

/* ---- Rank-2 / tile materialisation (the tl.dot path) ----
 *
 * Once a kernel touches a 2-D tile, the lane-as-thread model is dropped
 * and the tile is unrolled. Block sizes are compile-time constants, so a
 * tile is an array of per-element BIR values: arange yields literal
 * indices, [:,None]/[None,:] reshape, ops fan out with broadcasting, and
 * tl.dot is a flat sum of products. It runs on one thread, since nothing
 * here reads thread_id. Tiles are capped at TN_TILE_MAX elements; past
 * that, lowering bails rather than emit a wall of instructions. */

static int l_tile(tn_lower_t *L, uint32_t node, int *out);
static int l_tmask(tn_lower_t *L, uint32_t call, uint32_t mn, int ti, int *out);

static uint32_t l_const_i32(tn_lower_t *L, int v){
    return BIR_MAKE_CONST(bir_const_int(L->bir, L->t_i32, (int64_t)v));
}
static int l_tile_is_float(tn_lower_t *L, uint32_t node){
    int dt = L->sema->node_shape[node].dtype;
    return dt==TN_TLI_FLOAT16 || dt==TN_TLI_FLOAT32 ||
           dt==TN_TLI_FLOAT64 || dt==TN_TLI_BFLOAT16;
}
static int l_tile_elems(const tn_tile_t *t){
    return (t->rank>=2) ? t->d0*t->d1 : t->d0;
}
/* element (r,c) with size-1 axes broadcasting. A rank-1 tile is a row
 * vector: it lines up with the trailing (column) axis, so [N] + [M,N]
 * runs across the rows, not down the columns. */
static uint32_t l_tile_get(const tn_tile_t *t, int r, int c){
    int cols = (t->rank>=2) ? t->d1 : t->d0;
    int rr = (t->rank>=2 && t->d0!=1) ? r : 0;
    int cc = (cols==1) ? 0 : c;
    int idx = rr*cols + cc;
    if (idx<0 || idx>=TN_TILE_MAX) return BIR_VAL_NONE;
    return t->elem[idx];
}
static int l_tile_alloc(tn_lower_t *L){
    if (L->n_tiles>=TN_TILE_POOL){
        l_err(L, 138, NULL, "too many tiles in one kernel");
        return -1;
    }
    return L->n_tiles++;
}
/* The values of a tile. A scratch-backed one is loaded here, so a reader
 * never sees the addresses and a later store does not change its copy. */
static int l_tile_load(tn_lower_t *L, int ti){
    if (!L->tile_pool[ti].mem) return ti;
    int vi=l_tile_alloc(L); if(vi<0) return -1;
    const tn_tile_t *S=&L->tile_pool[ti]; tn_tile_t *t=&L->tile_pool[vi];
    t->rank=S->rank; t->d0=S->d0; t->d1=S->d1; t->mem=0;
    int ne=l_tile_elems(S);
    for (int i=0;i<ne;i++){
        uint32_t ty=L->bir->types[l_val_type(L,S->elem[i])].inner;
        t->elem[i]=l_emit(L,BIR_LOAD,ty,0); l_op(L,t->elem[i],S->elem[i]);
    }
    return vi;
}
/* rank-0 operand becomes a 1x1 broadcast tile of the scalar value */
static int l_tile_operand(tn_lower_t *L, uint32_t node, int *out){
    if (L->sema->node_shape[node].rank == 0){
        int ti=l_tile_alloc(L); if(ti<0) return -1;
        tn_tile_t *t=&L->tile_pool[ti]; t->rank=2; t->d0=1; t->d1=1;
        t->elem[0]=l_expr(L,node);
        if (t->elem[0]==BIR_VAL_NONE) return -1;
        *out=ti; return 0;
    }
    return l_tile(L, node, out);
}

static int l_tile(tn_lower_t *L, uint32_t node, int *out){
    const tn_node_t *n = &L->parser->nodes[node];
    tn_shape_t sh = L->sema->node_shape[node];
    int rows = (sh.rank>=1) ? sh.dims[0] : 1;
    int cols = (sh.rank>=2) ? sh.dims[1] : 1;
    if (rows<=0 || cols<=0 || rows*cols>TN_TILE_MAX){
        l_err(L, 138, l_tok(L,node), "tile shape unsupported or too large");
        return -1;
    }
    switch (n->kind){
    case TN_NK_NAME: {
        int kind = L->sema->node_sym_kind[node];
        if (kind==TN_SYM_LOCAL || kind==TN_SYM_LOOPVAR){
            uint32_t aux = L->sema->node_sym_aux[node];
            if (aux<TN_MAX_NODES && L->node_tile[aux]>=0){
                *out=l_tile_load(L, L->node_tile[aux]);
                return (*out<0) ? -1 : 0;
            }
        }
        l_err(L, 130, l_tok(L,node), "tile local referenced before defined");
        return -1;
    }
    case TN_NK_SUBSCRIPT: {
        /* offs[:,None] / offs[None,:]: same elements as the child vec,
         * reshaped to the column/row shape sema inferred. */
        int ci; if (l_tile(L, l_kid(L,node,0), &ci)) return -1;
        int ne = l_tile_elems(&L->tile_pool[ci]);
        int ti = l_tile_alloc(L); if (ti<0) return -1;
        tn_tile_t *t=&L->tile_pool[ti], *child=&L->tile_pool[ci];
        t->rank=2; t->d0=rows; t->d1=cols;
        for (int i=0;i<ne && i<TN_TILE_MAX;i++) t->elem[i]=child->elem[i];
        *out=ti; return 0;
    }
    case TN_NK_COMPARE:
    case TN_NK_BINOP: {
        int la, ra;
        if (l_tile_operand(L, l_kid(L,node,0), &la)) return -1;
        if (l_tile_operand(L, l_kid(L,node,1), &ra)) return -1;
        int ti=l_tile_alloc(L); if(ti<0) return -1;
        tn_tile_t *t=&L->tile_pool[ti], *A=&L->tile_pool[la], *B=&L->tile_pool[ra];
        int bop=(int)n->flags;
        if (sh.rank>=2){
            t->rank=2; t->d0=rows; t->d1=cols;
            for (int r=0;r<rows;r++) for (int c=0;c<cols;c++)
                t->elem[r*cols+c]=(n->kind==TN_NK_COMPARE)
                    ? l_cmpv(L, node, l_tile_get(A,r,c), l_tile_get(B,r,c))
                    : l_emit_binop(L, bop, l_tile_get(A,r,c), l_tile_get(B,r,c));
        } else {
            /* rank-1 result: a row vector of rows elements, the same
             * layout as arange, so element c is the trailing-axis c. */
            t->rank=1; t->d0=rows; t->d1=1;
            for (int c=0;c<rows;c++)
                t->elem[c]=(n->kind==TN_NK_COMPARE)
                    ? l_cmpv(L, node, l_tile_get(A,0,c), l_tile_get(B,0,c))
                    : l_emit_binop(L, bop, l_tile_get(A,0,c), l_tile_get(B,0,c));
        }
        for (int i=0;i<l_tile_elems(t);i++) if (t->elem[i]==BIR_VAL_NONE){
            l_err(L,132,l_tok(L,node),"tile binop not yet lowered"); return -1; }
        *out=ti; return 0;
    }
    case TN_NK_CALL: {
        uint32_t callee=l_kid(L,node,0);
        if (L->sema->node_sym_kind[callee]!=TN_SYM_INTRINSIC){
            l_err(L,96,l_tok(L,node),"non-intrinsic tile call"); return -1; }
        int id=(int)L->sema->node_sym_aux[callee];
        uint32_t nk=l_nkids(n);
        if (id==TN_TLI_ARANGE){
            uint32_t lo=l_arange_lo(L,node); if(lo==BIR_VAL_NONE) return -1;
            int ti=l_tile_alloc(L); if(ti<0)return -1; tn_tile_t*t=&L->tile_pool[ti];
            t->rank=1; t->d0=rows; t->d1=1;
            for (int i=0;i<rows;i++){
                t->elem[i]=l_const_i32(L,i);
                if (lo!=l_const_i32(L,0)) t->elem[i]=l_emit_binop(L,TN_BOP_ADD,lo,t->elem[i]);
            }
            *out=ti; return 0;
        }
        if (id==TN_TLI_ZEROS || id==TN_TLI_ZEROS_LIKE || id==TN_TLI_FULL){
            if (id!=TN_TLI_ZEROS_LIKE && l_fill_args(L,node,id)) return -1;
            int ti=l_tile_alloc(L); if(ti<0)return -1; tn_tile_t*t=&L->tile_pool[ti];
            t->rank=(sh.rank>=2)?2:1; t->d0=rows; t->d1=cols;
            int isf=l_tile_is_float(L,node);
            uint32_t z = isf ? BIR_MAKE_CONST(bir_const_float(L->bir,L->t_f32,0.0))
                             : l_const_i32(L,0);

            if (id==TN_TLI_FULL){
                z=l_fill_val(L,node,isf?L->t_f32:L->t_i32);
                if (z==BIR_VAL_NONE) return -1;
            }

            for (int i=0;i<rows*cols;i++) t->elem[i]=z;
            *out=ti; return 0;
        }
        if (id==TN_TLI_LOAD){
            uint32_t addr=0;
            for (uint32_t i=1;i<nk;i++){ uint32_t k=l_kid(L,node,i);
                if (L->parser->nodes[k].kind!=TN_NK_KEYWORD){ addr=k; break; } }
            int ai; if(l_tile(L,addr,&ai)) return -1;
            int ti=l_tile_alloc(L); if(ti<0)return -1;
            tn_tile_t *t=&L->tile_pool[ti], *A=&L->tile_pool[ai];
            t->rank=2; t->d0=rows; t->d1=cols;
            int ne=l_tile_elems(A);
            uint32_t mn=l_argn(L,node,"mask",1), on=l_argn(L,node,"other",2);
            int mi=-1, oi=-1;
            if (mn!=0 && l_tmask(L,node,mn,ai,&mi)) return -1;
            if (mn!=0 && on!=0 && l_tmask(L,node,on,ai,&oi)) return -1;
            for (int i=0;i<rows*cols;i++){
                uint32_t a=(i<ne)?A->elem[i]:BIR_VAL_NONE;
                uint32_t pty=l_val_type(L,a);  /* element type from the pointer's pointee */
                uint32_t dty=(l_type_kind(L,pty)==BIR_TYPE_PTR)? L->bir->types[pty].inner : L->t_i32;
                if (mi<0){
                    uint32_t ld=l_emit(L,BIR_LOAD,dty,0); l_op(L,ld,a);
                    t->elem[i]=ld;
                    continue;
                }
                int er=(sh.rank>=2)?i/cols:0, ec=(sh.rank>=2)?i%cols:i;
                uint32_t cond=l_mcond(L,node,l_tile_get(&L->tile_pool[mi],er,ec));
                uint32_t alt=(oi<0)?l_zero(L,dty)
                    :l_cast(L,l_tile_get(&L->tile_pool[oi],er,ec),dty);
                if (cond==BIR_VAL_NONE || alt==BIR_VAL_NONE){
                    l_err(L,134,l_tok(L,node),"mask= or other= not lowerable here");
                    return -1; }
                t->elem[i]=l_mld(L,cond,a,dty,alt);
            }
            *out=ti; return 0;
        }
        if (id==TN_TLI_DOT){
            int ai,bi;
            if (l_tile(L,l_kid(L,node,1),&ai)) return -1;
            if (l_tile(L,l_kid(L,node,2),&bi)) return -1;
            tn_tile_t *A=&L->tile_pool[ai], *B=&L->tile_pool[bi];
            /* [M,K] @ [K,N]: the inner dims must agree, or B's element
             * reads run past its end. */
            if (A->d1!=B->d0){
                l_err(L,138,l_tok(L,node),"tl.dot inner dimensions do not match");
                return -1; }
            int Md=A->d0, Kd=A->d1, Nd=B->d1;
            int ti=l_tile_alloc(L); if(ti<0)return -1; tn_tile_t*t=&L->tile_pool[ti];
            t->rank=2; t->d0=Md; t->d1=Nd;
            /* float vs int dot follows the loaded operand element type */
            int isf = (l_type_kind(L, l_val_type(L, A->elem[0]))==BIR_TYPE_FLOAT);
            uint32_t mty=isf?L->t_f32:L->t_i32;
            for (int m=0;m<Md;m++) for (int nn=0;nn<Nd;nn++){
                uint32_t acc=BIR_VAL_NONE;
                for (int k=0;k<Kd;k++){
                    uint32_t pr=l_emit(L, isf?BIR_FMUL:BIR_MUL, mty, 0);
                    l_op(L,pr,A->elem[m*Kd+k]); l_op(L,pr,B->elem[k*Nd+nn]);
                    if (acc==BIR_VAL_NONE) acc=pr;
                    else { uint32_t s=l_emit(L, isf?BIR_FADD:BIR_ADD, mty, 0);
                           l_op(L,s,acc); l_op(L,s,pr); acc=s; }
                }
                t->elem[m*Nd+nn]=acc;
            }
            *out=ti; return 0;
        }
        l_err(L,95,l_tok(L,node),"tile intrinsic not yet lowered");
        return -1;
    }
    default:
        l_err(L,97,l_tok(L,node),"tile expression kind not lowered");
        return -1;
    }
}

/* Shape of a lowered tile, in the terms the broadcast check uses. Taken
 * from the tile itself: the sema shape of a pointer expression is not the
 * tile's [M,N] shape. */
static tn_shape_t l_tile_shape(const tn_tile_t *t){
    tn_shape_t sh = {0};
    sh.rank = (uint8_t)t->rank;
    sh.dims[0] = t->d0;
    if (t->rank >= 2) sh.dims[1] = t->d1;
    return sh;
}

/* Can shape v broadcast to shape a? Trailing axes line up, a size-1 axis
 * expands, and an unknown (-1) dim is given the benefit of the doubt. */
static int l_bcast_to(tn_shape_t v, tn_shape_t a){
    if (v.rank > a.rank) return 0;
    for (int i=0;i<v.rank;i++){
        int vd=v.dims[v.rank-1-i], ad=a.dims[a.rank-1-i];
        if (vd==1 || vd==-1 || ad==-1 || vd==ad) continue;
        return 0;
    }
    return 1;
}

/* tl.store(addr_tile, value_tile): one BIR_STORE per element. */
static void l_store_tile(tn_lower_t *L, uint32_t call_node){
    uint32_t nk=l_nkids(&L->parser->nodes[call_node]);
    uint32_t addr=0, val=0; int pos=0;
    for (uint32_t i=1;i<nk;i++){ uint32_t k=l_kid(L,call_node,i);
        if (L->parser->nodes[k].kind==TN_NK_KEYWORD) continue;
        if (pos==0) addr=k; else if (pos==1) val=k; pos++; }
    int ai,vi; if(l_tile(L,addr,&ai)) return; if(l_tile(L,val,&vi)) return;
    tn_tile_t *A=&L->tile_pool[ai], *V=&L->tile_pool[vi];
    /* The value broadcasts to the address shape (trailing axes, size-1
     * expands). Anything else, like [M,1] into [M] or [M,N] into [N],
     * has no element-wise meaning, so refuse it. */
    tn_shape_t ash=l_tile_shape(A), vsh=l_tile_shape(V);
    if (!l_bcast_to(vsh, ash)){
        l_err(L,138,l_tok(L,call_node),"tl.store value does not broadcast to the address shape");
        return; }
    int ar=(ash.rank>=2)?ash.dims[0]:1, ac=(ash.rank>=2)?ash.dims[1]:ash.dims[0];
    int ne=ar*ac;
    uint32_t mn=l_argn(L,call_node,"mask",2);
    int mi=-1;
    if (mn!=0 && l_tmask(L,call_node,mn,ai,&mi)) return;
    for (int i=0;i<ne;i++){
        uint32_t vval=l_tile_get(V, i/ac, i%ac);
        if (vval==BIR_VAL_NONE){
            l_err(L,138,l_tok(L,call_node),"tl.store value element out of range"); return; }
        if (mi>=0){
            uint32_t cond=l_mcond(L,call_node,l_tile_get(&L->tile_pool[mi],i/ac,i%ac));
            if (cond==BIR_VAL_NONE) return;
            (void)l_mst(L,cond,vval,A->elem[i]);
            continue;
        }
        uint32_t st=l_emit(L,BIR_STORE,L->t_void,0);
        l_op(L,st,vval); l_op(L,st,A->elem[i]);
    }
}

static int l_tmask(tn_lower_t *L, uint32_t call, uint32_t mn, int ti, int *out)
{
    if (l_tile_operand(L, mn, out)) return -1;
    if (!l_bcast_to(l_tile_shape(&L->tile_pool[*out]),
                    l_tile_shape(&L->tile_pool[ti]))) {
        l_err(L, 138, l_tok(L, call),
              "mask= or other= does not broadcast to the tile shape");
        return -1;
    }
    return 0;
}

/* Does any node in this subtree carry a rank-2 shape? Decides whether
 * the kernel uses the tile (materialise/unroll) lowering path. */
static int l_subtree_has_rank2(tn_lower_t *L, uint32_t node){
    if (node==0 || node>=L->parser->num_nodes) return 0;
    if (L->sema->node_shape[node].rank >= 2) return 1;
    uint32_t nk=l_nkids(&L->parser->nodes[node]);
    for (uint32_t i=0;i<nk;i++)
        if (l_subtree_has_rank2(L, l_kid(L,node,i))) return 1;
    return 0;
}

static uint32_t l_call(tn_lower_t *L, uint32_t node_idx)
{
    const tn_node_t *n = &L->parser->nodes[node_idx];
    if (l_nkids(n) == 0) return BIR_VAL_NONE;

    uint32_t callee = l_kid(L, node_idx, 0);
    int kind = L->sema->node_sym_kind[callee];
    if (kind == TN_SYM_INTRINSIC) {
        int id = (int)L->sema->node_sym_aux[callee];
        return l_intrinsic_call(L, node_idx, id);
    }

    l_err(L, 135, l_tok(L, node_idx),
          "non-intrinsic call not yet lowered");
    return BIR_VAL_NONE;
}

static uint32_t l_expr(tn_lower_t *L, uint32_t node_idx)
{
    if (node_idx == 0 || node_idx >= L->parser->num_nodes) return BIR_VAL_NONE;
    if (!l_shape_supported(L, node_idx)) return BIR_VAL_NONE;
    const tn_node_t *n = &L->parser->nodes[node_idx];

    switch (n->kind) {
    case TN_NK_LITERAL:  return l_lit(L, node_idx);
    case TN_NK_NAME:     return l_name(L, node_idx);
    case TN_NK_BINOP:    return l_binop(L, node_idx, (int)n->flags);
    case TN_NK_UNOP:     return l_unop(L, node_idx);
    case TN_NK_CALL:     return l_call(L, node_idx);
    case TN_NK_COMPARE:  return l_compare(L, node_idx);
    case TN_NK_TUPLE:
    case TN_NK_LIST:
    case TN_NK_SUBSCRIPT:
    case TN_NK_SLICE:
    case TN_NK_ATTR:
    case TN_NK_IFEXPR:
    case TN_NK_BOOLOP:
        l_err(L, 136, l_tok(L, node_idx),
              "expression kind not yet lowered in sitting two");
        return BIR_VAL_NONE;
    case TN_NK_EXPR_SPAN:
        l_err(L, 137, l_tok(L, node_idx),
              "opaque expression span left over from parser");
        return BIR_VAL_NONE;
    default:
        return BIR_VAL_NONE;
    }
}

/* ---- Statement lowering ---- */

static void l_stmt(tn_lower_t *L, uint32_t node_idx);

/* Would rebinding decl here have to carry a value round the loop? */
static int l_carry(tn_lower_t *L, uint32_t tgt, uint32_t decl)
{
    if (L->node_val[decl] == BIR_VAL_NONE && L->node_tile[decl] < 0) {
        uint8_t pyint;      /* a parameter is live before the loop */
        if (L->loopd == 0 || l_shadow(L, decl, &pyint) == BIR_VAL_NONE)
            return 0;
    } else if (L->vald[decl] >= L->loopd) {
        return 0;
    }
    l_err(L, 141, l_tok(L, tgt),
          "loop-carried reassignment not yet lowered");
    return 1;
}

/* Inside an if, keep what decl holds before it changes. */
static void l_note(tn_lower_t *L, uint32_t decl)
{
    if (L->ifd == 0 || decl >= TN_MAX_NODES) return;
    for (uint32_t i = L->bind_lo; i < L->n_binds; i++)
        if (L->binds[i].decl == decl) return;
    if (L->n_binds >= TN_MAX_BINDS) {
        l_err(L, 138, l_tok(L, decl), "too many names set inside an if");
        return;
    }
    tn_bind_t *b = &L->binds[L->n_binds++];
    b->decl  = decl;
    b->val   = L->node_val[decl];
    b->tile  = L->node_tile[decl];
    b->pyint = L->pyint[decl];
    b->vald  = L->vald[decl];
}

static void l_rebnd(tn_lower_t *L, uint32_t tgt, uint32_t decl,
                    uint32_t v, uint8_t pyint)
{
    if (decl >= TN_MAX_NODES || l_carry(L, tgt, decl)) return;
    l_note(L, decl);
    L->node_val[decl] = v;
    L->pyint[decl] = pyint;
    L->node_tile[decl] = -1;
    L->vald[decl] = (uint8_t)L->loopd;
}

/* tl.zeros, tl.zeros_like and tl.full start an accumulator. */
static int l_is_fill(const tn_lower_t *L, uint32_t node)
{
    if (L->parser->nodes[node].kind != TN_NK_CALL) return 0;
    uint32_t fn = l_kid(L, node, 0);
    if (L->sema->node_sym_kind[fn] != TN_SYM_INTRINSIC) return 0;
    uint32_t id = L->sema->node_sym_aux[fn];
    return id == TN_TLI_ZEROS || id == TN_TLI_ZEROS_LIKE || id == TN_TLI_FULL;
}

/* Move a fill tile into scratch, so the accumulator survives a K-loop. */
static void l_tile_back(tn_lower_t *L, tn_tile_t *t)
{
    int ne = l_tile_elems(t);
    uint32_t et = l_val_type(L, t->elem[0]);
    uint32_t ept = (et == L->t_f32) ? L->t_ptr_f32 : L->t_ptr_i32;
    uint32_t arr = bir_type_array(L->bir, et, (uint32_t)ne);
    uint32_t base = l_emit(L, BIR_ALLOCA, bir_type_ptr(L->bir, arr, 0), 0);
    for (int i = 0; i < ne; i++) {
        uint32_t gep = l_emit(L, BIR_GEP, ept, 0);
        l_op(L, gep, base); l_op(L, gep, l_const_i32(L, i));
        uint32_t st = l_emit(L, BIR_STORE, L->t_void, 0);
        l_op(L, st, t->elem[i]); l_op(L, st, gep);
        t->elem[i] = gep;
    }
    t->mem = 1;
}

/* Can the values of V go into the scratch behind D? */
static int l_tile_fits(const tn_lower_t *L, const tn_tile_t *D,
                       const tn_tile_t *V)
{
    if (!D->mem || D->rank != V->rank || D->d0 != V->d0 || D->d1 != V->d1)
        return 0;
    uint32_t et = L->bir->types[l_val_type(L, D->elem[0])].inner;
    int ne = l_tile_elems(D);
    for (int i = 0; i < ne; i++)
        if (V->elem[i] == BIR_VAL_NONE || l_val_type(L, V->elem[i]) != et)
            return 0;
    return 1;
}

/* Bind a name to a tile. A name that already has scratch of the right shape
 * and type is stored through, which is what carries it round a loop. */
static void l_tile_bind(tn_lower_t *L, uint32_t node_idx, uint32_t tgt,
                        uint32_t value, int ti)
{
    uint32_t decl = (L->parser->nodes[tgt].kind == TN_NK_NAME)
                    ? L->sema->node_sym_aux[tgt] : node_idx;
    if (decl >= TN_MAX_NODES) return;
    tn_tile_t *t = &L->tile_pool[ti];
    int old = L->node_tile[decl];
    if (old >= 0 && l_tile_fits(L, &L->tile_pool[old], t)) {
        int ne = l_tile_elems(t);
        for (int i = 0; i < ne; i++) {
            uint32_t st = l_emit(L, BIR_STORE, L->t_void, 0);
            l_op(L, st, t->elem[i]); l_op(L, st, L->tile_pool[old].elem[i]);
        }
        return;
    }
    if (l_carry(L, tgt, decl)) return;
    if (l_is_fill(L, value)) l_tile_back(L, t);
    l_note(L, decl);
    L->node_val[decl] = BIR_VAL_NONE;
    L->node_tile[decl] = ti;
    L->vald[decl] = (uint8_t)L->loopd;
}

/* A tile bound in a loop body belongs to the enclosing level once the loop
 * is done, and its scratch, set up in the body, is not written again. */
static void l_tile_exit(tn_lower_t *L)
{
    for (uint32_t i = 0; i < L->parser->num_nodes && i < TN_MAX_NODES; i++) {
        if (L->node_tile[i] < 0 || L->vald[i] <= L->loopd) continue;
        l_note(L, i);
        L->node_tile[i] = l_tile_load(L, L->node_tile[i]);
        L->vald[i] = (uint8_t)L->loopd;
    }
}

/* a, b = x, y. Every value is read before any name is bound, as in
 * Python, so a, b = b, a swaps. */
#define TN_UNPACK_MAX 8

static void l_unpack(tn_lower_t *L, uint32_t node_idx)
{
    uint32_t tgt = l_kid(L, node_idx, 0);
    uint32_t src = l_kid(L, node_idx, 1);
    const tn_node_t *s = &L->parser->nodes[src];
    uint32_t n = l_nkids(&L->parser->nodes[tgt]);
    uint32_t val[TN_UNPACK_MAX];
    int tile[TN_UNPACK_MAX];
    uint8_t pyint[TN_UNPACK_MAX];

    int ok = (s->kind == TN_NK_TUPLE || s->kind == TN_NK_LIST) &&
             l_nkids(s) == n && n <= TN_UNPACK_MAX;
    for (uint32_t i = 0; ok && i < n; i++)
        ok = L->parser->nodes[l_kid(L, tgt, i)].kind == TN_NK_NAME;
    if (!ok) {
        l_err(L, 139, l_tok(L, tgt),
              "only names unpack, from as many values, up to 8");
        return;
    }

    for (uint32_t i = 0; i < n && i < TN_UNPACK_MAX; i++) {
        uint32_t e = l_kid(L, src, i);
        val[i] = BIR_VAL_NONE;
        tile[i] = -1;
        pyint[i] = 0;
        if (L->tile_mode && L->sema->node_shape[e].rank >= 1) {
            if (l_tile(L, e, &tile[i]) != 0) return;
            continue;
        }
        val[i] = l_expr(L, e);
        if (val[i] == BIR_VAL_NONE) return;
        pyint[i] = L->pyint[e];
    }

    for (uint32_t i = 0; i < n && i < TN_UNPACK_MAX; i++) {
        uint32_t name = l_kid(L, tgt, i);
        if (tile[i] >= 0)
            l_tile_bind(L, node_idx, name, l_kid(L, src, i), tile[i]);
        else
            l_rebnd(L, name, L->sema->node_sym_aux[name], val[i], pyint[i]);
    }
}

static void l_assign(tn_lower_t *L, uint32_t node_idx)
{
    uint32_t value_node = l_kid(L, node_idx, 1);
    uint32_t tgt = l_kid(L, node_idx, 0);
    if (tgt && L->parser->nodes[tgt].kind == TN_NK_TUPLE) {
        l_unpack(L, node_idx);
        return;
    }
    if (tgt && L->parser->nodes[tgt].kind != TN_NK_NAME) {
        l_err(L, 139, l_tok(L, tgt), "assignment target kind not yet lowered");
        return;
    }
    /* In a tile kernel, a rank>=1 RHS materialises into a tile bound to
     * the name's declaring node; references resolve through node_tile. */
    if (L->tile_mode && L->sema->node_shape[value_node].rank >= 1){
        int ti;
        if (l_tile(L, value_node, &ti)==0)
            l_tile_bind(L, node_idx, tgt, value_node, ti);
        return;
    }
    uint32_t v = l_expr(L, value_node);
    if (v == BIR_VAL_NONE) return;
    if (tgt) {
        int k = L->sema->node_sym_kind[tgt];
        if (k == TN_SYM_LOCAL || k == TN_SYM_LOOPVAR) {
            l_rebnd(L, tgt, L->sema->node_sym_aux[tgt], v, L->pyint[value_node]);
            return;
        }
    }
    l_note(L, node_idx);
    L->node_val[node_idx] = v;
    L->pyint[node_idx] = L->pyint[value_node];
}

static void l_return(tn_lower_t *L, uint32_t node_idx)
{
    if (L->loopd > 0) {
        l_err(L, 138, l_tok(L, node_idx), "return inside a loop not yet lowered");
        return;
    }
    uint32_t inst = l_emit(L, BIR_RET, L->t_void, 0);
    uint32_t nk = l_nkids(&L->parser->nodes[node_idx]);
    if (nk > 0) {
        uint32_t v = l_expr(L, l_kid(L, node_idx, 0));
        if (v != BIR_VAL_NONE) l_op(L, inst, v);
    }
}

static int l_ended(const tn_lower_t *L)
{
    const bir_block_t *B = &L->bir->blocks[L->cur_block];
    return B->num_insts > 0 &&
           L->bir->insts[B->first_inst + B->num_insts - 1].op == BIR_RET;
}

/* Nothing after a return in the same block can run. */
static void l_block(tn_lower_t *L, uint32_t node_idx)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node_idx]);
    for (uint32_t i = 0; i < nk && !l_ended(L); i++) {
        l_stmt(L, l_kid(L, node_idx, i));
    }
}

/* Is v a constant <= 0? -1 reaches here as 0 - 1, not as a literal. */
static int l_npos(const tn_lower_t *L, uint32_t v)
{
    const bir_module_t *M = L->bir;
    uint32_t ops[2] = { v, BIR_VAL_NONE };
    int64_t k[2] = { 0, 0 };
    if (!BIR_VAL_IS_CONST(v)) {
        const bir_inst_t *I = &M->insts[BIR_VAL_INDEX(v)];
        if (I->op != BIR_SUB || I->num_operands != 2) return 0;
        ops[0] = I->operands[0]; ops[1] = I->operands[1];
    }
    for (int i = 0; i < 2 && ops[i] != BIR_VAL_NONE; i++) {
        if (!BIR_VAL_IS_CONST(ops[i])) return 0;
        const bir_const_t *C = &M->consts[BIR_VAL_INDEX(ops[i])];
        if (C->kind != BIR_CONST_INT) return 0;
        k[i] = C->d.ival;
    }
    return k[0] - k[1] <= 0;
}

/* Read the bounds of a range-like call: `range(...)`, `tl.range(...)`
 * or `tl.static_range(...)`. Only positional arguments are bounds;
 * step= is honoured as a keyword, and the scheduling hints (num_stages=
 * and the rest) are ignored. Returns 0 if a bound failed to lower. */
static int l_for_bounds(tn_lower_t *L, uint32_t iter,
                        uint32_t *start, uint32_t *stop, uint32_t *step)
{
    int nargs = 0;                     /* kid 0 is the 'range' callee */
    int has_kstep = 0;
    uint32_t kstep = BIR_VAL_NONE;
    for (uint32_t i = 1; i < l_nkids(&L->parser->nodes[iter]); i++) {
        uint32_t kid = l_kid(L, iter, i);
        if (L->parser->nodes[kid].kind == TN_NK_KEYWORD) {
            const tn_node_t *kn = &L->parser->nodes[kid];
            const tn_tok_t *kt = (kn->tok_off < L->parser->lex->num_tokens)
                                 ? &L->parser->lex->tokens[kn->tok_off] : NULL;
            if (kt && kt->len == 4 && l_nkids(kn) > 0 &&
                memcmp(L->parser->lex->src + kt->off, "step", 4) == 0) {
                has_kstep = 1;
                kstep = l_expr(L, l_kid(L, kid, 0));
            }
            continue;
        }
        nargs++;
    }
    if (nargs <= 1){ *start=l_const_i32(L,0); *stop=(nargs==1)?l_expr(L,l_kid(L,iter,1)):l_const_i32(L,0); *step=l_const_i32(L,1); }
    else if (nargs == 2){ *start=l_expr(L,l_kid(L,iter,1)); *stop=l_expr(L,l_kid(L,iter,2)); *step=l_const_i32(L,1); }
    else { *start=l_expr(L,l_kid(L,iter,1)); *stop=l_expr(L,l_kid(L,iter,2)); *step=l_expr(L,l_kid(L,iter,3)); }
    if (nargs < 3 && has_kstep) *step = kstep;
    return *start != BIR_VAL_NONE && *stop != BIR_VAL_NONE &&
           *step != BIR_VAL_NONE;
}

/* Lower `for k in range(start, stop, step)` or the `tl.range(...)` /
 * `tl.static_range(...)` spellings as a counted loop.
 *
 * The counter is a phi built by hand, not an alloca. Stashing k in an
 * alloca and letting mem2reg lift it to a phi (as the CUDA loops do)
 * fails here: mem2reg decides the counter never changes, folds it to its
 * start value, and the loop runs forever. Emitting the phi directly
 * avoids that, and the backends already copy a phi's value in along each
 * edge. Bodies are straight-line only, which is all the matmul K-loop
 * needs. */
static void l_for(tn_lower_t *L, uint32_t node_idx)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node_idx]);
    if (nk < 3) { l_err(L,99,l_tok(L,node_idx),"malformed for"); return; }
    uint32_t iter = l_kid(L, node_idx, 1);
    uint32_t body = l_kid(L, node_idx, 2);
    const tn_node_t *it = &L->parser->nodes[iter];
    if (it->kind != TN_NK_CALL){ l_err(L,99,l_tok(L,iter),"for iterable must be range()"); return; }
    uint32_t start, stop, step;
    if (!l_for_bounds(L, iter, &start, &stop, &step)) return;
    if (!l_is_int(L,start)||!l_is_int(L,stop)||!l_is_int(L,step)){ l_err(L,99,l_tok(L,iter),"range() arguments must be ints"); return; }
    const be_desc_t *be = be_active();
    if (be != NULL && strcmp(be->name, "tensix") == 0) {
        l_err(L, 541, l_tok(L, node_idx),
              "the Tensix SFPU path cannot express a for loop");
        return;
    }
    if (l_npos(L, step)) {
        l_err(L, 99, l_tok(L, iter), "range() with a zero or negative step not yet lowered");
        return;
    }

    /* Counter is a real phi (no alloca), so mem2reg cannot fold it; the
     * backend's phi edge-copies carry start in on the preheader edge and
     * the increment in on the back-edge. */
    uint32_t pre = L->cur_block;
    uint32_t br0 = l_emit(L, BIR_BR, L->t_void, 0);                 /* preheader -> head */

    uint32_t head = l_new_block(L, "for.head"); l_op(L, br0, head);
    L->cur_block = head;
    uint32_t kphi = l_emit(L, BIR_PHI, L->t_i32, 0);
    l_op(L, kphi, pre); l_op(L, kphi, start);                       /* [preheader: start] */
    uint32_t cond = l_emit(L, BIR_ICMP, L->t_i32, BIR_ICMP_SLT); l_op(L,cond,kphi); l_op(L,cond,stop);
    uint32_t brc = l_emit(L, BIR_BR_COND, L->t_void, 0); l_op(L,brc,cond);  /* [0]=cond */

    uint32_t bodyb = l_new_block(L, "for.body"); l_op(L, brc, bodyb);                   /* [1]=true */
    L->cur_block = bodyb;
    l_note(L, node_idx);
    L->node_val[node_idx] = kphi;          /* bind the loop variable k */
    L->vald[node_idx] = (uint8_t)(L->loopd + 1);
    L->loopd++;
    l_block(L, body);
    L->loopd--;
    l_tile_exit(L);
    uint32_t kn = l_emit(L, BIR_ADD, L->t_i32, 0); l_op(L,kn,kphi); l_op(L,kn,step);
    l_op(L, kphi, L->cur_block); l_op(L, kphi, kn);   /* phi back-edge pair [body: k+step] */
    uint32_t brh = l_emit(L, BIR_BR, L->t_void, 0); l_op(L,brh,head);       /* back-edge */

    uint32_t exitb = l_new_block(L, "for.exit"); l_op(L, brc, exitb);                   /* [2]=false */
    l_op(L, brc, exitb);
    L->cur_block = exitb;
}

/* ---- if/elif/else ----
 * Each arm is lowered from the names as they stood before the if. l_note
 * keeps the old value of what an arm changes, so swapping puts the names back
 * and leaves the arm's own values in binds[] for the join. */

static void l_bswap(tn_lower_t *L, uint32_t lo, uint32_t hi)
{
    for (uint32_t i = lo; i < hi; i++) {
        tn_bind_t *b = &L->binds[i], was = *b;
        b->val   = L->node_val[b->decl];
        b->tile  = L->node_tile[b->decl];
        b->pyint = L->pyint[b->decl];
        b->vald  = L->vald[b->decl];
        L->node_val[b->decl]  = was.val;
        L->node_tile[b->decl] = was.tile;
        L->pyint[b->decl]     = was.pyint;
        L->vald[b->decl]      = was.vald;
    }
}

/* What decl holds at the end of the arm noted in binds[lo, hi). An arm that
 * never set it leaves the old value. */
static tn_bind_t l_bget(tn_lower_t *L, uint32_t decl, uint32_t lo, uint32_t hi)
{
    tn_bind_t b;
    for (uint32_t i = lo; i < hi; i++)
        if (L->binds[i].decl == decl) return L->binds[i];
    b.decl  = decl;
    b.val   = L->node_val[decl];
    b.tile  = L->node_tile[decl];
    b.pyint = L->pyint[decl];
    b.vald  = L->vald[decl];
    if (b.val == BIR_VAL_NONE && b.tile < 0)
        b.val = l_shadow(L, decl, &b.pyint);
    return b;
}

static uint32_t l_phi2(tn_lower_t *L, uint32_t ba, uint32_t a,
                       uint32_t bb, uint32_t b)
{
    if (a == b) return a;
    uint32_t phi = l_emit(L, BIR_PHI, l_val_type(L, a), 0);
    l_op(L, phi, ba); l_op(L, phi, a);
    l_op(L, phi, bb); l_op(L, phi, b);
    return phi;
}

/* Give decl one value where the arms ending in blocks ba and bb meet. A name
 * that only one of them set stays unset, and using it later is an error. */
static void l_join(tn_lower_t *L, uint32_t ba, tn_bind_t a,
                   uint32_t bb, tn_bind_t b)
{
    int same = 1, ne = 0, ti = -1;
    if ((a.val == BIR_VAL_NONE && a.tile < 0) ||
        (b.val == BIR_VAL_NONE && b.tile < 0))
        return;
    if (a.tile >= 0 && b.tile >= 0) {
        const tn_tile_t *A = &L->tile_pool[a.tile], *B = &L->tile_pool[b.tile];
        same = A->rank == B->rank && A->d0 == B->d0 && A->d1 == B->d1 &&
               A->mem == B->mem;
        ne = same ? l_tile_elems(A) : 0;
        for (int i = 0; i < ne && same; i++)
            same = l_val_type(L, A->elem[i]) == l_val_type(L, B->elem[i]);
    } else {
        same = a.tile < 0 && b.tile < 0 &&
               l_val_type(L, a.val) == l_val_type(L, b.val);
    }
    if (!same) {
        l_err(L, 138, l_tok(L, a.decl),
              "the arms of an if leave this name with different types or shapes");
        return;
    }
    if (ne > 0) {
        ti = l_tile_alloc(L);
        if (ti < 0) return;
        tn_tile_t *T = &L->tile_pool[ti];
        const tn_tile_t *A = &L->tile_pool[a.tile], *B = &L->tile_pool[b.tile];
        T->rank = A->rank; T->d0 = A->d0; T->d1 = A->d1; T->mem = A->mem;
        for (int i = 0; i < ne; i++)
            T->elem[i] = l_phi2(L, ba, A->elem[i], bb, B->elem[i]);
    } else {
        a.val = l_phi2(L, ba, a.val, bb, b.val);
    }
    l_note(L, a.decl);
    L->node_val[a.decl]  = a.val;
    L->node_tile[a.decl] = ti;
    L->pyint[a.decl]     = (uint8_t)(a.pyint && b.pyint);
    L->vald[a.decl]      = (uint8_t)L->loopd;
}

/* The int v works out to, if that is known here. Nothing has been folded
 * yet, so `BLOCK_SIZE * 2 > 4` is still three instructions. */
static int l_known(const tn_lower_t *L, uint32_t v, int depth, int64_t *out)
{
    const bir_module_t *M = L->bir;
    int64_t a, b;
    if (BIR_VAL_IS_CONST(v)) {
        const bir_const_t *C = &M->consts[BIR_VAL_INDEX(v)];
        *out = C->d.ival;
        return C->kind == BIR_CONST_INT;
    }
    const bir_inst_t *I = &M->insts[BIR_VAL_INDEX(v)];
    if (depth == 0 || I->num_operands != 2 ||
        (I->op != BIR_ICMP && I->op != BIR_ADD && I->op != BIR_SUB &&
         I->op != BIR_MUL) ||
        !l_known(L, I->operands[0], depth - 1, &a) ||
        !l_known(L, I->operands[1], depth - 1, &b))
        return 0;
    if (I->op == BIR_ADD) { *out = (int32_t)(uint32_t)(a + b); return 1; }
    if (I->op == BIR_SUB) { *out = (int32_t)(uint32_t)(a - b); return 1; }
    if (I->op == BIR_MUL) { *out = (int32_t)(uint32_t)(a * b); return 1; }
    switch (I->subop) {
    case BIR_ICMP_SLT: *out = a <  b; return 1;
    case BIR_ICMP_SLE: *out = a <= b; return 1;
    case BIR_ICMP_SGT: *out = a >  b; return 1;
    case BIR_ICMP_SGE: *out = a >= b; return 1;
    case BIR_ICMP_EQ:  *out = a == b; return 1;
    case BIR_ICMP_NE:  *out = a != b; return 1;
    default:           return 0;
    }
}

/* The test of an if as a compare. *arm is 1 or 0 when the answer is known
 * here, and -1 when it takes a branch. */
static uint32_t l_test(tn_lower_t *L, uint32_t node, int *arm)
{
    int64_t k;
    *arm = -1;
    if (L->sema->node_shape[node].rank > 0) {
        l_err(L, 134, l_tok(L, node), "an if needs a scalar, not a tile");
        return BIR_VAL_NONE;
    }
    uint32_t v = l_expr(L, node);
    if (v == BIR_VAL_NONE) return v;
    if (l_known(L, v, 8, &k)) { *arm = (k != 0); return v; }
    int kind = l_type_kind(L, l_val_type(L, v));
    if (kind != BIR_TYPE_INT && kind != BIR_TYPE_FLOAT) {
        l_err(L, 134, l_tok(L, node), "an if needs a number or a bool");
        return BIR_VAL_NONE;
    }
    if (kind == BIR_TYPE_INT) return l_mcond(L, node, v);
    uint32_t c = l_emit(L, BIR_FCMP, L->t_i32, BIR_FCMP_UNE);
    l_op(L, c, v);
    l_op(L, c, l_zero(L, l_val_type(L, v)));
    return c;
}

/* End an arm. A tile set up in scratch here is loaded, since the other arm
 * has scratch of its own. Returns the branch to the join, or BIR_VAL_NONE
 * after a return. */
static uint32_t l_armend(tn_lower_t *L, uint32_t lo)
{
    if (l_ended(L)) return BIR_VAL_NONE;
    for (uint32_t i = lo; i < L->n_binds; i++) {
        uint32_t d = L->binds[i].decl;
        if (L->node_tile[d] >= 0 && L->node_tile[d] != L->binds[i].tile)
            L->node_tile[d] = l_tile_load(L, L->node_tile[d]);
    }
    return l_emit(L, BIR_BR, L->t_void, 0);
}

/* Join every name that binds[lo, mid), the arm ending in ba, or
 * binds[mid, hi), the one ending in bb, has set. An arm that returned does
 * not reach the join, so the other one decides alone. */
static void l_joins(tn_lower_t *L, uint32_t lo, uint32_t mid, uint32_t hi,
                    uint32_t ba, int reta, uint32_t bb, int retb)
{
    static tn_bind_t js[TN_MAX_BINDS][2];
    uint32_t nj = 0;
    for (uint32_t k = lo; k < hi; k++) {
        uint32_t d = L->binds[k].decl;
        int seen = 0;
        for (uint32_t m = lo; m < k && !seen; m++) seen = L->binds[m].decl == d;
        if (seen) continue;
        js[nj][0] = reta ? l_bget(L, d, mid, hi) : l_bget(L, d, lo, mid);
        js[nj][1] = retb ? js[nj][0] : l_bget(L, d, mid, hi);
        nj++;
    }
    /* binds[] is read by now. A join sets the name again, which an if
     * around this one has to note in its place. */
    L->n_binds = lo;
    for (uint32_t k = 0; k < nj; k++) l_join(L, ba, js[k][0], bb, js[k][1]);
}

/* Lower the if from kid i on. The kids are test, suite, test, suite, ...
 * and a lone suite at the end for else, so an elif is an if in the else. */
static void l_if(tn_lower_t *L, uint32_t node_idx, uint32_t i)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node_idx]);
    if (i >= nk) return;
    if (i + 1 == nk) { l_block(L, l_kid(L, node_idx, i)); return; }

    int arm;
    uint32_t cond = l_test(L, l_kid(L, node_idx, i), &arm);
    uint32_t suite = l_kid(L, node_idx, i + 1);
    if (cond == BIR_VAL_NONE) return;
    if (arm == 1) { l_block(L, suite); return; }
    if (arm == 0) { l_if(L, node_idx, i + 2); return; }

    uint32_t outer = L->bind_lo, lo = L->n_binds;
    uint32_t brc = l_emit(L, BIR_BR_COND, L->t_void, 0); l_op(L, brc, cond);
    uint32_t bb = L->cur_block, bre = BIR_VAL_NONE;     /* no else: straight on */
    int has_else = i + 2 < nk;

    uint32_t thenb = l_new_block(L, "if.then"); l_op(L, brc, thenb);
    L->cur_block = thenb;
    L->ifd++;
    L->bind_lo = lo;
    l_block(L, suite);
    uint32_t brt = l_armend(L, lo), ba = L->cur_block;
    uint32_t mid = L->n_binds;
    l_bswap(L, lo, mid);

    if (has_else) {
        uint32_t elseb = l_new_block(L, "if.else"); l_op(L, brc, elseb);
        L->cur_block = elseb;
        L->bind_lo = mid;
        l_if(L, node_idx, i + 2);
        bre = l_armend(L, mid); bb = L->cur_block;
    }
    uint32_t hi = L->n_binds;
    l_bswap(L, mid, hi);

    uint32_t endb = l_new_block(L, "if.end");
    if (!has_else) l_op(L, brc, endb);
    l_op(L, brc, endb);
    l_op(L, brt, endb);
    l_op(L, bre, endb);
    L->cur_block = endb;
    L->ifd--;
    L->bind_lo = outer;

    int reta = brt == BIR_VAL_NONE, retb = has_else && bre == BIR_VAL_NONE;
    if (reta && retb) {                     /* nothing gets here */
        (void)l_emit(L, BIR_RET, L->t_void, 0);
        L->n_binds = lo;
        return;
    }
    l_joins(L, lo, mid, hi, ba, reta, bb, retb);
}

static void l_stmt(tn_lower_t *L, uint32_t node_idx)
{
    if (node_idx == 0 || node_idx >= L->parser->num_nodes) return;
    const tn_node_t *n = &L->parser->nodes[node_idx];

    switch (n->kind) {
    case TN_NK_ASSIGN:    l_assign(L, node_idx);  break;
    case TN_NK_RETURN:    l_return(L, node_idx);  break;
    case TN_NK_EXPR_STMT: {
        if (l_nkids(n) > 0) {
            uint32_t expr = l_kid(L, node_idx, 0);
            const tn_node_t *en = &L->parser->nodes[expr];
            /* Bare string expression statement is a Python docstring.
             * Triton kernels routinely open with one; they have no
             * runtime meaning, so skip them silently. */
            if (en->kind == TN_NK_LITERAL && en->flags == TN_LIT_STRING) {
                break;
            }
            /* In a tile kernel, tl.store(addr_tile, value_tile) fans out
             * to one BIR_STORE per element. */
            if (L->tile_mode && en->kind == TN_NK_CALL && l_nkids(en) > 0){
                uint32_t callee = l_kid(L, expr, 0);
                if (L->sema->node_sym_kind[callee]==TN_SYM_INTRINSIC &&
                    (int)L->sema->node_sym_aux[callee]==TN_TLI_STORE){
                    l_store_tile(L, expr);
                    break;
                }
            }
            (void)l_expr(L, expr);
        }
        break;
    }
    case TN_NK_PASS:
        break;
    case TN_NK_BREAK:
    case TN_NK_CONTINUE:
        l_err(L, 138, l_tok(L, node_idx),
              n->kind == TN_NK_BREAK ? "break not yet lowered"
                                     : "continue not yet lowered");
        break;
    case TN_NK_BLOCK:    l_block(L, node_idx);    break;
    case TN_NK_AUG_ASSIGN: {
        /* Lower `x op= rhs` as `x = x op rhs`. Find the declaring node
         * of x so the resulting BIR value replaces the old one in the
         * node_val map. Only single-Name targets are handled; attribute
         * and subscript targets need separate machinery to address the
         * LHS slot rather than read it. */
        if (l_nkids(n) < 2) break;
        uint32_t target_idx = l_kid(L, node_idx, 0);
        uint32_t rhs_idx    = l_kid(L, node_idx, 1);
        const tn_node_t *tn = &L->parser->nodes[target_idx];
        if (tn->kind != TN_NK_NAME) {
            l_err(L, 139, l_tok(L, target_idx),
                  "AugAssign target kind not yet lowered");
            break;
        }

        /* Tile accumulator: acc += <tile>. acc is scratch-backed, so
         * this is read-add-write per element and persists across the
         * loop. */
        if (L->tile_mode && n->flags == TN_AUG_ADD){
            int tk=L->sema->node_sym_kind[target_idx];
            uint32_t aux=L->sema->node_sym_aux[target_idx];
            if ((tk==TN_SYM_LOCAL||tk==TN_SYM_LOOPVAR) && aux<TN_MAX_NODES &&
                L->node_tile[aux]>=0 && L->tile_pool[L->node_tile[aux]].mem){
                int ri; if (l_tile(L, rhs_idx, &ri)==0){
                    tn_tile_t *ACC=&L->tile_pool[L->node_tile[aux]], *R=&L->tile_pool[ri];
                    int ne=l_tile_elems(ACC);
                    for (int i=0;i<ne;i++){
                        uint32_t pty=l_val_type(L,ACC->elem[i]);
                        uint32_t dty=(l_type_kind(L,pty)==BIR_TYPE_PTR)?L->bir->types[pty].inner:L->t_f32;
                        int isf=(l_type_kind(L,dty)==BIR_TYPE_FLOAT);
                        uint32_t cur=l_emit(L,BIR_LOAD,dty,0); l_op(L,cur,ACC->elem[i]);
                        uint32_t add=l_emit(L, isf?BIR_FADD:BIR_ADD, dty,0); l_op(L,add,cur); l_op(L,add,R->elem[i]);
                        uint32_t st=l_emit(L,BIR_STORE,L->t_void,0); l_op(L,st,add); l_op(L,st,ACC->elem[i]);
                    }
                }
                break;
            }
        }

        /* Map TN_AUG_* onto TN_BOP_* to reuse l_emit_binop. */
        int bop = -1;
        switch (n->flags) {
        case TN_AUG_ADD:  bop = TN_BOP_ADD;  break;
        case TN_AUG_SUB:  bop = TN_BOP_SUB;  break;
        case TN_AUG_MUL:  bop = TN_BOP_MUL;  break;
        case TN_AUG_DIV:  bop = TN_BOP_DIV;  break;
        case TN_AUG_FDIV: bop = TN_BOP_FDIV; break;
        case TN_AUG_MOD:  bop = TN_BOP_MOD;  break;
        case TN_AUG_AND:  bop = TN_BOP_AND;  break;
        case TN_AUG_OR:   bop = TN_BOP_OR;   break;
        case TN_AUG_XOR:  bop = TN_BOP_XOR;  break;
        case TN_AUG_SHL:  bop = TN_BOP_SHL;  break;
        case TN_AUG_SHR:  bop = TN_BOP_SHR;  break;
        default:
            l_err(L, 140, l_tok(L, node_idx),
                  "AugAssign operator not yet lowered");
            break;
        }
        if (bop < 0) break;

        uint32_t inst = l_binop(L, node_idx, bop);
        if (inst == BIR_VAL_NONE) break;

        int kind = L->sema->node_sym_kind[target_idx];
        if (kind == TN_SYM_LOCAL || kind == TN_SYM_LOOPVAR)
            l_rebnd(L, target_idx, L->sema->node_sym_aux[target_idx],
                    inst, L->pyint[node_idx]);
        else if (kind == TN_SYM_PARAM)
            l_rebnd(L, target_idx, node_idx, inst, L->pyint[node_idx]);
        break;
    }
    case TN_NK_FOR:
        l_for(L, node_idx);
        break;
    case TN_NK_IF:
        l_if(L, node_idx, 0);
        break;
    case TN_NK_WHILE:
        l_err(L, 138, l_tok(L, node_idx),
              "while loops not yet lowered");
        break;
    default:
        break;
    }
}

/* ---- Parameter types from use ---- */

/* Python never says what anything is. Fine. I'll work it out myself. */

enum { PK_NONE, PK_INT, PK_FLT, PK_PTR };
enum { PF_DEM = 1, PF_BD = 2, PF_FD = 4 };
enum { PE_PTR = 1, PE_INT = 2, PE_FLT = 4, PE_IEL = 8 };

#define PI_PASSES 24

static int l_pkof(uint8_t ev)
{
    return (ev & PE_PTR) ? PK_PTR : (ev & PE_INT) ? PK_INT
         : (ev & PE_FLT) ? PK_FLT : PK_NONE;
}

static int l_pjn(int a, int b)
{
    if (a == PK_PTR || b == PK_PTR) return PK_PTR;
    if (a == PK_FLT || b == PK_FLT) return PK_FLT;
    return (a == PK_INT && b == PK_INT) ? PK_INT : PK_NONE;
}

static int l_ppar(const tn_lower_t *L, uint32_t node)
{
    uint32_t a;

    if (L->parser->nodes[node].kind != TN_NK_NAME
        || L->sema->node_sym_kind[node] != TN_SYM_PARAM) return -1;
    a = L->sema->node_sym_aux[node];
    return (a < 32 && !L->pcx[a]) ? (int)a : -1;
}

static int l_pset(uint8_t *at, uint8_t bits)
{
    if ((*at & bits) == bits) return 0;
    *at |= bits;
    return 1;
}

static int l_pintr(const tn_lower_t *L, uint32_t call)
{
    uint32_t callee;

    if (l_nkids(&L->parser->nodes[call]) == 0) return TN_TLI_NONE;
    callee = l_kid(L, call, 0);
    if (L->sema->node_sym_kind[callee] != TN_SYM_INTRINSIC) return TN_TLI_NONE;
    return (int)L->sema->node_sym_aux[callee];
}

static int l_pkcal(tn_lower_t *L, uint32_t node)
{
    uint32_t a, b;
    int id = l_pintr(L, node);

    switch (id) {
    case TN_TLI_ARANGE: case TN_TLI_PROGRAM_ID: case TN_TLI_NUM_PROGRAMS:
    case TN_TLI_CDIV: case TN_TLI_RANGE: case TN_TLI_STATIC_RANGE:
        return PK_INT;
    case TN_TLI_LOAD:
        a = l_argn(L, node, "pointer", 0);
        if (a == 0) return PK_FLT;
        b = L->pr[a];
        return (b < 32 && (L->pev[b] & PE_IEL)) ? PK_INT : PK_FLT;
    case TN_TLI_EXP: case TN_TLI_EXP2: case TN_TLI_LOG: case TN_TLI_LOG2:
    case TN_TLI_SQRT: case TN_TLI_RSQRT: case TN_TLI_SIN: case TN_TLI_COS:
    case TN_TLI_TAN: case TN_TLI_TANH: case TN_TLI_ERF: case TN_TLI_FDIV:
    case TN_TLI_ZEROS: case TN_TLI_FULL: case TN_TLI_ZEROS_LIKE:
        return PK_FLT;
    case TN_TLI_SUM: case TN_TLI_MAX: case TN_TLI_MIN: case TN_TLI_ABS:
        a = l_pos_arg(L, node, 0);
        return a ? L->pk[a] : PK_NONE;
    case TN_TLI_MAXIMUM: case TN_TLI_MINIMUM:
        a = l_pos_arg(L, node, 0);
        b = l_pos_arg(L, node, 1);
        return (a && b) ? l_pjn(L->pk[a], L->pk[b]) : PK_NONE;
    case TN_TLI_WHERE:
        a = l_argn(L, node, "x", 1);
        b = l_argn(L, node, "y", 2);
        return (a && b) ? l_pjn(L->pk[a], L->pk[b]) : PK_NONE;
    default:
        return PK_NONE;
    }
}

static int l_pkind(tn_lower_t *L, uint32_t node)
{
    const tn_node_t *n = &L->parser->nodes[node];
    uint32_t nk = l_nkids(n), a;
    int sk;

    switch (n->kind) {
    case TN_NK_LITERAL:
        return n->flags == TN_LIT_INT ? PK_INT
             : n->flags == TN_LIT_FLOAT ? PK_FLT : PK_NONE;
    case TN_NK_NAME:
        sk = L->sema->node_sym_kind[node];
        a = L->sema->node_sym_aux[node];
        if (sk == TN_SYM_LOOPVAR) return PK_INT;
        if (sk == TN_SYM_LOCAL && a < L->parser->num_nodes) return L->pk[a];
        if (sk == TN_SYM_PARAM && a < 32)
            return L->pcx[a] ? PK_INT : l_pkof(L->pev[a]);
        return PK_NONE;
    case TN_NK_UNOP:
        return nk > 0 ? L->pk[l_kid(L, node, 0)] : PK_NONE;
    case TN_NK_COMPARE:
    case TN_NK_BOOLOP:
        return PK_INT;
    case TN_NK_BINOP:
        if (nk < 2) return PK_NONE;
        if (n->flags == TN_BOP_DIV) return PK_FLT;
        return l_pjn(L->pk[l_kid(L, node, 0)], L->pk[l_kid(L, node, 1)]);
    case TN_NK_CALL:
        return l_pkcal(L, node);
    default:
        return PK_NONE;
    }
}

static int l_pdem(tn_lower_t *L, uint32_t node, int late)
{
    const tn_node_t *n = &L->parser->nodes[node];
    int ch = 0, p = l_ppar(L, node);
    uint32_t a, b, side, oth, d;

    if (p >= 0) {
        ch |= l_pset(&L->pev[p], PE_PTR);
        if (L->pr[node] != p) { L->pr[node] = (uint8_t)p; ch = 1; }
        return ch;
    }
    if (n->kind == TN_NK_NAME
        && L->sema->node_sym_kind[node] == TN_SYM_LOCAL) {
        d = L->sema->node_sym_aux[node];
        if (d >= L->parser->num_nodes) return 0;
        ch |= l_pset(&L->pf[d], PF_DEM);
        if (L->pr[node] != L->pr[d]) { L->pr[node] = L->pr[d]; ch = 1; }
        return ch;
    }
    if (n->kind != TN_NK_BINOP || l_nkids(n) < 2
        || (n->flags != TN_BOP_ADD && n->flags != TN_BOP_SUB)) return 0;
    a = l_kid(L, node, 0);
    b = l_kid(L, node, 1);
    if (L->pk[b] == PK_INT || L->pk[b] == PK_FLT) side = a;
    else if (L->pk[a] == PK_INT || L->pk[a] == PK_FLT) side = b;
    else if (L->pk[a] == PK_PTR) side = a;
    else if (L->pk[b] == PK_PTR) side = b;
    /* ptr + offsets or offsets + ptr? The left one's the pointer. Fight me. */
    else if (late) side = a;
    else return 0;
    oth = side == a ? b : a;
    ch |= l_pset(&L->pf[side], PF_DEM);
    if (L->pr[node] != L->pr[side]) { L->pr[node] = L->pr[side]; ch = 1; }
    p = l_ppar(L, oth);
    if (p >= 0) ch |= l_pset(&L->pev[p], PE_INT);
    return ch;
}

static int l_ppair(tn_lower_t *L, uint32_t s, uint32_t o)
{
    const tn_node_t *sn = &L->parser->nodes[s];
    int p = l_ppar(L, s), ok = L->pk[o], ch = 0;

    if (p >= 0) {
        if (ok == PK_PTR
            || (ok == PK_INT && L->parser->nodes[o].kind != TN_NK_LITERAL))
            ch |= l_pset(&L->pev[p], PE_INT);
        if (ok == PK_FLT) ch |= l_pset(&L->pev[p], PE_FLT);
        return ch;
    }
    if (ok == PK_FLT && L->pk[s] == PK_NONE
        && (sn->kind == TN_NK_BINOP || sn->kind == TN_NK_UNOP))
        ch |= l_pset(&L->pf[s], PF_FD);
    return ch;
}

static int l_ppas(tn_lower_t *L, uint32_t a, uint32_t b)
{
    uint32_t d;
    int ch = 0;

    if (L->parser->nodes[a].kind != TN_NK_NAME
        || L->sema->node_sym_kind[a] != TN_SYM_LOCAL) return ch;
    d = L->sema->node_sym_aux[a];
    if (d >= L->parser->num_nodes) return ch;
    if (L->pf[d] & PF_DEM) {
        ch |= l_pset(&L->pf[b], PF_DEM);
        if (L->pr[b] < 32 && L->pr[d] != L->pr[b]) {
            L->pr[d] = L->pr[b];
            ch = 1;
        }
    }
    if (L->pf[d] & PF_BD) ch |= l_pset(&L->pf[b], PF_BD);
    if (L->pk[d] == PK_NONE && L->pk[b] != PK_NONE) {
        L->pk[d] = L->pk[b];
        ch = 1;
    }
    return ch;
}

static int l_pnasg(tn_lower_t *L, uint32_t node)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node]), a, b, n;
    const tn_node_t *t, *v;
    int ch = 0;

    if (nk < 2) return 0;
    a = l_kid(L, node, 0);
    b = l_kid(L, node, 1);
    t = &L->parser->nodes[a];
    v = &L->parser->nodes[b];
    if (t->kind != TN_NK_TUPLE) return l_ppas(L, a, b);
    n = l_nkids(t);
    if ((v->kind != TN_NK_TUPLE && v->kind != TN_NK_LIST)
        || l_nkids(v) != n) return 0;
    for (uint32_t i = 0; i < n && i < 32; i++)
        ch |= l_ppas(L, l_kid(L, a, i), l_kid(L, b, i));
    return ch;
}

static int l_pnaug(tn_lower_t *L, uint32_t node)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node]), a, b;
    int ch = 0, p;

    if (nk < 2) return 0;
    a = l_kid(L, node, 0);
    b = l_kid(L, node, 1);
    if (L->pk[node] == PK_NONE && L->pk[a] != PK_NONE) {
        L->pk[node] = L->pk[a];
        ch = 1;
    }
    if (L->pf[node] & PF_BD) ch |= l_pset(&L->pf[a], PF_BD);
    if (!(L->pf[node] & PF_DEM)) return ch;
    ch |= l_pset(&L->pf[a], PF_DEM);
    if (L->pr[a] < 32 && L->pr[node] != L->pr[a]) {
        L->pr[node] = L->pr[a];
        ch = 1;
    }
    p = l_ppar(L, b);
    if (p >= 0) ch |= l_pset(&L->pev[p], PE_INT);
    return ch;
}

static int l_pncal(tn_lower_t *L, uint32_t node)
{
    uint32_t nk = l_nkids(&L->parser->nodes[node]), a, b;
    int ch = 0, id, p;

    id = l_pintr(L, node);
    if (id == TN_TLI_LOAD || id == TN_TLI_STORE) {
        a = l_argn(L, node, "pointer", 0);
        if (a) ch |= l_pset(&L->pf[a], PF_DEM);
        b = l_kwarg(L, node, "mask");
        if (b) ch |= l_pset(&L->pf[b], PF_BD);
        if (id == TN_TLI_LOAD && (L->pf[node] & PF_BD) && a
            && L->pr[a] < 32)
            ch |= l_pset(&L->pev[L->pr[a]], PE_IEL);
    } else if (id == TN_TLI_WHERE) {
        a = l_argn(L, node, "condition", 0);
        if (a) ch |= l_pset(&L->pf[a], PF_BD);
    } else if (id == TN_TLI_ARANGE || id == TN_TLI_RANGE
               || id == TN_TLI_STATIC_RANGE || id == TN_TLI_CDIV) {
        for (uint32_t i = 1; i < nk; i++) {
            p = l_ppar(L, l_kid(L, node, i));
            if (p >= 0) ch |= l_pset(&L->pev[p], PE_INT);
        }
    } else if (id == TN_TLI_EXP || id == TN_TLI_EXP2 || id == TN_TLI_LOG
               || id == TN_TLI_LOG2 || id == TN_TLI_SQRT
               || id == TN_TLI_RSQRT || id == TN_TLI_SIN
               || id == TN_TLI_COS || id == TN_TLI_TAN
               || id == TN_TLI_TANH || id == TN_TLI_ERF) {
        a = l_pos_arg(L, node, 0);
        p = a ? l_ppar(L, a) : -1;
        if (p >= 0) ch |= l_pset(&L->pev[p], PE_FLT);
        else if (a && L->pk[a] == PK_NONE) ch |= l_pset(&L->pf[a], PF_FD);
    }
    return ch;
}

static int l_pnode(tn_lower_t *L, uint32_t node, int late)
{
    const tn_node_t *n = &L->parser->nodes[node];
    uint32_t nk = l_nkids(n), a, b, d;
    int ch = 0, k, p;

    k = l_pkind(L, node);
    if (k != PK_NONE && n->kind != TN_NK_ASSIGN && L->pk[node] != k) {
        L->pk[node] = (uint8_t)k;
        ch = 1;
    }
    if (L->pf[node] & PF_DEM) ch |= l_pdem(L, node, late);

    switch (n->kind) {
    case TN_NK_ASSIGN:
        ch |= l_pnasg(L, node);
        break;
    case TN_NK_AUG_ASSIGN:
        ch |= l_pnaug(L, node);
        break;
    case TN_NK_NAME:
        if ((L->pf[node] & PF_BD)
            && L->sema->node_sym_kind[node] == TN_SYM_LOCAL) {
            d = L->sema->node_sym_aux[node];
            if (d < L->parser->num_nodes) ch |= l_pset(&L->pf[d], PF_BD);
        }
        break;
    case TN_NK_UNOP:
        if (nk < 1 || !(L->pf[node] & PF_FD)) break;
        a = l_kid(L, node, 0);
        p = l_ppar(L, a);
        if (p >= 0) ch |= l_pset(&L->pev[p], PE_FLT);
        else if (L->pk[a] == PK_NONE) ch |= l_pset(&L->pf[a], PF_FD);
        break;
    case TN_NK_BINOP:
    case TN_NK_COMPARE:
        if (nk < 2) break;
        a = l_kid(L, node, 0);
        b = l_kid(L, node, 1);
        ch |= l_ppair(L, a, b);
        ch |= l_ppair(L, b, a);
        if (!(L->pf[node] & PF_FD)) break;
        for (int s = 0; s < 2; s++) {
            uint32_t kid = s ? b : a;
            const tn_node_t *kn = &L->parser->nodes[kid];
            p = l_ppar(L, kid);
            if (p >= 0) ch |= l_pset(&L->pev[p], PE_FLT);
            else if (L->pk[kid] == PK_NONE
                     && (kn->kind == TN_NK_BINOP || kn->kind == TN_NK_UNOP))
                ch |= l_pset(&L->pf[kid], PF_FD);
        }
        break;
    case TN_NK_CALL:
        ch |= l_pncal(L, node);
        break;
    default:
        break;
    }
    return ch;
}

/* I'm a backend person. What am I doing in here. */
static void l_pinf(tn_lower_t *L, uint32_t fn)
{
    const tn_parse_t *P = L->parser;
    uint32_t lo = P->nodes[fn].tok_off;
    uint32_t hi = lo + P->nodes[fn].tok_len;
    int late = 0;

    memset(L->pev, 0, sizeof L->pev);
    for (uint32_t i = 0; i < P->num_nodes && i < TN_MAX_NODES; i++) {
        L->pk[i] = PK_NONE;
        L->pf[i] = 0;
        L->pr[i] = 0xFF;
    }
    for (int pass = 0; pass < PI_PASSES; pass++) {
        int ch = 0;
        for (uint32_t i = 0; i < P->num_nodes && i < TN_MAX_NODES; i++) {
            uint32_t at = (pass & 1) ? P->num_nodes - 1 - i : i;
            if (at == fn || P->nodes[at].tok_off < lo
                || P->nodes[at].tok_off >= hi) continue;
            ch |= l_pnode(L, at, late);
        }
        if (ch) continue;
        if (late) break;
        late = 1;
    }
}

/* ---- Function lowering ---- */

static void l_funcdef(tn_lower_t *L, uint32_t node_idx, int is_kernel)
{
    const tn_parse_t *P = L->parser;
    const tn_node_t *n = &P->nodes[node_idx];
    bir_module_t *M = L->bir;
    if (M->num_funcs >= BIR_MAX_FUNCS) {
        bir_pfull(M, BIR_P_FUNCS);
        return;
    }

    uint32_t fi = M->num_funcs++;
    bir_func_t *F = &M->funcs[fi];
    memset(F, 0, sizeof(*F));

    /* Function name from the IDENT token immediately after `def`. */
    uint32_t name_tok = n->tok_off;
    while (name_tok < P->lex->num_tokens &&
           P->lex->tokens[name_tok].kind != TN_TOK_IDENT) name_tok++;
    if (name_tok < P->lex->num_tokens) {
        const tn_tok_t *t = &P->lex->tokens[name_tok];
        F->name = bir_add_string(M, P->lex->src + t->off, t->len);
    }

    /* Collect parameters: each PARAM child becomes a BIR_PARAM unless
     * it is a constexpr-with-default, which is folded to a literal at
     * lower time and dropped from the runtime signature. param_remap
     * maps source-position to BIR-position; source-position matches the
     * kid index because params come before the body, so sema's
     * TN_SYM_PARAM aux lands in the same slot. */
    uint32_t nk = l_nkids(n);
    uint32_t param_types[32];
    int num_params = 0;
    for (int j = 0; j < 32; j++) {
        L->param_remap[j] = 0xFF;
        L->param_const[j] = -1;
        L->pcx[j] = 0;
    }
    for (uint32_t i = 0; i < nk && i < 32; i++) {
        uint32_t kid = l_kid(L, node_idx, i);
        uint32_t pkn = l_nkids(&P->nodes[kid]);
        if (P->nodes[kid].kind != TN_NK_PARAM) continue;
        for (uint32_t j = 0; j < pkn; j++) {
            uint32_t anno = l_kid(L, kid, j);
            if (L->sema->node_sym_kind[anno] == TN_SYM_TYPE
                && L->sema->node_sym_aux[anno] == TN_TLI_CONSTEXPR)
                L->pcx[i] = 1;
        }
    }
    l_pinf(L, node_idx);
    for (uint32_t i = 0; i < nk && i < 32 && num_params < 32; i++) {
        uint32_t kid = l_kid(L, node_idx, i);
        if (P->nodes[kid].kind == TN_NK_PARAM) {
            uint32_t pname_tok = P->nodes[kid].tok_off;
            while (pname_tok < P->lex->num_tokens &&
                   P->lex->tokens[pname_tok].kind != TN_TOK_IDENT)
                pname_tok++;
            int is_ptr = 0;
            if (pname_tok < P->lex->num_tokens) {
                const tn_tok_t *t = &P->lex->tokens[pname_tok];
                if (t->len >= 4 &&
                    memcmp(P->lex->src + t->off + t->len - 4,
                           "_ptr", 4) == 0) {
                    is_ptr = 1;
                }
            }
            /* If the param has an annotation child that resolves to
             * the constexpr type marker, treat the param as a plain
             * scalar i32 rather than a pointer. */
            int is_constexpr = 0;
            uint32_t pkn = l_nkids(&P->nodes[kid]);
            for (uint32_t j = 0; j < pkn; j++) {
                uint32_t anno = l_kid(L, kid, j);
                int akind = L->sema->node_sym_kind[anno];
                uint32_t aaux = L->sema->node_sym_aux[anno];
                if (akind == TN_SYM_TYPE && aaux == TN_TLI_CONSTEXPR) {
                    is_constexpr = 1;
                    break;
                }
            }
            int has_default = (L->sema->node_const_val[kid] >= 0);
            if (is_constexpr && has_default) {
                /* Fold the value, drop the param from the BIR signature.
                 * 0xFF in the remap tells l_name to return a literal. */
                L->param_remap[i] = 0xFF;
                L->param_const[i] = L->sema->node_const_val[kid];
                if (L->sema->cx_ext[kid]) param_types[num_params++] = L->t_i32;
            } else if (is_constexpr) {
                /* Constexpr without a default keeps a runtime slot, so
                 * existing fixtures (vadd's BLOCK_SIZE) still work. */
                (void)l_ifit(L, kid);
                L->param_remap[i] = (uint8_t)num_params;
                param_types[num_params++] = L->t_i32;
            } else {
                uint8_t ev = L->pev[i];
                uint32_t ty = (ev & PE_PTR)
                            ? ((ev & PE_IEL) ? L->t_ptr_i32 : L->t_ptr_f32)
                            : (ev & PE_INT) ? L->t_i32
                            : (ev & PE_FLT) ? L->t_f32
                            : is_ptr ? L->t_ptr_f32 : L->t_i32;
                L->param_remap[i] = (uint8_t)num_params;
                param_types[num_params++] = ty;
            }
        }
    }
    F->type = bir_type_func(M, L->t_void, param_types, num_params);
    F->num_params = (uint16_t)num_params;
    F->cuda_flags = is_kernel ? CUDA_GLOBAL : CUDA_DEVICE;

    L->cur_func = fi;
    L->cur_def = node_idx;
    L->cur_block = l_new_block(L, "entry");
    L->cur_param_base = M->num_insts;

    /* Emit one BIR_PARAM instruction per parameter, in order. The
     * subop carries the parameter index; later references to the
     * Name resolve to BIR_MAKE_VAL(cur_param_base + index). */
    for (int i = 0; i < num_params; i++) {
        uint32_t inst = l_emit(L, BIR_PARAM, param_types[i], i);
        (void)inst;
    }

    /* Walk the body. The first child that is a Block is the body;
     * earlier children are params and the optional return annotation. */
    for (uint32_t i = 0; i < nk; i++) {
        uint32_t kid = l_kid(L, node_idx, i);
        if (P->nodes[kid].kind == TN_NK_BLOCK) {
            /* A kernel with any rank-2 tile uses the materialise/unroll
             * path for its whole body; otherwise the scalar lane path. */
            L->tile_mode = l_subtree_has_rank2(L, kid);
            L->n_tiles = 0;
            l_block(L, kid);
            break;
        }
    }

    /* Always terminate with a RET so the BIR block is well-formed,
     * even if the kernel author forgot to write one. */
    bir_block_t *B = &M->blocks[L->cur_block];
    if (B->num_insts == 0 ||
        M->insts[B->first_inst + B->num_insts - 1].op != BIR_RET) {
        (void)l_emit(L, BIR_RET, L->t_void, 0);
    }

    /* Sum every block, not just the last one: a kernel with control flow
     * (e.g. a matmul K-loop) spans several blocks, and cfold/dce walk
     * [first_inst, first_inst + total_insts), so an undercount truncates
     * the range and corrupts the loop. */
    F->total_insts = 0;
    for (uint16_t bi = 0; bi < F->num_blocks; bi++)
        F->total_insts += M->blocks[F->first_block + bi].num_insts;
}

/* Inspect the decorators preceding a FuncDef and decide whether the
 * function is annotated @triton.jit. Only JIT-decorated functions are
 * lowered; everything else is skipped. */

static int l_is_jit(const tn_lower_t *L, uint32_t module_idx, uint32_t func_pos)
{
    /* Look one or two siblings back for a Decorator node. */
    for (uint32_t back = 1; back <= 3 && back <= func_pos; back++) {
        uint32_t sib = l_kid(L, module_idx, func_pos - back);
        const tn_node_t *sn = &L->parser->nodes[sib];
        if (sn->kind == TN_NK_DECORATOR) {
            /* The first child is a DottedName. Containing `triton.jit`
             * marks a kernel; the bare `jit` form is accepted too in
             * case of an alias. */
            if (l_nkids(sn) > 0) {
                uint32_t dn = l_kid(L, sib, 0);
                const tn_node_t *dnn = &L->parser->nodes[dn];
                uint32_t tlen = dnn->tok_len;
                uint32_t off  = dnn->tok_off;
                /* Scan tokens for IDENT `jit`. */
                for (uint32_t t = off; t < off + tlen &&
                                       t < L->parser->lex->num_tokens; t++) {
                    const tn_tok_t *tk = &L->parser->lex->tokens[t];
                    if (tk->kind == TN_TOK_IDENT && tk->len == 3 &&
                        memcmp(L->parser->lex->src + tk->off, "jit", 3) == 0)
                        return 1;
                }
            }
            continue;
        }
        if (sn->kind == TN_NK_FUNCDEF) break;
    }
    return 0;
}

/* ---- Public API ---- */

void tn_lower_init(tn_lower_t *L, const tn_parse_t *P,
                   const tn_sema_t *S, bir_module_t *M)
{
    memset(L, 0, sizeof(*L));
    L->parser = P;
    L->sema   = S;
    L->bir    = M;
    for (uint32_t i = 0; i < TN_MAX_NODES; i++) L->node_val[i] = BIR_VAL_NONE;
    for (uint32_t i = 0; i < TN_MAX_NODES; i++) L->node_tile[i] = -1;
}

int tn_lower(tn_lower_t *L)
{
    bir_module_init(L->bir);
    l_types_init(L);

    /* Walk the module's top-level statements and lower each FuncDef.
     * Anything else (imports, bare decorators, expression statements)
     * is ignored: it produces no machine code. */
    uint32_t root = L->parser->root;
    if (root == 0 || root >= L->parser->num_nodes) return BC_OK;
    uint32_t nk = l_nkids(&L->parser->nodes[root]);
    for (uint32_t i = 0; i < nk; i++) {
        uint32_t kid = l_kid(L, root, i);
        const tn_node_t *kn = &L->parser->nodes[kid];
        if (kn->kind == TN_NK_FUNCDEF) {
            int is_kernel = l_is_jit(L, root, i);
            l_funcdef(L, kid, is_kernel);
        }
    }

    return (L->num_errors > 0) ? BC_ERR_TRITON : BC_OK;
}
