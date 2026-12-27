/* Triton frontend parser. Recursive descent over the token stream:
 * one token of lookahead, no backtracking, no tables. Each Python
 * statement Triton kernels use gets its own AST node; expressions
 * parse to a full precedence ladder. Follows Python's grammar,
 * departing only where Triton forbids something Python allows. */

#include "triton.h"
#include "bc_err.h"

#include <string.h>
#include <stdio.h>

/* ---- Token helpers ----
 * Token predicates and consumers used by the grammar functions. */

static const tn_tok_t *p_peek(tn_parse_t *P, int delta)
{
    uint32_t i = P->cur + (uint32_t)delta;
    if (i >= P->lex->num_tokens) i = P->lex->num_tokens - 1;
    return &P->lex->tokens[i];
}

static int p_at(tn_parse_t *P, int kind)
{
    return p_peek(P, 0)->kind == kind;
}

static int p_eat(tn_parse_t *P, int kind)
{
    if (p_at(P, kind)) {
        P->cur++;
        return 1;
    }
    return 0;
}

static void p_advance(tn_parse_t *P)
{
    if (p_peek(P, 0)->kind != TN_TOK_EOF) P->cur++;
}

static void p_err(tn_parse_t *P, uint16_t eid, const char *msg)
{
    if (P->num_errors >= BC_MAX_ERRORS) return;
    bc_error_t *e = &P->errors[P->num_errors++];
    const tn_tok_t *t = p_peek(P, 0);
    e->eid = eid;
    e->loc.line = t->line;
    e->loc.col  = t->col;
    const char *cat = bc_efmt((bc_eid_t)eid);
    snprintf(e->msg, sizeof(e->msg), "%s",
             (cat && strcmp(cat, "unknown error") != 0) ? cat : msg);
}

static int p_expect(tn_parse_t *P, int kind, const char *msg)
{
    if (p_eat(P, kind)) return 1;
    p_err(P, 60, msg);
    return 0;
}

/* ---- Node helpers ----
 * Node allocation, child attachment, and overflow handling for nodes
 * with more than the inline kid count. Overflow nodes are almost all
 * blocks holding many statements; the extra_kids pool catches them
 * without inflating inline storage for the common case. */

static uint32_t p_alloc(tn_parse_t *P, int kind)
{
    if (P->num_nodes >= TN_MAX_NODES) return 0;
    uint32_t idx = P->num_nodes++;
    tn_node_t *n = &P->nodes[idx];
    n->kind     = (uint8_t)kind;
    n->num_kids = 0;
    n->flags    = 0;
    n->tok_off  = P->cur;
    n->tok_len  = 0;
    for (int i = 0; i < TN_NODE_INLINE_KIDS; i++) n->kids[i] = 0;
    return idx;
}

static void p_finish(tn_parse_t *P, uint32_t node_idx)
{
    if (node_idx >= P->num_nodes) return;
    tn_node_t *n = &P->nodes[node_idx];
    if (P->cur > n->tok_off) n->tok_len = P->cur - n->tok_off;
}

/* Push a child onto the scratch stack. Used while a parser function
 * is collecting its children, before the node is committed. */

static void p_push_kid(tn_parse_t *P, uint32_t kid_idx)
{
    if (P->kid_scratch_top >= TN_MAX_KID_SCRATCH) {
        p_err(P, 119, "too many AST children in scratch");
        return;
    }
    P->kid_scratch[P->kid_scratch_top++] = kid_idx;
}

/* Commit the scratch range [scratch_base, kid_scratch_top) as the
 * children of node_idx: into the inline kids array for small nodes,
 * or a contiguous extra_kids range for nodes past the inline limit.
 * The scratch stack is rewound to scratch_base afterwards. Committing
 * children all at once (rather than incrementally) avoids interleaving
 * in extra_kids: by the time this node writes, every nested node that
 * needed extra_kids has already written and bumped num_extra past. */

static void p_set_kids(tn_parse_t *P, uint32_t node_idx,
                       uint32_t scratch_base)
{
    if (node_idx >= P->num_nodes) {
        P->kid_scratch_top = scratch_base;
        return;
    }
    tn_node_t *n = &P->nodes[node_idx];
    uint32_t n_kids = P->kid_scratch_top - scratch_base;

    if (n_kids <= TN_NODE_INLINE_KIDS) {
        n->num_kids = (uint8_t)n_kids;
        for (uint32_t i = 0; i < n_kids; i++) {
            n->kids[i] = P->kid_scratch[scratch_base + i];
        }
    } else {
        if (P->num_extra + n_kids > TN_MAX_EXTRA_KIDS) {
            p_err(P, 119, "too many AST children in pool");
            n->num_kids = 0;
            P->kid_scratch_top = scratch_base;
            return;
        }
        uint32_t start = P->num_extra;
        for (uint32_t i = 0; i < n_kids; i++) {
            P->extra_kids[P->num_extra++] = P->kid_scratch[scratch_base + i];
        }
        n->num_kids = TN_NODE_KIDS_OVERFLOW;
        n->kids[0]  = start;
        n->kids[1]  = n_kids;
    }

    P->kid_scratch_top = scratch_base;
}

/* Read child i (regardless of inline vs overflow). Used by ast dump. */

static uint32_t tn_node_kid(const tn_parse_t *P, uint32_t node_idx, uint32_t i)
{
    const tn_node_t *n = &P->nodes[node_idx];
    if (n->num_kids == TN_NODE_KIDS_OVERFLOW) {
        return P->extra_kids[n->kids[0] + i];
    }
    return n->kids[i];
}

static uint32_t tn_node_nkids(const tn_node_t *n)
{
    return (n->num_kids == TN_NODE_KIDS_OVERFLOW)
           ? n->kids[1]
           : n->num_kids;
}

/* ---- NEWLINE drain ----
 * The tokeniser emits NEWLINE between most logical lines, but the
 * parser does not care about them once it has chosen a statement.
 * Eat any run of NEWLINEs in one go rather than scattering NEWLINE
 * checks through every grammar function. */

static void p_skip_newlines(tn_parse_t *P)
{
    while (p_at(P, TN_TOK_NEWLINE)) P->cur++;
}

/* ---- Augmented assignment lookup ----
 * Maps a token kind to the augmented-assignment subcode stored in the
 * flags field of a TN_NK_AUG_ASSIGN node, or -1 if the token is not an
 * augmented assignment. Consulted after a target expression to decide
 * whether what follows is `=`, `op=`, or neither. */

static int p_aug_kind(int tok)
{
    switch (tok) {
    case TN_TOK_AADD:    return TN_AUG_ADD;
    case TN_TOK_ASUB:    return TN_AUG_SUB;
    case TN_TOK_AMUL:    return TN_AUG_MUL;
    case TN_TOK_ADIV:    return TN_AUG_DIV;
    case TN_TOK_AFDIV:   return TN_AUG_FDIV;
    case TN_TOK_AMOD:    return TN_AUG_MOD;
    case TN_TOK_APOW:    return TN_AUG_POW;
    case TN_TOK_AAND:    return TN_AUG_AND;
    case TN_TOK_AOR:     return TN_AUG_OR;
    case TN_TOK_AXOR:    return TN_AUG_XOR;
    case TN_TOK_ASHL:    return TN_AUG_SHL;
    case TN_TOK_ASHR:    return TN_AUG_SHR;
    case TN_TOK_AMATMUL: return TN_AUG_MATMUL;
    default:             return -1;
    }
}

/* ---- Expression parser ----
 * Precedence-climbing recursive descent following Python's operator
 * precedence table. Each function handles one binding level and
 * recurses into the next-higher level for its operands. Entry points:
 * p_expr (folds top-level tuples on trailing commas), p_expr_no_tuple
 * (single expression, no comma folding), and p_expr_no_in (single
 * expression stopping at the `in` keyword, for for-loop targets where
 * `in` is the statement-level separator).
 *
 * Handles the full operator ladder, calls with positional and keyword
 * arguments, attribute access, subscripts including slicing, parens
 * and tuples, list displays, conditional expressions. Not handled:
 * comprehensions, lambdas, walrus, await, yield, starred unpacking
 * targets, set and dict displays beyond the empty literal. None appear
 * in mainstream Triton kernels; a kernel using one gets a diagnostic. */

static uint32_t p_expr(tn_parse_t *P);
static uint32_t p_expr_no_tuple(tn_parse_t *P);
static uint32_t p_expr_no_in(tn_parse_t *P);
static uint32_t p_ifexpr(tn_parse_t *P);
static uint32_t p_or(tn_parse_t *P);
static uint32_t p_and(tn_parse_t *P);
static uint32_t p_not(tn_parse_t *P);
static uint32_t p_cmp(tn_parse_t *P);
static uint32_t p_bor(tn_parse_t *P);
static uint32_t p_bxor(tn_parse_t *P);
static uint32_t p_band(tn_parse_t *P);
static uint32_t p_shift(tn_parse_t *P);
static uint32_t p_addsub(tn_parse_t *P);
static uint32_t p_muldiv(tn_parse_t *P);
static uint32_t p_unary(tn_parse_t *P);
static uint32_t p_pow(tn_parse_t *P);
static uint32_t p_postfix(tn_parse_t *P);
static uint32_t p_atom(tn_parse_t *P);

/* Helper: build a binary node from two operands and an op code. */

static uint32_t p_binop(tn_parse_t *P, uint32_t lhs, int op, uint32_t rhs,
                        uint32_t start_tok, int kind)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, kind);
    P->nodes[node].tok_off = start_tok;
    P->nodes[node].flags   = (uint16_t)op;
    p_push_kid(P, lhs);
    p_push_kid(P, rhs);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* Token-to-compare mapping. */

static int p_tok_to_cmp(tn_parse_t *P, int *consume_extra)
{
    *consume_extra = 0;
    int k = p_peek(P, 0)->kind;
    switch (k) {
    case TN_TOK_LT:        return TN_CMP_LT;
    case TN_TOK_LE:        return TN_CMP_LE;
    case TN_TOK_GT:        return TN_CMP_GT;
    case TN_TOK_GE:        return TN_CMP_GE;
    case TN_TOK_EQ:        return TN_CMP_EQ;
    case TN_TOK_NE:        return TN_CMP_NE;
    case TN_TOK_KW_IN:     return TN_CMP_IN;
    case TN_TOK_KW_IS:
        /* `is not` is two tokens. */
        if (p_peek(P, 1)->kind == TN_TOK_KW_NOT) {
            *consume_extra = 1;
            return TN_CMP_ISNOT;
        }
        return TN_CMP_IS;
    case TN_TOK_KW_NOT:
        /* `not in` is two tokens. */
        if (p_peek(P, 1)->kind == TN_TOK_KW_IN) {
            *consume_extra = 1;
            return TN_CMP_NOTIN;
        }
        return -1;
    default:
        return -1;
    }
}

/* ---- Top: tuple folding ----
 * A comma at the top level folds its operands into a tuple, which is
 * what makes `a, b = c, d` legal and `return a, b` tuple-valued.
 * Sub-expressions inside parens, brackets, or a call argument list use
 * the no-tuple variant so commas there separate their own constructs. */

static uint32_t p_expr(tn_parse_t *P)
{
    uint32_t first = p_expr_no_tuple(P);
    if (!p_at(P, TN_TOK_COMMA)) return first;

    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_TUPLE);
    P->nodes[node].tok_off = P->nodes[first].tok_off;
    p_push_kid(P, first);
    while (p_eat(P, TN_TOK_COMMA)) {
        /* Trailing comma is allowed: stop if the next token starts
         * something that is plainly not an expression. */
        int k = p_peek(P, 0)->kind;
        if (k == TN_TOK_NEWLINE || k == TN_TOK_SEMI || k == TN_TOK_COLON ||
            k == TN_TOK_ASSIGN || k == TN_TOK_RPAREN || k == TN_TOK_RBRACK ||
            k == TN_TOK_RBRACE || k == TN_TOK_EOF)
            break;
        p_push_kid(P, p_expr_no_tuple(P));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_expr_no_tuple(tn_parse_t *P)
{
    return p_ifexpr(P);
}

static uint32_t p_expr_no_in(tn_parse_t *P)
{
    /* For-loop targets stop at the IN keyword. Starting at or above the
     * comparison level would let p_cmp eat the `in` as a comparison
     * operator, leaving the `for` parser without its separator, so the
     * ladder starts at p_bor, the level just below. For-loop targets in
     * Triton kernels are names, subscripted names, or tuples of those,
     * which never contain comparisons. Top-level commas fold into a
     * tuple so `for i, j in ...` works. */
    uint32_t first = p_bor(P);
    if (!p_at(P, TN_TOK_COMMA)) return first;

    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_TUPLE);
    P->nodes[node].tok_off = P->nodes[first].tok_off;
    p_push_kid(P, first);
    while (p_eat(P, TN_TOK_COMMA)) {
        if (p_at(P, TN_TOK_KW_IN)) break;
        p_push_kid(P, p_bor(P));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Conditional expression ----
 * x if cond else y. Right-associative. */

static uint32_t p_ifexpr(tn_parse_t *P)
{
    uint32_t body = p_or(P);
    if (!p_at(P, TN_TOK_KW_IF)) return body;

    uint32_t sb = P->kid_scratch_top;
    uint32_t start = P->nodes[body].tok_off;
    p_advance(P);  /* consume 'if' */
    uint32_t cond = p_or(P);
    p_expect(P, TN_TOK_KW_ELSE, "expected 'else' in conditional expression");
    uint32_t orelse = p_ifexpr(P);  /* right-associative */

    uint32_t node = p_alloc(P, TN_NK_IFEXPR);
    P->nodes[node].tok_off = start;
    p_push_kid(P, body);
    p_push_kid(P, cond);
    p_push_kid(P, orelse);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Boolean operators ----
 * Left-associative `or` and `and`. A chain of the same operator folds
 * into a single BoolOp with N operands, matching Python's own AST and
 * how short-circuit semantics lower. */

static uint32_t p_or(tn_parse_t *P)
{
    uint32_t left = p_and(P);
    if (!p_at(P, TN_TOK_KW_OR)) return left;

    uint32_t sb = P->kid_scratch_top;
    uint32_t start = P->nodes[left].tok_off;
    p_push_kid(P, left);
    while (p_eat(P, TN_TOK_KW_OR)) {
        p_push_kid(P, p_and(P));
    }
    uint32_t node = p_alloc(P, TN_NK_BOOLOP);
    P->nodes[node].tok_off = start;
    P->nodes[node].flags   = TN_LOP_OR;
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_and(tn_parse_t *P)
{
    uint32_t left = p_not(P);
    if (!p_at(P, TN_TOK_KW_AND)) return left;

    uint32_t sb = P->kid_scratch_top;
    uint32_t start = P->nodes[left].tok_off;
    p_push_kid(P, left);
    while (p_eat(P, TN_TOK_KW_AND)) {
        p_push_kid(P, p_not(P));
    }
    uint32_t node = p_alloc(P, TN_NK_BOOLOP);
    P->nodes[node].tok_off = start;
    P->nodes[node].flags   = TN_LOP_AND;
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Boolean not ----
 * Unary, right-associative. This level sits between `and` and `cmp`
 * in Python's precedence table, which is why `not a < b` parses as
 * `not (a < b)` rather than `(not a) < b`. */

static uint32_t p_not(tn_parse_t *P)
{
    if (p_at(P, TN_TOK_KW_NOT)) {
        uint32_t sb = P->kid_scratch_top;
        uint32_t start = P->cur;
        p_advance(P);
        uint32_t operand = p_not(P);
        uint32_t node = p_alloc(P, TN_NK_UNOP);
        P->nodes[node].tok_off = start;
        P->nodes[node].flags   = TN_UOP_NOT;
        p_push_kid(P, operand);
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }
    return p_cmp(P);
}

/* ---- Comparisons ----
 * Python comparison chains (a < b < c) bind left-to-right with
 * implicit AND semantics, not yet honoured here: a single comparison
 * is accepted and any second in a chain is treated as a fresh
 * comparison on the previous result. Semantically wrong but parses to
 * a well-formed tree; chains can later lower to their N-ary form. */

static uint32_t p_cmp(tn_parse_t *P)
{
    uint32_t left = p_bor(P);
    int extra = 0;
    int op = p_tok_to_cmp(P, &extra);
    if (op < 0) return left;

    uint32_t start = P->nodes[left].tok_off;
    p_advance(P);
    if (extra) p_advance(P);
    uint32_t right = p_bor(P);
    return p_binop(P, left, op, right, start, TN_NK_COMPARE);
}

/* ---- Bitwise / shift / arithmetic ----
 * All left-associative, each parsing a chain of operands separated by
 * its own operator class. The pattern repeats per level because the
 * operator sets differ. */

static uint32_t p_bor(tn_parse_t *P)
{
    uint32_t left = p_bxor(P);
    while (p_at(P, TN_TOK_PIPE)) {
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_bxor(P);
        left = p_binop(P, left, TN_BOP_OR, right, start, TN_NK_BINOP);
    }
    return left;
}

static uint32_t p_bxor(tn_parse_t *P)
{
    uint32_t left = p_band(P);
    while (p_at(P, TN_TOK_CARET)) {
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_band(P);
        left = p_binop(P, left, TN_BOP_XOR, right, start, TN_NK_BINOP);
    }
    return left;
}

static uint32_t p_band(tn_parse_t *P)
{
    uint32_t left = p_shift(P);
    while (p_at(P, TN_TOK_AMP)) {
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_shift(P);
        left = p_binop(P, left, TN_BOP_AND, right, start, TN_NK_BINOP);
    }
    return left;
}

static uint32_t p_shift(tn_parse_t *P)
{
    uint32_t left = p_addsub(P);
    while (p_at(P, TN_TOK_SHL) || p_at(P, TN_TOK_SHR)) {
        int k = p_peek(P, 0)->kind;
        int op = (k == TN_TOK_SHL) ? TN_BOP_SHL : TN_BOP_SHR;
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_addsub(P);
        left = p_binop(P, left, op, right, start, TN_NK_BINOP);
    }
    return left;
}

static uint32_t p_addsub(tn_parse_t *P)
{
    uint32_t left = p_muldiv(P);
    while (p_at(P, TN_TOK_PLUS) || p_at(P, TN_TOK_MINUS)) {
        int k = p_peek(P, 0)->kind;
        int op = (k == TN_TOK_PLUS) ? TN_BOP_ADD : TN_BOP_SUB;
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_muldiv(P);
        left = p_binop(P, left, op, right, start, TN_NK_BINOP);
    }
    return left;
}

static uint32_t p_muldiv(tn_parse_t *P)
{
    uint32_t left = p_unary(P);
    for (;;) {
        int k = p_peek(P, 0)->kind;
        int op;
        switch (k) {
        case TN_TOK_STAR:    op = TN_BOP_MUL;    break;
        case TN_TOK_SLASH:   op = TN_BOP_DIV;    break;
        case TN_TOK_FSLASH:  op = TN_BOP_FDIV;   break;
        case TN_TOK_PERCENT: op = TN_BOP_MOD;    break;
        case TN_TOK_AT:      op = TN_BOP_MATMUL; break;
        default: return left;
        }
        uint32_t start = P->nodes[left].tok_off;
        p_advance(P);
        uint32_t right = p_unary(P);
        left = p_binop(P, left, op, right, start, TN_NK_BINOP);
    }
}

/* ---- Unary +x -x ~x ----
 * Right-associative. Stacking is rare but legal, handled by recursing. */

static uint32_t p_unary(tn_parse_t *P)
{
    int k = p_peek(P, 0)->kind;
    int op;
    switch (k) {
    case TN_TOK_PLUS:  op = TN_UOP_POS; break;
    case TN_TOK_MINUS: op = TN_UOP_NEG; break;
    case TN_TOK_TILDE: op = TN_UOP_INV; break;
    default: return p_pow(P);
    }
    uint32_t sb = P->kid_scratch_top;
    uint32_t start = P->cur;
    p_advance(P);
    uint32_t operand = p_unary(P);
    uint32_t node = p_alloc(P, TN_NK_UNOP);
    P->nodes[node].tok_off = start;
    P->nodes[node].flags   = (uint16_t)op;
    p_push_kid(P, operand);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Power ----
 * Right-associative: a ** b ** c parses as a ** (b ** c). The left
 * operand of ** comes from a unary-or-postfix expression (one above),
 * the right from unary (one below), which lets `2 ** -3` work. */

static uint32_t p_pow(tn_parse_t *P)
{
    uint32_t left = p_postfix(P);
    if (!p_at(P, TN_TOK_DSTAR)) return left;
    uint32_t start = P->nodes[left].tok_off;
    p_advance(P);
    uint32_t right = p_unary(P);
    return p_binop(P, left, TN_BOP_POW, right, start, TN_NK_BINOP);
}

/* ---- Postfix: . [ ] ( ) ----
 * Attribute reference, subscription (including slicing), and call.
 * All left-associative, all chain after the atom. */

static uint32_t p_call_args(tn_parse_t *P, uint32_t callee, uint32_t start);
static uint32_t p_subscript(tn_parse_t *P, uint32_t base, uint32_t start);

static uint32_t p_postfix(tn_parse_t *P)
{
    uint32_t left = p_atom(P);
    for (;;) {
        int k = p_peek(P, 0)->kind;
        if (k == TN_TOK_DOT) {
            uint32_t sb = P->kid_scratch_top;
            uint32_t start = P->nodes[left].tok_off;
            p_advance(P);
            if (!p_at(P, TN_TOK_IDENT)) {
                p_err(P, 124, "expected attribute name after '.'");
                return left;
            }
            uint32_t attr_tok = P->cur;
            p_advance(P);
            uint32_t node = p_alloc(P, TN_NK_ATTR);
            P->nodes[node].tok_off = start;
            P->nodes[node].flags   = (uint16_t)(attr_tok - start);
            p_push_kid(P, left);
            p_set_kids(P, node, sb);
            p_finish(P, node);
            left = node;
        } else if (k == TN_TOK_LPAREN) {
            uint32_t start = P->nodes[left].tok_off;
            left = p_call_args(P, left, start);
        } else if (k == TN_TOK_LBRACK) {
            uint32_t start = P->nodes[left].tok_off;
            left = p_subscript(P, left, start);
        } else {
            return left;
        }
    }
}

/* Call arguments handle the mix of positional and keyword (name=value)
 * forms. A keyword arg is detected by one token of lookahead: IDENT
 * followed by ASSIGN. Otherwise the argument is a positional
 * expression. */

static uint32_t p_call_args(tn_parse_t *P, uint32_t callee, uint32_t start)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_CALL);
    P->nodes[node].tok_off = start;
    p_push_kid(P, callee);

    p_expect(P, TN_TOK_LPAREN, "expected '(' to begin call");
    if (!p_at(P, TN_TOK_RPAREN)) {
        for (;;) {
            if (p_at(P, TN_TOK_IDENT) &&
                p_peek(P, 1)->kind == TN_TOK_ASSIGN) {
                uint32_t ksb = P->kid_scratch_top;
                uint32_t kw_start = P->cur;
                uint32_t name_tok = P->cur;
                p_advance(P);  /* name */
                p_advance(P);  /* = */
                uint32_t value = p_expr_no_tuple(P);
                uint32_t kw = p_alloc(P, TN_NK_KEYWORD);
                P->nodes[kw].tok_off = kw_start;
                P->nodes[kw].flags   = (uint16_t)(name_tok - kw_start);
                p_push_kid(P, value);
                p_set_kids(P, kw, ksb);
                p_finish(P, kw);
                p_push_kid(P, kw);
            } else {
                p_push_kid(P, p_expr_no_tuple(P));
            }
            if (!p_eat(P, TN_TOK_COMMA)) break;
            if (p_at(P, TN_TOK_RPAREN)) break;
        }
    }
    p_expect(P, TN_TOK_RPAREN, "expected ')' to end call");
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* Subscript handles single-index `a[i]`, slicing `a[i:j:k]`, and the
 * comma-separated tuples inside brackets `a[i, j]` that Triton uses
 * extensively (offs_m[:, None] and friends). Each comma-separated
 * element parses as a slice or a regular expression, all attached as
 * children of SUBSCRIPT. */

static uint32_t p_slice_or_expr(tn_parse_t *P)
{
    uint32_t start = P->cur;
    int k = p_peek(P, 0)->kind;
    uint32_t lo = 0;
    int has_lo = 0;

    /* Optional lower bound. */
    if (k != TN_TOK_COLON && k != TN_TOK_COMMA &&
        k != TN_TOK_RBRACK) {
        lo = p_expr_no_tuple(P);
        has_lo = 1;
    }
    /* If no colon follows, this is a plain expression subscript. */
    if (!p_at(P, TN_TOK_COLON)) {
        return has_lo ? lo : p_atom(P);
    }

    uint32_t sb = P->kid_scratch_top;
    p_advance(P);  /* first ':' */
    uint32_t hi = 0;
    int has_hi = 0;
    k = p_peek(P, 0)->kind;
    if (k != TN_TOK_COLON && k != TN_TOK_COMMA && k != TN_TOK_RBRACK) {
        hi = p_expr_no_tuple(P);
        has_hi = 1;
    }
    uint32_t step = 0;
    int has_step = 0;
    if (p_eat(P, TN_TOK_COLON)) {
        k = p_peek(P, 0)->kind;
        if (k != TN_TOK_COMMA && k != TN_TOK_RBRACK) {
            step = p_expr_no_tuple(P);
            has_step = 1;
        }
    }

    uint32_t node = p_alloc(P, TN_NK_SLICE);
    P->nodes[node].tok_off = start;
    /* Encode the present-component bitmask in flags so consumers can
     * tell which of the three slots are actually populated. */
    P->nodes[node].flags = (uint16_t)((has_lo ? 1 : 0) |
                                       (has_hi ? 2 : 0) |
                                       (has_step ? 4 : 0));
    if (has_lo) p_push_kid(P, lo);
    if (has_hi) p_push_kid(P, hi);
    if (has_step) p_push_kid(P, step);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_subscript(tn_parse_t *P, uint32_t base, uint32_t start)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_SUBSCRIPT);
    P->nodes[node].tok_off = start;
    p_push_kid(P, base);
    p_expect(P, TN_TOK_LBRACK, "expected '[' to begin subscript");
    if (!p_at(P, TN_TOK_RBRACK)) {
        for (;;) {
            p_push_kid(P, p_slice_or_expr(P));
            if (!p_eat(P, TN_TOK_COMMA)) break;
            if (p_at(P, TN_TOK_RBRACK)) break;
        }
    }
    p_expect(P, TN_TOK_RBRACK, "expected ']' to end subscript");
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Atom ----
 * Base case of the precedence ladder: names, literals, paren groups,
 * tuples, list displays, and the bare names True / False / None, which
 * the lexer emits as their own keyword tokens. */

static uint32_t p_atom(tn_parse_t *P)
{
    int k = p_peek(P, 0)->kind;
    uint32_t start = P->cur;

    if (k == TN_TOK_IDENT) {
        uint32_t node = p_alloc(P, TN_NK_NAME);
        P->nodes[node].tok_off = start;
        p_advance(P);
        p_finish(P, node);
        return node;
    }
    if (k == TN_TOK_INT || k == TN_TOK_FLOAT || k == TN_TOK_STRING) {
        uint32_t node = p_alloc(P, TN_NK_LITERAL);
        P->nodes[node].tok_off = start;
        P->nodes[node].flags   = (uint16_t)(k == TN_TOK_INT   ? TN_LIT_INT   :
                                            k == TN_TOK_FLOAT ? TN_LIT_FLOAT :
                                                                TN_LIT_STRING);
        p_advance(P);
        p_finish(P, node);
        /* Adjacent string literals concatenate at the lexical level in
         * Python. Runs of adjacent strings collapse into a single
         * literal node, so multi-piece strings parse. */
        while (p_at(P, TN_TOK_STRING)) {
            p_advance(P);
            P->nodes[node].tok_len = P->cur - P->nodes[node].tok_off;
        }
        return node;
    }
    if (k == TN_TOK_KW_NONE || k == TN_TOK_KW_TRUE || k == TN_TOK_KW_FALSE) {
        uint32_t node = p_alloc(P, TN_NK_LITERAL);
        P->nodes[node].tok_off = start;
        P->nodes[node].flags   = (uint16_t)(k == TN_TOK_KW_NONE  ? TN_LIT_NONE  :
                                            k == TN_TOK_KW_TRUE  ? TN_LIT_TRUE  :
                                                                   TN_LIT_FALSE);
        p_advance(P);
        p_finish(P, node);
        return node;
    }
    if (k == TN_TOK_LPAREN) {
        p_advance(P);
        if (p_eat(P, TN_TOK_RPAREN)) {
            /* Empty tuple `()`. */
            uint32_t node = p_alloc(P, TN_NK_TUPLE);
            P->nodes[node].tok_off = start;
            p_finish(P, node);
            return node;
        }
        uint32_t first = p_expr_no_tuple(P);
        if (p_at(P, TN_TOK_COMMA)) {
            uint32_t sb = P->kid_scratch_top;
            uint32_t node = p_alloc(P, TN_NK_TUPLE);
            P->nodes[node].tok_off = start;
            p_push_kid(P, first);
            while (p_eat(P, TN_TOK_COMMA)) {
                if (p_at(P, TN_TOK_RPAREN)) break;
                p_push_kid(P, p_expr_no_tuple(P));
            }
            p_set_kids(P, node, sb);
            p_expect(P, TN_TOK_RPAREN, "expected ')' to end tuple");
            p_finish(P, node);
            return node;
        }
        p_expect(P, TN_TOK_RPAREN, "expected ')' to end parenthesised expression");
        return first;
    }
    if (k == TN_TOK_LBRACK) {
        uint32_t sb = P->kid_scratch_top;
        uint32_t node = p_alloc(P, TN_NK_LIST);
        P->nodes[node].tok_off = start;
        p_advance(P);
        if (!p_at(P, TN_TOK_RBRACK)) {
            for (;;) {
                p_push_kid(P, p_expr_no_tuple(P));
                if (!p_eat(P, TN_TOK_COMMA)) break;
                if (p_at(P, TN_TOK_RBRACK)) break;
            }
        }
        p_expect(P, TN_TOK_RBRACK, "expected ']' to end list display");
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }

    /* Anything else is unhandled. Emit a diagnostic and produce an
     * EXPR_SPAN fallback so the parser keeps making progress. */
    p_err(P, 125, "unrecognised expression");
    uint32_t node = p_alloc(P, TN_NK_EXPR_SPAN);
    P->nodes[node].tok_off = start;
    if (!p_at(P, TN_TOK_NEWLINE) && !p_at(P, TN_TOK_EOF))
        p_advance(P);
    p_finish(P, node);
    return node;
}

/* Dispatches to the right expression entry point based on its
 * allow_comma and allow_in flags: p_expr, p_expr_no_tuple, or
 * p_expr_no_in. */

static uint32_t p_expr_span(tn_parse_t *P, int allow_comma, int allow_in)
{
    if (!allow_in)   return p_expr_no_in(P);
    if (!allow_comma) return p_expr_no_tuple(P);
    return p_expr(P);
}

/* ---- Dotted name ----
 * A run of identifiers connected by dots, used by import statements
 * and decorators. The structure stays flat (first and last token
 * only); nothing downstream walks the dots one by one. */

static uint32_t p_dotted_name(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_DOTTED_NAME);
    if (!p_at(P, TN_TOK_IDENT)) {
        p_err(P, 120, "expected identifier");
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }
    p_advance(P);
    while (p_at(P, TN_TOK_DOT)) {
        p_advance(P);
        if (!p_at(P, TN_TOK_IDENT)) {
            p_err(P, 121, "expected identifier after '.'");
            break;
        }
        p_advance(P);
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Suite ----
 * A statement block: NEWLINE, INDENT, one or more statements, DEDENT.
 * The single-line form (`if cond: pass`) is not supported: Triton
 * kernels rarely use it, and supporting it needs the full statement
 * grammar reachable in two distinct contexts. */

static uint32_t p_stmt(tn_parse_t *P);

static uint32_t p_suite(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_BLOCK);
    p_skip_newlines(P);
    if (!p_expect(P, TN_TOK_INDENT, "expected indented block")) {
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }
    uint32_t guard = 0;
    while (!p_at(P, TN_TOK_DEDENT) && !p_at(P, TN_TOK_EOF) &&
           guard < TN_MAX_NODES) {
        uint32_t s = p_stmt(P);
        if (s != 0) p_push_kid(P, s);
        p_skip_newlines(P);
        guard++;
    }
    p_eat(P, TN_TOK_DEDENT);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Compound statements ---- */

static uint32_t p_if_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_IF);
    p_advance(P);  /* consume 'if' */
    p_push_kid(P, p_expr_span(P, 1, 1));
    p_expect(P, TN_TOK_COLON, "expected ':' after if condition");
    p_push_kid(P, p_suite(P));

    while (p_at(P, TN_TOK_KW_ELIF)) {
        p_advance(P);
        p_push_kid(P, p_expr_span(P, 1, 1));
        p_expect(P, TN_TOK_COLON, "expected ':' after elif condition");
        p_push_kid(P, p_suite(P));
    }
    if (p_at(P, TN_TOK_KW_ELSE)) {
        p_advance(P);
        p_expect(P, TN_TOK_COLON, "expected ':' after else");
        p_push_kid(P, p_suite(P));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_for_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_FOR);
    p_advance(P);  /* consume 'for' */
    p_push_kid(P, p_expr_span(P, 1, 0));   /* stop at 'in' */
    p_expect(P, TN_TOK_KW_IN, "expected 'in' in for statement");
    p_push_kid(P, p_expr_span(P, 1, 1));
    p_expect(P, TN_TOK_COLON, "expected ':' after for header");
    p_push_kid(P, p_suite(P));
    if (p_at(P, TN_TOK_KW_ELSE)) {
        p_advance(P);
        p_expect(P, TN_TOK_COLON, "expected ':' after else");
        p_push_kid(P, p_suite(P));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_while_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_WHILE);
    p_advance(P);  /* consume 'while' */
    p_push_kid(P, p_expr_span(P, 1, 1));
    p_expect(P, TN_TOK_COLON, "expected ':' after while condition");
    p_push_kid(P, p_suite(P));
    if (p_at(P, TN_TOK_KW_ELSE)) {
        p_advance(P);
        p_expect(P, TN_TOK_COLON, "expected ':' after else");
        p_push_kid(P, p_suite(P));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Function definition ----
 * Full Python form: `def NAME ( params ) [ -> ret ] : suite`, where
 * each parameter is `NAME [: anno] [= default]`. Arbitrary decorators
 * are parsed (not just @triton.jit) because the grammar is cleaner
 * that way and the cost is one dotted name plus an optional
 * parenthesised argument span. */

static uint32_t p_param(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_PARAM);

    /* Skip leading '*' or '**' for var-positional and var-keyword
     * parameters. No separate AST shape for them: they are rare in
     * Triton kernels, so they are just recorded as part of the param's
     * token range. */
    if (p_at(P, TN_TOK_STAR) || p_at(P, TN_TOK_DSTAR)) p_advance(P);

    if (!p_at(P, TN_TOK_IDENT)) {
        p_err(P, 122, "expected parameter name");
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }
    p_advance(P);

    /* Optional `: anno` and `= default`. The default goes through the
     * expression parser so sema can read a constexpr literal
     * (BLOCK_M: tl.constexpr = 128) out of it. The annotation stays an
     * opaque span; sema only cares whether it mentions constexpr. */
    if (p_at(P, TN_TOK_COLON)) {
        p_advance(P);
        p_push_kid(P, p_expr_span(P, 0, 1));
    }
    if (p_at(P, TN_TOK_ASSIGN)) {
        p_advance(P);
        p_push_kid(P, p_expr_no_tuple(P));
    }

    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_funcdef(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_FUNCDEF);
    p_advance(P);  /* consume 'def' */

    if (!p_expect(P, TN_TOK_IDENT, "expected function name")) {
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }

    p_expect(P, TN_TOK_LPAREN, "expected '(' after function name");
    if (!p_at(P, TN_TOK_RPAREN)) {
        for (;;) {
            p_push_kid(P, p_param(P));
            if (!p_eat(P, TN_TOK_COMMA)) break;
            /* Allow trailing comma. */
            if (p_at(P, TN_TOK_RPAREN)) break;
        }
    }
    p_expect(P, TN_TOK_RPAREN, "expected ')' after parameter list");

    /* Optional return annotation: `-> expr`. */
    if (p_at(P, TN_TOK_ARROW)) {
        p_advance(P);
        p_push_kid(P, p_expr_span(P, 1, 1));
    }

    p_expect(P, TN_TOK_COLON, "expected ':' after function header");
    p_push_kid(P, p_suite(P));
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_decorator(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_DECORATOR);
    p_advance(P);  /* consume '@' */
    p_push_kid(P, p_dotted_name(P));

    /* Optional call args, parsed as an opaque expression span between
     * the parens. */
    if (p_at(P, TN_TOK_LPAREN)) {
        p_advance(P);
        if (!p_at(P, TN_TOK_RPAREN)) {
            p_push_kid(P, p_expr_span(P, 1, 1));
        }
        p_expect(P, TN_TOK_RPAREN, "expected ')' to close decorator args");
    }
    p_expect(P, TN_TOK_NEWLINE, "expected newline after decorator");
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Import statements ----
 * Two flavours: bare `import X [as Y]` and qualified
 * `from X import Y, Z`. Both share the same broad shape (dotted name
 * on one side, imported names on the other) but parse to separate node
 * kinds, since sema treats them differently. */

static uint32_t p_import_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_IMPORT);
    p_advance(P);  /* consume 'import' */
    for (;;) {
        p_push_kid(P, p_dotted_name(P));
        if (p_eat(P, TN_TOK_KW_AS)) {
            if (!p_expect(P, TN_TOK_IDENT,
                          "expected identifier after 'as'")) break;
        }
        if (!p_eat(P, TN_TOK_COMMA)) break;
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_from_import_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_IMPORT_FROM);
    p_advance(P);  /* consume 'from' */
    p_push_kid(P, p_dotted_name(P));
    p_expect(P, TN_TOK_KW_IMPORT, "expected 'import' in from statement");
    if (p_eat(P, TN_TOK_STAR)) {
        /* `from X import *`. Nothing more to capture. */
    } else {
        for (;;) {
            if (!p_at(P, TN_TOK_IDENT)) {
                p_err(P, 123, "expected identifier after 'import'");
                break;
            }
            p_advance(P);
            if (p_eat(P, TN_TOK_KW_AS)) {
                if (!p_expect(P, TN_TOK_IDENT,
                              "expected identifier after 'as'")) break;
            }
            if (!p_eat(P, TN_TOK_COMMA)) break;
        }
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Simple statements ----
 * Assignment vs expression-statement is disambiguated by what follows
 * the first expression: `=` makes it an assignment, an augmented-assign
 * token makes it AUG_ASSIGN, anything else (newline, semi) leaves it an
 * expression statement. Relies on p_expr_span stopping at any
 * assignment token. */

static uint32_t p_assign_or_expr_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t start = P->cur;
    uint32_t left = p_expr_span(P, 1, 1);

    if (p_at(P, TN_TOK_ASSIGN)) {
        uint32_t node = p_alloc(P, TN_NK_ASSIGN);
        P->nodes[node].tok_off = start;
        p_advance(P);
        uint32_t value = p_expr_span(P, 1, 1);
        p_push_kid(P, left);
        p_push_kid(P, value);
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }

    int aug = p_aug_kind(p_peek(P, 0)->kind);
    if (aug >= 0) {
        uint32_t node = p_alloc(P, TN_NK_AUG_ASSIGN);
        P->nodes[node].tok_off = start;
        P->nodes[node].flags   = (uint16_t)aug;
        p_advance(P);
        uint32_t value = p_expr_span(P, 1, 1);
        p_push_kid(P, left);
        p_push_kid(P, value);
        p_set_kids(P, node, sb);
        p_finish(P, node);
        return node;
    }

    /* Plain expression statement. */
    uint32_t node = p_alloc(P, TN_NK_EXPR_STMT);
    P->nodes[node].tok_off = start;
    p_push_kid(P, left);
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

static uint32_t p_return_stmt(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t node = p_alloc(P, TN_NK_RETURN);
    p_advance(P);  /* consume 'return' */
    int k = p_peek(P, 0)->kind;
    if (k != TN_TOK_NEWLINE && k != TN_TOK_SEMI && k != TN_TOK_EOF) {
        p_push_kid(P, p_expr_span(P, 1, 1));
    }
    p_set_kids(P, node, sb);
    p_finish(P, node);
    return node;
}

/* ---- Top-level statement dispatcher ----
 * Decides the statement kind and delegates to the matching grammar
 * function. Error recovery advances at least one token and skips to
 * the next NEWLINE to avoid getting stuck on the same problem twice. */

static uint32_t p_stmt(tn_parse_t *P)
{
    int k = p_peek(P, 0)->kind;
    switch (k) {
    case TN_TOK_AT:           return p_decorator(P);
    case TN_TOK_KW_DEF:       return p_funcdef(P);
    case TN_TOK_KW_IF:        return p_if_stmt(P);
    case TN_TOK_KW_FOR:       return p_for_stmt(P);
    case TN_TOK_KW_WHILE:     return p_while_stmt(P);
    case TN_TOK_KW_RETURN:    return p_return_stmt(P);
    case TN_TOK_KW_PASS:      { uint32_t n = p_alloc(P, TN_NK_PASS);
                                p_advance(P); p_finish(P, n); return n; }
    case TN_TOK_KW_BREAK:     { uint32_t n = p_alloc(P, TN_NK_BREAK);
                                p_advance(P); p_finish(P, n); return n; }
    case TN_TOK_KW_CONTINUE:  { uint32_t n = p_alloc(P, TN_NK_CONTINUE);
                                p_advance(P); p_finish(P, n); return n; }
    case TN_TOK_KW_IMPORT:    return p_import_stmt(P);
    case TN_TOK_KW_FROM:      return p_from_import_stmt(P);
    case TN_TOK_NEWLINE:      p_advance(P); return 0;
    default:                  return p_assign_or_expr_stmt(P);
    }
}

/* ---- Public entry points ---- */

void tn_parse_init(tn_parse_t *P, const tn_lex_t *L)
{
    memset(P, 0, sizeof(*P));
    P->lex = L;
    /* Reserve node index 0 as a "no node" sentinel so zero-initialised
     * kids[] entries do not point at a real child. */
    uint32_t sentinel = p_alloc(P, TN_NK_PASS);
    (void)sentinel;
}

/* ---- Host Python ---- */

static int p_djit(tn_parse_t *P)
{
    for (int d = 1; d < 64; d++) {
        const tn_tok_t *t = p_peek(P, d);
        if (t->kind == TN_TOK_NEWLINE || t->kind == TN_TOK_EOF
            || t->kind == TN_TOK_LPAREN) return 0;
        if (t->kind == TN_TOK_IDENT && t->len == 3
            && memcmp(P->lex->src + t->off, "jit", 3) == 0) return 1;
    }
    return 0;
}

/* The torch half of the file is somebody else's problem. */
static void p_hskip(tn_parse_t *P)
{
    uint32_t left = P->lex->num_tokens;
    int depth = 0;

    while (!p_at(P, TN_TOK_NEWLINE) && !p_at(P, TN_TOK_EOF) && left > 0) {
        p_advance(P);
        left--;
    }
    p_skip_newlines(P);
    if (!p_at(P, TN_TOK_INDENT)) return;
    do {
        if (p_at(P, TN_TOK_INDENT)) depth++;
        else if (p_at(P, TN_TOK_DEDENT)) depth--;
        p_advance(P);
        if (left > 0) left--;
    } while (depth > 0 && !p_at(P, TN_TOK_EOF) && left > 0);
}

static uint32_t p_htry(tn_parse_t *P)
{
    uint32_t cur = P->cur, nn = P->num_nodes, ne = P->num_extra;
    uint32_t ks = P->kid_scratch_top;
    int errs = P->num_errors;
    uint32_t s = p_stmt(P);

    if (P->num_errors == errs) return s;
    P->cur = cur;
    P->num_nodes = nn;
    P->num_extra = ne;
    P->kid_scratch_top = ks;
    P->num_errors = errs;
    p_hskip(P);
    return 0;
}

static uint32_t p_top(tn_parse_t *P, int *armed)
{
    int k = p_peek(P, 0)->kind;

    if (k == TN_TOK_AT && p_djit(P)) {
        *armed = 1;
        return p_stmt(P);
    }
    if (k == TN_TOK_KW_DEF) {
        int go = *armed;
        *armed = 0;
        if (go) return p_stmt(P);
        p_hskip(P);
        return 0;
    }
    if (k == TN_TOK_KW_IMPORT || k == TN_TOK_KW_FROM || k == TN_TOK_NEWLINE)
        return p_stmt(P);
    return p_htry(P);
}

int tn_parse(tn_parse_t *P)
{
    uint32_t sb = P->kid_scratch_top;
    uint32_t mod = p_alloc(P, TN_NK_MODULE);
    int armed = 0;
    P->root = mod;
    p_skip_newlines(P);
    uint32_t guard = 0;
    while (!p_at(P, TN_TOK_EOF) && guard < TN_MAX_NODES) {
        uint32_t s = p_top(P, &armed);
        if (s != 0) p_push_kid(P, s);
        p_skip_newlines(P);
        guard++;
    }
    p_set_kids(P, mod, sb);
    p_finish(P, mod);
    return (P->num_errors > 0) ? BC_ERR_TRITON : BC_OK;
}

/* ---- AST dump ----
 * Indented walk of the tree, one node per line. For human reading,
 * not machine parsing. */

static const char *tn_nk_names[TN_NK_COUNT] = {
    "Module", "Import", "ImportFrom", "FuncDef", "Decorator",
    "Param", "Block", "Assign", "AugAssign", "ExprStmt",
    "If", "For", "While", "Return", "Pass", "Break", "Continue",
    "DottedName", "ExprSpan",
    "Name", "Literal", "Tuple", "BinOp", "UnOp", "BoolOp",
    "Compare", "Call", "Keyword", "Attr", "Subscript", "Slice",
    "IfExpr", "List"
};

static const char *tn_bop_names[TN_BOP_COUNT] = {
    "+", "-", "*", "/", "//", "%", "**", "@",
    "&", "|", "^", "<<", ">>"
};

static const char *tn_uop_names[TN_UOP_COUNT] = {
    "+", "-", "~", "not"
};

static const char *tn_lop_names[TN_LOP_COUNT] = {
    "and", "or"
};

static const char *tn_cmp_names[TN_CMP_COUNT] = {
    "<", "<=", ">", ">=", "==", "!=",
    "is", "is not", "in", "not in"
};

static const char *tn_lit_names[TN_LIT_COUNT] = {
    "int", "float", "string", "None", "True", "False"
};

const char *tn_nk_name(int kind)
{
    if (kind < 0 || kind >= TN_NK_COUNT) return "?";
    return tn_nk_names[kind];
}

static void tn_ast_dump_node(const tn_parse_t *P, uint32_t idx,
                             int depth, FILE *out)
{
    if (idx >= P->num_nodes) return;
    const tn_node_t *n = &P->nodes[idx];
    for (int i = 0; i < depth; i++) fprintf(out, "  ");
    fprintf(out, "%s", tn_nk_name(n->kind));

    /* For nodes that wrap a single named identity (function defs,
     * params, modules, names), print the first identifier token. */
    if (n->kind == TN_NK_FUNCDEF || n->kind == TN_NK_PARAM ||
        n->kind == TN_NK_DOTTED_NAME || n->kind == TN_NK_NAME) {
        uint32_t tok = n->tok_off;
        while (tok < P->lex->num_tokens &&
               P->lex->tokens[tok].kind != TN_TOK_IDENT) tok++;
        if (tok < P->lex->num_tokens) {
            const tn_tok_t *t = &P->lex->tokens[tok];
            char text[64];
            tn_tok_text(P->lex, t, text, sizeof(text));
            fprintf(out, " '%s'", text);
        }
    }

    if (n->kind == TN_NK_LITERAL) {
        if (n->flags < TN_LIT_COUNT)
            fprintf(out, " %s", tn_lit_names[n->flags]);
        if (n->tok_off < P->lex->num_tokens) {
            char text[64];
            tn_tok_text(P->lex, &P->lex->tokens[n->tok_off],
                        text, sizeof(text));
            fprintf(out, " '%s'", text);
        }
    }

    if (n->kind == TN_NK_BINOP && n->flags < TN_BOP_COUNT) {
        fprintf(out, " %s", tn_bop_names[n->flags]);
    }
    if (n->kind == TN_NK_UNOP && n->flags < TN_UOP_COUNT) {
        fprintf(out, " %s", tn_uop_names[n->flags]);
    }
    if (n->kind == TN_NK_BOOLOP && n->flags < TN_LOP_COUNT) {
        fprintf(out, " %s", tn_lop_names[n->flags]);
    }
    if (n->kind == TN_NK_COMPARE && n->flags < TN_CMP_COUNT) {
        fprintf(out, " %s", tn_cmp_names[n->flags]);
    }

    if (n->kind == TN_NK_ATTR) {
        /* tok_off + flags points at the attribute name. */
        uint32_t attr_tok = n->tok_off + n->flags;
        if (attr_tok < P->lex->num_tokens) {
            char text[64];
            tn_tok_text(P->lex, &P->lex->tokens[attr_tok],
                        text, sizeof(text));
            fprintf(out, " .%s", text);
        }
    }

    if (n->kind == TN_NK_KEYWORD) {
        uint32_t name_tok = n->tok_off + n->flags;
        if (name_tok < P->lex->num_tokens) {
            char text[64];
            tn_tok_text(P->lex, &P->lex->tokens[name_tok],
                        text, sizeof(text));
            fprintf(out, " %s=", text);
        }
    }

    if (n->kind == TN_NK_SLICE) {
        fprintf(out, " %s%s%s",
                (n->flags & 1) ? "lo " : "",
                (n->flags & 2) ? "hi " : "",
                (n->flags & 4) ? "step" : "");
    }

    if (n->kind == TN_NK_EXPR_SPAN) {
        fprintf(out, " [%u..%u]", n->tok_off, n->tok_off + n->tok_len);
    }

    if (n->kind == TN_NK_AUG_ASSIGN) {
        static const char *aug_names[TN_AUG_COUNT] = {
            "+=", "-=", "*=", "/=", "//=", "%=", "**=",
            "&=", "|=", "^=", "<<=", ">>=", "@="
        };
        if (n->flags < TN_AUG_COUNT)
            fprintf(out, " %s", aug_names[n->flags]);
    }

    fprintf(out, "\n");

    uint32_t nk = tn_node_nkids(n);
    for (uint32_t i = 0; i < nk; i++) {
        tn_ast_dump_node(P, tn_node_kid(P, idx, i), depth + 1, out);
    }
}

void tn_ast_dump(const tn_parse_t *P, FILE *out)
{
    if (P->root == 0) {
        fprintf(out, "(empty)\n");
        return;
    }
    tn_ast_dump_node(P, P->root, 0, out);
    fprintf(out, "\n%u nodes, %d error(s)\n",
            P->num_nodes, P->num_errors);
}
