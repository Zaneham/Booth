#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

/* Every node gets a name. Even the ones that probably shouldn't exist. */

static const char *ast_names[] = {
    [AST_NONE]          = "NONE",
    [AST_INT_LIT]       = "int_lit",
    [AST_FLOAT_LIT]     = "float_lit",
    [AST_STRING_LIT]    = "string_lit",
    [AST_CHAR_LIT]      = "char_lit",
    [AST_BOOL_LIT]      = "bool_lit",
    [AST_NULL_LIT]      = "null_lit",
    [AST_IDENT]         = "ident",
    [AST_BINARY]        = "binary",
    [AST_UNARY_PREFIX]  = "unary_pre",
    [AST_UNARY_POSTFIX] = "unary_post",
    [AST_TERNARY]       = "ternary",
    [AST_CALL]          = "call",
    [AST_LAUNCH]        = "launch",
    [AST_MEMBER]        = "member",
    [AST_SUBSCRIPT]     = "subscript",
    [AST_CAST]          = "cast",
    [AST_SIZEOF]        = "sizeof",
    [AST_PAREN]         = "paren",
    [AST_INIT_LIST]     = "init_list",
    [AST_SCOPE_RES]     = "scope",
    [AST_RANGE_FOR]     = "range_for",
    [AST_TEMPLATE_ARGS] = "template_args",
    [AST_PACK_EXP]      = "pack_exp",
    [AST_PACK_SIZE]     = "pack_size",
    [AST_FOLD]          = "fold",
    [AST_EXPR_STMT]     = "expr_stmt",
    [AST_BLOCK]         = "block",
    [AST_IF]            = "if",
    [AST_FOR]           = "for",
    [AST_WHILE]         = "while",
    [AST_DO_WHILE]      = "do_while",
    [AST_SWITCH]        = "switch",
    [AST_CASE]          = "case",
    [AST_DEFAULT]       = "default",
    [AST_RETURN]        = "return",
    [AST_BREAK]         = "break",
    [AST_CONTINUE]      = "continue",
    [AST_GOTO]          = "goto",
    [AST_LABEL]         = "label",
    [AST_ASM]           = "asm",
    [AST_ASM_OP]        = "asm_op",
    [AST_TYPE_SPEC]     = "type",
    [AST_DECLARATOR]    = "declarator",
    [AST_PARAM]         = "param",
    [AST_VAR_DECL]      = "var_decl",
    [AST_FUNC_DEF]      = "func_def",
    [AST_FUNC_DECL]     = "func_decl",
    [AST_STRUCT_DEF]    = "struct_def",
    [AST_ENUM_DEF]      = "enum_def",
    [AST_ENUMERATOR]    = "enumerator",
    [AST_TYPEDEF]       = "typedef",
    [AST_USING]         = "using",
    [AST_LAMBDA]        = "lambda",
    [AST_NEW]           = "new",
    [AST_DELETE]        = "delete",
    [AST_NAMESPACE]     = "namespace",
    [AST_TEMPLATE_DECL] = "template_decl",
    [AST_TEMPLATE_PARAM]= "template_param",
    [AST_TEMPLATE_INST] = "template_inst",
    [AST_BASE]          = "base",
    [AST_PP_DIRECTIVE]  = "pp_directive",
    [AST_TRANSLATION_UNIT] = "translation_unit",
};

const char *ast_type_name(int type)
{
    if (type >= 0 && type < AST_TYPE_COUNT)
        return ast_names[type] ? ast_names[type] : "???";
    return "???";
}

void parser_init(parser_t *P, const token_t *tokens, uint32_t num_tokens,
                 const char *src, ast_node_t *nodes, uint32_t max_nodes)
{
    memset(P, 0, sizeof(*P));
    P->tokens = tokens;
    P->num_tokens = num_tokens;
    P->pos = 0;
    P->src = src;
    P->nodes = nodes;
    P->num_nodes = 1; /* index 0: the void. Nothing lives here. */
    P->max_nodes = max_nodes;
    memset(&nodes[0], 0, sizeof(ast_node_t));
}

static const token_t *cur(const parser_t *P)
{
    return &P->tokens[P->pos < P->num_tokens ? P->pos : P->num_tokens - 1];
}

static int cur_type(const parser_t *P)
{
    return cur(P)->type;
}

/* The current token's source text, for friendly "got '%s'" messages.
 * Falls back to the token kind name for zero-length tokens like EOF. */
static const char *cur_text(const parser_t *P, char *buf, size_t bufsz)
{
    const token_t *t = cur(P);
    if (t->len == 0 || !P->src) return token_type_name(t->type);
    uint32_t n = t->len;
    if (n >= bufsz) n = (uint32_t)bufsz - 1;
    memcpy(buf, P->src + t->offset, (size_t)n);
    buf[n] = '\0';
    return buf;
}

static int peek_type(const parser_t *P, int ahead)
{
    uint32_t p = P->pos + (uint32_t)ahead;
    if (p >= P->num_tokens) p = P->num_tokens - 1;
    return P->tokens[p].type;
}

static void advance(parser_t *P)
{
    if (P->pos < P->num_tokens) P->pos++;
}

static void parse_error(parser_t *P, bc_eid_t eid, ...)
{
    if (P->num_errors < BC_MAX_ERRORS) {
        bc_error_t *e = &P->errors[P->num_errors++];
        const token_t *t = cur(P);
        e->loc.line = t->line;
        e->loc.col = t->col;
        e->loc.offset = t->offset;
        e->code = BC_ERR_PARSE;
        e->eid  = (uint16_t)eid;
        va_list ap;
        va_start(ap, eid);
        vsnprintf(e->msg, sizeof(e->msg), bc_efmt(eid), ap);
        va_end(ap);
    }
}

static void nderr(parser_t *P, uint32_t node, bc_eid_t eid, ...)
{
    if (P->num_errors < BC_MAX_ERRORS) {
        bc_error_t *e = &P->errors[P->num_errors++];
        e->loc.line = P->nodes[node].line;
        e->loc.col = P->nodes[node].col;
        e->loc.offset = 0;
        e->code = BC_ERR_PARSE;
        e->eid  = (uint16_t)eid;
        va_list ap;
        va_start(ap, eid);
        vsnprintf(e->msg, sizeof(e->msg), bc_efmt(eid), ap);
        va_end(ap);
    }
}

static int match(parser_t *P, int type)
{
    if (cur_type(P) == type) { advance(P); return 1; }
    return 0;
}

static int expect(parser_t *P, int type)
{
    if (cur_type(P) == type) { advance(P); return 1; }
    char got[64];
    parse_error(P, BC_E020,
                token_type_name(type), cur_text(P, got, sizeof got));
    return 0;
}

static uint32_t alloc_node(parser_t *P, int type)
{
    if (P->num_nodes >= P->max_nodes) {
        parse_error(P, BC_E021);
        return 0;
    }
    uint32_t idx = P->num_nodes++;
    ast_node_t *n = &P->nodes[idx];
    memset(n, 0, sizeof(*n));
    n->type = (uint16_t)type;
    const token_t *t = cur(P);
    n->line = t->line;
    n->col = t->col;
    return idx;
}

static void add_child(parser_t *P, uint32_t parent, uint32_t child)
{
    if (!parent || !child) return;
    ast_node_t *p = &P->nodes[parent];
    if (!p->first_child) {
        p->first_child = child;
    } else {
        uint32_t c = p->first_child;
        uint32_t guard = P->max_nodes;
        while (P->nodes[c].next_sibling && --guard)
            c = P->nodes[c].next_sibling;
        P->nodes[c].next_sibling = child;
    }
}

/* ---- Type name registry for cast disambiguation ---- */

static int reg_tname(parser_t *P, uint32_t off, uint16_t len)
{
    if (P->num_tnames >= BC_MAX_TNAMES) return 0;
    P->tnames[P->num_tnames].off = off;
    P->tnames[P->num_tnames].len = len;
    P->num_tnames++;
    return 1;
}

static void unreg_tn(parser_t *P, int lo, int hi)
{
    int n = P->num_tnames, i;
    if (lo < 0 || hi > n || lo >= hi) return;
    for (i = hi; i < n; i++) P->tnames[i - (hi - lo)] = P->tnames[i];
    P->num_tnames = n - (hi - lo);
}

/* Text for a name offset. Anonymous struct names are sentinels into anon_buf,
 * not source positions, so they cannot be added to P->src. */
static const char *tntxt(const parser_t *P, uint32_t off)
{
    return off >= BC_ANON_BASE ? P->anon_buf + (off - BC_ANON_BASE)
                               : P->src + off;
}

/* Names sema resolves as types with no typedef anywhere in the source: the
 * stdint spellings, the half formats, and the CUDA vector types. The parser
 * has to recognise them too, or (uint32_t)-1 reads as a subtraction. Keep in
 * step with resolve_typespec in sema.c. */
static const char *const btnams[] = {
    "size_t", "ptrdiff_t", "uintptr_t", "intptr_t",
    "int8_t", "uint8_t", "int16_t", "uint16_t",
    "int32_t", "uint32_t", "int64_t", "uint64_t",
    "half", "__half", "_Float16",
    "nv_bfloat16", "__nv_bfloat16", "__bfloat16", "__hip_bfloat16",
    "float2", "float3", "float4",
    "double2", "double3", "double4",
    "int2", "int3", "int4",
    "uint2", "uint3", "uint4",
    "char2", "char3", "char4",
    "uchar2", "uchar3", "uchar4",
    "short2", "short3", "short4",
    "ushort2", "ushort3", "ushort4",
    "long1", "long2", "long3", "long4",
    "ulong1", "ulong2", "ulong3", "ulong4",
    "longlong1", "longlong2", "longlong3", "longlong4",
    "ulonglong1", "ulonglong2", "ulonglong3", "ulonglong4",
    "char1", "uchar1", "short1", "ushort1", "int1", "uint1",
    "float1", "double1",
    "half2", "__half2",
    "nv_bfloat162", "__nv_bfloat162", "__hip_bfloat162",
    "dim3"
};

static int is_utype(const parser_t *P, uint32_t off, uint16_t len)
{
    const char *q = tntxt(P, off);

    for (int i = 0; i < P->num_tnames; i++) {
        if (P->tnames[i].len == len &&
            memcmp(tntxt(P, P->tnames[i].off), q, len) == 0)
            return 1;
    }
    return 0;
}




#define NBTNAMS ((int)(sizeof btnams / sizeof btnams[0]))

static int btidx(const char *q, uint16_t len)
{
    for (int i = 0; i < NBTNAMS && i < BC_MAX_BTNAMS; i++)
        if (strlen(btnams[i]) == (size_t)len && memcmp(btnams[i], q, len) == 0)
            return i;
    return -1;
}

static int is_reg_type(const parser_t *P, uint32_t off, uint16_t len)
{
    if (is_utype(P, off, len)) return 1;
    return btidx(tntxt(P, off), len) >= 0;
}

static int is_ctype(const parser_t *P, uint32_t off, uint16_t len)
{
    if (is_utype(P, off, len)) return 1;
    int i = btidx(tntxt(P, off), len);
    return i >= 0 && !P->bshad[i];
}

static void bshset(parser_t *P, uint32_t off, uint16_t len)
{
    int i = btidx(tntxt(P, off), len);
    if (i >= 0) P->bshad[i] = 1;
}

static const char *const stmpls[] = {
    "is_same", "is_same_v", "integral_constant", "numeric_limits",
    "vector", "pair", "unordered_map", "unique_ptr", "array",
    "initializer_list", "atomic", "lock_guard", "unique_lock",
    "make_index_sequence", "index_sequence", "forward", "min", "max",
    "fragment"
};

static int is_stmpl(const char *q, uint16_t len)
{
    for (size_t i = 0; i < sizeof stmpls / sizeof stmpls[0]; i++)
        if (strlen(stmpls[i]) == (size_t)len && memcmp(stmpls[i], q, len) == 0)
            return 1;
    return 0;
}

static int is_tmpl(const parser_t *P, uint32_t off, uint16_t len)
{
    const char *q = tntxt(P, off);
    for (int i = 0; i < P->ntmpls; i++)
        if (P->tmpls[i].len == len &&
            memcmp(tntxt(P, P->tmpls[i].off), q, len) == 0)
            return 1;
    return is_stmpl(q, len);
}

static int reg_tmpl(parser_t *P, uint32_t off, uint16_t len)
{
    if (len == 0) return 1;
    if (is_tmpl(P, off, len)) return 1;
    if (P->ntmpls >= BC_MAX_TMPLS) return 0;
    P->tmpls[P->ntmpls].off = off;
    P->tmpls[P->ntmpls].len = len;
    P->ntmpls++;
    return 1;
}

/* ---- Parameter pack registry ---- */

static void pk_add(parser_t *P, uint32_t off, uint32_t len)
{
    if (P->npacks >= 32 || len == 0) return;
    P->packs[P->npacks].off = off;
    P->packs[P->npacks].len = len;
    P->npacks++;
}

static int pk_is(const parser_t *P, uint32_t off, uint32_t len)
{
    const char *q = tntxt(P, off);
    for (int i = 0; i < P->npacks; i++) {
        if (P->packs[i].len == len &&
            memcmp(tntxt(P, P->packs[i].off), q, (size_t)len) == 0)
            return 1;
    }
    return 0;
}

static int pk_tsp(const parser_t *P, uint32_t tsp)
{
    if (!tsp || P->nodes[tsp].type != AST_TYPE_SPEC) return 0;
    if (P->nodes[tsp].d.btype.kind != TYPE_NAME) return 0;
    uint32_t nm = P->nodes[tsp].first_child;
    if (!nm || P->nodes[nm].type != AST_IDENT) return 0;
    return pk_is(P, P->nodes[nm].d.text.offset, P->nodes[nm].d.text.len);
}

static int pk_sub(const parser_t *P, uint32_t node, int depth)
{
    if (!node || depth > 64) return 0;
    const ast_node_t *n = &P->nodes[node];
    if (n->type == AST_IDENT &&
        pk_is(P, n->d.text.offset, n->d.text.len)) return 1;
    for (uint32_t c = n->first_child; c; c = P->nodes[c].next_sibling)
        if (pk_sub(P, c, depth + 1)) return 1;
    return 0;
}

static void pk_chk(parser_t *P, uint32_t node, int in_exp, int depth)
{
    if (!node || depth > 64) return;
    ast_node_t *n = &P->nodes[node];
    int t = n->type;

    if (t == AST_TEMPLATE_PARAM) return;
    if (t == AST_PARAM && n->d.oper.op == PRM_PACK) return;
    if (t == AST_PACK_EXP || t == AST_PACK_SIZE || t == AST_FOLD) in_exp = 1;

    if (t == AST_IDENT && !in_exp &&
        pk_is(P, n->d.text.offset, n->d.text.len)) {
        char nm[64];
        uint32_t len = n->d.text.len < 63 ? n->d.text.len : 63;
        memcpy(nm, tntxt(P, n->d.text.offset), (size_t)len);
        nm[len] = 0;
        nderr(P, node, BC_E083, nm);
        return;
    }

    for (uint32_t c = n->first_child; c; c = P->nodes[c].next_sibling)
        pk_chk(P, c, in_exp, depth + 1);
}

static int is_fop(int t)
{
    switch (t) {
    case TOK_PLUS: case TOK_MINUS: case TOK_STAR: case TOK_SLASH:
    case TOK_PERCENT: case TOK_CARET: case TOK_AMP: case TOK_PIPE:
    case TOK_SHL: case TOK_SHR:
    case TOK_PLUS_EQ: case TOK_MINUS_EQ: case TOK_STAR_EQ:
    case TOK_SLASH_EQ: case TOK_PERCENT_EQ: case TOK_CARET_EQ:
    case TOK_AMP_EQ: case TOK_PIPE_EQ: case TOK_SHL_EQ: case TOK_SHR_EQ:
    case TOK_ASSIGN: case TOK_EQ: case TOK_NE: case TOK_LT: case TOK_GT:
    case TOK_LE: case TOK_GE: case TOK_LAND: case TOK_LOR: case TOK_COMMA:
        return 1;
    default:
        return 0;
    }
}

static int is_type_keyword(int type)
{
    switch (type) {
    case TOK_VOID: case TOK_CHAR: case TOK_SHORT: case TOK_INT:
    case TOK_LONG: case TOK_FLOAT: case TOK_DOUBLE: case TOK_BOOL:
    case TOK_SIGNED: case TOK_UNSIGNED: case TOK_AUTO:
    case TOK_STRUCT: case TOK_UNION: case TOK_ENUM: case TOK_CLASS:
    case TOK_CONST: case TOK_VOLATILE: case TOK_CONSTEXPR:
    case TOK_DECLTYPE:
        return 1;
    default:
        return 0;
    }
}

static int is_cuda_qualifier(int type)
{
    switch (type) {
    case TOK_CU_GLOBAL: case TOK_CU_DEVICE: case TOK_CU_HOST:
    case TOK_CU_SHARED: case TOK_CU_CONSTANT: case TOK_CU_MANAGED:
    case TOK_CU_GRID_CONSTANT: case TOK_CU_RESTRICT:
    case TOK_CU_FORCEINLINE: case TOK_CU_NOINLINE:
    case TOK_CU_LAUNCH_BOUNDS:
        return 1;
    default:
        return 0;
    }
}

static int is_storage_class(int type)
{
    switch (type) {
    case TOK_STATIC: case TOK_EXTERN: case TOK_REGISTER:
    case TOK_INLINE: case TOK_TYPEDEF:
    case TOK_VIRTUAL: case TOK_EXPLICIT: case TOK_MUTABLE:
    /* _Noreturn carries no flag. Nothing in BIR or any backend asks whether
       a callee returns, so accepting and dropping it is the whole semantics. */
    case TOK_NORETURN:
        return 1;
    default:
        return 0;
    }
}

static uint16_t cuda_flag_for(int tok_type)
{
    switch (tok_type) {
    case TOK_CU_GLOBAL:        return CUDA_GLOBAL;
    case TOK_CU_DEVICE:        return CUDA_DEVICE;
    case TOK_CU_HOST:          return CUDA_HOST;
    case TOK_CU_SHARED:        return CUDA_SHARED;
    case TOK_CU_CONSTANT:      return CUDA_CONSTANT;
    case TOK_CU_MANAGED:       return CUDA_MANAGED;
    case TOK_CU_GRID_CONSTANT: return CUDA_GRID_CONSTANT;
    case TOK_CU_RESTRICT:      return CUDA_RESTRICT;
    case TOK_CU_FORCEINLINE:   return CUDA_FORCEINLINE;
    case TOK_CU_NOINLINE:      return CUDA_NOINLINE;
    case TOK_CU_LAUNCH_BOUNDS: return CUDA_LAUNCH_BOUNDS;
    default: return 0;
    }
}

static uint16_t storage_flag_for(int tok_type)
{
    switch (tok_type) {
    case TOK_CONST:     return QUAL_CONST;
    case TOK_VOLATILE:  return QUAL_VOLATILE;
    case TOK_STATIC:    return QUAL_STATIC;
    case TOK_EXTERN:    return QUAL_EXTERN;
    case TOK_INLINE:    return QUAL_INLINE;
    case TOK_REGISTER:  return QUAL_REGISTER;
    case TOK_CONSTEXPR: return QUAL_CONSTEXPR;
    case TOK_TYPEDEF:   return QUAL_TYPEDEF;
    default: return 0;
    }
}

/* ---- Error Recovery ---- */

/* Skip to next semicolon, consuming it. Stops at } or EOF without consuming.
   The parser equivalent of "have you tried turning it off and on again." */
static void sync_past_semi(parser_t *P)
{
    int guard = 10000;
    while (cur_type(P) != TOK_EOF && --guard) {
        int t = cur_type(P);
        if (t == TOK_SEMI) { advance(P); return; }
        if (t == TOK_RBRACE) return;
        advance(P);
    }
}

/* Skip to next declaration/statement start or block boundary.
   Like fast-forwarding through the boring bits of a meeting. */
static void sync_to_next_decl(parser_t *P)
{
    int guard = 10000;
    while (cur_type(P) != TOK_EOF && --guard) {
        int t = cur_type(P);
        if (t == TOK_SEMI) { advance(P); return; }
        if (t == TOK_RBRACE) { advance(P); return; }
        if (t == TOK_LBRACE) return;
        if (is_storage_class(t) || is_cuda_qualifier(t) ||
            t == TOK_IF || t == TOK_FOR || t == TOK_WHILE || t == TOK_DO ||
            t == TOK_RETURN || t == TOK_STRUCT || t == TOK_CLASS ||
            t == TOK_ENUM || t == TOK_TYPEDEF)
            return;
        advance(P);
    }
}

static uint32_t parse_expr(parser_t *P, int min_prec);
static uint32_t parse_stmt(parser_t *P);
static uint32_t parse_type_spec(parser_t *P, uint16_t *quals, uint16_t *cuda);
static uint32_t parse_decl_or_stmt(parser_t *P);
static uint32_t fnptr(parser_t *P, int *depth);
static uint32_t fnpta(parser_t *P, int *depth, uint32_t owner);
static int is_fnptr(parser_t *P);
static uint32_t tnargs(parser_t *P);
static int tidend(const parser_t *P, uint32_t i);
static uint32_t parse_param_list(parser_t *P);
static uint32_t parse_block(parser_t *P);
static void skpar(parser_t *P);
static void qcopy(const parser_t *P, uint32_t i, char *out, size_t oz);

/* ---- Host Body Skip ---- */

/* State a host body parse may mutate. A failed attempt is rolled back so
 * unsupported C++ in a host function never costs the kernels beside it. */
typedef struct {
    uint32_t pos, num_nodes;
    int      errs, tn, np, nt, nq;
    int      gs, cp, tg;
    uint32_t anon_len, anon_cnt, cs_off, lbmax, lbmin;
    uint16_t cs_len;
    uint8_t  bshad[BC_MAX_BTNAMS];
} psnap_t;

static void pssave(parser_t *P, psnap_t *s)
{
    s->pos = P->pos;
    s->num_nodes = P->num_nodes;
    s->errs = P->num_errors;
    s->tn = P->num_tnames;
    s->np = P->npacks;
    s->nt = P->ntmpls;
    s->nq = P->nqrep;
    s->gs = P->gsplit;
    s->cp = P->cpend;
    s->tg = P->targ;
    s->anon_len = P->anon_len;
    s->anon_cnt = P->anon_cnt;
    s->cs_off = P->cs_off;
    s->cs_len = P->cs_len;
    s->lbmax = P->lb_max_pending;
    s->lbmin = P->lb_min_pending;
    memcpy(s->bshad, P->bshad, sizeof s->bshad);
}

static void psrest(parser_t *P, const psnap_t *s)
{
    P->pos = s->pos;
    P->num_nodes = s->num_nodes;
    P->num_errors = s->errs;
    P->num_tnames = s->tn;
    P->npacks = s->np;
    P->ntmpls = s->nt;
    P->nqrep = s->nq;
    P->gsplit = s->gs;
    P->cpend = s->cp;
    P->targ = s->tg;
    P->anon_len = s->anon_len;
    P->anon_cnt = s->anon_cnt;
    P->cs_off = s->cs_off;
    P->cs_len = s->cs_len;
    P->lb_max_pending = s->lbmax;
    P->lb_min_pending = s->lbmin;
    memcpy(P->bshad, s->bshad, sizeof P->bshad);
}

/* Walk back from the <<< to the start of the callee's name. */
static uint32_t calstart(const parser_t *P, uint32_t li, uint32_t lo)
{
    uint32_t j = li - 1u;
    int t = P->tokens[j].type;

    if (t == TOK_GT || t == TOK_SHR || t == TOK_LAUNCH_CLOSE) {
        int d = 0;
        uint32_t k = j;
        int hit = 0;
        KA_GUARD(g, 4096);
        while (g-- && k >= lo) {
            int tt = P->tokens[k].type;
            if (tt == TOK_GT) d++;
            else if (tt == TOK_SHR) d += 2;
            else if (tt == TOK_LAUNCH_CLOSE) d += 3;
            else if (tt == TOK_LT && --d == 0) { hit = 1; break; }
            if (k == lo) break;
            k--;
        }
        if (!hit || k <= lo) return 0;
        j = k - 1u;
        if (P->tokens[j].type != TOK_IDENT) return 0;
    } else if (t != TOK_IDENT) {
        return 0;
    }
    while (j >= lo + 2u && P->tokens[j - 1u].type == TOK_DCOLON &&
           P->tokens[j - 2u].type == TOK_IDENT)
        j -= 2u;
    return j;
}

/* Keep the launches in a skipped host body so template instantiation and
 * the host ctor's registration table still see them. */
static void hlaunch(parser_t *P, uint32_t hb, uint32_t lo, uint32_t hi)
{
    for (uint32_t i = lo; i < hi; i++) {
        uint32_t cs, n, sv_pos, sv_nodes;
        int sv_err;
        if (P->tokens[i].type != TOK_LAUNCH_OPEN) continue;
        cs = calstart(P, i, lo);
        if (!cs) continue;
        sv_pos = P->pos;
        sv_nodes = P->num_nodes;
        sv_err = P->num_errors;
        P->pos = cs;
        n = parse_expr(P, 0);
        if (P->num_errors != sv_err || !n || P->nodes[n].type != AST_LAUNCH
            || P->pos > hi || n < sv_nodes) {
            P->pos = sv_pos;
            P->num_nodes = sv_nodes;
            P->num_errors = sv_err;
            continue;
        }
        P->nodes[n].next_sibling = 0;
        add_child(P, hb, n);
    }
}

/* Skip a host body from its opening brace. What comes back is a plain block
 * holding only its launches, so nothing past the front end has to know. */
static uint32_t skphost(parser_t *P)
{
    uint32_t op = P->pos;
    uint32_t cl = op;
    int depth = 0, hit = 0;
    KA_GUARD(g, BC_MAX_TOKENS);
    for (uint32_t i = op; i < P->num_tokens && g--; i++) {
        int t = P->tokens[i].type;
        if (t == TOK_LBRACE) depth++;
        else if (t == TOK_RBRACE) {
            if (--depth == 0) { cl = i; hit = 1; break; }
        } else if (t == TOK_EOF) break;
    }
    if (!hit) {
        cl = P->num_tokens ? P->num_tokens - 1u : 0u;
        while (cl > op && P->tokens[cl].type == TOK_EOF) cl--;
    }
    uint32_t hb = alloc_node(P, AST_BLOCK);
    if (hb && hit && cl > op + 1u) hlaunch(P, hb, op + 1u, cl);
    P->pos = cl;
    if (P->pos < P->num_tokens) advance(P);
    return hb;
}

static int at_gt(const parser_t *P)
{
    int t = cur_type(P);
    return t == TOK_GT || t == TOK_SHR || t == TOK_LAUNCH_CLOSE;
}

static int eat_gt(parser_t *P)
{
    int t = cur_type(P);
    int n = (t == TOK_GT) ? 1 : (t == TOK_SHR) ? 2
          : (t == TOK_LAUNCH_CLOSE) ? 3 : 0;
    if (!n) return 0;
    if (P->gsplit == 0) P->gsplit = n;
    if (--P->gsplit == 0) advance(P);
    return 1;
}

int_lit_t parse_int_text(const char *s, uint32_t len)
{
    int_lit_t lit = {0};
    uint64_t v = 0;
    uint32_t i = 0, base = 10;

    if (len > 1 && s[0] == '0') {
        if (s[1] == 'x' || s[1] == 'X') { base = 16; i = 2; }
        else if (s[1] == 'b' || s[1] == 'B') { base = 2; i = 2; }
        else base = 8;
    }
    lit.dec = base == 10;
    for (; i < len; i++) {
        unsigned d;
        char c = s[i];

        if (c == '\'') continue;
        if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a') + 10u;
        else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A') + 10u;
        else break;
        if (d >= base) break;
        /* No base here can overflow while another hex digit still fits. */
        if (v > UINT64_MAX / 16 && v > (UINT64_MAX - d) / base) {
            lit.ovf = 1;
            break;
        }
        v = v * base + d;
    }
    lit.val = (int64_t)v;
    for (; i < len; i++) {
        if (s[i] == 'u' || s[i] == 'U') lit.uns = 1;
        if ((s[i] == 'l' || s[i] == 'L') && lit.lng < 2) lit.lng++;
    }
    return lit;
}

/* Pratt, 1973. Top Down Operator Precedence. The prophecy fulfilled. */

static int prefix_bp(int type)
{
    switch (type) {
    case TOK_BANG: case TOK_TILDE:
    case TOK_PLUS: case TOK_MINUS:
    case TOK_STAR: case TOK_AMP:
    case TOK_INC: case TOK_DEC:
        return 150;
    default:
        return -1;
    }
}

static int infix_bp(int type, int *right_bp)
{
    switch (type) {
    case TOK_COMMA:      *right_bp = 11; return 10;
    case TOK_ASSIGN:
    case TOK_PLUS_EQ: case TOK_MINUS_EQ:
    case TOK_STAR_EQ: case TOK_SLASH_EQ: case TOK_PERCENT_EQ:
    case TOK_SHL_EQ: case TOK_SHR_EQ:
    case TOK_AMP_EQ: case TOK_CARET_EQ: case TOK_PIPE_EQ:
                         *right_bp = 20; return 21;
    case TOK_QUESTION:   *right_bp = 30; return 31;
    case TOK_LOR:        *right_bp = 41; return 40;
    case TOK_LAND:       *right_bp = 51; return 50;
    case TOK_PIPE:       *right_bp = 61; return 60;
    case TOK_CARET:      *right_bp = 71; return 70;
    case TOK_AMP:        *right_bp = 81; return 80;
    case TOK_EQ: case TOK_NE:
                         *right_bp = 91; return 90;
    case TOK_LT: case TOK_GT: case TOK_LE: case TOK_GE:
                         *right_bp = 101; return 100;
    case TOK_SHL: case TOK_SHR:
                         *right_bp = 111; return 110;
    case TOK_PLUS: case TOK_MINUS:
                         *right_bp = 121; return 120;
    case TOK_STAR: case TOK_SLASH: case TOK_PERCENT:
                         *right_bp = 131; return 130;
    default:
        return -1;
    }
}

static int postfix_bp(int type)
{
    switch (type) {
    case TOK_INC: case TOK_DEC:
    case TOK_LPAREN: case TOK_LBRACKET:
    case TOK_DOT: case TOK_ARROW:
    case TOK_LAUNCH_OPEN:
        return 160;
    default:
        return -1;
    }
}

static int can_start_unary(int t)
{
    switch (t) {
    case TOK_INT_LIT: case TOK_FLOAT_LIT: case TOK_STRING_LIT:
    case TOK_CHAR_LIT: case TOK_IDENT: case TOK_LPAREN:
    case TOK_BANG: case TOK_TILDE: case TOK_PLUS: case TOK_MINUS:
    case TOK_STAR: case TOK_AMP: case TOK_INC: case TOK_DEC:
    case TOK_TRUE: case TOK_FALSE: case TOK_NULLPTR: case TOK_SIZEOF:
        return 1;
    default:
        return 0;
    }
}

static int looks_like_cast(parser_t *P)
{
    if (cur_type(P) != TOK_LPAREN) return 0;
    int t = peek_type(P, 1);
    if (is_type_keyword(t)) return 1;
    if (t == TOK_CU_DEVICE || t == TOK_CU_HOST) return 1;
    if (t == TOK_IDENT) {
        const token_t *id = &P->tokens[P->pos + 1 < P->num_tokens
                                        ? P->pos + 1 : P->num_tokens - 1];
        /* (ident*) or (ident**) — pointer cast to struct/vector type.
         * Star is INSIDE the parens (part of the type), not ambiguous, and
         * a mismatch backtracks below, so a header typedef still casts. */
        if (peek_type(P, 2) == TOK_STAR)
            return 1;
        if ((peek_type(P, 2) == TOK_AMP || peek_type(P, 2) == TOK_LAND) &&
            peek_type(P, 3) == TOK_RPAREN &&
            is_reg_type(P, id->offset, (uint16_t)id->len))
            return 1;
        /* (ident) anything — the classic C ambiguity. Every prefix operator
         * that is also infix reaches here, so the only sound test is whether
         * the name is a type in scope. Guess it and (a) + (b) quietly becomes
         * b. Cost of getting this wrong: one GPU aperture fault and an
         * afternoon of disassembly. */
        if (peek_type(P, 2) == TOK_RPAREN &&
            is_reg_type(P, id->offset, (uint16_t)id->len)) {
            int after = peek_type(P, 3);
            if (can_start_unary(after) || after == TOK_LBRACE)
                return 1;
        }
    }
    return 0;
}


static uint32_t pexp(parser_t *P, uint32_t arg)
{
    if (cur_type(P) != TOK_ELLIPSIS) return arg;
    advance(P);
    if (cur_type(P) == TOK_LBRACKET) {
        parse_error(P, BC_E030, "pack indexing");
        return arg;
    }
    if (!pk_sub(P, arg, 0)) parse_error(P, BC_E031);
    uint32_t n = alloc_node(P, AST_PACK_EXP);
    if (!n) return arg;
    add_child(P, n, arg);
    return n;
}

static int foldp(const parser_t *P)
{
    int depth = 0;
    for (uint32_t i = P->pos; i < P->num_tokens; i++) {
        int t = P->tokens[i].type;
        if (t == TOK_LPAREN || t == TOK_LBRACKET || t == TOK_LBRACE) depth++;
        else if (t == TOK_RPAREN || t == TOK_RBRACKET || t == TOK_RBRACE) {
            if (--depth <= 0) return 0;
        }
        else if (t == TOK_ELLIPSIS && depth == 1) return 1;
        else if (t == TOK_SEMI || t == TOK_EOF) return 0;
    }
    return 0;
}

static uint32_t pfold(parser_t *P)
{
    uint32_t n = alloc_node(P, AST_FOLD);
    char got[64];

    advance(P);
    if (cur_type(P) == TOK_ELLIPSIS) {
        advance(P);
        int op = cur_type(P);
        if (!is_fop(op)) {
            parse_error(P, BC_E020, "fold operator",
                        cur_text(P, got, sizeof got));
            return n;
        }
        advance(P);
        uint32_t e = parse_expr(P, 150);
        add_child(P, n, e);
        P->nodes[n].d.oper.op = op;
        if (cur_type(P) == TOK_RPAREN) {
            P->nodes[n].d.oper.flags = FLD_UL;
            if (!pk_sub(P, e, 0)) parse_error(P, BC_E031);
            advance(P);
            return n;
        }
        parse_error(P, BC_E020, ")", cur_text(P, got, sizeof got));
        return n;
    }

    uint32_t e1 = parse_expr(P, 150);
    add_child(P, n, e1);
    int op = cur_type(P);
    if (!is_fop(op)) {
        parse_error(P, BC_E020, "fold operator", cur_text(P, got, sizeof got));
        return n;
    }
    P->nodes[n].d.oper.op = op;
    advance(P);
    expect(P, TOK_ELLIPSIS);
    if (cur_type(P) == TOK_RPAREN) {
        P->nodes[n].d.oper.flags = FLD_UR;
        if (!pk_sub(P, e1, 0)) parse_error(P, BC_E031);
        advance(P);
        return n;
    }
    if (cur_type(P) != op) {
        parse_error(P, BC_E020, token_type_name(op),
                    cur_text(P, got, sizeof got));
        return n;
    }
    advance(P);
    uint32_t e2 = parse_expr(P, 150);
    add_child(P, n, e2);
    int p1 = pk_sub(P, e1, 0), p2 = pk_sub(P, e2, 0);
    if (p1 == p2) parse_error(P, BC_E031);
    P->nodes[n].d.oper.flags = p1 ? FLD_BR : FLD_BL;
    expect(P, TOK_RPAREN);
    return n;
}

static int plcap(parser_t *P, uint32_t n)
{
    advance(P);
    if (cur_type(P) == TOK_ASSIGN || cur_type(P) == TOK_AMP) {
        int nx = peek_type(P, 1);
        if (nx == TOK_RBRACKET || nx == TOK_COMMA) {
            P->nodes[n].d.oper.op = cur_type(P);
            advance(P);
            (void)match(P, TOK_COMMA);
        }
    }
    KA_GUARD(g, 64);
    while (g-- && cur_type(P) != TOK_RBRACKET && cur_type(P) != TOK_EOF) {
        int rf = match(P, TOK_AMP);
        uint32_t id;
        if (cur_type(P) != TOK_IDENT) return 1;
        id = alloc_node(P, AST_IDENT);
        if (!id) return 1;
        P->nodes[id].d.text.offset = cur(P)->offset;
        P->nodes[id].d.text.len = cur(P)->len;
        if (rf) P->nodes[id].qualifiers = QUAL_REF;
        add_child(P, n, id);
        advance(P);
        if (cur_type(P) == TOK_RBRACKET) return 0;
        if (!match(P, TOK_COMMA)) return 1;
    }
    return cur_type(P) == TOK_RBRACKET ? 0 : 1;
}

static uint32_t plamb(parser_t *P)
{
    uint32_t n = alloc_node(P, AST_LAMBDA);
    if (plcap(P, n)) {
        int d = 1;
        P->nodes[n].d.oper.flags |= LAM_BADC;
        KA_GUARD(g, 512);
        while (g-- && cur_type(P) != TOK_EOF) {
            int t = cur_type(P);
            if (t == TOK_LBRACKET) d++;
            else if (t == TOK_RBRACKET && --d == 0) { advance(P); break; }
            advance(P);
        }
    } else {
        expect(P, TOK_RBRACKET);
    }
    while (is_cuda_qualifier(cur_type(P))) advance(P);
    if (cur_type(P) == TOK_LPAREN) {
        advance(P);
        uint32_t ps = parse_param_list(P);
        if (ps) add_child(P, n, ps);
        expect(P, TOK_RPAREN);
    }
    while (cur_type(P) == TOK_MUTABLE || cur_type(P) == TOK_CONSTEXPR ||
           cur_type(P) == TOK_NOEXCEPT || is_cuda_qualifier(cur_type(P)))
        advance(P);
    if (match(P, TOK_ARROW)) {
        uint16_t q = 0, c = 0;
        int pd = 0;
        uint32_t rt = parse_type_spec(P, &q, &c);
        while (cur_type(P) == TOK_STAR || cur_type(P) == TOK_AMP ||
               cur_type(P) == TOK_CONST) {
            if (cur_type(P) == TOK_STAR) pd++;
            else if (cur_type(P) == TOK_AMP)
                P->nodes[n].d.oper.flags |= LAM_RREF;
            advance(P);
        }
        if (rt) add_child(P, n, rt);
        P->nodes[n].d.oper.flags |= pd << LAM_PDSH;
    }
    if (cur_type(P) == TOK_LBRACE) add_child(P, n, parse_block(P));
    return n;
}

static uint32_t newex(parser_t *P)
{
    uint32_t n = alloc_node(P, AST_NEW);
    advance(P);
    if (match(P, TOK_LPAREN)) skpar(P);
    uint16_t q = 0, c = 0;
    uint32_t ty = parse_type_spec(P, &q, &c);
    if (!ty) {
        parse_error(P, BC_E030, "a new expression without a type");
        return n;
    }
    add_child(P, n, ty);
    int pd = 0;
    while (cur_type(P) == TOK_STAR) { advance(P); pd++; }
    P->nodes[n].d.oper.flags = pd;
    while (cur_type(P) == TOK_LBRACKET) {
        advance(P);
        if (cur_type(P) != TOK_RBRACKET) add_child(P, n, parse_expr(P, 0));
        expect(P, TOK_RBRACKET);
    }
    int cl = cur_type(P) == TOK_LPAREN ? TOK_RPAREN
           : cur_type(P) == TOK_LBRACE ? TOK_RBRACE : 0;
    if (cl) {
        advance(P);
        while (cur_type(P) != cl && cur_type(P) != TOK_EOF) {
            add_child(P, n, pexp(P, parse_expr(P, 21)));
            if (!match(P, TOK_COMMA)) break;
        }
        expect(P, cl);
    }
    return n;
}

static uint32_t delex(parser_t *P)
{
    uint32_t n = alloc_node(P, AST_DELETE);
    advance(P);
    if (match(P, TOK_LBRACKET)) {
        expect(P, TOK_RBRACKET);
        P->nodes[n].d.oper.flags = 1;
    }
    add_child(P, n, parse_expr(P, 150));
    return n;
}

static uint32_t parse_primary(parser_t *P)
{
    int t = cur_type(P);

    if (t == TOK_LBRACKET && peek_type(P, 1) != TOK_LBRACKET)
        return plamb(P);
    if (t == TOK_NEW)    return newex(P);
    if (t == TOK_DELETE) return delex(P);

    if (t == TOK_INT_LIT) {
        uint32_t n = alloc_node(P, AST_INT_LIT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        return n;
    }
    if (t == TOK_FLOAT_LIT) {
        uint32_t n = alloc_node(P, AST_FLOAT_LIT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        return n;
    }
    if (t == TOK_STRING_LIT) {
        uint32_t n = alloc_node(P, AST_STRING_LIT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        while (cur_type(P) == TOK_STRING_LIT) {
            P->nodes[n].d.text.len =
                (cur(P)->offset + cur(P)->len) - P->nodes[n].d.text.offset;
            advance(P);
        }
        return n;
    }
    if (t == TOK_CHAR_LIT) {
        uint32_t n = alloc_node(P, AST_CHAR_LIT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        return n;
    }
    if (t == TOK_TRUE || t == TOK_FALSE) {
        uint32_t n = alloc_node(P, AST_BOOL_LIT);
        P->nodes[n].d.ival = (t == TOK_TRUE) ? 1 : 0;
        advance(P);
        return n;
    }
    if (t == TOK_NULLPTR) {
        uint32_t n = alloc_node(P, AST_NULL_LIT);
        advance(P);
        return n;
    }
    if (t == TOK_THIS) {
        uint32_t n = alloc_node(P, AST_IDENT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        return n;
    }
    if (t == TOK_IDENT && peek_type(P, 1) == TOK_LPAREN &&
        is_ctype(P, cur(P)->offset, (uint16_t)cur(P)->len)) {
        uint16_t fq = 0, fc = 0;
        uint32_t ft = parse_type_spec(P, &fq, &fc);
        uint32_t cast = alloc_node(P, AST_CAST);
        add_child(P, cast, ft);
        uint32_t a1 = 0, na = 0;
        uint32_t ilist = alloc_node(P, AST_INIT_LIST);
        int svt = P->targ;
        P->targ = 0;
        expect(P, TOK_LPAREN);
        while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
            uint32_t e = pexp(P, parse_expr(P, 21));
            if (!na) a1 = e;
            na++;
            add_child(P, ilist, e);
            if (!match(P, TOK_COMMA)) break;
        }
        P->targ = svt;
        expect(P, TOK_RPAREN);
        add_child(P, cast, na == 1 ? a1 : ilist);
        P->nodes[cast].d.oper.flags = 0;
        return cast;
    }
    if (t == TOK_IDENT) {
        uint32_t n = alloc_node(P, AST_IDENT);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P);
        uint32_t targs = 0;
        if (cur_type(P) == TOK_LT &&
            is_tmpl(P, P->nodes[n].d.text.offset,
                    (uint16_t)P->nodes[n].d.text.len))
            targs = tnargs(P);
        if (cur_type(P) == TOK_DCOLON) {
            uint32_t scope = alloc_node(P, AST_SCOPE_RES);
            if (targs) add_child(P, n, targs);
            add_child(P, scope, n);
            advance(P);
            uint32_t rhs = parse_primary(P);
            add_child(P, scope, rhs);
            return scope;
        }
        /* C++ aggregate init: TypeName { expr, expr, ... } */
        if (cur_type(P) == TOK_LBRACE) {
            uint32_t type_node = alloc_node(P, AST_TYPE_SPEC);
            P->nodes[type_node].d.btype.kind = TYPE_NAME;
            add_child(P, type_node, n);
            if (targs) add_child(P, type_node, targs);
            uint32_t ilist = alloc_node(P, AST_INIT_LIST);
            advance(P);
            while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
                uint32_t elem = pexp(P, parse_expr(P, 21));
                add_child(P, ilist, elem);
                if (!match(P, TOK_COMMA)) break;
            }
            expect(P, TOK_RBRACE);
            uint32_t cast = alloc_node(P, AST_CAST);
            add_child(P, cast, type_node);
            add_child(P, cast, ilist);
            P->nodes[cast].d.oper.flags = 0;
            return cast;
        }
        if (targs) add_child(P, n, targs);
        return n;
    }
    if (t == TOK_SIZEOF && peek_type(P, 1) == TOK_ELLIPSIS) {
        uint32_t n = alloc_node(P, AST_PACK_SIZE);
        advance(P);
        advance(P);
        expect(P, TOK_LPAREN);
        if (cur_type(P) == TOK_IDENT) {
            uint32_t id = alloc_node(P, AST_IDENT);
            P->nodes[id].d.text.offset = cur(P)->offset;
            P->nodes[id].d.text.len = cur(P)->len;
            if (!pk_is(P, cur(P)->offset, cur(P)->len)) {
                char got[64];
                parse_error(P, BC_E083, cur_text(P, got, sizeof got));
            }
            advance(P);
            add_child(P, n, id);
        } else {
            parse_error(P, BC_E022);
        }
        expect(P, TOK_RPAREN);
        return n;
    }
    if (t == TOK_SIZEOF) {
        uint32_t n = alloc_node(P, AST_SIZEOF);
        advance(P);
        if (match(P, TOK_LPAREN)) {
            if (is_type_keyword(cur_type(P)) ||
                (cur_type(P) == TOK_IDENT &&
                 peek_type(P, 1) == TOK_RPAREN &&
                 is_reg_type(P, cur(P)->offset, (uint16_t)cur(P)->len))) {
                uint16_t sq = 0, sc = 0;
                uint32_t inner = parse_type_spec(P, &sq, &sc);
                while (cur_type(P) == TOK_STAR) {
                    advance(P);
                    P->nodes[n].d.oper.flags++;
                }
                add_child(P, n, inner);
            } else {
                uint32_t inner = parse_expr(P, 0);
                add_child(P, n, inner);
            }
            expect(P, TOK_RPAREN);
        } else {
            uint32_t inner = parse_expr(P, 150);
            add_child(P, n, inner);
        }
        return n;
    }
    if (t == TOK_STATIC_CAST || t == TOK_CONST_CAST ||
        t == TOK_DYNAMIC_CAST || t == TOK_REINTERPRET_CAST) {
        advance(P);
        expect(P, TOK_LT);
        uint16_t quals = 0, cuda = 0;
        uint32_t type_node = parse_type_spec(P, &quals, &cuda);
        int ptr_depth = 0;
        while (cur_type(P) == TOK_STAR) { advance(P); ptr_depth++; }
        while (cur_type(P) == TOK_AMP || cur_type(P) == TOK_LAND) advance(P);
        if (!eat_gt(P)) {
            char got[64];
            parse_error(P, BC_E020, ">", cur_text(P, got, sizeof got));
        }
        expect(P, TOK_LPAREN);
        uint32_t cast = alloc_node(P, AST_CAST);
        add_child(P, cast, type_node);
        P->nodes[cast].d.oper.flags = ptr_depth;
        uint32_t operand = parse_expr(P, 0);
        add_child(P, cast, operand);
        expect(P, TOK_RPAREN);
        return cast;
    }
    if (is_type_keyword(t) && t != TOK_DECLTYPE
        && peek_type(P, 1) == TOK_LPAREN) {
        uint16_t fq = 0, fc = 0;
        uint32_t ft = parse_type_spec(P, &fq, &fc);
        uint32_t cast = alloc_node(P, AST_CAST);
        add_child(P, cast, ft);
        P->nodes[cast].d.oper.flags = 0;
        expect(P, TOK_LPAREN);
        uint32_t a1 = 0, na = 0;
        uint32_t ilist = alloc_node(P, AST_INIT_LIST);
        int svt = P->targ;
        P->targ = 0;
        while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
            uint32_t e = pexp(P, parse_expr(P, 21));
            if (!na) a1 = e;
            na++;
            add_child(P, ilist, e);
            if (!match(P, TOK_COMMA)) break;
        }
        P->targ = svt;
        expect(P, TOK_RPAREN);
        add_child(P, cast, na == 1 ? a1 : ilist);
        return cast;
    }
    if (t == TOK_DECLTYPE) {
        uint16_t dq = 0, dc = 0;
        uint32_t ts = parse_type_spec(P, &dq, &dc);
        if (!ts) return 0;
        if (cur_type(P) == TOK_DCOLON) {
            uint32_t sc = alloc_node(P, AST_SCOPE_RES);
            add_child(P, sc, ts);
            advance(P);
            add_child(P, sc, parse_primary(P));
            return sc;
        }
        return ts;
    }
    if (t == TOK_LPAREN && foldp(P))
        return pfold(P);
    if (looks_like_cast(P)) {
        uint32_t saved = P->pos;
        advance(P);
        uint16_t quals = 0, cuda = 0;
        uint32_t type_node = parse_type_spec(P, &quals, &cuda);
        int ptr_depth = 0;
        while (cur_type(P) == TOK_STAR) { advance(P); ptr_depth++; }
        while (cur_type(P) == TOK_AMP || cur_type(P) == TOK_LAND) advance(P);
        if (cur_type(P) == TOK_RPAREN && type_node) {
            advance(P);
            uint32_t cast = alloc_node(P, AST_CAST);
            add_child(P, cast, type_node);
            P->nodes[cast].d.oper.flags = ptr_depth;
            uint32_t operand = parse_expr(P, 150);
            add_child(P, cast, operand);
            return cast;
        }
        P->pos = saved;
    }
    if (t == TOK_LPAREN) {
        int svt = P->targ;
        advance(P);
        P->targ = 0;
        uint32_t inner = parse_expr(P, 0);
        P->targ = svt;
        expect(P, TOK_RPAREN);
        uint32_t n = alloc_node(P, AST_PAREN);
        add_child(P, n, inner);
        return n;
    }
    if (t == TOK_LBRACE) {
        uint32_t n = alloc_node(P, AST_INIT_LIST);
        int svt = P->targ;
        advance(P);
        P->targ = 0;
        while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
            uint32_t elem = pexp(P, parse_expr(P, 21));
            add_child(P, n, elem);
            if (!match(P, TOK_COMMA)) break;
        }
        P->targ = svt;
        expect(P, TOK_RBRACE);
        return n;
    }

    int bp = prefix_bp(t);
    if (bp >= 0) {
        uint32_t n = alloc_node(P, AST_UNARY_PREFIX);
        P->nodes[n].d.oper.op = t;
        advance(P);
        uint32_t operand = parse_expr(P, bp);
        add_child(P, n, operand);
        return n;
    }

    parse_error(P, BC_E022);
    advance(P);
    return 0;
}

static int mtlt(const parser_t *P, uint32_t off, uint16_t len)
{
    int e;

    if (cur_type(P) != TOK_LT || !is_tmpl(P, off, len)) return 0;
    e = tidend(P, P->pos);
    return e > 0 && e < (int)P->num_tokens
        && P->tokens[e].type == TOK_LPAREN;
}

static uint32_t parse_expr(parser_t *P, int min_prec)
{
    uint32_t lhs = parse_primary(P);
    if (!lhs) return 0;

    for (;;) {
        int t = cur_type(P);
        if (t == TOK_EOF || t == TOK_SEMI || t == TOK_RBRACE) break;
        if (t == TOK_ELLIPSIS && peek_type(P, 1) == TOK_LBRACKET) {
            parse_error(P, BC_E030, "pack indexing");
            break;
        }

        int pbp = postfix_bp(t);
        if (pbp >= 0 && pbp >= min_prec) {
            if (t == TOK_INC || t == TOK_DEC) {
                uint32_t n = alloc_node(P, AST_UNARY_POSTFIX);
                P->nodes[n].d.oper.op = t;
                advance(P);
                add_child(P, n, lhs);
                lhs = n;
                continue;
            }
            if (t == TOK_LPAREN) {
                uint32_t call = alloc_node(P, AST_CALL);
                int svt = P->targ;
                add_child(P, call, lhs);
                advance(P);
                P->targ = 0;
                while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
                    uint32_t arg = pexp(P, parse_expr(P, 21));
                    add_child(P, call, arg);
                    if (!match(P, TOK_COMMA)) break;
                }
                P->targ = svt;
                expect(P, TOK_RPAREN);
                lhs = call;
                continue;
            }
            if (t == TOK_LBRACKET) {
                uint32_t sub = alloc_node(P, AST_SUBSCRIPT);
                int svt = P->targ;
                add_child(P, sub, lhs);
                advance(P);
                P->targ = 0;
                uint32_t idx = parse_expr(P, 0);
                P->targ = svt;
                add_child(P, sub, idx);
                expect(P, TOK_RBRACKET);
                lhs = sub;
                continue;
            }
            if (t == TOK_DOT || t == TOK_ARROW) {
                uint32_t mem = alloc_node(P, AST_MEMBER);
                P->nodes[mem].d.member.is_arrow = (t == TOK_ARROW);
                add_child(P, mem, lhs);
                advance(P);
                match(P, TOK_TEMPLATE);
                uint32_t field = alloc_node(P, AST_IDENT);
                P->nodes[field].d.text.offset = cur(P)->offset;
                P->nodes[field].d.text.len = cur(P)->len;
                advance(P);
                if (mtlt(P, P->nodes[field].d.text.offset,
                         (uint16_t)P->nodes[field].d.text.len))
                    add_child(P, field, tnargs(P));
                add_child(P, mem, field);
                lhs = mem;
                continue;
            }
            if (t == TOK_LAUNCH_OPEN) {
                /* <<<grid, block[, smem[, stream]]>>>(args) */
                uint32_t launch = alloc_node(P, AST_LAUNCH);
                int ncfg = 2;
                add_child(P, launch, lhs);
                advance(P);
                uint32_t grid = parse_expr(P, 21);
                add_child(P, launch, grid);
                expect(P, TOK_COMMA);
                uint32_t block = parse_expr(P, 21);
                add_child(P, launch, block);
                if (match(P, TOK_COMMA)) {
                    uint32_t smem = parse_expr(P, 21);
                    add_child(P, launch, smem);
                    ncfg = 3;
                    if (match(P, TOK_COMMA)) {
                        uint32_t stream = parse_expr(P, 21);
                        add_child(P, launch, stream);
                        ncfg = 4;
                    }
                }
                P->nodes[launch].d.oper.op = ncfg;
                expect(P, TOK_LAUNCH_CLOSE);
                expect(P, TOK_LPAREN);
                while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
                    uint32_t arg = pexp(P, parse_expr(P, 21));
                    add_child(P, launch, arg);
                    if (!match(P, TOK_COMMA)) break;
                }
                expect(P, TOK_RPAREN);
                lhs = launch;
                continue;
            }
        }

        if (P->targ && at_gt(P)) break;

        int right_bp;
        int left_bp = infix_bp(t, &right_bp);
        if (left_bp < 0 || left_bp < min_prec) break;

        if (t == TOK_QUESTION) {
            uint32_t tern = alloc_node(P, AST_TERNARY);
            advance(P);
            add_child(P, tern, lhs);
            uint32_t then_expr = parse_expr(P, 0);
            add_child(P, tern, then_expr);
            expect(P, TOK_COLON);
            uint32_t else_expr = parse_expr(P, right_bp);
            add_child(P, tern, else_expr);
            lhs = tern;
            continue;
        }

        uint32_t bin = alloc_node(P, AST_BINARY);
        P->nodes[bin].d.oper.op = t;
        advance(P);
        uint32_t rhs = parse_expr(P, right_bp);
        add_child(P, bin, lhs);
        add_child(P, bin, rhs);
        lhs = bin;
    }

    return lhs;
}

/* Where we divine the programmer's intent from a soup of keywords */

static void skpar(parser_t *P)
{
    int d = 1;
    KA_GUARD(g, 4096);
    while (g-- && cur_type(P) != TOK_EOF) {
        int t = cur_type(P);
        advance(P);
        if (t == TOK_LPAREN) d++;
        else if (t == TOK_RPAREN && --d == 0) return;
    }
}

/* [[noreturn]], [[maybe_unused]] and the rest. Booth models none of them and
   they are all hints, so the run is consumed whole. Returns 1 if it ate one. */
static int skatt(parser_t *P)
{
    int got = 0;
    KA_GUARD(g, 64);
    while (g-- && cur_type(P) == TOK_LBRACKET && peek_type(P, 1) == TOK_LBRACKET) {
        int depth = 0;
        KA_GUARD(h, 4096);
        while (h-- && cur_type(P) != TOK_EOF) {
            int t = cur_type(P);
            if (t == TOK_LBRACKET) depth++;
            else if (t == TOK_RBRACKET) depth--;
            advance(P);
            if (depth == 0) break;
        }
        got = 1;
    }
    return got;
}

static uint32_t algcl(parser_t *P)
{
    uint32_t e = 0;

    advance(P);
    if (match(P, TOK_LPAREN)) {
        e = parse_expr(P, 21);
        expect(P, TOK_RPAREN);
    }
    return e;
}

static uint32_t parse_type_spec(parser_t *P, uint16_t *quals, uint16_t *cuda)
{
    uint32_t alg = 0;

    *quals = 0;
    *cuda = 0;

    for (;;) {
        int ct = cur_type(P);
        if (ct == TOK_LBRACKET && peek_type(P, 1) == TOK_LBRACKET) {
            if (!skatt(P)) break;
        } else if (is_cuda_qualifier(ct)) {
            *cuda |= cuda_flag_for(ct);
            advance(P);
            /* __launch_bounds__(maxThreads[, minBlocks]) — actually read the numbers
               this time, instead of pretending they don't exist */
            if ((ct == TOK_CU_LAUNCH_BOUNDS) && cur_type(P) == TOK_LPAREN) {
                advance(P);  /* ( */
                uint32_t max_expr = parse_expr(P, 21);
                if (max_expr && P->nodes[max_expr].type == AST_INT_LIT)
                    P->lb_max_pending = (uint32_t)parse_int_text(
                        P->src + P->nodes[max_expr].d.text.offset,
                        P->nodes[max_expr].d.text.len).val;
                if (match(P, TOK_COMMA)) {
                    uint32_t min_expr = parse_expr(P, 21);
                    if (min_expr && P->nodes[min_expr].type == AST_INT_LIT)
                        P->lb_min_pending = (uint32_t)parse_int_text(
                            P->src + P->nodes[min_expr].d.text.offset,
                            P->nodes[min_expr].d.text.len).val;
                }
                expect(P, TOK_RPAREN);
            }
        } else if (ct == TOK_CU_ALIGN || ct == TOK_ALIGNAS) {
            uint32_t e = algcl(P);
            if (e) alg = e;
        } else if (ct == TOK_TYPENAME) {
            advance(P);
        } else if (is_storage_class(ct) || ct == TOK_CONST ||
                   ct == TOK_VOLATILE || ct == TOK_CONSTEXPR) {
            *quals |= storage_flag_for(ct);
            advance(P);
            if (ct == TOK_EXTERN && cur_type(P) == TOK_STRING_LIT)
                advance(P);  /* skip "C" / "C++" linkage spec */
        } else {
            break;
        }
    }

    uint32_t node = alloc_node(P, AST_TYPE_SPEC);
    ast_node_t *n = &P->nodes[node];
    n->algn = alg;
    n->d.btype.is_unsigned = 0;
    n->d.btype.kind = TYPE_INT;

    int got_type = 0;
    for (;;) {
        int t = cur_type(P);
        if (t == TOK_UNSIGNED) { n->d.btype.is_unsigned = 1; advance(P); got_type = 1; }
        else if (t == TOK_SIGNED) { n->d.btype.is_unsigned = 0; advance(P); got_type = 1; }
        else if (t == TOK_VOID) { n->d.btype.kind = TYPE_VOID; advance(P); got_type = 1; break; }
        else if (t == TOK_BOOL) { n->d.btype.kind = TYPE_BOOL; advance(P); got_type = 1; break; }
        else if (t == TOK_CHAR) { n->d.btype.kind = TYPE_CHAR; advance(P); got_type = 1; break; }
        else if (t == TOK_SHORT) { n->d.btype.kind = TYPE_SHORT; advance(P); got_type = 1; break; }
        else if (t == TOK_INT) { n->d.btype.kind = TYPE_INT; advance(P); got_type = 1; break; }
        else if (t == TOK_LONG) {
            advance(P); got_type = 1;
            if (cur_type(P) == TOK_LONG) { n->d.btype.kind = TYPE_LLONG; advance(P); }
            else if (cur_type(P) == TOK_DOUBLE) { n->d.btype.kind = TYPE_LDOUBLE; advance(P); }
            else { n->d.btype.kind = TYPE_LONG; }
            break;
        }
        else if (t == TOK_FLOAT) { n->d.btype.kind = TYPE_FLOAT; advance(P); got_type = 1; break; }
        else if (t == TOK_DOUBLE) { n->d.btype.kind = TYPE_DOUBLE; advance(P); got_type = 1; break; }
        else if (t == TOK_AUTO) { n->d.btype.kind = TYPE_AUTO; advance(P); got_type = 1; break; }
        else if (t == TOK_DECLTYPE) {
            n->d.btype.kind = TYPE_DECLTYPE;
            advance(P);
            expect(P, TOK_LPAREN);
            add_child(P, node, parse_expr(P, 0));
            expect(P, TOK_RPAREN);
            got_type = 1;
            break;
        }
        else if (t == TOK_STRUCT || t == TOK_UNION || t == TOK_CLASS) {
            n->d.btype.kind = (t == TOK_STRUCT) ? TYPE_STRUCT :
                              (t == TOK_UNION) ? TYPE_UNION : TYPE_CLASS;
            advance(P);
            while (cur_type(P) == TOK_CU_ALIGN || cur_type(P) == TOK_ALIGNAS) {
                uint32_t e = algcl(P);
                if (e) n->algn = e;
            }
            if (cur_type(P) == TOK_IDENT) {
                uint32_t name = alloc_node(P, AST_IDENT);
                P->nodes[name].d.text.offset = cur(P)->offset;
                P->nodes[name].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, node, name);
                if (cur_type(P) == TOK_LT &&
                    is_tmpl(P, P->nodes[name].d.text.offset,
                            (uint16_t)P->nodes[name].d.text.len))
                    add_child(P, node, tnargs(P));
            }
            got_type = 1;
            break;
        }
        else if (t == TOK_ENUM) {
            n->d.btype.kind = TYPE_ENUM;
            advance(P);
            if (cur_type(P) == TOK_CLASS || cur_type(P) == TOK_STRUCT) {
                advance(P);
                *quals |= QUAL_SCOPED;
            }
            if (cur_type(P) == TOK_IDENT) {
                uint32_t name = alloc_node(P, AST_IDENT);
                P->nodes[name].d.text.offset = cur(P)->offset;
                P->nodes[name].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, node, name);
            }
            if (cur_type(P) == TOK_COLON) {
                advance(P);
                uint16_t q3, c3;
                parse_type_spec(P, &q3, &c3);
            }
            got_type = 1;
            break;
        }
        else if (t == TOK_IDENT) {
            if (got_type) break;
            n->d.btype.kind = TYPE_NAME;
            uint32_t name = alloc_node(P, AST_IDENT);
            P->nodes[name].d.text.offset = cur(P)->offset;
            P->nodes[name].d.text.len = cur(P)->len;
            advance(P);
            add_child(P, node, name);
            uint32_t last = name;
            if (cur_type(P) == TOK_LT &&
                is_tmpl(P, P->nodes[name].d.text.offset,
                        (uint16_t)P->nodes[name].d.text.len)) {
                add_child(P, node, tnargs(P));
                last = 0;
            }
            KA_GUARD(qg, 8);
            while (qg-- && cur_type(P) == TOK_DCOLON) {
                advance(P);
                uint32_t rhs = alloc_node(P, AST_IDENT);
                P->nodes[rhs].d.text.offset = cur(P)->offset;
                P->nodes[rhs].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, node, rhs);
                last = rhs;
            }
            if (last && cur_type(P) == TOK_LT &&
                is_tmpl(P, P->nodes[last].d.text.offset,
                        (uint16_t)P->nodes[last].d.text.len))
                add_child(P, node, tnargs(P));
            got_type = 1;
            break;
        }
        else if (t == TOK_CONST || t == TOK_VOLATILE) {
            *quals |= storage_flag_for(t);
            advance(P);
        }
        else break;
    }

    if (!got_type) {
        P->num_nodes--;
        return 0;
    }

    for (;;) {
        int tq = cur_type(P);
        if (tq == TOK_CONST || tq == TOK_VOLATILE || tq == TOK_CONSTEXPR ||
            is_storage_class(tq))
            *quals |= storage_flag_for(tq);
        else if (is_cuda_qualifier(tq) && tq != TOK_CU_LAUNCH_BOUNDS)
            *cuda |= cuda_flag_for(tq);
        else
            break;
        advance(P);
    }

    n->qualifiers = *quals;
    n->cuda_flags = *cuda;
    return node;
}

static int targ_t(const parser_t *P)
{
    int t = cur_type(P);
    if (is_type_keyword(t) || t == TOK_CONST || t == TOK_VOLATILE) return 1;
    if (t != TOK_IDENT) return 0;
    if (peek_type(P, 1) == TOK_DCOLON) {
        if (peek_type(P, 2) != TOK_IDENT) return 0;
        const token_t *q = &P->tokens[P->pos + 2 < P->num_tokens
                                       ? P->pos + 2 : P->num_tokens - 1];
        return is_reg_type(P, q->offset, (uint16_t)q->len)
            || is_tmpl(P, q->offset, (uint16_t)q->len);
    }
    return is_reg_type(P, cur(P)->offset, (uint16_t)cur(P)->len);
}

static uint32_t tnargs(parser_t *P)
{
    uint32_t targs = alloc_node(P, AST_TEMPLATE_ARGS);
    int svt = P->targ;
    char got[64];

    advance(P);
    P->targ = 1;
    KA_GUARD(g, 64);
    while (g-- && !at_gt(P) && cur_type(P) != TOK_EOF) {
        uint32_t ta = 0;
        if (targ_t(P)) {
            uint16_t q2, c2;
            uint32_t sp = P->pos;
            int pd = 0;
            ta = parse_type_spec(P, &q2, &c2);
            while (cur_type(P) == TOK_STAR || cur_type(P) == TOK_AMP) {
                if (cur_type(P) == TOK_STAR) pd++;
                else if (ta) P->nodes[ta].qualifiers |= QUAL_DECOR;
                advance(P);
            }
            if (ta && pd > 0 && pd <= 3)
                P->nodes[ta].qualifiers |= (uint16_t)
                    (((pd & 1) ? QUAL_PTR1 : 0) | ((pd & 2) ? QUAL_PTR2 : 0));
            else if (ta && pd > 3)
                P->nodes[ta].qualifiers |= QUAL_DECOR;
            if (ta && cur_type(P) == TOK_LBRACKET) {
                advance(P);
                if (cur_type(P) == TOK_RBRACKET) {
                    P->nodes[ta].arrx = TS_AUNS;
                } else {
                    uint32_t ex = parse_expr(P, 0);
                    P->nodes[ta].arrx = ex ? ex : TS_AUNS;
                }
                if (!match(P, TOK_RBRACKET)) P->nodes[ta].arrx = TS_AUNS;
            }
            if (!ta || !(at_gt(P) || cur_type(P) == TOK_COMMA ||
                         cur_type(P) == TOK_ELLIPSIS)) {
                P->pos = sp;
                ta = 0;
            }
        }
        if (!ta) ta = parse_expr(P, 21);
        add_child(P, targs, pexp(P, ta));
        if (!match(P, TOK_COMMA)) break;
    }
    P->targ = svt;
    if (!eat_gt(P))
        parse_error(P, BC_E020, ">", cur_text(P, got, sizeof got));
    return targs;
}

static uint32_t parse_param_list(parser_t *P)
{
    uint32_t first = 0, last = 0;

    if (cur_type(P) == TOK_VOID && peek_type(P, 1) == TOK_RPAREN) {
        advance(P);
        return 0;
    }

    while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
        if (cur_type(P) == TOK_ELLIPSIS) {
            uint32_t va = alloc_node(P, AST_PARAM);
            P->nodes[va].d.oper.flags = 1;
            P->nodes[va].d.oper.op = PRM_VARG;
            advance(P);
            if (!first) first = va; else P->nodes[last].next_sibling = va;
            last = va;
            break;
        }

        uint32_t param = alloc_node(P, AST_PARAM);
        uint16_t quals = 0, cuda = 0;
        uint32_t type = parse_type_spec(P, &quals, &cuda);
        add_child(P, param, type);
        P->nodes[param].qualifiers = quals;
        P->nodes[param].cuda_flags = cuda;

        {
            int ptr_depth = 0;
            uint16_t rq = 0;
            while (cur_type(P) == TOK_STAR || cur_type(P) == TOK_AMP ||
                   cur_type(P) == TOK_LAND || cur_type(P) == TOK_CONST ||
                   cur_type(P) == TOK_CU_RESTRICT) {
                if (cur_type(P) == TOK_STAR)       ptr_depth++;
                else if (cur_type(P) == TOK_AMP)
                    rq = (uint16_t)(rq | QUAL_REF);
                else if (cur_type(P) == TOK_LAND)
                    rq = (uint16_t)(rq | QUAL_RREF);
                else if (cur_type(P) == TOK_CONST)
                    rq = (uint16_t)(rq | QUAL_CONST);
                advance(P);
            }
            P->nodes[param].qualifiers = (uint16_t)(quals | rq);
            P->nodes[param].d.oper.flags = ptr_depth;
        }

        if (cur_type(P) == TOK_ELLIPSIS) {
            if (pk_tsp(P, type)) {
                advance(P);
                P->nodes[param].d.oper.op = PRM_PACK;
                if (cur_type(P) == TOK_LBRACKET)
                    parse_error(P, BC_E030, "pack indexing");
            } else {
                advance(P);
                if (!first) first = param; else P->nodes[last].next_sibling = param;
                last = param;
                uint32_t va = alloc_node(P, AST_PARAM);
                P->nodes[va].d.oper.flags = 1;
                P->nodes[va].d.oper.op = PRM_VARG;
                P->nodes[last].next_sibling = va;
                break;
            }
        }

        if (cur_type(P) == TOK_LPAREN && peek_type(P, 1) == TOK_AMP) {
            advance(P);
            advance(P);
            P->nodes[param].d.oper.flags++;
            if (cur_type(P) == TOK_IDENT) {
                uint32_t name = alloc_node(P, AST_IDENT);
                P->nodes[name].d.text.offset = cur(P)->offset;
                P->nodes[name].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, param, name);
            }
            match(P, TOK_RPAREN);
        } else if (is_fnptr(P)) {
            int d = P->nodes[param].d.oper.flags;
            uint32_t fname = fnptr(P, &d);
            P->nodes[param].d.oper.flags = d;
            if (fname) add_child(P, param, fname);
        } else if (cur_type(P) == TOK_IDENT) {
            uint32_t name = alloc_node(P, AST_IDENT);
            P->nodes[name].d.text.offset = cur(P)->offset;
            P->nodes[name].d.text.len = cur(P)->len;
            if (P->nodes[param].d.oper.op == PRM_PACK)
                pk_add(P, cur(P)->offset, cur(P)->len);
            advance(P);
            add_child(P, param, name);
        }

        while (cur_type(P) == TOK_LBRACKET) {
            advance(P);
            if (cur_type(P) != TOK_RBRACKET)
                parse_expr(P, 0);
            expect(P, TOK_RBRACKET);
        }

        if (cur_type(P) == TOK_ASSIGN) {
            advance(P);
            uint32_t def = parse_expr(P, 21);
            add_child(P, param, def);
            P->nodes[param].qualifiers =
                (uint16_t)(P->nodes[param].qualifiers | QUAL_PDEF);
        }

        if (!first) first = param; else P->nodes[last].next_sibling = param;
        last = param;
        if (!match(P, TOK_COMMA)) break;
    }
    return first;
}

/* Steps over a balanced (...) without building nodes for it. */
static void skippar(parser_t *P)
{
    int depth = 0;
    while (cur_type(P) != TOK_EOF) {
        int t = cur_type(P);
        if (t == TOK_LPAREN) depth++;
        else if (t == TOK_RPAREN && --depth == 0) { advance(P); return; }
        advance(P);
    }
}

/* T (*name)(sig) — inner stars add to *depth, and the signature hangs off
   the name as params, so a template handed out through the pointer can be
   deduced against it. 0 if abstract. */
static uint32_t fnptr(parser_t *P, int *depth)
{
    return fnpta(P, depth, 0);
}

static uint32_t fnpta(parser_t *P, int *depth, uint32_t owner)
{
    uint32_t name = 0;
    advance(P);                                     /* ( */
    while (cur_type(P) == TOK_STAR) { advance(P); (*depth)++; }
    while (cur_type(P) == TOK_CONST || cur_type(P) == TOK_CU_RESTRICT)
        advance(P);
    if (cur_type(P) == TOK_IDENT) {
        name = alloc_node(P, AST_IDENT);
        P->nodes[name].d.text.offset = cur(P)->offset;
        P->nodes[name].d.text.len = cur(P)->len;
        advance(P);
    }
    expect(P, TOK_RPAREN);
    if (cur_type(P) == TOK_LPAREN) {
        uint32_t at = name ? name : owner;
        if (!at) { skippar(P); return 0; }
        advance(P);
        uint32_t params = parse_param_list(P);
        if (params) add_child(P, at, params);
        expect(P, TOK_RPAREN);
    }
    return name;
}

/* Distinguishes T (*f)(...) from a parenthesised expression. */
static void skinit(parser_t *P)
{
    int d = 0;
    advance(P);
    KA_GUARD(g, 4096);
    while (g-- && cur_type(P) != TOK_EOF) {
        int t = cur_type(P);
        if (t == TOK_LPAREN || t == TOK_LBRACKET) d++;
        else if (t == TOK_RPAREN || t == TOK_RBRACKET) d--;
        else if (d <= 0 && (t == TOK_LBRACE || t == TOK_SEMI)) return;
        advance(P);
    }
}

/* A host body gives up at the first statement that sticks, since all of it
 * is thrown away and skipped by its braces anyway. */
static void fnbody(parser_t *P, uint32_t func, uint16_t cuda)
{
    int      host = !(cuda & (CUDA_GLOBAL | CUDA_DEVICE));
    int      bad = 0;
    psnap_t  sv = {0};
    uint32_t body;

    P->nodes[func].type = AST_FUNC_DEF;
    if (host) pssave(P, &sv);
    advance(P);
    body = alloc_node(P, AST_BLOCK);
    while (!bad && cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
        uint32_t old_pos = P->pos;
        uint32_t s = parse_decl_or_stmt(P);
        if (s) add_child(P, body, s);
        else if (P->pos == old_pos) {
            if (host) bad = 1;
            else {
                parse_error(P, BC_E025);
                sync_past_semi(P);
            }
        }
        if (host && P->num_errors > sv.errs) bad = 1;
    }
    if (!bad) expect(P, TOK_RBRACE);
    if (host && (bad || P->num_errors > sv.errs)) {
        psrest(P, &sv);
        body = skphost(P);
    }
    add_child(P, func, body);
}

static void bemit(parser_t *P, uint32_t tn, uint32_t tk, int opq)
{
    uint32_t b;

    if (!opq && !tk) return;
    b = alloc_node(P, AST_BASE);
    if (!b) return;
    if (!opq && tk < P->num_tokens) {
        P->nodes[b].d.text.offset = P->tokens[tk].offset;
        P->nodes[b].d.text.len    = P->tokens[tk].len;
    }
    add_child(P, tn, b);
}

static void sbase(parser_t *P, uint32_t tn)
{
    int d = 0, a = 0, tpl = 0;
    uint32_t last = 0;

    advance(P);
    KA_GUARD(g, 4096);
    while (g-- && cur_type(P) != TOK_EOF) {
        int t = cur_type(P);

        if (t == TOK_LPAREN || t == TOK_LBRACKET) d++;
        else if (t == TOK_RPAREN || t == TOK_RBRACKET) d--;
        else if (d <= 0 && (t == TOK_LBRACE || t == TOK_SEMI)) break;
        else if (d <= 0 && t == TOK_LT) { a++; tpl = 1; }
        else if (d <= 0 && t == TOK_GT) { if (a) a--; }
        else if (d <= 0 && t == TOK_SHR) a -= a > 1 ? 2 : a;
        else if (d <= 0 && a == 0 && t == TOK_IDENT) last = P->pos;
        else if (d <= 0 && a == 0 && t == TOK_COMMA) {
            bemit(P, tn, last, tpl);
            last = 0;
            tpl  = 0;
        }
        advance(P);
    }
    bemit(P, tn, last, tpl);
}

static int is_fnptr(parser_t *P)
{
    return cur_type(P) == TOK_LPAREN && peek_type(P, 1) == TOK_STAR;
}

/* S() or ~S() directly inside struct S. Both lack a return type, so the
   type spec would otherwise eat the name and leave a stray (. */
static int ctpfx(const parser_t *P)
{
    uint32_t i = P->pos;
    KA_GUARD(g, 16);
    while (g-- && i < P->num_tokens &&
           (is_storage_class(P->tokens[i].type) ||
            P->tokens[i].type == TOK_CONSTEXPR ||
            (is_cuda_qualifier(P->tokens[i].type) &&
             P->tokens[i].type != TOK_CU_LAUNCH_BOUNDS)))
        i++;
    return (int)(i - P->pos);
}

static int is_ctor(parser_t *P)
{
    if (!P->cs_len) return 0;
    int k = ctpfx(P);
    if (peek_type(P, k) == TOK_TILDE)
        return peek_type(P, k + 1) == TOK_IDENT &&
               peek_type(P, k + 2) == TOK_LPAREN;
    if (peek_type(P, k) != TOK_IDENT || peek_type(P, k + 1) != TOK_LPAREN)
        return 0;
    const token_t *id = &P->tokens[P->pos + (uint32_t)k < P->num_tokens
                                    ? P->pos + (uint32_t)k : P->num_tokens - 1];
    return id->len == P->cs_len
        && memcmp(P->src + id->offset, P->src + P->cs_off, P->cs_len) == 0;
}

static int tidend(const parser_t *P, uint32_t i)
{
    int d = 0;
    KA_GUARD(g, 512);
    while (g-- && i < P->num_tokens) {
        int t = P->tokens[i].type;
        if (t == TOK_LT) d++;
        else if (t == TOK_LAUNCH_OPEN) d += 3;
        else if (t == TOK_GT) { if (--d <= 0) return (int)i + 1; }
        else if (t == TOK_SHR) { d -= 2; if (d <= 0) return (int)i + 1; }
        else if (t == TOK_LAUNCH_CLOSE) { d -= 3; if (d <= 0) return (int)i + 1; }
        else if (t == TOK_SEMI || t == TOK_LBRACE || t == TOK_EOF) return 0;
        i++;
    }
    return 0;
}

static uint32_t dtend(const parser_t *P, uint32_t i)
{
    int d = 0;

    KA_GUARD(g, 512);
    while (g-- && i < P->num_tokens) {
        int t = P->tokens[i].type;
        if (t == TOK_LPAREN) d++;
        else if (t == TOK_RPAREN) { if (--d <= 0) return i + 1; }
        else if (t == TOK_SEMI || t == TOK_LBRACE || t == TOK_EOF) return 0;
        i++;
    }
    return 0;
}

static uint32_t qnend(const parser_t *P, uint32_t i);

static int starts_declaration(parser_t *P)
{
    int t = cur_type(P);
    if (t == TOK_DECLTYPE) {
        uint32_t e = dtend(P, P->pos);
        int a = e && e < P->num_tokens ? P->tokens[e].type : 0;
        return a == TOK_IDENT || a == TOK_STAR || a == TOK_AMP;
    }
    if (is_type_keyword(t) || is_storage_class(t) || is_cuda_qualifier(t))
        return 1;
    if (t == TOK_CU_ALIGN || t == TOK_ALIGNAS) return 1;
    if (t == TOK_TEMPLATE) return 1;
    if (t == TOK_TYPEDEF) return 1;
    if (t == TOK_TYPENAME) return 1;
    if (t == TOK_NAMESPACE) return 1;
    if (t == TOK_USING) return 1;
    /* IDENT IDENT or IDENT * IDENT: probably a declaration. Probably. */
    if (t == TOK_IDENT) {
        int next = peek_type(P, 1);
        if (next == TOK_LT &&
            is_tmpl(P, cur(P)->offset, (uint16_t)cur(P)->len)) {
            int e = tidend(P, P->pos + 1);
            if (!e || e >= (int)P->num_tokens) return 0;
            int a = P->tokens[e].type;
            return a == TOK_IDENT || a == TOK_STAR || a == TOK_AMP;
        }
        if (next == TOK_DCOLON) {
            uint32_t e = qnend(P, P->pos), c;
            int a = (e < P->num_tokens) ? P->tokens[e].type : TOK_EOF;
            if (a == TOK_LT) {
                int e2 = tidend(P, e);
                if (!e2 || e2 >= (int)P->num_tokens) return 1;
                e = (uint32_t)e2;
                a = P->tokens[e].type;
            }
            if (a != TOK_LPAREN) return 1;
            c = dtend(P, e);
            if (!c || c >= P->num_tokens) return 1;
            a = P->tokens[c].type;
            return a == TOK_LBRACE || a == TOK_COLON;
        }
        if (next == TOK_IDENT || next == TOK_STAR || next == TOK_AMP ||
            next == TOK_LT || next == TOK_OPERATOR)
            return 1;
    }
    return 0;
}

static int tmnm(parser_t *P)
{
    uint32_t i = P->pos, last = 0;
    KA_GUARD(g, 64);
    while (g-- && i < P->num_tokens) {
        int t = P->tokens[i].type;
        if (t == TOK_STRUCT || t == TOK_CLASS || t == TOK_UNION) {
            if (i + 1 < P->num_tokens && P->tokens[i + 1].type == TOK_IDENT)
                last = i + 1;
            break;
        }
        if (t == TOK_CU_LAUNCH_BOUNDS) {
            uint32_t j = i + 1;
            int d = 0;
            KA_GUARD(h, 256);
            while (h-- && j < P->num_tokens) {
                if (P->tokens[j].type == TOK_LPAREN) d++;
                else if (P->tokens[j].type == TOK_RPAREN && --d == 0) break;
                j++;
            }
            i = j + 1;
            continue;
        }
        if (t == TOK_SEMI || t == TOK_LBRACE || t == TOK_LPAREN ||
            t == TOK_OPERATOR || t == TOK_EOF)
            break;
        if (t == TOK_IDENT) {
            int nx = (i + 1 < P->num_tokens) ? P->tokens[i + 1].type : TOK_EOF;
            last = i;
            if (nx == TOK_LPAREN || nx == TOK_ASSIGN || nx == TOK_LT ||
                nx == TOK_SEMI)
                break;
        }
        i++;
    }
    if (!last) return 1;
    return reg_tmpl(P, P->tokens[last].offset, (uint16_t)P->tokens[last].len);
}

static uint32_t qnend(const parser_t *P, uint32_t i)
{
    KA_GUARD(g, 16);
    while (g-- && i < P->num_tokens && P->tokens[i].type == TOK_IDENT) {
        i++;
        if (i >= P->num_tokens || P->tokens[i].type != TOK_DCOLON) break;
        i++;
    }
    return i;
}

static int isvini(const parser_t *P)
{
    int a = peek_type(P, 1);
    switch (a) {
    case TOK_INT_LIT: case TOK_FLOAT_LIT: case TOK_STRING_LIT:
    case TOK_CHAR_LIT: case TOK_TRUE: case TOK_FALSE:
    case TOK_MINUS: case TOK_PLUS: case TOK_BANG: case TOK_THIS:
    case TOK_NULLPTR: case TOK_LPAREN:
        return 1;
    case TOK_IDENT:
        break;
    default:
        return 0;
    }
    {
        const token_t *id = &P->tokens[P->pos + 1 < P->num_tokens
                                        ? P->pos + 1 : P->num_tokens - 1];
        switch (peek_type(P, 2)) {
        case TOK_DCOLON: {
            uint32_t e = qnend(P, P->pos + 1);
            int nx = e < P->num_tokens ? P->tokens[e].type : TOK_EOF;
            return !(nx == TOK_IDENT || nx == TOK_STAR ||
                     nx == TOK_AMP || nx == TOK_LAND);
        }
        case TOK_IDENT: case TOK_STAR: case TOK_AMP: case TOK_LAND:
        case TOK_ELLIPSIS: case TOK_LBRACKET:
            return 0;
        case TOK_LT:
            return !is_tmpl(P, id->offset, (uint16_t)id->len);
        default:
            break;
        }
        return !is_reg_type(P, id->offset, (uint16_t)id->len);
    }
}

static int lnkok(const parser_t *P)
{
    char q[16];

    if (cur_type(P) != TOK_EXTERN || peek_type(P, 1) != TOK_STRING_LIT)
        return 0;
    qcopy(P, P->pos + 1, q, sizeof q);
    return strcmp(q, "\"C\"") == 0 || strcmp(q, "\"C++\"") == 0;
}

static uint32_t lnksp(parser_t *P)
{
    uint32_t head = 0, tail = 0;

    advance(P);
    advance(P);
    advance(P);
    while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
        uint32_t old_pos = P->pos;
        uint32_t d = parse_decl_or_stmt(P);
        if (d) {
            KA_GUARD(gt, BC_MAX_NODES);
            if (tail) P->nodes[tail].next_sibling = d;
            else head = d;
            tail = d;
            while (gt-- && P->nodes[tail].next_sibling)
                tail = P->nodes[tail].next_sibling;
        } else if (P->pos == old_pos) {
            parse_error(P, BC_E801);
            sync_past_semi(P);
        }
    }
    expect(P, TOK_RBRACE);
    return head;
}

static uint32_t parse_declaration(parser_t *P)
{
    uint32_t decl_node;
    uint32_t anon_def = 0;   /* stashed AST_STRUCT_DEF for anonymous inline decls */
    uint16_t quals = 0, cuda = 0;

    if (cur_type(P) == TOK_EXTERN && peek_type(P, 1) == TOK_STRING_LIT) {
        if (!lnkok(P)) {
            char q[48];
            qcopy(P, P->pos + 1, q, sizeof q);
            parse_error(P, BC_E800, q);
        }
        if (peek_type(P, 2) == TOK_LBRACE) return lnksp(P);
    }

    {
        int k = 0, ext = 0;
        KA_GUARD(ge, 8);
        while (ge-- && is_storage_class(peek_type(P, k))) {
            if (peek_type(P, k) == TOK_EXTERN) ext = 1;
            k++;
        }
        if (peek_type(P, k) == TOK_TEMPLATE && peek_type(P, k + 1) != TOK_LT) {
            uint32_t ti = alloc_node(P, AST_TEMPLATE_INST);
            uint32_t inner;

            P->nodes[ti].qualifiers = (uint16_t)(ext ? QUAL_EXTERN : 0);
            for (int j = 0; j <= k; j++) advance(P);
            inner = parse_declaration(P);
            if (!inner) {
                parse_error(P, BC_E175);
                sync_past_semi(P);
                return 0;
            }
            add_child(P, ti, inner);
            return ti;
        }
    }

    if (cur_type(P) == TOK_TEMPLATE) {
        uint32_t tmpl = alloc_node(P, AST_TEMPLATE_DECL);
        int sv_npk = P->npacks;
        int nparm = 0, lastpk = 0;
        int tn0, tn1;
        advance(P);
        expect(P, TOK_LT);
        tn0 = P->num_tnames;
        while (!at_gt(P) && cur_type(P) != TOK_EOF) {
            uint32_t tp = alloc_node(P, AST_TEMPLATE_PARAM);
            uint16_t q2d, c2d;
            int fl = 0;
            if (cur_type(P) == TOK_TYPENAME || cur_type(P) == TOK_CLASS) {
                advance(P);
            } else {
                fl = TP_NTYP;
                uint16_t q2, c2;
                uint32_t ptype = parse_type_spec(P, &q2, &c2);
                add_child(P, tp, ptype);
            }
            if (match(P, TOK_ELLIPSIS)) fl |= TP_PACK;
            P->nodes[tp].d.oper.flags = fl;
            nparm++;
            if (fl & TP_PACK) lastpk = nparm;
            if ((fl & TP_NTYP) && is_fnptr(P)) {
                int fd = 0;
                uint32_t fnm = fnptr(P, &fd);
                if (fnm) add_child(P, tp, fnm);
            } else if (cur_type(P) == TOK_IDENT) {
                uint32_t name = alloc_node(P, AST_IDENT);
                P->nodes[name].d.text.offset = cur(P)->offset;
                P->nodes[name].d.text.len = cur(P)->len;
                if (fl & TP_PACK) pk_add(P, cur(P)->offset, cur(P)->len);
                advance(P);
                add_child(P, tp, name);
                /* A type parameter is a type name for the body below it,
                 * so (T)x still casts once the registry is the test. */
                if (P->nodes[tp].d.oper.flags == 0)
                    if (!reg_tname(P, P->nodes[name].d.text.offset,
                              (uint16_t)P->nodes[name].d.text.len))
                        parse_error(P, BC_E137, BC_MAX_TNAMES);
            }
            if (cur_type(P) == TOK_ASSIGN) {
                if (fl & TP_PACK) parse_error(P, BC_E029);
                advance(P);
                int svt = P->targ;
                P->targ = 1;
                uint32_t def = (fl & TP_NTYP) ? parse_expr(P, 21)
                                              : parse_type_spec(P, &q2d, &c2d);
                P->targ = svt;
                add_child(P, tp, def);
            }
            add_child(P, tmpl, tp);
            if (!match(P, TOK_COMMA)) break;
        }
        if (!eat_gt(P)) {
            char got[64];
            parse_error(P, BC_E020, ">", cur_text(P, got, sizeof got));
        }
        if (!tmnm(P)) parse_error(P, BC_E132, BC_MAX_TMPLS);
        tn1 = P->num_tnames;
        uint32_t inner = parse_declaration(P);
        unreg_tn(P, tn0, tn1);
        if (lastpk && lastpk != nparm && inner &&
            (P->nodes[inner].type == AST_STRUCT_DEF ||
             P->nodes[inner].type == AST_VAR_DECL))
            parse_error(P, BC_E028);
        if (lastpk && inner && P->nodes[inner].type == AST_USING)
            nderr(P, inner, BC_E030, "variadic alias template");
        add_child(P, tmpl, inner);
        if (P->npacks > sv_npk) pk_chk(P, inner, 0, 0);
        P->npacks = sv_npk;
        return tmpl;
    }

    if (cur_type(P) == TOK_NAMESPACE) {
        uint32_t ns = alloc_node(P, AST_NAMESPACE);
        uint32_t deep;
        advance(P);
        if (cur_type(P) == TOK_IDENT) {
            uint32_t name = alloc_node(P, AST_IDENT);
            P->nodes[name].d.text.offset = cur(P)->offset;
            P->nodes[name].d.text.len = cur(P)->len;
            advance(P);
            add_child(P, ns, name);
        }
        deep = ns;
        KA_GUARD(gn, 32);
        while (gn-- && cur_type(P) == TOK_DCOLON
               && peek_type(P, 1) == TOK_IDENT) {
            uint32_t sub, nm;
            advance(P);
            sub = alloc_node(P, AST_NAMESPACE);
            nm = alloc_node(P, AST_IDENT);
            P->nodes[nm].d.text.offset = cur(P)->offset;
            P->nodes[nm].d.text.len = cur(P)->len;
            advance(P);
            add_child(P, sub, nm);
            add_child(P, deep, sub);
            deep = sub;
        }
        if (cur_type(P) == TOK_ASSIGN) {
            advance(P);
            KA_GUARD(ga, 64);
            while (ga-- && cur_type(P) != TOK_SEMI && cur_type(P) != TOK_EOF) {
                uint32_t al = alloc_node(P, AST_IDENT);
                P->nodes[al].d.text.offset = cur(P)->offset;
                P->nodes[al].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, ns, al);
                match(P, TOK_DCOLON);
            }
            expect(P, TOK_SEMI);
            return ns;
        }
        if (cur_type(P) == TOK_LBRACE) {
            advance(P);
            while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
                uint32_t old_pos = P->pos;
                uint32_t inner = parse_decl_or_stmt(P);
                if (inner) add_child(P, deep, inner);
                else if (P->pos == old_pos) {
                    parse_error(P, BC_E023);
                    sync_past_semi(P);
                }
            }
            expect(P, TOK_RBRACE);
        }
        return ns;
    }

    if (cur_type(P) == TOK_USING) {
        uint32_t u = alloc_node(P, AST_USING);
        advance(P);
        if (cur_type(P) == TOK_NAMESPACE) {
            advance(P);
        }
        while (cur_type(P) != TOK_SEMI && cur_type(P) != TOK_EOF) {
            uint32_t name = alloc_node(P, AST_IDENT);
            P->nodes[name].d.text.offset = cur(P)->offset;
            P->nodes[name].d.text.len = cur(P)->len;
            advance(P);
            add_child(P, u, name);
            match(P, TOK_DCOLON);
            if (cur_type(P) == TOK_ASSIGN) {
                /* using X = T is a typedef wearing a nicer jacket, so X has
                 * to reach the registry the same way. */
                if (!reg_tname(P, P->nodes[name].d.text.offset,
                          (uint16_t)P->nodes[name].d.text.len))
                    parse_error(P, BC_E137, BC_MAX_TNAMES);
                advance(P);
                uint16_t q2, c2;
                int pd2 = 0;
                uint32_t alias_type = parse_type_spec(P, &q2, &c2);
                while (cur_type(P) == TOK_STAR) { advance(P); pd2++; }
                if (is_fnptr(P)) (void)fnpta(P, &pd2, name);
                P->nodes[u].d.oper.flags = pd2;
                P->nodes[u].cuda_flags = c2;
                add_child(P, u, alias_type);
                if (cur_type(P) == TOK_AMP || cur_type(P) == TOK_LAND) {
                    char an[64];
                    uint32_t al = P->nodes[name].d.text.len;
                    if (al >= sizeof an) al = sizeof an - 1;
                    memcpy(an, tntxt(P, P->nodes[name].d.text.offset), al);
                    an[al] = 0;
                    parse_error(P, BC_E154, an);
                }
            }
        }
        expect(P, TOK_SEMI);
        return u;
    }

    uint32_t type_node;
    if (is_ctor(P)) {
        int k = ctpfx(P);
        while (k-- > 0) {
            quals |= storage_flag_for(cur_type(P));
            cuda  |= cuda_flag_for(cur_type(P));
            advance(P);
        }
        type_node = alloc_node(P, AST_TYPE_SPEC);
        P->nodes[type_node].d.btype.kind = TYPE_VOID;
    } else {
        type_node = parse_type_spec(P, &quals, &cuda);
        if (!type_node && is_ctor(P)) {
            type_node = alloc_node(P, AST_TYPE_SPEC);
            P->nodes[type_node].d.btype.kind = TYPE_VOID;
        }
    }
    if (!type_node) {
        parse_error(P, BC_E024);
        advance(P);
        return 0;
    }

    if ((P->nodes[type_node].d.btype.kind == TYPE_STRUCT ||
         P->nodes[type_node].d.btype.kind == TYPE_UNION ||
         P->nodes[type_node].d.btype.kind == TYPE_CLASS) &&
        cur_type(P) == TOK_COLON)
        sbase(P, type_node);

    if ((P->nodes[type_node].d.btype.kind == TYPE_STRUCT ||
         P->nodes[type_node].d.btype.kind == TYPE_UNION ||
         P->nodes[type_node].d.btype.kind == TYPE_CLASS ||
         P->nodes[type_node].d.btype.kind == TYPE_ENUM) &&
        cur_type(P) == TOK_LBRACE) {
        int is_enum  = (P->nodes[type_node].d.btype.kind == TYPE_ENUM);
        int is_union = (P->nodes[type_node].d.btype.kind == TYPE_UNION);
        uint32_t def = alloc_node(P, is_enum ? AST_ENUM_DEF : AST_STRUCT_DEF);
        P->nodes[def].qualifiers = quals;
        P->nodes[def].cuda_flags = cuda;
        add_child(P, def, type_node);
        /* Register struct/enum name so (name)*x parses as mul, not cast */
        { uint32_t fc = P->nodes[type_node].first_child;
          if (fc && P->nodes[fc].type == AST_IDENT)
              if (!reg_tname(P, P->nodes[fc].d.text.offset,
                        (uint16_t)P->nodes[fc].d.text.len))
                  parse_error(P, BC_E137, BC_MAX_TNAMES); }
        advance(P);
        if (is_enum) {
            while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
                uint32_t ev = alloc_node(P, AST_ENUMERATOR);
                if (cur_type(P) == TOK_IDENT) {
                    P->nodes[ev].d.text.offset = cur(P)->offset;
                    P->nodes[ev].d.text.len = cur(P)->len;
                    advance(P);
                }
                if (cur_type(P) == TOK_ASSIGN) {
                    advance(P);
                    uint32_t val = parse_expr(P, 21);
                    add_child(P, ev, val);
                }
                add_child(P, def, ev);
                if (!match(P, TOK_COMMA)) break;
            }
        } else {
            /* Saved and restored so nested structs each get their own.
             * Synthetic names live outside src, so memcmp must skip those. */
            uint32_t sv_off = P->cs_off;
            uint16_t sv_len = P->cs_len;
            uint32_t nm = P->nodes[type_node].first_child;
            P->cs_len = 0;
            if (nm && P->nodes[nm].type == AST_IDENT &&
                P->nodes[nm].d.text.offset < BC_ANON_BASE) {
                P->cs_off = P->nodes[nm].d.text.offset;
                P->cs_len = (uint16_t)P->nodes[nm].d.text.len;
            }
            while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
                if (cur_type(P) == TOK_PUBLIC || cur_type(P) == TOK_PRIVATE ||
                    cur_type(P) == TOK_PROTECTED) {
                    advance(P); match(P, TOK_COLON);
                    continue;
                }
                uint32_t member = parse_declaration(P);
                if (member) add_child(P, def, member);
            }
            P->cs_off = sv_off;
            P->cs_len = sv_len;
        }
        expect(P, TOK_RBRACE);

        /* Anonymous struct/union with inline variable declaration?
         *   struct { float f; int i; } cvt;
         * Next token is an identifier (or *) → we need a variable,
         * not just a bare type definition. Give the nameless struct
         * a synthetic name so sema can find it, then build a fresh
         * TYPE_STRUCT node for the var_decl (the original type_node
         * already belongs to def — re-parenting would tangle the
         * sibling chains like Christmas lights in February). */
        if (!is_enum && (cur_type(P) == TOK_IDENT ||
                         cur_type(P) == TOK_STAR)) {
            if (P->anon_len + 16 < sizeof(P->anon_buf)) {
                uint32_t aoff = P->anon_len;
                int n = snprintf(P->anon_buf + aoff,
                                 sizeof(P->anon_buf) - aoff,
                                 "__a%u", P->anon_cnt++);
                uint32_t noff = BC_ANON_BASE + aoff;
                uint16_t nlen = (uint16_t)n;

                P->anon_len += (uint32_t)(n + 1);

                if ((quals & QUAL_TYPEDEF) && cur_type(P) == TOK_IDENT
                    && peek_type(P, 1) == TOK_SEMI) {
                    noff = cur(P)->offset;
                    nlen = (uint16_t)cur(P)->len;
                }

                /* Name the nameless struct inside def's type_node */
                uint32_t sn = alloc_node(P, AST_IDENT);
                P->nodes[sn].d.text.offset = noff;
                P->nodes[sn].d.text.len = nlen;
                add_child(P, type_node, sn);

                if (!reg_tname(P, noff, nlen))
                    parse_error(P, BC_E137, BC_MAX_TNAMES);

                /* Fresh TYPE_STRUCT referencing the synthetic name.
                 * This one goes into the var_decl; def keeps the
                 * original with all the member definitions. */
                type_node = alloc_node(P, AST_TYPE_SPEC);
                P->nodes[type_node].d.btype.kind =
                    is_union ? TYPE_UNION : TYPE_STRUCT;
                uint32_t ref = alloc_node(P, AST_IDENT);
                P->nodes[ref].d.text.offset = noff;
                P->nodes[ref].d.text.len = nlen;
                add_child(P, type_node, ref);

                /* Stash def for injection into the var_decl as
                 * child #3 (after type_node, name). check_var_decl
                 * will spot it and call collect_struct_def before
                 * resolve_typespec needs the struct registered. */
                P->nodes[def].next_sibling = 0;
                anon_def = def;
            }
            /* Fall through to variable declaration code.
             * type_node is now a fresh reference, def rides along. */
        } else {
            match(P, TOK_SEMI);
            return def;
        }
    }

    int ptr_depth = 0;
    while (cur_type(P) == TOK_STAR) { advance(P); ptr_depth++; }
    while (cur_type(P) == TOK_CONST || cur_type(P) == TOK_AMP ||
           cur_type(P) == TOK_LAND || cur_type(P) == TOK_CU_RESTRICT) {
        if (cur_type(P) == TOK_AMP)
            quals = (uint16_t)(quals | QUAL_REF);
        else if (cur_type(P) == TOK_LAND)
            quals = (uint16_t)(quals | QUAL_RREF);
        advance(P);
    }

    /* __launch_bounds__ in suffix position (tinygrad style) */
    if (cur_type(P) == TOK_CU_LAUNCH_BOUNDS) {
        advance(P);
        if (cur_type(P) == TOK_LPAREN) {
            advance(P);
            uint32_t max_expr = parse_expr(P, 21);
            if (max_expr && P->nodes[max_expr].type == AST_INT_LIT)
                P->lb_max_pending = (uint32_t)parse_int_text(
                    P->src + P->nodes[max_expr].d.text.offset,
                    P->nodes[max_expr].d.text.len).val;
            if (match(P, TOK_COMMA)) {
                uint32_t min_expr = parse_expr(P, 21);
                if (min_expr && P->nodes[min_expr].type == AST_INT_LIT)
                    P->lb_min_pending = (uint32_t)parse_int_text(
                        P->src + P->nodes[min_expr].d.text.offset,
                        P->nodes[min_expr].d.text.len).val;
            }
            expect(P, TOK_RPAREN);
        }
    }

    if (is_fnptr(P)) {
        uint32_t fname = fnptr(P, &ptr_depth);
        if (fname) {
            decl_node = alloc_node(P, AST_VAR_DECL);
            P->nodes[decl_node].qualifiers = quals;
            P->nodes[decl_node].cuda_flags = cuda;
            P->nodes[decl_node].d.oper.flags = ptr_depth;
            add_child(P, decl_node, type_node);
            add_child(P, decl_node, fname);
            if (quals & QUAL_TYPEDEF)
                if (!reg_tname(P, P->nodes[fname].d.text.offset,
                          (uint16_t)P->nodes[fname].d.text.len))
                    parse_error(P, BC_E137, BC_MAX_TNAMES);
            if (!expect(P, TOK_SEMI)) sync_past_semi(P);
            return decl_node;
        }
        match(P, TOK_SEMI);
        return type_node;
    }

    if (cur_type(P) == TOK_IDENT || cur_type(P) == TOK_TILDE
        || cur_type(P) == TOK_OPERATOR) {
        int is_dtor = (cur_type(P) == TOK_TILDE);
        if (is_dtor) advance(P);

        uint32_t name = alloc_node(P, AST_IDENT);

        if (cur_type(P) == TOK_OPERATOR) {
            /* operator+, operator[], operator() etc.
               Use source span from 'operator' keyword through the symbol. */
            uint32_t op_start = cur(P)->offset;
            advance(P); /* consume 'operator' */
            int t = cur_type(P);
            if (t == TOK_LPAREN) {
                advance(P); /* ( */
                /* ) is the end of the operator name */
                P->nodes[name].d.text.offset = op_start;
                P->nodes[name].d.text.len = (cur(P)->offset + cur(P)->len) - op_start;
                advance(P); /* ) */
            } else if (t == TOK_LBRACKET) {
                advance(P); /* [ */
                P->nodes[name].d.text.offset = op_start;
                P->nodes[name].d.text.len = (cur(P)->offset + cur(P)->len) - op_start;
                advance(P); /* ] */
            } else if (t == TOK_PLUS || t == TOK_MINUS || t == TOK_STAR ||
                       t == TOK_SLASH || t == TOK_PERCENT || t == TOK_AMP ||
                       t == TOK_PIPE || t == TOK_CARET || t == TOK_LT ||
                       t == TOK_GT || t == TOK_BANG || t == TOK_TILDE ||
                       t == TOK_EQ || t == TOK_NE || t == TOK_LE ||
                       t == TOK_GE || t == TOK_SHL || t == TOK_SHR ||
                       t == TOK_LAND || t == TOK_LOR || t == TOK_ASSIGN ||
                       t == TOK_PLUS_EQ || t == TOK_MINUS_EQ ||
                       t == TOK_STAR_EQ || t == TOK_SLASH_EQ ||
                       t == TOK_INC || t == TOK_DEC) {
                P->nodes[name].d.text.offset = op_start;
                P->nodes[name].d.text.len = (cur(P)->offset + cur(P)->len) - op_start;
                advance(P);
            } else {
                /* Fallback: just use 'operator' as the name */
                P->nodes[name].d.text.offset = op_start;
                P->nodes[name].d.text.len = 8;
            }
        } else {
            P->nodes[name].d.text.offset = cur(P)->offset;
            P->nodes[name].d.text.len = cur(P)->len;
            advance(P);
        }

        if (cur_type(P) == TOK_DCOLON) {
            advance(P);
            uint32_t method_name = alloc_node(P, AST_IDENT);
            P->nodes[method_name].d.text.offset = cur(P)->offset;
            P->nodes[method_name].d.text.len = cur(P)->len;
            advance(P);
            uint32_t scope = alloc_node(P, AST_SCOPE_RES);
            add_child(P, scope, name);
            add_child(P, scope, method_name);
            name = scope;
        }

        if (cur_type(P) == TOK_LT)
            add_child(P, name, tnargs(P));

        if (cur_type(P) == TOK_LPAREN && isvini(P)) {
            decl_node = alloc_node(P, AST_VAR_DECL);
            P->nodes[decl_node].qualifiers = (uint16_t)(quals | QUAL_PINIT);
            P->nodes[decl_node].cuda_flags = cuda;
            P->nodes[decl_node].d.oper.flags = ptr_depth;
            add_child(P, decl_node, type_node);
            add_child(P, decl_node, name);
            if (anon_def) add_child(P, decl_node, anon_def);
            uint32_t ilist = alloc_node(P, AST_INIT_LIST);
            advance(P);
            while (cur_type(P) != TOK_RPAREN && cur_type(P) != TOK_EOF) {
                add_child(P, ilist, pexp(P, parse_expr(P, 21)));
                if (!match(P, TOK_COMMA)) break;
            }
            expect(P, TOK_RPAREN);
            add_child(P, decl_node, ilist);
            if (!expect(P, TOK_SEMI)) sync_past_semi(P);
            return decl_node;
        }

        if (cur_type(P) == TOK_LPAREN) {
            int is_def = 0;
            if (P->nodes[name].type == AST_IDENT)
                bshset(P, P->nodes[name].d.text.offset,
                       (uint16_t)P->nodes[name].d.text.len);
            uint32_t func = alloc_node(P, AST_FUNC_DECL);
            P->nodes[func].qualifiers = quals;
            P->nodes[func].cuda_flags = cuda;
            P->nodes[func].d.oper.flags = ptr_depth;
            P->nodes[func].launch_bounds_max = P->lb_max_pending;
            P->nodes[func].launch_bounds_min = P->lb_min_pending;
            P->lb_max_pending = 0;
            P->lb_min_pending = 0;
            add_child(P, func, type_node);
            add_child(P, func, name);

            advance(P);
            uint32_t params = parse_param_list(P);
            if (params) add_child(P, func, params);
            expect(P, TOK_RPAREN);

            while (cur_type(P) == TOK_CONST || cur_type(P) == TOK_NOEXCEPT ||
                   cur_type(P) == TOK_OVERRIDE || cur_type(P) == TOK_FINAL) {
                if (cur_type(P) == TOK_CONST)
                    P->nodes[func].qualifiers =
                        (uint16_t)(P->nodes[func].qualifiers | QUAL_CONST);
                advance(P);
            }

            if (cur_type(P) == TOK_ASSIGN &&
                (peek_type(P, 1) == TOK_DEFAULT ||
                 peek_type(P, 1) == TOK_DELETE ||
                 peek_type(P, 1) == TOK_INT_LIT)) {
                advance(P);
                advance(P);
            }

            if (cur_type(P) == TOK_COLON) skinit(P);

            if (cur_type(P) == TOK_LBRACE) {
                fnbody(P, func, cuda);
                is_def = 1;
            }

            if (!is_def) match(P, TOK_SEMI);
            return func;
        }

        decl_node = alloc_node(P, AST_VAR_DECL);
        P->nodes[decl_node].qualifiers = quals;
        P->nodes[decl_node].cuda_flags = cuda;
        P->nodes[decl_node].d.oper.flags = ptr_depth;
        add_child(P, decl_node, type_node);
        add_child(P, decl_node, name);
        /* Inline struct/union def rides as child #3 — sema detects
         * and registers it before resolving the type reference. */
        if (anon_def) add_child(P, decl_node, anon_def);
        if ((quals & QUAL_TYPEDEF) && (quals & (QUAL_REF | QUAL_RREF))) {
            char an[64];
            uint32_t al = P->nodes[name].d.text.len;
            if (al >= sizeof an) al = sizeof an - 1;
            memcpy(an, tntxt(P, P->nodes[name].d.text.offset), al);
            an[al] = 0;
            parse_error(P, BC_E154, an);
        }
        /* Register typedef name for cast disambiguation */
        if (quals & QUAL_TYPEDEF)
            if (!reg_tname(P, P->nodes[name].d.text.offset,
                      (uint16_t)P->nodes[name].d.text.len))
                parse_error(P, BC_E137, BC_MAX_TNAMES);

        { int ndims = 0;
        while (cur_type(P) == TOK_LBRACKET) {
            advance(P);
            if (cur_type(P) != TOK_RBRACKET) {
                uint32_t sz = parse_expr(P, 0);
                add_child(P, decl_node, sz);
                ndims++;
            } else if (ndims == 0) {
                ndims = -1;
            }
            expect(P, TOK_RBRACKET);
        }
        /* Store array dimension count so lowerer can distinguish
         * `int x[4]` (ndims=1, child=4) from `int x = 4` (ndims=0, child=4).
         * The classic "is the next child an array size or an initializer?"
         * ambiguity that has haunted C compilers since 1972. */
        P->nodes[decl_node].d.oper.op = ndims;
        }

        if (cur_type(P) == TOK_ASSIGN) {
            advance(P);
            uint32_t init = parse_expr(P, 21);
            add_child(P, decl_node, init);
        } else if (cur_type(P) == TOK_LBRACE) {
            uint32_t ilist = alloc_node(P, AST_INIT_LIST);
            advance(P);
            while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
                add_child(P, ilist, pexp(P, parse_expr(P, 21)));
                if (!match(P, TOK_COMMA)) break;
            }
            expect(P, TOK_RBRACE);
            add_child(P, decl_node, ilist);
        }

        /* Comma-separated declarators (float a, b, c;) chain off the
         * first decl's next_sibling. add_child splices an entire
         * next_sibling chain into the parent, so returning the HEAD pulls
         * every declarator into the block. The old code returned the last
         * link, so all but one silently vanished -- the footgun the Moa
         * port tripped over. */
        uint32_t decl_head = decl_node;
        while (match(P, TOK_COMMA)) {
            uint32_t extra = alloc_node(P, AST_VAR_DECL);
            P->nodes[extra].qualifiers = quals;
            P->nodes[extra].cuda_flags = cuda;
            int ep = 0;
            while (cur_type(P) == TOK_STAR) { advance(P); ep++; }
            P->nodes[extra].d.oper.flags = ep;
            /* Each declarator needs its OWN type node. type_node is built
             * once, but add_child links a node's children through
             * next_sibling, so sharing it across declarators chains every
             * name off the single type node and collapses them all to the
             * first. Copy the type info and reset next_sibling so this
             * declarator's name links cleanly. */
            uint32_t etype = alloc_node(P, P->nodes[type_node].type);
            P->nodes[etype] = P->nodes[type_node];
            P->nodes[etype].next_sibling = 0;
            add_child(P, extra, etype);
            if (cur_type(P) == TOK_IDENT) {
                uint32_t en = alloc_node(P, AST_IDENT);
                P->nodes[en].d.text.offset = cur(P)->offset;
                P->nodes[en].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, extra, en);
            }
            { int edim = 0;
            while (cur_type(P) == TOK_LBRACKET) {
                advance(P);
                if (cur_type(P) != TOK_RBRACKET) {
                    add_child(P, extra, parse_expr(P, 0));
                    edim++;
                }
                expect(P, TOK_RBRACKET);
            }
            P->nodes[extra].d.oper.op = edim;
            }
            if (cur_type(P) == TOK_ASSIGN) {
                advance(P);
                uint32_t init = parse_expr(P, 21);
                add_child(P, extra, init);
            }
            P->nodes[decl_node].next_sibling = extra;
            decl_node = extra;
        }

        if (!expect(P, TOK_SEMI))
            sync_past_semi(P);
        return decl_head; /* the whole comma chain, not just the last link */
    }

    match(P, TOK_SEMI);
    return type_node;
}

/* One statement at a time, like a confession */

static int isrfor(const parser_t *P)
{
    int d = 0, q = 0;
    uint32_t i = P->pos;
    KA_GUARD(g, 1024);
    while (g-- && i < P->num_tokens) {
        int t = P->tokens[i].type;
        if (t == TOK_LPAREN || t == TOK_LBRACKET || t == TOK_LBRACE) d++;
        else if (t == TOK_RPAREN || t == TOK_RBRACKET || t == TOK_RBRACE) {
            if (--d <= 0) return 0;
        } else if (d == 1) {
            if (t == TOK_SEMI || t == TOK_EOF) return 0;
            if (t == TOK_QUESTION) q++;
            else if (t == TOK_COLON) { if (q) q--; else return 1; }
        }
        i++;
    }
    return 0;
}

static int hasin(const parser_t *P)
{
    uint32_t i = P->pos;
    int d = 0;

    KA_GUARD(g, BC_MAX_TOKENS);
    while (g--) {
        int tt;
        if (i >= P->num_tokens) return 0;
        tt = P->tokens[i].type;
        if (tt == TOK_EOF) return 0;
        if (tt == TOK_LPAREN || tt == TOK_LBRACKET || tt == TOK_LBRACE) {
            d++;
        } else if (tt == TOK_RBRACKET || tt == TOK_RBRACE) {
            d--;
        } else if (tt == TOK_RPAREN) {
            if (d == 0) return 0;
            d--;
        } else if (tt == TOK_SEMI && d == 0) {
            return 1;
        }
        i++;
    }
    return 0;
}

static uint32_t parse_block(parser_t *P)
{
    uint32_t block = alloc_node(P, AST_BLOCK);
    expect(P, TOK_LBRACE);
    while (cur_type(P) != TOK_RBRACE && cur_type(P) != TOK_EOF) {
        uint32_t old_pos = P->pos;
        uint32_t s = parse_decl_or_stmt(P);
        if (s) add_child(P, block, s);
        else if (P->pos == old_pos) {
            /* Stuck in a block. Skip to the next thing that looks intentional. */
            parse_error(P, BC_E026);
            sync_past_semi(P);
        }
    }
    expect(P, TOK_RBRACE);
    return block;
}

static uint32_t parse_stmt(parser_t *P)
{
    int t = cur_type(P);

    if (t == TOK_LBRACE) return parse_block(P);

    if (t == TOK_SEMI) {
        advance(P);
        return alloc_node(P, AST_NONE);
    }

    if (t == TOK_IF) {
        uint32_t n = alloc_node(P, AST_IF);
        uint32_t wrap = 0;
        advance(P);
        if (cur_type(P) == TOK_CONSTEXPR) {
            P->nodes[n].d.oper.flags = IF_CEXP;
            advance(P);
        }
        expect(P, TOK_LPAREN);
        if (hasin(P)) {
            wrap = alloc_node(P, AST_BLOCK);
            add_child(P, wrap, parse_decl_or_stmt(P));
        }
        uint32_t cond = parse_expr(P, 0);
        add_child(P, n, cond);
        expect(P, TOK_RPAREN);
        uint32_t then_s = parse_decl_or_stmt(P);
        add_child(P, n, then_s);
        if (match(P, TOK_ELSE)) {
            uint32_t else_s = parse_decl_or_stmt(P);
            add_child(P, n, else_s);
        }
        if (wrap) {
            add_child(P, wrap, n);
            return wrap;
        }
        return n;
    }

    if (t == TOK_FOR) {
        uint32_t n = alloc_node(P, AST_FOR);
        advance(P);
        if (isrfor(P)) {
            P->nodes[n].type = AST_RANGE_FOR;
            expect(P, TOK_LPAREN);
            uint16_t q2 = 0, c2 = 0;
            uint32_t dt = parse_type_spec(P, &q2, &c2);
            int pd = 0;
            if (dt) add_child(P, n, dt);
            while (cur_type(P) == TOK_STAR || cur_type(P) == TOK_AMP ||
                   cur_type(P) == TOK_CONST) {
                if (cur_type(P) == TOK_STAR) pd++;
                advance(P);
            }
            P->nodes[n].d.oper.flags = pd;
            if (match(P, TOK_LBRACKET)) {
                while (cur_type(P) != TOK_RBRACKET && cur_type(P) != TOK_EOF) {
                    if (cur_type(P) == TOK_IDENT) {
                        uint32_t bid = alloc_node(P, AST_IDENT);
                        P->nodes[bid].d.text.offset = cur(P)->offset;
                        P->nodes[bid].d.text.len = cur(P)->len;
                        add_child(P, n, bid);
                    }
                    advance(P);
                }
                expect(P, TOK_RBRACKET);
            } else if (cur_type(P) == TOK_IDENT) {
                uint32_t bid = alloc_node(P, AST_IDENT);
                P->nodes[bid].d.text.offset = cur(P)->offset;
                P->nodes[bid].d.text.len = cur(P)->len;
                advance(P);
                add_child(P, n, bid);
            }
            expect(P, TOK_COLON);
            add_child(P, n, parse_expr(P, 0));
            expect(P, TOK_RPAREN);
            add_child(P, n, parse_decl_or_stmt(P));
            return n;
        }
        expect(P, TOK_LPAREN);
        if (cur_type(P) != TOK_SEMI) {
            uint32_t init = starts_declaration(P) ?
                            parse_declaration(P) : parse_expr(P, 0);
            add_child(P, n, init);
            if (P->nodes[init].type != AST_VAR_DECL)
                match(P, TOK_SEMI);
        } else {
            add_child(P, n, alloc_node(P, AST_NONE));
            advance(P);
        }
        if (cur_type(P) != TOK_SEMI) {
            uint32_t cond = parse_expr(P, 0);
            add_child(P, n, cond);
        } else {
            add_child(P, n, alloc_node(P, AST_NONE));
        }
        expect(P, TOK_SEMI);
        if (cur_type(P) != TOK_RPAREN) {
            uint32_t inc = parse_expr(P, 0);
            add_child(P, n, inc);
        } else {
            add_child(P, n, alloc_node(P, AST_NONE));
        }
        expect(P, TOK_RPAREN);
        uint32_t body = parse_decl_or_stmt(P);
        add_child(P, n, body);
        return n;
    }

    if (t == TOK_WHILE) {
        uint32_t n = alloc_node(P, AST_WHILE);
        advance(P);
        expect(P, TOK_LPAREN);
        uint32_t cond = parse_expr(P, 0);
        add_child(P, n, cond);
        expect(P, TOK_RPAREN);
        uint32_t body = parse_decl_or_stmt(P);
        add_child(P, n, body);
        return n;
    }

    if (t == TOK_DO) {
        uint32_t n = alloc_node(P, AST_DO_WHILE);
        advance(P);
        uint32_t body = parse_decl_or_stmt(P);
        add_child(P, n, body);
        expect(P, TOK_WHILE);
        expect(P, TOK_LPAREN);
        uint32_t cond = parse_expr(P, 0);
        add_child(P, n, cond);
        expect(P, TOK_RPAREN);
        expect(P, TOK_SEMI);
        return n;
    }

    if (t == TOK_SWITCH) {
        uint32_t n = alloc_node(P, AST_SWITCH);
        uint32_t wrap = 0;
        advance(P);
        expect(P, TOK_LPAREN);
        if (hasin(P)) {
            wrap = alloc_node(P, AST_BLOCK);
            add_child(P, wrap, parse_decl_or_stmt(P));
        }
        uint32_t cond = parse_expr(P, 0);
        add_child(P, n, cond);
        expect(P, TOK_RPAREN);
        uint32_t body = parse_block(P);
        add_child(P, n, body);
        if (wrap) {
            add_child(P, wrap, n);
            return wrap;
        }
        return n;
    }

    if (t == TOK_CASE) {
        uint32_t n = alloc_node(P, AST_CASE);
        advance(P);
        uint32_t val = parse_expr(P, 0);
        add_child(P, n, val);
        expect(P, TOK_COLON);
        return n;
    }

    if (t == TOK_DEFAULT) {
        uint32_t n = alloc_node(P, AST_DEFAULT);
        advance(P);
        expect(P, TOK_COLON);
        return n;
    }

    if (t == TOK_RETURN) {
        uint32_t n = alloc_node(P, AST_RETURN);
        advance(P);
        if (cur_type(P) != TOK_SEMI) {
            uint32_t val = parse_expr(P, 0);
            add_child(P, n, val);
        }
        expect(P, TOK_SEMI);
        return n;
    }

    if (t == TOK_BREAK) {
        uint32_t n = alloc_node(P, AST_BREAK);
        advance(P); expect(P, TOK_SEMI);
        return n;
    }
    if (t == TOK_CONTINUE) {
        uint32_t n = alloc_node(P, AST_CONTINUE);
        advance(P); expect(P, TOK_SEMI);
        return n;
    }

    if (t == TOK_GOTO) {
        uint32_t n = alloc_node(P, AST_GOTO);
        advance(P);
        if (cur_type(P) == TOK_IDENT) {
            uint32_t label = alloc_node(P, AST_IDENT);
            P->nodes[label].d.text.offset = cur(P)->offset;
            P->nodes[label].d.text.len = cur(P)->len;
            advance(P);
            add_child(P, n, label);
        }
        expect(P, TOK_SEMI);
        return n;
    }

    if (t == TOK_IDENT && peek_type(P, 1) == TOK_COLON) {
        uint32_t n = alloc_node(P, AST_LABEL);
        P->nodes[n].d.text.offset = cur(P)->offset;
        P->nodes[n].d.text.len = cur(P)->len;
        advance(P); advance(P);
        return n;
    }

    uint32_t expr = parse_expr(P, 0);
    uint32_t n = alloc_node(P, AST_EXPR_STMT);
    add_child(P, n, expr);
    expect(P, TOK_SEMI);
    return n;
}

static int acoln(parser_t *P)
{
    if (P->cpend) { P->cpend = 0; return 1; }
    if (match(P, TOK_COLON)) return 1;
    if (cur_type(P) == TOK_DCOLON) { advance(P); P->cpend = 1; return 1; }
    return 0;
}

static int pasmo(parser_t *P, uint32_t owner)
{
    uint32_t o, e;

    if (P->cpend || cur_type(P) != TOK_STRING_LIT) return 0;
    o = alloc_node(P, AST_ASM_OP);
    P->nodes[o].d.text.offset = cur(P)->offset;
    P->nodes[o].d.text.len = cur(P)->len;
    advance(P);
    if (match(P, TOK_LPAREN)) {
        e = parse_expr(P, 0);
        add_child(P, o, e);
        expect(P, TOK_RPAREN);
    }
    add_child(P, owner, o);
    return 1;
}

static int pasms(parser_t *P, uint32_t owner, int cap)
{
    int k = 0;

    KA_GUARD(g, BC_MAX_ASMOP + 1);
    while (g-- && k < cap && pasmo(P, owner)) {
        k++;
        if (!match(P, TOK_COMMA)) break;
    }
    return k;
}

static int pasmc(parser_t *P)
{
    int k = 0;

    KA_GUARD(g, 32);
    while (g-- && cur_type(P) == TOK_STRING_LIT) {
        k++;
        advance(P);
        if (!match(P, TOK_COMMA)) break;
    }
    return k;
}

static uint32_t pasm(parser_t *P)
{
    uint32_t n = alloc_node(P, AST_ASM);
    uint32_t tm;
    int nout = 0, ntot = 0;

    P->cpend = 0;
    advance(P);
    for (;;) {
        int t = cur_type(P);
        if (t == TOK_VOLATILE) { P->nodes[n].qualifiers |= QUAL_VOLATILE; advance(P); }
        else if (t == TOK_CONST || t == TOK_INLINE) advance(P);
        else break;
    }
    if (cur_type(P) == TOK_GOTO) {
        parse_error(P, BC_E221, "a jump to a C label");
        advance(P);
        if (match(P, TOK_LPAREN)) skpar(P);
        match(P, TOK_SEMI);
        return n;
    }
    if (!expect(P, TOK_LPAREN)) return n;

    tm = parse_primary(P);
    if (!tm || P->nodes[tm].type != AST_STRING_LIT) {
        parse_error(P, BC_E221, "a template that is not a string literal");
        skpar(P);
        match(P, TOK_SEMI);
        return n;
    }
    add_child(P, n, tm);

    if (acoln(P)) nout = pasms(P, n, BC_MAX_ASMOP);
    ntot = nout;
    if (acoln(P)) ntot += pasms(P, n, BC_MAX_ASMOP + 1 - nout);
    if (acoln(P) && pasmc(P) > 0)
        P->nodes[n].qualifiers |= QUAL_VOLATILE;
    if (ntot > BC_MAX_ASMOP)
        parse_error(P, BC_E221, "an operand list longer than Booth holds");
    P->nodes[n].d.oper.op = nout;
    P->nodes[n].d.oper.flags = ntot;
    expect(P, TOK_RPAREN);
    match(P, TOK_SEMI);
    return n;
}

static int qseen(parser_t *P, const char *q)
{
    for (int i = 0; i < P->nqrep; i++)
        if (strcmp(P->qrep[i], q) == 0) return 1;
    if (P->nqrep < (int)(sizeof P->qrep / sizeof P->qrep[0])) {
        size_t n = strlen(q);
        if (n >= sizeof P->qrep[0]) n = sizeof P->qrep[0] - 1;
        memcpy(P->qrep[P->nqrep], q, n);
        P->qrep[P->nqrep][n] = 0;
        P->nqrep++;
    }
    return 0;
}

static void qcopy(const parser_t *P, uint32_t i, char *out, size_t oz)
{
    uint32_t n = P->tokens[i].len;

    if (!P->src || n >= oz) n = (uint32_t)oz - 1;
    memcpy(out, P->src + P->tokens[i].offset, (size_t)n);
    out[n] = 0;
}

static int qtchk(parser_t *P)
{
    char ln[48], rn[48], qn[100];
    uint32_t i = P->pos;
    int e, a;

    if (!P->src || i + 3 >= P->num_tokens) return 0;
    if (P->tokens[i].type != TOK_IDENT) return 0;
    if (P->tokens[i + 1].type != TOK_DCOLON) return 0;
    if (P->tokens[i + 2].type != TOK_IDENT) return 0;
    if (P->tokens[i + 3].type != TOK_LT) return 0;
    if (is_reg_type(P, P->tokens[i + 2].offset,
                    (uint16_t)P->tokens[i + 2].len)) return 0;
    if (is_tmpl(P, P->tokens[i + 2].offset,
                (uint16_t)P->tokens[i + 2].len)) return 0;
    e = tidend(P, i + 3);
    if (!e || e >= (int)P->num_tokens) return 0;
    a = P->tokens[e].type;
    if (a != TOK_IDENT && a != TOK_STAR && a != TOK_AMP) return 0;

    qcopy(P, i, ln, sizeof ln);
    qcopy(P, i + 2, rn, sizeof rn);
    if (snprintf(qn, sizeof qn, "%s::%s", ln, rn) < 0) return 0;
    if (!qseen(P, qn))
        parse_error(P, BC_E681, qn);
    sync_past_semi(P);
    return 1;
}

static uint32_t parse_decl_or_stmt(parser_t *P)
{
    skatt(P);

    if (cur_type(P) == TOK_STATIC_ASSERT) {
        advance(P);
        if (match(P, TOK_LPAREN)) skpar(P);
        match(P, TOK_SEMI);
        return 0;
    }

    if (cur_type(P) == TOK_PP_LINE) {
        uint32_t pp = alloc_node(P, AST_PP_DIRECTIVE);
        P->nodes[pp].d.text.offset = cur(P)->offset;
        P->nodes[pp].d.text.len = cur(P)->len;
        advance(P);
        return pp;
    }

    if (cur_type(P) == TOK_ASM)
        return pasm(P);

    if (qtchk(P)) return 0;

    if (starts_declaration(P))
        return parse_declaration(P);

    return parse_stmt(P);
}

uint32_t parser_parse(parser_t *P)
{
    uint32_t tu = alloc_node(P, AST_TRANSLATION_UNIT);
    while (cur_type(P) != TOK_EOF) {
        uint32_t old_pos = P->pos;
        uint32_t decl = parse_decl_or_stmt(P);
        if (decl) add_child(P, tu, decl);
        else if (P->pos == old_pos) {
            /* No progress — the parser is going in circles.
               Politely suggest we move on. */
            parse_error(P, BC_E027);
            sync_to_next_decl(P);
        }
    }
    return tu;
}

/* For those who wish to see the tree */

static void dump_node_data(const parser_t *P, const ast_node_t *n)
{
    char text[128];
    switch (n->type) {
    case AST_INT_LIT: case AST_FLOAT_LIT: case AST_STRING_LIT:
    case AST_CHAR_LIT: case AST_IDENT: case AST_PP_DIRECTIVE:
    case AST_LABEL: case AST_ENUMERATOR:
    {
        int len = (int)n->d.text.len;
        if (len > 120) len = 120;
        /* Synthetic anon names live in P->anon_buf, not P->src. Offsets
         * at or above BC_ANON_BASE are sentinels into the anon buffer;
         * blindly reading P->src + huge_offset segfaults, which the
         * typedef-struct dump tripped hard. */
        const char *base = (n->d.text.offset >= BC_ANON_BASE)
            ? P->anon_buf + (n->d.text.offset - BC_ANON_BASE)
            : P->src + n->d.text.offset;
        memcpy(text, base, (size_t)len);
        text[len] = '\0';
        printf(" %s", text);
        break;
    }
    case AST_BINARY:
        printf(" %s", token_type_name(n->d.oper.op));
        break;
    case AST_UNARY_PREFIX: case AST_UNARY_POSTFIX:
        printf(" %s", token_type_name(n->d.oper.op));
        break;
    case AST_BOOL_LIT:
        printf(" %s", n->d.ival ? "true" : "false");
        break;
    case AST_MEMBER:
        printf(" %s", n->d.member.is_arrow ? "->" : ".");
        break;
    case AST_TYPE_SPEC:
    {
        const char *kinds[] = {
            "void","bool","char","short","int","long","llong",
            "float","double","ldouble","unsigned","signed",
            "struct","enum","union","class","auto","name","decltype"
        };
        int k = n->d.btype.kind;
        printf(" %s%s", n->d.btype.is_unsigned ? "unsigned " : "",
               (k >= 0 && k <= TYPE_DECLTYPE) ? kinds[k] : "?");
        break;
    }
    case AST_FUNC_DEF: case AST_FUNC_DECL:
        if (n->cuda_flags) {
            if (n->cuda_flags & CUDA_GLOBAL) printf(" __global__");
            if (n->cuda_flags & CUDA_DEVICE) printf(" __device__");
            if (n->cuda_flags & CUDA_HOST) printf(" __host__");
        }
        if (n->launch_bounds_max > 0)
            printf(" lb_max=%u", n->launch_bounds_max);
        if (n->launch_bounds_min > 0)
            printf(" lb_min=%u", n->launch_bounds_min);
        break;
    case AST_VAR_DECL:
        if (n->d.oper.flags > 0) printf(" ptr=%d", n->d.oper.flags);
        if (n->cuda_flags) {
            if (n->cuda_flags & CUDA_SHARED) printf(" __shared__");
            if (n->cuda_flags & CUDA_CONSTANT) printf(" __constant__");
            if (n->cuda_flags & CUDA_DEVICE) printf(" __device__");
        }
        break;
    default:
        break;
    }
}

void ast_dump(const parser_t *P, uint32_t idx, int depth)
{
    /* Iterative tree walk. Thou shalt not recurse. */
    struct { uint32_t node; int depth; int phase; } stack[BC_MAX_DEPTH];
    int sp = 0;

    if (!idx || idx >= P->num_nodes) return;
    stack[sp].node = idx;
    stack[sp].depth = depth;
    stack[sp].phase = 0;
    sp++;

    KA_GUARD(g, BC_MAX_NODES * 2);
    while (g-- && sp > 0) {
        int top = sp - 1;
        uint32_t ni = stack[top].node;
        int d = stack[top].depth;

        if (ni >= P->num_nodes) return;
        const ast_node_t *n = &P->nodes[ni];

        if (stack[top].phase == 0) {
            for (int i = 0; i < d; i++) printf("  ");
            printf("(%s", ast_type_name(n->type));
            dump_node_data(P, n);
            if (n->first_child && sp < BC_MAX_DEPTH) {
                printf("\n");
                stack[top].phase = 1;
                stack[sp].node = n->first_child;
                stack[sp].depth = d + 1;
                stack[sp].phase = 0;
                sp++;
                continue;
            }
            printf(")\n");
        } else {
            for (int i = 0; i < d; i++) printf("  ");
            printf(")\n");
        }

        if (n->next_sibling && n->next_sibling < P->num_nodes) {
            stack[top].node = n->next_sibling;
            stack[top].phase = 0;
            continue;
        }
        sp--;
    }
}
