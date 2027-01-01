#include "encode.h"
#include "barracuda.h"
#include <float.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    LINEN = 8192,
    LINES = 1 << 24,
    SYMN  = 1 << 17,
    HASHN = 1 << 18,
    OPNS  = 8,
    NAMES = 65536
};

enum { Y_NONE, Y_FUNC, Y_LAB, Y_DATA };
enum { B_NONE, B_DESC, B_ARGS };
enum { T_OFF, T_S, T_V, T_SPEC, T_IMM, T_FLT, T_SYM };
enum { X_NONE, X_E32, X_E64 };
enum { R_NONE, R_LO, R_HI };
enum { M_NEG = 1, M_ABS = 2 };

typedef struct {
    uint32_t name, len, ix, fn, line;
    uint8_t  kind, decl;
} ysym_t;

typedef struct {
    uint32_t sym, dln, aln;
    uint32_t nv, ns, arg0, narg;
    uint64_t seen;
    uint8_t  fscr;
} yker_t;

typedef struct {
    uint8_t  k, n, rel, mod;
    uint16_t reg;
    int32_t  imm;
    uint32_t sym;
    double   dbl;
} yopn_t;

typedef struct {
    int     has, glc;
    int64_t off;
} ymod_t;

static struct {
    amd_module_t *A;
    const char   *path;
    FILE         *f;
    const char   *txt;
    uint32_t      ln;
    int           bad;
    char          buf[LINEN];
    const char   *p;
    ysym_t        sym[SYMN];
    uint32_t      nsym;
    uint32_t      hash[HASHN];
    uint32_t      line[AMD_MAX_MINSTS];
    uint32_t      off[AMD_MAX_MINSTS];
    uint32_t      boff[AMD_MAX_MBLOCKS];
    yker_t        k[AMD_MAX_ELFK];
    uint32_t      nk, ck;
    int           tgt, rod, blk, open;
    int           p2;
    uint32_t      fo, tot, nmb;
    uint32_t      half, hreg;
} G;

static int gerr(const char *fmt, ...)
{
    va_list ap;

    if (G.bad) return 0;
    G.bad = 1;
    fprintf(stderr, "kath asm: %s:%u: ", G.path, (unsigned)G.ln);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    return 0;
}

static void strip(uint32_t n)
{
    int q = 0;

    for (uint32_t i = 0; i < n; i++) {
        if (G.buf[i] == '"') q = !q;
        if (q || (G.buf[i] != ';' && (G.buf[i] != '/' || G.buf[i + 1] != '/'))) continue;
        n = i;
    }
    while (n > 0 && (G.buf[n - 1] == ' ' || G.buf[n - 1] == '\t' || G.buf[n - 1] == '\r')) n--;
    G.buf[n] = '\0';
    G.p = G.buf;
}

static int gch(void)
{
    if (G.txt == NULL) return fgetc(G.f);
    return *G.txt ? (unsigned char)*G.txt++ : EOF;
}

static int rline(void)
{
    uint32_t n = 0;
    int c = EOF;

    if (G.ln >= LINES) return gerr("the file has more than %u lines", (unsigned)LINES);
    G.ln++;
    KA_GUARD(g, LINEN);
    while (g-- && (c = gch()) != EOF && c != '\n') {
        if (c == 0) return gerr("this is not text, there is a zero byte in it");
        if (n >= LINEN - 1) return gerr("the line is longer than %u characters", (unsigned)LINEN - 1);
        G.buf[n++] = (char)c;
    }
    G.buf[n] = '\0';
    if (G.f != NULL && ferror(G.f)) return gerr("cannot read the file");
    strip(n);
    return c != EOF || n > 0;
}

static void sp(void)
{
    while (*G.p == ' ' || *G.p == '\t') G.p++;
}

static int eol(void)
{
    sp();
    return *G.p == '\0' || gerr("expected the end of the line, found '%.40s'", G.p);
}

static int lit(char c)
{
    sp();
    if (*G.p != c) return 0;
    G.p++;
    return 1;
}

static int isnam(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
        || c == '_' || c == '.' || c == '$';
}

static uint32_t word(const char **s)
{
    sp();
    *s = G.p;
    while (isnam(*G.p)) G.p++;
    return (uint32_t)(G.p - *s);
}

static int is(const char *s, uint32_t n, const char *t)
{
    return strlen(t) == n && memcmp(s, t, n) == 0;
}

static int uname(const char **s, uint32_t *n)
{
    *n = word(s);
    if (*n > AMD_NAMEN) return gerr("a name is at most %u characters", (unsigned)AMD_NAMEN);
    return amd_nmok(*s, *n) || gerr("expected a name, found '%.40s'", *n ? *s : G.p);
}

static int digs(const char *s, uint32_t n, int neg, int64_t *v)
{
    uint32_t base = 10, i = 0;
    uint64_t x = 0;

    if (n > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { base = 16; i = 2; }
    if (i >= n) return 0;
    for (; i < n; i++) {
        uint32_t d = 99;
        if (s[i] >= '0' && s[i] <= '9') d = (uint32_t)(s[i] - '0');
        else if (s[i] >= 'a' && s[i] <= 'f') d = (uint32_t)(s[i] - 'a') + 10;
        else if (s[i] >= 'A' && s[i] <= 'F') d = (uint32_t)(s[i] - 'A') + 10;
        if (d >= base) return 0;
        x = x * base + d;
        if (x > 0xFFFFFFFFu) return 0;
    }
    if (neg && x > 0x80000000u) return 0;
    *v = neg ? -(int64_t)x : (int64_t)x;
    return 1;
}

static int numb(int64_t *v, int *flt, double *d)
{
    char t[64], *end;
    const char *s;
    uint32_t n = 0, bits;
    int hex, neg;
    float x;

    sp();
    s = G.p;
    neg = *G.p == '-';
    if (neg) G.p++;
    hex = G.p[0] == '0' && (G.p[1] == 'x' || G.p[1] == 'X');
    while (isnam(*G.p) || (!hex && (*G.p == '-' || *G.p == '+')
                           && (G.p[-1] == 'e' || G.p[-1] == 'E'))) G.p++;
    n = (uint32_t)(G.p - s);
    *flt = 0;
    *d = 0.0;
    if (digs(s + neg, n - (uint32_t)neg, neg, v)) return 1;
    if (n >= sizeof t) return gerr("'%.40s' is too long for a number", s);
    memcpy(t, s, n);
    t[n] = '\0';
    if (hex || n == 0 || strpbrk(t, ".eE") == NULL || strspn(t, "0123456789.eE+-") != n)
        return gerr("expected a 32-bit number, found '%.40s'", n ? t : G.p);
    x = strtof(t, &end);
    memcpy(&bits, &x, 4);
    *d = strtod(t, NULL);
    if (*end != '\0' || *d > DBL_MAX || *d < -DBL_MAX)
        return gerr("'%s' is not a number a float can hold", t);
    *v = (int64_t)bits;
    *flt = 1;
    return 1;
}

static int whole(int64_t lo, int64_t hi, int64_t *v)
{
    int flt = 0;
    double d;

    if (!numb(v, &flt, &d)) return 0;
    if (flt) return gerr("expected a whole number");
    if (*v < lo || *v > hi)
        return gerr("%" PRId64 " is out of range, it goes from %" PRId64 " to %" PRId64, *v, lo, hi);
    return 1;
}

static uint32_t ysym(const char *s, uint32_t n)
{
    uint32_t h = 2166136261u, at;

    for (uint32_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
    KA_GUARD(g, HASHN);
    while (g--) {
        uint32_t i = G.hash[h & (HASHN - 1)];
        if (i == 0) break;
        if (G.sym[i].len == n && memcmp(G.A->strs + G.sym[i].name, s, n) == 0) return i;
        h++;
    }
    at = G.nsym + 1 < SYMN ? amd_sput(G.A, s, n) : AMD_STR_SIZE;
    if (at >= AMD_STR_SIZE) { (void)gerr("the file has more names than this can hold"); return 0; }
    G.nsym++;
    G.sym[G.nsym].name = at;
    G.sym[G.nsym].len = n;
    G.hash[h & (HASHN - 1)] = G.nsym;
    return G.nsym;
}

static const char *ynam(uint32_t i) { return G.A->strs + G.sym[i].name; }

static int treg(const char *s, uint32_t n, yopn_t *o)
{
    uint32_t top = s[0] == 'v' ? AMD_MAX_VGPRS : AMD_MAX_SGPRS;
    int64_t a = 0, b = 0;

    if (n > 1) {
        if (!digs(s + 1, n - 1, 0, &a)) return gerr("expected a register, found '%.*s'", (int)n, s);
        b = a;
    } else {
        G.p++;
        if (!whole(0, 1023, &a)) return 0;
        b = a;
        if (lit(':') && !whole(0, 1023, &b)) return 0;
        if (!lit(']')) return gerr("expected ']' to close the registers");
        if (b < a || b - a > 31) return gerr("registers %d to %d are not a range", (int)a, (int)b);
    }
    if (b >= (int64_t)top)
        return gerr("there is no register %c%d here, they go up to %c%u", s[0], (int)b, s[0],
                    (unsigned)top - 1);
    o->k   = s[0] == 'v' ? T_V : T_S;
    o->reg = (uint16_t)a;
    o->n   = (uint8_t)(b - a + 1);
    return 1;
}

static int tspec(const char *s, uint32_t n, yopn_t *o)
{
    static const struct { const char *nm; uint8_t id, w; } sr[] = {
        { "vcc", AMD_SPEC_VCC, 2 },   { "vcc_lo", AMD_SPEC_VCC, 1 },
        { "exec", AMD_SPEC_EXEC, 2 }, { "exec_lo", AMD_SPEC_EXEC, 1 },
        { "m0", AMD_SPEC_M0, 0 },     { "scc", AMD_SPEC_SCC, 0 },
        { "src_scc", AMD_SPEC_SCC, 0 },
        { "src_private_base", AMD_SPEC_PRIV_BASE, 0 }
    };

    for (uint32_t i = 0; i < sizeof sr / sizeof sr[0]; i++) {
        if (!is(s, n, sr[i].nm)) continue;
        o->k = T_SPEC;
        o->imm = sr[i].id;
        o->n = sr[i].w;
        return 1;
    }
    return 0;
}

static int tsym(const char *s, uint32_t n, yopn_t *o)
{
    static const char lo[] = "@rel32@lo+4", hi[] = "@rel32@hi+12";
    uint32_t k = 0;

    if (strncmp(G.p, lo, sizeof lo - 1) == 0) { o->rel = R_LO; k = sizeof lo - 1; }
    else if (strncmp(G.p, hi, sizeof hi - 1) == 0) { o->rel = R_HI; k = sizeof hi - 1; }
    if (k == 0) return gerr("expected %s or %s after '%.*s'", lo, hi, (int)n, s);
    if (!amd_nmok(s, n)) return gerr("expected a name in front of %s", o->rel == R_LO ? lo : hi);
    G.p += k;
    o->k = T_SYM;
    o->sym = ysym(s, n);
    return o->sym != 0;
}

static int oper(yopn_t *o);

static int omod(yopn_t *o)
{
    uint8_t m = 0;

    if (*G.p == '-') { m |= M_NEG; G.p++; }
    if (*G.p == '|') { m |= M_ABS; G.p++; }
    if (!oper(o)) return 0;
    if ((m & M_ABS) && !lit('|')) return gerr("expected '|' to close the one before the register");
    if ((o->k != T_V && o->k != T_S) || o->mod != 0)
        return gerr("only a register can be written -v1 or |v1|");
    o->mod = m;
    return 1;
}

static int oper(yopn_t *o)
{
    const char *s;
    uint32_t n;
    int64_t v = 0;
    int flt = 0;

    memset(o, 0, sizeof *o);
    sp();
    if (*G.p == '|' || (*G.p == '-' && (G.p[1] == 'v' || G.p[1] == 's' || G.p[1] == '|')))
        return omod(o);
    if (*G.p == '-' || (*G.p >= '0' && *G.p <= '9')
        || (*G.p == '.' && G.p[1] >= '0' && G.p[1] <= '9')) {
        if (!numb(&v, &flt, &o->dbl)) return 0;
        o->k = flt ? T_FLT : T_IMM;
        o->imm = (int32_t)(uint32_t)v;
        return 1;
    }
    n = word(&s);
    if (n == 0) return gerr("expected an operand, found '%.40s'", G.p);
    if (*G.p == '@') return tsym(s, n, o);
    if (is(s, n, "off")) return 1;
    if (tspec(s, n, o)) return 1;
    if ((s[0] == 's' || s[0] == 'v') && (n == 1 ? *G.p == '[' : s[1] >= '0' && s[1] <= '9'))
        return treg(s, n, o);
    return gerr("'%.*s' is not a register or a number", (int)n, s);
}

static int mods(ymod_t *m)
{
    const char *glc = G.A->target == AMD_TARGET_GFX942 ? "sc0" : "glc", *s;

    KA_GUARD(g, OPNS);
    while (g--) {
        uint32_t n = word(&s);
        if (n == 0) return eol();
        if (is(s, n, "offset") && !m->has) {
            if (!lit(':')) return gerr("expected offset:N");
            if (!whole(-(1 << 24), 1 << 24, &m->off)) return 0;
            m->has = 1;
        } else if (is(s, n, glc) && !m->glc) {
            m->glc = 1;
        } else {
            return gerr("'%.*s' is not a modifier this takes", (int)n, s);
        }
    }
    return gerr("too many modifiers");
}

static int opers(yopn_t *o, uint32_t *n, ymod_t *m)
{
    memset(m, 0, sizeof *m);
    *n = 0;
    sp();
    if (*G.p == '\0') return 1;
    do {
        if (*n >= OPNS) return gerr("too many operands");
        if (!oper(&o[*n])) return 0;
        (*n)++;
    } while (lit(','));
    return mods(m);
}

static const char *wants(char c)
{
    switch (c) {
    case 'd': return "a scalar register, a mask register or m0";
    case 's': return "a scalar register or a number";
    case 'x': return "a register or a number";
    case 'v': return "a vector register";
    case 'b': return "a scalar register";
    case 'a': return "a vector register or off";
    case 'o': return "a scalar register or off";
    case 'i': return "a whole number";
    case 'r': return "a register";
    case 'm': return "a mask, in vcc or scalar registers";
    default:  return "vcc";
    }
}

static int fitk(const yopn_t *o, char c)
{
    int spd = o->k == T_SPEC && (o->imm == AMD_SPEC_VCC || o->imm == AMD_SPEC_EXEC
                                 || o->imm == AMD_SPEC_M0);
    int num = o->k == T_IMM || o->k == T_FLT;

    switch (c) {
    case 'd': return o->k == T_S || spd;
    case 's': return o->k == T_S || o->k == T_SPEC || num;
    case 'x': return o->k == T_S || o->k == T_V || o->k == T_SPEC || num;
    case 'v': return o->k == T_V;
    case 'b': return o->k == T_S;
    case 'a': return o->k == T_V || o->k == T_OFF;
    case 'o': return o->k == T_S || o->k == T_OFF;
    case 'i': return o->k == T_IMM;
    case 'r': return o->k == T_S || o->k == T_V || spd;
    case 'm': return o->k == T_S || (spd && o->imm != AMD_SPEC_M0);
    default:  return o->k == T_SPEC && o->imm == AMD_SPEC_VCC;
    }
}

static int fitw(const yopn_t *o, uint32_t at, uint8_t w)
{
    if (o->k == T_SPEC && o->n == 2 && o->imm == AMD_SPEC_VCC && G.txt != NULL) return 1;
    if (o->k == T_SPEC && o->n != 0 && o->n != w)
        return gerr("operand %u should be %s here", (unsigned)at,
                    o->imm == AMD_SPEC_VCC ? (w == 2 ? "vcc" : "vcc_lo")
                                           : (w == 2 ? "exec" : "exec_lo"));
    if (o->k != T_S && o->k != T_V) return 1;
    if (o->n != w)
        return gerr("operand %u is %u register%s, it should be %u", (unsigned)at,
                    (unsigned)o->n, o->n == 1 ? "" : "s", (unsigned)w);
    if (o->k == T_S && w > 1 && o->reg % (w > 2 ? 4 : 2) != 0)
        return gerr("operand %u has to start on a multiple of %d, s%u does not", (unsigned)at,
                    w > 2 ? 4 : 2, (unsigned)o->reg);
    if (o->k == T_V && w > 1 && o->reg % 2 != 0 && G.A->target <= AMD_TARGET_GFX942)
        return gerr("operand %u has to start on an even register on %s, v%u does not", (unsigned)at,
                    G.A->chip_name, (unsigned)o->reg);
    return 1;
}

static int numd(const minst_t *mi, const yopn_t *o, uint32_t at, uint8_t w, int32_t *v)
{
    uint64_t b;

    *v = o->imm;
    if (o->k == T_FLT && !amd_d64(mi->op)) {
        if (!amd_o32(mi->op))
            return gerr("operand %u is not 32 bits wide, so a float cannot be read there", (unsigned)at);
        return ((uint32_t)o->imm & 0x7F800000u) != 0x7F800000u
            || gerr("operand %u is not a number a 32-bit float can hold", (unsigned)at);
    }
    if (o->k != T_IMM && o->k != T_FLT) return 1;
    if (!amd_d64(mi->op)) return 1;
    if (w == 1)
        return (o->k == T_IMM && amd_inl(mi->op, o->imm) - 240u >= 8u)
            || gerr("operand %u is a whole number here, and this one cannot be written", (unsigned)at);
    if (o->k == T_IMM) return 1;
    memcpy(&b, &o->dbl, 8);
    if ((uint32_t)b != 0)
        return gerr("operand %u needs all 64 bits of a double, and only the top 32 fit in an instruction",
                    (unsigned)at);
    *v = (int32_t)(uint32_t)(b >> 32);
    return *v == 0 || amd_inl(mi->op, *v) >= 240
        || gerr("operand %u is too small a double to write here", (unsigned)at);
}

static int bind(minst_t *mi, const char *sig, const yopn_t *o, uint32_t n, const uint8_t *w)
{
    static const uint8_t kind[] = { MOP_NONE, MOP_SGPR, MOP_VGPR, MOP_SPECIAL, MOP_IMM, MOP_IMM };
    uint32_t want = (uint32_t)strlen(sig), lits = 0;
    int32_t  one = 0;

    if (n != want)
        return gerr("this takes %u operand%s, found %u", (unsigned)want, want == 1 ? "" : "s",
                    (unsigned)n);
    for (uint32_t i = 0; i < n && i < MINST_MAX_OPS; i++) {
        moperand_t *m = &mi->operands[i];
        if (!fitk(&o[i], sig[i])) return gerr("operand %u should be %s", (unsigned)i + 1, wants(sig[i]));
        if (!fitw(&o[i], i + 1, w[i])) return 0;
        if (!numd(mi, &o[i], i + 1, w[i], &m->imm)) return 0;
        if (o[i].mod != 0 && (!amd_fmod(mi->op) || i < mi->num_defs || i - mi->num_defs > 2
                              || (amd_d64(mi->op) && w[i] == 1)))
            return gerr("operand %u is not a float source, so it takes no - or | |", (unsigned)i + 1);
        if (o[i].mod & M_NEG) mi->flags |= (uint16_t)(AMD_FLAG_NEG0 << (i - mi->num_defs));
        if (o[i].mod & M_ABS) mi->flags |= (uint16_t)(AMD_FLAG_ABS0 << (i - mi->num_defs));
        m->kind    = kind[o[i].k];
        m->nreg    = o[i].k == T_SPEC ? 0 : o[i].n;
        m->reg_num = o[i].reg;
        if (m->kind != MOP_IMM || sig[i] == 'i' || amd_inl(mi->op, m->imm) != 255) continue;
        if (lits > 0 && one != m->imm) return gerr("one instruction carries at most one literal");
        lits++;
        one = m->imm;
    }
    mi->num_uses = (uint8_t)(n - mi->num_defs);
    return 1;
}

static int push(minst_t *mi)
{
    amd_module_t *A = G.A;
    uint32_t len;

    if (!G.open) return gerr("an instruction needs a routine, put 'name:' above it");
    if (G.rod) return gerr("an instruction goes in .text, this is .rodata");
    if (G.p2 >= 0) return gerr(".p2align goes in front of a routine or data, not inside one");
    if (A->num_minsts >= AMD_MAX_MINSTS) return gerr("the file has too many instructions");
    A->code_len = 0;
    A->ngfix = 0;
    A->enc_err = 0;
    len = enc_one(A, mi);
    if (A->enc_err) return gerr("%s has no encoding for those operands", A->chip_name);
    if (len == 0 || G.tot + len > AMD_CODE_SIZE) return gerr("the code is larger than this can hold");
    A->minsts[A->num_minsts] = *mi;
    G.line[A->num_minsts] = G.ln;
    G.off[A->num_minsts] = G.fo;
    G.fo += len;
    G.tot += len;
    A->num_minsts++;
    A->mblocks[A->num_mblocks - 1].num_insts++;
    return 1;
}

static int rangk(uint8_t fmt, int64_t v)
{
    amd_target_t t = G.A->target;
    int64_t lo, hi;

    if (fmt == AMD_FMT_DS) { lo = 0; hi = 65535; }
    else if (fmt == AMD_FMT_FLAT && t <= AMD_TARGET_GFX942) { lo = 0; hi = 4095; }
    else {
        int nb = t >= AMD_TARGET_GFX1200 ? 24 : fmt == AMD_FMT_SMEM ? 21
               : t > AMD_TARGET_GFX942 && t <= AMD_TARGET_GFX1030 ? 12 : 13;
        hi = ((int64_t)1 << (nb - 1)) - 1;
        lo = -hi - 1;
    }
    if (v >= lo && v <= hi) return 1;
    return gerr("the offset %" PRId64 " is out of range, it goes from %" PRId64 " to %" PRId64,
                v, lo, hi);
}

static void offp(minst_t *mi, int64_t v)
{
    uint32_t at = (uint32_t)mi->num_defs + mi->num_uses;

    if (at >= MINST_MAX_OPS) return;
    mi->operands[at].kind = MOP_IMM;
    mi->operands[at].imm = (int32_t)v;
    mi->num_uses++;
}

static int gflat(minst_t *mi, uint8_t fmt, const yopn_t *o, uint32_t n, const ymod_t *m)
{
    int atom = mi->op >= AMD_GLOBAL_ATOMIC_ADD && mi->op <= AMD_GLOBAL_ATOMIC_CMPSWAP;
    int stor = mi->op == AMD_GLOBAL_STORE_DWORD || mi->op == AMD_GLOBAL_STORE_DWORDX2
            || mi->op == AMD_SCRATCH_STORE_DWORD || mi->op == AMD_FLAT_STORE_DWORD
            || mi->op == AMD_GLOBAL_STORE_BYTE || mi->op == AMD_GLOBAL_STORE_SHORT
            || mi->op == AMD_SCRATCH_STORE_BYTE || mi->op == AMD_SCRATCH_STORE_SHORT;
    int rtn = !stor && (!atom || m->glc);
    uint8_t w[4], v[4] = { 0, 0, 0, 0 };
    char sig[5];
    uint32_t k = 0, q = 0;

    amd_flw(mi->op, fmt, n > 0 && o[n - 1].k == T_S, w);
    if (rtn) { v[k] = w[0]; sig[k++] = 'v'; }
    v[k] = w[1]; sig[k++] = fmt == AMD_FMT_FLAT_SCR ? 'a' : 'v';
    if (stor || atom) { v[k] = w[2]; sig[k++] = 'v'; }
    if (fmt != AMD_FMT_FLAT) { v[k] = w[3]; sig[k++] = 'o'; }
    sig[k] = '\0';
    if (atom && n + 1 == k) return gerr("with glc this returns the old value, so it has a destination too");
    if (atom && n == k + 1) return gerr("this only has a destination with glc");
    mi->num_defs = (uint8_t)rtn;
    if (!bind(mi, sig, o, n, v) || !rangk(fmt, m->off)) return 0;
    for (uint32_t i = 0; i < k; i++)
        if (mi->operands[i].kind != MOP_NONE) mi->operands[q++] = mi->operands[i];
    mi->num_uses = (uint8_t)(q - mi->num_defs);
    offp(mi, m->off);
    if (m->glc) mi->flags |= AMD_FLAG_GLC;
    return push(mi);
}

static int gwait(minst_t *mi)
{
    amd_wait_t top = amd_wmax(G.A->target), w = top;
    const char *s;
    int64_t v = 0;

    sp();
    if (*G.p >= '0' && *G.p <= '9') {
        if (!whole(0, 65535, &v)) return 0;
        offp(mi, v);
        return eol() && push(mi);
    }
    KA_GUARD(g, 4);
    while (g--) {
        uint32_t n = word(&s);
        uint8_t *c = is(s, n, "vmcnt") ? &w.vm : is(s, n, "lgkmcnt") ? &w.lg
                   : is(s, n, "expcnt") ? &w.ex : NULL;
        uint8_t  t = c == &w.vm ? top.vm : c == &w.lg ? top.lg : top.ex;
        if (n == 0 && *G.p == '\0' && g < 3) break;
        if (c == NULL || !lit('(')) return gerr("expected vmcnt(N), lgkmcnt(N) or expcnt(N)");
        if (!whole(0, t, &v)) return 0;
        if (!lit(')')) return gerr("expected ')' after the count");
        *c = (uint8_t)v;
    }
    offp(mi, amd_wput(G.A->target, w));
    return eol() && push(mi);
}

static int gsopp(minst_t *mi)
{
    const char *s;
    uint32_t n, y;
    int64_t v = 0;

    if (mi->op == AMD_S_WAITCNT) return gwait(mi);
    if (mi->op >= AMD_S_BRANCH && mi->op <= AMD_S_CBRANCH_EXECNZ) {
        if (!uname(&s, &n) || !eol()) return gerr("a branch names its label");
        y = ysym(s, n);
        if (y == 0) return 0;
        mi->operands[0].kind = MOP_LABEL;
        mi->operands[0].imm = (int32_t)y;
        mi->num_uses = 1;
        return push(mi);
    }
    sp();
    if (*G.p == '\0') {
        if (mi->op != AMD_S_ENDPGM && mi->op != AMD_S_BARRIER) return gerr("this takes a number");
        return push(mi);
    }
    if (mi->op == AMD_S_BARRIER) return eol();
    if (!whole(0, 65535, &v) || !eol()) return 0;
    if (mi->op >= AMD_S_WAIT_LOADCNT && mi->op <= AMD_S_WAIT_KMCNT) mi->flags = (uint16_t)v;
    else offp(mi, v);
    return push(mi);
}

static const char *sigof(uint16_t op, uint8_t fmt, int e64)
{
    switch (fmt) {
    case AMD_FMT_SOP2: return "dss";
    case AMD_FMT_SOPC: return "ss";
    case AMD_FMT_SOP1:
        return op == AMD_S_GETPC_B64 ? "d"
             : op == AMD_S_SETPC_B64 || op == AMD_S_BARRIER_SIGNAL ? "s" : "ds";
    case AMD_FMT_SMEM: return "bbi";
    case AMD_FMT_VOP1: return op == AMD_V_READFIRSTLANE_B32 ? "bx" : "vx";
    case AMD_FMT_VOP2:
        if (op == AMD_V_CNDMASK_B32) return e64 ? "vxxm" : "vxvc";
        return e64 ? "vxx" : "vxv";
    case AMD_FMT_VOPC: return e64 ? "mxx" : "xv";
    case AMD_FMT_VOP3:
        if (amd_dscl(op)) return "vmxxx";
        if (op >= AMD_V_ADD_F64 && op <= AMD_V_LDEXP_F64) return "vxx";
        return op == AMD_V_MUL_LO_U32 || op == AMD_V_MUL_HI_U32 || op == AMD_V_BCNT_U32_B32
             ? "vxx" : "vxxx";
    case AMD_FMT_VOP3P_MAI: return "vxxx";
    case AMD_FMT_DS:
        return op == AMD_DS_READ_B32 || op == AMD_DS_SWIZZLE_B32 || op == AMD_DS_WRITE_B32
            || (op >= AMD_DS_READ_U8 && op <= AMD_DS_WRITE_B16)
             ? "vv" : "vvv";
    default: return "";
    }
}

static int isvcc(const yopn_t *o) { return o->k == T_SPEC && o->imm == AMD_SPEC_VCC; }

static int wide(const minst_t *mi, uint8_t fmt, int suf, yopn_t *o, uint32_t *n)
{
    int cnd = mi->op == AMD_V_CNDMASK_B32;

    if (suf == X_E64) {
        if (fmt == AMD_FMT_VOPC && *n == 2) {
            memmove(o + 1, o, 2 * sizeof *o);
            memset(o, 0, sizeof *o);
            o->k = T_SPEC;
            o->imm = AMD_SPEC_VCC;
            *n = 3;
        }
        return 1;
    }
    if (suf == X_E32) return 0;
    if (fmt == AMD_FMT_VOP2 && *n == 3 && (o[1].mod | o[2].mod) != 0 && amd_fmod(mi->op)) return 1;
    if (fmt == AMD_FMT_VOP2 && *n == (cnd ? 4u : 3u)) return o[2].k != T_V || (cnd && !isvcc(&o[3]));
    if (fmt == AMD_FMT_VOPC && *n == 3) return !isvcc(&o[0]) || o[2].k != T_V;
    return 0;
}

static int gvop(minst_t *mi, uint8_t fmt, int suf, yopn_t *o, uint32_t n)
{
    uint8_t w[MINST_MAX_OPS], m = G.A->target <= AMD_TARGET_GFX942 ? 2 : 1;
    const amd_mfma_t *sh = amd_mfsh(mi->op);
    int e64 = wide(mi, fmt, suf, o, &n);

    if (fmt == AMD_FMT_VOPC && !e64 && n == 3) {
        if (!isvcc(o)) return gerr("operand 1 should be vcc in the 32-bit form");
        if (!fitw(o, 1, m)) return 0;
        memmove(o, o + 1, 2 * sizeof *o);
        n = 2;
    }
    mi->num_defs = fmt != AMD_FMT_VOPC || e64;
    if (amd_dscl(mi->op)) mi->num_defs = 2;
    for (uint32_t i = 0; i < MINST_MAX_OPS; i++) {
        w[i] = amd_opw(G.A, mi, i);
        if (sh != NULL) w[i] = i == 1 ? sh->wa : i == 2 ? sh->wb : sh->wd;
    }
    if (fmt == AMD_FMT_VOPC && e64) w[0] = m;
    if (e64) mi->flags |= AMD_FLAG_E64;
    return bind(mi, sigof(mi->op, fmt, e64), o, n, w) && push(mi);
}

static int ghalf(const minst_t *mi, const yopn_t *o, uint32_t n)
{
    amd_module_t *A = G.A;
    minst_t *b = A->num_minsts > 0 ? &A->minsts[A->num_minsts - 1] : NULL;
    int ok = n == 3 && o[0].k == T_S && o[1].k == T_S && o[0].n == 1 && o[1].n == 1
          && o[0].reg == o[1].reg && o[2].k == T_SYM;

    if (G.half != 0) {
        if (!ok || mi->op != AMD_S_ADDC_U32 || o[2].rel != R_HI || o[2].sym != G.half
            || o[0].reg != G.hreg + 1)
            return gerr("expected s_addc_u32 s%u, s%u, %s@rel32@hi+12 here", (unsigned)G.hreg + 1,
                        (unsigned)G.hreg + 1, ynam(G.half));
        b->op = AMD_GADDR;
        b->num_uses = 1;
        b->operands[1].kind = MOP_GSYM;
        b->operands[1].imm = (int32_t)G.half;
        G.half = 0;
        G.fo += 16;
        G.tot += 16;
        return 1;
    }
    if (b == NULL || G.p2 >= 0 || b->op != AMD_S_GETPC_B64 || !ok || mi->op != AMD_S_ADD_U32
        || o[2].rel != R_LO || o[0].reg != b->operands[0].reg_num
        || A->mblocks[A->num_mblocks - 1].num_insts == 0)
        return gerr("an address is written s_getpc_b64 s[2:3], then s_add_u32 s2, s2, name@rel32@lo+4,"
                    " then s_addc_u32 s3, s3, name@rel32@hi+12");
    G.half = o[2].sym;
    G.hreg = o[0].reg;
    return 1;
}

static int noop(const char *s, uint32_t n)
{
    amd_module_t *A = G.A;

    for (uint32_t g = 0; g < AMD_NGEN; g++)
        for (uint16_t i = 0; i < AMD_OP_COUNT; i++) {
            const char *e = amd_onam(g, i), *me = amd_enc_ent(A, i)->mnemonic;
            if (e == NULL || !is(s, n, e)) continue;
            if (me != NULL && amd_mfsh(i) == NULL)
                return gerr("%s is the name on a newer chip, on %s it is %s", e, A->chip_name, me);
            return gerr("%s has no %s", A->chip_name, e);
        }
    return gerr("'%.*s' is not an instruction", (int)(n > 60 ? 60 : n), s);
}

static uint16_t find(const char *s, uint32_t n)
{
    for (uint32_t g = amd_gen(G.A->target) + 1; g-- > 0;)
        for (uint16_t i = 0; i < AMD_OP_COUNT; i++) {
            const char *e = amd_onam(g, i);
            if (e == NULL || !is(s, n, e) || amd_enc_ent(G.A, i)->mnemonic == NULL) continue;
            if (amd_mfsh(i) != NULL && amd_mfop(amd_mfsh(i), (int)G.A->target) == MFMA_NONE) continue;
            return i;
        }
    return AMD_OP_COUNT;
}

static int gsufx(const char *s, uint32_t *n)
{
    if (*n < 5 || (memcmp(s + *n - 4, "_e32", 4) != 0 && memcmp(s + *n - 4, "_e64", 4) != 0))
        return X_NONE;
    *n -= 4;
    return s[*n + 2] == '3' ? X_E32 : X_E64;
}

static int ginst(const char *s, uint32_t n)
{
    int suf = gsufx(s, &n);
    yopn_t o[OPNS];
    uint8_t fmt, w[MINST_MAX_OPS];
    minst_t mi;
    ymod_t m;
    uint32_t no = 0;

    memset(o, 0, sizeof o);
    memset(&mi, 0, sizeof mi);
    mi.op = find(s, n);
    if (mi.op >= AMD_OP_COUNT) return noop(s, n);
    fmt = amd_enc_ent(G.A, mi.op)->fmt;
    if (suf != X_NONE && fmt != AMD_FMT_VOP1 && fmt != AMD_FMT_VOP2 && fmt != AMD_FMT_VOPC
        && !(fmt == AMD_FMT_VOP3 && suf == X_E64))
        return gerr("%.*s has no %s form", (int)n, s, suf == X_E32 ? "_e32" : "_e64");
    if (fmt == AMD_FMT_SOPP) return G.half ? ghalf(&mi, o, 0) : gsopp(&mi);
    if (!opers(o, &no, &m)) return 0;
    if (fmt == AMD_FMT_FLAT || fmt == AMD_FMT_FLAT_GBL || fmt == AMD_FMT_FLAT_SCR)
        return G.half ? ghalf(&mi, o, 0) : gflat(&mi, fmt, o, no, &m);
    if (m.glc) return gerr("this does not take that modifier");
    if (m.has && fmt == AMD_FMT_SMEM && no == 2) {
        memset(&o[no], 0, sizeof o[no]);
        o[no].k = T_IMM;
        o[no++].imm = (int32_t)m.off;
    } else if (m.has && fmt != AMD_FMT_DS) {
        return gerr("this does not take an offset");
    }
    if (G.half || (no == 3 && o[2].k == T_SYM)) return ghalf(&mi, o, no);
    if (fmt == AMD_FMT_VOP1 || fmt == AMD_FMT_VOP2 || fmt == AMD_FMT_VOPC || fmt == AMD_FMT_VOP3
        || fmt == AMD_FMT_VOP3P_MAI)
        return gvop(&mi, fmt, suf, o, no);
    for (uint32_t i = 0; i < MINST_MAX_OPS; i++) w[i] = amd_opw(G.A, &mi, i);
    mi.num_defs = fmt != AMD_FMT_SOPC && mi.op != AMD_S_SETPC_B64
               && mi.op != AMD_S_BARRIER_SIGNAL && mi.op != AMD_DS_WRITE_B32
               && mi.op != AMD_DS_WRITE_B8 && mi.op != AMD_DS_WRITE_B16;
    if (!bind(&mi, sigof(mi.op, fmt, 0), o, no, w)) return 0;
    if (fmt == AMD_FMT_SMEM && !rangk(fmt, mi.operands[2].imm)) return 0;
    if (fmt == AMD_FMT_DS) {
        if (!rangk(fmt, m.off)) return 0;
        offp(&mi, m.off);
    }
    return push(&mi);
}

static int insig(uint8_t fmt, const char **sig, uint32_t *top)
{
    amd_target_t t = G.A->target;
    int g9 = t <= AMD_TARGET_GFX942;

    *top = 0xFF;
    switch (fmt) {
    case AMD_FMT_SOP1: *sig = "ds"; return 1;
    case AMD_FMT_SOP2: *sig = "dss"; *top = 0x5F; return 1;
    case AMD_FMT_SOPC: *sig = "ss"; *top = 0x7F; return 1;
    case AMD_FMT_SOPK: *sig = "di"; *top = 0x1C; return 1;
    case AMD_FMT_SOPP: *sig = "i"; *top = 0x7F; return 1;
    case AMD_FMT_SMEM: *sig = "bbi"; if (t >= AMD_TARGET_GFX1200) *top = 0x3F; return 1;
    case AMD_FMT_VOP1: *sig = "rx"; return 1;
    case AMD_FMT_VOP2: *sig = "vxv"; *top = 0x3D; return 1;
    case AMD_FMT_VOPC: *sig = "xv"; return 1;
    case AMD_FMT_VOP3: *sig = "rxxx"; *top = g9 ? 0x37F : 0x3FF; return 1;
    case AMD_FMT_VOP3P_MAI: *sig = "vxxx"; *top = 0x7F; return g9;
    case AMD_FMT_DS: *sig = "vvv"; return 1;
    case AMD_FMT_FLAT: *sig = "vavo"; *top = 0x7F; return g9;
    case AMD_FMT_FLAT_GBL: case AMD_FMT_FLAT_SCR:
        *sig = "vavo";
        if (t <= AMD_TARGET_GFX1030) *top = 0x7F;
        return 1;
    default: return 0;
    }
}

static int gspl(uint8_t fmt, minst_t *mi, const ymod_t *m)
{
    int flat = fmt == AMD_FMT_FLAT || fmt == AMD_FMT_FLAT_GBL || fmt == AMD_FMT_FLAT_SCR;

    if (m->glc && !flat) return gerr("this format does not take that modifier");
    if (m->has && !flat && fmt != AMD_FMT_DS) return gerr("this format does not take an offset");
    if (fmt == AMD_FMT_SMEM && mi->operands[1].reg_num % 2 != 0)
        return gerr("operand 2 is the first of a pair, so it has to be even");
    if (fmt == AMD_FMT_SMEM && !rangk(fmt, mi->operands[2].imm)) return 0;
    if (fmt == AMD_FMT_SOPP && ((uint32_t)mi->operands[0].imm >> 16) != 0)
        return gerr("operand 1 has 16 bits, from 0 to 65535");
    if (fmt == AMD_FMT_SOPK && (mi->operands[1].imm < -32768 || mi->operands[1].imm > 65535))
        return gerr("operand 2 has 16 bits, from -32768 to 65535");
    if (!flat && fmt != AMD_FMT_DS) return 1;
    if (!rangk(fmt, m->off)) return 0;
    offp(mi, m->off);
    if (m->glc) mi->flags |= AMD_FLAG_GLC;
    return 1;
}

static int ginsn(void)
{
    static const uint8_t w[MINST_MAX_OPS] = { 1, 1, 1, 1, 1, 1 };
    const char *s, *sig = "";
    uint32_t n = word(&s), top = 0, no = 0;
    uint8_t fmt = 0;
    yopn_t o[OPNS];
    int64_t op = 0;
    minst_t mi;
    ymod_t m;

    while (fmt < AMD_FMT_COUNT && (amd_fmtn[fmt] == NULL || !is(s, n, amd_fmtn[fmt]))) fmt++;
    if (!insig(fmt, &sig, &top))
        return gerr("'%.*s' is not an instruction format on %s", (int)(n > 40 ? 40 : n), s,
                    G.A->chip_name);
    if (!whole(0, top, &op)) return 0;
    if (!lit(',')) return gerr("expected ',' after the opcode");
    if (!opers(o, &no, &m)) return 0;
    memset(&mi, 0, sizeof mi);
    mi.op = AMD_INSN;
    mi.num_defs = sig[0] == 'd' || sig[0] == 'v' || sig[0] == 'r' || sig[0] == 'b';
    if (!bind(&mi, sig, o, no, w) || !gspl(fmt, &mi, &m)) return 0;
    mi.operands[MINST_MAX_OPS - 1].nreg = fmt;
    mi.operands[MINST_MAX_OPS - 1].reg_num = (uint16_t)op;
    return push(&mi);
}

static int nblk(void)
{
    amd_module_t *A = G.A;
    mfunc_t *F = &A->mfuncs[A->num_mfuncs - 1];

    if (A->num_mblocks >= AMD_MAX_MBLOCKS || F->num_blocks == 0xFFFF)
        return gerr("the file has too many labels");
    memset(&A->mblocks[A->num_mblocks], 0, sizeof(mblock_t));
    A->mblocks[A->num_mblocks].first_inst = A->num_minsts;
    G.boff[A->num_mblocks] = G.fo;
    A->num_mblocks++;
    F->num_blocks++;
    return 1;
}

static int nfun(uint32_t y)
{
    amd_module_t *A = G.A;
    mfunc_t *F = &A->mfuncs[A->num_mfuncs];
    int cd = A->target <= AMD_TARGET_GFX942;

    if (A->num_mfuncs >= AMD_MAX_MFUNCS) return gerr("the file has too many routines");
    if (G.p2 > 8) return gerr("a routine is aligned by at most .p2align 8");
    if (G.open && A->mblocks[A->num_mblocks - 1].first_inst == A->num_minsts && G.fo == 0)
        return gerr("the routine above %s has no instructions", ynam(y));
    memset(F, 0, sizeof *F);
    F->name        = G.sym[y].name;
    F->first_block = A->num_mblocks;
    F->exec_w      = (uint8_t)cd;
    F->sgp_min     = cd ? 2 : 0;
    F->wavefront_size = (uint16_t)amd_get_wave_size(A->target);
    F->p2al        = (uint8_t)(G.p2 > 2 ? G.p2 : 2);
    G.sym[y].kind  = Y_FUNC;
    G.sym[y].ix    = A->num_mfuncs++;
    G.p2 = -1;
    G.open = 1;
    G.fo = 0;
    G.tot += 256;
    G.nmb += 2 * G.sym[y].len + 5;
    return nblk();
}

static int ndat(uint32_t y)
{
    amd_module_t *A = G.A;
    amd_glit_t *g = &A->glit[A->nglit];
    uint32_t al = 1u << (G.p2 > 0 ? G.p2 : 0), skip = 0;
    char pre[32];
    int k = snprintf(pre, sizeof pre, ".Lgs%u", (unsigned)A->nglit);

    if (A->nglit >= AMD_MAX_GLIT) return gerr("the file has too much read-only data");
    if (G.p2 > 3) return gerr("read-only data is aligned by at most .p2align 3");
    if (k > 0 && G.sym[y].len > (uint32_t)k && strncmp(ynam(y), pre, (size_t)k) == 0) skip = (uint32_t)k;
    A->gdlen = (A->gdlen + al - 1) & ~(al - 1);
    if (A->gdlen > AMD_GDAT_SIZE) return gerr("the file has too much read-only data");
    g->gi  = G.sym[y].name + skip;
    g->off = A->gdlen;
    g->len = 0;
    G.sym[y].kind = Y_DATA;
    G.sym[y].ix   = A->nglit++;
    G.p2 = -1;
    G.nmb += G.sym[y].len + 1;
    return 1;
}

static int label(const char *s, uint32_t n)
{
    uint32_t y;

    if (!amd_nmok(s, n)) return gerr("'%.*s' cannot be a label", (int)(n > 40 ? 40 : n), s);
    y = ysym(s, n);
    if (y == 0) return 0;
    if (G.half) return ghalf(&G.A->minsts[0], NULL, 0);
    if (G.sym[y].kind != Y_NONE)
        return gerr("%s is already a label, on line %u", ynam(y), (unsigned)G.sym[y].line);
    G.sym[y].line = G.ln;
    if (G.rod) return ndat(y);
    if (G.sym[y].decl || (!G.open && strncmp(ynam(y), ".L", 2) != 0)) return nfun(y);
    if (!G.open) return gerr("%s is a label inside a routine, and no routine is open", ynam(y));
    if (G.p2 >= 0) return gerr(".p2align goes in front of a routine or data, not inside one");
    G.sym[y].kind = Y_LAB;
    G.sym[y].fn = G.A->num_mfuncs - 1;
    G.sym[y].ix = G.A->num_mblocks;
    return nblk();
}

static int kget(const char *s, uint32_t n, uint32_t *k)
{
    uint32_t y = ysym(s, n);

    if (y == 0) return 0;
    for (*k = 0; *k < G.nk; (*k)++)
        if (G.k[*k].sym == y) return 1;
    if (G.nk >= AMD_MAX_ELFK) return gerr("one object holds at most %d kernels", AMD_MAX_ELFK);
    memset(&G.k[G.nk], 0, sizeof G.k[0]);
    G.k[G.nk++].sym = y;
    return 1;
}

static int kopen(void)
{
    const char *s;
    uint32_t n;

    if (!uname(&s, &n) || !eol() || !kget(s, n, &G.ck)) return 0;
    if (G.k[G.ck].dln != 0)
        return gerr("%.*s already has a descriptor, on line %u", (int)n, s, (unsigned)G.k[G.ck].dln);
    G.k[G.ck].dln = G.ln;
    G.k[G.ck].fscr = 1;
    amd_kdini(G.A->target, &G.A->kds[G.ck]);
    G.blk = B_DESC;
    G.p2 = -1;
    return 1;
}

static int kfld(const char *s, uint32_t n)
{
    amd_kernel_descriptor_t *kd = &G.A->kds[G.ck];
    yker_t *K = &G.k[G.ck];
    amd_target_t t = G.A->target;
    uint32_t i = 0, hit = amd_nkdf;
    int64_t v = 0, hi;

    for (; i < amd_nkdf; i++) {
        if (n < 8 || !is(s + 8, n - 8, amd_kdf[i].name)) continue;
        hit = i;
        if (amd_kdhas(t, i)) break;
    }
    if (hit == amd_nkdf) return gerr("'%.*s' is not a descriptor field", (int)(n > 60 ? 60 : n), s);
    if (i == amd_nkdf) return gerr("%s has no %.*s", G.A->chip_name, (int)n, s);
    if ((K->seen >> i) & 1u) return gerr("%.*s is given twice", (int)n, s);
    K->seen |= (uint64_t)1 << i;
    hi = amd_kdf[i].wid >= 32 ? 0xFFFFFFFF : ((int64_t)1 << amd_kdf[i].wid) - 1;
    if (amd_kdf[i].kind == KF_VGPR) hi = 512;
    if (amd_kdf[i].kind == KF_SGPR) hi = 122;
    if (amd_kdf[i].kind == KF_ACC)  hi = 256;
    if (!whole(0, hi, &v) || !eol()) return 0;
    switch (amd_kdf[i].kind) {
    case KF_VGPR: K->nv = (uint32_t)v; return 1;
    case KF_SGPR: K->ns = (uint32_t)v; return 1;
    case KF_FSCR: K->fscr = (uint8_t)v; return 1;
    case KF_VCC:  return 1;
    case KF_XNAK:
        return v == (t <= AMD_TARGET_GFX1010) || gerr("on %s this is always %d", G.A->chip_name,
                                                      t <= AMD_TARGET_GFX1010);
    case KF_ACC:
        if (v < 4 || v % 4 != 0) return gerr("the offset is a multiple of 4, from 4 to 256");
        v = v / 4 - 1;
        break;
    default: break;
    }
    amd_kdset(kd, i, (uint32_t)v);
    return 1;
}

static int kshut(void)
{
    amd_kernel_descriptor_t *kd = &G.A->kds[G.ck];
    const yker_t *K = &G.k[G.ck];
    uint32_t p = kd->kernel_code_properties, use, uc = amd_nkdf;

    for (uint32_t i = 0; i < amd_nkdf; i++) {
        int kind = amd_kdf[i].kind;
        if (strcmp(amd_kdf[i].name, "user_sgpr_count") == 0) uc = i;
        if (!amd_kdhas(G.A->target, i) || ((K->seen >> i) & 1u)) continue;
        if (kind == KF_VGPR || kind == KF_SGPR || kind == KF_ACC)
            return gerr("the descriptor of %s has no .amdhsa_%s", ynam(K->sym), amd_kdf[i].name);
    }
    use = (p & 1u) * 4 + ((p >> 1) & 1u) * 2 + ((p >> 2) & 1u) * 2 + ((p >> 3) & 1u) * 2
        + ((p >> 4) & 1u) * 2 + ((p >> 5) & 1u) * 2 + ((p >> 6) & 1u) + (kd->kernarg_preload & 0x7Fu);
    if (uc < amd_nkdf && ((K->seen >> uc) & 1u) == 0) {
        if (use > 31) return gerr("the descriptor asks for %u user SGPRs, 31 is the most", (unsigned)use);
        amd_kdset(kd, uc, use);
    } else if (uc < amd_nkdf && amd_kdget(kd, uc) < use) {
        return gerr("the fields above use %u user SGPRs, more than .amdhsa_user_sgpr_count", (unsigned)use);
    }
    G.blk = B_NONE;
    return eol();
}

static int aopen(void)
{
    const char *s;
    uint32_t n;

    if (!uname(&s, &n) || !eol() || !kget(s, n, &G.ck)) return 0;
    if (G.k[G.ck].aln != 0)
        return gerr("%.*s already has its arguments, on line %u", (int)n, s, (unsigned)G.k[G.ck].aln);
    G.k[G.ck].aln  = G.ln;
    G.k[G.ck].arg0 = G.A->nkarg;
    G.blk = B_ARGS;
    return 1;
}

static int karg(void)
{
    amd_karg_t *a = &G.A->kargs[G.A->nkarg];
    int off = 0, size = 0;
    const char *s;

    if (G.A->nkarg >= AMD_MAX_KARG) return gerr("the file has too many kernel arguments");
    memset(a, 0, sizeof *a);
    KA_GUARD(g, 5);
    while (g--) {
        uint32_t n = word(&s);
        int64_t v = 0;
        const char *key = s;
        if (n == 0) break;
        if (!lit(':')) return gerr("expected ':' after '%.*s'", (int)(n > 40 ? 40 : n), s);
        if (is(key, n, "offset") && !off) {
            if (!whole(0, 0xFFFFFFFF, &v)) return 0;
            a->off = (uint32_t)v;
            off = 1;
        } else if (is(key, n, "size") && !size) {
            if (!whole(0, 0xFFFFFFFF, &v)) return 0;
            a->size = (uint32_t)v;
            size = 1;
        } else if (is(key, n, "kind") && a->kind == NULL) {
            n = word(&s);
            a->kind = amd_pick(amd_kinds, s, n);
            if (a->kind == NULL) return gerr("'%.*s' is not a kind of argument", (int)(n > 40 ? 40 : n), s);
        } else if (is(key, n, "space") && a->space == NULL) {
            n = word(&s);
            a->space = amd_pick(amd_spcs, s, n);
            if (a->space == NULL) return gerr("'%.*s' is not an address space", (int)(n > 40 ? 40 : n), s);
        } else {
            return gerr("expected offset, size, kind and space, once each, found '%.*s'",
                        (int)(n > 40 ? 40 : n), key);
        }
    }
    if (!off || !size || a->kind == NULL) return gerr("an argument needs its offset, size and kind");
    G.A->nkarg++;
    G.k[G.ck].narg++;
    return eol();
}

static int gtarg(void)
{
    static const char pre[] = "\"amdgcn-amd-amdhsa--";
    char chip[12];
    const char *s;
    uint32_t n;

    if (G.tgt) return gerr("the target is given twice");
    sp();
    if (strncmp(G.p, pre, sizeof pre - 1) != 0) return gerr("expected %sgfx1100\" or another chip", pre);
    G.p += sizeof pre - 1;
    n = word(&s);
    if (*G.p != '"') return gerr("expected a chip and a closing quote, found '%.40s'", s);
    G.p++;
    if (n >= sizeof chip) return gerr("Booth has no encodings for %.*s", (int)(n > 40 ? 40 : n), s);
    memcpy(chip, s, n);
    chip[n] = '\0';
    if (!amd_tnam(G.A, chip)) return gerr("Booth has no encodings for '%s'", chip);
    G.tgt = 1;
    return eol();
}

static int gsect(void)
{
    const char *s;
    uint32_t n = word(&s);
    int rod = is(s, n, ".rodata");

    if (!rod && !is(s, n, ".text"))
        return gerr("the sections are .text and .rodata, found '%.*s'", (int)(n > 40 ? 40 : n), s);
    if (*G.p != '\0' && strcmp(G.p, rod ? ",\"a\",@progbits" : ",\"ax\",@progbits") != 0)
        return gerr("expected .section .rodata,\"a\",@progbits, found '%.40s'", G.p);
    G.rod = rod;
    G.p2 = -1;
    return 1;
}

static int gdata(uint32_t w)
{
    amd_module_t *A = G.A;
    int64_t v = 0;

    if (G.rod && A->nglit == 0) return gerr("data needs a label first");
    if (G.rod && G.p2 >= 0) return gerr(".p2align goes in front of a label");
    if (!G.rod && w != 4) return gerr("code is written in words, with .long");
    do {
        minst_t mi;
        if (!whole(w == 4 ? -2147483647 - 1 : -128, w == 4 ? 0xFFFFFFFF : 255, &v)) return 0;
        if (G.rod) {
            if (A->gdlen + w > AMD_GDAT_SIZE) return gerr("the file has too much read-only data");
            for (uint32_t i = 0; i < w; i++) A->gdat[A->gdlen++] = (uint8_t)((uint64_t)v >> (8 * i));
            A->glit[A->nglit - 1].len += w;
            continue;
        }
        memset(&mi, 0, sizeof mi);
        mi.op = AMD_RAW;
        mi.num_uses = 1;
        mi.operands[0].kind = MOP_IMM;
        mi.operands[0].imm = (int32_t)(uint32_t)v;
        if (!push(&mi)) return 0;
    } while (lit(','));
    return eol();
}

static int gtype(void)
{
    const char *s, *t;
    uint32_t n, m;

    if (!uname(&s, &n)) return 0;
    if (!lit(',') || !lit('@')) return gerr("expected %.*s,@function", (int)n, s);
    m = word(&t);
    if (!is(t, m, "function") && !is(t, m, "object"))
        return gerr("a symbol is @function or @object, found '@%.*s'", (int)(m > 40 ? 40 : m), t);
    return eol();
}

static int gdir(const char *s, uint32_t n)
{
    int64_t v = 0;
    uint32_t m;

    if (is(s, n, ".amdgcn_target")) return gtarg();
    if (!G.tgt) return gerr("expected .amdgcn_target before anything else");
    if (G.half) return ghalf(&G.A->minsts[0], NULL, 0);
    if (is(s, n, ".text")) { G.rod = 0; G.p2 = -1; return eol(); }
    if (is(s, n, ".section")) return gsect();
    if (is(s, n, ".globl") || is(s, n, ".global")) return uname(&s, &m) && eol();
    if (is(s, n, ".type")) return gtype();
    if (is(s, n, ".p2align")) {
        if (!whole(0, 8, &v)) return 0;
        G.p2 = (int)v;
        return eol();
    }
    if (is(s, n, ".long")) return gdata(4);
    if (is(s, n, ".byte")) return gdata(1);
    if (is(s, n, ".insn")) return ginsn();
    if (is(s, n, ".amdhsa_kernel")) return kopen();
    if (is(s, n, ".k_args")) return aopen();
    return gerr("'%.*s' is not a directive", (int)(n > 60 ? 60 : n), s);
}

static int stmt(void)
{
    const char *s;
    uint32_t n;

    for (int i = 0; i < 2; i++) {
        sp();
        if (*G.p == '\0') return 1;
        n = word(&s);
        if (n == 0) return gerr("expected an instruction, a label or a directive, found '%.40s'", G.p);
        if (G.blk == B_DESC) {
            if (is(s, n, ".end_amdhsa_kernel")) return kshut();
            if (n > 8 && memcmp(s, ".amdhsa_", 8) == 0) return kfld(s, n);
            return gerr("expected .end_amdhsa_kernel, found '%.*s'", (int)(n > 40 ? 40 : n), s);
        }
        if (G.blk == B_ARGS) {
            if (is(s, n, ".k_end")) { G.blk = B_NONE; return eol(); }
            return is(s, n, ".k_arg") ? karg()
                 : gerr("expected .k_arg or .k_end, found '%.*s'", (int)(n > 40 ? 40 : n), s);
        }
        if (*G.p != ':') break;
        if (!G.tgt) return gerr("expected .amdgcn_target before anything else");
        G.p++;
        if (!label(s, n)) return 0;
    }
    if (s[0] == '.') return gdir(s, n);
    if (!G.tgt) return gerr("expected .amdgcn_target before anything else");
    return ginst(s, n);
}

static int decls(void)
{
    const char *s;
    uint32_t n, y;

    KA_GUARD(g, LINES);
    while (g-- && rline()) {
        int fn;
        n = word(&s);
        fn = is(s, n, ".globl") || is(s, n, ".global") || is(s, n, ".amdhsa_kernel");
        if (!fn && !is(s, n, ".type")) continue;
        n = word(&s);
        if (!amd_nmok(s, n)) continue;
        if (!fn && (!lit(',') || !lit('@') || strcmp(G.p, "function") != 0)) continue;
        y = ysym(s, n);
        if (y == 0) return 0;
        G.sym[y].decl = 1;
    }
    G.ln = 0;
    return !G.bad && fseek(G.f, 0, SEEK_SET) == 0;
}

static int fixup(void)
{
    amd_module_t *A = G.A;
    uint32_t fi = 0;

    for (uint32_t i = 0; i < A->num_minsts; i++) {
        moperand_t *o = &A->minsts[i].operands[A->minsts[i].op == AMD_GADDR ? 1 : 0];
        const ysym_t *y;
        int64_t d;

        if (o->kind != MOP_LABEL && o->kind != MOP_GSYM) continue;
        G.ln = G.line[i];
        y = &G.sym[(uint32_t)o->imm];
        if (y->kind == Y_NONE) return gerr("there is no %s here", ynam((uint32_t)o->imm));
        if (o->kind == MOP_GSYM) {
            if (y->kind == Y_LAB) return gerr("%s is inside a routine, an address names data or a routine",
                                              ynam((uint32_t)o->imm));
            o->reg_num = (uint16_t)(y->ix + (y->kind == Y_FUNC ? AMD_MAX_GLIT : 0));
            continue;
        }
        while (fi + 1 < A->num_mfuncs
               && A->mblocks[A->mfuncs[fi + 1].first_block].first_inst <= i) fi++;
        if (y->kind == Y_DATA || (y->kind == Y_FUNC ? y->ix : y->fn) != fi)
            return gerr("%s is not in this routine, and a branch stays inside its own",
                        ynam((uint32_t)o->imm));
        o->imm = (int32_t)(y->kind == Y_FUNC ? A->mfuncs[fi].first_block : y->ix);
        d = ((int64_t)G.boff[o->imm] - (int64_t)G.off[i] - 4) / 4;
        if (d < -32768 || d > 32767) return gerr("the label is too far away for a branch");
    }
    return 1;
}

static int kerns(void)
{
    amd_module_t *A = G.A;

    for (uint32_t i = 0; i < G.nk; i++) {
        const yker_t *K = &G.k[i];
        const ysym_t *y = &G.sym[K->sym];
        mfunc_t *F;

        G.ln = K->dln ? K->dln : K->aln;
        if (K->dln == 0) return gerr("%s has arguments and no descriptor, only a kernel takes them",
                                     ynam(K->sym));
        if (y->kind != Y_FUNC) return gerr("there is no routine called %s", ynam(K->sym));
        F = &A->mfuncs[y->ix];
        F->is_kernel = 1;
        F->kdix      = (uint16_t)(i + 1);
        F->num_vgprs = (uint16_t)K->nv;
        F->num_sgprs = (uint16_t)K->ns;
        F->imp_sgp   = !F->exec_w ? 0 : K->fscr || A->target == AMD_TARGET_GFX942 ? 6 : 4;
        F->karg0     = K->arg0;
        F->nkarg     = K->narg;
        if (K->nv > 512) return gerr("%s asks for more VGPRs than a kernel has", ynam(K->sym));
        amd_kdreg(F, &A->kds[i]);
    }
    return 1;
}

static int gtail(void)
{
    amd_module_t *A = G.A;

    if (G.bad) return 0;
    if (!G.tgt) return gerr("expected .amdgcn_target before anything else");
    if (G.blk == B_DESC) return gerr("the file ends before .end_amdhsa_kernel");
    if (G.blk == B_ARGS) return gerr("the file ends before .k_end");
    if (G.half) return ghalf(&A->minsts[0], NULL, 0);
    if (A->num_mfuncs > 0 && G.fo == 0) return gerr("the last routine has no instructions");
    if (G.tot > AMD_CODE_SIZE) return gerr("the code is larger than this can hold");
    if (G.nmb >= NAMES) return gerr("the names come to more than %u characters", (unsigned)NAMES);
    return fixup() && kerns();
}

int amd_asm(amd_module_t *A, const char *src, const char *out)
{
    memset(&G, 0, sizeof G);
    G.A = A;
    G.path = src;
    G.p2 = -1;
    G.f = fopen(src, "rb");
    if (G.f == NULL) {
        fprintf(stderr, "kath asm: cannot open %s\n", src);
        return 1;
    }
    if (decls()) {
        KA_GUARD(g, LINES);
        while (g-- && rline() && stmt()) {}
    }
    fclose(G.f);
    if (!gtail()) return 1;
    A->code_len = 0;
    A->ngfix = 0;
    A->enc_err = 0;
    return amdgpu_emit_elf(A, out) == BC_OK ? 0 : 1;
}

int amd_rtn(amd_module_t *L, const amd_module_t *A, const char *name)
{
    uint32_t r = 0;

    while (r < amd_nrtn && strcmp(amd_rtns[r].name, name) != 0) r++;
    if (r == amd_nrtn) return 0;
    memset(&G, 0, sizeof G);
    G.A = L;
    G.path = amd_rtns[r].name;
    G.txt = amd_rtns[r].text;
    G.p2 = -1;
    G.tgt = 1;
    L->target = A->target;
    L->elf_mach = A->elf_mach;
    memcpy(L->chip_name, A->chip_name, sizeof L->chip_name);
    KA_GUARD(g, LINES);
    while (g-- && rline() && stmt()) {}
    return gtail();
}
