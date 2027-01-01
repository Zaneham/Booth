/* tcse.c -- CSE and jump threading (#196). */

#include "tharns.h"
#include <stdarg.h>
#include <stdint.h>

static char obuf[TH_BUFSZ];

static int count(const char *hay, const char *needle)
{
    int n = 0;
    for (const char *p = strstr(hay, needle); p != NULL; p = strstr(p + 1, needle)) n++;
    return n;
}

static const char *wsrc(const char *name, const char *src)
{
    static char path[256];
    snprintf(path, sizeof path, "build/%s", name);
    FILE *f = fopen(path, "w");
    if (!f) return NULL;
    fputs(src, f);
    fclose(f);
    return path;
}

static int bfmul(const char *ir, const char *label)
{
    const char *b = strstr(ir, label);
    if (b == NULL) return -1;
    const char *e = strstr(b, "\n\n");
    int n = 0;
    for (const char *p = strstr(b, "= fmul "); p != NULL && (e == NULL || p < e); p = strstr(p + 1, "= fmul "))
        n++;
    return n;
}

static void cse01(void)
{
    CHEQ(th_run(BC_BIN " --ir --cpu examples/mandel.cu -o build/cse01.o", obuf, TH_BUFSZ), 0);
    CHEQ(bfmul(obuf, "\nwhile.body:\n"), 2);
    CHEQ(th_run(BC_BIN " --ir --cpu -fno-cse examples/mandel.cu -o build/cse01.o", obuf, TH_BUFSZ), 0);
    CHEQ(bfmul(obuf, "\nwhile.body:\n"), 4);
    PASS();
}
TH_REG("cse", 1, "mandel works out x*x once a trip", cse01)

static void cse02(void)
{
    CHNE(wsrc("cse02.cu",
        "__global__ void k(int *o, int a, int b) {\n"
        "  int p = a * b + 7;\n"
        "  int q = a * b - 3;\n"
        "  if (a > 0) o[1] = a * b;\n"
        "  o[0] = p ^ q; }\n"), NULL);
    CHEQ(th_run(BC_BIN " --ir build/cse02.cu", obuf, TH_BUFSZ), 0);
    CHEQ(count(obuf, "= mul i32"), 1);
    PASS();
}
TH_REG("cse", 2, "same block and dominated copies go", cse02)

static void cse03(void)
{
    CHNE(wsrc("cse03.cu",
        "__global__ void k(int *o, int a, int b) {\n"
        "  if (a > b) o[0] = a * b + 1; else o[1] = a * b - 1; }\n"), NULL);
    CHEQ(th_run(BC_BIN " --ir build/cse03.cu", obuf, TH_BUFSZ), 0);
    CHEQ(count(obuf, "= mul i32"), 2);
    PASS();
}
TH_REG("cse", 3, "two sides of an if keep their own", cse03)

static void cse04(void)
{
    CHNE(wsrc("cse04.cu",
        "__global__ void k(int *o, int *p) {\n"
        "  int x = p[0]; p[0] = 5; int y = p[0]; o[0] = x + y; }\n"), NULL);
    CHEQ(th_run(BC_BIN " --ir build/cse04.cu", obuf, TH_BUFSZ), 0);
    CHEQ(count(obuf, "= load i32"), 2);
    PASS();
}
TH_REG("cse", 4, "a load across a store stays", cse04)

static void cse05(void)
{
    CHNE(wsrc("cse05.cu",
        "__global__ void k(int *o, float *f, int a, int b, float x, float y) {\n"
        "  o[0] = a * b; o[1] = b * a; f[0] = x * y; f[1] = y * x; }\n"), NULL);
    CHEQ(th_run(BC_BIN " --ir build/cse05.cu", obuf, TH_BUFSZ), 0);
    CHEQ(count(obuf, "= mul i32"), 1);
    CHEQ(count(obuf, "= fmul f32"), 2);
    PASS();
}
TH_REG("cse", 5, "int multiply commutes, float does not", cse05)

static const char *const AWK[] = {
    "tests/shared/kernels/packs.cu",
    "tests/shared/kernels/canonical.cu",
    "tests/shared/kernels/hcvt.cu",
    "tests/shared/kernels/notgpt.cu",
    "tests/shared/kernels/iss252.cu",
    "tests/shared/kernels/tinygrad_matmul.cu",
    "examples/mandel.cu",
};

static void cse06(void)
{
    char cmd[512];
    for (size_t k = 0; k < sizeof AWK / sizeof AWK[0]; k++) {
        snprintf(cmd, sizeof cmd, BC_BIN " --cpu -fno-cse %s -o build/cse06.o", AWK[k]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        snprintf(cmd, sizeof cmd, BC_BIN " --cpu %s -o build/cse06.o", AWK[k]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
    }
    PASS();
}
TH_REG("cse", 6, "awkward x86 fixtures still build with CSE", cse06)

static int cmpf(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = (fa != NULL && fb != NULL);
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

#ifdef _WIN32
#define TOUT ""
#else
#define TOUT "timeout 60 "
#endif

#define NV 24
#define NW 8
#define NT 32

static int zfile(const char *path, int n)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;
    for (int i = 0; i < n; i++) fputc(0, f);
    return fclose(f) == 0;
}

static int difx(const char *src, int a, int b, const char *other)
{
    static char cmd[1024];
    int ra, rn, xa, xn;

    if (wsrc("cra_g.cu", src) == NULL) return 0;
    ra = th_run(BC_BIN " --cpu build/cra_g.cu -o build/cra_ga.o", obuf, TH_BUFSZ);
    snprintf(cmd, sizeof cmd, BC_BIN " --cpu %s build/cra_g.cu -o build/cra_gn.o", other);
    rn = th_run(cmd, obuf, TH_BUFSZ);
    if (ra != 0 && rn != 0) return -1;
    if (ra != 0 || rn != 0) return 0;

    if (!zfile("build/cra_oa.bin", NT * NV * 4) || !zfile("build/cra_fa.bin", NT * NW * 4)
        || !zfile("build/cra_on.bin", NT * NV * 4) || !zfile("build/cra_fn.bin", NT * NW * 4))
        return 0;
    snprintf(cmd, sizeof cmd, TOUT BC_BIN " run build/cra_ga.o g --cpu --block %d "
             "io:build/cra_oa.bin io:build/cra_fa.bin i32:%d i32:%d", NT, a, b);
    xa = th_run(cmd, obuf, TH_BUFSZ);
    snprintf(cmd, sizeof cmd, TOUT BC_BIN " run build/cra_gn.o g --cpu --block %d "
             "io:build/cra_on.bin io:build/cra_fn.bin i32:%d i32:%d", NT, a, b);
    xn = th_run(cmd, obuf, TH_BUFSZ);
    if (xa != xn) return 0;
    if (xa != 0) return -1;
    return cmpf("build/cra_oa.bin", "build/cra_on.bin")
        && cmpf("build/cra_fa.bin", "build/cra_fn.bin");
}

static int gcall = 1, glibm = 1;

static uint32_t rs;
static uint32_t rnd(uint32_t n)
{
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return n ? rs % n : 0;
}

static char gbuf[1 << 20];
static int glen, gcut;

static void put(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(gbuf + glen, sizeof gbuf - (size_t)glen, fmt, ap);
    va_end(ap);
    if (n > 0 && glen + n < (int)sizeof gbuf) glen += n;
    else if (n > 0) { gbuf[glen] = '\0'; gcut = 1; }
}

static const char *const IOP[] = { "+", "-", "*", "&", "|", "^" };

static void iexp(int d)
{
    static char e[2048], t[2048];
    snprintf(e, sizeof e, "v%u", rnd(NV));
    int right = (int)rnd(2);
    for (int k = 0; k < d; k++) {
        char atom[64];
        switch (rnd(5)) {
        case 0:  snprintf(atom, sizeof atom, "%d", (int)rnd(200) - 100); break;
        case 1:  snprintf(atom, sizeof atom, "(v%u >> (v%u & 7))", rnd(NV), rnd(NV)); break;
        case 2:  snprintf(atom, sizeof atom, "(v%u / ((v%u & 15) + 1))", rnd(NV), rnd(NV)); break;
        default: snprintf(atom, sizeof atom, "v%u", rnd(NV)); break;
        }
        const char *op = IOP[rnd(6)];
        const char *l = right ? atom : e, *r = right ? e : atom;
        size_t ll = strlen(l), lr = strlen(r);
        if (ll + lr + 8 >= sizeof t) break;
        t[0] = '('; memcpy(t + 1, l, ll);
        t[ll + 1] = ' '; t[ll + 2] = op[0]; t[ll + 3] = ' ';
        memcpy(t + ll + 4, r, lr);
        t[ll + lr + 4] = ')'; t[ll + lr + 5] = '\0';
        memcpy(e, t, ll + lr + 6);
    }
    put("%s", e);
}

static void fexp(int d)
{
    put("w%u", rnd(NW));
    for (int k = 0; k < d; k++) {
        static const char *const FOP[] = { "+", "-", "*" };
        if (rnd(3) == 0) put(" %s (float)v%u", FOP[rnd(3)], rnd(NV));
        else put(" %s w%u", FOP[rnd(3)], rnd(NW));
    }
}

static char kind[8];

static void gstmt(int *depth, int *loops)
{
    unsigned x = rnd(NV), y = rnd(NV), z = rnd(NV), q = rnd(NW);
    switch (rnd(12)) {
    case 0: case 1:
        put("v%u = ", x); iexp(1 + (int)rnd(10)); put(";\n"); break;
    case 2:
        put("w%u = ", q); fexp(1 + (int)rnd(4)); put(";\n"); break;
    case 3:
        if (*depth < 4) {
            switch (rnd(3)) {
            case 0:  put("if (v%u < v%u) {\n", x, y); break;
            case 1:  put("if (v%u < v%u && v%u != v%u) {\n", x, y, z, x); break;
            default: put("if (v%u < v%u || (v%u & 3) == 1) {\n", x, y, z); break;
            }
            kind[(*depth)++] = 'i';
        }
        break;
    case 4:
        if (*depth > 0 && kind[*depth - 1] == 'i') { put("} else {\n"); kind[*depth - 1] = 'e'; }
        break;
    case 5:
        if (*depth > 0) { put("}\n"); if (kind[--(*depth)] == 'f') (*loops)--; }
        break;
    case 6:
        if (*depth < 4 && *loops < 3) {
            if (rnd(2)) put("for (int k%d = 0; k%d < (v%u & 3) + 1; k%d++) {\n",
                            *depth, *depth, x, *depth);
            else put("for (int k%d = 0; k%d < (v%u & 7) + 1 && (v%u ^ k%d) != 5; k%d++) {\n",
                     *depth, *depth, x, y, *depth, *depth);
            kind[(*depth)++] = 'f'; (*loops)++;
        }
        break;
    case 7:
        put("{ int t = v%u; v%u = v%u; v%u = t; }\n", x, x, y, y); break;
    case 8:
        if (gcall) put("v%u = h(v%u, w%u);\n", x, y, q);
        else       put("v%u = v%u * 3 - (int)w%u;\n", x, y, q);
        break;
    case 9:
        if (glibm && gcall && rnd(2)) put("w%u = sinf(w%u) + hf(w%u, v%u);\n", q, rnd(NW), rnd(NW), y);
        else if (glibm)               put("w%u = exp2f(w%u * 0.0625f);\n", q, rnd(NW));
        else                          put("w%u = w%u * 0.5f + (float)(v%u & 7);\n", q, rnd(NW), y);
        break;
    case 10:
        switch (rnd(4)) {
        case 0: put("v%u = (int)(short)v%u;\n", x, y); break;
        case 1: put("v%u = (int)(signed char)v%u;\n", x, y); break;
        case 2: put("v%u = (int)((unsigned)v%u >> (v%u & 7));\n", x, y, z); break;
        default: put("v%u = (int)((long long)v%u * (long long)v%u >> 7);\n", x, y, z); break;
        }
        break;
    default:
        put("v%u = v%u < v%u ? v%u : v%u;\n", x, y, z, z, y); break;
    }
}


static void probe(void)
{
    gcall = difx("__device__ int h(int x, int y) { return x * 7 - y; }\n"
                 "__global__ void g(int *o, float *f, int a, int b) {\n"
                 "  o[threadIdx.x * 24] = h(a, b); f[0] = 0.0f; }\n", 3, 4, "-fno-cse") > 0;
    glibm = difx("__global__ void g(int *o, float *f, int a, int b) {\n"
                 "  f[threadIdx.x * 8] = sinf((float)a) + exp2f((float)b); o[0] = 0; }\n",
                 3, 4, "-fno-cse") > 0;
}

static const char *gen(uint32_t seed)
{
    rs = seed * 2654435761u + 1u;
    glen = 0;
    put("__device__ int h(int x, float y) {\n"
        "  int r = x * 3 + (int)y;\n"
        "  for (int k = 0; k < (x & 3); k++) r ^= r << 1;\n"
        "  return r; }\n"
        "__device__ float hf(float a, int b) { return a * 0.5f + (float)(b & 7); }\n"
        "__global__ void g(int *o, float *f, int a, int b) {\n"
        "int i = threadIdx.x;\n");
    for (int j = 0; j < NV; j++) put("int v%d = i * %d + a - %d * b;\n", j, j + 1, j);
    for (int j = 0; j < NW; j++) put("float w%d = (float)(i + %d) * 0.25f + (float)b;\n", j, j);
    int depth = 0, loops = 0, n = 12 + (int)rnd(30);
    for (int s = 0; s < n; s++) gstmt(&depth, &loops);
    while (depth-- > 0) put("}\n");
    for (int j = 0; j < NV; j++) put("o[i * %d + %d] = v%d;\n", NV, j, j);
    for (int j = 0; j < NW; j++) put("f[i * %d + %d] = w%d;\n", NW, j, j);
    put("}\n");
    return gbuf;
}

#define CSE_QUICK 32

static void cse07(void)
{
    const char *e = getenv("CSE_SEEDS");
    int n = e != NULL && atoi(e) > 0 ? atoi(e) : CSE_QUICK, same = 0, refused = 0;
    probe();
    printf("  runner here: device calls %s, libm %s\n", gcall ? "yes" : "no", glibm ? "yes" : "no");
    for (int s = 1; s <= n; s++) {
        const char *src = gen((uint32_t)s);
        CHEQ(gcut, 0);
        int r = difx(src, s * 5 + 1, 7 - s, "-fno-cse");
        if (r == 0) {
            printf("  seed %d: -fno-cse and -fcse disagree (build/cra_g.cu)\n", s);
            CHECK(0);
            return;
        }
        if (r < 0) refused++; else same++;
    }
    printf("  %d seeds agree, %d refused both ways\n", same, refused);
    CHECK(same >= n * 9 / 10);
    PASS();
}
TH_REG("cse", 7, "random kernels agree with -fno-cse", cse07)
