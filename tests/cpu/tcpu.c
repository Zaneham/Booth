/* tcpu.c -- the CPU check and the hand-written CPU routines */

#include "tharns.h"
#include "backend.h"
#include "backend_cfg.h"
#include "cpu.h"
#include "cx.h"
#include <math.h>

#define DN 1100

#if CX_X64

/* Whole numbers this small add up exactly in any order. */
static void dfill(float *a, float *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        a[i] = (float)((int)(i * 7u % 23u) - 11);
        b[i] = (float)((int)(i * 5u % 19u) - 9);
    }
}

static void frac(float *a, float *b, size_t n)
{
    uint32_t r = 12345u;

    for (size_t i = 0; i < n; i++) {
        r = r * 1664525u + 1013904223u;
        a[i] = (float)(r >> 8) / 8388608.0f - 1.0f;
        r = r * 1664525u + 1013904223u;
        b[i] = (float)(r >> 8) / 8388608.0f - 1.0f;
    }
}

static void cpu01(void)
{
    uint32_t f = cx_feat();

    __builtin_cpu_init();
    CHEQ((f & CX_FMA) != 0u, __builtin_cpu_supports("fma") != 0);
    CHEQ((f & CX_AVX2) != 0u, __builtin_cpu_supports("avx2") != 0);
    CHEQ((f & CX_AVX512) != 0u, __builtin_cpu_supports("avx512f")
                             && __builtin_cpu_supports("avx512dq")
                             && __builtin_cpu_supports("avx512bw")
                             && __builtin_cpu_supports("avx512vl"));
    CHEQ((f & CX_VNNI) != 0u, (f & CX_AVX512) != 0u
                           && __builtin_cpu_supports("avx512vnni"));
    PASS();
}
TH_REG("cpu", 1, "feature check agrees with the compiler's", cpu01)

/* The NaN sits one past the end, so reading too far spoils the sum. */
static void cpu02(void)
{
    static float a[DN + 8], b[DN + 8];

    if ((cx_feat() & CX_FMA) == 0u) SKIP("no FMA on this CPU");
    for (size_t off = 0; off < 8; off++)
        for (size_t n = 0; n < 300; n++) {
            dfill(a + off, b + off, n);
            a[off + n] = b[off + n] = NAN;
            CHEQ(cx_dotv(a + off, b + off, n), cx_dot(a + off, b + off, n));
        }
    PASS();
}
TH_REG("cpu", 2, "AVX dot is exact at every length to 299", cpu02)

/* Each version is within n * 2^-24 * sum|a*b| of the true answer, so they
 * are within twice that of each other. The third n is slack for the higher
 * order terms. */
static void cpu03(void)
{
    static float a[DN], b[DN];

    if ((cx_feat() & CX_FMA) == 0u) SKIP("no FMA on this CPU");
    frac(a, b, DN);
    for (size_t n = 1; n <= DN; n++) {
        double m = 0.0, d;

        for (size_t i = 0; i < n; i++) m += fabs((double)a[i] * (double)b[i]);
        d = fabs((double)cx_dotv(a, b, n) - (double)cx_dot(a, b, n));
        CHECK(d <= 3.0 * (double)n * ldexp(1.0, -24) * m);
    }
    PASS();
}
TH_REG("cpu", 3, "AVX dot is close to the C one on fractions", cpu03)

extern const be_desc_t be_x86;

/* An empty device function is enough, only the features matter here. */
static uint32_t ftof(const char *flag)
{
    bir_module_t *M = calloc(1, sizeof *M);
    be_cfg_t cfg = {0};
    unsigned char opt[BE_OPTS_MAX] = {0};
    void *mm = NULL;
    uint32_t f = ~0u;

    if (M == NULL) return f;
    M->num_funcs = 1;
    be_x86.parse(flag, NULL, opt);
    if (be_x86.is_on(opt) && be_x86.isel((const struct bir_module *)M, &cfg, opt, &mm)
                           == BE_OK) {
        f = ((const cpu_mod_t *)mm)->feat;
        be_x86.mfree(mm);
    }
    free(M);
    return f;
}

static void cpu04(void)
{
    CHEQ(ftof("--cpu"), cx_feat());
    CHEQ(ftof("--cpu-base"), 0u);
    PASS();
}
TH_REG("cpu", 4, "--cpu-base turns every extension off", cpu04)

#define MM 37

/* 37 needs every step of the tail, and whole numbers make the answer exact. */
static int mmrun(const char *flag, float *c)
{
    char cmd[TH_BUFSZ], out[TH_BUFSZ];
    size_t got;
    FILE *f;

    snprintf(cmd, sizeof cmd, BC_BIN " run tests/cpu/kernels/cpu_mm.cu %s --block %d "
             "out:cpu05_c.bin:%d in:cpu05_a.bin in:cpu05_b.bin i32:%d",
             flag, MM * MM, MM * MM * 4, MM);
    if (th_run(cmd, out, (int)sizeof out) != 0) return 0;
    f = fopen("cpu05_c.bin", "rb");
    if (f == NULL) return 0;
    got = fread(c, 4, MM * MM, f);
    fclose(f);
    remove("cpu05_c.bin");
    return got == MM * MM;
}

static int mmput(const char *path, const float *v)
{
    FILE *f = fopen(path, "wb");
    size_t n;

    if (f == NULL) return 0;
    n = fwrite(v, 4, MM * MM, f);
    return fclose(f) == 0 && n == MM * MM;
}

static int mmgo(const float *a, const float *b, const char *flag, float *c)
{
    int ok = mmput("cpu05_a.bin", a) && mmput("cpu05_b.bin", b)
          && mmrun(flag, c);

    remove("cpu05_a.bin");
    remove("cpu05_b.bin");
    return ok;
}

static void cpu05(void)
{
    static float a[MM * MM], b[MM * MM], c[MM * MM];

    dfill(a, b, MM * MM);
    CHECK(mmgo(a, b, "--cpu -ffast-math", c));
    for (int i = 0; i < MM * MM; i++)
        CHEQ(c[i], cx_dot(a + i / MM * MM, b + i % MM * MM, MM));
    PASS();
}
TH_REG("cpu", 5, "a matmul kernel with -ffast-math", cpu05)

/* On fractions the two orders give different last bits, so an exact match
 * means the loop ran in the order it was written. */
static void cpu06(void)
{
    static float a[MM * MM], b[MM * MM], c[MM * MM], d[MM * MM];
    int same = 0;

    frac(a, b, MM * MM);
    CHECK(mmgo(a, b, "--cpu", c));
    CHECK(mmgo(a, b, "--cpu -ffast-math", d));
    for (int i = 0; i < MM * MM; i++) {
        CHEQ(c[i], cx_dot(a + i / MM * MM, b + i % MM * MM, MM));
        same += c[i] == d[i];
    }
    if (cx_feat() & CX_FMA) CHECK(same < MM * MM);
    PASS();
}
TH_REG("cpu", 6, "without -ffast-math the order is kept", cpu06)

#else

static void cpu01(void)
{
    CHEQ(cx_feat(), 0u);
    PASS();
}
TH_REG("cpu", 1, "no x86 features off x86", cpu01)

#endif
