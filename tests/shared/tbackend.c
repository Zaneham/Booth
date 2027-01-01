/* tbackend.c -- backend descriptor contract checks. Broken
 * descriptor at test time beats broken kernel at runtime. */

#include "tharns.h"
#include <stdint.h>
#include "backend.h"
#include <string.h>

static void bkd01(void)
{
    uint32_t n = 0;
    for (uint32_t i = 0; be_list[i] != NULL && i < 64; i++) {
        const be_desc_t *b = be_list[i];
        CHECK(b->name != NULL && b->name[0] != '\0');
        CHECK(b->is_on != NULL);
        CHECK(b->isel  != NULL);
        CHECK(b->emit  != NULL);
        n++;
    }
    CHECK(n >= 8);
    PASS();
}
TH_REG("bkd", 1, "list ok", bkd01)

static void bkd02(void)
{
    static const char * const known[] = {
        "amdgpu", "nvptx", "tensix", "tensix-rv32",
        "metal", "intel-spirv", "cpu-x86-64", "cpu-rv64"
    };
    for (uint32_t i = 0; i < sizeof(known)/sizeof(known[0]); i++) {
        const be_desc_t *b = be_find(known[i]);
        CHECK(b != NULL);
        CHSTR(b->name, known[i]);
    }
    PASS();
}
TH_REG("bkd", 2, "find hits", bkd02)

static void bkd03(void)
{
    CHECK(be_find(NULL) == NULL);
    CHECK(be_find("") == NULL);
    CHECK(be_find("this-is-not-a-real-backend") == NULL);
    PASS();
}
TH_REG("bkd", 3, "find missing", bkd03)

static void bkd04(void)
{
    const uint32_t all =
        BE_F_SIMT | BE_F_SCALAR | BE_F_ATOMIC | BE_F_SHARED |
        BE_F_WARP | BE_F_MFMA | BE_F_BARRIER |
        BE_F_SCRATCH | BE_F_F16 | BE_F_F64 |
        BE_F_BF16 | BE_F_MULTIOUT | BE_F_NOCALL | BE_F_BYTES | BE_F_REACH |
        BE_F_WIDE | BE_F_ANYCFG | BE_F_SIGN | BE_F_GENAS;
    for (uint32_t i = 0; be_list[i] != NULL && i < 64; i++) {
        CHEQ(be_list[i]->feats & ~all, 0u);
    }
    PASS();
}
TH_REG("bkd", 4, "feats sane", bkd04)

/* ---- one target per run ----
 * Every backend emits to cfg->output_file, so several at once used to
 * write over each other and leave whichever sorted last in be_list. */

static char be_obuf[TH_BUFSZ];

static void bkd05(void)
{
    int rc = th_run(BC_BIN " --amdgpu-bin --nvidia-ptx --metal "
                    "tests/shared/kernels/vector_add.cu -o be_multi.out",
                    be_obuf, TH_BUFSZ);
    CHNE(rc, 0);
    CHECK(strstr(be_obuf, "pick one") != NULL);
    /* and nothing written, so a build system cannot pick up the wrong one */
    FILE *f = fopen("be_multi.out", "r");
    CHECK(f == NULL);
    if (f) fclose(f);
    remove("be_multi.out");
    PASS();
}
TH_REG("bkd", 5, "one target", bkd05)

static void bkd06(void)
{
    int rc = th_run(BC_BIN " --nvidia-ptx tests/shared/kernels/vector_add.cu -o be_single.ptx",
                    be_obuf, TH_BUFSZ);
    CHEQ(rc, 0);
    remove("be_single.ptx");
    PASS();
}
TH_REG("bkd", 6, "one target ok", bkd06)

/* ---- no two backends claim the same flag ----
 * Flags are declared in the descriptor rather than discovered, so a
 * collision is a static error we can catch here instead of a
 * first-past-the-post race decided by be_list order. */

static void bkd07(void)
{
    for (uint32_t i = 0; be_list[i] != NULL && i < 64; i++) {
        if (be_list[i]->flags == NULL) continue;
        for (uint32_t a = 0; be_list[i]->flags[a] != NULL; a++) {
            for (uint32_t j = i + 1; be_list[j] != NULL && j < 64; j++) {
                if (be_list[j]->flags == NULL) continue;
                for (uint32_t b = 0; be_list[j]->flags[b] != NULL; b++) {
                    CHECK(strcmp(be_list[i]->flags[a],
                                 be_list[j]->flags[b]) != 0);
                }
            }
        }
    }
    PASS();
}
TH_REG("bkd", 7, "flags unique", bkd07)

/* ---- a declared flag is a parsed flag ----
 * The list and parse() could drift apart, which would leave a flag
 * routed to a backend that then ignores it. Offering each one back
 * through the registry proves the pairing still holds. */

static void bkd08(void)
{
    for (uint32_t i = 0; be_list[i] != NULL && i < 64; i++) {
        if (be_list[i]->flags == NULL) continue;
        CHECK(be_list[i]->parse != NULL);
        CHECK(be_list[i]->opts_size <= BE_OPTS_MAX);
        for (uint32_t a = 0; be_list[i]->flags[a] != NULL; a++) {
            int used = 0;
            /* "1" as the value so a flag wanting one is satisfied */
            CHEQ(be_parse_flag(be_list[i]->flags[a], "1", &used), 1);
        }
    }
    PASS();
}
TH_REG("bkd", 8, "flags parse", bkd08)

/* ---- every backend flag is documented ----
 * Backends own their flags now, so --help can fall behind without
 * anything in the driver noticing. */

static char be_hbuf[4 * TH_BUFSZ]; /* lift this if more flags get added */

static void bkd09(void)
{
    th_run(BC_BIN " --help", be_hbuf, (int)sizeof be_hbuf);
    for (uint32_t i = 0; be_list[i] != NULL && i < 64; i++) {
        if (be_list[i]->flags == NULL) continue;
        for (uint32_t a = 0; be_list[i]->flags[a] != NULL; a++) {
            if (strstr(be_hbuf, be_list[i]->flags[a]) == NULL) {
                printf("\n    undocumented: %s\n", be_list[i]->flags[a]);
                CHECK(0);
            }
        }
    }
    PASS();
}
TH_REG("bkd", 9, "flags documented", bkd09)

static char bkout[TH_BUFSZ];

static long bkput(const char *src, const char *opt, uint8_t *o, size_t cap)
{
    char  cmd[TH_BUFSZ];
    long  n;
    FILE *f = fopen("build/bkd.cu", "wb");

    if (f == NULL) return -1;
    fputs(src, f);
    fclose(f);
    snprintf(cmd, sizeof cmd, BC_BIN " %s build/bkd.cu -o build/bkd.o", opt);
    if (th_run(cmd, bkout, TH_BUFSZ) != 0) return -1;
    memset(o, 0, cap);
    f = fopen("build/bkd.o", "rb");
    if (f == NULL) return -1;
    n = (long)fread(o, 1u, cap, f);
    fclose(f);
    return n;
}

static uint32_t bkrd(const uint8_t *b, long at, int n)
{
    uint32_t v = 0;

    for (int i = 0; i < n; i++) v |= (uint32_t)b[at + i] << (8 * i);
    return v;
}

static uint8_t bkbuf[1u << 18];

static void bkd10(void)
{
    CHEQ(bkput("struct P { int a, b, c, d, e, f; };\n"
               "__global__ void k(int *o, P p) { o[threadIdx.x] = p.a + p.f; }\n",
               "--amdgpu", bkbuf, sizeof bkbuf - 1u) > 0, 1);
    CHECK(strstr((char *)bkbuf, ".amdhsa_kernarg_size 32") != NULL);
    PASS();
}
TH_REG("bkd", 10, "a struct argument counts all its bytes", bkd10)

static void bkd11(void)
{
    long n = bkput("__global__ void k(int *o, int n) { o[threadIdx.x] = n; }\n",
                   "--cpu", bkbuf, sizeof bkbuf);

    CHECK(n > 64);
    CHEQ((long)(bkrd(bkbuf, 40, 4) + bkrd(bkbuf, 60, 2) * 64u), n);
    CHECK(bkrd(bkbuf, 62, 2) < bkrd(bkbuf, 60, 2));
    PASS();
}
TH_REG("bkd", 11, "an x86 object counts every section it has", bkd11)

static void bkd12(void)
{
    long n = bkput("__global__ void k(int *o, int n) {\n"
                   "  int a[64], b[64];\n"
                   "  for (int i = 0; i < 64; i++) { a[i] = n + i; b[i] = n * i; }\n"
                   "  o[threadIdx.x] = a[n & 63] + b[(n + 1) & 63]; }\n",
                   "--rv64", bkbuf, sizeof bkbuf);
    uint32_t w;

    CHECK(n > 68);
    w = bkrd(bkbuf, 64, 4);
    CHEQ(w & 0xFFFFFu, 0x10113u);
    CHECK(4096u - (w >> 20) >= 512u);
    PASS();
}
TH_REG("bkd", 12, "two RV64 stack arrays get room for both", bkd12)

static void bkd13(void)
{
    long n = bkput("__global__ void k(int *o, int n) { int a[4096];\n"
                   "  for (int i = 0; i < 4096; i++) a[i] = i * n;\n"
                   "  o[0] = a[n & 4095]; }\n",
                   "--rv64", bkbuf, sizeof bkbuf);

    CHECK(n > 68);
    CHEQ(bkrd(bkbuf, 64, 4) & 0x7Fu, 0x37u);
    PASS();
}
TH_REG("bkd", 13, "a big RV64 frame does not wrap round", bkd13)

static void bkd14(void)
{
    long     n = bkput("__global__ void k(int *o, int n) { printf(\"%d\\n\", n); o[0] = n; }\n",
                       "--nvidia-cubin", bkbuf, sizeof bkbuf);
    uint32_t sh, ns, hit = 0;

    CHECK(n > 64);
    sh = bkrd(bkbuf, 40, 4);
    ns = bkrd(bkbuf, 60, 2);
    CHECK((long)(sh + ns * 64u) <= n);
    for (uint32_t i = 0; i < ns; i++) {
        long s = (long)(sh + i * 64u), at;

        if (bkrd(bkbuf, s + 4, 4) != 0x70000002u) continue;
        at = (long)bkrd(bkbuf, s + 24, 4);
        CHEQ(bkrd(bkbuf, s + 32, 4), 8u);
        CHECK(at + 8 <= n);
        CHECK(bkrd(bkbuf, at, 4) != 0u);
        CHEQ(bkrd(bkbuf, at + 4, 4), 1u);
        hit++;
    }
    CHEQ(hit, 1u);
    PASS();
}
TH_REG("bkd", 14, "printf gets its prototype in the cubin", bkd14)

static void bkd15(void)
{
    long  n = bkput("__global__ void k(int *o, int n) { o[threadIdx.x] = n; }\n",
                    "--cpu", bkbuf, sizeof bkbuf);
    FILE *f;

    CHECK(n > 64);
    bkbuf[18] = bkbuf[19] = 0xFF;
    f = fopen("build/bkdx.o", "wb");
    CHECK(f != NULL);
    CHEQ((long)fwrite(bkbuf, 1u, (size_t)n, f), n);
    fclose(f);
    CHECK(th_run(BC_BIN " run build/bkdx.o k --cpu --block 4 out:build/bkdx.bin:4 i32:7",
                 bkout, TH_BUFSZ) != 0);
    CHECK(strstr(bkout, "cannot run this object") != NULL);
    PASS();
}
TH_REG("bkd", 15, "an object for another machine is refused", bkd15)

static void bkd16(void)
{
    static const char *tgt[] = {"--gfx90a", "--gfx1030", "--gfx1100"};
    char opt[64];

    for (int i = 0; i < 3; i++) {
        long n;

        snprintf(opt, sizeof opt, "--amdgpu %s", tgt[i]);
        n = bkput("__global__ void k(int *o) { __shared__ int s[32];\n"
                  "  s[threadIdx.x] = o[threadIdx.x];\n"
                  "  __syncthreads();\n"
                  "  o[threadIdx.x] = s[31 - threadIdx.x]; }\n",
                  opt, bkbuf, sizeof bkbuf - 1u);
        CHECK(n > 0);
        CHECK(strstr((char *)bkbuf, "s_barrier") != NULL);
    }
    PASS();
}
TH_REG("bkd", 16, "__syncthreads waits for the rest on AMD", bkd16)

static void bkd17(void)
{
    const char *fn;
    char        cmd[256];
    FILE       *f;
    size_t      n;

    snprintf(cmd, sizeof cmd, BC_BIN " --nvidia-sass tests/shared/kernels/callbr.cu -o build/bkd.s");
    CHEQ(th_run(cmd, bkout, TH_BUFSZ), 0);
    f = fopen("build/bkd.s", "rb");
    CHECK(f != NULL);
    n = fread(bkbuf, 1u, sizeof bkbuf - 1u, f);
    fclose(f);
    CHECK(n < sizeof bkbuf - 1u);
    bkbuf[n] = '\0';
    fn = strstr((char *)bkbuf, "listing for brf");
    CHECK(fn != NULL);
    CHECK(strstr(fn, "7950 ") != NULL);
    CHECK(strstr(fn, "794d ") == NULL);
    PASS();
}
TH_REG("bkd", 17, "a SASS function returns and never exits", bkd17)
