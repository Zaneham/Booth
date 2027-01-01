#include "tharns.h"
#include <stdint.h>
#include <stdlib.h>

#define DF_MAX 4096
#define DF_NC  9

static const char *const df_cfg[DF_NC] = {
    "-O0", "-O2", "--no-regalloc", "--no-sroa", "--no-mem2reg",
    "--no-cfold", "--no-dce", "--no-licm",
    "--no-peephole"
};

static char obuf[TH_BUFSZ];
static unsigned char df_ref[DF_MAX], df_got[DF_MAX];

static size_t df_one(const char *src, const char *krn, const char *args,
                     const char *cfg, unsigned char *out)
{
    char cmd[512];
    FILE *f;
    size_t got;

    snprintf(cmd, sizeof cmd, "%s --cpu %s %s -o build/dif.o", BC_BIN, cfg, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    snprintf(cmd, sizeof cmd, "%s run build/dif.o %s --cpu %s", BC_BIN, krn, args);
    remove("build/dif.bin");
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/dif.bin", "rb");
    if (!f) return 0;
    got = fread(out, 1, DF_MAX, f);
    fclose(f);
    return got;
}

#ifdef _WIN32
#define DF_HEXE "build\\dif_host.exe"
#else
#define DF_HEXE "./build/dif_host"
#endif

static const char df_pre[] =
    "#include <cstdio>\n#include <cmath>\n"
    "#define __global__\n#define __device__ static\n#define __host__\n"
    "#define __forceinline__ inline\n"
    "struct df_v3 { unsigned x, y, z; };\n"
    "static df_v3 threadIdx, blockIdx, blockDim = {1, 1, 1}, gridDim = {1, 1, 1};\n"
    "struct df_buf { unsigned char *p;\n"
    "    template <class T> operator T *() const { return (T *)p; } };\n";

static int df_gxx = -1;

static int df_wrap(const char *src, const char *krn, const char *args,
                   unsigned *size)
{
    char tok[64], call[256];
    unsigned grid = 1, blk = 1, cl = 0;
    const char *a = args;
    FILE *f;

    *size = 0;
    call[0] = '\0';
    for (int g = 32; *a && g--; ) {
        size_t n = strcspn(a, " ");
        if (n >= sizeof tok) return 0;
        memcpy(tok, a, n);
        tok[n] = '\0';
        a += n + strspn(a + n, " ");
        if (tok[0] == '\0') continue;
        if (strcmp(tok, "--grid") == 0 || strcmp(tok, "--block") == 0) {
            unsigned v = (unsigned)strtoul(a, NULL, 10);
            if (tok[2] == 'g') grid = v; else blk = v;
            a += strcspn(a, " ");
            continue;
        }
        if (strncmp(tok, "out:", 4) == 0) {
            const char *c = strrchr(tok, ':');
            if (*size) return 0;
            *size = (unsigned)strtoul(c + 1, NULL, 10);
            cl += (unsigned)snprintf(call + cl, sizeof call - cl, "%so",
                                     cl ? ", " : "");
        } else if (strncmp(tok, "i32:", 4) == 0) {
            cl += (unsigned)snprintf(call + cl, sizeof call - cl, "%s%s",
                                     cl ? ", " : "", tok + 4);
        } else if (strncmp(tok, "f32:", 4) == 0) {
            cl += (unsigned)snprintf(call + cl, sizeof call - cl, "%s(float)%s",
                                     cl ? ", " : "", tok + 4);
        } else {
            return 0;
        }
        if (cl >= sizeof call) return 0;
    }
    if (*size == 0 || *size > DF_MAX) return 0;

    f = fopen("build/dif_host.cpp", "w");
    if (!f) return 0;
    fputs(df_pre, f);
    fprintf(f, "#include \"../%s\"\n", src);
    fprintf(f, "int main() {\n    static unsigned char out[%u];\n"
               "    df_buf o = { out };\n    FILE *f;\n"
               "    blockDim.x = %u; gridDim.x = %u;\n"
               "    for (unsigned g = 0; g < %u; g++)\n"
               "        for (unsigned t = 0; t < %u; t++) {\n"
               "            blockIdx.x = g; threadIdx.x = t;\n"
               "            %s(%s);\n        }\n"
               "    f = fopen(\"build/dif_host.bin\", \"wb\");\n"
               "    if (!f) return 1;\n"
               "    fwrite(out, 1, sizeof out, f);\n    return fclose(f);\n}\n",
            *size, blk, grid, grid, blk, krn, call);
    return fclose(f) == 0;
}

static size_t df_host(const char *src, const char *krn, const char *args,
                      unsigned char *out)
{
    unsigned size;
    size_t got;
    FILE *f;

    if (df_gxx < 0) df_gxx = th_run("g++ --version", obuf, TH_BUFSZ) == 0;
    if (!df_gxx || !df_wrap(src, krn, args, &size)) return 0;
    if (th_run("g++ -O0 -w -ffp-contract=off build/dif_host.cpp -o " DF_HEXE,
               obuf, TH_BUFSZ) != 0) return 0;
    remove("build/dif_host.bin");
    if (th_run(DF_HEXE, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/dif_host.bin", "rb");
    if (!f) return 0;
    got = fread(out, 1, DF_MAX, f);
    fclose(f);
    return got;
}

static int df_diff(const char *src, size_t want, const char *who)
{
    size_t at = 0;
    int32_t a, b;

    while (at < want && df_ref[at] == df_got[at]) at++;
    if (at == want) return 1;
    at &= ~(size_t)3;
    memcpy(&a, df_ref + at, sizeof a);
    memcpy(&b, df_got + at, sizeof b);
    printf("  %s: word %u is 0x%08X at %s and 0x%08X %s\n", src,
           (unsigned)(at / 4), (unsigned)a, df_cfg[0], (unsigned)b, who);
    return 0;
}

static int df_all(const char *src, const char *krn, const char *args)
{
    size_t want = df_one(src, krn, args, df_cfg[0], df_ref);

    if (want == 0) { printf("  %s: no output at %s\n", src, df_cfg[0]); return 0; }
    for (int c = 1; c < DF_NC; c++) {
        size_t got = df_one(src, krn, args, df_cfg[c], df_got);
        if (got != want) { printf("  %s: no output at %s\n", src, df_cfg[c]); return 0; }
        if (!df_diff(src, want, df_cfg[c])) return 0;
    }
    if (df_host(src, krn, args, df_got) == want && !df_diff(src, want, "from g++"))
        return 0;
    return 1;
}

#define DF_K "--grid 1 --block 8 out:build/dif.bin:256 "

#define DIF(num, fn, src, krn, args, desc) \
    static void fn(void) { CHECK(df_all(src, krn, args)); PASS(); } \
    TH_REG("dif", num, desc, fn)

DIF(1, dif01, "tests/cpu/dif/wrap.cu", "dif", DF_K "i32:0",    "unsigned wraparound")
DIF(2, dif02, "tests/cpu/dif/wrap.cu", "dif", DF_K "i32:1000", "unsigned wraparound, folded less")
DIF(3, dif03, "tests/cpu/dif/cons.cu", "dif", DF_K "i32:0",    "constants at the edges")
DIF(4, dif04, "tests/cpu/dif/shft.cu", "dif", DF_K "i32:0",    "shifts up to 31 and 63")
DIF(5, dif05, "tests/cpu/dif/shft.cu", "dif", DF_K "i32:77",   "shifts, other amounts")
DIF(6, dif06, "tests/cpu/dif/divs.cu", "dif", DF_K "i32:0",    "divide and remainder")
DIF(7, dif07, "tests/cpu/dif/conv.cu", "dif", DF_K "i32:0",    "narrow, widen and float conversions")
DIF(8, dif08, "tests/cpu/dif/wide.cu", "dif", DF_K "i32:5",    "64-bit integer maths")
DIF(9, dif09, "examples/mandel.cu", "mandel",
    "--grid 1 --block 64 out:build/dif.bin:256 i32:8 i32:8 i32:64", "mandelbrot from examples")
DIF(10, dif10, "tests/cpu/dif/prom.cu", "dif", DF_K "i32:0",   "integer promotion of unary operands")
DIF(11, dif11, "tests/cpu/dif/tern.cu", "dif", DF_K "i32:0",   "the common type of a ternary")
DIF(12, dif12, "tests/cpu/dif/bool.cu", "dif", DF_K "i32:0",   "conversion to bool")
DIF(13, dif13, "tests/cpu/dif/cass.cu", "dif", DF_K "i32:0",   "compound assignment")
DIF(14, dif14, "tests/cpu/dif/nans.cu", "dif", DF_K "i32:0",   "compares with a NaN")
DIF(15, dif15, "tests/cpu/dif/char.cu", "dif", DF_K "i32:0",   "character escapes")
