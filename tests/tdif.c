#include "tharns.h"
#include <stdint.h>

#define DF_MAX 4096
#define DF_NC  8

static const char *const df_cfg[DF_NC] = {
    "-O0", "-O2", "--no-regalloc", "--no-sroa", "--no-mem2reg",
    "--no-cfold", "--no-dce", "--no-licm"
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

static int df_all(const char *src, const char *krn, const char *args)
{
    size_t want = df_one(src, krn, args, df_cfg[0], df_ref);

    if (want == 0) { printf("  %s: no output at %s\n", src, df_cfg[0]); return 0; }
    for (int c = 1; c < DF_NC; c++) {
        size_t got = df_one(src, krn, args, df_cfg[c], df_got);
        size_t at = 0;
        int32_t a, b;
        if (got != want) { printf("  %s: no output at %s\n", src, df_cfg[c]); return 0; }
        while (at < want && df_ref[at] == df_got[at]) at++;
        if (at == want) continue;
        at &= ~(size_t)3;
        memcpy(&a, df_ref + at, sizeof a);
        memcpy(&b, df_got + at, sizeof b);
        printf("  %s: word %u is 0x%08X at %s and 0x%08X at %s\n", src,
               (unsigned)(at / 4), (unsigned)a, df_cfg[0], (unsigned)b, df_cfg[c]);
        return 0;
    }
    return 1;
}

#define DF_K "--grid 1 --block 8 out:build/dif.bin:256 "

#define DIF(num, fn, src, krn, args, desc) \
    static void fn(void) { CHECK(df_all(src, krn, args)); PASS(); } \
    TH_REG("dif", num, desc, fn)

DIF(1, dif01, "tests/dif/wrap.cu", "dif", DF_K "i32:0",    "unsigned wraparound")
DIF(2, dif02, "tests/dif/wrap.cu", "dif", DF_K "i32:1000", "unsigned wraparound, folded less")
DIF(3, dif03, "tests/dif/cons.cu", "dif", DF_K "i32:0",    "constants at the edges")
DIF(4, dif04, "tests/dif/shft.cu", "dif", DF_K "i32:0",    "shifts up to 31 and 63")
DIF(5, dif05, "tests/dif/shft.cu", "dif", DF_K "i32:77",   "shifts, other amounts")
DIF(6, dif06, "tests/dif/divs.cu", "dif", DF_K "i32:0",    "divide and remainder")
DIF(7, dif07, "tests/dif/conv.cu", "dif", DF_K "i32:0",    "narrow, widen and float conversions")
DIF(8, dif08, "tests/dif/wide.cu", "dif", DF_K "i32:5",    "64-bit integer maths")
DIF(9, dif09, "examples/mandel.cu", "mandel",
    "--grid 1 --block 64 out:build/dif.bin:256 i32:8 i32:8 i32:64", "mandelbrot from examples")
