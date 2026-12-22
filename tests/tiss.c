/* quirky! */

#include "tharns.h"
#include <stdint.h>

static char obuf[TH_BUFSZ];

static int is_run(const char *src, const char *args, int32_t out[8])
{
    char cmd[512];
    FILE *f;
    size_t got;

    snprintf(cmd, sizeof cmd,
             "%s run %s --cpu --grid 1 --block 8 out:build/iss.bin:32 %s",
             BC_BIN, src, args);
    remove("build/iss.bin");
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/iss.bin", "rb");
    if (!f) return 0;
    got = fread(out, sizeof(int32_t), 8, f);
    fclose(f);
    return got == 8;
}

static void iss207(void)
{
    int32_t o[8];

    CHECK(is_run("tests/iss207.cu", "i32:1", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 1);
    PASS();
}
TH_REG("iss", 207, "x86 unsigned divide keeps its sign bit", iss207)

static void iss215(void)
{
    static const int32_t want[8] = { 0, 4, 6, 2, 3, 1, 1, 1 };
    int32_t o[8];

    CHECK(is_run("tests/iss215.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i]);
    PASS();
}
TH_REG("iss", 215, "x86 32-bit add, sub and mul wrap", iss215)

static void iss246(void)
{
    static const int32_t want[4] = { 2, 0x12345678, 8, 2 };
    int32_t o[8];

    CHECK(is_run("tests/iss246.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i % 4]);
    PASS();
}
TH_REG("iss", 246, "x86 64-bit constants and 32-bit umulhi", iss246)

static int is_obj(const char *src, const char *krn, const char *flags,
                  const char *args, int32_t out[8])
{
    char cmd[512];
    FILE *f;
    size_t got;

    snprintf(cmd, sizeof cmd, "%s --cpu %s %s -o build/iss.o", BC_BIN, flags, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    snprintf(cmd, sizeof cmd,
             "%s run build/iss.o %s --cpu --grid 1 --block 8 out:build/iss.bin:128 %s",
             BC_BIN, krn, args);
    remove("build/iss.bin");
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/iss.bin", "rb");
    if (!f) return 0;
    got = fread(out, sizeof(int32_t), 8, f);
    fclose(f);
    return got == 8;
}

static void iss252(void)
{
    char cmd[256];
    int32_t a[8], b[8];

    CHECK(is_obj("tests/iss252.cu", "wide", "", "i32:5", a));
    CHECK(is_obj("tests/iss252.cu", "wide", "-fwide", "i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    CHECK(is_obj("tests/iss252.cu", "wide", "-fwide -O0", "i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    snprintf(cmd, sizeof cmd, "%s --amdgpu --gfx942 tests/iss252.cu -o build/iss.s", BC_BIN);
    CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 252, "i64 split into i32 pairs, same answers", iss252)
