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

/* break, continue, r[0] = 5.0 and a loop that counts down all compiled and
 * did nothing, and a step of 0 never stopped. */
static void iss192(void)
{
    static const char *const want[] = {
        "break not yet lowered", "continue not yet lowered",
        "assignment target kind not yet lowered"
    };
    int rc = th_run(BC_BIN " --triton --ir tests/tri_ignored.py",
                    obuf, TH_BUFSZ);
    int n = 0;

    CHNE(rc, 0);
    for (int i = 0; i < 3; i++) CHECK(strstr(obuf, want[i]) != NULL);
    for (const char *p = obuf; (p = strstr(p, "zero or negative step")) != NULL; p++) n++;
    CHEQ(n, 2);
    PASS();
}
TH_REG("iss", 192, "Triton refuses what it used to ignore", iss192)

static void iss207(void)
{
    int32_t o[8];

    CHECK(is_run("tests/iss207.cu", "i32:1", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 1);
    PASS();
}
TH_REG("iss", 207, "x86 unsigned divide keeps its sign bit", iss207)

/* tl.arange(1, 5) started at 0. In the tile path i is 1, 2, so the grid
 * holds 11, 12, 21, 22. */
static void iss242(void)
{
    static const char *const want[] = {
        "add i32 1, %", "add i32 2, %", "store i32 11, ", "store i32 12, ",
        "store i32 21, ", "store i32 22, "
    };
    int rc = th_run(BC_BIN " --triton --ir tests/tri_arange_start.py",
                    obuf, TH_BUFSZ);

    CHEQ(rc, 0);
    for (int i = 0; i < 6; i++) CHECK(strstr(obuf, want[i]) != NULL);
    PASS();
}
TH_REG("iss", 242, "Triton arange counts from its start", iss242)

static void iss246(void)
{
    static const int32_t want[4] = { 2, 0x12345678, 8, 2 };
    int32_t o[8];

    CHECK(is_run("tests/iss246.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i % 4]);
    PASS();
}
TH_REG("iss", 246, "x86 64-bit constants and 32-bit umulhi", iss246)
