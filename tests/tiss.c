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

/* tl.assume and tl.debug_barrier are hints. Sema refused both as unknown
 * intrinsics (E126). They compile now, and the compare an assume names is
 * never lowered, so no icmp reaches the IR. Bad argument counts are E134. */
static int tt221(const char *path)
{
    char cmd[512];

    snprintf(cmd, sizeof cmd, "%s --triton --ir %s", BC_BIN, path);
    return th_run(cmd, obuf, TH_BUFSZ);
}

static void iss221(void)
{
    int rc = tt221("tests/iss221.py");

    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E126") == NULL);
    CHECK(strstr(obuf, "icmp") == NULL);
    CHECK(strstr(obuf, "store") != NULL);
    rc = tt221("tests/iss221_bad_assume.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "tl.assume takes one condition") != NULL);
    rc = tt221("tests/iss221_bad_barrier.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "tl.debug_barrier takes no arguments") != NULL);
    PASS();
}
TH_REG("iss", 221, "tl.assume and tl.debug_barrier are hints", iss221)

static void iss246(void)
{
    static const int32_t want[4] = { 2, 0x12345678, 8, 2 };
    int32_t o[8];

    CHECK(is_run("tests/iss246.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i % 4]);
    PASS();
}
TH_REG("iss", 246, "x86 64-bit constants and 32-bit umulhi", iss246)
