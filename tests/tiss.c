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

/* Lanes 0-1 are `/` on ints, 2-3 `//` on floats, 4-5 `/=` then `//=`, and
 * lane 7 is the only NaN that `!=` gets to see. A true division is a float,
 * so iss191_bad.py cannot index, count or cdiv with one. */
static void iss191(void)
{
    static const float want[8] = { 0.0f, 0.25f, -1.0f, -1.0f, -2.0f, -1.0f, 0.0f, 1.0f };
    int32_t o[8];

    CHECK(is_run("tests/iss191.py", "pydiv", o));
    CHEQ(memcmp(o, want, sizeof want), 0);

    CHEQ(th_run(BC_BIN " --triton --ir tests/iss191.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "fcmp une f32") != NULL);
    CHECK(strstr(obuf, "alloca ptr<private, [4 x f32]>") != NULL);
    CHECK(strstr(obuf, "store f32 1.5, ") != NULL);
    CHECK(strstr(obuf, "sdiv") == NULL);

    CHNE(th_run(BC_BIN " --triton --ir tests/iss191_bad.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "iss191_bad.py:8:") != NULL);
    CHECK(strstr(obuf, "tl.cdiv arguments must be ints") != NULL);
    CHECK(strstr(obuf, "range() arguments must be ints") != NULL);
    CHECK(strstr(obuf, "tile binop not yet lowered") != NULL);
    PASS();
}
TH_REG("iss", 191, "Triton /, // and != follow Python", iss191)

static void iss207(void)
{
    int32_t o[8];

    CHECK(is_run("tests/iss207.cu", "i32:1", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 1);
    PASS();
}
TH_REG("iss", 207, "x86 unsigned divide keeps its sign bit", iss207)

static void iss246(void)
{
    static const int32_t want[4] = { 2, 0x12345678, 8, 2 };
    int32_t o[8];

    CHECK(is_run("tests/iss246.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i % 4]);
    PASS();
}
TH_REG("iss", 246, "x86 64-bit constants and 32-bit umulhi", iss246)
