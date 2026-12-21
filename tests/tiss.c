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
/* x_ptr + offs - 1 was an integer subtract on the address: it moved one byte
 * and the load came out as an i32. ptr - n is a gep by -n, and p -= n and
 * p += n go the same way. e *= offs shares that path, so offs is converted. */
static void iss209(void)
{
    int rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/tri_ptr_sub.py",
                    obuf, TH_BUFSZ);
    int geps = 0, negs = 0, lds = 0;

    CHEQ(rc, 0);
    for (const char *p = obuf; (p = strstr(p, " = gep ptr<global, f32>")) != NULL; p++) geps++;
    for (const char *p = obuf; (p = strstr(p, " = sub i32 0, ")) != NULL; p++) negs++;
    for (const char *p = obuf; (p = strstr(p, " = load f32, ")) != NULL; p++) lds++;
    CHEQ(geps, 11);
    CHEQ(negs, 4);
    CHEQ(lds, 5);
    CHECK(strstr(obuf, "add i32") == NULL);
    CHECK(strstr(obuf, "sitofp i32") != NULL);
    PASS();
}
TH_REG("iss", 209, "Triton ptr - n steps whole elements", iss209)

/* Everything else on a pointer used to run on the address as an int. */
static void iss241(void)
{
    int rc = th_run(BC_BIN " --triton --ir tests/tri_ptr_bad.py",
                    obuf, TH_BUFSZ);
    int n = 0;

    CHNE(rc, 0);
    for (const char *p = obuf; (p = strstr(p, "a pointer only takes + or -")) != NULL; p++) n++;
    CHEQ(n, 5);
    CHECK(strstr(obuf, "tile binop not yet lowered") != NULL);
    PASS();
}
TH_REG("iss", 241, "Triton refuses other pointer arithmetic", iss241)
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

/* The Python spellings share the tl.* lowering, including the int path. */
static void iss220(void)
{
    int rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/iss220.py",
                    obuf, TH_BUFSZ);

    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E134") == NULL);
    CHECK(strstr(obuf, "tl.?") == NULL);
    CHECK(strstr(obuf, "fmin ") != NULL);
    CHECK(strstr(obuf, "fmax ") != NULL);
    CHECK(strstr(obuf, "fabs ") != NULL);
    rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/iss220_int.py",
                obuf, TH_BUFSZ);
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E134") == NULL);
    CHECK(strstr(obuf, "sitofp") == NULL);
    CHNE(strstr(obuf, "select i32 "), NULL);
    CHNE(strstr(obuf, "icmp slt i32 "), NULL);
    CHNE(strstr(obuf, "sub i32 0, "), NULL);
    PASS();
}
TH_REG("iss", 220, "min, max and abs lower like tl. calls", iss220)

/* Wrong arities must be refused instead of silently dropping arguments. */
static void iss229(void)
{
    int rc = tt221("tests/iss229_min_arity.py");

    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "minimum takes two arguments") != NULL);
    rc = tt221("tests/iss229_max_arity.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "maximum takes two arguments") != NULL);
    rc = tt221("tests/iss229_abs_arity.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "abs takes one argument") != NULL);
    PASS();
}
TH_REG("iss", 229, "min, max and abs check their argument counts", iss229)

/* A builtin with no intrinsic id names itself in the diagnostic. */
static void iss230(void)
{
    int rc = tt221("tests/iss230_len.py");

    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "builtin 'len' not yet lowered") != NULL);
    CHECK(strstr(obuf, "tl.?") == NULL);
    PASS();
}
TH_REG("iss", 230, "a builtin with no id names itself", iss230)
