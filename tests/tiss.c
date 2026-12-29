/* quirky! */

#include "tharns.h"
#include "booth/kfd_rt.h"
#include <stdint.h>

static char obuf[TH_BUFSZ];

/* Occurrences of needle inside the block that starts at label, which
 * ends at the next blank line. -1 when the label is not there. */
static int bcnt(const char *ir, const char *label, const char *needle)
{
    const char *b = strstr(ir, label);
    const char *e;
    int n = 0;

    if (b == NULL) return -1;
    e = strstr(b, "\n\n");
    for (const char *p = strstr(b, needle);
         p != NULL && (e == NULL || p < e); p = strstr(p + 1, needle))
        n++;
    return n;
}

/* Same as bcnt, but starting at `from` so a later function can be
 * checked after an earlier one with the same block labels. */
static int bcnt_from(const char *ir, const char *from, const char *label,
                     const char *needle)
{
    const char *s = strstr(ir, from);
    return s == NULL ? -1 : bcnt(s, label, needle);
}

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

/* The first four lanes are `lo` and the last four `hi` after they swap, on
 * top of x = 14 and y = 3, which also swap. */
static void iss80(void)
{
    static const int32_t want[8] = {
        314100, 314101, 314102, 314103, 314004, 314005, 314006, 314007
    };
    int32_t o[8];
    int n = 0;

    CHECK(is_run("tests/iss80.py", "unpack", o));
    CHEQ(memcmp(o, want, sizeof want), 0);

    CHNE(th_run(BC_BIN " --triton --ir tests/iss80_bad.py", obuf, TH_BUFSZ), 0);
    for (const char *p = obuf; (p = strstr(p, "only names unpack")) != NULL; p++) n++;
    CHEQ(n, 3);
    PASS();
}
TH_REG("iss", 80, "Triton unpacks a, b = c, d", iss80)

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

static void iss210(void)
{
    static const char *const want[7] = {
        "add i32 %1, 2147483647", "mul i32 %1, -2147483648",
        "xor i32 %1, 2147483647", "or i32 %1, 2147483647",
        "and i32 %1, 2147483647", "sub i32 %1, 2147483647", "fmul f32 %1, 3e+"
    };
    static const char msg[] = "integer literal does not fit in 32 bits";
    int nerr = 0;

    CHNE(th_run(BC_BIN " --triton --ir tests/iss210_big.py", obuf, TH_BUFSZ), 0);
    for (const char *p = obuf; (p = strstr(p, msg)) != NULL; p++) nerr++;
    CHEQ(nerr, 18);     /* three defaults and one per store */

    CHEQ(th_run(BC_BIN " --triton --ir tests/iss210.py", obuf, TH_BUFSZ), 0);
    for (int i = 0; i < 7; i++) CHECK(strstr(obuf, want[i]) != NULL);
    PASS();
}
TH_REG("iss", 210, "triton refuses int literals past 32 bits", iss210)

static void iss212(void)
{
    /* Folded i32s print as unsigned. The last eight constants are tile
     * elements, which truncate even when the lanes are constants. */
    static const int want[] = {
        -4, 2, -3, -2, -4, 0, 2, -1, -4, -1, -2,
        -3, -3, -2, -2, -1, 0, -2, -1
    };
    int rc = th_run(BC_BIN " --triton --ir tests/iss212.py", obuf, TH_BUFSZ);
    const char *p = obuf;

    CHEQ(rc, 0);
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        char val[40];
        snprintf(val, sizeof val, "store i32 %u,", (unsigned)want[i]);
        p = strstr(p, "store i32 ");
        CHECK(p != NULL);
        CHEQ(strncmp(p, val, strlen(val)), 0);
        p += strlen(val);
    }
    p = strstr(p, "func @runtime_divmod(");
    CHECK(p != NULL);
    CHECK(strstr(p, "sdiv i32 %1, 2") != NULL);
    CHECK(strstr(p, "srem i32 %1, 3") != NULL);
    CHECK(strstr(p, "block_id.x") != NULL);
    CHECK(strstr(p, "srem i32 4294967289, %1") != NULL);
    CHECK(strstr(p, "srem i32 %1, 5") != NULL);
    CHECK(strstr(p, "icmp") == NULL);
    CHECK(strstr(p, "select") == NULL);
    PASS();
}
TH_REG("iss", 212, "Triton floors // and % only on Python ints", iss212)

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

/* A case label is a constant of the type the selector promotes to. */
static void iss340(void)
{
    static const char *const cfg[] = { "-O0", "-O2" };
    static char bout[1 << 15];
    char cmd[128];
    FILE *f = fopen("build/iss340.cu", "w");

    CHNE(f, NULL);
    fputs("__global__ void k(int *o, unsigned char u, int x)\n"
          "{ switch (u) { case 255: o[0] = 1; break; default: o[0] = 2; }\n"
          "  switch (x) { case -7: o[1] = 5; break; default: o[1] = 6; } }\n",
          f);
    CHEQ(fclose(f), 0);

    for (int i = 0; i < 2; i++) {
        snprintf(cmd, sizeof cmd, "%s %s --amdgpu build/iss340.cu", BC_BIN,
                 cfg[i]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
        CHNE(strstr(bout, ", 0xff\n"), NULL);
        CHNE(strstr(bout, ", -7\n"), NULL);
        snprintf(cmd, sizeof cmd, "%s %s --nvidia-ptx build/iss340.cu "
                 "-o build/iss340.ptx", BC_BIN, cfg[i]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
    }
    PASS();
}
TH_REG("iss", 340, "case labels have the type of the selector", iss340)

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

/* #199: a * b does not change across the loop, so LICM lifts it into
 * the preheader and DCE drops the body's copy. -fno-licm keeps it where
 * the frontend put it, and both builds must agree on the answer. */
static void iss199(void)
{
    int32_t a[8], b[8];

    CHEQ(th_run(BC_BIN " --ir tests/iss199.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nfor.body:\n", "= mul i32 %1, %2"), 0);
    CHEQ(bcnt(obuf, "\nentry:\n", "= mul i32 %1, %2"), 1);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nfor.body:\n", "= mul i32 %1, %2"), 0);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nentry:\n", "= mul i32 %1, %2"), 1);

    CHEQ(th_run(BC_BIN " --ir -fno-licm tests/iss199.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nfor.body:\n", "= mul i32 %1, %2"), 1);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nfor.body:\n", "= mul i32 %1, %2"), 1);

    CHECK(is_obj("tests/iss199.cu", "licm", "", "i32:3 i32:5", a));
    CHECK(is_obj("tests/iss199.cu", "licm", "-fno-licm", "i32:3 i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    for (int i = 0; i < 8; i++) CHEQ(a[i], 66);

    CHECK(is_obj("tests/iss199.cu", "licm", "", "i32:-2 i32:7", a));
    for (int i = 0; i < 8; i++) CHEQ(a[i], -50);
    PASS();
}
TH_REG("iss", 199, "an invariant multiply leaves the loop", iss199)

static void iss342(void)
{
    static const int32_t want[8] = { -50, -49, 17, 3, 97, 18, -29, -31 };
    int32_t o[8];

    CHECK(is_obj("tests/iss342.cu", "k", "", "", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i]);
    PASS();
}
TH_REG("iss", 342, "enumerator values are constant expressions", iss342)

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

/* tl.range and tl.static_range are the scheduled spellings of range, and
 * used to stop sema as unknown intrinsics (E126). Five kernels, so five
 * loops: plain, a positional step, scheduling keywords, step= as a
 * keyword, and static_range. A keyword counted as a positional arg is
 * read as the step and the loop vanishes, so the hinted kernel is the
 * trap, and step= has to stay a bound. */
static void iss216(void)
{
    int rc = th_run(BC_BIN " --triton --ir tests/iss216.py", obuf, TH_BUFSZ);
    int phis = 0, cmps = 0, sevens = 0;

    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E126") == NULL);
    for (const char *p = obuf; (p = strstr(p, "phi i32 ")) != NULL; p++) phis++;
    for (const char *p = obuf; (p = strstr(p, "icmp slt i32 ")) != NULL; p++) cmps++;
    for (const char *p = obuf; (p = strstr(p, ", 7\n")) != NULL; p++) sevens++;
    CHEQ(phis, 5);
    CHEQ(cmps, 5);
    CHEQ(sevens, 1);
    CHECK(strstr(obuf, "store f32 1, ") != NULL);
    CHECK(strstr(obuf, "store f32 2, ") != NULL);
    CHECK(strstr(obuf, "store f32 3, ") != NULL);
    CHECK(strstr(obuf, "store f32 4, ") != NULL);
    CHECK(strstr(obuf, "store f32 5, ") != NULL);
    PASS();
}
TH_REG("iss", 216, "tl.range and tl.static_range lower as loops", iss216)

static void iss339(void)
{
    static const int32_t want[8] = { -201, -200, -60001, -60000, -1, -2, -100, 200 };
    static const char *const opt[] = { "-O0", "-O2" };
    FILE *f = fopen("build/iss339.cu", "w");
    int32_t o[8];

    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int x) {\n"
          "unsigned char c = x; unsigned short u = x * 300;\n"
          "signed char s = x - 100;\n"
          "if (threadIdx.x != 0) return;\n"
          "o[0] = ~c; o[1] = -c; o[2] = ~u; o[3] = -u;\n"
          "o[4] = -(x < 300); o[5] = ~(x < 300);\n"
          "o[6] = -s; o[7] = +c; }\n", f);
    CHEQ(fclose(f), 0);

    for (int i = 0; i < 2; i++) {
        CHECK(is_obj("build/iss339.cu", "k", opt[i], "i32:200", o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], want[j]);
    }
    PASS();
}
TH_REG("iss", 339, "unary +, - and ~ promote their operand", iss339)

static void iss341(void)
{
    static const char *const opt[] = { "-O0", "-O2" };
    static const char *const arg[] = { "i32:0 f32:0.5", "i32:0 f32:0" };
    static const int32_t want[2][8] = {
        { 1, 1, 6, 1, 3, 0, 3, 3 },
        { 1, 1, 6, 0, 4, 1, 0, 0 },
    };
    int32_t o[8];

    for (int i = 0; i < 4; i++) {
        CHECK(is_obj("tests/iss341.cu", "k", opt[i & 1], arg[i >> 1], o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], want[i >> 1][j]);
    }
    PASS();
}
TH_REG("iss", 341, "a value used as a bool is compared with zero", iss341)

/* The saxpy launcher's kernarg struct must match emit.c's offsets: n at 24,
 * hidden dispatch args from 32. tests/launch_saxpy_layout.c fails to compile
 * if they drift, so this compiles it and expects success. */
static void iss166(void)
{
    CHEQ(th_run("gcc -std=c99 -fsyntax-only -Iruntime/include tests/launch_saxpy_layout.c", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 166, "saxpy launcher kernarg layout matches emitter", iss166)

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

static void iss324(void)
{
    static const char *const opt[] = { "-O0", "-O2" };
    static const uint32_t want[4] = {
        0x16F88, 0xD7B149, 0x1744A, 0xD9B16B
    };
    int32_t o[8];

    for (int i = 0; i < 2; i++) {
        CHECK(is_obj("tests/iss324.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 4; j++) CHEQX((uint32_t)o[j], want[j]);
    }
    PASS();
}
TH_REG("iss", 324, "both arms of ?: meet in one type", iss324)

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

/* A switch has no continue of its own, the loop around it has. */
static void iss321(void)
{
    static char bout[1 << 14];
    FILE *f = fopen("build/iss321.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int n){ int r = 0;\n"
          "for (int i = 0; i < n; i++) { switch (i) {\n"
          "case 0: r += 1; break;\n"
          "case 1: switch (r) { case 9: continue; default: break; } break;\n"
          "case 2: continue; } r += 10; }\n"
          "o[0] = r; }\n", f);
    CHEQ(fclose(f), 0);

    CHEQ(th_run(BC_BIN " --ir build/iss321.cu", bout, (int)sizeof bout), 0);
    CHEQ(strstr(bout, "br entry"), NULL);
    const char *inc = strstr(bout, "\nfor.inc");
    CHNE(inc, NULL);
    /* Both continues and the end of the body carry r in. */
    CHNE(strstr(inc, "[switch.case.2: %3], [switch.case.0: %3]"), NULL);
    PASS();
}
TH_REG("iss", 321, "#321 continue inside a switch", iss321)

/* #197: `while (a && b)` lowered to a phi of i1 that the branch tested
 * again, which PTX spelled selp into 0/1 and then setp.ne back into a
 * predicate. The pass now threads the branch through the phi, so the
 * compare feeds br_cond directly, in BIR and in PTX. The kernel also runs,
 * since a bad phi rewrite would show up as a wrong answer first. */
static void iss197(void)
{
    static char ptx[TH_BUFSZ];
    int32_t o[8];
    FILE *f;
    size_t n;

    CHECK(is_obj("tests/iss197.cu", "k", "", "i32:10 i32:3 i32:2", o));
    CHEQ(o[0], 8);
    CHEQ(o[1], 1);
    CHEQ(o[2], 0);
    CHEQ(o[3], 10);
    CHEQ(o[4], -1);
    CHEQ(o[5], 4);

    /* zero-trip &&, then || carried entirely by its left side */
    CHECK(is_obj("tests/iss197.cu", "k", "", "i32:0 i32:5 i32:5", o));
    CHEQ(o[0], 0);
    CHEQ(o[1], 5);
    CHEQ(o[2], 5);
    CHEQ(o[3], 5);
    CHEQ(o[4], 0);
    CHEQ(o[5], 3);

    CHEQ(th_run(BC_BIN " --ir --cpu tests/iss197.cu -o build/iss197.o",
                obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "phi i1") == NULL);

    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/iss197.cu -o build/iss197.ptx",
                obuf, TH_BUFSZ), 0);
    f = fopen("build/iss197.ptx", "rb");
    CHECK(f != NULL);
    n = fread(ptx, 1, sizeof ptx - 1, f);
    fclose(f);
    ptx[n] = '\0';
    CHECK(strstr(ptx, "selp") == NULL);
    CHECK(strstr(ptx, "setp.ne") == NULL);
    PASS();
}
TH_REG("iss", 197, "branch on the compare, not a stored bool", iss197)

static void iss343(void)
{
    static const char *const opt[] = { "-O0", "-O2" };
    static const int32_t want[8] = {
        1050496258, 1050496426, 1050496534, 1050496670,
        1071468299, 1071468467, 1071468575, 1071468743
    };
    FILE *f = fopen("build/iss343u.cu", "w");
    int32_t o[8];

    /* An unsigned b makes the divide unsigned. */
    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int z) {\n"
          "int i = z + threadIdx.x - 9; i /= 3u; o[threadIdx.x] = i; }\n", f);
    CHEQ(fclose(f), 0);

    for (int i = 0; i < 2; i++) {
        CHECK(is_obj("tests/iss343.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], want[j]);
        CHECK(is_obj("build/iss343u.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], (int32_t)((uint32_t)(j - 9) / 3u));
    }
    PASS();
}
TH_REG("iss", 343, "a op= b is a = a op b, then converted", iss343)

/* A non-constant selector exercises dispatch rather than the constexpr path.
   A default after the old limit and a case after that default must both live. */
static void iss256(void)
{
    static char bout[1 << 16];
    FILE *f = fopen("build/iss256.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int x){ int v; switch (x){\n", f);
    for (int i = 0; i < 67; i++) {
        if (i == 65) fputs("default: v = 7777; break;\n", f);
        fprintf(f, "case %d: v = %d; break;\n", i, 1000 + i);
    }
    fputs("} o[0] = v; }\n", f);
    CHEQ(fclose(f), 0);

    CHEQ(th_run(BC_BIN " --ir build/iss256.cu", bout, (int)sizeof bout), 0);
    for (int i = 0; i < 67; i++) {
        char edge[64], body[80];
        snprintf(edge, sizeof edge, "[%d: switch.case.%d]", i, i);
        snprintf(body, sizeof body, "switch.case.%d:\n    store i32 %d,", i, 1000 + i);
        CHNE(strstr(bout, edge), NULL);
        CHNE(strstr(bout, body), NULL);
    }
    CHNE(strstr(bout, "default switch.default"), NULL);
    CHNE(strstr(bout, "switch.default:\n    store i32 7777,"), NULL);
    CHEQ(strstr(bout, "undef"), NULL);
    PASS();
}
TH_REG("iss", 256, "#256 keep late switch cases and default", iss256)

/* Every compare in the kernel but the last is true, and each one goes wrong
 * if a side is cut to 32 bits, or widened or compared under the wrong sign. */
static void iss281(void)
{
    int32_t o[8];

    CHECK(is_obj("tests/iss281.cu", "mixw", "", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 511);
    CHECK(is_obj("tests/iss281.cu", "mixw", "-fwide", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 511);
    CHEQ(th_run(BC_BIN " --amdgpu --gfx942 tests/iss281.cu -o build/iss.s", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 281, "ints of mixed width compare as C does", iss281)

/* The fixture has no 16-bit ints, so every widened register is a byte and
   the next instruction has to clean it, with a mask or a shift up. */
static void iss325(void)
{
    static const char *opt[] = { "-O0", "-O1", "-O2" };
    static char ptx[1 << 16];

    for (int i = 0; i < 3; i++) {
        char cmd[256];
        FILE *f;
        size_t n;
        int cnt = 0;

        snprintf(cmd, sizeof cmd, "%s --nvidia-ptx %s tests/iss325.cu -o build/iss325.ptx",
                 BC_BIN, opt[i]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        f = fopen("build/iss325.ptx", "rb");
        CHECK(f != NULL);
        n = fread(ptx, 1, sizeof ptx - 1, f);
        fclose(f);
        ptx[n] = '\0';
        for (const char *p = ptx; (p = strstr(p, "cvt.u32.u16 ")) != NULL; cnt++) {
            p = strchr(p, '\n');
            CHECK(p != NULL);
            p += strspn(p, " \t\r\n");
            CHECK(strncmp(p, "and.b32 ", 8) == 0 || strncmp(p, "shl.b32 ", 8) == 0);
        }
        CHECK(cnt >= 15);
        CHECK(strstr(ptx, ", 255;") != NULL);
    }
    PASS();
}
TH_REG("iss", 325, "a byte is masked before it is read wider", iss325)

static void iss245(void)
{
    static const float file[8] = { 8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f, 11.0f, 11.5f };
    static const float told[8] = { 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f };
    int32_t o[8];

    CHEQ(th_run(BC_BIN " --triton --ir tests/iss245.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "@half(ptr<global, f32> %0, i32 %1, f32 %2, i32 %3)") != NULL);
    CHECK(strstr(obuf, "@pick(ptr<global, f32> %0, ptr<global, i32> %1, i32 %2, i32 %3)") != NULL);
    CHECK(strstr(obuf, "@tuned(ptr<global, f32> %0, i32 %1, i32 %2)") != NULL);
    CHECK(strstr(obuf, "@both(ptr<global, f32> %0, ptr<global, f32> %1, i32 %2)") != NULL);
    CHECK(strstr(obuf, "fadd f32 %8, 8") != NULL);
    CHECK(strstr(obuf, ", 16\n") != NULL);

    CHECK(is_run("tests/iss245.py", "half i32:8 f32:0.5 i32:8", o));
    CHEQ(memcmp(o, file, sizeof file), 0);
    CHECK(is_run("tests/iss245.py", "half i32:8 f32:0.5 i32:4", o));
    CHEQ(memcmp(o, told, sizeof told), 0);
    PASS();
}
TH_REG("iss", 245, "triton types and constexprs come from use", iss245)

/* #331: the KFD runtime's half that runs without a card. A Booth .hsaco is
 * parsed, its segments laid out into an image, and an AQL packet filled. */
static void iss331(void)
{
    static const char src[] = "__global__ void k(int *out, int n)\n{ out[threadIdx.x] = n + 1; }\n";
    static uint8_t buf[1 << 20], img[1 << 20];
    uint8_t pkt[64]; uint32_t grid[3] = { 2u, 1u, 1u }, block[3] = { 8u, 1u, 1u };
    uint64_t u64; uint32_t u32; uint16_t u16; kfd_img_t im;
    FILE *f; size_t n; int nz = 0;

    f = fopen("build/iss331.cu", "wb"); CHNE(f, NULL); fwrite(src, 1, sizeof src - 1, f); CHEQ(fclose(f), 0);
    CHEQ(th_run(BC_BIN " --amdgpu-bin build/iss331.cu -o build/iss331.hsaco", obuf, TH_BUFSZ), 0);
    f = fopen("build/iss331.hsaco", "rb"); CHNE(f, NULL); n = fread(buf, 1, sizeof buf, f); fclose(f); CHNE(n, 0);
    CHEQ(kfd_img_parse(buf, n, "k", &im), KFD_RT_OK);
    CHECK(im.kd_value > 0u && im.image_size > im.kd_value && im.nload >= 2u);
    CHECK(im.kernarg_size >= 16u && im.kernarg_size <= 64u); CHEQ(im.group_size, 0u); CHEQ(im.private_size, 0u);
    CHNE(kfd_img_parse(buf, n, "missing", &im), KFD_RT_OK);
    CHEQ(kfd_img_parse(buf, n, "k", &im), KFD_RT_OK);
    CHEQ(kfd_img_copy(img, (size_t)im.image_size, buf, n), KFD_RT_OK);
    for (size_t i = 0; i < (size_t)im.image_size; i++) if (img[i]) nz++;
    CHECK(nz > 0);
    CHEQ(kfd_pkt_build(pkt, 0x1122334455667788ull, 0x1000ull, 32u, 64u, 8u, 0x2000ull, grid, block), KFD_RT_OK);
    memcpy(&u16, pkt + 0, 2); CHEQ(u16, 0x1502u); memcpy(&u16, pkt + 2, 2); CHEQ(u16, 1u); memcpy(&u16, pkt + 4, 2); CHEQ(u16, 8u);
    memcpy(&u32, pkt + 12, 4); CHEQ(u32, 16u); memcpy(&u32, pkt + 24, 4); CHEQ(u32, 8u); memcpy(&u32, pkt + 28, 4); CHEQ(u32, 64u);
    memcpy(&u64, pkt + 32, 8); CHEQ(u64, 0x1122334455667788ull); memcpy(&u64, pkt + 40, 8); CHEQ(u64, 0x1000ull); memcpy(&u64, pkt + 56, 8); CHEQ(u64, 0x2000ull);
    { char chip[16]; kfd_scratch_plan_t sp;
      CHEQ(kfd_chip_name(90402u, chip, sizeof chip), KFD_RT_OK); CHSTR(chip, "gfx942");
      CHEQ(kfd_chip_name(110000u, chip, sizeof chip), KFD_RT_OK); CHSTR(chip, "gfx1100");
      CHEQ(kfd_chip_name(90010u, chip, sizeof chip), KFD_RT_OK); CHSTR(chip, "gfx90a");
      CHEQ(kfd_chip_name(120001u, chip, sizeof chip), KFD_RT_OK); CHSTR(chip, "gfx1201");
      CHEQ(kfd_scratch_plan(&sp, 90402u, 4u, 64u, 8u, 304u, 32u, 32u, 0x100000ull), KFD_RT_OK);
      CHEQ(sp.total_bytes, 10485760ull); CHEQ(sp.per_item, 16u); CHEQ(sp.wave_bytes, 1024u);
      CHEQ(sp.tmpring_size, 0x1500u); CHEQ(sp.wave64_lane_bytes, 16u);
      CHEQ(sp.srd[0], 0x100000u); CHEQ(sp.srd[1], 0x80000000u); CHEQ(sp.srd[2], 1310720u); CHEQX(sp.srd[3], 0x01EA4FACu);
      CHEQ(kfd_scratch_plan(&sp, 110000u, 17u, 32u, 1u, 64u, 32u, 2u, 0x200000000ull), KFD_RT_OK);
      CHEQ(sp.per_item, 24u); CHEQ(sp.wave_bytes, 768u); CHEQ(sp.wave64_lane_bytes, 12u);
      CHEQ(sp.tmpring_size, 0x3400u); CHEQ(sp.srd[1], 0x40000002u); CHEQX(sp.srd[3], 0x20814FACu);
    }
    { static const char ssrc[] = "__global__ void s(int *out, int n) { int a[4]; a[threadIdx.x & 3] = n; out[threadIdx.x] = a[(threadIdx.x + 1) & 3]; }\n";
      f = fopen("build/iss331s.cu", "wb"); CHNE(f, NULL); fwrite(ssrc, 1, sizeof ssrc - 1, f); CHEQ(fclose(f), 0);
      CHEQ(th_run(BC_BIN " --amdgpu-bin build/iss331s.cu -o build/iss331s.hsaco", obuf, TH_BUFSZ), 0);
      f = fopen("build/iss331s.hsaco", "rb"); CHNE(f, NULL); n = fread(buf, 1, sizeof buf, f); fclose(f);
      CHEQ(kfd_img_parse(buf, n, "s", &im), KFD_RT_OK); CHECK(im.private_size > 0u);
    }
    PASS();
}
TH_REG("iss", 331, "#331 KFD reads a hsaco and fills an AQL packet", iss331)
