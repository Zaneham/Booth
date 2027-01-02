/* quirky! */

#include "tharns.h"
#include "tiss.h"
#include <stdint.h>
#include "amdgpu.h"
#include "encode.h"

char obuf[TH_BUFSZ];

/* Occurrences of needle inside the block that starts at label, which
 * ends at the next blank line. -1 when the label is not there. */
int bcnt(const char *ir, const char *label, const char *needle)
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
int bcnt_from(const char *ir, const char *from, const char *label,
              const char *needle)
{
    const char *s = strstr(ir, from);
    return s == NULL ? -1 : bcnt(s, label, needle);
}

int is_run(const char *src, const char *args, int32_t out[8])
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

    CHECK(is_run("tests/shared/kernels/iss191.py", "pydiv", o));
    CHEQ(memcmp(o, want, sizeof want), 0);

    CHEQ(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss191.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "fcmp une f32") != NULL);
    CHECK(strstr(obuf, "alloca ptr<private, [4 x f32]>") != NULL);
    CHECK(strstr(obuf, "store f32 1.5, ") != NULL);
    CHECK(strstr(obuf, "sdiv") == NULL);

    CHNE(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss191_bad.py", obuf, TH_BUFSZ), 0);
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

    CHECK(is_run("tests/shared/kernels/iss80.py", "unpack", o));
    CHEQ(memcmp(o, want, sizeof want), 0);

    CHNE(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss80_bad.py", obuf, TH_BUFSZ), 0);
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
    int rc = th_run(BC_BIN " --triton --ir tests/shared/kernels/tri_ignored.py",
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

    CHECK(is_run("tests/shared/kernels/iss207.cu", "i32:1", o));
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

    CHNE(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss210_big.py", obuf, TH_BUFSZ), 0);
    for (const char *p = obuf; (p = strstr(p, msg)) != NULL; p++) nerr++;
    CHEQ(nerr, 18);     /* three defaults and one per store */

    CHEQ(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss210.py", obuf, TH_BUFSZ), 0);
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
    int rc = th_run(BC_BIN " --triton --ir tests/shared/kernels/iss212.py", obuf, TH_BUFSZ);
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
    int rc = tt221("tests/shared/kernels/iss221.py");

    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E126") == NULL);
    CHECK(strstr(obuf, "icmp") == NULL);
    CHECK(strstr(obuf, "store") != NULL);
    rc = tt221("tests/shared/kernels/iss221_bad_assume.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "tl.assume takes one condition") != NULL);
    rc = tt221("tests/shared/kernels/iss221_bad_barrier.py");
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
    int rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/shared/kernels/tri_ptr_sub.py",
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
    int rc = th_run(BC_BIN " --triton --ir tests/shared/kernels/tri_ptr_bad.py",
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

    CHECK(is_run("tests/shared/kernels/iss215.cu", "i32:0", o));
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
    int rc = th_run(BC_BIN " --triton --ir tests/shared/kernels/tri_arange_start.py",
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

    CHECK(is_run("tests/shared/kernels/iss246.cu", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i % 4]);
    PASS();
}
TH_REG("iss", 246, "x86 64-bit constants and 32-bit umulhi", iss246)

/* Every branch of a switch needs its own compare in front of it. */
static void iss345(void)
{
    static const int ncase[] = { 3, 40 };
    static char bout[1 << 15];

    for (int t = 0; t < 2; t++) {
        FILE *f = fopen("build/iss345.cu", "w");
        CHNE(f, NULL);
        fputs("__global__ void k(int *o, int x){ switch (x){\n", f);
        for (int i = 0; i < ncase[t]; i++)
            fprintf(f, "case %d: o[%d] = 1; break;\n", i, i);
        fputs("} }\n", f);
        CHEQ(fclose(f), 0);

        CHEQ(th_run(BC_BIN " --amdgpu build/iss345.cu", bout,
                    (int)sizeof bout), 0);
        const char *p = bout;
        for (int i = 0; i < ncase[t]; i++) {
            const char *c = strstr(p, "s_cmp_eq_u32");
            const char *b = strstr(p, "s_cbranch_scc1");
            CHNE(c, NULL);
            CHNE(b, NULL);
            CHECK(c < b);
            p = b + 1;
        }
    }
    PASS();
}
TH_REG("iss", 345, "amd keeps every compare of a switch", iss345)

int is_obj(const char *src, const char *krn, const char *flags,
           const char *args, int32_t out[8])
{
    char cmd[512];
    FILE *f;
    size_t got;

    snprintf(cmd, sizeof cmd, "%s --cpu %s %s -o build/iss.o", BC_BIN, flags, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    snprintf(cmd, sizeof cmd,
             "%s run build/iss.o %s --cpu --grid 1 --block 8 out:build/iss.bin:2048 %s",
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

    CHEQ(th_run(BC_BIN " --ir tests/shared/kernels/iss199.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nfor.body:\n", "= mul i32 %1, %2"), 0);
    CHEQ(bcnt(obuf, "\nentry:\n", "= mul i32 %1, %2"), 1);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nfor.body:\n", "= mul i32 %1, %2"), 0);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nentry:\n", "= mul i32 %1, %2"), 1);

    CHEQ(th_run(BC_BIN " --ir -fno-licm tests/shared/kernels/iss199.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nfor.body:\n", "= mul i32 %1, %2"), 1);
    CHEQ(bcnt_from(obuf, "func @licm2(", "\nfor.body:\n", "= mul i32 %1, %2"), 1);

    CHECK(is_obj("tests/shared/kernels/iss199.cu", "licm", "", "i32:3 i32:5", a));
    CHECK(is_obj("tests/shared/kernels/iss199.cu", "licm", "-fno-licm", "i32:3 i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    for (int i = 0; i < 8; i++) CHEQ(a[i], 66);

    CHECK(is_obj("tests/shared/kernels/iss199.cu", "licm", "", "i32:-2 i32:7", a));
    for (int i = 0; i < 8; i++) CHEQ(a[i], -50);
    PASS();
}
TH_REG("iss", 199, "an invariant multiply leaves the loop", iss199)

static void iss342(void)
{
    static const int32_t want[8] = { -50, -49, 17, 3, 97, 18, -29, -31 };
    int32_t o[8];

    CHECK(is_obj("tests/shared/kernels/iss342.cu", "k", "", "", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i]);
    PASS();
}
TH_REG("iss", 342, "enumerator values are constant expressions", iss342)

static void iss252(void)
{
    char cmd[256];
    int32_t a[8], b[8];

    CHECK(is_obj("tests/shared/kernels/iss252.cu", "wide", "", "i32:5", a));
    CHECK(is_obj("tests/shared/kernels/iss252.cu", "wide", "-fwide", "i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    CHECK(is_obj("tests/shared/kernels/iss252.cu", "wide", "-fwide -O0", "i32:5", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    snprintf(cmd, sizeof cmd, "%s --amdgpu --gfx942 tests/shared/kernels/iss252.cu -o build/iss.s", BC_BIN);
    CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 252, "i64 split into i32 pairs, same answers", iss252)

static void iss338(void)
{
    static const char *const opt[] = { "-O0", "-O2" };
    FILE *f = fopen("build/iss338.cu", "w");
    int32_t o[8];

    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int x) { int a[32768];\n"
          "if (threadIdx.x != 0) return;\n"
          "for (int i = 0; i < 8; i++) a[x + i] = i + 7;\n"
          "for (int i = 0; i < 8; i++) o[i] = a[x + i]; }\n", f);
    CHEQ(fclose(f), 0);

    for (int i = 0; i < 2; i++) {
        CHECK(is_obj("build/iss338.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], j + 7);
    }
    PASS();
}
TH_REG("iss", 338, "a frame of many pages is touched in order", iss338)

/* tl.range and tl.static_range are the scheduled spellings of range, and
 * used to stop sema as unknown intrinsics (E126). Five kernels, so five
 * loops: plain, a positional step, scheduling keywords, step= as a
 * keyword, and static_range. A keyword counted as a positional arg is
 * read as the step and the loop vanishes, so the hinted kernel is the
 * trap, and step= has to stay a bound. */
static void iss216(void)
{
    int rc = th_run(BC_BIN " --triton --ir tests/shared/kernels/iss216.py", obuf, TH_BUFSZ);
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
        CHECK(is_obj("tests/shared/kernels/iss341.cu", "k", opt[i & 1], arg[i >> 1], o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], want[i >> 1][j]);
    }
    PASS();
}
TH_REG("iss", 341, "a value used as a bool is compared with zero", iss341)

/* The saxpy launcher's kernarg struct must match emit.c's offsets: n at 24,
 * hidden dispatch args from 32. tests/amdgpu/launch_saxpy_layout.c fails to compile
 * if they drift, so this compiles it and expects success. */
static void iss166(void)
{
    CHEQ(th_run("gcc -std=c99 -fsyntax-only -Iruntime/include tests/amdgpu/launch_saxpy_layout.c", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 166, "saxpy launcher kernarg layout matches emitter", iss166)

/* A phi with four ways in needs a copy on each of them. */
static void iss322(void)
{
    static const char *want[] = { ", 11\n", ", 22\n", ", 33\n", ", 44\n" };
    static const char *flag[] = { "", "--ssa-ra " };
    static char bout[1 << 14];
    FILE *f = fopen("build/iss322.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int x){ int r = 44; switch (x){\n"
          "case 3: r = 11; break;\n"
          "case 5: r = 22; break;\n"
          "case 7: r = 33; break; } o[0] = r; }\n", f);
    CHEQ(fclose(f), 0);

    for (int t = 0; t < 2; t++) {
        char cmd[128];
        snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu %sbuild/iss322.cu", flag[t]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
        for (int i = 0; i < 4; i++) CHNE(strstr(bout, want[i]), NULL);
    }
    PASS();
}
TH_REG("iss", 322, "#322 amd copies every way into a phi", iss322)

/* The Python spellings share the tl.* lowering, including the int path. */
static void iss220(void)
{
    int rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/shared/kernels/iss220.py",
                    obuf, TH_BUFSZ);

    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E134") == NULL);
    CHECK(strstr(obuf, "tl.?") == NULL);
    CHECK(strstr(obuf, "fmin ") != NULL);
    CHECK(strstr(obuf, "fmax ") != NULL);
    CHECK(strstr(obuf, "fabs ") != NULL);
    rc = th_run(BC_BIN " --triton --ir --no-cfold --no-dce tests/shared/kernels/iss220_int.py",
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

/* With no default, the value from before the switch is copied on the way out
   of the last compare, not in front of it. */
static void iss323(void)
{
    static char bout[1 << 14];
    FILE *f = fopen("build/iss323.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void k(int *o, int x){ int r = 44; switch (x){\n"
          "case 3: r = 11; break;\n"
          "case 5: r = 22; break; } o[0] = r; }\n", f);
    CHEQ(fclose(f), 0);

    CHEQ(th_run(BC_BIN " --nvidia-ptx build/iss323.cu -o build/iss323.ptx",
                bout, (int)sizeof bout), 0);
    f = fopen("build/iss323.ptx", "rb");
    CHNE(f, NULL);
    size_t n = fread(bout, 1, sizeof bout - 1, f);
    CHEQ(fclose(f), 0);
    bout[n] = '\0';

    const char *p = strstr(bout, "@%p2 bra ");
    CHNE(p, NULL);
    CHEQ(strstr(bout, ", 44;") > p, 1);
    p = strchr(p, '\n');
    CHNE(p, NULL);
    CHEQ(strncmp(p + 1, "\tmov.u32 %r2, 44;", 17), 0);
    PASS();
}
TH_REG("iss", 323, "#323 a switch with no default reaches PTX", iss323)

/* Wrong arities must be refused instead of silently dropping arguments. */
static void iss229(void)
{
    int rc = tt221("tests/shared/kernels/iss229_min_arity.py");

    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "minimum takes two arguments") != NULL);
    rc = tt221("tests/shared/kernels/iss229_max_arity.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "maximum takes two arguments") != NULL);
    rc = tt221("tests/shared/kernels/iss229_abs_arity.py");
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
        CHECK(is_obj("tests/shared/kernels/iss324.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 4; j++) CHEQX((uint32_t)o[j], want[j]);
    }
    PASS();
}
TH_REG("iss", 324, "both arms of ?: meet in one type", iss324)

/* A builtin with no intrinsic id names itself in the diagnostic. */
static void iss230(void)
{
    int rc = tt221("tests/shared/kernels/iss230_len.py");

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

    CHECK(is_obj("tests/shared/kernels/iss197.cu", "k", "", "i32:10 i32:3 i32:2", o));
    CHEQ(o[0], 8);
    CHEQ(o[1], 1);
    CHEQ(o[2], 0);
    CHEQ(o[3], 10);
    CHEQ(o[4], -1);
    CHEQ(o[5], 4);

    /* zero-trip &&, then || carried entirely by its left side */
    CHECK(is_obj("tests/shared/kernels/iss197.cu", "k", "", "i32:0 i32:5 i32:5", o));
    CHEQ(o[0], 0);
    CHEQ(o[1], 5);
    CHEQ(o[2], 5);
    CHEQ(o[3], 5);
    CHEQ(o[4], 0);
    CHEQ(o[5], 3);

    CHEQ(th_run(BC_BIN " --ir --cpu tests/shared/kernels/iss197.cu -o build/iss197.o",
                obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "phi i1") == NULL);

    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/shared/kernels/iss197.cu -o build/iss197.ptx",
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
        CHECK(is_obj("tests/shared/kernels/iss343.cu", "k", opt[i], "i32:0", o));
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

/* Host code uses C++ the parser is not asked to understand, such as try and
 * std::cout. Its body is skipped by brace matching, braces inside strings
 * included, while the kernels and a launch inside it still get compiled. */
static void iss327(void)
{
    static char hbuf[1 << 16];
    FILE *f;
    size_t n;

    CHEQ(th_run(BC_BIN " --parse tests/shared/kernels/iss327.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "launch") != NULL);

    CHEQ(th_run(BC_BIN " --ir tests/shared/kernels/iss327.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "func @fill(") != NULL);
    CHECK(strstr(obuf, "func @twice(") != NULL);
    CHECK(strstr(obuf, "func @mark(") != NULL);
    CHECK(strstr(obuf, "store f32 7, ") != NULL);
    CHECK(strstr(obuf, "@main") == NULL);

    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/shared/kernels/iss327.cu -o build/iss327.ptx",
                obuf, TH_BUFSZ), 0);
    remove("build/iss327.ptx");
    CHECK(strstr(obuf, "2 kernels") != NULL);

    CHEQ(th_run(BC_BIN " --cuda-host tests/shared/kernels/iss327.cu -o build/iss327.cpp",
                obuf, TH_BUFSZ), 0);
    f = fopen("build/iss327.cpp", "rb");
    CHECK(f != NULL);
    n = fread(hbuf, 1, sizeof hbuf - 1, f);
    fclose(f);
    hbuf[n] = '\0';
    remove("build/iss327.cpp");
    CHECK(strstr(hbuf, "std::cout << \"host marker\"") != NULL);
    CHECK(strstr(hbuf, "try {") != NULL);
    CHECK(strstr(hbuf, "std::cout << \"hello {world}\"") != NULL);
    CHECK(strstr(hbuf, "\"boom }\"") != NULL);
    CHECK(strstr(hbuf, "catch (const std::exception &e)") != NULL);
    CHECK(strstr(hbuf, "catch (...)") != NULL);
    CHECK(strstr(hbuf, "\"fill\"") != NULL);
    CHECK(strstr(hbuf, "\"mark\"") != NULL);
    PASS();
}
TH_REG("iss", 327, "host code is skipped, kernels still compile", iss327)
/* Every compare in the kernel but the last is true, and each one goes wrong
 * if a side is cut to 32 bits, or widened or compared under the wrong sign. */
static void iss281(void)
{
    int32_t o[8];

    CHECK(is_obj("tests/shared/kernels/iss281.cu", "mixw", "", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 511);
    CHECK(is_obj("tests/shared/kernels/iss281.cu", "mixw", "-fwide", "i32:0", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 511);
    CHEQ(th_run(BC_BIN " --amdgpu --gfx942 tests/shared/kernels/iss281.cu -o build/iss.s", obuf, TH_BUFSZ), 0);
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

        snprintf(cmd, sizeof cmd, "%s --nvidia-ptx %s tests/shared/kernels/iss325.cu -o build/iss325.ptx",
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

/* Parameters 8 bytes apart, in SGPR pairs next to each other, share a load.
 * A wide load starts at any SGPR pair: in z the parameters start at s6. */
static void iss278(void)
{
    static const char *const cfg[] = { "-O0", "-O1", "-O2" };
    static const char *const rdna[] = { "--gfx1100", "--gfx1200" };
    static char bout[1 << 15];
    char cmd[128];
    FILE *f = fopen("build/iss278.cu", "w");

    CHNE(f, NULL);
    fputs("__global__ void k(float *a, float *b, float *c, int n, float s)\n"
          "{ int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
          "  if (i < n) c[i] = a[i] * s + b[i]; }\n"
          "__global__ void z(int *a, int *b, int *c)\n"
          "{ c[blockIdx.z] = a[0] + b[0]; }\n", f);
    CHEQ(fclose(f), 0);

    for (int i = 0; i < 3; i++) {
        int x2 = 0, x4 = 0;

        snprintf(cmd, sizeof cmd, "%s %s --amdgpu --gfx942 build/iss278.cu",
                 BC_BIN, cfg[i]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
        for (const char *p = bout; (p = strstr(p, "s_load_dwordx2 ")) != NULL; p++) x2++;
        for (const char *p = bout; (p = strstr(p, "s_load_dwordx4 ")) != NULL; p++) x4++;
        CHEQ(x2, 2);
        CHEQ(x4, 3);
    }
    CHNE(strstr(bout, "s_load_dwordx4 s[4:7], s[0:1], 0\n"), NULL);
    CHNE(strstr(bout, "s_load_dwordx4 s[8:11], s[0:1], 16\n"), NULL);
    CHNE(strstr(bout, "s_load_dwordx2 s[12:13], s[0:1], 32\n"), NULL);
    CHNE(strstr(bout, "s_load_dwordx4 s[6:9], s[0:1], 0\n"), NULL);
    CHNE(strstr(bout, "s_load_dwordx2 s[10:11], s[0:1], 16\n"), NULL);
    CHEQ(th_run(BC_BIN " --amdgpu-bin --gfx942 build/iss278.cu -o build/iss278.hsaco",
                bout, (int)sizeof bout), 0);

    /* RDNA 3 and 4 spell the same loads b64 and b128. */
    for (int i = 0; i < 2; i++) {
        int x2 = 0, x4 = 0;

        snprintf(cmd, sizeof cmd, "%s --amdgpu %s build/iss278.cu", BC_BIN, rdna[i]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
        for (const char *p = bout; (p = strstr(p, "s_load_b64 ")) != NULL; p++) x2++;
        for (const char *p = bout; (p = strstr(p, "s_load_b128 ")) != NULL; p++) x4++;
        CHEQ(x2, 2);
        CHEQ(x4, 3);
        CHEQ(strstr(bout, "s_load_dword"), NULL);
        snprintf(cmd, sizeof cmd, "%s --amdgpu-bin %s build/iss278.cu -o build/iss278.hsaco",
                 BC_BIN, rdna[i]);
        CHEQ(th_run(cmd, bout, (int)sizeof bout), 0);
    }
    PASS();
}
TH_REG("iss", 278, "#278 neighbouring kernel params share a load", iss278)

static void iss245(void)
{
    static const float file[8] = { 8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f, 11.0f, 11.5f };
    static const float told[8] = { 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f };
    int32_t o[8];

    CHEQ(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss245.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "@half(ptr<global, f32> %0, i32 %1, f32 %2, i32 %3)") != NULL);
    CHECK(strstr(obuf, "@pick(ptr<global, f32> %0, ptr<global, i32> %1, i32 %2, i32 %3)") != NULL);
    CHECK(strstr(obuf, "@tuned(ptr<global, f32> %0, i32 %1, i32 %2)") != NULL);
    CHECK(strstr(obuf, "@both(ptr<global, f32> %0, ptr<global, f32> %1, i32 %2)") != NULL);
    CHECK(strstr(obuf, "fadd f32 %8, 8") != NULL);
    CHECK(strstr(obuf, ", 16\n") != NULL);

    CHECK(is_run("tests/shared/kernels/iss245.py", "half i32:8 f32:0.5 i32:8", o));
    CHEQ(memcmp(o, file, sizeof file), 0);
    CHECK(is_run("tests/shared/kernels/iss245.py", "half i32:8 f32:0.5 i32:4", o));
    CHEQ(memcmp(o, told, sizeof told), 0);
    PASS();
}
TH_REG("iss", 245, "triton types and constexprs come from use", iss245)

/* The list and tuple results occupy four lanes each. */
static void iss361(void)
{
    static const float lanes[4] = { 1.5f, 1.5f, 1.5f, 1.5f };
    static const float tiles[4] = { 3.0f, 4.0f, 5.0f, 6.0f };
    int32_t out[8];
    const char *msg = "shape must be a tuple or list";

    CHECK(is_run("tests/shared/kernels/iss361.py", "lanes", out));
    CHEQ(memcmp(out, lanes, sizeof lanes), 0);
    CHEQ(memcmp(out, out + 4, sizeof lanes), 0);
    CHECK(is_run("tests/shared/kernels/iss361_tile.py", "tiles", out));
    CHEQ(memcmp(out, tiles, sizeof tiles), 0);
    CHEQ(memcmp(out, out + 4, sizeof tiles), 0);

    CHNE(th_run(BC_BIN " --triton --ir tests/shared/kernels/iss361_bad.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "E095") != NULL);
    const char *p = strstr(obuf, msg);
    CHECK(p != NULL && strstr(p + 1, msg) != NULL);
    PASS();
}
TH_REG("iss", 361, "Triton zeros and full take list shapes", iss361)

static void iss381(void)
{
    int32_t o[8];

    CHEQ(th_run(BC_BIN " --ir tests/shared/kernels/iss381.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "    trap") != NULL);
    CHEQ(th_run(BC_BIN " --ir -DNDEBUG tests/shared/kernels/iss381.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "    trap") == NULL);

    CHECK(is_run("tests/shared/kernels/iss381.cu", "k i32:8", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], i + 100);
    CHECK(!is_run("tests/shared/kernels/iss381.cu", "k i32:5", o));
    PASS();
}
TH_REG("iss", 381, "a device assert traps when it fails", iss381)

static void iss384(void)
{
    int32_t o[8];

    CHECK(is_run("tests/shared/kernels/iss384.cu", "k", o));
    CHEQ(o[0], 5);
    CHEQ(o[1], 6 * 10 + 9);
    CHEQ(o[2], 5 + 1000 + 2000);
    CHEQ(o[3], 40153);
    CHEQ(o[4], 5715);
    CHEQ(o[5], 3210);
    CHEQ(o[6], 17016);
    CHEQ(o[7], 321);
    CHECK(th_run(BC_BIN " --ir -DMIXED tests/shared/kernels/iss384.cu", obuf, TH_BUFSZ) != 0);
    CHECK(strstr(obuf, "E721") != NULL);
    PASS();
}
TH_REG("iss", 384, "a struct's member can be a template", iss384)

static void iss385(void)
{
    int32_t o[8];

    CHECK(is_run("tests/shared/kernels/iss385.cu", "k", o));
    for (int i = 0; i < 4; i++) CHEQ(o[i], i + 16 + 1600);
    for (int i = 4; i < 8; i++) CHEQ(o[i], i + 16 + 800 + 1000);
    PASS();
}
TH_REG("iss", 385, "a local alias sees the constants above it", iss385)

static void iss386(void)
{
    int32_t o[8];

    CHECK(is_run("tests/shared/kernels/iss386.cu", "k", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 135 - i + i * 1000);
    PASS();
}
TH_REG("iss", 386, "a const reference takes a struct temporary", iss386)

int is_sass(const char *flags, const char *src, uint32_t *top,
            uint32_t *home, uint32_t *lmem)
{
    static char txt[1 << 19];
    char cmd[256];
    FILE *f;
    size_t n;
    const char *p;

    *top = *home = *lmem = 0u;
    remove("build/iss.sass");
    snprintf(cmd, sizeof cmd, "%s --nvidia-sass %s %s -o build/iss.sass",
             BC_BIN, flags, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/iss.sass", "rb");
    if (!f) return 0;
    n = fread(txt, 1, sizeof txt - 1, f);
    fclose(f);
    txt[n] = '\0';
    p = strstr(txt, "bytes shared, ");
    if (p == NULL || sscanf(p, "bytes shared, %u", lmem) != 1) return 0;
    for (p = txt; p != NULL; p = strchr(p, '\n')) {
        unsigned long long a, b;
        uint32_t at, op, pd;

        p += *p == '\n';
        if (*p == '\0') break;
        if (sscanf(p, "%x  %llx %llx", &at, &a, &b) != 3) continue;
        op = (uint32_t)(a & 0x1FFu);
        pd = (uint32_t)(b >> 17) & 7u;
        if (op != 0x00Cu && op != 0x00Bu) continue;
        if (pd > *top) *top = pd;
        if (pd == 1u && ((a >> 32) & 0xFFu) == 0xFFu
            && ((b >> 12) & 7u) == 5u) (*home)++;
    }
    return 1;
}

static int32_t is_prd(int32_t i, int np)
{
    uint32_t r = (uint32_t)i;

    for (int z = 0; z <= i; z++) {
        r = r * 3u + (i > 1);
        r = r * 3u + (i > 2);
        r = r * 3u + (i < 6);
        r = r * 3u + (i != 4);
        if (i < 3) r += (uint32_t)z;
        if (np > 5) r = r * 3u + (i > 5);
        if (np > 6) r = r * 3u + (i != 2);
        if (np <= 7) continue;
        if (i > 4) r ^= (uint32_t)z * 5u;
        r = r * 3u + (i < 1);
        r = r * 3u + (i != 7);
        r = r * 3u + (i > 3);
        if (i < 5) r -= 7u;
    }
    return (int32_t)(r + (uint32_t)i);
}

static void iss411a(void)
{
    static const int np[] = { 5, 6, 7, 12 };
    static const uint32_t want[] = { 0, 1, 2, 7 };
    uint32_t top, home, lm;
    char fl[32];
    int32_t o[8];
    FILE *f;

    for (int i = 0; i < 4; i++) {
        snprintf(fl, sizeof fl, "-DNP=%d", np[i]);
        CHECK(is_sass(fl, "tests/shared/kernels/iss411a.cu", &top, &home, &lm));
        CHEQ(top, 6);
        CHECK(home >= want[i]);
        CHECK(is_obj("tests/shared/kernels/iss411a.cu", "k", fl, "i32:0", o));
        for (int j = 0; j < 8; j++) CHEQ(o[j], is_prd(j, np[i]));
    }

    f = fopen("build/iss411ac.cu", "w");
    CHNE(f, NULL);
    fputs("__device__ int big(int n) { int a = n;\n", f);
    for (int i = 0; i < 128; i++)
        fprintf(f, "if (a > %d) a += 3; else a -= 1;\n", i);
    fputs("return a; }\n"
          "__global__ void k(int *o, int n) { int i = threadIdx.x + n;\n"
          "bool a = i > 1, b = i > 2; int r = big(i);\n"
          "o[threadIdx.x] = r * 4 + (a ? 1 : 0) + (b ? 2 : 0); }\n", f);
    CHEQ(fclose(f), 0);
    CHECK(is_sass("", "build/iss411ac.cu", &top, &home, &lm));
    CHEQ(home, 2);
}

static void iss411b(void)
{
    static const char *const opt[] = { "-O0", "-O2", "-O2 -DALGN=64" };
    uint32_t top, home, lm;
    int32_t o[8];

    for (int i = 0; i < 3; i++) {
        CHECK(is_sass(opt[i], "tests/shared/kernels/iss411b.cu", &top, &home, &lm));
        CHNE(lm, 0);
        CHEQ(lm & 15u, 0);
        CHECK(is_obj("tests/shared/kernels/iss411b.cu", "k", opt[i], "i32:0", o));
        for (int j = 0; j < 8; j++)
            CHEQ(o[j], j * 110 + (j & 1) + j % 3);
    }
    CHECK(lm >= 128u);
}

char sbuf[TI_SBUF];

size_t is_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    size_t n;

    if (f == NULL) return 0;
    n = fread(sbuf, 1, sizeof sbuf - 1, f);
    fclose(f);
    sbuf[n] = '\0';
    return n;
}

uint64_t is_le(size_t at, unsigned n)
{
    uint64_t v = 0;

    if (at + n > sizeof sbuf) return 0;
    for (unsigned k = 0; k < n; k++)
        v |= (uint64_t)(unsigned char)sbuf[at + k] << (8u * k);
    return v;
}

static int is_vprt(void)
{
    size_t sh = (size_t)is_le(40, 8);
    unsigned ns = (unsigned)is_le(60, 2);
    int n = 0;

    for (unsigned s = 0; s < ns; s++) {
        size_t h = sh + s * 64u, st, sy, str, off, sz;

        if (is_le(h + 4, 4) != 9) continue;
        st  = sh + (size_t)is_le(h + 40, 4) * 64u;
        sy  = (size_t)is_le(st + 24, 8);
        str = (size_t)is_le(sh + (size_t)is_le(st + 40, 4) * 64u + 24, 8);
        off = (size_t)is_le(h + 24, 8);
        sz  = (size_t)is_le(h + 32, 8);
        for (size_t r = 0; r + 16 <= sz && r < sizeof sbuf; r += 16) {
            uint64_t in = is_le(off + r + 8, 8);
            size_t e = sy + (size_t)(in >> 32) * 24u;
            size_t nm = str + (size_t)is_le(e, 4);

            if ((in & 0xFFFFFFFFu) != 0x3A || is_le(e + 6, 2) != 0) continue;
            if (nm + 8 <= sizeof sbuf && strcmp(sbuf + nm, "vprintf") == 0) n++;
        }
    }
    return n;
}

static int is_slot(const char *kern, int kept)
{
    char hd[64];
    const char *p, *e;
    int n = 0;

    snprintf(hd, sizeof hd, "listing for %s,", kern);
    p = strstr(sbuf, hd);
    if (p == NULL) return -1;
    e = strstr(p, "listing for ");
    e = e != NULL ? strstr(e + 1, "listing for ") : NULL;
    for (p = strstr(p, "7945 "); p != NULL && (e == NULL || p < e);
         p = strstr(p + 1, "7945 ")) {
        int hi = p[-1] >= '6' && p[-1] <= '9';

        hi = hi || p[-1] == 'a' || p[-1] == 'b';
        if (hi != kept) return -1;
        n++;
    }
    return n;
}

static uint32_t is_loc(const char *kern)
{
    char hd[64];
    const char *p;
    uint32_t n = 0;

    snprintf(hd, sizeof hd, "listing for %s,", kern);
    p = strstr(sbuf, hd);
    p = p != NULL ? strstr(p, "bytes shared, ") : NULL;
    if (p == NULL || sscanf(p, "bytes shared, %u", &n) != 1) return 0;
    return n;
}

static void iss411c(void)
{
    remove("build/iss411c.cubin");
    CHEQ(th_run(BC_BIN " --nvidia-cubin tests/shared/kernels/iss411c.cu -o build/iss411c.cubin",
                obuf, TH_BUFSZ), 0);
    CHECK(is_file("build/iss411c.cubin") > 64);
    CHEQ(is_vprt(), 4);

    remove("build/iss411c.sass");
    CHEQ(th_run(BC_BIN " --nvidia-sass tests/shared/kernels/iss411c.cu -o build/iss411c.sass",
                obuf, TH_BUFSZ), 0);
    CHECK(is_file("build/iss411c.sass") > 0);
    CHECK(strstr(sbuf, " 32 bytes local") != NULL);
    CHECK(is_slot("pbar", 1) > 0);
}

static void iss411d(void)
{
    CHEQ(th_run(BC_BIN " --nvidia-cubin tests/shared/kernels/iss411d.cu -o build/iss411d.cubin",
                obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "stays a call") == NULL);
    CHECK(th_run(BC_BIN " --nvidia-cubin -DBUSY tests/shared/kernels/iss411d.cu -o build/iss411d.cubin",
                 obuf, TH_BUFSZ) != 0);
    CHECK(strstr(obuf, "'idle' reaches a call cycle and stays a call") != NULL);

    remove("build/iss411d.sass");
    CHEQ(th_run(BC_BIN " --nvidia-sass -DFAR tests/shared/kernels/iss411d.cu -o build/iss411d.sass",
                obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "'wide' outgrew") != NULL);
    CHECK(is_file("build/iss411d.sass") > 0);
    CHECK(is_slot("meet", 1) == 2);
    CHECK(is_slot("wide", 0) > 0);

    CHEQ(th_run(BC_BIN " --nvidia-sass -O0 -DFAR tests/shared/kernels/iss411d.cu -o build/iss411d.sass",
                obuf, TH_BUFSZ), 0);
    CHECK(is_file("build/iss411d.sass") > 0);
    CHNE(is_loc("keep"), 0);
    CHECK(is_loc("wide") > is_loc("keep"));
}

static void iss411e(void)
{
    static const char *const opt[] = { "-O0", "-O1", "-O2" };
    uint32_t top, home, lm;
    char cmd[256];

    for (int i = 0; i < 3; i++) {
        snprintf(cmd, sizeof cmd,
                 "%s --nvidia-cubin -DFAR %s tests/shared/kernels/iss411e.cu -o build/iss411e.cubin",
                 BC_BIN, opt[i]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        CHECK(strstr(obuf, "'wide' outgrew") != NULL);
        CHECK(is_file("build/iss411e.cubin") > 64);
        CHEQ(is_vprt(), 4);
    }
    CHECK(is_sass("-O2", "tests/shared/kernels/iss411e.cu", &top, &home, &lm));
    CHECK(home >= 24);
    CHECK(is_sass("-O2 -DFAR", "tests/shared/kernels/iss411e.cu", &top, &home, &lm));
    CHECK(home >= 60);
    CHECK(is_file("build/iss.sass") > 0);
    CHECK(is_loc("odd") >= 128);
    CHECK(is_loc("both") >= 128);
    CHEQ(is_loc("both") & 15u, 0);
    CHECK(is_loc("wide") >= is_loc("both"));
}

static void iss411f(void)
{
    static const int nv[] = { 16, 300 };
    unsigned at, reg[2] = { 0, 0 };
    unsigned long long a, b;
    const char *p;
    FILE *f;

    for (int i = 0; i < 2; i++) {
        f = fopen("build/iss411f.cu", "w");
        CHNE(f, NULL);
        fputs("__global__ void k(unsigned *o, const unsigned *in) {\n"
              "int i = threadIdx.x; unsigned s = 0;\n"
              "int d0 = in[i], d1 = in[i ^ 1], d2 = in[i ^ 2], d3 = i;\n"
              "int a = in[i ^ 3], b = in[i ^ 5], c = in[i ^ 7];\n", f);
        for (int j = 0; j < nv[i]; j++)
            fprintf(f, "unsigned v%d = in[(i + %d) & 31] * %du + i;\n", j, j, j);
        fputs("asm(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\"\n"
              "\" {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
              ": \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3)\n"
              ": \"r\"(a), \"r\"(c), \"r\"(b), \"r\"(a), \"r\"(b), \"r\"(c));\n", f);
        for (int j = 0; j < nv[i]; j++) fprintf(f, "s = s * 3 + v%d;\n", j);
        fputs("o[i] = s + a + b + c; o[i + 32] = d0 ^ d1 ^ d2 ^ d3; }\n", f);
        CHEQ(fclose(f), 0);

        CHEQ(th_run(BC_BIN " --nvidia-sass build/iss411f.cu -o build/iss411f.sass",
                    obuf, TH_BUFSZ), 0);
        CHECK(is_file("build/iss411f.sass") > 0);
        p = strstr(sbuf, "23c ");
        CHNE(p, NULL);
        while (p > sbuf && p[-1] != '\n') p--;
        CHEQ(sscanf(p, "%x %llx %llx", &at, &a, &b), 3);
        CHEQ((a >> 16) & 3u, 0u);
        CHEQ((a >> 24) & 3u, 0u);
        CHEQ((a >> 32) & 1u, 0u);
        CHEQ((b >> 46) & 63u, 63u);
        reg[i] = (unsigned)(a >> 24) & 0xFFu;
    }
    CHECK(reg[1] >= reg[0] + 2u + 2u * 10u);

    for (int i = 0; i < 2; i++) {
        f = fopen("build/iss411f.cu", "w");
        CHNE(f, NULL);
        fputs("__global__ void k(int *o) { int d0 = o[0], d1 = o[1],\n"
              "d2 = o[2], d3 = o[3], a = o[4], b = o[5];\n", f);
        fputs(i == 0
              ? "asm(\"mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32\"\n"
                "\" {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\"\n"
              : "asm(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32\"\n"
                "\" {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n", f);
        fputs(": \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3)\n"
              ": \"r\"(a), \"r\"(b), \"r\"(a)", f);
        fputs(i == 0 ? "" : ", \"r\"(b), \"r\"(a), \"r\"(b)", f);
        fputs("); o[0] = d0 + d1 + d2 + d3; }\n", f);
        CHEQ(fclose(f), 0);
        CHEQ(th_run(BC_BIN " --nvidia-sass build/iss411f.cu -o build/iss411f.sass",
                    obuf, TH_BUFSZ), 0);
        CHECK(is_file("build/iss411f.sass") > 0);
        p = strstr(sbuf, "237 ");
        CHNE(p, NULL);
        CHEQ(sscanf(p, "237 %llx", &b), 1);
        CHEQ((b >> 11) & 1u, (unsigned)i);
    }
}

static void iss411(void)
{
    static void (*const part[6])(void) = { iss411a, iss411b, iss411c,
                                           iss411d, iss411e, iss411f };
    int f = nfail;

    for (int i = 0; i < 6; i++) {
        part[i]();
        if (nfail != f) return;
    }
    PASS();
}
TH_REG("iss", 411, "SASS printf, predicates, frames and MMA", iss411)

/* RDNA 1 shares GFX10's encodings for everything Booth emits, but the three
 * parts carry their own ELF machine ids. Check the flags reach the assembly
 * and the code object, and that the table dispatch does not fall through to
 * GFX11, whose renumbered opcodes would assemble into a different machine. */
static void iss332(void)
{
    static const char *const names[] = { "gfx1010", "gfx1011", "gfx1012" };
    static const uint32_t machs[] = { 0x33, 0x34, 0x35 };
    char cmd[256], path[64];
    unsigned char eh[52];
    FILE *f;

    for (int i = 0; i < 3; i++) {
        snprintf(cmd, sizeof cmd, "%s --amdgpu --%s tests/shared/kernels/vector_add.cu "
                 "-o build/iss332.s", BC_BIN, names[i]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        f = fopen("build/iss332.s", "rb");
        CHECK(f != NULL);
        size_t n = fread(obuf, 1, TH_BUFSZ - 1, f);
        fclose(f);
        obuf[n] = '\0';
        snprintf(path, sizeof path, "amdgcn-amd-amdhsa--%s", names[i]);
        CHNE(strstr(obuf, path), NULL);

        snprintf(cmd, sizeof cmd, "%s --amdgpu-bin --%s tests/shared/kernels/vector_add.cu "
                 "-o build/iss332.hsaco", BC_BIN, names[i]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        f = fopen("build/iss332.hsaco", "rb");
        CHECK(f != NULL);
        CHECK(fread(eh, 1, sizeof eh, f) == sizeof eh);
        fclose(f);
        CHEQ(eh[0], 0x7F); CHEQ(eh[1], 'E'); CHEQ(eh[2], 'L'); CHEQ(eh[3], 'F');
        CHEQ((uint32_t)eh[48] | ((uint32_t)eh[49] << 8) |
             ((uint32_t)eh[50] << 16) | ((uint32_t)eh[51] << 24), machs[i]);
    }

    CHEQ(th_run(BC_BIN " --ir --amdgpu --gfx1010 --no-cfold tests/shared/kernels/test_warp_size.cu",
                obuf, TH_BUFSZ), 0);
    CHNE(strstr(obuf, "icmp eq i32 32, 32"), NULL);

    amd_module_t *A = calloc(1, sizeof *A);
    CHECK(A != NULL);
    A->target = AMD_TARGET_GFX1010;
    A->mfuncs[0].first_block = 0;
    A->mfuncs[0].num_blocks  = 1;
    A->num_mfuncs = 1;
    A->mblocks[0].first_inst = 0;
    A->mblocks[0].num_insts  = 1;
    A->num_mblocks = 1;
    A->num_minsts = 1;
    minst_t *mi = &A->minsts[0];
    mi->op = AMD_S_ANDN2_B32;
    mi->num_defs = 1;
    mi->num_uses = 2;
    mi->operands[0].kind = MOP_SGPR; mi->operands[0].reg_num = 7;
    mi->operands[1].kind = MOP_SGPR; mi->operands[1].reg_num = 2;
    mi->operands[2].kind = MOP_SGPR; mi->operands[2].reg_num = 3;
    encode_function(A, 0);
    uint32_t w;
    memcpy(&w, A->code, 4);
    /* 0x14 is GFX10's s_andn2_b32; GFX11 keeps it at 0x22. */
    CHEQX(w, 0x8A070302u);
    free(A);
    PASS();
}
TH_REG("iss", 332, "RDNA 1 uses GFX10 codes with its own ELF ids", iss332)

static int is_fnd(const char *fn, char *out, int cap, const char *tgt, const char *src)
{
    char cmd[160], lab[32];
    snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu --%s -O2 tests/shared/kernels/%s", tgt, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    snprintf(lab, sizeof lab, "\n%s:\n", fn);
    const char *p = strstr(obuf, lab);
    const char *e = p ? strstr(p, "s_endpgm") : NULL;
    if (!e || e - p >= cap) return 0;
    memcpy(out, p, (size_t)(e - p));
    out[e - p] = '\0';
    return 1;
}

static const char *is_tgt[] = { "gfx1100", "gfx1030", "gfx90a", "gfx942", "gfx1010" };

static void iss406(void)
{
    static char fn[1 << 13];
    for (int i = 0; i < 4; i++) {
        CHECK(is_fnd("k", fn, (int)sizeof fn, is_tgt[i], "iss406.cu"));
        const char *was = strstr(fn, ", 7\n");
        const char *mask = strstr(fn, "s_and_saveexec");
        const char *now = strstr(fn, ", 22\n");
        const char *all = strstr(fn, "    s_or_b");
        CHECK(was && mask && now && all);
        CHECK(was < mask && mask < now && now < all);
        CHECK(strstr(fn, "s_nop") == NULL);
        CHECK(strstr(fn, "v_cndmask") == NULL);
    }
    PASS();
}
TH_REG("iss", 406, "amd phi copies come before the mask", iss406)

static void iss407(void)
{
    static char fn[1 << 13];
    for (int i = 0; i < 4; i++) {
        int r[256], n = 0, swp = 0;
        CHECK(is_fnd("swap", fn, (int)sizeof fn, is_tgt[i], "iss407.cu"));
        for (int j = 0; j < 256; j++) r[j] = j;
        const char *p = strstr(fn, "    s_add_i32");
        CHNE(p, NULL);
        for (int g = 0; g < 16 && p; g++) {
            int d, v;
            if (sscanf(p, " v_mov_b32 v%d, v%d", &d, &v) == 2) {
                CHECK(d >= 0 && d < 256 && v >= 0 && v < 256);
                r[d] = r[v];
                n++;
            }
            p = strchr(p, '\n');
            if (p) p++;
            if (p && strncmp(p, "    s_branch", 12) == 0) break;
        }
        for (int j = 0; j < 256; j++)
            if (r[j] != j && r[r[j]] == j) swp++;
        CHEQ(n, 3);
        CHEQ(swp, 2);

        int a, b, c, d;
        CHECK(is_fnd("lost", fn, (int)sizeof fn, is_tgt[i], "iss407.cu"));
        p = strstr(fn, "\n.LBB");
        p = p ? strstr(p + 1, "\n.LBB") : NULL;
        CHNE(p, NULL);
        CHEQ(sscanf(p + 1, ".LBB%d: v_mov_b32 v%d, v%d", &a, &b, &c), 3);
        p = strstr(p, "v_add");
        CHNE(p, NULL);
        CHEQ(sscanf(p, "%*s v%d", &d), 1);
        CHEQ(d, c);
        CHNE(b, c);
    }
    PASS();
}
TH_REG("iss", 407, "amd phi copies swap and keep the old value", iss407)

static void iss375(void)
{
    static char fn[1 << 13];
    for (int i = 0; i < 4; i++) {
        CHECK(is_fnd("wdiv", fn, (int)sizeof fn, is_tgt[i], "iss375.cu"));
        CHECK(strstr(fn, "s_add_i32") == NULL);
        CHECK(strstr(fn, "v_add") != NULL);

        CHECK(is_fnd("ddiv", fn, (int)sizeof fn, is_tgt[i], "iss375.cu"));
        const char *save = strstr(fn, "s_and_saveexec");
        const char *add  = strstr(fn, "v_add");
        const char *drop = strstr(fn, i == 0 ? "s_and_not1_b32" : "s_andn2_b");
        const char *back = drop ? strstr(drop, "s_branch") : NULL;
        const char *all  = strstr(fn, "    s_or_b");
        CHECK(save && add && drop && back && all);
        CHECK(save < add && add < drop && back < all);
        CHECK(strstr(fn, "s_add_i32") == NULL);
    }
    PASS();
}
TH_REG("iss", 375, "#375 amd lanes count their own trips", iss375)

typedef struct {
    char ln[4096][80];
    int  n;
    char lb[512][16];
    int  at[512];
    int  nl;
} is_krn_t;

static is_krn_t dk_a, dk_b;
static char dk_txt[1 << 19], dk_out[1 << 19];

static int dk_get(const char *t, const char *fn, is_krn_t *k)
{
    char lab[80];
    const char *p, *e;

    k->n = k->nl = 0;
    snprintf(lab, sizeof lab, "\n%s:\n", fn);
    p = strstr(t, lab);
    if (p == NULL) return 0;
    for (p += strlen(lab); (e = strchr(p, '\n')) != NULL && e > p; p = e + 1) {
        int w = (int)(e - p);
        if (strncmp(p, ".LBB", 4) == 0) {
            if (k->nl >= 512 || w > 16) return 0;
            snprintf(k->lb[k->nl], 16, "%.*s", w - 1, p);
            k->at[k->nl++] = k->n;
            continue;
        }
        if (strncmp(p, "    ;", 5) == 0) continue;
        if (strncmp(p, "    ", 4) != 0) break;
        if (p[4] == '.' && strncmp(p, "    .long", 9) != 0) break;
        if (k->n >= 4096 || w >= 80) return 0;
        snprintf(k->ln[k->n++], 80, "%.*s", w, p);
    }
    return k->n > 0;
}

static int dk_lab(const is_krn_t *k, const char *l)
{
    for (int i = 0; i < k->nl; i++)
        if (strcmp(k->lb[i], l) == 0) return k->at[i];
    return -1;
}

static int dk_same(const char *fn)
{
    if (!dk_get(dk_txt, fn, &dk_a) || !dk_get(dk_out, fn, &dk_b)) return 0;
    if (dk_a.n != dk_b.n) return 0;
    for (int i = 0; i < dk_a.n; i++) {
        const char *a = strstr(dk_a.ln[i], ".LBB"), *b = strstr(dk_b.ln[i], ".LBB");
        if (a == NULL || b == NULL) {
            if (strcmp(dk_a.ln[i], dk_b.ln[i]) != 0) return 0;
            continue;
        }
        if (a - dk_a.ln[i] != b - dk_b.ln[i]) return 0;
        if (strncmp(dk_a.ln[i], dk_b.ln[i], (size_t)(a - dk_a.ln[i])) != 0) return 0;
        if (dk_lab(&dk_a, a) < 0 || dk_lab(&dk_a, a) != dk_lab(&dk_b, b)) return 0;
    }
    return 1;
}

static int dk_cmp(const char *src, const char *tgt)
{
    char cmd[256], fn[64];
    FILE *f;
    size_t n;
    int nk = 0;

    snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu-bin --%s %s -o build/iss444.hsaco", tgt, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu --%s %s -o build/iss444.s", tgt, src);
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    f = fopen("build/iss444.s", "r");
    if (f == NULL) return 0;
    n = fread(dk_txt, 1, sizeof dk_txt - 1, f);
    fclose(f);
    dk_txt[n] = '\0';
    if (th_run(BC_BIN " dump build/iss444.hsaco", dk_out, (int)sizeof dk_out) != 0) return 0;
    if (strstr(dk_out, tgt) == NULL) return 0;
    for (const char *p = dk_txt; (p = strstr(p, ".globl ")) != NULL; p++, nk++) {
        if (sscanf(p, ".globl %63s", fn) != 1 || !dk_same(fn)) {
            printf("  %s %s %s reads back differently\n", tgt, src, fn);
            return 0;
        }
    }
    return nk;
}

static int dk_cut(long keep, long at, unsigned w)
{
    unsigned char b[4];
    size_t n;
    FILE *f = fopen("build/iss444.hsaco", "rb");

    if (f == NULL) return 0;
    n = fread(dk_txt, 1, sizeof dk_txt, f);
    fclose(f);
    if (keep < 0) keep = (long)n;
    if (keep > (long)n || at + 4 > (long)n) return 0;
    for (int i = 0; i < 4; i++) b[i] = (unsigned char)(w >> (8 * i));
    if (at > 0) memcpy(dk_txt + at, b, 4);
    f = fopen("build/iss444.cut", "wb");
    if (f == NULL) return 0;
    n = fwrite(dk_txt, 1, (size_t)keep, f);
    return fclose(f) == 0 && n == (size_t)keep;
}

static long dk_end(void)
{
    static const unsigned char pg[4] = { 0x00, 0x00, 0xB0, 0xBF };
    FILE *f = fopen("build/iss444.hsaco", "rb");
    size_t n;

    if (f == NULL) return 0;
    n = fread(dk_txt, 1, sizeof dk_txt, f);
    fclose(f);
    for (size_t i = 0; i + 4 <= n; i += 4)
        if (memcmp(dk_txt + i, pg, 4) == 0) return (long)i;
    return 0;
}

static void dk_all(void)
{
    static const char *const src[] = {
        "tests/shared/kernels/notgpt.cu", "tests/shared/kernels/iss281.cu", "tests/shared/kernels/mymathhomework.cu",
        "tests/shared/kernels/test_bitcount.cu", "build/iss444.cu"
    };
    static const long keep[] = { 20, 63, 64, 500, 1500 };
    FILE *f = fopen("build/iss444.cu", "w");
    long at;

    CHNE(f, NULL);
    fputs("__global__ void one(int *o) { o[0] = \"alpha\"[1]; }\n"
          "__global__ void two(int *o) { o[0] = \"beta\"[threadIdx.x]; }\n", f);
    CHEQ(fclose(f), 0);

    CHEQ(dk_cmp("tests/shared/kernels/mfbf.cu", "gfx90a"), 1);
    CHEQ(dk_cmp("tests/shared/kernels/mfbf.cu", "gfx942"), 1);
    for (int t = 0; t < 5; t++)
        for (int i = 0; i < 5; i++) CHECK(dk_cmp(src[i], is_tgt[t]) > 0);

    CHEQ(dk_cmp("build/iss444.cu", "gfx1100"), 2);
    CHEQ(th_run(BC_BIN " dump build/iss444.hsaco two", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "\ntwo:\n"), NULL);
    CHNE(strstr(dk_out, ".amdhsa_kernel two\n"), NULL);
    CHNE(strstr(dk_out, ".k_args two\n"), NULL);
    CHNE(strstr(dk_out, ".Lgs1.str.1@rel32@lo+4"), NULL);
    CHEQ(strstr(dk_out, "one"), NULL);

    CHNE(th_run(BC_BIN " dump build/iss444.hsaco three", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "kath dump: "), NULL);
    CHNE(strstr(dk_out, "no kernel called three, it has one, two"), NULL);
    CHEQ(strstr(dk_out, "s_endpgm"), NULL);

    for (int i = 0; i < 5; i++) {
        CHECK(dk_cut(keep[i], 0, 0));
        CHNE(th_run(BC_BIN " dump build/iss444.cut", dk_out, (int)sizeof dk_out), 0);
        CHNE(strstr(dk_out, "kath dump: "), NULL);
        CHEQ(strstr(dk_out, "s_endpgm"), NULL);
    }

    at = dk_end();
    CHECK(at > 0);
    CHECK(dk_cut(-1, at, 0xB0001234u));
    CHEQ(th_run(BC_BIN " dump build/iss444.cut", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "    .insn sopk 0x0, s0, 0x1234\n"), NULL);
    CHECK(dk_cut(-1, at, 0xC0001234u));
    CHNE(th_run(BC_BIN " dump build/iss444.cut", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "    .long 0xc0001234\n"), NULL);
    CHNE(strstr(dk_out, "\ntwo:\n"), NULL);
}

typedef struct {
    char     f;
    unsigned v0, m0, v1, m1;
} is_pat_t;

static const is_pat_t is_pats[5][6] = {
    { { 'a', 0x0001FE00u, 0xFFFFFE00u, 0x00000064u, ~0u },
      { 'b', 0xDC510000u, ~0u,         0x00FC0000u, 0x00FFFF00u },
      { 'b', 0xDC690000u, ~0u,         0x00FC0000u, 0xFFFF0000u },
      { 'c', 0x9380FF00u, 0xFF80FF80u, 0x00080000u, ~0u },
      { 'd', 0x8B6A6A7Eu, ~0u,         0x98008081u, 0xFF80FFFFu },
      { 'd', 0x8D6A6A7Eu, ~0u,         0x98008180u, 0xFF80FFFFu } },
    { { 'a', 0x0001FE00u, 0xFFFFFE00u, 0x00000064u, ~0u },
      { 'b', 0xDC304000u, ~0u,         0x007D0000u, 0x00FFFF00u },
      { 'b', 0xDC704000u, ~0u,         0x007D0000u, 0xFFFF0000u },
      { 'c', 0x9400FF00u, 0xFF80FF80u, 0x00080000u, ~0u },
      { 'd', 0x876A6A7Eu, ~0u,         0x85008081u, 0xFF80FFFFu },
      { 'd', 0x896A6A7Eu, ~0u,         0x85008180u, 0xFF80FFFFu } },
    { { 'a', 0x7E0002FFu, 0xFE01FFFFu, 0x00000064u, ~0u },
      { 'b', 0xDC504000u, ~0u,         0x007F0000u, 0x00FFFF00u },
      { 'b', 0xDC704000u, ~0u,         0x007F0000u, 0xFFFF0000u },
      { 'c', 0x9300FF00u, 0xFF80FF80u, 0x00080000u, ~0u },
      { 'd', 0x86EA6A7Eu, ~0u,         0x85008081u, 0xFF80FFFFu },
      { 'd', 0x88EA6A7Eu, ~0u,         0x85008180u, 0xFF80FFFFu } },
    { { 'a', 0x7E0002FFu, 0xFE01FFFFu, 0x00000064u, ~0u },
      { 'b', 0xDC506000u, ~0u,         0x007F0000u, 0x00FFFF00u },
      { 'b', 0xDC706000u, ~0u,         0x007F0000u, 0xFFFF0000u },
      { 'c', 0x9300FF00u, 0xFF80FF80u, 0x00080000u, ~0u },
      { 'd', 0x86EA6A7Eu, ~0u,         0x85008081u, 0xFF80FFFFu },
      { 'd', 0x88EA6A7Eu, ~0u,         0x85008180u, 0xFF80FFFFu } },
    { { 'a', 0x0001FE00u, 0xFFFFFE00u, 0x00000064u, ~0u },
      { 'b', 0xDC304000u, ~0u,         0x007D0000u, 0x00FFFF00u },
      { 'b', 0xDC704000u, ~0u,         0x007D0000u, 0xFFFF0000u },
      { 'c', 0x9400FF00u, 0xFF80FF80u, 0x00080000u, ~0u },
      { 'd', 0x876A6A7Eu, ~0u,         0x85008081u, 0xFF80FFFFu },
      { 'd', 0x896A6A7Eu, ~0u,         0x85008180u, 0xFF80FFFFu } },
};

static size_t is_hso(const char *tgt, char f)
{
    char cmd[256];
    int w = snprintf(cmd, sizeof cmd, "%s --amdgpu-bin --%s tests/shared/kernels/iss444%c.cu "
                     "-o build/iss444.hsaco", BC_BIN, tgt, f);

    if (w <= 0 || (size_t)w >= sizeof cmd) return 0;
    remove("build/iss444.hsaco");
    if (th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    return is_file("build/iss444.hsaco");
}

static int is_pair(size_t n, const is_pat_t *p)
{
    for (size_t at = 0; at + 8 <= n; at += 4) {
        uint32_t w[2];
        memcpy(w, sbuf + at, sizeof w);
        if ((w[0] & p->m0) == p->v0 && (w[1] & p->m1) == p->v1) return 1;
    }
    return 0;
}

static void is_byts(void)
{
    static const char many[] = "amdhsa.kernels\xDC\x00\x11";

    for (int i = 0; i < 5; i++) {
        int seen = 0;
        size_t n;
        for (int j = 0; j < 6; j++) {
            n = is_hso(is_tgt[i], is_pats[i][j].f);
            CHECK(n > 64);
            CHECK(is_pair(n, &is_pats[i][j]));
        }
        n = is_hso(is_tgt[i], 'f');
        CHECK(n > 64);
        for (size_t at = 0; at + sizeof many - 1 <= n; at++)
            if (memcmp(sbuf + at, many, sizeof many - 1) == 0) seen++;
        CHEQ(seen, 1);
    }
}

#define AS_T(chip) ".amdgcn_target \"amdgcn-amd-amdhsa--" chip "\"\n"
#define AS_D ".amdhsa_kernel f\n.amdhsa_next_free_vgpr 11\n.amdhsa_next_free_sgpr 22\n"

static unsigned char as_a[1 << 20], as_b[1 << 20];

static size_t as_load(const char *path, unsigned char *b)
{
    FILE *f = fopen(path, "rb");
    size_t n;

    if (f == NULL) return 0;
    n = fread(b, 1, sizeof as_a, f);
    fclose(f);
    return n < sizeof as_a ? n : 0;
}

static int as_same(const char *p, const char *q)
{
    size_t n = as_load(p, as_a);
    return n > 64 && n == as_load(q, as_b) && memcmp(as_a, as_b, n) == 0;
}

static int as_src(const char *text)
{
    FILE *f = fopen("build/iss444.s", "wb");
    int ok;

    if (f == NULL) return -1;
    ok = fputs(text, f) >= 0;
    if (fclose(f) != 0 || !ok) return -1;
    remove("build/iss444.o");
    return th_run(BC_BIN " asm build/iss444.s -o build/iss444.o", obuf, TH_BUFSZ);
}

static int as_trip(const char *src, const char *tgt)
{
    static const char *const how[] = { "--amdgpu-bin", "--amdgpu" };
    static const char *const out[] = { "build/iss444.hsaco", "build/iss444c.s" };
    char cmd[256];

    for (int i = 0; i < 2; i++) {
        int w = snprintf(cmd, sizeof cmd, BC_BIN " %s --%s %s -o %s", how[i], tgt, src, out[i]);
        if (w <= 0 || (size_t)w >= sizeof cmd || th_run(cmd, obuf, TH_BUFSZ) != 0) return 0;
    }
    if (th_run(BC_BIN " asm build/iss444c.s -o build/iss444c.o", obuf, TH_BUFSZ) != 0) return 0;
    if (!as_same("build/iss444.hsaco", "build/iss444c.o")) return 0;
    if (th_run(BC_BIN " dump build/iss444.hsaco", dk_out, (int)sizeof dk_out) != 0) return 0;
    if (strstr(dk_out, "    .long ") != NULL || as_src(dk_out) != 0) return 0;
    return as_same("build/iss444.hsaco", "build/iss444.o");
}

static int as_kd(const char *path, uint32_t mask, const uint32_t *want)
{
    size_t n = as_load(path, as_a);
    int hit = 0;

    for (size_t i = 0; i + 64 <= n; i += 64) {
        uint32_t w[16];
        memcpy(w, as_a + i, sizeof w);
        if (w[3] == 0 && w[6] == 0 && w[10] == 0 && w[15] == 0 && (w[12] & mask) == want[0]
            && w[13] == want[1] && w[14] == want[2]) hit++;
    }
    return hit;
}

static void as_desc(void)
{
    static const uint32_t rd[] = { 0x68AF0081u, 0x84u, 0x408u };
    static const uint32_t rc[] = { 0x0CAF0000u, 0x84u, 0x408u };
    static const uint32_t cd[] = { 0x00AF0000u, 0x84u, 0x8u };
    static const char *const src[] = {
        AS_T("gfx1030") "f:\ns_endpgm\n" AS_D, AS_T("gfx1100") "f:\ns_endpgm\n" AS_D,
        AS_T("gfx1010") "f:\ns_endpgm\n" AS_D
    };
    char text[1024], cmd[256];

    for (int i = 0; i < 3; i++) {
        int w = snprintf(text, sizeof text, "%s.amdhsa_user_sgpr_kernarg_segment_ptr 1\n"
                         ".amdhsa_system_sgpr_workgroup_id_x 1\n.amdhsa_float_denorm_mode_32 3\n"
                         ".amdhsa_workgroup_processor_mode 1\n.amdhsa_memory_ordered 1\n"
                         ".amdhsa_wavefront_size32 1\n"
                         ".end_amdhsa_kernel\n", src[i]);
        CHECK(w > 0 && (size_t)w < sizeof text);
        CHEQ(as_src(text), 0);
        CHEQ(as_kd("build/iss444.o", ~0u, rd), 1);
    }
    for (int i = 0; i < 5; i++) {
        int rdna = is_tgt[i][3] == '1', w;
        w = snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu-bin --%s tests/shared/kernels/iss281.cu "
                     "-o build/iss444.hsaco", is_tgt[i]);
        CHECK(w > 0 && (size_t)w < sizeof cmd);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        CHECK(as_kd("build/iss444.hsaco", 0xFFFFFC00u, rdna ? rc : cd) > 0);
    }
}

static const struct { const char *text, *want; } as_errs[] = {
    { AS_T("gfx1100") "f:\n\n foo v1\n", ":4: 'foo' is not an instruction" },
    { AS_T("gfx1100") ".frob\n", ":2: '.frob' is not a directive" },
    { AS_T("gfx1100") "f:\nv_mov_b32 q1, v2\n", ":3: 'q1' is not a register" },
    { AS_T("gfx1100") "f:\nv_mov_b32 v256, v2\n", ":3: there is no register v256" },
    { AS_T("gfx1100") "f:\nv_mov_b32 v1\n", ":3: this takes 2 operands, found 1" },
    { AS_T("gfx1100") "f:\nv_mov_b32 v1, v2 frob\n", ":3: 'frob' is not a modifier" },
    { AS_T("gfx1100") "f:\ns_branch .L1\ns_endpgm\n", ":3: there is no .L1" },
    { AS_T("gfx1100") "f:\ns_endpgm\nf:\n", ":4: f is already a label" },
    { AS_T("gfx1100") "f:\ns_and_b32 s1, 0x111, 0x222\n", ":3: one instruction carries at most one" },
    { AS_T("gfx1100") "f:\ns_mov_b32 s1, 0x123456789\n", ":3: expected a 32-bit number" },
    { AS_T("gfx1100") "f:\nds_read_b32 v1, v2 offset:65536\n", ":3: the offset 65536 is out of range" },
    { AS_T("gfx1100") "f:\n.insn frob 1, v1\n", ":3: 'frob' is not an instruction format" },
    { AS_T("gfx1100") "f:\ns_endpgm\n" AS_D ".amdhsa_frob 1\n", ":7: '.amdhsa_frob' is not a descriptor" },
    { AS_T("gfx1100") "f:\ns_endpgm\n" AS_D, ":7: the file ends before .end_amdhsa_kernel" },
    { AS_T("gfx1100") "f:\ns_endpgm\n.k_args f\n.k_frob\n", ":5: expected .k_arg or .k_end" },
    { AS_T("gfx1100") "f:\ns_endpgm\n.k_args f\n.k_arg offset:0 size:8 kind:frob\n",
      ":5: 'frob' is not a kind of argument" },
    { AS_T("gfx1100") "f:\ns_endpgm\n.k_args f\n.k_end\n", ":4: f has arguments and no descriptor" },
    { "\n" AS_T("gfx9999"), ":2: Booth has no encodings for 'gfx9999'" },
    { AS_T("gfx90a") "f:\nv_add_nc_u32 v1, v2, v3\n", ":3: v_add_nc_u32 is the name on a newer chip" },
    { AS_T("gfx90a") "f:\nglobal_load_b32 v1, v2, s[2:3]\n", ":3: global_load_b32 is the name on a newer" },
    { AS_T("gfx1010") "f:\nglobal_load_b32 v1, v2, s[2:3]\n", ":3: global_load_b32 is the name on a newer" },
    { AS_T("gfx1030") "f:\nglobal_load_b32 v1, v2, s[2:3]\n", ":3: global_load_b32 is the name on a newer" },
    { AS_T("gfx1010") "f:\nglobal_load_dword v1, v2, s[2:3] offset:2048\n", ":3: the offset 2048 is out" },
    { AS_T("gfx1010") "f:\ns_endpgm\n" AS_D ".amdhsa_reserve_xnack_mask 0\n",
      ":7: on gfx1010 this is always 1" },
};

static void as_all(void)
{
    static const char *const src[] = {
        "tests/shared/kernels/iss281.cu", "tests/shared/kernels/mymathhomework.cu", "tests/shared/kernels/test_bitcount.cu",
        "tests/shared/kernels/iss444a.cu", "tests/shared/kernels/iss444b.cu", "tests/shared/kernels/iss444f.cu"
    };
    static const char fn[] = AS_T("gfx1100")
        "; a routine\n.globl mull\n.type mull,@function\nmull:\n"
        "v_mul_lo_u32 v0, v0, v1 // low half\ns_setpc_b64 s[30:31]\n";
    static const char ins[] = AS_T("gfx1100")
        "f:\n.insn vop2 0x3d, v1, s2, v3\n.insn sopk 0x1c, s4, 0x1234\n"
        ".insn global 0x7f, v1, v2, v3, off offset:-8 glc\n.long 0xc0001234, 1\ns_endpgm\n";
    static const uint32_t old[] = { 0x4A020702u, 0xDC520000u, 0x01020002u, 0xBFB00000u };

    for (int t = 0; t < 5; t++)
        for (int i = 0; i < 6; i++) CHECK(as_trip(src[i], is_tgt[t]));
    CHECK(as_trip("tests/shared/kernels/mfbf.cu", "gfx942"));

    CHEQ(as_src(fn), 0);
    CHEQ(th_run(BC_BIN " dump build/iss444.o", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "\nmull:\n    v_mul_lo_u32 v0, v0, v1\n    s_setpc_b64 s[30:31]\n"), NULL);
    CHEQ(strstr(dk_out, ".amdhsa_"), NULL);

    CHEQ(as_src(AS_T("gfx1100") "f:\nv_add_u32_e32 v1, v2, v3\n"
                "global_load_dword v1, v2, s[2:3]\ns_endpgm\n"), 0);
    CHECK(as_load("build/iss444.o", as_a) > 64);
    {
        int hit = 0;
        for (size_t i = 0; i + sizeof old <= sizeof as_a; i += 4)
            if (memcmp(as_a + i, old, sizeof old) == 0) hit++;
        CHEQ(hit, 1);
    }

    CHEQ(as_src(ins), 0);
    CHECK(as_load("build/iss444.o", as_b) > 64);
    CHNE(th_run(BC_BIN " dump build/iss444.o", dk_out, (int)sizeof dk_out), 0);
    CHNE(strstr(dk_out, "    .insn vop2 0x3d, v1, s2, v3\n    .insn sopk 0x1c, s4, 0x1234\n"
                        "    .insn global 0x7f, v1, v2, v3, off offset:-8 glc\n"
                        "    .long 0xc0001234\n    .long 0x00000001\n"), NULL);
    remove("build/iss444i.o");
    CHEQ(rename("build/iss444.o", "build/iss444i.o"), 0);
    {
        char *end = strstr(dk_out, "    s_endpgm\n");
        CHNE(end, NULL);
        end[13] = '\0';
        CHEQ(as_src(dk_out), 0);
    }
    CHECK(as_same("build/iss444i.o", "build/iss444.o"));
    remove("build/iss444i.o");

    for (size_t i = 0; i < sizeof as_errs / sizeof as_errs[0]; i++) {
        CHNE(as_src(as_errs[i].text), 0);
        CHNE(strstr(obuf, "kath asm: build/iss444.s:"), NULL);
        CHNE(strstr(obuf, as_errs[i].want), NULL);
        CHECK(!is_file("build/iss444.o"));
    }
    as_desc();
}

static void iss444(void)
{
    dk_all();
    is_byts();
    as_all();
    PASS();
}
TH_REG("iss", 444, "kath dump and asm read and write AMD objects", iss444)

static void iss426(void)
{
    char cmd[256];

    for (int i = 0; i < 4; i++) {
        int one = 0, low = 0;
        int w = snprintf(cmd, sizeof cmd, "%s --amdgpu-bin --%s tests/shared/kernels/iss426.cu "
                         "-o build/iss426.hsaco", BC_BIN, is_tgt[i]);
        CHECK(w > 0 && (size_t)w < sizeof cmd);
        remove("build/iss426.hsaco");
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        size_t n = is_file("build/iss426.hsaco");
        CHECK(n > 64);
        for (size_t at = 0; at + 4 <= n; at += 4) {
            const unsigned char *b = (const unsigned char *)sbuf + at;
            if (b[1] != 0x02 || b[3] != 0x7E) continue;
            if (b[0] == 0xC1) one = 1;
            if (b[0] == 0xD0) low = 1;
        }
        CHECK(one && low);
    }
    PASS();
}
TH_REG("iss", 426, "amd writes -1 as -1", iss426)

/* The kernel descriptor is .rodata, the one PROGBITS section that is ALLOC
 * and nothing else. Returns its properties halfword, or -1. */
static int is_kcp(const char *path)
{
    static uint8_t b[65536];
    FILE *f = fopen(path, "rb");
    uint64_t so, off;
    uint16_t sn, kcp;
    size_t n;

    if (!f) return -1;
    n = fread(b, 1, sizeof b, f);
    fclose(f);
    if (n < 64) return -1;
    memcpy(&so, b + 40, 8);
    memcpy(&sn, b + 60, 2);
    for (uint64_t i = 0; i < sn && so + (i + 1) * 64 <= n; i++) {
        const uint8_t *sh = b + so + i * 64;
        uint32_t ty;
        uint64_t fl;

        memcpy(&ty, sh + 4, 4);
        memcpy(&fl, sh + 8, 8);
        memcpy(&off, sh + 24, 8);
        if (ty != 1u || fl != 2u || off + 64 > n) continue;
        memcpy(&kcp, b + off + 56, 2);
        return kcp;
    }
    return -1;
}

/* Each half of mbcnt counts 32 lanes, so wave32 wants the low one alone and
 * wave64 wants both. Bit 10 of the descriptor is what asks the card for
 * wave32, and without it lanes 32 to 63 turn up and all say 32. The CPU runs
 * one lane at a time and it is always lane 0, the same answer __ballot gives
 * there. */
static void iss67(void)
{
    static const struct { const char *cpu; int w64; } tg[] = {
        { "gfx90a", 1 }, { "gfx942", 1 }, { "gfx1030", 0 }, { "gfx1100", 0 }, { "gfx1200", 0 }
    };
    char cmd[128];
    int32_t o[8];
    FILE *f;
    size_t n;

    for (int i = 0; i < (int)(sizeof tg / sizeof tg[0]); i++) {
        int kcp;

        snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu --%s tests/shared/kernels/iss67.cu", tg[i].cpu);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        CHECK(strstr(obuf, "v_mbcnt_lo_u32_b32") != NULL);
        CHEQ(strstr(obuf, "v_mbcnt_hi_u32_b32") != NULL, tg[i].w64);
        CHECK(strstr(obuf, "exec") != NULL);

        snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu-bin --%s tests/shared/kernels/iss67.cu -o build/iss67.hsaco", tg[i].cpu);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        kcp = is_kcp("build/iss67.hsaco");
        CHECK(kcp >= 0);
        CHEQ((kcp >> 10) & 1, !tg[i].w64);
    }

    CHEQ(th_run(BC_BIN " --nvidia-sass tests/shared/kernels/iss67.cu -o build/iss67.sass", obuf, TH_BUFSZ), 0);
    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/shared/kernels/iss67.cu -o build/iss67.ptx", obuf, TH_BUFSZ), 0);
    f = fopen("build/iss67.ptx", "rb");
    CHECK(f != NULL);
    n = fread(obuf, 1, TH_BUFSZ - 1, f);
    fclose(f);
    obuf[n] = '\0';
    CHECK(strstr(obuf, "%laneid") != NULL);

    CHECK(is_run("tests/shared/kernels/iss67.cu", "", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 0);
    PASS();
}
TH_REG("iss", 67, "__lane_id is the lane in the wavefront", iss67)

typedef struct { int op, d; uint32_t k[3]; int r[3]; } dv_in_t;

static const char *const dv_ops[] = {
    "v_mov_b32", "v_not_b32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_min_u32", "v_max_u32",
    "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32", "v_xad_u32", "v_add3_u32", "v_bfi_b32",
    "v_alignbit_b32", "s_mov_b32", "s_sub_u32", "s_sub_co_u32", "s_cbranch_scc0", "s_setpc_b64"
};

static int dv_arg(const char *s, uint32_t *k)
{
    char *e;
    long r = -1;

    if (s[0] == 'v') r = strtol(s + 1, &e, 10);
    else if (s[0] == 's') r = 256 + strtol(s + 1, &e, 10);
    else *k = (uint32_t)strtoll(s, &e, 0);
    return *e == '\0' && r < 512 ? (int)r : -2;
}

static int dv_get(const char *fn, dv_in_t *in, int cap)
{
    char tag[32], op[32], a[4][16];
    const char *p;
    int n = 0;

    snprintf(tag, sizeof tag, "\n%s:\n", fn);
    p = strstr(dk_out, tag);
    if (p == NULL || strstr(p + 1, tag) != NULL) return 0;
    for (p = strchr(p + 1, '\n'); p != NULL && n < cap; p = strchr(p + 1, '\n')) {
        int c, o = 0;
        if (p[1] == '.') { in[n++].op = -1; continue; }
        c = sscanf(p + 1, " %31s %15[^,\n], %15[^,\n], %15[^,\n], %15[^,\n]", op, a[0], a[1], a[2], a[3]);
        while (o < 19 && strcmp(op, dv_ops[o]) != 0) o++;
        if (c < 2 || o == 19) return 0;
        in[n].op = o;
        if (o == 18) return strcmp(a[0], "s[88:89]") == 0 ? n + 1 : 0;
        in[n].d = o == 17 ? 0 : dv_arg(a[0], &in[n].k[0]);
        for (int i = 0; i < 3; i++) {
            in[n].k[i] = 0;
            in[n].r[i] = i + 2 < c ? dv_arg(a[i + 1], &in[n].k[i]) : -1;
            if (in[n].r[i] == -2 || in[n].d < 0) return 0;
        }
        n++;
    }
    return 0;
}

static uint32_t dv_alu(int op, uint32_t a, uint32_t b, uint32_t c)
{
    switch (op) {
    case 0: case 14: return a;
    case 1:  return ~a;
    case 2:  return a & b;
    case 3:  return a | b;
    case 4:  return a ^ b;
    case 5:  return a < b ? a : b;
    case 6:  return a > b ? a : b;
    case 7:  return b << (a & 31);
    case 8:  return b >> (a & 31);
    case 9:  return (b >> (a & 31)) | ((b >> 31) != 0 && (a & 31) != 0 ? ~0u << (32 - (a & 31)) : 0);
    case 10: return (a ^ b) + c;
    case 11: return a + b + c;
    case 12: return (a & b) | (~a & c);
    case 13: return (uint32_t)((((uint64_t)a << 32) | b) >> (c & 31));
    default: return a - b;
    }
}

static int dv_run(const dv_in_t *in, int n, uint64_t x, uint64_t y, uint64_t *q)
{
    uint32_t r[512];
    int scc = 0, top = 0, pc = 0;

    for (int i = 0; i < 512; i++) r[i] = 0xA5A50000u + (uint32_t)i;
    r[0] = (uint32_t)x; r[1] = (uint32_t)(x >> 32);
    r[4] = (uint32_t)y; r[5] = (uint32_t)(y >> 32);
    for (int g = 0; g < 4096 && pc < n; g++) {
        const dv_in_t *t = &in[pc++];
        uint32_t k[3];
        if (t->op == -1) { top = pc; continue; }
        if (t->op == 17) { if (!scc) pc = top; continue; }
        if (t->op == 18) break;
        for (int i = 0; i < 3; i++) k[i] = t->r[i] < 0 ? t->k[i] : r[t->r[i]];
        if (t->op > 14) scc = k[0] < k[1];
        r[t->d] = dv_alu(t->op, k[0], k[1], k[2]);
    }
    for (int i = 10; i < 512; i++)
        if (i != 256 + 86 && r[i] != 0xA5A50000u + (uint32_t)i) return 0;
    *q = (uint64_t)r[3] << 32 | r[2];
    return pc == n;
}

static uint64_t dv_ref(int f, uint64_t x, uint64_t y)
{
    int nx = f > 1 && (x >> 63) != 0, ny = f > 1 && (y >> 63) != 0;
    uint64_t a = nx ? 0 - x : x, b = ny ? 0 - y : y, r;

    if (y == 0) return 0;
    r = (f & 1) != 0 ? a % b : a / b;
    return ((f & 1) != 0 ? nx : nx != ny) ? 0 - r : r;
}

static void dv_nums(void)
{
    static const char *const fn[] = { "__udiv64", "__urem64", "__sdiv64", "__srem64" };
    static const uint64_t ed[] = {
        0, 1, 2, 3, 10, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x100000000u, 0x123456789ABCDEFu,
        0x7FFFFFFFFFFFFFFFu, 0x8000000000000000u, 0x8000000000000001u, 0xFFFFFFFF00000000u,
        0xFFFFFFFFFFFFFFFEu, 0xFFFFFFFFFFFFFFFFu
    };
    static dv_in_t in[128];

    for (int f = 0; f < 4; f++) {
        uint64_t s = 280, got = 0;
        int n = dv_get(fn[f], in, 128);
        CHECK(n > 0);
        for (int i = 0; i < 556; i++) {
            uint64_t x = ed[i & 15], y = ed[(i >> 4) & 15];
            if (i >= 256) {
                s = s * 6364136223846793005u + 1442695040888963407u;
                x = s ^ (s >> 31);
                s = s * 6364136223846793005u + 1442695040888963407u;
                y = (s ^ (s >> 33)) >> (i & 63);
            }
            CHECK(dv_run(in, n, x, y, &got));
            CHECK(got == dv_ref(f, x, y));
        }
    }
}

static void iss280(void)
{
    static const char *const tgt[] = {
        "gfx90a", "gfx942", "gfx1010", "gfx1030", "gfx1100", "gfx1150", "gfx1200"
    };

    for (int t = 0; t < 7; t++) {
        int n = 0;
        CHECK(as_trip("tests/shared/kernels/iss280a.cu", tgt[t]));
        for (const char *p = dk_out; (p = strstr(p, "s_swappc_b64 s[88:89], s[88:89]")) != NULL; p++) n++;
        CHEQ(n, 6);
        CHEQ(strstr(dk_out, ".amdhsa_kernel __"), NULL);
        dv_nums();
        CHECK(as_trip("tests/shared/kernels/iss280b.cu", tgt[t]));
        CHEQ(strstr(dk_out, "div64"), NULL);
    }
    CHNE(th_run(BC_BIN " --amdgpu-bin --gfx1100 --ssa-ra tests/shared/kernels/iss280a.cu -o build/iss280.o",
                obuf, TH_BUFSZ), 0);
    CHNE(strstr(obuf, "a 64-bit divide under --ssa-ra"), NULL);
    PASS();
}
TH_REG("iss", 280, "amd divides 64-bit integers", iss280)

static void iss308(void)
{
    int32_t a[8], b[8], tiny, near;
    float f[8], t = 50.0f * 2e-12f, n = 50.0f * 2e-8f;

    CHECK(is_obj("tests/shared/kernels/iss308.cu", "dvmix", "", "i32:308", a));
    CHECK(is_obj("tests/shared/kernels/iss308.cu", "dvmix", "--plain div", "i32:308", b));
    for (int i = 0; i < 8; i++) CHEQ(a[i], b[i]);
    CHNE(a[0], 0);
    CHECK(is_obj("tests/shared/kernels/iss308.cu", "dvzero", "--plain div", "i32:0", b));
    for (int i = 0; i < 4; i++) CHEQ(b[i], 0);
    CHEQ(b[4], (int32_t)0x80000000);
    CHEQ(b[5], 0);
    CHEQ(b[6], 7);
    CHEQ(th_run(BC_BIN " --ir --plain div tests/shared/kernels/iss308.cu", obuf, TH_BUFSZ), 0);
    CHEQ(strstr(obuf, "div"), NULL);
    CHEQ(strstr(obuf, "rem"), NULL);
    CHNE(th_run(BC_BIN " --ir --plain sausage tests/shared/kernels/iss308.cu", obuf, TH_BUFSZ), 0);

    CHECK(is_obj("tests/shared/kernels/iss308m.cu", "dvmath", "", "f32:50 f32:-2", b));
    memcpy(f, b, sizeof f);
    memcpy(&tiny, &t, sizeof tiny);
    memcpy(&near, &n, sizeof near);
    CHECK(f[0] == 1.0f);
    CHECK(f[1] == -1.0f);
    CHECK(f[2] == 4.0f);
    CHECK(f[3] == -8.0f);
    CHECK(f[4] == 1.0f);
    CHEQ(b[5], tiny);
    CHEQ(b[6], tiny);
    CHECK(b[7] - near <= 4 && near - b[7] <= 4);
    CHEQ(th_run(BC_BIN " --ir tests/shared/kernels/iss308m.cu > build/iss308.bir", obuf, TH_BUFSZ), 0);
    CHEQ(th_run(BC_BIN " --bir-in --ir build/iss308.bir", obuf, TH_BUFSZ), 0);
    CHNE(strstr(obuf, "prim tanh"), NULL);
    CHNE(strstr(obuf, "prim pow"), NULL);
    CHNE(strstr(obuf, "prim expm1"), NULL);
    CHNE(strstr(obuf, "prim log1p"), NULL);
    PASS();
}
TH_REG("iss", 308, "#308 plain bodies give the right answers", iss308)

static void iss459(void)
{
    static const char *const want[] = {
        "= p2 == -2;", "= p2 > -5;", "= p2 / -2;", "= -9 >> v", " + (-1);",
        "as_type<float>(-1082130432)", "as_type<float>((-2147483647 - 1))",
        "= p1 < 4294967280;", "= p1 / 4026531840;", "= p1 % 4026531840;",
        "= 4026531840 >> v", "= p1 * 4026531841;", "= p1 / 4294967280;",
        "= (long)(p1);", " < 2147483648;", " + (4294967295);", " + (255);", "= p1 < -3;",
        "as_type<float>(255)"
    };
    FILE *f;
    size_t n;

    CHEQ(th_run(BC_BIN " --metal tests/shared/kernels/iss459.cu -o build/iss459.metal", obuf, TH_BUFSZ), 0);
    f = fopen("build/iss459.metal", "rb");
    CHECK(f != NULL);
    n = fread(obuf, 1, TH_BUFSZ - 1, f);
    fclose(f);
    obuf[n] = '\0';
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++)
        CHECK(strstr(obuf, want[i]) != NULL);
    PASS();
}
TH_REG("iss", 459, "Metal constants keep their sign", iss459)
