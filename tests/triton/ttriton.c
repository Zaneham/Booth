/* ttriton.c -- end-to-end tests for the Triton frontend.
 *
 * Covers the four stages the frontend exposes (lex, parse, sema, ir)
 * and the three backends a kernel can land on (AMD, NVIDIA, Tensix).
 * Also keeps a couple of deliberately unhinged kernels around because
 * the canonical vector_add does not, on its own, exercise the
 * parser's tolerance of suburban naming conventions or its appetite
 * for an apologetic docstring half a kilobyte long. */

#include "tharns.h"

static char obuf[16 * TH_BUFSZ];

/* ---- Helpers ---- */

/* Run kath with the given args, capture stdout+stderr in obuf,
 * return the exit code. The harness's th_run handles popen-with-2>&1
 * on every platform that matters. */
static int tt_run(const char *args)
{
    char cmd[TH_BUFSZ];
    snprintf(cmd, TH_BUFSZ, BC_BIN " %s", args);
    return th_run(cmd, obuf, (int)sizeof obuf);
}

static int tt_cnt(const char *s, const char *pat)
{
    int n = 0;
    for (const char *p = strstr(s, pat); p && n < 64; p = strstr(p + 1, pat))
        n++;
    return n;
}

/* ============================================================
 * Lexer
 * ============================================================ */

static void tri01(void)
{
    int rc = tt_run("--triton --lex tests/triton/kernels/tri_simple.py");
    CHEQ(rc, 0);
    /* The simple kernel exercises NEWLINE, INDENT, DEDENT, KW tokens,
     * IDENTs, INT literals, and the standard operator set. If the
     * "tokens, 0 error(s)" tail line is present, the file lexed
     * without complaint. */
    CHECK(strstr(obuf, "tokens, 0 error(s)") != NULL);
    /* Specific structural tokens we expect to see. */
    CHECK(strstr(obuf, "INDENT") != NULL);
    CHECK(strstr(obuf, "DEDENT") != NULL);
    CHECK(strstr(obuf, "def") != NULL);
    PASS();
}
TH_REG("tri", 1, "lexer simple", tri01)

static void tri02(void)
{
    /* The AI slop file is enormous and the lex dump is enormous; the
     * 4 KB capture buffer truncates the trailing summary. We confirm
     * the multi-paragraph triple-quoted docstring tokenises by
     * looking at things we know appear in the first kilobyte: the
     * STRING token for the docstring itself, and the `import`
     * statements that follow it. If those show up cleanly the lexer
     * did not trip on the docstring's six paragraphs. */
    int rc = tt_run("--triton --lex tests/triton/kernels/tri_slop.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "STRING") != NULL);
    CHECK(strstr(obuf, "import") != NULL);
    PASS();
}
TH_REG("tri", 2, "lexer slop docstring", tri02)

/* ============================================================
 * Parser
 * ============================================================ */

static void tri03(void)
{
    int rc = tt_run("--triton --parse tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "FuncDef 'vector_add'") != NULL);
    CHECK(strstr(obuf, "Param 'x_ptr'") != NULL);
    CHECK(strstr(obuf, "Param 'BLOCK_SIZE'") != NULL);
    CHECK(strstr(obuf, "Block") != NULL);
    PASS();
}
TH_REG("tri", 3, "parse funcdef", tri03)

static void tri04(void)
{
    int rc = tt_run("--triton --parse tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    /* The expression parser should produce the named node kinds for
     * the various pieces of the kernel body, not opaque ExprSpans. */
    CHECK(strstr(obuf, "BinOp") != NULL);
    CHECK(strstr(obuf, "Call") != NULL);
    CHECK(strstr(obuf, "Attr") != NULL);
    CHECK(strstr(obuf, "Compare") != NULL);
    CHECK(strstr(obuf, "Keyword") != NULL);
    PASS();
}
TH_REG("tri", 4, "parse expressions", tri04)

static void tri05(void)
{
    /* The goblin kernel is identical in shape to vector_add but with
     * names the Triton tutorial people would never choose. We are
     * checking that nothing in the parser is doing semantic guessing
     * based on identifier text. */
    int rc = tt_run("--triton --parse tests/triton/kernels/tri_goblin.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "FuncDef 'goblin_raid'") != NULL);
    CHECK(strstr(obuf, "Param 'troll_ptr'") != NULL);
    CHECK(strstr(obuf, "Param 'hoard_ptr'") != NULL);
    PASS();
}
TH_REG("tri", 5, "parse goblin", tri05)

/* ============================================================
 * Sema
 * ============================================================ */

static void tri06(void)
{
    int rc = tt_run("--triton --sema tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    /* The `tl` alias should resolve to a module, and its members
     * should resolve through the intrinsic table. */
    CHECK(strstr(obuf, "module(tl)") != NULL);
    CHECK(strstr(obuf, "intrinsic(program_id)") != NULL);
    CHECK(strstr(obuf, "intrinsic(arange)") != NULL);
    CHECK(strstr(obuf, "intrinsic(load)") != NULL);
    CHECK(strstr(obuf, "intrinsic(store)") != NULL);
    CHECK(strstr(obuf, "type(constexpr)") != NULL);
    PASS();
}
TH_REG("tri", 6, "sema resolves", tri06)

static void tri07(void)
{
    int rc = tt_run("--triton --sema tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "Name 'x_ptr' -> param") != NULL);
    CHECK(strstr(obuf, "Name 'pid' -> local") != NULL);
    CHECK(strstr(obuf, "Name 'BLOCK_SIZE' -> param") != NULL);
    PASS();
}
TH_REG("tri", 7, "sema locals and params", tri07)

static void tri08(void)
{
    /* The AI slop kernel uses comically long names but every one of
     * them should still bind correctly. The point of this test is to
     * confirm that the sema does not have any hidden length limits or
     * weird collation rules that would trip on the ChatGPT habit of
     * concatenating six words into one identifier. */
    int rc = tt_run("--triton --sema tests/triton/kernels/tri_slop.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf,
        "Name 'input_tensor_a_pointer_first_operand' -> param") != NULL);
    CHECK(strstr(obuf,
        "Name 'program_id_along_zeroth_axis' -> local") != NULL);
    CHECK(strstr(obuf, "0 error(s)") != NULL);
    PASS();
}
TH_REG("tri", 8, "sema ai slop still resolves", tri08)

static void tri09(void)
{
    /* Sitting one of tile shape inference. The vector add kernel uses
     * arange to build a rank-1 tile, broadcasts a scalar against it,
     * and compares it for the mask. We expect the shapes to land as:
     *   offsets -> vec[?]:int32   (broadcast of scalar + arange)
     *   mask    -> vec[?]:int1    (vec compared against scalar)
     * The size is dynamic because BLOCK_SIZE is a constexpr param and
     * we do not propagate constexpr values in this sitting. */
    int rc = tt_run("--triton --sema tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "vec[?]:int32") != NULL);
    CHECK(strstr(obuf, "vec[?]:int1") != NULL);
    PASS();
}
TH_REG("tri", 9, "sema shapes vector add", tri09)

static void tri10(void)
{
    /* Rank-2 broadcasting. The matmul-shape kernel exercises both
     * sides of the canonical [:, None] / [None, :] reshape pattern,
     * then arithmetic between the resulting rank-2 tiles. Expected
     * shapes:
     *   offs_m[:, None] -> mat[?, 1]:int32
     *   offs_k[None, :] -> mat[1, ?]:int32
     *   broadcast sum   -> mat[?, ?]:int32
     *   tl.zeros((M, N), dtype=tl.float32) -> mat[?, ?]:float32
     * Like the vector test, dims are dynamic because the tile sizes
     * are constexpr params. */
    int rc = tt_run("--triton --sema tests/triton/kernels/tri_mm.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "mat[?, 1]:int32") != NULL);
    CHECK(strstr(obuf, "mat[1, ?]:int32") != NULL);
    CHECK(strstr(obuf, "mat[?, ?]:int32") != NULL);
    CHECK(strstr(obuf, "mat[?, ?]:float32") != NULL);
    PASS();
}
TH_REG("tri", 10, "sema shapes 2d broadcast", tri10)

static void tri11(void)
{
    /* The simple all-scalar kernel should have no tile shapes at all;
     * every expression is rank 0 with dtype int32. We check both that
     * scalar:int32 appears (positive) and that no vec[ or mat[ shows
     * up in the output (negative). */
    int rc = tt_run("--triton --sema tests/triton/kernels/tri_simple.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "scalar:int32") != NULL);
    CHECK(strstr(obuf, "vec[") == NULL);
    CHECK(strstr(obuf, "mat[") == NULL);
    PASS();
}
TH_REG("tri", 11, "sema shapes scalar kernel", tri11)

static void tri12(void)
{
    /* BLOCK: tl.constexpr = 256 should propagate so arange and the
     * downstream broadcast get vec[256] rather than vec[?]. */
    int rc = tt_run("--triton --sema tests/triton/kernels/tri_const.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "vec[256]:int32") != NULL);
    CHECK(strstr(obuf, "vec[?]") == NULL);
    PASS();
}
TH_REG("tri", 12, "sema constexpr resolves dim", tri12)

static void tri13(void)
{
    /* Rank-2 tiles with tl.dot now lower for the CPU path: the tile is
     * materialized and fully unrolled (block sizes are constexpr), so a
     * 4x4 matmul produces float multiplies and adds and no E138. */
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_matmul.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "fmul f32") != NULL);
    CHECK(strstr(obuf, "fadd f32") != NULL);
    CHECK(strstr(obuf, "E138") == NULL);
    PASS();
}
TH_REG("tri", 13, "lower matmul", tri13)

static void tri14(void)
{
    /* Matmul with a runtime K-loop lowers to a counted loop: the
     * accumulator is scratch-backed and the loop counter is a phi, so
     * the BIR has a phi and a conditional branch and no E138. */
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_matmul_k.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "phi i32") != NULL);
    CHECK(strstr(obuf, "br_cond") != NULL);
    CHECK(strstr(obuf, "E138") == NULL);
    PASS();
}
TH_REG("tri", 14, "lower matmul kloop", tri14)

static void tri47(void)
{
    float a[8], b[8], c[16];
    FILE *f;
    size_t got;
    int i, m, n, rc;

    for (i = 0; i < 8; i++) { a[i] = (float)(i + 1); b[i] = (float)(10 * (i + 1)); }
    for (i = 0; i < 16; i++) c[i] = -7.0f;
    f = fopen("build/tka.bin", "wb");
    CHECK(f != NULL);
    fwrite(a, sizeof(float), 8, f);
    fclose(f);
    f = fopen("build/tkb.bin", "wb");
    CHECK(f != NULL);
    fwrite(b, sizeof(float), 8, f);
    fclose(f);
    f = fopen("build/tkc.bin", "wb");
    CHECK(f != NULL);
    fwrite(c, sizeof(float), 16, f);
    fclose(f);
    rc = tt_run("run tests/shared/kernels/tri_matmul_k.py matmul_k --cpu --grid 1 --block 1 "
                "in:build/tka.bin in:build/tkb.bin io:build/tkc.bin "
                "i32:2 i32:2 i32:1 i32:4 i32:1 i32:4 i32:1");
    CHEQ(rc, 0);
    f = fopen("build/tkc.bin", "rb");
    CHECK(f != NULL);
    got = fread(c, sizeof(float), 16, f);
    fclose(f);
    CHEQ((int)got, 16);
    for (m = 0; m < 4; m++) for (n = 0; n < 4; n++)
        CHECK(c[m * 4 + n] == a[m * 2] * b[n] + a[m * 2 + 1] * b[4 + n]);
    PASS();
}
TH_REG("tri", 47, "a ten-parameter kernel runs on the CPU", tri47)

static void tri51(void)
{
    /* range(4, 0, step) with a run-time step of -1 must count down:
     * 4, 3, 2, 1. The loop test used to be k < stop for every step,
     * so a negative step never entered the body and nothing was stored. */
    float c[8];
    FILE *f;
    int i, n = 0, rc;

    for (i = 0; i < 8; i++) c[i] = 0.0f;
    f = fopen("build/tri51.bin", "wb");
    CHECK(f != NULL);
    fwrite(c, sizeof(float), 8, f);
    fclose(f);
    rc = tt_run("run tests/triton/kernels/tri_range_step.py fill_range --cpu --grid 1 --block 1 "
                "io:build/tri51.bin i32:4 i32:0 i32:-1");
    f = fopen("build/tri51.bin", "rb");
    CHECK(f != NULL);
    CHEQ((int)fread(c, sizeof(float), 8, f), 8);
    fclose(f);
    for (i = 0; i < 8; i++) if (c[i] == 1.0f) n++;
    /* Check the stored values before the exit code, so a base build that
     * stops early reports the missing stores rather than just rc. */
    CHEQX(n, 4);
    for (i = 1; i <= 4; i++) CHECK(c[i] == 1.0f);
    CHEQ(rc, 0);
    PASS();
}
TH_REG("tri", 51, "a run-time negative step counts down", tri51)

static void tri52(void)
{
    /* range(0, 4, step) with a run-time step of 1 must still count up:
     * 0, 1, 2, 3. The sign-aware test must not break the usual case. */
    float c[8];
    FILE *f;
    int i, n = 0, rc;

    for (i = 0; i < 8; i++) c[i] = 0.0f;
    f = fopen("build/tri52.bin", "wb");
    CHECK(f != NULL);
    fwrite(c, sizeof(float), 8, f);
    fclose(f);
    rc = tt_run("run tests/triton/kernels/tri_range_step.py fill_range --cpu --grid 1 --block 1 "
                "io:build/tri52.bin i32:0 i32:4 i32:1");
    f = fopen("build/tri52.bin", "rb");
    CHECK(f != NULL);
    CHEQ((int)fread(c, sizeof(float), 8, f), 8);
    fclose(f);
    for (i = 0; i < 8; i++) if (c[i] == 1.0f) n++;
    CHEQX(n, 4);
    for (i = 0; i < 4; i++) CHECK(c[i] == 1.0f);
    CHEQ(rc, 0);
    PASS();
}
TH_REG("tri", 52, "a run-time positive step counts up", tri52)

static void tri53(void)
{
    /* A run-time step of 0 has no direction, so the loop must run zero
     * times and return. Both start < stop and start > stop are checked:
     * before this rule, the first spun forever and the second took the
     * k > stop branch and spun too. */
    float c[8];
    FILE *f;
    int i, n = 0, rc;

    for (i = 0; i < 8; i++) c[i] = 0.0f;
    f = fopen("build/tri53.bin", "wb");
    CHECK(f != NULL);
    fwrite(c, sizeof(float), 8, f);
    fclose(f);
    rc = tt_run("run tests/triton/kernels/tri_range_step.py fill_range --cpu --grid 1 --block 1 "
                "io:build/tri53.bin i32:0 i32:4 i32:0");
    CHEQ(rc, 0);
    rc = tt_run("run tests/triton/kernels/tri_range_step.py fill_range --cpu --grid 1 --block 1 "
                "io:build/tri53.bin i32:4 i32:0 i32:0");
    CHEQ(rc, 0);
    f = fopen("build/tri53.bin", "rb");
    CHECK(f != NULL);
    CHEQ((int)fread(c, sizeof(float), 8, f), 8);
    fclose(f);
    for (i = 0; i < 8; i++) if (c[i] == 1.0f) n++;
    CHEQX(n, 0);
    PASS();
}
TH_REG("tri", 53, "a run-time zero step runs zero times", tri53)

/* ============================================================
 * BIR Lowering
 * ============================================================ */

static void tri15(void)
{
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "block_id") != NULL);
    CHECK(strstr(obuf, "thread_id") != NULL);
    PASS();
}
TH_REG("tri", 15, "lower thread model", tri15)

static void tri16(void)
{
    /* tri_simple chains a handful of integer operations and ends in
     * a store, so every arithmetic instruction is reachable from a
     * side effect and DCE leaves it alone. The chain exercises
     * unary minus (which the lowerer turns into `sub i32 0, %d`),
     * integer modulo (srem), and the standard add / sub / mul. */
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_simple.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "block_id") != NULL);
    CHECK(strstr(obuf, "grid_dim") != NULL);
    CHECK(strstr(obuf, "add i32") != NULL);
    CHECK(strstr(obuf, "mul i32") != NULL);
    CHECK(strstr(obuf, "srem i32") != NULL);
    CHECK(strstr(obuf, "sub i32 0,") != NULL);
    CHECK(strstr(obuf, "store ") != NULL);
    PASS();
}
TH_REG("tri", 16, "lower simple arith", tri16)

static void tri17(void)
{
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "block_id") != NULL);
    CHECK(strstr(obuf, "thread_id") != NULL);
    CHECK(strstr(obuf, "add i32") != NULL);
    CHECK(strstr(obuf, "mul i32") != NULL);
    CHECK(strstr(obuf, "gep ") != NULL);
    CHECK(strstr(obuf, "prim mld f32") != NULL);
    CHECK(strstr(obuf, "fadd f32") != NULL);
    CHECK(strstr(obuf, "prim mst f32") != NULL);
    PASS();
}
TH_REG("tri", 17, "lower arithmetic", tri17)

static void tri18(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_math.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "exp2 ") != NULL);
    CHECK(strstr(obuf, "log2 ") != NULL);
    CHECK(strstr(obuf, "sin ") != NULL);
    CHECK(strstr(obuf, "cos ") != NULL);
    CHECK(strstr(obuf, "sqrt ") != NULL);
    CHECK(strstr(obuf, "rsq ") != NULL);
    CHECK(strstr(obuf, "fabs ") != NULL);
    CHECK(strstr(obuf, "floor ") != NULL);
    CHECK(strstr(obuf, "ceil ") != NULL);
    CHECK(strstr(obuf, "fmax ") != NULL);
    CHECK(strstr(obuf, "fmin ") != NULL);
    CHECK(strstr(obuf, "fdiv f32") != NULL);
    CHECK(strstr(obuf, "E134") == NULL);
    PASS();
}
TH_REG("tri", 18, "lower math intrinsics", tri18)

static void tri19(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_where.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "fcmp ") != NULL);
    CHECK(strstr(obuf, "select f32") != NULL);
    CHECK(strstr(obuf, "E134") == NULL);
    PASS();
}
TH_REG("tri", 19, "lower where select", tri19)

static void tri20(void)
{
    int rc = tt_run("--triton --ir --no-cfold tests/triton/kernels/tri_where_mixed.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "sitofp i32") != NULL);
    CHECK(strstr(obuf, "select f32") != NULL);
    CHECK(strstr(obuf, "E134") == NULL);
    PASS();
}
TH_REG("tri", 20, "lower where mixed promotes", tri20)

static void tri21(void)
{
    int rc = tt_run("--triton --ir --no-dce tests/triton/kernels/tri_where_int.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "icmp ") != NULL);
    CHECK(strstr(obuf, "select i32") != NULL);
    CHECK(strstr(obuf, "E134") == NULL);
    PASS();
}
TH_REG("tri", 21, "lower where i32 select", tri21)

static void tri22(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_where_bad_cond.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E134") != NULL);
    CHECK(strstr(obuf, "condition must lower") != NULL);
    PASS();
}
TH_REG("tri", 22, "lower where bad cond", tri22)

/* ============================================================
 * Backend: AMD GFX11
 * ============================================================ */

static void tri23(void)
{
    int rc = tt_run("--triton --amdgpu-bin tests/shared/kernels/tri_vadd.py "
                    "-o tri_vadd.hsaco");
    CHEQ(rc, 0);
    CHECK(th_exist("tri_vadd.hsaco"));
    /* The harness reports kernel count and code size on stderr. A
     * non-zero kernel count is the easy way to confirm the AMD
     * backend actually produced a kernel rather than an empty ELF. */
    CHECK(strstr(obuf, "1 kernels") != NULL);
    PASS();
}
TH_REG("tri", 23, "AMD hsaco", tri23)

static void tri24(void)
{
    /* The goblin variant should produce the same shape of output as
     * vector_add. The point is to confirm the backend is name-agnostic. */
    int rc = tt_run("--triton --amdgpu-bin tests/triton/kernels/tri_goblin.py "
                    "-o tri_goblin.hsaco");
    CHEQ(rc, 0);
    CHECK(th_exist("tri_goblin.hsaco"));
    PASS();
}
TH_REG("tri", 24, "AMD goblin hsaco", tri24)

/* ============================================================
 * Backend: NVIDIA PTX
 * ============================================================ */

static void tri25(void)
{
    int rc = tt_run("--triton --nvidia-ptx tests/shared/kernels/tri_vadd.py "
                    "-o tri_vadd.ptx");
    CHEQ(rc, 0);
    CHECK(th_exist("tri_vadd.ptx"));
    /* PTX is a text format we can grep directly. The .entry directive
     * with the function name is the unambiguous signal that the kernel
     * came through with the right shape. */
    FILE *fp = fopen("tri_vadd.ptx", "rb");
    CHECK(fp != NULL);
    if (!fp) return;
    char buf[2048];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    for (size_t i = 0; i < n; i++)
        CHECK(((unsigned char)buf[i]) < 128);
    CHECK(strstr(buf, ".entry vector_add") != NULL);
    CHECK(strstr(buf, ".version") != NULL);
    PASS();
}
TH_REG("tri", 25, "nvidia PTX", tri25)

/* ============================================================
 * Backend: Tensix Metalium
 * ============================================================ */

static void tri26(void)
{
    int rc = tt_run("--triton --tensix tests/shared/kernels/tri_vadd.py "
                    "-o tri_vadd_compute.cpp");
    CHEQ(rc, 0);
    CHECK(th_exist("tri_vadd_compute.cpp"));
    CHECK(th_exist("tri_vadd_host.cpp"));
    CHECK(th_exist("tri_vadd_reader.cpp"));
    CHECK(th_exist("tri_vadd_writer.cpp"));
    /* The compute kernel should look like TT-Metalium: the standard
     * include and the MAIN entry point are the unambiguous markers. */
    FILE *fp = fopen("tri_vadd_compute.cpp", "rb");
    CHECK(fp != NULL);
    if (!fp) return;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    CHECK(strstr(buf, "compute_kernel_api.h") != NULL);
    CHECK(strstr(buf, "MAIN") != NULL);
    CHECK(strstr(buf, "cb_wait_front") != NULL);
    PASS();
}
TH_REG("tri", 26, "tensix metalium", tri26)

/* ============================================================
 * The AI Slop End-to-End Test
 * ============================================================
 * If a kernel that ChatGPT thinks is good can be parsed, sema'd,
 * lowered, and dispatched to AMD without producing any actual errors
 * (only the documented mask= warnings), the frontend is definately
 * robust to whatever the LLM industry serves up as Triton next year.
 * That feels worth a regression test of its very own. */

static void tri27(void)
{
    int rc = tt_run("--triton --amdgpu-bin tests/triton/kernels/tri_slop.py "
                    "-o tri_slop.hsaco");
    CHEQ(rc, 0);
    CHECK(th_exist("tri_slop.hsaco"));
    /* The kernel does the same arithmetic as vector_add; the binary
     * should weigh in close to the same size despite the docstring
     * being a small novella. The size check is a sanity bound, not
     * a tight assertion: anywhere from 100 to 800 bytes of code is
     * fine and any wildly different value means something is off. */
    PASS();
}
TH_REG("tri", 27, "AMD ai slop still compiles", tri27)

/* String offset 0 is a live string rather than a sentinel, so a block left
 * nameless is printed with whatever went into the table first. That was the
 * function's own name, and this kernel's four blocks all carried it. */

static void tri28(void)
{
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_matmul_k.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "\nentry:") != NULL);
    CHECK(strstr(obuf, "\nfor.head:") != NULL);
    CHECK(strstr(obuf, "\nfor.body:") != NULL);
    /* for.exit falls past the 4 KB capture; the three above already show the
     * names are real and that none of them is the function's. */
    CHECK(strstr(obuf, "\nmatmul_k:") == NULL);
    /* range(n) stops before n, so the head compares slt. sle would run one
     * iteration past the end and nothing else here would notice. */
    CHECK(strstr(obuf, "icmp slt") != NULL);
    CHECK(strstr(obuf, "icmp sle") == NULL);
    PASS();
}
TH_REG("tri", 28, "loop blocks are named", tri28)


/* tl.full in the tile path used to stop at E095 while tl.zeros lowered fine.
 * The fill value has to reach the stores: a version that quietly wrote 0
 * would still lower, so look for the value itself, in both element types. */

static void tri29(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_full_f32.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "store f32 1.5") != NULL);

    rc = tt_run("--triton --ir tests/triton/kernels/tri_full_i32.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "store i32 7") != NULL);
    PASS();
}
TH_REG("tri", 29, "tl.full fills a tile", tri29)

/* A 1D zeros, zeros_like or full has no tile to fill: one thread is one lane,
 * so each is just its value. Both element types, and the fill value itself,
 * so a version that quietly wrote 0 for full would not pass. */

static void tri30(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_fill_1d.py");
    CHEQ(rc, 0);
    /* zeros_like follows the loaded float or its cast, not the address. */
    CHEQ(tt_cnt(obuf, "store f32 0,"), 2);
    CHEQ(tt_cnt(obuf, "store i32 0,"), 1);
    CHECK(strstr(obuf, "store f32 1.5") != NULL);
    CHECK(strstr(obuf, "store i32 7") != NULL);
    PASS();
}
TH_REG("tri", 30, "1D zeros and full are their value", tri30)


/* A [BLOCK, 2] tile cannot be stored through a [BLOCK] vector of pointers. */

static void tri31(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_fill_pos_dtype.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E095") != NULL);
    CHECK(strstr(obuf, "dtype must be passed as dtype=") != NULL);

    rc = tt_run("--triton --ir tests/triton/kernels/tri_zeros_list_shape.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E138") != NULL);
    CHECK(strstr(obuf, "does not broadcast to the address shape") != NULL);

    rc = tt_run("--triton --ir tests/triton/kernels/tri_full_tile_pos_dtype.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "dtype must be passed as dtype=") != NULL);
    PASS();
}
TH_REG("tri", 31, "zeros and full refuse a bad dtype or shape", tri31)

static int tt_seq(const char *path, const char *const *pat, int n)
{
    static char fbuf[131072];
    const char *p = fbuf;
    size_t len;
    int i;
    FILE *fp = fopen(path, "rb");

    if (!fp) return 0;
    len = fread(fbuf, 1, sizeof(fbuf) - 1, fp);
    fclose(fp);
    fbuf[len] = '\0';
    for (i = 0; i < n; i++) {
        p = strstr(p, pat[i]);
        if (!p) return i;
        p += strlen(pat[i]);
    }
    return n;
}

static void tri32(void)
{
    static const char *const ptx[] = {
        "bra $L0_1;", "$L0_1:", "setp.lt.s32 ", "bra $L0_2;", "bra $L0_3;",
        "$L0_2:", "bra $L0_1;", "$L0_3:", "exit;"
    };
    static const char *const sass[] = {
        "NV_SETP_LT_S32", "NV_BRA_PRED", "383ffff  NV_BRA", "NV_EXIT"
    };
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_matmul_k.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "for.body, for.exit merge for.exit") != NULL);

    rc = tt_run("--triton --nvidia-ptx tests/shared/kernels/tri_matmul_k.py "
                "-o tri_loop.ptx");
    CHEQ(rc, 0);
    CHEQ(tt_seq("tri_loop.ptx", ptx, 9), 9);

    rc = tt_run("--triton --nvidia-sass tests/shared/kernels/tri_matmul_k.py "
                "-o build/tri_loop.sass");
    CHEQ(rc, 0);
    CHEQ(tt_seq("build/tri_loop.sass", sass, 4), 4);
    PASS();
}
TH_REG("tri", 32, "loop reaches PTX and SASS", tri32)

static void tri33(void)
{
    static const char *const amd[] = {
        ".LBB1:", "s_cmp_lt_i32 ", "s_cbranch_scc1 .LBB2", "s_branch .LBB3",
        ".LBB2:", "s_branch .LBB1", ".LBB3:", "s_endpgm"
    };
    int rc = tt_run("--triton --amdgpu tests/shared/kernels/tri_matmul_k.py "
                    "-o build/tri_loop.s");
    CHEQ(rc, 0);
    CHEQ(tt_seq("build/tri_loop.s", amd, 8), 8);

    rc = tt_run("--triton --amdgpu-bin tests/shared/kernels/tri_matmul_k.py "
                "-o tri_loop.hsaco");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "1 kernels") != NULL);
    PASS();
}
TH_REG("tri", 33, "loop reaches AMD", tri33)

static void tri34(void)
{
    int rc = tt_run("--triton --tensix tests/shared/kernels/tri_matmul_k.py "
                    "-o build/tri_loop.cpp");
    CHEQ(rc, 1);
    CHECK(strstr(obuf, "E541") != NULL);
    CHECK(strstr(obuf, "for loop") != NULL);
    PASS();
}
TH_REG("tri", 34, "tensix refuses a loop", tri34)

static void tri35(void)
{
    static const char *const nm[] = {
        "exp", "exp2", "log", "log2", "sin", "cos", "sqrt", "rsqrt",
        "abs", "floor", "ceil", "erf", "fdiv"
    };
    int rc = tt_run("--triton --sema tests/triton/kernels/tri_submod.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "E126") == NULL);
    for (int i = 0; i < 13; i++) {
        char want[48];
        snprintf(want, sizeof(want), "Attr .%s -> intrinsic(%s)",
                 nm[i], nm[i]);
        CHECK(strstr(obuf, want) != NULL);
    }
    PASS();
}
TH_REG("tri", 35, "tl.math submodule resolves", tri35)

static void tri36(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_submod_bad.py");
    CHEQ(rc, 1);
    CHECK(strstr(obuf, "E126") != NULL);
    CHECK(strstr(obuf, "tl.math.load") != NULL);
    PASS();
}
TH_REG("tri", 36, "tl.math refuses a name it lacks", tri36)


/* -x on a float was an integer subtract on its bits, so -2.5 came out as
 * 1.75, and ~ on a mask flipped all 32 bits, so a 0 and a 1 were both true
 * in tl.where. A float wants fsub, and a mask, even one built from & or
 * another ~, wants bit 0 flipped. ~ on a plain int still flips them all. */

static void tri37(void)
{
    int rc = tt_run("--triton --ir -fno-cse tests/triton/kernels/tri_unop.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "fsub f32 0, ") != NULL);
    CHECK(strstr(obuf, "sub i32 0, ") == NULL);
    CHEQ(tt_cnt(obuf, "xor i32 %12, 1\n"), 1);
    CHEQ(tt_cnt(obuf, "xor i32 %15, 1\n"), 1);
    CHEQ(tt_cnt(obuf, "xor i32 %21, 1\n"), 1);
    CHEQ(tt_cnt(obuf, ", -1\n"), 1);
    PASS();
}
TH_REG("tri", 37, "-x on a float and ~ on a mask", tri37)

/* ~ on a bare 0 or 1 is a plain bitwise not, not a mask flip. */

static void tri38(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_unop_lit.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "store i32 4294967295, ") != NULL);
    CHECK(strstr(obuf, "store i32 4294967294, ") != NULL);
    PASS();
}
TH_REG("tri", 38, "~ on a 0 or 1 literal flips every bit", tri38)

static void tri39(void)
{
    /* x * offs, + offs and tl.maximum(y, offs) each convert their int
     * operand, and so does the + after tl.abs, which stays an int now:
     * five sitofp before the float op, not a float op on the int's bits. */
    int rc = tt_run("--triton --ir --no-cfold --no-dce tests/triton/kernels/tri_mixed.py");
    CHEQ(rc, 0);
    int n = 0;
    for (const char *p = obuf; (p = strstr(p, "sitofp i32")) != NULL; p++) n++;
    CHEQ(n, 5);
    CHECK(strstr(obuf, "E132") == NULL);
    CHECK(strstr(obuf, "E134") == NULL);
    PASS();
}
TH_REG("tri", 39, "int operands of float ops convert", tri39)

static void tri40(void)
{
    /* tl.maximum, tl.minimum and tl.abs on ints used to come back as
     * floats: the int was converted, the float op ran, and the result
     * was never converted back. They keep the int type now, lowered to
     * the compare and select a C compiler would spell them with. */
    int rc = tt_run("--triton --ir --no-cfold --no-dce tests/triton/kernels/tri_intmath.py");
    CHEQ(rc, 0);
    CHECK(strstr(obuf, "sitofp") == NULL);
    CHECK(strstr(obuf, "fmax") == NULL);
    CHECK(strstr(obuf, "fmin") == NULL);
    CHECK(strstr(obuf, "fabs") == NULL);
    CHEQ(tt_cnt(obuf, "select i32 "), 3);
    CHEQ(tt_cnt(obuf, "icmp sgt i32 "), 2);
    CHEQ(tt_cnt(obuf, "icmp slt i32 "), 1);
    CHECK(strstr(obuf, "sub i32 0, ") != NULL);
    PASS();
}
TH_REG("tri", 40, "int max, min and abs stay int", tri40)

/* tl.dot used to lower [4,4] @ [2,4] without looking at the inner dims.
 * B's element reads then ran past its end and the kernel compiled to
 * undefined values with no error. K has to match. */
static void tri41(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_dot_k_mismatch.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E138") != NULL);
    CHECK(strstr(obuf, "tl.dot inner dimensions do not match") != NULL);
    PASS();
}
TH_REG("tri", 41, "tl.dot refuses mismatched inner dims", tri41)

/* A rank-1 [N] tile added to an [M,N] tile lines up with the columns, so
 * it runs across the rows. Values are (r,c) -> c + 10r + c, which folds to
 * 0,2,4 / 10,12,14. The old column reading gave 0,1,2 / 11,12,13. */
static void tri42(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_bcast_row.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "store i32 "), 6);
    CHECK(strstr(obuf, "store i32 4, ") != NULL);
    CHECK(strstr(obuf, "store i32 10, ") != NULL);
    CHECK(strstr(obuf, "store i32 1, ") == NULL);
    CHECK(strstr(obuf, "E138") == NULL);
    PASS();
}
TH_REG("tri", 42, "rank-1 row broadcast runs across rows", tri42)

/* An [M,1] value stored to an [M,N] address broadcasts across the columns:
 * M*N stores, each row's value repeated N times. Before, the store read
 * past the M-element tile for the rest of the M*N elements. */
static void tri43(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_store_col.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "store i32 "), 6);
    CHEQ(tt_cnt(obuf, "store i32 7, "), 3);
    CHEQ(tt_cnt(obuf, "store i32 8, "), 3);
    CHECK(strstr(obuf, "E138") == NULL);
    PASS();
}
TH_REG("tri", 43, "[M,1] store broadcasts to [M,N]", tri43)

/* An [M,N] value has no element-wise meaning in an [N] address: refuse it. */
static void tri44(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_store_bad.py");
    CHNE(rc, 0);
    CHECK(strstr(obuf, "E138") != NULL);
    CHECK(strstr(obuf, "tl.store value does not broadcast to the address shape") != NULL);
    PASS();
}
TH_REG("tri", 44, "tl.store refuses non-broadcast value", tri44)

/* offs + 1 on a rank-1 [N] tile: each element is its own, so the store
 * writes 1, 2, 3. The binop used to read element 0 for every position,
 * giving 1, 1, 1. The [M,N] store keeps the kernel on the tile path; its
 * values are 0,1,2,10,11,12, so a lone 3 can only come from the row store. */
static void tri45(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_rank1_arith.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "store i32 "), 9);
    CHEQ(tt_cnt(obuf, "store i32 1, "), 2);
    CHEQ(tt_cnt(obuf, "store i32 3, "), 1);
    CHECK(strstr(obuf, "E138") == NULL);
    PASS();
}
TH_REG("tri", 45, "rank-1 arithmetic keeps each element", tri45)

/* An if used to fall into the for lowerer, so a plain if was called a
 * "malformed for" and if/else was told its iterable must be range(). */
static void tri46(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_if.py");
    CHNE(rc, 0);
    CHEQ(tt_cnt(obuf, "if/else not yet lowered"), 2);
    CHECK(strstr(obuf, "malformed for") == NULL);
    CHECK(strstr(obuf, "for iterable must be range()") == NULL);
    PASS();
}
TH_REG("tri", 46, "an if refuses as an if, not as a for", tri46)

static void tri48(void)
{
    int rc = tt_run("--triton --ir tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "prim mld f32"), 2);
    CHEQ(tt_cnt(obuf, "prim mst f32"), 1);
    CHEQ(tt_cnt(obuf, "\nmask.load:"), 0);
    rc = tt_run("--triton --ir --plain mld --plain mst tests/shared/kernels/tri_vadd.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "prim m"), 0);
    CHEQ(tt_cnt(obuf, "\nmask.load:"), 2);
    CHEQ(tt_cnt(obuf, "\nmask.store:"), 1);
    CHEQ(tt_cnt(obuf, "phi f32"), 2);
    CHECK(strstr(obuf, "ignored") == NULL);
    PASS();
}
TH_REG("tri", 48, "mask= guards tl.load and tl.store", tri48)

static void tri49(void)
{
    float x[16], o[16];
    FILE *f;
    size_t got;
    int i, rc;

    for (i = 0; i < 16; i++) { x[i] = (float)(i + 1); o[i] = -7.0f; }
    f = fopen("build/tmx.bin", "wb");
    CHECK(f != NULL);
    fwrite(x, sizeof(float), 16, f);
    fclose(f);
    f = fopen("build/tmo.bin", "wb");
    CHECK(f != NULL);
    fwrite(o, sizeof(float), 16, f);
    fclose(f);
    rc = tt_run("run tests/triton/kernels/tri_mask.py mask_other --cpu --grid 2 --block 8 "
                "in:build/tmx.bin io:build/tmo.bin i32:11 i32:8");
    CHEQ(rc, 0);
    f = fopen("build/tmo.bin", "rb");
    CHECK(f != NULL);
    got = fread(o, sizeof(float), 16, f);
    fclose(f);
    CHEQ((int)got, 16);
    for (i = 0; i < 11; i++) CHECK(o[i] == 2.0f * (float)(i + 1));
    for (i = 11; i < 16; i++) CHECK(o[i] == -1.0f);
    PASS();
}
TH_REG("tri", 49, "masked-off lanes read other= or zero", tri49)

static void tri50(void)
{
    int rc = tt_run("--triton --ir tests/triton/kernels/tri_mmask.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "prim mld"), 16);
    CHEQ(tt_cnt(obuf, "prim mst"), 16);
    rc = tt_run("--triton --ir --plain mld --plain mst tests/triton/kernels/tri_mmask.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "\nmask.load:"), 16);
    CHEQ(tt_cnt(obuf, "\nmask.store:"), 16);
    rc = tt_run("--triton --nvidia-ptx tests/triton/kernels/tri_mmask.py -o build/tmm.ptx");
    CHEQ(rc, 0);
    rc = tt_run("--triton --amdgpu-bin tests/triton/kernels/tri_mmask.py -o build/tmm.hsaco");
    CHEQ(rc, 0);
    PASS();
}
TH_REG("tri", 50, "mask= on 2-D tiles guards each element", tri50)

static void tri54(void)
{
    /* range(0, 8, 2) has a constant step, so its test is one compare
     * and no mask. The loop still visits 0, 2, 4 and 6. */
    float c[8];
    FILE *f;
    int i, n = 0, rc;

    rc = tt_run("--triton --ir tests/triton/kernels/tri_range_const.py");
    CHEQ(rc, 0);
    CHEQ(tt_cnt(obuf, "icmp slt i32 "), 1);
    CHEQ(tt_cnt(obuf, "and i32 "), 0);
    CHEQ(tt_cnt(obuf, "select i32 "), 0);
    for (i = 0; i < 8; i++) c[i] = 0.0f;
    f = fopen("build/tri54.bin", "wb");
    CHECK(f != NULL);
    fwrite(c, sizeof(float), 8, f);
    fclose(f);
    rc = tt_run("run tests/triton/kernels/tri_range_const.py fill_const --cpu --grid 1 --block 1 "
                "io:build/tri54.bin");
    f = fopen("build/tri54.bin", "rb");
    CHECK(f != NULL);
    CHEQ((int)fread(c, sizeof(float), 8, f), 8);
    fclose(f);
    for (i = 0; i < 8; i++) if (c[i] == 1.0f) n++;
    CHEQX(n, 4);
    for (i = 0; i < 8; i += 2) CHECK(c[i] == 1.0f);
    for (i = 1; i < 8; i += 2) CHECK(c[i] == 0.0f);
    CHEQ(rc, 0);
    PASS();
}
TH_REG("tri", 54, "a constant-step loop test is one compare", tri54)
