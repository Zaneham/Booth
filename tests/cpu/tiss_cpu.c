/* The CPU. The GPU's step brother. */

#include "tiss.h"

#ifdef _WIN32
#define SQUAT "if not exist build\\iss258\\kath_run_1.o mkdir build\\iss258\\kath_run_1.o"
#define INTMP "set \"TEMP=build\\iss258\"&& "
#else
#define SQUAT "mkdir -p build/iss258/kath_run_1.o"
#define INTMP "TEMP=build/iss258 "
#endif

static void iss258(void)
{
    FILE *f = fopen("build/iss258.cu", "w");

    CHNE(f, NULL);
    (void)remove("build/iss258.bin");
    fputs("__global__ void k(int *o){ o[0] = 258; }\n", f);
    CHEQ(fclose(f), 0);
    CHEQ(th_run(SQUAT, obuf, TH_BUFSZ), 0);
    CHEQ(th_run(INTMP BC_BIN " run build/iss258.cu k --cpu out:build/iss258.bin:4", obuf, TH_BUFSZ), 0);
    CHEQ(is_file("build/iss258.bin"), 4);
    CHEQ(is_le(0, 4), 258);
    PASS();
}
TH_REG("iss", 258, "two kath runs never share a temp file", iss258)

static void iss318(void)
{
    static const int32_t want[5][8] = {
        { 1, 115, 116, 115, 115, 105, 115, 7 },
        { 10200, 20102, 20104, 10203, 10404, 10405, 40109, 40113 },
        { 11, 3, 5, 0, 12, -1, 4, 0 },
        { 0, 4, 1, 2, 0, 6, 0, 0 },
        { 0, 0, 5, 0, 144, 2, 0, 0 }
    };
    static const char *const flg[] = { "", "-O0", "-O2", "-fno-regalloc" };
    int32_t o[8];
    FILE *f;

    for (int w = 0; w < 5; w++)
        for (int m = 0; m < 4; m++) {
            char arg[16];
            snprintf(arg, sizeof arg, "i32:%d", w);
            CHECK(is_obj("tests/cpu/kernels/iss318.cu", "k", flg[m], arg, o));
            for (int i = 0; i < 8; i++) CHEQ(o[i], want[w][i]);
        }

    /* More ways into one block than a byte counts, and w is wanted only in the
     * cases, so it has to stay live past the switch. */
    f = fopen("build/iss318.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void many(int *o, int x){ int i = threadIdx.x;\n"
          "int v = x + i, w = v * 3; switch (w - v - v){\n", f);
    for (int i = 0; i < 300; i++) fprintf(f, "case %d: v = w + %d; break;\n", i, 1000 + i);
    fputs("} o[i] = v; }\n", f);
    CHEQ(fclose(f), 0);
    for (int m = 0; m < 4; m++) {
        CHECK(is_obj("build/iss318.cu", "many", flg[m], "i32:295", o));
        for (int i = 0; i < 8; i++) CHEQ(o[i], i < 5 ? 2180 + 4 * i : 295 + i);
    }

    CHEQ(th_run(BC_BIN " --rv64 tests/cpu/kernels/iss318.cu -o build/iss.o", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 318, "a switch runs on the CPU", iss318)

/* k mixes the widths, many spills doubles past the eight registers, and both
 * sit behind a first kernel whose parameters are the other way round. */
static void iss536(void)
{
    static const char *const arg[] = {
        "f32:2.5 f32:0.5 f64:0.1", "f64:2.5 f64:0.5 f64:0.1"
    };
    double d[4];
    int32_t o[8];

    for (int i = 0; i < 2; i++) {
        char a[64];
        snprintf(a, sizeof a, "k %s", arg[i]);
        CHECK(is_run("tests/cpu/kernels/iss536.cu", a, o));
        memcpy(d, o, sizeof d);
        CHECK(d[0] == 2.5);
        CHECK(d[1] == 0.5);
        CHECK(d[2] == 0.1);
        CHECK(d[3] == 3.1);
    }
    CHECK(is_run("tests/cpu/kernels/iss536.cu",
                 "many f64:1 f32:2 f64:3 f32:4 f64:5 f32:6 f64:7 f32:8 f64:9.5 f32:10 f64:11.25", o));
    memcpy(d, o, sizeof d);
    CHECK(d[0] == 1.0);
    CHECK(d[1] == 9.5);
    CHECK(d[2] == 10.0);
    CHECK(d[3] == 11.25);
    PASS();
}
TH_REG("iss", 536, "kath run passes a double", iss536)
