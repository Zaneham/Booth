/* The intermediate representation. Huzzah! Please, no C++ in this area,
 * please. Please mind the gap. */

#include "tiss.h"

static void iss317(void)
{
    CHEQ(th_run(BC_BIN " --ir tests/ir/kernels/iss317.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "alloca") == NULL);
    CHECK(strstr(obuf, "[switch.case.0: 1]") != NULL);
    CHECK(strstr(obuf, "[switch.case.23: 70]") != NULL);
    CHECK(strstr(obuf, "[switch.default: 99]") != NULL);
    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/ir/kernels/iss317.cu -o build/iss.ptx", obuf, TH_BUFSZ), 0);
    CHEQ(th_run(BC_BIN " --amdgpu tests/ir/kernels/iss317.cu -o build/iss.s", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 317, "#317 a wide switch leaves no slot on the stack", iss317)

static void iss436(void)
{
    static const char *const src[] = {
        "tests/ir/kernels/iss436.cu", "tests/ir/kernels/iss436d.cu"
    };
    static const char *const flg[] = { "-O0", "-O2" };
    /* From g++ and math.h */
    static const int32_t want[2][4][8] = { {
        { 332, 280, 63245, 50, 61035, 61035, 61035, -9 },
        { 5, 61035, 32, 20, 80, 2210, 960, 577 },
        { 61035, 61035, 183105, -4500, 16, 280, 61035, 61035 },
        { 44, 84, 88, 44, 88, 44484, 84, 84 }
    }, {
        { 1414213562, 2, 1, 500, 600, 70, 6, 90 },
        { 0, 0, 160, 63245, 275, 100, 61035, 30 },
        { 841, 540, 1557, 2718, 761, 693, 842, 1414213562 },
        { 44, 88, 88, 88, 44, 70, 45, 1718 }
    } };
    int32_t o[8];

    for (int s = 0; s < 2; s++)
        for (int w = 0; w < 4; w++)
            for (int m = 0; m < 2; m++) {
                char arg[16];
                snprintf(arg, sizeof arg, "i32:%d", w);
                CHECK(is_obj(src[s], "k", flg[m], arg, o));
                for (int i = 0; i < 8; i++) CHEQ(o[i], want[s][w][i]);
            }
    {
        FILE *f = fopen("build/iss436_f.cu", "wb");
        CHECK(f != NULL);
        fputs("__global__ void k(float *o, float f) { o[0] = fmaxf(f, 1.5); }\n", f);
        fclose(f);
        CHEQ(th_run(BC_BIN " --ir -O0 build/iss436_f.cu", obuf, TH_BUFSZ), 0);
        CHECK(strstr(obuf, "fmax") != NULL);
        CHECK(strstr(obuf, "fptrunc") == NULL);
    }
    PASS();
}
TH_REG("iss", 436, "maths builtins convert an integer first", iss436)

static void iss477(void)
{
    static const char *const flg[] = { "-O0", "-O2" };
    /* From g++ */
    static const int32_t want[8] = { 0xFAA, 0xFAA, 0xFAA, 0xFE3, 0x0C7, 0x0E7, 0x075, 0x065 };
    int32_t o[8];
    FILE *f;

    for (int m = 0; m < 2; m++) {
        CHECK(is_obj("tests/ir/kernels/iss477.cu", "k", flg[m], "", o));
        for (int i = 0; i < 8; i++) CHEQX(o[i], want[i]);
    }

    /* The CPU backend can hide a missing conversion, so count them in the IR. */
    CHEQ(th_run(BC_BIN " --ir -O0 tests/ir/kernels/iss477.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nentry:\n", "sitofp i32"), 11);
    CHEQ(bcnt(obuf, "\nentry:\n", "uitofp i32"), 2);

    f = fopen("build/iss477_f.cu", "wb");
    CHECK(f != NULL);
    fputs("__global__ void k(float *o, float x)\n"
          "{ o[0] = fmaxf(x, 1) + fmaxf(1, x) + powf(x, 2) + powf(2, x); }\n", f);
    fclose(f);
    CHEQ(th_run(BC_BIN " --ir -O0 build/iss477_f.cu", obuf, TH_BUFSZ), 0);
    CHEQ(bcnt(obuf, "\nentry:\n", "sitofp i32"), 4);
    PASS();
}
TH_REG("iss", 477, "a float is compared with a whole number", iss477)
