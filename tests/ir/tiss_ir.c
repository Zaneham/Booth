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
    static const int32_t want[3][8] = {
        { 3321, 1732, 45, 45, 22109, 61035, 63245, 3000 },
        { 1414213562, 325, 1, 0, 0, 0, 60, 10 },
        { 4, 8, 4, 4, 8, 4, 8, 4 }
    };
    static const char *const flg[] = { "-O0", "-O2" };
    int32_t o[8];

    for (int w = 0; w < 3; w++)
        for (int m = 0; m < 2; m++) {
            char arg[16];
            snprintf(arg, sizeof arg, "i32:%d", w);
            CHECK(is_obj("tests/ir/kernels/iss436.cu", "k", flg[m], arg, o));
            for (int i = 0; i < 8; i++) CHEQ(o[i], want[w][i]);
        }
    PASS();
}
TH_REG("iss", 436, "maths builtins convert an integer first", iss436)
