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

static void iss510(void)
{
    static const int32_t want_int[8] = { 12, 11, 22, 33, 8, 8, 22, 44 };
    static const int32_t want_str[8] = { 4, 'a', 'c', 0, 1, 0, 6, 'b' * 100 };
    static const int32_t want_more[8] = { 24, 2, 5, 6, 8, 12, 2, 5 };
    static const char *const bad_src[3] = {
        "__global__ void k_bad(int *out) { int bad[]; out[0] = bad[0]; }\n",
        "__global__ void k_bad(int *out) { int zero[] = {}; out[0] = (int)sizeof(zero); }\n",
        "__global__ void k_bad(int *out) { char s[2] = \"abc\"; out[0] = (int)s[0]; }\n"
    };
    int32_t o[8];

    CHECK(is_run("tests/ir/kernels/iss510.cu", "k_int", o));
    CHEQ(memcmp(o, want_int, sizeof want_int), 0);
    CHECK(is_run("tests/ir/kernels/iss510.cu", "k_str", o));
    CHEQ(memcmp(o, want_str, sizeof want_str), 0);
    CHECK(is_run("tests/ir/kernels/iss510.cu", "k_more", o));
    CHEQ(memcmp(o, want_more, sizeof want_more), 0);

    for (int i = 0; i < 3; i++) {
        FILE *f = fopen("build/iss510_bad.cu", "wb");
        CHECK(f != NULL);
        CHECK(fputs(bad_src[i], f) != EOF);
        CHEQ(fclose(f), 0);
        CHNE(th_run(BC_BIN " --ir build/iss510_bad.cu", obuf, TH_BUFSZ), 0);
    }
    remove("build/iss510_bad.cu");
    PASS();
}
TH_REG("iss", 510, "#510 local unsized arrays infer their size", iss510)
