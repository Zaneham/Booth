/* Triton. It's Python, but wearing a very funny hat. */

#include "tiss.h"
#include <math.h>

static void iss360(void)
{
    int32_t bits[8];
    float out[8];
    int errs = 0;

    CHECK(is_run("tests/triton/kernels/iss360.py", "pad i32:6", bits));
    memcpy(out, bits, sizeof out);
    CHECK(out[0] == INFINITY && out[1] == INFINITY);
    CHECK(out[2] == -INFINITY && out[3] == -INFINITY);
    CHECK(isnan(out[4]) && isnan(out[5]));
    CHECK(out[6] == -INFINITY && out[7] == -INFINITY);

    CHNE(th_run(BC_BIN " --triton --ir tests/triton/kernels/iss360_bad.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "E135") != NULL);
    const char *p = obuf;
    while (errs < 8 && (p = strstr(p, "float() expects")) != NULL) {
        errs++;
        p++;
    }
    CHEQ(errs, 7);

    /* Metal has no literal for these, so they go out as bits. */
    CHEQ(th_run(BC_BIN " --triton --metal tests/triton/kernels/iss360.py -o build/iss360.metal",
                obuf, TH_BUFSZ), 0);
    FILE *f = fopen("build/iss360.metal", "rb");
    CHNE(f, NULL);
    size_t got = fread(obuf, 1, sizeof obuf - 1, f);
    CHEQ(fclose(f), 0);
    obuf[got] = 0;
    CHECK(strstr(obuf, "as_type<float>(0xff800000u)") != NULL);
    CHECK(strstr(obuf, "as_type<float>(0x7f800000u)") != NULL);
    CHECK(strstr(obuf, "nan.0f") == NULL);
    PASS();
}
TH_REG("iss", 360, "Triton float constants for infinity and NaN", iss360)

static void iss518(void)
{
    static const float half[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    int32_t out[8];

    CHECK(is_run("tests/triton/kernels/iss518.py", "lanes", out));
    CHEQ(memcmp(out, half, sizeof half), 0);
    CHECK(is_run("tests/triton/kernels/iss518.py", "tiles", out));
    CHEQ(memcmp(out, half, sizeof half), 0);
    PASS();
}
TH_REG("iss", 518, "zeros and full take the dtype by position", iss518)
