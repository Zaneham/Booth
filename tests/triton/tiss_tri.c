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

static void iss371(void)
{
    int32_t out[8];
    float f[8];

    CHECK(is_run("tests/triton/kernels/iss371.py", "countdown", out));
    memcpy(f, out, sizeof f);
    CHECK(f[0] == 0.0f);
    for (int i = 1; i <= 3; i++) CHECK(f[i] == 1.0f);
    for (int i = 4; i < 8; i++) CHECK(f[i] == 0.0f);
    PASS();
}
TH_REG("iss", 371, "Triton range() allows a literal negative step", iss371)
