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

/* The first four lanes truncate h twice, once with each spelling.
 * In particular, -1.5 must become -1, not -2. */
static void iss539(void)
{
    static const float want[8] = { -2.0f, -2.0f, 0.0f, 0.0f, 0.5f, 2.0f, 2.5f, 4.0f };
    static const float load[8] = { 0.25f, 1.25f, 2.25f, 3.25f, 4.25f, 5.25f, 0.25f, 0.25f };
    const char *src = "tests/triton/kernels/iss539.py";
    int32_t o[8];
    const char *p;
    int errs = 0;

    CHECK(is_run(src, "tocast", o));
    CHEQ(memcmp(o, want, sizeof want), 0);
    /* Only the cast back to x.dtype tells inference that bias is a float. */
    CHECK(is_run(src, "tocast_load i32:6 f32:0.25", o));
    CHEQ(memcmp(o, load, sizeof load), 0);
    CHECK(is_run(src, "tocast_like", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], 0x3f800000);

    CHEQ(th_run(BC_BIN " --triton --ir tests/triton/kernels/iss539.py", sbuf, TI_SBUF), 0);
    CHECK(strstr(sbuf, "sitofp i32 ") != NULL);
    CHECK(strstr(sbuf, "fptosi f32 ") != NULL);
    CHECK(strstr(sbuf, "fptoui f32 ") != NULL);
    CHECK(strstr(sbuf, "store f32 0.5, ") != NULL);
    CHECK(strstr(sbuf, "store f32 1.5, ") != NULL);

    CHNE(th_run(BC_BIN " --triton --ir tests/triton/kernels/iss539_bad.py", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "iss539_bad.py:9:") != NULL);
    CHECK(strstr(obuf, "cast to an int narrower than 32 bits") != NULL);
    CHECK(strstr(obuf, "a cast takes a value and a dtype") != NULL);
    CHECK(strstr(obuf, "cast dtype must be a tl type or x.dtype") != NULL);
    p = obuf;
    while (errs < 7 && (p = strstr(p, "E134")) != NULL) { errs++; p++; }
    CHEQ(errs, 6);
    PASS();
}
TH_REG("iss", 539, "Triton .to() and tl.cast convert a value", iss539)
