/* AMD. Imagine actually writing a manual down. Weirdos. */

#include "tiss.h"

/* blockIdx.z leaves s6 as the first parameter pair, not a legal x4 base. */
static void iss482(void)
{
    const char *src = "tests/amdgpu/kernels/iss482.cu";

    CHECK(as_trip(src, "gfx942"));
    CHECK(as_trip(src, "gfx1100"));
    CHECK(as_trip(src, "gfx1200"));
    PASS();
}
TH_REG("iss", 482, "AMD parameter loads round-trip from s6", iss482)

static void iss504(void)
{
    static const char src[] =
        "__global__ void k(int *o)\n"
        "{\n"
        "    __shared__ int s[64];\n"
        "    int t = threadIdx.x;\n"
        "    s[t] = o[t];\n"
        "    __syncthreads();\n"
        "    o[t] = s[63 - t];\n"
        "}\n";
    const char *a, *b;
    FILE *f = fopen("build/iss504.cu", "wb");

    CHECK(f != NULL);
    fputs(src, f);
    fclose(f);

    CHEQ(th_run(BC_BIN " --amdgpu --gfx1200 build/iss504.cu", sbuf, TI_SBUF), 0);
    a = strstr(sbuf, "    s_barrier_signal -1\n");
    b = strstr(sbuf, "    s_barrier_wait 0xffff\n");
    CHECK(a != NULL && b != NULL);
    CHECK(strstr(sbuf, "ds_store_b32") < a);
    CHECK(a < b);
    CHECK(b < strstr(sbuf, "ds_load_b32"));
    CHECK(strstr(sbuf, "    s_barrier\n") == NULL);

    CHEQ(th_run(BC_BIN " --amdgpu --gfx1100 build/iss504.cu", sbuf, TI_SBUF), 0);
    CHECK(strstr(sbuf, "    s_barrier\n") != NULL);
    CHECK(strstr(sbuf, "s_barrier_signal") == NULL);
    PASS();
}
TH_REG("iss", 504, "RDNA 4 signals a barrier and then waits", iss504)
