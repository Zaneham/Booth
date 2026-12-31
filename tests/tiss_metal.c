/* Metal. Tested largely by people who do not own a Mac. */

#include "tiss.h"

static void iss463(void)
{
    static const char *const src =
        "__global__ void k(int *a, int *o)\n"
        "{\n"
        "    int i = threadIdx.x;\n"
        "    a[i] = i;\n"
        "    __syncthreads();\n"
        "    o[i] = a[(i + 1) % blockDim.x];\n"
        "}\n";
    FILE *f, *g;
    size_t n;

    f = fopen("build/iss463.cu", "w");
    CHNE(f, NULL);
    if (!f) return;
    fputs(src, f);
    fclose(f);
    remove("build/iss463.metal");
    CHEQ(th_run(BC_BIN " --metal build/iss463.cu -o build/iss463.metal",
                obuf, TH_BUFSZ), 0);
    g = fopen("build/iss463.metal", "rb");
    CHNE(g, NULL);
    if (!g) return;
    n = fread(sbuf, 1, sizeof sbuf - 1, g);
    fclose(g);
    sbuf[n] = '\0';
    CHNE(strstr(sbuf, "threadgroup_barrier(mem_flags::mem_threadgroup"
                      " | mem_flags::mem_device);"), NULL);
    CHEQ(strstr(sbuf, "threadgroup_barrier(mem_flags::mem_threadgroup);"), NULL);
    PASS();
}
TH_REG("iss", 463, "Metal barrier orders device memory too", iss463)
