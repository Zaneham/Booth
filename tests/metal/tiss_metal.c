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

static void iss470(void)
{
    const char *out = "build/iss470.metal";
    for (int mix = 0; mix < 2; mix++) {
        for (int n = 64; n <= 65; n++) {
            int nk = mix ? 40 : n;
            FILE *f = fopen("build/iss470.cu", "w");
            CHNE(f, NULL);
            for (int i = 0; i < nk; i++)
                fprintf(f, "__global__ void k%d(int *o) { o[0] = %d; }\n", i, i);
            for (int i = 0; i < n - nk; i++)
                fprintf(f, "__device__ int d%d() { return %d; }\n", i, i);
            int bad = ferror(f);
            CHEQ(fclose(f), 0);
            CHEQ(bad, 0);

            if (th_exist(out)) CHEQ(remove(out), 0);
            int rc = th_run(BC_BIN " --metal build/iss470.cu -o build/iss470.metal",
                            obuf, TH_BUFSZ);
            if (n > 64) {
                CHEQ(rc, 1);
                CHNE(strstr(obuf, "E545: metal:"), NULL);
                CHNE(strstr(obuf, "kernels and device functions"), NULL);
                CHNE(strstr(obuf, "64"), NULL);
                CHECK(!th_exist(out));
                continue;
            }
            CHEQ(rc, 0);
            CHNE(is_file(out), 0);
            const char *p = sbuf;
            for (int i = 0; i < n; i++) {
                char sig[48];
                if (i < nk) snprintf(sig, sizeof sig, "kernel void k%d(", i);
                else snprintf(sig, sizeof sig, "int d%d(void)\n{", i - nk);
                p = strstr(p, sig);
                CHNE(p, NULL);
                p = strchr(p, '}');
                CHNE(p, NULL);
            }
        }
    }
    CHEQ(remove("build/iss470.cu"), 0);
    PASS();
}
TH_REG("iss", 470, "Metal reports the shared 64-function limit", iss470)
