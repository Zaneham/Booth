/* AMD. Imagine actually writing a manual down. Weirdos. */

#include "tiss.h"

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

static void iss523(void)
{
    static const char *const bad[] = {
        "__global__ void k(float *a, float *o){ o[0] = (float)fmax(a[0], 1.0); }\n",
        "__global__ void k(int *a, float *o){ o[0] = (float)sqrt(a[0]); }\n",
        "__global__ void k(float *a, float *o){ o[0] = (float)(a[0] * 0.5); }\n",
        "__global__ void k(int *a, int *o){ o[0] = a[0] < 1.5; }\n",
        "__global__ void k(int *c, float *o){ double d = c[0] ? 1.5 : 2.5; o[0] = (float)d; }\n",
        "__global__ void k(int n, float *a, float *o){ double s = 0.0; for (int i = 0; i < n; i++) s += a[i]; o[0] = (float)s; }\n",
        "__global__ void k(double *a, double *b){ b[0] = a[0]; }\n",
        "__global__ void k(double *b){ b[0] = 1.0; }\n",
        "__global__ void k(double x, int *o){ o[0] = (int)x; }\n",
        "__global__ void k(float *a, float *o){ o[0] = (float)(double)a[0]; }\n",
        "__global__ void k(double *a){ atomicAdd(a, 1.0); }\n"
    };
    static const struct { const char *tgt; const char *src; } ok[] = {
        { "--gfx1030", "__global__ void k(float *a, float *o){ o[0] = fmaxf(a[0], 1.5f); }\n" },
        { "--gfx942",  "__global__ void k(float *a, float *o){ o[0] = fmaxf(a[0], 1.5f); }\n" },
        { "--gfx942",  "__global__ void k(float *a){ printf(\"%f %f %f\\n\", a[0], (double)a[0], 1.5); }\n" },
        { "--gfx942",  "__global__ void k(const double *a, const double *b, double *c){ __builtin_mfma_f64_16x16x4_f64(a, b, c); }\n" },
        { "--gfx1030", "__device__ double dead(double x){ return x * 2.0; }\n__global__ void k(int *o){ o[0] = 1; }\n" },
        { "--gfx942",  "__device__ double dead(double x){ return x * 2.0; }\n__global__ void k(int *o){ o[0] = 1; }\n" },
        { "--gfx1030", "__constant__ int c[2] = { 3, 4 };\n__global__ void k(double u, int *o){ o[0] = c[o[1]]; }\n" },
        { "--gfx1030", "__global__ void k(double u, double *p, int *o){ o[0] = p != 0; }\n" },
        { "--gfx942",  "__global__ void k(double u, double *p, int *o){ o[0] = p != 0; }\n" }
    };
    static const char *const tg[] = { "--gfx1030", "--gfx942" };
    char cmd[256];

    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        FILE *f = fopen("build/iss523.cu", "wb");
        CHECK(f != NULL);
        fputs(bad[i], f);
        fclose(f);
        for (size_t t = 0; t < 2; t++) {
            snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu %s build/iss523.cu", tg[t]);
            CHNE(th_run(cmd, sbuf, TI_SBUF), 0);
            CHNE(strstr(sbuf, "E541"), NULL);
            CHNE(strstr(sbuf, "double"), NULL);
        }
    }
    for (size_t i = 0; i < sizeof ok / sizeof ok[0]; i++) {
        FILE *f = fopen("build/iss523.cu", "wb");
        CHECK(f != NULL);
        fputs(ok[i].src, f);
        fclose(f);
        snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu %s build/iss523.cu", ok[i].tgt);
        CHEQ(th_run(cmd, sbuf, TI_SBUF), 0);
    }
    PASS();
}
TH_REG("iss", 523, "AMD refuses scalar doubles", iss523)
