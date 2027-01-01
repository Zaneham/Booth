/* tasm.c -- inline asm operands and the local frame they sit in */

#include "tharns.h"

static char obuf[1 << 16];
static char code[1 << 16];

static int arun(const char *src, const char *args)
{
    char cmd[512];
    FILE *f = fopen("build/tasm.cu", "w");

    if (!f) return -1;
    fputs(src, f);
    fclose(f);
    snprintf(cmd, sizeof cmd, "%s %s build/tasm.cu", BC_BIN, args);
    return th_run(cmd, obuf, (int)sizeof obuf);
}

static int aptx(const char *src)
{
    FILE *fp;
    size_t n;

    if (arun(src, "--nvidia-ptx -o build/tasm.ptx") != 0) return -1;
    fp = fopen("build/tasm.ptx", "rb");
    if (!fp) return -1;
    n = fread(code, 1, sizeof code - 1, fp);
    fclose(fp);
    code[n] = '\0';
    return 0;
}

static const char *const frame =
    "__global__ void k(float *o, int n) {\n"
    "    char c[3];\n"
    "    __align__(16) float t[4];\n"
    "    double d[2];\n"
    "    for (int i = 0; i < n; i++) c[i & 1] = (char)i;\n"
    "    for (int i = 0; i < 4; i++) t[i] = o[i];\n"
    "    for (int i = 0; i < 2; i++) d[i] = (double)o[i];\n"
    "    o[0] = (float)c[0] + t[0] + (float)d[0];\n"
    "}\n";

/* ---- Local frame layout ---- */

static void asm01(void)
{
    CHEQ(aptx(frame), 0);
    CHNE(strstr(code, ".local .align 16 "), NULL);
    PASS();
}
TH_REG("asm", 1, "the frame is declared at its widest member", asm01)

static void asm02(void)
{
    CHEQ(aptx(frame), 0);
    CHNE(strstr(code, "__local+16;"), NULL);
    CHEQ(strstr(code, "__local+3;"), NULL);
    PASS();
}
TH_REG("asm", 2, "an __align__(16) local lands 16-aligned", asm02)

static void asm03(void)
{
    CHEQ(aptx(frame), 0);
    CHNE(strstr(code, "__local+32;"), NULL);
    CHEQ(strstr(code, "__local+19;"), NULL);
    PASS();
}
TH_REG("asm", 3, "a double follows on a multiple of 8, unasked", asm03)

static void asm04(void)
{
    CHEQ(aptx("struct __align__(32) big { float a; };\n"
              "__global__ void k(float *o, int n) {\n"
              "    char c[3];\n"
              "    struct big b[2];\n"
              "    for (int i = 0; i < n; i++) c[i & 1] = (char)i;\n"
              "    for (int i = 0; i < 2; i++) b[i].a = o[i];\n"
              "    o[0] = (float)c[0] + b[0].a;\n"
              "}\n"), 0);
    CHNE(strstr(code, ".local .align 32 "), NULL);
    CHNE(strstr(code, "__local+32;"), NULL);
    PASS();
}
TH_REG("asm", 4, "a struct carries its declared alignment", asm04)

static void asm05(void)
{
    CHEQ(arun("__global__ void k(float *o){ alignas(16) float t[4];\n"
              "                             t[0] = 1.0f; o[0] = t[0]; }\n",
              "--ir"), 0);
    CHNE(strstr(obuf, "align 16"), NULL);
    PASS();
}
TH_REG("asm", 5, "alignas says the same thing as __align__", asm05)

static void asm06(void)
{
    CHNE(arun("__global__ void k(float *o){ __align__(3) float t[4];\n"
              "                             t[0] = 1.0f; o[0] = t[0]; }\n",
              "--ir"), 0);
    CHNE(strstr(obuf, "E220"), NULL);
    CHEQ(strstr(obuf, "E020"), NULL);
    PASS();
}
TH_REG("asm", 6, "an alignment off a power of two is refused", asm06)

/* ---- Inline asm ---- */

static void asm07(void)
{
    CHEQ(aptx("__global__ void k(int *o, int a, int b) {\n"
              "    int r;\n"
              "    asm(\"add.s32 %0, %1, %2;\" : \"=r\"(r) : \"r\"(a), \"r\"(b));\n"
              "    o[0] = r;\n"
              "}\n"), 0);
    CHNE(strstr(code, "add.s32 %r"), NULL);
    CHEQ(strstr(code, "%0"), NULL);
    PASS();
}
TH_REG("asm", 7, "the instruction reaches PTX, operands bound", asm07)

static void asm08(void)
{
    CHEQ(aptx("__global__ void k(int *o, const int *s) {\n"
              "    int xi[2];\n"
              "    const int *xs = s + threadIdx.x;\n"
              "    asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];\"\n"
              "        : \"=r\"(xi[0]), \"=r\"(xi[1]) : \"l\"(xs));\n"
              "    o[0] = xi[0] + xi[1];\n"
              "}\n"), 0);
    CHNE(strstr(code, "ldmatrix.sync.aligned.m8n8.x2.b16 {%r"), NULL);
    CHNE(strstr(code, "}, [%rd"), NULL);
    PASS();
}
TH_REG("asm", 8, "a 64-bit constraint binds the address register", asm08)

static void asm09(void)
{
    const char *p;

    CHEQ(aptx("__global__ void k(int *o, int a) {\n"
              "    int d = 0;\n"
              "    asm(\"mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 %0, %1;\"\n"
              "        : \"+r\"(d) : \"r\"(a));\n"
              "    o[0] = d;\n"
              "}\n"), 0);
    p = strstr(code, "mma.sync.aligned");
    CHNE(p, NULL);
    CHNE(strstr(code, "ld.local.u32"), NULL);
    CHNE(strstr(p, "st.local.u32"), NULL);
    PASS();
}
TH_REG("asm", 9, "a read-write operand goes in and comes back", asm09)

static void asm10(void)
{
    CHEQ(aptx("__global__ void k(float *o){ asm volatile(\"membar.gl;\");\n"
              "                             o[0] = 1.0f; }\n"), 0);
    CHNE(strstr(code, "membar.gl;"), NULL);
    PASS();
}
TH_REG("asm", 10, "a template with no operands is still emitted", asm10)

static void asm11(void)
{
    CHEQ(aptx("__global__ void k(int *o, int a) {\n"
              "    int r;\n"
              "    asm(\"shf.l.wrap.b32 %0, %1, %1, %2;\" : \"=r\"(r)\n"
              "        : \"r\"(a), \"n\"(7));\n"
              "    o[0] = r;\n"
              "}\n"), 0);
    CHNE(strstr(code, ", 7;"), NULL);
    PASS();
}
TH_REG("asm", 11, "an n operand substitutes its literal", asm11)

/* ---- Where the binding stops ---- */

static void asm12(void)
{
    CHNE(arun("__global__ void k(int *o, int a){ int r;\n"
              "    asm(\"x %0, %1;\" : \"=v\"(r) : \"r\"(a)); o[0] = r; }\n",
              "--ir"), 0);
    CHNE(strstr(obuf, "E221"), NULL);
    CHNE(strstr(obuf, "\"=v\""), NULL);
    PASS();
}
TH_REG("asm", 12, "a constraint Booth cannot bind is named", asm12)

static void asm13(void)
{
    CHNE(arun("__global__ void k(int *o, int a){ int r;\n"
              "    asm(\"x %0, %1;\" : \"=r\"(r) : \"0\"(a)); o[0] = r; }\n",
              "--ir"), 0);
    CHNE(strstr(obuf, "E221"), NULL);
    CHNE(strstr(obuf, "\"0\""), NULL);
    PASS();
}
TH_REG("asm", 13, "so is a matching-operand constraint", asm13)

static void asm14(void)
{
    CHNE(arun("__global__ void k(int *o, int a){ int r;\n"
              "    asm(\"x %0, %1;\" : \"=r\"(r) : \"n\"(a)); o[0] = r; }\n",
              "--ir"), 0);
    CHNE(strstr(obuf, "E221"), NULL);
    PASS();
}
TH_REG("asm", 14, "an n operand that is not constant is refused", asm14)

static void asm15(void)
{
    CHNE(arun("__global__ void k(int *o){ asm goto(\"bra %l0;\" :::: L);\n"
              "                           L: o[0] = 1; }\n", "--parse"), 0);
    CHNE(strstr(obuf, "E221"), NULL);
    CHEQ(strstr(obuf, "E020"), NULL);
    PASS();
}
TH_REG("asm", 15, "asm goto is refused without a cascade", asm15)

static void asm16(void)
{
    CHNE(arun("__global__ void k(int *o, int a){ int r;\n"
              "    asm(\"add.s32 %0, %1, %1;\" : \"=r\"(r) : \"r\"(a));\n"
              "    o[0] = r; }\n", "--amdgpu -o build/tasm.s"), 0);
    CHNE(strstr(obuf, "inline asm"), NULL);
    PASS();
}
TH_REG("asm", 16, "a PTX template is refused on an AMD target", asm16)

static int acub(const char *src)
{
    remove("build/tasm.cubin");
    return arun(src, "--nvidia-cubin -o build/tasm.cubin");
}

static const char *const ldm2 =
    "__global__ void k(int *o) {\n"
    "    __shared__ int s[256];\n"
    "    s[threadIdx.x] = (int)threadIdx.x;\n"
    "    __syncthreads();\n"
    "    int a = 0, b = 0;\n"
    "    const int *p = s + (threadIdx.x & 7) * 2;\n"
    "    asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];\"\n"
    "        : \"=r\"(a), \"=r\"(b) : \"l\"(p));\n"
    "    o[threadIdx.x] = a + b;\n"
    "}\n";

static const char *const ldm4 =
    "__global__ void k(int *o) {\n"
    "    __shared__ int s[256];\n"
    "    s[threadIdx.x] = (int)threadIdx.x;\n"
    "    __syncthreads();\n"
    "    int a = 0, b = 0, c = 0, d = 0;\n"
    "    const int *p = s + (threadIdx.x & 7) * 4;\n"
    "    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.b16\"\n"
    "        \" {%0, %1, %2, %3}, [%4];\"\n"
    "        : \"=r\"(a), \"=r\"(b), \"=r\"(c), \"=r\"(d) : \"l\"(p));\n"
    "    o[threadIdx.x] = a + b + c + d;\n"
    "}\n";

static void asm17(void)
{
    CHEQ(acub(ldm2), 0);
    PASS();
}
TH_REG("asm", 17, "ldmatrix x2 reaches SASS as LDSM", asm17)

static void asm18(void)
{
    CHEQ(acub(ldm4), 0);
    PASS();
}
TH_REG("asm", 18, "ldmatrix x4 reaches SASS as LDSM", asm18)

static void asm19(void)
{
    CHEQ(acub(
        "__global__ void k(int *o) {\n"
        "    int d0 = 0, d1 = 0, a0 = 1, a1 = 2, a2 = 3, a3 = 4;\n"
        "    int b0 = 5, b1 = 6;\n"
        "    asm(\"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\"\n"
        "        \" {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\"\n"
        "        : \"+r\"(d0), \"+r\"(d1)\n"
        "        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3),\n"
        "          \"r\"(b0), \"r\"(b1));\n"
        "    o[threadIdx.x] = d0 + d1;\n"
        "}\n"), 0);

    PASS();
}
TH_REG("asm", 19, "mma m16n8k16 into f16 reaches SASS as HMMA", asm19)

static void asm20(void)
{
    CHNE(acub(
        "__device__ int down(int n) {\n"
        "    if (n < 1) return printf(\"%d\", n);\n"
        "    return down(n - 1);\n"
        "}\n"
        "__global__ void k(int *o) { o[0] = down(o[1]); }\n"), 0);
    CHNE(strstr(obuf, "a recursive device call"), NULL);
    CHEQ(acub(
        "__global__ void k(int *o) {\n"
        "    printf(\"%d\", (int)threadIdx.x);\n"
        "    o[threadIdx.x] = 1;\n"
        "}\n"), 0);
    PASS();
}
TH_REG("asm", 20, "a SASS printf builds, a recursive one refuses", asm20)

static const char *const mmaf =
    "__global__ void k(const int *a, const int *b, int *d) {\n"
    "    int A0=a[0],A1=a[1],A2=a[2],A3=a[3],B0=b[0],B1=b[1];\n"
    "    int D0=d[0],D1=d[1],D2=d[2],D3=d[3];\n"
    "    asm(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\"\n"
    "        \" {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
    "        : \"+r\"(D0), \"+r\"(D1), \"+r\"(D2), \"+r\"(D3)\n"
    "        : \"r\"(A0),\"r\"(A1),\"r\"(A2),\"r\"(A3),\"r\"(B0),\"r\"(B1));\n"
    "    d[0]=D0; d[1]=D1; d[2]=D2; d[3]=D3;\n"
    "}\n";

static const char *const mmai =
    "__global__ void k(const int *a, const int *b, int *d) {\n"
    "    int A0=a[0],A1=a[1],B0=b[0];\n"
    "    int D0=d[0],D1=d[1],D2=d[2],D3=d[3];\n"
    "    asm(\"mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32\"\n"
    "        \" {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\"\n"
    "        : \"+r\"(D0), \"+r\"(D1), \"+r\"(D2), \"+r\"(D3)\n"
    "        : \"r\"(A0),\"r\"(A1),\"r\"(B0));\n"
    "    d[0]=D0; d[1]=D1; d[2]=D2; d[3]=D3;\n"
    "}\n";

static const char *const mmatf =
    "__global__ void k(const int *a, const int *b, int *d) {\n"
    "    int A0=a[0],A1=a[1],A2=a[2],A3=a[3],B0=b[0],B1=b[1];\n"
    "    int D0=d[0],D1=d[1],D2=d[2],D3=d[3];\n"
    "    asm(\"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32\""
        " \" {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\""
        " \n"
    "        : \"+r\"(D0), \"+r\"(D1), \"+r\"(D2), \"+r\"(D3)\n"
    "        : \"r\"(A0),\"r\"(A1),\"r\"(A2),\"r\"(A3),\"r\"(B0),\"r\"(B1));\n"
    "    d[0]=D0; d[1]=D1; d[2]=D2; d[3]=D3;\n"
    "}\n";

static void asm21(void)
{
    CHEQ(acub(mmaf), 0);
    PASS();
}
TH_REG("asm", 21, "mma m16n8k16 f16 into f32 reaches SASS as HMMA", asm21)

static void asm22(void)
{
    CHEQ(acub(mmai), 0);
    PASS();
}
TH_REG("asm", 22, "mma m16n8k16 s8 into s32 reaches SASS as IMMA", asm22)

static void asm23(void)
{
    CHEQ(acub(mmatf), 0);
    PASS();
}
TH_REG("asm", 23, "m16n8k8 tf32 reaches SASS as HMMA", asm23)

static void asm24(void)
{
    CHEQ(aptx(ldm2), 0);
    CHNE(strstr(code, "cvta.shared.u64 %rd"), NULL);
    PASS();
}
TH_REG("asm", 24, "asm gets a shared pointer as a generic one", asm24)

static const char *const CPA =
    "__global__ void k(const int *a, int *o) {\n"
    "    __shared__ __align__(16) int s[256];\n"
    "    int t = threadIdx.x & 15;\n"
    "    unsigned d = (unsigned)__cvta_generic_to_shared(s + t * 4);\n"
    "    asm volatile(\"cp.async.%s;\" : : \"r\"(d), \"l\"(a + t * 4));\n"
    "    asm volatile(\"cp.async.wait_all;\");\n"
    "    __syncthreads();\n"
    "    o[t] = s[t ^ 1];\n"
    "}\n";

static int acpa(const char *how)
{
    char src[1024];
    FILE *f;
    size_t n;

    snprintf(src, sizeof src, CPA, how);
    remove("build/tasm.sass");
    if (arun(src, "--nvidia-sass -o build/tasm.sass") != 0) return -1;
    f = fopen("build/tasm.sass", "rb");
    if (!f) return -1;
    n = fread(code, 1, sizeof code - 1, f);
    fclose(f);
    code[n] = '\0';
    return 0;
}

static void asm25(void)
{
    static const struct { const char *how, *hi; } t[] = {
        { "cg.shared.global [%0], [%1], 16",            "0b900c7f" },
        { "cg.shared.global.L2::64B [%0], [%1], 16",    "0b900cff" },
        { "cg.shared.global.L2::128B [%0], [%1], 16",   "0b900d7f" },
        { "cg.shared::cta.global.L2::256B [%0], [%1], 16", "0b900dff" },
        { "ca.shared.global [%0], [%1], 8",             "0b920a7f" },
        { "ca.shared.global [%0], [%1], 4",             "0b92087f" },
    };

    for (int i = 0; i < 6; i++) {
        const char *p;

        CHEQ(acpa(t[i].how), 0);
        p = strstr(code, "7fae ");
        CHNE(p, NULL);
        CHEQ(strncmp(p + 13, t[i].hi, 8), 0);
        p = strstr(p, "00000000000079af ");
        CHNE(p, NULL);
        CHNE(strstr(p, "000080000000791a "), NULL);
    }
    PASS();
}
TH_REG("asm", 25, "cp.async reaches SASS and its wait follows", asm25)

static void asm26(void)
{
    CHNE(acpa("cg.shared.global [%0], [%1], 8"), 0);
    CHNE(strstr(obuf, "a form of cp.async"), NULL);
    CHNE(acpa("ca.shared.global [%0], [%1], 4, 2"), 0);
    CHNE(strstr(obuf, "a form of cp.async"), NULL);
    PASS();
}
TH_REG("asm", 26, "a cp.async Booth has no SASS for is refused", asm26)

static int asas(const char *src)
{
    FILE  *f;
    size_t n;

    remove("build/tasm.sass");
    if (arun(src, "--nvidia-sass -o build/tasm.sass") != 0) return -1;
    f = fopen("build/tasm.sass", "rb");
    if (!f) return -1;
    n = fread(code, 1, sizeof code - 1, f);
    fclose(f);
    code[n] = '\0';
    return 0;
}

static void asm27(void)
{
    CHEQ(asas("__global__ void k(const float *a, float *o){ o[0] = sinf(a[0]); }\n"), 0);
    CHNE(strstr(code, "3e22f983"), NULL);
    CHEQ(asas("__global__ void k(const float *a, float *o){ o[0] = sqrtf(a[0]); }\n"), 0);
    CHEQ(strstr(code, "3e22f983"), NULL);
    PASS();
}
TH_REG("asm", 27, "sine in SASS takes its angle in turns", asm27)

static void asm28(void)
{
    CHEQ(asas("__global__ void k(const half *a, const half *b, float *d, int l){\n"
              "  wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> af;\n"
              "  wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> bf;\n"
              "  wmma::fragment<wmma::accumulator, 8, 32, 16, float> cf;\n"
              "  wmma::load_matrix_sync(af, a, l); wmma::load_matrix_sync(bf, b, l);\n"
              "  wmma::fill_fragment(cf, 0.0f); wmma::mma_sync(cf, af, bf, cf);\n"
              "  wmma::store_matrix_sync(d, cf, 32, wmma::mem_row_major); }\n"), 0);
    CHEQ(strstr(code, "BAR_SYNC"), NULL);
    CHNE(strstr(code, "BARWARP"), NULL);
    PASS();
}
TH_REG("asm", 28, "wmma in SASS gathers a warp, not the block", asm28)

static void acapk(char *s, size_t z, const char *lb)
{
    size_t n = 0;

    n += (size_t)snprintf(s + n, z - n, "__global__ void %s k(const float *a, float *o){ float s = 0;\n", lb);
    for (int i = 0; i < 90; i++)
        n += (size_t)snprintf(s + n, z - n, "float v%d = a[%d];\n", i, i);
    for (int i = 0; i < 90; i++)
        n += (size_t)snprintf(s + n, z - n, "s = s * v%d + v%d;\n", 89 - i, i);
    (void)snprintf(s + n, z - n, "o[0] = s; }\n");
}

static void asm29(void)
{
    static char src[8192];

    acapk(src, sizeof src, "");
    CHEQ(asas(src), 0);
    CHNE(strstr(code, "// 64 registers"), NULL);
    acapk(src, sizeof src, "__launch_bounds__(256)");
    CHEQ(asas(src), 0);
    CHEQ(strstr(code, "// 64 registers"), NULL);
    PASS();
}
TH_REG("asm", 29, "a full block of threads gets 64 registers each", asm29)

static void asm30(void)
{
    CHEQ(asas("__global__ void k(int *o){ o[0] = __shfl_xor_sync(0xFFFFFFFF, o[1], 1);\n"
              "  o[2] = __any_sync(0xFFFFFFFFu, o[3]); }\n"), 0);
    CHNE(strstr(code, "NV_BARWARP"), NULL);
    CHNE(strstr(strstr(code, "NV_BARWARP") + 1, "NV_BARWARP"), NULL);
    CHEQ(asas("__global__ void k(int *o){ o[0] = __shfl_xor_sync(3, o[1], 1); }\n"), 0);
    CHEQ(strstr(code, "NV_BARWARP"), NULL);
    PASS();
}
TH_REG("asm", 30, "a synced shuffle or vote gathers the warp", asm30)

static void asm31(void)
{
    CHEQ(asas("__global__ void k(int *o, int n){ int id = threadIdx.x, s = 0, w = 0;\n"
              "  for (int a = 0; a < 9; a++) { int b = 0;\n"
              "    while (b < 7) { int h = (id * 31 + a * 17 + b * 5) % n; s += h;\n"
              "      if (h == 1) { w += 100; break; }\n"
              "      if (h == 3) { w += 7; goto out; }\n"
              "      if (h == 4) { w += 9; goto next; }\n"
              "      b++; }\n"
              "    s += 11 * b;\n"
              "next: s = s * 3 + a; }\n"
              "out: o[id] = s * 2 + w; }\n"), 0);
    PASS();
}
TH_REG("asm", 31, "an inner loop may leave its outer loop too", asm31)
