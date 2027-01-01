__global__ void pfmt(int *out, int n)
{
    int i = threadIdx.x;
    int r = printf("lane %d of %d half %.2f big %lld %s\n", i, n,
                   i * 0.5f, (long long)n << 33, "ok");
    out[i] = r * 100 + i * n;
}

__global__ void pbar(int *out)
{
    int i = threadIdx.x;
    if (i == 1) printf("no args\n");
    out[i] = i + 7;
}

__global__ void pmix(int *out, const int *in)
{
    int i = threadIdx.x;
    int a = in[i], s = 0;
    bool b0 = a > 3, b1 = (a & 2) != 0;

    out[i + 8] = b0 ? a : 1;
    out[i + 16] = b1 ? a : 2;
    if (a >= 0) {
        s += 1;
        if (a != 5) {
            s += 10;
            for (int j = 0; j < (a & 3); j++) {
                if (j == 1) s += printf("mix %d %d\n", a, j) * 100;
                s ^= in[j];
            }
        }
    }
    s = __shfl_xor_sync(0xffffffffu, s, 1);
    out[i] = s + (b0 ? 1000 : 0) + (b1 ? 2000 : 0);
}

__global__ void podd(int *out, const int *in)
{
    int i = threadIdx.x;
    int r = printf("odd %lld\n", (long long)i << 40);
    int t[3];

    for (int k = 0; k < 3; k++) t[(k + i) % 3] = in[i] * (k + 1);
    out[i] = r + t[0] + t[1] * 10 + t[2] * 100;
}
