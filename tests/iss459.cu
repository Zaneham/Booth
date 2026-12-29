__global__ void neg(int *out, float *f, int n)
{
    int *mid = out + 8 * threadIdx.x + 4;
    float *g = f + 2 * threadIdx.x;
    mid[0] = n == -2;
    mid[1] = n > -5;
    mid[2] = n / -2;
    mid[3] = -9 >> (n & 3);
    mid[-1] = n;
    g[0] = __int_as_float(0xBF800000);
    g[1] = __int_as_float(0x80000000);
}

__global__ void big(unsigned *out, unsigned n)
{
    unsigned *o = out + 8 * threadIdx.x;
    o[0] = n < 0xFFFFFFF0u;
    o[1] = n / 0xF0000000u;
    o[2] = n % 0xF0000000u;
    o[3] = 0xF0000000u >> (n & 7);
    o[4] = n * 0xF0000001u;
}
