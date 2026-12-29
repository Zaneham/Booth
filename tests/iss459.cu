__global__ void neg(int *out, float *f, int n)
{
    int *mid = out + 8;
    out[0] = n == -2;
    out[1] = n > -5;
    out[2] = n / -2;
    out[3] = -9 >> (n & 3);
    mid[-1] = n;
    f[0] = __int_as_float(0xBF800000);
    f[1] = __int_as_float(0x80000000);
}

__global__ void big(unsigned *out, unsigned n)
{
    out[0] = n < 0xFFFFFFF0u;
    out[1] = n / 0xF0000000u;
    out[2] = n % 0xF0000000u;
    out[3] = 0xF0000000u >> (n & 7);
    out[4] = n * 0xF0000001u;
}
