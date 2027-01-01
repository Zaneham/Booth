__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    unsigned n = (unsigned)(i + k);
    unsigned a = 0x80000000u + n;
    unsigned e = (n + 1u) << 31;
    long long c = 0x123456789ABCDEF0ll + (long long)n;
    unsigned long long d = 0x8000000000000001ull + (unsigned long long)n;

    o[0] = (int)__umulhi(a, 4u + n);
    o[1] = (int)(c >> 32);
    o[2] = (int)(d >> 60);
    o[3] = (e > 0x80000001u) + 2 * (e >= 0x80000000u);
    o[4] = (int)(d % 1000000007ull);
    o[5] = (int)__umul64hi(d, 0xFFFFFFFF00000003ull);
    o[6] = (int)(c & 0x00FF00FF00FF00FFll) ^ (int)((c & 0x00FF00FF00FF00FFll) >> 32);
    o[7] = a == 0x80000003u;
}
