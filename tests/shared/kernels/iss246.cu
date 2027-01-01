__global__ void wide(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a = 0x80000000u + (unsigned)i;
    unsigned b = 4u + (unsigned)k;
    long long c = 0x123456789ABCDEF0ll + (long long)i;
    unsigned long long d = 0x8000000000000001ull + (unsigned long long)i;
    unsigned e = ((unsigned)(k + 1)) << 31;
    int m = i % 4;
    out[i] = m == 0 ? (int)__umulhi(a, b)
           : m == 1 ? (int)(c >> 32)
           : m == 2 ? (int)(d >> 60)
           : (e > 0x80000001u ? 1 : 0) + (e >= 0x80000000u ? 2 : 0);
}
