__global__ void mixw(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int a = k - 1;
    unsigned u = (unsigned)a;
    unsigned char c = (unsigned char)(k + 200);
    long long n = 0x100000000ll + k;
    long long m = -n;
    unsigned long long q = 5ull + (unsigned long long)k;

    out[i] = (i < n) + 2 * (n > a) + 4 * (n + i != i) + 8 * (m < i)
           + 16 * (u > (long long)i) + 32 * (a > q) + 64 * (a > (unsigned)i)
           + 128 * (c > a) + 256 * (a < (long long)u) + 512 * (k <= m);
}
