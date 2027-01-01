__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    unsigned n = (unsigned)(i + k);
    unsigned u = 0xFFFFFFF0u + n * 3u;
    unsigned v = n + 1u;
    int s = -2000000000 + (int)n * 7;
    int t = (int)n - 3;
    long long x = -0x123456789ABll * (long long)(n + 1u);
    unsigned long long w = 0xFFFFFFFFFFFFFF00ull + (unsigned long long)n;

    if (t == 0) t = 5;
    o[0] = (int)(u / v);
    o[1] = (int)(u % v);
    o[2] = s / t;
    o[3] = s % t;
    o[4] = (int)(x / (long long)t);
    o[5] = (int)(x % (long long)t);
    o[6] = (int)(w / (unsigned long long)v) ^ (int)((w / (unsigned long long)v) >> 32);
    o[7] = (int)(w % 0x100000001ull);
}
