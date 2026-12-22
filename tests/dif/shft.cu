__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    unsigned n = (unsigned)(i + k);
    unsigned u = 0x80000001u + n * 0x01010101u;
    int s = (int)u;
    unsigned long long w = 0x8000000000000001ull + (unsigned long long)n * 0x0101010101010101ull;
    long long x = (long long)w;
    unsigned m = (n * 9u) & 31u;
    unsigned q = (n * 11u) & 63u;

    o[0] = (int)(u << m) ^ (int)(u >> m);
    o[1] = s >> m;
    o[2] = (int)(u >> 31) + (s >> 31);
    o[3] = (int)((w << q) >> 32) ^ (int)(w << q);
    o[4] = (int)((w >> q) >> 32) ^ (int)(w >> q);
    o[5] = (int)((x >> q) >> 32) ^ (int)(x >> q);
    o[6] = (int)(w >> 63) + (int)(x >> 63);
    o[7] = (int)((u << 1) >> 1) ^ (int)((w << 1) >> 33);
}
