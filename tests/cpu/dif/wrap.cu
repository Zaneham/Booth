__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    unsigned n = (unsigned)(i + k);
    unsigned a = 0x7FFFFFFEu + n;
    unsigned b = 0x10000u * (n + 0xFFFEu);
    unsigned c = n - 3u;
    unsigned d = (n + 0xFFFFFFFEu) * (n + 0xFFFFFFFEu);

    o[0] = a > 0x80000001u;
    o[1] = b < 0x30000u;
    o[2] = c > 0xFFFFFFFDu;
    o[3] = (int)(d >> 1);
    o[4] = (int)((a + a) / 3u);
    o[5] = (int)((c * 5u) % 7u);
    o[6] = (int)(a - b) < 0;
    o[7] = (a ^ b) >= (c | 1u);
}
