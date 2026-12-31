__global__ void wrap(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned a = 0x7FFFFFFEu + (unsigned)(i + k);
    unsigned b = 0x10000u * ((unsigned)(i + k) + 0xFFFEu);
    unsigned c = (unsigned)(i + k) - 3u;
    int r = 0;
    if (a > 0x80000001u) r += 1;
    if (b < 0x30000u) r += 2;
    if (c > 0xFFFFFFFDu) r += 4;
    out[i] = r;
}
