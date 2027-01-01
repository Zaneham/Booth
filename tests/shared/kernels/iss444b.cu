__global__ void k(int *out)
{
    int x = threadIdx.x, a[16], s = 0;

    for (int i = 0; i < 16; i++) a[(i + x) & 15] = i * 3 + x;
    a[x & 15] += 1000;
    for (int i = 0; i < 16; i++) s = s * 3 + a[(i * 5 + x) & 15];
    out[x] = s;
}
