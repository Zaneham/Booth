struct wide { int v[25]; };

__global__ void k(int *out)
{
    struct wide *w = (struct wide *)out;
    int x = threadIdx.x;

    w[x & 3].v[(x >> 2) & 15] = x * 7 + 1;
}
