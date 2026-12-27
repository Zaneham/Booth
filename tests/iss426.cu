__global__ void k(int *out, int n)
{
    int t = threadIdx.x;
    out[t] = (t & 1) ? -1 : -16;
}
