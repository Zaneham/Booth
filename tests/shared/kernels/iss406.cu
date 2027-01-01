__global__ void k(int *out, int n)
{
    int t = threadIdx.x, r = 7;
    if (t == 2) r = 22;
    out[t] = r;
}
