__global__ void k(int *out, int n)
{
    int m = n * 0 + 456;
    int c = (signed char)m;
    int s = (short)(m * 100);

    out[threadIdx.x] = threadIdx.x + c;
    out[threadIdx.x + 64] = threadIdx.x + s;
}
