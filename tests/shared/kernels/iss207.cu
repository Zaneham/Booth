__global__ void udv(int *out, unsigned d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned u = 0xFFFFFFF0u + (unsigned)i;
    unsigned q = u / d;
    out[i] = (int)q < 0 ? 1 : 0;
}
