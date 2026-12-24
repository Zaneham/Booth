__global__ void licm(int *out, int a, int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int s = 0;
    for (int k = 0; k < 4; k++)
        s += a * b + k;
    out[i] = s;
}

/* Second kernel: its preheader is not at index 0 of the module. */
__global__ void licm2(int *out, int a, int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int s = 0;
    for (int k = 0; k < 6; k++)
        s += a * b - k;
    out[i] = s;
}
