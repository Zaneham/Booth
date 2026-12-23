__global__ void licm(int *out, int a, int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int s = 0;
    for (int k = 0; k < 4; k++)
        s += a * b + k;
    out[i] = s;
}
