__global__ void copyz(int *out, const int *in)
{
    out[threadIdx.x] = in[blockIdx.z];
}
