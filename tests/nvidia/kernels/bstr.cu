__global__ void ccopy(char *out, const char *in)
{
    if (threadIdx.x == 0)
        for (int i = 0; i < 16; i++)
            out[i] = in[i];
}
