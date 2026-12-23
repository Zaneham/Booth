/* i picks the element, so ps stays on the stack at any -O. Both entries point
 * into `in`, and the load that follows has to use in's base and not out's. */
__global__ void keep(float *out, float *in)
{
    int i = threadIdx.x;
    float *ps[2];

    ps[0] = in;
    ps[1] = in + 8;
    out[i] = ps[i & 1][i];
}
