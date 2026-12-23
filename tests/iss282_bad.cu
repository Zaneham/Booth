/* Which buffer a slot holds is only known at run time, and the base has to be
 * picked at compile time. */
__global__ void two(float *out, float *a, float *b)
{
    int i = threadIdx.x;
    float *ps[2];

    ps[0] = a;
    ps[1] = b;
    out[i] = ps[i & 1][i];
}

/* The first load is fine until the store under it comes round the loop. */
__global__ void turn(float *out, float *a, float *b, int n)
{
    int i = threadIdx.x;
    float *ps[2];

    ps[0] = a;
    ps[1] = a;
    for (int k = 0; k < n; k++) {
        out[i + k] = ps[k & 1][i];
        ps[k & 1] = b;
    }
}
