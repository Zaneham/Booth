/* One thread per output element. b is stored transposed, so both sides of
 * the dot product run along a row. */
__global__ void mm(float *c, const float *a, const float *b, int n)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int r = t / n, q = t % n;
    float s = 0.0f;

    for (int k = 0; k < n; k++)
        s += a[r * n + k] * b[q * n + k];
    c[t] = s;
}
