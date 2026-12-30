__global__ void k(float *out, float *x, int n)
{
    int i = threadIdx.x;
    float v = -1.0f;
    if (i < n) v = x[i];
    out[i] = v;
}

__global__ void either(int *out, int n)
{
    int i = threadIdx.x;
    out[i] = i < n || i == 7;
}

__global__ void flip(int *out, int n)
{
    int a = 3, b = 5;
    do {
        int t = a;
        a = b;
        b = t;
    } while (--n > 0);
    out[0] = 10 * a + b;
}
