__global__ void wdiv(int *out, int n)
{
    int t = threadIdx.x, k = 0;
    while (k < n && k * k < t) k++;
    out[t] = k;
}

__global__ void ddiv(int *out, int n)
{
    int t = threadIdx.x, k = 0;
    do { k++; } while (k < (t & 7));
    out[t] = k + n;
}
