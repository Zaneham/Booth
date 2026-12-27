__global__ void swap(int *out, int n)
{
    int t = threadIdx.x;
    int a = t, b = t + 100;
    for (int k = 0; k < n; k++) { int c = a; a = b; b = c; }
    out[t] = a * 1000 + b;
}

__global__ void lost(int *out, int n)
{
    int t = threadIdx.x;
    int x = t, y, k = 0;
    do { y = x; x = x + 3; k = k + 1; } while (k < n);
    out[t] = y * 1000 + k;
}
