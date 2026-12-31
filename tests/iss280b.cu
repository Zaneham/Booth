__global__ void none(long long *q, const long long *a, int b)
{
    int i = threadIdx.x;
    q[i] = a[i] * b - i;
}
