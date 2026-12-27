#ifndef ALGN
#define ALGN 8
#endif

__global__ void k(int *o, int n)
{
    int i = threadIdx.x + n;
    alignas(ALGN) long long t[2];
    int u[3];

    for (int q = 0; q < 2; q++) t[q] = ((long long)i << 32) + q;
    for (int q = 0; q < 3; q++) u[q] = i * 10 + q;
    o[threadIdx.x] = (int)(t[i & 1] >> 32) * 100 + (int)t[i & 1] + u[i % 3];
}
