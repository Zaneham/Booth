#include <cassert>

__global__ void k(int *out, int lim)
{
    int i = threadIdx.x;
    assert(i < lim);
    out[i] = i + 100;
}
