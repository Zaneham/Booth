#include <definitely_not_a_real_header.h>

__global__ void mh(int *o) { o[threadIdx.x] = 1; }
