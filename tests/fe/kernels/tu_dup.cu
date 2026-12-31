__global__ void tu_klib(int *o) { if (threadIdx.x == 0) o[0] = 99; }
