__constant__ float tu_gk;

__global__ void tu_kg2(float *o) { if (threadIdx.x == 0) o[1] = tu_gk * 3.0f; }
