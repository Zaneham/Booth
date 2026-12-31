__global__ void cf_deadarm(int *out, int x) {
    if ((128 <= 1024) && (128 % 32) == 0) out[threadIdx.x] = x;
    else                                  out[threadIdx.x] = 99;
}
