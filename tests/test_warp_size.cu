__global__ void test_warpsize(int *out) {
    if (threadIdx.x == 0) *out = (warpSize == 32 || warpSize == 64);
}
