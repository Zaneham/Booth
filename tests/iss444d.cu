__global__ void k(int *out)
{
    int x = threadIdx.x, r = 0;

    if (__any_sync(0xffffffffu, x >= 0)) r += 1;
    if (__any_sync(0xffffffffu, x > 9999)) r += 2;
    if (__all_sync(0xffffffffu, x < 9999)) r += 4;
    if (__all_sync(0xffffffffu, x < 0)) r += 8;
    if (x & 1) {
        if (__all_sync(0xaaaaaaaau, (x & 1) == 1)) r += 16;
        if (__any_sync(0xaaaaaaaau, (x & 1) == 0)) r += 32;
    }
    out[x] = r;
}
