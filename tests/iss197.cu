/* #197: a short-circuit condition is a phi of i1 that the branch then
 * tests again. One kernel so the CPU backend's single-kernel object
 * carries both spellings; the stores let the run check the answers did
 * not move. Only lane 0 writes, or the emulator reports every store as
 * a race between the lanes. */

__global__ void k(int *out, int n, int a, int b)
{
    int i = 0;
    while (i < n && a > 0 && b > 0) {
        i += a + b;
        a--;
        b--;
    }
    if (threadIdx.x == 0) {
        out[0] = i;
        out[1] = a;
        out[2] = b;
    }

    while (i < n || a > 0) {
        i++;
        a--;
    }
    if (threadIdx.x == 0) {
        out[3] = i;
        out[4] = a;
    }

    if (a > 0 || b > 0) {
        if (threadIdx.x == 0) out[5] = 3;
    } else {
        if (threadIdx.x == 0) out[5] = 4;
    }
}
