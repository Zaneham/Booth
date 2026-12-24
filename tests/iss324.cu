/* #324: both arms of ?: are converted to their common type. add() writes
 * through a pointer, so its ternaries lower to branches and a phi. */

__device__ int add(int *p) { *p += 1; return *p; }

template <typename T>
__device__ T pick(int c, T a) { return c ? 0 : a; }

__global__ void k(int *out, int z)
{
    int x = z + threadIdx.x, c = x & 1, n = 0, r;
    unsigned char a = (unsigned char)(200 + (x & 7));
    signed char b = (signed char)(x - 100);
    unsigned short u = (unsigned short)(60000 + x);
    float f = x + 2.5f;

    r  = (c ? a : b) + 100;                         /* 8 bits */
    r += (c ? u : b) << 4;
    r += (int)((c ? b : 5u) >> 24) << 2;            /* unsigned */
    r += (int)(2 * (c ? 3 : f)) << 8;
    r += (c ? (x < 1) : 7) << 12;
    r += (c ? a : add(&n)) << 16;
    r += (int)(2 * (c ? add(&n) : f)) << 3;
    r += (int)(2 * pick(c, f)) << 5;
    out[threadIdx.x] = r;
}
