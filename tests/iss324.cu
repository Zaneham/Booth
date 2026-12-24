/* #324: both arms of ?: are converted to their common type. bump() writes
 * through a pointer, so its ternaries lower to branches and a phi. */

__device__ int bump(int *p) { *p += 1; return *p; }

template <typename T>
__device__ T pick(int c, T a) { return c ? 0 : a; }

__global__ void k(int *out, int c, int z)
{
    unsigned char a = (unsigned char)(z + 200);
    signed char b = (signed char)(z - 1);
    unsigned short u = (unsigned short)(z + 60000);
    short s = (short)(z - 5);
    float f = 2.5f + z;
    int n = 0;

    if (threadIdx.x != 0) return;
    out[0] = c ? u : s;
    out[1] = c ? a : b;
    out[2] = (int)((c ? s : 5u) >> 1);
    out[3] = (int)(2 * (c ? 3 : f));
    out[4] = c ? (z < 1) : 7;
    out[5] = c ? a : bump(&n);
    out[6] = (int)(2 * (c ? bump(&n) : f));
    out[7] = (int)(2 * pick(c, f));
}
