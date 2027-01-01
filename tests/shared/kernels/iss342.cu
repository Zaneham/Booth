/* #342: an enumerator takes the value of a constant expression. */

enum A { A0 = -50, A1, A2 = 1 << 4, A3, A4 = (2, 3), A5 = 'a', A6 = A2 + 2 };
enum class S { P = -30, Q, R = P - 1 };

/* Even threads write the first four, odd ones the rest. */
__global__ void k(int *out)
{
    int t = threadIdx.x & 1, *o = out + 4 * threadIdx.x;

    o[0] = t ? A5 : A0;
    o[1] = t ? A6 : A1;
    o[2] = t ? (int)S::Q : A3;
    o[3] = t ? (int)S::R : A4;
}
