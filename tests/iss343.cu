/* #343: a op= b takes the type a op b has, and is converted to a's type
 * afterwards. */

__global__ void k(int *out, int z)
{
    int x = z + threadIdx.x, r;
    unsigned char q = (unsigned char)(200 + (x & 7));
    unsigned short u = (unsigned short)(60000 + x);
    signed char s = (signed char)(x - 100);
    int i = x + 5, j = x + 2, n = x - 1;

    q >>= 2;
    r = q;
    i *= 1.5f;
    r += i << 6;
    u >>= 3;
    r += u << 8;
    j += 1.75f;
    r += j << 3;
    n -= 1.5f;
    r += n << 5;
    s >>= 1u;
    r += s << 2;
    r += (q *= 5) << 22;
    out[threadIdx.x] = r;
}
