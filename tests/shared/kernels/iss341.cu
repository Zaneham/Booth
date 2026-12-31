/* #341: a value used as a bool is compared with zero. Every operand here is
 * even, or a float, so keeping the low bit gets it wrong. Even threads write
 * the first four answers, odd ones the rest. */

__global__ void k(int *out, int x, float f)
{
    unsigned char a = (unsigned char)(x + 2), z = (unsigned char)x;
    bool b = a, d = f, g = true, h = true;
    int n = 0, p, q, r, s, t = threadIdx.x & 1, *o = out + 4 * threadIdx.x;

    g += x + 2;
    h &= x + 2;
    while (f && n < 3) n++;
    p = a && a;
    q = z || a;
    r = b + (bool)(x + 6) + 4 * g + 8 * h;
    s = (f || z) + 2 * (a && f);
    o[0] = t ? (f ? 3 : 4) : p;
    o[1] = t ? !f : q;
    o[2] = t ? s : r;
    o[3] = t ? n : (int)d;
}
