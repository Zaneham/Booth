/* t is 8 when this runs, so a is 258 before the cast and 2 after it. */

__device__ __noinline__ unsigned char f8(unsigned char a, int b)
{
    return (unsigned char)(a + b);
}

__global__ void k(int *o, int t, unsigned char c)
{
    if (threadIdx.x) return;
    long long w = (long long)t << 32 | t;
    unsigned char a = (unsigned char)(t + 250);
    unsigned char b = (unsigned char)(w + 250);
    signed char s = (signed char)(t + 125);
    unsigned char m = a;
    unsigned char z = (unsigned char)(t + 248);

    o[0] = a;
    o[1] = b;
    o[2] = s;
    o[3] = a == 2;
    o[4] = a < 5;
    o[5] = (int)(float)a;
    o[6] = (int)((long long)a >> 1);
    m -= 9;  o[7] = m;
    m *= 77; o[8] = m;
    m /= 3;  o[9] = m;
    m >>= 1; o[10] = m;
    o[11] = f8(a, 255);
    o[12] = c;
    o[13] = z ? 1 : 0;
    if (z) o[14] = 1; else o[14] = 2;
    o[15] = o[(unsigned char)(t + 256)];
    o[16] = __popc(a);
    o[17] = o[17 + (signed char)(t + 246)];
}
