#ifndef NP
#define NP 12
#endif

__global__ void k(int *o, int n)
{
    int i = threadIdx.x + n, r = i;
    long long w = (long long)i << 33;
    bool a = i > 1, b = i > 2, c = i < 6, d = i != 4, e = i < 3;
#if NP > 5
    bool f = i > 5;
#endif
#if NP > 6
    bool g = i != 2;
#endif
#if NP > 7
    bool h = i > 4, j = i < 1, m = i != 7;
    bool p = w > (3LL << 33), q = w < (5LL << 33);
#endif

    for (int z = 0; z <= i; z++) {
        r = r * 3 + (a ? 1 : 0);
        r = r * 3 + (b ? 1 : 0);
        r = r * 3 + (c ? 1 : 0);
        r = r * 3 + (d ? 1 : 0);
        if (e) r += z;
#if NP > 5
        r = r * 3 + (f ? 1 : 0);
#endif
#if NP > 6
        r = r * 3 + (g ? 1 : 0);
#endif
#if NP > 7
        if (h) r ^= z * 5;
        r = r * 3 + (j ? 1 : 0);
        r = r * 3 + (m ? 1 : 0);
        r = r * 3 + (p ? 1 : 0);
        if (q) r -= 7;
#endif
    }
    o[threadIdx.x] = r + (int)(w >> 33);
}
