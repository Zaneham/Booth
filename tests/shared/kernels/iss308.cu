extern "C" __global__ void dvmix(unsigned *o, int seed)
{
    unsigned t = threadIdx.x;
    unsigned x = (unsigned)seed + t * 2654435761u + 1u;
    unsigned h[4] = { 0u, 0u, 0u, 0u };
    for (int i = 0; i < 4000; i++) {
        x = x * 1664525u + 1013904223u; unsigned a = x;
        x = x * 1664525u + 1013904223u; unsigned b = x;
        unsigned k = (unsigned)i & 7u;
        if (k == 1u) b >>= 16;
        if (k == 2u) b >>= 27;
        if (k == 3u) a >>= 20;
        if (k == 4u) b |= 0x80000000u;
        if (k == 5u) { a |= 0xfffffff0u; b &= 15u; }
        if (k == 6u) b = a;
        if (k == 7u) b = a + 1u;
        if (b == 0u) b = 1u;
        int c = (int)a, d = (int)b;
        if (c == (int)0x80000000 && d == -1) d = 1;
        h[0] = h[0] * 31u + a / b;
        h[1] = h[1] * 31u + a % b;
        h[2] = h[2] * 31u + (unsigned)(c / d);
        h[3] = h[3] * 31u + (unsigned)(c % d);
    }
    o[t] = h[t & 3u];
}

extern "C" __global__ void dvzero(int *o, int z)
{
    unsigned a = 0x89abcdefu;
    int c = -77, m = (int)0x80000000 + z, n = z - 1;
    if (threadIdx.x != 0u) return;
    o[0] = (int)(a / (unsigned)z);
    o[1] = (int)(a % (unsigned)z);
    o[2] = c / z;
    o[3] = c % z;
    o[4] = m / n;
    o[5] = m % n;
    o[6] = 7;
    o[7] = 7;
}
