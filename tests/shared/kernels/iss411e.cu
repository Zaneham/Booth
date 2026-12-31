#define LIVE(i, w) \
    bool a = i > 1, b = i > 2, c = i < 6, d = i != 4, e = i < 3; \
    bool f = i > 5, g = i != 2, h = i > 4, j = i < 1, m = i != 7; \
    bool p = w > 25769803776LL, q = w < 42949672960LL

#define FOLD(r) \
    r = r * 3 + (a ? 1 : 0); r = r * 3 + (b ? 1 : 0); \
    r = r * 3 + (c ? 1 : 0); r = r * 3 + (d ? 1 : 0); \
    if (e) r += 5; \
    r = r * 3 + (f ? 1 : 0); r = r * 3 + (g ? 1 : 0)

#define MORE(r) \
    if (h) r ^= 11; \
    r = r * 3 + (j ? 1 : 0); r = r * 3 + (m ? 1 : 0); \
    r = r * 3 + (p ? 1 : 0); \
    if (q) r -= 7

__global__ void six(int *o)
{
    int i = threadIdx.x, r = i;
    bool a = i > 1, b = i > 2, c = i < 6, d = i != 4, e = i < 3;
    bool f = i > 5, g = i != 2;

    FOLD(r);
    r += printf("six %d %d\n", i, r) * 1000;
    FOLD(r);
    o[i] = r;
}

__global__ void many(int *o)
{
    int i = threadIdx.x, r = i;
    long long w = (long long)i * 8589934592LL;
    LIVE(i, w);

    for (int z = 0; z < 2; z++) {
        FOLD(r);
        MORE(r);
        if (d) r += printf("many %d %d %d %lld\n", i, z, r, w) * 1000;
        MORE(r);
        FOLD(r);
    }
    o[i] = r;
}

__global__ void odd(int *o)
{
    int i = threadIdx.x;
    alignas(64) int t[5];
    char u[3];

    for (int k = 0; k < 5; k++) t[(k + i) % 5] = i * 10 + k;
    for (int k = 0; k < 3; k++) u[(k + i) % 3] = (char)(i + k);
    int r = printf("odd %d %d %lld\n", t[2], (int)u[1], (long long)i * 1099511627776LL);
    r += (int)((size_t)&t[0] & 63) * 100000;
    o[i] = r + t[0] + t[4] * 10 + u[0] * 100 + u[2] * 1000;
}

#ifdef FAR
#define F1(k)  if ((s ^ (k)) & 4) s = s * 3 + b;
#define F4(k)  F1(k) F1((k) + 1) F1((k) + 2) F1((k) + 3)
#define F16(k) F4(k) F4((k) + 4) F4((k) + 8) F4((k) + 12)
#define F64(k) F16(k) F16((k) + 16) F16((k) + 32) F16((k) + 48)

__device__ int wide(int a, int b)
{
    int s = a;
    F64(0) F64(64) F64(128)
    return s;
}

__global__ void call(int *o)
{
    int i = threadIdx.x, r = i;
    long long w = (long long)i * 8589934592LL;
    LIVE(i, w);

    for (int z = 0; z < 2; z++) {
        FOLD(r);
        MORE(r);
        if (d) r ^= wide(r, z);
        MORE(r);
        FOLD(r);
    }
    o[i] = r;
}

__global__ void both(int *o)
{
    int i = threadIdx.x, r = i;
    long long w = (long long)i * 8589934592LL;
    LIVE(i, w);
    alignas(64) long long t[3];

    for (int k = 0; k < 3; k++) t[(k + i) % 3] = w + k;
    FOLD(r);
    r += wide(r, i);
    MORE(r);
    r += printf("both %d %lld\n", r, t[1]);
    FOLD(r);
    MORE(r);
    o[i] = r + (int)(t[0] / 8589934592LL) + (int)t[2];
}
#endif
