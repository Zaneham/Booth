using u32 = unsigned int;
using f32 = float;

struct C {
    static constexpr unsigned u = 4000000000u;
    static constexpr float f = 2.0f;
};

template <typename T>
__device__ int tsz(T x)
{
    return (int)sizeof(sqrt(1 + x)) * 100
         + (int)sizeof(sqrt(1u + x)) * 10
         + (int)sizeof(fmax(1.0f, 1LL + x));
}

template <typename T>
__device__ int tll(T x) { return (int)sizeof(1LL + x); }

/* 32 cases, 8 to a launch. Latimer sets w to 64 and runs 64 lanes, which
 * goes through all of them. */
__global__ void k(int *o, int w)
{
    int i = threadIdx.x, t = (i + w * 8) & 31, n = (t & 7) + 2;
    unsigned u = 4000000000u + (unsigned)t;
    u32 lu;
    lu = 4000000000u + (u32)t;
    f32 lf = 2.0f;
    float f = (float)n;
    double *dp = 0;
    auto au = 4000000000u;
    auto al = 4000000000ULL;
    auto aul = 4000000000UL;
    unsigned char uc = 200;
    auto ac = uc;
    unsigned short us = 50000;
    auto as = us;
    auto round = [=](int a, int b) -> int { return (a + b - 1) / b * b; };

    if (t == 0) o[i] = (int)(log2f(n + 8) * 100.0f);
    if (t == 1) o[i] = (int)(__log2f(n + 4) * 100.0f);
    if (t == 2) o[i] = (int)(sqrtf(u));
    if (t == 3) o[i] = (int)(fabsf(-n) * 10.0f + 0.5f);
    if (t == 4) o[i] = (int)(floorf(u) / 65536.0f);
    if (t == 5) o[i] = (int)(rintf(u) / 65536.0f);
    if (t == 6) o[i] = (int)(roundf(u) / 65536.0f);
    if (t == 7) o[i] = (int)(copysignf(n, -1.0f));

    if (t == 8) o[i] = (int)(copysignf(5.0f, u));
    if (t == 9) o[i] = (int)(ldexpf(u, -16));
    if (t == 10) o[i] = (int)(ldexpf(n, 3));
    if (t == 11) o[i] = (int)(scalbnf(n, 2));
    if (t == 12) o[i] = (int)(exp2f(n - 3) * 10.0f + 0.5f);
    if (t == 13) o[i] = (int)(logf(u) * 100.0f);
    if (t == 14) o[i] = (int)(log10f(u) * 100.0f);
    if (t == 15) o[i] = (int)(rsqrtf(n - 6) * 1000.0f);

    if (t == 16) o[i] = (int)(roundf(C::u) / 65536.0f);
    if (t == 17) o[i] = (int)(roundf(lu) / 65536.0f);
    if (t == 18) o[i] = (int)(roundf(au) / 65536.0f)
                      + (int)(roundf(al) / 65536.0f)
                      + (int)(roundf(aul) / 65536.0f)
                      + (ac < -1) + (as < -1) * 2;
    if (t == 19) o[i] = (int)(roundf((int)4000000000u) / 65536.0f);
    if (t == 20) o[i] = round(n + 3, 8);
    if (t == 21) o[i] = (int)(std::log2f(n) * 100.0f);
    if (t == 22) o[i] = (int)(ceilf(u) / 65536.0f);
    if (t == 23) o[i] = (int)(truncf(u) / 65536.0f);

    if (t == 24) o[i] = (int)sizeof(log2f(n)) * 10 + (int)sizeof(log2f(*dp));
    if (t == 25) o[i] = (int)sizeof(sqrt(n)) * 10 + (int)sizeof(sqrt(f));
    if (t == 26) o[i] = (int)sizeof(fmax(f, n)) * 10 + (int)sizeof(fmax(n, f));
    if (t == 27) o[i] = (int)sizeof(fmax(f, f)) * 10 + (int)sizeof(fmaxf(*dp, *dp));
    if (t == 28) o[i] = (int)sizeof(floor(n)) * 10 + (int)sizeof(std::sqrt(n));
    if (t == 29) o[i] = tsz(f) * 100 + tll(n) * 10 + (int)sizeof(sqrt(C::f));
    if (t == 30) o[i] = (int)sizeof(ceil(n)) * 10 + (int)sizeof(sqrt(lf));
    if (t == 31) o[i] = (int)sizeof(erf(*dp)) * 10 + (int)sizeof(erff(*dp));
}
