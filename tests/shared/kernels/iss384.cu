struct plain {
    int m;
    template <typename Func>
    __device__ void run(const Func & f, int k) const { f(k + m); }
    template <typename T>
    __device__ T same(T a, T b) const { return a * 2 + b; }
    template <int N>
    __device__ int add(int x) const { return x + N; }
};

template <int n, typename T>
struct box {
    T v;
    template <typename Func>
    __device__ int each(const Func & f, int k) const { f(k, n); return n + (int)v; }
};
template <typename T>
struct box<1, T> {
    T v;
    template <typename Func>
    __device__ int each(const Func & f, int k) const { f(k, -1); return 1000; }
};
template <>
struct box<2, float> {
    float v;
    template <typename Func>
    __device__ int each(const Func & f, int k) const { f(k, 50); return 2000; }
};

struct call {
    template <typename T>
    __device__ int operator()(T a) const { return (int)(a * 2) + (int)sizeof(T); }
};

template <int n>
struct unroll {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        unroll<n - 1>{}(f, args...);
    }
};
template <>
struct unroll<1> {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(0, args...);
    }
};

template <int step>
__device__ int walk(int x)
{
    constexpr int big = step * 100;
    int s = 0;
    auto f = [&](auto i) { s = s * 10 + i + plain{0}.add<big>(x) / big; };
    unroll<3>{}(f);
    return s;
}

__global__ void k(int *out)
{
    constexpr int n = 9;
    int x = threadIdx.x, r[8];
    int a = 0, b = 0, c = 0, d = 0;

    plain p;
    p.m = 1;
    auto f = [&](const int i) { a = a * 10 + i + x; };
    p.run(f, 4);
    r[0] = a;
    plain{3}.run(f, 5);
    r[1] = a;

    auto g = [&](int i, int w) { b = b * 100 + i + w; };
    box<3, float> b3;
    box<1, float> b1;
    box<2, float> b2;
    b3.v = 2.5f;
    r[2] = b3.each(g, 1) + b1.each(g, 2) + b2.each(g, 3);
    r[3] = b;

    call o;
    r[4] = o(1.75f) * 100 + call{}(3.5) + p.same(2, 1) * 1000;

    unroll<n - 5>{}([&](int i) { c = c * 10 + i; });
    r[5] = c;
    unroll<2>{}([&](int i, int u, float v) { d = d * 1000 + i + u + (int)(v * 4); }, x, 2.5f);
    r[6] = d;
    r[7] = walk<2>(x);
#ifdef MIXED
    r[7] = p.same(1, 2.0f);
#endif
    out[x] = r[x & 7];
}
