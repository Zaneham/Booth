template <int I_, int J_, typename T>
struct tile {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr int ne = I * J / 4;
    T x[ne];
};
template <int d, int cols>
struct sizes {
    using T_A = tile<8, 4, int>;
    using T_B = tile<8, 8, int>;
};
template <int d>
struct sizes<d, 8> {
    using T_A = tile<4, 4, int>;
    using T_B = tile<16, 4, int>;
};

template <int n, bool last, typename T_A, typename T_B>
static __device__ int iter(int k)
{
    T_A a;
    for (int i = 0; i < T_A::ne; i++) a.x[i] = i + n;
    return a.x[k % T_A::ne] + T_B::I * 100 + (last ? 1000 : 0);
}

template <int d, int c1, int c2>
static __device__ int tilef(int k)
{
    constexpr int cols = c1 * c2;
    using T_A = typename sizes<d, cols>::T_A;
    using T_B = typename sizes<d, cols>::T_B;
    constexpr int ne = T_B::ne;
    int s = 0;

    if constexpr (c2 == 1) {
        constexpr bool last = false;
        s += iter<ne, last, T_A, T_B>(k);
    } else {
        constexpr bool last = true;
        s += iter<ne, last, T_A, T_B>(k);
    }
    return s;
}

template <int d>
__global__ void k(int *out)
{
    int x = threadIdx.x;
    out[x] = x < 4 ? tilef<d, 8, 1>(x) : tilef<d, 2, 2>(x);
}

template __global__ void k<64>(int *);
