template <int I_, int J_>
struct tile {
    static constexpr int ne = I_ * J_ / 4;
    int x[ne];
};

static __device__ tile<8, 8> turn(const tile<16, 4> & t, int by)
{
    tile<8, 8> r;
    for (int i = 0; i < 16; i++) r.x[i] = t.x[15 - i] + by;
    return r;
}

static __device__ tile<16, 4> make(int v)
{
    tile<16, 4> r;
    for (int i = 0; i < 16; i++) r.x[i] = v + i;
    return r;
}

__global__ void k(int *out)
{
    int x = threadIdx.x;
    const tile<8, 8> t = turn(make(20), 100);
    out[x] = t.x[x & 7] + turn(make(x), 0).x[15] * 1000;
}
