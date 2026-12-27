__host__ __device__ int idle(int n)
{
    return n < 2 ? 1 : n * idle(n - 1);
}

__global__ void calm(int *out)
{
    out[threadIdx.x] = threadIdx.x;
}

#ifdef BUSY
__global__ void busy(int *out)
{
    out[threadIdx.x] = idle(threadIdx.x);
}
#endif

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

__global__ void keep(int *out, const int *in)
{
    int i = threadIdx.x;
    bool b0 = in[i] > 3, b1 = in[i] > 5;

    out[i + 8] = b0 ? 1 : in[i];
    out[i + 16] = b1 ? 2 : in[i];
    int s = wide(i, in[i]);
    out[i] = s + (b0 ? 1000 : 0) + (b1 ? 2000 : 0);
}

__global__ void meet(int *out, const int *in)
{
    int i = threadIdx.x, s = i * 7;

    if (i & 1) {
        if (i & 2) s = wide(i, in[i]);
        s += 3;
    }
    out[i] = __shfl_xor_sync(0xffffffffu, s, 1);
}
#endif
