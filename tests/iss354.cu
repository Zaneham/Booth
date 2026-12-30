/* A helper ahead of the kernels. LIBM adds a call out, whose symbol comes
 * after theirs. It is off when the test runs them, since macOS puts libm too
 * far away for kath run to reach. */
__device__ int plus(int x, int n) { return x + n; }

__global__ void first(int *out)
{
    out[threadIdx.x] = plus(threadIdx.x, 10);
}

__global__ void second(int *out)
{
    out[threadIdx.x] = plus(threadIdx.x, 20);
}

#ifdef LIBM
/* Shares a name with the kernel above, so it gets no symbol. */
__global__ void second(float *out)
{
    out[threadIdx.x] = 1.0f;
}

__global__ void third(float *out)
{
    out[threadIdx.x] = cosf(out[threadIdx.x]);
}
#endif
