/* rv64_vadd.cu -- kernels for the RV64 QEMU job. Paired with rv64_host.c,
 * which links against them and checks the arithmetic actually came out right.
 * The helper comes first, so neither kernel starts at offset 0. */

__device__ int diff(int x, int y) { return x - y; }

__global__ void vadd(int *out, int *a, int *b)
{
    int i = threadIdx.x;
    out[i] = a[i] + b[i];
}

__global__ void vsub(int *out, int *a, int *b)
{
    int i = threadIdx.x;
    out[i] = diff(a[i], b[i]);
}
