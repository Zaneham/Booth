__global__ void k(unsigned *o)
{
    unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned a = i * 2654435769u, b = ((i * 40503u + 77u) << (i & 15u)) | 1u;
    int      p = (int)a, q = (int)b;

    o[4u * i]      = a / b;
    o[4u * i + 1u] = a % b;
    o[4u * i + 2u] = (unsigned)(p / q);
    o[4u * i + 3u] = (unsigned)(p % q);
}
