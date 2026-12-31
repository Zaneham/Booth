__global__ void k(unsigned *o)
{
    unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned a = i * 2654435769u + 12345u, b = i * 1103515245u + 77u;

    if ((i & 7u) == 0u) a &= 0x807fffffu;
    if ((i & 7u) == 1u) b &= 0x807fffffu;
    if ((i & 7u) == 2u) b = 0u;
    if ((i & 7u) == 3u) b = a | 0x7f000000u;
    if ((i & 7u) == 4u) b = (a & 0x7f800000u) | (b & 0x007fffffu);
    float    r = fmodf(*(float *)&a, *(float *)&b);
    unsigned u = *(unsigned *)&r;
    o[i] = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}
