__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    long long a = 0x123456789ABCDEF0ll + (long long)(i + k) * 0x11111111ll;
    long long b = -(long long)(i + k + 1) * 0x7FFFFFFFll;
    unsigned long long u = (unsigned long long)a ^ 0xF0F0F0F00F0F0F0Full;
    unsigned long long p = (unsigned long long)a * (unsigned long long)b;
    unsigned long long acc = 0;

    for (int j = 0; j < 5 + i; j++) {
        if ((j & 1) != 0) acc += (unsigned long long)a * (unsigned long long)(j + 1);
        else acc -= (unsigned long long)(b >> (j & 63));
    }
    o[0] = (int)(((unsigned long long)a + (unsigned long long)b) >> 32);
    o[1] = (int)((unsigned long long)a - (unsigned long long)b);
    o[2] = (int)(p >> 32) ^ (int)p;
    o[3] = (a < b) + 2 * (a > b) + 4 * (u < (unsigned long long)b)
         + 8 * (u >= (unsigned long long)a) + 16 * (a == b) + 32 * (b >= a);
    o[4] = (int)(acc >> 32) ^ (int)acc;
    o[5] = (int)((a & b) >> 32) ^ (int)(a | b) ^ (int)((a ^ b) >> 16);
    o[6] = (int)((i & 1) != 0 ? a >> 40 : b >> 3);
    o[7] = (int)((long long)(i - 4) >> 33) + (int)(((unsigned long long)(unsigned)(i - 4)) >> 31);
}
