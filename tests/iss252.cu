__global__ void wide(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    long long *mem = (long long *)(out + 256);
    long long a = 0x123456789ABCDEF0ll + (long long)(i + k) * 0x11111111ll;
    long long b = -(long long)(i + k + 1) * 0x7FFFFFFFll;
    unsigned long long u = (unsigned long long)a ^ 0xF0F0F0F00F0F0F0Full;
    unsigned long long p = (unsigned long long)a * (unsigned long long)b;
    unsigned long long acc = 0;
    int s = (i + k) * 9 + 1;
    int r;

    for (int j = 0; j < 5 + i; j++) {
        if ((j & 1) != 0) acc += (unsigned long long)a * (unsigned long long)(j + 1);
        else acc -= (unsigned long long)(b >> (j & 63));
    }
    mem[i] = (long long)((unsigned long long)a - (unsigned long long)b);
    r  = (int)(((unsigned long long)a + (unsigned long long)b) >> 32);
    r ^= (int)(p >> 32) ^ (int)p;
    r ^= (int)((u << (s & 63)) >> 32) ^ (int)(u >> (s & 63));
    r ^= (int)(b >> (s & 63));
    r ^= (a < b) + 2 * (u < (unsigned long long)b) + 4 * (a == b) + 8 * (b >= a);
    r ^= (int)(acc >> 32) ^ (int)acc;
    r ^= (int)((i & 1) != 0 ? a >> 40 : b >> 3);
    r ^= (int)(mem[i] >> 32) ^ (int)(short)s;
    out[i] = r;
}
