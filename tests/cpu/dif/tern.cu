__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    int c = n & 1;
    unsigned char a = (unsigned char)(200 + n);
    signed char b = (signed char)(n - 100);
    short sh = (short)(-5 - n);
    unsigned short us = 7;
    long long big = (1LL << 40) + n;
    float f = (float)n + 0.5f;
    double d = 1.5 + n;

    o[0] = (int)((c ? -1 : 5u) >> 28);
    o[1] = (c ? a : b) / 2;
    o[2] = (int)((c ? big : n) >> 38) + 16 * (int)((c ? n : big) >> 38);
    o[3] = (int)(4 * (c ? d : f)) + 100 * (int)(4 * (c ? f : d));
    o[4] = (c ? (n > 2) : (n < 5)) + 2 * (c ? 7 : (n > 4));
    o[5] = (int)(c ? (n > 0 ? a : f) : b);
    o[6] = (c ? sh : us) / 2;
    o[7] = (int)(2 * (c ? 3 : f));
}
