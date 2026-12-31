__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    unsigned u = (unsigned)n + 10u;
    unsigned char q = (unsigned char)(200 + n);
    signed char s = (signed char)(n - 100);
    long long l = n + 5;
    float g = 2.5f + (float)n;
    double d = 1.25;
    int j = n - 7;
    unsigned short us = (unsigned short)(65535 - n);
    short sh = (short)(-3 - n);

    u *= 1.5f; o[0] = (int)u;
    j /= 2u; o[1] = j;
    q += 100; o[2] = q;
    s -= 100; o[3] = s;
    l *= -1; l >>= 1; o[4] = (int)l;
    g *= d; g += n + 1; o[5] = (int)(g * 8);
    us += 1; sh >>= 1; sh *= us + 3; o[6] = sh + us;
    j = n - 7; j %= 4u; j <<= 2; q = 7; q /= 2.0f; s = 5; s *= -1.9;
    o[7] = j + q * 100 + s;
}
