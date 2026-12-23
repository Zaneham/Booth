__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    signed char c = (signed char)(n * 37 + 100);
    unsigned char b = (unsigned char)(n * 37 + 100);
    short h = (short)(n * 4099 + 30000);
    unsigned short g = (unsigned short)(n * 4099 + 30000);
    float f = (float)(n - 4) * 1.5f;
    double e = (double)(n - 4) * 1000000.25;
    unsigned u = 0xFFFFFF00u + (unsigned)n;

    o[0] = c + b;
    o[1] = h + g;
    o[2] = (int)f + (int)(f * f);
    o[3] = (int)(e / 3.0);
    o[4] = (int)((float)u / 65536.0f);
    o[5] = (int)((long long)c * (long long)h >> 3);
    o[6] = (int)(unsigned char)(c >> 1) + (int)(short)(g >> 1);
    o[7] = (int)((double)(long long)u * 0.001);
}
