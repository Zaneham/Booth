__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    unsigned char a = (unsigned char)(n * 2 + 2);
    int big = n * 256 + 256;
    long long ll = ((long long)(n + 1)) << 32;
    float f = (float)(n - 2) * 0.5f;
    bool b1 = big, b2 = ll, b3 = f, g = true, h = true, m = false;
    int w = 0;

    g /= -1; h %= -1; m -= 1;
    o[0] = b1 + 2 * b2 + 4 * b3;
    o[1] = g + 2 * h + 4 * m;
    o[2] = (ll && 1) + 2 * (ll || 0) + 4 * (!ll) + 8 * (a && a);
    o[3] = (big ? 1 : 2) + (ll ? 10 : 20) + (f ? 100 : 200);
    o[4] = !f + 4 * !!big;
    o[5] = (bool)0.25f + (bool)(a << 7);
    if (ll) w += 1;
    if (f) w += 2;
    while (f && w < 10) w += 4;
    o[6] = w;
    o[7] = (int)(bool)(n + 256) * 5 + (f && ll);
}
