__global__ void mandel(int *out, int w, int h, int maxit)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    float cx = -2.0f + 3.0f * (float)(i % w) / (float)w;
    float cy = -1.0f + 2.0f * (float)(i / w) / (float)h;
    float x = 0.0f, y = 0.0f;
    int n = 0;
    while (n < maxit && x * x + y * y < 4.0f) {
        float t = x * x - y * y + cx;
        y = 2.0f * x * y + cy;
        x = t;
        n++;
    }
    out[i] = n;
}
