template <typename T>
__device__ float tsq(T v) { return sqrtf(v); }

__global__ void k(int *o, int w)
{
    int i = threadIdx.x, n = i + 2;
    unsigned u = 4000000000u + (unsigned)i;
    float f = n;
    double d = n + 1e-9;

    if (w == 0) {
        if (i == 0) o[i] = (int)(log2f(n + 8) * 1000.0f);
        if (i == 1) o[i] = (int)(sqrtf(n) * 1000.0f);
        if (i == 2) o[i] = (int)(fmaxf(n, 4.5f) * 10.0f);
        if (i == 3) o[i] = (int)(fminf(4.5f, n) * 10.0f);
        if (i == 4) o[i] = (int)(logf(u) * 1000.0f);
        if (i == 5) o[i] = (int)(roundf(u) / 65536.0f);
        if (i == 6) o[i] = (int)(powf(u, 0.5f));
        if (i == 7) o[i] = (int)(tsq(n) * 1000.0f);
    } else if (w == 1) {
        if (i == 0) o[i] = (int)(sqrt(n) * 1e9);
        if (i == 1) o[i] = (int)(fmax(n, 3.25) * 100.0);
        if (i == 2) o[i] = (int)(fmax(1.5f, d) * 1e9 - 4e9 + 0.5);
        if (i == 3) o[i] = (int)((sqrtf(d) - sqrtf(f)) * 1e9);
        if (i == 4) o[i] = (int)((fmaxf(d, 1.0f) - f) * 1e9);
        if (i == 5) o[i] = (int)((round(d + 0.25) - n) * 10.0);
        if (i == 6) o[i] = (int)((floor(u) - 4e9) * 10.0);
        if (i == 7) o[i] = (int)((fabs(-d) - n) * 1e10 + 0.5);
    } else {
        if (i == 0) o[i] = (int)sizeof(sqrtf(n));
        if (i == 1) o[i] = (int)sizeof(sqrt(n));
        if (i == 2) o[i] = (int)sizeof(sqrt(f));
        if (i == 3) o[i] = (int)sizeof(sqrtf(d));
        if (i == 4) o[i] = (int)sizeof(fmax(f, n));
        if (i == 5) o[i] = (int)sizeof(fmax(f, f));
        if (i == 6) o[i] = (int)sizeof(floor(n));
        if (i == 7) o[i] = (int)sizeof(fmaxf(d, d));
    }
}
