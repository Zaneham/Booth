/* The half of #436 that needs doubles, or a call AMD makes that Latimer does
 * not take yet. Runs on the CPU, held out of the card sets. */
__global__ void k(int *o, int w)
{
    int i = threadIdx.x, t = (i + w * 8) & 31, n = (t & 7) + 2;
    unsigned u = 4000000000u + (unsigned)t;
    float f = (float)n;
    double d = (double)n + 1e-9;

    if (t == 0) o[i] = (int)(sqrt(n) * 1e9);
    if (t == 1) o[i] = (int)(round(4000000001.0 + 0.6) - 4000000000.0);
    if (t == 2) o[i] = (int)(fmax(1.5f, 4000000001.0) - 4000000000.0);
    if (t == 3) o[i] = (int)(fmax(n, 3.25) * 100.0);
    if (t == 4) o[i] = (int)(fmax(1.5f, n) * 100.0);
    if (t == 5) o[i] = (int)(round(n) * 10.0);
    if (t == 6) o[i] = (int)(floor(u) - 4000000000.0);
    if (t == 7) o[i] = (int)(fabs(-n) * 10.0);

    if (t == 8) o[i] = (int)((sqrtf(d) - sqrtf(f)) * 1e9);
    if (t == 9) o[i] = (int)((fmaxf(d, 1.0f) - f) * 1e9);
    if (t == 10) o[i] = (int)(ldexpf(d, 2) * 10.0f);
    if (t == 11) o[i] = (int)(powf(u, 0.5f));
    if (t == 12) o[i] = (int)(powf(0.5f, 2) * 100.0f) + (int)(powf(0.5f, d - 4.0) * 1000.0f);
    if (t == 13) o[i] = (int)(fmaxf(0.5f, 1) * 100.0f);
    if (t == 14) o[i] = (int)(fmaxf(1.0f, u) / 65536.0f);
    if (t == 15) o[i] = (int)(fmodf(n + 2, 4.0f) * 10.0f);

    if (t == 16) o[i] = (int)(sinf(d - 1.0) * 1000.0f);
    if (t == 17) o[i] = (int)(cosf(d - 2.0) * 1000.0f);
    if (t == 18) o[i] = (int)(tanf(d - 3.0) * 1000.0f);
    if (t == 19) o[i] = (int)(expf(d - 4.0) * 1000.0f);
    if (t == 20) o[i] = (int)(tanhf(d - 5.0) * 1000.0f);
    if (t == 21) o[i] = (int)(log1pf(n - 6) * 1000.0f);
    if (t == 22) o[i] = (int)(erff(n - 7) * 1000.0f);
    if (t == 23) o[i] = (int)(std::sqrt(n - 7) * 1e9);

    if (t == 24) o[i] = (int)sizeof(sqrt(ldexpf(1.5f, 2))) * 10 + (int)sizeof(ldexpf(d, 2) + 1LL);
    if (t == 25) o[i] = (int)sizeof(round(n)) * 10 + (int)sizeof(fabs(n));
    if (t == 26) o[i] = (int)sizeof(trunc(n)) * 10 + (int)sizeof(rint(n));
    if (t == 27) o[i] = (int)sizeof(fmin(f, n)) * 10 + (int)sizeof(fmod(f, n));
    if (t == 28) o[i] = (int)sizeof(fmin(f, f)) * 10 + (int)sizeof(powf(d, d));
    if (t == 29) o[i] = (int)(fmax(f, 3.5f) * 10.0f);
    if (t == 30) o[i] = (int)(fminf(4.5f, n) * 10.0f);
    if (t == 31) o[i] = (int)(expm1f(n - 8) * 1000.0f);
}
