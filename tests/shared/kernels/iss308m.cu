extern "C" __global__ void dvmath(float *o, float big, float neg)
{
    float nil = big - big;
    if (threadIdx.x != 0u) return;
    o[0] = tanhf(big);
    o[1] = tanhf(-big);
    o[2] = powf(neg, 2.0f);
    o[3] = powf(neg, 3.0f);
    o[4] = powf(nil, nil);
    o[5] = expm1f(big * 2e-12f);
    o[6] = log1pf(big * 2e-12f);
    o[7] = tanhf(big * 2e-8f);
}
