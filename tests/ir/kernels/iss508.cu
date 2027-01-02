__global__ void __launch_bounds__(1'024) sep(int *out)
{
    __shared__ int s[1'024];
    int m[2'0];
    s[0] = 1;
    m[0] = 2;
    out[0] = 1'000'000;
    out[1] = 0xFF'FF;
    out[2] = s[0] + m[0];
    out[3] = 'a';
}
