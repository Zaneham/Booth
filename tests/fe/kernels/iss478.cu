__global__ void lit(int *o, int n)
{
    int *out = o + 8 * threadIdx.x;
    out[0] = n < 2147483648;
    out[1] = n / 4294967295;
    out[2] = 0x80000000 > -n;
    out[3] = 4294967295u > n;
    out[4] = 0x100000000 > -n;
    out[5] = 4294967296U > -n;
    out[6] = 0x8000000000000000LL > -n;
    out[7] = (long long)0xffffffff == 4294967295;
}

__global__ void widths(int *o, int n)
{
    int *out = o + 8 * threadIdx.x;
    out[0] = 2147483647 > n;
    out[1] = 0x7ffffffe > n;
    out[2] = 020000000000 > n;
    out[3] = 0b10000000000000000000000000000001 > n;
    out[4] = 2'147'483'649 > n;
    out[5] = 0x80000000L > n;
    out[6] = 1llU > n;
    out[7] = 10 * sizeof(2147483648) + sizeof(0xffffffff);
}
