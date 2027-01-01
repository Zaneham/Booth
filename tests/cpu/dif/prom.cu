__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    unsigned char c = (unsigned char)(n * 29 + 200);
    signed char s = (signed char)(n * 29 - 100);
    unsigned short u = (unsigned short)(n * 300 + 60000);
    bool b = n > 3;

    o[0] = (~c) < 0;
    o[1] = (-c) / 2;
    o[2] = (~c) >> 4;
    o[3] = -b * 4 + ~b;
    o[4] = (+c - 205) / 2;
    o[5] = (-u) % 7;
    o[6] = -s + (~s) * 3;
    o[7] = (unsigned char)~c + (-(n < 5));
}
