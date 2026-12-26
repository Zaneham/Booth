__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    float z = (float)(n - n);
    float x = (i & 1) ? z / z : (float)(n - 3);

    o[0] = x == 0.0f;
    o[1] = x != 0.0f;
    o[2] = x < 0.0f;
    o[3] = x >= 0.0f;
    o[4] = !(x <= 1.0f);
    o[5] = x == x;
    o[6] = x != x;
    o[7] = (x > 0.0f) + 2 * (x <= 0.0f);
}
