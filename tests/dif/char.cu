__global__ void dif(int *out, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int *o = out + i * 8;
    int n = i + k;
    int c = '\n', t = '\t', q = '\\', z = '\0', h = '\x41';
    char s = '\377';

    o[0] = c + n;
    o[1] = t * 256 + q;
    o[2] = z + h;
    o[3] = '\'' + '"' * 256;
    o[4] = '\101' + '\7' * 256;
    o[5] = s + n;
    o[6] = '\r' + '\x7f' * 256;
    o[7] = sizeof(char) + 'A';
}
