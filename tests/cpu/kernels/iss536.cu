__global__ void first(double *o, float a, double b, float c)
{
    if (threadIdx.x == 0) o[0] = a + b + c;
}

__global__ void k(double *o, double a, float b, double c)
{
    if (threadIdx.x == 0) {
        o[0] = a;
        o[1] = b;
        o[2] = c;
        o[3] = a + b + c;
    }
}

__global__ void many(double *o, double a, float b, double c, float d, double e,
                     float f, double g, float h, double i, float j, double k)
{
    if (threadIdx.x == 0) {
        o[0] = a;
        o[1] = i;
        o[2] = j;
        o[3] = k;
    }
}
