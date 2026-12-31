__global__ void four(long long *q, const long long *a, const long long *b)
{
    int i = threadIdx.x;
    long long x = a[i], y = b[i] >> (i & 63);
    unsigned long long n = (unsigned long long)x, d = (unsigned long long)y;

    q[i]       = x / y;
    q[i + 64]  = x % y;
    q[i + 128] = (long long)(n / d);
    q[i + 192] = (long long)(n % d);
}

__global__ void some(long long *q, const long long *a, const long long *b)
{
    int i = threadIdx.x;
    long long x = a[i], y = b[i] >> (i & 63), z = x ^ y, r;

    if ((i & 1) != 0) r = x / y;
    else r = z + i;
    q[i] = r ^ z;
}

__global__ void loop(long long *q, const long long *a, const long long *b)
{
    int i = threadIdx.x, n = 0;
    long long x = a[i], y = b[i] >> (i & 31);

    while (y != 0 && n < 200) {
        long long t = x % y;
        x = y;
        y = t;
        n++;
    }
    q[i] = x + n;
}
