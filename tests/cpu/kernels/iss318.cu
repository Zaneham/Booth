/* A default in the middle, a fallthrough into it and out of it, a negative. */
__device__ int fall(int i)
{
    int r = 100;
    switch (i - 3) {
    case -3: r = 1; break;
    case -1: r += 1;
    default: r += 10;
    case 2:  r += 5; break;
    case 4:  r = 7;
    }
    return r;
}

/* No default, and a and b change places on two of the edges. */
__device__ int swap(int i)
{
    int a = 1, b = 2, c = 0;
    for (int j = 0; j < i; j++) {
        int t = a;
        switch (j) {
        case 0: a = b; b = t; break;
        case 2: c = a;
        case 5: a = b; b = t; break;
        case 3: b = c + 1; break;
        }
        c += a;
    }
    return a * 10000 + b * 100 + c;
}

/* One switch inside another, with a return from the middle. */
__device__ int nest(int i)
{
    int r = 0;
    switch (i & 3) {
    case 0:
        switch (i >> 2) { case 0: r = 1; break; case 1: r = 2; }
        r += 10;
        break;
    case 1: if (i > 4) return -1; r = 3; break;
    case 2: switch (i) { case 6: r = 4; break; default: r = 5; } break;
    }
    return r;
}

/* Cases past 32 bits, equal in the low half. */
__device__ int wide(int i)
{
    long long v = (i - 2) * 0x100000000ll + 7;
    switch (v) {
    case 7:                  return 1;
    case 0x100000007ll:      return 2;
    case -0x100000000ll + 7: return 4;
    case 0x300000007ll:      return 6;
    }
    return 0;
}

/* 0xFFFFFFFE is not -2 to a 64-bit switch, and 200 is not -56 to a char. */
__device__ int uns(int i)
{
    int r = 0;
    unsigned u = (unsigned)(i - 4);
    unsigned char c = (unsigned char)(i + 196);
    signed char s = (signed char)(i + 196);
    switch (u) { case 0xFFFFFFFEu: r += 1; break; case 1: r += 2; break; }
    switch ((long long)u) { case 0xFFFFFFFEu: r += 4; break; case -1: r += 8; }
    switch (c) { case 200: r += 16; break; case 457: r += 32; }
    switch (s) { case 200: r += 64; break; case -56: r += 128; }
    return r;
}

__global__ void k(int *out, int w)
{
    int i = threadIdx.x, r = -2;
    switch (w) {
    case 0: r = fall(i); break;
    case 1: r = swap(i); break;
    case 2: r = nest(i); break;
    case 3: r = wide(i); break;
    case 4: r = uns(i); break;
    }
    out[i] = r;
}
