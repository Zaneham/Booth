/* x goes from 0 to 3.5 in halves, so it lands on, above and below the whole
 * numbers it is compared with. One bit for each comparison. */
__global__ void k(int *o)
{
    int i = threadIdx.x, t = i & 7, n = t - 4;
    unsigned u = 4000000000u + (unsigned)t;
    float x = (float)t * 0.5f, y = x - 2.0f, z = x * 2e9f;

    o[i] = (x > 1)
         | (x < 3) << 1
         | (x >= 2) << 2
         | (x <= 1) << 3
         | (x == 3) << 4
         | (x != 2) << 5
         | (1 < x) << 6
         | (3 > x) << 7
         | (y > n) << 8
         | (n < y) << 9
         | (z < u) << 10
         | (u > z) << 11;
}
