/* #510: local unsized arrays infer their length from the initialiser. */

__global__ void k_int(int *out)
{
    int m[] = {11, 22, 33};
    const int c[] = {7, 8};
    int *p = m;
    if (threadIdx.x != 0) return;
    out[0] = (int)sizeof(m);
    out[1] = m[0];
    out[2] = m[1];
    out[3] = m[2];
    out[4] = (int)sizeof(c);
    out[5] = c[1];
    out[6] = p[1];
    out[7] = m[0] + m[2];
}

__global__ void k_str(int *out)
{
    char s[] = "abc";
    char e[] = "";
    char p[6] = "ab";
    if (threadIdx.x != 0) return;
    out[0] = (int)sizeof(s);
    out[1] = (int)s[0];
    out[2] = (int)s[2];
    out[3] = (int)s[3];
    out[4] = (int)sizeof(e);
    out[5] = (int)e[0];
    out[6] = (int)sizeof(p);
    out[7] = (int)p[1] * 100 + (int)p[5];
}

__global__ void k_more(int *out)
{
    int g[][2] = {{1, 2}, {3, 4}, {5, 6}};
    int a[] = {1, 2}, b[] = {3, 4, 5};
    if (threadIdx.x != 0) return;
    out[0] = (int)sizeof(g);
    out[1] = g[0][1];
    out[2] = g[2][0];
    out[3] = g[2][1];
    out[4] = (int)sizeof(a);
    out[5] = (int)sizeof(b);
    out[6] = a[1];
    out[7] = b[2];
}
