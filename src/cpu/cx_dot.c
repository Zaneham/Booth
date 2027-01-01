/* cx_dot.c -- dot product, the version every CPU can run */

#include "cx.h"

float cx_dot(const float *a, const float *b, size_t n)
{
    float s = 0.0f;

    for (size_t i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
