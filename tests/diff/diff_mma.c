/* diff_mma.c -- numeric check for the Triton tensor-core matmul path.
 *
 * The subject is tests/tri_matmul_mma.py compiled with --cpu. The MMA is
 * scalar-expanded for this backend, so this compares the whole new path
 * end to end: Triton tile lowering -> BIR_MMA -> expansion -> x86 code.
 * NVIDIA keeps the op and emits mma.sync instead (checked in ttriton.c).
 *
 * Build + run:
 *   ./kath --triton --cpu -o mma.o tests/tri_matmul_mma.py
 *   gcc -no-pie -Itests/diff tests/diff/diff_mma.c mma.o -o diff_mma -lm
 *   ./diff_mma
 */
#include <stdio.h>
#include <string.h>
#include "bc_diff.h"

#define N 16

/* a_ptr, b_ptr, c_ptr, 6 strides, hidden nthreads. */
extern void matmul_mma(float *a, float *b, float *c,
                       int am, int ak, int bk, int bn, int cm, int cn,
                       int nthreads);

int main(int argc, char **argv)
{
    int inject = (argc > 1 && strcmp(argv[1], "--inject") == 0);
    float a[N * N], b[N * N], got[N * N], ref[N * N];

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            a[i * N + j] = (float)((i + j) % 5);
            b[i * N + j] = (float)((i * 2 + j) % 3);
            got[i * N + j] = -123.0f;
        }
    }

    matmul_mma(a, b, got, N, 1, N, 1, N, 1, 1);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += a[i * N + k] * b[k * N + j];
            ref[i * N + j] = s;
        }

    if (inject) got[N / 2 * N + N / 2] += 1.0f;

    bc_diff_report_t rep;
    bc_diff_f32(got, ref, N * N, 1e-5f, 1e-6f, &rep);
    return bc_diff_print("mma cpu vs host", &rep);
}
