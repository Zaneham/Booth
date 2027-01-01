/* launch_saxpy.c — Run a Booth-compiled SAXPY kernel on real hardware.
 *
 * Build:  gcc -std=c99 -O2 -I src/runtime
 *             examples/launch_saxpy.c src/runtime/bc_runtime.c
 *             -ldl -lm -o launch_saxpy
 * Run:    ./kath --amdgpu-bin -o test.hsaco tests/shared/kernels/canonical.cu
 *         ./launch_saxpy test.hsaco
 */

#include "booth/bc_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define N       1024
#define BLOCK   256
#define A_VAL   2.5f
#define EPSILON 0.001f

/* kernarg layout, matching what emit.c writes: explicit args on an 8-byte
 * stride (n at 24, not the 20 that natural C alignment would give), then
 * the hidden dispatch args from np*8 = 32. bc_dispatch copies the buffer
 * as it is, so the launcher sets the hidden grid and block fields itself
 * (see below). */
typedef struct {
    void     *y;                    /* 0  */
    void     *x;                    /* 8  */
    float     a;                    /* 16 */
    uint32_t  _pad0;                /* 20 */
    uint32_t  n;                    /* 24 */
    uint32_t  _pad1;                /* 28 */
    uint32_t  hidden_block_count_x; /* 32 */
    uint32_t  hidden_block_count_y; /* 36 */
    uint32_t  hidden_block_count_z; /* 40 */
    uint16_t  hidden_group_size_x;  /* 44 */
    uint16_t  hidden_group_size_y;  /* 46 */
    uint16_t  hidden_group_size_z;  /* 48 */
} saxpy_args;

int main(int argc, char *argv[])
{
    const char *hsaco = (argc > 1) ? argv[1] : "test.hsaco";

    printf("Booth SAXPY launcher\n");
    printf("  .hsaco:  %s\n", hsaco);
    printf("  N:       %d\n", N);
    printf("  a:       %.1f\n", (double)A_VAL);

    bc_device_t dev;
    int rc = bc_device_init(&dev);
    if (rc != BC_RT_OK) {
        fprintf(stderr, "Device init failed (%d)\n", rc);
        return 1;
    }

    /* kernarg layout: see saxpy_args above */
    bc_kernel_t kern;
    rc = bc_load_kernel(&dev, hsaco, "saxpy", &kern);
    if (rc != BC_RT_OK) {
        fprintf(stderr, "Kernel load failed (%d)\n", rc);
        bc_device_shutdown(&dev);
        return 1;
    }

    float *h_x = (float *)malloc(N * sizeof(float));
    float *h_y = (float *)malloc(N * sizeof(float));
    float *h_expected = (float *)malloc(N * sizeof(float));
    if (!h_x || !h_y || !h_expected) {
        fprintf(stderr, "Host malloc failed\n");
        return 1;
    }

    for (int i = 0; i < N; i++) {
        h_x[i] = (float)i;
        h_y[i] = (float)(N - i);
        h_expected[i] = A_VAL * h_x[i] + h_y[i];
    }

    void *d_x = bc_alloc(&dev, N * sizeof(float));
    void *d_y = bc_alloc(&dev, N * sizeof(float));
    if (!d_x || !d_y) {
        fprintf(stderr, "Device alloc failed\n");
        bc_device_shutdown(&dev);
        return 1;
    }

    bc_copy_h2d(&dev, d_x, h_x, N * sizeof(float));
    bc_copy_h2d(&dev, d_y, h_y, N * sizeof(float));

    saxpy_args args;
    memset(&args, 0, sizeof(args));
    args.y = d_y;
    args.x = d_x;
    args.a = A_VAL;
    args.n = N;

    uint32_t num_blocks = (N + BLOCK - 1) / BLOCK;
    args.hidden_block_count_x = num_blocks;
    args.hidden_block_count_y = 1;
    args.hidden_block_count_z = 1;
    args.hidden_group_size_x  = BLOCK;
    args.hidden_group_size_y  = 1;
    args.hidden_group_size_z  = 1;
    printf("  dispatch: %u blocks x %d threads\n", num_blocks, BLOCK);

    rc = bc_dispatch(&dev, &kern, num_blocks, 1, 1, BLOCK, 1, 1, 0,
                     &args, sizeof(args));
    if (rc != BC_RT_OK) {
        fprintf(stderr, "Dispatch failed (%d)\n", rc);
        bc_free(&dev, d_x);
        bc_free(&dev, d_y);
        bc_device_shutdown(&dev);
        return 1;
    }

    bc_copy_d2h(&dev, h_y, d_y, N * sizeof(float));

    int errors = 0;
    for (int i = 0; i < N; i++) {
        float diff = fabsf(h_y[i] - h_expected[i]);
        if (diff > EPSILON) {
            if (errors < 5) {
                printf("  MISMATCH [%d]: got %.4f, expected %.4f\n",
                       i, (double)h_y[i], (double)h_expected[i]);
            }
            errors++;
        }
    }

    if (errors == 0)
        printf("  PASS: all %d elements correct\n", N);
    else
        printf("  FAIL: %d/%d mismatches\n", errors, N);

    bc_free(&dev, d_x);
    bc_free(&dev, d_y);
    bc_unload_kernel(&dev, &kern);
    bc_device_shutdown(&dev);
    free(h_x);
    free(h_y);
    free(h_expected);

    return errors > 0 ? 1 : 0;
}
