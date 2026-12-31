/* launch_saxpy_layout.c — Compile-time check that the SAXPY launcher's
 * kernarg struct matches what emit.c writes.
 *
 * emit.c puts explicit kernargs on an 8-byte stride (y@0, x@8, a@16, n@24)
 * and the hidden dispatch args from np*8 = 32. If the launcher's struct
 * drifts from that, the kernel reads the wrong values with no error.
 *
 * The launcher's main() is renamed so its body is compiled but never
 * run. A failed offset assert is a negative array size, so the build
 * fails. Compile only: nothing here needs a GPU or the HSA runtime.
 */
#include <stddef.h>

#define main launch_saxpy_main
#include "../../examples/launch_saxpy.c"
#undef main

typedef char check_n_at_24[(offsetof(saxpy_args, n) == 24) ? 1 : -1];
typedef char check_hidden_at_32[(offsetof(saxpy_args, hidden_block_count_x) == 32) ? 1 : -1];

int main(void) { return 0; }
