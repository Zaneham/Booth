/* bir_mma.h -- scalar expansion of warp-collective matrix ops.
 *
 * BIR_MMA is a 16x16xK f16/bf16 tile multiply that accumulates into an
 * f32 D buffer. NVIDIA lowers it straight to mma.sync. Backends without
 * tensor cores get the same semantics here, expanded to ordinary BIR
 * loads, FMAs and stores, so a matrix kernel can be compiled and checked
 * numerically on the CPU/RV64 oracle instead of being refused outright.
 */
#ifndef BARRACUDA_BIR_MMA_H
#define BARRACUDA_BIR_MMA_H

#include "bir.h"

/* Expand every BIR_MMA in M into scalar BIR. Returns BC_OK, or a
 * verification error if the module cannot hold the expanded code. */
int bir_expand_mma(bir_module_t *M);

#endif /* BARRACUDA_BIR_MMA_H */
