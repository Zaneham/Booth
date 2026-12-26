#ifndef BARRACUDA_BIR_LICM_H
#define BARRACUDA_BIR_LICM_H

#include "bir.h"

/*
 * Loop-invariant code motion.
 *
 * Lifts an instruction out of a natural loop when its operands do not
 * change from one trip to the next, so it runs once instead of every
 * iteration. Runs after mem2reg and before CSE, which cleans up the
 * duplicates this leaves behind.
 *
 * Returns the number of instructions hoisted (>= 0).
 */
int bir_licm(bir_module_t *M);

#endif /* BARRACUDA_BIR_LICM_H */
