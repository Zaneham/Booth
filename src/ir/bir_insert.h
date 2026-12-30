/* bir_insert.h -- insert instructions into a function body, safely.
 *
 * BIR keeps every instruction in one flat array; blocks own contiguous
 * [first_inst, num_insts) ranges, and operands reference instructions
 * by absolute index. So inserting one instruction means shifting every
 * instruction after it AND remapping every value reference that pointed
 * past the insertion point. Get the remap wrong and an instruction
 * quietly references the wrong value, which only shows up as garbage
 * three passes downstream. This is the one tested primitive that does
 * it correctly. Passes that insert should come through here rather than
 * re-derive the block-vs-value operand classifier by hand. */
#ifndef BARRACUDA_BIR_INSERT_H
#define BARRACUDA_BIR_INSERT_H

#include "bir.h"

/* Insert `n` instructions (from `src`) into block `block_idx` at local
 * position `pos` (0 = block start, block's num_insts = block end).
 *
 * Every value reference in the module is remapped so it stays
 * well-formed, including value operands in the inserted instructions
 * themselves: a reference to an instruction at or past the insertion
 * point slides up by `n`. So the instructions in `src` carry their
 * pre-insert value indices (copied straight from the module before the
 * call, for instance) and need no adjustment by the caller. Block
 * references, function indices (the CALL callee), and constants are
 * left untouched. Instructions with no value operands (ALLOCA,
 * THREAD_ID, ...) need no patching, which is the common case.
 *
 * Returns the absolute index of the first inserted instruction (its
 * result value is BIR_MAKE_VAL of that index), or BIR_VAL_NONE on
 * overflow or bad arguments. */
uint32_t bir_insert(bir_module_t *M, uint32_t block_idx, uint32_t pos,
                    const bir_inst_t *src, uint32_t n);

uint32_t bir_bins(bir_module_t *M, uint32_t after, uint32_t n);

#endif /* BARRACUDA_BIR_INSERT_H */
