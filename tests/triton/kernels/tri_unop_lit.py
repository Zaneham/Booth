# tri_unop_lit.py - ~ on a bare 0 or 1 literal is a plain bitwise not.
import triton
import triton.language as tl

@triton.jit
def tri_unop_lit(out_ptr, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offsets, ~0)
    tl.store(out_ptr + offsets, ~1)
