# tri_unop.py - unary minus on a float and ~ on a mask.
import triton
import triton.language as tl

@triton.jit
def tri_unop(a_ptr, neg_ptr, inv_ptr, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offsets)
    tl.store(neg_ptr + offsets, -a)
    mask = a > 0.0
    both = (a > 1.0) & (a < 4.0)
    tl.store(inv_ptr + offsets, tl.where(~mask, a, 1.0))
    tl.store(inv_ptr + offsets, tl.where(~~both, a, 2.0))
    tl.store(inv_ptr + offsets, ~offsets)
