# tri_intmath.py - an all-int tl.maximum, tl.minimum or tl.abs stays an int (#205).
import triton
import triton.language as tl

@triton.jit
def tri_intmath(a_ptr, out_ptr, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.maximum(offs, 7)
    y = tl.minimum(x, 3)
    z = tl.abs(y - 5)
    tl.store(out_ptr + offs, z)
