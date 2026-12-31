# tri_ptr_sub.py - a pointer minus an int steps back whole elements (#209).
import triton
import triton.language as tl

@triton.jit
def tri_ptr_sub(x_ptr, out_ptr, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    a = tl.load(x_ptr + offs + 1 - 1)
    b = tl.load(x_ptr + 7 - offs)
    p = x_ptr + offs + 1
    c = tl.load(p - 1)
    p -= 1
    d = tl.load(p)
    p += 2
    e = tl.load(p)
    e *= offs
    tl.store(out_ptr + offs, a + b + c + d + e)
