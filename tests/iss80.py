# iss80.py - `a, b = c, d` gives each name its own value (#80).
import triton
import triton.language as tl

@triton.jit
def unpack(out_ptr, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    lo, hi = offs, offs + 100
    lo, hi = hi, lo
    x, y = 3, 4
    x, y = y, x
    x += 10
    tl.store(out_ptr + offs, tl.where(offs < 4, lo, hi) + x * 1000 + y * 100000)
