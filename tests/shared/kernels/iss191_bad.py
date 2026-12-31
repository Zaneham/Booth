# iss191_bad.py - a true division is a float, so no index or count (#191).
import triton
import triton.language as tl

@triton.jit
def bad(x_ptr, out_ptr, n, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs / 2))
    m = tl.cdiv(n / 2, 4)
    for k in range(n / 2):
        tl.store(out_ptr + k, 1.0)

@triton.jit
def bad_tile(x_ptr):
    i = tl.arange(0, 2)
    grid = i[:, None] * 2 + i[None, :]
    ptrs = x_ptr + grid / 2
    tl.store(ptrs, grid)
