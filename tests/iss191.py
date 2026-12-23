# iss191.py - `/`, `//` and `!=` mean what Python says they mean (#191).
import triton
import triton.language as tl

@triton.jit
def pydiv(out_ptr, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    q = offs / 4
    f = (offs - 3.5) // 2.0
    a = offs - 7
    a /= 2
    a //= 1
    z = (offs - 7) / 0.0
    n = tl.where(z != z, 1.0, 0.0)
    hi = tl.where(offs < 6, a, n)
    lo = tl.where(offs < 2, q, f)
    tl.store(out_ptr + offs, tl.where(offs < 4, lo, hi))

@triton.jit
def pydiv_tile(out_ptr):
    i = tl.arange(0, 2)
    grid = i[:, None] * 2 + i[None, :]
    half = grid / 2
    fill = tl.zeros_like(half)
    ptrs = out_ptr + grid
    tl.store(ptrs, fill)
    tl.store(ptrs, half)
