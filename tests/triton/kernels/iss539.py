# iss539.py - x.to(dtype) and tl.cast(x, dtype) are casts (#539).
import triton
import triton.language as tl

@triton.jit
def tocast(out_ptr, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    h = (offs - 3).to(tl.float32) * 0.5
    t = h.to(tl.int32)
    c = tl.cast(h, tl.int32).to(h.dtype)
    k = h.to(tl.float16) + tl.abs(h).to(tl.uint32)
    tl.store(out_ptr + offs, tl.where(offs < 4, t + c, k))

@triton.jit
def tocast_tile(out_ptr):
    i = tl.arange(0, 2)
    grid = i[:, None] * 2 + i[None, :]
    half = (grid / 2).to(tl.int32)
    tl.store(out_ptr + grid, half.to(tl.float32) + 0.5)

@triton.jit
def tocast_load(X, n, bias):
    cols = tl.arange(0, 8)
    mask = cols < n
    tl.store(X + cols, cols + 0.75)
    x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)
    trunc = tl.cast(x, dtype=cols.dtype)
    tl.store(X + cols, trunc.to(x.dtype) + bias)

@triton.jit
def tocast_like(X):
    cols = tl.arange(0, 8)
    x = tl.load(X + cols)
    c = cols.to(x.dtype)
    tl.store(X + cols, tl.zeros_like(c) + 1)
