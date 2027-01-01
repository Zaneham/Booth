# tri_arange_start.py - tl.arange counts from its start, not from 0 (#192).
import triton
import triton.language as tl

@triton.jit
def tri_arange_1d(out_ptr):
    offs = tl.arange(1, 5)
    tl.store(out_ptr + offs, tl.arange(start=2, end=6))

@triton.jit
def tri_arange_2d(out_ptr):
    i = tl.arange(1, 3)
    grid = i[:, None] * 10 + i[None, :]
    ptrs = out_ptr + grid
    tl.store(ptrs, grid)
