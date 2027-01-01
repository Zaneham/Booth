# tri_ptr_bad.py - pointer arithmetic Triton refuses as well (#209).
import triton
import triton.language as tl

@triton.jit
def tri_ptr_bad(x_ptr, out_ptr, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr, tl.load(7 - x_ptr))
    tl.store(out_ptr, tl.load(x_ptr * 2))
    tl.store(out_ptr, tl.load(x_ptr - out_ptr))
    tl.store(out_ptr, tl.load(x_ptr + 1.5))
    p = x_ptr + offs
    p *= 2

@triton.jit
def tri_ptr_bad_tile(x_ptr, out_ptr):
    i = tl.arange(0, 2)
    grid = i[:, None] + i[None, :]
    src = x_ptr * grid
