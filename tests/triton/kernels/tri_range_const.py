# tri_range_const.py - a constant-step loop carries one compare (#372).
import triton
import triton.language as tl

@triton.jit
def fill_const(out_ptr):
    for k in range(0, 8, 2):
        tl.store(out_ptr + k, 1.0)
