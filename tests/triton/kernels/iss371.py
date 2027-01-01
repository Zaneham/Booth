# iss371.py - range() with a literal negative step.
import triton
import triton.language as tl

@triton.jit
def countdown(out_ptr):
    for k in range(3, 0, -1):
        tl.store(out_ptr + k, 1.0)
