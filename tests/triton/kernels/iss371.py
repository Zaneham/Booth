# iss371.py - range() with a literal negative step.
import triton
import triton.language as tl

@triton.jit
def countdown(out_ptr):
    tl.store(out_ptr + tl.arange(0, 8), tl.zeros((8,), dtype=tl.float32))
    for k in range(3, 0, -1):
        tl.store(out_ptr + k, 1.0)
