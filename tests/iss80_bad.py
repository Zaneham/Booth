# iss80_bad.py - unpacking needs a name for each value (#80).
import triton
import triton.language as tl

@triton.jit
def short(out_ptr):
    a, b, c = 1, 2
    tl.store(out_ptr, 1)

@triton.jit
def scalar(out_ptr, n):
    a, b = n
    tl.store(out_ptr, 1)

@triton.jit
def nested(out_ptr):
    (a, b), c = (1, 2), 3
    tl.store(out_ptr, 1)
