# iss220_int.py - min/max/abs on ints stay int, no sitofp (#220).
import triton
import triton.language as tl

@triton.jit
def tri_pybuiltin_int(x_ptr, out_ptr, m, n):
    pid = tl.program_id(axis=0)
    lo = min(m, n)
    hi = max(m, n)
    w = abs(lo - hi)
    tl.store(out_ptr + pid, tl.load(x_ptr + pid + w))
