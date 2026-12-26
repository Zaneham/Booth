# iss220.py - the min/max/abs builtins lower like their tl. spellings (#220).
import triton
import triton.language as tl

@triton.jit
def tri_pybuiltin(x_ptr, out_ptr, n):
    pid = tl.program_id(axis=0)
    x = tl.load(x_ptr + pid)
    lo = min(x, 0.5)
    hi = max(lo, x)
    d = abs(hi)
    tl.store(out_ptr + pid, d)
