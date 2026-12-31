# iss229_min_arity.py - min refuses a third argument instead of dropping it (#220).
import triton
import triton.language as tl

@triton.jit
def iss229_min_arity(x_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(x_ptr + pid)
    tl.store(out_ptr + pid, min(x, 0.5, 1.5))
