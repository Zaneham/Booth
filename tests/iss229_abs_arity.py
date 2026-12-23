# iss229_abs_arity.py - abs requires one argument (#220).
import triton
import triton.language as tl

@triton.jit
def iss229_abs_arity(x_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(x_ptr + pid)
    tl.store(out_ptr + pid, abs(x, 0.5))
