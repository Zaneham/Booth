# iss229_max_arity.py - max requires two arguments (#220).
import triton
import triton.language as tl

@triton.jit
def iss229_max_arity(x_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(x_ptr + pid)
    tl.store(out_ptr + pid, max(x))
