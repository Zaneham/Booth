# iss230_len.py - a builtin with no intrinsic behind it names itself (#220).
import triton
import triton.language as tl

@triton.jit
def tri_len(x_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    n = len(x_ptr)
    tl.store(out_ptr + pid, n)
