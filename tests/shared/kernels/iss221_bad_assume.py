# iss221_bad_assume.py - tl.assume takes one condition, not two.
import triton
import triton.language as tl

@triton.jit
def iss221_bad_assume(out_ptr, stride_am):
    tl.assume(stride_am > 0, stride_am)
    pid = tl.program_id(axis=0)
    tl.store(out_ptr + pid, pid)
