# iss221_bad_barrier.py - tl.debug_barrier takes no arguments.
import triton
import triton.language as tl

@triton.jit
def iss221_bad_barrier(out_ptr, stride_am):
    tl.debug_barrier(stride_am)
    pid = tl.program_id(axis=0)
    tl.store(out_ptr + pid, pid)
