# iss221.py - tl.assume and tl.debug_barrier are hints. They must compile,
# and the assume's compare must not reach the IR.
import triton
import triton.language as tl

@triton.jit
def iss221(out_ptr, stride_am):
    tl.assume(stride_am > 0)
    tl.debug_barrier()
    pid = tl.program_id(axis=0)
    tl.store(out_ptr + pid, pid)
