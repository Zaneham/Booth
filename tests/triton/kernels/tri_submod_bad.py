# tri_submod_bad.py - tl.math must refuse names it does not export.
import triton
import triton.language as tl

@triton.jit
def tri_submod_bad(in_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.math.load(in_ptr + pid)
    tl.store(out_ptr + pid, x)
