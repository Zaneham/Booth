# tri_submod.py - tl.math.* submodule access.
import triton
import triton.language as tl

@triton.jit
def tri_submod(in_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(in_ptr + pid)
    y = tl.math.exp(x)
    tl.store(out_ptr + pid, y)
