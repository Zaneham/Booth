# tri_mixed.py - an int operand of a float op is converted first (#190).
import triton
import triton.language as tl

@triton.jit
def tri_mixed(a_ptr, out_ptr, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a_ptr + offs)
    y = x * offs + offs
    z = tl.maximum(y, offs) + tl.abs(offs)
    tl.store(out_ptr + offs, tl.where(z < offs, 0.0, z))
