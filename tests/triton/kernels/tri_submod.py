# tri_submod.py - tl.math.* submodule access, every name it takes.
import triton
import triton.language as tl

@triton.jit
def tri_submod(in_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(in_ptr + pid)
    y0 = tl.math.exp(x)
    y1 = tl.math.exp2(y0)
    y2 = tl.math.log(y1)
    y3 = tl.math.log2(y2)
    y4 = tl.math.sin(y3)
    y5 = tl.math.cos(y4)
    y6 = tl.math.sqrt(y5)
    y7 = tl.math.rsqrt(y6)
    y8 = tl.math.abs(y7)
    y9 = tl.math.floor(y8)
    y10 = tl.math.ceil(y9)
    y11 = tl.math.erf(y10)
    y12 = tl.math.fdiv(y11, x)
    tl.store(out_ptr + pid, y12)
