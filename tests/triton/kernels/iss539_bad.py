# iss539_bad.py - casts Booth cannot do yet are refused, not ignored (#539).
import triton
import triton.language as tl

@triton.jit
def tocast_bad(x_ptr, out_ptr):
    pid = tl.program_id(axis=0)
    x = tl.load(x_ptr + pid)
    a = x.to(tl.int8)
    b = x.to(tl.int32, bitcast=True)
    c = tl.cast(x, pid)
    d = tl.cast(x, tl.float16, fp_downcast_rounding="rtne")
    e = tl.load(x_ptr, other=pid.to())
    f = tl.zeros_like(x.to(tl.int32, bitcast=True))
    tl.store(out_ptr + pid, a + b + c)
