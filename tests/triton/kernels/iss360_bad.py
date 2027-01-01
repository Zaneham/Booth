import triton
import triton.language as tl

@triton.jit
def bad(out_ptr, n):
    a = float("1.0")
    b = float(n)
    c = float("inf", "nan")
    d = float()
    e = float("inf" "x")
    f = float(value="nan")
    g = tl.load(out_ptr, other=float("bad"))
