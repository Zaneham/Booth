# iss211.py - a scalar tl.store happens once, in order with the tile store
# it comes before or after. Run on eight lanes.
import triton
import triton.language as tl

@triton.jit
def iss211(out_ptr):
    offs = tl.arange(0, 8)
    tl.store(out_ptr + 0, 50.0)
    tl.store(out_ptr + 5, 50.0)
    p = out_ptr
    p += offs
    tl.store(p, offs * 2.0)
    tl.store(out_ptr + 3, 50.0)
    for i in range(0, 3):
        c = tl.load(out_ptr + 6)
        tl.store(out_ptr + 6, c + 1.0)
