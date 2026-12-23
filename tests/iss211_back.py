# iss211_back.py - what a scalar tl.store wrote over a tile is there for every
# lane to read back, and one built from a stored tile sees all of it.
import triton
import triton.language as tl

@triton.jit
def iss211_back(out_ptr, tmp_ptr):
    offs = tl.arange(0, 8)
    tl.store(tmp_ptr + offs, offs * 2.0)
    tl.store(tmp_ptr + 2, 50.0)
    c = tl.load(tmp_ptr + 2)
    tl.store(out_ptr + offs, offs + c)
    x = tl.load(tmp_ptr + 7)
    tl.store(out_ptr + 0, x)
