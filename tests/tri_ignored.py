# tri_ignored.py - statements that used to compile and do nothing (#192).
import triton
import triton.language as tl

@triton.jit
def tri_break(out_ptr):
    for k in range(3):
        tl.store(out_ptr + k, 1.0)
        break

@triton.jit
def tri_continue(out_ptr):
    for k in range(3):
        continue

@triton.jit
def tri_setitem(out_ptr):
    r = tl.zeros((8,), dtype=tl.float32)
    r[0] = 5.0
    tl.store(out_ptr + tl.arange(0, 8), r)

@triton.jit
def tri_countdown(out_ptr):
    for k in range(3, 0, -1):
        tl.store(out_ptr + k, 1.0)

@triton.jit
def tri_step0(out_ptr):
    for k in range(0, 3, 0):
        tl.store(out_ptr + k, 1.0)
