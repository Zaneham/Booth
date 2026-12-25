"""The counter is one step too far once its loop is done, and an inner loop
cannot carry its counter round the outer one."""
import triton
import triton.language as tl


@triton.jit
def after(z_ptr):
    for i in range(0, 8):
        w = i
    tl.store(z_ptr, i)
    tl.store(z_ptr, w)


@triton.jit
def carried(z_ptr):
    j = 0
    for i in range(0, 2):
        tl.store(z_ptr + i, j)
        for j in range(0, 4):
            tl.store(z_ptr + j, i)
