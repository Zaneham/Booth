"""What an if still refuses. A name only one arm sets has no value after it."""
import triton
import triton.language as tl


@triton.jit
def one_arm(z_ptr, n):
    if n:
        w = 1
    tl.store(z_ptr, w)


@triton.jit
def two_types(z_ptr, n):
    if n:
        w = 1
    else:
        w = 2.5
    tl.store(z_ptr, w)


@triton.jit
def tile(z_ptr):
    if tl.arange(0, 4) > 2:
        tl.store(z_ptr, 1)


@triton.jit
def ret(z_ptr, n):
    for i in range(0, n):
        if i > 2:
            return


@triton.jit
def carried(z_ptr, n):
    for i in range(0, 4):
        if i > 2:
            n = 4
    tl.store(z_ptr, n)
