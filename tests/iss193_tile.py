"""A 2-D tile gets a phi per element, scratch behind an accumulator or not."""
import triton
import triton.language as tl


@triton.jit
def tiles(z_ptr, n):
    r = tl.arange(0, 2)
    p = r[:, None] * 2 + r[None, :]
    one = p * 0 + 1.0
    acc = tl.zeros((2, 2), dtype=tl.float32)
    for k in range(0, 3):
        if k < n:
            acc += tl.dot(one, one)
        else:
            acc += one
    if n > 1:
        off = p + 4
        acc = acc * 2.0
    else:
        off = p
        acc = tl.zeros((2, 2), dtype=tl.float32)
    tl.store(z_ptr + p, one)
    tl.store(z_ptr + off, acc)
