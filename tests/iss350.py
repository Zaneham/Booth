"""Each loop binds its own counter, whatever the name held before: a local,
an earlier loop's counter, or a parameter."""
import triton
import triton.language as tl


@triton.jit
def loops(z_ptr, n):
    i = 100
    for i in range(0, 8):
        tl.store(z_ptr + i, i)
    for i in range(0, 8, 2):
        tl.store(z_ptr + i, i * 10)
    for n in range(1, 8, 4):
        tl.store(z_ptr + n, 7)
