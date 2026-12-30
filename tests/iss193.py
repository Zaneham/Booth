"""if/elif/else inside nested loops, parameters set by an if, and a return
from one arm. K is known here, so `if K > 2` takes no branch."""
import triton
import triton.language as tl


@triton.jit
def arms(z_ptr, n, m, K: tl.constexpr = 4):
    if n > 5:
        n = 5
        m, _ = 3, m
    for i in range(0, 2):
        for j in range(0, 3):
            w = i * 10
            if j == 0:
                w = 7
            elif i == 1:
                if j < n - 3:
                    w = w + j
                else:
                    w = 99
            tl.store(z_ptr + i * 3 + j, w)
    if K > 2:
        tl.store(z_ptr + 6, n * 10 + m)
    else:
        tl.store(z_ptr + 6, 0)
    tl.store(z_ptr + 7, 0)
    if n < 5:
        return
    tl.store(z_ptr + 7, 1)
