import triton
import triton.language as tl

@triton.jit
def tiles(out_ptr, M: tl.constexpr = 2):
    i = tl.arange(0, M)
    grid = i[:, None] * M + i[None, :]
    a = tl.zeros([M, M], dtype=tl.float32)
    b = tl.zeros((M, M), dtype=tl.float32)
    for k in range(2):
        a = a + tl.full([M, M], 1.5, dtype=tl.float32)
        b = b + tl.full((M, M), 1.5, dtype=tl.float32)
    tl.store(out_ptr + grid, a + grid)
    tl.store(out_ptr + 4 + grid, b + grid)
