import triton
import triton.language as tl

@triton.jit
def lanes(out_ptr, BLOCK: tl.constexpr = 4):
    i = tl.arange(0, BLOCK)
    a = tl.full((BLOCK,), 1, tl.float32)
    b = tl.zeros((BLOCK,), tl.float32)
    tl.store(out_ptr + i, a / 2 + b)

@triton.jit
def tiles(out_ptr, M: tl.constexpr = 2, N: tl.constexpr = 2):
    i = tl.arange(0, M)[:, None] * 2 + tl.arange(0, N)[None, :]
    a = tl.full((M, N), 1, tl.float32)
    b = tl.zeros((M, N), tl.float32)
    tl.store(out_ptr + i, a / 2 + b)
