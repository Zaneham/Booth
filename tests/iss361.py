import triton
import triton.language as tl

@triton.jit
def lanes(out_ptr, BLOCK: tl.constexpr = 8):
    i = tl.arange(0, BLOCK)
    a = tl.zeros([BLOCK], dtype=tl.float32)
    a += tl.full([BLOCK], 1.5, dtype=tl.float32)
    b = tl.zeros((BLOCK,), dtype=tl.float32)
    b += tl.full((BLOCK,), 1.5, dtype=tl.float32)
    tl.store(out_ptr + i, tl.where(i < 4, a, b))
