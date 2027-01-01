import triton
import triton.language as tl

@triton.jit
def bad(out_ptr, BLOCK: tl.constexpr = 8):
    a = tl.zeros(BLOCK, dtype=tl.float32)
    b = tl.full(8, 1.5, dtype=tl.float32)
