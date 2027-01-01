import triton
import triton.language as tl

@triton.jit
def pad(out_ptr, n, BLOCK: tl.constexpr = 8):
    i = tl.arange(0, BLOCK)
    x = tl.load(out_ptr + i, mask=i < n, other=-float("inf"))
    pos = tl.full((BLOCK,), float("inf"), dtype=tl.float32)
    neg = float('-inf') + 1.0
    val = tl.where(i < 2, pos, neg)
    tail = tl.where(i < 6, float("nan"), x)
    tl.store(out_ptr + i, tl.where(i < 4, val, tail))
