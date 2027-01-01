"""Row-vector broadcast: a rank-1 [N] tile added to an [M, N] tile lines up
with the trailing (column) axis, so it runs across the rows. The sum is
stored to an [M, N] address, so every element is written once."""
import triton
import triton.language as tl

@triton.jit
def bcast_row(c_ptr, stride_cm, stride_cn,
              BLOCK_M: tl.constexpr = 2,
              BLOCK_N: tl.constexpr = 3):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    grid = offs_m[:, None] * 10 + offs_n[None, :]
    out = offs_n + grid
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, out)
