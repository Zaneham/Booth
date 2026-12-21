"""An [M, 1] value stored to an [M, N] address. The value broadcasts across
the columns, so each row's element is written to every column of that row."""
import triton
import triton.language as tl

@triton.jit
def store_col(c_ptr, stride_cm, stride_cn,
              BLOCK_M: tl.constexpr = 2,
              BLOCK_N: tl.constexpr = 3):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    col = offs_m[:, None] + 7
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, col)
