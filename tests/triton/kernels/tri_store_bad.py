"""An [M, N] value stored to an [N] address. A rank-2 value has no
element-wise meaning in a rank-1 address, so the store must be refused."""
import triton
import triton.language as tl

@triton.jit
def store_bad(c_ptr, stride_cn,
              BLOCK_M: tl.constexpr = 2,
              BLOCK_N: tl.constexpr = 3):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    grid = offs_m[:, None] * 10 + offs_n[None, :]
    c_ptrs = c_ptr + offs_n * stride_cn
    tl.store(c_ptrs, grid)
