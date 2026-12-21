"""Rank-1 arithmetic: offs + 1 is a rank-1 [N] tile, and each element is its
own. The store writes offs + 1 across the N addresses, so the values are
1, 2, 3. Before, the result read element 0 for every position: 1, 1, 1.
The [M, N] store keeps the kernel on the tile path."""
import triton
import triton.language as tl

@triton.jit
def rank1_arith(c_ptr, stride_cn, d_ptr, stride_dm, stride_dn,
                BLOCK_M: tl.constexpr = 2,
                BLOCK_N: tl.constexpr = 3):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    d_ptrs = d_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
    grid = offs_m[:, None] * 10 + offs_n[None, :]
    tl.store(d_ptrs, grid)
    c_row = c_ptr + offs_n * stride_cn
    t = offs_n + 1
    tl.store(c_row, t)
