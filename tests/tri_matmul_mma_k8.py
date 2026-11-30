"""Tensor-core matmul with the 8-wide contraction: C = A @ B, 16x16 output,
K=8. Picks the second PTX mma shape (m16n8k8) in the tile lowering.
"""
import triton
import triton.language as tl

@triton.jit
def matmul_mma_k8(a_ptr, b_ptr, c_ptr,
                  stride_am, stride_ak,
                  stride_bk, stride_bn,
                  stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr = 16,
                  BLOCK_N: tl.constexpr = 16,
                  BLOCK_K: tl.constexpr = 8):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    a = tl.load(a_ptrs)
    b = tl.load(b_ptrs)
    acc = tl.dot(a, b)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)
