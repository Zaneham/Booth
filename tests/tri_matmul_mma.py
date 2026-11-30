"""Tensor-core matmul: C = A @ B for one 16x16 tile with K=16.

The 16x16x16 shape hits the BIR_MMA path in the Triton tile lowering.
NVIDIA emits mma.sync; targets without tensor cores get the scalar
expansion so the same kernel can be checked on the CPU oracle.
"""
import triton
import triton.language as tl

@triton.jit
def matmul_mma(a_ptr, b_ptr, c_ptr,
               stride_am, stride_ak,
               stride_bk, stride_bn,
               stride_cm, stride_cn,
               BLOCK_M: tl.constexpr = 16,
               BLOCK_N: tl.constexpr = 16,
               BLOCK_K: tl.constexpr = 16):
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
