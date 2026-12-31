import triton
import triton.language as tl

@triton.jit
def dot_k_bad(a_ptr, b_ptr, c_ptr,
              stride_am, stride_ak, stride_bk, stride_bn,
              stride_cm, stride_cn,
              BLOCK_M: tl.constexpr = 4,
              BLOCK_N: tl.constexpr = 4,
              BLOCK_K: tl.constexpr = 4,
              BLOCK_K2: tl.constexpr = 2):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k2 = tl.arange(0, BLOCK_K2)
    a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b = tl.load(b_ptr + offs_k2[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    acc = tl.dot(a, b)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)
