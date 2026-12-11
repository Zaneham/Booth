import triton
import triton.language as tl

@triton.jit
def full_k(c_ptr, stride_cm, stride_cn,
           BLOCK_M: tl.constexpr = 4,
           BLOCK_N: tl.constexpr = 4):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.full((BLOCK_M, BLOCK_N), 1.5, dtype=tl.float32)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)
