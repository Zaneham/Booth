"""Int literals that fit an i32, up to both edges and in every base, and a
float past the int range. All of these have to keep lowering."""
import triton
import triton.language as tl


@triton.jit
def edges(p_ptr, n, K: tl.constexpr = 2147483647,
          M: tl.constexpr = -2147483648):
    tl.store(p_ptr + 0, n + 2147483647)
    tl.store(p_ptr + 1, n * -2147483648)
    tl.store(p_ptr + 2, n ^ 0x7FFF_FFFF)
    tl.store(p_ptr + 3, n | 0o17777777777)
    tl.store(p_ptr + 4, n & 0b1111111111111111111111111111111)
    tl.store(p_ptr + 5, n - K)
    tl.store(p_ptr + 6, tl.program_id(axis=2))
    tl.store(p_ptr + 7, M + tl.num_programs(axis=-1))


@triton.jit
def flt(p_ptr):
    x = tl.load(p_ptr)
    tl.store(p_ptr, x * 3000000000.0)
