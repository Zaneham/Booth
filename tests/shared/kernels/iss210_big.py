"""Int literals past an i32. Each line used to keep only the low half."""
import triton
import triton.language as tl


@triton.jit
def big(p_ptr, n, K: tl.constexpr = 3000000000,
        M: tl.constexpr = -2147483649, S: tl.constexpr = 1 + 3000000000):
    x = tl.load(p_ptr)
    tl.store(p_ptr + 0, 5000000000 // 1)
    tl.store(p_ptr + 1, n + 2147483648)
    tl.store(p_ptr + 2, n + -2147483649)
    tl.store(p_ptr + 3, n ^ 0x1_0000_0000)
    tl.store(p_ptr + 4, n ^ 0o40000000000)
    tl.store(p_ptr + 5, n ^ 0b100000000000000000000000000000000)
    tl.store(p_ptr + 6, n + 18446744073709551621)
    tl.store(p_ptr + 7, tl.where(n < 3000000000, 1, 2))
    tl.store(p_ptr + 8, x * 3000000000)
    tl.store(p_ptr + 9, tl.program_id(axis=4294967297))
    tl.store(p_ptr + 10, tl.num_programs(axis=4294967297))
    tl.store(p_ptr + 11, tl.program_id(axis=-2147483649))
    tl.store(p_ptr + 12, tl.program_id(-4294967295))
    tl.store(p_ptr + 13, tl.num_programs(axis=+4294967297))
    tl.store(p_ptr + 14, tl.num_programs(1 + 4294967296))
