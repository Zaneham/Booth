"""Only Python integers use floor division and the divisor's sign for %."""
import triton
import triton.language as tl


@triton.jit
def scalar_divmod(out_ptr, K: tl.constexpr = 3):
    tl.store(out_ptr, -7 // 2)
    tl.store(out_ptr + 1, -7 % 3)
    tl.store(out_ptr + 2, 7 // -3)
    tl.store(out_ptr + 3, 7 % -3)
    tl.store(out_ptr + 4, -8 // 2)
    tl.store(out_ptr + 5, -8 % 2)
    tl.store(out_ptr + 6, -7 // -3)
    tl.store(out_ptr + 7, -7 % -3)
    q = 1 - 4 * K
    q //= K
    r = 11
    r %= -K
    tl.store(out_ptr + 8, q)
    tl.store(out_ptr + 9, r)
    tl.store(out_ptr + 10, (q - 1) // K)


@triton.jit
def tile_divmod(out_ptr):
    i = tl.arange(0, 2)
    grid = 2 * i[:, None] + i[None, :]
    ptrs = out_ptr + grid
    more = out_ptr + 4 + grid
    q = (grid - 7) // 2
    r = (grid - 7) % 3
    tl.store(ptrs, q)
    tl.store(more, r)


@triton.jit
def runtime_divmod(out_ptr, n):
    tl.store(out_ptr, n // 2)
    tl.store(out_ptr + 1, n % 3)
    p = tl.program_id(axis=0) - 7
    p //= 2
    tl.store(out_ptr + 2, p)
    r = -7
    r %= n
    tl.store(out_ptr + 3, r // 2)
    q = -7
    q = n
    tl.store(out_ptr + 4, q % 5)
