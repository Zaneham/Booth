import triton
import triton.language as tl

@triton.jit
def fill_1d(x_ptr, n, BLOCK: tl.constexpr = 4):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    a = tl.zeros((BLOCK,), dtype=tl.float32)
    b = tl.zeros_like(x)
    i = tl.zeros_like(x.to(tl.int32))
    c = tl.full((BLOCK,), 1.5, dtype=tl.float32)
    d = tl.full((BLOCK,), 7, dtype=tl.int32)
    tl.store(x_ptr + offs, a)
    tl.store(x_ptr + offs, b)
    tl.store(x_ptr + offs, i)
    tl.store(x_ptr + offs, c)
    tl.store(x_ptr + offs, d)
