from triton import jit, language
from triton import language as tl

@jit
def twice(out_ptr, BLOCK: tl.constexpr = 8):
    i = language.arange(0, BLOCK)
    tl.store(out_ptr + i, i * 2)
