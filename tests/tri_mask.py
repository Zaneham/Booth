import triton
import triton.language as tl

@triton.jit
def mask_other(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=-1.0)
    y = tl.load(x_ptr + offsets, mask)
    tl.store(out_ptr + offsets, x + y)
