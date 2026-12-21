# tri_if.py - an `if` is not lowered yet, so the refusal has to name it
# rather than talking about a malformed `for`. One kernel has no else
# (the old code said "malformed for"), one has (it said range()).
import triton
import triton.language as tl

@triton.jit
def tri_if_plain(out_ptr, n):
    if n == 0:
        tl.store(out_ptr, 0)

@triton.jit
def tri_if_else(out_ptr, n):
    if n == 0:
        tl.store(out_ptr, 0)
    else:
        tl.store(out_ptr, n)
