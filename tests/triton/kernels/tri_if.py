"""An `if` is not a `for`. Both shapes used to be handed to the for
lowerer, so a plain `if` came back as a malformed for and an `if`/`else`
was told its iterable had to be range(). Neither names the statement the
user wrote, so each should be refused as an if instead."""
import triton
import triton.language as tl


@triton.jit
def if_plain(c_ptr, x):
    if x:
        tl.store(c_ptr, 1)


@triton.jit
def if_else(c_ptr, x):
    if x:
        tl.store(c_ptr, 1)
    else:
        tl.store(c_ptr, 2)
