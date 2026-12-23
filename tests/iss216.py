# iss216.py - tl.range and tl.static_range are the scheduled spellings of
# range (#216). Scheduling keywords are hints, not loop bounds.
import triton
import triton.language as tl

@triton.jit
def range_plain(x_ptr, n):
    for i in tl.range(0, n):
        tl.store(x_ptr + i, 1.0)

@triton.jit
def range_step(x_ptr, n):
    for i in tl.range(0, n, 2):
        tl.store(x_ptr + i, 2.0)

@triton.jit
def range_hints(x_ptr, n):
    # num_stages and loop_unroll_factor are scheduling hints, not bounds.
    for i in tl.range(0, n, num_stages=3, loop_unroll_factor=2):
        tl.store(x_ptr + i, 3.0)

@triton.jit
def range_step_kw(x_ptr, n):
    # step= is a bound, whichever way it is spelled.
    for i in tl.range(0, n, step=7):
        tl.store(x_ptr + i, 4.0)

@triton.jit
def static_range_plain(x_ptr):
    for i in tl.static_range(0, 4):
        tl.store(x_ptr + i, 5.0)
