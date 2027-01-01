# tri_range_step.py - a for loop with a run-time step (#254). The loop test
# follows the sign of the step: a negative step counts down, a positive step
# counts up, and a zero step has no direction so the loop runs zero times.
import triton
import triton.language as tl

@triton.jit
def fill_range(out_ptr, start, stop, step):
    # range(start, stop, step) stores 1.0 at each k it visits.
    for k in range(start, stop, step):
        tl.store(out_ptr + k, 1.0)
