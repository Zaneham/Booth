/* The lane is a place in the wavefront, so past lane 31 (or 63) it parts
 * company with threadIdx.x. The branch is there because lanes disagree on
 * it, which a backend that thinks the value uniform gets wrong. */
__global__ void lane(unsigned int *out)
{
    unsigned int l = __lane_id();
    if (l & 1u) l += 100u;
    out[threadIdx.x] = l;
}
