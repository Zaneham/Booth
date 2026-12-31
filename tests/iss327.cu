/* Host code here is deliberately beyond the front end: it only has to be
 * stepped over, while the kernels and the device helper still compile. */
__device__ float twice(float x)
{
    return x + x;
}

__global__ void fill(float *o, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) o[i] = twice((float)i);
}

template <int N>
__global__ void mark(float *o)
{
    o[0] = (float)N;
}

int main()
{
    float *d;
    try {
        std::cout << "host marker" << std::endl;
        std::cout << "hello {world}" << std::endl;
        if (!d) { throw std::runtime_error("boom }"); }
        fill<<<1, 64>>>(d, 64);
        mark<7><<<1, 1>>>(d);
    } catch (const std::exception &e) {
        return 2;
    } catch (...) {
        return 1;
    }
    return 0;
}
