#include <cuda_runtime.h>
#include <cstddef>

namespace erp {
namespace {
// Each block scores one rotation against a contiguous list of unit-vector matches.
// Only the integer inlier counts cross back to the CPU for deterministic tie breaking.
__global__ void scoreKernel(const double* rays, const double* matrices, const int* offsets,
                            const int* pairs, const double* thresholds, int* counts) {
    const int hypothesis = blockIdx.x, job = pairs[hypothesis];
    const double* r = matrices + 9 * hypothesis;
    int hits = 0;
    for (int k = offsets[job] + threadIdx.x; k < offsets[job+1]; k += blockDim.x) {
        const double* p = rays + 6*k;
        double x = r[0]*p[0] + r[1]*p[1] + r[2]*p[2];
        double y = r[3]*p[0] + r[4]*p[1] + r[5]*p[2];
        double z = r[6]*p[0] + r[7]*p[1] + r[8]*p[2];
        hits += x*p[3] + y*p[4] + z*p[5] > thresholds[job];
    }
    for (int offset = warpSize/2; offset; offset /= 2)
        hits += __shfl_down_sync(0xffffffffu,hits,offset);
    __shared__ int partial[4];
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x/32] = hits;
    __syncthreads();
    if (threadIdx.x == 0) counts[hypothesis] = partial[0]+partial[1]+partial[2]+partial[3];
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    bool allocate(size_t n) { return cudaMalloc(&ptr,n*sizeof(T)) == cudaSuccess; }
    bool load(const T* src, size_t n) {
        return allocate(n) && cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
    }
};
}  // namespace

bool scoreRansacCuda(const double* rays, const double* matrices, const int* pointOffsets,
                     const int* pairs, const double* thresholds, int points, int hypotheses,
                     int jobs, int* counts) {
    Buffer<double> dr, dm, dt;
    Buffer<int> di, dp, dc;
    if (!dr.load(rays,6ull*points) || !dm.load(matrices,9ull*hypotheses) ||
        !di.load(pointOffsets,jobs+1) || !dp.load(pairs,hypotheses) ||
        !dt.load(thresholds,jobs) || !dc.allocate(hypotheses)) return false;
    scoreKernel<<<hypotheses,128>>>(dr.ptr,dm.ptr,di.ptr,dp.ptr,dt.ptr,dc.ptr);
    return cudaGetLastError()==cudaSuccess &&
        cudaMemcpy(counts,dc.ptr,hypotheses*sizeof(int),cudaMemcpyDeviceToHost)==cudaSuccess;
}
}  // namespace erp
