#include "sift_cuda.hpp"
#include "cuda_buffer.hpp"
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace erp {
namespace {
using gpu::Buffer;
constexpr int maxDimensions = 256;
constexpr int threads = 128;

void checkBlas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("SIFT cuBLAS: ") + cublasGetStatusString(status));
}

struct Blas {
    cublasHandle_t handle{};
    Blas() { checkBlas(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

__global__ void squaredNorm(const float* descriptors, float* norms, int dimensions) {
    __shared__ float values[maxDimensions];
    const int lane = threadIdx.x;
    const float value = descriptors[blockIdx.x * dimensions + lane];
    values[lane] = value * value;
    __syncthreads();
    for (int offset = dimensions / 2; offset; offset /= 2) {
        if (lane < offset) values[lane] += values[lane + offset];
        __syncthreads();
    }
    if (lane == 0) norms[blockIdx.x] = values[0];
}

__global__ void addNorms(float* distances, const float* normsA, const float* normsB,
                         int countA, int countB) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < countA * countB)
        distances[index] = fmaxf(0.f, (distances[index] + normsA[index / countB]) + normsB[index % countB]);
}

struct NearestTwo {
    float best, second;
    int index;
    __device__ void insert(float dist, int candidate) {
        if (dist < best || (dist == best && candidate < index)) {
            second = best;
            best = dist;
            index = candidate;
        } else {
            second = fminf(second, dist);
        }
    }
};

__global__ void forwardMatches(const float* distances, int countB, int* chosen, float ratio) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    NearestTwo nearest{INFINITY, INFINITY, -1};
    for (int j = lane; j < countB; j += threads)
        nearest.insert(distances[row * countB + j], j);
    __shared__ NearestTwo partial[threads];
    partial[lane] = nearest;
    __syncthreads();
    for (int offset = threads / 2; offset; offset /= 2) {
        if (lane < offset) {
            const auto other = partial[lane + offset];
            partial[lane].insert(other.best, other.index);
            partial[lane].second = fminf(partial[lane].second, other.second);
        }
        __syncthreads();
    }
    if (lane == 0)
        chosen[row] = sqrtf(partial[0].best) < ratio * sqrtf(partial[0].second) ? partial[0].index : -1;
}

__global__ void reverseMatches(const float* distances, int countA, int countB, int* chosen) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= countB) return;
    int nearest = 0;
    float best = distances[col];
    for (int i = 1; i < countA; ++i) {
        const float distance = distances[i * countB + col];
        if (distance < best) { best = distance; nearest = i; }
    }
    chosen[col] = nearest;
}

struct Uploaded {
    int rows;
    Buffer<float> descriptors, norms;
    Uploaded(const cv::Mat& mat, int dimensions)
        : rows(mat.rows), descriptors(mat.total()), norms(mat.rows) {
        if (rows == 0) return;
        if (mat.type() != CV_32FC1 || mat.cols != dimensions || !mat.isContinuous())
            throw std::runtime_error("Invalid descriptor layout");
        gpu::check(cudaMemcpy(descriptors.data(), mat.ptr<float>(), mat.total() * sizeof(float),
                              cudaMemcpyHostToDevice), "upload SIFT");
        squaredNorm<<<rows, dimensions>>>(descriptors.data(), norms.data(), dimensions);
        gpu::check(cudaGetLastError(), "SIFT descriptor norm");
    }
};
}  // namespace

struct GpuDescriptorMatcher::Impl {
    int dimensions{};
    float ratio{};
    Blas blas;
    std::vector<Uploaded> images;
    Buffer<float> distances;
    Buffer<int> forward, reverse;
};

GpuDescriptorMatcher::GpuDescriptorMatcher(const std::vector<cv::Mat>& descriptors, int dimensions,
                                           float ratio) : impl_(std::make_unique<Impl>()) {
    if (dimensions != 128 && dimensions != 256) throw std::invalid_argument("unsupported descriptor width");
    impl_->dimensions = dimensions;
    impl_->ratio = ratio;
    for (const auto& image : descriptors) impl_->images.emplace_back(image, dimensions);
}
GpuDescriptorMatcher::~GpuDescriptorMatcher() = default;

std::vector<std::pair<int, int>> GpuDescriptorMatcher::match(int imageA, int imageB) {
    auto& work = *impl_;
    const auto& a = work.images.at(imageA);
    const auto& b = work.images.at(imageB);
    if (a.rows == 0 || b.rows < 2) return {};
    const int dimensions = work.dimensions;
    const int count = a.rows * b.rows;
    work.distances.reserve(count);
    work.forward.reserve(a.rows);
    work.reverse.reserve(b.rows);
    // cuBLAS uses column-major storage. B-transpose times A gives a row-major A-by-B table.
    const float alpha = -2.f, beta = 0.f;
    checkBlas(cublasSgemm(work.blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, b.rows, a.rows, dimensions,
                         &alpha, b.descriptors.data(), dimensions, a.descriptors.data(), dimensions,
                         &beta, work.distances.data(), b.rows));
    addNorms<<<(count + 255) / 256, 256>>>(work.distances.data(), a.norms.data(), b.norms.data(), a.rows, b.rows);
    forwardMatches<<<a.rows, threads>>>(work.distances.data(), b.rows, work.forward.data(), work.ratio);
    reverseMatches<<<(b.rows + 255) / 256, 256>>>(work.distances.data(), a.rows, b.rows, work.reverse.data());
    gpu::check(cudaGetLastError(), "SIFT nearest neighbors");
    std::vector<int> forward(a.rows), reverse(b.rows);
    gpu::check(cudaMemcpy(forward.data(), work.forward.data(), a.rows * sizeof(int), cudaMemcpyDeviceToHost), "SIFT forward");
    gpu::check(cudaMemcpy(reverse.data(), work.reverse.data(), b.rows * sizeof(int), cudaMemcpyDeviceToHost), "SIFT reverse");
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < a.rows; ++i) {
        const int j = forward[i];
        if (j >= 0 && reverse[j] == i) pairs.emplace_back(i, j);
    }
    return pairs;
}
}  // namespace erp
