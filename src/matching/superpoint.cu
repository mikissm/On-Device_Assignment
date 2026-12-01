#include "superpoint.hpp"
#include "cuda_buffer.hpp"
#include "trt_runtime.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace erp::trt {
namespace {
using gpu::Buffer;
using gpu::check;
constexpr int width = 1024, height = 768, pixels = width * height;
constexpr int stride = 8, cellsWide = width / stride, cellsHigh = height / stride;
constexpr int cells = cellsWide * cellsHigh, channels = 256;
constexpr int border = 4, radius = 4, tile = 16, topK = 2048;

struct Peak {
    int pixel;
    float score;
};

// Bilinear resize with the half-pixel coordinate convention, then RGB luminance.
__global__ void prepareGray(const unsigned char *bgr, int inputWidth, int inputHeight, __half *gray) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    float x = fmaxf(0.f, (float(inputWidth) / width) * (p % width + 0.5f) - 0.5f);
    float y = fmaxf(0.f, (float(inputHeight) / height) * (p / width + 0.5f) - 0.5f);
    int x0 = int(x), x1 = min(x0 + 1, inputWidth - 1);
    int y0 = int(y), y1 = min(y0 + 1, inputHeight - 1);
    float dx = x - x0, dy = y - y0;
    float color[3];
    for (int c = 0; c < 3; ++c) {
        const float unit = 1.f / 255.f;
        float a = bgr[(y0 * inputWidth + x0) * 3 + c] * unit;
        float b = bgr[(y0 * inputWidth + x1) * 3 + c] * unit;
        float d = bgr[(y1 * inputWidth + x0) * 3 + c] * unit;
        float e = bgr[(y1 * inputWidth + x1) * 3 + c] * unit;
        // Keep the interpolation's rounding order before quantizing the CNN input to FP16.
        float upper = fmaf(1.f - dx, a, dx * b);
        float lower = fmaf(1.f - dx, d, dx * e);
        color[c] = fmaf(1.f - dy, upper, dy * lower);
    }
    gray[p] = __float2half_rn(fmaf(color[0], 0.114f, fmaf(color[1], 0.587f, color[2] * 0.299f)));
}

// The 65th logit is the no-keypoint class. Its probability contributes to the
// softmax denominator but never becomes an image pixel.
__global__ void unpackCNN(const __half *logits, const __half *dense, float *scores, float *inverseNorm) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells)
        return;
    float maximum = -INFINITY;
    for (int c = 0; c < 65; ++c)
        maximum = fmaxf(maximum, __half2float(logits[c * cells + cell]));
    float sum = 0;
    for (int c = 0; c < 65; ++c)
        sum += expf(__half2float(logits[c * cells + cell]) - maximum);
    int anchor = ((cell / cellsWide) * stride) * width + (cell % cellsWide) * stride;
    for (int c = 0; c < 64; ++c) {
        int offset = (c / stride) * width + c % stride;
        scores[anchor + offset] = expf(__half2float(logits[c * cells + cell]) - maximum) / sum;
    }
    float squared = 0;
    for (int c = 0; c < channels; ++c) {
        float v = __half2float(dense[c * cells + cell]);
        squared += v * v;
    }
    inverseNorm[cell] = 1.f / fmaxf(sqrtf(squared), 1.e-12f);
}

template <class Value>
__device__ Value neighborhoodMax(const Value *image,
                                 Value (&cache)[tile + 2 * radius][tile + 2 * radius]) {
    constexpr int side = tile + 2 * radius;
    for (int i = threadIdx.y * tile + threadIdx.x; i < side * side; i += tile * tile) {
        int x = blockIdx.x * tile + i % side - radius;
        int y = blockIdx.y * tile + i / side - radius;
        cache[i / side][i % side] =
            (x >= 0 && y >= 0 && x < width && y < height) ? image[y * width + x] : Value(0);
    }
    __syncthreads();
    Value largest = 0;
    for (int y = 0; y <= 2 * radius; ++y)
        for (int x = 0; x <= 2 * radius; ++x) {
            Value v = cache[threadIdx.y + y][threadIdx.x + x];
            if (v > largest)
                largest = v;
        }
    return largest;
}

__device__ int tilePixel() {
    return (blockIdx.y * tile + threadIdx.y) * width + blockIdx.x * tile + threadIdx.x;
}

__global__ void markMaxima(const float *values, const unsigned char *covered, unsigned char *maxima) {
    __shared__ float cache[tile + 2 * radius][tile + 2 * radius];
    int p = tilePixel();
    float peak = neighborhoodMax(values, cache);
    if (!covered || !covered[p])
        maxima[p] = (values[p] == peak);
}

__global__ void suppressMaxima(const float *scores, const unsigned char *maxima, unsigned char *covered,
                               float *remaining) {
    __shared__ unsigned char cache[tile + 2 * radius][tile + 2 * radius];
    int p = tilePixel();
    unsigned char mask = neighborhoodMax(maxima, cache);
    covered[p] = mask;
    remaining[p] = mask ? 0.f : scores[p];
}

__global__ void collectPeaks(const float *scores, const unsigned char *maxima, Peak *peaks, int *count) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels || !maxima[p] || scores[p] <= 0.0005f)
        return;
    int x = p % width, y = p / width;
    if (x >= border && y >= border && x < width - border && y < height - border) {
        int i = atomicAdd(count, 1);
        peaks[i] = {p, scores[p]};
    }
}

__global__ void sampleDescriptors(const int *positions, const __half *dense, const float *inverseNorm,
                                  float *descriptors) {
    int i = blockIdx.x, c = threadIdx.x;
    int p = positions[i];
    // Same align_corners grid as training. Pixel-centre offset at stride 8 is 3.5.
    float gx = ((p % width - 3.5f) / (width - 4.5f)) * 2.f - 1.f;
    float gy = ((p / width - 3.5f) / (height - 4.5f)) * 2.f - 1.f;
    float x = ((gx + 1.f) * .5f) * (cellsWide - 1), y = ((gy + 1.f) * .5f) * (cellsHigh - 1);
    int x0 = int(x), y0 = int(y);
    int a = y0 * cellsWide + x0, b = y0 * cellsWide + min(x0 + 1, cellsWide - 1);
    int d = min(y0 + 1, cellsHigh - 1) * cellsWide + x0;
    int e = min(y0 + 1, cellsHigh - 1) * cellsWide + min(x0 + 1, cellsWide - 1);
    float dx = x - x0, dy = y - y0;
    const __half *plane = dense + c * cells;
    float val = ((1 - dx) * (1 - dy)) * (__half2float(plane[a]) * inverseNorm[a]) +
                (dx * (1 - dy)) * (__half2float(plane[b]) * inverseNorm[b]) +
                ((1 - dx) * dy) * (__half2float(plane[d]) * inverseNorm[d]) +
                (dx * dy) * (__half2float(plane[e]) * inverseNorm[e]);
    __shared__ float squared[channels];
    squared[c] = val * val;
    __syncthreads();
    for (int step = channels / 2; step; step /= 2) {
        if (c < step)
            squared[c] += squared[c + step];
        __syncthreads();
    }
    descriptors[i * channels + c] = val / fmaxf(sqrtf(squared[0]), 1.e-12f);
}

class Detector {
  public:
    explicit Detector(Execution &exec) : execution(exec), stream(exec.stream()) {}

    LearnedFeatures detect(const cv::Mat &image) {
        const int longest = std::max(image.cols, image.rows);
        if (image.empty() || image.type() != CV_8UC3 || longest > width ||
            width * image.cols / longest != width || width * image.rows / longest != height)
            throw std::runtime_error("SuperPoint expects BGR images resizable to 1024x768");

        bgr.reserve(image.total() * 3);
        check(cudaMemcpy2DAsync(bgr.data(), size_t(image.cols) * 3, image.data, image.step,
                                size_t(image.cols) * 3, image.rows, cudaMemcpyHostToDevice, stream),
              "copy SuperPoint image");
        prepareGray<<<pixels / 256, 256, 0, stream>>>(bgr.data(), image.cols, image.rows, gray.data());
        check(cudaGetLastError(), "SuperPoint preprocess");
        execution.superPoint(gray.data(), logits.data(), dense.data());
        unpackCNN<<<cells / 128, 128, 0, stream>>>(logits.data(), dense.data(), scores.data(),
                                                   inverseNorm.data());
        check(cudaGetLastError(), "SuperPoint dense postprocess");
        auto selected = selectPoints();

        LearnedFeatures output;
        output.imageSize = image.size();
        if (selected.empty())
            return output;
        std::vector<int> indices;
        indices.reserve(selected.size());
        output.points.reserve(selected.size());
        const float sx = float(width) / image.cols, sy = float(height) / image.rows;
        for (auto peak : selected) {
            indices.push_back(peak.pixel);
            output.points.emplace_back((peak.pixel % width + .5f) / sx - .5f,
                                       (peak.pixel / width + .5f) / sy - .5f);
        }
        check(cudaMemcpyAsync(positions.data(), indices.data(), indices.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              "copy selected SuperPoint positions");
        sampleDescriptors<<<indices.size(), channels, 0, stream>>>(
            positions.data(), dense.data(), inverseNorm.data(), descriptors.data());
        check(cudaGetLastError(), "sample SuperPoint descriptors");
        output.descriptors.resize(indices.size() * channels);
        check(cudaMemcpyAsync(output.descriptors.data(), descriptors.data(),
                              output.descriptors.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
              "copy SuperPoint descriptors");
        check(cudaStreamSynchronize(stream), "finish SuperPoint descriptors");
        return output;
    }

  private:
    std::vector<Peak> selectPoints() {
        static_assert(width % tile == 0 && height % tile == 0);
        dim3 grid(width / tile, height / tile), block(tile, tile);
        markMaxima<<<grid, block, 0, stream>>>(scores.data(), nullptr, maxima.data());
        for (int pass = 0; pass < 2; ++pass) {
            suppressMaxima<<<grid, block, 0, stream>>>(scores.data(), maxima.data(), covered.data(),
                                                       remaining.data());
            markMaxima<<<grid, block, 0, stream>>>(remaining.data(), covered.data(), maxima.data());
        }
        check(cudaMemsetAsync(count.data(), 0, sizeof(int), stream), "clear SuperPoint count");
        collectPeaks<<<pixels / 256, 256, 0, stream>>>(scores.data(), maxima.data(), peaks.data(),
                                                       count.data());
        check(cudaGetLastError(), "collect SuperPoint maxima");
        int n = 0;
        check(cudaMemcpyAsync(&n, count.data(), sizeof(int), cudaMemcpyDeviceToHost, stream),
              "read SuperPoint count");
        check(cudaStreamSynchronize(stream), "finish SuperPoint count");
        std::vector<Peak> selected(n);
        if (n == 0)
            return selected;
        check(cudaMemcpyAsync(selected.data(), peaks.data(), n * sizeof(Peak), cudaMemcpyDeviceToHost,
                              stream),
              "read SuperPoint candidates");
        check(cudaStreamSynchronize(stream), "finish SuperPoint candidates");
        if (n <= topK) {
            std::sort(selected.begin(), selected.end(),
                      [](const Peak &a, const Peak &b) { return a.pixel < b.pixel; });
        } else {
            std::partial_sort(selected.begin(), selected.begin() + topK, selected.end(),
                              [](const Peak &a, const Peak &b) {
                                  return a.score == b.score ? a.pixel < b.pixel : a.score > b.score;
                              });
            selected.resize(topK);
        }
        return selected;
    }

    Execution &execution;
    cudaStream_t stream;
    Buffer<unsigned char> bgr, maxima{pixels}, covered{pixels};
    Buffer<__half> gray{pixels}, logits{65 * cells}, dense{channels * cells};
    Buffer<float> scores{pixels}, inverseNorm{cells}, remaining{pixels}, descriptors{topK * channels};
    Buffer<Peak> peaks{pixels};
    Buffer<int> count{1}, positions{topK};
};
} // namespace

std::vector<LearnedFeatures> detectSuperPoint(const std::vector<cv::Mat> &images, Execution &execution) {
    Detector detector(execution);
    std::vector<LearnedFeatures> features;
    features.reserve(images.size());
    for (const auto &image : images)
        features.push_back(detector.detect(image));
    return features;
}
} // namespace erp::trt
