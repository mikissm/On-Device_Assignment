#include "render_internal.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace erp::detail {
namespace {
void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <class T> class DeviceBuffer {
  public:
    explicit DeviceBuffer(size_t n) {
        if (n)
            check(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() {
        if (ptr)
            cudaFree(ptr);
    }
    void upload(const T *p, size_t n, size_t offset = 0) {
        if (n)
            check(cudaMemcpy(ptr + offset, p, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void download(T *p, size_t n) const {
        if (n)
            check(cudaMemcpy(p, ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
    T *ptr = nullptr;
};

constexpr int threads = 128;
constexpr int partitions = 32;

// Fixed partition and warp order makes weak NCC comparisons reproducible.
template <int N> __device__ void reduceStats(float (&v)[N], float *partials) {
    __shared__ float warps[threads / 32][N];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int j = 0; j < N; ++j) {
        float a = v[j];
        for (int step = 16; step; step >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, step);
        if (lane == 0)
            warps[warp][j] = a;
    }
    __syncthreads();
    if (threadIdx.x < N) {
        float sum = 0;
        for (int w = 0; w < threads / 32; ++w)
            sum += warps[w][threadIdx.x];
        partials[(blockIdx.y * gridDim.x + blockIdx.x) * N + threadIdx.x] = sum;
    }
}

template <int N> __global__ void finishStats(const float *partials, float *totals) {
    const int lane = threadIdx.x;
    const float *src = partials + (blockIdx.x * partitions + lane) * N;
    for (int j = 0; j < N; ++j) {
        float value = src[j];
        for (int step = 16; step; step >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, step);
        if (lane == 0)
            totals[blockIdx.x * N + j] = value;
    }
}
static_assert(partitions == 32);

__global__ void warpSamples(const unsigned char *images, const float *vig, const Camera *cams,
                            const Direction *dirs, Intrinsics k, int pixels, Color *samples) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    int i = blockIdx.y;
    float x, y;
    Color c = {-1, -1, -1};
    if (project(dirs[p], cams[i], k, x, y) && edgeWeight(x, y, k) > 0.03f) {
        c = sample(images + size_t(i) * k.w * k.h * 3, vig, k, x, y);
        if (!inExposureRange(c, vignetteAt(vig, k, x, y)))
            c.b = -1;
    }
    samples[i * pixels + p] = c;
}

__global__ void measureOverlaps(const Color *samples, const int2 *pairs, int pixels, float *results) {
    int pair = blockIdx.y;
    const Color *left = samples + pairs[pair].x * pixels;
    const Color *right = samples + pairs[pair].y * pixels;
    float s[7] = {};
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pixels; p += gridDim.x * blockDim.x) {
        Color a = left[p], b = right[p];
        if (a.b < 0 || b.b < 0)
            continue;
        s[0] += 1;
        s[1] += a.b;
        s[2] += a.g;
        s[3] += a.r;
        s[4] += b.b;
        s[5] += b.g;
        s[6] += b.r;
    }
    reduceStats(s, results);
}

__global__ void blend(const unsigned char *images, const float *vig, const Camera *cams,
                      const Color *gains, const SinCos *longitude, const SinCos *latitude,
                      Intrinsics k, int width, int pixels, int n,
                      float power, bool cubic, bool exposureBlend, bool trackNoise, unsigned char *out, float *linear, float *weights) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    const SinCos lon = longitude[p % width], lat = latitude[p / width];
    const Direction d{lat.cosine * lon.sine, lat.sine, lat.cosine * lon.cosine};
    BlendSum acc;
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        float x, y;
        if (!project(d, cams[i], k, x, y))
            continue;
        float w = powf(edgeWeight(x, y, k), power) + 1.e-4f;
        Color c = cubic ? sampleCubic(images + size_t(i) * k.w * k.h * 3, vig, k, x, y)
                        : sample(images + size_t(i) * k.w * k.h * 3, vig, k, x, y);
        acc.add(c, gains[i], w, vignetteAt(vig, k, x, y), exposureBlend, trackNoise);
        sum += w;
    }
    if (linear) {
        linear[3*p] = acc.weight.b > 1.e-8f ? 255.f * acc.value.b / acc.weight.b : 0.f;
        linear[3*p+1] = acc.weight.g > 1.e-8f ? 255.f * acc.value.g / acc.weight.g : 0.f;
        linear[3*p+2] = acc.weight.r > 1.e-8f ? 255.f * acc.value.r / acc.weight.r : 0.f;
    } else {
        out[3 * p] = encodeByte(acc.value.b, acc.weight.b);
        out[3 * p + 1] = encodeByte(acc.value.g, acc.weight.g);
        out[3 * p + 2] = encodeByte(acc.value.r, acc.weight.r);
    }
    if (weights)
        weights[p] = trackNoise ? acc.noisePrecision() : sum;
}

__global__ void compareGray(const float *gray, Intrinsics k, const ReferencePixel *refs, int n,
                            const Camera *cams, float *results) {
    int c = blockIdx.y;
    Camera cam = cams[c];
    float s[6] = {};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        auto r = refs[i];
        float x, y;
        if (!project(r.dir, cam, k, x, y))
            continue;
        float a = sampleGray(gray, k, x, y), b = r.intensity;
        s[0] += 1;
        s[1] += a;
        s[2] += b;
        s[3] += a * a;
        s[4] += b * b;
        s[5] += a * b;
    }
    reduceStats(s, results);
}

class CudaSimilarity final : public Similarity {
  public:
    CudaSimilarity(const cv::Mat &img, Intrinsics pinhole)
        : k(pinhole), gray(img.total()), refs(1024 * 512), cams(270), partials(partitions * 270 * 6),
          results(270 * 6) {
        cv::Mat contiguous = img.isContinuous() ? img : img.clone();
        gray.upload(contiguous.ptr<float>(), img.total());
    }
    void setPixels(const std::vector<ReferencePixel> &pixels) override {
        if (pixels.size() > 1024 * 512)
            throw std::invalid_argument("placement reference exceeds 1024x512");
        count = pixels.size();
        refs.upload(pixels.data(), count);
    }
    std::vector<Moments> evaluate(const std::vector<Camera> &rotations) override {
        int n = rotations.size();
        if (n < 1 || n > 270)
            throw std::invalid_argument("invalid size of placement search batch");
        cams.upload(rotations.data(), n);
        compareGray<<<dim3(partitions, n), threads>>>(gray.ptr, k, refs.ptr, count, cams.ptr,
                                                      partials.ptr);
        check(cudaGetLastError(), "placement NCC");
        finishStats<6><<<n, 32>>>(partials.ptr, results.ptr);
        check(cudaGetLastError(), "finish NCC");
        std::vector<Moments> out(n);
        static_assert(sizeof(Moments) == 6 * sizeof(float));
        check(cudaMemcpy(out.data(), results.ptr, n * sizeof(Moments), cudaMemcpyDeviceToHost),
              "read NCC statistics");
        return out;
    }

  private:
    Intrinsics k;
    int count = 0;
    DeviceBuffer<float> gray;
    DeviceBuffer<ReferencePixel> refs;
    DeviceBuffer<Camera> cams;
    DeviceBuffer<float> partials, results;
};

std::vector<Color> estimateCuda(const DeviceBuffer<unsigned char> &images,
                                const DeviceBuffer<float> &vig, const DeviceBuffer<Camera> &cams,
                                Intrinsics k, int n) {
    if (n == 1)
        return {{1, 1, 1}};
    auto dirs = directions(512);
    int pixels = dirs.size();
    DeviceBuffer<Direction> gpuDirs(pixels);
    gpuDirs.upload(dirs.data(), pixels);
    DeviceBuffer<Color> samples(size_t(n) * pixels);
    warpSamples<<<dim3((pixels + threads - 1) / threads, n), threads>>>(
        images.ptr, vig.ptr, cams.ptr, gpuDirs.ptr, k, pixels, samples.ptr);
    check(cudaGetLastError(), "project gain samples");
    std::vector<int2> pairs;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            pairs.push_back(make_int2(i, j));
    DeviceBuffer<int2> gpuPairs(pairs.size());
    gpuPairs.upload(pairs.data(), pairs.size());
    DeviceBuffer<float> partials(pairs.size() * partitions * 7), sums(pairs.size() * 7);
    measureOverlaps<<<dim3(partitions, pairs.size()), threads>>>(samples.ptr, gpuPairs.ptr, pixels,
                                                                 partials.ptr);
    check(cudaGetLastError(), "reduce brightness overlaps");
    finishStats<7><<<pairs.size(), 32>>>(partials.ptr, sums.ptr);
    check(cudaGetLastError(), "finish gain statistics");
    std::vector<Overlap> overlaps(pairs.size());
    static_assert(sizeof(Overlap) == 7 * sizeof(float));
    check(cudaMemcpy(overlaps.data(), sums.ptr, pairs.size() * sizeof(Overlap), cudaMemcpyDeviceToHost),
          "read gain statistics");
    return fitGains(overlaps, n);
}
} // namespace

std::unique_ptr<Similarity> gpuSimilarity(const cv::Mat &gray, Intrinsics k) {
    return std::make_unique<CudaSimilarity>(gray, k);
}

cv::Mat renderCuda(const std::vector<cv::Mat> &images, const std::vector<Camera> &cameras, Intrinsics k,
                   int width, float power, bool correctGains, cv::Mat *weights, std::vector<Color> *finalGains,
                   WeightMap weightMap) {
    int n = images.size(), pixels = width * (width / 2);
    size_t imageBytes = size_t(k.w) * k.h * 3;
    DeviceBuffer<unsigned char> packed(imageBytes * n);
    for (int i = 0; i < n; ++i)
        packed.upload(images[i].data, imageBytes, i * imageBytes);
    DeviceBuffer<Camera> cams(n);
    cams.upload(cameras.data(), n);
    auto vig = vignetteScale(k);
    DeviceBuffer<float> inverseVig(vig.size());
    inverseVig.upload(vig.data(), vig.size());
    auto hostGains =
        correctGains ? estimateCuda(packed, inverseVig, cams, k, n) : std::vector<Color>(n, {1, 1, 1});
    if (finalGains) { calibrateWhite(images, vig, hostGains); *finalGains = hostGains; }
    DeviceBuffer<Color> gains(n);
    gains.upload(hostGains.data(), n);
    // Directions are separable in latitude and longitude. Upload only one row and one column.
    const DirectionAxes axes(width);
    DeviceBuffer<SinCos> gpuLon(axes.longitude.size()), gpuLat(axes.latitude.size());
    gpuLon.upload(axes.longitude.data(), axes.longitude.size());
    gpuLat.upload(axes.latitude.data(), axes.latitude.size());
    DeviceBuffer<unsigned char> output(finalGains ? 0 : 3 * pixels);
    DeviceBuffer<float> linear(finalGains ? 3 * pixels : 0);
    DeviceBuffer<float> wsum(weights ? pixels : 0);
    blend<<<(pixels + threads - 1) / threads, threads>>>(packed.ptr, inverseVig.ptr, cams.ptr, gains.ptr,
                                                         gpuLon.ptr, gpuLat.ptr, k, width, pixels, n, power,
                                                         (width == 4096), correctGains, weights && weightMap == WeightMap::NoisePrecision, output.ptr,
                                                         linear.ptr, wsum.ptr);
    check(cudaGetLastError(), "ERP blend");
    cv::Mat out(width / 2, width, finalGains ? CV_32FC3 : CV_8UC3);
    if (finalGains) linear.download(out.ptr<float>(), 3 * pixels);
    else output.download(out.data, 3 * pixels);
    if (weights) {
        weights->create(out.size(), CV_32F);
        wsum.download(weights->ptr<float>(), pixels);
    }
    return out;
}
} // namespace erp::detail
