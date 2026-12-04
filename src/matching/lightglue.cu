#include "lightglue.hpp"
#include "cuda_buffer.hpp"
#include "learned_features.hpp"
#include "trt_runtime.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace erp::trt {
namespace {
using gpu::Buffer;
using gpu::check;

constexpr int dim = 256;
constexpr int headDim = 64;
constexpr int numLayers = 9;
constexpr int maxPoints = 2048;
constexpr int threads = 128;

void blasCheck(cublasStatus_t result, const char* op) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + ": cuBLAS error " + std::to_string(int(result)));
}

class Blas {
public:
    explicit Blas(cudaStream_t stream) {
        blasCheck(cublasCreate(&value), "create LightGlue cuBLAS handle");
        try {
            blasCheck(cublasSetStream(value, stream), "set LightGlue cuBLAS stream");
            blasCheck(cublasSetMathMode(value, CUBLAS_PEDANTIC_MATH), "set LightGlue FP32 math");
        } catch (...) {
            cublasDestroy(value);
            throw;
        }
    }
    ~Blas() { cublasDestroy(value); }
    cublasHandle_t value{};
};

struct Head {
    const float *projection, *bias, *matchWeight, *matchBias;
    const float *confidenceWeight = nullptr, *confidenceBias = nullptr;
    float cutoff;
};

template<typename T>
T readScalar(std::istream& input) {
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!input) throw std::runtime_error("truncated LightGlue control weights");
    return value;
}

// The original LightGlue positional encoding repeats each Fourier angle twice, then
// stores its cosines and sines in separate contiguous [N,64] planes.
__global__ void encodePositions(const float2* points, int n, float width, float height,
                                const float* projection, float* encoding, int* original) {
    int point = blockIdx.x;
    int k = threadIdx.x;
    float2 p = points[point];
    float scale = 0.5f * fmaxf(width,height);
    float x = (p.x - 0.5f*width) / scale;
    float y = (p.y - 0.5f*height) / scale;
    float angle = x*projection[2*k] + y*projection[2*k+1];
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    int offset = point*headDim + 2*k;
    encoding[offset] = encoding[offset+1] = cosine;
    encoding[n*headDim + offset] = encoding[n*headDim + offset+1] = sine;
    if (k == 0) original[point] = point;
}

__device__ float warpSum(float v) {
    for (int step=16; step; step/=2) v += __shfl_down_sync(0xffffffff, v, step);
    return v;
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// One warp evaluates the linear confidence and matchability heads of one keypoint.
__global__ void tokenTests(const float* desc, int n, Head head, bool prune, float minMatch,
                           int* uncertain, int* keep) {
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    float c = 0, m = 0;
    for (int k=lane; k<dim; k+=32) {
        float v = desc[row*dim+k];
        c = fmaf(v, head.confidenceWeight[k], c);
        if (prune) m = fmaf(v, head.matchWeight[k], m);
    }
    c = warpSum(c);
    if (prune) m = warpSum(m);
    if (lane == 0) {
        float confidence = sigmoid(c + *head.confidenceBias);
        uncertain[row] = confidence < head.cutoff;
        keep[row] = !prune || confidence <= head.cutoff || sigmoid(m + *head.matchBias) > minMatch;
    }
}

struct Count { int uncertain, kept; };

// At most 2048 entries. Ballot prefixes preserve the ascending original keypoint order.
__global__ void countAndSelect(int n, const int* uncertain, const int* keep, int* selection, Count* out) {
    int lane = threadIdx.x, kept = 0, uncertainTotal = 0;
    for (int base=0; base<n; base+=32) {
        int i = base + lane;
        bool valid = i<n && keep[i];
        unsigned mask = __ballot_sync(0xffffffff, valid);
        unsigned uncertainMask = __ballot_sync(0xffffffff, i<n && uncertain[i]);
        if (valid) selection[kept + __popc(mask & ((1u<<lane)-1))] = i;
        kept += __popc(mask);
        uncertainTotal += __popc(uncertainMask);
    }
    if (lane == 0) *out = Count{uncertainTotal,kept};
}

__global__ void gatherTokens(const int* selection, int survivors, int previous,
                             const float* desc, const float* encoding, const int* original,
                             float* nextDesc, float* nextEncoding, int* nextOriginal) {
    int row = blockIdx.x;
    int from = selection[row];
    int k = threadIdx.x;
    nextDesc[row*dim+k] = desc[from*dim+k];
    if (k < headDim) {
        nextEncoding[row*headDim+k] = encoding[from*headDim+k];
        nextEncoding[(survivors+row)*headDim+k] = encoding[(previous+from)*headDim+k];
    }
    if (k == 0) nextOriginal[row] = original[from];
}

__global__ void finishProjection(float* projected, const float* desc, Head head, float* certainty) {
    int row=blockIdx.x, lane=threadIdx.x;
    float m=0;
    for (int k=lane; k<dim; k+=32) {
        int i=row*dim+k;
        projected[i] = (projected[i] + head.bias[k]) * 0.25f; // 256^(-1/4)
        m = fmaf(desc[i], head.matchWeight[k], m);
    }
    m = warpSum(m);
    if (lane == 0) {
        float z = m + *head.matchBias;
        certainty[row] = -fmaxf(-z,0.0f) - log1pf(expf(-fabsf(z))); // log(sigmoid(z))
    }
}

// Write scores in both row orders so the row and column softmax reductions use contiguous loads.
__global__ void transposeScores(const float* input, float* out, int rows, int cols) {
    __shared__ float tile[32][33];
    int i=blockIdx.y*32+threadIdx.y, j=blockIdx.x*32+threadIdx.x;
    for (int y=0; y<32; y+=8)
        if (i+y<rows && j<cols) tile[threadIdx.y+y][threadIdx.x]=input[(i+y)*cols+j];
    __syncthreads();
    i=blockIdx.x*32+threadIdx.y;
    j=blockIdx.y*32+threadIdx.x;
    for (int y=0; y<32; y+=8)
        if (i+y<cols && j<rows) out[(i+y)*rows+j]=tile[threadIdx.x][threadIdx.y+y];
}

// Save max and log(sum(exp(x-max))) separately; this is numerically stable for large logits.
__global__ void softmaxStats(const float* scores, int n, float2* stats) {
    int r=blockIdx.x, t=threadIdx.x;
    __shared__ float reduce[threads];
    const float* row=scores+r*n;
    float m=-CUDART_INF_F;
    for (int i=t; i<n; i+=threads) m=fmaxf(m,row[i]);
    reduce[t]=m;
    __syncthreads();
    for (int step=threads/2; step; step/=2) {
        if (t<step) reduce[t]=fmaxf(reduce[t],reduce[t+step]);
        __syncthreads();
    }
    m=reduce[0];
    __syncthreads();
    float sum=0;
    for (int i=t; i<n; i+=threads) sum+=expf(row[i]-m);
    reduce[t]=sum;
    __syncthreads();
    for (int step=threads/2; step; step/=2) {
        if (t<step) reduce[t]+=reduce[t+step];
        __syncthreads();
    }
    if (!t) stats[r]=make_float2(m,logf(reduce[0]));
}

__global__ void bestAssignment(const float* scores, int n, const float2* rowStats,
                               const float2* colStats, const float* rowZ, const float* colZ,
                               int* bestIndices, float* bestScores) {
    int r=blockIdx.x, t=threadIdx.x;
    __shared__ float values[threads];
    __shared__ int indices[threads];
    float best=-CUDART_INF_F;
    int index=n;
    const float2 row=rowStats[r];
    for (int c=t; c<n; c+=threads) {
        float s=scores[r*n+c];
        float a=(s-row.x)-row.y;
        float b=(s-colStats[c].x)-colStats[c].y;
        float logScore=(a+b)+(rowZ[r]+colZ[c]);
        if (logScore>best) { best=logScore; index=c; }
    }
    values[t]=best; indices[t]=index;
    __syncthreads();
    for (int step=threads/2; step; step/=2) {
        if (t<step && (values[t+step]>values[t] ||
               (values[t+step]==values[t] && indices[t+step]<indices[t]))) {
            values[t]=values[t+step]; indices[t]=indices[t+step];
        }
        __syncthreads();
    }
    if (!t) { bestIndices[r]=indices[0]; if (bestScores) bestScores[r]=values[0]; }
}

__global__ void mutualPairs(int nA, int nB, const int* bestB, const int* bestA, const float* logScore,
                            float minScore, const int* origA, const int* origB, int2* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nA) return;
    int j=bestB[i];
    bool matched=j<nB && bestA[j]==i && expf(logScore[i])>minScore;
    output[i]=make_int2(origA[i], matched ? origB[j] : -1);
}

struct DeviceFeatures {
    int count{};
    const float* descriptors{};
    const float* encoding{};
    const int* original{};
};

struct Side {
    int count{};
    Buffer<float> desc{maxPoints*dim}, nextDesc{maxPoints*dim};
    Buffer<float> encoding{2*maxPoints*headDim}, nextEncoding{2*maxPoints*headDim};
    Buffer<float2> softmax{maxPoints};
    Buffer<int> original{maxPoints}, nextOriginal{maxPoints}, selection{maxPoints};
    Buffer<int> uncertain{maxPoints}, keep{maxPoints}, best{maxPoints};
    Buffer<float> certainty{maxPoints};

    const float* activeEncoding{};
    const int* activeOriginal{};

    void begin(const DeviceFeatures& image) {
        count = image.count;
        activeEncoding = image.encoding;
        activeOriginal = image.original;
    }

    void evaluate(Head head, int pruneAbove, float minMatch, Count* stats, cudaStream_t stream) {
        tokenTests<<<(count+3)/4,threads,0,stream>>>(desc.data(),count,head,count>pruneAbove,
                                                   minMatch,uncertain.data(),keep.data());
        countAndSelect<<<1,32,0,stream>>>(count,uncertain.data(),keep.data(),selection.data(),stats);
    }

    void compact(int remaining,cudaStream_t stream) {
        if (remaining == count || remaining == 0) { count=remaining; return; }
        gatherTokens<<<remaining,dim,0,stream>>>(selection.data(),remaining,count,desc.data(),activeEncoding,
            activeOriginal,nextDesc.data(),nextEncoding.data(),nextOriginal.data());
        std::swap(desc,nextDesc);
        std::swap(encoding,nextEncoding);
        std::swap(original,nextOriginal);
        activeEncoding = encoding.data();
        activeOriginal = original.data();
        count=remaining;
    }

    void project(Head head, cublasHandle_t blas, cudaStream_t stream) {
        float one=1,zero=0;
        // Y=X W^T, using the transposed view of row-major X/W that cuBLAS sees.
        blasCheck(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,dim,count,dim,
            &one,head.projection,dim,desc.data(),dim,&zero,nextDesc.data(),dim), "LightGlue final projection");
        finishProjection<<<count,32,0,stream>>>(nextDesc.data(),desc.data(),head,certainty.data());
    }
};
} // namespace

struct LightGlueWeights::Impl {
    std::array<Head,numLayers> heads{};
    Buffer<float> storage;
    const float* position=nullptr;
    float depth{},minMatch{},minScore{};
    int pruneAbove{};

    explicit Impl(const std::filesystem::path& directory) {
        std::ifstream file(directory/"lightglue_heads.bin",std::ios::binary);
        if (!file) throw std::runtime_error("cannot open "+(directory/"lightglue_heads.bin").string());
        auto magic=readScalar<std::array<char,8>>(file);
        if (std::memcmp(magic.data(),"ERPLG001",8) || readScalar<uint32_t>(file)!=numLayers ||
            readScalar<uint32_t>(file)!=dim || readScalar<uint32_t>(file)!=headDim/2)
            throw std::runtime_error("incompatible LightGlue control weights");
        depth=readScalar<float>(file); minMatch=readScalar<float>(file);
        minScore=readScalar<float>(file); pruneAbove=static_cast<int>(readScalar<uint32_t>(file));
        auto cutoffs=readScalar<std::array<float,numLayers>>(file);
        size_t elements=headDim + numLayers*(dim*dim+2*dim+1) + (numLayers-1)*(dim+1);
        std::vector<float> data(elements);
        file.read(reinterpret_cast<char*>(data.data()),elements*sizeof(float));
        if (!file || file.peek()!=std::char_traits<char>::eof())
            throw std::runtime_error("unexpected LightGlue control weight length");
        storage.reserve(elements);
        check(cudaMemcpy(storage.data(),data.data(),elements*sizeof(float),cudaMemcpyHostToDevice),
              "load LightGlue control weights");
        const float* cursor=storage.data();
        auto take=[&](size_t n){const float* p=cursor; cursor+=n; return p;};
        position=take(headDim);
        for(int i=0;i<numLayers;++i) {
            auto& head=heads[i]; head.cutoff=cutoffs[i];
            head.projection=take(dim*dim); head.bias=take(dim);
            head.matchWeight=take(dim); head.matchBias=take(1);
            if(i<numLayers-1) { head.confidenceWeight=take(dim); head.confidenceBias=take(1); }
        }
    }
};

struct LightGlueImages::Impl {
    std::vector<DeviceFeatures> views;
    Buffer<float> descriptors, encoding;
    Buffer<int> original;

    Impl(const std::vector<LearnedFeatures>& images, const float* positionWeight) {
        size_t total = 0, largest = 0;
        for (const auto& image : images) {
            const size_t n = image.points.size();
            if (n > maxPoints || image.descriptors.size() != n*dim ||
                image.imageSize.width <= 0 || image.imageSize.height <= 0)
                throw std::invalid_argument("invalid LightGlue feature dimensions");
            total += n;
            largest = std::max(largest, n);
        }
        views.resize(images.size());
        if (total == 0) return;
        descriptors.reserve(total*dim);
        encoding.reserve(total*2*headDim);
        original.reserve(total);
        Buffer<float2> points(largest);
        static_assert(sizeof(cv::Point2f) == sizeof(float2));

        size_t offset = 0;
        for (size_t i = 0; i < images.size(); ++i) {
            const auto& image = images[i];
            const int n = static_cast<int>(image.points.size());
            if (!n) continue;
            float* desc = descriptors.data() + offset*dim;
            float* enc = encoding.data() + offset*2*headDim;
            int* indices = original.data() + offset;
            check(cudaMemcpyAsync(points.data(), image.points.data(), n*sizeof(float2),
                                  cudaMemcpyHostToDevice), "upload LightGlue points");
            check(cudaMemcpyAsync(desc, image.descriptors.data(), n*dim*sizeof(float),
                                  cudaMemcpyHostToDevice), "upload LightGlue descriptors");
            encodePositions<<<n,32>>>(points.data(), n, image.imageSize.width, image.imageSize.height,
                                      positionWeight, enc, indices);
            check(cudaGetLastError(), "encode LightGlue positions");
            views[i] = {n, desc, enc, indices};
            offset += n;
        }
        // All three matcher streams may read these buffers as soon as construction returns.
        check(cudaStreamSynchronize(nullptr), "prepare LightGlue images");
    }
};

struct LightGlueMatcher::Impl {
    const LightGlueWeights::Impl& weights;
    const LightGlueImages::Impl& images;
    Execution execution;
    cudaStream_t stream;
    Blas blas;
    Side a,b;
    Buffer<Count> stats{2};
    Buffer<float> sim{maxPoints*maxPoints}, simT{maxPoints*maxPoints}, logScore{maxPoints};
    Buffer<int2> pairs{maxPoints};

    Impl(Engines& engines, const LightGlueWeights::Impl& w, const LightGlueImages::Impl& prepared) :
        weights(w),images(prepared),execution(engines),stream(execution.stream()),blas(stream) {}

    std::vector<std::pair<int,int>> assign(Head head) {
        a.project(head,blas.value,stream); b.project(head,blas.value,stream);
        float one=1,zero=0;
        blasCheck(cublasSgemm(blas.value,CUBLAS_OP_T,CUBLAS_OP_N,b.count,a.count,dim,&one,
            b.nextDesc.data(),dim,a.nextDesc.data(),dim,&zero,sim.data(),b.count), "LightGlue similarity");
        dim3 grid((b.count+31)/32,(a.count+31)/32);
        transposeScores<<<grid,dim3(32,8),0,stream>>>(sim.data(),simT.data(),a.count,b.count);
        softmaxStats<<<a.count,threads,0,stream>>>(sim.data(),b.count,a.softmax.data());
        softmaxStats<<<b.count,threads,0,stream>>>(simT.data(),a.count,b.softmax.data());
        bestAssignment<<<a.count,threads,0,stream>>>(sim.data(),b.count,a.softmax.data(),b.softmax.data(),
            a.certainty.data(),b.certainty.data(),a.best.data(),logScore.data());
        bestAssignment<<<b.count,threads,0,stream>>>(simT.data(),a.count,b.softmax.data(),a.softmax.data(),
            b.certainty.data(),a.certainty.data(),b.best.data(),nullptr);
        mutualPairs<<<(a.count+threads-1)/threads,threads,0,stream>>>(a.count,b.count,
            a.best.data(),b.best.data(),logScore.data(),weights.minScore,a.activeOriginal,b.activeOriginal,pairs.data());
        std::vector<int2> found(a.count);
        check(cudaMemcpyAsync(found.data(),pairs.data(),a.count*sizeof(int2),cudaMemcpyDeviceToHost,stream),
              "read LightGlue pair indices");
        check(cudaStreamSynchronize(stream),"finish LightGlue pair");
        std::vector<std::pair<int,int>> result;
        for(auto pair:found) if(pair.y>=0) result.emplace_back(pair.x,pair.y);
        return result;
    }

    std::vector<std::pair<int,int>> match(int first, int second) {
        const auto& left = images.views.at(first);
        const auto& right = images.views.at(second);
        if (!left.count || !right.count) return {};
        a.begin(left); b.begin(right);
        int total=a.count+b.count;
        for(int layer=0;layer<numLayers;++layer) {
            // Layer zero reads shared inputs. All layer outputs and pruning buffers are private.
            const float* descA = layer == 0 ? left.descriptors : a.desc.data();
            const float* descB = layer == 0 ? right.descriptors : b.desc.data();
            execution.lightGlue(layer,a.count,b.count,descA,descB,a.activeEncoding,
                                b.activeEncoding,a.nextDesc.data(),b.nextDesc.data());
            std::swap(a.desc,a.nextDesc); std::swap(b.desc,b.nextDesc);
            Head head=weights.heads[layer];
            if(layer==numLayers-1) return assign(head);
            a.evaluate(head,weights.pruneAbove,weights.minMatch,stats.data(),stream);
            b.evaluate(head,weights.pruneAbove,weights.minMatch,stats.data()+1,stream);
            Count counts[2];
            check(cudaMemcpyAsync(counts,stats.data(),sizeof(counts),cudaMemcpyDeviceToHost,stream),
                  "read LightGlue adaptive depth and width");
            check(cudaStreamSynchronize(stream),"finish LightGlue layer");
            float confident=1.0f-float(counts[0].uncertain+counts[1].uncertain)/total;
            if(confident>weights.depth) return assign(head);
            if (!counts[0].kept || !counts[1].kept) return {};
            a.compact(counts[0].kept,stream); b.compact(counts[1].kept,stream);
        }
        return {};
    }
};

LightGlueWeights::LightGlueWeights(const std::filesystem::path& path) : impl_(new Impl(path)) {}
LightGlueWeights::~LightGlueWeights() = default;
LightGlueImages::LightGlueImages(const std::vector<LearnedFeatures>& features, const LightGlueWeights& w)
    : impl_(new Impl(features,w.impl_->position)) {}
LightGlueImages::~LightGlueImages() = default;
LightGlueMatcher::LightGlueMatcher(Engines& e,const LightGlueWeights& w,const LightGlueImages& images)
    : impl_(new Impl(e,*w.impl_,*images.impl_)) {}
LightGlueMatcher::~LightGlueMatcher() = default;
std::vector<std::pair<int,int>> LightGlueMatcher::match(int a,int b) {
    return impl_->match(a,b);
}
} // namespace erp::trt
