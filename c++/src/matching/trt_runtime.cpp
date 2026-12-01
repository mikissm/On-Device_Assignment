#include "trt_runtime.hpp"
#include "cuda_buffer.hpp"

#include <NvInferRuntime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace erp::trt {
namespace {
using namespace nvinfer1;
namespace fs = std::filesystem;

constexpr int layerCount = 9;
constexpr int superPointIndex = layerCount;
constexpr size_t engineCount = layerCount + 1;

class Logger final : public ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR) std::cerr << "[TensorRT] " << message << '\n';
    }
};

// Restore the previous device even when engines are released from another thread.
class CurrentDevice {
public:
    explicit CurrentDevice(int device) noexcept {
        status_ = cudaGetDevice(&previous_);
        if (status_ == cudaSuccess && previous_ != device) {
            status_ = cudaSetDevice(device);
            changed_ = status_ == cudaSuccess;
        }
    }
    ~CurrentDevice() {
        if (previous_ >= 0 && status_ == cudaSuccess && changed_) cudaSetDevice(previous_);
    }
    void check() const { gpu::check(status_, "select TensorRT device"); }
private:
    int previous_ = -1;
    cudaError_t status_ = cudaSuccess;
    bool changed_ = false;
};

Dims dims(std::initializer_list<int64_t> values) {
    Dims result{};
    result.nbDims = static_cast<int32_t>(values.size());
    std::copy(values.begin(), values.end(), result.d);
    return result;
}

bool equalDims(Dims a, Dims b) {
    return a.nbDims == b.nbDims && a.nbDims >= 0 && std::equal(a.d, a.d + a.nbDims, b.d);
}

struct Binding {
    const char* name;
    TensorIOMode mode;
    Dims shape;
};

const std::array<Binding,3> superPointBindings{{
    {"image", TensorIOMode::kINPUT, dims({1, 1, 768, 1024})},
    {"scores", TensorIOMode::kOUTPUT, dims({1, 65, 96, 128})},
    {"dense", TensorIOMode::kOUTPUT, dims({1, 256, 96, 128})}
}};

const std::array<Binding,6> lightGlueBindings{{
    {"d0", TensorIOMode::kINPUT, dims({1, -1, 256})},
    {"d1", TensorIOMode::kINPUT, dims({1, -1, 256})},
    {"e0", TensorIOMode::kINPUT, dims({2, 1, 1, -1, 64})},
    {"e1", TensorIOMode::kINPUT, dims({2, 1, 1, -1, 64})},
    {"out0", TensorIOMode::kOUTPUT, dims({1, -1, 256})},
    {"out1", TensorIOMode::kOUTPUT, dims({1, -1, 256})}
}};

template<size_t N>
void validateBindings(const ICudaEngine& engine, const std::array<Binding,N>& bindings,
                      DataType type, const fs::path& path) {
    if (engine.getNbIOTensors() != static_cast<int32_t>(N))
        throw std::runtime_error("unexpected TensorRT binding count in " + path.string());
    for (const auto& b : bindings) {
        if (engine.getTensorIOMode(b.name) != b.mode ||
            engine.getTensorLocation(b.name) != TensorLocation::kDEVICE ||
            engine.getTensorFormat(b.name) != TensorFormat::kLINEAR ||
            engine.getTensorDataType(b.name) != type ||
            !equalDims(engine.getTensorShape(b.name), b.shape))
            throw std::runtime_error("unexpected TensorRT binding " + std::string(b.name) + " in " + path.string());
    }
}

std::string filename(int engine) {
    return engine == superPointIndex ? "superpoint.engine" : "lightglue_" + std::to_string(engine) + ".engine";
}

struct Layer {
    std::unique_ptr<IExecutionContext> context;
    size_t scratchSize = 0;
    int n0 = 0, n1 = 0;
};

void bindInput(IExecutionContext& context, const char* name, const void* address) {
    if (!address || reinterpret_cast<uintptr_t>(address) % 256 || !context.setInputTensorAddress(name, address))
        throw std::runtime_error("invalid TensorRT device input for " + std::string(name));
}

void bindOutput(IExecutionContext& context, const char* name, void* address) {
    if (!address || reinterpret_cast<uintptr_t>(address) % 256 || !context.setOutputTensorAddress(name, address))
        throw std::runtime_error("invalid TensorRT device output for " + std::string(name));
}
}  // namespace

struct Engines::Impl {
    explicit Impl(const fs::path& directory) : directory(directory) {
        gpu::check(cudaGetDevice(&device), "get TensorRT device");
        runtime.reset(createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("TensorRT runtime initialization failed");
    }

    ~Impl() {
        CurrentDevice guard(device);
        for (auto& engine : engines) engine.reset();
        runtime.reset();
    }

    std::unique_ptr<IExecutionContext> createContext(int index, cudaStream_t stream) {
        std::lock_guard lock(mutex);
        auto& engine = engines[index];
        if (!engine) {
            const auto path = directory / filename(index);
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            const auto size = file.tellg();
            if (size <= 0) throw std::runtime_error("missing or empty TensorRT engine: " + path.string());
            std::vector<char> bytes(static_cast<size_t>(size));
            file.seekg(0);
            if (!file.read(bytes.data(), size)) throw std::runtime_error("failed to read " + path.string());
            std::unique_ptr<ICudaEngine> loaded(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
            if (!loaded) throw std::runtime_error("TensorRT could not deserialize " + path.string());
            if (index == superPointIndex) validateBindings(*loaded, superPointBindings, DataType::kHALF, path);
            else validateBindings(*loaded, lightGlueBindings, DataType::kFLOAT, path);
            engine = std::move(loaded);
        }
        std::unique_ptr<IExecutionContext> ctx(engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        if (!ctx || !ctx->setOptimizationProfileAsync(0, stream))
            throw std::runtime_error("failed to initialize execution context for " + filename(index));
        return ctx;
    }

    fs::path directory;
    int device = 0;
    Logger logger;
    std::unique_ptr<IRuntime> runtime;
    std::array<std::unique_ptr<ICudaEngine>,engineCount> engines;
    std::mutex mutex;
};

struct Execution::Impl {
    explicit Impl(std::shared_ptr<Engines::Impl> shared) : engines(std::move(shared)) {
        CurrentDevice guard(engines->device);
        guard.check();
        gpu::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create TensorRT stream");
    }

    ~Impl() {
        CurrentDevice guard(engines->device);
        cudaStreamSynchronize(stream);
        for (auto& layer : layers) layer.context.reset();
        scratch = {};
        cudaStreamDestroy(stream);
    }

    Layer& getLayer(int index) {
        auto& layer = layers[index];
        if (!layer.context) layer.context = engines->createContext(index, stream);
        return layer;
    }

    void enqueue(Layer& layer, int index) {
        // All contexts owned by this worker run on one stream. Wait on growth
        // before replacing memory previously used by an asynchronous enqueue.
        if (layer.scratchSize > capacity) {
            gpu::check(cudaStreamSynchronize(stream), "grow TensorRT workspace");
            scratch.reserve(layer.scratchSize);
            capacity = layer.scratchSize;
        }
        layer.context->setDeviceMemoryV2(scratch.data(), capacity);
        if (!layer.context->enqueueV3(stream))
            throw std::runtime_error("TensorRT enqueue failed for " + filename(index));
    }

    std::shared_ptr<Engines::Impl> engines;
    cudaStream_t stream = nullptr;
    gpu::Buffer<uint8_t> scratch;
    size_t capacity = 0;
    std::array<Layer,engineCount> layers;
};

Engines::Engines(const fs::path& directory) : impl_(std::make_shared<Impl>(directory)) {}
Engines::~Engines() = default;
Execution::Execution(Engines& engines) : impl_(std::make_unique<Impl>(engines.impl_)) {}
Execution::~Execution() = default;

cudaStream_t Execution::stream() const { return impl_->stream; }

void Execution::superPoint(const void* grayHalf, void* scoreHalf, void* denseHalf) {
    CurrentDevice guard(impl_->engines->device);
    guard.check();
    auto& layer = impl_->getLayer(superPointIndex);
    auto& context = *layer.context;
    bindInput(context, "image", grayHalf);
    bindOutput(context, "scores", scoreHalf);
    bindOutput(context, "dense", denseHalf);
    if (!layer.n0) {
        if (!context.setInputShape("image", superPointBindings[0].shape) || context.inferShapes(0, nullptr) != 0)
            throw std::runtime_error("invalid SuperPoint input shape");
        layer.scratchSize = context.updateDeviceMemorySizeForShapes();
        layer.n0 = 1;
    }
    impl_->enqueue(layer, superPointIndex);
}

void Execution::lightGlue(int index, int n0, int n1, const float* d0, const float* d1,
                          const float* e0, const float* e1, float* out0, float* out1) {
    if (index < 0 || index >= layerCount || n0 < 1 || n0 > 2048 || n1 < 1 || n1 > 2048)
        throw std::invalid_argument("invalid LightGlue layer or feature count");
    CurrentDevice guard(impl_->engines->device);
    guard.check();
    auto& layer = impl_->getLayer(index);
    auto& context = *layer.context;
    bindInput(context, "d0", d0);
    bindInput(context, "d1", d1);
    bindInput(context, "e0", e0);
    bindInput(context, "e1", e1);
    bindOutput(context, "out0", out0);
    bindOutput(context, "out1", out1);
    if (n0 != layer.n0 || n1 != layer.n1) {
        if (!context.setInputShape("d0", dims({1,n0,256})) ||
            !context.setInputShape("d1", dims({1,n1,256})) ||
            !context.setInputShape("e0", dims({2,1,1,n0,64})) ||
            !context.setInputShape("e1", dims({2,1,1,n1,64})) ||
            context.inferShapes(0, nullptr) != 0 ||
            !equalDims(context.getTensorShape("out0"), dims({1,n0,256})) ||
            !equalDims(context.getTensorShape("out1"), dims({1,n1,256})))
            throw std::runtime_error("invalid LightGlue shapes for " + filename(index));
        layer.scratchSize = context.updateDeviceMemorySizeForShapes();
        layer.n0 = n0;
        layer.n1 = n1;
    }
    impl_->enqueue(layer, index);
}
}  // namespace erp::trt
