#pragma once

#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>

namespace erp::trt {

// Deserializes the engines on first use. Weights are shared by all executions.
class Engines {
public:
    explicit Engines(const std::filesystem::path& engineDirectory);
    ~Engines();
    Engines(const Engines&) = delete;
    Engines& operator=(const Engines&) = delete;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class Execution;
};

// One instance per worker. All inputs and outputs are contiguous device buffers.
// Keep them alive until the queued work on stream() has completed.
class Execution {
public:
    explicit Execution(Engines& engines);
    ~Execution();
    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;

    cudaStream_t stream() const;
    void superPoint(const void* grayHalf, void* scoreHalf, void* denseHalf);
    void lightGlue(int layer, int n0, int n1, const float* d0, const float* d1,
                   const float* e0, const float* e1, float* out0, float* out1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
