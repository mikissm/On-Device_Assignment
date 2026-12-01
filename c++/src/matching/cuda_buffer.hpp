#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace erp::gpu {
inline void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

template<class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t elements) { reserve(elements); }
    ~Buffer() { if (data_) cudaFree(data_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), capacity_(std::exchange(other.capacity_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(capacity_, other.capacity_);
        return *this;
    }

    // Scratch storage. Growing a buffer discards its prior contents.
    void reserve(std::size_t elements) {
        if (elements <= capacity_) return;
        T* replacement = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&replacement), elements * sizeof(T)), "cudaMalloc");
        if (data_) cudaFree(data_);
        data_ = replacement;
        capacity_ = elements;
    }
    T* data() { return data_; }
    const T* data() const { return data_; }
private:
    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};
}
