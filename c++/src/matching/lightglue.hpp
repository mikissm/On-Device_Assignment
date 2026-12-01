#pragma once

#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace erp::trt {
struct LearnedFeatures;
class Engines;

class LightGlueWeights {
public:
    explicit LightGlueWeights(const std::filesystem::path& engineDirectory);
    ~LightGlueWeights();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class LightGlueMatcher;
};

// Each matcher has its own TensorRT context, stream, cuBLAS handle and work buffers.
class LightGlueMatcher {
public:
    LightGlueMatcher(Engines& engines, const LightGlueWeights& weights);
    ~LightGlueMatcher();
    std::vector<std::pair<int,int>> match(const LearnedFeatures& first, const LearnedFeatures& second);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
