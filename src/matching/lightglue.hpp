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
    friend class LightGlueImages;
};

// Immutable per-image GPU inputs shared by all matching streams for one panorama.
class LightGlueImages {
public:
    LightGlueImages(const std::vector<LearnedFeatures>& features, const LightGlueWeights& weights);
    ~LightGlueImages();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class LightGlueMatcher;
};

// Each matcher has its own TensorRT context, stream, cuBLAS handle and work buffers.
class LightGlueMatcher {
public:
    LightGlueMatcher(Engines& engines, const LightGlueWeights& weights, const LightGlueImages& images);
    ~LightGlueMatcher();
    std::vector<std::pair<int,int>> match(int first, int second);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
