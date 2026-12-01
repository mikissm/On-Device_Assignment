#pragma once

#include <opencv2/core/mat.hpp>
#include <memory>
#include <utility>
#include <vector>

namespace erp {
class GpuSiftMatcher {
public:
    explicit GpuSiftMatcher(const std::vector<cv::Mat>& descriptors);
    ~GpuSiftMatcher();
    std::vector<std::pair<int, int>> match(int imageA, int imageB);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
