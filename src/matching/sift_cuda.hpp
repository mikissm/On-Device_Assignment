#pragma once

#include <opencv2/core/mat.hpp>
#include <memory>
#include <utility>
#include <vector>

namespace erp {
class GpuDescriptorMatcher {
public:
    GpuDescriptorMatcher(const std::vector<cv::Mat>& descriptors, int dimensions, float ratio);
    ~GpuDescriptorMatcher();
    std::vector<std::pair<int, int>> match(int imageA, int imageB);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
