#pragma once

#include "learned_features.hpp"
#include <opencv2/core/mat.hpp>

namespace erp::trt {
class Execution;

// Detect up to 2048 features per BGR image using the fixed 1024 × 768 CNN input.
std::vector<LearnedFeatures> detectSuperPoint(const std::vector<cv::Mat> &images, Execution &execution);
} // namespace erp::trt
