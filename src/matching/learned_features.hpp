#pragma once

#include <opencv2/core/types.hpp>
#include <vector>

namespace erp::trt {
struct LearnedFeatures {
    std::vector<cv::Point2f> points;
    std::vector<float> descriptors;  // One row of 256 floats per keypoint.
    cv::Size imageSize;
};
}
