#pragma once
#include <opencv2/core.hpp>
#include <map>
#include <vector>

namespace erp {
cv::Mat renderPanorama(const std::vector<cv::Mat> &images, const std::vector<cv::Matx33d> &poses,
                       double hfov, bool useGpu, bool correctGains);
// Returns only the poses added by photometric placement.
std::map<int, cv::Matx33d> placeMissing(const std::vector<cv::Mat> &images,
                                        const std::map<int, cv::Matx33d> &poses,
                                        const std::map<int, int> &slots, double hfov, bool useGpu);
} // namespace erp
