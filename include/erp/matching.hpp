#pragma once

#include "erp/geometry.hpp"
#include <string>
#include <vector>

namespace erp {
Matches matchImages(const std::vector<cv::Mat>& images,
                    const std::string& matcher, bool useGpu,
                    std::map<std::string, double>& timing);
}
