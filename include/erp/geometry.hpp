#pragma once

#include <opencv2/core.hpp>
#include <map>
#include <utility>
#include <vector>

namespace erp {
using Matches = std::map<std::pair<int,int>, std::vector<std::pair<cv::Point2f,cv::Point2f>>>;

struct Solution {
    std::map<int, cv::Matx33d> poses;  // Camera to world, indexed by sorted input image number.
    std::map<int,int> slots;
    double hfov = 74.0;
};

std::vector<cv::Matx33d> slotPoses();
Solution solveGeometry(const Matches& matches, int imageCount, cv::Size size, double minRatio, bool useGpu = true);

void refinePhotometric(const std::vector<cv::Mat>& images, const Solution& registered,
                       std::map<int, cv::Matx33d>& poses);

// Minimum-cost one-to-one assignment. Unassigned rows have index -1.
std::vector<int> assignMinimumCost(const std::vector<std::vector<double>>& costs);
}
