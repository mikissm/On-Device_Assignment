#pragma once
#include "erp/render.hpp"
#include "render_math.hpp"
#include <memory>

namespace erp::detail {
enum class WeightMap { Coverage, NoisePrecision };

struct SinCos {
    float sine, cosine;
};
struct DirectionAxes {
    explicit DirectionAxes(int width);
    std::vector<SinCos> longitude, latitude;
};
std::vector<Direction> directions(int width);
Camera camera(const cv::Matx33d &rotation);
Intrinsics intrinsics(cv::Size size, double hfov);
std::vector<float> vignetteScale(const Intrinsics &k);
std::vector<Color> fitGains(const std::vector<Overlap> &stats, int n);
cv::Mat render(const std::vector<cv::Mat> &images, const std::vector<cv::Matx33d> &poses, double hfov,
               int width, float power, bool gpu, bool gains, cv::Mat *weights, std::vector<Color> *finalGains = nullptr,
               WeightMap weightMap = WeightMap::Coverage);
cv::Mat renderCuda(const std::vector<cv::Mat> &images, const std::vector<Camera> &cameras, Intrinsics k,
                   int width, float power, bool gains, cv::Mat *weights, std::vector<Color> *finalGains = nullptr,
               WeightMap weightMap = WeightMap::Coverage);

void calibrateWhite(const std::vector<cv::Mat> &images, const std::vector<float> &vig, std::vector<Color> &gains);
void restoreHighlights(cv::Mat &pano, const std::vector<cv::Mat> &images, const std::vector<cv::Matx33d> &poses,
                       double hfov, const std::vector<Color> &gains);

struct ReferencePixel {
    Direction dir;
    float intensity;
};
class Similarity {
  public:
    virtual ~Similarity() = default;
    virtual void setPixels(const std::vector<ReferencePixel> &pixels) = 0;
    virtual std::vector<Moments> evaluate(const std::vector<Camera> &cameras) = 0;
};
std::unique_ptr<Similarity> gpuSimilarity(const cv::Mat &gray, Intrinsics k);
} // namespace erp::detail
