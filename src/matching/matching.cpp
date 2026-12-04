#include "erp/matching.hpp"
#include "lightglue.hpp"
#include "sift_cuda.hpp"
#include "superpoint.hpp"
#include "trt_runtime.hpp"

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

namespace erp {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using IndexPairs = std::vector<std::pair<int, int>>;
using PointPairs = std::vector<std::pair<cv::Point2f, cv::Point2f>>;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

fs::path engineDirectory() {
    if (const auto* configured = std::getenv("ERP_MODEL_DIR")) return fs::path(configured) / "trt";
    const auto bin = fs::canonical("/proc/self/exe").parent_path();
    for (const auto& root : {bin, bin.parent_path()}) {
        const auto engines = root / "models" / "trt";
        if (fs::is_directory(engines)) return engines;
    }
    throw std::runtime_error("TensorRT models/trt directory not found");
}

IndexPairs matchCpuSift(const cv::Mat& a, const cv::Mat& b) {
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> forward;
    std::vector<cv::DMatch> reverse;
    matcher.knnMatch(a, b, forward, 2);
    matcher.match(b, a, reverse);
    IndexPairs pairs;
    for (const auto& row : forward) {
        if (row.size() < 2) continue;
        const auto& best = row[0];
        if (best.distance < 0.8f * row[1].distance && reverse[best.trainIdx].trainIdx == best.queryIdx)
            pairs.emplace_back(best.queryIdx, best.trainIdx);
    }
    return pairs;
}

void appendMatches(PointPairs& output, const std::vector<cv::Point2f>& a,
                   const std::vector<cv::Point2f>& b, const IndexPairs& pairs) {
    output.reserve(output.size() + pairs.size());
    for (const auto& [i, j] : pairs) output.emplace_back(a.at(i), b.at(j));
}

struct SiftFeatures {
    std::vector<cv::Mat> descriptors;
    std::vector<std::vector<cv::Point2f>> points;
};

SiftFeatures detectRootSift(const std::vector<cv::Mat>& images) {
    auto sift = cv::SIFT::create(4000, 3, 0.02);
    SiftFeatures features;
    auto& descriptors = features.descriptors;
    auto& points = features.points;
    descriptors.resize(images.size());
    points.resize(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        cv::Mat gray;
        cv::cvtColor(images[i], gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::KeyPoint> keys;
        sift->detectAndCompute(gray, cv::noArray(), keys, descriptors[i]);
        cv::KeyPoint::convert(keys, points[i]);
        if (keys.empty()) continue;
        for (int r = 0; r < descriptors[i].rows; ++r) {
            auto row = descriptors[i].row(r);
            row /= cv::norm(row, cv::NORM_L1) + 1e-8;
        }
        cv::sqrt(descriptors[i], descriptors[i]);
    }
    return features;
}

void addRootSift(const SiftFeatures& features, bool gpu, Matches& matches) {
    const auto& descriptors = features.descriptors;
    const auto& points = features.points;
    auto device = gpu ? std::make_unique<GpuSiftMatcher>(descriptors) : nullptr;
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        for (int j = i + 1; j < static_cast<int>(points.size()); ++j) {
            if (std::min(points[i].size(), points[j].size()) < 8) continue;
            auto pairs = gpu ? device->match(i, j) : matchCpuSift(descriptors[i], descriptors[j]);
            if (pairs.size() >= 12) appendMatches(matches[{i, j}], points[i], points[j], pairs);
        }
    }
}

void addLearnedMatches(const std::vector<cv::Mat>& images, Matches& matches,
                       std::map<std::string, double>& timing) {
    auto start = Clock::now();
    const auto directory = engineDirectory();
    trt::Engines engines(directory);
    trt::LightGlueWeights weights(directory);
    timing["model_load"] = elapsed(start);
    start = Clock::now();
    std::vector<trt::LearnedFeatures> features;
    {
        trt::Execution detector(engines);
        features = trt::detectSuperPoint(images, detector);
    }
    timing["superpoint"] = elapsed(start);
    start = Clock::now();
    IndexPairs pairs;
    for (int i = 0; i < static_cast<int>(features.size()); ++i)
        for (int j = i + 1; j < static_cast<int>(features.size()); ++j)
            if (std::min(features[i].points.size(), features[j].points.size()) >= 8) pairs.emplace_back(i, j);

    const trt::LightGlueImages prepared(features, weights);
    std::vector<IndexPairs> results(pairs.size());
    std::atomic<size_t> next{0};
    auto matchPairs = [&] {
        trt::LightGlueMatcher matcher(engines, weights, prepared);
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= pairs.size()) return;
            const auto [i, j] = pairs[k];
            results[k] = matcher.match(i, j);
        }
    };
    std::vector<std::future<void>> tasks;
    const size_t workers = std::min<size_t>(3, pairs.size());
    for (size_t k = 0; k < workers; ++k) tasks.push_back(std::async(std::launch::async, matchPairs));
    for (auto& task : tasks) task.get();
    for (size_t k = 0; k < pairs.size(); ++k) {
        if (results[k].size() < 12) continue;
        const auto [i, j] = pairs[k];
        appendMatches(matches[pairs[k]], features[i].points, features[j].points, results[k]);
    }
    timing["lightglue"] = elapsed(start);
}
}  // namespace

Matches matchImages(const std::vector<cv::Mat>& images, const std::string& matcher, bool useGpu,
                    std::map<std::string, double>& timing) {
    if (matcher != "sift" && matcher != "hybrid" && matcher != "lightglue")
        throw std::invalid_argument("unknown matcher: " + matcher);
    if (!useGpu && matcher != "sift") throw std::invalid_argument("TensorRT requires CUDA");
    Matches matches;
    if (matcher == "lightglue") {
        addLearnedMatches(images, matches, timing);
    } else if (matcher == "sift") {
        const auto start = Clock::now();
        addRootSift(detectRootSift(images), useGpu, matches);
        timing["rootsift"] = elapsed(start);
    } else {
        // SIFT detection only needs the CPU. Keep the two GPU matchers sequential.
        double detectionSeconds = 0.;
        auto pending = std::async(std::launch::async, [&] {
            const auto start = Clock::now();
            auto features = detectRootSift(images);
            detectionSeconds = elapsed(start);
            return features;
        });
        Matches learned;
        addLearnedMatches(images, learned, timing);
        const auto features = pending.get();
        const auto start = Clock::now();
        addRootSift(features, useGpu, matches);
        timing["rootsift"] = detectionSeconds + elapsed(start);
        // The geometry solver sees SIFT correspondences first, as in the serial pipeline.
        for (auto& [pair, correspondences] : learned) {
            auto& combined = matches[pair];
            combined.insert(combined.end(), correspondences.begin(), correspondences.end());
        }
    }
    return matches;
}
}  // namespace erp
