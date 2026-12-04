#include "cli.hpp"
#include "erp/geometry.hpp"
#include "erp/matching.hpp"
#include "erp/render.hpp"
#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace erp;
using Clock = std::chrono::steady_clock;

namespace {
struct LoadedImages {
    std::vector<fs::path> paths;
    std::vector<cv::Mat> images;
};

LoadedImages loadImages(const fs::path& directory) {
    LoadedImages result;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".jpg")
            result.paths.push_back(entry.path());
    }
    std::sort(result.paths.begin(), result.paths.end());
    if (result.paths.empty() || result.paths.size() > slotPoses().size())
        throw std::runtime_error("입력 JPG 개수가 유효하지 않습니다");

    for (const auto& path : result.paths) {
        cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (image.empty() || (!result.images.empty() && result.images.front().size() != image.size()))
            throw std::runtime_error("입력 이미지 형식 또는 크기 오류: " + path.filename().string());
        result.images.push_back(std::move(image));
    }
    return result;
}

void writeDiagnostics(const fs::path& path, const std::vector<fs::path>& paths,
                      const Solution& solution, const std::map<int, cv::Matx33d>& allPoses,
                      size_t placed, const std::map<std::string, double>& timing, double totalSeconds) {
    std::ostringstream out;
    out << std::setprecision(10) << "{\"registered\":" << solution.poses.size()
        << ",\"placed\":" << placed
        << ",\"hfov_est\":" << solution.hfov << ",\"assignment\":{";
    bool first = true;
    for (const auto& [i, slot] : solution.slots) {
        if (!first) out << ',';
        out << jsonString(paths.at(i).filename().string()) << ':' << slot;
        first = false;
    }
    out << "},\"poses\":{";
    first = true;
    for (const auto& [i, R] : allPoses) {
        if (!first) out << ',';
        out << jsonString(paths.at(i).filename().string()) << ":[";
        for (int row = 0; row < 3; ++row) {
            if (row) out << ',';
            out << '[' << R(row, 0) << ',' << R(row, 1) << ',' << R(row, 2) << ']';
        }
        out << ']';
        first = false;
    }
    out << "},\"timing\":{";
    first = true;
    for (const auto& [stage, seconds] : timing) {
        if (!first) out << ',';
        out << jsonString(stage) << ':' << seconds;
        first = false;
    }
    out << "},\"total_sec\":" << totalSeconds << '}';
    saveText(path, out.str());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const fs::path input = argv[1], staging = argv[2];
    const std::string matcher = argv[3];
    const bool gpu = std::string(argv[4]) == "cuda", place = std::string(argv[5]) == "place";
    try {
        if (gpu && (fault("nocuda") || cudaFree(nullptr) != cudaSuccess)) {
            std::cerr << "CUDA 초기화 실패\n";
            return 3;
        }
        if (fault("all_exc") || fault(matcher + "_exc")) throw std::runtime_error("주입된 예외");
        if (fault(matcher + "_hang")) std::this_thread::sleep_for(std::chrono::hours(1));
        auto start = Clock::now(), last = start;
        std::map<std::string,double> timing;
        auto tick = [&](const std::string& name) {
            auto now = Clock::now();
            timing[name] = std::chrono::duration<double>(now-last).count();
            last = now;
        };
        const auto [paths, images] = loadImages(input);
        tick("load");
        Solution solution{};
        std::map<int,cv::Matx33d> allPoses;
        if (matcher == "nominal") {
            solution.hfov = 74.;
            auto nominal = slotPoses();
            for (size_t i=0; i<paths.size(); ++i) allPoses.emplace(i, nominal[i]);
        } else {
            auto matches = matchImages(images, matcher, gpu, timing);
            tick("matching");
            double minRatio = matcher == "hybrid" ? .3 : matcher == "lightglue" ? .5 : 0.;
            solution = solveGeometry(matches, static_cast<int>(images.size()), images.front().size(), minRatio, gpu);
            if (solution.poses.size() < 4 || !std::isfinite(solution.hfov))
                throw std::runtime_error("포즈 등록 실패");
            tick("geometry");
            allPoses = solution.poses;
            if (place && allPoses.size() < images.size()) {
                auto added = placeMissing(images, solution.poses, solution.slots, solution.hfov, gpu);
                allPoses.insert(added.begin(), added.end());
            }
            tick("place");
            refinePhotometric(images, solution, allPoses);
            tick("photometric");
        }
        std::vector<cv::Mat> views;
        std::vector<cv::Matx33d> rotations;
        for (const auto& [i, R] : allPoses) {
            views.push_back(images.at(i));
            rotations.push_back(R);
        }
        auto pano = renderPanorama(views, rotations, solution.hfov, gpu, matcher != "nominal");
        tick("render");
        if (pano.type() != CV_8UC3 || pano.size() != cv::Size(2048,1024))
            throw std::runtime_error("렌더 출력 규격 오류");
        if (!cv::imwrite((staging / "result.png").string(), pano))
            throw std::runtime_error("PNG 쓰기 실패");
        tick("write");
        const size_t placed = matcher == "nominal" ? 0 : allPoses.size() - solution.poses.size();
        writeDiagnostics(staging / "worker.json", paths, solution, allPoses, placed, timing,
                         std::chrono::duration<double>(last - start).count());
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << matcher << ": " << ex.what() << '\n';
        return 1;
    }
}
