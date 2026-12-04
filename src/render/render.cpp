#include "render_internal.hpp"
#include <algorithm>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace erp::detail {
DirectionAxes::DirectionAxes(int width) : longitude(width), latitude(width / 2) {
    for (int x = 0; x < width; ++x) {
        const double lon = ((x + 0.5) / width - 0.5) * 2 * CV_PI;
        longitude[x] = {float(std::sin(lon)), float(std::cos(lon))};
    }
    const int height = width / 2;
    for (int y = 0; y < height; ++y) {
        const double lat = (0.5 - (y + 0.5) / height) * CV_PI;
        latitude[y] = {float(std::sin(lat)), float(std::cos(lat))};
    }
}

std::vector<Direction> directions(int width) {
    const DirectionAxes axes(width);
    std::vector<Direction> dirs(width * (width / 2));
    for (int y = 0; y < width / 2; ++y) {
        const auto lat = axes.latitude[y];
        for (int x = 0; x < width; ++x) {
            const auto lon = axes.longitude[x];
            dirs[y * width + x] = {lat.cosine * lon.sine, lat.sine, lat.cosine * lon.cosine};
        }
    }
    return dirs;
}

Camera camera(const cv::Matx33d &rotation) {
    Camera c;
    std::copy(rotation.val, rotation.val + 9, c.r);
    return c;
}

Intrinsics intrinsics(cv::Size size, double hfov) {
    if (size.width < 2 || size.height < 2 || !(hfov > 0 && hfov < 180))
        throw std::invalid_argument("invalid pinhole intrinsics");
    return {size.width, size.height, static_cast<float>(size.width / (2 * std::tan(hfov * CV_PI / 360))),
            (size.width - 1) * 0.5f, (size.height - 1) * 0.5f};
}

std::vector<float> vignetteScale(const Intrinsics &k) {
    std::vector<float> vig(k.w * k.h);
    for (int y = 0; y < k.h; ++y) {
        float v = (y / k.cy - 1.f) * k.h / k.w;
        for (int x = 0; x < k.w; ++x) {
            float u = x / k.cx - 1.f;
            vig[y * k.w + x] = 1.f / (255.f * (1.f - 0.18f * (u * u + v * v)));
        }
    }
    return vig;
}

std::vector<Color> fitGains(const std::vector<Overlap> &stats, int n) {
    std::vector<Color> gains(n, {1, 1, 1});
    constexpr int minSamples = 32;
    const int edges =
        std::count_if(stats.begin(), stats.end(), [](const auto &s) { return s.count >= minSamples; });
    if (!edges)
        return gains;
    cv::Mat1d design(edges + 1, n, 0.0), rhs(edges + 1, 3, 0.0);
    int row = 0, p = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j, ++p) {
            const auto &s = stats[p];
            if (s.count < minSamples)
                continue;
            // Narrow overlaps still constrain exposure; cap the leverage of large pairs.
            const double weight = std::sqrt(std::min(s.count, 1500.f) / 100.f);
            design(row, i) = weight;
            design(row, j) = -weight;
            rhs(row, 0) = weight * std::log(s.b1 / s.b2);
            rhs(row, 1) = weight * std::log(s.g1 / s.g2);
            rhs(row, 2) = weight * std::log(s.r1 / s.r2);
            ++row;
        }
    design.row(row).setTo(10);
    cv::Mat1d pinv;
    cv::invert(design, pinv, cv::DECOMP_SVD);
    cv::Mat1d sol = pinv * rhs;
    for (int i = 0; i < n; ++i)
        gains[i] = {float(std::exp(sol(i, 0))), float(std::exp(sol(i, 1))), float(std::exp(sol(i, 2)))};
    return gains;
}

static std::vector<Color> cpuGains(const std::vector<cv::Mat> &images, const std::vector<Camera> &cams,
                                   Intrinsics k, const std::vector<float> &vig) {
    const auto dirs = directions(512);
    int n = images.size(), pixels = dirs.size();
    std::vector<std::vector<Color>> vals(n, std::vector<Color>(pixels, {-1, -1, -1}));
    cv::parallel_for_(cv::Range(0, n), [&](const auto &range) {
        for (int i = range.start; i < range.end; ++i)
            for (int p = 0; p < pixels; ++p) {
                float x, y;
                if (project(dirs[p], cams[i], k, x, y) && edgeWeight(x, y, k) > 0.03f) {
                    Color v = sample(images[i].data, vig.data(), k, x, y);
                    if (inExposureRange(v, vignetteAt(vig.data(), k, x, y)))
                        vals[i][p] = v;
                }
            }
    });
    std::vector<Overlap> stats(n * (n - 1) / 2);
    cv::parallel_for_(cv::Range(0, n), [&](const auto &range) {
        for (int i = range.start; i < range.end; ++i)
            for (int j = i + 1; j < n; ++j) {
                auto &s = stats[i * (2 * n - i - 1) / 2 + j - i - 1];
                for (int p = 0; p < pixels; ++p) {
                    Color a = vals[i][p], b = vals[j][p];
                    if (a.b < 0 || b.b < 0)
                        continue;
                    ++s.count;
                    s.b1 += a.b;
                    s.g1 += a.g;
                    s.r1 += a.r;
                    s.b2 += b.b;
                    s.g2 += b.g;
                    s.r2 += b.r;
                }
            }
    });
    return fitGains(stats, n);
}

cv::Mat render(const std::vector<cv::Mat> &input, const std::vector<cv::Matx33d> &poses, double hfov,
               int width, float power, bool gpu, bool correctGains, cv::Mat *weights, std::vector<Color> *finalGains,
               WeightMap weightMap) {
    if (input.empty() || input.size() != poses.size())
        throw std::invalid_argument("render requires one pose per image");
    Intrinsics k = intrinsics(input.front().size(), hfov);
    std::vector<cv::Mat> images;
    std::vector<Camera> cams;
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i].type() != CV_8UC3 || input[i].size() != input.front().size())
            throw std::invalid_argument("render expects same-sized BGR images");
        images.push_back(input[i].isContinuous() ? input[i] : input[i].clone());
        cams.push_back(camera(poses[i]));
    }
    if (gpu)
        return renderCuda(images, cams, k, width, power, correctGains, weights, finalGains, weightMap);
    auto dirs = directions(width);
    auto vig = vignetteScale(k);
    auto gains =
        correctGains ? cpuGains(images, cams, k, vig) : std::vector<Color>(images.size(), {1, 1, 1});
    if (finalGains) { calibrateWhite(images, vig, gains); *finalGains = gains; }
    cv::Mat out(width / 2, width, finalGains ? CV_32FC3 : CV_8UC3);
    if (weights)
        weights->create(out.size(), CV_32F);
    cv::parallel_for_(cv::Range(0, out.rows), [&](const auto &range) {
        for (int y = range.start; y < range.end; ++y)
            for (int x = 0; x < width; ++x) {
                int p = y * width + x;
                BlendSum acc;
                float sum = 0;
                for (size_t i = 0; i < cams.size(); ++i) {
                    float u, v;
                    if (!project(dirs[p], cams[i], k, u, v))
                        continue;
                    float w = std::pow(edgeWeight(u, v, k), power) + 1.e-4f;
                    Color c = sample(images[i].data, vig.data(), k, u, v);
                    acc.add(c, gains[i], w, vignetteAt(vig.data(), k, u, v), correctGains,
                            weights && weightMap == WeightMap::NoisePrecision);
                    sum += w;
                }
                if (finalGains) {
                    auto channel=[](float value,float w){ return w > 1.e-8f ? 255.f*value/w : 0.f; };
                    out.ptr<cv::Vec3f>(y)[x] = {channel(acc.value.b,acc.weight.b),channel(acc.value.g,acc.weight.g),
                                                channel(acc.value.r,acc.weight.r)};
                } else out.ptr<cv::Vec3b>(y)[x] = {encodeByte(acc.value.b, acc.weight.b), encodeByte(acc.value.g, acc.weight.g),
                                            encodeByte(acc.value.r, acc.weight.r)};
                if (weights)
                    weights->ptr<float>(y)[x] = weightMap == WeightMap::NoisePrecision ? acc.noisePrecision() : sum;
            }
    });
    return out;
}
} // namespace erp::detail

namespace erp {
namespace {
// Suppress sub-grey-level noise in flat regions without smoothing local texture.
// Longitude wraps, so both filtering stages see the opposite edge of the panorama.
void denoiseFlatRegions(cv::Mat &pano, const cv::Mat &precision) {
    constexpr int pad = 7;  // Gaussian radius 3 followed by a radius-4 local mean
    cv::Mat padded, image, luminance, blurred, energy, filtered;
    cv::copyMakeBorder(pano, padded, 0, 0, pad, pad, cv::BORDER_WRAP);
    padded.convertTo(image, CV_32FC3);
    cv::cvtColor(image, luminance, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(luminance, blurred, {7, 7}, 1.1);
    cv::subtract(luminance, blurred, energy);
    cv::multiply(energy, energy, energy);
    cv::blur(energy, energy, {9, 9});
    cv::bilateralFilter(image, filtered, 5, 5.5, 1.1);

    constexpr float baseVariance = 1.2f * 1.2f;
    cv::parallel_for_(cv::Range(0, pano.rows), [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto *src = image.ptr<cv::Vec3f>(y) + pad;
            const auto *smooth = filtered.ptr<cv::Vec3f>(y) + pad;
            const float *localVariance = energy.ptr<float>(y) + pad;
            const float *pixelPrecision = precision.ptr<float>(y);
            auto *out = pano.ptr<cv::Vec3f>(y);
            for (int x = 0; x < pano.cols; ++x) {
                // More reliable overlapping views require less smoothing.
                const float relativeVariance = std::clamp(1.22f / std::max(pixelPrecision[x], 0.5f), 0.4f, 2.2f);
                const float noiseVariance = baseVariance * relativeVariance;
                const float fraction = std::clamp((1.22f * noiseVariance - localVariance[x]) /
                                                  (1.08f * noiseVariance), 0.f, 1.f);
                out[x] = src[x] + (smooth[x] - src[x]) * fraction;
            }
        }
    });
}
} // namespace

cv::Mat renderPanorama(const std::vector<cv::Mat> &images, const std::vector<cv::Matx33d> &poses,
                       double hfov, bool useGpu, bool correctGains) {
    const int width = useGpu ? 4096 : 2048;
    std::vector<detail::Color> gains;
    const float featherPower = correctGains ? 0.12f : 0.7f;
    cv::Mat precision;
    cv::Mat out = detail::render(images, poses, hfov, width, featherPower, useGpu, correctGains,
                                 correctGains ? &precision : nullptr, correctGains ? &gains : nullptr,
                                 detail::WeightMap::NoisePrecision);
    if (useGpu)
        cv::resize(out, out, cv::Size(2048, 1024), 0, 0, cv::INTER_AREA);
    if (correctGains) {
        if (precision.size() != out.size())
            cv::resize(precision, precision, out.size(), 0, 0, cv::INTER_AREA);
        denoiseFlatRegions(out, precision);
        detail::restoreHighlights(out, images, poses, hfov, gains);
    }
    return out;
}
} // namespace erp
