#include "render_internal.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>

namespace erp::detail {
void calibrateWhite(const std::vector<cv::Mat> &images, const std::vector<float> &vig,
                    std::vector<Color> &gains) {
    std::array<std::vector<float>, 3> levels;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto &im = images[i];
        cv::Mat blurred;
        cv::GaussianBlur(im, blurred, {9, 9}, 2.0);
        const float g[] = {gains[i].b, gains[i].g, gains[i].r};
        for (int y = 3; y < im.rows - 3; y += 6) {
            const auto *row = blurred.ptr<cv::Vec3b>(y);
            for (int x = 3; x < im.cols - 3; x += 6)
                for (int c = 0; c < 3; ++c)
                    if (row[x][c] < 246)
                        levels[c].push_back(row[x][c] * vig[y * im.cols + x] / g[c]);
        }
    }
    std::array<float, 3> white{};
    for (int c = 0; c < 3; ++c) {
        auto &v = levels[c];
        if (v.size() < 1000)
            return;
        auto it = v.begin() + size_t(.9997 * (v.size() - 1));
        std::nth_element(v.begin(), it, v.end());
        white[c] = *it;
    }
    // A scene with no bright neutral surface provides no absolute exposure cue.
    const float peak = *std::max_element(white.begin(), white.end());
    if (peak < .94f || peak > 1.12f)
        return;
    for (auto &g : gains) {
        g.b *= std::max(white[0], peak - .012f);
        g.g *= std::max(white[1], peak - .012f);
        g.r *= std::max(white[2], peak - .012f);
    }
}

namespace {
// Continue longitude periodically at every level of the confidence pyramid.
cv::Mat down(const cv::Mat &in) {
    cv::Mat padded, out;
    cv::copyMakeBorder(in, padded, 0, 0, 2, 2, cv::BORDER_WRAP | cv::BORDER_ISOLATED);
    cv::pyrDown(padded, out);
    return out.colRange(1, 1 + (in.cols + 1) / 2).clone();
}
cv::Mat up(const cv::Mat &in, cv::Size size) {
    cv::Mat padded, out;
    cv::copyMakeBorder(in, padded, 0, 0, 1, 1, cv::BORDER_WRAP | cv::BORDER_ISOLATED);
    cv::pyrUp(padded, out);
    return out(cv::Rect(2, 0, size.width, size.height));
}
cv::Mat propagate(const cv::Mat &x, const cv::Mat &confidence) {
    // Normalize by the confidence sum at each scale before interpolating radiance.
    std::vector<cv::Mat> values{x}, weights{confidence};
    while (std::min(values.back().cols, values.back().rows) > 2) {
        const auto weight = down(weights.back());
        cv::Mat numerator = down(values.back().mul(weights.back())), mean;
        cv::divide(numerator, cv::max(weight, 1.e-6), mean);
        weights.push_back(weight);
        values.push_back(mean);
    }
    cv::Mat filled = values.back();
    for (int i = int(values.size()) - 2; i >= 0; --i) {
        cv::Mat parent = up(filled, values[i].size());
        filled = parent + (values[i] - parent).mul(weights[i]);
    }
    return filled;
}

struct MissingChannel {
    int y, x, channel;
    float weight;
};

void correctCensoredColor(cv::Mat &filled, const cv::Mat &confidence) {
    cv::Mat guide;
    cv::min(filled, 255., guide);
    cv::max(guide, 0., guide);
    constexpr int first = 178, step = 8, bands = 10;
    std::array<std::vector<MissingChannel>, bands> holes;
    std::array<double, bands> mass{};
    bool anyMissing = false;
    for (int y = 0; y < guide.rows; ++y) {
        const auto *color = guide.ptr<cv::Vec3f>(y);
        const auto *observed = confidence.ptr<cv::Vec3f>(y);
        for (int x = 0; x < guide.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float missing = 1.f - observed[x][c];
                if (missing <= 0.f)
                    continue;
                anyMissing = true;
                if (color[x][c] <= first - step)
                    continue;
                // Interpolate predictions from the two nearest brightness bands.
                const float level = (color[x][c] - first) / step;
                const int lower = static_cast<int>(std::floor(level));
                for (int band = std::max(0, lower); band <= std::min(bands - 1, lower + 1); ++band) {
                    const float weight = missing * (1.f - std::abs(level - band));
                    if (weight > 0.f) {
                        holes[band].push_back({y, x, c, weight});
                        mass[band] += weight;
                    }
                }
            }
        }
    }
    if (!anyMissing) {
        filled = guide;
        return;
    }

    // Average reliable samples before dividing to avoid mixing clipped colors into the donors.
    const cv::Mat observed = down(confidence);
    cv::Mat donors;
    cv::divide(down(guide.mul(confidence)), cv::max(observed, 1.e-6), donors);
    cv::Mat out = guide.clone();
    for (int band = 0; band < bands; ++band) {
        if (mass[band] < 1.)
            continue;
        const float low = first + band * step;
        cv::Mat select = (donors - cv::Scalar::all(low - 7.f)) / 8.f;
        cv::min(select, 1., select);
        cv::max(select, 0., select);
        const cv::Mat estimate = propagate(donors, select.mul(observed));
        // Read the half-resolution estimate only where the full-resolution channel is missing.
        for (const auto &pixel : holes[band]) {
            const int y = pixel.y / 2, x = pixel.x / 2, c = pixel.channel;
            const int nextX = (x + 1) % estimate.cols;
            const auto *row = estimate.ptr<cv::Vec3f>(y);
            const auto *next = estimate.ptr<cv::Vec3f>(std::min(y + 1, estimate.rows - 1));
            const float fx = (pixel.x % 2) * .5f, fy = (pixel.y % 2) * .5f;
            const float top = row[x][c] + fx * (row[nextX][c] - row[x][c]);
            const float bottom = next[x][c] + fx * (next[nextX][c] - next[x][c]);
            const float predicted = top + fy * (bottom - top);
            const float raw = guide.at<cv::Vec3f>(pixel.y, pixel.x)[c];
            out.at<cv::Vec3f>(pixel.y, pixel.x)[c] += pixel.weight * std::max(-1.f, predicted - raw);
        }
    }

    // Reliable channels at the same pixel retain fine luminance detail even if a sibling clipped.
    cv::Mat padded, blurred;
    cv::copyMakeBorder(guide, padded, 0, 0, 5, 5, cv::BORDER_WRAP);
    cv::GaussianBlur(padded, blurred, {11, 11}, 2.2);
    for (int y = 0; y < guide.rows; ++y) {
        const auto *src = guide.ptr<cv::Vec3f>(y);
        const auto *smooth = blurred.ptr<cv::Vec3f>(y) + 5;
        const auto *reliable = confidence.ptr<cv::Vec3f>(y);
        auto *dst = out.ptr<cv::Vec3f>(y);
        for (int x = 0; x < guide.cols; ++x) {
            const cv::Vec3f detail = src[x] - smooth[x];
            const float weight = reliable[x][0] + reliable[x][1] + reliable[x][2];
            if (weight < .25f || weight == 3.f)
                continue;
            const float common = std::clamp(detail.dot(reliable[x]) / weight, -4.f, 4.f);
            for (int c = 0; c < 3; ++c)
                dst[x][c] += .65f * common * (1.f - reliable[x][c]);
        }
    }
    filled = out;
}
} // namespace

void restoreHighlights(cv::Mat &pano, const std::vector<cv::Mat> &images,
                       const std::vector<cv::Matx33d> &poses, double hfov,
                       const std::vector<Color> &gains) {
    const auto k = intrinsics(images.front().size(), hfov);
    const auto vig = vignetteScale(k);
    const auto dirs = directions(pano.cols);
    std::vector<cv::Mat> packed;
    for (const auto &im : images)
        packed.push_back(im.isContinuous() ? im : im.clone());
    std::vector<Camera> cams;
    float highGain = 1.f;
    for (size_t i = 0; i < poses.size(); ++i) {
        cams.push_back(camera(poses[i]));
        highGain = std::max({highGain, gains[i].b, gains[i].g, gains[i].r});
    }
    const float minLevel = 240.f / highGain - 2.f;
    cv::Mat confidence(pano.size(), CV_32FC3, cv::Scalar::all(1));
    cv::Mat floor(pano.size(), CV_32FC3, cv::Scalar::all(0));
    cv::parallel_for_(cv::Range(0, pano.rows), [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto *pixels = pano.ptr<cv::Vec3f>(y);
            auto *strength = confidence.ptr<cv::Vec3f>(y), *bound = floor.ptr<cv::Vec3f>(y);
            for (int x = 0; x < pano.cols; ++x) {
                const auto p = pixels[x];
                if (std::max({p[0], p[1], p[2]}) < minLevel)
                    continue;
                cv::Vec3f best(0, 0, 0), lower(0, 0, 0);
                bool covered = false;
                for (size_t i = 0; i < cams.size(); ++i) {
                    float u, v;
                    if (!project(dirs[y * pano.cols + x], cams[i], k, u, v))
                        continue;
                    covered = true;
                    const float edge = std::min(1.f, edgeWeight(u, v, k) / .02f);
                    const auto pixel = sample(packed[i].ptr(), vig.data(), k, u, v);
                    const float inv = vignetteAt(vig.data(), k, u, v);
                    const float raw[] = {pixel.b / inv, pixel.g / inv, pixel.r / inv};
                    const float g[] = {gains[i].b, gains[i].g, gains[i].r};
                    for (int c = 0; c < 3; ++c) {
                        best[c] = std::max(best[c], edge * std::clamp((251.f - raw[c]) / 8.f, 0.f, 1.f));
                        if (raw[c] >= 248.f)
                            lower[c] = std::max(lower[c], (raw[c] - 3.f) * inv * 255.f / g[c]);
                    }
                }
                if (covered) {
                    strength[x] = best;
                    bound[x] = lower;
                }
            }
        }
    });
    const cv::Mat &x = pano;
    cv::Mat filled = propagate(x, confidence);
    // Saturated sensor values are lower bounds only in the unreliable channels.
    cv::Mat raised;
    cv::max(filled, floor, raised);
    filled += (raised - filled).mul(cv::Scalar::all(1) - confidence);
    correctCensoredColor(filled, confidence);
    filled.convertTo(pano, CV_8UC3);
}
} // namespace erp::detail
