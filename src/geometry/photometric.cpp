#include "erp/geometry.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace erp {
namespace {
using Rotation = cv::Matx33d;
struct Image {
    cv::Mat1f gray, logIntensity, smooth, dx, dy;
};
struct Observation {
    int ray;
    float value;
    cv::Vec4f jacobian;
};

std::vector<cv::Vec3f> sphereSamples(int n) {
    // Fibonacci sampling gives overlaps near the poles the same angular density as the equator.
    std::vector<cv::Vec3f> rays(n);
    const double golden = CV_PI * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < n; ++i) {
        const double y = (i + .5) * 2.0 / n - 1.0, radius = std::sqrt(1.0 - y * y);
        rays[i] = cv::Vec3f(std::sin(golden * i) * radius, y, std::cos(golden * i) * radius);
    }
    return rays;
}

float interpolate(const cv::Mat1f &im, int x, int y, float fx, float fy) {
    const float *a = im.ptr<float>(y) + x, *b = im.ptr<float>(y + 1) + x;
    return (1 - fy) * (a[0] + fx * (a[1] - a[0])) + fy * (b[0] + fx * (b[1] - b[0]));
}

std::vector<Observation> observe(const Image &im, const Rotation &rotation,
                                 const std::vector<cv::Vec3f> &rays, float f, float gain) {
    const cv::Matx33f inverse = rotation.t();
    const float cx = (im.gray.cols - 1) * .5f, cy = (im.gray.rows - 1) * .5f;
    std::vector<Observation> seen;
    seen.reserve(rays.size() / 6);
    for (int id = 0; id < int(rays.size()); ++id) {
        const auto p = inverse * rays[id];
        if (p[2] < .4f || std::abs(p[0]) * f >= (cx - 6) * p[2] || std::abs(p[1]) * f >= (cy - 6) * p[2])
            continue;
        float u = p[0] / p[2], v = p[1] / p[2], x = f * u + cx, y = cy - f * v;
        int ix = int(x), iy = int(y);
        x -= ix;
        y -= iy;
        const float raw = interpolate(im.gray, ix, iy, x, y);
        if (raw <= 12 || raw >= 245)
            continue;
        const float dx = f * interpolate(im.dx, ix, iy, x, y), dy = -f * interpolate(im.dy, ix, iy, x, y);
        seen.push_back(
            {id,
             interpolate(im.smooth, ix, iy, x, y) - gain,
             {dx * u * v + dy * (1 + v * v), -dx * (1 + u * u) - dy * u * v, dx * v - dy * u, -1}});
    }
    return seen;
}

// One relative photometric measurement constrains three camera angles and one log exposure per view.
void addPair(const std::vector<Observation> &a, const std::vector<Observation> &b, int i, int j,
             double robust, cv::Mat1d &H, cv::Mat1d &rhs) {
    size_t l = 0, r = 0;
    while (l < a.size() && r < b.size()) {
        if (a[l].ray < b[r].ray) {
            ++l;
            continue;
        }
        if (b[r].ray < a[l].ray) {
            ++r;
            continue;
        }
        const auto &p = a[l++], &q = b[r++];
        const double error = p.value - q.value,
                     weight = std::min(1., robust / std::max(1.e-8, std::abs(error)));
        for (int k = 0; k < 4; ++k) {
            const double left = weight * p.jacobian[k], right = -weight * q.jacobian[k];
            rhs(4 * i + k) -= left * error;
            rhs(4 * j + k) -= right * error;
            for (int v = 0; v < 4; ++v) {
                H(4 * i + k, 4 * i + v) += left * p.jacobian[v];
                H(4 * j + k, 4 * j + v) -= right * q.jacobian[v];
                H(4 * i + k, 4 * j + v) -= left * q.jacobian[v];
                H(4 * j + v, 4 * i + k) -= left * q.jacobian[v];
            }
        }
    }
}
} // namespace

void refinePhotometric(const std::vector<cv::Mat> &images, const Solution &registered,
                       std::map<int, cv::Matx33d> &poses) {
    const int n = poses.size();
    if (n < 2 || registered.poses.empty())
        return;
    std::vector<int> ids;
    std::vector<Rotation> rot;
    for (const auto &[i, r] : poses) {
        ids.push_back(i);
        rot.push_back(r);
    }
    const auto original = rot;
    const auto rays = sphereSamples(80000);
    const auto size = images.at(ids.front()).size();
    const double cx = (size.width - 1) * .5, cy = (size.height - 1) * .5;
    const double f = size.width / (2 * std::tan(registered.hfov * CV_PI / 360));
    cv::Mat1f shading(size);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            const double u = x / cx - 1, v = (y / cy - 1) * size.height / size.width;
            shading(y, x) = 1 - .18 * (u * u + v * v);
        }
    std::vector<Image> data(n);
    std::vector<double> gain(n, 0.);
    cv::parallel_for_(cv::Range(0, n), [&](const cv::Range &range) {
        for (int i = range.start; i < range.end; ++i) {
            cv::Mat gray;
            cv::cvtColor(images.at(ids[i]), gray, cv::COLOR_BGR2GRAY);
            gray.convertTo(data[i].gray, CV_32F);
            cv::log(cv::max(data[i].gray / shading, 3.), data[i].logIntensity);
        }
    });
    // Texture-poor views placed from the capture plan can start several degrees away.
    const bool hasUnregistered = poses.size() != registered.poses.size();
    const std::vector<std::pair<double, int>> scales =
        hasUnregistered ? std::vector<std::pair<double, int>>{{12., 8}, {5., 6}, {2., 4}, {.9, 4}}
                        : std::vector<std::pair<double, int>>{{3., 3}, {1.3, 3}, {.75, 2}};
    for (const auto &[sigma, iterations] : scales) {
        cv::parallel_for_(cv::Range(0, n), [&](const cv::Range &range) {
            for (int i = range.start; i < range.end; ++i) {
                auto &d = data[i];
                cv::GaussianBlur(d.logIntensity, d.smooth, {}, sigma);
                cv::Sobel(d.smooth, d.dx, CV_32F, 1, 0, 3, .125);
                cv::Sobel(d.smooth, d.dy, CV_32F, 0, 1, 3, .125);
            }
        });
        for (int iter = 0; iter < iterations; ++iter) {
            std::vector<std::vector<Observation>> obs(n);
            cv::parallel_for_(cv::Range(0, n), [&](const cv::Range &range) {
                for (int i = range.start; i < range.end; ++i)
                    obs[i] = observe(data[i], rot[i], rays, f, gain[i]);
            });
            cv::Mat1d H = cv::Mat1d::eye(n * 4, n * 4) * 1.e-5, rhs(n * 4, 1, 0.), gauge(4, 4 * n, 0.);
            for (int i = 0; i < n; ++i) {
                // Anchor the global orientation to cameras with feature-based registration.
                if (registered.poses.count(ids[i]))
                    for (int k = 0; k < 3; ++k)
                        for (int v = 0; v < 3; ++v)
                            gauge(k, 4 * i + v) = 1000 * rot[i](k, v);
                gauge(3, 4 * i + 3) = 300;
                for (int j = 0; j < i; ++j)
                    if (rot[i].col(2).dot(rot[j].col(2)) > .1)
                        addPair(obs[i], obs[j], i, j, sigma > 1 ? .025 : .017, H, rhs);
            }
            H += gauge.t() * gauge;
            cv::Mat1d step;
            if (!cv::solve(H, rhs, step, cv::DECOMP_CHOLESKY) || !cv::checkRange(step))
                return;
            for (int i = 0; i < n; ++i) {
                cv::Vec3d omega(step(4 * i), step(4 * i + 1), step(4 * i + 2));
                Rotation update;
                cv::Rodrigues(omega * std::min(1., .04 / std::max(1.e-10, cv::norm(omega))), update);
                rot[i] = rot[i] * update;
                gain[i] += std::clamp(step(4 * i + 3), -.12, .12);
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        cv::Vec3d change;
        cv::Rodrigues(original[i].t() * rot[i], change);
        const double limit = registered.poses.count(ids[i]) ? .35 : 14.;
        if (cv::norm(change) < limit * CV_PI / 180)
            poses[ids[i]] = rot[i];
    }
}
} // namespace erp
