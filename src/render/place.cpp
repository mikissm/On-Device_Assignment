#include "render_internal.hpp"
#include "erp/geometry.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>

namespace erp {
namespace {
using namespace detail;
using Rotation = cv::Matx33d;
using Params = cv::Vec3d;
constexpr double rad = CV_PI / 180;

cv::Mat small(const cv::Mat &original) {
    cv::Mat resized;
    cv::resize(original, resized, cv::Size(original.cols / 3, original.rows / 3), 0, 0, cv::INTER_AREA);
    return resized;
}

cv::Mat grayFloat(const cv::Mat &image) {
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F, 1. / 255.);
    return gray;
}

std::vector<ReferencePixel> reference(const std::vector<cv::Mat> &images,
                                      const std::map<int, Rotation> &poses, double hfov, bool gpu) {
    std::vector<cv::Mat> inputs;
    std::vector<Rotation> rotations;
    for (const auto &[i, r] : poses) {
        inputs.push_back(small(images.at(i)));
        rotations.push_back(r);
    }
    cv::Mat weights;
    auto pano = render(inputs, rotations, hfov, 1024, 2.f, gpu, false, &weights);
    auto gray = grayFloat(pano);
    cv::Mat mask, mask8;
    cv::compare(weights, 0.05, mask8, cv::CMP_GT);
    mask8.convertTo(mask, CV_32F, 1. / 255.);
    cv::Mat num, den;
    cv::GaussianBlur(gray.mul(mask), num, {}, 14.0);
    cv::GaussianBlur(mask, den, {}, 14.0);
    cv::max(den, 1.e-3, den);
    cv::Mat contrast = (gray - num / den).mul(mask);
    auto dirs = directions(1024);
    std::vector<ReferencePixel> pixels;
    pixels.reserve(contrast.total());
    for (size_t i = 0; i < contrast.total(); ++i)
        if (mask8.data[i])
            pixels.push_back({dirs[i], contrast.ptr<float>()[i]});
    return pixels;
}

cv::Mat preprocess(const cv::Mat &source, double hfov) {
    auto g = grayFloat(small(source));
    auto scale = vignetteScale(intrinsics(g.size(), hfov));
    for (size_t i = 0; i < g.total(); ++i)
        g.ptr<float>()[i] *= 255.f * scale[i];
    cv::GaussianBlur(g, g, {}, 1.0);
    cv::Mat blur;
    cv::GaussianBlur(g, blur, {}, 19.0);
    return g - blur;
}

class CpuSimilarity final : public Similarity {
  public:
    CpuSimilarity(cv::Mat image, Intrinsics pinhole) : gray(std::move(image)), k(pinhole) {}
    void setPixels(const std::vector<ReferencePixel> &pixels) override { data = pixels; }
    std::vector<Moments> evaluate(const std::vector<Camera> &cams) override {
        std::vector<Moments> out(cams.size());
        cv::parallel_for_(cv::Range(0, int(cams.size())), [&](const auto &range) {
            for (int i = range.start; i < range.end; ++i) {
                double n = 0, sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
                for (auto r : data) {
                    float x, y;
                    if (!project(r.dir, cams[i], k, x, y))
                        continue;
                    float a = sampleGray(gray.ptr<float>(), k, x, y), b = r.intensity;
                    ++n;
                    sa += a;
                    sb += b;
                    aa += a * a;
                    bb += b * b;
                    ab += a * b;
                }
                out[i] = {float(n), float(sa), float(sb), float(aa), float(bb), float(ab)};
            }
        });
        return out;
    }

  private:
    cv::Mat gray;
    Intrinsics k;
    std::vector<ReferencePixel> data;
};

Rotation perturb(const Rotation &nominal, Params p, bool polar) {
    if (!polar) {
        Rotation r;
        cv::Rodrigues(p, r);
        return nominal * r;
    }
    double sz = sin(p[0]), cz = cos(p[0]), sx = sin(p[1]), cx = cos(p[1]), sy = sin(p[2]),
           cy = cos(p[2]);
    Rotation rz(cz, -sz, 0, sz, cz, 0, 0, 0, 1), rx(1, 0, 0, 0, cx, -sx, 0, sx, cx),
        ry(cy, 0, sy, 0, 1, 0, -sy, 0, cy);
    return nominal * ry * rx * rz;
}

double axisAngle(const Rotation &r, const Rotation &nominal) {
    double dot = r.col(2).dot(nominal.col(2));
    return std::acos(std::clamp(dot, -1., 1.));
}

double cost(const Moments &s, double prior) {
    if (s.n < 2500)
        return 1. + prior;
    double n = s.n;
    double a = s.a / n, b = s.b / n;
    double va = std::max(0., (s.aa - s.a * a) / (n - 1)), vb = std::max(0., (s.bb - s.b * b) / (n - 1));
    if (va < 0.002 * 0.002 || vb < 0.002 * 0.002)
        return 0.9 + prior;
    double cov = s.ab / n - a * b;
    return 1. - cov / (std::sqrt(va * vb) + 1.e-8) + prior;
}

struct Candidate {
    Params p;
    double value;
};

class SlotSearch {
  public:
    SlotSearch(const std::vector<ReferencePixel> &ref, Similarity &similarity, Intrinsics k, Rotation r,
               bool polarSlot)
        : pixels(ref), sim(similarity), nominal(r), polar(polarSlot),
          halfDiagonal(std::atan(std::hypot(k.cx, k.cy) / k.f)) {}

    std::pair<double, Rotation> run() {
        std::vector<Params> grid;
        if (polar) {
            for (int yaw = 0; yaw < 360; yaw += 12)
                for (int a = -5; a <= 5; a += 5)
                    for (int b = -5; b <= 5; b += 5)
                        grid.emplace_back(yaw * rad, a * rad, b * rad);
        } else {
            for (int a = -6; a <= 6; a += 3)
                for (int b = -6; b <= 6; b += 3)
                    for (int c = -6; c <= 6; c += 3)
                        grid.emplace_back(a * rad, b * rad, c * rad);
        }
        auto costs = evaluate(grid);
        int best = std::min_element(costs.begin(), costs.end()) - costs.begin();
        auto fitted = refine({grid[best], costs[best]});
        return {fitted.value, perturb(nominal, fitted.p, polar)};
    }

  private:
    const std::vector<ReferencePixel> &pixels;
    Similarity &sim;
    Rotation nominal;
    bool polar;
    double halfDiagonal, axisBudget = -1;
    bool sufficientCoverage = false;
    std::vector<double> evaluate(const std::vector<Params> &parameters) {
        std::vector<Camera> cams;
        std::vector<double> penalties;
        double maxAngle = 0;
        for (auto p : parameters) {
            auto r = perturb(nominal, p, polar);
            double axis = axisAngle(r, nominal);
            maxAngle = std::max(axis, maxAngle);
            cams.push_back(camera(r));
            penalties.push_back(polar ? axis * axis : p.dot(p));
        }
        // The triangle inequality excludes only directions outside every trial camera's FOV.
        if (maxAngle > axisBudget) {
            axisBudget = maxAngle + 3 * rad;
            double cosLimit = std::cos(std::min(CV_PI, halfDiagonal + axisBudget + 1.e-5));
            std::vector<ReferencePixel> selected;
            for (auto r : pixels) {
                double dot = nominal(0, 2) * r.dir.x + nominal(1, 2) * r.dir.y + nominal(2, 2) * r.dir.z;
                if (dot >= cosLimit)
                    selected.push_back(r);
            }
            sufficientCoverage = selected.size() >= 2500;
            if (sufficientCoverage)
                sim.setPixels(selected);
        }
        if (!sufficientCoverage) {
            for (auto &p : penalties)
                p += 1.;
            return penalties;
        }
        auto moments = sim.evaluate(cams);
        for (size_t i = 0; i < moments.size(); ++i)
            penalties[i] = cost(moments[i], penalties[i]);
        return penalties;
    }
    Candidate trial(Params p) { return {p, evaluate({p}).front()}; }

    Candidate refine(Candidate initial) {
        std::array<Candidate, 4> simplex;
        simplex[0] = initial;
        for (int i = 0; i < 3; ++i) {
            auto p = initial.p;
            p[i] += 0.03;
            simplex[i + 1] = trial(p);
        }
        for (int iter = 0; iter < 120; ++iter) {
            std::stable_sort(simplex.begin(), simplex.end(),
                             [](auto &a, auto &b) { return a.value < b.value; });
            double spread = 0;
            for (int i = 1; i < 4; ++i)
                for (int d = 0; d < 3; ++d)
                    spread = std::max(spread, std::abs(simplex[i].p[d] - simplex[0].p[d]));
            if (spread <= 1.e-3 && simplex[3].value - simplex[0].value <= 1.e-5)
                break;
            Params c = (simplex[0].p + simplex[1].p + simplex[2].p) / 3.;
            auto reflected = trial(2 * c - simplex[3].p);
            if (reflected.value < simplex[0].value) {
                auto expanded = trial(3 * c - 2 * simplex[3].p);
                simplex[3] = expanded.value < reflected.value ? expanded : reflected;
            } else if (reflected.value < simplex[2].value) {
                simplex[3] = reflected;
            } else {
                bool outside = reflected.value < simplex[3].value;
                auto contracted = trial((c + (outside ? reflected.p : simplex[3].p)) * 0.5);
                if (outside ? contracted.value <= reflected.value
                            : contracted.value < simplex[3].value) {
                    simplex[3] = contracted;
                } else {
                    for (int i = 1; i < 4; ++i)
                        simplex[i] = trial((simplex[0].p + simplex[i].p) * 0.5);
                }
            }
        }
        return *std::min_element(simplex.begin(), simplex.end(),
                                 [](auto &a, auto &b) { return a.value < b.value; });
    }
};
} // namespace

std::map<int, cv::Matx33d> placeMissing(const std::vector<cv::Mat> &images,
                                        const std::map<int, cv::Matx33d> &poses,
                                        const std::map<int, int> &slots, double hfov, bool useGpu) {
    auto nominal = slotPoses();
    std::set<int> used;
    std::vector<int> missing, available;
    for (const auto &[i, r] : poses)
        used.insert(slots.at(i));
    for (int i = 0; i < int(images.size()); ++i)
        if (!poses.count(i))
            missing.push_back(i);
    for (int i = 0; i < int(nominal.size()); ++i)
        if (!used.count(i))
            available.push_back(i);
    if (missing.empty() || available.empty())
        return {};
    auto refs = reference(images, poses, hfov, useGpu);
    std::vector<std::vector<double>> costs(missing.size(), std::vector<double>(available.size()));
    std::vector<std::vector<cv::Matx33d>> rotations(missing.size(),
                                                    std::vector<cv::Matx33d>(available.size()));
    for (size_t row = 0; row < missing.size(); ++row) {
        auto input = preprocess(images[missing[row]], hfov);
        auto k = detail::intrinsics(input.size(), hfov);
        std::unique_ptr<detail::Similarity> sim;
        if (useGpu)
            sim = detail::gpuSimilarity(input, k);
        else
            sim = std::make_unique<CpuSimilarity>(input, k);
        for (size_t col = 0; col < available.size(); ++col) {
            int slot = available[col];
            auto [v, r] = SlotSearch(refs, *sim, k, nominal.at(slot), slot == 22 || slot == 23).run();
            costs[row][col] = v;
            rotations[row][col] = r;
        }
    }
    auto assignment = assignMinimumCost(costs);
    std::map<int, cv::Matx33d> added;
    for (size_t row = 0; row < missing.size(); ++row)
        if (assignment[row] >= 0)
            added[missing[row]] = rotations[row][assignment[row]];
    return added;
}
} // namespace erp
