#include "erp/geometry.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace erp {
#ifdef ERP_GEOMETRY_CUDA
bool scoreRansacCuda(const double* rays, const double* matrices, const int* pointOffsets,
                     const int* pairs, const double* thresholds, int points, int hypotheses,
                     int jobs, int* counts);
#endif
namespace {
using Rotation = cv::Matx33d;
using Vec = cv::Vec3d;
using Pair = std::pair<int,int>;
using Points = Matches::mapped_type;
constexpr double rad = CV_PI / 180.;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Edge {
    Pair ij;
    Rotation rotation;
    Points inliers;
};

double angle(double cosine) {
    return std::acos(std::clamp(cosine, -1., 1.)) / rad;
}

Vec axisZ(const Rotation& r) { return {r(0,2), r(1,2), r(2,2)}; }

double relativeAngle(const Rotation& a, const Rotation& b) {
    return angle((a.dot(b) - 1.) * 0.5);
}

Rotation nearestRotation(const Rotation& m) {
    Rotation u, vt;
    Vec s;
    cv::SVD::compute(m, s, u, vt, cv::SVD::MODIFY_A);
    if (cv::determinant(u * vt) < 0.)
        for (int k = 0; k < 3; ++k) u(k,2) = -u(k,2);
    return u * vt;
}

Rotation nominal(double yawDeg, double pitchDeg) {
    double y = yawDeg * rad, p = pitchDeg * rad;
    Rotation ry(std::cos(y),0,std::sin(y), 0,1,0, -std::sin(y),0,std::cos(y));
    Rotation rx(1,0,0, 0,std::cos(p),std::sin(p), 0,-std::sin(p),std::cos(p));
    return ry * rx;
}

double focal(double degrees, cv::Size size) {
    return 0.5 * size.width / std::tan(0.5 * degrees * rad);
}

Vec ray(cv::Point2f p, double f, cv::Size sz) {
    Vec v((p.x - (sz.width - 1) * 0.5) / f, ((sz.height - 1) * 0.5 - p.y) / f, 1.);
    return v * (1. / cv::norm(v));
}

Rotation outer(const Vec& a, const Vec& b) {
    return Rotation(a[0]*b[0], a[0]*b[1], a[0]*b[2],
                    a[1]*b[0], a[1]*b[1], a[1]*b[2],
                    a[2]*b[0], a[2]*b[1], a[2]*b[2]);
}

struct FitJob {
    Pair ij;
    const Points* points;
    double hfov;
    std::vector<Vec> a, b;
    std::vector<Rotation> candidates;
    double threshold = 0.;
};

void prepareFit(FitJob& job, cv::Size sz) {
    const Points& pts = *job.points;
    const Pair ij = job.ij;
    int n = static_cast<int>(pts.size());
    if (n < 6) return;
    const double f = focal(job.hfov, sz);
    job.threshold = std::cos(3.0 / f);
    auto& a = job.a;
    auto& b = job.b;
    a.resize(n);
    b.resize(n);
    job.candidates.reserve(300);
    for (int i = 0; i < n; ++i) {
        a[i] = ray(pts[i].first, f, sz);
        b[i] = ray(pts[i].second, f, sz);
    }
    // A per-pair seed makes results independent of work scheduling.
    std::mt19937 rng(ij.first * 1009 + ij.second * 313);
    std::uniform_int_distribution<int> pick(0,n-1);
    for (int k = 0; k < 300; ++k) {
        const int i = pick(rng), j = pick(rng), l = pick(rng);
        if (i == j || i == l || j == l) continue;
        job.candidates.push_back(nearestRotation(outer(b[i],a[i]) + outer(b[j],a[j]) + outer(b[l],a[l])));
    }
}

int countInliers(const FitJob& job, const Rotation& r) {
    int n = 0;
    for (size_t i = 0; i < job.a.size(); ++i)
        n += (r * job.a[i]).dot(job.b[i]) > job.threshold;
    return n;
}

Edge refineFit(const FitJob& job, const int* gpuCounts) {
    const auto& a = job.a;
    const auto& b = job.b;
    const auto& pts = *job.points;
    const double threshold = job.threshold;
    const int n = a.size();
    Edge out{job.ij, Rotation::eye(), {}};
    Rotation best = Rotation::eye();
    int bestCount = 0;
    for (size_t i = 0; i < job.candidates.size(); ++i) {
        int count = gpuCounts ? gpuCounts[i] : countInliers(job,job.candidates[i]);
        if (count > bestCount) {
            best = job.candidates[i];
            bestCount = count;
        }
    }
    for (int k = 0; k < 3; ++k) {
        Rotation m = Rotation::zeros();
        int count = 0;
        for (int t = 0; t < n; ++t) {
            if ((best * a[t]).dot(b[t]) <= threshold) continue;
            m += outer(b[t],a[t]);
            ++count;
        }
        if (count < 4) return out;
        best = nearestRotation(m);
    }
    out.rotation = best;
    for (int t = 0; t < n; ++t)
        if ((best * a[t]).dot(b[t]) > threshold) out.inliers.push_back(pts[t]);
    return out;
}

struct PairInput { Pair ij; const Points* pts; };

std::vector<Edge> fitBatch(std::vector<FitJob>& jobs, cv::Size sz, bool useGpu) {
    const int n = static_cast<int>(jobs.size());
    std::vector<Edge> edges(n);
    std::vector<int> counts, hypOffsets(n+1);
    auto work = cv::Range(0,n);
    cv::parallel_for_(work, [&](const cv::Range& span) {
        for (int i = span.start; i < span.end; ++i) {
            prepareFit(jobs[i],sz);
            if (!useGpu) edges[i] = refineFit(jobs[i],nullptr);
        }
    });
    if (!useGpu) return edges;
#ifdef ERP_GEOMETRY_CUDA
    std::vector<int> pointOffsets(n+1), pairIds;
    std::vector<double> rays, matrices, thresholds(n);
    for (int i = 0; i < n; ++i) {
        auto& job = jobs[i];
        thresholds[i] = job.threshold;
        for (size_t k = 0; k < job.a.size(); ++k) {
            for (double v : job.a[k].val) rays.push_back(v);
            for (double v : job.b[k].val) rays.push_back(v);
        }
        pointOffsets[i+1] = pointOffsets[i] + job.a.size();
        for (const auto& r : job.candidates) {
            matrices.insert(matrices.end(),r.val,r.val+9);
            pairIds.push_back(i);
        }
        hypOffsets[i+1] = static_cast<int>(pairIds.size());
    }
    counts.resize(pairIds.size());
    if (!counts.empty() &&
        !scoreRansacCuda(rays.data(),matrices.data(),pointOffsets.data(),pairIds.data(),
                         thresholds.data(),pointOffsets.back(),pairIds.size(),n,counts.data())) {
        std::cerr << "CUDA RANSAC scoring unavailable, using CPU" << std::endl;
        counts.clear();
    }
#endif
    cv::parallel_for_(work,[&](const cv::Range& span) {
        for (int i = span.start; i < span.end; ++i)
            edges[i] = refineFit(jobs[i], counts.empty() ? nullptr : counts.data()+hypOffsets[i]);
    });
    return edges;
}

std::pair<std::vector<Edge>,double> selectEdges(const Matches& matches, cv::Size size, double minRatio, bool useGpu) {
    std::vector<PairInput> all;
    for (const auto& item : matches) all.push_back({item.first, &item.second});
    auto coarse = all;
    std::vector<Points> samples;
    if (coarse.size() > 60) {
        std::stable_sort(coarse.begin(), coarse.end(), [](const auto& a, const auto& b) {
            return a.pts->size() > b.pts->size();
        });
        coarse.resize(60);
        samples.resize(coarse.size());
        std::mt19937 rng(1);
        for (size_t i = 0; i < coarse.size(); ++i) {
            const auto& pts = *coarse[i].pts;
            if (pts.size() <= 100) continue;
            std::sample(pts.begin(), pts.end(), std::back_inserter(samples[i]), 100, rng);
            coarse[i].pts = &samples[i];
        }
    }
    auto ok = [minRatio](size_t n, size_t raw) {
        return n >= 15 && n >= minRatio * raw;
    };
    std::vector<FitJob> jobs;
    for (int hfov = 72; hfov <= 77; ++hfov)
        for (const auto& input : coarse)
            jobs.push_back({input.ij,input.pts,static_cast<double>(hfov),{},{},{}});
    std::array<int,6> totals{};
    auto coarseEdges = fitBatch(jobs,size,useGpu);
    for (size_t i = 0; i < coarseEdges.size(); ++i) {
        auto inliers = coarseEdges[i].inliers.size();
        if (ok(inliers, jobs[i].points->size())) totals[i/coarse.size()] += inliers;
    }
    const double hfov = 72 + std::distance(totals.begin(), std::max_element(totals.begin(),totals.end()));
    jobs.clear();
    for (const auto& input : all) jobs.push_back({input.ij,input.pts,hfov,{},{},{}});
    auto edges = fitBatch(jobs,size,useGpu);
    for (size_t i = 0; i < edges.size(); ++i)
        if (!ok(edges[i].inliers.size(),all[i].pts->size())) edges[i].inliers.clear();
    edges.erase(std::remove_if(edges.begin(), edges.end(), [](const Edge& e) {
        return e.inliers.empty();
    }), edges.end());
    return {std::move(edges), hfov};
}

struct Component {
    std::vector<Rotation> local;
    std::vector<int> nodes;
};

Component largestComponent(const std::vector<Edge>& edges, int n) {
    std::vector<std::vector<int>> adj(n);
    for (size_t k = 0; k < edges.size(); ++k) {
        adj[edges[k].ij.first].push_back(k);
        adj[edges[k].ij.second].push_back(k);
    }
    std::vector<int> seeds(n);
    std::iota(seeds.begin(), seeds.end(), 0);
    std::stable_sort(seeds.begin(), seeds.end(), [&](int a, int b) { return adj[a].size() > adj[b].size(); });
    Component out{std::vector<Rotation>(n, Rotation::eye()), {}};
    std::vector<bool> seen(n);
    for (int seed : seeds) {
        if (seen[seed] || adj[seed].empty()) continue;
        seen[seed] = true;
        std::vector<int> nodes{seed}, frontier = adj[seed];
        while (!frontier.empty()) {
            auto it = std::max_element(frontier.begin(), frontier.end(), [&](int a, int b) {
                return edges[a].inliers.size() < edges[b].inliers.size();
            });
            const auto& e = edges[*it];
            frontier.erase(it);
            auto [i,j] = e.ij;
            if (seen[i] && seen[j]) continue;
            int next = seen[i] ? j : i;
            out.local[next] = next == j ? out.local[i] * e.rotation.t() : out.local[j] * e.rotation;
            seen[next] = true;
            nodes.push_back(next);
            frontier.insert(frontier.end(),adj[next].begin(),adj[next].end());
        }
        if (nodes.size() > out.nodes.size()) out.nodes = nodes;
    }
    return out;
}
}  // namespace

std::vector<Rotation> slotPoses() {
    std::vector<Rotation> slots;
    for (int i = 0; i < 8; ++i) slots.push_back(nominal(45.*i,0.));
    for (int i = 0; i < 7; ++i) slots.push_back(nominal(360.*i/7.,45.));
    for (int i = 0; i < 7; ++i) slots.push_back(nominal(360.*(i+0.5)/7.,-45.));
    slots.push_back(nominal(0.,90.));
    slots.push_back(nominal(0.,-90.));
    return slots;
}

std::vector<int> assignMinimumCost(const std::vector<std::vector<double>>& costs) {
    const int n = costs.size();
    if (!n) return {};
    const int m = costs.front().size(), cols = std::max(n,m);
    std::vector<double> u(n+1), v(cols+1);
    std::vector<int> p(cols+1), way(cols+1);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> dist(cols+1, infinity);
        std::vector<bool> used(cols+1);
        do {
            used[j0] = true;
            int i0 = p[j0], j1 = 0;
            double delta = infinity;
            for (int j = 1; j <= cols; ++j) if (!used[j]) {
                double cost = (j <= m ? costs[i0-1][j-1] : 0.) - u[i0] - v[j];
                if (cost < dist[j]) { dist[j] = cost; way[j] = j0; }
                if (dist[j] < delta) { delta = dist[j]; j1 = j; }
            }
            for (int j = 0; j <= cols; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else dist[j] -= delta;
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<int> assigned(n, -1);
    for (int j = 1; j <= m; ++j) if (p[j]) assigned[p[j]-1] = j-1;
    return assigned;
}

namespace {
double slotDist(const Rotation& actual, int target, const std::vector<Rotation>& slots) {
    return target >= 22 ? angle(axisZ(actual).dot(axisZ(slots[target]))) : relativeAngle(actual,slots[target]);
}

std::pair<Rotation,std::map<int,int>> assignSlots(const Component& comp, const std::vector<Rotation>& slots) {
    const auto& nodes = comp.nodes;
    std::vector<std::vector<double>> cost(nodes.size(),std::vector<double>(slots.size()));
    auto compute = [&](const Rotation& g) {
        for (size_t row = 0; row < nodes.size(); ++row) {
            Rotation pose = g * comp.local[nodes[row]];
            for (size_t t = 0; t < slots.size(); ++t)
                cost[row][t] = std::min(15., slotDist(pose,t,slots));
        }
    };
    double best = infinity;
    Rotation g = Rotation::eye();
    for (int anchor : nodes) {
        for (int t = 0; t < 22; ++t) {
            Rotation candidate = slots[t] * comp.local[anchor].t();
            compute(candidate);
            auto assignment = assignMinimumCost(cost);
            double sum = 0.;
            for (size_t k = 0; k < nodes.size(); ++k)
                if (assignment[k] != -1) sum += cost[k][assignment[k]];
            if (sum < best) { best = sum; g = candidate; }
        }
    }
    std::vector<int> assignment;
    for (int iter = 0; iter < 4; ++iter) {
        compute(g);
        assignment = assignMinimumCost(cost);
        int count = 0;
        Rotation m = Rotation::zeros();
        for (size_t k = 0; k < nodes.size(); ++k) {
            int t = assignment[k];
            if (t < 0 || t >= 22 || cost[k][t] >= 10.5) continue;
            m += slots[t] * comp.local[nodes[k]].t();
            ++count;
        }
        if (count >= 3) g = nearestRotation(m);
    }
    std::map<int,int> result;
    compute(g);
    for (size_t k = 0; k < nodes.size(); ++k)
        if (assignment[k] >= 0 && cost[k][assignment[k]] < 15.) result[nodes[k]] = assignment[k];
    return {g, result};
}

double patternDeviation(const Edge& edge, int si, int sj, const std::vector<Rotation>& slots) {
    if (si >= 22 && sj >= 22) return 0.;
    Rotation expected = slots[sj].t() * slots[si];
    if (sj >= 22) return std::abs(angle(edge.rotation(2,2)) - angle(expected(2,2)));
    if (si >= 22) return angle(axisZ(edge.rotation).dot(axisZ(expected)));
    return relativeAngle(expected,edge.rotation);
}

void gate(std::vector<Edge>& edges, int n, const std::vector<Rotation>& slots) {
    for (int iter = 0; iter < 3; ++iter) {
        auto comp = largestComponent(edges, n);
        if (comp.nodes.size() < 4) break;
        auto idx = assignSlots(comp,slots).second;
        std::vector<Edge> kept;
        for (auto& e : edges) {
            auto a = idx.find(e.ij.first), b = idx.find(e.ij.second);
            if (a == idx.end() || b == idx.end() || patternDeviation(e,a->second,b->second,slots) < 25.)
                kept.push_back(e);
        }
        if (kept.size() == edges.size()) break;
        if (largestComponent(kept,n).nodes.size() < std::max<size_t>(4,comp.nodes.size()*0.8)) break;
        edges = std::move(kept);
    }
}

Rotation expRotation(Vec v) {
    Rotation r;
    cv::Rodrigues(v,r);
    return r;
}

Vec logRotation(const Rotation& r) {
    Vec v;
    cv::Rodrigues(r,v);
    return v;
}

// The normal equations have two 3-parameter camera blocks and one shared FOV
// parameter for every correspondence. Accumulate those seven entries directly.
struct Normal {
    cv::Mat h, g;
    double cost = 0.;
    explicit Normal(int d, bool derivatives) {
        if (derivatives) { h = cv::Mat::zeros(d,d,CV_64F); g = cv::Mat::zeros(d,1,CV_64F); }
    }
    void add(double r, const double* jac, const int* ids, int n) {
        const double scale = std::sqrt(1.+r*r/4.);
        cost += 4.*(scale-1.);  // scipy soft_l1(f_scale=2) objective
        if (h.empty()) return;
        for (int k = 0; k < n; ++k) {
            double jw = jac[k] / scale;
            g.at<double>(ids[k]) += jw*r;
            double* row = h.ptr<double>(ids[k]);
            for (int j = 0; j < n; ++j) row[ids[j]] += jw*jac[j];
        }
    }
};

struct BAEdge {
    Pair original;
    int i, j;
    Points points;
};

struct BAState {
    std::vector<Rotation> poses;
    double hfov;
};

struct Projection {
    double f, df, cx, cy;
    explicit Projection(double hf, cv::Size sz) : f(focal(hf,sz)),
        df(-sz.width * rad * 0.25 / std::pow(std::sin(0.5*rad*hf),2)),
        cx((sz.width-1)*0.5), cy((sz.height-1)*0.5) {}

    // Project both on-image points and behind-camera residuals identically to
    // the reference unit-ray projection (lower bound 0.05 on normalized z).
    cv::Vec2d residual(const Rotation& t, cv::Point2f from, cv::Point2f to,
                       double (*jac)[7] = nullptr) const {
        Vec q((from.x-cx)/f,(cy-from.y)/f,1.);
        Vec v = t * q;
        const double qnorm = std::sqrt(q.dot(q)), z = std::max(v[2], 0.05*qnorm);
        if (jac) {
            Rotation negQCross(0,q[2],-q[1], -q[2],0,q[0], q[1],-q[0],0);
            Rotation vcross(0,-v[2],v[1], v[2],0,-v[0], -v[1],v[0],0);
            Rotation di = t * negQCross;
            Vec dq(-q[0]*df/f,-q[1]*df/f,0.);
            Vec dh = t*dq;
            for (int k = 0; k < 7; ++k) {
                Vec dv = k < 3 ? Vec(di(0,k),di(1,k),di(2,k))
                      : k < 6 ? Vec(vcross(0,k-3),vcross(1,k-3),vcross(2,k-3)) : dh;
                double dz = v[2] >= 0.05*qnorm ? dv[2] : (k == 6 ? 0.05*q.dot(dq)/qnorm : 0.);
                const double dscale = (k == 6 ? df / z : 0.) - f * dz/(z*z);
                jac[0][k] = f/z*dv[0] + dscale*v[0];
                jac[1][k] = -f/z*dv[1] - dscale*v[1];
            }
        }
        return {cx + f*v[0]/z - to.x, cy - f*v[1]/z - to.y};
    }
};

Vec prior(const Rotation& pose, int slot, const std::vector<Rotation>& slots) {
    if (slot >= 22) return 20.*(axisZ(pose)-axisZ(slots[slot]));
    return 10.*logRotation(slots[slot].t()*pose);
}

Normal linearize(const BAState& state, const std::vector<BAEdge>& edges,
                 const std::vector<int>& assignments, const std::vector<Rotation>& slots,
                 cv::Size size, bool derivatives) {
    int hIndex = 3*state.poses.size();
    Normal eq(hIndex+1, derivatives);
    Projection project(state.hfov,size);
    for (const auto& e : edges) {
        for (int reverse = 0; reverse < 2; ++reverse) {
            int i = reverse ? e.j : e.i, j = reverse ? e.i : e.j;
            Rotation t = state.poses[j].t() * state.poses[i];
            const int ids[] = {3*i,3*i+1,3*i+2,3*j,3*j+1,3*j+2,hIndex};
            for (const auto& p : e.points) {
                double jac[2][7]{};
                auto r = project.residual(t,reverse ? p.second : p.first,reverse ? p.first : p.second,
                                          derivatives ? jac : nullptr);
                eq.add(r[0],jac[0],ids,7);
                eq.add(r[1],jac[1],ids,7);
            }
        }
    }
    for (int i = 0; i < static_cast<int>(state.poses.size()); ++i) {
        Vec r = prior(state.poses[i],assignments[i],slots);
        double jac[3][3]{};
        const int ids[] = {3*i,3*i+1,3*i+2};
        if (derivatives) {
            for (int k = 0; k < 3; ++k) {
                Vec dv(0,0,0); dv[k] = 1e-6;
                Vec shifted = prior(state.poses[i]*expRotation(dv),assignments[i],slots);
                for (int q = 0; q < 3; ++q) jac[q][k] = (shifted[q]-r[q])*1e6;
            }
        }
        for (int q = 0; q < 3; ++q) eq.add(r[q],jac[q],ids,3);
    }
    return eq;
}

void optimize(BAState& state, const std::vector<BAEdge>& edges, const std::vector<int>& assignments,
              const std::vector<Rotation>& slots, cv::Size sz) {
    double damping = 1e-3;
    for (int iteration = 0; iteration < 60; ++iteration) {
        auto eq = linearize(state,edges,assignments,slots,sz,true);
        bool accepted = false;
        for (int attempt = 0; attempt < 10; ++attempt) {
            cv::Mat h = eq.h.clone(), step;
            for (int j = 0; j < h.rows; ++j)
                h.at<double>(j,j) += damping * std::max(1., eq.h.at<double>(j,j));
            if (!cv::solve(h,-eq.g,step,cv::DECOMP_CHOLESKY)) {
                damping *= 10.; continue;
            }
            BAState next = state;
            for (size_t i = 0; i < next.poses.size(); ++i) {
                Vec delta(step.at<double>(3*i),step.at<double>(3*i+1),step.at<double>(3*i+2));
                next.poses[i] = next.poses[i] * expRotation(delta);
            }
            next.hfov = std::clamp(next.hfov+step.at<double>(step.rows-1),70.,79.);
            double newCost = linearize(next,edges,assignments,slots,sz,false).cost;
            if (newCost < eq.cost) {
                state = std::move(next);
                if (eq.cost-newCost < 1e-8*std::max(1.,eq.cost)) return;
                damping = std::max(1e-10, damping*0.3);
                accepted = true;
                break;
            }
            damping *= 5.;
        }
        if (!accepted) return;
    }
}

double edgeMedian(const BAEdge& e, const BAState& state, cv::Size sz) {
    const Rotation t = state.poses[e.j].t() * state.poses[e.i];
    const Projection project(state.hfov,sz);
    std::vector<double> errors;
    for (const auto& p : e.points)
        errors.push_back(cv::norm(project.residual(t,p.first,p.second)));
    std::sort(errors.begin(),errors.end());
    return (errors[(errors.size()-1)/2]+errors[errors.size()/2])/2.;
}

void refine(Solution& sol, const std::vector<Edge>& edges, cv::Size sz, const std::vector<Rotation>& slots) {
    std::map<int,int> local;
    std::vector<int> assignments;
    BAState state{{},sol.hfov};
    for (auto& [i,r] : sol.poses) {
        local[i] = state.poses.size();
        state.poses.push_back(r);
        assignments.push_back(sol.slots.at(i));
    }
    std::vector<BAEdge> pairs;
    std::mt19937 rng(0);
    for (const auto& e : edges) {
        if (!local.count(e.ij.first) || !local.count(e.ij.second)) continue;
        BAEdge pair{e.ij,local.at(e.ij.first),local.at(e.ij.second),{}};
        std::sample(e.inliers.begin(),e.inliers.end(),std::back_inserter(pair.points),150,rng);
        pairs.push_back(std::move(pair));
    }
    if (pairs.empty()) throw std::runtime_error("no registered correspondences for bundle adjustment");
    optimize(state,pairs,assignments,slots,sz);
    auto firstBad = std::remove_if(pairs.begin(),pairs.end(),[&](const BAEdge& e) {
        return edgeMedian(e,state,sz) > 4.;
    });
    if (firstBad != pairs.end() && firstBad != pairs.begin()) {
        pairs.erase(firstBad,pairs.end());
        optimize(state,pairs,assignments,slots,sz);
    }
    Rotation m = Rotation::zeros();
    int count = 0;
    for (const auto& [i,k] : local) {
        if (sol.slots.at(i) >= 22) continue;
        m += slots[sol.slots.at(i)] * state.poses[k].t();
        ++count;
    }
    Rotation level = count >= 3 ? nearestRotation(m) : Rotation::eye();
    for (auto& [i,r] : sol.poses) r = level * state.poses[local.at(i)];
    sol.hfov = state.hfov;
}
}  // namespace

Solution solveGeometry(const Matches& matches, int imageCount, cv::Size size, double minRatio, bool useGpu) {
    if (matches.empty()) throw std::runtime_error("no matched image pairs");
    const auto slots = slotPoses();
    // Small CPU batches are the baseline; the GPU variant is opt-in for benchmarking.
    const char* mode = std::getenv("ERP_RANSAC");
    useGpu = useGpu && mode && std::string_view(mode) == "cuda";
#ifndef ERP_GEOMETRY_CUDA
    useGpu = false;
#endif
    auto [edges,hfov] = selectEdges(matches,size,minRatio,useGpu);
    gate(edges,imageCount,slots);
    auto comp = largestComponent(edges,imageCount);
    if (comp.nodes.size() < 4) throw std::runtime_error("fewer than four connected images");
    auto [alignment,idx] = assignSlots(comp,slots);
    if (idx.size() < 4) throw std::runtime_error("fewer than four registered images");
    Solution result;
    result.hfov = hfov;
    result.slots = idx;
    for (auto [i,slot] : idx) result.poses[i] = alignment * comp.local[i];
    refine(result,edges,size,slots);
    return result;
}
}  // namespace erp
