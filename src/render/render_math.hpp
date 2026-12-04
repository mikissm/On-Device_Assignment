#pragma once
#include <cmath>

#ifdef __CUDACC__
#define ERP_HD __host__ __device__
#else
#define ERP_HD
#endif

namespace erp::detail {
struct Color {
    float b, g, r;
};
struct Direction {
    float x, y, z;
};
struct Camera {
    float r[9];
};
struct Intrinsics {
    int w, h;
    float f, cx, cy;
};
struct Overlap {
    float count, b1, g1, r1, b2, g2, r2;
};
struct Moments {
    float n, a, b, aa, bb, ab;
};

ERP_HD inline bool project(Direction d, const Camera &cam, const Intrinsics &k, float &x, float &y) {
    const float *r = cam.r;
    float z = d.x * r[2] + d.y * r[5] + d.z * r[8];
    if (z <= 0.001f)
        return false;
    x = k.f * (d.x * r[0] + d.y * r[3] + d.z * r[6]) / z + k.cx;
    y = k.cy - k.f * (d.x * r[1] + d.y * r[4] + d.z * r[7]) / z;
    return x >= 0 && x <= k.w - 1 && y >= 0 && y <= k.h - 1;
}

ERP_HD inline float edgeWeight(float x, float y, const Intrinsics &k) {
    return fminf(fminf(x, k.w - 1 - x) / k.cx, fminf(y, k.h - 1 - y) / k.cy);
}

ERP_HD inline Color sample(const unsigned char *src, const float *vig, const Intrinsics &k, float x,
                           float y) {
    int x0 = int(x), y0 = int(y);
    int x1 = x0 + (x0 + 1 < k.w), y1 = y0 + (y0 + 1 < k.h);
    const int offsets[] = {y0 * k.w + x0, y0 * k.w + x1, y1 * k.w + x0, y1 * k.w + x1};
    float fx = x - x0, fy = y - y0;
    const float weights[] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    Color out{};
    for (int i = 0; i < 4; ++i) {
        int p = offsets[i];
        float weight = weights[i] * vig[p];
        out.b += src[3 * p] * weight;
        out.g += src[3 * p + 1] * weight;
        out.r += src[3 * p + 2] * weight;
    }
    return out;
}

// Final-render bicubic: Keys alpha=-0.9, border replication.
ERP_HD inline float cubicWeight(float d) {
    d = fabsf(d);
    if (d <= 1.f) return ((1.10f * d - 2.10f) * d) * d + 1.f;
    if (d < 2.f) return ((-0.90f * d + 4.50f) * d - 7.20f) * d + 3.60f;
    return 0.f;
}
ERP_HD inline Color sampleCubic(const unsigned char *src, const float *vig,
                                const Intrinsics &k, float x, float y) {
    int bx = int(floorf(x)), by = int(floorf(y));
    Color out{};
    for (int j = -1; j <= 2; ++j) {
        int yy = by + j; yy = yy < 0 ? 0 : (yy >= k.h ? k.h - 1 : yy);
        float wy = cubicWeight(y - (by + j));
        for (int i = -1; i <= 2; ++i) {
            int xx = bx + i; xx = xx < 0 ? 0 : (xx >= k.w ? k.w - 1 : xx);
            int p = yy * k.w + xx;
            float weight = wy * cubicWeight(x - (bx + i)) * vig[p];
            out.b += src[3 * p] * weight;
            out.g += src[3 * p + 1] * weight;
            out.r += src[3 * p + 2] * weight;
        }
    }
    return out;
}

ERP_HD inline float sampleGray(const float *src, const Intrinsics &k, float x, float y) {
    int x0 = int(x), y0 = int(y), x1 = x0 + (x0 + 1 < k.w), y1 = y0 + (y0 + 1 < k.h);
    float dx = x - x0, dy = y - y0;
    return (1 - dy) * ((1 - dx) * src[y0 * k.w + x0] + dx * src[y0 * k.w + x1]) +
           dy * ((1 - dx) * src[y1 * k.w + x0] + dx * src[y1 * k.w + x1]);
}

ERP_HD inline float vignetteAt(const float *scale, const Intrinsics &k, float x, float y) {
    return scale[int(y + 0.5f) * k.w + int(x + 0.5f)];
}

// Saturation happens before lens shading is removed.
ERP_HD inline bool inExposureRange(Color p, float inverseVignette) {
    const float low = 8.f * inverseVignette, high = 247.f * inverseVignette;
    return p.b > low && p.b < high && p.g > low && p.g < high && p.r > low && p.r < high;
}

// A channel near sensor saturation supplies less reliable radiance in an overlap.
ERP_HD inline float exposureWeight(float corrected, float inverseVignette) {
    const float sensor = corrected / inverseVignette;
    return fminf(1.f, fmaxf(0.001f, (251.5f - sensor) / 8.f));
}

struct BlendSum {
    Color value{}, weight{};
    float noisePower = 0.f;

    ERP_HD void add(Color c, Color gain, float feather, float inverseVignette, bool correctExposure,
                    bool trackNoise) {
        Color w{feather, feather, feather};
        if (correctExposure) {
            // Inverse-variance weighting accounts for sensor noise after dividing by gain.
            w.b *= exposureWeight(c.b, inverseVignette);
            w.b *= gain.b * gain.b;
            w.g *= exposureWeight(c.g, inverseVignette);
            w.g *= gain.g * gain.g;
            w.r *= exposureWeight(c.r, inverseVignette);
            w.r *= gain.r * gain.r;
        }
        value.b += w.b * c.b / gain.b;
        value.g += w.g * c.g / gain.g;
        value.r += w.r * c.r / gain.r;
        weight.b += w.b;
        weight.g += w.g;
        weight.r += w.r;
        if (trackNoise) {
            // Independent sensor noise is scaled by lens shading and exposure correction.
            // Green supplies most of the luminance used for the denoising decision.
            const float noise = w.g * (255.f * inverseVignette / gain.g);
            noisePower += noise * noise;
        }
    }

    ERP_HD float noisePrecision() const {
        return noisePower > 0.f ? weight.g * weight.g / noisePower : 0.f;
    }
};

ERP_HD inline unsigned char encodeByte(float accum, float weight) {
    return weight > 1.e-8f
               ? static_cast<unsigned char>(fminf(fmaxf(accum / weight, 0.f), 1.f) * 255.f + 0.5f)
               : 0;
}
} // namespace erp::detail
#undef ERP_HD
