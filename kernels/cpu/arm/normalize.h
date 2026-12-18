#pragma once
#include "../../common/score.h"
#include <arm_neon.h>
#include <cmath>

namespace jepa::kernels::cpu::arm {
// One contiguous FP32 row, in place or disjoint, with no extra alignment.
// Preserve the eight-lane reduction order used by the portable scorer.
inline void normalize(const float *x, float *out, float eps) {
    auto reduce = [](float32x4_t lo, float32x4_t hi) {
        float sum = 0;
        for (int i = 0; i < 4; ++i)
            sum += lo[i];
        for (int i = 0; i < 4; ++i)
            sum += hi[i];
        return sum;
    };
    float32x4_t lo = vdupq_n_f32(0.f), hi = lo;
#pragma clang loop unroll(full)
    for (int j = 0; j < 64; j += 8) {
        lo = vaddq_f32(lo, vld1q_f32(x + j));
        hi = vaddq_f32(hi, vld1q_f32(x + j + 4));
    }
    const auto mean = vdupq_n_f32(reduce(lo, hi) / 64);
    lo = hi = vdupq_n_f32(0.f);
#pragma clang loop unroll(full)
    for (int j = 0; j < 64; j += 8) {
        auto a = vsubq_f32(vld1q_f32(x + j), mean);
        auto b = vsubq_f32(vld1q_f32(x + j + 4), mean);
        lo = vfmaq_f32(lo, a, a);
        hi = vfmaq_f32(hi, b, b);
    }
    const float inv = 1.f / std::sqrt(reduce(lo, hi) / 64 + eps);
    for (int j = 0; j < 64; j += 4)
        vst1q_f32(out + j, vmulq_n_f32(vsubq_f32(vld1q_f32(x + j), mean), inv));
}

// Optional modulation is [shift, scale], each 64 floats. Gain and bias
// are length 64. These read-only parameters never alias the output.
__attribute__((always_inline)) inline void condition(const float *x, float *out, const float *mod,
                                                     affine norm) {
    if (mod) {
        normalize(x, out, 1e-6f);
        for (int j = 0; j < 64; j += 4) {
            auto scale = vaddq_f32(vdupq_n_f32(1.f), vld1q_f32(mod + 64 + j));
            vst1q_f32(out + j, vfmaq_f32(vld1q_f32(mod + j), vld1q_f32(out + j), scale));
        }
        x = out;
    }
    normalize(x, out, 1e-5f);
    for (int j = 0; j < 64; j += 4)
        vst1q_f32(out + j, vfmaq_f32(vld1q_f32(norm.bias + j), vld1q_f32(out + j),
                                     vld1q_f32(norm.weight + j)));
}

// Transpose four rows so each SIMD lane reduces one row in the same
// left-to-right order as normalize(), including the initial zero.
inline float32x4_t add_lanes4(float32x4_t sum, const float32x4_t *a) {
    auto x = vtrnq_f32(a[0], a[1]);
    auto y = vtrnq_f32(a[2], a[3]);
    sum = vaddq_f32(sum, vcombine_f32(vget_low_f32(x.val[0]), vget_low_f32(y.val[0])));
    sum = vaddq_f32(sum, vcombine_f32(vget_low_f32(x.val[1]), vget_low_f32(y.val[1])));
    sum = vaddq_f32(sum, vcombine_f32(vget_high_f32(x.val[0]), vget_high_f32(y.val[0])));
    return vaddq_f32(sum, vcombine_f32(vget_high_f32(x.val[1]), vget_high_f32(y.val[1])));
}

template <bool Modulate>
inline void affine4(const float *const *x, float *out, const float *const *mod, affine norm) {
    float32x4_t lo[4] = {}, hi[4] = {};
#pragma clang loop unroll_count(2)
    for (int k = 0; k < 64; k += 8) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            lo[r] += vld1q_f32(x[r] + k);
            hi[r] += vld1q_f32(x[r] + k + 4);
        }
    }
    auto mean = add_lanes4(add_lanes4(vdupq_n_f32(0), lo), hi) * (1.f / 64);
    float32x4_t m[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        m[r] = vdupq_n_f32(mean[r]);
        lo[r] = hi[r] = vdupq_n_f32(0);
    }
#pragma clang loop unroll_count(2)
    for (int k = 0; k < 64; k += 8) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            float32x4_t a = vld1q_f32(x[r] + k) - m[r], b = vld1q_f32(x[r] + k + 4) - m[r];
            lo[r] = vfmaq_f32(lo[r], a, a);
            hi[r] = vfmaq_f32(hi[r], b, b);
        }
    }
    auto var = add_lanes4(add_lanes4(vdupq_n_f32(0), lo), hi);
    auto inv =
        vdivq_f32(vdupq_n_f32(1.f),
                  vsqrtq_f32(vfmaq_n_f32(vdupq_n_f32(Modulate ? 1e-6f : 1e-5f), var, 1.f / 64)));
    // Visit the same four channels in each row before advancing. Each
    // store follows its own input load, including the in-place second pass.
#pragma clang loop unroll(disable)
    for (int k = 0; k < 64; k += 4) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            float32x4_t z = vmulq_n_f32(vld1q_f32(x[r] + k) - m[r], inv[r]);
            auto scale = Modulate ? vaddq_f32(vdupq_n_f32(1.f), vld1q_f32(mod[r] + k + 64))
                                  : vld1q_f32(norm.weight + k);
            auto bias = Modulate ? vld1q_f32(mod[r] + k) : vld1q_f32(norm.bias + k);
            vst1q_f32(out + r * 64 + k, vfmaq_f32(bias, z, scale));
        }
    }
}

// Four independently addressed FP32 rows of 64 values and four required
// [shift, scale] pairs. The caller owns all float-aligned storage. Output
// is disjoint, packed [4,64] and doubles as scratch for the second stage.
inline void condition4(const float *const *x, float *out, const float *const *mod, affine norm) {
    affine4<true>(x, out, mod, norm);
    const float *y[4] = {out, out + 64, out + 128, out + 192};
    affine4<false>(y, out, mod, norm);
}
} // namespace jepa::kernels::cpu::arm
