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
} // namespace jepa::kernels::cpu::arm
