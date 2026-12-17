#pragma once
#include "../gelu.h"
#include <arm_neon.h>

namespace jepa::neon {
// One contiguous FP32 activation row and a disjoint bias row or scalar.
// Broadcast selects one shared bias for all entries of a single channel.
// Preserve the scalar polynomial's Horner order. Mask the magnitude before
// multiplying so an infinite input cannot turn the zero correction into NaN.
template <int Width, bool Broadcast = false> inline void gelu_bias(float *row, const float *bias) {
    static_assert(Width > 0 && Width % 4 == 0);
    const auto zero = vdupq_n_f32(0.f);
    const auto six = vdupq_n_f32(6.f);
#ifdef __clang__
#pragma clang loop unroll_count(8)
#endif
    for (int j = 0; j < Width; j += 4) {
        const auto b = Broadcast ? vdupq_n_f32(*bias) : vld1q_f32(bias + j);
        const auto x = vaddq_f32(vld1q_f32(row + j), b);
        const auto a = vabsq_f32(x);
        const auto u = vsubq_f32(vminq_f32(a, six), vdupq_n_f32(3.f));
        auto p = vdupq_n_f32(gelu_coeff[8]);
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int k = 7; k >= 0; --k)
            p = vfmaq_f32(vdupq_n_f32(gelu_coeff[k]), p, u);
        p = vmulq_f32(p, p);
        p = vmulq_f32(p, p);
        p = vmulq_f32(p, p);
        const auto scale = vbslq_f32(vcltq_f32(a, six), vmulq_n_f32(a, .5f), zero);
        vst1q_f32(row + j, vsubq_f32(vmaxq_f32(x, zero), vmulq_f32(scale, p)));
    }
}
} // namespace jepa::neon
