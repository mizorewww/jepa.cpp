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
    const auto six = vreinterpretq_u32_f32(vdupq_n_f32(6.f));
    // Advance independent Horner chains together to hide FMA latency.
    // Keep at most five sets of x, magnitude, u and p live alongside the
    // coefficients. The 48-row tile then runs three groups of four chains.
    constexpr int group = [] {
        for (int n = 5; n > 1; --n)
            if (Width % (4 * n) == 0)
                return n;
        return 1;
    }();
    for (int j = 0; j < Width; j += 4 * group) {
        float32x4_t x[group], magnitude[group], u[group], p[group];
        for (int i = 0; i < group; ++i) {
            const auto b = Broadcast ? vdupq_n_f32(*bias) : vld1q_f32(bias + j + 4 * i);
            x[i] = vaddq_f32(vld1q_f32(row + j + 4 * i), b);
            // After abs, unsigned FP32 bits sort in magnitude order. Zeroing
            // the tail bounds the polynomial input and removes its correction.
            const auto bits = vreinterpretq_u32_f32(vabsq_f32(x[i]));
            magnitude[i] = vreinterpretq_f32_u32(vandq_u32(bits, vcltq_u32(bits, six)));
            u[i] = vsubq_f32(magnitude[i], vdupq_n_f32(3.f));
            p[i] = vdupq_n_f32(gelu_coeff[8]);
        }
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int k = 7; k >= 0; --k)
            for (int i = 0; i < group; ++i)
                p[i] = vfmaq_f32(vdupq_n_f32(gelu_coeff[k]), p[i], u[i]);
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < group; ++i)
                p[i] = vmulq_f32(p[i], p[i]);
        for (int i = 0; i < group; ++i) {
            const auto scale = vmulq_n_f32(magnitude[i], .5f);
            // Round the FP32 tail correction and subtraction only once.
            vst1q_f32(row + j + 4 * i, vfmsq_f32(vmaxq_f32(x[i], zero), scale, p[i]));
        }
    }
}
} // namespace jepa::neon
