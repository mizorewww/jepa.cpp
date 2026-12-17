#pragma once
#include <arm_neon.h>

namespace jepa::neon {
// Approximate Phi(-a)^(1/8) in powers of a = abs(x). The half factor in
// erfc(a/sqrt(2))/2 is folded into the fit. See docs/performance.md.
inline constexpr float tail_coeff[] = {9.17003989e-01f,  -9.14571583e-02f, -3.19292061e-02f,
                                       -6.69618137e-04f, 1.50178128e-03f,  3.59017467e-05f,
                                       -6.08199553e-05f, 7.58226906e-06f,  -3.03467232e-07f};

// One contiguous FP32 activation row and a disjoint bias row or scalar.
// Broadcast selects one shared bias for all entries of a single channel.
// Evaluate in FP32 with fused Horner steps. Mask the magnitude before
// multiplying so an infinite input cannot turn the zero correction into NaN.
template <int Width, bool Broadcast = false> inline void gelu_bias(float *row, const float *bias) {
    static_assert(Width > 0 && Width % 4 == 0);
    const auto zero = vdupq_n_f32(0.f);
    const auto six = vreinterpretq_u32_f32(vdupq_n_f32(6.f));
    // Advance independent Horner chains together to hide FMA latency.
    // Keep at most five sets of x, magnitude and p live alongside the
    // coefficients. The 48-row tile then runs three groups of four chains.
    constexpr int group = [] {
        for (int n = 5; n > 1; --n)
            if (Width % (4 * n) == 0)
                return n;
        return 1;
    }();
    for (int j = 0; j < Width; j += 4 * group) {
        float32x4_t x[group], magnitude[group], p[group];
        for (int i = 0; i < group; ++i) {
            const auto b = Broadcast ? vdupq_n_f32(*bias) : vld1q_f32(bias + j + 4 * i);
            x[i] = vaddq_f32(vld1q_f32(row + j + 4 * i), b);
            // After abs, unsigned FP32 bits sort in magnitude order. Zeroing
            // the tail bounds the polynomial input and removes its correction.
            const auto bits = vreinterpretq_u32_f32(vabsq_f32(x[i]));
            magnitude[i] = vreinterpretq_f32_u32(vandq_u32(bits, vcltq_u32(bits, six)));
            p[i] = vdupq_n_f32(tail_coeff[8]);
        }
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int k = 7; k >= 0; --k)
            for (int i = 0; i < group; ++i)
                p[i] = vfmaq_f32(vdupq_n_f32(tail_coeff[k]), p[i], magnitude[i]);
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < group; ++i)
                p[i] = vmulq_f32(p[i], p[i]);
        for (int i = 0; i < group; ++i) {
            // Round the FP32 tail correction and subtraction only once.
            vst1q_f32(row + j + 4 * i, vfmsq_f32(vmaxq_f32(x[i], zero), magnitude[i], p[i]));
        }
    }
}
} // namespace jepa::neon
