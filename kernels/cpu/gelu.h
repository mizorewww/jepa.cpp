#pragma once
#include <cmath>
#include <cstddef>

namespace jepa {
// Approximate erfc(|x| / sqrt(2))^(1/8) on [0,6] in powers of |x|-3.
// Weighted least squares over 40001 uniform points, weight 0.005 + |x|*erfc^(7/8).
// Three squarings recover the tail. Beyond six the GELU correction is below 6e-9.
inline constexpr float gelu_coeff[] = {4.7743712577e-01f, -1.9593372666e-01f, 1.2472216038e-02f,
                                       5.5701084993e-03f, -7.9123967946e-04f, -9.2619301254e-05f,
                                       2.3814584498e-05f, 3.3354543133e-07f,  -3.2656277084e-07f};

inline void gelu_rows(const float *src, float *dst, size_t count, const float *bias = nullptr) {
    for (size_t i = 0; i < count; ++i) {
        const float x = bias ? src[i] + bias[i] : src[i], a = std::abs(x);
        const float u = (a < 6.f ? a : 6.f) - 3.f;
        float p = gelu_coeff[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int k = 7; k >= 0; --k)
            p = p * u + gelu_coeff[k];
        p *= p;
        p *= p;
        p *= p;
        dst[i] = (x < 0.f ? 0.f : x) - (a < 6.f ? 0.5f * a * p : 0.f);
    }
}
} // namespace jepa
