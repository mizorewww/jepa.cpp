#pragma once
#include <cmath>
#include <cstddef>

namespace jepa {
// GELU(x) = max(x,0) - |x| Phi(-|x|). Approximate only the tail term.
// Degree-19 Chebyshev interpolant on [0,6], converted to powers of |x|-3.
// Outside this interval the omitted term is below 6e-9.
inline void gelu_rows(const float *src, float *dst, size_t count) {
    constexpr float coeff[] = {
        -4.0496780104e-03f, 1.1945647266e-02f,  -1.5511827683e-02f, 1.1079619796e-02f,
        -4.0611991263e-03f, 2.1318295124e-09f,  7.7364321883e-04f,  -3.6404114516e-04f,
        4.7606407510e-05f,  2.4610958525e-05f,  -1.2865471782e-05f, 1.1966802241e-06f,
        8.8392652381e-07f,  -2.6289176427e-07f, -2.4330258091e-08f, 1.7407980483e-08f,
        -5.5677098986e-11f, -5.8846995004e-10f, 1.2874259156e-11f,  8.6976811227e-12f};
    for (size_t i = 0; i < count; ++i) {
        const float x = src[i], a = std::abs(x);
        const float u = (a < 6.f ? a : 6.f) - 3.f;
        float p = coeff[19];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 19
#endif
        for (int k = 18; k >= 0; --k)
            p = p * u + coeff[k];
        dst[i] = (x < 0.f ? 0.f : x) + ((a < 6.f && a != 0.f) ? p : 0.f);
    }
}
} // namespace jepa
