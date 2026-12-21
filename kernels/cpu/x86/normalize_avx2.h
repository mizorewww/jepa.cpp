#pragma once
#include "../../common/score.h"
#include <cmath>
#include <immintrin.h>

namespace jepa::kernels::cpu::x86_avx2 {

inline __m128 sum4(const __m256 *v) {
    auto reduce = [](__m128 t, __m128 a, __m128 b, __m128 c, __m128 d) {
        _MM_TRANSPOSE4_PS(a, b, c, d);
        return _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(t, a), b), c), d);
    };
    auto s = reduce(_mm_setzero_ps(), _mm256_castps256_ps128(v[0]), _mm256_castps256_ps128(v[1]),
                    _mm256_castps256_ps128(v[2]), _mm256_castps256_ps128(v[3]));
    return reduce(s, _mm256_extractf128_ps(v[0], 1), _mm256_extractf128_ps(v[1], 1),
                  _mm256_extractf128_ps(v[2], 1), _mm256_extractf128_ps(v[3], 1));
}

template <bool Modulate>
inline void affine4(const float *const *x, float *out, const float *const *mod, affine norm) {
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps()};
    __m256 ss[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps()};
#pragma GCC unroll 8
    for (int i = 0; i < 64; i += 8)
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
            sum[r] = _mm256_add_ps(sum[r], _mm256_loadu_ps(x[r] + i));
    const auto scale = _mm_set1_ps(1.f / 64.f);
    alignas(16) float means[4], inv[4];
    _mm_store_ps(means, _mm_mul_ps(sum4(sum), scale));
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r) {
        const auto m = _mm256_set1_ps(means[r]);
#pragma GCC unroll 8
        for (int i = 0; i < 64; i += 8) {
            const auto d = _mm256_sub_ps(_mm256_loadu_ps(x[r] + i), m);
            ss[r] = _mm256_fmadd_ps(d, d, ss[r]);
        }
    }
    const auto var =
        _mm_add_ps(_mm_mul_ps(sum4(ss), scale), _mm_set1_ps(Modulate ? 1e-6f : 1e-5f));
    _mm_store_ps(inv, _mm_div_ps(_mm_set1_ps(1.f), _mm_sqrt_ps(var)));
    const auto one = _mm256_set1_ps(1.f);
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r) {
        const auto m = _mm256_set1_ps(means[r]);
        const auto a = _mm256_set1_ps(inv[r]);
#pragma GCC unroll 8
        for (int i = 0; i < 64; i += 8) {
            const auto y = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x[r] + i), m), a);
            const auto g = Modulate ? _mm256_add_ps(one, _mm256_loadu_ps(mod[r] + 64 + i))
                                    : _mm256_loadu_ps(norm.weight + i);
            const auto b = _mm256_loadu_ps((Modulate ? mod[r] : norm.bias) + i);
            _mm256_storeu_ps(out + r * 64 + i, _mm256_fmadd_ps(y, g, b));
        }
    }
}

inline void condition4(const float *const *x, float *out, const float *const *mod, affine norm) {
    affine4<true>(x, out, mod, norm);
    const float *y[4] = {out, out + 64, out + 128, out + 192};
    affine4<false>(y, out, mod, norm);
}

inline void condition1(const float *x, float *out, const float *mod, affine norm) {
    auto norm64 = [](const float *src, float *dst, float eps, const float *g, const float *b,
                     bool add_one) {
        __m256 v[8];
        __m256 sum = _mm256_setzero_ps();
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            v[i] = _mm256_loadu_ps(src + i * 8);
            sum = _mm256_add_ps(sum, v[i]);
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, sum);
        float mean = 0.f;
        for (float f : lanes)
            mean += f;
        mean /= 64.f;
        const auto mv = _mm256_set1_ps(mean);
        __m256 ss = _mm256_setzero_ps();
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            v[i] = _mm256_sub_ps(v[i], mv);
            ss = _mm256_fmadd_ps(v[i], v[i], ss);
        }
        _mm256_store_ps(lanes, ss);
        float var = 0.f;
        for (float f : lanes)
            var += f;
        const auto inv = _mm256_set1_ps(1.f / std::sqrt(var / 64.f + eps));
        const auto one = _mm256_set1_ps(1.f);
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            const auto y = _mm256_mul_ps(v[i], inv);
            const auto gain = add_one ? _mm256_add_ps(one, _mm256_loadu_ps(g + i * 8))
                                      : _mm256_loadu_ps(g + i * 8);
            _mm256_storeu_ps(dst + i * 8, _mm256_fmadd_ps(y, gain, _mm256_loadu_ps(b + i * 8)));
        }
    };
    if (mod) {
        norm64(x, out, 1e-6f, mod + 64, mod, true);
        x = out;
    }
    norm64(x, out, 1e-5f, norm.weight, norm.bias, false);
}

} // namespace jepa::kernels::cpu::x86_avx2
