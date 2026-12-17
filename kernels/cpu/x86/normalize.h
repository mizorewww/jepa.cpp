#pragma once
#include "../../common/score.h"
#include <immintrin.h>
namespace jepa::kernels::cpu::x86 {
// Transpose four eight-lane reductions. Each SSE lane now sums one row
// from lane zero through lane seven in the portable reduction order.
inline __m128 sum4(const __m256 *v) {
    auto reduce = [](__m128 t, __m128 a, __m128 b, __m128 c, __m128 d) {
        _MM_TRANSPOSE4_PS(a, b, c, d);
        return (((t + a) + b) + c) + d;
    };
    auto s = reduce(_mm_setzero_ps(), _mm256_castps256_ps128(v[0]), _mm256_castps256_ps128(v[1]),
                    _mm256_castps256_ps128(v[2]), _mm256_castps256_ps128(v[3]));
    return reduce(s, _mm256_extractf128_ps(v[0], 1), _mm256_extractf128_ps(v[1], 1),
                  _mm256_extractf128_ps(v[2], 1), _mm256_extractf128_ps(v[3], 1));
}

template <bool Modulate>
inline void affine4(const float *const *x, float *out, const float *const *mod, affine norm) {
    __m256 sum[4] = {}, ss[4] = {};
#pragma GCC unroll 8
    for (int i = 0; i < 64; i += 8)
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
            sum[r] = _mm256_add_ps(sum[r], _mm256_loadu_ps(x[r] + i));
    const auto scale = _mm_set1_ps(1.f / 64);
    alignas(16) float means[4], inv[4];
    _mm_store_ps(means, _mm_mul_ps(sum4(sum), scale));
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r) {
        auto m = _mm256_set1_ps(means[r]);
#pragma GCC unroll 8
        for (int i = 0; i < 64; i += 8) {
            auto d = _mm256_sub_ps(_mm256_loadu_ps(x[r] + i), m);
            ss[r] = _mm256_fmadd_ps(d, d, ss[r]);
        }
    }
    auto var = _mm_add_ps(_mm_mul_ps(sum4(ss), scale), _mm_set1_ps(Modulate ? 1e-6f : 1e-5f));
    _mm_store_ps(inv, _mm_div_ps(_mm_set1_ps(1.f), _mm_sqrt_ps(var)));
#pragma GCC unroll 4
    for (int r = 0; r < 4; ++r) {
        auto m = _mm512_set1_ps(means[r]), a = _mm512_set1_ps(inv[r]);
        for (int i = 0; i < 64; i += 16) {
            auto y = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x[r] + i), m), a);
            auto g = Modulate ? _mm512_add_ps(_mm512_set1_ps(1.f), _mm512_loadu_ps(mod[r] + 64 + i))
                              : _mm512_loadu_ps(norm.weight + i);
            auto b = _mm512_loadu_ps((Modulate ? mod[r] : norm.bias) + i);
            _mm512_storeu_ps(out + r * 64 + i, _mm512_fmadd_ps(y, g, b));
        }
    }
}

// Four independent FP32 inputs of 64 floats and four [shift, scale] pairs.
// All inputs are read-only and float-aligned. The caller supplies disjoint
// output [4,64], reused in place between stages. No other workspace.
inline void condition4(const float *const *x, float *out, const float *const *mod, affine norm) {
    affine4<true>(x, out, mod, norm);
    const float *y[4] = {out, out + 64, out + 128, out + 192};
    affine4<false>(y, out, mod, norm);
}
} // namespace jepa::kernels::cpu::x86
