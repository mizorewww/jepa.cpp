#pragma once
#include "gelu.h"
#include <algorithm>
#include <cstddef>
#include <immintrin.h>

namespace jepa::avx512 {
// An output panel holds 32 adjacent channels for every input coordinate.
inline void pack(const float *weight, float *panel, size_t n, size_t k) {
    for (size_t j = 0; j < n; j += 32)
        for (size_t i = 0; i < k; ++i)
            for (size_t c = 0; c < 32; ++c)
                panel[(j * k) + i * 32 + c] = weight[(j + c) * k + i];
}

// Interleave four independent Horner chains to hide FMA latency.
inline void activate4(__m512 *values) {
    __m512 p[4], u[4];
    __mmask16 live[4];
    const auto z = _mm512_setzero_ps();
    for (int i = 0; i < 4; ++i) {
        const auto a = _mm512_abs_ps(values[i]);
        live[i] = _mm512_cmp_ps_mask(a, z, _CMP_GT_OQ) &
                  _mm512_cmp_ps_mask(a, _mm512_set1_ps(6.f), _CMP_LT_OQ);
        u[i] = _mm512_maskz_sub_ps(live[i], a, _mm512_set1_ps(3.f));
        values[i] = _mm512_max_ps(z, values[i]);
        p[i] = _mm512_set1_ps(gelu_coeff[19]);
    }
#pragma GCC unroll 19
    for (int k = 18; k >= 0; --k) {
        auto c = _mm512_set1_ps(gelu_coeff[k]);
        for (int i = 0; i < 4; ++i)
            p[i] = _mm512_fmadd_ps(p[i], u[i], c);
    }
    for (int i = 0; i < 4; ++i)
        values[i] = _mm512_mask_add_ps(values[i], live[i], values[i], p[i]);
}

// The dispatcher guarantees complete 8 x 32 tiles. Each worker owns disjoint
// output tiles and retains its partial sums across contiguous K panels.
template <bool activate = false>
inline void project(const float *x, const float *panels, const float *bias, float *y, size_t m,
                    size_t n, size_t k, int tid, int threads) {
    const size_t tiles = m / 8, total = tiles * (n / 32), end = total * (tid + 1) / threads;
    for (size_t tile = total * tid / threads; tile < end;) {
        const size_t col = (tile / tiles) * 32, first = tile % tiles;
        const size_t blocks = std::min({tiles - first, end - tile, size_t(6)});
        for (size_t start = 0; start < k; start += 128) {
            const size_t stop = std::min(k, start + 128);
            for (size_t b = first; b < first + blocks; ++b) {
                auto *dst = y + b * 8 * n + col;
                __m512 lo[8], hi[8];
                for (int r = 0; r < 8; ++r) {
                    lo[r] = start  ? _mm512_loadu_ps(dst + r * n)
                            : bias ? _mm512_loadu_ps(bias + col)
                                   : _mm512_setzero_ps();
                    hi[r] = start  ? _mm512_loadu_ps(dst + r * n + 16)
                            : bias ? _mm512_loadu_ps(bias + col + 16)
                                   : _mm512_setzero_ps();
                }
                for (size_t i = start; i < stop; ++i) {
                    const float *w = panels + col * k + i * 32;
                    const auto w0 = _mm512_loadu_ps(w), w1 = _mm512_loadu_ps(w + 16);
#pragma GCC unroll 8
                    for (int r = 0; r < 8; ++r) {
                        const auto a = _mm512_set1_ps(x[(b * 8 + r) * k + i]);
                        lo[r] = _mm512_fmadd_ps(a, w0, lo[r]);
                        hi[r] = _mm512_fmadd_ps(a, w1, hi[r]);
                    }
                }
                if constexpr (activate) {
                    if (stop == k) {
                        activate4(lo);
                        activate4(lo + 4);
                        activate4(hi);
                        activate4(hi + 4);
                    }
                }
                for (int r = 0; r < 8; ++r) {
                    _mm512_storeu_ps(dst + r * n, lo[r]);
                    _mm512_storeu_ps(dst + r * n + 16, hi[r]);
                }
            }
        }
        tile += blocks;
    }
}
} // namespace jepa::avx512
