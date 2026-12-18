#pragma once
#include <immintrin.h>

namespace jepa::avx512 {
// Two read-only contiguous FP32 vectors of length 64, no alignment or
// scratch requirement. Match attention_dot's 16 FP64 lanes and reduction
// tree. Each FP32 product is exact in double, including subnormal inputs
// under the default floating-point environment.
inline double dot64(const float *q, const float *k) {
    __m512d lo = _mm512_setzero_pd(), hi = lo;
#pragma GCC unroll 4
    for (int j = 0; j < 64; j += 16) {
        lo = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q + j)),
                             _mm512_cvtps_pd(_mm256_loadu_ps(k + j)), lo);
        hi = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q + j + 8)),
                             _mm512_cvtps_pd(_mm256_loadu_ps(k + j + 8)), hi);
    }
    const auto eight = _mm512_add_pd(lo, hi);
    const auto four =
        _mm256_add_pd(_mm512_castpd512_pd256(eight), _mm512_extractf64x4_pd(eight, 1));
    const auto two = _mm_add_pd(_mm256_castpd256_pd128(four), _mm256_extractf128_pd(four, 1));
    return _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two)));
}
} // namespace jepa::avx512
