#pragma once
#include "../gelu.h"
#include <algorithm>
#include <cstddef>
#include <immintrin.h>

namespace jepa::avx2 {

// Pack [n, k] row-major weights into 16-channel panels: [n/16, k, 16].
// Each k step reads 64 bytes (one cache line = two 256-bit AVX2 vectors).
inline void pack16(const float *weight, float *panel, size_t n, size_t k) {
    for (size_t j = 0; j < n; j += 16)
        for (size_t i = 0; i < k; ++i)
            for (size_t c = 0; c < 16; ++c)
                panel[j * k + i * 16 + c] = weight[(j + c) * k + i];
}

// Pack MLP down projection [n, k] slice-major in 32-input-channel tiles:
// [k/32, n/16, 32, 16]. Keeps each 32-channel fused contraction 100% contiguous
// in L1d cache (8 KiB for n=64) with zero stride thrashing across large k.
inline void pack_mlp_down(const float *weight, float *panel, size_t n, size_t k) {
    constexpr size_t tile = 32;
    for (size_t h = 0; h < k; h += tile) {
        float *dst = panel + h * n;
        for (size_t j = 0; j < n; j += 16)
            for (size_t i = 0; i < tile; ++i)
                for (size_t c = 0; c < 16; ++c)
                    dst[j * tile + i * 16 + c] = weight[(j + c) * k + (h + i)];
    }
}

// Branchless exact-accuracy (<6e-9 on [0,6]) AVX2 GELU using the repo's
// degree-8 polynomial for erfc(|x|/sqrt(2))^(1/8) with three squarings.
// Preserves NaN and +-inf semantics via vmaxps(zero, x).
inline __m256 gelu_vec(__m256 x) {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto zero = _mm256_setzero_ps();
    const auto six = _mm256_set1_ps(6.0f);
    const auto three = _mm256_set1_ps(3.0f);
    const auto a = _mm256_andnot_ps(sign, x);
    const auto keep = _mm256_cmp_ps(a, six, _CMP_LT_OQ);
    const auto m = _mm256_and_ps(keep, a);
    const auto u = _mm256_sub_ps(m, three);
    auto p = _mm256_set1_ps(jepa::gelu_coeff[8]);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[7]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[6]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[5]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[4]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[3]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[2]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[1]));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(jepa::gelu_coeff[0]));
    p = _mm256_mul_ps(p, p);
    p = _mm256_mul_ps(p, p);
    p = _mm256_mul_ps(p, p);
    const auto scale = _mm256_mul_ps(m, _mm256_set1_ps(0.5f));
    return _mm256_fnmadd_ps(scale, p, _mm256_max_ps(zero, x));
}

// Interleave 4 vectors to hide 4-5 cycle FMA latency completely on AVX2.
inline void activate4(__m256 &v0, __m256 &v1, __m256 &v2, __m256 &v3) {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto zero = _mm256_setzero_ps();
    const auto six = _mm256_set1_ps(6.0f);
    const auto three = _mm256_set1_ps(3.0f);
    const auto half = _mm256_set1_ps(0.5f);
    auto a0 = _mm256_andnot_ps(sign, v0), a1 = _mm256_andnot_ps(sign, v1);
    auto a2 = _mm256_andnot_ps(sign, v2), a3 = _mm256_andnot_ps(sign, v3);
    auto m0 = _mm256_and_ps(_mm256_cmp_ps(a0, six, _CMP_LT_OQ), a0);
    auto m1 = _mm256_and_ps(_mm256_cmp_ps(a1, six, _CMP_LT_OQ), a1);
    auto m2 = _mm256_and_ps(_mm256_cmp_ps(a2, six, _CMP_LT_OQ), a2);
    auto m3 = _mm256_and_ps(_mm256_cmp_ps(a3, six, _CMP_LT_OQ), a3);
    auto u0 = _mm256_sub_ps(m0, three), u1 = _mm256_sub_ps(m1, three);
    auto u2 = _mm256_sub_ps(m2, three), u3 = _mm256_sub_ps(m3, three);
    const auto c8 = _mm256_set1_ps(jepa::gelu_coeff[8]);
    auto p0 = c8, p1 = c8, p2 = c8, p3 = c8;
#pragma GCC unroll 8
    for (int k = 7; k >= 0; --k) {
        const auto c = _mm256_set1_ps(jepa::gelu_coeff[k]);
        p0 = _mm256_fmadd_ps(p0, u0, c);
        p1 = _mm256_fmadd_ps(p1, u1, c);
        p2 = _mm256_fmadd_ps(p2, u2, c);
        p3 = _mm256_fmadd_ps(p3, u3, c);
    }
    for (int s = 0; s < 3; ++s) {
        p0 = _mm256_mul_ps(p0, p0);
        p1 = _mm256_mul_ps(p1, p1);
        p2 = _mm256_mul_ps(p2, p2);
        p3 = _mm256_mul_ps(p3, p3);
    }
    v0 = _mm256_fnmadd_ps(_mm256_mul_ps(m0, half), p0, _mm256_max_ps(zero, v0));
    v1 = _mm256_fnmadd_ps(_mm256_mul_ps(m1, half), p1, _mm256_max_ps(zero, v1));
    v2 = _mm256_fnmadd_ps(_mm256_mul_ps(m2, half), p2, _mm256_max_ps(zero, v2));
    v3 = _mm256_fnmadd_ps(_mm256_mul_ps(m3, half), p3, _mm256_max_ps(zero, v3));
}

// Micro-kernel: Rows x 16 output tile (Rows in 1..6 -> at most 12 accum + 2 w + 1 a = 15 YMMs).
// Zero register spilling on x86-64 AVX2 (16 YMM registers).
template <int Rows, size_t StaticK, bool Activate, bool Accumulate = false>
inline void kernel_rx16(const float *__restrict x, const float *__restrict panel,
                        const float *__restrict bias, float *__restrict y, size_t n_stride,
                        size_t k_runtime, size_t x_stride = 0) {
    static_assert(Rows >= 1 && Rows <= 6);
    const size_t k = StaticK ? StaticK : k_runtime;
    const size_t xs = x_stride ? x_stride : k;
    __m256 lo[Rows], hi[Rows];
    if constexpr (Accumulate) {
#pragma GCC unroll 6
        for (int r = 0; r < Rows; ++r) {
            lo[r] = _mm256_loadu_ps(y + r * n_stride);
            hi[r] = _mm256_loadu_ps(y + r * n_stride + 8);
        }
    } else if (bias) {
        const auto b0 = _mm256_loadu_ps(bias);
        const auto b1 = _mm256_loadu_ps(bias + 8);
#pragma GCC unroll 6
        for (int r = 0; r < Rows; ++r) {
            lo[r] = b0;
            hi[r] = b1;
        }
    } else {
        const auto z = _mm256_setzero_ps();
#pragma GCC unroll 6
        for (int r = 0; r < Rows; ++r) {
            lo[r] = z;
            hi[r] = z;
        }
    }

    size_t i = 0;
    if constexpr (StaticK && (StaticK % 4 == 0)) {
        for (; i < StaticK; i += 4) {
#pragma GCC unroll 4
            for (size_t u = 0; u < 4; ++u) {
                const float *w = panel + (i + u) * 16;
                const auto w0 = _mm256_loadu_ps(w);
                const auto w1 = _mm256_loadu_ps(w + 8);
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r) {
                    const auto a = _mm256_broadcast_ss(x + r * xs + i + u);
                    lo[r] = _mm256_fmadd_ps(a, w0, lo[r]);
                    hi[r] = _mm256_fmadd_ps(a, w1, hi[r]);
                }
            }
        }
    } else {
        for (; i + 4 <= k; i += 4) {
#pragma GCC unroll 4
            for (size_t u = 0; u < 4; ++u) {
                const float *w = panel + (i + u) * 16;
                const auto w0 = _mm256_loadu_ps(w);
                const auto w1 = _mm256_loadu_ps(w + 8);
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r) {
                    const auto a = _mm256_broadcast_ss(x + r * xs + i + u);
                    lo[r] = _mm256_fmadd_ps(a, w0, lo[r]);
                    hi[r] = _mm256_fmadd_ps(a, w1, hi[r]);
                }
            }
        }
        for (; i < k; ++i) {
            const float *w = panel + i * 16;
            const auto w0 = _mm256_loadu_ps(w);
            const auto w1 = _mm256_loadu_ps(w + 8);
#pragma GCC unroll 6
            for (int r = 0; r < Rows; ++r) {
                const auto a = _mm256_broadcast_ss(x + r * xs + i);
                lo[r] = _mm256_fmadd_ps(a, w0, lo[r]);
                hi[r] = _mm256_fmadd_ps(a, w1, hi[r]);
            }
        }
    }

    if constexpr (Activate) {
        if constexpr (Rows >= 2) {
            for (int r = 0; r + 1 < Rows; r += 2)
                activate4(lo[r], hi[r], lo[r + 1], hi[r + 1]);
            if constexpr (Rows % 2 == 1) {
                lo[Rows - 1] = gelu_vec(lo[Rows - 1]);
                hi[Rows - 1] = gelu_vec(hi[Rows - 1]);
            }
        } else {
            lo[0] = gelu_vec(lo[0]);
            hi[0] = gelu_vec(hi[0]);
        }
    }

#pragma GCC unroll 6
    for (int r = 0; r < Rows; ++r) {
        _mm256_storeu_ps(y + r * n_stride, lo[r]);
        _mm256_storeu_ps(y + r * n_stride + 8, hi[r]);
    }
}

// Dispatch exact tail row counts (1..5) without padding waste.
template <size_t StaticK, bool Activate, bool Accumulate = false>
inline void kernel_tail16(size_t rem, const float *x, const float *panel, const float *bias,
                          float *y, size_t n_stride, size_t k_runtime, size_t x_stride = 0) {
    switch (rem) {
    case 5:
        kernel_rx16<5, StaticK, Activate, Accumulate>(x, panel, bias, y, n_stride, k_runtime,
                                                      x_stride);
        break;
    case 4:
        kernel_rx16<4, StaticK, Activate, Accumulate>(x, panel, bias, y, n_stride, k_runtime,
                                                      x_stride);
        break;
    case 3:
        kernel_rx16<3, StaticK, Activate, Accumulate>(x, panel, bias, y, n_stride, k_runtime,
                                                      x_stride);
        break;
    case 2:
        kernel_rx16<2, StaticK, Activate, Accumulate>(x, panel, bias, y, n_stride, k_runtime,
                                                      x_stride);
        break;
    case 1:
        kernel_rx16<1, StaticK, Activate, Accumulate>(x, panel, bias, y, n_stride, k_runtime,
                                                      x_stride);
        break;
    default:
        break;
    }
}

// Single-threaded exact projection for any row count m, n % 16 == 0.
template <bool Activate = false, size_t StaticK = 0>
inline void project_st(const float *x, const float *panels, const float *bias, float *y, size_t m,
                       size_t n, size_t k_runtime, size_t x_stride = 0) {
    const size_t k = StaticK ? StaticK : k_runtime;
    const size_t xs = x_stride ? x_stride : k;
    for (size_t col = 0; col < n; col += 16) {
        const float *p = panels + col * k;
        const float *b = bias ? bias + col : nullptr;
        size_t r = 0;
        for (; r + 6 <= m; r += 6)
            kernel_rx16<6, StaticK, Activate, false>(x + r * xs, p, b, y + r * n + col, n, k, xs);
        if (r < m)
            kernel_tail16<StaticK, Activate, false>(m - r, x + r * xs, p, b, y + r * n + col, n, k,
                                                    xs);
    }
}

inline void project_st_dispatch(const float *x, const float *panels, const float *bias, float *y,
                                size_t m, size_t n, size_t k, size_t x_stride = 0) {
    if (k == 64)
        project_st<false, 64>(x, panels, bias, y, m, n, 64, x_stride);
    else if (k == 256)
        project_st<false, 256>(x, panels, bias, y, m, n, 256, x_stride);
    else if (k == 2)
        project_st<false, 2>(x, panels, bias, y, m, n, 2, x_stride);
    else
        project_st<false, 0>(x, panels, bias, y, m, n, k, x_stride);
}

// Multi-threaded general projection for ggml graph integration (n % 16 == 0).
template <bool Activate = false, size_t StaticK = 0>
inline void project_mt(const float *x, const float *panels, const float *bias, float *y, size_t m,
                       size_t n, size_t k_runtime, int tid, int threads) {
    const size_t k = StaticK ? StaticK : k_runtime;
    const size_t n_panels = n / 16;
    const size_t start = n_panels * tid / threads;
    const size_t end = n_panels * (tid + 1) / threads;
    for (size_t jp = start; jp < end; ++jp) {
        const size_t col = jp * 16;
        const float *p = panels + col * k;
        const float *b = bias ? bias + col : nullptr;
        size_t r = 0;
        for (; r + 6 <= m; r += 6)
            kernel_rx16<6, StaticK, Activate, false>(x + r * k, p, b, y + r * n + col, n, k);
        if (r < m)
            kernel_tail16<StaticK, Activate, false>(m - r, x + r * k, p, b, y + r * n + col, n, k);
    }
}

// Fused L1-resident MLP: [rows, 64] -> [rows, W] (GELU) -> [rows, 64].
// Works for ANY hidden width W multiple of 32 (e.g., 64, 128, 256, 2048).
// Outer loop over h keeps up_h (8 KiB) + down_h (8 KiB) locked in L1d cache
// across all row blocks (streaming RB=24 rows = 3 KiB hidden tile through L1d)!
inline constexpr size_t mlp_tile = 32;
inline void mlp_fused(size_t rows, size_t width_h, const float *x, const float *up,
                      const float *up_bias, const float *down_sliced, const float *down_bias,
                      float *hidden, float *out) {
    constexpr size_t RB = 24;
    for (size_t h = 0; h < width_h; h += mlp_tile) {
        const float *up_h = up + h * 64;
        const float *ub_h = up_bias + h;
        const float *dn_h = down_sliced + h * 64;
        const bool first_h = (h == 0);
        for (size_t r0 = 0; r0 < rows; r0 += RB) {
            const size_t rb = std::min(RB, rows - r0);
            const float *xb = x + r0 * 64;
            float *ob = out + r0 * 64;
            // Expand [rb, 64] x [64, 32] + bias + GELU -> hidden[rb, 32]
            for (size_t c = 0; c < mlp_tile; c += 16) {
                const float *p = up_h + c * 64;
                const float *b = ub_h + c;
                size_t r = 0;
                for (; r + 6 <= rb; r += 6)
                    kernel_rx16<6, 64, true, false>(xb + r * 64, p, b, hidden + r * mlp_tile + c,
                                                    mlp_tile, 64);
                if (r < rb)
                    kernel_tail16<64, true, false>(rb - r, xb + r * 64, p, b,
                                                   hidden + r * mlp_tile + c, mlp_tile, 64);
            }
            // Contract hidden[rb, 32] x down_sliced[h, 4, 32, 16] -> ob[rb, 64]
            if (first_h) {
                for (size_t col = 0; col < 64; col += 16) {
                    const float *p = dn_h + col * mlp_tile;
                    const float *b = down_bias + col;
                    size_t r = 0;
                    for (; r + 6 <= rb; r += 6)
                        kernel_rx16<6, mlp_tile, false, false>(hidden + r * mlp_tile, p, b,
                                                               ob + r * 64 + col, 64, mlp_tile);
                    if (r < rb)
                        kernel_tail16<mlp_tile, false, false>(rb - r, hidden + r * mlp_tile, p, b,
                                                              ob + r * 64 + col, 64, mlp_tile);
                }
            } else {
                for (size_t col = 0; col < 64; col += 16) {
                    const float *p = dn_h + col * mlp_tile;
                    size_t r = 0;
                    for (; r + 6 <= rb; r += 6)
                        kernel_rx16<6, mlp_tile, false, true>(hidden + r * mlp_tile, p, nullptr,
                                                              ob + r * 64 + col, 64, mlp_tile);
                    if (r < rb)
                        kernel_tail16<mlp_tile, false, true>(rb - r, hidden + r * mlp_tile, p,
                                                             nullptr, ob + r * 64 + col, 64,
                                                             mlp_tile);
                }
            }
        }
    }
}

// Exact FP64 dot product of length 64 matching jepa::attention_dot bit-for-bit.
inline double dot64(const float *q, const float *k) {
    __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
#pragma GCC unroll 4
    for (int j = 0; j < 64; j += 16) {
        a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + j)),
                             _mm256_cvtps_pd(_mm_loadu_ps(k + j)), a0);
        a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + j + 4)),
                             _mm256_cvtps_pd(_mm_loadu_ps(k + j + 4)), a1);
        a2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + j + 8)),
                             _mm256_cvtps_pd(_mm_loadu_ps(k + j + 8)), a2);
        a3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q + j + 12)),
                             _mm256_cvtps_pd(_mm_loadu_ps(k + j + 12)), a3);
    }
    const auto s0 = _mm256_add_pd(a0, a2);
    const auto s1 = _mm256_add_pd(a1, a3);
    const auto s = _mm256_add_pd(s0, s1);
    const auto lo = _mm256_castpd256_pd128(s);
    const auto hi = _mm256_extractf128_pd(s, 1);
    const auto two = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two)));
}

} // namespace jepa::avx2
