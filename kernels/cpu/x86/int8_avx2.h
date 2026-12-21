#pragma once
#include "avx2.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace jepa::int8_avx2 {

// Quantization range for mathematically guaranteed zero-overflow 4-step int16
// accumulation on AVX2 (without VNNI): 4 * 2 * 63 * 63 = 31,752 < 32,767.
inline constexpr int WMAX = 63;
inline constexpr int UMAX = 63;

inline __m256i loadu_si256(const void *p) {
    __m256i v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void storeu_si256(void *p, __m256i v) {
    std::memcpy(p, &v, sizeof(v));
}

struct qmatrix {
    const int8_t *q;       // Packed [N/8, K/4, 8, 4] (or slice-major for mlp_down)
    const float *scale;    // [N]
    const float *wsum;     // [N], precomputed scale[c] * sum_k q[c, k]
    const float *bias;     // [N] or nullptr
    int n, k;
};

// Pack FP32 [n, k] into symmetric W7 int8 panels: [n/8, k/4, 8, 4].
inline void pack_w7(const float *weight, int8_t *panel, float *scales, float *wsums, int n, int k) {
    std::vector<int8_t> tmp(size_t(n) * k);
    for (int c = 0; c < n; ++c) {
        const float *row = weight + size_t(c) * k;
        float amax = 0.f;
        for (int i = 0; i < k; ++i)
            amax = std::max(amax, std::abs(row[i]));
        const float s = amax > 1e-8f ? (amax / float(WMAX)) : 1.f;
        const float inv = 1.f / s;
        scales[c] = s;
        int32_t sum = 0;
        for (int i = 0; i < k; ++i) {
            int v = int(std::lrintf(row[i] * inv));
            v = std::clamp(v, -WMAX, WMAX);
            tmp[size_t(c) * k + i] = int8_t(v);
            sum += v;
        }
        wsums[c] = s * float(sum);
    }
    for (int col = 0; col < n; col += 8) {
        for (int i = 0; i < k; i += 4) {
            int8_t *dst = panel + size_t(col) * k + size_t(i) * 8;
            for (int c = 0; c < 8; ++c)
                for (int u = 0; u < 4; ++u)
                    dst[c * 4 + u] = tmp[size_t(col + c) * k + i + u];
        }
    }
}

// Pack MLP down projection [n, k] slice-major in 32-input-channel tiles:
// For each slice h in [0, k) step 32:
//   q_slice: [n/8, 32/4, 8, 4]  (each slice is n * 32 bytes = 2 KiB for n=64!)
//   wsums_slice[n]: scale[c] * sum_{i=h}^{h+31} q[c, i]
// Per-output-channel scale[c] is shared across slices so we only dequantize once per slice.
inline void pack_w7_down_sliced(const float *weight, int8_t *panel, float *scales,
                                float *wsums_sliced, int n, int k) {
    constexpr int tile = 32;
    std::vector<int8_t> tmp(size_t(n) * k);
    for (int c = 0; c < n; ++c) {
        const float *row = weight + size_t(c) * k;
        float amax = 0.f;
        for (int i = 0; i < k; ++i)
            amax = std::max(amax, std::abs(row[i]));
        const float s = amax > 1e-8f ? (amax / float(WMAX)) : 1.f;
        const float inv = 1.f / s;
        scales[c] = s;
        for (int i = 0; i < k; ++i) {
            int v = int(std::lrintf(row[i] * inv));
            tmp[size_t(c) * k + i] = int8_t(std::clamp(v, -WMAX, WMAX));
        }
    }
    const int slices = k / tile;
    for (int sl = 0; sl < slices; ++sl) {
        const int h = sl * tile;
        int8_t *dst_base = panel + size_t(sl) * n * tile;
        float *ws = wsums_sliced + size_t(sl) * n;
        for (int c = 0; c < n; ++c) {
            int32_t sum = 0;
            for (int i = 0; i < tile; ++i)
                sum += tmp[size_t(c) * k + h + i];
            ws[c] = scales[c] * float(sum);
        }
        for (int col = 0; col < n; col += 8) {
            for (int i = 0; i < tile; i += 4) {
                int8_t *dst = dst_base + size_t(col) * tile + size_t(i) * 8;
                for (int c = 0; c < 8; ++c)
                    for (int u = 0; u < 4; ++u)
                        dst[c * 4 + u] = tmp[size_t(col + c) * k + h + i + u];
            }
        }
    }
}

// Quantize contiguous FP32 [rows, k] (k % 32 == 0) -> uint8 [rows, k] in [0, UMAX],
// storing per-row xmin[r] and xscale[r].
inline void quantize_rows_u6(const float *__restrict x, uint8_t *__restrict uq,
                             float *__restrict xmin, float *__restrict xscale, size_t rows,
                             size_t k) {
    const auto perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const auto zero = _mm256_setzero_ps();
    const auto vmax_f = _mm256_set1_ps(float(UMAX));
    for (size_t r = 0; r < rows; ++r) {
        const float *row = x + r * k;
        __m256 vmin = _mm256_loadu_ps(row);
        __m256 vmax = vmin;
        for (size_t i = 8; i < k; i += 8) {
            const auto v = _mm256_loadu_ps(row + i);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        auto hmin = [](__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
            __m128 m = _mm_min_ps(lo, hi);
            m = _mm_min_ps(m, _mm_movehl_ps(m, m));
            m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
            return _mm_cvtss_f32(m);
        };
        auto hmax = [](__m256 v) {
            __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
            __m128 m = _mm_max_ps(lo, hi);
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            return _mm_cvtss_f32(m);
        };
        const float mn = hmin(vmin), mx = hmax(vmax);
        const float span = mx - mn;
        const float s = span > 1e-8f ? (span / float(UMAX)) : 1.f;
        const float inv = span > 1e-8f ? (float(UMAX) / span) : 0.f;
        xmin[r] = mn;
        xscale[r] = s;
        const auto vmn = _mm256_set1_ps(mn);
        const auto vinv = _mm256_set1_ps(inv);
        uint8_t *dst = uq + r * k;
        for (size_t i = 0; i < k; i += 32) {
            auto q8 = [&](size_t off) {
                const auto f = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + off), vmn), vinv);
                return _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(f, zero), vmax_f));
            };
            const auto i0 = q8(i), i1 = q8(i + 8), i2 = q8(i + 16), i3 = q8(i + 24);
            const auto p01 = _mm256_packus_epi32(i0, i1);
            const auto p23 = _mm256_packus_epi32(i2, i3);
            const auto p0123 = _mm256_packus_epi16(p01, p23);
            const auto ordered = _mm256_permutevar8x32_epi32(p0123, perm);
            storeu_si256(dst + i, ordered);
        }
    }
}

// Micro-kernel: Rows x 8 output channels, 4-step int16 accumulation (k % 16 == 0).
// Rows in 1..6 -> at most 6 acc + 6 s16 + 1 w + 1 a + 1 ones = 15 YMMs (zero spill!).
// Port 0 throughput on Broadwell AVX2: 51.2 ops/cycle (1.6x FP32 FMA)!
template <int Rows, size_t StaticK, bool Activate, bool Accumulate>
inline void kernel_rx8_i8(const uint8_t *__restrict uq, const float *__restrict xmin,
                          const float *__restrict xscale, const int8_t *__restrict panel,
                          const float *__restrict wscale, const float *__restrict wsum,
                          const float *__restrict bias, float *__restrict y, size_t n_stride,
                          size_t k_runtime) {
    static_assert(Rows >= 1 && Rows <= 6);
    const size_t k = StaticK ? StaticK : k_runtime;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc[Rows];
#pragma GCC unroll 6
    for (int r = 0; r < Rows; ++r)
        acc[r] = _mm256_setzero_si256();

    for (size_t i = 0; i < k; i += 16) {
        __m256i s16[Rows];
        // u = 0
        {
            const __m256i w = loadu_si256(panel + i * 8);
#pragma GCC unroll 6
            for (int r = 0; r < Rows; ++r) {
                int32_t a4;
                std::memcpy(&a4, uq + r * k + i, 4);
                s16[r] = _mm256_maddubs_epi16(_mm256_set1_epi32(a4), w);
            }
        }
        // u = 1, 2, 3 (accumulated in int16 on Ports 1/5, zero Port 0 contention!)
#pragma GCC unroll 3
        for (size_t u = 1; u < 4; ++u) {
            const __m256i w = loadu_si256(panel + (i + u * 4) * 8);
#pragma GCC unroll 6
            for (int r = 0; r < Rows; ++r) {
                int32_t a4;
                std::memcpy(&a4, uq + r * k + i + u * 4, 4);
                s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(_mm256_set1_epi32(a4), w));
            }
        }
        // Reduce int16 pairs -> int32 once per 16 K-steps!
#pragma GCC unroll 6
        for (int r = 0; r < Rows; ++r)
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(s16[r], ones16));
    }

    const __m256 vw = _mm256_loadu_ps(wscale);
    const __m256 vws = _mm256_loadu_ps(wsum);
    const __m256 vb = bias ? _mm256_loadu_ps(bias) : _mm256_setzero_ps();
    __m256 out[Rows];
#pragma GCC unroll 6
    for (int r = 0; r < Rows; ++r) {
        const __m256 f = _mm256_cvtepi32_ps(acc[r]);
        const __m256 sc = _mm256_mul_ps(_mm256_set1_ps(xscale[r]), vw);
        __m256 base = _mm256_fmadd_ps(_mm256_set1_ps(xmin[r]), vws, vb);
        if constexpr (Accumulate)
            base = _mm256_add_ps(base, _mm256_loadu_ps(y + r * n_stride));
        out[r] = _mm256_fmadd_ps(f, sc, base);
    }

    if constexpr (Activate) {
        if constexpr (Rows >= 4) {
            avx2::activate4(out[0], out[1], out[2], out[3]);
            for (int r = 4; r < Rows; ++r)
                out[r] = avx2::gelu_vec(out[r]);
        } else {
            for (int r = 0; r < Rows; ++r)
                out[r] = avx2::gelu_vec(out[r]);
        }
    }

#pragma GCC unroll 6
    for (int r = 0; r < Rows; ++r)
        _mm256_storeu_ps(y + r * n_stride, out[r]);
}

template <size_t StaticK, bool Activate, bool Accumulate>
inline void kernel_tail8_i8(size_t rem, const uint8_t *uq, const float *xmin, const float *xscale,
                            const int8_t *panel, const float *wscale, const float *wsum,
                            const float *bias, float *y, size_t n_stride, size_t k_runtime) {
    switch (rem) {
    case 5:
        kernel_rx8_i8<5, StaticK, Activate, Accumulate>(uq, xmin, xscale, panel, wscale, wsum, bias,
                                                        y, n_stride, k_runtime);
        break;
    case 4:
        kernel_rx8_i8<4, StaticK, Activate, Accumulate>(uq, xmin, xscale, panel, wscale, wsum, bias,
                                                        y, n_stride, k_runtime);
        break;
    case 3:
        kernel_rx8_i8<3, StaticK, Activate, Accumulate>(uq, xmin, xscale, panel, wscale, wsum, bias,
                                                        y, n_stride, k_runtime);
        break;
    case 2:
        kernel_rx8_i8<2, StaticK, Activate, Accumulate>(uq, xmin, xscale, panel, wscale, wsum, bias,
                                                        y, n_stride, k_runtime);
        break;
    case 1:
        kernel_rx8_i8<1, StaticK, Activate, Accumulate>(uq, xmin, xscale, panel, wscale, wsum, bias,
                                                        y, n_stride, k_runtime);
        break;
    default:
        break;
    }
}

template <size_t StaticK>
inline void project_i8(const uint8_t *uq, const float *xmin, const float *xscale,
                       const qmatrix &w, float *y, size_t m) {
    const size_t n = size_t(w.n), k = StaticK ? StaticK : size_t(w.k);
    for (size_t col = 0; col < n; col += 8) {
        const int8_t *p = w.q + col * k;
        const float *ws = w.scale + col;
        const float *wsm = w.wsum + col;
        const float *b = w.bias ? w.bias + col : nullptr;
        size_t r = 0;
        for (; r + 6 <= m; r += 6)
            kernel_rx8_i8<6, StaticK, false, false>(uq + r * k, xmin + r, xscale + r, p, ws, wsm, b,
                                                    y + r * n + col, n, k);
        if (r < m)
            kernel_tail8_i8<StaticK, false, false>(m - r, uq + r * k, xmin + r, xscale + r, p, ws,
                                                   wsm, b, y + r * n + col, n, k);
    }
}

// Fused L1-resident INT8 MLP: uq_x[rows, 64] -> hidden[rb, 32] (GELU + quantize) -> out[rows, 64]
// Outer loop over h locks up_h (2 KiB) + down_h (2 KiB) in L1d across all row blocks!
inline void mlp_fused_i8(size_t rows, size_t width_h, const uint8_t *uq_x, const float *x_min,
                         const float *x_scale, const qmatrix &up, const int8_t *down_q_sliced,
                         const float *down_scale, const float *down_wsums_sliced,
                         const float *down_bias, float *hid_f, uint8_t *hid_u, float *h_min,
                         float *h_scale, float *out) {
    constexpr size_t tile = 32;
    constexpr size_t RB = 24;
    for (size_t h = 0; h < width_h; h += tile) {
        const size_t sl = h / tile;
        const int8_t *dn_q = down_q_sliced + sl * 64 * tile;
        const float *dn_wsm = down_wsums_sliced + sl * 64;
        const bool first_h = (h == 0);
        for (size_t r0 = 0; r0 < rows; r0 += RB) {
            const size_t rb = std::min(RB, rows - r0);
            const uint8_t *xb = uq_x + r0 * 64;
            const float *xmn = x_min + r0;
            const float *xsc = x_scale + r0;
            float *ob = out + r0 * 64;
            // Expand [rb, 64] x up[h..h+31, 64] + bias + GELU -> hid_f[rb, 32]
            for (size_t c = 0; c < tile; c += 8) {
                const int8_t *p = up.q + (h + c) * 64;
                const float *ws = up.scale + h + c;
                const float *wsm = up.wsum + h + c;
                const float *b = up.bias + h + c;
                size_t r = 0;
                for (; r + 6 <= rb; r += 6)
                    kernel_rx8_i8<6, 64, true, false>(xb + r * 64, xmn + r, xsc + r, p, ws, wsm, b,
                                                      hid_f + r * tile + c, tile, 64);
                if (r < rb)
                    kernel_tail8_i8<64, true, false>(rb - r, xb + r * 64, xmn + r, xsc + r, p, ws,
                                                     wsm, b, hid_f + r * tile + c, tile, 64);
            }
            // Quantize hid_f[rb, 32] -> hid_u[rb, 32]
            quantize_rows_u6(hid_f, hid_u, h_min, h_scale, rb, tile);
            // Contract hid_u[rb, 32] x down_q_sliced[sl, 64, 32] -> ob[rb, 64]
            if (first_h) {
                for (size_t col = 0; col < 64; col += 8) {
                    const int8_t *p = dn_q + col * tile;
                    size_t r = 0;
                    for (; r + 6 <= rb; r += 6)
                        kernel_rx8_i8<6, tile, false, false>(hid_u + r * tile, h_min + r,
                                                             h_scale + r, p, down_scale + col,
                                                             dn_wsm + col, down_bias + col,
                                                             ob + r * 64 + col, 64, tile);
                    if (r < rb)
                        kernel_tail8_i8<tile, false, false>(rb - r, hid_u + r * tile, h_min + r,
                                                            h_scale + r, p, down_scale + col,
                                                            dn_wsm + col, down_bias + col,
                                                            ob + r * 64 + col, 64, tile);
                }
            } else {
                for (size_t col = 0; col < 64; col += 8) {
                    const int8_t *p = dn_q + col * tile;
                    size_t r = 0;
                    for (; r + 6 <= rb; r += 6)
                        kernel_rx8_i8<6, tile, false, true>(hid_u + r * tile, h_min + r,
                                                            h_scale + r, p, down_scale + col,
                                                            dn_wsm + col, nullptr,
                                                            ob + r * 64 + col, 64, tile);
                    if (r < rb)
                        kernel_tail8_i8<tile, false, true>(rb - r, hid_u + r * tile, h_min + r,
                                                           h_scale + r, p, down_scale + col,
                                                           dn_wsm + col, nullptr,
                                                           ob + r * 64 + col, 64, tile);
                }
            }
        }
    }
}

} // namespace jepa::int8_avx2
