#pragma once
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

// twice is in [0,12]. FP32 spacing at 2^23 is one, so rounding down
// encodes floor(twice) in the low four bits used by VPERMPS. The
// subtraction recovers the half-integer center exactly in every lane.
inline __m512 gelu_coordinate(__m512 twice, __m512i &index) {
    constexpr float base = 0x1p23f;
    const auto whole =
        _mm512_add_round_ps(twice, _mm512_set1_ps(base), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    index = _mm512_castps_si512(whole);
    const auto center = _mm512_sub_ps(whole, _mm512_set1_ps(base - .5f));
    return _mm512_sub_ps(twice, center);
}

inline void activate4(__m512 *values) {
    // GELU(x) = max(x, 0) - a * Phi(-a), a = abs(x). Interpolate the tail
    // on 12 half-unit intervals with degree-five Chebyshev polynomials in
    // t = 2*a - slot - 0.5. Slot 12 is all zero for a >= 6.
    alignas(64) static constexpr float table[6][16] = {
        {-1.003233583e-01f, -1.699705324e-01f, -1.320622677e-01f, -7.010354001e-02f,
         -2.750505022e-02f, -8.194337861e-03f, -1.875329489e-03f, -3.315659786e-04f,
         -4.542703199e-05f, -4.831386501e-06f, -3.993058673e-07f, -2.566335282e-08f},
        {-1.523133307e-01f, -3.871496562e-04f, 6.133079317e-02f, 5.546308172e-02f, 2.959487352e-02f,
         1.101376540e-02f, 3.008689667e-03f, 6.169081854e-04f, 9.605794199e-05f, 1.143658829e-05f,
         1.045710915e-06f, 7.364900539e-08f},
        {9.364183981e-02f, 5.411193789e-02f, 9.992270039e-03f, -1.145759105e-02f, -1.215129063e-02f,
         -6.323662320e-03f, -2.171852070e-03f, -5.315646663e-04f, -9.575266026e-05f,
         -1.291005349e-05f, -1.315906320e-06f, -1.020553353e-07f},
        {-7.929128839e-03f, -1.617361570e-02f, -1.159405414e-02f, -2.949377105e-03f,
         1.580673023e-03f, 1.856112517e-03f, 9.016441427e-04f, 2.771925310e-04f, 5.940793152e-05f,
         9.235165928e-06f, 1.063098692e-06f, 9.175074408e-08f},
        {-3.544740510e-03f, -3.111338225e-04f, 2.099561764e-03f, 1.798726755e-03f, 4.903387005e-04f,
         -1.869804297e-04f, -2.185177802e-04f, -9.576131677e-05f, -2.594005471e-05f,
         -4.836011226e-06f, -6.483473170e-07f, -6.396626234e-08f},
        {4.296269137e-04f, 7.052716706e-04f, 1.947326102e-04f, -2.432894095e-04f, -2.230838372e-04f,
         -5.316652484e-05f, 2.228033543e-05f, 2.096912418e-05f, 7.766589702e-06f, 1.773459466e-06f,
         2.770799559e-07f, 3.095202463e-08f}};
    const auto zero = _mm512_setzero_ps();
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const auto x = values[i];
        const auto a = _mm512_abs_ps(x);
        const auto twice = _mm512_min_ps(_mm512_add_ps(a, a), _mm512_set1_ps(12.f));
        __m512i slot;
        const auto t = gelu_coordinate(twice, slot);
        auto pick = [&](int j) { return _mm512_permutexvar_ps(slot, _mm512_load_ps(table[j])); };
        auto value = pick(5);
#pragma GCC unroll 5
        for (int j = 4; j >= 0; --j)
            value = _mm512_fmadd_ps(value, t, pick(j));
        const auto result = _mm512_mask_add_ps(x, _mm512_cmp_ps_mask(a, zero, _CMP_GT_OQ),
                                               _mm512_max_ps(zero, x), value);
        values[i] = result;
    }
}

// The dispatcher guarantees complete Rows x 32 tiles. Each worker owns disjoint
// output tiles and retains its partial sums across contiguous K panels.
template <bool activate, size_t K, int Rows = 8>
inline void project_impl(const float *x, const float *panels, const float *bias, float *y, size_t m,
                         size_t n, size_t inner, int tid, int threads) {
    static_assert(!activate || Rows == 8);
    const size_t k = K ? K : inner;
    const size_t tiles = m / Rows, total = tiles * (n / 32), end = total * (tid + 1) / threads;
    for (size_t tile = total * tid / threads; tile < end;) {
        const size_t col = (tile / tiles) * 32, first = tile % tiles;
        const size_t blocks = std::min({tiles - first, end - tile, size_t(6)});
        for (size_t start = 0; start < k; start += 128) {
            const size_t stop = std::min(k, start + 128);
            for (size_t b = first; b < first + blocks; ++b) {
                auto *dst = y + b * Rows * n + col;
                __m512 lo[Rows], hi[Rows];
                for (int r = 0; r < Rows; ++r) {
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
#pragma GCC unroll 11
                    for (int r = 0; r < Rows; ++r) {
                        const auto a = _mm512_set1_ps(x[(b * Rows + r) * k + i]);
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
                for (int r = 0; r < Rows; ++r) {
                    _mm512_storeu_ps(dst + r * n, lo[r]);
                    _mm512_storeu_ps(dst + r * n + 16, hi[r]);
                }
            }
        }
        tile += blocks;
    }
}

// Single-worker prefix and action products. FP32 X[m,k], packed 32-column
// weights, optional bias[n] and disjoint Y[m,n] need only float alignment.
// Reject other shapes before touching any buffers. The 17-row window uses
// one 8-row tile followed by a 9-row tile, each with the full K reduction.
inline bool project_compact(const float *x, const float *w, const float *bias, float *y, size_t m,
                            size_t n, size_t k) {
    if (m == 66 && n == 64 && k == 2)
        project_impl<false, 2, 11>(x, w, bias, y, m, n, k, 0, 1);
    else if (m == 66 && (n == 64 || n == 384) && k == 64)
        project_impl<false, 64, 11>(x, w, bias, y, m, n, k, 0, 1);
    else if (m == 10 && n == 64 && k == 256)
        project_impl<false, 256, 10>(x, w, bias, y, m, n, k, 0, 1);
    else if (m == 17 && n == 64 && k == 256) {
        project_impl<false, 256>(x, w, bias, y, 8, n, k, 0, 1);
        project_impl<false, 256, 9>(x + 8 * k, w, bias, y + 8 * n, 9, n, k, 0, 1);
    } else
        return false;
    return true;
}

// The MLP consumes two packed 32-channel panels together. One broadcast
// feeds four FP32 FMAs. The first block has 3 frames per candidate and
// fills six-row tiles. The last block and prediction head use four rows.
// Retain four 64-channel expansions in the existing KV workspace so the
// contraction can keep its partial sums in registers for 256 inputs.
inline constexpr size_t mlp_tile = 256;
static_assert(2048 % mlp_tile == 0 && mlp_tile % 64 == 0);
template <bool expand, int Rows>
inline void mlp_panel(size_t rows, const float *x, const float *w, const float *bias, float *out,
                      bool add) {
    static_assert(Rows >= 4 && Rows <= 6);
    constexpr size_t inner = expand ? 64 : mlp_tile;
    constexpr size_t pitch = expand ? mlp_tile : 64;
    constexpr size_t stride = (expand ? 64 : 2048) * 32;
    for (size_t r = 0; r < rows; r += Rows) {
        __m512 sum[Rows][4];
#pragma GCC unroll 6
        for (int i = 0; i < Rows; ++i) {
            const float *initial = add ? out + (r + i) * 64 : bias;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j)
                sum[i][j] = _mm512_loadu_ps(initial + j * 16);
        }
#pragma GCC unroll 2
        for (size_t k = 0; k < inner; ++k) {
            const float *p = w + k * 32;
            const __m512 weights[] = {_mm512_loadu_ps(p), _mm512_loadu_ps(p + 16),
                                      _mm512_loadu_ps(p + stride),
                                      _mm512_loadu_ps(p + stride + 16)};
#pragma GCC unroll 6
            for (int i = 0; i < Rows; ++i) {
                const auto a = _mm512_set1_ps(x[(r + i) * inner + k]);
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j)
                    sum[i][j] = _mm512_fmadd_ps(a, weights[j], sum[i][j]);
            }
        }
#pragma GCC unroll 6
        for (int i = 0; i < Rows; ++i) {
            if constexpr (expand)
                activate4(sum[i]);
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j)
                _mm512_storeu_ps(out + (r + i) * pitch + j * 16, sum[i][j]);
        }
    }
}

// Contiguous FP32 input and output [rows,64], scratch [rows,mlp_tile]. Use a five-row
// tail only after complete six-row panels in a 17-row prefix window.
// Buffers are disjoint and need no extra alignment. Biases
// have 2048 and 64 entries. Preserve the full packed weight strides and
// contraction order across tiles, adding the output bias just once.
template <int Rows, bool Tail = false>
inline void mlp_rows(size_t rows, const float *x, const float *up, const float *bias,
                     const float *down, const float *down_bias, float *hidden, float *out) {
    const size_t full = Tail ? rows - 5 : rows;
    for (size_t h = 0; h < 2048; h += mlp_tile) {
        for (size_t offset = 0; offset < mlp_tile; offset += 64) {
            const size_t channel = h + offset;
            mlp_panel<true, Rows>(full, x, up + channel * 64, bias + channel, hidden + offset,
                                  false);
            if constexpr (Tail)
                mlp_panel<true, 5>(5, x + full * 64, up + channel * 64, bias + channel,
                                   hidden + full * mlp_tile + offset, false);
        }
        mlp_panel<false, Rows>(full, hidden, down + h * 32, down_bias, out, h != 0);
        if constexpr (Tail)
            mlp_panel<false, 5>(5, hidden + full * mlp_tile, down + h * 32, down_bias,
                                out + full * 64, h != 0);
    }
}

inline void mlp(size_t rows, const float *x, const float *up, const float *bias, const float *down,
                const float *down_bias, float *hidden, float *out) {
    if (rows == 10)
        mlp_rows<5>(rows, x, up, bias, down, down_bias, hidden, out);
    else if (rows == 17)
        mlp_rows<6, true>(rows, x, up, bias, down, down_bias, hidden, out);
    else if (rows % 6 == 0)
        mlp_rows<6>(rows, x, up, bias, down, down_bias, hidden, out);
    else
        mlp_rows<4>(rows, x, up, bias, down, down_bias, hidden, out);
}

// A constant input stride lets the compiler use fixed displacements for the
// common LeWM projections. Keep a dynamic path for other model dimensions.
template <bool activate = false>
inline void project(const float *x, const float *panels, const float *bias, float *y, size_t m,
                    size_t n, size_t k, int tid, int threads) {
    if (k == 64)
        return project_impl<activate, 64>(x, panels, bias, y, m, n, k, tid, threads);
    if constexpr (!activate) {
        if (k == 256)
            return project_impl<false, 256>(x, panels, bias, y, m, n, k, tid, threads);
        if (k == 2048)
            return project_impl<false, 2048>(x, panels, bias, y, m, n, k, tid, threads);
    }
    project_impl<activate, 0>(x, panels, bias, y, m, n, k, tid, threads);
}
} // namespace jepa::avx512
