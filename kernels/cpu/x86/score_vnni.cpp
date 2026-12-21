#include "../gelu.h"
#include "../team.h"
#include "../../common/score.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <vector>

#define JEPA_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))

namespace jepa::kernels {
namespace {

constexpr int D = 64;
constexpr int H = 3;
constexpr int WMAX_VNNI = 127;
constexpr int UMAX_VNNI = 127;

inline float *align64_f(std::vector<float> &buf, size_t count) {
    buf.resize(count + 15);
    void *p = buf.data();
    size_t bytes = buf.size() * sizeof(float);
    return static_cast<float *>(std::align(64, count * sizeof(float), p, bytes));
}

inline int8_t *align64_i8(std::vector<int8_t> &buf, size_t count) {
    buf.resize(count + 63);
    void *p = buf.data();
    size_t bytes = buf.size();
    return static_cast<int8_t *>(std::align(64, count, p, bytes));
}

struct qmatrix_vnni {
    const int8_t *q;    // Packed [N/16, K/4, 16, 4] -> 64 bytes per ZMM load!
    const float *scale; // [N]
    const float *wsum;  // [N]
    const float *bias;  // [N] or nullptr
    int n, k;
};

inline void pack_fp32_16(const float *weight, float *panel, int n, int k) {
    for (int j = 0; j < n; j += 16)
        for (int i = 0; i < k; ++i)
            for (int c = 0; c < 16; ++c)
                panel[size_t(j) * k + size_t(i) * 16 + c] = weight[size_t(j + c) * k + i];
}

inline void pack_w8_vnni(const float *weight, int8_t *panel, float *scales, float *wsums, int n,
                         int k) {
    std::vector<int8_t> tmp(size_t(n) * k);
    for (int c = 0; c < n; ++c) {
        const float *row = weight + size_t(c) * k;
        float amax = 0.f;
        for (int i = 0; i < k; ++i)
            amax = std::max(amax, std::abs(row[i]));
        const float s = amax > 1e-8f ? (amax / float(WMAX_VNNI)) : 1.f;
        const float inv = 1.f / s;
        scales[c] = s;
        int32_t sum = 0;
        for (int i = 0; i < k; ++i) {
            int v = std::clamp(int(std::lrintf(row[i] * inv)), -WMAX_VNNI, WMAX_VNNI);
            tmp[size_t(c) * k + i] = int8_t(v);
            sum += v;
        }
        wsums[c] = s * float(sum);
    }
    for (int col = 0; col < n; col += 16)
        for (int i = 0; i < k; i += 4) {
            int8_t *dst = panel + size_t(col) * k + size_t(i) * 16;
            for (int c = 0; c < 16; ++c)
                for (int u = 0; u < 4; ++u)
                    dst[c * 4 + u] = tmp[size_t(col + c) * k + i + u];
        }
}

inline void pack_w8_down_sliced(const float *weight, int8_t *panel, float *scales,
                                float *wsums_sliced, int n, int k) {
    constexpr int tile = 32;
    std::vector<int8_t> tmp(size_t(n) * k);
    for (int c = 0; c < n; ++c) {
        const float *row = weight + size_t(c) * k;
        float amax = 0.f;
        for (int i = 0; i < k; ++i)
            amax = std::max(amax, std::abs(row[i]));
        const float s = amax > 1e-8f ? (amax / float(WMAX_VNNI)) : 1.f;
        const float inv = 1.f / s;
        scales[c] = s;
        for (int i = 0; i < k; ++i)
            tmp[size_t(c) * k + i] =
                int8_t(std::clamp(int(std::lrintf(row[i] * inv)), -WMAX_VNNI, WMAX_VNNI));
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
        for (int col = 0; col < n; col += 16)
            for (int i = 0; i < tile; i += 4) {
                int8_t *dst = dst_base + size_t(col) * tile + size_t(i) * 16;
                for (int c = 0; c < 16; ++c)
                    for (int u = 0; u < 4; ++u)
                        dst[c * 4 + u] = tmp[size_t(col + c) * k + h + i + u];
            }
    }
}

JEPA_VNNI inline __m512 gelu_zmm(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 six = _mm512_set1_ps(6.f);
    const __m512 three = _mm512_set1_ps(3.f);
    const __m512 a = _mm512_abs_ps(x);
    const __mmask16 keep = _mm512_cmp_ps_mask(a, six, _CMP_LT_OQ);
    const __m512 m = _mm512_maskz_mov_ps(keep, a);
    const __m512 u = _mm512_sub_ps(m, three);
    __m512 p = _mm512_set1_ps(jepa::gelu_coeff[8]);
    for (int k = 7; k >= 0; --k)
        p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(jepa::gelu_coeff[k]));
    p = _mm512_mul_ps(p, p);
    p = _mm512_mul_ps(p, p);
    p = _mm512_mul_ps(p, p);
    return _mm512_fnmadd_ps(_mm512_mul_ps(m, _mm512_set1_ps(0.5f)), p, _mm512_max_ps(zero, x));
}

JEPA_VNNI inline void quantize_rows_u7(const float *__restrict x, uint8_t *__restrict uq,
                                       float *__restrict xmin, float *__restrict xscale,
                                       size_t rows, size_t k) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 vmax_f = _mm512_set1_ps(float(UMAX_VNNI));
    for (size_t r = 0; r < rows; ++r) {
        const float *row = x + r * k;
        __m512 vmin = _mm512_loadu_ps(row);
        __m512 vmax = vmin;
        for (size_t i = 16; i < k; i += 16) {
            const __m512 v = _mm512_loadu_ps(row + i);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
        }
        const float mn = _mm512_reduce_min_ps(vmin);
        const float mx = _mm512_reduce_max_ps(vmax);
        const float span = mx - mn;
        const float s = span > 1e-8f ? (span / float(UMAX_VNNI)) : 1.f;
        const float inv = span > 1e-8f ? (float(UMAX_VNNI) / span) : 0.f;
        xmin[r] = mn;
        xscale[r] = s;
        const __m512 vmn = _mm512_set1_ps(mn);
        const __m512 vinv = _mm512_set1_ps(inv);
        uint8_t *dst = uq + r * k;
        for (size_t i = 0; i < k; i += 16) {
            const __m512 f = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row + i), vmn), vinv);
            const __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(f, zero), vmax_f));
            const __m128i packed16 = _mm512_cvtusepi32_epi8(qi);
            std::memcpy(dst + i, &packed16, sizeof(packed16));
        }
    }
}

template <int Rows, size_t StaticK, bool Activate, bool Accumulate>
JEPA_VNNI inline void kernel_rx32_vnni(const uint8_t *__restrict uq, const float *__restrict xmin,
                                       const float *__restrict xscale,
                                       const int8_t *__restrict panel0,
                                       const int8_t *__restrict panel1,
                                       const float *__restrict wscale, const float *__restrict wsum,
                                       const float *__restrict bias, float *__restrict y,
                                       size_t n_stride, size_t k_runtime) {
    const size_t k = StaticK ? StaticK : k_runtime;
    __m512i lo[Rows], hi[Rows];
    for (int r = 0; r < Rows; ++r) {
        lo[r] = _mm512_setzero_si512();
        hi[r] = _mm512_setzero_si512();
    }
    for (size_t i = 0; i < k; i += 4) {
        const __m512i w0 = _mm512_loadu_si512(panel0 + i * 16);
        const __m512i w1 = _mm512_loadu_si512(panel1 + i * 16);
        for (int r = 0; r < Rows; ++r) {
            int32_t a4;
            std::memcpy(&a4, uq + r * k + i, 4);
            const __m512i a = _mm512_set1_epi32(a4);
            lo[r] = _mm512_dpbusd_epi32(lo[r], a, w0);
            hi[r] = _mm512_dpbusd_epi32(hi[r], a, w1);
        }
    }
    const __m512 vw0 = _mm512_loadu_ps(wscale), vw1 = _mm512_loadu_ps(wscale + 16);
    const __m512 ws0 = _mm512_loadu_ps(wsum), ws1 = _mm512_loadu_ps(wsum + 16);
    const __m512 vb0 = bias ? _mm512_loadu_ps(bias) : _mm512_setzero_ps();
    const __m512 vb1 = bias ? _mm512_loadu_ps(bias + 16) : _mm512_setzero_ps();
    for (int r = 0; r < Rows; ++r) {
        const __m512 xsc = _mm512_set1_ps(xscale[r]);
        const __m512 xmn = _mm512_set1_ps(xmin[r]);
        __m512 b0 = _mm512_fmadd_ps(xmn, ws0, vb0);
        __m512 b1 = _mm512_fmadd_ps(xmn, ws1, vb1);
        if constexpr (Accumulate) {
            b0 = _mm512_add_ps(b0, _mm512_loadu_ps(y + r * n_stride));
            b1 = _mm512_add_ps(b1, _mm512_loadu_ps(y + r * n_stride + 16));
        }
        __m512 o0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo[r]), _mm512_mul_ps(xsc, vw0), b0);
        __m512 o1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi[r]), _mm512_mul_ps(xsc, vw1), b1);
        if constexpr (Activate) {
            o0 = gelu_zmm(o0);
            o1 = gelu_zmm(o1);
        }
        _mm512_storeu_ps(y + r * n_stride, o0);
        _mm512_storeu_ps(y + r * n_stride + 16, o1);
    }
}

template <size_t StaticK, bool Activate, bool Accumulate>
JEPA_VNNI inline void project_vnni_slice(size_t m, const uint8_t *uq, const float *xmin,
                                         const float *xscale, const int8_t *q_base,
                                         size_t panel_stride, const float *wscale,
                                         const float *wsum, const float *bias, float *y, size_t n,
                                         size_t n_stride, size_t k) {
    for (size_t col = 0; col < n; col += 32) {
        const int8_t *p0 = q_base + col * panel_stride;
        const int8_t *p1 = q_base + (col + 16) * panel_stride;
        const float *ws = wscale + col, *wsm = wsum + col;
        const float *b = bias ? bias + col : nullptr;
        size_t r = 0;
        for (; r + 8 <= m; r += 8)
            kernel_rx32_vnni<8, StaticK, Activate, Accumulate>(uq + r * k, xmin + r, xscale + r, p0,
                                                               p1, ws, wsm, b,
                                                               y + r * n_stride + col, n_stride, k);
        const size_t rem = m - r;
        if (rem == 4)
            kernel_rx32_vnni<4, StaticK, Activate, Accumulate>(uq + r * k, xmin + r, xscale + r, p0,
                                                               p1, ws, wsm, b,
                                                               y + r * n_stride + col, n_stride, k);
        else {
            for (; r < m; ++r)
                kernel_rx32_vnni<1, StaticK, Activate, Accumulate>(
                    uq + r * k, xmin + r, xscale + r, p0, p1, ws, wsm, b, y + r * n_stride + col,
                    n_stride, k);
        }
    }
}

JEPA_VNNI inline void fp32_mm_vnni(const float *x, const float *panels, const float *bias, float *y,
                                   int m, int n, int k) {
    for (int col = 0; col < n; col += 16) {
        const float *p = panels + size_t(col) * k;
        const __m512 b = bias ? _mm512_loadu_ps(bias + col) : _mm512_setzero_ps();
        for (int r = 0; r < m; ++r) {
            __m512 acc = b;
            for (int i = 0; i < k; ++i)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(x[size_t(r) * k + i]),
                                      _mm512_loadu_ps(p + size_t(i) * 16), acc);
            _mm512_storeu_ps(y + size_t(r) * n + col, acc);
        }
    }
}

JEPA_VNNI inline double dot64_vnni(const float *q, const float *k) {
    __m512d lo = _mm512_setzero_pd(), hi = lo;
    for (int j = 0; j < 64; j += 16) {
        lo = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q + j)),
                             _mm512_cvtps_pd(_mm256_loadu_ps(k + j)), lo);
        hi = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q + j + 8)),
                             _mm512_cvtps_pd(_mm256_loadu_ps(k + j + 8)), hi);
    }
    return _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
}

JEPA_VNNI inline void norm64_vnni(const float *src, float *dst, float eps, const float *g,
                                  const float *b, bool add_one) {
    __m512 v[4];
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < 4; ++i) {
        v[i] = _mm512_loadu_ps(src + i * 16);
        sum = _mm512_add_ps(sum, v[i]);
    }
    const __m512 mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / 64.f);
    __m512 ss = _mm512_setzero_ps();
    for (int i = 0; i < 4; ++i) {
        v[i] = _mm512_sub_ps(v[i], mv);
        ss = _mm512_fmadd_ps(v[i], v[i], ss);
    }
    const __m512 inv = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(ss) / 64.f + eps));
    const __m512 one = _mm512_set1_ps(1.f);
    for (int i = 0; i < 4; ++i) {
        const __m512 y = _mm512_mul_ps(v[i], inv);
        const __m512 gain =
            add_one ? _mm512_add_ps(one, _mm512_loadu_ps(g + i * 16)) : _mm512_loadu_ps(g + i * 16);
        _mm512_storeu_ps(dst + i * 16, _mm512_fmadd_ps(y, gain, _mm512_loadu_ps(b + i * 16)));
    }
}

JEPA_VNNI inline void condition1_vnni(const float *x, float *out, const float *mod, affine norm) {
    if (mod) {
        norm64_vnni(x, out, 1e-6f, mod + 64, mod, true);
        x = out;
    }
    norm64_vnni(x, out, 1e-5f, norm.weight, norm.bias, false);
}

JEPA_VNNI inline void add_gated64_vnni(float *__restrict x, const float *__restrict y,
                                       const float *__restrict g) {
    for (int j = 0; j < 64; j += 16)
        _mm512_storeu_ps(x + j, _mm512_fmadd_ps(_mm512_loadu_ps(y + j), _mm512_loadu_ps(g + j),
                                                _mm512_loadu_ps(x + j)));
}

template <int Shared>
JEPA_VNNI inline void compact_attention_vnni(const float *queries, const float *kv_buf, float *out,
                                             int n, int heads, bool last) {
    const int inner = heads * 64, kv_stride = 2 * inner;
    constexpr int suffix = 3 - Shared;
    const int total = last ? n : Shared + n * suffix;
    for (int i = 0; i < total; ++i) {
        const int frame = last ? 2 : (i < Shared ? i : Shared + (i - Shared) % suffix);
        const int group = last ? i : (i < Shared ? 0 : (i - Shared) / suffix);
        auto kv = [&](int f) {
            return kv_buf +
                   size_t(f < Shared ? f : Shared + group * suffix + (f - Shared)) * kv_stride;
        };
        float *dst = out + size_t(i) * inner;
        if (!frame) {
            std::memcpy(dst, kv(0) + inner, size_t(inner) * sizeof(float));
            continue;
        }
        const float *q_row =
            queries + size_t(last ? i : (Shared ? i - 1 : group * 2 + frame - 1)) * inner;
        const float *kv0 = kv(0), *kv1 = kv(1), *kv2 = (frame == 2) ? kv(2) : nullptr;
        for (int h = 0; h < heads; ++h) {
            const int ho = h * 64;
            double s0 = dot64_vnni(q_row + ho, kv0 + ho) * 0.125;
            double s1 = dot64_vnni(q_row + ho, kv1 + ho) * 0.125;
            if (frame == 1) {
                const double peak = std::max(s0, s1);
                const float p0 = (s0 == peak) ? 1.f : std::exp(float(s0 - peak));
                const float p1 = (s1 == peak) ? 1.f : std::exp(float(s1 - peak));
                const float inv = 1.f / (p0 + p1);
                const __m512 w0 = _mm512_set1_ps(p0 * inv), w1 = _mm512_set1_ps(p1 * inv);
                for (int j = 0; j < 64; j += 16)
                    _mm512_storeu_ps(
                        dst + ho + j,
                        _mm512_fmadd_ps(w1, _mm512_loadu_ps(kv1 + inner + ho + j),
                                        _mm512_mul_ps(w0, _mm512_loadu_ps(kv0 + inner + ho + j))));
            } else {
                double s2 = dot64_vnni(q_row + ho, kv2 + ho) * 0.125;
                const double peak = std::max({s0, s1, s2});
                const float p0 = (s0 == peak) ? 1.f : std::exp(float(s0 - peak));
                const float p1 = (s1 == peak) ? 1.f : std::exp(float(s1 - peak));
                const float p2 = (s2 == peak) ? 1.f : std::exp(float(s2 - peak));
                const float inv = 1.f / (p0 + p1 + p2);
                const __m512 w0 = _mm512_set1_ps(p0 * inv), w1 = _mm512_set1_ps(p1 * inv),
                             w2 = _mm512_set1_ps(p2 * inv);
                for (int j = 0; j < 64; j += 16) {
                    __m512 acc = _mm512_mul_ps(w0, _mm512_loadu_ps(kv0 + inner + ho + j));
                    acc = _mm512_fmadd_ps(w1, _mm512_loadu_ps(kv1 + inner + ho + j), acc);
                    acc = _mm512_fmadd_ps(w2, _mm512_loadu_ps(kv2 + inner + ho + j), acc);
                    _mm512_storeu_ps(dst + ho + j, acc);
                }
            }
        }
    }
}

struct packed_block_vnni {
    const float *mod_w, *mod_b;
    affine attn_norm;
    qmatrix_vnni q, kv, proj, up;
    const int8_t *down_q;
    const float *down_scale, *down_wsums, *down_b;
    affine mlp_norm;
    int mlp_width;
};

} // namespace

namespace cpu {
struct vnni_panels {
    int depth, heads, inner, head_width;
    const float *position;
    const float *act_in_w, *act_in_b;
    const float *act_out_w, *act_out_b;
    std::vector<packed_block_vnni> blocks;
    affine final_norm;
    qmatrix_vnni head_up;
    const int8_t *head_down_q;
    const float *head_down_scale, *head_down_wsums, *head_down_b;
    std::vector<std::vector<float>> f_storage;
    std::vector<std::vector<int8_t>> i8_storage;

    vnni_panels(const predictor_any &w)
        : depth(w.depth), heads(w.heads), inner(w.heads * 64), head_width(w.head_width),
          position(w.position), act_in_b(w.action_in.bias), act_out_b(w.action_out.bias),
          final_norm(w.norm), head_down_b(w.down.bias) {
        auto add_fp32 = [&](const float *src, int n, int k) -> const float * {
            auto &v = f_storage.emplace_back();
            float *dst = align64_f(v, size_t(n) * k);
            pack_fp32_16(src, dst, n, k);
            return dst;
        };
        auto add_qmat = [&](const float *src, const float *bias, int n, int k) {
            int8_t *qp = align64_i8(i8_storage.emplace_back(), size_t(n) * k);
            float *sp = align64_f(f_storage.emplace_back(), n);
            float *wp = align64_f(f_storage.emplace_back(), n);
            pack_w8_vnni(src, qp, sp, wp, n, k);
            return qmatrix_vnni{qp, sp, wp, bias, n, k};
        };
        auto add_down = [&](const float *src, int n, int k, const int8_t *&qp_out,
                            const float *&sp_out, const float *&wp_out) {
            int8_t *qp = align64_i8(i8_storage.emplace_back(), size_t(n) * k);
            float *sp = align64_f(f_storage.emplace_back(), n);
            float *wp = align64_f(f_storage.emplace_back(), size_t(k / 32) * n);
            pack_w8_down_sliced(src, qp, sp, wp, n, k);
            qp_out = qp;
            sp_out = sp;
            wp_out = wp;
        };
        act_in_w = add_fp32(w.action_in.weight, D, 2);
        act_out_w = add_fp32(w.action_out.weight, D, D);
        blocks.resize(depth);
        for (int i = 0; i < depth; ++i) {
            const auto &sb = w.blocks[i];
            auto &db = blocks[i];
            db.mlp_width = sb.mlp_width;
            db.mod_w = add_fp32(sb.modulation.weight, 384, D);
            db.mod_b = sb.modulation.bias;
            db.attn_norm = sb.attention_norm;
            db.q = add_qmat(sb.qkv.weight, nullptr, inner, D);
            db.kv = add_qmat(sb.qkv.weight + size_t(inner) * D, nullptr, 2 * inner, D);
            db.proj = add_qmat(sb.projection.weight, sb.projection.bias, D, inner);
            db.mlp_norm = sb.mlp_norm;
            db.up = add_qmat(sb.up.weight, sb.up.bias, sb.mlp_width, D);
            add_down(sb.down.weight, D, sb.mlp_width, db.down_q, db.down_scale, db.down_wsums);
            db.down_b = sb.down.bias;
        }
        head_up = add_qmat(w.up.weight, w.up.bias, head_width, D);
        add_down(w.down.weight, D, head_width, head_down_q, head_down_scale, head_down_wsums);
    }
};
} // namespace cpu

namespace {

struct vnni_scorer final : scorer {
    std::shared_ptr<const cpu::vnni_panels> p;
    int workers, batch, horizon;
    cpu::team pool;

    struct slice {
        int start, count;
        float *act_in, *act_emb, *act_out, *mod_base;
        float *history, *x, *cond, *queries, *kv, *mixed, *proj, *mlp_hid_f, *mlp_out;
        float *x_min, *x_scale, *q_min, *q_scale, *h_min, *h_scale;
        uint8_t *u_cond, *u_q, *u_mixed, *u_hid;
    };
    std::vector<float> f_arena;
    std::vector<uint8_t> u_arena;
    std::vector<slice> slices;

    vnni_scorer(std::shared_ptr<const cpu::vnni_panels> weights, int req_workers, int s, int k)
        : p(std::move(weights)), workers(std::max(1, std::min(req_workers, s))), batch(s),
          horizon(k), pool(workers) {
        const int depth = p->depth, inner = p->inner;
        auto round16 = [](size_t n) { return (n + 15) & ~size_t(15); };
        auto round64 = [](size_t n) { return (n + 63) & ~size_t(63); };
        size_t tf = 0, tu = 0;
        std::vector<size_t> of(workers), ou(workers);
        for (int w = 0; w < workers; ++w) {
            const int n = batch * (w + 1) / workers - batch * w / workers;
            const size_t act_rows = size_t(H - 1) + size_t(n) * horizon;
            const size_t rows = size_t(n) * H;
            of[w] = tf;
            ou[w] = tu;
            tf += round16(act_rows * 2) + 2 * round16(act_rows * D) +
                  round16(size_t(depth) * act_rows * 384) + 3 * round16(rows * D) +
                  round16(size_t(n) * 2 * inner) + round16(rows * 2 * inner) +
                  round16(rows * inner) + round16(rows * D) + round16(32 * 32) +
                  round16(rows * D) + 4 * round16(rows) + 2 * round16(32);
            tu += round64(rows * D) + round64(size_t(n) * 2 * D) + round64(rows * inner) +
                  round64(32 * 32);
        }
        float *fb = align64_f(f_arena, tf);
        u_arena.resize(tu + 63);
        void *up = u_arena.data();
        size_t ub = u_arena.size();
        uint8_t *ubase = static_cast<uint8_t *>(std::align(64, tu, up, ub));
        slices.resize(workers);
        for (int w = 0; w < workers; ++w) {
            const int c0 = batch * w / workers, c1 = batch * (w + 1) / workers, n = c1 - c0;
            const size_t act_rows = size_t(H - 1) + size_t(n) * horizon, rows = size_t(n) * H;
            float *fc = fb + of[w];
            uint8_t *uc = ubase + ou[w];
            auto af = [&](size_t cnt) { float *r = fc; fc += round16(cnt); return r; };
            auto au = [&](size_t cnt) { uint8_t *r = uc; uc += round64(cnt); return r; };
            slice &sl = slices[w];
            sl.start = c0; sl.count = n;
            sl.act_in = af(act_rows * 2); sl.act_emb = af(act_rows * D); sl.act_out = af(act_rows * D);
            sl.mod_base = af(size_t(depth) * act_rows * 384);
            sl.history = af(rows * D); sl.x = af(rows * D); sl.cond = af(rows * D);
            sl.queries = af(size_t(n) * 2 * inner); sl.kv = af(rows * 2 * inner);
            sl.mixed = af(rows * inner); sl.proj = af(rows * D);
            sl.mlp_hid_f = af(32 * 32); sl.mlp_out = af(rows * D);
            sl.x_min = af(rows); sl.x_scale = af(rows); sl.q_min = af(rows); sl.q_scale = af(rows);
            sl.h_min = af(32); sl.h_scale = af(32);
            sl.u_cond = au(rows * D); sl.u_q = au(size_t(n) * 2 * D);
            sl.u_mixed = au(rows * inner); sl.u_hid = au(32 * 32);
        }
    }

    JEPA_VNNI static void mlp_fused_vnni(size_t rows, size_t width_h, const uint8_t *uq_x,
                                         const float *x_min, const float *x_scale,
                                         const qmatrix_vnni &up, const int8_t *down_q_sliced,
                                         const float *down_scale, const float *down_wsums_sliced,
                                         const float *down_bias, float *hid_f, uint8_t *hid_u,
                                         float *h_min, float *h_scale, float *out) {
        constexpr size_t tile = 32, RB = 32;
        for (size_t h = 0; h < width_h; h += tile) {
            const size_t sl = h / tile;
            const int8_t *dn_q = down_q_sliced + sl * 64 * tile;
            const float *dn_wsm = down_wsums_sliced + sl * 64;
            const bool first_h = (h == 0);
            for (size_t r0 = 0; r0 < rows; r0 += RB) {
                const size_t rb = std::min(RB, rows - r0);
                project_vnni_slice<64, true, false>(rb, uq_x + r0 * 64, x_min + r0, x_scale + r0,
                                                    up.q + h * 64, 64, up.scale + h, up.wsum + h,
                                                    up.bias + h, hid_f, tile, tile, 64);
                quantize_rows_u7(hid_f, hid_u, h_min, h_scale, rb, tile);
                if (first_h)
                    project_vnni_slice<tile, false, false>(rb, hid_u, h_min, h_scale, dn_q, tile,
                                                           down_scale, dn_wsm, down_bias,
                                                           out + r0 * 64, 64, 64, tile);
                else
                    project_vnni_slice<tile, false, true>(rb, hid_u, h_min, h_scale, dn_q, tile,
                                                          down_scale, dn_wsm, nullptr,
                                                          out + r0 * 64, 64, 64, tile);
            }
        }
    }

    JEPA_VNNI void run_slice(const slice &v, int n, const float *states, const float *past,
                             const float *plans, const float *goal, float *costs) const {
        if (n <= 0) return;
        const int K = horizon, depth = p->depth, heads = p->heads, inner = p->inner;
        const int act_rows = (H - 1) + n * K;
        std::memcpy(v.act_in, past, (H - 1) * 2 * sizeof(float));
        std::memcpy(v.act_in + (H - 1) * 2, plans, size_t(n) * K * 2 * sizeof(float));
        for (int i = 0; i < n; ++i)
            std::memcpy(v.history + size_t(i) * H * D, states, H * D * sizeof(float));
        fp32_mm_vnni(v.act_in, p->act_in_w, p->act_in_b, v.act_emb, act_rows, D, 2);
        for (size_t i = 0; i < size_t(act_rows) * D; ++i)
            v.act_emb[i] = v.act_emb[i] / (1.f + std::exp(-v.act_emb[i]));
        fp32_mm_vnni(v.act_emb, p->act_out_w, p->act_out_b, v.act_out, act_rows, D, D);
        for (size_t i = 0; i < size_t(act_rows) * D; ++i)
            v.act_out[i] = v.act_out[i] / (1.f + std::exp(-v.act_out[i]));
        for (int l = 0; l < depth; ++l)
            fp32_mm_vnni(v.act_out, p->blocks[l].mod_w, p->blocks[l].mod_b,
                         v.mod_base + size_t(l) * act_rows * 384, act_rows, 384, D);

        for (int t = 0; t < K; ++t) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < H * D; j += 16)
                    _mm512_storeu_ps(
                        v.x + size_t(i) * H * D + j,
                        _mm512_add_ps(_mm512_loadu_ps(v.history + size_t(i) * H * D + j),
                                      _mm512_loadu_ps(p->position + j)));
            const int common = (t < 2 && n > 1) ? (2 - t) : 0;
            const int suffix = H - common;
            const int active_rows = common + n * suffix;

            for (int l = 0; l < depth; ++l) {
                const auto &b = p->blocks[l];
                const bool last_layer = (l + 1 == depth);
                const float *mod_l = v.mod_base + size_t(l) * act_rows * 384;
                auto mod_cf = [&](int cand, int frame) {
                    const int step = frame + t;
                    const int idx = (step < H - 1) ? step : ((H - 1) + cand * K + (step - (H - 1)));
                    return mod_l + size_t(idx) * 384;
                };
                auto compact_to_row = [&](int idx) {
                    if (idx < common) return idx;
                    const int j = idx - common;
                    return (j / suffix) * H + common + (j % suffix);
                };
                for (int idx = 0; idx < active_rows; ++idx) {
                    const int r = compact_to_row(idx);
                    condition1_vnni(v.x + size_t(r) * D, v.cond + size_t(idx) * D,
                                    mod_cf(r / H, r % H), b.attn_norm);
                }
                quantize_rows_u7(v.cond, v.u_cond, v.x_min, v.x_scale, active_rows, D);
                if (last_layer) {
                    for (int i = 0; i < n; ++i) {
                        const int ci = common + (i + 1) * suffix - 1;
                        std::memcpy(v.u_q + size_t(i) * D, v.u_cond + size_t(ci) * D, D);
                        v.q_min[i] = v.x_min[ci]; v.q_scale[i] = v.x_scale[ci];
                    }
                    project_vnni_slice<64, false, false>(n, v.u_q, v.q_min, v.q_scale, b.q.q, 64,
                                                         b.q.scale, b.q.wsum, nullptr, v.queries,
                                                         inner, inner, 64);
                } else if (common > 0) {
                    project_vnni_slice<64, false, false>(active_rows - 1, v.u_cond + D,
                                                         v.x_min + 1, v.x_scale + 1, b.q.q, 64,
                                                         b.q.scale, b.q.wsum, nullptr, v.queries,
                                                         inner, inner, 64);
                } else {
                    for (int i = 0; i < n; ++i) {
                        std::memcpy(v.u_q + size_t(i) * 2 * D, v.u_cond + size_t(i * H + 1) * D, 2 * D);
                        v.q_min[i * 2] = v.x_min[i * H + 1]; v.q_scale[i * 2] = v.x_scale[i * H + 1];
                        v.q_min[i * 2 + 1] = v.x_min[i * H + 2]; v.q_scale[i * 2 + 1] = v.x_scale[i * H + 2];
                    }
                    project_vnni_slice<64, false, false>(2 * n, v.u_q, v.q_min, v.q_scale, b.q.q, 64,
                                                         b.q.scale, b.q.wsum, nullptr, v.queries,
                                                         inner, inner, 64);
                }
                project_vnni_slice<64, false, false>(active_rows, v.u_cond, v.x_min, v.x_scale,
                                                     b.kv.q, 64, b.kv.scale, b.kv.wsum, nullptr,
                                                     v.kv, 2 * inner, 2 * inner, 64);
                if (common == 2)
                    compact_attention_vnni<2>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else if (common == 1)
                    compact_attention_vnni<1>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else
                    compact_attention_vnni<0>(v.queries, v.kv, v.mixed, n, heads, last_layer);

                const int out_rows = last_layer ? n : active_rows;
                auto out_to_row = [&](int i) { return last_layer ? (i * H + H - 1) : compact_to_row(i); };
                quantize_rows_u7(v.mixed, v.u_mixed, v.x_min, v.x_scale, out_rows, inner);
                project_vnni_slice<0, false, false>(out_rows, v.u_mixed, v.x_min, v.x_scale,
                                                    b.proj.q, inner, b.proj.scale, b.proj.wsum,
                                                    b.proj.bias, v.proj, D, D, inner);
                for (int j = 0; j < out_rows; ++j) {
                    const int r = out_to_row(j);
                    const float *m = mod_cf(r / H, r % H);
                    float *xr = v.x + size_t(r) * D;
                    add_gated64_vnni(xr, v.proj + size_t(j) * D, m + 2 * D);
                    condition1_vnni(xr, v.cond + size_t(j) * D, m + 3 * D, b.mlp_norm);
                }
                quantize_rows_u7(v.cond, v.u_cond, v.x_min, v.x_scale, out_rows, D);
                mlp_fused_vnni(out_rows, b.mlp_width, v.u_cond, v.x_min, v.x_scale, b.up, b.down_q,
                               b.down_scale, b.down_wsums, b.down_b, v.mlp_hid_f, v.u_hid, v.h_min,
                               v.h_scale, v.mlp_out);
                for (int i = 0; i < out_rows; ++i) {
                    const int r = out_to_row(i);
                    const float *m = mod_cf(r / H, r % H);
                    float *xr = v.x + size_t(r) * D;
                    add_gated64_vnni(xr, v.mlp_out + size_t(i) * D, m + 5 * D);
                    if (last_layer)
                        condition1_vnni(xr, v.cond + size_t(i) * D, nullptr, p->final_norm);
                }
                if (common > 0 && !last_layer)
                    for (int i = 1; i < n; ++i)
                        std::memcpy(v.x + size_t(i) * H * D, v.x, size_t(common) * D * sizeof(float));
            }
            quantize_rows_u7(v.cond, v.u_cond, v.x_min, v.x_scale, n, D);
            mlp_fused_vnni(n, p->head_width, v.u_cond, v.x_min, v.x_scale, p->head_up,
                           p->head_down_q, p->head_down_scale, p->head_down_wsums, p->head_down_b,
                           v.mlp_hid_f, v.u_hid, v.h_min, v.h_scale, v.mlp_out);
            if (t + 1 < K) {
                for (int i = 0; i < n; ++i) {
                    float *hx = v.history + size_t(i) * H * D;
                    std::memmove(hx, hx + D, (H - 1) * D * sizeof(float));
                    std::memcpy(hx + (H - 1) * D, v.mlp_out + size_t(i) * D, D * sizeof(float));
                }
            }
        }
        if (!goal) {
            std::memcpy(costs, v.mlp_out, size_t(n) * D * sizeof(float));
            return;
        }
        for (int i = 0; i < n; ++i) {
            const float *pred = v.mlp_out + size_t(i) * D;
            __m512 acc = _mm512_setzero_ps();
            for (int j = 0; j < D; j += 16) {
                const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(pred + j), _mm512_loadu_ps(goal + j));
                acc = _mm512_fmadd_ps(d, d, acc);
            }
            costs[i] = _mm512_reduce_add_ps(acc);
        }
    }

    bool predict_end(const float *states, const float *past, const float *plans, float *z_end,
                     int count) override {
        const int total = (count > 0 && count <= batch) ? count : batch;
        struct job {
            const vnni_scorer *self;
            const float *states, *past, *plans;
            float *z_end;
            int total;
        } work{this, states, past, plans, z_end, total};
        pool.apply(&work, [](void *data, int i) noexcept {
            const auto &j = *static_cast<const job *>(data);
            const int c0 = j.total * i / j.self->workers, c1 = j.total * (i + 1) / j.self->workers;
            if (c1 > c0)
                j.self->run_slice(j.self->slices[i], c1 - c0, j.states, j.past,
                                  j.plans + size_t(c0) * j.self->horizon * 2, nullptr,
                                  j.z_end + size_t(c0) * D);
        });
        return true;
    }

    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        struct job {
            const vnni_scorer *self;
            const float *states, *past, *plans, *goal;
            float *costs;
        } work{this, states, past, plans, goal, costs};
        pool.apply(&work, [](void *data, int i) noexcept {
            const auto &j = *static_cast<const job *>(data);
            const auto &sl = j.self->slices[i];
            j.self->run_slice(sl, sl.count, j.states, j.past,
                              j.plans + size_t(sl.start) * j.self->horizon * 2, j.goal,
                              j.costs + sl.start);
        });
    }
};

} // namespace

std::shared_ptr<const cpu::vnni_panels> pack_int8_vnni(const predictor_any &weights) {
    return std::make_shared<cpu::vnni_panels>(weights);
}

std::unique_ptr<scorer> make_int8_vnni_scorer(std::shared_ptr<const cpu::vnni_panels> weights,
                                              int workers, int batch, int horizon) {
    if (workers < 1)
        throw std::invalid_argument("AVX-512 VNNI scoring requires at least one worker");
    auto result = std::make_unique<vnni_scorer>(std::move(weights), workers, batch, horizon);
    if (std::getenv("JEPA_TRACE_DISPATCH"))
        std::fprintf(stderr, "jepa: cpu avx512_vnni workers=%d batch=%d horizon=%d\n",
                     result->workers, batch, horizon);
    return result;
}

} // namespace jepa::kernels
