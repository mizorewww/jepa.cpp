#include "../team.h"
#include "int8_avx2.h"
#include "normalize_avx2.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace jepa::kernels {
namespace {

constexpr int D = 64;
constexpr int H = 3;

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

inline void add_gated64(float *__restrict x, const float *__restrict y, const float *__restrict g) {
#pragma GCC unroll 8
    for (int j = 0; j < 64; j += 8) {
        const auto xv = _mm256_loadu_ps(x + j);
        const auto yv = _mm256_loadu_ps(y + j);
        const auto gv = _mm256_loadu_ps(g + j);
        _mm256_storeu_ps(x + j, _mm256_fmadd_ps(yv, gv, xv));
    }
}

template <int Shared>
inline void compact_attention_i8(const float *__restrict queries, const float *__restrict kv_buf,
                                 float *__restrict out, int n, int heads, bool last) {
    const int inner = heads * 64;
    const int kv_stride = 2 * inner;
    constexpr int suffix = 3 - Shared;
    const int total = last ? n : Shared + n * suffix;

    for (int i = 0; i < total; ++i) {
        const int frame = last ? 2 : (i < Shared ? i : Shared + (i - Shared) % suffix);
        const int group = last ? i : (i < Shared ? 0 : (i - Shared) / suffix);
        auto kv = [&](int f) {
            const int idx = (f < Shared) ? f : (Shared + group * suffix + (f - Shared));
            return kv_buf + size_t(idx) * kv_stride;
        };
        float *dst = out + size_t(i) * inner;
        if (!frame) {
            std::memcpy(dst, kv(0) + inner, size_t(inner) * sizeof(float));
            continue;
        }
        const int q_idx = last ? i : (Shared ? (i - 1) : (group * 2 + frame - 1));
        const float *q_row = queries + size_t(q_idx) * inner;
        const float *kv0 = kv(0);
        const float *kv1 = kv(1);
        const float *kv2 = (frame == 2) ? kv(2) : nullptr;
        for (int h = 0; h < heads; ++h) {
            const int ho = h * 64;
            const float *qh = q_row + ho;
            double s0 = avx2::dot64(qh, kv0 + ho) * 0.125;
            double s1 = avx2::dot64(qh, kv1 + ho) * 0.125;
            if (frame == 1) {
                const double peak = s0 > s1 ? s0 : s1;
                const float p0 = (s0 == peak) ? 1.f : std::exp(float(s0 - peak));
                const float p1 = (s1 == peak) ? 1.f : std::exp(float(s1 - peak));
                const float inv = 1.f / (p0 + p1);
                const auto w0 = _mm256_set1_ps(p0 * inv);
                const auto w1 = _mm256_set1_ps(p1 * inv);
                const float *v0 = kv0 + inner + ho;
                const float *v1 = kv1 + inner + ho;
                float *dh = dst + ho;
#pragma GCC unroll 8
                for (int j = 0; j < 64; j += 8) {
                    const auto acc =
                        _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + j),
                                        _mm256_mul_ps(w0, _mm256_loadu_ps(v0 + j)));
                    _mm256_storeu_ps(dh + j, acc);
                }
            } else {
                double s2 = avx2::dot64(qh, kv2 + ho) * 0.125;
                double peak = s0 > s1 ? s0 : s1;
                if (s2 > peak)
                    peak = s2;
                const float p0 = (s0 == peak) ? 1.f : std::exp(float(s0 - peak));
                const float p1 = (s1 == peak) ? 1.f : std::exp(float(s1 - peak));
                const float p2 = (s2 == peak) ? 1.f : std::exp(float(s2 - peak));
                const float inv = 1.f / (p0 + p1 + p2);
                const auto w0 = _mm256_set1_ps(p0 * inv);
                const auto w1 = _mm256_set1_ps(p1 * inv);
                const auto w2 = _mm256_set1_ps(p2 * inv);
                const float *v0 = kv0 + inner + ho;
                const float *v1 = kv1 + inner + ho;
                const float *v2 = kv2 + inner + ho;
                float *dh = dst + ho;
#pragma GCC unroll 8
                for (int j = 0; j < 64; j += 8) {
                    auto acc = _mm256_mul_ps(w0, _mm256_loadu_ps(v0 + j));
                    acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + j), acc);
                    acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v2 + j), acc);
                    _mm256_storeu_ps(dh + j, acc);
                }
            }
        }
    }
}

struct packed_block_i8 {
    const float *mod_w, *mod_b; // Keep tiny modulation in FP32
    affine attn_norm;
    int8_avx2::qmatrix q, kv, proj, up;
    const int8_t *down_q;
    const float *down_scale, *down_wsums, *down_b;
    affine mlp_norm;
    int mlp_width;
};

} // namespace

namespace cpu {
struct int8_panels {
    int depth, heads, inner, head_width;
    const float *position;
    const float *act_in_w, *act_in_b;
    const float *act_out_w, *act_out_b;
    std::vector<packed_block_i8> blocks;
    affine final_norm;
    const float *head_up_w, *head_up_b;
    const float *head_down_w, *head_down_b;
    std::vector<std::vector<float>> f_storage;
    std::vector<std::vector<int8_t>> i8_storage;

    int8_panels(const predictor_any &w)
        : depth(w.depth), heads(w.heads), inner(w.heads * 64), head_width(w.head_width),
          position(w.position), act_in_b(w.action_in.bias), act_out_b(w.action_out.bias),
          final_norm(w.norm), head_up_b(w.up.bias), head_down_b(w.down.bias) {
        auto add_pack16 = [&](const float *src, int n, int k) -> const float * {
            auto &v = f_storage.emplace_back();
            float *dst = align64_f(v, size_t(n) * k);
            avx2::pack16(src, dst, n, k);
            return dst;
        };
        auto add_pack_down_f32 = [&](const float *src, int n, int k) -> const float * {
            auto &v = f_storage.emplace_back();
            float *dst = align64_f(v, size_t(n) * k);
            avx2::pack_mlp_down(src, dst, n, k);
            return dst;
        };
        auto add_qmat = [&](const float *src, const float *bias, int n, int k) {
            int8_t *qp = align64_i8(i8_storage.emplace_back(), size_t(n) * k);
            float *sp = align64_f(f_storage.emplace_back(), n);
            float *wp = align64_f(f_storage.emplace_back(), n);
            int8_avx2::pack_w7(src, qp, sp, wp, n, k);
            return int8_avx2::qmatrix{qp, sp, wp, bias, n, k};
        };
        auto add_down = [&](const float *src, int n, int k, const int8_t *&qp_out,
                            const float *&sp_out, const float *&wp_out) {
            int8_t *qp = align64_i8(i8_storage.emplace_back(), size_t(n) * k);
            float *sp = align64_f(f_storage.emplace_back(), n);
            float *wp = align64_f(f_storage.emplace_back(), size_t(k / 32) * n);
            int8_avx2::pack_w7_down_sliced(src, qp, sp, wp, n, k);
            qp_out = qp;
            sp_out = sp;
            wp_out = wp;
        };

        act_in_w = add_pack16(w.action_in.weight, D, 2);
        act_out_w = add_pack16(w.action_out.weight, D, D);
        blocks.resize(depth);
        for (int i = 0; i < depth; ++i) {
            const auto &sb = w.blocks[i];
            auto &db = blocks[i];
            db.mlp_width = sb.mlp_width;
            db.mod_w = add_pack16(sb.modulation.weight, 384, D);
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
        head_up_w = add_pack16(w.up.weight, head_width, D);
        head_down_w = add_pack_down_f32(w.down.weight, D, head_width);
    }
};
} // namespace cpu

namespace {

struct int8_scorer final : scorer {
    std::shared_ptr<const cpu::int8_panels> p;
    int workers, batch, horizon;
    cpu::team pool;

    struct slice {
        int start, count;
        float *act_in, *act_emb, *act_out, *mod_base;
        float *history, *x, *cond, *q_in, *queries, *kv, *mixed, *proj, *mlp_hid_f, *mlp_out;
        float *x_min, *x_scale, *q_min, *q_scale, *h_min, *h_scale;
        uint8_t *u_cond, *u_q, *u_mixed, *u_hid;
    };
    std::vector<float> f_arena;
    std::vector<uint8_t> u_arena;
    std::vector<slice> slices;
    size_t workspace_bytes_val = 0;

    int8_scorer(std::shared_ptr<const cpu::int8_panels> weights, int req_workers, int s, int k)
        : p(std::move(weights)), workers(std::max(1, std::min(req_workers, s))), batch(s),
          horizon(k), pool(workers) {
        const int depth = p->depth;
        const int inner = p->inner;
        auto round16 = [](size_t n) { return (n + 15) & ~size_t(15); };
        auto round64 = [](size_t n) { return (n + 63) & ~size_t(63); };
        size_t total_f = 0, total_u = 0;
        std::vector<size_t> off_f(workers), off_u(workers);
        for (int w = 0; w < workers; ++w) {
            const int c0 = batch * w / workers, c1 = batch * (w + 1) / workers;
            const int n = (w == 0) ? std::max(c1 - c0, std::min(batch, 12)) : (c1 - c0);
            const size_t act_rows = size_t(H - 1) + size_t(n) * horizon;
            const size_t rows = size_t(n) * H;
            off_f[w] = total_f;
            off_u[w] = total_u;
            total_f += round16(act_rows * 2) + 2 * round16(act_rows * D) +
                       round16(size_t(depth) * act_rows * 384) + 3 * round16(rows * D) +
                       round16(size_t(n) * 2 * D) + round16(size_t(n) * 2 * inner) +
                       round16(rows * 2 * inner) + round16(rows * inner) + round16(rows * D) +
                       round16(24 * 32) + round16(rows * D) + 4 * round16(rows) + 2 * round16(24);
            total_u += round64(rows * D) + round64(size_t(n) * 2 * D) + round64(rows * inner) +
                       round64(24 * 32);
        }
        workspace_bytes_val = total_f * sizeof(float) + total_u;
        float *fbase = align64_f(f_arena, total_f);
        u_arena.resize(total_u + 63);
        void *up = u_arena.data();
        size_t ub = u_arena.size();
        uint8_t *ubase = static_cast<uint8_t *>(std::align(64, total_u, up, ub));

        slices.resize(workers);
        for (int w = 0; w < workers; ++w) {
            const int c0 = batch * w / workers;
            const int c1 = batch * (w + 1) / workers;
            const int n = (w == 0) ? std::max(c1 - c0, std::min(batch, 12)) : (c1 - c0);
            const size_t act_rows = size_t(H - 1) + size_t(n) * horizon;
            const size_t rows = size_t(n) * H;
            float *fc = fbase + off_f[w];
            uint8_t *uc = ubase + off_u[w];
            auto af = [&](size_t cnt) {
                float *r = fc;
                fc += round16(cnt);
                return r;
            };
            auto au = [&](size_t cnt) {
                uint8_t *r = uc;
                uc += round64(cnt);
                return r;
            };
            slice &sl = slices[w];
            sl.start = c0;
            sl.count = c1 - c0;
            sl.act_in = af(act_rows * 2);
            sl.act_emb = af(act_rows * D);
            sl.act_out = af(act_rows * D);
            sl.mod_base = af(size_t(depth) * act_rows * 384);
            sl.history = af(rows * D);
            sl.x = af(rows * D);
            sl.cond = af(rows * D);
            sl.q_in = af(size_t(n) * 2 * D);
            sl.queries = af(size_t(n) * 2 * inner);
            sl.kv = af(rows * 2 * inner);
            sl.mixed = af(rows * inner);
            sl.proj = af(rows * D);
            sl.mlp_hid_f = af(24 * 32);
            sl.mlp_out = af(rows * D);
            sl.x_min = af(rows);
            sl.x_scale = af(rows);
            sl.q_min = af(rows);
            sl.q_scale = af(rows);
            sl.h_min = af(24);
            sl.h_scale = af(24);
            sl.u_cond = au(rows * D);
            sl.u_q = au(size_t(n) * 2 * D);
            sl.u_mixed = au(rows * inner);
            sl.u_hid = au(24 * 32);
        }
    }

    static void silu(float *v, size_t count) {
        for (size_t i = 0; i < count; ++i)
            v[i] = v[i] / (1.f + std::exp(-v[i]));
    }

    void run_slice(const slice &v, int n, const float *states, const float *past, const float *plans,
                   const float *goal, float *costs) const {
        if (n <= 0)
            return;
        const int K = horizon;
        const int depth = p->depth;
        const int heads = p->heads;
        const int inner = p->inner;
        const int act_rows = (H - 1) + n * K;

        std::memcpy(v.act_in, past, (H - 1) * 2 * sizeof(float));
        std::memcpy(v.act_in + (H - 1) * 2, plans, size_t(n) * K * 2 * sizeof(float));
        for (int i = 0; i < n; ++i)
            std::memcpy(v.history + size_t(i) * H * D, states, H * D * sizeof(float));

        avx2::project_st<false, 2>(v.act_in, p->act_in_w, p->act_in_b, v.act_emb, act_rows, D, 2);
        silu(v.act_emb, size_t(act_rows) * D);
        avx2::project_st<false, 64>(v.act_emb, p->act_out_w, p->act_out_b, v.act_out, act_rows, D,
                                    64);
        silu(v.act_out, size_t(act_rows) * D);
        for (int l = 0; l < depth; ++l) {
            float *mod_l = v.mod_base + size_t(l) * act_rows * 384;
            avx2::project_st<false, 64>(v.act_out, p->blocks[l].mod_w, p->blocks[l].mod_b, mod_l,
                                        act_rows, 384, 64);
        }

        for (int t = 0; t < K; ++t) {
            for (int i = 0; i < n; ++i) {
                const float *src = v.history + size_t(i) * H * D;
                float *dst = v.x + size_t(i) * H * D;
                for (int j = 0; j < H * D; j += 8)
                    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(src + j),
                                                            _mm256_loadu_ps(p->position + j)));
            }

            const int common = (t < 2 && n > 1) ? (2 - t) : 0;
            const int suffix = H - common;
            const int active_rows = common + n * suffix;

            for (int l = 0; l < depth; ++l) {
                const auto &b = p->blocks[l];
                const bool last_layer = (l + 1 == depth);
                const float *mod_l = v.mod_base + size_t(l) * act_rows * 384;
                auto mod_cf = [&](int cand, int frame) -> const float * {
                    const int step = frame + t;
                    const int idx = (step < H - 1) ? step : ((H - 1) + cand * K + (step - (H - 1)));
                    return mod_l + size_t(idx) * 384;
                };
                auto compact_to_row = [&](int idx) -> int {
                    if (idx < common)
                        return idx;
                    const int j = idx - common;
                    return (j / suffix) * H + common + (j % suffix);
                };

                {
                    int idx = 0;
                    for (; idx + 4 <= active_rows; idx += 4) {
                        const float *xs[4], *ms[4];
                        for (int q = 0; q < 4; ++q) {
                            const int r = compact_to_row(idx + q);
                            xs[q] = v.x + size_t(r) * D;
                            ms[q] = mod_cf(r / H, r % H);
                        }
                        cpu::x86_avx2::condition4(xs, v.cond + size_t(idx) * D, ms, b.attn_norm);
                    }
                    for (; idx < active_rows; ++idx) {
                        const int r = compact_to_row(idx);
                        cpu::x86_avx2::condition1(v.x + size_t(r) * D, v.cond + size_t(idx) * D,
                                                  mod_cf(r / H, r % H), b.attn_norm);
                    }
                }

                // Quantize cond once and reuse for both Q and KV!
                int8_avx2::quantize_rows_u6(v.cond, v.u_cond, v.x_min, v.x_scale, active_rows, D);

                if (last_layer) {
                    for (int i = 0; i < n; ++i) {
                        const int c_idx = common + (i + 1) * suffix - 1;
                        std::memcpy(v.u_q + size_t(i) * D, v.u_cond + size_t(c_idx) * D, D);
                        v.q_min[i] = v.x_min[c_idx];
                        v.q_scale[i] = v.x_scale[c_idx];
                    }
                    int8_avx2::project_i8<64>(v.u_q, v.q_min, v.q_scale, b.q, v.queries, n);
                } else if (common > 0) {
                    int8_avx2::project_i8<64>(v.u_cond + D, v.x_min + 1, v.x_scale + 1, b.q,
                                              v.queries, active_rows - 1);
                } else {
                    for (int i = 0; i < n; ++i) {
                        std::memcpy(v.u_q + size_t(i) * 2 * D, v.u_cond + size_t(i * H + 1) * D,
                                    2 * D);
                        v.q_min[i * 2] = v.x_min[i * H + 1];
                        v.q_scale[i * 2] = v.x_scale[i * H + 1];
                        v.q_min[i * 2 + 1] = v.x_min[i * H + 2];
                        v.q_scale[i * 2 + 1] = v.x_scale[i * H + 2];
                    }
                    int8_avx2::project_i8<64>(v.u_q, v.q_min, v.q_scale, b.q, v.queries, 2 * n);
                }
                int8_avx2::project_i8<64>(v.u_cond, v.x_min, v.x_scale, b.kv, v.kv, active_rows);

                if (common == 2)
                    compact_attention_i8<2>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else if (common == 1)
                    compact_attention_i8<1>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else
                    compact_attention_i8<0>(v.queries, v.kv, v.mixed, n, heads, last_layer);

                const int out_rows = last_layer ? n : active_rows;
                auto out_to_row = [&](int idx) -> int {
                    return last_layer ? (idx * H + H - 1) : compact_to_row(idx);
                };

                int8_avx2::quantize_rows_u6(v.mixed, v.u_mixed, v.x_min, v.x_scale, out_rows,
                                            inner);
                if (inner == 256)
                    int8_avx2::project_i8<256>(v.u_mixed, v.x_min, v.x_scale, b.proj, v.proj,
                                               out_rows);
                else if (inner == 128)
                    int8_avx2::project_i8<128>(v.u_mixed, v.x_min, v.x_scale, b.proj, v.proj,
                                               out_rows);
                else
                    int8_avx2::project_i8<0>(v.u_mixed, v.x_min, v.x_scale, b.proj, v.proj,
                                             out_rows);

                {
                    int idx = 0;
                    for (; idx + 4 <= out_rows; idx += 4) {
                        const float *xs[4], *ms[4];
                        for (int q = 0; q < 4; ++q) {
                            const int r = out_to_row(idx + q);
                            const float *m = mod_cf(r / H, r % H);
                            float *xr = v.x + size_t(r) * D;
                            add_gated64(xr, v.proj + size_t(idx + q) * D, m + 2 * D);
                            xs[q] = xr;
                            ms[q] = m + 3 * D;
                        }
                        cpu::x86_avx2::condition4(xs, v.cond + size_t(idx) * D, ms, b.mlp_norm);
                    }
                    for (; idx < out_rows; ++idx) {
                        const int r = out_to_row(idx);
                        const float *m = mod_cf(r / H, r % H);
                        float *xr = v.x + size_t(r) * D;
                        add_gated64(xr, v.proj + size_t(idx) * D, m + 2 * D);
                        cpu::x86_avx2::condition1(xr, v.cond + size_t(idx) * D, m + 3 * D,
                                                  b.mlp_norm);
                    }
                }

                int8_avx2::quantize_rows_u6(v.cond, v.u_cond, v.x_min, v.x_scale, out_rows, D);
                int8_avx2::mlp_fused_i8(out_rows, b.mlp_width, v.u_cond, v.x_min, v.x_scale, b.up,
                                        b.down_q, b.down_scale, b.down_wsums, b.down_b, v.mlp_hid_f,
                                        v.u_hid, v.h_min, v.h_scale, v.mlp_out);

                for (int idx = 0; idx < out_rows; ++idx) {
                    const int r = out_to_row(idx);
                    const float *m = mod_cf(r / H, r % H);
                    float *xr = v.x + size_t(r) * D;
                    add_gated64(xr, v.mlp_out + size_t(idx) * D, m + 5 * D);
                    if (last_layer)
                        cpu::x86_avx2::condition1(xr, v.cond + size_t(idx) * D, nullptr,
                                                  p->final_norm);
                }

                if (common > 0 && !last_layer) {
                    for (int i = 1; i < n; ++i)
                        std::memcpy(v.x + size_t(i) * H * D, v.x, size_t(common) * D * sizeof(float));
                }
            }

            // Keep final readout head in exact FP32 AVX2 (<15% compute) for high rollout fidelity!
            avx2::mlp_fused(n, p->head_width, v.cond, p->head_up_w, p->head_up_b, p->head_down_w,
                            p->head_down_b, v.mlp_hid_f, v.mlp_out);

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
            __m256 acc = _mm256_setzero_ps();
#pragma GCC unroll 8
            for (int j = 0; j < D; j += 8) {
                const auto d = _mm256_sub_ps(_mm256_loadu_ps(pred + j), _mm256_loadu_ps(goal + j));
                acc = _mm256_fmadd_ps(d, d, acc);
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, acc);
            float cost = 0.f;
            for (float f : tmp)
                cost += f;
            costs[i] = cost;
        }
    }

    bool predict_end(const float *states, const float *past, const float *plans, float *z_end,
                     int count) override {
        const int total = (count > 0 && count <= batch) ? count : batch;
        if (total <= 12 || workers == 1) {
            run_slice(slices[0], total, states, past, plans, nullptr, z_end);
            return true;
        }
        struct job {
            const int8_scorer *self;
            const float *states, *past, *plans;
            float *z_end;
            int total;
        } work{this, states, past, plans, z_end, total};
        pool.apply(&work, [](void *data, int i) noexcept {
            const auto &j = *static_cast<const job *>(data);
            const int c0 = j.total * i / j.self->workers;
            const int c1 = j.total * (i + 1) / j.self->workers;
            const int n = c1 - c0;
            if (n > 0)
                j.self->run_slice(j.self->slices[i], n, j.states, j.past,
                                  j.plans + size_t(c0) * j.self->horizon * 2, nullptr,
                                  j.z_end + size_t(c0) * D);
        });
        return true;
    }

    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        struct job {
            const int8_scorer *self;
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

std::shared_ptr<const cpu::int8_panels> pack_int8_avx2(const predictor_any &weights) {
    return std::make_shared<cpu::int8_panels>(weights);
}

std::unique_ptr<scorer> make_int8_avx2_scorer(std::shared_ptr<const cpu::int8_panels> weights,
                                              int workers, int batch, int horizon) {
    if (workers < 1)
        throw std::invalid_argument("INT8 AVX2 scoring requires at least one worker");
    auto result = std::make_unique<int8_scorer>(std::move(weights), workers, batch, horizon);
    if (std::getenv("JEPA_TRACE_DISPATCH")) {
        std::fprintf(stderr,
                     "jepa: cpu int8_avx2 workspace_bytes=%zu workers=%d batch=%d horizon=%d "
                     "depth=%d heads=%d mlp=%d\n",
                     result->workspace_bytes_val, result->workers, batch, horizon,
                     result->p->depth, result->p->heads, result->p->blocks[0].mlp_width);
    }
    return result;
}

} // namespace jepa::kernels
