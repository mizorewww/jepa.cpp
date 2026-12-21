#include "../team.h"
#include "avx2.h"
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

inline float *align64(std::vector<float> &buf, size_t count) {
    buf.resize(count + 15);
    void *p = buf.data();
    size_t bytes = buf.size() * sizeof(float);
    return static_cast<float *>(std::align(64, count * sizeof(float), p, bytes));
}

// Fast AVX2 residual + gate: x[j] += y[j] * g[j] for j in [0, 64)
inline void add_gated64(float *__restrict x, const float *__restrict y, const float *__restrict g) {
#pragma GCC unroll 8
    for (int j = 0; j < 64; j += 8) {
        const auto xv = _mm256_loadu_ps(x + j);
        const auto yv = _mm256_loadu_ps(y + j);
        const auto gv = _mm256_loadu_ps(g + j);
        _mm256_storeu_ps(x + j, _mm256_fmadd_ps(yv, gv, xv));
    }
}

// Vectorized causal attention for H=3, arbitrary heads (head_dim=64), arbitrary Shared in {0,1,2}.
template <int Shared>
inline void compact_attention_avx2(const float *__restrict queries, const float *__restrict kv_buf,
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

struct packed_block_avx2 {
    const float *mod_w, *mod_b;
    affine attn_norm;
    const float *q_w, *kv_w;
    const float *proj_w, *proj_b;
    affine mlp_norm;
    const float *up_w, *up_b;
    const float *down_w, *down_b;
    int mlp_width;
};

} // namespace

namespace cpu {
struct avx2_panels {
    int depth, heads, inner, head_width;
    const float *position;
    const float *act_in_w, *act_in_b;
    const float *act_out_w, *act_out_b;
    std::vector<packed_block_avx2> blocks;
    affine final_norm;
    const float *head_up_w, *head_up_b;
    const float *head_down_w, *head_down_b;
    std::vector<std::vector<float>> storage;

    avx2_panels(const predictor_any &w)
        : depth(w.depth), heads(w.heads), inner(w.heads * 64), head_width(w.head_width),
          position(w.position), act_in_b(w.action_in.bias), act_out_b(w.action_out.bias),
          final_norm(w.norm), head_up_b(w.up.bias), head_down_b(w.down.bias) {
        auto add_pack16 = [&](const float *src, int n, int k) -> const float * {
            auto &v = storage.emplace_back();
            float *dst = align64(v, size_t(n) * k);
            avx2::pack16(src, dst, n, k);
            return dst;
        };
        auto add_pack_down = [&](const float *src, int n, int k) -> const float * {
            auto &v = storage.emplace_back();
            float *dst = align64(v, size_t(n) * k);
            avx2::pack_mlp_down(src, dst, n, k);
            return dst;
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
            // Pack Q [inner, D] and KV [2*inner, D] contiguously (pack16 splits cleanly at inner).
            const float *qkv = add_pack16(sb.qkv.weight, 3 * inner, D);
            db.q_w = qkv;
            db.kv_w = qkv + size_t(inner) * D;
            db.proj_w = add_pack16(sb.projection.weight, D, inner);
            db.proj_b = sb.projection.bias;
            db.mlp_norm = sb.mlp_norm;
            db.up_w = add_pack16(sb.up.weight, sb.mlp_width, D);
            db.up_b = sb.up.bias;
            db.down_w = add_pack_down(sb.down.weight, D, sb.mlp_width);
            db.down_b = sb.down.bias;
        }
        head_up_w = add_pack16(w.up.weight, head_width, D);
        head_down_w = add_pack_down(w.down.weight, D, head_width);
    }
};
} // namespace cpu

namespace {

struct avx2_scorer final : scorer {
    std::shared_ptr<const cpu::avx2_panels> p;
    int workers, batch, horizon;
    cpu::team pool;

    struct slice {
        int start, count;
        float *act_in;   // [act_rows, 2]
        float *act_emb;  // [act_rows, 64]
        float *act_out;  // [act_rows, 64]
        float *mod_base; // [depth, act_rows, 384]
        float *history;  // [count * 3, 64]
        float *x;        // [count * 3, 64]
        float *cond;     // [count * 3, 64]
        float *q_in;     // [count * 2, 64]
        float *queries;  // [count * 2, inner]
        float *kv;       // [count * 3, 2 * inner]
        float *mixed;    // [count * 3, inner]
        float *proj;     // [count * 3, 64]
        float *mlp_hid;  // [24, 32] (L1d resident!)
        float *mlp_out;  // [count * 3, 64]
    };
    std::vector<float> arena;
    std::vector<slice> slices;
    size_t workspace_bytes_val = 0;

    avx2_scorer(std::shared_ptr<const cpu::avx2_panels> weights, int req_workers, int s, int k)
        : p(std::move(weights)), workers(std::max(1, std::min(req_workers, s))), batch(s),
          horizon(k), pool(workers) {
        const int depth = p->depth;
        const int inner = p->inner;
        auto round16 = [](size_t n) { return (n + 15) & ~size_t(15); };
        size_t total_floats = 0;
        std::vector<size_t> offsets(workers);
        for (int w = 0; w < workers; ++w) {
            const int c0 = batch * w / workers;
            const int c1 = batch * (w + 1) / workers;
            const int n = (w == 0) ? std::max(c1 - c0, std::min(batch, 12)) : (c1 - c0);
            const size_t act_rows = size_t(H - 1) + size_t(n) * horizon;
            const size_t rows = size_t(n) * H;
            offsets[w] = total_floats;
            total_floats += round16(act_rows * 2);
            total_floats += round16(act_rows * D);
            total_floats += round16(act_rows * D);
            total_floats += round16(size_t(depth) * act_rows * 384);
            total_floats += round16(rows * D);
            total_floats += round16(rows * D);
            total_floats += round16(rows * D);
            total_floats += round16(size_t(n) * 2 * D);
            total_floats += round16(size_t(n) * 2 * inner);
            total_floats += round16(rows * 2 * inner);
            total_floats += round16(rows * inner);
            total_floats += round16(rows * D);
            total_floats += round16(24 * avx2::mlp_tile);
            total_floats += round16(rows * D);
        }
        workspace_bytes_val = total_floats * sizeof(float);
        float *base = align64(arena, total_floats);
        slices.resize(workers);
        for (int w = 0; w < workers; ++w) {
            const int c0 = batch * w / workers;
            const int c1 = batch * (w + 1) / workers;
            const int n_cap = (w == 0) ? std::max(c1 - c0, std::min(batch, 12)) : (c1 - c0);
            const size_t act_rows = size_t(H - 1) + size_t(n_cap) * horizon;
            const size_t rows = size_t(n_cap) * H;
            float *cur = base + offsets[w];
            auto alloc = [&](size_t cnt) {
                float *r = cur;
                cur += round16(cnt);
                return r;
            };
            slice &sl = slices[w];
            sl.start = c0;
            sl.count = c1 - c0;
            sl.act_in = alloc(act_rows * 2);
            sl.act_emb = alloc(act_rows * D);
            sl.act_out = alloc(act_rows * D);
            sl.mod_base = alloc(size_t(depth) * act_rows * 384);
            sl.history = alloc(rows * D);
            sl.x = alloc(rows * D);
            sl.cond = alloc(rows * D);
            sl.q_in = alloc(size_t(n_cap) * 2 * D);
            sl.queries = alloc(size_t(n_cap) * 2 * inner);
            sl.kv = alloc(rows * 2 * inner);
            sl.mixed = alloc(rows * inner);
            sl.proj = alloc(rows * D);
            sl.mlp_hid = alloc(24 * avx2::mlp_tile);
            sl.mlp_out = alloc(rows * D);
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

        // 1. Assemble shared past actions + candidate plans once across all K steps.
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

        // 2. Autoregressive rollout for K steps.
        for (int t = 0; t < K; ++t) {
            // x = history + frame_pos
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

                // A. Attention conditioning on active_rows compact rows.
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

                // B. Compact Q & KV projections.
                if (last_layer) {
                    for (int i = 0; i < n; ++i) {
                        const int c_idx = common + (i + 1) * suffix - 1;
                        std::memcpy(v.q_in + size_t(i) * D, v.cond + size_t(c_idx) * D,
                                    D * sizeof(float));
                    }
                    avx2::project_st<false, 64>(v.q_in, b.q_w, nullptr, v.queries, n, inner, 64);
                } else if (common > 0) {
                    // cond[0] is frame 0 (omitted); cond[1..active_rows-1] are contiguous queries!
                    avx2::project_st<false, 64>(v.cond + D, b.q_w, nullptr, v.queries,
                                                active_rows - 1, inner, 64);
                } else {
                    for (int i = 0; i < n; ++i)
                        std::memcpy(v.q_in + size_t(i) * 2 * D, v.cond + size_t(i * H + 1) * D,
                                    2 * D * sizeof(float));
                    avx2::project_st<false, 64>(v.q_in, b.q_w, nullptr, v.queries, 2 * n, inner,
                                                64);
                }
                avx2::project_st<false, 64>(v.cond, b.kv_w, nullptr, v.kv, active_rows, 2 * inner,
                                            64);

                // C. Causal Attention.
                if (common == 2)
                    compact_attention_avx2<2>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else if (common == 1)
                    compact_attention_avx2<1>(v.queries, v.kv, v.mixed, n, heads, last_layer);
                else
                    compact_attention_avx2<0>(v.queries, v.kv, v.mixed, n, heads, last_layer);

                // D. Output projection -> Attention residual -> MLP conditioning -> Fused MLP -> Residual.
                const int out_rows = last_layer ? n : active_rows;
                auto out_to_row = [&](int idx) -> int {
                    return last_layer ? (idx * H + H - 1) : compact_to_row(idx);
                };

                avx2::project_st_dispatch(v.mixed, b.proj_w, b.proj_b, v.proj, out_rows, D, inner);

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

                avx2::mlp_fused(out_rows, b.mlp_width, v.cond, b.up_w, b.up_b, b.down_w, b.down_b,
                                v.mlp_hid, v.mlp_out);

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

            // Prediction head fused MLP: cond[n, 64] -> mlp_out[n, 64]
            avx2::mlp_fused(n, p->head_width, v.cond, p->head_up_w, p->head_up_b, p->head_down_w,
                            p->head_down_b, v.mlp_hid, v.mlp_out);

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
        // 3. Squared L2 cost against goal[64] using AVX2.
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
        // Avoid redundant multi-worker weight reads when batch is tiny.
        if (total <= 12 || workers == 1) {
            run_slice(slices[0], total, states, past, plans, nullptr, z_end);
            return true;
        }
        struct job {
            const avx2_scorer *self;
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
            const avx2_scorer *self;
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

std::shared_ptr<const cpu::avx2_panels> pack_avx2(const predictor_any &weights) {
    return std::make_shared<cpu::avx2_panels>(weights);
}

std::unique_ptr<scorer> make_avx2_scorer(std::shared_ptr<const cpu::avx2_panels> weights,
                                         int workers, int batch, int horizon) {
    if (workers < 1)
        throw std::invalid_argument("AVX2 scoring requires at least one worker");
    auto result = std::make_unique<avx2_scorer>(std::move(weights), workers, batch, horizon);
    if (std::getenv("JEPA_TRACE_DISPATCH")) {
        std::fprintf(stderr,
                     "jepa: cpu avx2 workspace_bytes=%zu workers=%d batch=%d horizon=%d depth=%d "
                     "heads=%d mlp=%d\n",
                     result->workspace_bytes_val, result->workers, batch, horizon,
                     result->p->depth, result->p->heads, result->p->blocks[0].mlp_width);
    }
    return result;
}

} // namespace jepa::kernels
