#pragma once
#include "../common/score.h"
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
#include "arm/normalize.h"
#endif
#include "short_attention.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace jepa::kernels::cpu {
inline constexpr int D = 64, H = 3, K = 8, T = 10, W = 2048;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
static_assert(D == 64);
using arm::condition;
using arm::normalize;
#else
inline void normalize(const float *x, float *out, float eps) {
    float sum[8]{};
    // Expose the eight independent accumulators to the vectorizer without
    // changing either the order within a lane or the final scalar reduction.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int j = 0; j < D; j += 8)
        for (int lane = 0; lane < 8; ++lane)
            sum[lane] += x[j + lane];
    float mean = 0;
    for (float a : sum)
        mean += a;
    mean /= D;
    float ss[8]{};
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int j = 0; j < D; j += 8)
        for (int lane = 0; lane < 8; ++lane) {
            const float d = x[j + lane] - mean;
            ss[lane] += d * d;
        }
    float var = 0;
    for (float s : ss)
        var += s;
    const float inv = 1.f / std::sqrt(var / D + eps);
    for (int j = 0; j < D; ++j)
        out[j] = (x[j] - mean) * inv;
}

inline void condition(const float *x, float *out, const float *mod, affine norm) {
    if (mod) {
        normalize(x, out, 1e-6f);
        for (int j = 0; j < D; ++j)
            out[j] = out[j] * (1.f + mod[D + j]) + mod[j];
        x = out;
    }
    normalize(x, out, 1e-5f);
    for (int j = 0; j < D; ++j)
        out[j] = out[j] * norm.weight[j] + norm.bias[j];
}

#endif

// All worker counts use the same immutable matrix layout. The model owns
// the original biases and position data. Only the matrix copies live here.
struct panels {
    predictor64 w;
    std::vector<std::vector<float>> packed;
    using pack_fn = void (*)(const float *, float *, int, int);
    panels(predictor64 weights, pack_fn transform) : w(weights) {
        auto pack = [&](affine &a, int n, int k) {
            // Keep 16-float panel loads within one cache line. Reserve enough
            // scalar padding to advance to any 64-byte boundary.
            auto &v = packed.emplace_back(n * k + 15);
            void *start = v.data();
            size_t bytes = v.size() * sizeof(float);
            auto *dst = static_cast<float *>(std::align(64, n * k * sizeof(float), start, bytes));
            transform(a.weight, dst, n, k);
            a.weight = dst;
        };
        pack(w.action_in, D, 2);
        pack(w.action_out, D, D);
        for (auto &b : w.block) {
            pack(b.modulation, 384, D);
            pack(b.qkv, 768, D);
            pack(b.projection, D, 256);
            pack(b.up, W, D);
            pack(b.down, D, W);
        }
        pack(w.up, W, D);
        pack(w.down, D, W);
    }
};

// The scheduler assigns complete candidate ranges to workers. A worker owns
// one workspace and runs all eight steps without cross-worker synchronization.
// Projection supplies a matched weight layout, matmul and fused activation.
template <class Projection, bool SharePrefix = false> struct cpu_score : scorer {
    std::shared_ptr<const panels> storage;
    const predictor64 w;
    int workers;
    static constexpr int action_rows(int n) {
        return SharePrefix ? Projection::action_rows(n) : n * T;
    }
    struct workspace {
        std::vector<float> mod[2], history, x, mixed, hidden;

        // Attention reads conditioned rows before writing its output. Its
        // output projection finishes before the next conditioning pass.
        // MLP input and output must coexist, each at most n * H * D floats.
        static_assert(2 * D <= 256 && Projection::scratch_width >= D);
        float *conditioned() { return mixed.data(); }
        float *mlp_output() { return mixed.data() + x.size(); }
        explicit workspace(int n)
            : history(n * H * D), x(n * H * D), mixed(std::max(n * H * 256, action_rows(n) * D)),
              hidden(std::max(n * H * Projection::scratch_width, action_rows(n) * D)) {
            for (auto &m : mod)
                m.resize(action_rows(n) * 384);
        }
    };
    std::vector<workspace> buffers;
    // Requested FP32 payload across workers, excluding packed weights,
    // allocator overhead and any extra vector capacity.
    std::size_t workspace_bytes() const {
        std::size_t elements = 0;
        for (const auto &v : buffers)
            elements += v.mod[0].size() + v.mod[1].size() + v.history.size() + v.x.size() +
                        v.mixed.size() + v.hidden.size();
        return elements * sizeof(float);
    }
    cpu_score(std::shared_ptr<const panels> weights, int n)
        : storage(std::move(weights)), w(storage->w), workers(n) {
        for (int i = 0; i < n; ++i)
            buffers.emplace_back(64 / n);
    }
    static void silu(float *v, int count) {
        for (int i = 0; i < count; ++i)
            v[i] = v[i] / (1.f + std::exp(-v[i]));
    }
    static void mlp(workspace &v, int n, affine up, affine down) {
        Projection::mlp(n, v.conditioned(), up, down, v.hidden.data(), v.mlp_output());
    }
    void run(workspace &v, int n, const float *states, const float *past, const float *plans,
             const float *goal, float *costs) {
        const int steps = action_rows(n);
        // Both action projections finish before attention or the MLP uses
        // these buffers. The raw [steps,2] inputs die after the first product.
        float *actions = v.mixed.data();
        float *embedding = v.hidden.data();
        if constexpr (SharePrefix) {
            // Two past actions per worker, then contiguous [candidate, K, 2] plans.
            std::copy_n(past, (H - 1) * 2, actions);
            std::copy_n(plans, n * K * 2, actions + (H - 1) * 2);
            // Clear padding left by the previous attention output.
            std::fill(actions + (H - 1 + n * K) * 2, actions + steps * 2, 0.f);
        }
        for (int i = 0; i < n; ++i) {
            std::copy_n(states, H * D, v.history.data() + i * H * D);
            if constexpr (!SharePrefix) {
                std::copy_n(past, 4, actions + i * T * 2);
                std::copy_n(plans + i * K * 2, K * 2, actions + i * T * 2 + 4);
            }
        }
        Projection::mm(steps, D, 2, actions, w.action_in, embedding);
        silu(embedding, steps * D);
        Projection::mm(steps, D, D, embedding, w.action_out, actions);
        silu(actions, steps * D);
        for (int layer = 0; layer < 2; ++layer)
            Projection::mm(steps, 384, D, actions, w.block[layer].modulation, v.mod[layer].data());
        for (int t = 0; t < K; ++t) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < H * D; ++j)
                    v.x[i * H * D + j] = v.history[i * H * D + j] + w.position[j];
            for (int layer = 0; layer < 2; ++layer) {
                const auto &b = w.block[layer];
                auto mod = [&](int row) {
                    const int step = row % H + t;
                    const int candidate = row / H;
                    const int offset =
                        SharePrefix ? (step < H - 1 ? 0 : candidate * K) : candidate * T;
                    return v.mod[layer].data() + (offset + step) * 384;
                };
                // All candidates start with the same states and two past actions.
                // Causality preserves two common rows at t=0 and one at t=1.
                const int common =
                    SharePrefix && n == Projection::prefix_candidates && t < 2 ? 2 - t : 0;
                int start = 0;
                if constexpr (SharePrefix) {
                    if (!common && n == Projection::prefix_candidates) {
                        for (; start < n * H; start += 4) {
                            const float *xs[4], *ms[4];
                            for (int k = 0; k < 4; ++k) {
                                xs[k] = v.x.data() + (start + k) * D;
                                ms[k] = mod(start + k);
                            }
                            Projection::condition4(xs, v.conditioned() + start * D, ms,
                                                   b.attention_norm);
                        }
                    }
                }
                int dst = start;
                for (int i = start; i < n * H; ++i) {
                    if (common && i >= H && i % H < common) {
                        if constexpr (Projection::share_qkv)
                            continue;
                        std::copy_n(v.conditioned() + i % H * D, D, v.conditioned() + dst * D);
                    } else {
                        condition(v.x.data() + i * D, v.conditioned() + dst * D, mod(i),
                                  b.attention_norm);
                    }
                    ++dst;
                }
                const int rows = layer ? n : n * H;
                Projection::attention(v, n, layer, b.qkv, common);
                // Map each projected row back to its candidate and history position.
                auto finish = [&](int count, int projected, int expanded, auto row) {
                    // QKV is dead. Its storage holds the attention projection
                    // until the residual consumes it, before MLP expansion.
                    float *projected_rows = v.hidden.data();
                    Projection::mm(projected, D, 256, v.mixed.data(), b.projection, projected_rows);
                    auto residual = [&](int i, int r, const float *m) {
                        auto *x = v.x.data() + r * D;
                        for (int j = 0; j < D; ++j)
                            x[j] += projected_rows[i * D + j] * m[2 * D + j];
                        return x;
                    };
                    int first = 0;
                    if constexpr (SharePrefix) {
                        if (n == Projection::prefix_candidates) {
                            // Projected rows are packed, but the residuals can be strided.
                            for (; first + 4 <= count; first += 4) {
                                const float *xs[4], *ms[4];
                                for (int k = 0; k < 4; ++k) {
                                    const int r = row(first + k);
                                    const auto *m = mod(r);
                                    xs[k] = residual(first + k, r, m);
                                    ms[k] = m + 3 * D;
                                }
                                Projection::condition4(xs, v.conditioned() + first * D, ms,
                                                       b.mlp_norm);
                            }
                        }
                    }
                    for (int i = first; i < count; ++i) {
                        const int r = row(i);
                        const auto *m = mod(r);
                        condition(residual(i, r, m), v.conditioned() + i * D, m + 3 * D,
                                  b.mlp_norm);
                    }
                    mlp(v, expanded, b.up, b.down);
                    for (int i = 0; i < count; ++i) {
                        const int r = row(i);
                        auto *x = v.x.data() + r * D;
                        for (int j = 0; j < D; ++j)
                            x[j] += v.mlp_output()[i * D + j] * mod(r)[5 * D + j];
                        if (layer)
                            condition(x, v.conditioned() + i * D, nullptr, w.norm);
                    }
                };
                if (common && !layer) {
                    const int suffix = H - common;
                    if constexpr (!Projection::share_qkv) {
                        // Dense attention writes every row. Pack only the suffixes
                        // after the first candidate. Adjacent moves may overlap.
                        for (int i = 1; i < n; ++i)
                            std::memmove(v.mixed.data() + (common + i * suffix) * 256,
                                         v.mixed.data() + (i * H + common) * 256,
                                         suffix * 256 * sizeof(float));
                    }
                    // The projection and MLP can have different row tiles.
                    // Only logical rows update state.
                    const int count = common + n * suffix;
                    finish(count, Projection::projection_rows(count), Projection::mlp_rows(count),
                           [=](int i) {
                               if (i < common)
                                   return i;
                               const int j = i - common;
                               return j / suffix * H + common + j % suffix;
                           });
                    for (int i = 1; i < n; ++i)
                        std::copy_n(v.x.data(), common * D, v.x.data() + i * H * D);
                    continue;
                }
                finish(rows, rows, rows, [layer](int i) { return layer ? i * H + H - 1 : i; });
            }
            mlp(v, n, w.up, w.down);
            // The cost reads the last prediction directly. Only a following
            // step consumes the shifted history.
            if (t + 1 == K)
                break;
            for (int i = 0; i < n; ++i) {
                auto *x = v.history.data() + i * H * D;
                std::memmove(x, x + D, (H - 1) * D * sizeof(float));
                std::copy_n(v.mlp_output() + i * D, D, x + (H - 1) * D);
            }
        }
        for (int i = 0; i < n; ++i) {
            float cost = 0;
            for (int j = 0; j < D; ++j) {
                float d = v.mlp_output()[i * D + j] - goal[j];
                cost += d * d;
            }
            costs[i] = cost;
        }
    }
};
} // namespace jepa::kernels::cpu
