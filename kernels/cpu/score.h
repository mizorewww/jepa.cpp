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

// The dispatcher validates n workers dividing 64. Each worker owns
// a disjoint slice for the entire synchronous rollout.
template <int Width> struct activation_storage {
    // All regions are multiples of D floats. Align the first one and every
    // row remains aligned, including the boundary between workers.
    static_assert(D % 16 == 0 && Width % 16 == 0);
    static_assert(2 * D <= 256 && Width >= D);
    struct workspace {
        float *mixed, *hidden, *mod[2], *history, *x;
        int state;
        float *conditioned() { return mixed; }
        float *mlp_output() { return mixed + state; }
    };
    // One fixed allocation owns the activation data. Views never outlive it.
  private:
    std::unique_ptr<float[]> activations;
    size_t elements;

  public:
    std::vector<workspace> buffers;
    size_t workspace_bytes() const { return elements * sizeof(float); }

    activation_storage(int n, int actions) {
        const int count = 64 / n;
        const int state = count * H * D, modulation = actions * 384;
        const int mixed = std::max(count * H * 256, actions * D);
        const int hidden = std::max(count * H * Width, actions * D);
        const int stride = mixed + hidden + 2 * modulation + 2 * state;
        elements = n * stride;
        activations = std::make_unique<float[]>(elements + 15);
        void *start = activations.get();
        size_t bytes = (elements + 15) * sizeof(float);
        auto *base = static_cast<float *>(std::align(64, workspace_bytes(), start, bytes));
        buffers.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto *m = base + i * stride;
            auto *h = m + mixed;
            auto *mod = h + hidden;
            auto *history = mod + 2 * modulation;
            buffers.push_back({m, h, {mod, mod + modulation}, history, history + state, state});
        }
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
    using storage_type = activation_storage<Projection::scratch_width>;
    using workspace = typename storage_type::workspace;
    storage_type scratch;
    size_t workspace_bytes() const { return scratch.workspace_bytes(); }
    cpu_score(std::shared_ptr<const panels> weights, int n)
        : storage(std::move(weights)), w(storage->w), workers(n), scratch(n, action_rows(64 / n)) {}
    static void silu(float *v, int count) {
        for (int i = 0; i < count; ++i)
            v[i] = v[i] / (1.f + std::exp(-v[i]));
    }
    static void mlp(workspace &v, int n, affine up, affine down) {
        Projection::mlp(n, v.conditioned(), up, down, v.hidden, v.mlp_output());
    }
    void run(workspace &v, int n, const float *states, const float *past, const float *plans,
             const float *goal, float *costs) {
        const int steps = action_rows(n);
        // Both action projections finish before attention or the MLP uses
        // these buffers. The raw [steps,2] inputs die after the first product.
        float *actions = v.mixed;
        float *embedding = v.hidden;
        if constexpr (SharePrefix) {
            // Two past actions per worker, then contiguous [candidate, K, 2] plans.
            std::copy_n(past, (H - 1) * 2, actions);
            std::copy_n(plans, n * K * 2, actions + (H - 1) * 2);
            // Clear padding left by the previous attention output.
            std::fill(actions + (H - 1 + n * K) * 2, actions + steps * 2, 0.f);
        }
        for (int i = 0; i < n; ++i) {
            std::copy_n(states, H * D, v.history + i * H * D);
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
            Projection::mm(steps, 384, D, actions, w.block[layer].modulation, v.mod[layer]);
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
                    return v.mod[layer] + (offset + step) * 384;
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
                                xs[k] = v.x + (start + k) * D;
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
                        condition(v.x + i * D, v.conditioned() + dst * D, mod(i), b.attention_norm);
                    }
                    ++dst;
                }
                const int rows = layer ? n : n * H;
                Projection::attention(v, n, layer, b.qkv, common);
                // Map each projected row back to its candidate and history position.
                auto finish = [&](int count, int projected, int expanded, auto row) {
                    // QKV is dead. Its storage holds the attention projection
                    // until the residual consumes it, before MLP expansion.
                    float *projected_rows = v.hidden;
                    Projection::mm(projected, D, 256, v.mixed, b.projection, projected_rows);
                    auto residual = [&](int i, int r, const float *m) {
                        auto *x = v.x + r * D;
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
                        auto *x = v.x + r * D;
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
                            std::memmove(v.mixed + (common + i * suffix) * 256,
                                         v.mixed + (i * H + common) * 256,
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
                        std::copy_n(v.x, common * D, v.x + i * H * D);
                    continue;
                }
                finish(rows, rows, rows, [layer](int i) { return layer ? i * H + H - 1 : i; });
            }
            mlp(v, n, w.up, w.down);
            for (int i = 0; i < n; ++i) {
                auto *x = v.history + i * H * D;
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
