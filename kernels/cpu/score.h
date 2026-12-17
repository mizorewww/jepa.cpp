#pragma once
#include "../common/score.h"
#include "short_attention.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace jepa::kernels::cpu {
inline constexpr int D = 64, H = 3, K = 8, T = 10, W = 2048;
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

// The scheduler assigns complete candidate ranges to workers. A worker owns
// one workspace and runs all eight steps without cross-worker synchronization.
// Projection supplies a matched weight layout, matmul and fused activation.
template <class Projection> struct cpu_score : scorer {
    predictor64 w;
    int workers;
    struct workspace {
        std::vector<float> act, actions, mod[2], history, x, h, qkv, mixed, hidden, proj;
        explicit workspace(int n)
            : act(n * T * D), actions(n * T * D), history(n * H * D), x(n * H * D), h(n * H * D),
              qkv(n * H * 768), mixed(n * H * 256), hidden(n * H * W), proj(n * H * D) {
            for (auto &m : mod)
                m.resize(n * T * 384);
        }
    };
    std::vector<workspace> buffers;
    std::vector<std::vector<float>> packed;
    void pack(affine &a, int n, int k) {
        // Keep 16-float panel loads within one cache line. Reserve enough
        // scalar padding to advance to any 64-byte boundary.
        auto &v = packed.emplace_back(n * k + 15);
        void *start = v.data();
        size_t bytes = v.size() * sizeof(float);
        auto *dst = static_cast<float *>(std::align(64, n * k * sizeof(float), start, bytes));
        Projection::pack(a.weight, dst, n, k);
        a.weight = dst;
    }
    cpu_score(predictor64 weights, int n) : w(weights), workers(n) {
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
        for (int i = 0; i < n; ++i)
            buffers.emplace_back(64 / n);
    }
    static void silu(std::vector<float> &v) {
        for (auto &x : v)
            x = x / (1.f + std::exp(-x));
    }
    static void mlp(workspace &v, int n, affine up, affine down) {
        Projection::expand(n, v.h.data(), up, v.hidden.data());
        Projection::mm(n, D, W, v.hidden.data(), down, v.proj.data());
    }
    void run(workspace &v, int n, const float *states, const float *past, const float *plans,
             const float *goal, float *costs) {
        for (int i = 0; i < n; ++i) {
            std::copy_n(states, H * D, v.history.data() + i * H * D);
            std::copy_n(past, 4, v.actions.data() + i * T * 2);
            std::copy_n(plans + i * K * 2, K * 2, v.actions.data() + i * T * 2 + 4);
        }
        Projection::mm(n * T, D, 2, v.actions.data(), w.action_in, v.act.data());
        silu(v.act);
        Projection::mm(n * T, D, D, v.act.data(), w.action_out, v.actions.data());
        silu(v.actions);
        for (int layer = 0; layer < 2; ++layer)
            Projection::mm(n * T, 384, D, v.actions.data(), w.block[layer].modulation,
                           v.mod[layer].data());
        for (int t = 0; t < K; ++t) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < H * D; ++j)
                    v.x[i * H * D + j] = v.history[i * H * D + j] + w.position[j];
            for (int layer = 0; layer < 2; ++layer) {
                const auto &b = w.block[layer];
                auto mod = [&](int row) {
                    return v.mod[layer].data() + ((row / H) * T + row % H + t) * 384;
                };
                for (int i = 0; i < n * H; ++i)
                    condition(v.x.data() + i * D, v.h.data() + i * D, mod(i), b.attention_norm);
                Projection::mm(n * H, 768, D, v.h.data(), b.qkv, v.qkv.data());
                short_attention(v.qkv.data(), v.mixed.data(), n, H, 4, 64, 0, 1);
                const int rows = layer ? n : n * H;
                if (layer) {
                    for (int i = 0; i < n; ++i)
                        std::copy_n(v.mixed.data() + (i * H + H - 1) * 256, 256,
                                    v.mixed.data() + i * 256);
                }
                Projection::mm(rows, D, 256, v.mixed.data(), b.projection, v.proj.data());
                for (int i = 0; i < rows; ++i) {
                    int r = layer ? i * H + H - 1 : i;
                    auto *x = v.x.data() + r * D;
                    for (int j = 0; j < D; ++j)
                        x[j] += v.proj[i * D + j] * mod(r)[2 * D + j];
                    condition(x, v.h.data() + i * D, mod(r) + 3 * D, b.mlp_norm);
                }
                mlp(v, rows, b.up, b.down);
                for (int i = 0; i < rows; ++i) {
                    int r = layer ? i * H + H - 1 : i;
                    auto *x = v.x.data() + r * D;
                    for (int j = 0; j < D; ++j)
                        x[j] += v.proj[i * D + j] * mod(r)[5 * D + j];
                    if (layer)
                        condition(x, v.h.data() + i * D, nullptr, w.norm);
                }
            }
            mlp(v, n, w.up, w.down);
            for (int i = 0; i < n; ++i) {
                auto *x = v.history.data() + i * H * D;
                std::memmove(x, x + D, (H - 1) * D * sizeof(float));
                std::copy_n(v.proj.data() + i * D, D, x + (H - 1) * D);
            }
        }
        for (int i = 0; i < n; ++i) {
            float cost = 0;
            for (int j = 0; j < D; ++j) {
                float d = v.proj[i * D + j] - goal[j];
                cost += d * d;
            }
            costs[i] = cost;
        }
    }
};
} // namespace jepa::kernels::cpu
