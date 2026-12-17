#include "../common/score.h"
#include "gelu.h"
#include "short_attention.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <stdexcept>
#include <vector>

namespace jepa::kernels {
namespace {
constexpr int D = 64, H = 3, K = 8, T = 10, W = 2048;
void mm(int rows, int n, int k, const float *x, affine w, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, k, 1.f, x, k, w.weight, n, 0.f,
                out, n);
    if (w.bias)
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < n; ++j)
                out[i * n + j] += w.bias[j];
}

void normalize(const float *x, float *out, float eps) {
    float sum[8]{};
    for (int j = 0; j < D; ++j)
        sum[j % 8] += x[j];
    float mean = 0;
    for (float a : sum)
        mean += a;
    mean /= D;
    float ss[8]{};
    for (int j = 0; j < D; ++j) {
        const float d = x[j] - mean;
        ss[j % 8] += d * d;
    }
    float var = 0;
    for (float s : ss)
        var += s;
    const float inv = 1.f / std::sqrt(var / D + eps);
    for (int j = 0; j < D; ++j)
        out[j] = (x[j] - mean) * inv;
}

void condition(const float *x, float *out, const float *mod, affine norm) {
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

struct apple_score final : scorer {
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
    void transpose(affine &a, int n, int k) {
        auto &v = packed.emplace_back(n * k);
        vDSP_mtrans(a.weight, 1, v.data(), 1, k, n);
        a.weight = v.data();
    }
    apple_score(predictor64 weights, int n) : w(weights), workers(n) {
        transpose(w.action_in, D, 2);
        transpose(w.action_out, D, D);
        for (auto &b : w.block) {
            transpose(b.modulation, 384, D);
            transpose(b.qkv, 768, D);
            transpose(b.projection, D, 256);
            transpose(b.up, W, D);
            transpose(b.down, D, W);
        }
        transpose(w.up, W, D);
        transpose(w.down, D, W);
        for (int i = 0; i < n; ++i)
            buffers.emplace_back(64 / n);
    }
    static void silu(std::vector<float> &v) {
        for (auto &x : v)
            x = x / (1.f + std::exp(-x));
    }
    static void mlp(workspace &v, int n, affine up, affine down) {
        mm(n, W, D, v.h.data(), {up.weight, nullptr}, v.hidden.data());
        for (int r = 0; r < n; ++r) {
            float *row = v.hidden.data() + r * W;
            gelu_rows(row, row, W, up.bias);
        }
        mm(n, D, W, v.hidden.data(), down, v.proj.data());
    }
    void run(workspace &v, int n, const float *states, const float *past, const float *plans,
             const float *goal, float *costs) {
        for (int i = 0; i < n; ++i) {
            std::copy_n(states, H * D, v.history.data() + i * H * D);
            std::copy_n(past, 4, v.actions.data() + i * T * 2);
            std::copy_n(plans + i * K * 2, K * 2, v.actions.data() + i * T * 2 + 4);
        }
        mm(n * T, D, 2, v.actions.data(), w.action_in, v.act.data());
        silu(v.act);
        mm(n * T, D, D, v.act.data(), w.action_out, v.actions.data());
        silu(v.actions);
        for (int layer = 0; layer < 2; ++layer)
            mm(n * T, 384, D, v.actions.data(), w.block[layer].modulation, v.mod[layer].data());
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
                mm(n * H, 768, D, v.h.data(), b.qkv, v.qkv.data());
                short_attention(v.qkv.data(), v.mixed.data(), n, H, 4, 64, 0, 1);
                const int rows = layer ? n : n * H;
                if (layer) {
                    for (int i = 0; i < n; ++i)
                        std::copy_n(v.mixed.data() + (i * H + H - 1) * 256, 256,
                                    v.mixed.data() + i * 256);
                }
                mm(rows, D, 256, v.mixed.data(), b.projection, v.proj.data());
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
    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        struct job {
            apple_score *self;
            const float *states, *past, *plans, *goal;
            float *costs;
        } work{this, states, past, plans, goal, costs};
        dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &work, [](void *ctx, size_t i) {
            auto &j = *static_cast<job *>(ctx);
            int n = 64 / j.self->workers;
            if (__builtin_available(macOS 15.0, *)) {
                auto saved = BLASGetThreading();
                BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
                j.self->run(j.self->buffers[i], n, j.states, j.past, j.plans + i * n * K * 2,
                            j.goal, j.costs + i * n);
                BLASSetThreading(saved);
            }
        });
    }
};
} // namespace
std::unique_ptr<scorer> make_apple_scorer(const predictor64 &weights, int workers) {
    if (__builtin_available(macOS 15.0, *)) {
        if (workers > 0 && 64 % workers == 0)
            return std::make_unique<apple_score>(weights, workers);
    }
    throw std::invalid_argument("Apple scoring requires macOS 15 and a worker count dividing 64");
}
} // namespace jepa::kernels
