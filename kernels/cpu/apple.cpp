#if defined(__aarch64__) && defined(__ARM_NEON)
#include "arm/apple_mlp.h"
#else
#include "gelu.h"
#endif
#include "score.h"
#include <Accelerate/Accelerate.h>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <stdexcept>

namespace jepa::kernels {
namespace {
using namespace cpu;
#if defined(__aarch64__) && defined(__ARM_NEON)
constexpr bool share_prefix = true;
#else
constexpr bool share_prefix = false;
#endif

struct accelerate {
#if defined(__aarch64__) && defined(__ARM_NEON)
    static constexpr auto condition4 = arm::condition4;
#endif
    static constexpr int scratch_width = W;
    static constexpr bool share_qkv = share_prefix;
    static constexpr int prefix_candidates = 16;
    static constexpr int action_rows(int n) { return H - 1 + n * K; }
    static constexpr int projection_rows(int n) { return (n + 3) & ~3; }
    static constexpr int mlp_rows(int n) { return projection_rows(n); }
    static void pack(const float *weight, float *out, int n, int k) {
        vDSP_mtrans(weight, 1, out, 1, k, n);
    }
    static void mm(int rows, int n, int k, const float *x, affine w, float *out) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, k, 1.f, x, k, w.weight, n,
                    0.f, out, n);
        if (w.bias)
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < n; ++j)
                    out[i * n + j] += w.bias[j];
    }

    // Disjoint [n,H,D] input and [n,H,768] scratch, with packed [D,768]
    // weights. LastOnly reads K/V for all frames and Q only at H-1.
    // Leave earlier Q slots untouched, including during bias addition.
    static void last_qkv(int n, const float *x, affine w, float *out) {
        constexpr int width = 256, stride = 3 * width;
        constexpr int last = H - 1;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n * H, 2 * width, D, 1.f, x, D,
                    w.weight + width, stride, 0.f, out + width, stride);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, width, D, 1.f, x + last * D,
                    H * D, w.weight, stride, 0.f, out + last * stride, H * stride);
        if (w.bias) {
            for (int i = 0; i < n * H; ++i)
                for (int j = width; j < stride; ++j)
                    out[i * stride + j] += w.bias[j];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < width; ++j)
                    out[(i * H + last) * stride + j] += w.bias[j];
        }
    }

    template <size_t Shared, class Workspace> static void attend(Workspace &v, int n, int layer) {
        if (layer)
            short_attention<true, Shared>(v.hidden.data(), v.mixed.data(), n, H, 4, 64, 0, 1);
        else
            short_attention<false, Shared>(v.hidden.data(), v.mixed.data(), n, H, 4, 64, 0, 1);
    }
    template <class Workspace>
    static void attention(Workspace &v, int n, int layer, affine qkv, int common) {
        // Read the shared rows once, then one suffix per candidate. Neither
        // SGEMM nor attention needs the output projection's padded rows.
        static_assert(scratch_width >= 768);
        if (share_prefix && layer && !common && n == prefix_candidates)
            last_qkv(n, v.conditioned(), qkv, v.hidden.data());
        else
            mm(common + n * (H - common), 768, D, v.conditioned(), qkv, v.hidden.data());
        if (common == 2)
            return attend<2>(v, n, layer);
        if (common == 1)
            return attend<1>(v, n, layer);
        attend<0>(v, n, layer);
    }
    static void mlp(int n, const float *x, affine up, affine down, float *hidden, float *out) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        // A four-worker rollout has 16 candidates and 48 history rows per worker.
        if (n == 16)
            return apple_mlp<16>(x, up, down, hidden, out);
        if (n == 20)
            return apple_mlp<20>(x, up, down, hidden, out);
        if (n == 36)
            return apple_mlp<36>(x, up, down, hidden, out);
        if (n == 48)
            return apple_mlp<48>(x, up, down, hidden, out);
#endif
        mm(n, W, D, x, {up.weight, nullptr}, hidden);
        for (int r = 0; r < n; ++r) {
            float *row = hidden + r * W;
#if defined(__aarch64__) && defined(__ARM_NEON)
            neon::gelu_bias<W>(row, up.bias);
#else
            gelu_rows(row, row, W, up.bias);
#endif
        }
        mm(n, D, W, hidden, down, out);
    }
};
struct apple_score final : cpu_score<accelerate, share_prefix> {
    using cpu_score::cpu_score;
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
        if (workers > 0 && 64 % workers == 0) {
            auto result = std::make_unique<apple_score>(weights, workers);
            if (std::getenv("JEPA_TRACE_DISPATCH")) {
                std::fprintf(stderr, "jepa: cpu workspace_bytes=%zu\n", result->workspace_bytes());
                std::fprintf(stderr, "jepa: apple attention_pairs=8\n");
                if (share_prefix && workers == 4) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                    std::fprintf(stderr, "jepa: apple last_queries=18,33,16x6\n");
                    std::fprintf(stderr, "jepa: apple qkv_rows=18,33\n");
                    std::fprintf(stderr, "jepa: apple condition_rows=4\n");
#endif
                    std::fprintf(stderr, "jepa: apple prefix_rows=18,33 padded=20,36\n");
                    std::fprintf(stderr, "jepa: apple action_rows=%d\n",
                                 apple_score::action_rows(64 / workers));
                }
            }
            return result;
        }
    }
    throw std::invalid_argument("Apple scoring requires macOS 15 and a worker count dividing 64");
}
} // namespace jepa::kernels
