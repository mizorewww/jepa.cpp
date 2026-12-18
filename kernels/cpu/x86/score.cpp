#include "../score.h"
#include "../team.h"
#include "attention.h"
#include "avx512.h"
#include "normalize.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace jepa::kernels {
namespace {
using namespace cpu;

struct packed_projection {
    // Attention and the MLP share this allocation at different times.
    static constexpr int scratch_width = 512;
    static constexpr auto condition4 = x86::condition4;
    static constexpr bool share_qkv = true;
    static constexpr int prefix_candidates = 8;
    static constexpr int projection_rows(int n) { return n; }
    static constexpr int action_rows(int n) {
        const int steps = H - 1 + n * K;
        return n == prefix_candidates ? steps : (steps + 7) & ~7;
    }
    // Five-row panels let the MLP consume the two prefix windows without padding.
    static constexpr int mlp_rows(int n) { return n; }
    static_assert(avx512::mlp_tile <= scratch_width);
    static void pack(const float *weight, float *out, int n, int k) {
        avx512::pack(weight, out, n, k);
    }
    static void mm(int rows, int n, int k, const float *x, affine w, float *out) {
        // Only the eight-worker action table and first two output projections
        // have partial eight-row tiles. Their shapes are fixed by the scorer.
        if (rows % 8 && avx512::project_compact(x, w.weight, w.bias, out, rows, n, k))
            return;
        avx512::project(x, w.weight, w.bias, out, rows, n, k, 0, 1);
    }
    // Eight groups, packed prefix first. Full attention omits only Q0.
    // Gather last-only inputs before KV occupies hidden. Both schedules
    // keep Q beyond the n * H * D conditioned values until KV is ready.
    static_assert(H * D <= 256);
    template <int Shared, class Workspace>
    static void prefix_attention(Workspace &v, int layer, affine qkv) {
        constexpr int n = prefix_candidates, suffix = H - Shared;
        constexpr int rows = Shared + n * suffix;
        const float *x = v.conditioned();
        float *queries = v.mixed.data() + n * 256;
        if (layer) {
            for (int i = 0; i < n; ++i)
                std::copy_n(x + (H - 1 + i * suffix) * D, D, v.hidden.data() + i * D);
            mm(n, 256, D, v.hidden.data(), qkv, queries);
        } else if constexpr (rows == 10) {
            avx512::project_impl<false, D, 9>(x + D, qkv.weight, qkv.bias, queries, 9, 256, D, 0,
                                              1);
        } else {
            static_assert(rows == 17);
            mm(rows - 1, 256, D, x + D, qkv, queries);
        }
        float *kv = v.hidden.data();
        const float *w = qkv.weight + 256 * D;
        if constexpr (rows == 10) {
            avx512::project_impl<false, D, 10>(x, w, nullptr, kv, rows, 512, D, 0, 1);
        } else {
            mm(8, 512, D, x, {w, nullptr}, kv);
            avx512::project_impl<false, D, 9>(x + 8 * D, w, nullptr, kv + 8 * 512, 9, 512, D, 0, 1);
        }
        compact_attention<Shared, avx512::dot64>(queries, kv, v.mixed.data(), n, layer != 0);
    }
    template <class Workspace>
    static void attention(Workspace &v, int n, int layer, affine qkv, int common) {
        if (common == 2)
            return prefix_attention<2>(v, layer, qkv);
        if (common == 1)
            return prefix_attention<1>(v, layer, qkv);
        // Only rows 1 and 2 have nontrivial attention. Block 1 consumes
        // just row 2. Use the KV allocation for the preceding gather.
        const int count = 2 - layer;
        for (int i = 0; i < n; ++i)
            std::copy_n(v.conditioned() + (i * H + H - count) * D, count * D,
                        v.hidden.data() + i * count * D);
        // Q occupies at most the last 2n of 3n rows. compact_attention
        // reads each query before the corresponding output overwrites it.
        float *queries = v.mixed.data() + n * 256;
        mm(n * count, 256, D, v.hidden.data(), qkv, queries);
        // The panel boundary at channel 256 separates Q from K and V.
        mm(n * H, 512, D, v.conditioned(), {qkv.weight + 256 * D, nullptr}, v.hidden.data());
        compact_attention<0, avx512::dot64>(queries, v.hidden.data(), v.mixed.data(), n,
                                            layer != 0);
    }
    static void mlp(int rows, const float *x, affine up, affine down, float *hidden, float *out) {
        avx512::mlp(rows, x, up.weight, up.bias, down.weight, down.bias, hidden, out);
    }
};

struct x86_score final : cpu_score<packed_projection, true> {
    team pool;
    x86_score(std::shared_ptr<const cpu::panels> weights, int n)
        : cpu_score(std::move(weights), n), pool(n) {}
    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        struct job {
            x86_score *self;
            const float *states, *past, *plans, *goal;
            float *costs;
        } work{this, states, past, plans, goal, costs};
        pool.apply(&work, [](void *data, int i) noexcept {
            auto &j = *static_cast<job *>(data);
            const int n = 64 / j.self->workers;
            j.self->run(j.self->buffers[i], n, j.states, j.past, j.plans + i * n * K * 2, j.goal,
                        j.costs + i * n);
        });
    }
};
} // namespace

std::shared_ptr<const cpu::panels> pack_avx512(const predictor64 &weights) {
    return std::make_shared<cpu::panels>(weights, packed_projection::pack);
}
std::unique_ptr<scorer> make_avx512_scorer(std::shared_ptr<const cpu::panels> weights,
                                           int workers) {
    // Every candidate group must contain a whole number of eight-row tiles.
    if (workers < 1 || 8 % workers)
        throw std::invalid_argument("AVX-512 scoring requires 1, 2, 4 or 8 workers");
    auto result = std::make_unique<x86_score>(std::move(weights), workers);
    if (std::getenv("JEPA_TRACE_DISPATCH"))
        std::fprintf(stderr, "jepa: cpu workspace_bytes=%zu\n", result->workspace_bytes());
    if (workers == 8 && std::getenv("JEPA_TRACE_DISPATCH")) {
        std::fprintf(stderr, "jepa: avx512 dot64_lanes=16\n");
        std::fprintf(stderr, "jepa: avx512 condition_rows=4\n");
        std::fprintf(stderr, "jepa: avx512 kv_rows=10,17 first_queries=9,16\n");
        using p = packed_projection;
        std::fprintf(stderr,
                     "jepa: avx512 prefix_rows=10,17 projection=%d,%d mlp=%d,%d actions=66,%d\n",
                     p::projection_rows(10), p::projection_rows(17), p::mlp_rows(10),
                     p::mlp_rows(17), p::action_rows(8));
    }
    return result;
}
} // namespace jepa::kernels
