#include "graph.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
using namespace jepa;

void set_causal_mask(graph &f, int64_t block) {
    const int64_t length = f.mask->ne[0];
    std::vector<float> causal(product(length, length));
    for (int64_t i = 0; i < length; ++i) {
        const auto end = (i / block + 1) * block;
        std::fill(causal.begin() + i * length + end, causal.begin() + (i + 1) * length, -INFINITY);
    }
    ggml_backend_tensor_set(f.mask, causal.data(), 0, ggml_nbytes(f.mask));
}

void build_ac(graph &f, const jepa_model &m) {
    auto *g = f.g;
    const auto &c = m.cfg;
    const int64_t n = m.patches, d = m.width, rows = f.steps * f.batch;
    const int64_t length = f.steps * (n + 1);
    product(product(length, length), product(c.pred_heads, f.batch));
    f.mask = f.argument(length, length);
    ggml_set_output(f.mask);
    auto *patch = f.linear("predictor.predictor_embed", ggml_reshape_2d(g, f.input, d, rows * n));
    auto *action = f.linear("predictor.action_encoder", f.actions);
    const int64_t p = action->ne[0];
    auto *x = ggml_concat(g, ggml_reshape_3d(g, action, p, 1, rows),
                          ggml_reshape_3d(g, patch, p, n, rows), 1);
    x = ggml_reshape_2d(g, x, p, (n + 1) * rows);
    for (uint32_t i = 0; i < c.pred_depth; ++i) {
        const auto b = "predictor.blocks." + std::to_string(i) + ".";
        auto *qkv = f.linear(b + "qkv", f.norm(b + "norm1", x, 1e-6f));
        x = ggml_add(g, x, f.linear(b + "proj", f.attention(qkv, c.pred_heads, "predictor")));
        auto *h = f.linear(b + "fc1", f.norm(b + "norm2", x, 1e-6f));
        x = ggml_add(g, x, f.linear(b + "fc2", ggml_gelu_erf(g, h)));
    }
    // Skip the action token of the last frame and retain all spatial tokens.
    x = ggml_view_2d(g, x, p * n, f.batch, length * x->nb[1], (length - n) * x->nb[1]);
    x = ggml_cont_2d(g, x, p, n * f.batch);
    x = f.linear("predictor.proj", f.norm("predictor.norm", x, 1e-6f));
    f.finish(m.normalize ? ggml_norm(g, x, 1e-5f) : x);
    set_causal_mask(f, n + 1);
}

std::unique_ptr<graph> build_predictor(jepa_context &ctx, int64_t t, int64_t batch) {
    const auto &m = ctx.model;
    const auto &c = m.cfg;
    const int64_t d = c.dim, rows = t * batch;
    auto ptr = std::make_unique<graph>(ctx.backend.get(), ctx.params, t, batch, c.pred_depth);
    auto &f = *ptr;
    auto *g = f.g;
    f.input = f.argument(d, rows);
    f.actions = f.argument(c.action_dim, rows);
    if (m.ac) {
        build_ac(f, m);
        return ptr;
    }
    f.mask = f.argument(t, t);
    // The activation allocator may overwrite inputs after their last use. Preserve this constant.
    ggml_set_output(f.mask);
    auto *act = f.linear("action_encoder.net.0", f.actions);
    auto *cond = ggml_silu(g, f.linear("action_encoder.net.2", ggml_silu(g, act)));
    auto *pos = ggml_view_2d(g, f.w.at("predictor.frame_pos"), d, t, d * sizeof(float), 0);
    auto *x = ggml_add(g, f.input, pos);
    for (uint32_t i = 0; i < c.pred_depth; ++i) {
        const auto b = "predictor.layers." + std::to_string(i) + ".";
        auto *ada = f.linear(b + "ada.1", cond);
        // Each branch has independent shift, scale and residual gate.
        auto part = [&](int n) {
            return ggml_view_2d(g, ada, d, rows, ada->nb[1], n * d * sizeof(float));
        };
        auto modulate = [&](int n) {
            auto *scale = ggml_scale_bias(g, ggml_cont(g, part(n + 1)), 1, 1);
            auto *h = ggml_mul(g, ggml_norm(g, x, 1e-6f), scale);
            return ggml_add(g, h, ggml_cont(g, part(n)));
        };
        auto *qkv = f.linear(b + "to_qkv", f.norm(b + "attn_norm", modulate(0), 1e-5f), false);
        auto *a = f.linear(b + "to_out.0", f.attention(qkv, c.pred_heads));
        x = ggml_add(g, x, ggml_mul(g, a, ggml_cont(g, part(2))));
        auto *h = f.linear(b + "mlp.1", f.norm(b + "mlp.0", modulate(3), 1e-5f));
        h = f.linear(b + "mlp.4", ggml_gelu_erf(g, h));
        x = ggml_add(g, x, ggml_mul(g, h, ggml_cont(g, part(5))));
    }
    // Only the final token in each window contributes to the next state.
    x = ggml_cont(g, ggml_view_2d(g, x, d, batch, t * x->nb[1], (t - 1) * x->nb[1]));
    f.finish(f.project("pred_head", f.norm("predictor.norm", x, 1e-5f), m.silu));
    set_causal_mask(f, 1);
    return ptr;
}

size_t history(jepa_context *ctx, jepa_input states) {
    require(ctx && states.data, "missing context or history");
    const auto &c = ctx->model.cfg;
    require(c.action_dim, "model has no predictor");
    const auto h = states.size / c.dim;
    require(h && h <= c.history && states.size % c.dim == 0, "invalid state history");
    return h;
}

// A single trajectory and a batch of scores share the same sliding-window update.
void simulate(jepa_context &ctx, const float *states, size_t h, const float *past,
              const float *plans, size_t batch, size_t k, float *trajectory, const float *goal,
              float *costs) {
    const auto &c = ctx.model.cfg;
    const size_t d = c.dim, a = c.action_dim, window = c.history;
    const auto capacity = product(batch, window);
    std::vector<float> z(product(capacity, d)), u(product(capacity, a)), next(product(batch, d));
    for (size_t s = 0; s < batch; ++s)
        std::copy_n(states, h * d, z.data() + s * h * d);
    if (trajectory)
        std::copy_n(states, h * d, trajectory);
    for (size_t step = 0; step < k; ++step) {
        const size_t t = std::min(window, h + step);
        for (size_t s = 0; s < batch; ++s) {
            const size_t future = std::min(t, step + 1), observed = t - future;
            auto *dst = u.data() + s * t * a;
            if (observed)
                std::copy_n(past + (h - 1 - observed) * a, observed * a, dst);
            std::copy_n(plans + (s * k + step + 1 - future) * a, future * a, dst + observed * a);
        }
        auto &p = ctx.predictor;
        if (!p || size_t(p->steps) != t || size_t(p->batch) != batch)
            p = build_predictor(ctx, t, batch);
        p->run(z.data(), next.data(), u.data());
        if (trajectory)
            std::copy_n(next.data(), d, trajectory + (h + step) * d);
        if (step + 1 == k)
            break;
        const size_t length = std::min(window, t + 1);
        // Grow short histories backwards to preserve the next candidate's source.
        for (size_t s = batch; s-- > 0;) {
            auto *dst = z.data() + s * length * d;
            std::memmove(dst, z.data() + (s * t + (t == window)) * d,
                         (length - 1) * d * sizeof(float));
            std::copy_n(next.data() + s * d, d, dst + (length - 1) * d);
        }
    }
    if (costs)
        for (size_t s = 0; s < batch; ++s) {
            float cost = 0;
            for (size_t i = 0; i < d; ++i) {
                const float delta = next[s * d + i] - goal[i];
                cost += ctx.model.ac ? std::abs(delta) : delta * delta;
            }
            costs[s] = ctx.model.ac ? cost / d : cost;
        }
}
} // namespace

int jepa_rollout(jepa_context *ctx, jepa_input states, jepa_input actions, jepa_output trajectory) {
    return jepa::call([&] {
        const size_t h = history(ctx, states);
        const auto &c = ctx->model.cfg;
        const size_t n = actions.size / c.action_dim;
        require(actions.data && trajectory.data && n >= h && actions.size % c.action_dim == 0 &&
                    n < SIZE_MAX && trajectory.size == product(n + 1, c.dim),
                "invalid rollout buffer size");
        simulate(*ctx, states.data, h, actions.data, actions.data + (h - 1) * c.action_dim, 1,
                 n + 1 - h, trajectory.data, nullptr, nullptr);
    });
}

int jepa_score(jepa_context *ctx, jepa_input states, jepa_input past, jepa_input candidates,
               jepa_input goal, jepa_output costs) {
    return jepa::call([&] {
        const size_t h = history(ctx, states);
        const auto &c = ctx->model.cfg;
        require(past.size == product(h - 1, c.action_dim) && (past.size == 0 || past.data) &&
                    candidates.data && candidates.size && goal.data && goal.size == c.dim &&
                    costs.data && costs.size &&
                    candidates.size % product(costs.size, c.action_dim) == 0,
                "invalid scoring buffer size");
        simulate(*ctx, states.data, h, past.data, candidates.data, costs.size,
                 candidates.size / costs.size / c.action_dim, nullptr, goal.data, costs.data);
    });
}
