#include "dispatch.h"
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

tensor predict_ac(graph &f, const jepa_model &m, tensor input, tensor action, int64_t step) {
    auto *g = f.g;
    const auto &c = m.cfg;
    const int64_t n = m.patches, d = m.width, rows = f.steps * f.batch;
    const int64_t length = f.steps * (n + 1);
    auto *patch = f.linear("predictor.predictor_embed", ggml_reshape_2d(g, input, d, rows * n));
    if (f.horizon > 1) {
        // All action tokens are projected once. Each single-trajectory window
        // consumes the next contiguous slice of this table.
        action = ggml_view_2d(g, action, action->ne[0], rows, action->nb[1], step * action->nb[1]);
    }
    const int64_t p = action->ne[0];
    auto *x = ggml_concat(g, ggml_reshape_3d(g, action, p, 1, rows),
                          ggml_reshape_3d(g, patch, p, n, rows), 1);
    x = ggml_reshape_2d(g, x, p, (n + 1) * rows);
    for (uint32_t i = 0; i < c.pred_depth; ++i) {
        const auto b = "predictor.blocks." + std::to_string(i) + ".";
        auto *qkv = f.linear(b + "qkv", f.norm(b + "norm1", x, 1e-6f));
        x = ggml_add(g, x, f.linear(b + "proj", f.attention(qkv, c.pred_heads, "predictor")));
        auto *h = f.linear(b + "fc1", f.norm(b + "norm2", x, 1e-6f));
        x = ggml_add(g, x, f.linear(b + "fc2", f.gelu(h)));
    }
    // Skip the action token of the last frame and retain all spatial tokens.
    x = ggml_view_2d(g, x, p * n, f.batch, length * x->nb[1], (length - n) * x->nb[1]);
    x = ggml_cont_2d(g, x, p, n * f.batch);
    x = f.linear("predictor.proj", f.norm("predictor.norm", x, 1e-6f));
    return m.normalize ? ggml_norm(g, x, 1e-5f) : x;
}

// Read the shift, scale and gate directly from the strided AdaLN views.
// Both paths use the same worker partition, with no intermediate copies.
template <bool residual>
void affine(tensor out, const ggml_tensor *x, const ggml_tensor *scale, const ggml_tensor *offset,
            int id, int nth, void *) {
    auto row = [](const ggml_tensor *t, int64_t i) {
        return static_cast<const float *>(t->data) + i * (t->nb[1] / sizeof(float));
    };
    const int64_t d = out->ne[0], count = out->ne[1];
    for (int64_t i = id * count / nth; i < (id + 1) * count / nth; ++i) {
        const auto *a = row(x, i), *b = row(scale, i), *c = row(offset, i);
        auto *dst = static_cast<float *>(out->data) + i * d;
        for (int64_t j = 0; j < d; ++j)
            dst[j] = a[j] * (residual ? b[j] : b[j] + 1.f) + c[j];
    }
}

tensor predict(graph &f, const jepa_model &m, tensor input, const std::vector<tensor> &modulation,
               int64_t step) {
    const auto &c = m.cfg;
    const int64_t t = f.steps, batch = f.batch, rows = t * batch, d = m.width, n = m.patches;
    auto *g = f.g;
    auto *pos = ggml_view_2d(g, f.w.at("predictor.frame_pos"), d, t, d * sizeof(float), 0);
    auto *x = input;
    if (m.token) {
        x = ggml_reshape_3d(g, x, d, n, rows);
        x = ggml_add(g, x, ggml_reshape_3d(g, pos, d, 1, t));
        x = ggml_reshape_2d(g, ggml_add(g, x, f.w.at("predictor.token_pos")), d, n * rows);
    } else {
        x = ggml_add(g, x, pos);
    }
    auto last = [&](tensor v, int64_t width) {
        const auto frame = n * width * sizeof(float);
        auto *view = ggml_view_2d(g, v, width * n, batch, t * frame, (t - 1) * frame);
        return ggml_cont_2d(g, view, width, n * batch);
    };
    for (uint32_t i = 0; i < c.pred_depth; ++i) {
        const auto b = "predictor.layers." + std::to_string(i) + ".";
        auto *ada = modulation[i];
        if (f.horizon > 1) {
            const auto stride = ada->nb[1];
            ada = ggml_view_3d(g, ada, 6 * d, t, batch, stride, (t + f.horizon - 1) * stride,
                               step * stride);
            ada = ggml_cont_2d(g, ada, 6 * d, rows);
        }
        // Each branch has independent shift, scale and residual gate.
        bool final_frame = false;
        auto part = [&](int index) {
            const auto frames = final_frame ? batch : rows;
            const auto stride = final_frame ? t : 1;
            const auto offset = (stride - 1) * ada->nb[1] + index * d * sizeof(float);
            auto *v = ggml_view_2d(g, ada, d, frames, stride * ada->nb[1], offset);
            if (m.patches == 1)
                return v;
            auto *frame = ggml_reshape_3d(g, ggml_cont(g, v), d, 1, frames);
            return ggml_reshape_2d(g, ggml_repeat_4d(g, frame, d, m.patches, frames, 1), d,
                                   frames * m.patches);
        };
        const bool fuse = ggml_backend_is_cpu(f.backend) && m.patches == 1;
        auto residual = [&](tensor branch, int gate) {
            if (fuse)
                return ggml_map_custom3(g, branch, part(gate), x, affine<true>, GGML_N_TASKS_MAX,
                                        nullptr);
            return ggml_add(g, x, ggml_mul(g, branch, ggml_cont(g, part(gate))));
        };
        auto modulate = [&](int n) {
            if (fuse)
                return ggml_map_custom3(g, ggml_norm(g, x, 1e-6f), part(n + 1), part(n),
                                        affine<false>, GGML_N_TASKS_MAX, nullptr);
            auto *scale = ggml_scale_bias(g, ggml_cont(g, part(n + 1)), 1, 1);
            auto *h = ggml_mul(g, ggml_norm(g, x, 1e-6f), scale);
            return ggml_add(g, h, ggml_cont(g, part(n)));
        };
        auto conditioned = [&](const std::string &name, int start) {
#ifdef JEPA_AVX512
            if (fuse && d == 64 && has_avx512() && ggml_is_contiguous(x) && ggml_is_matrix(x) &&
                f.w.at(name + ".weight")->type == GGML_TYPE_F32 &&
                f.w.at(name + ".bias")->type == GGML_TYPE_F32)
                return modulated_norm64(f, x, part(start + 1), part(start),
                                        f.w.at(name + ".weight"), f.w.at(name + ".bias"));
#endif
#ifdef JEPA_AVX2
            if (fuse && d == 64 && has_avx2() && ggml_is_contiguous(x) && ggml_is_matrix(x) &&
                f.w.at(name + ".weight")->type == GGML_TYPE_F32 &&
                f.w.at(name + ".bias")->type == GGML_TYPE_F32)
                return modulated_norm64_avx2(f, x, part(start + 1), part(start),
                                             f.w.at(name + ".weight"), f.w.at(name + ".bias"));
#endif
            return f.norm(name, modulate(start), 1e-5f);
        };
        auto *qkv = f.linear(b + "to_qkv", conditioned(b + "attn_norm", 0), false);
        auto transpose_grid = [&](tensor v, int64_t slots, int64_t times) {
            auto *u = ggml_reshape_4d(g, v, v->ne[0], slots, times, batch);
            return ggml_cont_2d(g, ggml_permute(g, u, 0, 2, 1, 3), v->ne[0], rows * n);
        };
        const bool temporal = m.factorized && i % 2;
        const bool spatial = m.factorized && !temporal;
        if (temporal)
            qkv = transpose_grid(qkv, n, t);
        const auto groups = spatial ? rows : temporal ? batch * n : batch;
        auto *mixed = f.attention(qkv, c.pred_heads, nullptr, groups, !spatial);
        if (temporal)
            mixed = transpose_grid(mixed, t, n);
        // No cross-frame operation follows the last attention. Project and run the
        // final feed-forward layer only for the frame consumed by the rollout.
        if (i + 1 == c.pred_depth) {
            final_frame = true;
            x = last(x, d);
            mixed = last(mixed, mixed->ne[0]);
        }
        auto *a = f.linear(b + "to_out.0", mixed);
        x = residual(a, 2);
        auto *h = f.linear(b + "mlp.1", conditioned(b + "mlp.0", 3), true, true);
        h = f.linear(b + "mlp.4", h);
        x = residual(h, 5);
    }
    x = f.norm("predictor.norm", x, 1e-5f);
    return m.residual ? ggml_add(g, last(input, d), f.linear("pred_head", x))
                      : f.project("pred_head", x, m.silu);
}

std::unique_ptr<graph> build_predictor(jepa_context &ctx, int64_t t, int64_t batch,
                                       int64_t horizon = 1, bool trajectory = false) {
    const auto &m = ctx.model;
    const auto &c = m.cfg;
    const int64_t rows = t * batch, n = m.patches;
    auto ptr = std::make_unique<graph>(ctx.backend.get(), ctx.params(), t, batch,
                                       (c.pred_depth + 1) * horizon);
    auto &f = *ptr;
    auto *g = f.g;
    f.input = f.argument(c.dim, rows);
    f.horizon = horizon;
    f.actions = f.argument(c.action_dim, (t + horizon - 1) * batch);
    const auto mask_block = m.ac ? n + 1 : m.factorized ? 1 : n;
    const auto length = t * mask_block;
    product(product(length, length), product(batch, c.pred_heads));
    f.mask = f.argument(length, length);
    // The activation allocator may overwrite inputs after their last use. Preserve this constant.
    ggml_set_output(f.mask);
    tensor ac_actions = nullptr;
    std::vector<tensor> modulation;
    if (m.ac) {
        ac_actions = f.linear("predictor.action_encoder", f.actions);
    } else {
        auto *act = f.linear("action_encoder.net.0", f.actions);
        auto *cond = ggml_silu(g, f.linear("action_encoder.net.2", ggml_silu(g, act)));
        // Precompute per-action modulation once across all overlapping windows.
        for (uint32_t i = 0; i < c.pred_depth; ++i)
            modulation.push_back(
                f.linear("predictor.layers." + std::to_string(i) + ".ada.1", cond));
    }
    auto *input = f.input;
    auto *sequence = input;
    for (int64_t step = 0; step < horizon; ++step) {
        auto *next = m.ac ? predict_ac(f, m, input, ac_actions, step)
                          : predict(f, m, input, modulation, step);
        if (trajectory) {
            // Single-candidate trajectory. Keep every prefix in the graph and
            // view its final t frames as the next predictor input.
            sequence = ggml_concat(g, sequence, ggml_reshape_2d(g, next, c.dim, 1), 1);
            if (step + 1 == horizon) {
                f.finish(sequence);
                break;
            }
            input =
                ggml_view_2d(g, sequence, c.dim, t, sequence->nb[1], (step + 1) * sequence->nb[1]);
            continue;
        }
        if (step + 1 == horizon) {
            f.finish(next);
            break;
        }
        input = ggml_reshape_2d(g, input, c.dim * t, batch);
        if (t == 1) {
            input = next;
            continue;
        }
        auto *tail =
            ggml_view_2d(g, input, c.dim * (t - 1), batch, input->nb[1], c.dim * sizeof(float));
        input = ggml_concat(g, tail, next, 0);
        input = ggml_reshape_2d(g, input, c.dim, rows);
    }
    set_causal_mask(f, mask_block);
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
    const size_t horizon = costs
                               ? runtime::graph_steps(ctx.score_mode, ctx.device, ctx.reuse_actions,
                                                      {batch, h, window, k, c.pred_depth, d,
                                                       !ctx.model.ac && !ctx.model.token, ctx.fp32})
                               : 1;
    const auto capacity = product(batch, window);
    std::vector<float> z(product(capacity, d)), u(product(product(batch, window + horizon - 1), a)),
        next(product(batch, d));
    for (size_t s = 0; s < batch; ++s)
        std::copy_n(states, h * d, z.data() + s * h * d);
    if (trajectory)
        std::copy_n(states, h * d, trajectory);
    for (size_t step = 0; step < k; ++step) {
        const size_t t = std::min(window, h + step);
        for (size_t s = 0; s < batch; ++s) {
            const size_t future = std::min(t, step + 1), observed = t - future;
            auto *dst = u.data() + s * (t + horizon - 1) * a;
            if (observed)
                std::copy_n(past + (h - 1 - observed) * a, observed * a, dst);
            std::copy_n(plans + (s * k + step + 1 - future) * a, (future + horizon - 1) * a,
                        dst + observed * a);
        }
        auto &p = ctx.predictor;
        if (!p || size_t(p->steps) != t || size_t(p->batch) != batch ||
            size_t(p->horizon) != horizon) {
            p = build_predictor(ctx, t, batch, horizon);
            if (ctx.trace)
                std::fprintf(stderr, "jepa: executor=ggml batch=%zu history=%zu graph_steps=%zu\n",
                             batch, t, horizon);
        }
        p->run(z.data(), next.data(), u.data());
        if (trajectory)
            std::copy_n(next.data(), d, trajectory + (h + step) * d);
        if (step + horizon == k)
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
        const size_t horizon = n + 1 - h;
        if (ctx->resident_rollout && horizon > 1) {
            require(runtime::resident_window(h, c.history, horizon, c.pred_depth),
                    "unsupported resident rollout shape");
            auto &graph = ctx->rollout;
            if (!graph || size_t(graph->horizon) != horizon) {
                graph = build_predictor(*ctx, h, 1, horizon, true);
                if (ctx->trace)
                    std::fprintf(stderr, "jepa: executor=ggml rollout_steps=%zu history=%zu\n",
                                 horizon, h);
            }
            graph->run(states.data, trajectory.data, actions.data);
            return;
        }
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
        const size_t k = candidates.size / costs.size / c.action_dim;
        if (jepa::runtime::native_score(ctx->score_mode)) {
            jepa::runtime::specialized(*ctx, h, costs.size, k)
                .score(states.data, past.data, candidates.data, goal.data, costs.data);
            return;
        }
        simulate(*ctx, states.data, h, past.data, candidates.data, costs.size, k, nullptr,
                 goal.data, costs.data);
    });
}
