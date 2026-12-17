#include "graph.h"
#include <algorithm>

namespace {
using namespace jepa;

// TransformerEncoderLayer uses pre-norm attention, ReLU and a learned CLS position.
void sequence(graph &f, const jepa_model &m, const std::string &name) {
    const auto length = f.steps, batch = f.batch;
    auto *g = f.g;
    auto *pos = f.w.at(name + ".pos");
    const auto width = pos->ne[0];
    f.input = f.argument(m.hierarchy.lower_dim, (length - 1) * batch);
    auto *x = f.linear(name + ".step_proj", f.input);
    auto *cls = ggml_repeat_4d(g, ggml_view_1d(g, pos, width, 0), width, 1, batch, 1);
    // Position zero is the CLS vector itself.
    auto *offsets = ggml_view_2d(g, pos, width, length - 1, pos->nb[1], pos->nb[1]);
    x = ggml_add(g, x, offsets);
    x = ggml_concat(g, cls, ggml_reshape_3d(g, x, width, length - 1, batch), 1);
    x = ggml_reshape_2d(g, x, width, length * batch);
    for (uint32_t i = 0; i < m.sequence_depth; ++i) {
        const auto b = name + ".encoder.layers." + std::to_string(i) + ".";
        auto *qkv = f.linear(b + "qkv", f.norm(b + "norm1", x, 1e-5f));
        x = ggml_add(g, x, f.linear(b + "proj", f.attention(qkv, m.sequence_heads)));
        auto *h = f.linear(b + "linear1", f.norm(b + "norm2", x, 1e-5f));
        x = ggml_add(g, x, f.linear(b + "linear2", ggml_relu(g, h)));
    }
    x = ggml_cont(g, ggml_view_2d(g, x, width, batch, length * x->nb[1], 0));
    x = ggml_gelu_erf(g, f.linear(name + ".head.0", x));
    x = f.linear(name + ".head.3", f.norm(name + ".head.2", x, 1e-5f));
    f.finish(f.norm(name + ".final_ln", x, 1e-6f));
}

void compress(jepa_context *ctx, jepa_input input, jepa_output output, bool actions) {
    require(ctx && input.data && output.data, "missing hierarchy buffers");
    const auto &m = ctx->model;
    const auto &h = m.hierarchy;
    require(h.level > 1 && input.size % h.lower_dim == 0, "expected lower-level embeddings");
    const size_t total = input.size / h.lower_dim, offset = actions ? h.window - 1 : 0,
                 count = actions ? h.stride : h.window;
    require(total >= offset + count, "incomplete hierarchy window");
    const size_t batch = 1 + (total - offset - count) / h.stride;
    require(output.size == product(batch, actions ? m.cfg.action_dim : m.cfg.dim),
            "invalid compressed output size");
    const auto width = product(count, h.lower_dim);
    ctx->patches.resize(product(batch, width));
    for (size_t i = 0; i < batch; ++i)
        std::copy_n(input.data + (offset + i * h.stride) * h.lower_dim, width,
                    ctx->patches.data() + i * width);
    auto &cached = actions ? ctx->action_compressor : ctx->state_compressor;
    if (!cached || size_t(cached->batch) != batch) {
        auto ptr = std::make_unique<graph>(ctx->backend.get(), ctx->params(), count + 1, batch,
                                           m.sequence_depth);
        auto &f = *ptr;
        if (!actions && m.state_mlp) {
            f.input = f.argument(h.lower_dim, batch);
            auto *x = f.linear("encoder.fc1", f.norm("encoder.input_norm", f.input, 1e-5f));
            x = f.linear("encoder.fc2", ggml_gelu_erf(f.g, x));
            f.finish(m.final_norm ? f.norm("encoder.final_norm", x, 1e-5f) : x);
        } else if (!actions && !m.tensors.count("encoder.pos")) {
            std::copy_n(ctx->patches.data(), output.size, output.data);
            return;
        } else {
            sequence(f, m, actions ? "macro" : "encoder");
        }
        cached = std::move(ptr);
    }
    cached->run(ctx->patches.data(), output.data);
}
} // namespace

int jepa_embed_actions(jepa_context *ctx, jepa_input actions, jepa_output output) {
    return jepa::call([&] {
        require(ctx && actions.data && output.data && actions.size, "missing action buffers");
        const auto &m = ctx->model;
        require(m.cfg.action_dim && !m.ac && actions.size % m.cfg.action_dim == 0,
                "invalid action embeddings");
        const auto batch = actions.size / m.cfg.action_dim;
        require(output.size == product(batch, m.width), "invalid action embedding count");
        if (!ctx->embedder || size_t(ctx->embedder->batch) != batch) {
            auto ptr = std::make_unique<graph>(ctx->backend.get(), ctx->params(), 1, batch, 1);
            auto &f = *ptr;
            f.input = f.argument(m.cfg.action_dim, batch);
            auto *h = f.linear("action_encoder.net.0", f.input);
            f.finish(f.linear("action_encoder.net.2", ggml_silu(f.g, h)));
            ctx->embedder = std::move(ptr);
        }
        ctx->embedder->run(actions.data, output.data);
    });
}

int jepa_compress_states(jepa_context *ctx, jepa_input lower, jepa_output output) {
    return jepa::call([&] { compress(ctx, lower, output, false); });
}
int jepa_compress_actions(jepa_context *ctx, jepa_input lower, jepa_output output) {
    return jepa::call([&] { compress(ctx, lower, output, true); });
}
