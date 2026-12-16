#include "graph.h"
#include <algorithm>
#include <cstring>

namespace {
using namespace jepa;
std::unique_ptr<graph> build_encoder(jepa_context &ctx, int64_t count, int64_t batch) {
    const auto &m = ctx.model;
    const auto &c = m.cfg;
    const int64_t d = c.dim, n = count + c.cls;
    auto ptr = std::make_unique<graph>(ctx.backend.get(), ctx.params, n, batch, c.depth);
    auto &f = *ptr;
    auto *g = f.g;
    f.input = f.argument(3 * c.patch_size * c.patch_size, count * batch);
    auto *x = f.linear("encoder.patch_embed", f.input);
    x = ggml_reshape_3d(g, x, d, count, batch);
    if (c.cls) {
        auto *cls = ggml_repeat_4d(g, f.w.at("encoder.cls_token"), d, 1, batch, 1);
        x = ggml_concat(g, cls, x, 1);
    }
    x = ggml_add(g, x, f.w.at("encoder.pos_embed"));
    x = ggml_reshape_2d(g, x, d, n * batch);
    for (uint32_t i = 0; i < c.depth; ++i) {
        const auto b = "encoder.blocks." + std::to_string(i) + ".";
        auto *qkv = f.linear(b + "qkv", f.norm(b + "norm1", x, m.eps));
        x = ggml_add(g, x, f.linear(b + "proj", f.attention(qkv, c.heads)));
        auto *h = f.linear(b + "mlp.0", f.norm(b + "norm2", x, m.eps));
        x = ggml_add(g, x, f.linear(b + "mlp.3", ggml_gelu_erf(g, h)));
    }
    if (c.cls) {
        x = ggml_cont(g, ggml_view_2d(g, x, d, batch, n * x->nb[1], 0));
        x = f.norm("encoder.norm", x, m.eps);
    } else {
        x = f.norm("encoder.norm", x, m.eps);
        x = ggml_reshape_3d(g, x, d, n, batch);
        x = ggml_mean(g, ggml_cont(g, ggml_transpose(g, x)));
        x = ggml_reshape_2d(g, x, d, batch);
    }
    f.finish(c.action_dim ? f.project("projector", x, m.silu) : x);
    return ptr;
}
} // namespace

int jepa_encode(jepa_context *ctx, jepa_input pixels, jepa_output states) {
    return jepa::call([&] {
        require(ctx && pixels.data && states.data, "missing encoder buffers");
        const auto &c = ctx->model.cfg;
        const size_t s = c.image_size, p = c.patch_size, frame = 3 * s * s;
        const size_t batch = pixels.size / frame, count = (s / p) * (s / p);
        require(batch && pixels.size % frame == 0 && states.size == product(batch, c.dim),
                "invalid image or state count");
        product(product(batch, c.heads), product(count + c.cls, count + c.cls));
        ctx->patches.resize(pixels.size);
        // Non-overlapping patches have the same flattened CHW order as the convolution kernel.
        auto *dst = ctx->patches.data();
        for (size_t b = 0; b < batch; ++b)
            for (size_t y = 0; y < s; y += p)
                for (size_t x = 0; x < s; x += p)
                    for (size_t ch = 0; ch < 3; ++ch)
                        for (size_t r = 0; r < p; ++r) {
                            const size_t off = b * frame + (ch * s + y + r) * s + x;
                            std::memcpy(dst, pixels.data + off, p * sizeof(float));
                            dst += p;
                        }
        if (!ctx->encoder || size_t(ctx->encoder->batch) != batch)
            ctx->encoder = build_encoder(*ctx, count, batch);
        ctx->encoder->run(ctx->patches.data(), states.data);
    });
}
