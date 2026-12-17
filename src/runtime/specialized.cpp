#include "../dispatch.h"
#include "../graph.h"
#include <string>

namespace jepa::runtime {
using namespace kernels;

[[maybe_unused]] static predictor64 map_predictor(const weights &tensors) {
    auto ptr = [&](const std::string &key) {
        const auto *v = tensors.at(key);
        require(v->type == GGML_TYPE_F32 && ggml_is_contiguous(v), "expected dense F32 weights");
        return static_cast<const float *>(v->data);
    };
    auto layer = [&](const std::string &key, bool bias = true) {
        const auto *v = tensors.at(key + ".weight");
        require(ggml_is_contiguous(v), "expected contiguous matrix");
        encoding format;
        switch (v->type) {
        case GGML_TYPE_F32:
            format = encoding::f32;
            break;
        case GGML_TYPE_F16:
            format = encoding::f16;
            break;
        case GGML_TYPE_Q8_0:
            format = encoding::q8;
            break;
        case GGML_TYPE_Q4_0:
            format = encoding::q4;
            break;
        default:
            throw std::invalid_argument("unsupported weight encoding");
        }
        return affine{static_cast<const float *>(v->data), bias ? ptr(key + ".bias") : nullptr,
                      format};
    };
    predictor64 w{};
    w.position = ptr("predictor.frame_pos");
    w.action_in = layer("action_encoder.net.0");
    w.action_out = layer("action_encoder.net.2");
    for (int i = 0; i < 2; ++i) {
        const auto p = "predictor.layers." + std::to_string(i) + ".";
        require(tensors.at(p + "to_qkv.weight")->ne[1] == 768 &&
                    tensors.at(p + "mlp.1.weight")->ne[1] == 2048,
                "unsupported predictor dimensions");
        w.block[i] = {layer(p + "ada.1"),    layer(p + "attn_norm"), layer(p + "to_qkv", false),
                      layer(p + "to_out.0"), layer(p + "mlp.0"),     layer(p + "mlp.1"),
                      layer(p + "mlp.4")};
    }
    require(tensors.at("pred_head.net.0.weight")->ne[1] == 2048, "unsupported prediction head");
    w.norm = layer("predictor.norm");
    w.up = layer("pred_head.net.0");
    w.down = layer("pred_head.net.3");
    return w;
}

#if defined(JEPA_AVX512) || defined(JEPA_APPLE_SCORE)
static auto acquire_panels(const jepa_context &ctx,
                           std::shared_ptr<const cpu::panels> (*pack)(const predictor64 &)) {
    const auto &model = ctx.model;
    std::lock_guard<std::mutex> guard(model.panel_mutex);
    auto result = model.cpu_panels.lock();
    const bool shared = bool(result);
    if (!result) {
        result = pack(map_predictor(model.tensors));
        model.cpu_panels = result;
    }
    if (ctx.trace)
        std::fprintf(stderr, "jepa: cpu panels=%s\n", shared ? "shared" : "created");
    return result;
}
#endif

scorer &specialized(jepa_context &ctx, size_t h, size_t batch, size_t k) {
    const auto &m = ctx.model;
    const auto &c = m.cfg;
    require(h == 3 && c.history == 3 && batch == 64 && k == 8 && c.dim == 64 && c.action_dim == 2 &&
                c.pred_depth == 2 && c.pred_heads == 4 &&
                (ctx.fp32 || ctx.device == device::metal) && !m.token && !m.ac && !m.residual &&
                !m.silu,
            "unsupported specialized score shape or model");
    const bool persistent = ctx.score_mode == policy::persistent;
    require(!persistent || (ctx.fp32 && ctx.device == device::metal),
            "persistent scoring requires FP32 Metal");
    if (ctx.scorer)
        return *ctx.scorer;
#ifdef JEPA_METAL_SCORE
    if (ctx.device == device::metal && std::string_view(ggml_backend_dev_name(
                                           ggml_backend_get_device(ctx.backend.get()))) == "MTL0")
        ctx.scorer = make_metal_scorer(map_predictor(ctx.model.tensors), persistent);
#endif
#ifdef JEPA_AVX512
    if (ctx.device == device::cpu && has_avx512())
        ctx.scorer = make_avx512_scorer(acquire_panels(ctx, pack_avx512), ctx.threads);
#endif
#ifdef JEPA_APPLE_SCORE
    if (ctx.device == device::cpu)
        ctx.scorer = make_apple_scorer(acquire_panels(ctx, pack_apple), ctx.threads);
#endif
#ifdef JEPA_GPU_SCORE
    if (ctx.device == device::cuda || ctx.device == device::hip)
        ctx.scorer = make_gpu_scorer(map_predictor(ctx.params()), ctx.upload->panels);
#endif
    require(ctx.scorer != nullptr, "specialized score unavailable for this build or device");
    if (ctx.trace)
        std::fprintf(stderr, "jepa: executor=%s batch=64 history=3 graph_steps=8\n",
                     persistent ? "persistent" : "specialized");
    return *ctx.scorer;
}
} // namespace jepa::runtime
