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

[[maybe_unused]] static predictor_any map_predictor_any(const jepa_model &m, const weights &tensors,
                                                        std::vector<std::vector<float>> &dequant,
                                                        bool allow_quant = false) {
    auto ptr = [&](const std::string &key) {
        const auto *v = tensors.at(key);
        require(v->type == GGML_TYPE_F32 && ggml_is_contiguous(v), "expected dense F32 weights");
        return static_cast<const float *>(v->data);
    };
    auto layer = [&](const std::string &key, bool bias = true) {
        const auto *v = tensors.at(key + ".weight");
        require(ggml_is_contiguous(v), "expected contiguous matrix");
        const float *wptr = nullptr;
        if (v->type == GGML_TYPE_F32) {
            wptr = static_cast<const float *>(v->data);
        } else {
            require(allow_quant, "expected dense F32 matrix");
            const auto *traits = ggml_get_type_traits(v->type);
            require(traits && traits->to_float, "unsupported quantized matrix type");
            const int64_t ne = ggml_nelements(v);
            auto &buf = dequant.emplace_back(size_t(ne));
            traits->to_float(v->data, buf.data(), ne);
            wptr = buf.data();
        }
        return affine{wptr, bias ? ptr(key + ".bias") : nullptr, encoding::f32};
    };
    predictor_any w{};
    w.depth = int(m.cfg.pred_depth);
    w.heads = int(m.cfg.pred_heads);
    const int64_t expected_qkv = int64_t(w.heads) * 64 * 3;
    w.position = ptr("predictor.frame_pos");
    w.action_in = layer("action_encoder.net.0");
    w.action_out = layer("action_encoder.net.2");
    w.blocks.resize(w.depth);
    for (int i = 0; i < w.depth; ++i) {
        const auto p = "predictor.layers." + std::to_string(i) + ".";
        const int64_t qkv_out = tensors.at(p + "to_qkv.weight")->ne[1];
        const int64_t mlp_out = tensors.at(p + "mlp.1.weight")->ne[1];
        require(qkv_out == expected_qkv && mlp_out >= 32 && mlp_out % 32 == 0,
                "unsupported predictor dimensions");
        w.blocks[i] = {layer(p + "ada.1"),    layer(p + "attn_norm"), layer(p + "to_qkv", false),
                       layer(p + "to_out.0"), layer(p + "mlp.0"),     layer(p + "mlp.1"),
                       layer(p + "mlp.4"),    int(mlp_out)};
    }
    const int64_t head_out = tensors.at("pred_head.net.0.weight")->ne[1];
    require(head_out >= 32 && head_out % 32 == 0, "unsupported prediction head");
    w.head_width = int(head_out);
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

#ifdef JEPA_AVX512
static std::shared_ptr<const cpu::vnni_panels> acquire_vnni_panels(const jepa_context &ctx) {
    const auto &model = ctx.model;
    std::lock_guard<std::mutex> guard(model.panel_mutex);
    auto result = model.cpu_vnni_panels.lock();
    const bool shared = bool(result);
    if (!result) {
        std::vector<std::vector<float>> dequant;
        result = pack_int8_vnni(map_predictor_any(model, model.tensors, dequant, true));
        model.cpu_vnni_panels = result;
    }
    if (ctx.trace)
        std::fprintf(stderr, "jepa: cpu panels=%s\n", shared ? "shared" : "created");
    return result;
}
#endif

#ifdef JEPA_AVX2
static std::shared_ptr<const cpu::avx2_panels> acquire_avx2_panels(const jepa_context &ctx) {
    const auto &model = ctx.model;
    std::lock_guard<std::mutex> guard(model.panel_mutex);
    auto result = model.cpu_avx2_panels.lock();
    const bool shared = bool(result);
    if (!result) {
        std::vector<std::vector<float>> dequant;
        result = pack_avx2(map_predictor_any(model, model.tensors, dequant, false));
        model.cpu_avx2_panels = result;
    }
    if (ctx.trace)
        std::fprintf(stderr, "jepa: cpu panels=%s\n", shared ? "shared" : "created");
    return result;
}

static std::shared_ptr<const cpu::int8_panels> acquire_int8_panels(const jepa_context &ctx) {
    const auto &model = ctx.model;
    std::lock_guard<std::mutex> guard(model.panel_mutex);
    auto result = model.cpu_int8_panels.lock();
    const bool shared = bool(result);
    if (!result) {
        std::vector<std::vector<float>> dequant;
        result = pack_int8_avx2(map_predictor_any(model, model.tensors, dequant, true));
        model.cpu_int8_panels = result;
    }
    if (ctx.trace)
        std::fprintf(stderr, "jepa: cpu panels=%s\n", shared ? "shared" : "created");
    return result;
}
#endif

scorer &specialized(jepa_context &ctx, size_t h, size_t batch, size_t k) {
    const auto &m = ctx.model;
    const auto &c = m.cfg;
    const bool persistent = ctx.score_mode == policy::persistent;
    const bool want_int8 = ctx.score_mode == policy::int8;
    require(!persistent || (ctx.fp32 && ctx.device == device::metal),
            "persistent scoring requires FP32 Metal");

    const bool fixed64 = (!want_int8 && h == 3 && c.history == 3 && batch == 64 && k == 8 &&
                          c.dim == 64 && c.action_dim == 2 && c.pred_depth == 2 &&
                          c.pred_heads == 4 && (ctx.fp32 || ctx.device == device::metal) &&
                          !m.token && !m.ac && !m.residual && !m.silu);
    const bool general_cpu_avx2 =
        (ctx.device == device::cpu && (ctx.fp32 || want_int8) && h == 3 && c.history == 3 &&
         c.dim == 64 && c.action_dim == 2 && c.pred_depth >= 1 && c.pred_heads >= 1 &&
         batch >= 1 && k >= 1 && !m.token && !m.ac && !m.residual && !m.silu);
    require(fixed64 || general_cpu_avx2, "unsupported specialized score shape or model");

    if (ctx.scorer && ctx.scorer_batch == batch && ctx.scorer_horizon == k)
        return *ctx.scorer;
    ctx.scorer.reset();
#ifdef JEPA_AVX512
    if (want_int8 && general_cpu_avx2 && has_avx512_vnni())
        ctx.scorer = make_int8_vnni_scorer(acquire_vnni_panels(ctx), ctx.threads, int(batch),
                                           int(k));
#endif
#ifdef JEPA_AVX2
    if (!ctx.scorer && want_int8 && general_cpu_avx2 && has_avx2())
        ctx.scorer = make_int8_avx2_scorer(acquire_int8_panels(ctx), ctx.threads, int(batch),
                                           int(k));
#endif
#ifdef JEPA_METAL_SCORE
    if (!ctx.scorer && fixed64 && ctx.device == device::metal &&
        std::string_view(ggml_backend_dev_name(ggml_backend_get_device(ctx.backend.get()))) ==
            "MTL0")
        ctx.scorer = make_metal_scorer(map_predictor(ctx.model.tensors), persistent);
#endif
#ifdef JEPA_AVX512
    if (!ctx.scorer && fixed64 && ctx.device == device::cpu && has_avx512() &&
        ctx.threads <= 8 && 8 % ctx.threads == 0)
        ctx.scorer = make_avx512_scorer(acquire_panels(ctx, pack_avx512), ctx.threads);
#endif
#ifdef JEPA_AVX2
    if (!ctx.scorer && !want_int8 && general_cpu_avx2 && has_avx2())
        ctx.scorer = make_avx2_scorer(acquire_avx2_panels(ctx), ctx.threads, int(batch), int(k));
#endif
#ifdef JEPA_APPLE_SCORE
    if (!ctx.scorer && fixed64 && ctx.device == device::cpu)
        ctx.scorer = make_apple_scorer(acquire_panels(ctx, pack_apple), ctx.threads);
#endif
#ifdef JEPA_GPU_SCORE
    if (!ctx.scorer && fixed64 && (ctx.device == device::cuda || ctx.device == device::hip))
        ctx.scorer = make_gpu_scorer(map_predictor(ctx.params()), ctx.upload->panels);
#endif
    require(ctx.scorer != nullptr, "specialized score unavailable for this build or device");
    ctx.scorer_batch = batch;
    ctx.scorer_horizon = k;
    if (ctx.trace)
        std::fprintf(stderr, "jepa: executor=%s batch=%zu history=3 graph_steps=%zu\n",
                     want_int8 ? "int8" : (persistent ? "persistent" : "specialized"), batch, k);
    return *ctx.scorer;
}
} // namespace jepa::runtime
