#include "model.h"
#include <cmath>
#include <cstring>

thread_local char jepa::error[512];
using jepa::require;
using std::string;

namespace {
struct schema {
    const gguf_context *file;
    jepa_model &model;

    int64_t key(const char *name, gguf_type type) const {
        const auto index = gguf_find_key(file, name);
        if (index < 0 || gguf_get_kv_type(file, index) != type)
            throw std::runtime_error(string("missing or invalid field: ") + name);
        return index;
    }
    uint32_t number(const char *name) const {
        return gguf_get_val_u32(file, key(name, GGUF_TYPE_UINT32));
    }
    string text(const char *name) const {
        return gguf_get_val_str(file, key(name, GGUF_TYPE_STRING));
    }

    // GGML stores the contiguous dimension first. Only matrix products accept packed weights.
    int64_t tensor(const string &name, int64_t width, int64_t rows = 1, bool matrix = false) {
        auto *t = ggml_get_tensor(model.storage.get(), name.c_str());
        if (!t || t->ne[0] != width || (rows && t->ne[1] != rows) || t->ne[1] <= 0 ||
            t->ne[2] != 1 || t->ne[3] != 1)
            throw std::runtime_error("missing or misshapen tensor: " + name);
        if (t->type != GGML_TYPE_F32 &&
            !(matrix &&
              (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0)))
            throw std::runtime_error("unsupported tensor type: " + name);
        model.tensors.emplace(name, t);
        return t->ne[1];
    }
    int64_t linear(const string &prefix, int64_t in, int64_t out = 0) {
        const auto n = tensor(prefix + ".weight", in, out, true);
        tensor(prefix + ".bias", n);
        return n;
    }
    void norm(const string &prefix) {
        tensor(prefix + ".weight", model.cfg.dim);
        tensor(prefix + ".bias", model.cfg.dim);
    }

    void load() {
        require(text("general.architecture") == "jepa" && number("jepa.version") == 1,
                "unsupported GGUF architecture or schema version");
        auto &c = model.cfg;
        c.image_size = number("jepa.image_size");
        c.patch_size = number("jepa.patch_size");
        const int64_t d = c.dim = number("jepa.dim");
        c.depth = number("jepa.depth");
        c.heads = number("jepa.heads");
        c.cls = number("jepa.cls");
        c.action_dim = number("jepa.action_dim");
        model.eps = gguf_get_val_f32(file, key("jepa.norm_eps", GGUF_TYPE_FLOAT32));
        require(c.cls <= 1 && c.image_size && c.image_size <= 16384 && c.patch_size &&
                    c.image_size % c.patch_size == 0 && d && c.heads && d % c.heads == 0 &&
                    c.depth && c.depth <= 256 && std::isfinite(model.eps) && model.eps > 0,
                "invalid encoder dimensions or epsilon");
        const int64_t side = c.image_size / c.patch_size;
        if (gguf_find_key(file, "jepa.frames") >= 0) {
            model.frames = number("jepa.frames");
            model.tubelet = number("jepa.tubelet");
            const auto position = text("jepa.position");
            require(!c.cls && !c.action_dim && model.frames && model.frames <= 65536 &&
                        model.tubelet && model.frames % model.tubelet == 0 &&
                        (position == "absolute" || position == "rope"),
                    "invalid video configuration");
            model.rope = position == "rope";
        }
        const int64_t tokens = side * side * (model.frames / model.tubelet) + c.cls;
        linear("encoder.patch_embed", 3LL * c.patch_size * c.patch_size * model.tubelet, d);
        if (model.rope) {
            require((d / c.heads) % 2 == 0, "RoPE needs even head width");
            tensor("encoder.rope_cos", d / c.heads, tokens);
            tensor("encoder.rope_sin", d / c.heads, tokens);
        } else {
            tensor("encoder.pos_embed", d, tokens);
        }
        if (c.cls)
            tensor("encoder.cls_token", d);
        for (uint32_t i = 0; i < c.depth; ++i) {
            const string b = "encoder.blocks." + std::to_string(i) + ".";
            norm(b + "norm1");
            linear(b + "qkv", d, 3 * d);
            linear(b + "proj", d, d);
            norm(b + "norm2");
            linear(b + "mlp.3", linear(b + "mlp.0", d), d);
        }
        norm("encoder.norm");
        if (!c.action_dim)
            return;
        c.history = number("jepa.history");
        c.pred_depth = number("jepa.pred_depth");
        c.pred_heads = number("jepa.pred_heads");
        require(c.cls && c.history && c.pred_depth && c.pred_depth <= 256 && c.pred_heads,
                "invalid predictor dimensions");
        const auto act = text("jepa.activation");
        require(act == "gelu" || act == "silu", "unsupported activation");
        model.silu = act == "silu";
        for (string prefix : {"projector.net.", "pred_head.net."})
            linear(prefix + "3", linear(prefix + "0", d), d);
        linear("action_encoder.net.0", c.action_dim, d);
        linear("action_encoder.net.2", d, d);
        tensor("predictor.frame_pos", d, c.history);
        for (uint32_t i = 0; i < c.pred_depth; ++i) {
            const string b = "predictor.layers." + std::to_string(i) + ".";
            linear(b + "ada.1", d, 6 * d);
            norm(b + "attn_norm");
            const auto qkv = tensor(b + "to_qkv.weight", d, 0, true);
            require(qkv % (3LL * c.pred_heads) == 0, "inconsistent predictor head width");
            linear(b + "to_out.0", qkv / 3, d);
            norm(b + "mlp.0");
            linear(b + "mlp.4", linear(b + "mlp.1", d), d);
        }
        norm("predictor.norm");
    }
};
} // namespace

const char *jepa_error() {
    return jepa::error;
}
int jepa_model_load(const char *path, jepa_model **out) {
    return jepa::call([&] {
        require(out, "missing model output");
        *out = nullptr;
        require(path && *path, "missing model path");
        auto m = std::make_unique<jepa_model>();
        ggml_context *raw = nullptr;
        gguf_context_ptr file(gguf_init_from_file(path, {false, &raw}));
        require(file && raw, "could not read GGUF model");
        m->storage.reset(raw);
        schema{file.get(), *m}.load();
        require(m->tensors.size() == static_cast<size_t>(gguf_get_n_tensors(file.get())),
                "unexpected model tensors");
        *out = m.release();
    });
}
uint32_t jepa_model_frames(const jepa_model *m) {
    return m ? m->frames : 0;
}
void jepa_model_free(jepa_model *m) {
    delete m;
}
jepa_config jepa_model_config(const jepa_model *m) {
    return m ? m->cfg : jepa_config{};
}
