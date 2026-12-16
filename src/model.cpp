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
    bool flag(const char *name) const {
        if (gguf_find_key(file, name) < 0)
            return false;
        const auto value = number(name);
        require(value <= 1, "invalid boolean field");
        return value == 1;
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
    void norm(const string &prefix, int64_t width = 0) {
        tensor(prefix + ".weight", width ? width : model.width);
        tensor(prefix + ".bias", width ? width : model.width);
    }

    void load_ac() {
        const auto &c = model.cfg;
        const int64_t d = model.width;
        const auto normalize = number("jepa.normalize");
        require(normalize <= 1, "invalid AC normalization");
        model.normalize = normalize;
        const auto p = linear("predictor.predictor_embed", d);
        require(p % c.pred_heads == 0 && (p / c.pred_heads) % 2 == 0, "invalid AC head width");
        linear("predictor.action_encoder", c.action_dim, p);
        const int64_t length = (1LL + model.patches) * c.history;
        tensor("predictor.rope_cos", p / c.pred_heads, length);
        tensor("predictor.rope_sin", p / c.pred_heads, length);
        for (uint32_t i = 0; i < c.pred_depth; ++i) {
            const auto b = "predictor.blocks." + std::to_string(i) + ".";
            norm(b + "norm1", p);
            linear(b + "qkv", p, 3 * p);
            linear(b + "proj", p, p);
            norm(b + "norm2", p);
            linear(b + "fc2", linear(b + "fc1", p), p);
        }
        norm("predictor.norm", p);
        linear("predictor.proj", p, d);
    }

    void sequence(const string &prefix, int64_t count, int64_t out) {
        const auto width = linear(prefix + ".step_proj", model.hierarchy.lower_dim);
        require(width % model.sequence_heads == 0 && tensor(prefix + ".pos", width, 0) > count,
                "invalid sequence encoder dimensions");
        for (uint32_t i = 0; i < model.sequence_depth; ++i) {
            const auto b = prefix + ".encoder.layers." + std::to_string(i) + ".";
            norm(b + "norm1", width);
            linear(b + "qkv", width, 3 * width);
            linear(b + "proj", width, width);
            norm(b + "norm2", width);
            linear(b + "linear2", linear(b + "linear1", width), width);
        }
        linear(prefix + ".head.0", width, width);
        norm(prefix + ".head.2", width);
        linear(prefix + ".head.3", width, out);
        norm(prefix + ".final_ln", out);
    }
    void upper() {
        auto &h = model.hierarchy;
        h = {number("jepa.level"), number("jepa.lower_dim"), number("jepa.stride"),
             number("jepa.window")};
        model.sequence_depth = number("jepa.sequence_depth");
        model.sequence_heads = number("jepa.sequence_heads");
        const auto d = model.width;
        require(h.level >= 2 && h.lower_dim && h.stride && h.window && model.sequence_depth &&
                    model.sequence_depth <= 256 && model.sequence_heads && model.cfg.action_dim &&
                    d,
                "invalid H-JEPA dimensions");
        const auto name = text("jepa.state_encoder");
        if (name == "sequence") {
            sequence("encoder", h.window, d);
        } else if (name == "mlp" && h.window == 1) {
            model.state_mlp = true;
            norm("encoder.input_norm", h.lower_dim);
            linear("encoder.fc2", linear("encoder.fc1", h.lower_dim), d);
            model.final_norm = flag("jepa.final_norm");
            if (model.final_norm)
                norm("encoder.final_norm", d);
        } else {
            require(name == "identity" && h.window == 1 && h.lower_dim == d,
                    "invalid H-JEPA encoder");
        }
        sequence("macro", h.stride, model.cfg.action_dim);
    }
    void load() {
        require(text("general.architecture") == "jepa" && number("jepa.version") == 1,
                "unsupported GGUF architecture or schema version");
        auto &c = model.cfg;
        if (gguf_find_key(file, "jepa.level") >= 0) {
            model.width = c.dim = number("jepa.dim");
            c.action_dim = number("jepa.action_dim");
            upper();
            return predictor(0);
        }
        c.image_size = number("jepa.image_size");
        c.patch_size = number("jepa.patch_size");
        const int64_t d = model.width = c.dim = number("jepa.dim");
        c.depth = number("jepa.depth");
        c.heads = number("jepa.heads");
        c.cls = number("jepa.cls");
        c.action_dim = number("jepa.action_dim");
        if (gguf_find_key(file, "jepa.predictor") >= 0) {
            const auto kind = text("jepa.predictor");
            model.ac = kind == "ac";
            model.token = kind == "token";
            require(c.action_dim && (model.ac || model.token), "unknown predictor");
        }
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
            require(!c.cls && (!c.action_dim || (model.ac && model.frames == 1)) && model.frames &&
                        model.frames <= 65536 && model.tubelet &&
                        model.frames % model.tubelet == 0 &&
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
        predictor(side);
    }
    void predictor(int64_t side) {
        auto &c = model.cfg;
        const int64_t d = model.width;
        c.history = number("jepa.history");
        c.pred_depth = number("jepa.pred_depth");
        c.pred_heads = number("jepa.pred_heads");
        require((c.cls || model.ac || model.token || model.hierarchy.level > 1) && c.history &&
                    c.history <= 65536 && c.pred_depth && c.pred_depth <= 256 && c.pred_heads,
                "invalid predictor dimensions");
        if (model.ac || model.token) {
            if (model.token) {
                model.pool = number("jepa.pool");
                require(model.pool && side % model.pool == 0, "invalid patch pooling");
                model.factorized = flag("jepa.factorized");
                require(!model.factorized || c.pred_depth >= 2, "missing temporal attention");
            }
            const int64_t grid = side / model.pool;
            require(grid * grid * d <= UINT32_MAX, "patch state too large");
            model.patches = grid * grid;
            c.dim = model.patches * d;
            if (model.ac)
                return load_ac();
            tensor("predictor.token_pos", d, model.patches);
        }
        const auto act = text("jepa.activation");
        require(act == "gelu" || act == "silu", "unsupported activation");
        model.silu = act == "silu";
        model.identity = flag("jepa.identity");
        model.residual = flag("jepa.residual");
        if (!model.identity)
            linear("projector.net.3", linear("projector.net.0", d), d);
        if (model.residual)
            linear("pred_head", d, d);
        else
            linear("pred_head.net.3", linear("pred_head.net.0", d), d);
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

uint32_t jepa_abi_version() {
    return JEPA_ABI_VERSION;
}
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
jepa_hierarchy jepa_model_hierarchy(const jepa_model *m) {
    return m ? m->hierarchy : jepa_hierarchy{};
}
uint32_t jepa_model_tokens(const jepa_model *m) {
    return m ? m->patches : 0;
}
int jepa_model_cost(const jepa_model *m) {
    return m && m->ac ? JEPA_COST_MEAN_L1 : JEPA_COST_SQUARED_L2;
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
