#include "graph.h"
#include "../kernels/cpu/gelu.h"
#include "../kernels/cpu/short_attention.h"
#include "dispatch.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ggml-cpu.h>
#ifdef JEPA_BLAS
#include <ggml-blas.h>
#endif
#include <limits>

using jepa::require;
using std::string;

jepa_context::jepa_context(const jepa_model &m, const char *name, int threads)
    : model(m), backend(string(name) == "CPU" ? ggml_backend_cpu_init()
                                              : ggml_backend_init_by_name(name, nullptr)) {
    require(backend != nullptr, "backend unavailable");
    this->threads = threads;
    device = jepa::runtime::classify(ggml_backend_reg_name(
        ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()))));
    if (const auto *mode = std::getenv("JEPA_SCORE_MODE"))
        score_mode = jepa::runtime::parse_policy(mode);
    if (const auto *mode = std::getenv("JEPA_ROLLOUT_MODE")) {
        resident_rollout = std::string_view(mode) == "resident";
        require(resident_rollout || std::string_view(mode) == "step",
                "JEPA_ROLLOUT_MODE must be step or resident");
    }
    if (const auto *plan = std::getenv("JEPA_PLAN_MODE")) {
        surrogate_plan = std::string_view(plan) == "surrogate";
        replay_noise = std::string_view(plan) == "replay";
        device_plan = replay_noise || std::string_view(plan) == "resident";
        require(surrogate_plan || device_plan || std::string_view(plan) == "host",
                "invalid JEPA_PLAN_MODE");
        bool supported = false;
#ifdef JEPA_METAL_SCORE
        supported = device == jepa::runtime::device::metal;
#endif
#ifdef JEPA_GPU_SCORE
        supported = supported || device == jepa::runtime::device::cuda ||
                    device == jepa::runtime::device::hip;
#endif
        require(!device_plan || (supported && jepa::runtime::native_score(score_mode)),
                "resident planning requires a specialized GPU scorer");
    }
    trace = std::getenv("JEPA_TRACE_DISPATCH") != nullptr;
    fp32 = std::all_of(m.tensors.begin(), m.tensors.end(),
                       [](const auto &t) { return t.second->type == GGML_TYPE_F32; });
    if (ggml_backend_is_cpu(backend.get())) {
#ifdef JEPA_AVX512
        // Reusing a packed projection across all windows helps a single worker.
        // On larger pools the extra graph memory outweighed the small speedup.
        reuse_actions = threads == 1 && jepa::has_avx512();
#endif
#ifdef JEPA_AVX2
        if (!reuse_actions)
            reuse_actions = threads == 1 && jepa::has_avx2();
#endif
        ggml_backend_cpu_set_n_threads(backend.get(), threads);
        auto config = ggml_threadpool_params_default(threads);
        workers.reset(ggml_threadpool_new(&config));
        require(workers != nullptr, "CPU worker allocation failed");
        ggml_backend_cpu_set_threadpool(backend.get(), workers.get());
        return;
    }
    if (device == jepa::runtime::device::cuda || device == jepa::runtime::device::hip) {
        // Key by the actual device, not the caller's spelling or the backend family.
        std::lock_guard<std::mutex> guard(m.upload_mutex);
        auto &entry = m.uploads[ggml_backend_get_device(backend.get())];
        upload = entry.lock();
        const bool shared = bool(upload);
        if (!upload) {
            upload = std::make_shared<jepa::device_weights>(backend.get(), m.tensors);
            entry = upload;
        }
        if (trace)
            std::fprintf(stderr, "jepa: gpu weights=%s bytes=%zu\n", shared ? "shared" : "created",
                         ggml_backend_buffer_get_size(upload->memory.get()));
    } else {
        upload = std::make_shared<jepa::device_weights>(backend.get(), m.tensors);
    }
}

jepa::device_weights::device_weights(ggml_backend_t backend, const weights &source) {
    metadata.reset(ggml_init({ggml_tensor_overhead() * source.size(), nullptr, true}));
    require(metadata != nullptr, "device metadata allocation failed");
    for (const auto &[key, src] : source) {
        auto *dst = ggml_dup_tensor(metadata.get(), src);
        // ggml assigns names to unnamed leaves during graph construction.
        // Finish all metadata writes before publishing to other contexts.
        ggml_set_name(dst, key.c_str());
        tensors.emplace(key, dst);
    }
    memory.reset(ggml_backend_alloc_ctx_tensors(metadata.get(), backend));
    require(memory != nullptr, "weight allocation failed");
    ggml_backend_buffer_set_usage(memory.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto &[key, src] : source)
        ggml_backend_tensor_set(tensors.at(key), src->data, 0, ggml_nbytes(src));
}

int jepa_context_create(const jepa_model *model, const char *device, int threads,
                        jepa_context **out) {
    return jepa::call([&] {
        require(out, "missing context output");
        *out = nullptr;
        require(model && device && *device && threads > 0 && threads <= GGML_MAX_N_THREADS,
                "invalid context parameters");
        *out = new jepa_context(*model, device, threads);
    });
}
void jepa_context_free(jepa_context *ctx) {
    delete ctx;
}

namespace jepa {
size_t product(size_t a, size_t b) {
    require(!b || a <= static_cast<size_t>(INT64_MAX) / sizeof(float) / b, "tensor size overflow");
    return a * b;
}

graph::graph(ggml_backend_t device, const weights &params, int64_t t, int64_t b, int layers)
    : w(params), backend(device), steps(t), batch(b) {
    const size_t nodes = 256 + 128 * layers;
    arena.reset(
        ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false),
                   nullptr, true}));
    require(arena != nullptr, "graph allocation failed");
    g = arena.get();
    ops = ggml_new_graph_custom(g, nodes, false);
    allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    require(allocator != nullptr, "backend allocator failed");
}

tensor graph::argument(int64_t width, int64_t rows) {
    auto *x = ggml_new_tensor_2d(g, GGML_TYPE_F32, width, rows);
    ggml_set_input(x);
    return x;
}

tensor graph::linear(const string &prefix, tensor x, bool bias, bool activate) {
    auto *weight = w.at(prefix + ".weight");
#ifdef JEPA_AVX512
    {
        const auto k = weight->ne[0], n = weight->ne[1], rows = x->ne[1];
        if (has_avx512() && ggml_backend_is_cpu(backend) && weight->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(x) && ggml_is_matrix(x) && rows >= 16 && rows % 8 == 0 &&
            (k >= 32 || (k == 2 && !activate)) && n % 32 == 0 && k * n <= 1024 * 1024) {
            return packed_linear(*this, x, weight, bias ? w.at(prefix + ".bias") : nullptr,
                                 activate);
        }
    }
#endif
#ifdef JEPA_AVX2
    {
        const auto k = weight->ne[0], n = weight->ne[1], rows = x->ne[1];
        if (has_avx2() && ggml_backend_is_cpu(backend) && weight->type == GGML_TYPE_F32 &&
            x->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) && ggml_is_contiguous(x) &&
            ggml_is_matrix(x) && (!bias || w.at(prefix + ".bias")->type == GGML_TYPE_F32) &&
            rows >= 1 && n % 16 == 0 && k * n <= 4 * 1024 * 1024) {
            return packed_linear_avx2(*this, x, weight, bias ? w.at(prefix + ".bias") : nullptr,
                                      activate);
        }
    }
#endif
    auto *y = ggml_mul_mat(g, weight, x);
    if (bias)
        y = ggml_add(g, y, w.at(prefix + ".bias"));
    return activate ? gelu(y) : y;
}
tensor graph::norm(const string &prefix, tensor x, float eps) {
    x = ggml_norm(g, x, eps);
    return ggml_add(g, ggml_mul(g, x, w.at(prefix + ".weight")), w.at(prefix + ".bias"));
}
tensor graph::attention(tensor qkv, int heads, const char *rope, int64_t groups, bool causal) {
    if (!groups)
        groups = batch;
    const int64_t length = qkv->ne[1] / groups;
    // [3*inner,T*B] -> three strided [head_width,T,heads,B] views.
    const int64_t inner = qkv->ne[0] / 3, h = inner / heads;
    // A temporal mask with one token per time step is triangular. Keep its
    // dependency so shared mask initialization and lifetime stay unchanged.
    if (causal && mask && !rope && ggml_backend_is_cpu(backend) && length == steps && length <= 8 &&
        h % 16 == 0 && h <= 128 && ggml_is_contiguous(qkv)) {
        auto run = [](tensor dst, int id, int nth, void *) {
            auto *src = dst->src[0];
            short_attention(static_cast<const float *>(src->data), static_cast<float *>(dst->data),
                            src->ne[3], src->ne[2], src->ne[1] / 3, src->ne[0], id, nth);
        };
        tensor inputs[] = {ggml_reshape_4d(g, qkv, h, heads * 3, length, groups), mask};
        return ggml_custom_4d(g, GGML_TYPE_F32, inner, length * groups, 1, 1, inputs, 2, run,
                              GGML_N_TASKS_MAX, nullptr);
    }
    auto part = [&](int i) {
        auto *v = ggml_view_4d(g, qkv, h, heads, length, groups, h * qkv->nb[0], qkv->nb[1],
                               length * qkv->nb[1], i * inner * qkv->nb[0]);
        return ggml_permute(g, v, 0, 2, 1, 3);
    };
    auto rotate = [&](tensor x) {
        if (!rope)
            return x;
        // Swap adjacent channels. The exported sine table includes the alternating sign.
        auto *pairs = ggml_cont_2d(g, x, 2, ggml_nelements(x) / 2);
        auto *swapped =
            ggml_reshape_4d(g, ggml_roll(g, pairs, 1, 0, 0, 0), h, length, heads, groups);
        auto *original = ggml_reshape_4d(g, pairs, h, length, heads, groups);
        auto table = [&](const char *suffix) {
            auto *full = w.at(string(rope) + suffix);
            return ggml_view_2d(g, full, h, length, full->nb[1], 0);
        };
        return ggml_add(g, ggml_mul(g, original, table(".rope_cos")),
                        ggml_mul(g, swapped, table(".rope_sin")));
    };
    auto *q = rotate(part(0)), *k = rotate(part(1));
    // The Metal flash kernel can lose enough precision to change real RoPE
    // embeddings. Keep FP32 and split queries while preserving the full key set.
    const bool tiled =
        !mask && rope && length >= 512 &&
        std::strncmp(ggml_backend_dev_name(ggml_backend_get_device(backend)), "MTL", 3) == 0;
    if (!tiled && !mask && length >= 512 && h == 64) {
        auto *mixed =
            ggml_flash_attn_ext(g, q, k, part(2), nullptr, 1.f / std::sqrt(float(h)), 0, 0);
        ggml_prec_set_acc(mixed, GGML_PREC_F32);
        if (ggml_backend_supports_op(backend, mixed))
            return ggml_reshape_2d(g, mixed, inner, length * groups);
    }
    auto *v = ggml_cont(g, ggml_transpose(g, part(2)));
    // At most eight tiles per block. Round the query count up to 64.
    const int64_t chunk = tiled ? ((length + 511) / 512) * 64 : length;
    tensor mixed = nullptr;
    for (int64_t start = 0; start < length; start += chunk) {
        auto *query = tiled ? ggml_view_4d(g, q, h, std::min(chunk, length - start), heads, groups,
                                           q->nb[1], q->nb[2], q->nb[3], start * q->nb[1])
                            : q;
        auto *scores = ggml_mul_mat(g, k, query);
        auto *prob =
            ggml_soft_max_ext(g, scores, causal ? mask : nullptr, 1.0f / std::sqrt(float(h)), 0);
        auto *tile = ggml_mul_mat(g, v, prob);
        mixed = mixed ? ggml_concat(g, mixed, tile, 1) : tile;
    }
    return ggml_cont_2d(g, ggml_permute(g, mixed, 0, 2, 1, 3), inner, length * groups);
}
tensor graph::gelu(tensor x) {
    if (!ggml_backend_is_cpu(backend) || ggml_nelements(x) < 8192 || !ggml_is_contiguous(x))
        return ggml_gelu_erf(g, x);
    auto run = [](tensor dst, const ggml_tensor *src, int ith, int nth, void *) {
        const size_t n = ggml_nelements(src);
        const size_t chunk = (n + nth - 1) / nth;
        const size_t start = ith * chunk;
        if (start < n)
            gelu_rows(static_cast<const float *>(src->data) + start,
                      static_cast<float *>(dst->data) + start, std::min(chunk, n - start));
    };
    return ggml_map_custom1(g, x, run, GGML_N_TASKS_MAX, nullptr);
}
tensor graph::project(const string &prefix, tensor x, bool silu) {
    auto *h = linear(prefix + ".net.0", x, true, !silu);
    return linear(prefix + ".net.3", silu ? ggml_silu(g, h) : h);
}
void graph::finish(tensor result) {
    output = result;
    ggml_set_output(output);
    ggml_build_forward_expand(ops, output);
    for (int i = 0; i < ggml_graph_n_nodes(ops); ++i) {
        auto *node = ggml_graph_node(ops, i);
        // Metal can downcast both inputs to FP16 even when the GGUF holds FP32.
        if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32) {
            ggml_prec_set_src(node, GGML_PREC_F32, 1);
            ggml_prec_set_acc(node, GGML_PREC_F32);
            if (!ggml_backend_supports_op(backend, node))
                ggml_prec_set_src(node, GGML_PREC_UNDEFINED, 1);
        }
        if (!ggml_backend_supports_op(backend, node))
            throw std::runtime_error(string("unsupported backend operation: ") +
                                     ggml_op_desc(node));
    }
#ifdef JEPA_BLAS
    if (ggml_backend_is_cpu(backend) && steps * batch >= 32) {
        blas.reset(ggml_backend_blas_init());
        require(blas != nullptr, "BLAS initialization failed");
        ggml_backend_t devices[] = {blas.get(), backend};
        schedule.reset(
            ggml_backend_sched_new(devices, nullptr, 2, ggml_graph_size(ops), false, true));
        for (int i = 0; i < ggml_graph_n_nodes(ops); ++i) {
            auto *node = ggml_graph_node(ops, i);
            for (auto *src : node->src)
                if (src && src->op == GGML_OP_NONE)
                    ggml_backend_sched_set_tensor_backend(schedule.get(), src, backend);
            if (node->op == GGML_OP_MUL_MAT && ggml_backend_supports_op(blas.get(), node))
                ggml_backend_sched_set_tensor_backend(schedule.get(), node, blas.get());
        }
        require(ggml_backend_sched_alloc_graph(schedule.get(), ops),
                "failed to allocate CPU graph");
        return;
    }
#endif
    require(ggml_gallocr_alloc_graph(allocator.get(), ops), "activation allocation failed");
}
void graph::run(const float *data, float *result, const float *act) {
    ggml_backend_tensor_set(input, data, 0, ggml_nbytes(input));
    if (actions)
        ggml_backend_tensor_set(actions, act, 0, ggml_nbytes(actions));
    const auto status = schedule ? ggml_backend_sched_graph_compute(schedule.get(), ops)
                                 : ggml_backend_graph_compute(backend, ops);
    require(status == GGML_STATUS_SUCCESS, "graph execution failed");
    ggml_backend_tensor_get(output, result, 0, ggml_nbytes(output));
}
} // namespace jepa
