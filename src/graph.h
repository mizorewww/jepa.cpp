#pragma once
#include "../kernels/common/score.h"
#ifdef JEPA_GPU_SCORE
#include "../kernels/gpu/cache.h"
#endif
#include "model.h"
#include "runtime/dispatch.h"
#include <ggml-cpu.h>
#include <unordered_map>
#include <vector>

namespace jepa {
using tensor = ggml_tensor *;

// An upload outlives every graph and scorer that reads its tensors.
struct device_weights {
    ggml_context_ptr metadata;
    ggml_backend_buffer_ptr memory;
    weights tensors;
#ifdef JEPA_GPU_SCORE
    mutable kernels::gpu::panel_cache panels;
#endif
    device_weights(ggml_backend_t backend, const weights &source);
};

// The graph owns its metadata and activation arena. Model tensors are borrowed.
struct graph {
    ggml_context_ptr arena;
    ggml_gallocr_ptr allocator;
    ggml_backend_ptr blas;
    ggml_backend_sched_ptr schedule;
    ggml_cgraph *ops;
    ggml_context *g;
    const weights &w;
    std::unordered_map<tensor, std::vector<float>> panels;
    ggml_backend_t backend;
    tensor input = nullptr, output = nullptr, actions = nullptr, mask = nullptr;
    int64_t steps, batch, horizon = 1;

    graph(ggml_backend_t device, const weights &params, int64_t steps, int64_t batch, int layers);
    tensor argument(int64_t width, int64_t rows);
    tensor linear(const std::string &prefix, tensor x, bool bias = true, bool activate = false);
    tensor norm(const std::string &prefix, tensor x, float eps);
    tensor attention(tensor qkv, int heads, const char *rope = nullptr, int64_t groups = 0,
                     bool causal = true);
    tensor gelu(tensor x);
    tensor project(const std::string &prefix, tensor x, bool silu);
    void finish(tensor result);
    void run(const float *data, float *result, const float *act = nullptr);
};

size_t product(size_t a, size_t b);
} // namespace jepa

struct jepa_context {
    const jepa_model &model;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> workers{nullptr,
                                                                              ggml_threadpool_free};
    ggml_backend_ptr backend;
    std::shared_ptr<const jepa::device_weights> upload;
    const weights &params() const { return upload ? upload->tensors : model.tensors; }
    jepa::runtime::device device;
    jepa::runtime::policy score_mode = jepa::runtime::policy::automatic;
    bool reuse_actions = false;
    bool resident_rollout = false;
    bool fp32 = true;
    bool trace = false;
    bool device_plan = false, replay_noise = false, surrogate_plan = false;
    int threads = 1;
    std::unique_ptr<jepa::graph> encoder, predictor, state_compressor, action_compressor, embedder;
    std::vector<float> patches;
    std::unique_ptr<jepa::graph> rollout;
    std::unique_ptr<jepa::kernels::scorer> scorer;
    size_t scorer_batch = 0, scorer_horizon = 0;

    jepa_context(const jepa_model &m, const char *name, int threads);
};

namespace jepa::runtime {
kernels::scorer &specialized(jepa_context &ctx, size_t h, size_t batch, size_t k);
}
