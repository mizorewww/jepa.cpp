#include "../common/score.h"
#include "attention.cuh"
#include "backend.cuh"
#include "cache.h"
#include "mlp.cuh"
#include "plan.h"
#include "projection.cuh"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

namespace jepa::kernels {
namespace {
// Time-major [time, candidate, channel]. All reductions use 32 logical lanes.
constexpr int B = 64, D = 64, H = 3, K = 8, W = 2048;
// One 32-row projection tile holds two past actions, with 16 identical
// copies each. The remaining K frames retain time-major candidate order.
constexpr int past = 32, actions = past + K * B;
static_assert(H == 3 && B == 64 && actions * D % 256 == 0);

__device__ constexpr int action_row(int logical) {
    return logical < 2 * B ? logical / B * (past / 2) : past + logical - 2 * B;
}

// The first two windows include the shared tile. Later windows are dense.
constexpr int window_start(int step) {
    return step < 2 ? 0 : past + (step - 2) * B;
}

constexpr int state_size = H * D, plan_size = B * K * 2;
constexpr int input_size = state_size + 4 + plan_size + D;

constexpr int noise_size = 32 * plan_size;
constexpr int host_size = input_size + B + noise_size;

__global__ void draw_plans(float *input, const float *stats, const float *noise,
                           plan_config config) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    input[state_size + 4 + i] = planning::draw(config, i, stats, noise);
}

__global__ void update_plans(const float *input, const float *costs, float *stats,
                             plan_config config) {
    __shared__ float weights[B];
    const unsigned lane = threadIdx.x;
    weights[lane] = planning::weight(config, lane, costs);
    __syncthreads();
    if (lane < 16)
        planning::update(config, lane, input + state_size + 4, weights, stats);
}

using gpu::sum32;

__global__ void prepare(const float *input, float *history, float *act, affine action) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H * B * D)
        history[i] = input[i / (B * D) * D + i % D];
    const int row = i / D, col = i % D;
    const int time = row < past ? row / (past / 2) : 2 + (row - past) / B;
    const int b = row < past ? 0 : (row - past) % B;
    const float *xy = input + state_size + (time < 2 ? time * 2 : 4 + (b * K + time - 2) * 2);
    const auto *w = action.weight + col * 2;
    const float v = xy[0] * w[0] + xy[1] * w[1] + action.bias[col];
    act[i] = v / (1.f + expf(-v));
}

__global__ void silu(float *x, const float *bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = x[i] + bias[i % D];
    x[i] = v / (1.f + expf(-v));
}

__device__ void normalize(float &a, float &b, float eps) {
    const float mean = sum32(a + b) * (1.f / D);
    a -= mean;
    b -= mean;
    const float inv = rsqrtf(sum32(a * a + b * b) * (1.f / D) + eps);
    a *= inv;
    b *= inv;
}

// Reduce split-K tiles in a fixed order in the next residual or history
// update. Both projections share the same context-owned output buffer.
using gpu::proj_parts;
using gpu::splits;
static_assert(splits >= proj_parts && B % 32 == 0);
template <int Parts = splits> __device__ float partial(const float *proj, int i, int rows) {
    float a = proj[i];
#pragma unroll
    for (int p = 1; p < Parts; ++p)
        a += proj[p * rows * D + i];
    return a;
}

// The first block shares two causal frames at step zero and one at step
// one. Fill a single 32-row MLP tile with equal slices of those frames,
// followed by every candidate from each remaining frame. On readback,
// broadcast the first output of each slice. All split panels use the same
// compact stride. The residual state itself retains all H * B rows.
template <int Common> struct prefix_tile {
    static_assert(Common == 1 || Common == 2);
    static constexpr int tile = gpu::mlp::rows;
    static_assert(tile % Common == 0 && tile <= B);
    static constexpr int slice = tile / Common;
    static constexpr int rows = tile + (H - Common) * B;
    __device__ static int index(int row, int candidate) {
        return row < Common * B ? row / B * slice + candidate : row - Common * B + tile;
    }
};

// branch 0 conditions attention input, branch 1 applies the attention residual
// then conditions the MLP input, branch 2 applies the MLP residual and
// conditions the next attention input or produces the final normalized row.
// State and history are updated in place through their own pointers.
// Their live ranges, the projection slices and the normalized output
// occupy disjoint FP32 arrays in the scorer workspace. Only branch 0
// uses history. Reuse of the projection storage starts after this launch.
template <int branch, bool final = false, int common = 0>
__global__ void condition(float *__restrict__ state, float *__restrict__ out,
                          const float *__restrict__ proj, const float *proj_bias, const float *mod,
                          const float *mod_bias, affine norm, const float *pos,
                          float *__restrict__ history = nullptr, const float *next = nullptr,
                          const float *next_bias = nullptr, int step = 0) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int i = row * D + lane;
    constexpr bool first = branch == 0;
    float a, b;
    if constexpr (first) {
        // Rotate the logical three-frame window. Every row owns a unique
        // physical slot, so the newest frame can overwrite the retired
        // frame while the other two are read without a grid barrier.
        const int offset = ((row + step * B) % (H * B)) * D + lane;
        if (step && row >= (H - 1) * B) {
            const int j = i - (H - 1) * B * D;
            a = partial(proj, j, B) + proj_bias[lane];
            b = partial(proj, j + 32, B) + proj_bias[lane + 32];
            history[offset] = a;
            history[offset + 32] = b;
        } else {
            a = history[offset];
            b = history[offset + 32];
        }
        a += pos[(row / B) * D + lane];
        b += pos[(row / B) * D + lane + 32];
    } else {
        a = state[i];
        b = state[i + 32];
    }
    // The initial history update sees the entire action table. Both
    // residual stages see only their window, including the next block.
    int mr = row;
    if constexpr (first)
        mr = action_row(step * B + row);
    else if constexpr (common)
        mr = action_row((2 - common) * B + row);
    mod += mr * 6 * D + lane;
    mod_bias += lane;
    if constexpr (branch) {
        const int gate = (branch * 3 - 1) * D;
        constexpr int parts = branch == 2 ? splits : proj_parts;
        constexpr int rows = final ? B : H * B;
        int j = i, count = rows;
        if constexpr (common && branch == 2) {
            j = prefix_tile<common>::index(row, 0) * D + lane;
            count = prefix_tile<common>::rows;
        }
        const float x = partial<parts>(proj, j, count);
        const float y = partial<parts>(proj, j + 32, count);
        a += (x + proj_bias[lane]) * (mod[gate] + mod_bias[gate]);
        b += (y + proj_bias[lane + 32]) * (mod[gate + 32] + mod_bias[gate + 32]);
    }
    if constexpr (!(branch == 2 && final)) {
        state[i] = a;
        state[i + 32] = b;
    }
    int dst = i;
    if constexpr (common && branch == 1) {
        // All lanes own the same row. The state update above is required
        // even for duplicates that skip both normalizations below.
        if (row < common * B && row % B >= prefix_tile<common>::slice)
            return;
        dst = prefix_tile<common>::index(row, row % B) * D + lane;
    }
    if constexpr (branch == 2 && !final) {
        mod = next + mr * 6 * D + lane;
        mod_bias = next_bias + lane;
    }
    if constexpr (branch != 2 || !final) {
        normalize(a, b, 1e-6f);
        const int shift = branch == 1 ? 3 * D : 0, scale = shift + D;
        a = a * (1.f + (mod[scale] + mod_bias[scale])) + (mod[shift] + mod_bias[shift]);
        b = b * (1.f + (mod[scale + 32] + mod_bias[scale + 32])) +
            (mod[shift + 32] + mod_bias[shift + 32]);
    }
    normalize(a, b, 1e-5f);
    out[dst] = a * norm.weight[lane] + norm.bias[lane];
    out[dst + 32] = b * norm.weight[lane + 32] + norm.bias[lane + 32];
}

#ifdef __HIPCC__
template <bool last> __global__ void attention(const float *qkv, float *out) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = id % 32, head = id / 32 % 4, row = id / 128;
    const int t = last ? 2 : row / B;
    const float *base = qkv + (row % B) * 768 + head * D + lane;
    const float *q = base + t * B * 768;
    const int i = row * 256 + head * D + lane;
    if (!last && t == 0) {
        // Q0 is absent. Its only visible value has probability one.
        out[i] = base[512];
        out[i + 32] = base[512 + 32];
        return;
    }
    gpu::mix<B * 768>(q, base + 256, base + 512, t, out + i);
}
#endif

__global__ void finish(const float *next, const float *bias, const float *goal, float *costs) {
    const int lane = threadIdx.x, idx = blockIdx.x * D + lane;
    const float x = partial(next, idx, B) + bias[lane] - goal[lane];
    const float y = partial(next, idx + 32, B) + bias[lane + 32] - goal[lane + 32];
    const float cost = sum32(x * x + y * y);
    if (!lane)
        costs[blockIdx.x] = cost;
}

using gpu::check;
struct device_scope {
    int saved;
    explicit device_scope(int index) {
        check(GPU(GetDevice)(&saved));
        if (saved != index)
            check(GPU(SetDevice)(index));
    }
    ~device_scope() { (void)GPU(SetDevice)(saved); }
};

} // namespace

// The graph captures addresses inside this allocation. Every matrix is
// fully written before publication. No activation or plan state lives here.
struct gpu::packed_weights {
#ifndef __HIPCC__
    alignas(16) float qkv[2][D * 768];
#endif
    alignas(16) float mlp[3][2 * D * W];
};

namespace {
struct gpu_score final : scorer {
    std::shared_ptr<const gpu::packed_weights> packed;
    int device;
    predictor64 w;
    GPU(Stream_t) stream {};
    GPU(GraphExec_t) exec {};
    float *buffer = nullptr, *host = nullptr;
    struct workspace {
        float input[input_size], costs[B], mod[2][actions * 384];
        float history[H * B * D], state[H * B * D];
#ifndef __HIPCC__
        float h[H * B * D];
#endif
        float mixed[H * B * 256];
        float proj[splits * H * B * D];
        float stats[32], noise[noise_size];

        float *conditioned() {
#ifdef __HIPCC__
            // QKV consumes the conditioned rows before attention writes mixed.
            // Output projection consumes mixed before the next conditioning.
            static_assert(sizeof(mixed) >= H * B * D * sizeof(float));
            return mixed;
#else
            // CUDA reads the conditioned rows and writes mixed in one kernel.
            return h;
#endif
        }
    };
    static_assert(offsetof(workspace, mod) % 16 == 0 && offsetof(workspace, mixed) % 16 == 0 &&
                  offsetof(workspace, proj) % 16 == 0);
    static_assert(sizeof(workspace::mixed) >= actions * D * sizeof(float) &&
                  sizeof(workspace::proj) >= actions * D * sizeof(float));
#ifdef __HIPCC__
    static_assert(sizeof(workspace::proj) >= H * B * 768 * sizeof(float));
#else
    static_assert(offsetof(workspace, h) % 16 == 0);
#endif
    void mlp(int rows, affine up, affine down, workspace &v) {
        static_assert(D == gpu::mlp::width && W == splits * D * gpu::mlp::panels &&
                      B % gpu::mlp::rows == 0);
        gpu::fused_ffn<<<dim3(rows / gpu::mlp::rows, splits), gpu::mlp::threads, 0, stream>>>(
            v.conditioned(), up.weight, up.bias, down.weight, v.proj, rows);
    }
    template <bool last> void block(int t, workspace &v) {
        const block64 &b = w.block[last];
        const float *mod = v.mod[last] + (last ? past + t * B : window_start(t)) * 384;
        constexpr int rows = last ? B : H * B;
        float *state = v.state + (H * B - rows) * D;
        if constexpr (!last)
            condition<0><<<H * B, 32, 0, stream>>>(v.state, v.conditioned(), v.proj, w.down.bias,
                                                   v.mod[0], b.modulation.bias, b.attention_norm,
                                                   w.position, v.history, nullptr, nullptr, t);
#ifdef __HIPCC__
        // Conditioning has consumed the previous split projection. The
        // attention kernel reads [H*B,768] before projection reuses it.
        float *qkv = v.proj;
        static_assert(B == gpu::qkv_tile);
        gpu::tiled_projection<768, D, 1, false, false, last ? 2 : 1>
            <<<dim3(768 / gpu::qkv_tile, H), 64, 0, stream>>>(v.conditioned(), b.qkv.weight, qkv,
                                                              H * B);
        attention<last><<<rows, 128, 0, stream>>>(qkv, v.mixed);
#else
        gpu::fused_attention<last><<<dim3(B / 4, 4), gpu::attention_threads<last>, 0, stream>>>(
            v.conditioned(), b.qkv.weight, v.mixed);
#endif
        gpu::tiled_projection<D, 256, proj_parts>
            <<<dim3(D / 32, rows / 32, proj_parts), 64, 0, stream>>>(v.mixed, b.projection.weight,
                                                                     v.proj, rows);
        if constexpr (!last) {
            if (t == 0)
                return finish_block<false, 2>(t, v, state, mod);
            if (t == 1)
                return finish_block<false, 1>(t, v, state, mod);
        }
        finish_block<last, 0>(t, v, state, mod);
    }

    template <bool last, int common>
    void finish_block(int t, workspace &v, float *state, const float *mod) {
        const block64 &b = w.block[last];
        constexpr int rows = last ? B : H * B;
        condition<1, last, common><<<rows, 32, 0, stream>>>(state, v.conditioned(), v.proj,
                                                            b.projection.bias, mod,
                                                            b.modulation.bias, b.mlp_norm, nullptr);
        if constexpr (common)
            mlp(prefix_tile<common>::rows, b.up, b.down, v);
        else
            mlp(rows, b.up, b.down, v);
        condition<2, last, common><<<rows, 32, 0, stream>>>(
            state, v.conditioned(), v.proj, b.down.bias, mod, b.modulation.bias,
            last ? w.norm : w.block[1].attention_norm, nullptr, nullptr,
            v.mod[1] + window_start(t) * 384, w.block[1].modulation.bias);
    }
    void launch(workspace &v) {
        // Two disjoint [actions,D] tiles live only through modulation.
        // At step zero there is no previous prediction to read from proj.
        // All producers and consumers are ordered on the captured stream.
        float *embedding = v.mixed;
        float *encoded = v.proj;
        prepare<<<actions * D / 256, 256, 0, stream>>>(v.input, v.history, embedding, w.action_in);
        gpu::tiled_projection<D, D, 1><<<dim3(D / 32, actions / 32), 64, 0, stream>>>(
            embedding, w.action_out.weight, encoded, actions);
        silu<<<actions * D / 256, 256, 0, stream>>>(encoded, w.action_out.bias);
#ifdef __HIPCC__
        // Separate grids were faster on gfx1103 in both sustained run orders.
        for (int i = 0; i < 2; ++i)
            gpu::tiled_projection<384, D, 1><<<dim3(384 / 32, actions / 32), 64, 0, stream>>>(
                encoded, w.block[i].modulation.weight, v.mod[i], actions);
#else
        gpu::paired_modulation<<<dim3(384 / 32, actions / 32, 2), 64, 0, stream>>>(
            encoded, w.block[0].modulation.weight, w.block[1].modulation.weight, v.mod[0], v.mod[1],
            actions);
#endif
        for (int t = 0; t < K; ++t) {
            block<false>(t, v);
            block<true>(t, v);
            mlp(B, w.up, w.down, v);
        }
        finish<<<B, 32, 0, stream>>>(v.proj, w.down.bias, v.input + input_size - D, v.costs);
        check(GPU(GetLastError)());
    }
    void acquire_panels(gpu::panel_cache &cache) {
        std::lock_guard<std::mutex> guard(cache.mutex);
        packed = cache.entry.lock();
        const bool shared = bool(packed);
        if (!packed) {
            gpu::packed_weights *dst = nullptr;
            check(GPU(Malloc)(reinterpret_cast<void **>(&dst), sizeof(*dst)));
            packed.reset(dst, [index = device](gpu::packed_weights *p) {
                int saved = index;
                (void)GPU(GetDevice)(&saved);
                (void)GPU(SetDevice)(index);
                (void)GPU(Free)(p);
                (void)GPU(SetDevice)(saved);
            });
            for (int i = 0; i < 3; ++i) {
                const auto &up = i < 2 ? w.block[i].up : w.up;
                const auto &down = i < 2 ? w.block[i].down : w.down;
                gpu::panel_pack<<<D * W / 256, 256, 0, stream>>>(up.weight, down.weight,
                                                                 dst->mlp[i]);
                check(GPU(GetLastError)());
            }
#ifndef __HIPCC__
            for (int i = 0; i < 2; ++i) {
                gpu::pack_attention<<<D * 768 / 256, 256, 0, stream>>>(w.block[i].qkv.weight,
                                                                       dst->qkv[i]);
                check(GPU(GetLastError)());
            }
#endif
            // Other contexts can capture immediately on independent streams.
            check(GPU(StreamSynchronize)(stream));
            cache.entry = packed;
        }
        for (int i = 0; i < 2; ++i) {
            w.block[i].up.weight = packed->mlp[i];
            w.block[i].down.weight = packed->mlp[i] + D * W;
#ifndef __HIPCC__
            w.block[i].qkv.weight = packed->qkv[i];
#endif
        }
        w.up.weight = packed->mlp[2];
        w.down.weight = packed->mlp[2] + D * W;
        if (std::getenv("JEPA_TRACE_DISPATCH"))
            std::fprintf(stderr, "jepa: gpu panels=%s bytes=%zu\n", shared ? "shared" : "created",
                         sizeof(gpu::packed_weights));
    }
    void init(gpu::panel_cache &cache) {
        device_scope scope(device);
        check(GPU(StreamCreateWithFlags)(&stream, GPU(StreamNonBlocking)));
        check(GPU(Malloc)(reinterpret_cast<void **>(&buffer), sizeof(workspace)));
#ifdef __HIPCC__
        check(hipHostMalloc(reinterpret_cast<void **>(&host), host_size * sizeof(float)));
#else
        check(cudaMallocHost(reinterpret_cast<void **>(&host), host_size * sizeof(float)));
#endif
        auto &v = *reinterpret_cast<workspace *>(buffer);
        check(GPU(MemsetAsync)(buffer, 0, sizeof(workspace), stream));
        acquire_panels(cache);
        launch(v);
        check(GPU(StreamSynchronize)(stream));
        GPU(Graph_t) graph{};
        check(GPU(StreamBeginCapture)(stream, GPU(StreamCaptureModeThreadLocal)));
        try {
            launch(v);
        } catch (...) {
            (void)GPU(StreamEndCapture)(stream, &graph);
            if (graph)
                (void)GPU(GraphDestroy)(graph);
            throw;
        }
        check(GPU(StreamEndCapture)(stream, &graph));
#ifdef __HIPCC__
        auto status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#else
        auto status = cudaGraphInstantiate(&exec, graph, 0);
#endif
        (void)GPU(GraphDestroy)(graph);
        check(status);
    }
    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        device_scope scope(device);
        auto &v = *reinterpret_cast<workspace *>(buffer);
        std::memcpy(host, states, state_size * sizeof(float));
        std::memcpy(host + state_size, past, 4 * sizeof(float));
        std::memcpy(host + state_size + 4, plans, plan_size * sizeof(float));
        std::memcpy(host + input_size - D, goal, D * sizeof(float));
        check(GPU(MemcpyAsync)(v.input, host, sizeof(v.input), GPU(MemcpyHostToDevice), stream));
        check(GPU(GraphLaunch)(exec, stream));
        check(GPU(MemcpyAsync)(host + input_size, v.costs, sizeof(v.costs), GPU(MemcpyDeviceToHost),
                               stream));
        check(GPU(StreamSynchronize)(stream));
        std::memcpy(costs, host + input_size, sizeof(v.costs));
    }
    bool plan(const float *states, const float *past, const float *goal, plan_config p,
              uint32_t iterations, float *result) override {
        if (iterations == 0 || iterations > 32)
            return false;
        device_scope scope(device);
        auto &v = *reinterpret_cast<workspace *>(buffer);
        // Draw and update launches bracket each captured rollout on the same
        // stream. No host readback or synchronization between iterations.
        std::memcpy(host, states, state_size * sizeof(float));
        std::memcpy(host + state_size, past, 4 * sizeof(float));
        std::memset(host + state_size + 4, 0, plan_size * sizeof(float));
        std::memcpy(host + input_size - D, goal, D * sizeof(float));
        if (p.replay) {
            std::mt19937_64 rng((uint64_t(p.seed_hi) << 32) | p.seed_lo);
            std::normal_distribution<double> normal;
            auto *noise = host + input_size + B;
            for (unsigned i = 0; i < iterations * plan_size; ++i)
                noise[i] = float(normal(rng));
            check(GPU(MemcpyAsync)(v.noise, noise, iterations * plan_size * sizeof(float),
                                   GPU(MemcpyHostToDevice), stream));
        }
        check(GPU(MemcpyAsync)(v.input, host, sizeof(v.input), GPU(MemcpyHostToDevice), stream));
        for (p.iteration = 0; p.iteration < iterations; ++p.iteration) {
            draw_plans<<<plan_size / 128, 128, 0, stream>>>(v.input, v.stats, v.noise, p);
            check(GPU(GetLastError)());
            check(GPU(GraphLaunch)(exec, stream));
            update_plans<<<1, B, 0, stream>>>(v.input, v.costs, v.stats, p);
            check(GPU(GetLastError)());
        }
        check(GPU(MemcpyAsync)(host + input_size, v.stats, 16 * sizeof(float),
                               GPU(MemcpyDeviceToHost), stream));
        check(GPU(StreamSynchronize)(stream));
        std::memcpy(result, host + input_size, 16 * sizeof(float));
        return true;
    }
    ~gpu_score() override {
        int saved = device;
        (void)GPU(GetDevice)(&saved);
        (void)GPU(SetDevice)(device);
        if (stream)
            (void)GPU(StreamSynchronize)(stream);
        if (exec)
            (void)GPU(GraphExecDestroy)(exec);
        if (buffer)
            (void)GPU(Free)(buffer);
#ifdef __HIPCC__
        if (host)
            (void)hipHostFree(host);
#else
        if (host)
            (void)cudaFreeHost(host);
#endif
        if (stream)
            (void)GPU(StreamDestroy)(stream);
        (void)GPU(SetDevice)(saved);
    }
};
} // namespace
std::unique_ptr<scorer> make_gpu_scorer(const predictor64 &weights, gpu::panel_cache &cache) {
#ifdef __HIPCC__
    hipPointerAttribute_t attr{};
#else
    cudaPointerAttributes attr{};
#endif
    check(GPU(PointerGetAttributes)(&attr, weights.position));
    auto aligned = [](affine a) {
        if (reinterpret_cast<std::uintptr_t>(a.weight) % 16)
            throw std::invalid_argument("unaligned GPU projection weights");
    };
    for (const auto &b : weights.block) {
        aligned(b.modulation);
        aligned(b.qkv);
        aligned(b.projection);
        aligned(b.up);
        aligned(b.down);
    }
    aligned(weights.action_out);
    aligned(weights.up);
    aligned(weights.down);
    auto result = std::make_unique<gpu_score>();
    result->device = attr.device;
    result->w = weights;
    result->init(cache);
    static_assert(prefix_tile<2>::rows == 96 && prefix_tile<1>::rows == 160);
    if (std::getenv("JEPA_TRACE_DISPATCH")) {
#ifndef __HIPCC__
        std::fprintf(stderr, "jepa: gpu modulation_grids=1\n");
#endif
        std::fprintf(stderr, "jepa: gpu workspace_bytes=%zu\n", sizeof(gpu_score::workspace));
        std::fprintf(stderr, "jepa: gpu action_rows=%d padded=%d\n", K * B + 2, actions);
        std::fprintf(stderr, "jepa: gpu mlp_rows=66,129 padded=96,160\n");
#ifndef __HIPCC__
        std::fprintf(stderr, "jepa: cuda qkv_queries=3\n");
#else
        std::fprintf(stderr, "jepa: hip qkv_queries=3\n");
        std::fprintf(stderr, "jepa: hip mlp_direct_depth=%d\n", gpu::mlp::depth);
        std::fprintf(stderr, "jepa: hip mlp_split_group=%d\n", gpu::mlp::split_group);
        std::fprintf(stderr, "jepa: hip output_depth=%d unroll=%d\n", gpu::output_depth,
                     gpu::output_unroll);
#endif
    }
    return result;
}
} // namespace jepa::kernels
