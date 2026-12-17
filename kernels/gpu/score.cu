#include "../common/score.h"
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define GPU(name) hip##name
#define BLAS(name) hipblas##name
#define TRANS HIPBLAS_OP_T
#define NORMAL HIPBLAS_OP_N
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#define BLAS(name) cublas##name
#define TRANS CUBLAS_OP_T
#define NORMAL CUBLAS_OP_N
#endif

#include "plan.h"

namespace jepa::kernels {
namespace {
// Time-major [time, candidate, channel]. All reductions use 32 logical lanes.
constexpr int B = 64, D = 64, H = 3, K = 8, T = H + K - 1, W = 2048;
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

__device__ float sum32(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) {
#ifdef __HIPCC__
        x += __shfl_xor(x, i, 32);
#else
        x += __shfl_xor_sync(0xffffffffu, x, i);
#endif
    }
    return x;
}

__global__ void prepare(const float *input, float *history, float *actions) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H * B * D)
        history[i] = input[i / (B * D) * D + i % D];
    if (i < T * B * 2) {
        const int time = i / (B * 2), b = i / 2 % B;
        actions[i] = input[state_size + (time < 2 ? time * 2 : 4 + (b * K + time - 2) * 2) + i % 2];
    }
}

template <bool gelu> __global__ void activate(float *x, const float *bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = x[i] + bias[i % (gelu ? W : D)];
    x[i] = gelu ? 0.5f * v * (1.f + erff(v * 0.7071067811865475f)) : v / (1.f + expf(-v));
}

__device__ void normalize(float &a, float &b, float eps) {
    const float mean = sum32(a + b) * (1.f / D);
    a -= mean;
    b -= mean;
    const float inv = rsqrtf(sum32(a * a + b * b) * (1.f / D) + eps);
    a *= inv;
    b *= inv;
}

// branch 0 conditions attention input, branch 1 applies the attention residual
// then conditions the MLP input, branch 2 applies the MLP residual.
template <int branch, bool first = false, bool final = false>
__global__ void condition(float *state, float *out, const float *proj, const float *proj_bias,
                          const float *mod, const float *mod_bias, affine norm, const float *pos,
                          const float *history = nullptr) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    const int i = row * D + lane;
    const auto *in = first ? history : state;
    float a = in[i], b = in[i + 32];
    mod += row * 6 * D + lane;
    mod_bias += lane;
    if (first) {
        a += pos[(row / B) * D + lane];
        b += pos[(row / B) * D + lane + 32];
    }
    if (branch) {
        const int gate = (branch * 3 - 1) * D;
        a += (proj[i] + proj_bias[lane]) * (mod[gate] + mod_bias[gate]);
        b += (proj[i + 32] + proj_bias[lane + 32]) * (mod[gate + 32] + mod_bias[gate + 32]);
    }
    if (first || branch) {
        state[i] = a;
        state[i + 32] = b;
    }
    if (branch == 2 && !final)
        return;
    if (branch != 2) {
        normalize(a, b, 1e-6f);
        const int shift = branch * 3 * D, scale = shift + D;
        a = a * (1.f + (mod[scale] + mod_bias[scale])) + (mod[shift] + mod_bias[shift]);
        b = b * (1.f + (mod[scale + 32] + mod_bias[scale + 32])) +
            (mod[shift + 32] + mod_bias[shift + 32]);
    }
    normalize(a, b, 1e-5f);
    out[i] = a * norm.weight[lane] + norm.bias[lane];
    out[i + 32] = b * norm.weight[lane + 32] + norm.bias[lane + 32];
}

template <bool last> __global__ void attention(const float *qkv, float *out) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = id % 32, head = id / 32 % 4, row = id / 128;
    const int t = last ? 2 : row / B;
    const float *base = qkv + (row % B) * 768 + head * D + lane;
    const float *q = base + t * B * 768;
    float scores[3], top = -INFINITY;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float *key = base + j * B * 768 + 256;
        const float val = sum32(q[0] * key[0] + q[32] * key[32]) * .125f;
        scores[j] = j <= t ? val : -INFINITY;
        top = fmaxf(top, scores[j]);
    }
    float a = 0, b = 0, total = 0;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float p = expf(scores[j] - top);
        const float *v = base + j * B * 768 + 512;
        a += p * v[0];
        b += p * v[32];
        total += p;
    }
    const int i = row * 256 + head * D + lane;
    out[i] = a / total;
    out[i + 32] = b / total;
}

__global__ void advance(float *history, const float *next, const float *bias, const float *goal,
                        float *costs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i % 32, idx = i / 32 * D + lane;
    const float a = next[idx] + bias[lane], b = next[idx + 32] + bias[lane + 32];
    if (costs) {
        const float x = a - goal[lane], y = b - goal[lane + 32];
        const float cost = sum32(x * x + y * y);
        if (!lane)
            costs[i / 32] = cost;
    } else {
        for (int j = 0; j < H - 1; ++j) {
            history[idx + j * B * D] = history[idx + (j + 1) * B * D];
            history[idx + j * B * D + 32] = history[idx + (j + 1) * B * D + 32];
        }
        history[idx + 2 * B * D] = a;
        history[idx + 2 * B * D + 32] = b;
    }
}

void check(GPU(Error_t) err) {
    if (err != GPU(Success))
        throw std::runtime_error(GPU(GetErrorString)(err));
}
void check(BLAS(Status_t) err) {
    if (int(err))
        throw std::runtime_error("score BLAS error " + std::to_string(int(err)));
}
struct device_scope {
    int saved;
    explicit device_scope(int index) {
        check(GPU(GetDevice)(&saved));
        if (saved != index)
            check(GPU(SetDevice)(index));
    }
    ~device_scope() { (void)GPU(SetDevice)(saved); }
};

struct gpu_score final : scorer {
    int device;
    predictor64 w;
    GPU(Stream_t) stream {};
    BLAS(Handle_t) blas {};
    GPU(GraphExec_t) exec {};
    float *buffer = nullptr, *host = nullptr;
    struct workspace {
        float input[input_size], costs[B], actions[T * B * 2], act[2][T * B * D],
            mod[2][T * B * 384];
        float history[H * B * D], state[H * B * D], h[H * B * D], qkv[H * B * 768],
            mixed[H * B * 256];
        float hidden[H * B * W], proj[H * B * D];
        float stats[32], noise[noise_size];
    };
    void mm(int m, int n, int k, const float *x, affine a, float *y) {
        const float alpha = 1, beta = 0;
        check(BLAS(Sgemm)(blas, TRANS, NORMAL, n, m, k, &alpha, a.weight, k, x, k, &beta, y, n));
    }
    void mlp(int rows, affine up, affine down, workspace &v) {
        mm(rows, W, D, v.h, up, v.hidden);
        activate<true><<<rows * W / 256, 256, 0, stream>>>(v.hidden, up.bias);
        mm(rows, D, W, v.hidden, down, v.proj);
    }
    template <bool last> void block(int t, workspace &v) {
        const block64 &b = w.block[last];
        const float *mod = v.mod[last] + t * B * 384;
        constexpr int rows = last ? B : H * B;
        float *state = v.state + (H * B - rows) * D;
        condition<0, !last><<<H * B / 4, 128, 0, stream>>>(v.state, v.h, nullptr, nullptr, mod,
                                                           b.modulation.bias, b.attention_norm,
                                                           w.position, v.history);
        mm(H * B, 768, D, v.h, b.qkv, v.qkv);
        attention<last><<<rows, 128, 0, stream>>>(v.qkv, v.mixed);
        mm(rows, D, 256, v.mixed, b.projection, v.proj);
        mod += (H * B - rows) * 384;
        condition<1><<<rows / 4, 128, 0, stream>>>(state, v.h, v.proj, b.projection.bias, mod,
                                                   b.modulation.bias, b.mlp_norm, nullptr);
        mlp(rows, b.up, b.down, v);
        condition<2, false, last><<<rows / 4, 128, 0, stream>>>(
            state, v.h, v.proj, b.down.bias, mod, b.modulation.bias, w.norm, nullptr);
    }
    void launch(workspace &v) {
        prepare<<<H * B * D / 256, 256, 0, stream>>>(v.input, v.history, v.actions);
        mm(T * B, D, 2, v.actions, w.action_in, v.act[0]);
        activate<false><<<T * B * D / 256, 256, 0, stream>>>(v.act[0], w.action_in.bias);
        mm(T * B, D, D, v.act[0], w.action_out, v.act[1]);
        activate<false><<<T * B * D / 256, 256, 0, stream>>>(v.act[1], w.action_out.bias);
        for (int i = 0; i < 2; ++i)
            mm(T * B, 384, D, v.act[1], w.block[i].modulation, v.mod[i]);
        for (int t = 0; t < K; ++t) {
            block<false>(t, v);
            block<true>(t, v);
            mlp(B, w.up, w.down, v);
            advance<<<B / 4, 128, 0, stream>>>(v.history, v.proj, w.down.bias,
                                               v.input + input_size - D,
                                               t + 1 == K ? v.costs : nullptr);
        }
        check(GPU(GetLastError)());
    }
    void init() {
        device_scope scope(device);
        check(GPU(StreamCreateWithFlags)(&stream, GPU(StreamNonBlocking)));
        check(BLAS(Create)(&blas));
        check(BLAS(SetStream)(blas, stream));
#ifndef __HIPCC__
        check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
#endif
        check(GPU(Malloc)(reinterpret_cast<void **>(&buffer), sizeof(workspace)));
#ifdef __HIPCC__
        check(hipHostMalloc(reinterpret_cast<void **>(&host), host_size * sizeof(float)));
#else
        check(cudaMallocHost(reinterpret_cast<void **>(&host), host_size * sizeof(float)));
#endif
        auto &v = *reinterpret_cast<workspace *>(buffer);
        check(GPU(MemsetAsync)(buffer, 0, sizeof(workspace), stream));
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
        if (blas)
            (void)BLAS(Destroy)(blas);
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
std::unique_ptr<scorer> make_gpu_scorer(const predictor64 &weights) {
#ifdef __HIPCC__
    hipPointerAttribute_t attr{};
#else
    cudaPointerAttributes attr{};
#endif
    check(GPU(PointerGetAttributes)(&attr, weights.position));
    auto result = std::make_unique<gpu_score>();
    result->device = attr.device;
    result->w = weights;
    result->init();
    return result;
}
} // namespace jepa::kernels
