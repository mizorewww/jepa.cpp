#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace jepa::kernels {
// Contiguous [output, input] matrices, with FP32 vectors. The loader validates
// dimensions and encoding. Only Metal currently accepts packed matrix storage.
enum class encoding : uint32_t { f32, f16, q8, q4 };
struct affine {
    const float *weight, *bias;
    encoding format = encoding::f32;
};
struct block64 {
    affine modulation, attention_norm, qkv, projection, mlp_norm, up, down;
};
struct predictor64 {
    const float *position;
    affine action_in, action_out;
    block64 block[2];
    affine norm, up, down;
};
struct block_any {
    affine modulation, attention_norm, qkv, projection, mlp_norm, up, down;
    int mlp_width = 2048;
};
struct predictor_any {
    int depth = 2, heads = 4, head_width = 2048;
    const float *position = nullptr;
    affine action_in{}, action_out{};
    std::vector<block_any> blocks;
    affine norm{}, up{}, down{};
};

struct plan_config {
    uint32_t iteration, elites, seed_lo, seed_hi;
    float mean, sigma, floor_std, momentum, temperature, lo, hi;
    uint32_t replay;
};
static_assert(sizeof(plan_config) == 48);

struct scorer {
    virtual ~scorer() = default;
    virtual bool plan(const float *, const float *, const float *, plan_config, uint32_t, float *) {
        return false;
    }
    // Synchronous host buffers. Shapes [3,64], [2,2], [S,K,2], [64], [S].
    virtual void score(const float *states, const float *past, const float *candidates,
                       const float *goal, float *costs) = 0;
    // Optional endpoint prediction [count, 64] (count <= configured batch) for surrogate planning.
    virtual bool predict_end(const float *, const float *, const float *, float *, int = -1) {
        return false;
    }
};
std::unique_ptr<scorer> make_metal_scorer(const predictor64 &weights, bool persistent);
namespace cpu {
struct panels;
struct avx2_panels;
struct int8_panels;
struct vnni_panels;
} // namespace cpu
std::shared_ptr<const cpu::panels> pack_avx512(const predictor64 &weights);
std::unique_ptr<scorer> make_avx512_scorer(std::shared_ptr<const cpu::panels> weights, int workers);
std::shared_ptr<const cpu::avx2_panels> pack_avx2(const predictor_any &weights);
std::unique_ptr<scorer> make_avx2_scorer(std::shared_ptr<const cpu::avx2_panels> weights,
                                         int workers, int batch, int horizon);
std::shared_ptr<const cpu::int8_panels> pack_int8_avx2(const predictor_any &weights);
std::unique_ptr<scorer> make_int8_avx2_scorer(std::shared_ptr<const cpu::int8_panels> weights,
                                              int workers, int batch, int horizon);
std::shared_ptr<const cpu::vnni_panels> pack_int8_vnni(const predictor_any &weights);
std::unique_ptr<scorer> make_int8_vnni_scorer(std::shared_ptr<const cpu::vnni_panels> weights,
                                              int workers, int batch, int horizon);
std::shared_ptr<const cpu::panels> pack_apple(const predictor64 &weights);
std::unique_ptr<scorer> make_apple_scorer(std::shared_ptr<const cpu::panels> weights, int workers);
namespace gpu {
struct panel_cache;
}
std::unique_ptr<scorer> make_gpu_scorer(const predictor64 &weights, gpu::panel_cache &cache);
} // namespace jepa::kernels
