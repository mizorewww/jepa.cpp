#pragma once
#include <cstdint>
#include <memory>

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
    // Synchronous host buffers. Shapes [3,64], [2,2], [64,8,2], [64], [64].
    virtual void score(const float *states, const float *past, const float *candidates,
                       const float *goal, float *costs) = 0;
};
std::unique_ptr<scorer> make_metal_scorer(const predictor64 &weights, bool persistent);
namespace cpu {
struct panels;
}
std::shared_ptr<const cpu::panels> pack_avx512(const predictor64 &weights);
std::unique_ptr<scorer> make_avx512_scorer(std::shared_ptr<const cpu::panels> weights, int workers);
std::shared_ptr<const cpu::panels> pack_apple(const predictor64 &weights);
std::unique_ptr<scorer> make_apple_scorer(std::shared_ptr<const cpu::panels> weights, int workers);
namespace gpu {
struct panel_cache;
}
std::unique_ptr<scorer> make_gpu_scorer(const predictor64 &weights, gpu::panel_cache &cache);
} // namespace jepa::kernels
