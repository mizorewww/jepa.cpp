#pragma once
#include <cstdint>
#include <memory>

namespace jepa::kernels {
// All matrices are contiguous [output, input] FP32. Weights are borrowed for
// the executor lifetime. Device implementations take device-resident weights.
struct affine {
    const float *weight, *bias;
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
std::unique_ptr<scorer> make_metal_scorer(const predictor64 &weights);
std::unique_ptr<scorer> make_apple_scorer(const predictor64 &weights, int workers);
std::unique_ptr<scorer> make_gpu_scorer(const predictor64 &weights);
} // namespace jepa::kernels
