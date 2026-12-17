#pragma once
#include "backend.cuh"

namespace jepa::kernels::gpu {
__device__ __forceinline__ float sum32(float x) {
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

// One logical warp computes a 64-wide head. Each pointer includes the
// lane offset. Keys and values span three frames at the specified stride.
template <int stride>
__device__ __forceinline__ void mix(const float *q, const float *keys, const float *values, int t,
                                    float *out) {
    constexpr int H = 3;
    float scores[3], top = -INFINITY;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float *key = keys + j * stride;
        const float val = sum32(q[0] * key[0] + q[32] * key[32]) * .125f;
        scores[j] = j <= t ? val : -INFINITY;
        top = fmaxf(top, scores[j]);
    }
    float a = 0, b = 0, total = 0;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float p = expf(scores[j] - top);
        const float *v = values + j * stride;
        a += p * v[0];
        b += p * v[32];
        total += p;
    }
    out[0] = a / total;
    out[32] = b / total;
}
} // namespace jepa::kernels::gpu
