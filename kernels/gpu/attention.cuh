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

#ifndef __HIPCC__
// Convert contiguous [QKV,4,64,64] output-major weights into
// [head,16,QKV,64,4]. One 256-thread block per 256 weights. The
// non-overlapping destination remains resident for all eight steps.
__global__ void pack_attention(const float *w, float *packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i % 64, head = i / 4096 % 4, projection = i / 16384, d = i / 64 % 64;
    packed[((head * 16 + k / 4) * 192 + projection * 64 + d) * 4 + k % 4] = w[i];
}

// Grid [16,4]. A block projects four candidates in one head.
// K and V use four warps per frame. Each live Q needs two more. Input [3,64,64], packed weights and
// output [last ? 1 : 3,64,256] are contiguous, 16-byte aligned and disjoint.
template <bool last> inline constexpr int attention_threads = (6 + (last ? 1 : 2)) * 64;

template <bool last>
__global__ void fused_attention(const float *__restrict__ x, const float *__restrict__ packed,
                                float *__restrict__ out) {
    constexpr int group = 4, rows = 3 * group;
    const int tid = threadIdx.x, first = blockIdx.x * group, head = blockIdx.y;
    __shared__ __align__(16) float input[64][rows];
    __shared__ float qkv[3][rows * 64];

    // The first six warps transpose the input so the four candidates for
    // each channel are adjacent. All warps participate in both barriers.
    if (tid < 192) {
        const int row = tid / 16, col = tid % 16 * 4;
        const int src = row / group * 64 + first + row % group;
        const float4 v = *reinterpret_cast<const float4 *>(x + src * 64 + col);
        input[col][row] = v.x;
        input[col + 1][row] = v.y;
        input[col + 2][row] = v.z;
        input[col + 3][row] = v.w;
    }
    __syncthreads();

    // Each lane owns one Q, K or V channel for one frame. Keep the
    // original FP32 accumulation order across all 64 input channels.
    // Skip Q0 in both blocks and Q1 when only the last output survives.
    // Map dense thread IDs back to the original [frame, QKV, 64] slots.
    const int projected = tid + (last && tid >= 128 ? 128 : 64);
    const int channel = projected % 192, base = projected / 192 * group;
    float acc[group] = {};
#pragma unroll 8
    for (int k = 0; k < 64; k += 4) {
        const auto v =
            *reinterpret_cast<const float4 *>(packed + (head * 64 + k) * 192 + channel * 4);
        const float weights[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < group; ++i)
                acc[i] += input[k + j][base + i] * weights[j];
    }
#pragma unroll
    for (int i = 0; i < group; ++i)
        qkv[channel / 64][(base + i) * 64 + channel % 64] = acc[i];
    __syncthreads();

    // One warp per output row. Block two consumes only the newest frame.
    const int lane = tid % 32, r = tid / 32;
    if (r < (last ? group : rows)) {
        const int candidate = r % group, t = last ? 2 : r / group;
        const int offset = candidate * 64 + lane;
        const int dst = r / group * 64 + first + candidate;
        if (!last && t == 0) {
            // The first causal softmax has a single probability of one.
            float *dst_head = out + dst * 256 + head * 64 + lane;
            dst_head[0] = qkv[2][offset];
            dst_head[32] = qkv[2][offset + 32];
            return;
        }
        mix<group * 64>(qkv[0] + t * group * 64 + offset, qkv[1] + offset, qkv[2] + offset, t,
                        out + dst * 256 + head * 64 + lane);
    }
}
#endif
} // namespace jepa::kernels::gpu
