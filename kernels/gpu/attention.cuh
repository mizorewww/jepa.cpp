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
// lane offset. The first query copies V directly. For the other queries
// t is warp-uniform (1 or 2). Skip future frames in both FP32 reductions
// so a masked non-finite value cannot enter the result as 0 * NaN.
template <int stride>
__device__ __forceinline__ void mix(const float *q, const float *keys, const float *values, int t,
                                    float *out) {
    constexpr int H = 3;
    float scores[3], top = -INFINITY;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        if (j > t)
            break;
        const float *key = keys + j * stride;
        scores[j] = sum32(q[0] * key[0] + q[32] * key[32]) * .125f;
        top = fmaxf(top, scores[j]);
    }
    float a = 0, b = 0, total = 0;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        if (j > t)
            break;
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
// K and V use four warps per frame. Each live Q needs two more. FP32
// input [3,64,64], packed weights, projection [64,256] and split output
// [16,last ? 1 : 3,64,64] are contiguous, 16-byte aligned and disjoint.
// One head owns four consecutive 16-channel splits. Keep the attention
// result in shared memory until all four have consumed it.
template <bool last> inline constexpr int attention_threads = (6 + (last ? 1 : 2)) * 64;

template <bool last>
__global__ void projected_attention(const float *__restrict__ x, const float *__restrict__ packed,
                                    float *__restrict__ out, const float *__restrict__ projection) {
    constexpr int group = 4, rows = 3 * group;
    const int tid = threadIdx.x, first = blockIdx.x * group, head = blockIdx.y;
    __shared__ float qkv[3][rows * 64];
    __shared__ float4 input[rows][16];

    // Transpose this head's projection panel for contiguous output lanes.
    // Pad the stride by four floats to spread the vector stores over banks.
    __shared__ float panel[64][68];
    if (tid < 256) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = tid / 16 + i * 16, k = tid % 16 * 4;
            const float4 v =
                *reinterpret_cast<const float4 *>(projection + row * 256 + head * 64 + k);
            panel[k][row] = v.x;
            panel[k + 1][row] = v.y;
            panel[k + 2][row] = v.z;
            panel[k + 3][row] = v.w;
        }
    }

    // Copy four adjacent channels per lane. Each projection warp reads
    // the same four candidate vectors for its frame from shared memory.
    if (tid < rows * 16) {
        const int row = tid / 16, col = tid % 16;
        const int src = row / group * 64 + first + row % group;
        input[row][col] = reinterpret_cast<const float4 *>(x)[src * 16 + col];
    }
    __syncthreads();

    // Each lane owns one Q, K or V channel for one frame. Keep the
    // original FP32 accumulation order across all 64 input channels.
    // Skip Q0 in both blocks and Q1 when only the last output survives.
    // Map dense thread IDs back to the original [frame, QKV, 64] slots.
    const int projected = tid + (last && tid >= 128 ? 128 : 64);
    const int channel = projected % 192, base = projected / 192 * group;
    float acc[group] = {};
#pragma unroll 16
    for (int k = 0; k < 64; k += 4) {
        const auto v =
            *reinterpret_cast<const float4 *>(packed + (head * 64 + k) * 192 + channel * 4);
#pragma unroll
        for (int i = 0; i < group; ++i) {
            const float4 z = input[base + i][k / 4];
            acc[i] += z.x * v.x;
            acc[i] += z.y * v.y;
            acc[i] += z.z * v.z;
            acc[i] += z.w * v.w;
        }
    }
#pragma unroll
    for (int i = 0; i < group; ++i)
        qkv[channel / 64][(base + i) * 64 + channel % 64] = acc[i];
    __syncthreads();

    // One warp per output row. Block two consumes only the newest frame.
    const int lane = tid % 32, r = tid / 32;
    constexpr int count = last ? group : rows;
    __shared__ float mixed[count][64];
    if (r < count) {
        const int t = last ? 2 : r / group;
        const int offset = r % group * 64 + lane;
        if (t == 0) {
            mixed[r][lane] = qkv[2][offset];
            mixed[r][lane + 32] = qkv[2][offset + 32];
        } else {
            mix<group * 64>(qkv[0] + t * group * 64 + offset, qkv[1] + offset, qkv[2] + offset, t,
                            mixed[r] + lane);
        }
    }
    __syncthreads();

    // Match the standalone projection's FP32 order within each split.
    if (tid < 256) {
        const int col = tid % 64, part = tid / 64;
        float sums[count] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w = panel[part * 16 + k][col];
#pragma unroll
            for (int i = 0; i < count; ++i)
                sums[i] += mixed[i][part * 16 + k] * w;
        }
#pragma unroll
        for (int i = 0; i < count; ++i) {
            const int row = i / group * 64 + first + i % group;
            out[((head * 4 + part) * (last ? 64 : 192) + row) * 64 + col] = sums[i];
        }
    }
}
#endif
} // namespace jepa::kernels::gpu
