#pragma once
#include "../common/score.h"
#include "backend.cuh"

namespace jepa::kernels::gpu {
#ifdef __HIPCC__
constexpr int action_tile = 16, action_threads = 256;
#else
constexpr int action_tile = 8, action_threads = 128;
#endif
// Launch 544/action_tile blocks of action_threads. Contiguous FP32 input
// packs [3,64] states, [2,2] past actions and [64,8,2] plans. Affines
// have [64,2] and [64,64] weights (second aligned to 16 bytes), biases [64].
// Caller owns disjoint history [3,64,64] and time-major act [544,64].
// Repeat each past action 16 times. FP32 accumulation, block-local scratch.
__global__ void encode_actions(const float *input, float *history, float *act, affine action,
                               affine out) {
    constexpr int B = 64, H = 3, K = 8, past = 32, state_size = H * 64;
    constexpr int rows = action_tile, threads = action_threads, group = threads / 64;
    __shared__ float a[rows][64];
    // Pad the transposed weights to distribute stores across banks.
    __shared__ float b[64][65];
    const int first = blockIdx.x * rows, tid = threadIdx.x, col = tid % 64;
#pragma unroll
    for (int j = 0; j < rows; j += group) {
        int r = j + tid / 64, row = first + r;
        int time = row < past ? row / (past / 2) : 2 + (row - past) / B;
        int cand = row < past ? 0 : (row - past) % B;
        auto xy = input + state_size + (time < 2 ? time * 2 : 4 + (cand * K + time - 2) * 2);
        auto w = action.weight + col * 2;
        float v = xy[0] * w[0] + xy[1] * w[1] + action.bias[col];
        a[r][col] = v / (1.f + expf(-v));
        if (row < H * B)
            history[row * 64 + col] = input[row / B * 64 + col];
    }
#pragma unroll
    for (int j = tid; j < 1024; j += threads) {
        auto v = reinterpret_cast<const float4 *>(out.weight)[j];
        int r = j / 16, k = j % 16 * 4;
        b[k][r] = v.x;
        b[k + 1][r] = v.y;
        b[k + 2][r] = v.z;
        b[k + 3][r] = v.w;
    }
    __syncthreads();
    float sum[rows / group] = {};
#pragma unroll 8
    for (int k = 0; k < 64; k++) {
        float w = b[k][col];
#pragma unroll
        for (int j = 0; j < rows / group; j++)
            sum[j] += w * a[j * group + tid / 64][k];
    }
#pragma unroll
    for (int j = 0; j < rows / group; j++) {
        float v = sum[j] + out.bias[col];
        act[(first + j * group + tid / 64) * 64 + col] = v / (1.f + expf(-v));
    }
}
} // namespace jepa::kernels::gpu
