#pragma once

namespace jepa::kernels::gpu {
// One thread per (hidden, channel) pair. Pack the two FP32 matrices once
// on the context stream. Input [2048,64] and [64,2048], output two disjoint
// [32,64,64] arrays with a contiguous output dimension in each panel.
__global__ void panel_pack(const float *up, const float *down, float *packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = i / 64, d = i % 64;
    packed[(h / 64 * 64 + d) * 64 + h % 64] = up[i];
    packed[2048 * 64 + i] = down[d * 2048 + h];
}

namespace mlp {
constexpr int rows = 32, width = 64, threads = 128, depth = 16;
constexpr int stride = width + 4;

// Load a 16 x 64 panel. Each thread accumulates the same 4 x 4 output
// patch at every step. The caller synchronizes before reusing scratch.
template <bool interleaved = false>
__device__ __forceinline__ void product(const float *weights, float (&b)[depth][stride],
                                        const float (*a)[rows + 4], float (&acc)[4][4]) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int p = 0; p < depth * width / (threads * 4); ++p) {
        const int offset = (tid + p * threads) * 4;
        *reinterpret_cast<float4 *>(&b[offset / width][offset % width]) =
            *reinterpret_cast<const float4 *>(weights + offset);
    }
    __syncthreads();
    const int r = tid / 16 * 4, c = tid % 16 * 4;
#pragma unroll
    for (int j = 0; j < depth; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l)
                acc[i][l] += a[interleaved ? j / 4 + j % 4 * (width / 4) : j][r + i] * b[j][c + l];
}
} // namespace mlp

// Grid [count/32,32] with 128 threads. Input [count,64], packed weights,
// bias [2048] and output [32,count,64] are contiguous and disjoint. The
// three matrices and output require 16-byte alignment. No inter-block
// synchronization. A subsequent residual kernel sums the 32 FP32 slices.
__global__ void fused_ffn(const float *__restrict__ input, const float *__restrict__ up,
                          const float *__restrict__ bias, const float *__restrict__ down,
                          float *__restrict__ out, int count) {
    using namespace mlp;
    __shared__ float a[depth][rows + 4];
    __shared__ __align__(16) float b[depth][stride];
    __shared__ __align__(16) float hidden[width][rows + 4];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * rows, col0 = blockIdx.y * width;
    const int r = tid / 16 * 4, c = tid % 16 * 4;
    float acc[4][4] = {};
#pragma unroll
    for (int k = 0; k < width; k += depth) {
        const int row = tid / 4, offset = tid % 4 * 4;
        const float4 x =
            *reinterpret_cast<const float4 *>(input + (row0 + row) * width + k + offset);
        if (k)
            __syncthreads();
        a[offset][row] = x.x;
        a[offset + 1][row] = x.y;
        a[offset + 2][row] = x.z;
        a[offset + 3][row] = x.w;
        product(up + (col0 + k) * width, b, a, acc);
    }
    // Interleave channels so adjacent lanes store adjacent four-row
    // vectors in different banks. Read them in the original FP32 order.
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        float z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = acc[i][l] + bias[col0 + c + l];
            z[i] = .5f * v * (1.f + erff(v * .7071067811865475f));
            acc[i][l] = 0;
        }
        *reinterpret_cast<float4 *>(&hidden[c / 4 + l * (width / 4)][r]) =
            make_float4(z[0], z[1], z[2], z[3]);
    }
#pragma unroll
    for (int k = 0; k < width; k += depth) {
        __syncthreads();
        product<true>(down + (col0 + k) * width, b, hidden + k / 4, acc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<float4 *>(out + ((blockIdx.y * count + row0 + r + i) * width + c)) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
}
} // namespace jepa::kernels::gpu
