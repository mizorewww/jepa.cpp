#pragma once
#include "projection.cuh"
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_pipeline.h>
#endif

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
constexpr int rows = 32, width = 64;
#ifdef __HIPCC__
// Each lane reuses the same four weights across eight candidate rows.
constexpr int thread_rows = 8, stages = 1, depth = 32;
constexpr int split_group = 8;
static_assert(splits % split_group == 0);
#else
constexpr int thread_rows = 4, stages = 2, depth = 16;
#endif
static_assert(width % (depth * stages) == 0);
constexpr int threads = rows * width / (thread_rows * 4);
static_assert(rows * depth % (threads * 4) == 0 && width * depth % (threads * 4) == 0);
constexpr int panels = 2048 / (splits * width);
static_assert(panels * splits * width == 2048);

#ifdef __HIPCC__
// Each lane loads its aligned vector directly from the packed FP32 panel.
// Only activations cross lanes. Bound the unroll to avoid spilling on gfx1103.
template <bool interleaved>
__device__ __forceinline__ void direct_product(const float *__restrict__ weights,
                                               const float (*a)[rows + 4],
                                               float (&acc)[thread_rows][4]) {
    const int r = threadIdx.x / 16 * thread_rows, c = threadIdx.x % 16 * 4;
#pragma unroll 8
    for (int j = 0; j < depth; ++j) {
        const float4 w = *reinterpret_cast<const float4 *>(weights + j * width + c);
        const float values[] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < thread_rows; ++i) {
            const float x = a[interleaved ? j / 4 + j % 4 * (width / 4) : j][r + i];
#pragma unroll
            for (int l = 0; l < 4; ++l)
                acc[i][l] += x * values[l];
        }
    }
}
#else
// Both packed matrices and shared slots are 16-byte aligned. Each lane
// copies two disjoint float4 vectors from a contiguous [16,64] panel.
using weight_tile = float[depth][width];
__device__ __forceinline__ void stage_weights(const float *weights, weight_tile &tile) {
#pragma unroll
    for (int p = 0; p < depth * width / (threads * 4); ++p) {
        const int offset = (threadIdx.x + p * threads) * 4;
        float *dst = &tile[offset / width][offset % width];
#if __CUDA_ARCH__ >= 800
        __pipeline_memcpy_async(dst, weights + offset, 16);
#else
        *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(weights + offset);
#endif
    }
#if __CUDA_ARCH__ >= 800
    __pipeline_commit();
#endif
}

// A block barrier publishes the current panel and retires every read of
// the opposite slot before it is reused. Overlap the next copy with the
// current FP32 product on SM 80+. Keep synchronous loads on older GPUs.
template <bool interleaved = false>
__device__ __forceinline__ void product(const float *weights, const float *next,
                                        weight_tile (&tiles)[stages], int slot,
                                        const float (*a)[rows + 4], float (&acc)[thread_rows][4]) {
    const int tid = threadIdx.x;
    const auto &b = tiles[slot];
#if __CUDA_ARCH__ >= 800
    __pipeline_wait_prior(0);
    __syncthreads();
    if (next)
        stage_weights(next, tiles[1 - slot]);
#else
    stage_weights(weights, tiles[slot]);
    __syncthreads();
#endif
    const int r = tid / 16 * thread_rows, c = tid % 16 * 4;
#pragma unroll
    for (int j = 0; j < depth; ++j)
#pragma unroll
        for (int i = 0; i < thread_rows; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l)
                acc[i][l] += a[interleaved ? j / 4 + j % 4 * (width / 4) : j][r + i] * b[j][c + l];
}
#endif
} // namespace mlp

// Grid [count/32,splits] with 128 CUDA or 64 HIP threads. Input [count,64], packed weights,
// bias [2048] and output [splits,count,64] are contiguous and disjoint. The
// three matrices and output require 16-byte alignment. Bias needs only
// float alignment. Blocks do not synchronize with each other. A later
// residual kernel sums the FP32 slices.
__global__ __launch_bounds__(mlp::threads) void fused_ffn(const float *__restrict__ input,
                                                          const float *__restrict__ up,
                                                          const float *__restrict__ bias,
                                                          const float *__restrict__ down,
                                                          float *__restrict__ out, int count) {
    using namespace mlp;
    __shared__ __align__(16) float hidden[width][rows + 4];
#ifdef __HIPCC__
    __shared__ float a[stages][depth][rows + 4];
#else
    // CUDA alternates slots. Each product barrier publishes this slot
    // and completes all reads of the previous one before reuse.
    __shared__ __align__(16) float b[stages][depth][width];
    // CUDA consumes just one panel. Borrow the first two depth slices
    // of the GELU tile until the expansion finishes reading its inputs.
    static_assert(panels == 1 && stages == 2 && stages * depth <= width);
    float (*const a[stages])[rows + 4] = {hidden, hidden + depth};
#endif
    const int tid = threadIdx.x;
#ifdef __HIPCC__
    // Reshape each [8, gridDim.x] group into [gridDim.x, 8]. Consecutive
    // blocks visit eight weight partitions for the same input tile. The
    // quotient and remainder cover every (row tile, split) exactly once,
    // including odd grid widths. Preserve each split's output address.
    const int slot = blockIdx.x + blockIdx.y % split_group * gridDim.x;
    const int split = blockIdx.y / split_group * split_group + slot % split_group;
    const int row0 = slot / split_group * rows;
#else
    const int split = blockIdx.y;
    const int row0 = blockIdx.x * rows;
#endif
    const int r = tid / 16 * thread_rows, c = tid % 16 * 4;
    float sums[thread_rows][4] = {};
    // HIP accumulates two adjacent panels before the global store.
#pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        const int col0 = (split * panels + panel) * width;
        float acc[thread_rows][4] = {};
#if !defined(__HIPCC__) && __CUDA_ARCH__ >= 800
        stage_weights(up + col0 * width, b[0]);
#endif
#pragma unroll
        for (int k = 0; k < width; k += depth) {
            const int slot = k / depth % stages;
            if (stages == 1 && k)
                __syncthreads();
#pragma unroll
            for (int p = 0; p < rows * depth / 4; p += threads) {
                const int row = (tid + p) / (depth / 4), offset = tid % (depth / 4) * 4;
                const float4 x =
                    *reinterpret_cast<const float4 *>(input + (row0 + row) * width + k + offset);
                a[slot][offset][row] = x.x;
                a[slot][offset + 1][row] = x.y;
                a[slot][offset + 2][row] = x.z;
                a[slot][offset + 3][row] = x.w;
            }
#ifdef __HIPCC__
            // Publish input and retire the prior panel's hidden reads.
            __syncthreads();
            direct_product<false>(up + (col0 + k) * width, a[slot], acc);
#else
            // The last expansion slice starts the first contraction load.
            const float *weights = up + (col0 + k) * width;
            const float *next = k + depth < width ? weights + depth * width : down + col0 * width;
            product(weights, next, b, slot, a[slot], acc);
#endif
        }
#ifndef __HIPCC__
        // product() publishes the final input slice with a block barrier.
        // From there each 16-lane group reads and overwrites only its own
        // four rows. Retire those reads before any lane stores GELU values.
        static_assert(thread_rows == 4 && width / 4 == 16);
        __syncwarp();
#endif
        const float *channel = bias + col0 + c;
#ifdef __HIPCC__
        // Load the four adjacent biases together before the first erff.
        // Scalar accesses keep the float-aligned bias contract.
        const float offsets[4] = {channel[0], channel[1], channel[2], channel[3]};
#else
        const float *offsets = channel;
#endif
        // Interleave channels so adjacent lanes store adjacent four-row
        // vectors in different banks. Read them in the original FP32 order.
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int y = 0; y < thread_rows; y += 4) {
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = acc[y + i][l] + offsets[l];
                    z[i] = .5f * v * (1.f + erff(v * .7071067811865475f));
                }
                *reinterpret_cast<float4 *>(&hidden[c / 4 + l * (width / 4)][r + y]) =
                    make_float4(z[0], z[1], z[2], z[3]);
            }
        }
#pragma unroll
        for (int k = 0; k < width; k += depth) {
#ifdef __HIPCC__
            // All contraction slices read the same immutable GELU tile.
            if (!k)
                __syncthreads();
            direct_product<true>(down + (col0 + k) * width, hidden + k / 4, sums);
#else
            const int slot = k / depth % stages;
            const float *weights = down + (col0 + k) * width;
            const float *next = k + depth < width ? weights + depth * width : nullptr;
            product<true>(weights, next, b, slot, hidden + k / 4, sums);
#endif
        }
    }
#pragma unroll
    for (int i = 0; i < thread_rows; ++i)
        *reinterpret_cast<float4 *>(out + ((split * count + row0 + r + i) * width + c)) =
            make_float4(sums[i][0], sums[i][1], sums[i][2], sums[i][3]);
}
} // namespace jepa::kernels::gpu
