#pragma once
#ifdef __HIPCC__
#include "qkv.cuh"
#endif

namespace jepa::kernels::gpu {
// Keep enough blocks in flight for small batches. A larger CUDA tile
// along K amortizes barriers over twice as many FMAs.
#ifdef __HIPCC__
inline constexpr int splits = 16, proj_parts = 8, step = 8;
inline constexpr int output_depth = 16, output_unroll = 4;
#else
inline constexpr int splits = 32, proj_parts = 16, step = 16;
#endif

// A compact HIP QKV block covers one frame across all 64 candidates.
// Each lane reuses its inputs across eight columns and weights across
// eight rows. Other predictor projections use 32 x 32 blocks with 4 x 4
// microtiles. Both use 64 threads.
inline constexpr int qkv_tile = 64;

// The probe uses 256 threads per 128 x 128 block, 8 x 8 microtiles and
// a depth of 16. The grid is [N/width, rows/width, Parts].
// Cooperatively load width x depth values into transposed, padded scratch.
// Input [rows,Inner], weight [N,Inner] and output [Parts,rows,N] are
// disjoint, contiguous, 16-byte aligned, with rows divisible by width.
// The optional bias [N] and GELU apply only to an unsplit output.
// SkipQueries leaves the first 256 channels of the leading 64-row
// frames untouched. All K/V slots keep their full time-major strides.
#ifdef __HIPCC__
// Keep the original HIP kernel entry. Passing the partition through a
// device helper changes instruction selection on gfx1103.
template <int N, int Inner, int Parts, bool Gelu = false, bool Wide = false, int SkipQueries = 0>
__global__ void tiled_projection(const float *__restrict__ input, const float *__restrict__ weight,
                                 float *__restrict__ out, int rows, const float *bias = nullptr) {
    const auto part = blockIdx.z;
#else
template <int N, int Inner, int Parts, bool Gelu, bool Wide, int SkipQueries>
__device__ __forceinline__ void
projection_tile(const float *__restrict__ input, const float *__restrict__ weight,
                float *__restrict__ out, int rows, const float *bias, int part) {
#endif
    if constexpr (SkipQueries) {
        static_assert((SkipQueries == 1 || SkipQueries == 2) && N == 768 && Inner == 64 &&
                      Parts == 1 && !Gelu && !Wide);
#ifdef __HIPCC__
        static_assert(qkv_tile == qkv::width);
        const int row0 = blockIdx.y * qkv_tile, col0 = blockIdx.x * qkv_tile;
        // Retire whole query blocks before the first barrier.
        if (blockIdx.y < SkipQueries && col0 < 256)
            return;
        qkv::project(input, weight, out, row0, col0);
        return;
#else
        static_assert(!SkipQueries, "compact QKV uses the HIP path");
#endif
    }
    constexpr int width = Wide ? 128 : 32;
    constexpr int tile = Wide ? 8 : 4;
#ifdef __HIPCC__
    // Each output split covers 32 channels. Use two shared loads and
    // retain the original FP32 accumulation order within each split.
    constexpr bool output = N == 64 && Inner == 256 && Parts == proj_parts && !Wide;
    constexpr int depth = output ? output_depth : (Wide ? 16 : step);
    constexpr int unroll_depth = output ? output_unroll : (Wide ? 4 : depth);
    static_assert(!output || (Inner / Parts == 2 * depth && depth % unroll_depth == 0));
#else
    constexpr bool output = false;
    constexpr int depth = Wide ? 16 : step;
    constexpr int unroll_depth = Wide ? 4 : depth;
#endif
    constexpr int side = width / tile, threads = side * side;
    static_assert(!Gelu || Parts == 1);
    static_assert(N % width == 0 && Inner % (Parts * depth) == 0);
    static_assert(width * depth % (4 * threads) == 0);
    __shared__ float a[depth][width + 4], b[depth][width + 4];
    const int row0 = blockIdx.y * width, col0 = blockIdx.x * width;
    const int r = threadIdx.x / side * tile, c = threadIdx.x % side * tile;
    float acc[tile][tile] = {};
    const int first = part * (Inner / Parts);
    for (int k = first; k < first + Inner / Parts; k += depth) {
        // The first output tile has no preceding shared reads to retire.
        // This condition is uniform across the block.
        if (!output || k != first)
            __syncthreads();
#pragma unroll
        for (int p = 0; p < width * depth / (4 * threads); ++p) {
            const int start = threadIdx.x + p * threads;
            const int row = start / (depth / 4), offset = start % (depth / 4) * 4;
            float4 x = *reinterpret_cast<const float4 *>(input + (row0 + row) * Inner + k + offset);
            float4 w =
                *reinterpret_cast<const float4 *>(weight + (col0 + row) * Inner + k + offset);

            a[offset][row] = x.x;
            a[offset + 1][row] = x.y;
            a[offset + 2][row] = x.z;
            a[offset + 3][row] = x.w;
            b[offset][row] = w.x;
            b[offset + 1][row] = w.y;
            b[offset + 2][row] = w.z;
            b[offset + 3][row] = w.w;
        }
        __syncthreads();
#pragma unroll unroll_depth
        for (int j = 0; j < depth; ++j) {
#pragma unroll
            for (int i = 0; i < tile; ++i)
#pragma unroll
                for (int l = 0; l < tile; ++l)
                    acc[i][l] += a[j][r + i] * b[j][c + l];
        }
    }
#pragma unroll
    for (int i = 0; i < tile; ++i) {
        if constexpr (Gelu) {
#pragma unroll
            for (int j = 0; j < tile; ++j) {
                const float v = acc[i][j] + bias[col0 + c + j];
                acc[i][j] = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
            }
        }
        auto *dst = out + (part * rows + row0 + r + i) * N + col0 + c;
#pragma unroll
        for (int j = 0; j < tile; j += 4)
            *reinterpret_cast<float4 *>(dst + j) =
                make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
    }
}

#ifndef __HIPCC__
template <int N, int Inner, int Parts, bool Gelu = false, bool Wide = false, int SkipQueries = 0>
__global__ void tiled_projection(const float *__restrict__ input, const float *__restrict__ weight,
                                 float *__restrict__ out, int rows, const float *bias = nullptr) {
    projection_tile<N, Inner, Parts, Gelu, Wide, SkipQueries>(input, weight, out, rows, bias,
                                                              blockIdx.z);
}

// Grid [12, rows/32, 2], 64 threads. Both layers read the same [rows,64]
// actions. Each has its own [384,64] weights and writes one contiguous
// [rows,384] plane. Same alignment and FP32 order as two unsplit products.
__global__ void paired_modulation(const float *input, const float *first, const float *second,
                                  float *out0, float *out1, int rows) {
    const int layer = blockIdx.z;
    projection_tile<384, 64, 1, false, false, 0>(input, layer ? second : first, layer ? out1 : out0,
                                                 rows, nullptr, 0);
}
#endif

} // namespace jepa::kernels::gpu
