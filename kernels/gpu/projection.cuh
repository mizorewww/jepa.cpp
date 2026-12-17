#pragma once

namespace jepa::kernels::gpu {
// Keep enough blocks in flight for small batches. A larger CUDA tile
// along K amortizes barriers over twice as many FMAs.
#ifdef __HIPCC__
inline constexpr int splits = 16, proj_parts = 8, step = 8;
#else
inline constexpr int splits = 32, proj_parts = 16, step = 16;
#endif

// Launch 64 threads per block over [N/32, rows/32, Parts]. Each thread
// accumulates a 4 x 4 FP32 microtile. Cooperatively load 32 x step values
// from each input, then share them in transposed, padded scratch space.
// Input [rows,Inner], weight [N,Inner] and output [Parts,rows,N] are
// disjoint, contiguous, 16-byte aligned, with rows divisible by 32.
// The optional bias [N] and GELU apply only to an unsplit output.
template <int N, int Inner, int Parts, bool Gelu = false>
__global__ void tiled_projection(const float *__restrict__ input, const float *__restrict__ weight,
                                 float *__restrict__ out, int rows, const float *bias = nullptr) {
    constexpr int width = 32;
    static_assert(!Gelu || Parts == 1);
    static_assert(N % width == 0 && Inner % (Parts * step) == 0);
    __shared__ float a[step][width + 4], b[step][width + 4];
    const int row0 = blockIdx.y * width, col0 = blockIdx.x * width;
    const int r = threadIdx.x / 8 * 4, c = threadIdx.x % 8 * 4;
    float acc[4][4] = {};
    const int first = blockIdx.z * (Inner / Parts);
    for (int k = first; k < first + Inner / Parts; k += step) {
        // The preceding tile must be consumed before reusing its storage.
        __syncthreads();
#pragma unroll
        for (int p = 0; p < step / 8; ++p) {
            const int start = threadIdx.x + p * 64;
            const int row = start / (step / 4), offset = start % (step / 4) * 4;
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
#pragma unroll
        for (int j = 0; j < step; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    acc[i][l] += a[j][r + i] * b[j][c + l];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (Gelu) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = acc[i][j] + bias[col0 + c + j];
                acc[i][j] = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
            }
        }
        *reinterpret_cast<float4 *>(out + ((blockIdx.z * rows + row0 + r + i) * N + col0 + c)) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

} // namespace jepa::kernels::gpu
