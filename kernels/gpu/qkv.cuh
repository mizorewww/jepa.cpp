#pragma once

namespace jepa::kernels::gpu::qkv {
// Each group stores four columns of a transposed 64 x 16 panel.
// Eight padding floats shift successive groups to different banks.
constexpr int width = 64, depth = 16, groups = depth / 4, stride = 4 * width + 8;
static_assert(groups == 4 && stride % 4 == 0);

__device__ __forceinline__ void load_global(const float *src, float4 (&dst)[4]) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
        dst[p] = *reinterpret_cast<const float4 *>(src + p * 16 * 64);
}

__device__ __forceinline__ void store_shared(float (&dst)[groups][stride], int lg, int lrow,
                                             const float4 (&src)[4]) {
    float *base = dst[lg] + lrow;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        base[p * 16] = src[p].x;
        base[width + p * 16] = src[p].y;
        base[2 * width + p * 16] = src[p].z;
        base[3 * width + p * 16] = src[p].w;
    }
}

__device__ __forceinline__ void load_frag(const float (&sa)[groups][stride],
                                          const float (&sb)[groups][stride], int g, int d, int r,
                                          int c, float4 &a0, float4 &a1, float4 &b0, float4 &b1) {
    const float *ap = sa[g] + d * width + r;
    const float *bp = sb[g] + d * width + c;
    a0 = *reinterpret_cast<const float4 *>(ap);
    a1 = *reinterpret_cast<const float4 *>(ap + 4);
    b0 = *reinterpret_cast<const float4 *>(bp);
    b1 = *reinterpret_cast<const float4 *>(bp + 32);
}

__device__ __forceinline__ void fma8x8(float4 a0, float4 a1, float4 b0, float4 b1,
                                       float (&acc)[8][8]) {
    const float ax[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float bx[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l)
            acc[i][l] += ax[i] * bx[l];
}

// Alternate register fragments so a shared load can overlap the previous
// 8 x 8 FP32 outer product. The final lookahead wraps to a valid row.
__device__ __forceinline__ void product(const float (&sa)[groups][stride],
                                        const float (&sb)[groups][stride], int r, int c,
                                        float (&acc)[8][8]) {
    float4 a0, a1, b0, b1, na0, na1, nb0, nb1;
    load_frag(sa, sb, 0, 0, r, c, a0, a1, b0, b1);
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        load_frag(sa, sb, g, 1, r, c, na0, na1, nb0, nb1);
        fma8x8(a0, a1, b0, b1, acc);
        load_frag(sa, sb, g, 2, r, c, a0, a1, b0, b1);
        fma8x8(na0, na1, nb0, nb1, acc);
        load_frag(sa, sb, g, 3, r, c, na0, na1, nb0, nb1);
        fma8x8(a0, a1, b0, b1, acc);
        load_frag(sa, sb, (g + 1) & 3, 0, r, c, a0, a1, b0, b1);
        fma8x8(na0, na1, nb0, nb1, acc);
    }
}

// One 64-thread block per 64 x 64 QKV tile. The caller has already
// skipped any unused query tiles. Input [192,64], weight [768,64] and
// output [192,768] are disjoint, contiguous and 16-byte aligned.
__device__ __forceinline__ void project(const float *input, const float *weight, float *out,
                                        int row0, int col0) {
    __shared__ __align__(16) float a[2][groups][stride];
    __shared__ __align__(16) float b[2][groups][stride];
    const int tid = threadIdx.x;
    const int lrow = tid >> 2, lg = tid & 3;
    // Each lane stores two four-channel vectors 32 columns apart.
    const int r = (tid >> 3) * 8, c = (tid & 7) * 4;
    const float *in_ptr = input + (row0 + lrow) * width + lg * 4;
    const float *w_ptr = weight + (col0 + lrow) * width + lg * 4;
    float4 gx[4], gw[4];
    load_global(in_ptr, gx);
    load_global(w_ptr, gw);
    store_shared(a[0], lg, lrow, gx);
    store_shared(b[0], lg, lrow, gw);
    __syncthreads();
    // Read the next panel into registers before computing this one.
    // Every barrier publishes one panel and retires the opposite panel.
    float acc[8][8] = {};
#pragma unroll 1
    for (int stage = 0; stage < width / depth; ++stage) {
        const int cur = stage & 1;
        if (stage + 1 < width / depth) {
            in_ptr += depth;
            w_ptr += depth;
            load_global(in_ptr, gx);
            load_global(w_ptr, gw);
        }
        product(a[cur], b[cur], r, c, acc);
        if (stage + 1 < width / depth) {
            store_shared(a[cur ^ 1], lg, lrow, gx);
            store_shared(b[cur ^ 1], lg, lrow, gw);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float *dst = out + (row0 + r + i) * 768 + col0 + c;
        *reinterpret_cast<float4 *>(dst) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4 *>(dst + 32) =
            make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}
} // namespace jepa::kernels::gpu::qkv
