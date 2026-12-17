#pragma once

namespace jepa::kernels::cpu {
// Add one disjoint FP32 bias vector to each logical row in caller-owned
// storage. Strides are in floats and may skip other QKV slices. No extra
// alignment or scratch is required. Keep one loop across all row counts
// so Clang does not replicate the 64-channel epilogue for each MLP row.
__attribute__((noinline)) inline void apple_add_bias(float *__restrict out,
                                                     const float *__restrict bias, int rows,
                                                     int cols, int stride) {
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cols; ++j)
            out[r * stride + j] += bias[j];
}
} // namespace jepa::kernels::cpu
