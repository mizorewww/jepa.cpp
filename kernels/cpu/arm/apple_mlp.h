#pragma once
#include "../score.h"
#include "gelu.h"
#include <Accelerate/Accelerate.h>

namespace jepa::kernels::cpu {
// Disjoint, contiguous FP32 buffers. Both projections use the existing packed
// [input, output] weights. Only the private [W, Rows] workspace changes layout.
// Input and output are [Rows, D]. No alignment beyond float is required.
template <int Rows>
inline void apple_mlp(const float *x, affine up, affine down, float *hidden, float *out) {
    static_assert(Rows == 16 || Rows == 20 || Rows == 36 || Rows == 48);
    // Write (X U)^T directly. Both transpose flags describe stored operands.
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, W, Rows, D, 1.f, up.weight, W, x, D, 0.f,
                hidden, Rows);
    for (int j = 0; j < W; ++j)
        neon::gelu_bias<Rows, true>(hidden + j * Rows, up.bias + j);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, Rows, D, W, 1.f, hidden, Rows, down.weight,
                D, 0.f, out, D);
    for (int r = 0; r < Rows; ++r)
        for (int j = 0; j < D; ++j)
            out[r * D + j] += down.bias[j];
}
} // namespace jepa::kernels::cpu
