#pragma once

namespace jepa::kernels::metal {
// Convert disjoint contiguous FP32 expansion [2048,64] and contraction
// [64,2048] weights to [256,64,8] and [2048,64]. The context owns both
// destinations. Each 8 x 8 expansion tile now occupies 64 adjacent floats.
inline void pack_mlp(const float *up, const float *down, float *expansion, float *contraction) {
    for (unsigned h = 0; h < 2048; h += 8)
        for (unsigned c = 0; c < 64; ++c)
            for (unsigned i = 0; i < 8; ++i) {
                expansion[h * 64 + c * 8 + i] = up[(h + i) * 64 + c];
                contraction[(h + i) * 64 + c] = down[c * 2048 + h + i];
            }
}
} // namespace jepa::kernels::metal
