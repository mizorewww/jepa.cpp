#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace jepa {
// Reduce independent lanes in a tree so strict builds can vectorize the dot.
inline double attention_dot(const float *q, const float *k, size_t width) {
    double a[16]{};
    for (size_t j = 0; j < width; j += 16)
        for (size_t i = 0; i < 16; ++i)
            a[i] += double(q[j + i]) * k[j + i];
    for (size_t stride = 8; stride; stride /= 2)
        for (size_t i = 0; i < stride; ++i)
            a[i] += a[i + stride];
    return a[0];
}

// Input [groups,length,3,heads,width], output [groups,length,heads,width].
// Each worker keeps one head's causal row in registers. The dispatcher
// restricts length to 1..8 and width to multiples of 16 through 128.
inline void short_attention(const float *qkv, float *out, size_t groups, size_t length,
                            size_t heads, size_t width, int tid, int threads) {
    if (tid < 0 || tid >= threads)
        return;
    const size_t inner = heads * width, stride = 3 * inner;
    const double scale = 1.0 / std::sqrt(double(width));
    for (size_t g = groups * tid / threads; g < groups * (tid + 1) / threads; ++g) {
        const float *block = qkv + g * length * stride;
        float *dst = out + g * length * inner;
        // The first row has one allowed key, so its output is exactly V.
        std::copy_n(block + 2 * inner, inner, dst);
        for (size_t h = 0; h < heads; ++h) {
            const float *base = block + h * width;
            for (size_t row = 1; row < length; ++row) {
                double logits[8];
                float scores[8];
                for (size_t j = 0; j <= row; ++j)
                    logits[j] =
                        attention_dot(base + row * stride, base + j * stride + inner, width) *
                        scale;
                const double peak = *std::max_element(logits, logits + row + 1);
                float sum = 0;
                for (size_t j = 0; j <= row; ++j) {
                    scores[j] = std::exp(float(logits[j] - peak));
                    sum += scores[j];
                }
                const float inv = 1.f / sum;
                for (size_t j = 0; j <= row; ++j)
                    scores[j] *= inv;
                for (size_t start = 0; start < width; start += 16) {
                    float acc[16]{};
                    for (size_t j = 0; j <= row; ++j) {
                        auto *v = base + j * stride + 2 * inner + start;
                        for (size_t i = 0; i < 16; ++i)
                            acc[i] += scores[j] * v[i];
                    }
                    std::copy_n(acc, 16, dst + row * inner + h * width + start);
                }
            }
        }
    }
}
} // namespace jepa
