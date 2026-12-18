#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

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

// Disjoint contiguous FP32 input [groups,length,3,heads,width] and output
// [groups,LastOnly ? 1 : length,heads,width]. Keep the full K/V history.
// No extra alignment or workspace. Logits use double, values accumulate in float.
// Each worker keeps one head's causal row in registers. The dispatcher
// restricts length to 1..8 and width to multiples of 16 through 128.
// With Shared > 0 the first Shared frames occur once, followed by each
// group's remaining frames. Full output follows this same compact order.
// LastOnly still writes one row per group. Only group zero writes the prefix.
template <bool LastOnly = false, size_t Shared = 0>
inline void short_attention(const float *qkv, float *out, size_t groups, size_t length,
                            size_t heads, size_t width, int tid, int threads) {
    if (tid < 0 || tid >= threads || Shared >= length)
        return;
    const size_t inner = heads * width, stride = 3 * inner;
    const size_t first = LastOnly ? length - 1 : 0;
    const double scale = 1.0 / std::sqrt(double(width));
    const size_t suffix = length - Shared;
    for (size_t g = groups * tid / threads; g < groups * (tid + 1) / threads; ++g) {
        const float *block = qkv + g * suffix * stride;
        float *dst = out + g * (LastOnly ? 1 : suffix) * inner;
        // The first row has one allowed key, so its output is exactly V.
        if (!first && (!Shared || !g))
            std::copy_n(block + 2 * inner, inner, dst);
        for (size_t h = 0; h < heads; ++h) {
            auto frame = [&](size_t j) {
                return (j < Shared ? qkv : block) + j * stride + h * width;
            };
            const size_t begin = first ? first : (Shared && g ? Shared : 1);
            for (size_t row = begin; row < length; ++row) {
                double logits[8];
                float scores[8];
                for (size_t j = 0; j <= row; ++j)
                    logits[j] = attention_dot(frame(row), frame(j) + inner, width) * scale;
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
                        auto *v = frame(j) + 2 * inner + start;
                        for (size_t i = 0; i < 16; ++i)
                            acc[i] += scores[j] * v[i];
                    }
                    std::copy_n(acc, 16, dst + (row - first) * inner + h * width + start);
                }
            }
        }
    }
}

inline double attention_dot64(const float *q, const float *k) {
    return attention_dot(q, k, 64);
}

// Three causal frames, four heads of 64 channels. Q contains only the
// last one or two queries per candidate. KV holds all [group,3,2,256]
// rows. Output is [group,1 or 3,256]. KV is disjoint. Queries may occupy
// the tail of the output buffer. For G groups, query 2g + f - 1 resides
// at row G + 2g + f - 1 >= 3g + f for frame f in {1,2}. Last-only rows
// coincide with their queries. Process rows in order and finish reading
// each head before writing it.
// With Shared=1 or 2, store Shared leading frames once, followed by
// 3-Shared frames per group. KV and full output use this order. The only
// omitted full-output query is row zero, so Q can alias out + 256.
// Last-only Q and output may still coincide. With or without a shared
// prefix, Q can also start at out + G * 256 in a full 3G-row allocation.
// This moves reads no earlier and leaves writes unchanged. No other
// overlap is supported. All strides are in FP32 elements.
template <int Shared = 0, auto Dot = attention_dot64>
inline void compact_attention(const float *queries, const float *keys_values, float *out,
                              int groups, bool last) {
    static_assert(0 <= Shared && Shared < 3);
    constexpr int suffix = 3 - Shared;
    for (int i = 0; i < (last ? groups : Shared + groups * suffix); ++i) {
        const int frame = last ? 2 : i < Shared ? i : Shared + (i - Shared) % suffix;
        const int group = last ? i : i < Shared ? 0 : (i - Shared) / suffix;
        auto kv = [&](int j) { return keys_values + (j < Shared ? j : group * suffix + j) * 512; };
        auto *dst = out + i * 256;
        if (!frame) {
            std::copy_n(kv(0) + 256, 256, dst);
            continue;
        }
        // Fix the causal length before entering the head loop so both
        // dot products and value accumulation can be fully unrolled.
        auto mix = [&](auto count) {
            constexpr int length = decltype(count)::value;
            for (int h = 0; h < 4; ++h) {
                auto *q = queries +
                          (last     ? i
                           : Shared ? i - 1
                                    : group * 2 + frame - 1) *
                              256 +
                          h * 64;
                double scores[3];
                float prob[3], total = 0;
                for (int j = 0; j < length; ++j)
                    scores[j] = Dot(q, kv(j) + h * 64) * .125;
                auto peak = *std::max_element(scores, scores + length);
                for (int j = 0; j < length; ++j) {
                    const float delta = float(scores[j] - peak);
                    prob[j] = delta == 0.f ? 1.f : std::exp(delta);
                    total += prob[j];
                }
                float inv = 1.f / total;
                for (int j = 0; j < length; ++j)
                    prob[j] *= inv;
                for (int j = 0; j < 64; ++j) {
                    const int idx = 256 + h * 64 + j;
                    float x = prob[0] * kv(0)[idx] + prob[1] * kv(1)[idx];
                    if constexpr (length == 3)
                        x += prob[2] * kv(2)[idx];
                    dst[h * 64 + j] = x;
                }
            }
        };
        if (frame == 2)
            mix(std::integral_constant<int, 3>{});
        else
            mix(std::integral_constant<int, 2>{});
    }
}
} // namespace jepa
