#include "../kernels/cpu/short_attention.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct rng {
    uint64_t state;

    explicit rng(uint64_t seed) : state(seed) {}

    uint64_t next() {
        uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Uniform in [-limit, limit].
    float uniform(float limit) {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>((2.0 * u - 1.0) * limit);
    }
};

void ref_short_attention(const float *qkv, double *out, size_t groups, size_t length, size_t heads,
                         size_t width) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(width));
    const size_t inner = heads * width;
    const size_t token_stride = 3 * inner;

    for (size_t g = 0; g < groups; ++g) {
        const float *gqkv = qkv + g * length * token_stride;
        double *gout = out + g * length * inner;
        for (size_t h = 0; h < heads; ++h) {
            const size_t hoff = h * width;
            for (size_t q = 0; q < length; ++q) {
                const float *qq = gqkv + q * token_stride + hoff;
                double scores[8];
                double m = -std::numeric_limits<double>::infinity();
                for (size_t k = 0; k <= q; ++k) {
                    const float *kk = gqkv + k * token_stride + inner + hoff;
                    double dot = 0.0;
                    for (size_t c = 0; c < width; ++c)
                        dot += static_cast<double>(qq[c]) * static_cast<double>(kk[c]);
                    scores[k] = dot * scale;
                    if (scores[k] > m)
                        m = scores[k];
                }
                double w[8];
                double sum = 0.0;
                for (size_t k = 0; k <= q; ++k) {
                    w[k] = std::exp(scores[k] - m);
                    sum += w[k];
                }
                double *oq = gout + q * inner + hoff;
                for (size_t c = 0; c < width; ++c) {
                    double acc = 0.0;
                    for (size_t k = 0; k <= q; ++k) {
                        const float *vk = gqkv + k * token_stride + 2 * inner + hoff;
                        acc += (w[k] / sum) * static_cast<double>(vk[c]);
                    }
                    oq[c] = acc;
                }
            }
        }
    }
}

bool check_case(size_t groups, size_t length, size_t heads, size_t width, int threads,
                float qk_scale, float v_scale, double tol, rng &gen, double &worst_abs,
                double &worst_rel) {
    const size_t inner = heads * width;
    const size_t token_stride = 3 * inner;
    const size_t qkv_size = groups * length * token_stride;
    const size_t out_size = groups * length * inner;
    std::vector<float> qkv(qkv_size);
    for (size_t gt = 0; gt < groups * length; ++gt) {
        float *tok = qkv.data() + gt * token_stride;
        for (size_t i = 0; i < 2 * inner; ++i)
            tok[i] = gen.uniform(qk_scale);
        for (size_t i = 0; i < inner; ++i)
            tok[2 * inner + i] = gen.uniform(v_scale);
    }

    // Pad output with sentinels to detect any out-of-bounds writes.
    constexpr size_t pad = 32;
    const float sentinel = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> buf(out_size + 2 * pad, sentinel);
    float *out = buf.data() + pad;

    // Run threads in reverse order to verify independent group partitioning.
    for (int tid = threads - 1; tid >= 0; --tid)
        jepa::short_attention(qkv.data(), out, groups, length, heads, width, tid, threads);

    for (size_t i = 0; i < pad; ++i) {
        if (!std::isnan(buf[i]) || !std::isnan(buf[pad + out_size + i])) {
            std::printf("sentinel overwritten (g=%zu l=%zu h=%zu w=%zu th=%d)\n", groups, length,
                        heads, width, threads);
            return false;
        }
    }

    std::vector<double> ref(out_size);
    ref_short_attention(qkv.data(), ref.data(), groups, length, heads, width);

    // Poison the unused queries. The compact output still needs every K/V.
    for (size_t g = 0; g < groups; ++g)
        for (size_t t = 0; t + 1 < length; ++t)
            std::fill_n(qkv.data() + (g * length + t) * token_stride, inner, sentinel);
    std::vector<float> last(groups * inner + 2 * pad, sentinel);
    for (int tid = threads - 1; tid >= 0; --tid)
        jepa::short_attention<true>(qkv.data(), last.data() + pad, groups, length, heads, width,
                                    tid, threads);
    for (size_t i = 0; i < pad; ++i)
        if (!std::isnan(last[i]) || !std::isnan(last[pad + groups * inner + i]))
            return false;
    for (size_t g = 0; g < groups; ++g)
        for (size_t i = 0; i < inner; ++i) {
            const size_t j = ((g + 1) * length - 1) * inner + i;
            const float value = last[pad + g * inner + i];
            if (!std::isfinite(value) || std::abs(value - ref[j]) > tol * (1.0 + std::abs(ref[j])))
                return false;
        }

    for (size_t i = 0; i < out_size; ++i) {
        if (!std::isfinite(out[i])) {
            std::printf("non-finite output at %zu (g=%zu l=%zu h=%zu w=%zu th=%d)\n", i, groups,
                        length, heads, width, threads);
            return false;
        }
        const double abs_err = std::abs(static_cast<double>(out[i]) - ref[i]);
        const double rel_err = abs_err / (1.0 + std::abs(ref[i]));
        worst_abs = std::max(worst_abs, abs_err);
        worst_rel = std::max(worst_rel, rel_err);
        if (rel_err > tol) {
            std::printf("mismatch at %zu (g=%zu l=%zu h=%zu w=%zu th=%d): got=%.9g ref=%.9g "
                        "rel=%.3e tol=%.3e\n",
                        i, groups, length, heads, width, threads, static_cast<double>(out[i]),
                        ref[i], rel_err, tol);
            return false;
        }
    }
    return true;
}

bool check_causality(rng &gen) {
    const size_t groups = 3, length = 8, heads = 4, width = 64;
    const size_t inner = heads * width;
    const size_t token_stride = 3 * inner;
    std::vector<float> base_qkv(groups * length * token_stride);
    for (float &v : base_qkv)
        v = gen.uniform(1.5f);

    for (size_t l : {size_t(2), size_t(3), size_t(5), size_t(8)}) {
        std::vector<float> qkv(base_qkv.begin(), base_qkv.begin() + groups * l * token_stride);
        std::vector<float> ref_out(groups * l * inner);
        jepa::short_attention(qkv.data(), ref_out.data(), groups, l, heads, width, 0, 1);

        for (size_t cut = 0; cut + 1 < l; ++cut) {
            std::vector<float> mutated = qkv;
            for (size_t g = 0; g < groups; ++g)
                for (size_t t = cut + 1; t < l; ++t)
                    for (size_t i = 0; i < token_stride; ++i)
                        mutated[(g * l + t) * token_stride + i] = 1e4f;

            std::vector<float> got_out(groups * l * inner);
            jepa::short_attention(mutated.data(), got_out.data(), groups, l, heads, width, 0, 1);

            for (size_t g = 0; g < groups; ++g) {
                for (size_t t = 0; t <= cut; ++t) {
                    const size_t off = (g * l + t) * inner;
                    for (size_t i = 0; i < inner; ++i) {
                        if (got_out[off + i] != ref_out[off + i]) {
                            std::printf("causality violation (l=%zu cut=%zu g=%zu t=%zu)\n", l, cut,
                                        g, t);
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool check_argmax_and_ties(double &worst_abs, double &worst_rel) {
    // Test all argmax positions, ties, range-reduction boundaries, and underflow/stability.
    const float targets[][3] = {
        {10.0f, 1.0f, -5.0f},         // max at k=0
        {-5.0f, 10.0f, 1.0f},         // max at k=1
        {-5.0f, 1.0f, 10.0f},         // max at k=2
        {3.0f, 3.0f, 3.0f},           // all tied
        {0.0f, -0.3465736f, -0.693f}, // Cody-Waite reduction boundary
        {0.0f, -10.0f, -40.0f},       // mid-range decay
        {0.0f, -87.0f, -87.35f},      // subnormal flush boundary
        {500.0f, -500.0f, 0.0f},      // huge spread
        {-500.0f, -500.0f, -500.0f},  // huge negative scores
        {500.0f, 500.0f, 499.5f},     // huge positive scores near tie
    };
    const size_t groups = sizeof(targets) / sizeof(targets[0]);
    const size_t length = 3, heads = 2, width = 64;
    const size_t inner = heads * width;
    const size_t token_stride = 3 * inner;
    std::vector<float> qkv(groups * length * token_stride, 0.0f);

    for (size_t g = 0; g < groups; ++g) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t hoff = h * width;
            for (size_t t = 0; t < length; ++t) {
                float *tok = qkv.data() + (g * length + t) * token_stride + hoff;
                // Q_t[0] = 8.0 so scale * (Q·K) = 0.125 * 8 * K_k[0] = K_k[0].
                tok[0] = 8.0f;
                tok[inner] = targets[g][t];
                for (size_t c = 0; c < width; ++c)
                    tok[2 * inner + c] = static_cast<float>((t + 1) * 10 + h + c * 0.01);
            }
        }
    }

    std::vector<float> out(groups * length * inner, std::numeric_limits<float>::quiet_NaN());
    for (int tid = 0; tid < 4; ++tid)
        jepa::short_attention(qkv.data(), out.data(), groups, length, heads, width, tid, 4);

    std::vector<double> ref(out.size());
    ref_short_attention(qkv.data(), ref.data(), groups, length, heads, width);

    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            std::printf("non-finite output in argmax test at %zu\n", i);
            return false;
        }
        const double abs_err = std::abs(static_cast<double>(out[i]) - ref[i]);
        const double rel_err = abs_err / (1.0 + std::abs(ref[i]));
        worst_abs = std::max(worst_abs, abs_err);
        worst_rel = std::max(worst_rel, rel_err);
        if (rel_err > 2e-6) {
            std::printf("argmax mismatch at %zu: got=%.9g ref=%.9g rel=%.3e\n", i,
                        static_cast<double>(out[i]), ref[i], rel_err);
            return false;
        }
    }
    return true;
}

// Reserve the first G rows for conditioning, then put queries in the
// remaining 2G rows. Compare the exact logical output and guard the tail,
// including any Q entries beyond the compact output.
template <int Shared>
bool check_query_offset(const float *q, const float *kv, const float *expected, int groups,
                        bool last) {
    constexpr int width = 256;
    const int rows = last ? groups : Shared + groups * (3 - Shared);
    const int queries = last ? groups : Shared ? rows - 1 : 2 * groups;
    std::vector<float> storage(3 * groups * width + 2, std::numeric_limits<float>::quiet_NaN());
    float *out = storage.data() + 1;
    float *offset = out + groups * width;
    std::copy_n(q, queries * width, offset);
    const auto before = storage;
    jepa::compact_attention<Shared>(offset, kv, out, groups, last);
    const size_t end = 1 + rows * width;
    return std::isnan(storage.front()) &&
           std::memcmp(out, expected, rows * width * sizeof(float)) == 0 &&
           std::memcmp(storage.data() + end, before.data() + end,
                       (storage.size() - end) * sizeof(float)) == 0;
}

template <size_t Shared> bool check_shared(rng &gen) {
    constexpr size_t length = 3, inner = 4 * 64, stride = 3 * inner;
    constexpr float poison = std::numeric_limits<float>::quiet_NaN();
    for (size_t groups : {1, 2, 8, 16, 17}) {
        const size_t rows = Shared + groups * (length - Shared);
        std::vector<float> packed(rows * stride), dense(groups * length * stride);
        for (float scale : {0.f, 1.f, 40.f}) {
            for (float &x : packed)
                x = gen.uniform(scale);
            for (size_t g = 0; g < groups; ++g) {
                auto *dst = dense.data() + g * length * stride;
                std::copy_n(packed.data(), Shared * stride, dst);
                std::copy_n(packed.data() + (Shared + g * (length - Shared)) * stride,
                            (length - Shared) * stride, dst + Shared * stride);
            }
            std::vector<double> ref(groups * length * inner);
            ref_short_attention(dense.data(), ref.data(), groups, length, 4, 64);
            for (bool last : {false, true}) {
                const size_t count = last ? groups : rows;
                std::vector<float> out(count * inner + 2, poison);
                for (int tid = 2; tid >= 0; --tid) {
                    if (last)
                        jepa::short_attention<true, Shared>(packed.data(), out.data() + 1, groups,
                                                            length, 4, 64, tid, 3);
                    else
                        jepa::short_attention<false, Shared>(packed.data(), out.data() + 1, groups,
                                                             length, 4, 64, tid, 3);
                }
                if (!std::isnan(out.front()) || !std::isnan(out.back()))
                    return false;
                // Split Q and KV exactly as the packed CPU scorer does.
                // The query tail overlaps the output at float alignment.
                std::vector<float> kv(rows * 2 * inner);
                std::vector<float> split(out.size(), poison);
                float *dst = split.data() + 1;
                float *q = dst + (last ? 0 : inner);
                for (size_t r = 0; r < rows; ++r) {
                    const float *src = packed.data() + r * stride;
                    std::copy_n(src + inner, 2 * inner, kv.data() + r * 2 * inner);
                    if (!last && r)
                        std::copy_n(src, inner, dst + r * inner);
                }
                if (last)
                    for (size_t g = 0; g < groups; ++g)
                        std::copy_n(dense.data() + (g * length + 2) * stride, inner, q + g * inner);
                const std::vector<float> queries(q, dst + count * inner);
                jepa::compact_attention<Shared>(q, kv.data(), dst, int(groups), last);
                if (!check_query_offset<Shared>(queries.data(), kv.data(), dst, int(groups), last))
                    return false;
                if (!std::isnan(split.front()) || !std::isnan(split.back()))
                    return false;
                size_t pos = 1;
                for (size_t r = 0; r < groups * length; ++r) {
                    if (last ? r % length != length - 1 : r >= length && r % length < Shared)
                        continue;
                    for (size_t j = 0; j < inner; ++j) {
                        const double y = split[pos], x = out[pos], want = ref[r * inner + j];
                        ++pos;
                        if (!std::isfinite(y) || std::abs(y - want) > 1e-5 * (1 + std::abs(want)))
                            return false;
                        if (!std::isfinite(x) || std::abs(x - want) > 1e-5 * (1 + std::abs(want)))
                            return false;
                    }
                }
                if (pos != out.size() - 1)
                    return false;
            }
        }
    }
    return true;
}

bool check_compact(rng &gen) {
    for (int groups : {1, 2, 8, 16, 24, 32, 64}) {
        for (float scale : {0.f, 1.f, 40.f}) {
            std::vector<float> qkv(groups * 3 * 768);
            for (auto &x : qkv)
                x = gen.uniform(scale);
            std::vector<double> ref(groups * 3 * 256);
            ref_short_attention(qkv.data(), ref.data(), groups, 3, 4, 64);
            for (bool last : {false, true}) {
                std::vector<float> q, kv;
                for (int row = 0; row < groups * 3; ++row) {
                    const auto *p = qkv.data() + row * 768;
                    if (row % 3 >= (last ? 2 : 1))
                        q.insert(q.end(), p, p + 256);
                    kv.insert(kv.end(), p + 256, p + 768);
                }
                std::vector<float> out(groups * (last ? 1 : 3) * 256,
                                       std::numeric_limits<float>::quiet_NaN());
                jepa::compact_attention(q.data(), kv.data(), out.data(), groups, last);
                if (!check_query_offset<0>(q.data(), kv.data(), out.data(), groups, last))
                    return false;
                // Right-align queries in a guarded, deliberately unaligned output.
                std::vector<float> shared(out.size() + 2, std::numeric_limits<float>::quiet_NaN());
                auto *dst = shared.data() + 1;
                auto *queries = dst + out.size() - q.size();
                std::copy(q.begin(), q.end(), queries);
                jepa::compact_attention(queries, kv.data(), dst, groups, last);
                if (!std::isnan(shared.front()) || !std::isnan(shared.back()) ||
                    std::memcmp(out.data(), dst, out.size() * sizeof(float)) != 0)
                    return false;
                for (size_t i = 0; i < out.size(); ++i) {
                    double expected = ref[last ? (3 * (i / 256) + 2) * 256 + i % 256 : i];
                    if (!std::isfinite(out[i]) ||
                        std::abs(out[i] - expected) > 1e-5 * (1 + std::abs(expected)))
                        return false;
                }
            }
        }
    }
    return true;
}
} // namespace

int main() {
    rng gen(0x4c65574d5f4a4550ULL);
    double worst_abs = 0.0, worst_rel = 0.0;

    // Full sweep: all lengths 1..8 and all widths 16..128 (multiples of 16).
    for (size_t length = 1; length <= 8; ++length) {
        for (size_t width = 16; width <= 128; width += 16) {
            const size_t groups = (length == 3 && width == 64) ? 17 : 5;
            const size_t heads = (length == 3 && width == 64) ? 6 : 3;
            const int threads = (length == 3 && width == 64) ? 4 : 3;
            if (!check_case(groups, length, heads, width, threads, 1.5f, 1.5f, 2e-6, gen, worst_abs,
                            worst_rel))
                return 1;
        }
    }

    // Emphasize LeWM hot path (length=3, width=64) across varied group counts and thread splits.
    for (size_t groups : {size_t(1), size_t(2), size_t(7), size_t(16), size_t(31)}) {
        for (int threads : {1, 2, 3, 4, 7, 16}) {
            if (!check_case(groups, 3, 8, 64, threads, 1.5f, 1.5f, 2e-6, gen, worst_abs, worst_rel))
                return 1;
        }
    }

    // Large-magnitude logits to verify softmax numerical stability across lengths.
    double stability_abs = 0.0, stability_rel = 0.0;
    for (size_t length : {size_t(2), size_t(3), size_t(5), size_t(8)}) {
        if (!check_case(4, length, 4, 64, 3, 10.0f, 1.5f, 2e-6, gen, stability_abs, stability_rel))
            return 1;
        if (!check_case(4, length, 4, 64, 3, 50.0f, 1.5f, 2e-6, gen, stability_abs, stability_rel))
            return 1;
    }

    if (!check_compact(gen))
        return 1;
    if (!check_causality(gen))
        return 1;
    if (!check_argmax_and_ties(worst_abs, worst_rel))
        return 1;

    // A single frame is a direct value copy, even with unusable Q and K.
    float single[48], copied[16];
    std::fill_n(single, 32, std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < 16; ++i)
        single[32 + i] = i % 2 ? -0.f : std::numeric_limits<float>::denorm_min();
    jepa::short_attention<true>(single, copied, 1, 1, 1, 16, 0, 1);
    if (std::memcmp(single + 32, copied, sizeof(copied)) != 0)
        return 1;

    if (!check_shared<1>(gen) || !check_shared<2>(gen))
        return 1;

    // No-op edge cases: zero groups or out-of-range thread IDs must not touch output.
    float untouched = 42.0f;
    jepa::short_attention<true, 2>(nullptr, &untouched, 4, 2, 4, 64, 0, 1);
    jepa::short_attention(nullptr, &untouched, 0, 3, 4, 64, 0, 1);
    jepa::short_attention(nullptr, &untouched, 4, 3, 4, 64, 4, 4);
    jepa::short_attention(nullptr, &untouched, 4, 3, 4, 64, -1, 4);
    jepa::short_attention(nullptr, &untouched, 4, 3, 4, 64, 0, 0);
    if (untouched != 42.0f) {
        std::printf("edge case modified output\n");
        return 1;
    }

    std::printf("max_abs=%.9g max_rel=%.9g stability_rel=%.9g\n", worst_abs, worst_rel,
                stability_rel);
    return 0;
}
