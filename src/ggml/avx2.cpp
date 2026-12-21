#include "../../kernels/cpu/x86/avx2.h"
#include "../dispatch.h"
#include <cmath>

namespace jepa {

template <bool activate> static void packed_projection_avx2(tensor dst, int id, int nth, void *packed) {
    const auto *x = dst->src[0];
    const auto *bias = dst->src[1];
    const size_t k = size_t(x->ne[0]);
    const float *xp = static_cast<const float *>(x->data);
    const float *wp = static_cast<const float *>(packed);
    const float *bp = bias ? static_cast<const float *>(bias->data) : nullptr;
    float *yp = static_cast<float *>(dst->data);
    const size_t m = size_t(x->ne[1]), n = size_t(dst->ne[0]);
    if (k == 64)
        avx2::project_mt<activate, 64>(xp, wp, bp, yp, m, n, 64, id, nth);
    else if (k == 256)
        avx2::project_mt<activate, 256>(xp, wp, bp, yp, m, n, 256, id, nth);
    else if (k == 2048)
        avx2::project_mt<activate, 2048>(xp, wp, bp, yp, m, n, 2048, id, nth);
    else
        avx2::project_mt<activate, 0>(xp, wp, bp, yp, m, n, k, id, nth);
}

tensor packed_linear_avx2(graph &f, tensor x, tensor weight, tensor bias, bool activate) {
    const auto k = weight->ne[0], n = weight->ne[1], rows = x->ne[1];
    auto &packed = f.panels[weight];
    if (packed.empty()) {
        packed.resize(size_t(k) * size_t(n));
        avx2::pack16(static_cast<const float *>(weight->data), packed.data(), size_t(n), size_t(k));
    }
    tensor inputs[] = {x, bias};
    return ggml_custom_4d(f.g, GGML_TYPE_F32, n, rows, 1, 1, inputs, bias ? 2 : 1,
                          activate ? packed_projection_avx2<true> : packed_projection_avx2<false>,
                          GGML_N_TASKS_MAX, packed.data());
}

static inline void normalize64_avx2(__m256 (&v)[8], float eps) {
    __m256d sum0 = _mm256_setzero_pd(), sum1 = sum0;
    for (int i = 0; i < 8; ++i) {
        sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(v[i])));
        sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(v[i], 1)));
    }
    const auto s = _mm256_add_pd(sum0, sum1);
    const auto two = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    const double mean_d = _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two))) / 64.0;
    const auto mean = _mm256_set1_ps(float(mean_d));
    __m256 sq = _mm256_setzero_ps();
    for (int i = 0; i < 8; ++i) {
        v[i] = _mm256_sub_ps(v[i], mean);
        sq = _mm256_fmadd_ps(v[i], v[i], sq);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sq);
    float var = 0.f;
    for (float f : lanes)
        var += f;
    const auto inv = _mm256_set1_ps(1.f / std::sqrt(var / 64.f + eps));
    for (int i = 0; i < 8; ++i)
        v[i] = _mm256_mul_ps(v[i], inv);
}

tensor modulated_norm64_avx2(graph &f, tensor x, tensor scale, tensor shift, tensor gain,
                             tensor bias) {
    auto run = [](tensor out, int id, int nth, void *) {
        auto row = [&](int src, int64_t i) {
            auto *v = out->src[src];
            return static_cast<const float *>(v->data) + i * (v->nb[1] / sizeof(float));
        };
        const int64_t rows = out->ne[1];
        const auto one = _mm256_set1_ps(1.f);
        for (int64_t i = id * rows / nth; i < (id + 1) * rows / nth; ++i) {
            __m256 v[8];
            for (int j = 0; j < 8; ++j)
                v[j] = _mm256_loadu_ps(row(0, i) + 8 * j);
            normalize64_avx2(v, 1e-6f);
            for (int j = 0; j < 8; ++j) {
                const auto s = _mm256_add_ps(_mm256_loadu_ps(row(1, i) + 8 * j), one);
                v[j] = _mm256_fmadd_ps(v[j], s, _mm256_loadu_ps(row(2, i) + 8 * j));
            }
            normalize64_avx2(v, 1e-5f);
            for (int j = 0; j < 8; ++j) {
                const auto y = _mm256_fmadd_ps(v[j], _mm256_loadu_ps(row(3, 0) + 8 * j),
                                               _mm256_loadu_ps(row(4, 0) + 8 * j));
                _mm256_storeu_ps(static_cast<float *>(out->data) + 64 * i + 8 * j, y);
            }
        }
    };
    tensor inputs[] = {x, scale, shift, gain, bias};
    return ggml_custom_4d(f.g, GGML_TYPE_F32, 64, x->ne[1], 1, 1, inputs, 5, run, GGML_N_TASKS_MAX,
                          nullptr);
}

} // namespace jepa
