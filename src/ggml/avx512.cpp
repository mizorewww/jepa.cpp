#include "../../kernels/cpu/x86/avx512.h"
#include "../dispatch.h"
#include <cmath>

namespace jepa {
template <bool activate> static void packed_projection(tensor dst, int id, int nth, void *packed) {
    const auto *x = dst->src[0];
    const auto *bias = dst->src[1];
    avx512::project<activate>(
        static_cast<const float *>(x->data), static_cast<const float *>(packed),
        bias ? static_cast<const float *>(bias->data) : nullptr, static_cast<float *>(dst->data),
        x->ne[1], dst->ne[0], x->ne[0], id, nth);
}

tensor packed_linear(graph &f, tensor x, tensor weight, tensor bias, bool activate) {
    const auto k = weight->ne[0], n = weight->ne[1], rows = x->ne[1];
    auto &packed = f.panels[weight];
    if (packed.empty()) {
        packed.resize(k * n);
        avx512::pack(static_cast<const float *>(weight->data), packed.data(), n, k);
    }
    tensor inputs[] = {x, bias};
    return ggml_custom_4d(f.g, GGML_TYPE_F32, n, rows, 1, 1, inputs, bias ? 2 : 1,
                          activate ? packed_projection<true> : packed_projection<false>,
                          GGML_N_TASKS_MAX, packed.data());
}
// The LeWM block normalizes twice, once before and once after action
// modulation. Keep each complete row in registers across both reductions.
static inline void normalize64(__m512 (&v)[4], float eps) {
    auto sum = _mm512_setzero_pd();
    for (auto x : v) {
        sum = _mm512_add_pd(sum, _mm512_cvtps_pd(_mm512_castps512_ps256(x)));
        sum = _mm512_add_pd(
            sum, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1))));
    }
    auto mean = _mm512_set1_ps(float(_mm512_reduce_add_pd(sum) / 64.0));
    auto squares = _mm512_setzero_ps();
    for (auto &x : v) {
        x = _mm512_sub_ps(x, mean);
        squares = _mm512_fmadd_ps(x, x, squares);
    }
    auto inv = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(squares) / 64.f + eps));
    for (auto &x : v)
        x = _mm512_mul_ps(x, inv);
}

tensor modulated_norm64(graph &f, tensor x, tensor scale, tensor shift, tensor gain, tensor bias) {
    auto run = [](tensor out, int id, int nth, void *) {
        auto row = [&](int src, int64_t i) {
            auto *v = out->src[src];
            return static_cast<const float *>(v->data) + i * (v->nb[1] / sizeof(float));
        };
        const int64_t rows = out->ne[1];
        for (int64_t i = id * rows / nth; i < (id + 1) * rows / nth; ++i) {
            __m512 v[4];
            for (int j = 0; j < 4; ++j)
                v[j] = _mm512_loadu_ps(row(0, i) + 16 * j);
            normalize64(v, 1.e-6f);
            for (int j = 0; j < 4; ++j) {
                auto s = _mm512_add_ps(_mm512_loadu_ps(row(1, i) + 16 * j), _mm512_set1_ps(1.f));
                v[j] = _mm512_fmadd_ps(v[j], s, _mm512_loadu_ps(row(2, i) + 16 * j));
            }
            normalize64(v, 1.e-5f);
            for (int j = 0; j < 4; ++j) {
                auto y = _mm512_fmadd_ps(v[j], _mm512_loadu_ps(row(3, 0) + 16 * j),
                                         _mm512_loadu_ps(row(4, 0) + 16 * j));
                _mm512_storeu_ps(static_cast<float *>(out->data) + 64 * i + 16 * j, y);
            }
        }
    };
    tensor inputs[] = {x, scale, shift, gain, bias};
    return ggml_custom_4d(f.g, GGML_TYPE_F32, 64, x->ne[1], 1, 1, inputs, 5, run, GGML_N_TASKS_MAX,
                          nullptr);
}
} // namespace jepa
