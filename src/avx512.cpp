#include "avx512.h"
#include "dispatch.h"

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
} // namespace jepa
