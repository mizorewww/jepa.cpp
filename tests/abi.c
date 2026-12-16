// C11 regression guard for ABI v1 published in include/jepa.h and include/jepa-plan.h.

#include "jepa-plan.h"
#include "jepa.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define ABI_MAX2(a, b) (((a) > (b)) ? (a) : (b))
#define ABI_ALIGN_UP(off, align)                                                                   \
    ((((size_t)(off) + (size_t)(align) - (size_t)1) / (size_t)(align)) * (size_t)(align))

#define ABI_FIELD_FIRST(S, field, T)                                                               \
    _Static_assert(_Generic(((S *)0)->field, T: 1, default: 0),                                    \
                   #S "." #field " must have type " #T);                                           \
    _Static_assert(offsetof(S, field) == (size_t)0, #S "." #field " must start at offset 0")

#define ABI_FIELD_NEXT(S, prev, field, T)                                                          \
    _Static_assert(_Generic(((S *)0)->field, T: 1, default: 0),                                    \
                   #S "." #field " must have type " #T);                                           \
    _Static_assert(offsetof(S, field) ==                                                           \
                       ABI_ALIGN_UP(offsetof(S, prev) + sizeof(((S *)0)->prev), _Alignof(T)),      \
                   #S "." #field " offset mismatch")

#define ABI_STRUCT_END(S, last, align)                                                             \
    _Static_assert(_Alignof(S) == (align), #S " alignment mismatch");                              \
    _Static_assert(sizeof(S) == ABI_ALIGN_UP(offsetof(S, last) + sizeof(((S *)0)->last), (align)), \
                   #S " size mismatch")

// Constants and scalar/opaque typedefs.
_Static_assert(JEPA_ABI_VERSION == 1u, "JEPA_ABI_VERSION must be 1");
_Static_assert(JEPA_COST_SQUARED_L2 == 0, "JEPA_COST_SQUARED_L2 must be 0");
_Static_assert(JEPA_COST_MEAN_L1 == 1, "JEPA_COST_MEAN_L1 must be 1");
_Static_assert(JEPA_PLAN_CEM == 0, "JEPA_PLAN_CEM must be 0");
_Static_assert(JEPA_PLAN_MPPI == 1, "JEPA_PLAN_MPPI must be 1");

_Static_assert(_Generic((jepa_model *)0, struct jepa_model *: 1, default: 0),
               "jepa_model must alias struct jepa_model");
_Static_assert(_Generic((jepa_context *)0, struct jepa_context *: 1, default: 0),
               "jepa_context must alias struct jepa_context");
_Static_assert(_Generic((jepa_plan_method)0, int: 1, default: 0), "jepa_plan_method must be int");

// jepa_config layout.
ABI_FIELD_FIRST(jepa_config, image_size, uint32_t);
ABI_FIELD_NEXT(jepa_config, image_size, patch_size, uint32_t);
ABI_FIELD_NEXT(jepa_config, patch_size, dim, uint32_t);
ABI_FIELD_NEXT(jepa_config, dim, depth, uint32_t);
ABI_FIELD_NEXT(jepa_config, depth, heads, uint32_t);
ABI_FIELD_NEXT(jepa_config, heads, cls, uint32_t);
ABI_FIELD_NEXT(jepa_config, cls, action_dim, uint32_t);
ABI_FIELD_NEXT(jepa_config, action_dim, history, uint32_t);
ABI_FIELD_NEXT(jepa_config, history, pred_depth, uint32_t);
ABI_FIELD_NEXT(jepa_config, pred_depth, pred_heads, uint32_t);
ABI_STRUCT_END(jepa_config, pred_heads, _Alignof(uint32_t));
_Static_assert(sizeof(jepa_config) == (size_t)10 * sizeof(uint32_t),
               "jepa_config size must be 10 * sizeof(uint32_t)");

// jepa_input layout.
ABI_FIELD_FIRST(jepa_input, data, const float *);
ABI_FIELD_NEXT(jepa_input, data, size, size_t);
ABI_STRUCT_END(jepa_input, size, ABI_MAX2(_Alignof(const float *), _Alignof(size_t)));

// jepa_output layout.
ABI_FIELD_FIRST(jepa_output, data, float *);
ABI_FIELD_NEXT(jepa_output, data, size, size_t);
ABI_STRUCT_END(jepa_output, size, ABI_MAX2(_Alignof(float *), _Alignof(size_t)));

// jepa_hierarchy layout.
ABI_FIELD_FIRST(jepa_hierarchy, level, uint32_t);
ABI_FIELD_NEXT(jepa_hierarchy, level, lower_dim, uint32_t);
ABI_FIELD_NEXT(jepa_hierarchy, lower_dim, stride, uint32_t);
ABI_FIELD_NEXT(jepa_hierarchy, stride, window, uint32_t);
ABI_STRUCT_END(jepa_hierarchy, window, _Alignof(uint32_t));
_Static_assert(sizeof(jepa_hierarchy) == (size_t)4 * sizeof(uint32_t),
               "jepa_hierarchy size must be 4 * sizeof(uint32_t)");

// jepa_plan_params layout.
ABI_FIELD_FIRST(jepa_plan_params, method, jepa_plan_method);
ABI_FIELD_NEXT(jepa_plan_params, method, horizon, uint32_t);
ABI_FIELD_NEXT(jepa_plan_params, horizon, samples, uint32_t);
ABI_FIELD_NEXT(jepa_plan_params, samples, iterations, uint32_t);
ABI_FIELD_NEXT(jepa_plan_params, iterations, elites, uint32_t);
ABI_FIELD_NEXT(jepa_plan_params, elites, init_std, float);
ABI_FIELD_NEXT(jepa_plan_params, init_std, min_std, float);
ABI_FIELD_NEXT(jepa_plan_params, min_std, momentum, float);
ABI_FIELD_NEXT(jepa_plan_params, momentum, temperature, float);
ABI_FIELD_NEXT(jepa_plan_params, temperature, action_min, float);
ABI_FIELD_NEXT(jepa_plan_params, action_min, action_max, float);
ABI_FIELD_NEXT(jepa_plan_params, action_max, seed, uint64_t);
ABI_STRUCT_END(jepa_plan_params, seed,
               ABI_MAX2(ABI_MAX2(_Alignof(jepa_plan_method), _Alignof(uint32_t)),
                        ABI_MAX2(_Alignof(float), _Alignof(uint64_t))));

// Public function signatures across include/jepa.h and include/jepa-plan.h.
#define ABI_FUNCTIONS(X)                                                                           \
    X(jepa_abi_version, uint32_t, void)                                                            \
    X(jepa_error, const char *, void)                                                              \
    X(jepa_model_load, int, const char *, jepa_model **)                                           \
    X(jepa_model_free, void, jepa_model *)                                                         \
    X(jepa_model_config, jepa_config, const jepa_model *)                                          \
    X(jepa_model_frames, uint32_t, const jepa_model *)                                             \
    X(jepa_model_tokens, uint32_t, const jepa_model *)                                             \
    X(jepa_model_cost, int, const jepa_model *)                                                    \
    X(jepa_context_create, int, const jepa_model *, const char *, int, jepa_context **)            \
    X(jepa_context_free, void, jepa_context *)                                                     \
    X(jepa_encode, int, jepa_context *, jepa_input, jepa_output)                                   \
    X(jepa_model_hierarchy, jepa_hierarchy, const jepa_model *)                                    \
    X(jepa_embed_actions, int, jepa_context *, jepa_input, jepa_output)                            \
    X(jepa_compress_states, int, jepa_context *, jepa_input, jepa_output)                          \
    X(jepa_compress_actions, int, jepa_context *, jepa_input, jepa_output)                         \
    X(jepa_rollout, int, jepa_context *, jepa_input, jepa_input, jepa_output)                      \
    X(jepa_score, int, jepa_context *, jepa_input, jepa_input, jepa_input, jepa_input,             \
      jepa_output)                                                                                 \
    X(jepa_plan_error, const char *, void)                                                         \
    X(jepa_plan_default_params, jepa_plan_params, void)                                            \
    X(jepa_plan, int, jepa_context *, jepa_input, jepa_input, jepa_input,                          \
      const jepa_plan_params *, jepa_output)

#define ABI_ASSERT_FN(name, ret, ...)                                                              \
    _Static_assert(_Generic(&(name), ret (*)(__VA_ARGS__): 1, default: 0),                         \
                   "ABI signature mismatch: " #name);
ABI_FUNCTIONS(ABI_ASSERT_FN)
#undef ABI_ASSERT_FN

typedef struct {
#define ABI_FN_FIELD(name, ret, ...) ret (*fn_##name)(__VA_ARGS__);
    ABI_FUNCTIONS(ABI_FN_FIELD)
#undef ABI_FN_FIELD
} abi_v1_symbols;

int main(void) {
#define ABI_FN_INIT(name, ret, ...) .fn_##name = &(name),
    const abi_v1_symbols symbols = {ABI_FUNCTIONS(ABI_FN_INIT)};
#undef ABI_FN_INIT

    const abi_v1_symbols *const volatile linked = &symbols;

#define ABI_FN_NONNULL(name, ret, ...)                                                             \
    if (linked->fn_##name == NULL) {                                                               \
        fprintf(stderr, "ABI symbol missing: %s\n", #name);                                        \
        return 1;                                                                                  \
    }
    ABI_FUNCTIONS(ABI_FN_NONNULL)
#undef ABI_FN_NONNULL

    const uint32_t runtime_version = jepa_abi_version();
    if (runtime_version != JEPA_ABI_VERSION) {
        fprintf(stderr, "ABI version mismatch: header=%" PRIu32 " runtime=%" PRIu32 "\n",
                (uint32_t)JEPA_ABI_VERSION, runtime_version);
        return 1;
    }

    return 0;
}
