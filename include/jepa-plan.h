#ifndef JEPA_PLAN_H
#define JEPA_PLAN_H

#include "jepa.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int jepa_plan_method;

enum { JEPA_PLAN_CEM = 0, JEPA_PLAN_MPPI = 1 };

typedef struct {
    jepa_plan_method method; // JEPA_PLAN_CEM or JEPA_PLAN_MPPI
    uint32_t horizon;        // K >= 1
    uint32_t samples;        // S >= 1
    uint32_t iterations;     // >= 1
    uint32_t elites;         // CEM only: 1 <= elites <= samples
    float init_std;          // > 0, initial sampling std in normalized action space
    float min_std;           // 0 <= min_std <= init_std, std floor
    float momentum;          // 0 <= momentum < 1, EMA smoothing of mean and std
    float temperature;       // MPPI only: > 0, Boltzmann softmax temperature
    float action_min;        // clamp bounds; both 0 disables clamping, else action_min < action_max
    float action_max;
    uint64_t seed; // deterministic PRNG seed
} jepa_plan_params;

// Error text is local to the calling thread. Empty string after a successful call.
const char *jepa_plan_error(void);
jepa_plan_params jepa_plan_default_params(void);

// [H,D], [H-1,A], [D] -> [K,A]. Plans normalized actions minimizing jepa_score.
// Returns 0 on success. No exceptions cross the C ABI.
int jepa_plan(jepa_context *ctx, jepa_input states, jepa_input past, jepa_input goal,
              const jepa_plan_params *params, jepa_output actions);

#ifdef __cplusplus
}
#endif
#endif
