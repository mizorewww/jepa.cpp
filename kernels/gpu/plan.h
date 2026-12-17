#pragma once

#include "../common/score.h"
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define JEPA_PLAN_FN __device__ inline
#else
#define JEPA_PLAN_FN inline
#endif

namespace jepa::kernels::planning {
// Fixed S64 K8 A2. Stats are [mean(16), stddev(16)] and draws are iteration-major.
// Compute every candidate on device unless replaying the host Gaussian stream.
JEPA_PLAN_FN uint32_t scramble(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
JEPA_PLAN_FN float uniform(plan_config p, unsigned i) {
    uint32_t bits = scramble(((i + 2048u * p.iteration) ^ p.seed_lo) + scramble(p.seed_hi));
    return (float(bits >> 9) + .5f) / 8388608.f;
}
JEPA_PLAN_FN float clamp_action(plan_config p, float x) {
    if (!(p.lo < p.hi))
        return x;
    return x < p.lo ? p.lo : x > p.hi ? p.hi : x;
}
JEPA_PLAN_FN float draw(plan_config p, unsigned i, const float *stats, const float *noise) {
    const float z = p.replay ? noise[p.iteration * 1024 + i]
                             : sqrtf(-2.f * logf(uniform(p, 2 * i))) *
                                   cosf(6.28318530718f * uniform(p, 2 * i + 1));
    const float mean = p.iteration ? stats[i % 16] : p.mean;
    const float sigma = p.iteration ? stats[i % 16 + 16] : p.sigma;
    return clamp_action(p, mean + sigma * z);
}
// Stable lexicographic rank avoids a separate sort for the small population.
JEPA_PLAN_FN float weight(plan_config p, unsigned lane, const float *costs) {
    const float cost = costs[lane];
    unsigned rank = 0;
    float best = cost;
    for (unsigned i = 0; i < 64; ++i) {
        const float c = costs[i];
        if (!(fabsf(c) < INFINITY))
            return NAN;
        if (c < cost || (c == cost && i < lane))
            ++rank;
        best = fminf(best, c);
    }
    return p.elites ? float(rank < p.elites) : expf((best - cost) / p.temperature);
}
// One thread owns both stats for a single action coordinate. All weights must
// be visible before the first read. The update never aliases the candidate array.
JEPA_PLAN_FN void update(plan_config p, unsigned dim, const float *candidates, const float *weights,
                         float *stats) {
    float sum = 0, center = 0;
    for (unsigned i = 0; i < 64; ++i) {
        sum += weights[i];
        center += weights[i] * candidates[i * 16 + dim];
    }
    center /= sum;
    float variance = 0, concentration = 0;
    for (unsigned i = 0; i < 64; ++i) {
        const float w = weights[i] / sum, d = candidates[i * 16 + dim] - center;
        variance += w * d * d;
        concentration += w * w;
    }
    const float old = p.iteration ? stats[dim] : p.mean;
    const float sigma = p.iteration ? stats[dim + 16] : p.sigma;
    if (p.elites > 1)
        variance *= float(p.elites) / float(p.elites - 1);
    if (!p.elites)
        variance += concentration * sigma * sigma;
    const float mu = p.momentum * old + (1.f - p.momentum) * center;
    const float sd = p.momentum * sigma + (1.f - p.momentum) * sqrtf(variance);
    const bool ok = fabsf(mu) < INFINITY && fabsf(sd) < INFINITY;
    stats[dim] = ok ? clamp_action(p, mu) : NAN;
    stats[dim + 16] = ok ? fmaxf(p.floor_std, sd) : NAN;
}
} // namespace jepa::kernels::planning
#undef JEPA_PLAN_FN
