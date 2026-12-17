#include "jepa-plan.h"
#if defined(JEPA_METAL_SCORE) || defined(JEPA_GPU_SCORE)
#include "graph.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <vector>

namespace {

thread_local const char *g_plan_error = "";

int fail(const char *msg, int code = -1) noexcept {
    g_plan_error = msg ? msg : "jepa_plan: error";
    return code != 0 ? code : -1;
}

bool mul_overflow(size_t a, size_t b, size_t *out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

bool buffers_overlap(const float *a, size_t na, const float *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) {
        return false;
    }
    std::less<const float *> lt;
    return lt(a, b + nb) && lt(b, a + na);
}

bool all_finite(const float *data, size_t size) noexcept {
    for (size_t i = 0; i < size; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

int plan_impl(jepa_context *ctx, jepa_input states, jepa_input past, jepa_input goal,
              const jepa_plan_params *params, jepa_output actions) {
    g_plan_error = "";

    if (!ctx) {
        return fail("jepa_plan: ctx is null");
    }
    if (!params) {
        return fail("jepa_plan: params is null");
    }

    const jepa_plan_params p = *params;
    if (p.method != JEPA_PLAN_CEM && p.method != JEPA_PLAN_MPPI) {
        return fail("jepa_plan: invalid planning method");
    }
    if (p.horizon == 0) {
        return fail("jepa_plan: horizon must be positive");
    }
    if (p.samples == 0) {
        return fail("jepa_plan: samples must be positive");
    }
    if (p.iterations == 0) {
        return fail("jepa_plan: iterations must be positive");
    }
    if (!std::isfinite(p.init_std) || p.init_std <= 0.0f) {
        return fail("jepa_plan: init_std must be finite and positive");
    }
    if (!std::isfinite(p.min_std) || p.min_std < 0.0f || p.min_std > p.init_std) {
        return fail("jepa_plan: min_std must be finite and in [0, init_std]");
    }
    if (!std::isfinite(p.momentum) || p.momentum < 0.0f || p.momentum >= 1.0f) {
        return fail("jepa_plan: momentum must be finite and in [0, 1)");
    }
    if (!std::isfinite(p.action_min) || !std::isfinite(p.action_max)) {
        return fail("jepa_plan: action bounds must be finite");
    }
    const bool clamp_actions = (p.action_min != 0.0f || p.action_max != 0.0f);
    if (clamp_actions && !(p.action_min < p.action_max)) {
        return fail("jepa_plan: action_min must be less than action_max");
    }
    if (p.method == JEPA_PLAN_CEM) {
        if (p.elites == 0 || p.elites > p.samples) {
            return fail("jepa_plan: elites must be in [1, samples]");
        }
    } else {
        if (!std::isfinite(p.temperature) || p.temperature <= 0.0f) {
            return fail("jepa_plan: temperature must be finite and positive");
        }
    }

    if (!goal.data || goal.size == 0) {
        return fail("jepa_plan: goal buffer is empty");
    }
    if (!states.data || states.size == 0) {
        return fail("jepa_plan: states buffer is empty");
    }
    if (!actions.data || actions.size == 0) {
        return fail("jepa_plan: actions buffer is empty");
    }

    const size_t dim = goal.size;
    if (states.size % dim != 0) {
        return fail("jepa_plan: states size must be a multiple of goal size");
    }
    const size_t history = states.size / dim;

    const size_t horizon = static_cast<size_t>(p.horizon);
    if (actions.size % horizon != 0) {
        return fail("jepa_plan: actions size must be a multiple of horizon");
    }
    const size_t action_dim = actions.size / horizon;

    size_t expected_past = 0;
    if (mul_overflow(history - 1, action_dim, &expected_past) || past.size != expected_past) {
        return fail("jepa_plan: past size does not match (history - 1) * action_dim");
    }
    if (expected_past > 0 && !past.data) {
        return fail("jepa_plan: past data is null");
    }

    if (buffers_overlap(actions.data, actions.size, states.data, states.size) ||
        buffers_overlap(actions.data, actions.size, past.data, past.size) ||
        buffers_overlap(actions.data, actions.size, goal.data, goal.size)) {
        return fail("jepa_plan: actions aliases an input buffer");
    }

    if (!all_finite(states.data, states.size)) {
        return fail("jepa_plan: states contains non-finite values");
    }
    if (!all_finite(past.data, past.size)) {
        return fail("jepa_plan: past contains non-finite values");
    }
    if (!all_finite(goal.data, goal.size)) {
        return fail("jepa_plan: goal contains non-finite values");
    }

    const size_t n = actions.size;
    const size_t samples = static_cast<size_t>(p.samples);
    if (samples > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        return fail("jepa_plan: samples exceeds platform index limit");
    }

    size_t cand_elems = 0;
    size_t cand_bytes = 0;
    if (mul_overflow(samples, n, &cand_elems) ||
        mul_overflow(cand_elems, sizeof(float), &cand_bytes)) {
        return fail("jepa_plan: candidate buffer size overflow");
    }
    (void)cand_bytes;

    double init_mean = 0.0;
    if (clamp_actions && !(p.action_min < 0.0f && 0.0f < p.action_max)) {
        init_mean = static_cast<double>(p.action_min) +
                    0.5 * (static_cast<double>(p.action_max) - static_cast<double>(p.action_min));
    }

#if defined(JEPA_METAL_SCORE) || defined(JEPA_GPU_SCORE)
    if (ctx->device_plan) {
        if (dim != 64 || history != 3 || action_dim != 2 || p.horizon != 8 || p.samples != 64 ||
            p.iterations > 32)
            return fail("jepa_plan: unsupported resident device, shape or iteration count");
        jepa::kernels::plan_config config{0,
                                          p.method == JEPA_PLAN_CEM ? p.elites : 0,
                                          uint32_t(p.seed),
                                          uint32_t(p.seed >> 32),
                                          float(init_mean),
                                          p.init_std,
                                          p.min_std,
                                          p.momentum,
                                          p.temperature,
                                          p.action_min,
                                          p.action_max,
                                          uint32_t(ctx->replay_noise)};
        float result[16];
        auto &scorer = jepa::runtime::specialized(*ctx, history, p.samples, p.horizon);
        if (!scorer.plan(states.data, past.data, goal.data, config, p.iterations, result))
            return fail("jepa_plan: resident planning unavailable");
        if (!all_finite(result, 16))
            return fail("jepa_plan: invalid device result");
        std::copy_n(result, 16, actions.data);
        return 0;
    }
#endif
    std::vector<double> mu(n, init_mean);
    std::vector<double> sigma(n, static_cast<double>(p.init_std));
    std::vector<double> new_mean(n, 0.0);
    std::vector<double> new_var(n, 0.0);
    std::vector<float> candidates(cand_elems);
    std::vector<float> costs(samples);
    std::vector<uint32_t> idx(samples);
    std::vector<double> weights(samples);
    std::iota(idx.begin(), idx.end(), 0u);

    const jepa_input past_arg{expected_past > 0 ? past.data : nullptr, expected_past};
    const double mom = static_cast<double>(p.momentum);
    const double keep = 1.0 - mom;
    const double min_std = static_cast<double>(p.min_std);
    const double lo = static_cast<double>(p.action_min);
    const double hi = static_cast<double>(p.action_max);

    std::mt19937_64 rng(p.seed);
    std::normal_distribution<double> normal;

    for (uint32_t iter = 0; iter < p.iterations; ++iter) {
        for (size_t s = 0; s < samples; ++s) {
            float *row = candidates.data() + s * n;
            for (size_t j = 0; j < n; ++j) {
                double val = mu[j] + sigma[j] * normal(rng);
                if (clamp_actions) {
                    val = std::clamp(val, lo, hi);
                }
                float fval = static_cast<float>(val);
                if (!std::isfinite(fval)) {
                    return fail("jepa_plan: non-finite candidate action");
                }
                row[j] = fval;
            }
        }

        const int rc =
            jepa_score(ctx, states, past_arg, jepa_input{candidates.data(), candidates.size()},
                       goal, jepa_output{costs.data(), costs.size()});
        if (rc != 0) {
            return fail("jepa_plan: jepa_score failed", rc);
        }
        if (!all_finite(costs.data(), costs.size())) {
            return fail("jepa_plan: jepa_score returned non-finite cost");
        }

        std::fill(new_mean.begin(), new_mean.end(), 0.0);
        std::fill(new_var.begin(), new_var.end(), 0.0);

        const bool cem = p.method == JEPA_PLAN_CEM;
        const size_t selected = cem ? p.elites : samples;
        if (cem) {
            std::partial_sort(idx.begin(), idx.begin() + selected, idx.end(),
                              [&](uint32_t a, uint32_t b) {
                                  return costs[a] == costs[b] ? a < b : costs[a] < costs[b];
                              });
            std::fill_n(weights.begin(), selected, 1.0 / selected);
        } else {
            const double best = *std::min_element(costs.begin(), costs.end());
            double total = 0;
            for (size_t s = 0; s < samples; ++s) {
                weights[s] = std::exp((best - costs[s]) / p.temperature);
                total += weights[s];
            }
            for (auto &w : weights)
                w /= total;
        }
        for (size_t s = 0; s < selected; ++s) {
            const auto *row = candidates.data() + idx[s] * n;
            for (size_t j = 0; j < n; ++j)
                new_mean[j] += weights[s] * row[j];
        }
        for (size_t s = 0; s < selected; ++s) {
            const auto *row = candidates.data() + idx[s] * n;
            for (size_t j = 0; j < n; ++j) {
                const double diff = row[j] - new_mean[j];
                new_var[j] += weights[s] * diff * diff;
            }
        }
        if (cem && selected > 1) {
            for (auto &v : new_var)
                v *= double(selected) / (selected - 1);
        } else if (!cem) {
            // Retain exploration when a few trajectories dominate the MPPI weights.
            const double concentration =
                std::inner_product(weights.begin(), weights.end(), weights.begin(), 0.0);
            for (size_t j = 0; j < n; ++j)
                new_var[j] += concentration * sigma[j] * sigma[j];
        }

        for (size_t j = 0; j < n; ++j) {
            mu[j] = mom * mu[j] + keep * new_mean[j];
            if (clamp_actions) {
                mu[j] = std::clamp(mu[j], lo, hi);
            }
            const double new_std = std::sqrt(std::max(0.0, new_var[j]));
            sigma[j] = std::max(min_std, mom * sigma[j] + keep * new_std);
        }
    }

    for (size_t j = 0; j < n; ++j) {
        float v = static_cast<float>(mu[j]);
        if (clamp_actions) {
            v = std::clamp(v, p.action_min, p.action_max);
        }
        if (!std::isfinite(v)) {
            return fail("jepa_plan: non-finite planned action");
        }
        candidates[j] = v;
    }
    std::copy_n(candidates.data(), n, actions.data);
    return 0;
}

} // namespace

extern "C" {

const char *jepa_plan_error(void) {
    return g_plan_error;
}

jepa_plan_params jepa_plan_default_params(void) {
    jepa_plan_params p{};
    p.method = JEPA_PLAN_CEM;
    p.horizon = 1;
    p.samples = 128;
    p.iterations = 6;
    p.elites = 16;
    p.init_std = 1.0f;
    p.min_std = 0.01f;
    p.momentum = 0.1f;
    p.temperature = 0.1f;
    p.action_min = 0.0f;
    p.action_max = 0.0f;
    p.seed = 0;
    return p;
}

int jepa_plan(jepa_context *ctx, jepa_input states, jepa_input past, jepa_input goal,
              const jepa_plan_params *params, jepa_output actions) {
    try {
        return plan_impl(ctx, states, past, goal, params, actions);
    } catch (const std::bad_alloc &) {
        return fail("jepa_plan: out of memory");
    } catch (const std::exception &) {
        return fail("jepa_plan: internal error");
    } catch (...) {
        return fail("jepa_plan: unknown error");
    }
}

} // extern "C"
