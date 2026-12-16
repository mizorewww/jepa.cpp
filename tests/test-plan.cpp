#include "jepa-plan.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

struct jepa_context {
    size_t dim = 0;
    size_t action_dim = 0;
    size_t horizon = 0;
    size_t history = 0;

    // Linear latent transition: z_final = base(states, past) + M * u, M is [D, K*A].
    std::vector<float> M;

    bool check_bounds = false;
    float bound_min = 0.0f;
    float bound_max = 0.0f;
    int fail_code = 0;
    bool return_nan = false;
    bool return_inf = false;
    bool throw_exception = false;

    size_t calls = 0;
    size_t total_candidates = 0;
    bool bad_call = false;
};

namespace {

int g_failures = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<double> compute_base(const jepa_context &ctx, jepa_input states, jepa_input past) {
    std::vector<double> base(ctx.dim, 0.0);
    for (size_t d = 0; d < ctx.dim; ++d) {
        double b = static_cast<double>(states.data[(ctx.history - 1) * ctx.dim + d]);
        for (size_t h = 0; h + 1 < ctx.history; ++h) {
            b += 0.25 * static_cast<double>(h + 1) *
                 static_cast<double>(past.data[h * ctx.action_dim + (d % ctx.action_dim)]);
        }
        base[d] = b;
    }
    return base;
}

float eval_cost(const jepa_context &ctx, jepa_input states, jepa_input past,
                const std::vector<float> &u, jepa_input goal) {
    const size_t n = ctx.horizon * ctx.action_dim;
    const std::vector<double> base = compute_base(ctx, states, past);
    double cost = 0.0;
    for (size_t d = 0; d < ctx.dim; ++d) {
        double pred = base[d];
        const float *row = ctx.M.data() + d * n;
        for (size_t j = 0; j < n; ++j) {
            pred += static_cast<double>(row[j]) * static_cast<double>(u[j]);
        }
        const double diff = pred - static_cast<double>(goal.data[d]);
        cost += diff * diff;
    }
    return static_cast<float>(cost);
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > worst) {
            worst = d;
        }
    }
    return worst;
}

} // namespace

extern "C" int jepa_score(jepa_context *ctx, jepa_input states, jepa_input past,
                          jepa_input candidates, jepa_input goal, jepa_output costs) {
    if (!ctx) {
        return -10;
    }
    ++ctx->calls;

    const size_t n = ctx->horizon * ctx->action_dim;
    const bool valid_shapes = goal.data != nullptr && goal.size == ctx->dim &&
                              states.data != nullptr && states.size == ctx->history * ctx->dim &&
                              ((ctx->history == 1 && past.size == 0) ||
                               (ctx->history > 1 && past.data != nullptr &&
                                past.size == (ctx->history - 1) * ctx->action_dim)) &&
                              costs.data != nullptr && costs.size > 0 &&
                              candidates.data != nullptr && candidates.size == costs.size * n &&
                              ctx->M.size() == ctx->dim * n;

    if (!valid_shapes) {
        ctx->bad_call = true;
        return -11;
    }
#if defined(__cpp_exceptions)
    if (ctx->throw_exception) {
        throw std::runtime_error("stub jepa_score exception");
    }
#endif
    if (ctx->fail_code != 0) {
        return ctx->fail_code;
    }

    const std::vector<double> base = compute_base(*ctx, states, past);
    const size_t s_count = costs.size;
    ctx->total_candidates += s_count;

    for (size_t s = 0; s < s_count; ++s) {
        const float *u = candidates.data + s * n;
        if (ctx->check_bounds) {
            for (size_t j = 0; j < n; ++j) {
                if (u[j] < ctx->bound_min || u[j] > ctx->bound_max) {
                    ctx->bad_call = true;
                    return -12;
                }
            }
        }
        double cost = 0.0;
        for (size_t d = 0; d < ctx->dim; ++d) {
            double pred = base[d];
            const float *row = ctx->M.data() + d * n;
            for (size_t j = 0; j < n; ++j) {
                pred += static_cast<double>(row[j]) * static_cast<double>(u[j]);
            }
            const double diff = pred - static_cast<double>(goal.data[d]);
            cost += diff * diff;
        }
        costs.data[s] = static_cast<float>(cost);
    }

    if (ctx->return_nan) {
        costs.data[s_count / 2] = std::numeric_limits<float>::quiet_NaN();
    }
    if (ctx->return_inf) {
        costs.data[0] = std::numeric_limits<float>::infinity();
    }
    return 0;
}

namespace {

void test_diagonal_quadratic_history() {
    jepa_context ctx;
    ctx.dim = 7;
    ctx.action_dim = 2;
    ctx.horizon = 3;
    ctx.history = 3;
    const size_t n = ctx.horizon * ctx.action_dim; // 6

    const float gains[6] = {1.0f, 1.4f, 0.8f, 1.2f, 0.9f, 1.5f};
    ctx.M.assign(ctx.dim * n, 0.0f);
    for (size_t j = 0; j < n; ++j) {
        ctx.M[j * n + j] = gains[j];
    }

    std::vector<float> states(ctx.history * ctx.dim);
    for (size_t i = 0; i < states.size(); ++i) {
        states[i] = 0.1f * static_cast<float>(i) - 0.5f;
    }
    std::vector<float> past = {0.4f, -0.6f, -0.2f, 0.8f};
    const std::vector<float> u_star = {0.7f, -0.9f, 1.2f, -0.5f, 0.4f, -1.1f};

    const jepa_input states_in{states.data(), states.size()};
    const jepa_input past_in{past.data(), past.size()};
    const std::vector<double> base = compute_base(ctx, states_in, past_in);

    const float floor_offset = 2.5f;
    const float min_cost = floor_offset * floor_offset; // 6.25
    std::vector<float> goal(ctx.dim);
    for (size_t j = 0; j < n; ++j) {
        goal[j] = static_cast<float>(base[j] + static_cast<double>(gains[j]) *
                                                   static_cast<double>(u_star[j]));
    }
    goal[6] = static_cast<float>(base[6] + static_cast<double>(floor_offset));
    const jepa_input goal_in{goal.data(), goal.size()};

    const jepa_plan_method methods[2] = {JEPA_PLAN_CEM, JEPA_PLAN_MPPI};
    for (int m = 0; m < 2; ++m) {
        ctx.calls = 0;
        ctx.total_candidates = 0;
        ctx.bad_call = false;

        jepa_plan_params p = jepa_plan_default_params();
        p.method = methods[m];
        p.horizon = 3;
        p.samples = 256;
        p.iterations = 14;
        p.elites = 32;
        p.init_std = 1.0f;
        p.min_std = 0.005f;
        p.momentum = 0.1f;
        p.temperature = 0.1f;
        p.seed = 42;

        std::vector<float> planned(n, 0.0f);
        const int rc = jepa_plan(&ctx, states_in, past_in, goal_in, &p,
                                 jepa_output{planned.data(), planned.size()});
        CHECK(rc == 0);
        CHECK(!ctx.bad_call);
        CHECK(ctx.calls == p.iterations);
        CHECK(ctx.total_candidates ==
              static_cast<size_t>(p.iterations) * static_cast<size_t>(p.samples));
        CHECK(std::strcmp(jepa_plan_error(), "") == 0);
        CHECK(max_abs_diff(planned, u_star) < 0.08f);
        CHECK(std::fabs(eval_cost(ctx, states_in, past_in, planned, goal_in) - min_cost) < 0.02f);

        // Shifting past[0] by +1.0 shifts base[even] by +0.25, so exact u_star[even] shifts by
        // -0.25 / gains[even] and the irreducible offset on dim 6 shifts from 2.5 to 2.25.
        std::vector<float> past_shifted = past;
        past_shifted[0] += 1.0f;
        std::vector<float> u_star_shifted = u_star;
        for (size_t j = 0; j < n; j += 2) {
            u_star_shifted[j] -= 0.25f / gains[j];
        }
        const float min_cost_shifted = (floor_offset - 0.25f) * (floor_offset - 0.25f);
        const jepa_input past_shifted_in{past_shifted.data(), past_shifted.size()};
        std::vector<float> planned_shifted(n, 0.0f);
        const int rc2 = jepa_plan(&ctx, states_in, past_shifted_in, goal_in, &p,
                                  jepa_output{planned_shifted.data(), planned_shifted.size()});
        CHECK(rc2 == 0);
        CHECK(max_abs_diff(planned_shifted, u_star_shifted) < 0.08f);
        CHECK(std::fabs(eval_cost(ctx, states_in, past_shifted_in, planned_shifted, goal_in) -
                        min_cost_shifted) < 0.02f);
    }
}

void test_coupled_quadratic_h1() {
    jepa_context ctx;
    ctx.dim = 4;
    ctx.action_dim = 2;
    ctx.horizon = 2;
    ctx.history = 1;
    const size_t n = 4;

    // Non-diagonal invertible matrix (det = 0.9625) coupling action dims and horizon steps.
    ctx.M = {1.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f,
             0.0f, 0.0f, 1.0f, 0.5f, 0.3f, 0.0f, 0.0f, 1.0f};

    const std::vector<float> states = {0.5f, -0.3f, 0.2f, 0.1f};
    const std::vector<float> u_star = {0.8f, -1.0f, 0.6f, -0.7f};
    const jepa_input states_in{states.data(), states.size()};
    const jepa_input past_in{nullptr, 0};

    std::vector<float> goal(ctx.dim, 0.0f);
    for (size_t d = 0; d < ctx.dim; ++d) {
        double g = static_cast<double>(states[d]);
        for (size_t j = 0; j < n; ++j) {
            g += static_cast<double>(ctx.M[d * n + j]) * static_cast<double>(u_star[j]);
        }
        goal[d] = static_cast<float>(g);
    }
    const jepa_input goal_in{goal.data(), goal.size()};

    const jepa_plan_method methods[2] = {JEPA_PLAN_CEM, JEPA_PLAN_MPPI};
    for (int m = 0; m < 2; ++m) {
        ctx.bad_call = false;
        jepa_plan_params p = jepa_plan_default_params();
        p.method = methods[m];
        p.horizon = 2;
        p.samples = 256;
        p.iterations = 16;
        p.elites = 32;
        p.init_std = 1.0f;
        p.min_std = 0.005f;
        p.momentum = 0.1f;
        p.temperature = 0.1f;
        p.seed = 7;

        std::vector<float> planned(n, 0.0f);
        const int rc = jepa_plan(&ctx, states_in, past_in, goal_in, &p,
                                 jepa_output{planned.data(), planned.size()});
        CHECK(rc == 0);
        CHECK(!ctx.bad_call);
        CHECK(max_abs_diff(planned, u_star) < 0.08f);
        CHECK(eval_cost(ctx, states_in, past_in, planned, goal_in) < 0.02f);
    }
}

void test_clamped_quadratic() {
    // Part A: symmetric bounds [-1, 1] with active boundary constraints.
    {
        jepa_context ctx;
        ctx.dim = 4;
        ctx.action_dim = 2;
        ctx.horizon = 2;
        ctx.history = 1;
        ctx.M = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        ctx.check_bounds = true;
        ctx.bound_min = -1.0f;
        ctx.bound_max = 1.0f;

        const std::vector<float> states = {0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> goal = {2.2f, -2.5f, 0.35f, -0.6f};
        const std::vector<float> u_star = {1.0f, -1.0f, 0.35f, -0.6f};

        const jepa_plan_method methods[2] = {JEPA_PLAN_CEM, JEPA_PLAN_MPPI};
        for (int m = 0; m < 2; ++m) {
            ctx.bad_call = false;
            jepa_plan_params p = jepa_plan_default_params();
            p.method = methods[m];
            p.horizon = 2;
            p.samples = 256;
            p.iterations = 16;
            p.elites = 32;
            p.init_std = 1.0f;
            p.min_std = 0.005f;
            p.momentum = 0.1f;
            p.temperature = 0.1f;
            p.action_min = -1.0f;
            p.action_max = 1.0f;
            p.seed = 99;

            std::vector<float> planned(4, 0.0f);
            const int rc = jepa_plan(&ctx, jepa_input{states.data(), states.size()},
                                     jepa_input{nullptr, 0}, jepa_input{goal.data(), goal.size()},
                                     &p, jepa_output{planned.data(), planned.size()});
            CHECK(rc == 0);
            CHECK(!ctx.bad_call);
            for (float v : planned) {
                CHECK(v >= -1.0f && v <= 1.0f);
            }
            CHECK(max_abs_diff(planned, u_star) < 0.08f);
        }
    }

    // Part B: asymmetric positive bounds [1, 3] not containing 0.
    {
        jepa_context ctx;
        ctx.dim = 2;
        ctx.action_dim = 2;
        ctx.horizon = 1;
        ctx.history = 1;
        ctx.M = {1.0f, 0.0f, 0.0f, 1.0f};
        ctx.check_bounds = true;
        ctx.bound_min = 1.0f;
        ctx.bound_max = 3.0f;

        const std::vector<float> states = {0.0f, 0.0f};
        const std::vector<float> u_star = {1.4f, 2.7f};

        const jepa_plan_method methods[2] = {JEPA_PLAN_CEM, JEPA_PLAN_MPPI};
        for (int m = 0; m < 2; ++m) {
            ctx.bad_call = false;
            jepa_plan_params p = jepa_plan_default_params();
            p.method = methods[m];
            p.horizon = 1;
            p.samples = 128;
            p.iterations = 12;
            p.elites = 16;
            p.init_std = 1.0f;
            p.min_std = 0.005f;
            p.momentum = 0.1f;
            p.temperature = 0.1f;
            p.action_min = 1.0f;
            p.action_max = 3.0f;
            p.seed = 123;

            std::vector<float> planned(2, 0.0f);
            const int rc =
                jepa_plan(&ctx, jepa_input{states.data(), states.size()}, jepa_input{nullptr, 0},
                          jepa_input{u_star.data(), u_star.size()}, &p,
                          jepa_output{planned.data(), planned.size()});
            CHECK(rc == 0);
            CHECK(!ctx.bad_call);
            for (float v : planned) {
                CHECK(v >= 1.0f && v <= 3.0f);
            }
            CHECK(max_abs_diff(planned, u_star) < 0.08f);
        }
    }
}

void test_determinism_and_edge_cases() {
    jepa_context ctx;
    ctx.dim = 2;
    ctx.action_dim = 2;
    ctx.horizon = 1;
    ctx.history = 1;
    ctx.M = {1.0f, 0.0f, 0.0f, 1.0f};

    const std::vector<float> states = {0.0f, 0.0f};
    const std::vector<float> goal = {0.5f, -0.7f};
    const jepa_input s_in{states.data(), states.size()};
    const jepa_input p_in{nullptr, 0};
    const jepa_input g_in{goal.data(), goal.size()};

    const jepa_plan_method methods[2] = {JEPA_PLAN_CEM, JEPA_PLAN_MPPI};
    for (int m = 0; m < 2; ++m) {
        jepa_plan_params p = jepa_plan_default_params();
        p.method = methods[m];
        p.horizon = 1;
        p.samples = 32;
        p.iterations = 4;
        p.elites = 8;
        p.seed = 12345;

        std::vector<float> out1(2, 0.0f);
        std::vector<float> out2(2, 0.0f);
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out1.data(), out1.size()}) == 0);
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out2.data(), out2.size()}) == 0);
        CHECK(out1 == out2);

        p.iterations = 1;
        p.samples = 16;
        p.elites = 4;
        p.seed = 1;
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out1.data(), out1.size()}) == 0);
        p.seed = 2;
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out2.data(), out2.size()}) == 0);
        CHECK(out1 != out2);
    }

    // Method-specific parameter isolation: MPPI ignores elites, CEM ignores temperature, min_std =
    // 0 allowed.
    {
        jepa_plan_params p = jepa_plan_default_params();
        p.method = JEPA_PLAN_MPPI;
        p.samples = 8;
        p.elites = 64; // > samples, valid for MPPI
        p.min_std = 0.0f;
        std::vector<float> out(2, 0.0f);
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out.data(), out.size()}) == 0);
    }
    {
        jepa_plan_params p = jepa_plan_default_params();
        p.method = JEPA_PLAN_CEM;
        p.samples = 8;
        p.elites = 1;
        p.temperature = 0.0f; // ignored for CEM
        p.min_std = 0.0f;
        std::vector<float> out(2, 0.0f);
        CHECK(jepa_plan(&ctx, s_in, p_in, g_in, &p, jepa_output{out.data(), out.size()}) == 0);
    }
}

void test_invalid_inputs_and_errors() {
    jepa_context ctx;
    ctx.dim = 4;
    ctx.action_dim = 2;
    ctx.horizon = 2;
    ctx.history = 3;
    ctx.M.assign(ctx.dim * ctx.horizon * ctx.action_dim, 0.0f);
    for (size_t i = 0; i < 4; ++i) {
        ctx.M[i * 4 + i] = 1.0f;
    }

    std::vector<float> states(ctx.history * ctx.dim, 0.1f);
    std::vector<float> past((ctx.history - 1) * ctx.action_dim, 0.2f);
    std::vector<float> goal(ctx.dim, 0.3f);
    const jepa_plan_params valid_p = []() {
        jepa_plan_params p = jepa_plan_default_params();
        p.horizon = 2;
        p.samples = 16;
        p.iterations = 2;
        p.elites = 4;
        return p;
    }();

    const auto expect_rejected = [&](jepa_context *c, jepa_input s, jepa_input pa, jepa_input g,
                                     const jepa_plan_params *p, jepa_output a, int expected_rc,
                                     int line) {
        const std::vector<float> before = (a.data && a.size > 0)
                                              ? std::vector<float>(a.data, a.data + a.size)
                                              : std::vector<float>{};
        const int rc = jepa_plan(c, s, pa, g, p, a);
        check(rc != 0, "expected non-zero return code", line);
        if (expected_rc != 0) {
            check(rc == expected_rc, "expected exact return code", line);
        }
        const char *err = jepa_plan_error();
        check(err != nullptr && err[0] != '\0', "expected non-empty jepa_plan_error()", line);
        if (a.data && a.size > 0) {
            check(std::vector<float>(a.data, a.data + a.size) == before, "actions mutated on error",
                  line);
        }
    };

    const jepa_input s_in{states.data(), states.size()};
    const jepa_input p_in{past.data(), past.size()};
    const jepa_input g_in{goal.data(), goal.size()};

    std::vector<float> out(4, 999.0f);
    const jepa_output a_out{out.data(), out.size()};

    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    // Null & empty buffers
    expect_rejected(nullptr, s_in, p_in, g_in, &valid_p, a_out, 0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, nullptr, a_out, 0, __LINE__);
    expect_rejected(&ctx, jepa_input{nullptr, states.size()}, p_in, g_in, &valid_p, a_out, 0,
                    __LINE__);
    expect_rejected(&ctx, jepa_input{states.data(), 0}, p_in, g_in, &valid_p, a_out, 0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, jepa_input{nullptr, goal.size()}, &valid_p, a_out, 0,
                    __LINE__);
    expect_rejected(&ctx, s_in, p_in, jepa_input{goal.data(), 0}, &valid_p, a_out, 0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{nullptr, out.size()}, 0,
                    __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{out.data(), 0}, 0, __LINE__);

    // Shape mismatches
    expect_rejected(&ctx, jepa_input{states.data(), states.size() - 1}, p_in, g_in, &valid_p, a_out,
                    0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{out.data(), 3}, 0, __LINE__);
    expect_rejected(&ctx, s_in, jepa_input{nullptr, past.size()}, g_in, &valid_p, a_out, 0,
                    __LINE__);
    expect_rejected(&ctx, s_in, jepa_input{past.data(), past.size() - 1}, g_in, &valid_p, a_out, 0,
                    __LINE__);
    expect_rejected(&ctx, s_in, jepa_input{past.data(), 0}, g_in, &valid_p, a_out, 0, __LINE__);
    expect_rejected(&ctx, jepa_input{states.data(), ctx.dim}, p_in, g_in, &valid_p, a_out, 0,
                    __LINE__); // H=1 with non-empty past

    // Aliasing between actions output and input buffers
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{states.data(), 4}, 0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{states.data() + 2, 4}, 0,
                    __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{past.data(), 4}, 0, __LINE__);
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, jepa_output{goal.data(), 4}, 0, __LINE__);

    // Non-finite input buffers
    {
        std::vector<float> bad = states;
        bad[3] = nan_val;
        expect_rejected(&ctx, jepa_input{bad.data(), bad.size()}, p_in, g_in, &valid_p, a_out, 0,
                        __LINE__);
    }
    {
        std::vector<float> bad = past;
        bad[1] = inf_val;
        expect_rejected(&ctx, s_in, jepa_input{bad.data(), bad.size()}, g_in, &valid_p, a_out, 0,
                        __LINE__);
    }
    {
        std::vector<float> bad = goal;
        bad[0] = -inf_val;
        expect_rejected(&ctx, s_in, p_in, jepa_input{bad.data(), bad.size()}, &valid_p, a_out, 0,
                        __LINE__);
    }

    // Invalid parameters
    auto check_bad_param = [&](auto mutate, int line) {
        jepa_plan_params p = valid_p;
        mutate(p);
        expect_rejected(&ctx, s_in, p_in, g_in, &p, a_out, 0, line);
    };

    check_bad_param([](jepa_plan_params &p) { p.method = -1; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.method = 2; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.horizon = 0; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.samples = 0; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.iterations = 0; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.init_std = 0.0f; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.init_std = -1.0f; }, __LINE__);
    check_bad_param([&](jepa_plan_params &p) { p.init_std = nan_val; }, __LINE__);
    check_bad_param([&](jepa_plan_params &p) { p.init_std = inf_val; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.min_std = -0.01f; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.min_std = p.init_std + 0.1f; }, __LINE__);
    check_bad_param([&](jepa_plan_params &p) { p.min_std = nan_val; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.momentum = -0.1f; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.momentum = 1.0f; }, __LINE__);
    check_bad_param([](jepa_plan_params &p) { p.momentum = 1.5f; }, __LINE__);
    check_bad_param([&](jepa_plan_params &p) { p.momentum = nan_val; }, __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.action_min = 1.0f;
            p.action_max = -1.0f;
        },
        __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.action_min = 1.0f;
            p.action_max = 1.0f;
        },
        __LINE__);
    check_bad_param(
        [&](jepa_plan_params &p) {
            p.action_min = nan_val;
            p.action_max = 1.0f;
        },
        __LINE__);
    check_bad_param(
        [&](jepa_plan_params &p) {
            p.action_min = -1.0f;
            p.action_max = inf_val;
        },
        __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.method = JEPA_PLAN_CEM;
            p.elites = 0;
        },
        __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.method = JEPA_PLAN_CEM;
            p.elites = p.samples + 1;
        },
        __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.method = JEPA_PLAN_MPPI;
            p.temperature = 0.0f;
        },
        __LINE__);
    check_bad_param(
        [](jepa_plan_params &p) {
            p.method = JEPA_PLAN_MPPI;
            p.temperature = -0.5f;
        },
        __LINE__);
    check_bad_param(
        [&](jepa_plan_params &p) {
            p.method = JEPA_PLAN_MPPI;
            p.temperature = nan_val;
        },
        __LINE__);
    check_bad_param(
        [&](jepa_plan_params &p) {
            p.method = JEPA_PLAN_MPPI;
            p.temperature = inf_val;
        },
        __LINE__);

    // Propagated jepa_score failures & non-finite costs
    ctx.fail_code = -42;
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, a_out, -42, __LINE__);
    ctx.fail_code = 0;

    ctx.return_nan = true;
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, a_out, 0, __LINE__);
    ctx.return_nan = false;

    ctx.return_inf = true;
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, a_out, 0, __LINE__);
    ctx.return_inf = false;

#if defined(__cpp_exceptions)
    ctx.throw_exception = true;
    expect_rejected(&ctx, s_in, p_in, g_in, &valid_p, a_out, 0, __LINE__);
    ctx.throw_exception = false;
#endif

    // Subsequent valid call succeeds and clears thread-local error text
    const int rc = jepa_plan(&ctx, s_in, p_in, g_in, &valid_p, a_out);
    CHECK(rc == 0);
    CHECK(std::strcmp(jepa_plan_error(), "") == 0);
}

} // namespace

int main() {
    test_diagonal_quadratic_history();
    test_coupled_quadratic_h1();
    test_clamped_quadratic();
    test_determinism_and_edge_cases();
    test_invalid_inputs_and_errors();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-plan: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-plan: OK\n");
    return 0;
}
