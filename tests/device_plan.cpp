#include "../kernels/gpu/plan.h"
#include <algorithm>
#include <cstdio>

using namespace jepa::kernels;

int main() {
    int failures = 0;
    auto near = [&](float got, float expected, const char *label) {
        if (!std::isfinite(got) || std::fabs(got - expected) > 1e-5f) {
            std::fprintf(stderr, "%s got %.8g expected %.8g\n", label, got, expected);
            ++failures;
        }
    };
    plan_config p{0, 4, 0x12345678u, 0x9abcdef0u, 1.5f, .75f, .05f, 0.f, 1.f, -.5f, 2.5f, 1};
    float stats[32]{}, noise[2048]{}, costs[64], weights[64], actions[1024]{};
    noise[0] = -4;
    noise[300] = .5f;
    noise[1023] = 4;
    near(planning::draw(p, 0, stats, noise), -.5f, "lower clamp");
    near(planning::draw(p, 300, stats, noise), 1.875f, "initial Gaussian");
    near(planning::draw(p, 1023, stats, noise), 2.5f, "upper clamp");
    p.iteration = 1;
    stats[5] = .25f;
    stats[21] = .5f;
    noise[1024 + 5] = 2;
    near(planning::draw(p, 5, stats, noise), 1.25f, "replay stride");
    p.replay = 0;
    near(planning::draw(p, 5, stats, nullptr), planning::draw(p, 5, stats, noise), "counter RNG");
    p.iteration = 0;
    p.lo = p.hi = 0;
    // CEM chooses the three earliest tied candidates and the unique minimum.
    std::fill_n(costs, 64, 10.f);
    costs[25] = 1;
    costs[3] = costs[11] = costs[19] = costs[31] = costs[55] = 2;
    auto rank = [&]() {
        for (unsigned i = 0; i < 64; ++i)
            weights[i] = planning::weight(p, i, costs);
    };
    rank();
    for (unsigned i = 0; i < 64; ++i)
        near(weights[i], float(i == 3 || i == 11 || i == 19 || i == 25), "elite tie");
    actions[3 * 16 + 5] = -1;
    actions[11 * 16 + 5] = actions[19 * 16 + 5] = actions[25 * 16 + 5] = 3;
    planning::update(p, 5, actions, weights, stats);
    near(stats[5], 2, "CEM mean");
    near(stats[21], 2, "sample standard deviation");
    p.elites = 1;
    rank();
    planning::update(p, 5, actions, weights, stats);
    near(stats[5], 3, "one elite");
    near(stats[21], p.floor_std, "variance floor");
    // Uniform MPPI weights add sigma^2 / 64 to the population variance.
    p.elites = 0;
    p.iteration = 1;
    p.momentum = .25f;
    stats[21] = 2;
    std::fill_n(costs, 64, 4.f);
    rank();
    for (int i = 0; i < 64; ++i)
        actions[i * 16 + 5] = i % 2 ? 1.f : -1.f;
    planning::update(p, 5, actions, weights, stats);
    near(stats[5], .75f, "MPPI momentum");
    near(stats[21], .5f + .75f * std::sqrt(1.f + 4.f / 64.f), "MPPI variance");
    costs[17] = 3;
    near(planning::weight(p, 0, costs), std::exp(-1.f), "MPPI temperature");
    costs[17] = NAN;
    rank();
    planning::update(p, 5, actions, weights, stats);
    if (std::isfinite(stats[5]))
        return 2;
    return failures ? 1 : 0;
}
