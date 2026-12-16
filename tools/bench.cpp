#include "jepa.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using clock_type = std::chrono::steady_clock;
using floats = std::vector<float>;

static void check(int result) {
    if (result)
        throw std::runtime_error(jepa_error());
}
static int count(const char *s) {
    int n;
    const auto end = s + std::strlen(s);
    const auto r = std::from_chars(s, end, n);
    if (r.ec != std::errc{} || r.ptr != end || n <= 0)
        throw std::invalid_argument("expected a positive integer");
    return n;
}
static double ms(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}
int main(int argc, char **argv) try {
    if (argc != 7)
        throw std::invalid_argument("usage: jepa-bench MODEL DEVICE THREADS S K RUNS");
    const int threads = count(argv[3]), samples = count(argv[4]), horizon = count(argv[5]),
              runs = count(argv[6]);
    auto start = clock_type::now();
    jepa_model *raw = nullptr;
    check(jepa_model_load(argv[1], &raw));
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model(raw, jepa_model_free);
    const auto cfg = jepa_model_config(raw);
    if (!cfg.action_dim)
        throw std::invalid_argument("scoring requires a world model");
    jepa_context *handle = nullptr;
    check(jepa_context_create(raw, argv[2], threads, &handle));
    std::unique_ptr<jepa_context, decltype(&jepa_context_free)> ctx(handle, jepa_context_free);
    const auto load = ms(start);
    const size_t h = cfg.history, d = cfg.dim, a = cfg.action_dim;
    if (size_t(samples) > floats().max_size() / a / horizon)
        throw std::invalid_argument("candidate buffer too large");
    std::mt19937 rng(2026);
    // Specify the integer-to-float mapping for identical inputs across standard libraries.
    auto inputs = [&](size_t size) {
        floats data(size);
        for (auto &v : data)
            v = float(rng() >> 8) * 0x1p-23f - 1.0f;
        return data;
    };
    const auto states = inputs(h * d), past = inputs((h - 1) * a),
               candidates = inputs(size_t(samples) * horizon * a), goal = inputs(d);
    floats costs(samples);
    auto run = [&] {
        const auto t = clock_type::now();
        check(jepa_score(handle, {states.data(), states.size()}, {past.data(), past.size()},
                         {candidates.data(), candidates.size()}, {goal.data(), goal.size()},
                         {costs.data(), costs.size()}));
        const auto elapsed = ms(t);
        for (auto cost : costs)
            if (!std::isfinite(cost))
                throw std::runtime_error("nonfinite cost");
        return elapsed;
    };
    const double first = run();
    for (int i = 0; i < 3; ++i)
        run();
    std::vector<double> times(runs);
    std::generate(times.begin(), times.end(), run);
    std::sort(times.begin(), times.end());
    const auto median = 0.5 * (times[(runs - 1) / 2] + times[runs / 2]);
    const auto p95 = times[size_t(std::ceil(0.95 * runs)) - 1];
    std::printf("device=%s threads=%d S=%d K=%d H=%zu runs=%d load_ms=%.6f first_ms=%.6f "
                "median_ms=%.6f p95_ms=%.6f best=%td cost=%.8g\n",
                argv[2], threads, samples, horizon, h, runs, load, first, median, p95,
                std::min_element(costs.begin(), costs.end()) - costs.begin(),
                *std::min_element(costs.begin(), costs.end()));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
