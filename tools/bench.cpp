#include "team_cycles.h"
#include "jepa.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/stat.h>
#endif

using clock_type = std::chrono::steady_clock;
using floats = std::vector<float>;

static void check(int result) {
    if (result) {
        const char *message = jepa_error();
        throw std::runtime_error(message && *message ? message : "libjepa call failed");
    }
}
static int count(const char *s) {
    if (!s || !*s)
        throw std::invalid_argument("expected a positive integer");
    int n = 0;
    const auto end = s + std::strlen(s);
    const auto r = std::from_chars(s, end, n);
    if (r.ec != std::errc{} || r.ptr != end || n <= 0)
        throw std::invalid_argument("expected a positive integer");
    return n;
}
static bool valid_device(const char *s) {
    if (!s || !*s)
        return false;
    for (const auto *p = reinterpret_cast<const unsigned char *>(s); *p; ++p)
        if (*p <= 0x20 || *p == 0x7f)
            return false;
    return true;
}
static size_t mul_checked(size_t x, size_t y, size_t limit, const char *message) {
    if (y && x > limit / y)
        throw std::invalid_argument(message);
    return x * y;
}
static unsigned long long peak_rss_kib() {
#if defined(__APPLE__) || defined(__linux__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0)
        return 0;
    const auto rss = static_cast<unsigned long long>(usage.ru_maxrss);
#if defined(__APPLE__)
    return rss / 1024ULL;
#else
    return rss;
#endif
#else
    return 0;
#endif
}
static double ms(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}
int main(int argc, char **argv) try {
    if (argc != 7 && argc != 8)
        throw std::invalid_argument(
            "usage: jepa-bench MODEL DEVICE THREADS S K RUNS [REFERENCE.bin]");
    if (!argv[1] || !*argv[1])
        throw std::invalid_argument("expected a model path");
    if (!valid_device(argv[2]))
        throw std::invalid_argument("expected a valid device name");
    const int threads = count(argv[3]), samples = count(argv[4]), horizon = count(argv[5]),
              runs = count(argv[6]);
    const size_t max_floats = floats().max_size();
    const size_t s = static_cast<size_t>(samples), k = static_cast<size_t>(horizon),
                 n_runs = static_cast<size_t>(runs);
    if (s > max_floats || n_runs > std::vector<double>().max_size())
        throw std::invalid_argument("argument exceeds buffer capacity");
    floats reference;
    if (argc == 8) {
        std::ifstream input(argv[7], std::ios::binary | std::ios::ate);
        if (!input || input.tellg() != std::streamoff(s * sizeof(float)))
            throw std::invalid_argument("expected one FP32 reference cost per candidate");
        reference.resize(s);
        if (!input.seekg(0).read(reinterpret_cast<char *>(reference.data()), s * sizeof(float)))
            throw std::runtime_error("cannot read reference costs");
    }
#if defined(__APPLE__) || defined(__linux__)
    // Check the library that actually supplies the timed API, before starting
    // any measurements. A loader override can silently select a different build.
    if (const char *expected = std::getenv("JEPA_BENCH_EXPECT_LIBRARY")) {
        Dl_info info{};
        struct stat loaded{}, requested{};
        if (!dladdr(reinterpret_cast<const void *>(&jepa_score), &info) || !info.dli_fname ||
            stat(info.dli_fname, &loaded) || stat(expected, &requested) ||
            loaded.st_dev != requested.st_dev || loaded.st_ino != requested.st_ino)
            throw std::runtime_error("unexpected scoring library");
        std::puts("verified_library=1");
    }
#endif
    auto start = clock_type::now();
    jepa_model *raw = nullptr;
    check(jepa_model_load(argv[1], &raw));
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model(raw, jepa_model_free);
    const auto cfg = jepa_model_config(raw);
    if (!cfg.action_dim || !cfg.history || !cfg.dim)
        throw std::invalid_argument("scoring requires a world model");
    const size_t h = cfg.history, d = cfg.dim, a = cfg.action_dim;
    const size_t input_rows =
        mul_checked(s, h, std::numeric_limits<size_t>::max(), "input row count overflow");
    const size_t state_size = mul_checked(h, d, max_floats, "state buffer too large");
    const size_t past_size = mul_checked(h - 1, a, max_floats, "past action buffer too large");
    const size_t candidate_size =
        mul_checked(mul_checked(s, k, max_floats, "candidate buffer too large"), a, max_floats,
                    "candidate buffer too large");
    if (d > max_floats)
        throw std::invalid_argument("goal buffer too large");
    jepa_context *handle = nullptr;
    check(jepa_context_create(raw, argv[2], threads, &handle));
    std::unique_ptr<jepa_context, decltype(&jepa_context_free)> ctx(handle, jepa_context_free);
    const auto load = ms(start);
    std::mt19937 rng(2026);
    // Specify the integer-to-float mapping for identical inputs across standard libraries.
    auto inputs = [&](size_t size) {
        floats data(size);
        for (auto &v : data)
            v = float(rng() >> 8) * 0x1p-23f - 1.0f;
        return data;
    };
    const auto states = inputs(state_size), past = inputs(past_size),
               candidates = inputs(candidate_size), goal = inputs(d);
    floats costs(s);
    const auto ref_best = std::min_element(reference.begin(), reference.end()) - reference.begin();
    float max_error = 0;
    const bool single = std::getenv("JEPA_BENCH_CYCLES") != nullptr;
    const bool team = std::getenv("JEPA_BENCH_TEAM_CYCLES") != nullptr;
    const auto *mode = std::getenv("JEPA_SCORE_MODE");
    if (single && (threads != 1 || std::strcmp(argv[2], "CPU") != 0))
        throw std::invalid_argument("cycle counting requires CPU with one worker");
    if (team && (single || threads < 2 || std::strcmp(argv[2], "CPU") != 0 || !mode ||
                 std::strcmp(mode, "specialized") != 0))
        throw std::invalid_argument("team cycles require specialized CPU with multiple workers");
    cycle_counter counter(single);
    std::unique_ptr<team_cycles> counters;
    std::uint64_t cycles = 0;
    std::vector<clock_type::time_point> starts;
    auto run = [&](size_t index = 0) {
        if (counters)
            counters->begin(index);
        const auto begin = counter.read_count();
        const auto t = clock_type::now();
        check(jepa_score(handle, {states.data(), states.size()},
                         {past.empty() ? nullptr : past.data(), past.size()},
                         {candidates.data(), candidates.size()}, {goal.data(), goal.size()},
                         {costs.data(), costs.size()}));
        const auto elapsed = ms(t);
        if (counters)
            counters->end(index);
        cycles = counter.read_count() - begin;
        if (!starts.empty())
            starts[index] = t;
        for (size_t i = 0; i < s; ++i) {
            if (!std::isfinite(costs[i]))
                throw std::runtime_error("nonfinite cost");
            if (!reference.empty()) {
                const float diff = std::abs(costs[i] - reference[i]);
                if (!std::isfinite(diff) || diff > 1e-4f + 1e-4f * std::abs(reference[i]))
                    throw std::runtime_error("reference mismatch at candidate " +
                                             std::to_string(i));
                max_error = std::max(max_error, diff);
            }
        }
        if (!reference.empty() &&
            std::min_element(costs.begin(), costs.end()) - costs.begin() != ref_best)
            throw std::runtime_error("winning candidate changed");
        return elapsed;
    };
    // Replay the same graph with a different candidate order before timed repeats.
    // Compare against the same permutation of the reference outside the timed interval.
    const double first = run();
    if (!reference.empty() && s > 1) {
        auto shifted = candidates;
        std::rotate(shifted.begin(), shifted.begin() + k * a, shifted.end());
        check(jepa_score(handle, {states.data(), states.size()},
                         {past.empty() ? nullptr : past.data(), past.size()},
                         {shifted.data(), shifted.size()}, {goal.data(), goal.size()},
                         {costs.data(), costs.size()}));
        for (size_t i = 0; i < s; ++i) {
            const float ref = reference[(i + 1) % s];
            if (!std::isfinite(costs[i]) ||
                std::abs(costs[i] - ref) > 1e-4f + 1e-4f * std::abs(ref))
                throw std::runtime_error("changed-input score mismatch at candidate " +
                                         std::to_string(i));
        }
    }
    for (int i = 0; i < 3; ++i)
        run();
    std::vector<double> times(n_runs);
    if (std::getenv("JEPA_BENCH_TIMELINE"))
        starts.resize(n_runs);
    std::vector<std::uint64_t> counts;
    if (counter.enabled())
        counts.reserve(n_runs);
    if (team)
        counters = std::make_unique<team_cycles>(threads, n_runs);
    for (size_t i = 0; i < n_runs; ++i) {
        times[i] = run(i);
        if (counter.enabled())
            counts.push_back(cycles);
    }
    if (counters)
        counters->report();
    if (counter.enabled()) {
        std::sort(counts.begin(), counts.end());
        std::printf("median_user_cycles=%.1f\n",
                    0.5 * (double(counts[(n_runs - 1) / 2]) + double(counts[n_runs / 2])));
    }
    for (size_t i = 0; i < starts.size(); ++i) {
        const auto ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(starts[i].time_since_epoch());
        std::printf("timeline=%zu start_ns=%lld\n", i, static_cast<long long>(ns.count()));
    }
    if (std::getenv("JEPA_BENCH_SAMPLES")) {
        for (size_t i = 0; i < times.size(); ++i)
            std::printf("sample=%zu elapsed_ms=%.9f\n", i, times[i]);
    }
    std::sort(times.begin(), times.end());
    const auto median = 0.5 * (times[(n_runs - 1) / 2] + times[n_runs / 2]);
    const auto p95 =
        times[static_cast<size_t>((static_cast<std::uint64_t>(n_runs) * 95 + 99) / 100 - 1)];
    const auto best = std::min_element(costs.begin(), costs.end());
    const auto rss_kib = peak_rss_kib();
    if (!reference.empty())
        std::printf("verified_costs=%zu max_abs=%.8g\n", s, max_error);
    std::printf("device=%s threads=%d S=%d K=%d H=%zu runs=%d load_ms=%.6f first_ms=%.6f "
                "median_ms=%.6f p95_ms=%.6f best=%td cost=%.8g input_rows=%zu peak_rss_kib=%llu\n",
                argv[2], threads, samples, horizon, h, runs, load, first, median, p95,
                best - costs.begin(), *best, input_rows, rss_kib);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
