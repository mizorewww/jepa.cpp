#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace jepa::product {
constexpr unsigned N = 1024;
constexpr size_t count = N * N;
// Only the synchronous product is timed. Stage the changed input and
// poisoned output before each call and collect the result afterwards.
template <class Matrices, class Run, class Prepare, class Read>
void measure(const char *target, Matrices &a, Run run, Prepare prepare, Read read) {
    using clock = std::chrono::steady_clock;
    constexpr int repeats = 120;
    std::vector<double> times;
    double worst = 0;
    for (int r = -4; r < repeats; ++r) {
        const unsigned row = (r + 4) * 7 % N, col = (r + 4) * 101 % N;
        a.x[row * N] += 0.25f;
        std::fill_n(a.out, count, NAN);
        prepare();
        auto begin = clock::now();
        run();
        double ms = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
        read();
        if (r >= 0)
            times.push_back(ms);
        // Include the changed row and sample all four output partitions.
        for (unsigned i = 0; i < 32; ++i) {
            unsigned m = (row + 251 * i) % N, n = (col + 37 * i) % N;
            double ref = 0;
            for (unsigned j = 0; j < N; ++j)
                ref += double(a.x[m * N + j]) * a.weight[n * N + j];
            const double v = a.out[m * N + n];
            if (!std::isfinite(v) || std::abs(v - ref) > 1e-4 + 1e-4 * std::abs(ref))
                throw std::runtime_error("FP32 product mismatch");
            worst = std::max(worst, std::abs(v - ref));
        }
        a.x[row * N] -= 0.25f;
    }
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    double median = (sorted[59] + sorted[60]) / 2;
    // Count only the inner products, excluding one add per output.
    double rate = double(count) * (2 * N - 1) / (median * 1e6);
    std::printf("{\"target\":\"%s\",\"n\":%u,\"max_abs\":%.9g,\"median_ms\":%.9f,\"observed_"
                "gflops\":%.6f,\"samples_ms\":[",
                target, N, worst, median, rate);
    for (size_t i = 0; i < times.size(); ++i)
        std::printf("%s%.9f", i ? "," : "", times[i]);
    std::puts("]}");
}
template <class Matrices, class Run> void measure(const char *target, Matrices &a, Run run) {
    measure(target, a, run, [] {}, [] {});
}
} // namespace jepa::product
