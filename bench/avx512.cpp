// Build on AVX-512 hosts with -O3 -march=native -fopenmp -std=c++17.
#include "../kernels/cpu/x86/avx512.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <omp.h>
#include <random>
#include <vector>

using buffer = std::vector<float>;
static bool measure(size_t m, size_t k, size_t n) {
    buffer x(m * k), w(n * k), bias(n), packed(n * k), y(m * n);
    std::mt19937 rng(41);
    for (auto *v : {&x, &w, &bias})
        for (float &a : *v)
            a = float(rng() >> 8) * 0x1p-24f - 0.5f;
    jepa::avx512::pack(w.data(), packed.data(), n, k);
    auto run = [&] {
#pragma omp parallel
        jepa::avx512::project(x.data(), packed.data(), bias.data(), y.data(), m, n, k,
                              omp_get_thread_num(), omp_get_num_threads());
    };
    run();
    double error = 0;
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j) {
            double ref = bias[j];
            for (size_t a = 0; a < k; ++a)
                ref += double(x[i * k + a]) * w[j * k + a];
            if (!std::isfinite(y[i * n + j]))
                return false;
            error = std::max(error, std::abs(ref - y[i * n + j]));
        }

    using clock = std::chrono::steady_clock;
    const auto work = 2 * m * n * k, batch = std::max(size_t(1), 400000000 / work);
    double times[15];
    for (double &time : times) {
        const auto start = clock::now();
        for (size_t i = 0; i < batch; ++i)
            run();
        time = std::chrono::duration<double>(clock::now() - start).count() / batch;
    }
    std::sort(times, times + 15);
    std::printf("M=%zu K=%zu N=%zu median_us=%.2f GFLOPs=%.1f max_abs=%.3g\n", m, k, n,
                times[7] * 1e6, work / (times[7] * 1e9), error);
    return error < 1e-4;
}

int main() {
    for (size_t m : {192, 64})
        for (auto shape : {std::pair{64, 2048}, {2048, 64}, {64, 768}, {256, 64}, {64, 384}})
            if (!measure(m, shape.first, shape.second))
                return 1;
}
