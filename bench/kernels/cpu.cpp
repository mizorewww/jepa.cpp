#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "../../kernels/cpu/gelu.h"
#include "../../kernels/cpu/short_attention.h"

static inline void touch(const void *p) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(p) : "memory");
#else
    static const void *volatile sink;
    sink = p;
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static std::vector<float> random_fp32(std::size_t n, std::mt19937 &rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> buf(n);
    for (float &v : buf)
        v = dist(rng);
    return buf;
}

template <typename Fn>
static bool bench(const char *name, const void *in, const std::vector<float> &out, int warmup,
                  int iters, Fn &&fn) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> us;
    us.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < warmup + iters; ++i) {
        const auto t0 = Clock::now();
        touch(in);
        fn();
        touch(out.data());
        const auto t1 = Clock::now();
        if (i >= warmup)
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    double sum = 0.0;
    for (float v : out) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "%s: non-finite output\n", name);
            return false;
        }
        sum += v;
    }
    std::sort(us.begin(), us.end());
    const std::size_t n = us.size();
    const double median = (n % 2) ? us[n / 2] : 0.5 * (us[n / 2 - 1] + us[n / 2]);
    const double p95 = us[(n * 95 + 99) / 100 - 1];
    std::printf("%-24s median=%8.2f us  p95=%8.2f us  sum=%.4f\n", name, median, p95, sum);
    return true;
}

int main() {
    constexpr int kWarmup = 20, kIters = 201;
    constexpr std::size_t kGeluN = 64 * 2048;
    constexpr std::size_t kGroups = 64, kLength = 3, kHeads = 4, kWidth = 64;
    std::mt19937 rng(42);
    const auto gelu_x = random_fp32(kGeluN, rng);
    std::vector<float> gelu_y(kGeluN, 0.0f);
    const auto qkv = random_fp32(kGroups * kLength * 3 * kHeads * kWidth, rng);
    std::vector<float> attn_out(kGroups * kLength * kHeads * kWidth, 0.0f);
    const bool ok1 = bench("gelu_64x2048", gelu_x.data(), gelu_y, kWarmup, kIters,
                           [&] { jepa::gelu_rows(gelu_x.data(), gelu_y.data(), kGeluN); });
    const bool ok2 = bench("short_attn_64x3x4x64", qkv.data(), attn_out, kWarmup, kIters, [&] {
        jepa::short_attention(qkv.data(), attn_out.data(), kGroups, kLength, kHeads, kWidth, 0, 1);
    });
    return (ok1 && ok2) ? 0 : 1;
}
