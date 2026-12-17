#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include "../../kernels/cpu/arm/gelu.h"
#elif defined(__AVX512F__) && defined(__FMA__)
#include "../../kernels/cpu/x86/normalize.h"
#endif
#include "../../kernels/cpu/gelu.h"
#include "../../kernels/cpu/score.h"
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
static bool bench(const char *name, const void *in, std::vector<float> &out, int warmup, int iters,
                  Fn &&fn, const std::vector<float> *reset = nullptr) {
    if (reset && reset->size() != out.size())
        return false;
    using Clock = std::chrono::steady_clock;
    std::vector<double> us;
    us.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < warmup + iters; ++i) {
        if (reset)
            std::copy(reset->begin(), reset->end(), out.begin());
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
    // Each of eight workers handles eight candidates. Keep the same final
    // query and KV tensors in both blocks without advancing the fixture RNG.
    {
        std::mt19937 local(42);
        const auto q = random_fp32(8 * 2 * 256, local);
        const auto kv = random_fp32(8 * 3 * 512, local);
        std::vector<float> full(8 * 3 * 256), last(8 * 256), tail(last.size());
        for (int i = 0; i < 8; ++i)
            std::copy_n(q.data() + (2 * i + 1) * 256, 256, tail.data() + i * 256);
        if (!bench("compact_full_8x3x4x64", q.data(), full, kWarmup, kIters,
                   [&] { jepa::compact_attention(q.data(), kv.data(), full.data(), 8, false); }) ||
            !bench("compact_last_8x3x4x64", tail.data(), last, kWarmup, kIters,
                   [&] { jepa::compact_attention(tail.data(), kv.data(), last.data(), 8, true); }))
            return 1;
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 256; ++j)
                if (std::abs(full[(3 * i + 2) * 256 + j] - last[i * 256 + j]) > 1e-5f)
                    return 1;
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    // The full blocks use 16 or 48 rows. Shared prefixes require 20 or 36 padded rows.
    // Restore the same in-place input before starting each timer.
    constexpr int width = 2048;
    const auto bias = random_fp32(width, rng);
    auto check_layouts = [&](auto count) {
        constexpr int rows = decltype(count)::value;
        const auto input = random_fp32(rows * width, rng);
        std::vector<float> y(input.size());
        for (bool neon : {false, true}) {
            char name[48];
            std::snprintf(name, sizeof(name), "gelu_bias_%s_%dx2048", neon ? "neon" : "cpu", rows);
            if (!bench(
                    name, bias.data(), y, kWarmup, kIters,
                    [&] {
                        for (int i = 0; i < rows; ++i) {
                            auto *row = y.data() + i * width;
                            if (neon)
                                jepa::neon::gelu_bias<width>(row, bias.data());
                            else
                                jepa::gelu_rows(row, row, width, bias.data());
                        }
                    },
                    &input))
                return false;
        }
        // The four-worker scorer produces [channel, row] directly. Transpose
        // the fixture once outside timing so both layouts see identical data.
        std::vector<float> channels(input.size()), result(input.size());
        for (int j = 0; j < width; ++j)
            for (int r = 0; r < rows; ++r)
                channels[j * rows + r] = input[r * width + j];
        char name[48];
        std::snprintf(name, sizeof(name), "gelu_broadcast_2048x%d", rows);
        if (!bench(
                name, bias.data(), result, kWarmup, kIters,
                [&] {
                    for (int j = 0; j < width; ++j)
                        jepa::neon::gelu_bias<rows, true>(result.data() + j * rows,
                                                          bias.data() + j);
                },
                &channels))
            return false;
        for (int j = 0; j < width; ++j)
            for (int r = 0; r < rows; ++r)
                if (result[j * rows + r] != y[r * width + j]) {
                    std::fprintf(stderr, "GELU mismatch at row %d channel %d\n", r, j);
                    return false;
                }
        return true;
    };
    if (!check_layouts(std::integral_constant<int, 16>{}) ||
        !check_layouts(std::integral_constant<int, 48>{}) ||
        !check_layouts(std::integral_constant<int, 20>{}) ||
        !check_layouts(std::integral_constant<int, 36>{}))
        return 1;
#endif
    // A worker conditions only logical rows. Keep this fixture independent
    // of which architecture-specific cases ran before it.
    std::mt19937 norm_rng(43);
    constexpr int dim = jepa::kernels::cpu::D;
    const auto gain = random_fp32(dim, norm_rng), offset = random_fp32(dim, norm_rng);
    for (int rows : {16, 18, 33, 48, 8, 10, 17, 24}) {
        const auto input = random_fp32(rows * dim, norm_rng);
        const auto params = random_fp32(rows * 2 * dim, norm_rng);
        std::vector<float> output(input.size());
        for (bool modulated : {false, true}) {
            if (!modulated && rows != 16)
                continue;
            char name[48];
            std::snprintf(name, sizeof(name), "condition_%s_%dx64", modulated ? "mod" : "head",
                          rows);
            if (!bench(name, input.data(), output, kWarmup, kIters, [&] {
                    for (int i = 0; i < rows; ++i)
                        jepa::kernels::cpu::condition(
                            input.data() + i * dim, output.data() + i * dim,
                            modulated ? params.data() + i * 2 * dim : nullptr,
                            {gain.data(), offset.data()});
                }))
                return 1;
        }
#if (defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)) ||                         \
    (defined(__AVX512F__) && defined(__FMA__))
#if defined(__AVX512F__) && defined(__FMA__)
        using jepa::kernels::cpu::x86::condition4;
#else
        using jepa::kernels::cpu::arm::condition4;
#endif
        // The last single-row measurement used the same modulation.
        const auto reference = output;
        char name[48];
        std::snprintf(name, sizeof(name), "condition_mod4_%dx64", rows);
        if (!bench(name, input.data(), output, kWarmup, kIters, [&] {
                int i = 0;
                for (; i + 4 <= rows; i += 4) {
                    const float *xs[4], *ms[4];
                    for (int k = 0; k < 4; ++k) {
                        xs[k] = input.data() + (i + k) * dim;
                        ms[k] = params.data() + (i + k) * 2 * dim;
                    }
                    condition4(xs, output.data() + i * dim, ms, {gain.data(), offset.data()});
                }
                for (; i < rows; ++i)
                    jepa::kernels::cpu::condition(input.data() + i * dim, output.data() + i * dim,
                                                  params.data() + i * 2 * dim,
                                                  {gain.data(), offset.data()});
            }))
            return 1;
#if defined(__AVX512F__) && defined(__FMA__)
        // The scalar reference may contract different multiply-add pairs.
        const bool same = std::equal(output.begin(), output.end(), reference.begin(),
                                     [](float a, float b) { return std::abs(a - b) <= 2e-6f; });
#else
        const bool same =
            !std::memcmp(output.data(), reference.data(), output.size() * sizeof(float));
#endif
        if (!same) {
            std::fprintf(stderr, "conditioning mismatch for %d rows\n", rows);
            return 1;
        }
#endif
    }
    return (ok1 && ok2) ? 0 : 1;
}
