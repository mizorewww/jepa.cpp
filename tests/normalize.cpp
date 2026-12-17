#include "../kernels/cpu/score.h"
#include <array>
#include <cstdio>
#include <random>

using namespace jepa::kernels::cpu;

// Exercise both conditioning stages with float-aligned rows and guard values.
static bool check_condition(std::mt19937 &rng, bool modulated) {
    std::uniform_real_distribution<float> sample(-1, 1);
    std::array<float, D + 2> x{}, y{};
    std::array<float, D> gain{}, bias{};
    std::array<float, D * 2> mod{};
    std::array<double, D> ref{};
    for (int j = 0; j < D; ++j) {
        ref[j] = x[j + 1] = sample(rng);
        gain[j] = sample(rng);
        bias[j] = sample(rng);
        mod[j] = sample(rng);
        mod[D + j] = sample(rng);
    }
    auto standardize = [&](double eps) {
        double mean = 0, variance = 0;
        for (double v : ref)
            mean += v / D;
        for (double v : ref)
            variance += (v - mean) * (v - mean) / D;
        for (double &v : ref)
            v = (v - mean) / std::sqrt(variance + eps);
    };
    if (modulated) {
        standardize(1e-6);
        for (int j = 0; j < D; ++j)
            ref[j] = ref[j] * (1.0 + mod[D + j]) + mod[j];
    }
    standardize(1e-5);
    x.front() = y.front() = 17.f;
    x.back() = y.back() = -13.f;
    const auto *params = modulated ? mod.data() : nullptr;
    auto run = [&](float *out) {
        condition(x.data() + 1, out, params, {gain.data(), bias.data()});
    };
    run(y.data() + 1);
    run(x.data() + 1);
    if (x.front() != 17.f || x.back() != -13.f || y.front() != 17.f || y.back() != -13.f) {
        std::fprintf(stderr, "condition overwrote a guard\n");
        return false;
    }
    for (int j = 0; j < D; ++j) {
        const double expected = ref[j] * gain[j] + bias[j];
        // GCC can contract different multiply-adds for aliased and disjoint
        // portable loops. Check both directly against the same FP64 oracle.
        auto matches = [expected](float value) {
            return std::isfinite(value) && std::abs(value - expected) <= 2e-6;
        };
        bool valid = matches(x[j + 1]) && matches(y[j + 1]);
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
        // The NEON path fixes the multiply-add sequence for both layouts.
        valid = valid && x[j + 1] == y[j + 1];
#endif
        if (!valid) {
            std::fprintf(stderr, "condition mod=%d lane=%d in_place=%.9g out=%.9g fp64=%.12g\n",
                         modulated, j, x[j + 1], y[j + 1], expected);
            return false;
        }
    }
    return true;
}

#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
static bool check_four(std::mt19937 &rng) {
    std::uniform_real_distribution<float> sample(-1, 1);
    std::array<float, 4 * (D + 3)> input{};
    std::array<float, 4 * (2 * D + 3)> params{};
    std::array<float, D> gain{}, bias{};
    std::array<float, 4 * D + 2> expected{}, actual{};
    auto fill = [&](auto &values) {
        for (auto &value : values)
            value = sample(rng);
    };
    fill(input);
    fill(params);
    fill(gain);
    fill(bias);
    const float *x[4], *mod[4];
    expected.front() = actual.front() = 17.f;
    expected.back() = actual.back() = -13.f;
    for (int r = 0; r < 4; ++r) {
        auto *row = input.data() + 1 + (3 - r) * (D + 3);
        if (r == 0)
            std::fill_n(row, D, 1.f);
        if (r == 1)
            for (int j = 0; j < D; ++j)
                row[j] *= 1e-4f;
        x[r] = row;
        mod[r] = params.data() + 1 + r * (2 * D + 3);
        condition(x[r], expected.data() + 1 + r * D, mod[r], {gain.data(), bias.data()});
    }
    arm::condition4(x, actual.data() + 1, mod, {gain.data(), bias.data()});
    return std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0;
}
#endif

int main() {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
    std::mt19937 four_rng(42);
    for (int i = 0; i < 512; ++i)
        if (!check_four(four_rng)) {
            std::fprintf(stderr, "four-row condition mismatch sample=%d\n", i);
            return 4;
        }
#endif
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (float eps : {1e-6f, 1e-5f}) {
        for (int i = 0; i < 512; ++i) {
            std::array<float, D> x{}, out{};
            double mean = 0, var = 0;
            for (auto &value : x) {
                value = (i == 0 ? 1.f : sample(rng) * (i % 2 ? 1e-4f : 11.f));
                mean += value / D;
            }
            for (double value : x)
                var += (value - mean) * (value - mean) / D;
            normalize(x.data(), out.data(), eps);
            for (int j = 0; j < D; ++j) {
                double ref = (x[j] - mean) / std::sqrt(var + eps);
                if (!std::isfinite(out[j]) || std::abs(out[j] - ref) > 1e-6) {
                    std::fprintf(stderr, "normalize eps=%g sample=%d lane=%d out=%.9g fp64=%.12g\n",
                                 eps, i, j, out[j], ref);
                    return 1;
                }
            }
            normalize(x.data(), x.data(), eps);
            if (x != out) {
                std::fprintf(stderr, "normalize in-place mismatch eps=%g sample=%d\n", eps, i);
                return 2;
            }
        }
    }
    for (int i = 0; i < 512; ++i)
        if (!check_condition(rng, i % 2 == 0)) {
            std::fprintf(stderr, "condition sample=%d\n", i);
            return 3;
        }
}
