#include "../kernels/cpu/score.h"
#include <array>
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
    if (x != y || y.front() != 17.f || y.back() != -13.f)
        return false;
    for (int j = 0; j < D; ++j)
        if (std::abs(y[j + 1] - (ref[j] * gain[j] + bias[j])) > 2e-6)
            return false;
    return true;
}

int main() {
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
                if (!std::isfinite(out[j]) || std::abs(out[j] - ref) > 1e-6)
                    return 1;
            }
            normalize(x.data(), x.data(), eps);
            if (x != out)
                return 2;
        }
    }
    for (int i = 0; i < 512; ++i)
        if (!check_condition(rng, i % 2 == 0))
            return 3;
}
