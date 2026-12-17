#include "../kernels/cpu/score.h"
#include <array>
#include <random>

using namespace jepa::kernels::cpu;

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
}
