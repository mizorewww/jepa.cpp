#if defined(__aarch64__) && defined(__ARM_NEON)
#include "../kernels/cpu/arm/apple_mlp.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {
using namespace jepa::kernels::cpu;

// Last-layer QKV adds all keys and values but only the last query.
// Offset both arrays by one float to exercise unaligned vector loops.
bool check_strided_bias() {
    constexpr int frames = 6, width = 256, stride = 3 * width;
    std::vector<float> out(2 + frames * stride, 3.f), bias(1 + stride);
    for (int j = 0; j < stride; ++j)
        bias[1 + j] = float(j + 1);
    apple_add_bias(out.data() + 1 + width, bias.data() + 1 + width, frames, 2 * width, stride);
    apple_add_bias(out.data() + 1 + 2 * stride, bias.data() + 1, frames / 3, width, 3 * stride);
    for (int r = 0; r < frames; ++r)
        for (int j = 0; j < stride; ++j) {
            float expected = j < width && r % 3 != 2 ? 3.f : float(j + 4);
            if (out[1 + r * stride + j] != expected)
                return false;
        }
    return out.front() == 3.f && out.back() == 3.f;
}

template <int Rows> bool check(bool profile) {
    std::mt19937 rng(42 + Rows);
    auto fill = [&](int n, float limit) {
        std::vector<float> a(n);
        for (auto &v : a)
            v = std::uniform_real_distribution<float>(-limit, limit)(rng);
        return a;
    };
    auto u = fill(D * W, .2f), b = fill(W, .3f), d = fill(W * D, .03f), c = fill(D, .1f);
    constexpr float poison = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h(Rows * W + 2, poison), y(Rows * D + 2, poison);
    double error = 0;
    for (float scale : {1.f, 3.f}) {
        auto x = fill(Rows * D, scale);
        auto run = [&] {
            apple_mlp<Rows>(x.data(), {u.data(), b.data()}, {d.data(), c.data()}, h.data() + 1,
                            y.data() + 1);
        };
        run();
        for (const auto *v : {&h, &y})
            if (!std::isnan(v->front()) || !std::isnan(v->back()))
                return false;
        for (int r = 0; r < Rows; ++r) {
            double sums[D];
            std::copy_n(c.data(), D, sums);
            for (int j = 0; j < W; ++j) {
                double z = b[j];
                for (int k = 0; k < D; ++k)
                    z += double(x[r * D + k]) * u[k * W + j];
                const double a = .5 * z * std::erfc(-z / std::sqrt(2.));
                double delta = std::abs(a - h[1 + j * Rows + r]);
                if (!std::isfinite(delta) || delta > 1e-5)
                    return false;
                for (int k = 0; k < D; ++k)
                    sums[k] += a * d[j * D + k];
            }
            for (int k = 0; k < D; ++k) {
                double delta = std::abs(y[1 + r * D + k] - sums[k]);
                if (!std::isfinite(delta) || delta > 2e-5)
                    return false;
                error = std::max(error, delta);
            }
        }
        if (profile && scale == 3.f) {
            // Profile regular allocation starts, keeping the offset guard
            // checks above separate from the timing loop.
            auto measure = [&] {
                apple_mlp<Rows>(x.data(), {u.data(), b.data()}, {d.data(), c.data()}, h.data(),
                                y.data());
            };
            using clock = std::chrono::steady_clock;
            double us[201];
            for (int i = 0; i < 20; ++i)
                measure();
            for (auto &v : us) {
                auto start = clock::now();
                measure();
                v = std::chrono::duration<double, std::micro>(clock::now() - start).count();
            }
            std::sort(us, us + 201);
            std::printf("rows=%d median_us=%.3f p95_us=%.3f\n", Rows, us[100], us[190]);
        }
    }
    std::printf("rows=%d max_abs=%.9g\n", Rows, error);
    return true;
}
} // namespace

int main(int argc, char **argv) {
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        bool profile = argc == 2 && !std::strcmp(argv[1], "--profile");
        return check_strided_bias() && check<16>(profile) && check<20>(profile) &&
                       check<36>(profile) && check<48>(profile)
                   ? 0
                   : 1;
    }
    return 77;
}
#else
int main() {
    return 77;
}
#endif
