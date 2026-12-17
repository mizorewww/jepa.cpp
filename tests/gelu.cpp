#if defined(__aarch64__) && defined(__ARM_NEON)
#include "../kernels/cpu/arm/gelu.h"
#endif
#include "../kernels/cpu/gelu.h"
#ifdef __AVX512F__
#include "../kernels/cpu/x86/avx512.h"
#endif
#include <cstdio>
#include <limits>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
// Small rounding changes can alter a 32-iteration host plan even when
// error against FP64 improves. Check the deployed FP32 evaluation order
// independently of NEON grouping, in addition to the erfc accuracy check.
static float replay_gelu(float x) {
    const float a = std::abs(x) < 6.f ? std::abs(x) : 0.f;
    float p = jepa::gelu_coeff[8];
    for (int k = 7; k >= 0; --k)
        p = std::fma(p, a - 3.f, jepa::gelu_coeff[k]);
    for (int k = 0; k < 3; ++k)
        p *= p;
    return std::fma(-.5f * a, p, std::max(x, 0.f));
}

// Compare a whole channel with independent scalar evaluations. Exercise
// nonzero bias, values around the cutoff and a float-aligned row with guards.
template <int Rows> static bool check_broadcast() {
    float row[Rows + 2], expected[Rows];
    for (int step = -1024; step <= 1024; ++step) {
        const float bias = (step % 11) * .125f;
        row[0] = row[Rows + 1] = -123456.f;
        for (int i = 0; i < Rows; ++i) {
            row[i + 1] = (step + float(i) / Rows) / 128.f;
            expected[i] = replay_gelu(row[i + 1] + bias);
        }
        jepa::neon::gelu_bias<Rows, true>(row + 1, &bias);
        if (row[0] != -123456.f || row[Rows + 1] != -123456.f)
            return false;
        for (int i = 0; i < Rows; ++i) {
            const double z = (step + float(i) / Rows) / 128.f + bias;
            const double ref = .5 * z * std::erfc(-z / std::sqrt(2.));
            if (row[i + 1] != expected[i] || std::abs(row[i + 1] - ref) > 1.e-6)
                return false;
        }
    }
    return true;
}
#endif

int main() {
    std::vector<float> x(2000001), y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (int(i) - 1000000) * 1e-5f;
    jepa::gelu_rows(x.data(), y.data(), x.size());
#ifdef __AVX512F__
    for (size_t i = 0; i + 64 <= x.size(); i += 64) {
        __m512 rows[4];
        for (int r = 0; r < 4; ++r)
            rows[r] = _mm512_loadu_ps(x.data() + i + 16 * r);
        jepa::avx512::activate4(rows);
        for (int r = 0; r < 4; ++r)
            _mm512_storeu_ps(y.data() + i + 16 * r, rows[r]);
    }
#endif
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double ref = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.));
        if (!std::isfinite(y[i]))
            return 1;
        worst = std::max(worst, std::abs(y[i] - ref));
    }
    std::printf("max_abs=%.9g\n", worst);
    // Dense MLP rows add a contiguous per-channel bias in place.
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = float(int(i % 11) - 5) * .125f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!check_broadcast<16>() || !check_broadcast<20>() || !check_broadcast<36>() ||
        !check_broadcast<48>())
        return 1;
    // Misalign both rows and leave a poisoned element on each side.
    constexpr int width = 2048;
    float row[width + 2], bias[width + 2];
    // Track the polynomial interval separately. Saturated tails and exact
    // positive outputs would otherwise dilute the RMS error.
    double neon_error = 0, interval_error = 0, squared = 0;
    size_t active = 0;
    for (size_t offset = 0; offset < x.size(); offset += width) {
        row[0] = row[width + 1] = -123456.f;
        for (size_t i = 0; i < width; ++i) {
            row[i + 1] = x[(offset + i) % x.size()];
            bias[i + 1] = y[(offset + i) % y.size()];
        }
        jepa::neon::gelu_bias<width>(row + 1, bias + 1);
        if (row[0] != -123456.f || row[width + 1] != -123456.f)
            return 1;
        for (size_t i = 0; i < width; ++i) {
            const float z = x[(offset + i) % x.size()] + bias[i + 1];
            double error = std::abs(row[i + 1] - .5 * z * std::erfc(-z / std::sqrt(2.)));
            if (!std::isfinite(error) || error > 1e-6 || row[i + 1] != replay_gelu(z))
                return 1;
            neon_error = std::max(neon_error, error);
            if (std::abs(z) < 6.f) {
                interval_error = std::max(interval_error, error);
                squared += error * error;
                ++active;
            }
        }
    }
    if (!active)
        return 1;
    const double rms = std::sqrt(squared / active);
    std::printf("neon_interval_max_abs=%.9g rms=%.9g\n", interval_error, rms);
    if (interval_error > 2.5e-7 || rms > 6.5e-8)
        return 1;
    const float inf = std::numeric_limits<float>::infinity();
    float edges[] = {-inf, inf, std::numeric_limits<float>::quiet_NaN(), -6.f};
    const float zeros[4]{};
    jepa::neon::gelu_bias<4>(edges, zeros);
    if (edges[0] != 0.f || edges[1] != inf || !std::isnan(edges[2]) || edges[3] != 0.f)
        return 1;
    const float cutoff = std::nextafter(6.f, 0.f);
    float tails[] = {-inf, inf, -6.f, 6.f, -cutoff, cutoff, -0.f, 0.f,
                     -7.f, 7.f, -1.f, 1.f, -2.f,    2.f,    -3.f, 3.f};
    jepa::neon::gelu_bias<16, true>(tails, zeros);
    if (tails[0] != 0.f || tails[1] != inf || tails[2] != 0.f || tails[3] != 6.f ||
        !(tails[4] < 0.f) || tails[5] != cutoff || tails[6] != 0.f || tails[7] != 0.f ||
        tails[8] != 0.f || tails[9] != 7.f)
        return 1;
    std::printf("neon_bias_max_abs=%.9g\n", neon_error);
#endif
    jepa::gelu_rows(x.data(), x.data(), x.size(), y.data());
    for (size_t i = 0; i < x.size(); ++i) {
        const float z = (int(i) - 1000000) * 1e-5f + y[i];
        const double ref = .5 * z * std::erfc(-z / std::sqrt(2.));
        if (!std::isfinite(x[i]) || std::abs(x[i] - ref) > 1.e-6)
            return 1;
    }
    x[0] = std::numeric_limits<float>::quiet_NaN();
    jepa::gelu_rows(x.data(), y.data(), 1);
    return !std::isnan(y[0]) || worst > 1.e-6;
}
