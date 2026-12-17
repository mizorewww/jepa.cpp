#include "../kernels/cpu/gelu.h"
#ifdef __AVX512F__
#include "../kernels/cpu/x86/avx512.h"
#endif
#include <cstdio>
#include <limits>
#include <vector>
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
