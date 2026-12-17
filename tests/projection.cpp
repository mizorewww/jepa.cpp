#include "../kernels/cpu/x86/avx512.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>
namespace {
struct shape {
    size_t m, n, k;
    int threads;
};
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kMark = -std::numeric_limits<float>::infinity();
std::vector<float> fill(size_t n, double limit, uint64_t &state) {
    std::vector<float> v(n);
    for (float &dst : v) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        dst = float((2.0 * double((z ^ (z >> 31)) >> 11) / 9007199254740992.0 - 1.0) * limit);
    }
    return v;
}

template <bool act>
bool check_case(const shape &s, const float *x, const float *panel, const float *bias,
                const double *dot, double &worst) {
    const size_t total = s.m * s.n;
    std::vector<float> buf(total + 64, kNan), got(total, kNan);
    float *out = buf.data() + 32;
    // Snapshot each thread's writes and poison them with -inf to catch overlaps.
    for (int tid = 0; tid < s.threads; ++tid) {
        jepa::avx512::project<act>(x, panel, bias, out, s.m, s.n, s.k, tid, s.threads);
        for (size_t i = 0; i < total; ++i) {
            if (!std::isnan(got[i]) && out[i] != kMark)
                return false;
            if (std::isnan(got[i]) && !std::isnan(out[i]))
                got[i] = std::exchange(out[i], kMark);
        }
    }
    for (size_t i = 0; i < 32; ++i)
        if (!std::isnan(buf[i]) || !std::isnan(buf[32 + total + i]))
            return false;
    for (size_t i = 0; i < total; ++i) {
        double ref = dot[i] + (bias ? double(bias[i % s.n]) : 0.0);
        if constexpr (act)
            ref = 0.5 * ref * std::erfc(-ref / std::sqrt(2.0));
        if (!std::isfinite(got[i]))
            return false;
        worst = std::max(worst, std::abs(double(got[i]) - ref));
    }
    return worst <= 5e-5;
}
} // namespace

int check_projection() {
    const shape cases[] = {{64, 64, 2, 3},   {192, 2048, 64, 8}, {64, 64, 256, 5},
                           {16, 32, 32, 1},  {16, 32, 63, 3},    {40, 96, 63, 7},
                           {64, 64, 129, 5}, {192, 96, 129, 7},  {16, 2048, 129, 5},
                           {40, 64, 2048, 3}};
    uint64_t state = 0x4a455041353132ULL;
    double worst = 0.0;
    for (const shape &s : cases) {
        auto x = fill(s.m * s.k, 0.15, state), w = fill(s.n * s.k, 0.15, state);
        std::vector<float> panel(s.n * s.k, kNan), bias = fill(s.n, s.k <= 63 ? 7.0 : 0.5, state);
        jepa::avx512::pack(w.data(), panel.data(), s.n, s.k);
        std::vector<double> dot(s.m * s.n, 0.0);
        for (size_t r = 0; r < s.m; ++r)
            for (size_t c = 0; c < s.n; ++c)
                for (size_t i = 0; i < s.k; ++i)
                    dot[r * s.n + c] += double(x[r * s.k + i]) * double(w[c * s.k + i]);
        for (const float *b : {static_cast<float *>(nullptr), bias.data()})
            if (!check_case<false>(s, x.data(), panel.data(), b, dot.data(), worst) ||
                !check_case<true>(s, x.data(), panel.data(), b, dot.data(), worst))
                return 1;
    }
    std::printf("max_abs=%.9g\n", worst);
    return 0;
}
