#include "../kernels/cpu/short_attention.h"
#include "../kernels/cpu/x86/attention.h"
#include "../kernels/cpu/x86/avx512.h"
#include "../kernels/cpu/x86/normalize.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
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

// Enumerate every nonnegative FP32 encoding through 12. Include the
// clipped endpoint in the last vector without testing out-of-range lanes.
bool check_gelu_coordinate() {
    constexpr int end = 0x41400000; // 12.f
    const auto lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int bits = 0; bits <= end; bits += 16) {
        const auto raw = _mm512_add_epi32(_mm512_set1_epi32(bits), lanes);
        const auto x = _mm512_castsi512_ps(_mm512_min_epi32(raw, _mm512_set1_epi32(end)));
        const auto slot = _mm512_cvttps_epi32(x);
        const auto center = _mm512_add_ps(_mm512_cvtepi32_ps(slot), _mm512_set1_ps(.5f));
        const auto expected = _mm512_sub_ps(x, center);
        __m512i index;
        const auto t = jepa::avx512::gelu_coordinate(x, index);
        if (_mm512_cmpneq_epi32_mask(_mm512_and_si512(index, _mm512_set1_epi32(15)), slot) ||
            _mm512_cmpneq_epi32_mask(_mm512_castps_si512(t), _mm512_castps_si512(expected))) {
            std::fprintf(stderr, "GELU coordinate mismatch at vector 0x%x\n", unsigned(bits));
            return false;
        }
    }
    return true;
}

bool check_condition() {
    uint64_t seed = 37;
    for (int test = 0; test < 128; ++test) {
        auto input = fill(4 * 67, 1, seed), params = fill(4 * 131, 1, seed);
        const auto gain = fill(64, 1, seed), bias = fill(64, 1, seed);
        std::fill_n(input.data() + 1, 64, 1.f);
        for (int i = 0; i < 64; ++i)
            input[68 + i] *= 1e-4f;
        const float *x[4], *mod[4];
        for (int r = 0; r < 4; ++r) {
            x[r] = input.data() + 1 + (3 - r) * 67;
            mod[r] = params.data() + 1 + r * 131;
        }
        std::array<float, 258> out;
        out.fill(kMark);
        jepa::kernels::cpu::x86::condition4(x, out.data() + 1, mod, {gain.data(), bias.data()});
        if (out.front() != kMark || out.back() != kMark)
            return false;
        for (int r = 0; r < 4; ++r) {
            double ref[64];
            std::copy_n(x[r], 64, ref);
            for (int stage = 0; stage < 2; ++stage) {
                double mean = 0, var = 0;
                for (double v : ref)
                    mean += v / 64;
                for (double v : ref)
                    var += (v - mean) * (v - mean) / 64;
                for (int i = 0; i < 64; ++i) {
                    double z = (ref[i] - mean) / std::sqrt(var + (stage ? 1e-5 : 1e-6));
                    ref[i] = stage ? z * gain[i] + bias[i] : z * (1. + mod[r][64 + i]) + mod[r][i];
                }
            }
            for (int i = 0; i < 64; ++i) {
                const float value = out[1 + r * 64 + i];
                if (!std::isfinite(value) || std::abs(value - ref[i]) > 2e-6) {
                    std::fprintf(stderr, "condition4 case=%d row=%d lane=%d got=%g expected=%g\n",
                                 test, r, i, value, ref[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

struct timing {
    size_t rows;
    std::array<double, 201> us;
    size_t n = 0, k = 0;
    void report() const {
        auto sorted = us;
        std::sort(sorted.begin(), sorted.end());
        if (n)
            std::printf("{\"kernel\":\"avx512_projection\",\"n\":%zu,\"k\":%zu,", n, k);
        else
            std::printf("{\"kernel\":\"avx512_mlp\",");
        std::printf("\"rows\":%zu,\"median_us\":%.9f,"
                    "\"p95_us\":%.9f,\"samples_us\":[",
                    rows, sorted[sorted.size() / 2], sorted[(95 * sorted.size() + 99) / 100 - 1]);
        for (size_t i = 0; i < us.size(); ++i)
            std::printf("%s%.9f", i ? "," : "", us[i]);
        std::puts("]}");
    }
};

template <int Shared> bool check_attention(uint64_t &seed) {
    constexpr int groups = 8, rows = Shared + groups * (3 - Shared);
    for (double scale : {0., .25, 40.}) {
        auto kv = fill(rows * 512 + 1, scale, seed);
        for (bool last : {false, true}) {
            int count = last ? groups : rows;
            int queries = last ? groups : Shared ? rows - 1 : groups * 2;
            auto q = fill(queries * 256 + 1, scale, seed);
            std::vector<float> ref(count * 256, kNan);
            jepa::compact_attention<Shared>(q.data() + 1, kv.data() + 1, ref.data(), groups, last);
            // The live scorer stores Q starting at row G of a 3G-row workspace.
            std::vector<float> data(3 * groups * 256 + 2, kMark);
            auto dst = data.data() + 1;
            auto input = dst + groups * 256;
            std::copy(q.begin() + 1, q.end(), input);
            auto before = data;
            jepa::compact_attention<Shared, jepa::avx512::dot64>(input, kv.data() + 1, dst, groups,
                                                                 last);
            if (data.front() != kMark ||
                !std::equal(data.begin() + 1 + ref.size(), data.end(),
                            before.begin() + 1 + ref.size()) ||
                std::memcmp(dst, ref.data(), ref.size() * sizeof(float)))
                return false;
        }
    }
    return true;
}

bool check_dot64() {
    uint64_t seed = 913;
    auto a = fill(1025, 1, seed), b = fill(1025, 1, seed);
    for (int j = 0; j < 1025; ++j) {
        a[j] = std::ldexp(a[j], int(seed % 201) - 100);
        seed = seed * 6364136223846793005ULL + 1;
    }
    for (int i = 0; i <= 961; i++) {
        auto x = a.data() + i, y = b.data() + i;
        if (jepa::avx512::dot64(x, y) != jepa::attention_dot(x, y, 64))
            return false;
    }
    return check_attention<0>(seed) && check_attention<1>(seed) && check_attention<2>(seed);
}

bool check_compact(std::vector<timing> *profile, double &worst) {
    using namespace jepa::avx512;
    for (const shape &s : {shape{9, 64, 256, 1}, shape{17, 64, 64, 1}, shape{66, 384, 2, 1}})
        if (project_compact(nullptr, nullptr, nullptr, nullptr, s.m, s.n, s.k))
            return false;
    uint64_t seed = 38;
    const shape cases[] = {
        {66, 64, 2, 1}, {66, 64, 64, 1}, {66, 384, 64, 1}, {10, 64, 256, 1}, {17, 64, 256, 1}};
    for (const auto &s : cases) {
        const auto w = fill(s.n * s.k, .15, seed), bias = fill(s.n, .5, seed);
        std::vector<float> panel(w.size());
        pack(w.data(), panel.data(), s.n, s.k);
        const size_t padded = (s.m + 7) / 8 * 8;
        for (const float *b : {static_cast<const float *>(nullptr), bias.data()}) {
            auto x = fill(s.m * s.k, .15, seed);
            x.resize(padded * s.k, kNan);
            std::vector<float> ref(padded * s.n), out(s.m * s.n + 2, kMark);
            for (size_t rows : {padded, s.m}) {
                float *dst = rows == padded ? ref.data() : out.data() + 1;
                auto run = [&] {
                    if (rows == padded)
                        project(x.data(), panel.data(), b, dst, padded, s.n, s.k, 0, 1);
                    else if (!project_compact(x.data(), panel.data(), b, dst, s.m, s.n, s.k))
                        return false;
                    __asm__ __volatile__("" : : "r"(dst) : "memory");
                    return true;
                };
                if (!run())
                    return false;
                if (profile && b) {
                    for (int i = 0; i < 20; ++i)
                        run();
                    profile->push_back({rows, {}, s.n, s.k});
                    using clock = std::chrono::steady_clock;
                    for (double &us : profile->back().us) {
                        const auto t = clock::now();
                        run();
                        us = std::chrono::duration<double, std::micro>(clock::now() - t).count();
                        if (!(us > 0) || !std::isfinite(us))
                            return false;
                    }
                }
            }
            if (out.front() != kMark || out.back() != kMark ||
                !std::equal(out.begin() + 1, out.end() - 1, ref.begin()))
                return false;
            for (size_t r = 0; r < s.m; ++r)
                for (size_t c = 0; c < s.n; ++c) {
                    double expected = b ? b[c] : 0.;
                    for (size_t i = 0; i < s.k; ++i)
                        expected += double(x[r * s.k + i]) * w[c * s.k + i];
                    const float got = out[1 + r * s.n + c];
                    if (!std::isfinite(got))
                        return false;
                    worst = std::max(worst, std::abs(got - expected));
                }
        }
    }
    return worst <= 5e-5;
}

bool check_mlp(uint64_t &seed, double &worst, std::vector<timing> *profile) {
    constexpr size_t width = 64, hidden = 2048;
    auto up = fill(hidden * width, .1, seed), down = fill(width * hidden, .03, seed);
    auto bias = fill(hidden, .5, seed), db = fill(width, .25, seed);
    std::vector<float> p(up.size()), q(down.size());
    jepa::avx512::pack(up.data(), p.data(), hidden, width);
    jepa::avx512::pack(down.data(), q.data(), width, hidden);
    // Match the scorer's 64-byte weight alignment for the timed calls.
    auto aligned = [](const std::vector<float> &src, std::vector<float> &storage) {
        storage.resize(src.size() + 15);
        void *ptr = storage.data();
        size_t space = storage.size() * sizeof(float);
        auto *dst = static_cast<float *>(std::align(64, src.size() * sizeof(float), ptr, space));
        std::copy(src.begin(), src.end(), dst);
        return dst;
    };
    std::vector<float> a, b;
    const float *up_panel = profile ? aligned(p, a) : nullptr;
    const float *down_panel = profile ? aligned(q, b) : nullptr;
    // Retain the padded shapes as controls for both exact prefix sizes.
    for (size_t rows : {8, 16, 24, 32, 48, 64, 96, 192, 12, 18, 10, 17}) {
        std::vector<float> scratch(rows * jepa::avx512::mlp_tile + 2, kMark);
        std::vector<float> output(rows * width + 2, kMark);
        for (double scale : {.25, 1.5}) {
            const auto x = fill(rows * width, scale, seed);
            jepa::avx512::mlp(rows, x.data(), p.data(), bias.data(), q.data(), db.data(),
                              scratch.data() + 1, output.data() + 1);
            if (rows == 10 || rows == 17) {
                // Poison the padded rows so any dependence on them is visible.
                const size_t padded = rows == 10 ? 12 : 18;
                auto extended = x;
                extended.resize(padded * width, kNan);
                std::vector<float> temp(padded * jepa::avx512::mlp_tile), control(padded * width);
                jepa::avx512::mlp(padded, extended.data(), p.data(), bias.data(), q.data(),
                                  db.data(), temp.data(), control.data());
                if (!std::equal(output.begin() + 1, output.end() - 1, control.begin())) {
                    std::fprintf(stderr, "prefix MLP differs from padded control rows=%zu\n", rows);
                    return false;
                }
            }
            if (profile && scale == 1.5 &&
                (rows == 8 || rows == 10 || rows == 12 || rows == 17 || rows == 18 || rows == 24)) {
                const auto expected = output;
                std::fill(output.begin() + 1, output.end() - 1, kNan);
                auto run = [&] {
                    jepa::avx512::mlp(rows, x.data(), up_panel, bias.data(), down_panel, db.data(),
                                      scratch.data() + 1, output.data() + 1);
                    __asm__ __volatile__("" : : "r"(output.data()) : "memory");
                };
                for (int i = 0; i < 20; ++i)
                    run();
                profile->push_back({rows, {}});
                using clock = std::chrono::steady_clock;
                for (double &us : profile->back().us) {
                    const auto start = clock::now();
                    run();
                    us = std::chrono::duration<double, std::micro>(clock::now() - start).count();
                    if (!(us > 0) || !std::isfinite(us))
                        return false;
                }
                if (output != expected)
                    return false;
            }
            if (scratch.front() != kMark || scratch.back() != kMark || output.front() != kMark ||
                output.back() != kMark)
                return false;
            for (size_t r = 0; r < rows; ++r) {
                double mid[hidden];
                for (size_t h = 0; h < hidden; ++h) {
                    double v = bias[h];
                    for (size_t d = 0; d < width; ++d)
                        v += double(x[r * width + d]) * up[h * width + d];
                    mid[h] = .5 * v * std::erfc(-v / std::sqrt(2.));
                }
                for (size_t d = 0; d < width; ++d) {
                    double ref = db[d];
                    for (size_t h = 0; h < hidden; ++h)
                        ref += mid[h] * down[d * hidden + h];
                    const float got = output[1 + r * width + d];
                    if (!std::isfinite(got))
                        return false;
                    worst = std::max(worst, std::abs(ref - got));
                }
            }
        }
    }
    return worst <= 5e-5;
}
} // namespace

int check_projection(bool profile) {
    if (!check_dot64() || !check_gelu_coordinate() || !check_condition())
        return 1;
    const shape cases[] = {{64, 64, 2, 3},    {192, 2048, 64, 8}, {64, 64, 256, 5},
                           {16, 32, 32, 1},   {16, 32, 63, 3},    {40, 96, 63, 7},
                           {64, 64, 129, 5},  {192, 96, 129, 7},  {16, 2048, 129, 5},
                           {40, 64, 2048, 3}, {72, 64, 2, 1},     {72, 64, 64, 1},
                           {72, 384, 64, 1},  {16, 64, 256, 1},   {24, 64, 256, 1}};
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
    std::vector<timing> results;
    if (!check_mlp(state, worst, profile ? &results : nullptr))
        return 1;
    if (!check_compact(profile ? &results : nullptr, worst))
        return 1;
    for (const auto &result : results)
        result.report();
    std::fprintf(profile ? stderr : stdout, "max_abs=%.9g\n", worst);
    return 0;
}
