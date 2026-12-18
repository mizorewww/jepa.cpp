// Standalone Zen 4 probe. Select the scorer revision with -I<source-root>.
// Compile with -mavx512f -mfma on the target machine.
#include "kernels/cpu/short_attention.h"
#ifndef JEPA_BASELINE_ATTENTION
#include "kernels/cpu/x86/attention.h"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int groups = 8;
template <int Shared> void run(const float *q, const float *kv, float *out, bool last) {
#ifdef JEPA_BASELINE_ATTENTION
    jepa::compact_attention<Shared>(q, kv, out, groups, last);
#else
    jepa::compact_attention<Shared, jepa::avx512::dot64>(q, kv, out, groups, last);
#endif
    // Retain every output store even across identical repetitions.
    __asm__ __volatile__("" : : "r"(out) : "memory");
}

template <int Shared> bool profile(bool last) {
    constexpr int rows = Shared + (3 - Shared) * groups;
    const int queries = last ? groups : Shared ? rows - 1 : groups * 2;
    std::vector<float> q(queries * 256), kv(rows * 512), out((last ? groups : rows) * 256);
    uint32_t state = 42;
    auto next = [&] {
        state = 1664525u * state + 1013904223u;
        return float(state >> 8) * 0x1p-23f - 1.f;
    };
    std::generate(q.begin(), q.end(), next);
    std::generate(kv.begin(), kv.end(), next);
    auto launch = [&] { run<Shared>(q.data(), kv.data(), out.data(), last); };
    for (int i = 0; i < 32; ++i)
        launch();
    std::array<double, 120> samples;
    using clock = std::chrono::steady_clock;
    for (double &us : samples) {
        auto start = clock::now();
        for (int i = 0; i < 32; ++i)
            launch();
        us = std::chrono::duration<double, std::micro>(clock::now() - start).count() / 32;
    }
    uint64_t hash = 14695981039346656037ULL;
    for (float value : out) {
        if (!std::isfinite(value))
            return false;
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    std::printf("{\"shared\":%d,\"last\":%s,\"output_hash\":\"%016llx\",\"samples_us\":[", Shared,
                last ? "true" : "false", static_cast<unsigned long long>(hash));
    for (size_t i = 0; i < samples.size(); ++i)
        std::printf("%s%.9f", i ? "," : "", samples[i]);
    std::puts("]}");
    return true;
}
} // namespace
int main() {
    for (bool last : {false, true})
        if (!profile<2>(last) || !profile<1>(last) || !profile<0>(last))
            return 1;
    return 0;
}
