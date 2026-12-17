#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace jepa::bench {
// One serial encoder per command buffer. The same input, weights and
// guarded output stay resident across all dispatches in a sample.
// An optional selector can rebind disjoint slices for in-place updates.
struct metal_profile {
    static constexpr unsigned launches = 32, samples = 120;
    struct result {
        const char *name;
        unsigned rows, parts;
        std::array<double, samples> us;
        double max_abs;
    };
    bool enabled = false;
    std::vector<result> results;

    template <class Bind, class Select = std::nullptr_t>
    void run(id<MTLCommandQueue> queue, bool changed, const char *name, unsigned rows,
             unsigned parts, MTLSize grid, unsigned threads, Bind bind, Select select = nullptr) {
        const bool measure = enabled && changed;
        if (measure)
            results.push_back({name, rows, parts, {}, 0});
        constexpr unsigned warmup = 4;
        for (unsigned i = 0; i < (measure ? warmup + samples : 1); ++i) {
            @autoreleasepool {
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                bind(enc);
                for (unsigned j = 0; j < (measure ? launches : 1); ++j) {
                    if constexpr (!std::is_same_v<Select, std::nullptr_t>)
                        select(enc, j);
                    [enc dispatchThreadgroups:grid
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("Metal dispatch failed");
                if (measure && i >= warmup) {
                    double us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / launches;
                    if (!std::isfinite(us) || us <= 0)
                        throw std::runtime_error("invalid Metal command buffer interval");
                    results.back().us[i - warmup] = us;
                }
            }
        }
    }

    // Record the error across both inputs. Emit nothing until every
    // reference comparison, guard and reduction-order check has passed.
    void checked(double worst) {
        if (enabled)
            results.back().max_abs = worst;
    }
    void report() const {
        for (const auto &r : results) {
            auto sorted = r.us;
            std::sort(sorted.begin(), sorted.end());
            const double median = (sorted[samples / 2 - 1] + sorted[samples / 2]) * .5;
            const double p95 = sorted[(95 * samples + 99) / 100 - 1];
            std::printf("{\"kernel\":\"%s\",\"rows\":%u,\"parts\":%u,\"launches\":%u,"
                        "\"median_us\":%.9f,\"p95_us\":%.9f,\"max_abs\":%.9g,\"samples_us\":[",
                        r.name, r.rows, r.parts, launches, median, p95, r.max_abs);
            for (unsigned i = 0; i < samples; ++i)
                std::printf("%s%.9f", i ? "," : "", r.us[i]);
            std::puts("]}");
        }
    }
};
} // namespace jepa::bench
