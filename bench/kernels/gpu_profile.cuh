#pragma once
#include "../../kernels/gpu/backend.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

namespace jepa::bench {
// Device events surround one replay on an isolated stream. A graph batches
// short launches to reduce timer quantization. No data transfers are timed.
struct gpu_profile {
    static constexpr int launches = 32, samples = 120;
    struct result {
        const char *name;
        int rows;
        std::array<double, samples> us;
    };
    bool enabled = false;
    std::vector<result> results;

    struct resources {
        GPU(Stream_t) stream {};
        GPU(Graph_t) graph {};
        GPU(GraphExec_t) exec {};
        GPU(Event_t) begin{}, end {};
        ~resources() {
            if (stream)
                (void)GPU(StreamSynchronize)(stream);
            if (begin)
                (void)GPU(EventDestroy)(begin);
            if (end)
                (void)GPU(EventDestroy)(end);
            if (exec)
                (void)GPU(GraphExecDestroy)(exec);
            if (graph)
                (void)GPU(GraphDestroy)(graph);
            if (stream)
                (void)GPU(StreamDestroy)(stream);
        }
    };

    // Test the first input directly. For the changed input, leave the last
    // replay output in the original guarded buffer for the FP64 comparison.
    template <class Launch> void run(int pass, const char *name, int rows, Launch launch) {
        using kernels::gpu::check;
        if (!enabled || pass == 0) {
            launch(nullptr);
            check(GPU(GetLastError)());
            check(GPU(StreamSynchronize)(nullptr));
            return;
        }
        resources r;
        check(GPU(StreamSynchronize)(nullptr));
        check(GPU(StreamCreateWithFlags)(&r.stream, GPU(StreamNonBlocking)));
        check(GPU(EventCreate)(&r.begin));
        check(GPU(EventCreate)(&r.end));
        check(GPU(StreamBeginCapture)(r.stream, GPU(StreamCaptureModeThreadLocal)));
        for (int i = 0; i < launches; ++i)
            launch(r.stream);
        auto status = GPU(GetLastError)();
        auto captured = GPU(StreamEndCapture)(r.stream, &r.graph);
        check(status);
        check(captured);
#ifdef __HIPCC__
        check(hipGraphInstantiate(&r.exec, r.graph, nullptr, nullptr, 0));
#else
        check(cudaGraphInstantiate(&r.exec, r.graph, 0));
#endif
        for (int i = 0; i < 4; ++i)
            check(GPU(GraphLaunch)(r.exec, r.stream));
        results.push_back({name, rows, {}});
        for (double &us : results.back().us) {
            check(GPU(EventRecord)(r.begin, r.stream));
            check(GPU(GraphLaunch)(r.exec, r.stream));
            check(GPU(EventRecord)(r.end, r.stream));
            check(GPU(EventSynchronize)(r.end));
            float ms = 0;
            check(GPU(EventElapsedTime)(&ms, r.begin, r.end));
            if (!std::isfinite(ms) || ms <= 0)
                throw std::runtime_error("invalid GPU event duration");
            us = 1000. * ms / launches;
        }
    }

    // Publish only after every numerical and guard check succeeds.
    void report() const {
        for (const auto &r : results) {
            auto sorted = r.us;
            std::sort(sorted.begin(), sorted.end());
            const double median = (sorted[samples / 2 - 1] + sorted[samples / 2]) * .5;
            const double p95 = sorted[(95 * samples + 99) / 100 - 1];
            std::printf("{\"kernel\":\"%s\",\"rows\":%d,\"launches\":%d,\"median_us\":%.9f,"
                        "\"p95_us\":%.9f,\"samples_us\":[",
                        r.name, r.rows, launches, median, p95);
            for (int i = 0; i < samples; ++i)
                std::printf("%s%.9f", i ? "," : "", r.us[i]);
            std::puts("]}");
        }
    }
};
} // namespace jepa::bench
