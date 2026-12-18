#pragma once
#include "cycles.h"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#ifdef __linux__
#include <filesystem>
#endif

// Diagnostic for a fixed CPU team. Open one pinned event per task after
// warmup. The caller is read last at entry and first at exit, while the
// other workers are idle outside the synchronous score.
class team_cycles {
    std::vector<int> tasks;
    std::vector<std::unique_ptr<cycle_counter>> events;
    std::vector<cycle_counter::reading> samples;

    static std::vector<int> members() {
#ifdef __linux__
        std::vector<int> ids;
        for (const auto &entry : std::filesystem::directory_iterator("/proc/self/task"))
            ids.push_back(std::stoi(entry.path().filename().string()));
        std::sort(ids.begin(), ids.end());
        const auto caller = std::find(ids.begin(), ids.end(), int(syscall(SYS_gettid)));
        if (caller == ids.end())
            throw std::runtime_error("missing caller in CPU team");
        std::iter_swap(ids.begin(), caller);
        return ids;
#else
        throw std::runtime_error("team cycles require Linux perf events");
#endif
    }

  public:
    team_cycles(int threads, size_t runs) : tasks(members()) {
        if (tasks.size() != size_t(threads))
            throw std::runtime_error("CPU team task count differs from requested workers");
        if (runs > samples.max_size() / tasks.size())
            throw std::invalid_argument("team cycle sample count exceeds capacity");
        samples.resize(runs * tasks.size());
        for (int tid : tasks)
            events.push_back(std::make_unique<cycle_counter>(true, tid));
    }

    void begin(size_t index) {
        for (size_t j = tasks.size(); j-- > 0;)
            samples[index * tasks.size() + j] = events[j]->read_event();
    }
    void end(size_t index) {
        for (size_t j = 0; j < tasks.size(); ++j) {
            auto &start = samples[index * tasks.size() + j];
            const auto stop = events[j]->read_event();
            if (stop.count <= start.count || stop.running_ns <= start.running_ns) {
                const auto field = stop.count <= start.count ? "user cycles" : "running time";
                throw std::runtime_error("CPU sample " + std::to_string(index) + " worker " +
                                         std::to_string(j) + " non-increasing " + field);
            }
            start = {stop.count - start.count, stop.running_ns - start.running_ns};
        }
    }

    void report() const {
        if (members() != tasks)
            throw std::runtime_error("CPU team changed during benchmark");
        for (size_t i = 0; i < samples.size(); i += tasks.size()) {
            std::printf("team_sample=%zu user_cycles=", i / tasks.size());
            for (size_t j = 0; j < tasks.size(); ++j)
                std::printf("%s%llu", j ? "," : "",
                            static_cast<unsigned long long>(samples[i + j].count));
            std::printf("\nteam_runtime=%zu running_ns=", i / tasks.size());
            for (size_t j = 0; j < tasks.size(); ++j)
                std::printf("%s%llu", j ? "," : "",
                            static_cast<unsigned long long>(samples[i + j].running_ns));
            std::printf("\n");
        }
    }
};
