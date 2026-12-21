#pragma once
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace jepa::runtime {
enum class device { cpu, metal, cuda, hip, other };
enum class policy { automatic, step, resident, specialized, persistent, int8 };
inline bool native_score(policy mode) {
    return mode == policy::specialized || mode == policy::persistent || mode == policy::int8;
}

inline device classify(std::string_view registry) {
    if (registry == "CPU")
        return device::cpu;
    if (registry == "MTL")
        return device::metal;
    if (registry == "CUDA")
        return device::cuda;
    if (registry == "ROCm")
        return device::hip;
    return device::other;
}

inline policy parse_policy(std::string_view name) {
    if (name == "auto")
        return policy::automatic;
    if (name == "step")
        return policy::step;
    if (name == "resident")
        return policy::resident;
    if (name == "specialized")
        return policy::specialized;
    if (name == "persistent")
        return policy::persistent;
    if (name == "int8")
        return policy::int8;
    throw std::invalid_argument(
        "JEPA_SCORE_MODE must be auto, step, resident, specialized, persistent or int8");
}

struct score_shape {
    size_t batch, history, window, horizon, layers, width;
    bool pooled, fp32;
};

inline bool resident_window(size_t history, size_t window, size_t horizon, size_t layers) {
    return history == window && horizon > 1 && horizon <= 16 && layers <= 128 / horizon;
}

inline size_t graph_steps(policy mode, device kind, bool reuse_cpu, const score_shape &s) {
    if (mode == policy::step)
        return 1;
    const bool eligible = s.pooled && resident_window(s.history, s.window, s.horizon, s.layers);
    if (mode == policy::resident) {
        if (!eligible)
            throw std::invalid_argument("unsupported resident score shape");
        return s.horizon;
    }
    if (!eligible)
        return 1;
    if (kind == device::metal)
        return s.horizon;
    if (kind == device::cpu && reuse_cpu && s.batch >= 16 && s.batch % 8 == 0)
        return s.horizon;
    // Keep auto selection narrow until the remaining GPU shapes have parity and latency data.
    if ((kind == device::cuda || kind == device::hip) && s.fp32 && s.width == 64 && s.batch == 64 &&
        s.history == 3 && s.horizon == 8 && s.layers == 2)
        return s.horizon;
    return 1;
}
} // namespace jepa::runtime
