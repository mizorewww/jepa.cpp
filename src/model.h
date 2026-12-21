#pragma once
#include "jepa.h"
#include <cstdio>
#include <ggml-cpp.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace jepa {
struct device_weights;
}
namespace jepa::kernels::cpu {
struct panels;
struct avx2_panels;
struct int8_panels;
struct vnni_panels;
}

using weights = std::unordered_map<std::string, ggml_tensor *>;
struct jepa_model {
    jepa_config cfg{};
    jepa_hierarchy hierarchy{1, 0, 1, 1};
    uint32_t sequence_depth = 0, sequence_heads = 0;
    bool state_mlp = false, final_norm = false;
    float eps = 0;
    uint32_t frames = 1, tubelet = 1;
    bool rope = false, ac = false, normalize = false;
    uint32_t width = 0, patches = 1, pool = 1;
    bool token = false, factorized = false, residual = false, identity = false;
    bool silu = false;
    ggml_context_ptr storage;
    weights tensors;
    // Each build has at most one native CPU packing format. Live
    // scorers own the panels, so an idle model retains no packed copy.
    mutable std::mutex panel_mutex;
    mutable std::weak_ptr<const jepa::kernels::cpu::panels> cpu_panels;
    mutable std::weak_ptr<const jepa::kernels::cpu::avx2_panels> cpu_avx2_panels;
    mutable std::weak_ptr<const jepa::kernels::cpu::int8_panels> cpu_int8_panels;
    mutable std::weak_ptr<const jepa::kernels::cpu::vnni_panels> cpu_vnni_panels;
    mutable std::mutex upload_mutex;
    mutable std::unordered_map<ggml_backend_dev_t, std::weak_ptr<const jepa::device_weights>>
        uploads;
};

namespace jepa {
extern thread_local char error[512];

template <class F> int call(F fn) noexcept {
    try {
        fn();
        error[0] = 0;
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, sizeof error, "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof error, "unexpected runtime error");
    }
    return -1;
}
inline void require(bool condition, const char *message) {
    if (!condition)
        throw std::invalid_argument(message);
}
} // namespace jepa
