#pragma once
#include <memory>
#include <mutex>

namespace jepa::kernels::gpu {
struct packed_weights;

// One cache per immutable device upload. Scorers retain strong ownership
// until their graphs and streams are retired. No lookup during replay.
struct panel_cache {
    std::mutex mutex;
    std::weak_ptr<const packed_weights> entry;
};
} // namespace jepa::kernels::gpu
