#include "../kernels/cpu/team.h"
#include <array>
#include <atomic>

int main() {
    for (int n : {1, 2, 4, 8}) {
        jepa::kernels::cpu::team pool(n);
        for (int step = 1; step <= 500; ++step) {
            struct job {
                int increment;
                std::array<std::atomic<int>, 8> calls;
            } work{};
            work.increment = step;
            for (auto &v : work.calls)
                v = 0;
            pool.apply(&work, [](void *data, int i) noexcept {
                auto &current = *static_cast<job *>(data);
                current.calls[i] += current.increment;
            });
            for (int i = 0; i < 8; ++i)
                if (work.calls[i] != (i < n ? step : 0))
                    return 1;
        }
    }
}
