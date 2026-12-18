#include "../kernels/cpu/score.h"
#include <cstdint>
#include <cstdio>

using namespace jepa::kernels::cpu;

// Check all six regions against the scorer's independent row counts. Walk
// across worker boundaries too, so overlap or unreported gaps fail the test.
template <int Width> bool check(int workers, int actions) {
    activation_storage<Width> storage(workers, actions);
    if (storage.buffers.size() != static_cast<size_t>(workers))
        return false;
    const int rows = 64 / workers * 3;
    float *base = storage.buffers.front().mixed;
    float *next = base;
    auto region = [&](float *data, int count) {
        if (data != next || reinterpret_cast<std::uintptr_t>(data) % 64)
            return false;
        data[0] = 1;
        data[count - 1] = 2;
        next += count;
        return true;
    };
    for (auto &v : storage.buffers) {
        if (!region(v.mixed, std::max(rows * 256, actions * 64)) ||
            !region(v.hidden, std::max(rows * Width, actions * 64)) ||
            !region(v.mod[0], actions * 384) || !region(v.mod[1], actions * 384) ||
            !region(v.history, rows * 64) || !region(v.x, rows * 64) ||
            v.conditioned() != v.mixed || v.mlp_output() != v.mixed + rows * 64 ||
            v.mlp_output() + rows * 64 > v.hidden)
            return false;
    }
    return storage.workspace_bytes() == static_cast<size_t>(next - base) * sizeof(float);
}

int main() {
    for (int n = 1; n <= 64; n *= 2) {
        const int plans = 64 / n;
        if (!check<2048>(n, 2 + 8 * plans) || !check<2048>(n, 10 * plans) ||
            (n <= 8 && !check<512>(n, (n == 8 ? 2 : 8) + 8 * plans))) {
            std::fprintf(stderr, "invalid activation layout for %d workers\n", n);
            return 1;
        }
    }
}
