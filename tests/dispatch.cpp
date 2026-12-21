#include "../src/runtime/dispatch.h"

using namespace jepa::runtime;

int main() {
    if (!native_score(parse_policy("persistent")) || !native_score(parse_policy("specialized")) ||
        !native_score(parse_policy("int8")) || native_score(parse_policy("resident")) ||
        native_score(policy::automatic))
        return 8;
    const score_shape target{64, 3, 3, 8, 2, 64, true, true};
    for (auto gpu : {classify("CUDA"), classify("ROCm")}) {
        auto check = [&](score_shape s) { return graph_steps(policy::automatic, gpu, false, s); };
        if (check(target) != 8 || graph_steps(parse_policy("step"), gpu, false, target) != 1)
            return 1;
        auto s = target;
        s.batch = 16;
        if (check(s) != 1 || graph_steps(policy::resident, gpu, false, s) != 8)
            return 2;
        s = target;
        s.fp32 = false;
        if (check(s) != 1)
            return 3;
    }
    if (graph_steps(policy::automatic, classify("Vulkan"), false, target) != 1 ||
        graph_steps(policy::automatic, classify("CPU"), true, target) != 8 ||
        graph_steps(policy::automatic, classify("CPU"), false, target) != 1 ||
        graph_steps(policy::automatic, classify("MTL"), false, target) != 8)
        return 4;
    for (auto s :
         {score_shape{64, 2, 3, 8, 2, 64, true, true}, score_shape{64, 3, 3, 8, 2, 64, false, true},
          score_shape{64, 3, 3, 17, 2, 64, true, true},
          score_shape{64, 3, 3, 8, 17, 64, true, true}}) {
        if (graph_steps(policy::automatic, device::metal, false, s) != 1)
            return 5;
        try {
            graph_steps(policy::resident, device::cuda, false, s);
            return 6;
        } catch (const std::invalid_argument &) {
        }
    }
    try {
        parse_policy("typo");
        return 7;
    } catch (const std::invalid_argument &) {
    }
}
