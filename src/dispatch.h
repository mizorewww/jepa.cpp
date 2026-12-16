#pragma once
#ifdef JEPA_AVX512
#include "graph.h"

namespace jepa {
// This guard must be compiled for the baseline ISA, outside the kernel TU.
inline bool has_avx512() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
}
tensor packed_linear(graph &f, tensor x, tensor weight, tensor bias, bool activate);
tensor modulated_norm64(graph &f, tensor x, tensor scale, tensor shift, tensor gain, tensor bias);
} // namespace jepa
#endif
