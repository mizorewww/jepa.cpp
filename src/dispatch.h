#pragma once
#if defined(JEPA_AVX512) || defined(JEPA_AVX2)
#include "graph.h"

namespace jepa {
#ifdef JEPA_AVX512
// This guard must be compiled for the baseline ISA, outside the kernel TU.
inline bool has_avx512() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
}
inline bool has_avx512_vnni() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("fma");
}
tensor packed_linear(graph &f, tensor x, tensor weight, tensor bias, bool activate);
tensor modulated_norm64(graph &f, tensor x, tensor scale, tensor shift, tensor gain, tensor bias);
#endif
#ifdef JEPA_AVX2
inline bool has_avx2() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
tensor packed_linear_avx2(graph &f, tensor x, tensor weight, tensor bias, bool activate);
tensor modulated_norm64_avx2(graph &f, tensor x, tensor scale, tensor shift, tensor gain,
                             tensor bias);
#endif
} // namespace jepa
#endif
