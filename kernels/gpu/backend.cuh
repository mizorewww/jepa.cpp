#pragma once
#include <stdexcept>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#endif

namespace jepa::kernels::gpu {
inline void check(GPU(Error_t) err) {
    if (err != GPU(Success))
        throw std::runtime_error(GPU(GetErrorString)(err));
}
} // namespace jepa::kernels::gpu
