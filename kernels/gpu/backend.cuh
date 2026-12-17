#pragma once
#include <stdexcept>
#include <string>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define GPU(name) hip##name
#define BLAS(name) hipblas##name
#define TRANS HIPBLAS_OP_T
#define NORMAL HIPBLAS_OP_N
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#define BLAS(name) cublas##name
#define TRANS CUBLAS_OP_T
#define NORMAL CUBLAS_OP_N
#endif

namespace jepa::kernels::gpu {
inline void check(GPU(Error_t) err) {
    if (err != GPU(Success))
        throw std::runtime_error(GPU(GetErrorString)(err));
}
inline void check(BLAS(Status_t) err) {
    if (int(err))
        throw std::runtime_error("GPU BLAS error " + std::to_string(int(err)));
}
} // namespace jepa::kernels::gpu
