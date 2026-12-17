#include "../../kernels/gpu/backend.cuh"
#include "../../kernels/gpu/projection.cuh"
#include "product.h"
#include <cstring>
#include <random>
#include <string>

#ifdef __HIPCC__
#include <hipblas/hipblas.h>
#define BLAS(name) hipblas##name
#define TRANS HIPBLAS_OP_T
#define NORMAL HIPBLAS_OP_N
#else
#include <cublas_v2.h>
#define BLAS(name) cublas##name
#define TRANS CUBLAS_OP_T
#define NORMAL CUBLAS_OP_N
#endif

namespace {
using namespace jepa::product;
using jepa::kernels::gpu::check;
inline void check(BLAS(Status_t) err) {
    if (int(err))
        throw std::runtime_error("GPU BLAS error " + std::to_string(int(err)));
}
constexpr size_t bytes = count * sizeof(float);
struct inputs {
    float *x, *weight, *out;
};
struct resources {
    BLAS(Handle_t) blas {};
    GPU(Stream_t) stream {};
    inputs d{};
    ~resources() {
        if (stream)
            (void)GPU(StreamSynchronize)(stream);
        if (blas)
            (void)BLAS(Destroy)(blas);
        if (stream)
            (void)GPU(StreamDestroy)(stream);
        for (auto ptr : {d.x, d.weight, d.out})
            if (ptr)
                (void)GPU(Free)(ptr);
    }
};
} // namespace
int main(int argc, char **argv) try {
    const bool tiled = argc == 2 && !std::strcmp(argv[1], "--tiled");
    const bool packed = argc == 2 && !std::strcmp(argv[1], "--packed");
    const bool wide = argc == 2 && !std::strcmp(argv[1], "--wide");
    if (argc > 1 && !tiled && !packed && !wide)
        throw std::invalid_argument("usage: jepa-gpu-product [--tiled|--packed|--wide]");
    resources r;
#ifdef __HIPCC__
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    check(GPU(GetDeviceProperties)(&prop, 0));
    std::fprintf(stderr, "GPU %s\n", prop.name);
    check(GPU(StreamCreateWithFlags)(&r.stream, GPU(StreamNonBlocking)));
    check(BLAS(Create)(&r.blas));
    check(BLAS(SetStream)(r.blas, r.stream));
#ifdef __HIPCC__
    const char *target = "hip";
#else
    const char *target = "cuda";
    check(cublasSetMathMode(r.blas, CUBLAS_PEDANTIC_MATH));
#endif
    auto &d = r.d;
    for (auto ptr : {&d.x, &d.weight, &d.out})
        check(GPU(Malloc)(reinterpret_cast<void **>(ptr), bytes));
    std::vector<float> x(count), w(count), out(count);
    inputs host{x.data(), w.data(), out.data()};
    std::mt19937 rng(2026);
    for (size_t i = 0; i < count; ++i) {
        host.x[i] = float(rng() >> 8) * 0x1p-23f - 1.f;
        host.weight[i] = float(rng() >> 8) * 0x1p-23f - 1.f;
    }
    auto upload = [&](float *dst, const float *src) {
        check(GPU(MemcpyAsync)(dst, src, bytes, GPU(MemcpyHostToDevice), r.stream));
    };
    std::vector<float> transpose;
    if (packed) {
        transpose.resize(count);
        for (unsigned i = 0; i < N; ++i)
            for (unsigned j = 0; j < N; ++j)
                transpose[i * N + j] = host.weight[j * N + i];
    }
    upload(d.weight, packed ? transpose.data() : host.weight);
    auto label = std::string(target) + (packed  ? "-packed"
                                        : tiled ? "-tiled"
                                        : wide  ? "-wide"
                                                : "");
    const float alpha = 1, beta = 0;
    measure(
        label.c_str(), host,
        [&] {
            if (wide) {
                jepa::kernels::gpu::tiled_projection<N, N, 1, false, true>
                    <<<dim3(N / 128, N / 128), 256, 0, r.stream>>>(d.x, d.weight, d.out, N);
                check(GPU(GetLastError)());
            } else if (tiled) {
                jepa::kernels::gpu::tiled_projection<N, N, 1>
                    <<<dim3(N / 32, N / 32), 64, 0, r.stream>>>(d.x, d.weight, d.out, N);
                check(GPU(GetLastError)());
            } else
                check(BLAS(Sgemm)(r.blas, packed ? NORMAL : TRANS, NORMAL, N, N, N, &alpha,
                                  d.weight, N, d.x, N, &beta, d.out, N));
            check(GPU(StreamSynchronize)(r.stream));
        },
        [&] {
            upload(d.x, host.x);
            upload(d.out, host.out);
            check(GPU(StreamSynchronize)(r.stream));
        },
        [&] {
            check(GPU(MemcpyAsync)(host.out, d.out, bytes, GPU(MemcpyDeviceToHost), r.stream));
            check(GPU(StreamSynchronize)(r.stream));
        });
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
