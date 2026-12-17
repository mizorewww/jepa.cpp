// A measured throughput is a floor on the hardware ceiling. It can disprove
// a claimed compute-bound ratio, but never certify that a target was met.
#include "jepa-metal-source.h"
#include <Accelerate/Accelerate.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned N = 1024, workers = 4;
constexpr size_t count = N * N;
struct matrices {
    float *x, *weight, *out;
    std::vector<float> transposed;
    void cpu() {
        if (__builtin_available(macOS 15.0, *)) {
            dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, this, [](void *ctx, size_t i) {
                auto &a = *static_cast<matrices *>(ctx);
                const size_t offset = i * (count / workers);
                if (__builtin_available(macOS 15.0, *)) {
                    auto saved = BLASGetThreading();
                    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N / workers, N, N, 1.f,
                                a.x + offset, N, a.transposed.data(), N, 0.f, a.out + offset, N);
                    BLASSetThreading(saved);
                }
            });
        } else
            throw std::runtime_error("requires macOS 15 or newer");
    }
};
template <class F> void measure(const char *target, matrices &a, F run) {
    using clock = std::chrono::steady_clock;
    constexpr int repeats = 120;
    std::vector<double> times;
    double worst = 0;
    for (int r = -4; r < repeats; ++r) {
        const unsigned row = (r + 4) * 7 % N, col = (r + 4) * 101 % N;
        a.x[row * N] += 0.25f;
        std::fill_n(a.out, count, NAN);
        auto begin = clock::now();
        run();
        double ms = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
        if (r >= 0)
            times.push_back(ms);
        // Include the changed row and sample all four output partitions.
        for (unsigned i = 0; i < 32; ++i) {
            unsigned m = (row + 251 * i) % N, n = (col + 37 * i) % N;
            double ref = 0;
            for (unsigned j = 0; j < N; ++j)
                ref += double(a.x[m * N + j]) * a.weight[n * N + j];
            const double v = a.out[m * N + n];
            if (!std::isfinite(v) || std::abs(v - ref) > 1e-4 + 1e-4 * std::abs(ref))
                throw std::runtime_error("FP32 product mismatch");
            worst = std::max(worst, std::abs(v - ref));
        }
        a.x[row * N] -= 0.25f;
    }
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    double median = (sorted[59] + sorted[60]) / 2;
    // Count only the inner products, excluding one add per output.
    double rate = double(count) * (2 * N - 1) / (median * 1e6);
    std::printf("{\"target\":\"%s\",\"n\":%u,\"max_abs\":%.9g,\"median_ms\":%.9f,\"observed_"
                "gflops\":%.6f,\"samples_ms\":[",
                target, N, worst, median, rate);
    for (size_t i = 0; i < times.size(); ++i)
        std::printf("%s%.9f", i ? "," : "", times[i]);
    std::puts("]}");
}
} // namespace
int main() try {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("Metal unavailable");
        std::fprintf(stderr, "GPU %s\n", device.name.UTF8String);
        auto queue = [device newCommandQueue];
        auto opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            throw std::runtime_error("requires macOS 15 or newer");
        }
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:jepa_metal_source]
                                        options:opts
                                          error:&err];
        if (!lib)
            throw std::runtime_error(err ? err.localizedDescription.UTF8String
                                         : "Metal unavailable");
        auto ps = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"product"]
                                                        error:&err];
        if (!queue || !ps || ps.threadExecutionWidth != 32)
            throw std::runtime_error("unsupported Metal device");
        auto allocate = [&]() {
            auto b = [device newBufferWithLength:count * sizeof(float)
                                         options:MTLResourceStorageModeShared];
            if (!b)
                throw std::runtime_error("allocation failed");
            return b;
        };
        auto x = allocate(), w = allocate(), out = allocate();
        matrices a{(float *)x.contents, (float *)w.contents, (float *)out.contents,
                   std::vector<float>(count)};
        std::mt19937 rng(2026);
        for (size_t i = 0; i < count; ++i) {
            a.x[i] = float(rng() >> 8) * 0x1p-23f - 1.f;
            a.weight[i] = float(rng() >> 8) * 0x1p-23f - 1.f;
        }
        vDSP_mtrans(a.weight, 1, a.transposed.data(), 1, N, N);
        measure("cpu-4", a, [&] { a.cpu(); });
        measure("metal", a, [&] {
            @autoreleasepool {
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1];
                [enc setBuffer:out offset:0 atIndex:2];
                unsigned dims[] = {N, N, N, 1};
                [enc setBytes:dims length:sizeof(dims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32, N / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("product failed");
            }
        });
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
