// A measured throughput is a floor on the hardware ceiling. It can disprove
// a claimed compute-bound ratio, but never certify that a target was met.
#include "jepa-metal-source.h"
#include "product.h"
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
using namespace jepa::product;
constexpr unsigned workers = 4;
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
