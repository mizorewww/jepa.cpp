#include "jepa-metal-source.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {
// The scorer stores partial dot products as [partition, row, output]. Check
// each partition independently so an ordering error cannot cancel in the sum.
void check(id<MTLCommandQueue> queue, id<MTLComputePipelineState> product, unsigned rows,
           unsigned parts) {
    constexpr unsigned width = 64, inner = 256, guard = 64;
    constexpr float sentinel = 123456.f;
    unsigned count = parts * rows * width;
    auto allocate = [&](unsigned size) {
        auto b = [queue.device newBufferWithLength:size * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("Metal buffer allocation failed");
        return b;
    };
    auto x = allocate(rows * inner), w = allocate(width * inner), out = allocate(count + 2 * guard);
    auto *input = static_cast<float *>(x.contents);
    auto *weights = static_cast<float *>(w.contents);
    auto *result = static_cast<float *>(out.contents) + guard;
    std::mt19937 rng(2026);
    auto sample = [&] { return float(rng() >> 8) * 0x1p-24f - .5f; };
    std::generate_n(weights, width * inner, sample);
    double worst = 0;
    for (int pass = 0; pass < 2; ++pass) {
        std::generate_n(input, rows * inner, sample);
        std::fill_n(result - guard, count + 2 * guard, sentinel);
        std::fill_n(result, count, NAN);
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:product];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:guard * sizeof(float) atIndex:2];
        unsigned shape[] = {rows, width, inner, parts};
        [enc setBytes:shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(width / 32, rows / 16, parts)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("Metal projection failed");
        for (unsigned i = 0; i < guard; ++i)
            if ((result - guard)[i] != sentinel || result[count + i] != sentinel)
                throw std::runtime_error("projection overwrote guard");
        for (unsigned i = 0; i < count; ++i) {
            unsigned col = i % width, row = i / width % rows, part = i / width / rows;
            double ref = 0;
            for (unsigned k = part * inner / parts; k < (part + 1) * inner / parts; ++k)
                ref += double(input[row * inner + k]) * weights[col * inner + k];
            double error = std::abs(result[i] - ref);
            if (!std::isfinite(error) || error > 1e-5)
                throw std::runtime_error("incorrect Metal partial dot product");
            worst = std::max(worst, error);
        }
    }
    std::printf("rows=%u parts=%u max_abs=%.9g\n", rows, parts, worst);
}
} // namespace

int main() try {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            options.fastMathEnabled = NO;
        }
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:jepa_metal_source]
                                        options:options
                                          error:&err];
        auto fn = [lib newFunctionWithName:@"product"];
        if (!fn)
            throw std::runtime_error(err ? err.localizedDescription.UTF8String : "missing product");
        auto ps = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!queue || !ps || ps.threadExecutionWidth != 32)
            throw std::runtime_error(err ? err.localizedDescription.UTF8String
                                         : "Metal unavailable");
        for (unsigned rows : {64u, 192u})
            for (unsigned parts : {1u, 4u, 8u})
                check(queue, ps, rows, parts);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
