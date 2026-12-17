#include "../common/score.h"
#include "jepa-metal-source.h"
#include "rollout.h"
#import <Metal/Metal.h>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace jepa::kernels {
namespace {
using buffer = id<MTLBuffer>;
using pipeline = id<MTLComputePipelineState>;
using encoder = id<MTLComputeCommandEncoder>;
constexpr unsigned B = 64, D = 64, H = 3, T = 10, W = 2048;
constexpr unsigned splits = 16;

void fail(NSError *error) {
    throw std::runtime_error(error ? error.localizedDescription.UTF8String
                                   : "Metal scorer initialization failed");
}

struct metal_score final : scorer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    pipeline prepare, product, packed_product, fused_mlp, activate, condition, attention, advance,
        draw, update;
    buffer input, cost, history, actions, act, mod[2], state, h, qkv, mixed, hidden, proj, stats,
        noise;
    pipeline rollout = nil;
    buffer rollout_data;
    unsigned rollout_threads = 0;
    predictor64 w;
    std::unordered_map<const float *, buffer> weights;

    buffer alloc(size_t count, bool shared = false) {
        buffer b = [device newBufferWithLength:count * sizeof(float)
                                       options:shared ? MTLResourceStorageModeShared
                                                      : MTLResourceStorageModePrivate];
        if (!b)
            throw std::runtime_error("Metal score buffer allocation failed");
        return b;
    }
    void upload(const float *ptr, size_t count) {
        buffer b = alloc(count, true);
        std::memcpy(b.contents, ptr, count * sizeof(float));
        weights.emplace(ptr, b);
    }
    void layer(affine a, int n, int k, bool transpose = false) {
        const size_t count = size_t(n) * k;
        if (a.format == encoding::f32) {
            // The fused MLP consumes its second matrix as [hidden, output].
            // Only paired FP32 projections use this layout.
            if (transpose) {
                buffer b = alloc(count, true);
                auto *out = static_cast<float *>(b.contents);
                for (int i = 0; i < k; ++i)
                    for (int j = 0; j < n; ++j)
                        out[i * n + j] = a.weight[j * k + i];
                weights.emplace(a.weight, b);
            } else
                upload(a.weight, count);
        } else if (k == 2 && a.format == encoding::f16) {
            // The tiny action input projection is fused with the FP32 state setup.
            buffer b = alloc(count, true);
            for (size_t i = 0; i < count; ++i) {
                _Float16 value;
                std::memcpy(&value, reinterpret_cast<const char *>(a.weight) + 2 * i, 2);
                static_cast<float *>(b.contents)[i] = float(value);
            }
            weights.emplace(a.weight, b);
        } else {
            if (k % 32)
                throw std::invalid_argument("invalid packed Metal row width");
            const size_t bytes = count / 32 *
                                 (a.format == encoding::f16  ? 64
                                  : a.format == encoding::q8 ? 34
                                                             : 18);
            buffer b = alloc((bytes + 3) / 4, true);
            std::memcpy(b.contents, a.weight, bytes);
            weights.emplace(a.weight, b);
        }
        if (a.bias)
            upload(a.bias, n);
    }
    buffer get(const float *p) { return weights.at(p); }
    void pack_rollout() {
        rollout_data = alloc(sizeof(rollout_weights) / sizeof(float), true);
        auto &r = *new (rollout_data.contents) rollout_weights;
        auto copy = [](auto &dst, const float *src) { std::memcpy(dst, src, sizeof(dst)); };
        auto mlp = [&](rollout_mlp &dst, affine up, affine down) {
            copy(dst.up, up.weight);
            copy(dst.bias, up.bias);
            for (unsigned i = 0; i < W; ++i)
                for (unsigned j = 0; j < D; ++j)
                    dst.down[i * D + j] = down.weight[j * W + i];
            copy(dst.output_bias, down.bias);
        };
        copy(r.position, w.position);
        for (unsigned l = 0; l < 2; ++l) {
            auto &dst = r.blocks[l];
            const auto &b = w.block[l];
            copy(dst.modulation_bias, b.modulation.bias);
            copy(dst.attention_gain, b.attention_norm.weight);
            copy(dst.attention_bias, b.attention_norm.bias);
            copy(dst.qkv, b.qkv.weight);
            copy(dst.projection, b.projection.weight);
            copy(dst.projection_bias, b.projection.bias);
            copy(dst.mlp_gain, b.mlp_norm.weight);
            copy(dst.mlp_bias, b.mlp_norm.bias);
            mlp(dst.mlp, b.up, b.down);
        }
        mlp(r.head, w.up, w.down);
        copy(r.gain, w.norm.weight);
        copy(r.bias, w.norm.bias);
    }
    explicit metal_score(const predictor64 &weights, bool persistent) : w(weights) {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueue];
            if (!queue || ![device supportsFamily:MTLGPUFamilyApple7])
                throw std::runtime_error("Metal score requires Apple GPU family 7 or later");
            MTLCompileOptions *options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) {
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
                options.fastMathEnabled = NO;
            }
            NSError *error = nil;
            NSString *source = [NSString stringWithUTF8String:jepa_metal_source];
            if (persistent)
                source = [source
                    stringByAppendingString:[NSString stringWithUTF8String:jepa_metal_rollout]];
            auto lib = [device newLibraryWithSource:source options:options error:&error];
            if (!lib)
                fail(error);
            auto compile = [&](NSString *name) {
                auto fn = [lib newFunctionWithName:name];
                if (!fn)
                    fail(nil);
                NSError *err = nil;
                auto ps = [device newComputePipelineStateWithFunction:fn error:&err];
                if (!ps || ps.threadExecutionWidth != 32)
                    fail(err);
                return ps;
            };
            prepare = compile(@"prepare");
            product = compile(@"product");
            if (persistent) {
                rollout = compile(@"persistent_rollout");
                rollout_threads = 512;
                while (rollout_threads > rollout.maxTotalThreadsPerThreadgroup)
                    rollout_threads /= 2;
                if (rollout_threads < 32)
                    fail(nil);
            }
            packed_product = compile(@"packed_product");
            fused_mlp = compile(@"fused_mlp");
            activate = compile(@"activate");
            condition = compile(@"condition");
            attention = compile(@"attention");
            advance = compile(@"advance");
            draw = compile(@"draw_plans");
            update = compile(@"update_plans");
            stats = alloc(32, true);
            noise = alloc(32 * 64 * 16, true);
            input = alloc(H * D + 4 + B * 8 * 2 + D, true);
            cost = alloc(B, true);
            history = alloc(H * B * D);
            actions = alloc(T * B * D);
            act = alloc(T * B * D);
            state = alloc(H * B * D);
            h = alloc(H * B * D);
            qkv = alloc(H * B * 768);
            mixed = alloc(H * B * 256);
            if (w.up.format != encoding::f32 || w.down.format != encoding::f32)
                hidden = alloc(H * B * W);
            proj = alloc(H * B * D * splits);
            if (!persistent)
                upload(w.position, H * D);
            layer(w.action_in, D, 2);
            layer(w.action_out, D, D);
            for (unsigned l = 0; l < 2; ++l) {
                const auto &b = w.block[l];
                mod[l] = alloc(T * B * 384);
                layer(b.modulation, 384, D);
                if (persistent)
                    continue;
                layer(b.attention_norm, D, 1);
                layer(b.qkv, 768, D);
                layer(b.projection, D, 256);
                layer(b.mlp_norm, D, 1);
                if (!hidden && (b.up.format != encoding::f32 || b.down.format != encoding::f32))
                    hidden = alloc(H * B * W);
                layer(b.up, W, D);
                layer(b.down, D, W, b.up.format == encoding::f32);
            }
            if (persistent) {
                pack_rollout();
                return;
            }
            layer(w.norm, D, 1);
            layer(w.up, W, D);
            layer(w.down, D, W, w.up.format == encoding::f32);
        }
    }
    static void bind(encoder enc, pipeline ps, std::initializer_list<buffer> args) {
        [enc setComputePipelineState:ps];
        unsigned i = 0;
        for (auto b : args)
            [enc setBuffer:b offset:0 atIndex:i++];
    }
    static void run(encoder enc, unsigned count) {
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void mm(encoder enc, unsigned m, unsigned n, unsigned k, buffer x, affine a, buffer y,
            unsigned parts = 1) {
        bind(enc, a.format == encoding::f32 ? product : packed_product, {x, get(a.weight), y});
        if (a.format != encoding::f32) {
            const auto format = static_cast<uint32_t>(a.format);
            [enc setBytes:&format length:sizeof(format) atIndex:4];
        }
        unsigned params[] = {m, n, k, parts};
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n / 32, m / 16, parts)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void bias(encoder enc, buffer x, affine w, unsigned rows, unsigned width) {
        bind(enc, activate, {x, get(w.bias)});
        [enc setBytes:&width length:sizeof(width) atIndex:2];
        run(enc, rows * width);
    }
    void mlp(encoder enc, unsigned rows, affine up, affine down) {
        if (up.format == encoding::f32 && down.format == encoding::f32) {
            bind(enc, fused_mlp, {h, get(up.weight), get(up.bias), get(down.weight), proj});
            unsigned cfg[] = {rows, splits};
            [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rows / 8, splits, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        mm(enc, rows, W, D, h, up, hidden);
        bias(enc, hidden, up, rows, W);
        mm(enc, rows, D, W, hidden, down, proj, splits);
    }
    void encode_score(encoder enc) {
        bind(enc, prepare,
             {input, history, actions, get(w.action_in.weight), get(w.action_in.bias)});
        run(enc, T * B * D);
        mm(enc, T * B, D, D, actions, w.action_out, act);
        bias(enc, act, w.action_out, T * B, D);
        for (int l = 0; l < 2; ++l)
            mm(enc, T * B, 384, D, act, w.block[l].modulation, mod[l]);
        if (rollout) {
            bind(enc, rollout,
                 {rollout_data, input, history, mod[0], mod[1], state, h, qkv, mixed, proj, cost});
            [enc setBytes:&splits length:sizeof(splits) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(B / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(rollout_threads, 1, 1)];
            return;
        }
        for (unsigned t = 0; t < 8; ++t) {
            for (unsigned l = 0; l < 2; ++l) {
                auto &b = w.block[l];
                unsigned rows = l ? B : H * B;
                // Without splitting K the 64-channel projection would launch
                // just 24 or 8 SIMD groups. The residual already reduces the
                // partial rows, using the same workspace as the wider MLP.
                constexpr unsigned projection_parts[] = {4, 8};
                static_assert(projection_parts[0] <= splits && projection_parts[1] <= splits);
                auto norm = [&](unsigned branch, affine weights, const float *bias) {
                    bind(enc, condition,
                         {state, h, proj, get(bias), mod[l], get(b.modulation.bias),
                          get(weights.weight), get(weights.bias), get(w.position), history, mod[1],
                          get(w.block[1].modulation.bias)});
                    unsigned cfg[] = {branch, l, t, branch == 2 ? splits : projection_parts[l]};
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
                    run(enc, (branch ? rows : H * B) * 32);
                };
                if (!l)
                    norm(0, b.attention_norm, b.projection.bias);
                mm(enc, H * B, 768, D, h, b.qkv, qkv);
                bind(enc, attention, {qkv, mixed});
                [enc setBytes:&l length:sizeof(l) atIndex:2];
                run(enc, rows * 128);
                mm(enc, rows, D, 256, mixed, b.projection, proj, projection_parts[l]);
                norm(1, b.mlp_norm, b.projection.bias);
                mlp(enc, rows, b.up, b.down);
                norm(2, l ? w.norm : w.block[1].attention_norm, b.down.bias);
            }
            mlp(enc, B, w.up, w.down);
            bind(enc, advance, {history, proj, get(w.down.bias), input, cost});
            unsigned cfg[] = {t == 7, splits};
            [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
            run(enc, B * 32);
        }
    }
    bool plan(const float *states, const float *past, const float *goal, plan_config p,
              uint32_t iterations, float *result) override {
        @autoreleasepool {
            if (p.replay) {
                // Match the host planner's Gaussian stream before device-side FP32 updates.
                std::mt19937_64 rng((uint64_t(p.seed_hi) << 32) | p.seed_lo);
                std::normal_distribution<double> normal;
                auto *z = static_cast<float *>(noise.contents);
                for (size_t i = 0; i < iterations * 64 * 16; ++i)
                    z[i] = float(normal(rng));
            }
            auto *data = static_cast<float *>(input.contents);
            std::memcpy(data, states, H * D * sizeof(float));
            std::memcpy(data + H * D, past, 4 * sizeof(float));
            std::memcpy(data + H * D + 4 + B * 8 * 2, goal, D * sizeof(float));
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc)
                fail(nil);
            for (p.iteration = 0; p.iteration < iterations; ++p.iteration) {
                bind(enc, draw, {input, stats, noise});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                run(enc, 64 * 16);
                encode_score(enc);
                bind(enc, update, {input, cost, stats});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                fail(cmd.error);
            std::memcpy(result, stats.contents, 16 * sizeof(float));
            return true;
        }
    }
    void score(const float *states, const float *past, const float *plans, const float *goal,
               float *costs) override {
        @autoreleasepool {
            auto *data = static_cast<float *>(input.contents);
            std::memcpy(data, states, H * D * sizeof(float));
            std::memcpy(data + H * D, past, 4 * sizeof(float));
            std::memcpy(data + H * D + 4, plans, B * 8 * 2 * sizeof(float));
            std::memcpy(data + H * D + 4 + B * 8 * 2, goal, D * sizeof(float));
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc)
                fail(nil);
            encode_score(enc);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                fail(cmd.error);
            std::memcpy(costs, cost.contents, B * sizeof(float));
        }
    }
};
} // namespace
std::unique_ptr<scorer> make_metal_scorer(const predictor64 &weights, bool persistent) {
    return std::make_unique<metal_score>(weights, persistent);
}
} // namespace jepa::kernels
