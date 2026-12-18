#include "../common/score.h"
#include "jepa-metal-source.h"
#include "mlp.h"
#include "projection.h"
#include "rollout.h"
#import <Metal/Metal.h>
#ifdef JEPA_METAL_TIMING
#include <time.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace jepa::kernels {
namespace {
using buffer = id<MTLBuffer>;
using pipeline = id<MTLComputePipelineState>;
using encoder = id<MTLComputeCommandEncoder>;
constexpr unsigned B = 64, D = 64, H = 3, W = 2048;
constexpr unsigned splits = 16;

void fail(NSError *error) {
    throw std::runtime_error(error ? error.localizedDescription.UTF8String
                                   : "Metal scorer initialization failed");
}

struct score_encoder {
    encoder direct;

    void bind(pipeline ps, std::initializer_list<buffer> args) {
        [direct setComputePipelineState:ps];
        unsigned i = 0;
        for (auto b : args)
            [direct setBuffer:b offset:0 atIndex:i++];
    }
    template <class T> void constant(unsigned index, const T &value) {
        [direct setBytes:&value length:sizeof(value) atIndex:index];
    }
    void groups(MTLSize grid, unsigned width) {
        [direct dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }
    void run(unsigned count) {
        [direct dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
};

// The non-persistent schedule is fixed for the lifetime of a context.
// Store no user values here. Inputs, goals and plans change in place.
struct recorded_score {
    // Five setup commands, then 15 per step. Three packed MLPs per
    // step can each require two additional commands for activation and reduction.
    static constexpr unsigned capacity = 5 + 8 * (15 + 3 * 2);
    static constexpr unsigned alignment = 256;
    id<MTLIndirectCommandBuffer> list = nil;
    id<MTLIndirectComputeCommand> current = nil;
    NSMutableSet<id<MTLResource>> *resources = nil;
    // The set belongs to this scorer's private queue, never to shared pipelines.
    id residency = nil;
    buffer constants = nil;
    unsigned count = 0, bytes = 0, fixed_products = 0;

    bool create(id<MTLDevice> device) {
        auto desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers = NO;
        desc.inheritPipelineState = NO;
        desc.maxKernelBufferBindCount = 13;
        list = [device newIndirectCommandBufferWithDescriptor:desc
                                              maxCommandCount:capacity
                                                      options:MTLResourceStorageModeShared];
        // At most two constants per dispatch (shape and packed format).
        constants = [device newBufferWithLength:2 * capacity * alignment
                                        options:MTLResourceStorageModeShared];
        resources = [NSMutableSet new];
        if (!list || !constants || !resources) {
            list = nil;
            constants = nil;
            resources = nil;
            return false;
        }
        [resources addObject:constants];
        return true;
    }
    void bind(pipeline ps, std::initializer_list<buffer> args) {
        if (count >= capacity)
            throw std::logic_error("Metal score command capacity exceeded");
        current = [list indirectComputeCommandAtIndex:count++];
        if (!current)
            fail(nil);
        [current setComputePipelineState:ps];
        // Consecutive projections reuse the same activation and partial buffers.
        [current setBarrier];
        unsigned i = 0;
        for (auto b : args) {
            [resources addObject:b];
            [current setKernelBuffer:b offset:0 atIndex:i++];
        }
    }
    template <class T> void constant(unsigned index, const T &value) {
        static_assert(sizeof(T) <= alignment);
        if (bytes + sizeof(T) > constants.length)
            throw std::logic_error("Metal score constant capacity exceeded");
        std::memcpy(static_cast<char *>(constants.contents) + bytes, &value, sizeof(T));
        [current setKernelBuffer:constants offset:bytes atIndex:index];
        bytes += alignment;
    }
    void groups(MTLSize grid, unsigned width) {
        [current concurrentDispatchThreadgroups:grid
                          threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }
    void run(unsigned n) {
        if (n % 128)
            throw std::logic_error("Metal score needs whole threadgroups");
        groups(MTLSizeMake(n / 128, 1, 1), 128);
    }
    void attach(id<MTLCommandQueue> queue) {
        if (@available(macOS 15.0, *)) {
            auto desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = resources.count + 1;
            auto set = [queue.device newResidencySetWithDescriptor:desc error:nullptr];
            if (!set)
                return;
            for (id<MTLResource> b in resources)
                [set addAllocation:b];
            [set addAllocation:list];
            [set commit];
            [set requestResidency];
            [queue addResidencySet:set];
            residency = set;
        }
    }
    void detach(id<MTLCommandQueue> queue) {
        if (@available(macOS 15.0, *)) {
            if (residency) {
                [queue removeResidencySet:residency];
                [residency endResidency];
            }
        }
    }
    void replay(encoder enc) const {
        // Recorded bindings stay fixed. Dispatch barriers order writes within
        // the serial encoder and every API call waits for its own completion.
        if (!residency)
            for (id<MTLResource> b in resources)
                [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc executeCommandsInBuffer:list withRange:NSMakeRange(0, count)];
    }
};

// Pipeline states depend on the device and shader schedule only. Encoders,
// command queues, bound resources and all model data stay with the scorer.
struct score_pipelines {
    pipeline prepare, product, packed_product, fused_mlp, activate, finish, draw, update;
    pipeline history, attention_residual[2], mlp_residual[2];
    pipeline fixed[metal::projections.size()];
    pipeline attention[2], projected_attention[2];
    pipeline rollout = nil;
    unsigned rollout_threads = 0;
    bool indirect;

    score_pipelines(id<MTLDevice> device, bool persistent) {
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
            source =
                [source stringByAppendingString:[NSString stringWithUTF8String:jepa_metal_rollout]];
        auto lib = [device newLibraryWithSource:source options:options error:&error];
        if (!lib)
            fail(error);
        indirect = !persistent;
        auto compile = [&](NSString *name, bool record = true,
                           const metal::projection_shape *shape = nullptr) {
            NSError *err = nil;
            auto fn =
                shape ? metal::fixed_product(lib, *shape, &err) : [lib newFunctionWithName:name];
            if (!fn)
                fail(err);
            pipeline ps = nil;
            if (record && indirect) {
                auto desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.supportIndirectCommandBuffers = YES;
                ps = [device newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&err];
                if (!ps || !ps.supportIndirectCommandBuffers || ps.threadExecutionWidth != 32)
                    indirect = false;
            }
            if (!record || !indirect)
                ps = [device newComputePipelineStateWithFunction:fn error:&err];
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
        } else {
            // The FP32 persistent kernel executes these stages internally.
            for (size_t i = 0; i < metal::projections.size(); ++i)
                fixed[i] = compile(nil, true, &metal::projections[i]);
            packed_product = compile(@"packed_product");
            fused_mlp = compile(@"fused_mlp");
            history = compile(@"condition_history");
            attention_residual[0] = compile(@"condition_attention_full");
            attention_residual[1] = compile(@"condition_attention_last");
            mlp_residual[0] = compile(@"condition_mlp_full");
            mlp_residual[1] = compile(@"condition_mlp_last");
            attention[0] = compile(@"attention_full");
            attention[1] = compile(@"attention_last");
            projected_attention[0] = compile(@"qkv_full");
            projected_attention[1] = compile(@"qkv_last");
            finish = compile(@"finish");
        }
        activate = compile(@"activate");
        draw = compile(@"draw_plans", false);
        update = compile(@"update_plans", false);
    }
};

// MTL0 is the only supported device. Keep one weak slot per shader schedule
// and check the actual device in case the system default changes. A failed
// compilation publishes nothing. Only first use of a context takes the lock.
std::shared_ptr<const score_pipelines> acquire_pipelines(id<MTLDevice> device, bool persistent) {
    struct slot {
        std::mutex mutex;
        std::weak_ptr<const score_pipelines> programs;
    };
    static slot slots[2];
    auto &entry = slots[persistent ? 1 : 0];
    std::lock_guard<std::mutex> lock(entry.mutex);
    auto programs = entry.programs.lock();
    const bool reuse = programs && programs->prepare.device == device;
    if (!reuse) {
        programs = std::make_shared<score_pipelines>(device, persistent);
        entry.programs = programs;
    }
    if (std::getenv("JEPA_TRACE_DISPATCH"))
        std::fprintf(stderr, "jepa: metal pipelines=%s schedule=%s\n", reuse ? "shared" : "created",
                     persistent ? "persistent" : "specialized");
    return programs;
}

struct metal_score final : scorer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::shared_ptr<const score_pipelines> programs;
    buffer input, cost, history, mod[2], state, h, qkv, mixed, hidden, proj, stats, noise;
    buffer rollout_data, attention_weights[2];
    bool fuse_attention = false;
    recorded_score recording;
#ifdef JEPA_METAL_TIMING
    // Keep diagnostics out of the default binary. One context owns its trace.
    // Defer all I/O until teardown so it stays outside the synchronous score.
    struct timing {
        double encode, commit_wait, gpu, before_gpu, after_gpu;
    };
    const bool trace = std::getenv("JEPA_TRACE_DISPATCH") != nullptr;
    timing samples[256];
    size_t calls = 0;
#endif
    ~metal_score() override {
        recording.detach(queue);
#ifdef JEPA_METAL_TIMING
        if (!calls)
            return;
        std::fprintf(stderr, "jepa: metal_timing_calls=%zu\n", calls);
        for (size_t i = 0; i < calls && i < 256; ++i) {
            const auto &s = samples[i];
            std::fprintf(stderr, "jepa: metal_timing_ms=%zu %.9f %.9f %.9f %.9f %.9f\n", i,
                         s.encode, s.commit_wait, s.gpu, s.before_gpu, s.after_gpu);
        }
#endif
    }
    predictor64 w;
    std::unordered_map<const float *, buffer> weights;

    size_t private_bytes = 0;
    buffer alloc(size_t count, bool shared = false) {
        buffer b = [device newBufferWithLength:count * sizeof(float)
                                       options:shared ? MTLResourceStorageModeShared
                                                      : MTLResourceStorageModePrivate];
        if (!b)
            throw std::runtime_error("Metal score buffer allocation failed");
        if (!shared)
            private_bytes += count * sizeof(float);
        return b;
    }
    void upload(const float *ptr, size_t count) {
        buffer b = alloc(count, true);
        std::memcpy(b.contents, ptr, count * sizeof(float));
        weights.emplace(ptr, b);
    }
    void layer(affine a, int n, int k) {
        const size_t count = size_t(n) * k;
        if (a.format == encoding::f32) {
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
    void upload_mlp(affine up, affine down) {
        if (up.format != encoding::f32 || down.format != encoding::f32) {
            if (!hidden)
                hidden = alloc(H * B * W);
            layer(up, W, D);
            layer(down, D, W);
            return;
        }
        buffer u = alloc(W * D, true), v = alloc(D * W, true);
        metal::pack_mlp(up.weight, down.weight, static_cast<float *>(u.contents),
                        static_cast<float *>(v.contents));
        weights.emplace(up.weight, u);
        weights.emplace(down.weight, v);
        upload(up.bias, W);
        upload(down.bias, D);
    }
    buffer get(const float *p) { return weights.at(p); }
    void pack_rollout() {
        rollout_data = alloc(sizeof(rollout_weights) / sizeof(float), true);
        auto &r = *new (rollout_data.contents) rollout_weights;
        auto copy = [](auto &dst, const float *src) { std::memcpy(dst, src, sizeof(dst)); };
        auto mlp = [&](rollout_mlp &dst, affine up, affine down) {
            metal::pack_mlp(up.weight, down.weight, dst.up, dst.down);
            copy(dst.bias, up.bias);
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
            programs = acquire_pipelines(device, persistent);
            stats = alloc(32, true);
            noise = alloc(32 * 64 * 16, true);
            input = alloc(H * D + 4 + B * 8 * 2 + D, true);
            cost = alloc(B, true);
            history = alloc(H * B * D);
            if (std::getenv("JEPA_TRACE_DISPATCH"))
                std::fprintf(stderr, "jepa: metal action_rows=514 padded=%u\n", metal::action_rows);
            state = alloc(H * B * D);
            h = alloc(H * B * D);
            fuse_attention = !persistent;
            for (unsigned l = 0; fuse_attention && l < 2; ++l) {
                auto ps = programs->projected_attention[l];
                fuse_attention =
                    w.block[l].qkv.format == encoding::f32 &&
                    ps.maxTotalThreadsPerThreadgroup >= metal::attention_threads &&
                    ps.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength;
            }
            // Serial dispatches (including recorded barriers) consume split
            // QKV before writing projection partials. Persistent threadgroups
            // advance independently, so their QKV must stay disjoint.
            static_assert(D * splits >= 768);
            proj = alloc(H * B * D * splits);
            qkv = persistent ? alloc(H * B * 768) : proj;
            if (!persistent)
                upload(w.position, H * D);
            layer(w.action_in, D, 2);
            layer(w.action_out, D, D);
            for (unsigned l = 0; l < 2; ++l) {
                const auto &b = w.block[l];
                mod[l] = alloc(metal::action_rows * 384);
                layer(b.modulation, 384, D);
                if (persistent)
                    continue;
                layer(b.attention_norm, D, 1);
                if (fuse_attention) {
                    auto packed = alloc(768 * D, true);
                    metal::pack_qkv(b.qkv.weight, static_cast<float *>(packed.contents));
                    attention_weights[l] = packed;
                } else {
                    layer(b.qkv, 768, D);
                }
                layer(b.projection, D, 256);
                layer(b.mlp_norm, D, 1);
                upload_mlp(b.up, b.down);
            }
            if (!persistent) {
                layer(w.norm, D, 1);
                upload_mlp(w.up, w.down);
            }
            // Packed MLP expansion starts after attention projection has
            // consumed mixed. All three MLP layouts are known at this point.
            static_assert(W >= 256);
            mixed = hidden ? hidden : alloc(H * B * 256);
            if (std::getenv("JEPA_TRACE_DISPATCH"))
                std::fprintf(stderr, "jepa: metal attention_pairs=8\n");
            if (persistent) {
                pack_rollout();
                if (std::getenv("JEPA_TRACE_DISPATCH"))
                    std::fprintf(stderr, "jepa: metal qkv_queries=3\n");
                return;
            }
            if (programs->indirect && recording.create(device)) {
                encode_score(recording);
                recording.attach(queue);
                if (std::getenv("JEPA_TRACE_DISPATCH"))
                    std::fprintf(stderr, "jepa: metal fixed_products=%u\n",
                                 recording.fixed_products);
                if (std::getenv("JEPA_TRACE_DISPATCH"))
                    std::fprintf(stderr, "jepa: metal residency=%s\n",
                                 recording.residency ? "queue" : "encoder");
            }
            if (std::getenv("JEPA_TRACE_DISPATCH")) {
                if (fuse_attention)
                    std::fprintf(stderr, "jepa: metal fused_attention=16\n");
                std::fprintf(stderr,
                             "jepa: metal condition_pipelines=5\njepa: metal qkv_queries=%u\n"
                             "jepa: metal indirect_commands=%u\n",
                             fuse_attention ? 3u : 4u, recording.count);
            }
            if (!hidden && std::getenv("JEPA_TRACE_DISPATCH"))
                std::fprintf(stderr, "jepa: metal mlp_rows=66,129 padded=80,136\n");
        }
    }
    template <class Encoder>
    void mm(Encoder &enc, unsigned m, unsigned n, unsigned k, buffer x, affine a, buffer y,
            unsigned parts = 1, bool last_query = false) {
        const metal::projection_shape shape{m, n, k, last_query ? 0u : parts};
        const bool packed = a.format != encoding::f32;
        pipeline fixed = nil;
        if (!packed && !programs->rollout)
            for (size_t i = 0; i < metal::projections.size(); ++i)
                if (shape == metal::projections[i]) {
                    fixed = programs->fixed[i];
                    break;
                }
        auto ps = packed ? programs->packed_product : (fixed ? fixed : programs->product);
        enc.bind(ps, {x, get(a.weight), y});
        if (!fixed)
            enc.constant(3, shape);
        else if constexpr (std::is_same_v<Encoder, recorded_score>)
            ++enc.fixed_products;
        if (packed) {
            const auto format = static_cast<uint32_t>(a.format);
            enc.constant(4, format);
        }
        // 8 rows of 16 KV tiles, then 6 rows holding 4 * 24 QKV tiles.
        enc.groups(last_query ? MTLSizeMake(16, 14, 1) : MTLSizeMake(n / 32, m / 16, parts), 32);
    }
    template <class Encoder>
    void bias(Encoder &enc, buffer x, affine w, unsigned rows, unsigned width) {
        enc.bind(programs->activate, {x, get(w.bias)});
        enc.constant(2, width);
        enc.run(rows * width);
    }
    template <class Encoder>
    void mlp(Encoder &enc, unsigned rows, affine up, affine down, unsigned common = 0) {
        if (up.format == encoding::f32 && down.format == encoding::f32) {
            enc.bind(programs->fused_mlp,
                     {h, get(up.weight), get(up.bias), get(down.weight), proj});
            static_assert(splits == 16, "fused_mlp specializes the reduction width");
            unsigned cfg[] = {rows, common};
            enc.constant(5, cfg);
            enc.groups(MTLSizeMake(rows / 8 - common * (B / 8 - 1), splits, 1), 32);
            return;
        }
        mm(enc, rows, W, D, h, up, hidden);
        bias(enc, hidden, up, rows, W);
        mm(enc, rows, D, W, hidden, down, proj, splits);
    }
    template <class Encoder> void encode_score(Encoder &enc) {
        // These disjoint FP32 action tiles die after the two modulation
        // products. The first history step reads no prior prediction.
        static_assert(metal::action_rows * D <= H * B * 256);
        static_assert(metal::action_rows * D <= H * B * D * splits);
        buffer actions = mixed, act = proj;
        enc.bind(programs->prepare,
                 {input, history, actions, get(w.action_in.weight), get(w.action_in.bias)});
        enc.run(metal::action_rows * D);
        mm(enc, metal::action_rows, D, D, actions, w.action_out, act);
        bias(enc, act, w.action_out, metal::action_rows, D);
        for (int l = 0; l < 2; ++l)
            mm(enc, metal::action_rows, 384, D, act, w.block[l].modulation, mod[l]);
        if (programs->rollout) {
            enc.bind(programs->rollout, {rollout_data, input, history, mod[0], mod[1], state, h,
                                         qkv, mixed, proj, cost});
            enc.constant(11, splits);
            enc.groups(MTLSizeMake(B / 8, 1, 1), programs->rollout_threads);
            return;
        }
        for (unsigned t = 0; t < 8; ++t) {
            for (unsigned l = 0; l < 2; ++l) {
                auto &b = w.block[l];
                unsigned rows = l ? B : H * B;
                // Only the two history actions precede every candidate plan.
                // Causal block zero keeps their rows identical across candidates.
                unsigned common = !hidden && !l && t < 2 ? 2 - t : 0;
                // Without splitting K the 64-channel projection would launch
                // just 24 or 8 SIMD groups. The residual already reduces the
                // partial rows, using the same workspace as the wider MLP.
                constexpr unsigned projection_parts[] = {4, 8};
                // Match the fixed split counts of the five condition entry points.
                static_assert(projection_parts[0] == 4 && projection_parts[1] == 8 && splits == 16);
                auto norm = [&](unsigned branch, affine weights, const float *bias) {
                    auto pipeline = branch == 0   ? programs->history
                                    : branch == 1 ? programs->attention_residual[l]
                                                  : programs->mlp_residual[l];
                    enc.bind(pipeline, {state, h, proj, get(bias), mod[l], get(b.modulation.bias),
                                        get(weights.weight), get(weights.bias), get(w.position),
                                        history, mod[1], get(w.block[1].modulation.bias)});
                    unsigned cfg[] = {branch, l, t, branch == 1 ? projection_parts[l] : splits,
                                      branch == 2 ? common : 0};
                    enc.constant(12, cfg);
                    enc.run((branch ? rows : H * B) * 32);
                };
                if (!l)
                    norm(0, b.attention_norm, w.down.bias);
                if (fuse_attention) {
                    enc.bind(programs->projected_attention[l], {h, attention_weights[l], mixed});
                    enc.groups(MTLSizeMake(B / 8, 4, 1), metal::attention_threads);
                } else {
                    mm(enc, H * B, 768, D, h, b.qkv, qkv, 1, l == 1);
                    enc.bind(programs->attention[l], {qkv, mixed});
                    enc.run(rows * 128);
                }
                mm(enc, rows, D, 256, mixed, b.projection, proj, projection_parts[l]);
                norm(1, b.mlp_norm, b.projection.bias);
                mlp(enc, rows, b.up, b.down, common);
                norm(2, l ? w.norm : w.block[1].attention_norm, b.down.bias);
            }
            mlp(enc, B, w.up, w.down);
        }
        enc.bind(programs->finish, {proj, get(w.down.bias), input, cost});
        enc.constant(4, splits);
        enc.run(B * 32);
    }
    void submit(score_encoder &enc) {
        if (recording.count)
            recording.replay(enc.direct);
        else
            encode_score(enc);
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
            score_encoder commands{enc};
            for (p.iteration = 0; p.iteration < iterations; ++p.iteration) {
                commands.bind(programs->draw, {input, stats, noise});
                commands.constant(3, p);
                commands.run(64 * 16);
                submit(commands);
                commands.bind(programs->update, {input, cost, stats});
                commands.constant(3, p);
                commands.groups(MTLSizeMake(1, 1, 1), 64);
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
#ifdef JEPA_METAL_TIMING
            // Compare Metal host timestamps with uptime in seconds. Preserve
            // signed deltas so a clock mismatch is visible to the auditor.
            auto now = [] { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1.e-9; };
            const auto begin = now();
#endif
            auto *data = static_cast<float *>(input.contents);
            std::memcpy(data, states, H * D * sizeof(float));
            std::memcpy(data + H * D, past, 4 * sizeof(float));
            std::memcpy(data + H * D + 4, plans, B * 8 * 2 * sizeof(float));
            std::memcpy(data + H * D + 4 + B * 8 * 2, goal, D * sizeof(float));
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc)
                fail(nil);
            score_encoder commands{enc};
            submit(commands);
            [enc endEncoding];
#ifdef JEPA_METAL_TIMING
            const auto encoded = now();
#endif
            [cmd commit];
            [cmd waitUntilCompleted];
#ifdef JEPA_METAL_TIMING
            const auto done = now();
#endif
            if (cmd.status != MTLCommandBufferStatusCompleted)
                fail(cmd.error);
            std::memcpy(costs, cost.contents, B * sizeof(float));
#ifdef JEPA_METAL_TIMING
            if (trace && calls++ < 256) {
                const double start = cmd.GPUStartTime, end = cmd.GPUEndTime;
                samples[calls - 1] = {1000. * (encoded - begin), 1000. * (done - encoded),
                                      1000. * (end - start), 1000. * (start - encoded),
                                      1000. * (done - end)};
            }
#endif
        }
    }
};
} // namespace
std::unique_ptr<scorer> make_metal_scorer(const predictor64 &weights, bool persistent) {
    auto result = std::make_unique<metal_score>(weights, persistent);
    if (std::getenv("JEPA_TRACE_DISPATCH"))
        std::fprintf(stderr, "jepa: metal workspace_bytes=%zu\n", result->private_bytes);
    return result;
}
} // namespace jepa::kernels
