#include "../bench/kernels/metal_profile.h"
#include "../kernels/metal/mlp.h"
#include "../kernels/metal/projection.h"
#include "jepa-metal-source.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
jepa::bench::metal_profile profile;
// The scorer stores partial dot products as [partition, row, output]. Check
// each partition independently so an ordering error cannot cancel in the sum.
void check(id<MTLCommandQueue> queue, id<MTLComputePipelineState> product, unsigned rows,
           unsigned parts, unsigned skipped = 0, unsigned groups = 0, unsigned channels = 0,
           bool fixed = false) {
    constexpr unsigned guard = 64;
    const unsigned width = skipped ? 768 : channels ? channels : 64;
    const unsigned inner = skipped || channels ? 64 : 256;
    const char *name = skipped        ? "qkv_last"
                       : width == 768 ? "qkv"
                       : width == 384 ? "modulation"
                       : channels     ? "action"
                                      : "output";
    const bool active = !groups && (channels || skipped || parts == (rows == 64 ? 8 : 4));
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
        const auto grid = groups    ? MTLSizeMake(8, 1, 1)
                          : skipped ? MTLSizeMake(16, 14, 1)
                                    : MTLSizeMake(width / 32, rows / 16, parts);
        profile.run(queue, active && pass, name, rows, parts, grid, 32 * (groups ? groups : 1),
                    [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:product];
                        [enc setBuffer:x offset:0 atIndex:0];
                        [enc setBuffer:w offset:0 atIndex:1];
                        [enc setBuffer:out offset:guard * sizeof(float) atIndex:2];
                        // The test adapter takes the block index. The recorded scorer
                        // uses zero splits to encode the compact QKV grid.
                        unsigned shape[] = {rows, width, inner,
                                            groups ? unsigned(skipped == 2)
                                                   : (skipped ? 0u : parts)};
                        if (!fixed)
                            [enc setBytes:shape length:sizeof(shape) atIndex:3];
                    });
        for (unsigned i = 0; i < guard; ++i)
            if ((result - guard)[i] != sentinel || result[count + i] != sentinel)
                throw std::runtime_error("projection overwrote guard");
        for (unsigned i = 0; i < count; ++i) {
            unsigned col = i % width, row = i / width % rows, part = i / width / rows;
            if (row < skipped * 64 && col < 256) {
                if (!std::isnan(result[i]))
                    throw std::runtime_error("unused Metal query was written");
                continue;
            }
            double ref = 0;
            for (unsigned k = part * inner / parts; k < (part + 1) * inner / parts; ++k)
                ref += double(input[row * inner + k]) * weights[col * inner + k];
            double error = std::abs(result[i] - ref);
            if (!std::isfinite(error) || error > 1e-5)
                throw std::runtime_error("incorrect Metal partial dot product");
            worst = std::max(worst, error);
        }
    }
    if (active)
        profile.checked(worst);
    if (!profile.enabled)
        std::printf("rows=%u parts=%u max_abs=%.9g\n", rows, parts, worst);
}

// Check the uncompressed time-major history broadcast [3, 64, 64] and action
// embedding [528, 64] against an FP64 reference.
void check_prepare(id<MTLCommandQueue> queue, id<MTLComputePipelineState> prepare) {
    constexpr unsigned d = 64, batch = 64, history = 3, steps = 8, guard = 64;
    constexpr unsigned history_rows = history * batch, action_rows = 16 + steps * batch;
    static_assert(action_rows == jepa::kernels::metal::action_rows);
    constexpr unsigned state_count = history_rows * d, action_count = action_rows * d;
    constexpr unsigned input_count = history * d + 4 + batch * steps * 2;
    constexpr float sentinel = 123456.f;
    auto allocate = [&](unsigned size) {
        auto buffer = [queue.device newBufferWithLength:size * sizeof(float)
                                                options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("Metal buffer allocation failed");
        return buffer;
    };
    auto in = allocate(input_count), state = allocate(state_count + 2 * guard);
    auto actions = allocate(action_count + 2 * guard), w = allocate(2 * d), bias = allocate(d);
    auto *input = static_cast<float *>(in.contents);
    auto *state_out = static_cast<float *>(state.contents) + guard;
    auto *actions_out = static_cast<float *>(actions.contents) + guard;
    auto *weights = static_cast<float *>(w.contents);
    auto *b = static_cast<float *>(bias.contents);
    std::mt19937 rng(2027);
    auto sample = [&] { return float(rng() >> 8) * 0x1p-24f - .5f; };
    std::generate_n(weights, 2 * d, sample);
    std::generate_n(b, d, sample);
    double worst = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        std::generate_n(input, input_count, sample);
        std::fill_n(state_out - guard, state_count + 2 * guard, sentinel);
        std::fill_n(state_out, state_count, NAN);
        std::fill_n(actions_out - guard, action_count + 2 * guard, sentinel);
        std::fill_n(actions_out, action_count, NAN);
        profile.run(queue, pass, "prepare", action_rows, 1, MTLSizeMake(action_count / 128, 1, 1),
                    128, [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:prepare];
                        [enc setBuffer:in offset:0 atIndex:0];
                        [enc setBuffer:state offset:guard * sizeof(float) atIndex:1];
                        [enc setBuffer:actions offset:guard * sizeof(float) atIndex:2];
                        [enc setBuffer:w offset:0 atIndex:3];
                        [enc setBuffer:bias offset:0 atIndex:4];
                    });
        for (unsigned i = 0; i < guard; ++i)
            if ((state_out - guard)[i] != sentinel || state_out[state_count + i] != sentinel ||
                (actions_out - guard)[i] != sentinel || actions_out[action_count + i] != sentinel)
                throw std::runtime_error("prepare overwrote guard");
        for (unsigned r = 0; r < history_rows; ++r) {
            unsigned frame = r / batch;
            for (unsigned c = 0; c < d; ++c)
                if (state_out[r * d + c] != input[frame * d + c])
                    throw std::runtime_error("incorrect Metal prepare state");
        }
        // Walk candidate-major plans. Check each physical past-action copy once.
        const auto *past = input + history * d;
        const auto *plan = past + 4;
        for (unsigned cand = 0; cand < batch; ++cand) {
            for (unsigned t = cand < 8 ? 0 : 2; t < steps + 2; ++t) {
                const auto *xy = t < 2 ? past + 2 * t : plan;
                if (t >= 2)
                    plan += 2;
                const double a0 = xy[0], a1 = xy[1];
                const unsigned r = t < 2 ? t * 8 + cand : 16 + (t - 2) * batch + cand;
                for (unsigned c = 0; c < d; ++c) {
                    double x = a0 * weights[2 * c] + a1 * weights[2 * c + 1] + b[c];
                    double ref = x / (1. + std::exp(-x));
                    double error = std::abs(actions_out[r * d + c] - ref);
                    if (!std::isfinite(error) || error > 1e-5)
                        throw std::runtime_error("incorrect Metal prepare action");
                    worst = std::max(worst, error);
                }
            }
        }
    }
    profile.checked(worst);
    if (!profile.enabled)
        std::printf("prepare actions=%u history=%u max_abs=%.9g\n", action_rows, history_rows,
                    worst);
}

// Check all four heads against a causal FP64 softmax. The second block
// reads all K/V rows but the first two Q frames are deliberately absent.
void check_attention(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel, unsigned last,
                     unsigned threads = 0) {
    constexpr unsigned batch = 64, frames = 3, channels = 256, guard = 64;
    constexpr unsigned total = frames * batch * 3 * channels;
    constexpr float marker = 123456.f;
    const unsigned rows = last ? batch : frames * batch, count = rows * channels;
    const bool fused = threads != 0;
    auto allocate = [&](unsigned size) {
        auto buffer = [queue.device newBufferWithLength:size * sizeof(float)
                                                options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("Metal attention allocation failed");
        return buffer;
    };
    auto input = allocate(fused ? frames * batch * 64 : total);
    auto output = allocate(count + 2 * guard);
    auto weights = fused ? allocate(768 * 64) : nil;
    std::vector<float> raw(fused ? 768 * 64 : 0);
    std::vector<double> qkv(total);
    auto *x = static_cast<float *>(input.contents);
    auto *got = static_cast<float *>(output.contents) + guard;
    std::mt19937 rng(42);
    double worst = 0;
    // A third correctness-only pass poisons the future frame after building
    // the FP64 oracle. Only the two earlier causal outputs remain defined.
    const unsigned passes = last || profile.enabled ? 2 : 3;
    for (unsigned pass = 0; pass < passes; ++pass) {
        const float scale = pass ? 2.f : .25f;
        auto sample = [&] { return float(rng() >> 8) * 0x1p-23f - 1.f; };
        if (fused) {
            std::generate_n(x, frames * batch * 64, [&] { return scale * sample(); });
            std::generate(raw.begin(), raw.end(), [&] { return sample() / 8; });
            jepa::kernels::metal::pack_qkv(raw.data(), static_cast<float *>(weights.contents));
            // Use the original output-major weights, including every Q row, for
            // an independent FP64 projection before the causal softmax.
            for (unsigned row = 0; row < frames * batch; ++row)
                for (unsigned c = 0; c < 768; ++c) {
                    double dot = 0;
                    for (unsigned k = 0; k < 64; ++k)
                        dot += double(x[row * 64 + k]) * raw[c * 64 + k];
                    qkv[row * 768 + c] = dot;
                }
        } else {
            std::generate_n(x, total, [&] { return scale * sample(); });
            if (last)
                for (unsigned r = 0; r < 2 * batch; ++r)
                    std::fill_n(x + r * 3 * channels, channels, NAN);
            std::copy_n(x, total, qkv.begin());
        }
        if (pass == 2) {
            const unsigned frame = batch * (fused ? 64 : 3 * channels);
            std::fill_n(x + 2 * frame, frame, NAN);
        }
        std::fill_n(got - guard, count + 2 * guard, marker);
        std::fill_n(got, count, NAN);
        const auto grid = fused ? MTLSizeMake(8, 4, 1) : MTLSizeMake(rows, 1, 1);
        profile.run(queue, pass, fused ? "qkv_attention" : "attention", rows, 1, grid,
                    fused ? threads : 128, [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:kernel];
                        [enc setBuffer:input offset:0 atIndex:0];
                        if (fused)
                            [enc setBuffer:weights offset:0 atIndex:1];
                        else
                            [enc setBytes:&last length:sizeof(last) atIndex:2];
                        [enc setBuffer:output offset:guard * sizeof(float) atIndex:fused ? 2 : 1];
                    });
        for (unsigned i = 0; i < guard; ++i)
            if ((got - guard)[i] != marker || got[count + i] != marker)
                throw std::runtime_error("Metal attention overwrote guard");
        const unsigned checked = pass == 2 ? 2 * batch : rows;
        for (unsigned r = 0; r < checked; ++r) {
            const unsigned t = last ? 2 : r / batch;
            for (unsigned head = 0; head < 4; ++head) {
                auto at = [&](unsigned frame, unsigned plane) {
                    return qkv.data() + ((frame * batch + r % batch) * 3 + plane) * channels +
                           head * 64;
                };
                double logits[frames] = {};
                for (unsigned j = 0; j <= t; ++j)
                    for (unsigned c = 0; c < 64; ++c)
                        logits[j] += double(at(t, 0)[c]) * at(j, 1)[c] / 8;
                const double peak = *std::max_element(logits, logits + t + 1);
                double sum = 0;
                for (unsigned j = 0; j <= t; ++j)
                    sum += (logits[j] = std::exp(logits[j] - peak));
                for (unsigned c = 0; c < 64; ++c) {
                    double ref = 0;
                    for (unsigned j = 0; j <= t; ++j)
                        ref += logits[j] * at(j, 2)[c];
                    double error = std::abs(got[r * channels + head * 64 + c] - ref / sum);
                    if (!std::isfinite(error) || error > 1e-5)
                        throw std::runtime_error("incorrect Metal attention");
                    worst = std::max(worst, error);
                }
            }
        }
    }
    profile.checked(worst);
    if (!profile.enabled)
        std::printf("%s rows=%u max_abs=%.9g\n", fused ? "qkv_attention" : "attention", rows,
                    worst);
}

// Check the 16 hidden-channel partitions before the residual combines them.
// The reference uses the original [hidden, input] and [output, hidden] weights.
void check_mlp(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel, unsigned rows,
               unsigned common = 0) {
    constexpr unsigned d = 64, width = 2048, parts = 16, guard = 64;
    constexpr float sentinel = 123456.f;
    const unsigned count = parts * rows * d;
    auto allocate = [&](unsigned size) {
        auto buffer = [queue.device newBufferWithLength:size * sizeof(float)
                                                options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("Metal buffer allocation failed");
        return buffer;
    };
    auto x = allocate(rows * d), up = allocate(width * d), bias = allocate(width);
    auto down = allocate(width * d), output = allocate(count + 2 * guard);
    auto *input = static_cast<float *>(x.contents);
    auto *b = static_cast<float *>(bias.contents);
    auto *result = static_cast<float *>(output.contents) + guard;
    std::mt19937 rng(123);
    auto sample = [&] { return float(rng() >> 8) * 0x1p-24f - .5f; };
    std::vector<float> u(width * d), v(width * d);
    std::generate_n(b, width, sample);
    std::generate(u.begin(), u.end(), sample);
    std::generate(v.begin(), v.end(), sample);
    jepa::kernels::metal::pack_mlp(u.data(), v.data(), static_cast<float *>(up.contents),
                                   static_cast<float *>(down.contents));
    double worst = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        std::generate_n(input, rows * d, sample);
        std::fill_n(result - guard, count + 2 * guard, sentinel);
        std::fill_n(result, count, NAN);
        profile.run(queue, pass, "fused_ffn", rows - common * 56, parts,
                    MTLSizeMake(rows / 8 - common * 7, parts, 1), 32,
                    [&](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:kernel];
                        [enc setBuffer:x offset:0 atIndex:0];
                        [enc setBuffer:up offset:0 atIndex:1];
                        [enc setBuffer:bias offset:0 atIndex:2];
                        [enc setBuffer:down offset:0 atIndex:3];
                        [enc setBuffer:output offset:guard * sizeof(float) atIndex:4];
                        unsigned shape[] = {rows, common};
                        [enc setBytes:shape length:sizeof(shape) atIndex:5];
                    });
        for (unsigned i = 0; i < guard; ++i)
            if ((result - guard)[i] != sentinel || result[count + i] != sentinel)
                throw std::runtime_error("MLP overwrote guard");
        for (unsigned r = 0; r < rows; ++r) {
            if (r / 64 < common && r % 64 >= 8) {
                for (unsigned p = 0; p < parts; ++p)
                    for (unsigned c = 0; c < d; ++c)
                        if (!std::isnan(result[(p * rows + r) * d + c]))
                            throw std::runtime_error("MLP wrote an omitted tile");
                continue;
            }
            double hidden[width];
            for (unsigned h = 0; h < width; ++h) {
                double z = b[h];
                for (unsigned c = 0; c < d; ++c)
                    z += double(input[r * d + c]) * u[h * d + c];
                hidden[h] = .5 * z * std::erfc(-z / std::sqrt(2.));
            }
            for (unsigned p = 0; p < parts; ++p)
                for (unsigned c = 0; c < d; ++c) {
                    double ref = 0;
                    for (unsigned h = p * width / parts; h < (p + 1) * width / parts; ++h)
                        ref += hidden[h] * v[c * width + h];
                    double error = std::abs(result[(p * rows + r) * d + c] - ref);
                    if (!std::isfinite(error) || error > 2e-5)
                        throw std::runtime_error("incorrect Metal MLP partial product");
                    worst = std::max(worst, error);
                }
        }
    }
    profile.checked(worst);
    if (!profile.enabled)
        std::printf("mlp rows=%u parts=%u max_abs=%.9g\n", rows, parts, worst);
}
// Check the final head partition reduction and squared L2 target cost [64]
// against an FP64 reference across both the 16-part and generic paths.
void check_finish(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel) {
    constexpr unsigned d = 64, batch = 64, history = 3, steps = 8, guard = 64, max_parts = 16;
    constexpr unsigned frame = batch * d, target_offset = history * d + 4 + batch * steps * 2;
    constexpr unsigned input_count = target_offset + d;
    constexpr float sentinel = 123456.f;
    auto allocate = [&](unsigned size) {
        auto buffer = [queue.device newBufferWithLength:size * sizeof(float)
                                                options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("Metal buffer allocation failed");
        return buffer;
    };
    auto proj = allocate(max_parts * frame), bias = allocate(d);
    auto in = allocate(input_count), cost = allocate(batch + 2 * guard);
    auto *partial = static_cast<float *>(proj.contents);
    auto *b = static_cast<float *>(bias.contents);
    auto *input = static_cast<float *>(in.contents);
    auto *got = static_cast<float *>(cost.contents) + guard;
    for (unsigned parts : {1u, 4u, 8u, 16u}) {
        // Only the 16-part configuration runs in the recorded scorer.
        if (profile.enabled && parts != max_parts)
            continue;
        std::mt19937 rng(2028 + parts);
        auto sample = [&] { return float(rng() >> 8) * 0x1p-24f - .5f; };
        double worst = 0;
        for (unsigned pass = 0; pass < 2; ++pass) {
            std::fill_n(partial, max_parts * frame, NAN);
            std::generate_n(partial, parts * frame, sample);
            std::generate_n(b, d, sample);
            std::fill_n(input, input_count, NAN);
            std::generate_n(input + target_offset, d, sample);
            std::fill_n(got - guard, batch + 2 * guard, sentinel);
            std::fill_n(got, batch, NAN);
            profile.run(queue, pass, "finish", batch, parts, MTLSizeMake(frame / 2 / 128, 1, 1),
                        128, [&](id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:kernel];
                            [enc setBuffer:proj offset:0 atIndex:0];
                            [enc setBuffer:bias offset:0 atIndex:1];
                            [enc setBuffer:in offset:0 atIndex:2];
                            [enc setBuffer:cost offset:guard * sizeof(float) atIndex:3];
                            [enc setBytes:&parts length:sizeof(parts) atIndex:4];
                        });
            for (unsigned i = 0; i < guard; ++i)
                if ((got - guard)[i] != sentinel || got[batch + i] != sentinel)
                    throw std::runtime_error("finish overwrote guard");
            for (unsigned r = 0; r < batch; ++r) {
                double ref = 0;
                for (unsigned c = 0; c < d; ++c) {
                    double sum = 0;
                    for (unsigned p = 0; p < parts; ++p)
                        sum += partial[(p * batch + r) * d + c];
                    double diff = sum + b[c] - input[target_offset + c];
                    ref += diff * diff;
                }
                double error = std::abs(got[r] - ref);
                if (!std::isfinite(error) || error > 1e-4)
                    throw std::runtime_error("incorrect Metal finish cost");
                worst = std::max(worst, error);
            }
        }
        profile.checked(worst);
        if (!profile.enabled)
            std::printf("finish rows=%u parts=%u max_abs=%.9g\n", batch, parts, worst);
    }
}

// Branch zero advances the three-frame history ring. Branches one and two
// add a gated residual in place. Give every timed residual a fresh state.
void check_condition(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel,
                     const char *name, unsigned branch, unsigned layer, unsigned step) {
    constexpr unsigned d = 64, batch = 64, frame = batch * d, total = 3 * frame, guard = 64;
    constexpr unsigned pitch = total + 2 * guard;
    constexpr float sentinel = 123456.f;
    const unsigned rows = layer ? batch : 3 * batch;
    const unsigned parts = branch == 1 ? (layer ? 8 : 4) : 16;
    const unsigned common = branch == 2 && !layer && step < 2 ? 2 - step : 0;
    const unsigned cfg[] = {branch, layer, step, parts, common};
    std::mt19937 rng(2029);
    auto sample = [&] { return float(rng() >> 8) * 0x1p-24f - .5f; };
    auto data = [](id<MTLBuffer> b) { return static_cast<float *>(b.contents); };
    auto allocate = [&](unsigned count) {
        auto b = [queue.device newBufferWithLength:count * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("Metal condition allocation failed");
        std::generate_n(data(b), count, sample);
        return b;
    };
    const unsigned copies = profile.enabled && branch ? profile.launches : 1;
    auto state = allocate(copies * pitch), history = allocate(pitch), out = allocate(pitch);
    auto proj = allocate(parts * rows * d), bias = allocate(d), pos = allocate(3 * d);
    auto mod = allocate((16 + 8 * batch) * 6 * d), mb = allocate(6 * d);
    auto next = allocate((16 + 8 * batch) * 6 * d), nb = allocate(6 * d);
    // Each history action must broadcast its first row even when a candidate
    // would otherwise select a different copy in this tile.
    for (auto table : {mod, next})
        for (unsigned start : {1u, 9u})
            std::fill_n(data(table) + start * 6 * d, 7 * 6 * d, NAN);
    auto gain = allocate(d), offset = allocate(d);
    std::vector<float> initial(pitch, sentinel), past(pitch, sentinel);
    double worst = 0;
    auto check = [&](float got, double ref) {
        const double error = std::abs(got - ref);
        if (!std::isfinite(got) || !std::isfinite(ref) || error > 1e-5)
            throw std::runtime_error(std::string("incorrect Metal ") + name);
        worst = std::max(worst, error);
    };
    for (unsigned pass = 0; pass < 2; ++pass) {
        std::generate_n(initial.data() + guard, total, sample);
        std::generate_n(past.data() + guard, total, sample);
        std::generate_n(data(proj), parts * rows * d, sample);
        // Shared frames only produce one eight-row tile.
        for (unsigned j = 0; j < parts; ++j)
            for (unsigned f = 0; f < common; ++f)
                std::fill_n(data(proj) + j * total + f * frame + 8 * d, frame - 8 * d, NAN);
        std::fill_n(data(out), pitch, sentinel);
        std::fill_n(data(out) + guard, rows * d, NAN);
        std::copy(past.begin(), past.end(), data(history));
        const unsigned active = pass ? copies : 1;
        profile.run(
            queue, pass, name, rows, parts, MTLSizeMake(rows / 4, 1, 1), 128,
            [&](id<MTLComputeCommandEncoder> enc) {
                for (unsigned i = 0; i < active; ++i)
                    std::copy(initial.begin(), initial.end(), data(state) + i * pitch);
                [enc setComputePipelineState:kernel];
                unsigned index = 0;
                for (auto b :
                     {state, out, proj, bias, mod, mb, gain, offset, pos, history, next, nb}) {
                    const unsigned start = b == state || b == out || b == history ? guard : 0;
                    [enc setBuffer:b offset:start * sizeof(float) atIndex:index++];
                }
                [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
            },
            [&](id<MTLComputeCommandEncoder> enc, unsigned j) {
                if (branch && j)
                    [enc setBufferOffset:(j * pitch + guard) * sizeof(float) atIndex:0];
            });

        std::vector<double> expected(initial.begin(), initial.end()),
            ring(past.begin(), past.end());
        for (unsigned r = 0; r < rows; ++r) {
            const unsigned f = layer ? 2 : r / batch, candidate = r % batch;
            const unsigned row = f * batch + candidate;
            const unsigned time = step + f;
            const unsigned action = (time < 2 ? 8 * time : 16 + (time - 2) * batch + candidate) * 6 * d;
            std::array<double, d> a{};
            for (unsigned c = 0; c < d; ++c) {
                auto sum = [&](unsigned index, unsigned stride) {
                    double value = data(bias)[c];
                    for (unsigned part = 0; part < parts; ++part)
                        value += data(proj)[index + part * stride];
                    return value;
                };
                const unsigned index = guard + row * d + c;
                if (!branch) {
                    const unsigned slot = guard + ((step + f) % 3 * batch + candidate) * d + c;
                    if (step && f == 2)
                        ring[slot] = sum(candidate * d + c, frame);
                    a[c] = ring[slot] + data(pos)[f * d + c];
                } else {
                    const unsigned src = f < common ? f * batch + candidate % 8 : r;
                    const unsigned gate = (3 * branch - 1) * d + c;
                    const double scale = double(data(mod)[action + gate]) + data(mb)[gate];
                    a[c] = initial[index] + sum(src * d + c, rows * d) * scale;
                }
                expected[index] = a[c];
            }
            auto normalize = [&](double eps) {
                double mean = 0, var = 0;
                for (double x : a)
                    mean += x / d;
                for (double x : a)
                    var += (x - mean) * (x - mean) / d;
                for (double &x : a)
                    x = (x - mean) / std::sqrt(var + eps);
            };
            if (branch != 2 || !layer) {
                normalize(1e-6);
                auto modulation = [&](unsigned channel) {
                    const unsigned idx = (branch == 1 ? 3 * d : 0) + channel;
                    return double(data(branch == 2 ? next : mod)[action + idx]) +
                           data(branch == 2 ? nb : mb)[idx];
                };
                for (unsigned c = 0; c < d; ++c)
                    a[c] = a[c] * (1 + modulation(c + d)) + modulation(c);
            }
            normalize(1e-5);
            for (unsigned c = 0; c < d; ++c)
                check(data(out)[guard + r * d + c], a[c] * data(gain)[c] + data(offset)[c]);
        }
        for (unsigned i = 0; i < pitch; ++i) {
            if ((i < guard || i >= guard + rows * d) && data(out)[i] != sentinel)
                throw std::runtime_error("Metal condition overwrote guard");
            check(data(history)[i], ring[i]);
            for (unsigned j = 0; j < active; ++j)
                check(data(state)[j * pitch + i], expected[i]);
        }
    }
    profile.checked(worst);
    if (!profile.enabled)
        std::printf("%s rows=%u parts=%u max_abs=%.9g\n", name, rows, parts, worst);
}

// Observe the residual before normalization. Zero state and modulation plus
// unit modulation bias leave exactly the ordered FP32 sum in the state buffer.
void check_sums(id<MTLCommandQueue> queue, id<MTLComputePipelineState> condition) {
    constexpr unsigned frame = 64 * 64, total = 3 * frame;
    auto buffer = [&](unsigned count, float value) {
        auto b = [queue.device newBufferWithLength:count * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("Metal reduction allocation failed");
        std::fill_n(static_cast<float *>(b.contents), count, value);
        return b;
    };
    auto state = buffer(total, 0), out = buffer(total, 0), proj = buffer(16 * total, 0);
    auto zero = buffer(528 * 384, 0), ones = buffer(384, 1), history = buffer(total, 0);
    auto *partial = static_cast<float *>(proj.contents);
    auto *result = static_cast<float *>(state.contents);
    std::mt19937 rng(43);
    for (unsigned layer : {0u, 1u})
        for (unsigned parts : {1u, 3u, 4u, 8u, 16u})
            for (unsigned common = 0; common <= (!layer && parts == 16 ? 2u : 0u); ++common) {
                unsigned count = layer ? frame : total;
                unsigned offset = total - count;
                std::fill_n(result, total, 0.f);
                std::generate_n(partial, parts * count, [&] {
                    return std::uniform_real_distribution<float>(-10.f, 10.f)(rng);
                });
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:condition];
                unsigned slot = 0;
                for (auto b :
                     {state, out, proj, zero, zero, ones, ones, zero, zero, history, zero, ones})
                    [enc setBuffer:b offset:0 atIndex:slot++];
                unsigned cfg[] = {parts == 16 ? 2u : 1u, layer, 0, parts, common};
                [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
                [enc dispatchThreads:MTLSizeMake(count / 2, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("Metal reduction failed");
                for (unsigned i = 0; i < offset; ++i)
                    if (result[i] != 0.f)
                        throw std::runtime_error("modified earlier frame");
                for (unsigned i = 0; i < count; ++i) {
                    unsigned src = i < common * frame ? i / frame * frame + i % (8 * 64) : i;
                    float sum = partial[src];
                    for (unsigned j = 1; j < parts; ++j)
                        sum += partial[src + j * count];
                    if (result[offset + i] != sum)
                        throw std::runtime_error("incorrect Metal reduction order");
                }
            }
}
} // namespace

int main(int argc, char **argv) try {
    const bool generic = argc == 2 && std::string(argv[1]) == "--profile-generic";
    profile.enabled = generic || (argc == 2 && std::string(argv[1]) == "--profile");
    if (argc != 1 && !profile.enabled)
        throw std::invalid_argument("usage: test-metal-projection [--profile|--profile-generic]");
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
        constexpr char adapter[] = R"MSL(
kernel void test_rollout_product(device const float *x, device const float *w,
                                 device float *out, constant uint4 &shape,
                                 uint slice [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint groups [[simdgroups_per_threadgroup]]) {
    if (shape.y == 768)
        rollout_product<768, 64, 8>(x, w, out, 3, slice * 8, simd, groups, shape.w == 1);
    else
        rollout_product<64, 256, 2>(x, w, out, shape.x / 64, slice * 8, simd, groups);
}
)MSL";
        auto source =
            [NSString stringWithFormat:@"%s%s%s", jepa_metal_source, jepa_metal_rollout, adapter];
        auto lib = [device newLibraryWithSource:source options:options error:&err];
        auto fn = [lib newFunctionWithName:@"product"];
        if (!fn)
            throw std::runtime_error(err ? err.localizedDescription.UTF8String : "missing product");
        auto ps = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!queue || !ps || ps.threadExecutionWidth != 32)
            throw std::runtime_error(err ? err.localizedDescription.UTF8String
                                         : "Metal unavailable");
        if (!profile.enabled) {
            for (unsigned rows : {64u, 192u})
                for (unsigned parts : {1u, 4u, 8u})
                    check(queue, ps, rows, parts);
            check(queue, ps, 192, 1, 0, 0, 768);
            check(queue, ps, 192, 1, 2);
            for (unsigned channels : {64u, 384u})
                check(queue, ps, 528, 1, 0, 0, channels);
        }
        // Compile both paths before timing. Keep the order and fixtures identical
        // when comparing a dynamic shape buffer with function constants.
        for (const auto &shape : jepa::kernels::metal::projections) {
            auto fn = jepa::kernels::metal::fixed_product(lib, shape, &err);
            if (!fn)
                throw std::runtime_error(err ? err.localizedDescription.UTF8String
                                             : "missing fixed product");
            auto fixed = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!fixed || fixed.threadExecutionWidth != 32)
                throw std::runtime_error("missing Metal fixed product");
            auto [rows, width, inner, parts] = shape;
            check(queue, generic ? ps : fixed, rows, parts ? parts : 1, parts ? 0 : 2, 0,
                  inner == 64 ? width : 0, !generic);
        }
        auto wrapper = [lib newFunctionWithName:@"test_rollout_product"];
        if (!wrapper)
            throw std::runtime_error("missing Metal rollout projection");
        auto rollout = [device newComputePipelineStateWithFunction:wrapper error:&err];
        if (!rollout || rollout.threadExecutionWidth != 32)
            throw std::runtime_error("Metal rollout projection unavailable");
        for (unsigned groups : {1u, 2u, 4u, 8u, 16u}) {
            if (groups * 32 > rollout.maxTotalThreadsPerThreadgroup)
                continue;
            for (unsigned skipped : {1u, 2u})
                check(queue, rollout, 192, 1, skipped, groups);
            for (unsigned rows : {64u, 192u})
                check(queue, rollout, rows, 1, 0, groups);
        }
        auto prep = [lib newFunctionWithName:@"prepare"];
        if (!prep)
            throw std::runtime_error("missing Metal prepare");
        auto prepare = [device newComputePipelineStateWithFunction:prep error:&err];
        if (!prepare || prepare.threadExecutionWidth != 32)
            throw std::runtime_error("Metal prepare unavailable");
        check_prepare(queue, prepare);
        auto attn = [lib newFunctionWithName:@"attention"];
        if (!attn)
            throw std::runtime_error("missing Metal attention");
        auto attention = [device newComputePipelineStateWithFunction:attn error:&err];
        if (!attention || attention.threadExecutionWidth != 32)
            throw std::runtime_error("Metal attention unavailable");
        for (unsigned last : {0u, 1u})
            check_attention(queue, attention, last);
        for (unsigned last : {0u, 1u}) {
            auto function = [lib newFunctionWithName:last ? @"qkv_last" : @"qkv_full"];
            if (!function)
                throw std::runtime_error("missing Metal fused attention");
            auto fused = [device newComputePipelineStateWithFunction:function error:&err];
            if (!fused || fused.threadExecutionWidth != 32)
                throw std::runtime_error("Metal fused attention unavailable");
            if (fused.maxTotalThreadsPerThreadgroup >= jepa::kernels::metal::attention_threads)
                check_attention(queue, fused, last, jepa::kernels::metal::attention_threads);
        }
        auto finish = [lib newFunctionWithName:@"finish"];
        if (!finish)
            throw std::runtime_error("missing Metal finish");
        auto costs = [device newComputePipelineStateWithFunction:finish error:&err];
        if (!costs || costs.threadExecutionWidth != 32)
            throw std::runtime_error("Metal finish unavailable");
        check_finish(queue, costs);
        auto condition = [lib newFunctionWithName:@"condition"];
        if (!condition)
            throw std::runtime_error("missing Metal condition");
        auto reduction = [device newComputePipelineStateWithFunction:condition error:&err];
        if (!reduction || reduction.threadExecutionWidth != 32)
            throw std::runtime_error("Metal reduction unavailable");
        check_sums(queue, reduction);
        auto specialized = [&](NSString *name) {
            auto function = [lib newFunctionWithName:name];
            if (!function)
                throw std::runtime_error("missing Metal condition specialization");
            NSError *error = nil;
            auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (!pipeline || pipeline.threadExecutionWidth != 32)
                throw std::runtime_error("Metal condition specialization unavailable");
            return pipeline;
        };
        auto history = specialized(@"condition_history");
        auto mlp_full = specialized(@"condition_mlp_full");
        check_condition(queue, history, "history_initial", 0, 0, 0);
        // Exercise every destination slot and wraparound, timing only the final step.
        if (!profile.enabled)
            for (unsigned step = 1; step < 7; ++step)
                check_condition(queue, history, "history_rotate", 0, 0, step);
        check_condition(queue, history, "history_rotate", 0, 0, 7);
        check_condition(queue, specialized(@"condition_attention_full"), "attention_residual", 1, 0,
                        7);
        check_condition(queue, specialized(@"condition_attention_last"), "attention_residual", 1, 1,
                        7);
        check_condition(queue, mlp_full, "mlp_shared_two", 2, 0, 0);
        check_condition(queue, mlp_full, "mlp_shared_one", 2, 0, 1);
        check_condition(queue, mlp_full, "mlp_residual", 2, 0, 7);
        check_condition(queue, specialized(@"condition_mlp_last"), "mlp_residual", 2, 1, 7);
        auto mlp = [lib newFunctionWithName:@"fused_mlp"];
        if (!mlp)
            throw std::runtime_error("missing Metal MLP");
        auto fused = [device newComputePipelineStateWithFunction:mlp error:&err];
        if (!fused || fused.threadExecutionWidth != 32)
            throw std::runtime_error("Metal MLP unavailable");
        for (unsigned rows : {64u, 192u})
            check_mlp(queue, fused, rows);
        for (unsigned common : {1u, 2u})
            check_mlp(queue, fused, 192, common);
    }
    profile.report();
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
