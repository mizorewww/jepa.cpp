#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

constant uint D = 64, B = 64, H = 3, W = 2048;

kernel void prepare(device const float *input, device float *state, device float *actions,
                    device const float *w, device const float *bias,
                    uint i [[thread_position_in_grid]]) {
    if (i < H * B * D)
        state[i] = input[i / (B * D) * D + i % D];
    // First 16 rows encode the two past actions, eight copies apiece.
    // The remaining rows transpose the candidate-major plans into time order.
    uint r = i / D, c = i % D;
    uint plan = r - 16;
    uint offset = H * D + (r < 16 ? (r / 8) * 2 : 4 + (plan % B * 8 + plan / B) * 2);
    float x = input[offset] * w[2 * c] + input[offset + 1] * w[2 * c + 1] + bias[c];
    actions[i] = x / (1 + exp(-x));
}

// One SIMD group computes a 16 by 32 output tile. Split the 2048-wide
// reduction across groups for the narrow output projections.
inline float unpack_value(device const uchar *w, uint idx, uint format) {
    if (format == 1)
        return float(reinterpret_cast<device const half *>(w)[idx]);
    const uint block = idx / 32, j = idx % 32;
    device const uchar *base = w + block * (format == 2 ? 34 : 18);
    const float scale = float(*reinterpret_cast<device const half *>(base));
    if (format == 2)
        return scale * float(as_type<char>(base[2 + j]));
    const uint bits = base[2 + j % 16];
    const int code = int(j < 16 ? bits & 15 : bits >> 4) - 8;
    return scale * float(code);
}

template <bool packed>
inline void multiply(device const float *x, device const uchar *w, device float *out, uint4 shape,
                     uint3 group, uint lane, uint format, threadgroup float *tile) {
    const uint m = shape.x, n = shape.y, k = shape.z, splits = max(1u, shape.w);
    if (!shape.w) {
        // Block two reads Q only for frame 2. Preserve the [3,B,768]
        // layout shared with attention_tile, leaving the unused Q slots unwritten.
        if (group.y < 8) {
            group.x += 8;
        } else {
            const uint tile_id = (group.y - 8) * 16 + group.x;
            group.y = 8 + tile_id / 24;
            group.x = tile_id % 24;
        }
    }
    const uint row = group.y * 16, col = group.x * 32;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint t = group.z * k / splits; t < (group.z + 1) * k / splits; t += 8) {
        simdgroup_float8x8 a[2], b;
        simdgroup_load(a[0], x + row * k + t, k);
        simdgroup_load(a[1], x + (row + 8) * k + t, k);
        for (uint j = 0; j < 4; ++j) {
            if (packed) {
                // One SIMD group owns this scratch tile. Decode two entries per lane.
                for (uint q = lane; q < 64; q += 32) {
                    const uint idx = (col + 8 * j + q / 8) * k + t + q % 8;
                    tile[q] = unpack_value(w, idx, format);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(b, tile, 8, 0, true);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_load(b, reinterpret_cast<device const float *>(w) + (col + 8 * j) * k + t,
                               k, 0, true);
            }
            for (uint i = 0; i < 2; ++i)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + group.z * m * n + (row + 8 * i) * n + col + 8 * j, n);
}

kernel void product(device const float *x, device const uchar *w, device float *out,
                    constant uint4 &shape, uint3 group [[threadgroup_position_in_grid]]) {
    multiply<false>(x, w, out, shape, group, 0, 0, nullptr);
}

// Specialize the six FP32 shapes used by the recorded scorer. The dense
// product above still accepts dynamic shapes for the fallback and probe.
constant uint4 fixed_shape [[function_constant(0)]];
kernel void fixed_product(device const float *x, device const uchar *w, device float *out,
                          uint3 group [[threadgroup_position_in_grid]]) {
    multiply<false>(x, w, out, fixed_shape, group, 0, 0, nullptr);
}

kernel void packed_product(device const float *x, device const uchar *w, device float *out,
                           constant uint4 &shape, constant uint &format,
                           uint3 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile[64];
    multiply<true>(x, w, out, shape, group, lane, format, tile);
}

inline float gelu(float v) {
    float a = abs(v), t = min(a, 6.f) - 3.f;
    float p = -3.2656277084e-07f;
    p = fma(p, t, 3.3354543133e-07f);
    p = fma(p, t, 2.3814584498e-05f);
    p = fma(p, t, -9.2619301254e-05f);
    p = fma(p, t, -7.9123967946e-04f);
    p = fma(p, t, 5.5701084993e-03f);
    p = fma(p, t, 1.2472216038e-02f);
    p = fma(p, t, -1.9593372666e-01f);
    p = fma(p, t, 4.7743712577e-01f);
    p *= p;
    p *= p;
    p *= p;
    return max(v, 0.f) - (a < 6 ? .5f * a * p : 0.f);
}

kernel void activate(device float *x, device const float *bias, constant uint &width,
                     uint i [[thread_position_in_grid]]) {
    float v = x[i] + bias[i % width];
    if (width == D) {
        x[i] = v / (1 + exp(-v));
        return;
    }
    x[i] = gelu(v);
}

// Each SIMD group owns an 8 x 64 output and a contiguous slice of hidden
// channels. Broadcast the bias by loading the same row with stride zero.
// Both products and GELU stay in registers until the partial sum is stored.
inline void fused_mlp_tile(device const float *x, device const float *up, device const float *bias,
                           device const float *down, device float *out, uint2 shape, uint2 group) {
    uint row = group.x * 8, start = group.y * W / shape.y;
    simdgroup_float8x8 input[8], acc[8];
    for (uint j = 0; j < 8; ++j) {
        simdgroup_load(input[j], x + row * D + 8 * j, D);
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    // Four consecutive tiles expose independent expansion loads without
    // changing the order of the FP32 contraction.
#pragma clang loop unroll_count(4)
    for (uint t = start; t < start + W / shape.y; t += 8) {
        simdgroup_float8x8 hidden = make_filled_simdgroup_matrix<float, 8, 8>(0.f), weights, offset;
        for (uint j = 0; j < 8; ++j) {
            // Expansion layout [W/8,D,8] gives each group a contiguous tile.
            simdgroup_load(weights, up + t * D + 64 * j, 8);
            simdgroup_multiply_accumulate(hidden, input[j], weights, hidden);
        }
        simdgroup_load(offset, bias + t, 0);
        for (uint i = 0; i < 2; ++i)
            hidden.thread_elements()[i] =
                gelu(hidden.thread_elements()[i] + offset.thread_elements()[i]);
        for (uint j = 0; j < 8; ++j) {
            simdgroup_load(weights, down + t * D + 8 * j, D);
            simdgroup_multiply_accumulate(acc[j], hidden, weights, acc[j]);
        }
    }
    for (uint j = 0; j < 8; ++j)
        simdgroup_store(acc[j], out + (group.y * shape.x + row) * D + 8 * j, D);
}

kernel void fused_mlp(device const float *x, device const float *up, device const float *bias,
                      device const float *down, device float *out, constant uint2 &shape,
                      uint2 group [[threadgroup_position_in_grid]]) {
    // Keep one eight-row tile per shared frame, then all candidate tiles.
    // Preserve the full frame stride between both frames and split planes.
    uint common = shape.y;
    group.x = group.x < common ? group.x * (B / 8) : group.x + common * (B / 8 - 1);
    fused_mlp_tile(x, up, bias, down, out, uint2(shape.x, 16), group);
}

inline float2 norm64(float2 x, float eps) {
    float mean = simd_sum(x.x + x.y) / 64;
    x -= mean;
    return x * rsqrt(simd_sum(dot(x, x)) / 64 + eps);
}

// Each lane owns two contiguous channels in every [part, row, D] projection.
// Keep the left-to-right FP32 additions while exposing fixed load offsets.
inline float2 sum_parts(device const float2 *base, uint stride, uint parts) {
    float2 a = base[0];
    for (uint j = 1; j < parts; ++j)
        a += base[j * stride];
    return a;
}

inline float2 prediction(device const float2 *proj, device const float2 *bias, uint parts, uint i) {
    float2 a = parts == 16 ? sum_parts(proj + i, B * 32, 16)
                           : sum_parts(proj + i, B * 32, parts);
    return a + bias[i % 32];
}

inline void condition_tile(device float2 *state, device float2 *out, device const float2 *proj,
                           device const float2 *bias, device const float2 *mod,
                           device const float2 *mb, device const float2 *gain,
                           device const float2 *offset, device const float2 *pos,
                           device float2 *history, device const float2 *next_mod,
                           device const float2 *next_bias, uint4 cfg, uint i, uint common = 0) {
    uint branch = cfg.x, layer = cfg.y, step = cfg.z, splits = cfg.w;
    uint lane = i % 32, r = i / 32;
    uint frame = layer && branch ? 2 : r / B;
    uint row = frame * B + r % B;
    uint idx = row * 32 + lane;
    uint time = frame + step;
    uint action = time < 2 ? time * 8 : 16 + (time - 2) * B + r % B;
    uint p = action * 192 + lane;
    float2 a;
    if (branch == 0) {
        // Logical frames rotate through distinct slots. Only the newest
        // frame replaces the retired slot, after the previous head wrote proj.
        uint slot = (idx + step * B * 32) % (H * B * 32);
        if (step && frame == H - 1) {
            a = prediction(proj, bias, splits, idx % (B * 32));
            history[slot] = a;
        } else {
            a = history[slot];
        }
        a += pos[frame * 32 + lane];
    } else {
        a = state[idx];
    }
    if (branch) {
        uint gate = (branch * 3 - 1) * 32;
        uint stride = (layer ? B : H * B) * 32;
        // Read shared MLP partials from the first tile. State stays private.
        uint src = frame < common ? frame * B * 32 + i % (8 * 32) : i;
        float2 v;
        if (splits == 16)
            v = sum_parts(proj + src, stride, 16);
        else if (splits == 8)
            v = sum_parts(proj + src, stride, 8);
        else if (splits == 4)
            v = sum_parts(proj + src, stride, 4);
        else
            v = sum_parts(proj + src, stride, splits);
        a += (v + bias[lane]) * (mod[p + gate] + mb[lane + gate]);
    }
    state[idx] = a;
    // Reuse the first block's residual for the next block's attention input.
    if (branch == 2 && !layer) {
        branch = 0;
        mod = next_mod;
        mb = next_bias;
    }
    if (branch != 2) {
        a = norm64(a, 1e-6f);
        uint shift = branch * 3 * 32;
        a = a * (1 + (mod[p + shift + 32] + mb[lane + shift + 32])) +
            (mod[p + shift] + mb[lane + shift]);
    }
    out[i] = norm64(a, 1e-5f) * gain[lane] + offset[lane];
}

// The recorded schedule fixes the residual source, layer and split count.
// Only the rollout step and shared prefix vary within a pipeline. Keep the
// generic entry for independent reduction-order tests with arbitrary splits.
#define JEPA_CONDITION(NAME, BRANCH, LAYER, PARTS)                                                 \
    kernel void NAME(device float2 *state, device float2 *out, device const float2 *proj,          \
                     device const float2 *bias, device const float2 *mod, device const float2 *mb, \
                     device const float2 *gain, device const float2 *offset,                       \
                     device const float2 *pos, device float2 *history,                             \
                     device const float2 *next_mod, device const float2 *next_bias,                \
                     constant uint *cfg, uint i [[thread_position_in_grid]]) {                     \
        condition_tile(state, out, proj, bias, mod, mb, gain, offset, pos, history, next_mod,      \
                       next_bias, uint4(BRANCH, LAYER, cfg[2], PARTS), i, cfg[4]);                 \
    }

JEPA_CONDITION(condition, cfg[0], cfg[1], cfg[3])
JEPA_CONDITION(condition_history, 0, 0, 16)
JEPA_CONDITION(condition_attention_full, 1, 0, 4)
JEPA_CONDITION(condition_attention_last, 1, 1, 8)
JEPA_CONDITION(condition_mlp_full, 2, 0, 16)
JEPA_CONDITION(condition_mlp_last, 2, 1, 16)
#undef JEPA_CONDITION

// Every SIMD lane sees the same causal length. Do not load V2 for the
// middle query: a masked NaN multiplied by zero would still propagate.
inline float2 middle_attention(float2 q, float2 k0, float2 k1, float2 v0, float2 v1) {
    float2 logits = float2(simd_sum(dot(q, k0)), simd_sum(dot(q, k1))) * .125f;
    float2 p = exp(logits - max(logits.x, logits.y));
    p /= p.x + p.y;
    return v0 * p.x + v1 * p.y;
}

inline void attention_tile(device const float2 *qkv, device float2 *out, uint last, uint i) {
    uint row = i / 128, t = last ? 2 : row / B;
    device const float2 *base = qkv + row % B * 384 + i % 128;
    if (t == 0) {
        out[i] = base[256];
        return;
    }
    float2 q = base[t * B * 384];
    if (t == 1) {
        out[i] = middle_attention(q, base[128], base[B * 384 + 128], base[256], base[B * 384 + 256]);
        return;
    }
    float3 logits;
    for (uint j = 0; j < 3; ++j) {
        float logit = simd_sum(dot(q, base[j * B * 384 + 128])) * .125f;
        logits[j] = logit;
    }
    float3 p = exp(logits - max(logits.x, max(logits.y, logits.z)));
    p /= p.x + p.y + p.z;
    out[i] = base[256] * p.x + base[B * 384 + 256] * p.y + base[2 * B * 384 + 256] * p.z;
}

// Split QKV is contiguous [3, B, 3, 256] FP32. Dispatch 128 lanes per
// output row into disjoint [3, B, 256] or [B, 256] storage. The last-only
// projection leaves Q0 and Q1 unwritten, so fix the query at compile time.
kernel void attention_full(device const float2 *qkv, device float2 *out,
                           uint i [[thread_position_in_grid]]) {
    attention_tile(qkv, out, 0, i);
}

kernel void attention_last(device const float2 *qkv, device float2 *out,
                           uint i [[thread_position_in_grid]]) {
    attention_tile(qkv, out, 1, i);
}

// One threadgroup owns a head and eight candidates. Pairs of SIMD groups
// split each 8 x 64 FP32 projection by column. The first frame needs no Q.
// Scratch holds [Q1,Q2,K0,K1,K2,V0,V1,V2], each [8,64], in 16 KiB.
template <bool last>
inline void project_attention(device const float *x, device const float *weights,
                              device float2 *out, threadgroup float *tile, uint2 group, uint simd,
                              uint lane) {
    const uint head = group.y, batch = group.x * 8;
    const uint task = simd / 2 + 1, first = (simd % 2) * 32;
    const uint frame = task / 3, plane = task % 3;
    if (!last || task != 3) {
        const uint row = frame * B + batch;
        device const float *w = weights + (plane * 4 + head) * D * D + first;
        simdgroup_float8x8 acc[4];
        for (uint j = 0; j < 4; ++j)
            acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < D; k += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, x + row * D + k, D);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(b, w + k * D + 8 * j, D);
                simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
            }
        }
        const uint slot = plane * 3 + frame - 1;
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[j], tile + slot * 8 * D + first + 8 * j, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group per output row. Every lane reads two adjacent channels.
    constexpr uint stride = 8 * 32;
    for (uint r = simd; r < (last ? 8u : 24u); r += 16) {
        const uint t = last ? 2 : r / 8;
        threadgroup const float2 *base =
            reinterpret_cast<threadgroup float2 *>(tile) + (r % 8) * 32 + lane;
        const uint dst = ((last ? 0 : t * B) + batch + r % 8) * 128 + head * 32 + lane;
        if (t == 0) {
            out[dst] = base[5 * stride];
            continue;
        }
        float2 q = base[(t - 1) * stride];
        if (t == 1) {
            out[dst] = middle_attention(q, base[2 * stride], base[3 * stride], base[5 * stride],
                                        base[6 * stride]);
            continue;
        }
        float3 logits;
        for (uint j = 0; j < 3; ++j) {
            float logit = simd_sum(dot(q, base[(2 + j) * stride])) * .125f;
            logits[j] = logit;
        }
        float3 p = exp(logits - max(logits.x, max(logits.y, logits.z)));
        p /= p.x + p.y + p.z;
        out[dst] = base[5 * stride] * p.x + base[6 * stride] * p.y + base[7 * stride] * p.z;
    }
}

#define JEPA_QKV(NAME, LAST)                                                                       \
    kernel void NAME(device const float *x, device const float *weights, device float2 *out,       \
                     uint2 group [[threadgroup_position_in_grid]],                                 \
                     uint simd [[simdgroup_index_in_threadgroup]],                                 \
                     uint lane [[thread_index_in_simdgroup]]) {                                    \
        threadgroup float tile[4096];                                                              \
        project_attention<LAST>(x, weights, out, tile, group, simd, lane);                         \
    }
JEPA_QKV(qkv_full, false)
JEPA_QKV(qkv_last, true)
#undef JEPA_QKV

inline void finish_tile(device const float2 *proj, device const float2 *bias,
                        device const float2 *input, device float *cost, uint parts, uint i) {
    float2 a = prediction(proj, bias, parts, i);
    float2 d = a - input[(3 * 64 + 4 + 64 * 8 * 2) / 2 + i % 32];
    float s = simd_sum(dot(d, d));
    if (i % 32 == 0)
        cost[i / 32] = s;
}

kernel void finish(device const float2 *proj, device const float2 *bias,
                   device const float2 *input, device float *cost, constant uint &parts,
                   uint i [[thread_position_in_grid]]) {
    finish_tile(proj, bias, input, cost, parts, i);
}

// Planning works on 64 candidate sequences of 16 action coordinates. The hash
// maps each (seed, iteration, coordinate) counter to one Box-Muller input.
struct plan_config {
    uint iteration, elites, seed_lo, seed_hi;
    float mean, sigma, floor_std, momentum, temperature, lo, hi;
    uint replay;
};

inline uint scramble(uint x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
inline float uniform01(uint counter, constant plan_config &p) {
    uint bits = scramble(((counter + 2048u * p.iteration) ^ p.seed_lo) + scramble(p.seed_hi));
    return (float(bits >> 9) + 0.5f) * (1.f / 8388608.f);
}

kernel void draw_plans(device float *input, device const float *stats, device const float *noise,
                       constant plan_config &p, uint i [[thread_position_in_grid]]) {
    float u = uniform01(2 * i, p), v = uniform01(2 * i + 1, p);
    float z =
        p.replay ? noise[1024 * p.iteration + i] : sqrt(-2.f * log(u)) * cos(6.28318530718f * v);
    float mu = p.iteration ? stats[i % 16] : p.mean;
    float sigma = p.iteration ? stats[i % 16 + 16] : p.sigma;
    float x = mu + sigma * z;
    input[196 + i] = p.lo < p.hi ? clamp(x, p.lo, p.hi) : x;
}

kernel void update_plans(device const float *input, device const float *cost, device float *stats,
                         constant plan_config &p, uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float weights[64];
    threadgroup uint valid[64];
    float c = cost[lane], best = c;
    uint rank = 0;
    for (uint i = 0; i < 64; ++i) {
        rank += (cost[i] < c || (cost[i] == c && i < lane)) ? 1u : 0u;
        best = min(best, cost[i]);
    }
    valid[lane] = isfinite(c);
    weights[lane] = p.elites ? float(rank < p.elites) : exp((best - c) / p.temperature);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 16)
        return;
    float sum = 0, weighted = 0;
    bool ok = true;
    for (uint i = 0; i < 64; ++i) {
        ok = ok && valid[i];
        sum += weights[i];
        weighted += weights[i] * input[196 + i * 16 + lane];
    }
    float mean = weighted / sum, var = 0, concentration = 0;
    for (uint i = 0; i < 64; ++i) {
        float d = input[196 + i * 16 + lane] - mean, w = weights[i] / sum;
        var += w * d * d;
        concentration += w * w;
    }
    float mu = p.iteration ? stats[lane] : p.mean;
    float sigma = p.iteration ? stats[lane + 16] : p.sigma;
    if (p.elites > 1)
        var *= float(p.elites) / float(p.elites - 1);
    if (!p.elites)
        var += concentration * sigma * sigma;
    float next = mix(mean, mu, p.momentum);
    float sd = mix(sqrt(max(0.f, var)), sigma, p.momentum);
    bool good = ok && isfinite(next) && isfinite(var) && isfinite(sd);
    stats[lane] = good ? (p.lo < p.hi ? clamp(next, p.lo, p.hi) : next) : NAN;
    stats[lane + 16] = good ? max(p.floor_std, sd) : NAN;
}
