// One threadgroup owns eight candidates. Every device-buffer index keeps
// this slice of the candidate axis, so barriers never span threadgroups.
inline device const float2 *pairs(device const float *p) {
    return reinterpret_cast<device const float2 *>(p);
}

// Each SIMD group owns eight candidates and C adjacent 8-column tiles.
// QKV uses 64 channels per group. The smaller output projection uses 16.
template <uint N, uint K, uint C>
inline void rollout_product(device const float *x, device const float *w, device float *out,
                            uint frames, uint first, uint simd, uint groups, bool last = false) {
    constexpr uint width = 8 * C, columns = N / width;
    static_assert(N % width == 0 && K % 8 == 0, "incomplete rollout tile");
    // Q occupies four 64-column tiles per frame. Skip the first frame's
    // queries in both blocks and the second frame's in the final block.
    static_assert(N != 768 || width == 64, "invalid QKV tile");
    const uint count = frames * columns - (N == 768 ? (last ? 8 : 4) : 0);
    for (uint index = simd; index < count; index += groups) {
        const uint tile = index + (N == 768 ? (last && index >= 8 ? 8 : 4) : 0);
        const uint row = first + tile / columns * B, col = tile % columns * width;
        simdgroup_float8x8 acc[C];
        for (uint j = 0; j < C; ++j)
            acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < K; k += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, x + row * K + k, K);
            for (uint j = 0; j < C; ++j) {
                simdgroup_load(b, w + (col + 8 * j) * K + k, K, 0, true);
                simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
            }
        }
        for (uint j = 0; j < C; ++j)
            simdgroup_store(acc[j], out + row * N + col + 8 * j, N);
    }
}

inline void rollout_feed_forward(device const float *x, device const rollout_mlp &w,
                                 device float *proj, uint frames, uint first, uint simd,
                                 uint groups, uint parts) {
    for (uint i = simd; i < frames * parts; i += groups) {
        uint row = (i / parts) * B + first;
        fused_mlp_tile(x, w.up, w.bias, w.down, proj, uint2(frames * B, parts),
                       uint2(row / 8, i % parts));
    }
}

kernel void persistent_rollout(device const rollout_weights &w, device const float2 *input,
                               device float2 *history, device const float2 *mod0,
                               device const float2 *mod1, device float2 *state, device float *h,
                               device float *qkv, device float *mixed, device float *proj,
                               device float *cost, constant uint &parts,
                               uint slice [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint groups [[simdgroups_per_threadgroup]]) {
    const uint first = slice * 8;
    device float2 *hidden = reinterpret_cast<device float2 *>(h);
    for (uint t = 0; t < 8; ++t) {
        for (uint l = 0; l < 2; ++l) {
            device const rollout_block &b = w.blocks[l];
            const uint frames = l ? 1 : 3;
            device const float2 *mod = l ? mod1 : mod0;
            if (!l) {
                for (uint r = simd; r < 24; r += groups) {
                    uint row = first + r % 8 + (r / 8) * B;
                    condition_tile(state, hidden, pairs(proj), pairs(w.head.output_bias), mod,
                                   pairs(b.modulation_bias), pairs(b.attention_gain),
                                   pairs(b.attention_bias), pairs(w.position), history, mod1,
                                   pairs(w.blocks[1].modulation_bias), uint4(0, l, t, parts),
                                   row * 32 + lane);
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            rollout_product<768, 64, 8>(h, b.qkv, qkv, 3, first, simd, groups, l == 1);
            threadgroup_barrier(mem_flags::mem_device);
            auto values = reinterpret_cast<device float2 *>(mixed);
            // The first causal row has one key, so its attention output is V.
            // Copy 128 float2 pairs per candidate without reading the skipped Q.
            if (!l) {
                for (uint i = simd * 32 + lane; i < 8 * 128; i += groups * 32)
                    values[first * 128 + i] = pairs(qkv)[(first + i / 128) * 384 + 256 + i % 128];
            }
            for (uint i = simd + (l ? 0 : 32); i < frames * 8 * 4; i += groups) {
                uint row = first + (i / 4) % 8 + (i / 32) * B;
                attention_tile(pairs(qkv), values, l, row * 128 + (i % 4) * 32 + lane);
            }
            threadgroup_barrier(mem_flags::mem_device);
            rollout_product<64, 256, 2>(mixed, b.projection, proj, frames, first, simd, groups);
            threadgroup_barrier(mem_flags::mem_device);
            for (uint r = simd; r < frames * 8; r += groups) {
                uint row = first + r % 8 + (r / 8) * B;
                condition_tile(state, hidden, pairs(proj), pairs(b.projection_bias), mod,
                               pairs(b.modulation_bias), pairs(b.mlp_gain), pairs(b.mlp_bias),
                               pairs(w.position), history, mod1, pairs(w.blocks[1].modulation_bias),
                               uint4(1, l, t, 1), row * 32 + lane);
            }
            threadgroup_barrier(mem_flags::mem_device);
            rollout_feed_forward(h, b.mlp, proj, frames, first, simd, groups, parts);
            threadgroup_barrier(mem_flags::mem_device);
            for (uint r = simd; r < frames * 8; r += groups) {
                uint row = first + r % 8 + (r / 8) * B;
                condition_tile(state, hidden, pairs(proj), pairs(b.mlp.output_bias), mod,
                               pairs(b.modulation_bias),
                               pairs(l ? w.gain : w.blocks[1].attention_gain),
                               pairs(l ? w.bias : w.blocks[1].attention_bias), pairs(w.position),
                               history, mod1, pairs(w.blocks[1].modulation_bias),
                               uint4(2, l, t, parts), row * 32 + lane);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        rollout_feed_forward(h, w.head, proj, 1, first, simd, groups, parts);
        threadgroup_barrier(mem_flags::mem_device);
    }
    for (uint r = simd; r < 8; r += groups)
        finish_tile(pairs(proj), pairs(w.head.output_bias), input, cost, parts,
                    (first + r) * 32 + lane);
}
