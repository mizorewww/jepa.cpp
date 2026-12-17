// Included by the Objective-C++ adapter and embedded into Metal source.
// All arrays are contiguous FP32 with offsets divisible by 8 bytes.
// MLP expansion uses [256,64,8] and contraction uses [2048,64].
struct rollout_mlp {
    float up[2048 * 64], bias[2048], down[2048 * 64], output_bias[64];
};

struct rollout_block {
    float modulation_bias[384];
    float attention_gain[64], attention_bias[64];
    float qkv[768 * 64], projection[64 * 256], projection_bias[64];
    float mlp_gain[64], mlp_bias[64];
    rollout_mlp mlp;
};

struct rollout_weights {
    float position[3 * 64];
    rollout_block blocks[2];
    float gain[64], bias[64];
    rollout_mlp head;
};
