#ifndef JEPA_H
#define JEPA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Increment on any incompatible change to public layouts or calling conventions.
#define JEPA_ABI_VERSION 1u
uint32_t jepa_abi_version(void);

typedef struct jepa_model jepa_model;
typedef struct jepa_context jepa_context;

typedef struct {
    uint32_t image_size, patch_size, dim, depth, heads, cls;
    uint32_t action_dim, history, pred_depth, pred_heads;
} jepa_config;

// Calls return 0 on success. Error text is local to the calling thread.
const char *jepa_error(void);
int jepa_model_load(const char *path, jepa_model **out);
void jepa_model_free(jepa_model *model);
jepa_config jepa_model_config(const jepa_model *model);
uint32_t jepa_model_frames(const jepa_model *model);
// State width is config.dim = tokens * channels. Pooled models return one token.
uint32_t jepa_model_tokens(const jepa_model *model);
enum { JEPA_COST_SQUARED_L2 = 0, JEPA_COST_MEAN_L1 = 1 };
int jepa_model_cost(const jepa_model *model);

// The model must outlive its contexts. Each context supports one call at a time.
// Device is a ggml device name, e.g. "CPU". threads applies to the CPU backend.
int jepa_context_create(const jepa_model *model, const char *device, int threads,
                        jepa_context **out);
void jepa_context_free(jepa_context *ctx);

// Contiguous row-major float32 buffers. Counts are in elements. No aliasing.
// All inputs are in normalized model space. Outputs are caller-owned.
typedef struct {
    const float *data;
    size_t size;
} jepa_input;
typedef struct {
    float *data;
    size_t size;
} jepa_output;

// [B,3,frames,image_size,image_size] -> [B,D]. CLS or mean of patches for a CLS-free encoder.
int jepa_encode(jepa_context *ctx, jepa_input pixels, jepa_output states);
// H-JEPA exports one model per level. An upper level consumes lower-level vectors.
typedef struct {
    uint32_t level, lower_dim, stride, window;
} jepa_hierarchy;
jepa_hierarchy jepa_model_hierarchy(const jepa_model *model);
// [T,A] -> [T,D] for LeWM and H-JEPA.
int jepa_embed_actions(jepa_context *ctx, jepa_input actions, jepa_output embeddings);
// [T,lower_dim] -> [1+(T-window)/stride,D], complete windows only.
int jepa_compress_states(jepa_context *ctx, jepa_input lower, jepa_output states);
// [T,lower_dim] -> [(T-window+1)/stride,A], using complete action chunks.
int jepa_compress_actions(jepa_context *ctx, jepa_input lower, jepa_output actions);

// [H,D], [H-1+K,A] -> [H+K,D]. Includes initial history. 1 <= H <= history.
int jepa_rollout(jepa_context *ctx, jepa_input states, jepa_input actions, jepa_output trajectory);
// [H,D], [H-1,A], [S,K,A], [D] -> [S]. Uses jepa_model_cost on the last state.
int jepa_score(jepa_context *ctx, jepa_input states, jepa_input past, jepa_input candidates,
               jepa_input goal, jepa_output costs);

#ifdef __cplusplus
}
#endif
#endif
