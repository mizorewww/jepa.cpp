#ifndef JEPA_H
#define JEPA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jepa_model jepa_model;

typedef struct {
    uint32_t image_size, patch_size, dim, depth, heads, cls;
    uint32_t action_dim, history, pred_depth, pred_heads;
} jepa_config;

// Calls return 0 on success. Error text is local to the calling thread.
const char *jepa_error(void);
int jepa_model_load(const char *path, jepa_model **out);
void jepa_model_free(jepa_model *model);
jepa_config jepa_model_config(const jepa_model *model);

#ifdef __cplusplus
}
#endif
#endif
