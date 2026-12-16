#include "jepa.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: jepa-info MODEL.gguf\n");
        return 2;
    }
    jepa_model *model = NULL;
    if (jepa_model_load(argv[1], &model)) {
        fprintf(stderr, "%s\n", jepa_error());
        return 1;
    }
    const jepa_config c = jepa_model_config(model);
    printf("image=%u patch=%u dim=%u depth=%u heads=%u cls=%u\n", c.image_size, c.patch_size, c.dim,
           c.depth, c.heads, c.cls);
    const uint32_t tokens = jepa_model_tokens(model);
    const jepa_hierarchy h = jepa_model_hierarchy(model);
    printf("frames=%u tokens=%u channels=%u level=%u\n", jepa_model_frames(model), tokens,
           c.dim / tokens, h.level);
    if (h.level > 1)
        printf("lower_dim=%u stride=%u window=%u\n", h.lower_dim, h.stride, h.window);
    if (c.action_dim) {
        printf("actions=%u history=%u pred_depth=%u pred_heads=%u\n", c.action_dim, c.history,
               c.pred_depth, c.pred_heads);
        printf("cost=%s\n", jepa_model_cost(model) == JEPA_COST_MEAN_L1 ? "mean_l1" : "squared_l2");
    }
    jepa_model_free(model);
    return 0;
}
