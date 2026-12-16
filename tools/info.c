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
    printf("frames=%u\n", jepa_model_frames(model));
    if (c.action_dim)
        printf("actions=%u history=%u pred_depth=%u pred_heads=%u\n", c.action_dim, c.history,
               c.pred_depth, c.pred_heads);
    jepa_model_free(model);
    return 0;
}
