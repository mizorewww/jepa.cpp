#include <jepa-plan.h>
#include <jepa.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2 || jepa_abi_version() != JEPA_ABI_VERSION || !jepa_plan_default_params().samples)
        return 1;
    jepa_model *model = NULL;
    if (jepa_model_load(argv[1], &model)) {
        fprintf(stderr, "%s\n", jepa_error());
        return 1;
    }
    const jepa_config config = jepa_model_config(model);
    jepa_model_free(model);
    return config.dim == 0;
}
