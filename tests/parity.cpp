#include "jepa.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using floats = std::vector<float>;
static floats read(const std::string &dir, const char *name) {
    std::ifstream f(dir + "/" + name + ".bin", std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || f.tellg() % sizeof(float))
        throw std::runtime_error(name);
    floats v(size_t(f.tellg()) / sizeof(float));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(float)))
        throw std::runtime_error(name);
    return v;
}
static void check(int rc) {
    if (rc)
        throw std::runtime_error(jepa_error());
}
static void compare(const char *name, const floats &actual, const floats &ref) {
    if (actual.size() != ref.size())
        throw std::runtime_error("fixture size mismatch");
    float worst = 0;
    size_t at = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float err = std::abs(actual[i] - ref[i]);
        if (!std::isfinite(err))
            throw std::runtime_error("nonfinite result");
        if (err > worst) {
            worst = err;
            at = i;
        }
    }
    std::printf("%s max_abs=%g at %zu (%g vs %g)\n", name, worst, at, actual.at(at), ref.at(at));
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::abs(actual[i] - ref[i]) > 1e-4f + 1e-4f * std::abs(ref[i]))
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
}

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 3)
        throw std::runtime_error("usage: parity FIXTURES [DEVICE]");
    const std::string dir = argv[1];
    jepa_model *raw = nullptr;
    check(jepa_model_load((dir + "/model.gguf").c_str(), &raw));
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model(raw, jepa_model_free);
    jepa_context *ctx = nullptr;
    check(jepa_context_create(raw, argc == 3 ? argv[2] : "CPU", 2, &ctx));
    std::unique_ptr<jepa_context, decltype(&jepa_context_free)> owner(ctx, jepa_context_free);
    const auto cfg = jepa_model_config(raw);
    const auto pixels = read(dir, "pixels"), states = read(dir, "states");
    floats encoded(states.size());
    check(jepa_encode(ctx, {pixels.data(), pixels.size()}, {encoded.data(), encoded.size()}));
    compare("encode", encoded, states);
    floats first(cfg.dim);
    check(jepa_encode(ctx, {pixels.data(), 3UL * cfg.image_size * cfg.image_size},
                      {first.data(), first.size()}));
    compare("single", first, floats(states.begin(), states.begin() + cfg.dim));
    if (!jepa_encode(ctx, {pixels.data(), pixels.size() - 1}, {first.data(), first.size()}))
        throw std::runtime_error("accepted invalid frame count");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
