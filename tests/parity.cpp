#include "jepa.h"
#include <algorithm>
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
struct Comparator {
    bool mixed;
    void operator()(const char *name, const floats &actual, const floats &ref) const {
        if (actual.size() != ref.size())
            throw std::runtime_error("fixture size mismatch");
        double error2 = 0, norm2 = 0;
        float worst = 0;
        size_t at = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float err = std::abs(actual[i] - ref[i]);
            if (!std::isfinite(err))
                throw std::runtime_error("nonfinite result");
            error2 += double(err) * err;
            norm2 += double(ref[i]) * ref[i];
            if (err > worst) {
                worst = err;
                at = i;
            }
        }
        std::printf("%s max_abs=%g at %zu (%g vs %g)\n", name, worst, at, actual.at(at),
                    ref.at(at));
        if (mixed) {
            const double rel = std::sqrt(error2 / std::max(1.e-20, norm2));
            std::printf("mixed precision rel_l2=%g\n", rel);
            if (rel > 0.01)
                throw std::runtime_error(std::string(name) + " relative L2 exceeds 1%");
            return;
        }
        for (size_t i = 0; i < ref.size(); ++i)
            if (std::abs(actual[i] - ref[i]) > 1e-4f + 1e-4f * std::abs(ref[i]))
                throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
    }
};

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 4 || (argc == 4 && std::string(argv[3]) != "--mixed"))
        throw std::runtime_error("usage: jepa-parity FIXTURES [DEVICE [--mixed]]");
    const Comparator compare{argc == 4};
    const std::string dir = argv[1];
    jepa_model *raw = nullptr;
    check(jepa_model_load((dir + "/model.gguf").c_str(), &raw));
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model(raw, jepa_model_free);
    jepa_context *ctx = nullptr;
    check(jepa_context_create(raw, argc >= 3 ? argv[2] : "CPU", 2, &ctx));
    std::unique_ptr<jepa_context, decltype(&jepa_context_free)> owner(ctx, jepa_context_free);
    const auto cfg = jepa_model_config(raw);
    const auto pixels = read(dir, "pixels"), states = read(dir, "states");
    floats encoded(states.size());
    check(jepa_encode(ctx, {pixels.data(), pixels.size()}, {encoded.data(), encoded.size()}));
    compare("encode", encoded, states);
    floats first(cfg.dim);
    check(jepa_encode(
        ctx, {pixels.data(), 3UL * jepa_model_frames(raw) * cfg.image_size * cfg.image_size},
        {first.data(), first.size()}));
    compare("single", first, floats(states.begin(), states.begin() + cfg.dim));
    if (!jepa_encode(ctx, {pixels.data(), pixels.size() - 1}, {first.data(), first.size()}))
        throw std::runtime_error("accepted invalid frame count");
    if (!cfg.action_dim)
        return 0;
    const size_t d = cfg.dim, a = cfg.action_dim;
    const auto actions = read(dir, "actions"), trajectory = read(dir, "trajectory");
    const auto candidates = read(dir, "candidates"), scores = read(dir, "scores");
    if (states.size() != 4 * d || actions.size() != 10 * a || candidates.size() != 5 * 8 * a ||
        scores.size() != 5)
        throw std::runtime_error("unexpected world model fixture");
    const jepa_input past{actions.data(), 2 * a}, initial{states.data(), 3 * d},
        goal{states.data() + 3 * d, d};
    floats path(11 * d), costs(5);
    check(jepa_rollout(ctx, initial, {actions.data(), actions.size()}, {path.data(), path.size()}));
    compare("trajectory", path, trajectory);
    check(jepa_score(ctx, initial, past, {candidates.data(), candidates.size()}, goal,
                     {costs.data(), costs.size()}));
    compare("score", costs, scores);
    if (std::min_element(costs.begin(), costs.end()) - costs.begin() !=
        std::min_element(scores.begin(), scores.end()) - scores.begin())
        throw std::runtime_error("candidate ordering changed");
    for (size_t h : {size_t(1), size_t(3)}) {
        const jepa_input seed{states.data(), h * d};
        const jepa_input prior{h > 1 ? actions.data() : nullptr, (h - 1) * a};
        floats serial(scores.size()), window((h + 8) * d);
        for (size_t i = 0; i < scores.size(); ++i) {
            floats full(actions.begin(), actions.begin() + (h - 1) * a);
            full.insert(full.end(), candidates.begin() + i * 8 * a,
                        candidates.begin() + (i + 1) * 8 * a);
            check(jepa_rollout(ctx, seed, {full.data(), full.size()},
                               {window.data(), window.size()}));
            for (size_t j = 0; j < d; ++j) {
                float delta = window[(h + 7) * d + j] - goal.data[j];
                serial[i] +=
                    jepa_model_cost(raw) == JEPA_COST_MEAN_L1 ? std::abs(delta) / d : delta * delta;
            }
        }
        check(jepa_score(ctx, seed, prior, {candidates.data(), candidates.size()}, goal,
                         {costs.data(), costs.size()}));
        compare("batch vs serial", costs, serial);
    }
    // Reversed duplicates also cross the BLAS dispatch threshold on CPU.
    constexpr size_t count = 64;
    floats many(count * 8 * a), expected(count), repeated(count);
    for (size_t i = 0; i < count; ++i) {
        const auto j = 4 - i % 5;
        std::copy_n(candidates.data() + j * 8 * a, 8 * a, many.data() + i * 8 * a);
        expected[i] = scores[j];
    }
    check(jepa_score(ctx, initial, past, {many.data(), many.size()}, goal,
                     {repeated.data(), repeated.size()}));
    compare("repeated candidates", repeated, expected);
    // Keep graph dimensions unchanged while the action buffer contents change.
    std::rotate(many.begin(), many.begin() + 8 * a, many.end());
    std::rotate(expected.begin(), expected.begin() + 1, expected.end());
    check(jepa_score(ctx, initial, past, {many.data(), many.size()}, goal,
                     {repeated.data(), repeated.size()}));
    compare("replayed candidates", repeated, expected);
    if (argc == 2 || std::string(argv[2]) == "CPU") {
        // Native AVX-512 single-worker builds reuse action projections across steps.
        jepa_context *single = nullptr;
        check(jepa_context_create(raw, "CPU", 1, &single));
        std::unique_ptr<jepa_context, decltype(&jepa_context_free)> worker(single,
                                                                           jepa_context_free);
        check(jepa_score(single, initial, past, {many.data(), many.size()}, goal,
                         {repeated.data(), repeated.size()}));
        compare("single-worker batch", repeated, expected);
    }
    floats short_path(9 * d);
    check(jepa_rollout(ctx, {states.data(), d}, {actions.data(), 8 * a},
                       {short_path.data(), short_path.size()}));
    compare("short history", short_path, read(dir, "short"));
    if (!jepa_score(ctx, initial, {nullptr, 0}, {candidates.data(), candidates.size()}, goal,
                    {costs.data(), costs.size()}))
        throw std::runtime_error("missing past actions accepted");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
