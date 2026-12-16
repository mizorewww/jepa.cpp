#include "jepa-plan.h"
#include "jepa.h"
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE-754 f32 required");

namespace {
using floats = std::vector<float>;
constexpr uint64_t kMaxIO = static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max());
struct usage_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string &msg) {
    throw std::runtime_error(msg);
}
const char *env(const char *k) {
    const char *v = std::getenv(k);
    return (v && *v) ? v : nullptr;
}
jepa_input in_view(const floats &v) {
    return {v.empty() ? nullptr : v.data(), v.size()};
}
jepa_output out_view(floats &v) {
    return {v.data(), v.size()};
}

void usage(FILE *out) {
    std::fputs("usage:\n  jepa-cli encode  MODEL PIXELS OUT\n"
               "  jepa-cli rollout MODEL STATES ACTIONS OUT\n"
               "  jepa-cli score   MODEL STATES PAST CANDIDATES GOAL K OUT\n"
               "  jepa-cli plan    MODEL STATES PAST GOAL K OUT\n"
               "env: JEPA_DEVICE (CPU), JEPA_THREADS (hw), JEPA_PLAN_{METHOD,SAMPLES,ITERATIONS,\n"
               "     ELITES,INIT_STD,MIN_STD,MOMENTUM,TEMPERATURE,ACTION_MIN,ACTION_MAX,SEED}\n"
               "raw little-endian f32 in normalized model space; use '-' for PAST when H=1.\n",
               out);
}
size_t mul_checked(size_t a, size_t b, const char *what) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        fail(std::string("size overflow: ") + what);
    return a * b;
}
uint64_t parse_uint(const char *s, const char *name, uint64_t lo, uint64_t hi) {
    if (!s || s[0] < '0' || s[0] > '9')
        fail(std::string("invalid ") + name + ": " + (s ? s : ""));
    errno = 0;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end || v < lo || v > hi)
        fail(std::string("invalid ") + name + ": " + s);
    return static_cast<uint64_t>(v);
}
float parse_f32(const char *s, const char *name) {
    if (!s || !*s || std::strchr(" \t\n\r\f\v", static_cast<unsigned char>(s[0])))
        fail(std::string("invalid ") + name + ": " + (s ? s : ""));
    errno = 0;
    char *end = nullptr;
    const float v = std::strtof(s, &end);
    if (errno == ERANGE || end == s || *end || !std::isfinite(v))
        fail(std::string("invalid ") + name + ": " + s);
    return v;
}
void swap_le(floats &v) {
    const uint16_t one = 1;
    unsigned char lo = 0;
    std::memcpy(&lo, &one, 1);
    if (lo)
        return;
    for (float &x : v) {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        u = (u >> 24) | ((u >> 8) & 0xff00u) | ((u << 8) & 0xff0000u) | (u << 24);
        std::memcpy(&x, &u, 4);
    }
}
floats read_f32(const char *path, const char *label, bool allow_empty = false) {
    if (allow_empty && (!path || !*path || !std::strcmp(path, "-")))
        return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = f.tellg();
    if (!f || end < 0)
        fail(std::string("cannot read ") + label + " file: " + path);
    const auto bytes = static_cast<uint64_t>(end);
    if (bytes % 4)
        fail(std::string("invalid ") + label + " size (" + std::to_string(bytes) +
             " bytes): " + path);
    if (!bytes) {
        if (!allow_empty)
            fail(std::string("empty ") + label + " file: " + path);
        return {};
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) || bytes > kMaxIO)
        fail(std::string(label) + " file too large: " + path);
    floats v(static_cast<size_t>(bytes / 4));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(bytes)))
        fail(std::string("cannot read ") + label + " file: " + path);
    swap_le(v);
    return v;
}
void write_f32(const char *path, floats &v) {
    const size_t bytes = mul_checked(v.size(), 4u, "output");
    if (static_cast<uint64_t>(bytes) > kMaxIO)
        fail("output too large");
    swap_le(v);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (f && bytes)
        f.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(bytes));
    f.close();
    if (!f)
        fail(std::string("cannot write output file: ") + path);
}
size_t check_mult(const floats &v, size_t unit, const char *name) {
    if (!unit || v.size() % unit)
        fail(std::string("invalid ") + name + " size: got " + std::to_string(v.size()) +
             " floats, expected multiple of " + std::to_string(unit));
    return v.size() / unit;
}
void check_eq(const floats &v, size_t want, const char *name) {
    if (v.size() != want)
        fail(std::string("invalid ") + name + " size: got " + std::to_string(v.size()) +
             " floats, expected " + std::to_string(want));
}
void check_jepa(int rc) {
    if (rc) {
        const char *m = jepa_error();
        fail((m && *m) ? m : "libjepa call failed");
    }
}
void check_plan(int rc) {
    if (!rc)
        return;
    const char *pm = jepa_plan_error(), *jm = jepa_error();
    fail(std::string(pm && *pm ? pm : "jepa_plan failed") +
         (jm && *jm ? std::string(": ") + jm : ""));
}
jepa_plan_params plan_params(uint32_t k) {
    jepa_plan_params p = jepa_plan_default_params();
    p.horizon = k;
    if (const char *m = env("JEPA_PLAN_METHOD")) {
        if (!std::strcmp(m, "cem") || !std::strcmp(m, "CEM"))
            p.method = JEPA_PLAN_CEM;
        else if (!std::strcmp(m, "mppi") || !std::strcmp(m, "MPPI"))
            p.method = JEPA_PLAN_MPPI;
        else
            fail(std::string("invalid JEPA_PLAN_METHOD (expected cem or mppi): ") + m);
    }
    auto u32 = [&](const char *n, uint32_t &d) {
        if (const char *v = env(n))
            d = static_cast<uint32_t>(parse_uint(v, n, 1, UINT32_MAX));
    };
    auto f32 = [&](const char *n, float &d) {
        if (const char *v = env(n))
            d = parse_f32(v, n);
    };
    u32("JEPA_PLAN_SAMPLES", p.samples);
    u32("JEPA_PLAN_ITERATIONS", p.iterations);
    u32("JEPA_PLAN_ELITES", p.elites);
    f32("JEPA_PLAN_INIT_STD", p.init_std);
    f32("JEPA_PLAN_MIN_STD", p.min_std);
    f32("JEPA_PLAN_MOMENTUM", p.momentum);
    f32("JEPA_PLAN_TEMPERATURE", p.temperature);
    f32("JEPA_PLAN_ACTION_MIN", p.action_min);
    f32("JEPA_PLAN_ACTION_MAX", p.action_max);
    if (const char *v = env("JEPA_PLAN_SEED"))
        p.seed = parse_uint(v, "JEPA_PLAN_SEED", 0, UINT64_MAX);
    return p;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 2)
        throw usage_error("missing subcommand");
    const std::string cmd = argv[1];
    if (argc == 2 && (cmd == "-h" || cmd == "--help")) {
        usage(stdout);
        return 0;
    }
    const int need = cmd == "encode"    ? 5
                     : cmd == "rollout" ? 6
                     : cmd == "score"   ? 9
                     : cmd == "plan"    ? 8
                                        : 0;
    if (!need)
        throw usage_error("unknown subcommand: " + cmd);
    if (argc != need)
        throw usage_error("wrong argument count for " + cmd);

    const char *dev_env = env("JEPA_DEVICE"), *device = dev_env ? dev_env : "CPU";
    const unsigned hw = std::thread::hardware_concurrency();
    int threads = hw ? static_cast<int>(hw > 64u ? 64u : hw) : 1;
    if (const char *t = env("JEPA_THREADS"))
        threads = static_cast<int>(parse_uint(
            t, "JEPA_THREADS", 1, static_cast<uint64_t>(std::numeric_limits<int>::max())));

    jepa_model *raw_model = nullptr;
    check_jepa(jepa_model_load(argv[2], &raw_model));
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model(raw_model, jepa_model_free);
    const jepa_config cfg = jepa_model_config(model.get());
    auto make_ctx = [&] {
        jepa_context *raw = nullptr;
        check_jepa(jepa_context_create(model.get(), device, threads, &raw));
        return std::unique_ptr<jepa_context, decltype(&jepa_context_free)>(raw, jepa_context_free);
    };

    if (cmd == "encode") {
        if (!cfg.image_size)
            fail("upper levels require lower-level states");
        const size_t frame =
            mul_checked(3u * jepa_model_frames(model.get()),
                        mul_checked(cfg.image_size, cfg.image_size, "frame"), "frame");
        const floats pixels = read_f32(argv[3], "pixels");
        if (!cfg.dim)
            fail("invalid model dim");
        floats out(mul_checked(check_mult(pixels, frame, "pixels"), cfg.dim, "states"));
        check_jepa(jepa_encode(make_ctx().get(), in_view(pixels), out_view(out)));
        write_f32(argv[4], out);
        return 0;
    }
    if (!cfg.action_dim || !cfg.history || !cfg.dim)
        fail("model has no action predictor");
    const floats states = read_f32(argv[3], "states");
    const size_t h = check_mult(states, cfg.dim, "states");
    if (h < 1 || h > cfg.history)
        fail("invalid history length H=" + std::to_string(h) + ", expected 1.." +
             std::to_string(cfg.history));
    if (cmd == "rollout") {
        const floats actions = read_f32(argv[4], "actions");
        const size_t n = check_mult(actions, cfg.action_dim, "actions");
        if (n < h || n == std::numeric_limits<size_t>::max())
            fail("invalid actions count: got " + std::to_string(n) +
                 ", need at least H=" + std::to_string(h));
        floats out(mul_checked(n + 1, cfg.dim, "trajectory"));
        check_jepa(
            jepa_rollout(make_ctx().get(), in_view(states), in_view(actions), out_view(out)));
        write_f32(argv[5], out);
        return 0;
    }
    const bool is_score = (cmd == "score");
    const uint32_t k =
        static_cast<uint32_t>(parse_uint(argv[is_score ? 7 : 6], "horizon K", 1, UINT32_MAX));
    const floats past = read_f32(argv[4], "past", true);
    check_eq(past, mul_checked(h - 1, cfg.action_dim, "past actions"), "past");
    const floats goal = read_f32(argv[is_score ? 6 : 5], "goal");
    check_eq(goal, cfg.dim, "goal");
    if (is_score) {
        const floats cands = read_f32(argv[5], "candidates");
        floats costs(
            check_mult(cands, mul_checked(k, cfg.action_dim, "candidate horizon"), "candidates"));
        check_jepa(jepa_score(make_ctx().get(), in_view(states), in_view(past), in_view(cands),
                              in_view(goal), out_view(costs)));
        write_f32(argv[8], costs);
    } else {
        const jepa_plan_params params = plan_params(k);
        floats out(mul_checked(k, cfg.action_dim, "planned actions"));
        check_plan(jepa_plan(make_ctx().get(), in_view(states), in_view(past), in_view(goal),
                             &params, out_view(out)));
        write_f32(argv[7], out);
    }
    return 0;
} catch (const usage_error &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    usage(stderr);
    return 2;
} catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
