#include "../bench/kernels/gpu_profile.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef __HIPCC__
#include "../kernels/gpu/attention.cuh"
#endif
#include "../kernels/gpu/mlp.cuh"
#include "../kernels/gpu/projection.cuh"

namespace {
jepa::bench::gpu_profile profile;
constexpr int B = 64, D = 64, H = 3, W = 2048;
using jepa::kernels::gpu::proj_parts;
using jepa::kernels::gpu::splits;
constexpr std::size_t kGuard = 32;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr double kTol = 2e-5;

void check(GPU(Error_t) err, const char *what) {
    if (err != GPU(Success))
        throw std::runtime_error(std::string(what) + ": " + GPU(GetErrorString)(err));
}

struct device_buffer {
    float *ptr = nullptr;
    explicit device_buffer(std::size_t count) {
        if (count)
            check(GPU(Malloc)(reinterpret_cast<void **>(&ptr), count * sizeof(float)), "Malloc");
    }
    ~device_buffer() {
        if (ptr)
            (void)GPU(Free)(ptr);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer &operator=(const device_buffer &) = delete;
    void upload(const std::vector<float> &src) const {
        if (!src.empty())
            check(GPU(Memcpy)(ptr, src.data(), src.size() * sizeof(float), GPU(MemcpyHostToDevice)),
                  "Memcpy H2D");
    }
    void download(std::vector<float> &dst) const {
        if (!dst.empty())
            check(GPU(Memcpy)(dst.data(), ptr, dst.size() * sizeof(float), GPU(MemcpyDeviceToHost)),
                  "Memcpy D2H");
    }
};

std::vector<float> fill(std::size_t n, double limit, std::uint64_t &state) {
    std::vector<float> v(n);
    for (float &dst : v) {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        dst = float((2.0 * double((z ^ (z >> 31)) >> 11) / 9007199254740992.0 - 1.0) * limit);
    }
    return v;
}

template <int N, int Inner, int Parts, bool Gelu = false, bool Wide = false, int SkipQueries = 0,
          bool Paired = false>
bool check_case(int rows, std::uint64_t &state, double &worst) {
    static_assert(!Paired ||
                  (N == 384 && Inner == 64 && Parts == 1 && !Gelu && !Wide && !SkipQueries));
    constexpr int planes = Paired ? 2 : Parts;
    constexpr int slice = Inner / Parts;
    const std::size_t in_size = std::size_t(rows) * Inner;
    const std::size_t w_size = std::size_t(N) * Inner * (Paired ? 2 : 1);
    const std::size_t out_size = std::size_t(planes) * rows * N;
    constexpr int width = Wide ? 128 : (SkipQueries ? jepa::kernels::gpu::qkv_tile : 32);
    const dim3 grid{N / width, unsigned(rows / width), planes};

    device_buffer d_input(in_size), d_weight(w_size), d_bias(Gelu ? std::size_t(N) : 0),
        d_out(out_size + 2 * kGuard);
    std::vector<float> got(out_size + 2 * kGuard, kNan), prev;
    d_out.upload(got);

    for (int pass = 0; pass < 2; ++pass) {
        const double limit = pass ? 0.4 : 0.5;
        auto input = fill(in_size, limit, state);
        auto weight = fill(w_size, limit, state);
        d_input.upload(input);
        d_weight.upload(weight);
        std::vector<float> bias;
        if constexpr (Gelu) {
            bias = fill(N, pass ? 4.5 : 3.5, state);
            d_bias.upload(bias);
        }

        constexpr auto name = Paired             ? "paired_modulation"
                              : SkipQueries == 1 ? "qkv_skip_one"
                              : SkipQueries == 2 ? "qkv_skip_two"
                              : Wide             ? "wide_product"
                              : Gelu             ? "expand_gelu"
                              : Inner == W       ? "contract"
                              : Inner == 256     ? "output"
                              : N == 768         ? "qkv"
                              : N == 384         ? "modulation"
                                                 : "action";
        profile.run(pass, name, rows, [&](GPU(Stream_t) stream) {
#ifndef __HIPCC__
            if constexpr (Paired) {
                jepa::kernels::gpu::paired_modulation<<<grid, 64, 0, stream>>>(
                    d_input.ptr, d_weight.ptr, d_weight.ptr + N * Inner, d_out.ptr + kGuard,
                    d_out.ptr + kGuard + rows * N, rows);
                return;
            }
#endif
            jepa::kernels::gpu::tiled_projection<N, Inner, Parts, Gelu, Wide, SkipQueries>
                <<<grid, Wide ? 256 : 64, 0, stream>>>(d_input.ptr, d_weight.ptr,
                                                       d_out.ptr + kGuard, rows, d_bias.ptr);
        });
        d_out.download(got);

        for (std::size_t i = 0; i < kGuard; ++i) {
            if (!std::isnan(got[i]) || !std::isnan(got[kGuard + out_size + i])) {
                std::fprintf(stderr,
                             "guard overwritten (N=%d Inner=%d Parts=%d Gelu=%d rows=%d pass=%d)\n",
                             N, Inner, Parts, int(Gelu), rows, pass);
                return false;
            }
        }

        double max_delta = 0.0;
        for (int p = 0; p < planes; ++p) {
            const int first = Paired ? 0 : p * slice;
            for (int r = 0; r < rows; ++r) {
                const float *x = input.data() + std::size_t(r) * Inner + first;
                const std::size_t row_off = (std::size_t(p) * rows + r) * N;
                const float *got_row = got.data() + kGuard + row_off;
                for (int c = 0; c < N; ++c) {
                    if (r < SkipQueries * B && c < 256) {
                        if (!std::isnan(got_row[c]))
                            throw std::runtime_error("unused query slot overwritten");
                        continue;
                    }
                    const float *w =
                        weight.data() + std::size_t(c + (Paired ? p * N : 0)) * Inner + first;
                    double ref = 0.0;
                    for (int k = 0; k < slice; ++k)
                        ref += double(x[k]) * double(w[k]);
                    if constexpr (Gelu) {
                        const double v = ref + double(bias[c]);
                        ref = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
                    }
                    const float y = got_row[c];
                    if (!std::isfinite(y)) {
                        std::fprintf(stderr,
                                     "non-finite output (N=%d Inner=%d Parts=%d Gelu=%d rows=%d "
                                     "pass=%d p=%d r=%d c=%d)\n",
                                     N, Inner, Parts, int(Gelu), rows, pass, p, r, c);
                        return false;
                    }
                    const double err = std::abs(double(y) - ref);
                    worst = std::max(worst, err);
                    if (err > kTol) {
                        std::fprintf(stderr,
                                     "mismatch (N=%d Inner=%d Parts=%d Gelu=%d rows=%d pass=%d "
                                     "p=%d r=%d c=%d): got=%.9g ref=%.9g err=%.3e\n",
                                     N, Inner, Parts, int(Gelu), rows, pass, p, r, c, double(y),
                                     ref, err);
                        return false;
                    }
                    if (pass)
                        max_delta =
                            std::max(max_delta, std::abs(double(y) - double(prev[row_off + c])));
                }
            }
        }
        if (pass == 0) {
            prev.assign(got.data() + kGuard, got.data() + kGuard + out_size);
        } else if (max_delta <= 1e-2) {
            std::fprintf(stderr,
                         "output unchanged (N=%d Inner=%d Parts=%d Gelu=%d rows=%d "
                         "max_delta=%.3e)\n",
                         N, Inner, Parts, int(Gelu), rows, max_delta);
            return false;
        }
    }
    return true;
}

#ifndef __HIPCC__
// Compare every head against FP64 products and a causal softmax in the
// original weight layout. Both output shapes reuse the same packed weights.
template <bool last> bool check_attention(std::uint64_t &state, double &worst) {
    namespace gpu = jepa::kernels::gpu;
    constexpr int rows = H * B, cols = 768, outputs = (last ? B : rows) * 256;
    device_buffer dx(rows * D), dw(cols * D), packed(cols * D), dy(outputs + 2 * kGuard);
    const auto weight = fill(cols * D, .35, state);
    dw.upload(weight);
    gpu::pack_attention<<<cols * D / 256, 256>>>(dw.ptr, packed.ptr);
    check(cudaGetLastError(), "pack_attention");
    std::vector<float> got(outputs + 2 * kGuard, kNan), prev;
    std::vector<double> qkv(rows * cols);
    dy.upload(got);
    for (int pass = 0; pass < 2; ++pass) {
        const auto input = fill(rows * D, pass ? .8 : .25, state);
        dx.upload(input);
        profile.run(pass, "fused_attention", outputs / 256, [&](cudaStream_t stream) {
            gpu::fused_attention<last><<<dim3(16, 4), gpu::attention_threads<last>, 0, stream>>>(
                dx.ptr, packed.ptr, dy.ptr + kGuard);
        });
        dy.download(got);
        for (std::size_t i = 0; i < kGuard; ++i)
            if (!std::isnan(got[i]) || !std::isnan(got[kGuard + outputs + i]))
                throw std::runtime_error("fused_attention wrote outside its buffer");
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                double ref = 0;
                for (int k = 0; k < D; ++k)
                    ref += double(input[r * D + k]) * weight[c * D + k];
                qkv[r * cols + c] = ref;
            }
        double max_delta = 0;
        for (int row = 0; row < outputs / 256; ++row)
            for (int head = 0; head < 4; ++head) {
                auto at = [&](int t, int p) {
                    return qkv.data() + (t * B + row % B) * cols + p * 256 + head * D;
                };
                const int t = last ? H - 1 : row / B;
                double prob[H]{}, total = 0;
                for (int j = 0; j <= t; ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += at(t, 0)[d] * at(j, 1)[d];
                    // Bounded random inputs keep the unshifted exponent finite.
                    prob[j] = std::exp(dot / std::sqrt(double(D)));
                    total += prob[j];
                }
                for (int d = 0; d < D; ++d) {
                    double ref = 0;
                    for (int j = 0; j <= t; ++j)
                        ref += prob[j] / total * at(j, 2)[d];
                    const int i = row * 256 + head * D + d;
                    const float y = got[kGuard + i];
                    const double err = std::abs(y - ref);
                    if (!std::isfinite(err) || err > kTol) {
                        std::fprintf(stderr, "attention last=%d pass=%d i=%d err=%.9g\n", int(last),
                                     pass, i, err);
                        return false;
                    }
                    worst = std::max(worst, err);
                    if (pass)
                        max_delta = std::max(max_delta, std::abs(double(y) - prev[kGuard + i]));
                }
            }
        if (pass && max_delta <= 1e-2)
            throw std::runtime_error("fused_attention output unchanged");
        prev = got;
    }
    return true;
}

#endif

// Evaluate both projections in the original weight layout. Check every
// partial sum before the score kernels can mask an error in reduction.
template <int tile> bool check_mlp(int rows, std::uint64_t &state, double &worst) {
    namespace gpu = jepa::kernels::gpu;
    constexpr int slice = W / splits;
    const auto up = fill(W * D, .3, state);
    const auto bias = fill(W, 3.5, state);
    const auto down = fill(D * W, .2, state);
    const int count = splits * rows * D;
    device_buffer du(W * D), db(W + 1), dd(D * W), packed(2 * W * D), dx(rows * D),
        dy(count + 2 * kGuard);
    du.upload(up);
    dd.upload(down);
    gpu::panel_pack<<<W * D / 256, 256>>>(du.ptr, dd.ptr, packed.ptr);
    check(GPU(GetLastError)(), "panel_pack");
    std::vector<float> output(count + 2 * kGuard, kNan);
    dy.upload(output);
    for (int pass = 0; pass < 2; ++pass) {
        const auto x = fill(rows * D, pass ? .5 : .25, state);
        dx.upload(x);
        // Pass zero offsets the bias by one float. Keep the timed pass aligned.
        float *channel = db.ptr + (pass == 0);
        check(GPU(Memcpy)(channel, bias.data(), W * sizeof(float), GPU(MemcpyHostToDevice)),
              "MLP bias");
        profile.run(pass, "fused_ffn", rows, [&](GPU(Stream_t) stream) {
            gpu::fused_ffn<tile>
                <<<dim3(rows / tile, splits), gpu::mlp::threads_for(tile), 0, stream>>>(
                    dx.ptr, packed.ptr, channel, packed.ptr + D * W, dy.ptr + kGuard, rows);
        });
        dy.download(output);
        for (std::size_t j = 0; j < kGuard; ++j)
            if (!std::isnan(output[j]) || !std::isnan(output[kGuard + count + j]))
                throw std::runtime_error("fused_ffn wrote outside its buffer");
        for (int row = 0; row < rows; ++row) {
            double hidden[W];
            for (int h = 0; h < W; ++h) {
                double v = bias[h];
                for (int j = 0; j < D; ++j)
                    v += double(x[row * D + j]) * up[h * D + j];
                hidden[h] = .5 * v * std::erfc(-v / std::sqrt(2.));
            }
            for (int part = 0; part < splits; ++part)
                for (int col = 0; col < D; ++col) {
                    double ref = 0;
                    for (int j = 0; j < slice; ++j) {
                        const int h = part * slice + j;
                        ref += hidden[h] * down[col * W + h];
                    }
                    const float got = output[kGuard + (part * rows + row) * D + col];
                    const double err = std::abs(got - ref);
                    if (!std::isfinite(got) || err > kTol) {
                        std::fprintf(stderr,
                                     "fused_ffn mismatch rows=%d pass=%d part=%d row=%d col=%d "
                                     "got=%.9g ref=%.9g\n",
                                     rows, pass, part, row, col, double(got), ref);
                        return false;
                    }
                    worst = std::max(worst, err);
                }
        }
    }
    return true;
}
} // namespace

int main(int argc, char **argv) {
    try {
        profile.enabled = argc == 2 && std::string(argv[1]) == "--profile";
#ifdef __HIPCC__
        const bool compare_qkv = argc == 2 && std::string(argv[1]) == "--profile-qkv";
        profile.enabled = profile.enabled || compare_qkv;
        constexpr auto usage = "usage: test-gpu-projection [--profile|--profile-qkv]";
#else
        constexpr auto usage = "usage: test-gpu-projection [--profile]";
#endif
        if (argc != 1 && !profile.enabled)
            throw std::invalid_argument(usage);
        int devices = 0;
        check(GPU(GetDeviceCount)(&devices), "GetDeviceCount");
        if (devices <= 0) {
            std::fprintf(stderr, "no GPU device available\n");
            return 1;
        }
        check(GPU(SetDevice)(0), "SetDevice");

        std::uint64_t state = 0x4a455041475055ULL;
        double worst = 0.0;
#ifdef __HIPCC__
        if (compare_qkv) {
            // Balance every position and every ordered transition within a
            // triplet. Reset the RNG so all kernels see the same inputs.
            int order[] = {0, 1, 2};
            do {
                for (int skip : order) {
                    auto seed = state;
                    const bool ok =
                        skip == 0   ? check_case<768, D, 1>(H * B, seed, worst)
                        : skip == 1 ? check_case<768, D, 1, false, false, 1>(H * B, seed, worst)
                                    : check_case<768, D, 1, false, false, 2>(H * B, seed, worst);
                    if (!ok)
                        return 1;
                }
            } while (std::next_permutation(order, order + 3));
            profile.report();
            std::fprintf(stderr, "max_abs=%.9g\n", worst);
            return 0;
        }
#endif
#ifndef __HIPCC__
        std::uint64_t attention_state = 0x4a4550414154544eULL;
        if (!check_attention<false>(attention_state, worst) ||
            !check_attention<true>(attention_state, worst))
            return 1;
#endif
        std::uint64_t mlp_state = 0x4a4550414d4c50ULL;
        // Check full tiles first so the original random fixtures stay fixed.
        namespace mlp = jepa::kernels::gpu::mlp;
        for (int rows : {B, H * B})
            if (!check_mlp<mlp::rows>(rows, mlp_state, worst))
                return 1;
        for (int rows : {mlp::prefix_rows + B, mlp::prefix_rows + 2 * B})
            if (!check_mlp<mlp::prefix_rows>(rows, mlp_state, worst))
                return 1;
        for (int rows : {B, H * B}) {
            if (!check_case<768, D, 1>(rows, state, worst) ||
                !check_case<D, 256, proj_parts>(rows, state, worst) ||
                !check_case<W, D, 1, true>(rows, state, worst) ||
                !check_case<D, W, splits>(rows, state, worst))
                return 1;
        }
        constexpr int action_rows = 32 + 8 * B;
        if (!check_case<D, D, 1>(action_rows, state, worst) ||
            !check_case<384, D, 1>(action_rows, state, worst) ||
            !check_case<256, 1024, 1, false, true>(256, state, worst))
            return 1;
#ifdef __HIPCC__
        if (!check_case<768, D, 1, false, false, 1>(H * B, state, worst) ||
            !check_case<768, D, 1, false, false, 2>(H * B, state, worst))
            return 1;
#else
        if (!check_case<384, D, 1, false, false, 0, true>(action_rows, state, worst))
            return 1;
#endif
        profile.report();
        std::fprintf(profile.enabled ? stderr : stdout, "max_abs=%.9g\n", worst);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
