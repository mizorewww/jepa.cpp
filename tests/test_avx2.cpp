#include "../kernels/cpu/x86/avx2.h"
#include "../kernels/cpu/x86/int8_avx2.h"
#include "../kernels/cpu/x86/normalize_avx2.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int run_avx2_tests() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Check AVX2 GELU accuracy vs std::erfc across [-10, 10]
    {
        double worst = 0.0;
        std::vector<float> xs(4096);
        for (size_t i = 0; i < xs.size(); ++i)
            xs[i] = -10.f + 20.f * float(i) / float(xs.size() - 1);
        for (size_t i = 0; i < xs.size(); i += 32) {
            __m256 v0 = _mm256_loadu_ps(xs.data() + i);
            __m256 v1 = _mm256_loadu_ps(xs.data() + i + 8);
            __m256 v2 = _mm256_loadu_ps(xs.data() + i + 16);
            __m256 v3 = _mm256_loadu_ps(xs.data() + i + 24);
            jepa::avx2::activate4(v0, v1, v2, v3);
            alignas(32) float out[32];
            _mm256_store_ps(out, v0);
            _mm256_store_ps(out + 8, v1);
            _mm256_store_ps(out + 16, v2);
            _mm256_store_ps(out + 24, v3);
            for (int j = 0; j < 32; ++j) {
                const double x = xs[i + j];
                const double ref = 0.5 * x * std::erfc(-x / std::sqrt(2.0));
                worst = std::max(worst, std::abs(double(out[j]) - ref));
            }
        }
        if (worst > 1e-6) {
            std::fprintf(stderr, "FAIL: avx2 gelu worst=%.9g\n", worst);
            return 1;
        }
        std::printf("avx2_gelu max_abs=%.3e OK\n", worst);
    }

    // 2. Check AVX2 exact FP32 projection + fused MLP across odd/even row counts and widths
    for (int rows : {1, 5, 6, 7, 17, 34, 65, 66}) {
        for (int width : {32, 64, 128}) {
            std::vector<float> x(rows * 64), up(width * 64), ub(width), dn(64 * width), db(64);
            for (float &v : x) v = dist(rng);
            for (float &v : up) v = dist(rng) * 0.25f;
            for (float &v : ub) v = dist(rng) * 0.25f;
            for (float &v : dn) v = dist(rng) * 0.25f;
            for (float &v : db) v = dist(rng) * 0.25f;

            std::vector<float> up_p(up.size()), dn_p(dn.size()), hid(24 * 32), out(rows * 64);
            jepa::avx2::pack16(up.data(), up_p.data(), width, 64);
            jepa::avx2::pack_mlp_down(dn.data(), dn_p.data(), 64, width);
            jepa::avx2::mlp_fused(rows, width, x.data(), up_p.data(), ub.data(), dn_p.data(),
                                  db.data(), hid.data(), out.data());

            double worst = 0.0;
            for (int r = 0; r < rows; ++r) {
                std::vector<double> mid(width);
                for (int h = 0; h < width; ++h) {
                    double s = ub[h];
                    for (int k = 0; k < 64; ++k)
                        s += double(x[r * 64 + k]) * double(up[h * 64 + k]);
                    mid[h] = 0.5 * s * std::erfc(-s / std::sqrt(2.0));
                }
                for (int c = 0; c < 64; ++c) {
                    double s = db[c];
                    for (int h = 0; h < width; ++h)
                        s += mid[h] * double(dn[c * width + h]);
                    worst = std::max(worst, std::abs(double(out[r * 64 + c]) - s));
                }
            }
            if (worst > 2e-5) {
                std::fprintf(stderr, "FAIL: avx2 mlp_fused rows=%d width=%d worst=%.9g\n", rows,
                             width, worst);
                return 2;
            }
        }
    }
    std::puts("avx2_mlp_fused (rows 1..66, widths 32..128) OK");

    // 3. Check INT8 W7A6 quantizer + zero-overflow 4-step GEMM + fused MLP accuracy
    {
        const int rows = 35, width = 128;
        std::vector<float> x(rows * 64), up(width * 64), ub(width), dn(64 * width), db(64);
        for (float &v : x) v = dist(rng);
        for (float &v : up) v = dist(rng) * 0.25f;
        for (float &v : ub) v = dist(rng) * 0.25f;
        for (float &v : dn) v = dist(rng) * 0.25f;
        for (float &v : db) v = dist(rng) * 0.25f;

        std::vector<int8_t> up_q(up.size()), dn_q(dn.size());
        std::vector<float> up_s(width), up_ws(width), dn_s(64), dn_ws((width / 32) * 64);
        jepa::int8_avx2::pack_w7(up.data(), up_q.data(), up_s.data(), up_ws.data(), width, 64);
        jepa::int8_avx2::pack_w7_down_sliced(dn.data(), dn_q.data(), dn_s.data(), dn_ws.data(), 64,
                                             width);

        std::vector<uint8_t> uq(rows * 64), hid_u(24 * 32);
        std::vector<float> xmin(rows), xscale(rows), hmin(24), hscale(24), hid_f(24 * 32),
            out(rows * 64);
        jepa::int8_avx2::quantize_rows_u6(x.data(), uq.data(), xmin.data(), xscale.data(), rows, 64);
        jepa::int8_avx2::qmatrix qm{up_q.data(), up_s.data(), up_ws.data(), ub.data(), width, 64};
        jepa::int8_avx2::mlp_fused_i8(rows, width, uq.data(), xmin.data(), xscale.data(), qm,
                                      dn_q.data(), dn_s.data(), dn_ws.data(), db.data(),
                                      hid_f.data(), hid_u.data(), hmin.data(), hscale.data(),
                                      out.data());

        double num = 0.0, den = 0.0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> mid(width);
            for (int h = 0; h < width; ++h) {
                double s = ub[h];
                for (int k = 0; k < 64; ++k)
                    s += double(x[r * 64 + k]) * double(up[h * 64 + k]);
                mid[h] = 0.5 * s * std::erfc(-s / std::sqrt(2.0));
            }
            for (int c = 0; c < 64; ++c) {
                double s = db[c];
                for (int h = 0; h < width; ++h)
                    s += mid[h] * double(dn[c * width + h]);
                const double d = double(out[r * 64 + c]) - s;
                num += d * d;
                den += s * s;
            }
        }
        const double rel_l2 = std::sqrt(num / den);
        if (!std::isfinite(rel_l2) || rel_l2 > 0.03) {
            std::fprintf(stderr, "FAIL: int8 mlp_fused rel_l2=%.6f\n", rel_l2);
            return 3;
        }
        std::printf("int8_mlp_fused rel_l2=%.5f OK\n", rel_l2);
    }

    // 4. Check AVX2 condition4 against FP64 reference
    {
        std::vector<float> xbuf(4 * 64), mbuf(4 * 128), gw(64), gb(64), out(4 * 64);
        for (float &v : xbuf) v = dist(rng);
        for (float &v : mbuf) v = dist(rng);
        for (float &v : gw) v = 1.f + 0.1f * dist(rng);
        for (float &v : gb) v = 0.1f * dist(rng);
        const float *xs[4] = {xbuf.data(), xbuf.data() + 64, xbuf.data() + 128, xbuf.data() + 192};
        const float *ms[4] = {mbuf.data(), mbuf.data() + 128, mbuf.data() + 256, mbuf.data() + 384};
        jepa::kernels::cpu::x86_avx2::condition4(xs, out.data(), ms, {gw.data(), gb.data()});
        double worst = 0.0;
        for (int r = 0; r < 4; ++r) {
            double ref[64];
            for (int i = 0; i < 64; ++i) ref[i] = xs[r][i];
            for (int st = 0; st < 2; ++st) {
                double m = 0, v = 0;
                for (double z : ref) m += z / 64.0;
                for (double z : ref) v += (z - m) * (z - m) / 64.0;
                for (int i = 0; i < 64; ++i) {
                    double z = (ref[i] - m) / std::sqrt(v + (st ? 1e-5 : 1e-6));
                    ref[i] = st ? (z * gw[i] + gb[i]) : (z * (1.0 + ms[r][64 + i]) + ms[r][i]);
                }
            }
            for (int i = 0; i < 64; ++i)
                worst = std::max(worst, std::abs(double(out[r * 64 + i]) - ref[i]));
        }
        if (worst > 2e-6) {
            std::fprintf(stderr, "FAIL: avx2 condition4 worst=%.9g\n", worst);
            return 4;
        }
        std::printf("avx2_condition4 max_abs=%.3e OK\n", worst);
    }

    std::puts("test-avx2: ALL PASSED");
    return 0;
}
