#include "ninfer/ops/vocoder.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/transfer.h"

#include <cuda_bf16.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using namespace ninfer;

constexpr double kTwoPi = 6.28318530717958647692;

template <typename T>
void upload_vec(DeviceBuffer& dst, const std::vector<T>& src, const ExecutionView& exec) {
    copy_bytes(dst.span(),
               ConstMemorySpan{reinterpret_cast<const std::byte*>(src.data()),
                               src.size() * sizeof(T), MemoryKind::Cpu, -1},
               exec);
}

template <typename T>
void download_vec(std::vector<T>& dst, const DeviceBuffer& src, const ExecutionView& exec) {
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(dst.data()), dst.size() * sizeof(T),
                          MemoryKind::Cpu, -1},
               ConstMemorySpan{reinterpret_cast<const std::byte*>(src.data()), src.size(),
                               MemoryKind::Device, src.device_id()},
               exec);
}

std::vector<float> make_random_f32(std::size_t n, std::uint32_t seed, float scale = 1.0F) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) { x = dist(rng); }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return static_cast<float>(m);
}

} // namespace

TEST_CASE("ops::gemm_f32 and ops::conv_transpose1d match FP64 reference") {
    DeviceContext dev(0);
    const auto exec = dev.view(StreamDomain::Compute);

    // 1. gemm_f32: [K=96, T=37] with weight [K=96, N=64] + bias [64]
    {
        constexpr std::int32_t K = 96, N = 64, T = 37;
        const auto h_x = make_random_f32(static_cast<std::size_t>(K) * T, 11, 0.5F);
        const auto h_w = make_random_f32(static_cast<std::size_t>(K) * N, 12, 0.3F);
        const auto h_b = make_random_f32(static_cast<std::size_t>(N), 13, 0.2F);

        DeviceBuffer dx(0, h_x.size() * sizeof(float));
        DeviceBuffer dw(0, h_w.size() * sizeof(float));
        DeviceBuffer db(0, h_b.size() * sizeof(float));
        DeviceBuffer dout(0, static_cast<std::size_t>(N) * T * sizeof(float));
        upload_vec(dx, h_x, exec);
        upload_vec(dw, h_w, exec);
        upload_vec(db, h_b, exec);

        Tensor tx(dx.span(), DType::FP32, {K, T});
        Tensor tw(dw.span(), DType::FP32, {K, N});
        Tensor tb(db.span(), DType::FP32, {N});
        Tensor tout(dout.span(), DType::FP32, {N, T});

        ops::gemm_f32(tx, tw, tb, tout, exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<float> got(static_cast<std::size_t>(N) * T);
        download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);

        std::vector<double> ref(static_cast<std::size_t>(N) * T, 0.0);
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t n = 0; n < N; ++n) {
                double acc = h_b[static_cast<std::size_t>(n)];
                for (std::int32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_w[static_cast<std::size_t>(n) * K + k]) *
                           static_cast<double>(h_x[static_cast<std::size_t>(t) * K + k]);
                }
                ref[static_cast<std::size_t>(t) * N + n] = acc;
            }
        }
        CHECK(max_abs_diff(got, ref) < 1.0e-5F);
    }

    // 2. conv_transpose1d: HiFT stage-0 geometry (u=8, k=16, pad=4) on smaller channels
    {
        constexpr std::int32_t C_in = 40, C_out = 24, T_in = 11, K = 16, S = 8, P = 4;
        constexpr std::int32_t T_out = (T_in - 1) * S - 2 * P + K;
        const auto h_x = make_random_f32(static_cast<std::size_t>(C_in) * T_in, 21, 0.5F);
        const auto h_w =
            make_random_f32(static_cast<std::size_t>(K) * C_out * C_in, 22, 0.2F);
        const auto h_b = make_random_f32(static_cast<std::size_t>(C_out), 23, 0.1F);

        DeviceBuffer dx(0, h_x.size() * sizeof(float));
        DeviceBuffer dw(0, h_w.size() * sizeof(float));
        DeviceBuffer db(0, h_b.size() * sizeof(float));
        DeviceBuffer dout(0, static_cast<std::size_t>(C_out) * T_out * sizeof(float));
        upload_vec(dx, h_x, exec);
        upload_vec(dw, h_w, exec);
        upload_vec(db, h_b, exec);

        Tensor tx(dx.span(), DType::FP32, {C_in, T_in});
        Tensor tw(dw.span(), DType::FP32, {K, C_out, C_in});
        Tensor tb(db.span(), DType::FP32, {C_out});
        Tensor tout(dout.span(), DType::FP32, {C_out, T_out});

        ops::conv_transpose1d(tx, tw, tb, tout,
                              ops::ConvTranspose1dOptions{.stride = S, .padding = P}, exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<float> got(static_cast<std::size_t>(C_out) * T_out);
        download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);

        std::vector<double> ref(static_cast<std::size_t>(C_out) * T_out, 0.0);
        for (std::int32_t t = 0; t < T_out; ++t) {
            for (std::int32_t oc = 0; oc < C_out; ++oc) {
                ref[static_cast<std::size_t>(t) * C_out + oc] = h_b[static_cast<std::size_t>(oc)];
            }
        }
        for (std::int32_t ti = 0; ti < T_in; ++ti) {
            for (std::int32_t ic = 0; ic < C_in; ++ic) {
                const double xv = h_x[static_cast<std::size_t>(ti) * C_in + ic];
                for (std::int32_t oc = 0; oc < C_out; ++oc) {
                    for (std::int32_t k = 0; k < K; ++k) {
                        const std::int32_t to = ti * S - P + k;
                        if (to < 0 || to >= T_out) { continue; }
                        const std::size_t w_off =
                            (static_cast<std::size_t>(ic) * C_out + oc) * K + k;
                        ref[static_cast<std::size_t>(to) * C_out + oc] +=
                            xv * static_cast<double>(h_w[w_off]);
                    }
                }
            }
        }
        CHECK(max_abs_diff(got, ref) < 1.0e-5F);
    }
}

TEST_CASE("ops::layer_norm_f32, l2_norm, snake_f32, activations, adaln match FP64") {
    DeviceContext dev(0);
    const auto exec = dev.view(StreamDomain::Compute);

    constexpr std::int32_t C = 64, T = 19;
    const auto h_x     = make_random_f32(static_cast<std::size_t>(C) * T, 31, 2.0F);
    const auto h_alpha = make_random_f32(static_cast<std::size_t>(C), 32, 1.5F);
    const auto h_shift = make_random_f32(static_cast<std::size_t>(C) * 2, 33, 0.5F);
    const auto h_scale = make_random_f32(static_cast<std::size_t>(C) * 2, 34, 0.5F);

    DeviceBuffer dx(0, h_x.size() * sizeof(float));
    DeviceBuffer da(0, h_alpha.size() * sizeof(float));
    DeviceBuffer dout(0, h_x.size() * sizeof(float));
    upload_vec(dx, h_x, exec);
    upload_vec(da, h_alpha, exec);

    Tensor tx(dx.span(), DType::FP32, {C, T});
    Tensor ta(da.span(), DType::FP32, {C});
    Tensor tout(dout.span(), DType::FP32, {C, T});

    // Snake
    ops::snake_f32(tx, ta, tout, exec);
    dev.synchronize(StreamDomain::Compute);
    std::vector<float> got(h_x.size());
    download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);
    std::vector<double> ref(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const double a = h_alpha[i % C];
        const double s = std::sin(a * h_x[i]);
        ref[i]         = h_x[i] + (s * s) / (a + 1.0e-9);
    }
    CHECK(max_abs_diff(got, ref) < 1.0e-5F);

    // Mish
    ops::mish_f32(tx, tout, exec);
    dev.synchronize(StreamDomain::Compute);
    download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const double v = h_x[i];
        ref[i]         = v * std::tanh(std::log1p(std::exp(v)));
    }
    CHECK(max_abs_diff(got, ref) < 1.0e-5F);

    // LayerNorm (no affine, eps=1e-6)
    ops::layer_norm_f32(tx, Tensor{}, Tensor{}, tout, 1.0e-6F, exec);
    dev.synchronize(StreamDomain::Compute);
    download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);
    for (std::int32_t t = 0; t < T; ++t) {
        double mean = 0.0;
        for (std::int32_t c = 0; c < C; ++c) { mean += h_x[static_cast<std::size_t>(t) * C + c]; }
        mean /= C;
        double var = 0.0;
        for (std::int32_t c = 0; c < C; ++c) {
            const double d = h_x[static_cast<std::size_t>(t) * C + c] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / C + 1.0e-6);
        for (std::int32_t c = 0; c < C; ++c) {
            ref[static_cast<std::size_t>(t) * C + c] =
                (h_x[static_cast<std::size_t>(t) * C + c] - mean) * inv;
        }
    }
    CHECK(max_abs_diff(got, ref) < 1.0e-5F);

    // L2 norm BF16
    {
        std::vector<__nv_bfloat16> h_bf(h_x.size());
        for (std::size_t i = 0; i < h_x.size(); ++i) { h_bf[i] = __float2bfloat16_rn(h_x[i]); }
        DeviceBuffer dbf(0, h_bf.size() * sizeof(__nv_bfloat16));
        upload_vec(dbf, h_bf, exec);
        Tensor tbf(dbf.span(), DType::BF16, {C, T});
        ops::l2_norm(tbf, tbf, 1.0e-12F, exec);
        dev.synchronize(StreamDomain::Compute);
        std::vector<__nv_bfloat16> got_bf(h_x.size());
        download_vec(got_bf, dbf, exec); dev.synchronize(StreamDomain::Compute);
        for (std::int32_t t = 0; t < T; ++t) {
            double sq = 0.0;
            for (std::int32_t c = 0; c < C; ++c) {
                const double v = __bfloat162float(got_bf[static_cast<std::size_t>(t) * C + c]);
                sq += v * v;
            }
            CHECK(std::abs(std::sqrt(sq) - 1.0) < 1.5e-2);
        }
    }

    // Batched adaLN modulate + gated residual add (B=2)
    {
        const auto h_xb = make_random_f32(static_cast<std::size_t>(C) * T * 2, 35, 1.0F);
        DeviceBuffer dxb(0, h_xb.size() * sizeof(float));
        DeviceBuffer dsh(0, h_shift.size() * sizeof(float));
        DeviceBuffer dsc(0, h_scale.size() * sizeof(float));
        DeviceBuffer dob(0, h_xb.size() * sizeof(float));
        upload_vec(dxb, h_xb, exec);
        upload_vec(dsh, h_shift, exec);
        upload_vec(dsc, h_scale, exec);
        Tensor txb(dxb.span(), DType::FP32, {C, T, 2});
        Tensor tsh(dsh.span(), DType::FP32, {C, 2});
        Tensor tsc(dsc.span(), DType::FP32, {C, 2});
        Tensor tob(dob.span(), DType::FP32, {C, T, 2});
        ops::adaln_modulate_f32(txb, tsh, tsc, tob, exec);
        ops::gated_residual_add_f32(tob, tsc, txb, exec);
        dev.synchronize(StreamDomain::Compute);
        std::vector<float> got_b(h_xb.size());
        download_vec(got_b, dxb, exec); dev.synchronize(StreamDomain::Compute);
        std::vector<double> ref_b(h_xb.size());
        for (std::int32_t b = 0; b < 2; ++b) {
            for (std::int32_t t = 0; t < T; ++t) {
                for (std::int32_t c = 0; c < C; ++c) {
                    const std::size_t idx  = (static_cast<std::size_t>(b) * T + t) * C + c;
                    const std::size_t pidx = static_cast<std::size_t>(b) * C + c;
                    const double mod       = h_xb[idx] * (1.0 + h_scale[pidx]) + h_shift[pidx];
                    ref_b[idx]             = h_xb[idx] + h_scale[pidx] * mod;
                }
            }
        }
        CHECK(max_abs_diff(got_b, ref_b) < 1.0e-5F);
    }
}

TEST_CASE("ops::rel_pos_attention_f32 and ops::sdpa_f32 match FP64 reference") {
    DeviceContext dev(0);
    const auto exec = dev.view(StreamDomain::Compute);

    // 1. RelPos attention (D=64, H=4, T=17)
    {
        constexpr std::int32_t D = 64, H = 4, T = 17;
        const auto h_q  = make_random_f32(static_cast<std::size_t>(D) * H * T, 41, 0.5F);
        const auto h_k  = make_random_f32(static_cast<std::size_t>(D) * H * T, 42, 0.5F);
        const auto h_v  = make_random_f32(static_cast<std::size_t>(D) * H * T, 43, 0.5F);
        const auto h_p  = make_random_f32(static_cast<std::size_t>(D) * H * (2 * T - 1), 44, 0.3F);
        const auto h_u  = make_random_f32(static_cast<std::size_t>(D) * H, 45, 0.2F);
        const auto h_vb = make_random_f32(static_cast<std::size_t>(D) * H, 46, 0.2F);

        DeviceBuffer dq(0, h_q.size() * sizeof(float)), dk(0, h_k.size() * sizeof(float)),
            dv(0, h_v.size() * sizeof(float)), dp(0, h_p.size() * sizeof(float)),
            du(0, h_u.size() * sizeof(float)), dvb(0, h_vb.size() * sizeof(float)),
            dout(0, h_q.size() * sizeof(float));
        upload_vec(dq, h_q, exec);
        upload_vec(dk, h_k, exec);
        upload_vec(dv, h_v, exec);
        upload_vec(dp, h_p, exec);
        upload_vec(du, h_u, exec);
        upload_vec(dvb, h_vb, exec);

        Tensor tq(dq.span(), DType::FP32, {D, H, T});
        Tensor tk(dk.span(), DType::FP32, {D, H, T});
        Tensor tv(dv.span(), DType::FP32, {D, H, T});
        Tensor tp(dp.span(), DType::FP32, {D, H, 2 * T - 1});
        Tensor tu(du.span(), DType::FP32, {D, H});
        Tensor tvb(dvb.span(), DType::FP32, {D, H});
        Tensor tout(dout.span(), DType::FP32, {D, H, T});

        const float scale = 1.0F / std::sqrt(static_cast<float>(D));
        ops::rel_pos_attention_f32(tq, tk, tv, tp, tu, tvb, tout, scale, exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<float> got(h_q.size());
        download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);

        std::vector<double> ref(h_q.size(), 0.0);
        for (std::int32_t hi = 0; hi < H; ++hi) {
            for (std::int32_t qi = 0; qi < T; ++qi) {
                std::vector<double> scores(T);
                double smax = -1.0e30;
                for (std::int32_t kj = 0; kj < T; ++kj) {
                    const std::int32_t pidx = (T - 1) - qi + kj;
                    double dot              = 0.0;
                    for (std::int32_t d = 0; d < D; ++d) {
                        const double qv_base = h_q[(qi * H + hi) * D + d];
                        const double qu      = qv_base + h_u[hi * D + d];
                        const double qv      = qv_base + h_vb[hi * D + d];
                        dot += qu * h_k[(kj * H + hi) * D + d] +
                               qv * h_p[(pidx * H + hi) * D + d];
                    }
                    scores[static_cast<std::size_t>(kj)] = dot * scale;
                    smax = std::max(smax, scores[static_cast<std::size_t>(kj)]);
                }
                double ssum = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - smax);
                    ssum += s;
                }
                for (std::int32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (std::int32_t kj = 0; kj < T; ++kj) {
                        acc += (scores[static_cast<std::size_t>(kj)] / ssum) *
                               h_v[(kj * H + hi) * D + d];
                    }
                    ref[(qi * H + hi) * D + d] = acc;
                }
            }
        }
        CHECK(max_abs_diff(got, ref) < 1.0e-5F);
    }

    // 2. Batched SDPA (D=64, H=4, T_q=3, T_kv=15, B=2, causal with kv_offset=12)
    {
        constexpr std::int32_t D = 64, H = 4, Tq = 3, Tkv = 15, B = 2, Off = 12;
        const auto h_q = make_random_f32(static_cast<std::size_t>(D) * H * Tq * B, 51, 0.5F);
        const auto h_k = make_random_f32(static_cast<std::size_t>(D) * H * Tkv * B, 52, 0.5F);
        const auto h_v = make_random_f32(static_cast<std::size_t>(D) * H * Tkv * B, 53, 0.5F);
        DeviceBuffer dq(0, h_q.size() * sizeof(float)), dk(0, h_k.size() * sizeof(float)),
            dv(0, h_v.size() * sizeof(float)), dout(0, h_q.size() * sizeof(float));
        upload_vec(dq, h_q, exec);
        upload_vec(dk, h_k, exec);
        upload_vec(dv, h_v, exec);
        Tensor tq(dq.span(), DType::FP32, {D, H, Tq, B});
        Tensor tk(dk.span(), DType::FP32, {D, H, Tkv, B});
        Tensor tv(dv.span(), DType::FP32, {D, H, Tkv, B});
        Tensor tout(dout.span(), DType::FP32, {D, H, Tq, B});
        const float scale = 1.0F / std::sqrt(static_cast<float>(D));
        ops::sdpa_f32(tq, tk, tv, tout, scale, /*causal=*/true, Off, exec);
        dev.synchronize(StreamDomain::Compute);
        std::vector<float> got(h_q.size());
        download_vec(got, dout, exec); dev.synchronize(StreamDomain::Compute);
        std::vector<double> ref(h_q.size(), 0.0);
        for (std::int32_t b = 0; b < B; ++b) {
            for (std::int32_t hi = 0; hi < H; ++hi) {
                for (std::int32_t qi = 0; qi < Tq; ++qi) {
                    const std::int32_t kend = std::min(Tkv, Off + qi + 1);
                    std::vector<double> scores(static_cast<std::size_t>(kend));
                    double smax = -1.0e30;
                    for (std::int32_t kj = 0; kj < kend; ++kj) {
                        double dot = 0.0;
                        for (std::int32_t d = 0; d < D; ++d) {
                            dot += h_q[((b * Tq + qi) * H + hi) * D + d] *
                                   h_k[((b * Tkv + kj) * H + hi) * D + d];
                        }
                        scores[static_cast<std::size_t>(kj)] = dot * scale;
                        smax = std::max(smax, scores[static_cast<std::size_t>(kj)]);
                    }
                    double ssum = 0.0;
                    for (double& s : scores) {
                        s = std::exp(s - smax);
                        ssum += s;
                    }
                    for (std::int32_t d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (std::int32_t kj = 0; kj < kend; ++kj) {
                            acc += (scores[static_cast<std::size_t>(kj)] / ssum) *
                                   h_v[((b * Tkv + kj) * H + hi) * D + d];
                        }
                        ref[((b * Tq + qi) * H + hi) * D + d] = acc;
                    }
                }
            }
        }
        CHECK(max_abs_diff(got, ref) < 1.0e-5F);
    }
}

TEST_CASE("ops::hift_stft_16_f32 and ops::hift_istft_16_f32 match FP64 reference") {
    DeviceContext dev(0);
    const auto exec = dev.view(StreamDomain::Compute);

    constexpr std::int32_t L = 96;
    constexpr std::int32_t F = L / 4 + 1;
    const auto h_sig         = make_random_f32(L, 61, 0.5F);
    DeviceBuffer dsig(0, h_sig.size() * sizeof(float));
    DeviceBuffer dri(0, static_cast<std::size_t>(18) * F * sizeof(float));
    upload_vec(dsig, h_sig, exec);

    Tensor tsig(dsig.span(), DType::FP32, {L});
    Tensor tri(dri.span(), DType::FP32, {18, F});
    ops::hift_stft_16_f32(tsig, tri, exec);
    dev.synchronize(StreamDomain::Compute);

    std::vector<float> got_ri(static_cast<std::size_t>(18) * F);
    download_vec(got_ri, dri, exec); dev.synchronize(StreamDomain::Compute);

    std::vector<double> ref_ri(static_cast<std::size_t>(18) * F, 0.0);
    for (std::int32_t t = 0; t < F; ++t) {
        for (int k = 0; k <= 8; ++k) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < 16; ++n) {
                std::int32_t idx = t * 4 - 8 + n;
                if (idx < 0) idx = -idx;
                if (idx >= L) idx = 2 * L - 2 - idx;
                const double w   = 0.5 * (1.0 - std::cos(kTwoPi * n / 16.0));
                const double ang = kTwoPi * k * n / 16.0;
                re += h_sig[static_cast<std::size_t>(idx)] * w * std::cos(ang);
                im -= h_sig[static_cast<std::size_t>(idx)] * w * std::sin(ang);
            }
            ref_ri[static_cast<std::size_t>(t) * 18 + k]     = re;
            ref_ri[static_cast<std::size_t>(t) * 18 + 9 + k] = im;
        }
    }
    CHECK(max_abs_diff(got_ri, ref_ri) < 1.0e-5F);

    // iSTFT FP64 check
    const auto h_post = make_random_f32(static_cast<std::size_t>(18) * F, 62, 0.8F);
    DeviceBuffer dpost(0, h_post.size() * sizeof(float));
    DeviceBuffer dwav(0, static_cast<std::size_t>(L) * sizeof(float));
    upload_vec(dpost, h_post, exec);
    Tensor tpost(dpost.span(), DType::FP32, {18, F});
    Tensor twav(dwav.span(), DType::FP32, {L});
    ops::hift_istft_16_f32(tpost, twav, 0.99F, exec);
    dev.synchronize(StreamDomain::Compute);

    std::vector<float> got_wav(L);
    download_vec(got_wav, dwav, exec); dev.synchronize(StreamDomain::Compute);
    std::vector<double> ref_wav(L, 0.0);
    for (std::int32_t s = 0; s < L; ++s) {
        const std::int32_t p    = s + 8;
        const std::int32_t tmin = std::max<std::int32_t>(0, (p - 15 + 3) / 4);
        const std::int32_t tmax = std::min<std::int32_t>(F - 1, p / 4);
        double num = 0.0, den = 0.0;
        for (std::int32_t t = tmin; t <= tmax; ++t) {
            const int n    = p - 4 * t;
            const double w = 0.5 * (1.0 - std::cos(kTwoPi * n / 16.0));
            double val     = 0.0;
            for (int k = 0; k <= 8; ++k) {
                const double mag =
                    std::min(std::exp(static_cast<double>(h_post[t * 18 + k])), 100.0);
                const double ph  = std::sin(static_cast<double>(h_post[t * 18 + 9 + k]));
                const double re  = mag * std::cos(ph);
                const double im  = mag * std::sin(ph);
                const double ang = kTwoPi * k * n / 16.0;
                const double mul = (k == 0 || k == 8) ? 1.0 : 2.0;
                val += mul * (re * std::cos(ang) - im * std::sin(ang));
            }
            val /= 16.0;
            num += val * w;
            den += w * w;
        }
        ref_wav[static_cast<std::size_t>(s)] = std::clamp(num / den, -0.99, 0.99);
    }
    CHECK(max_abs_diff(got_wav, ref_wav) < 1.0e-5F);
}

TEST_CASE("ops::rope_neox_bf16, sdpa_bf16_causal, pack_dit_cfg, cfg_euler_step match FP64") {
    DeviceContext dev(0);
    const auto exec = dev.view(StreamDomain::Compute);

    // 1. NeoX RoPE + BF16 causal SDPA (D=64, H=4, T=7, pos_offset=3)
    {
        constexpr std::int32_t D = 64, H = 4, T = 7, Off = 3;
        const auto h_qf = make_random_f32(static_cast<std::size_t>(D) * H * T, 71, 0.5F);
        const auto h_kf = make_random_f32(static_cast<std::size_t>(D) * H * T, 72, 0.5F);
        const auto h_vf = make_random_f32(static_cast<std::size_t>(D) * H * T, 73, 0.5F);
        std::vector<__nv_bfloat16> h_q(h_qf.size()), h_k(h_kf.size()), h_v(h_vf.size());
        for (std::size_t i = 0; i < h_qf.size(); ++i) {
            h_q[i] = __float2bfloat16_rn(h_qf[i]);
            h_k[i] = __float2bfloat16_rn(h_kf[i]);
            h_v[i] = __float2bfloat16_rn(h_vf[i]);
        }
        DeviceBuffer dq(0, h_q.size() * 2), dk(0, h_k.size() * 2), dv(0, h_v.size() * 2),
            dout(0, h_q.size() * 2);
        upload_vec(dq, h_q, exec);
        upload_vec(dk, h_k, exec);
        upload_vec(dv, h_v, exec);
        Tensor tq(dq.span(), DType::BF16, {D, H, T});
        Tensor tk(dk.span(), DType::BF16, {D, H, T});
        Tensor tv(dv.span(), DType::BF16, {D, H, T});
        Tensor tout(dout.span(), DType::BF16, {D, H, T});

        ops::rope_neox_bf16(tq, tk, Off, 10000.0F, exec);
        const float scale = 1.0F / std::sqrt(static_cast<float>(D));
        ops::sdpa_bf16_causal(tq, tk, tv, tout, scale, /*kv_offset=*/0, exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<__nv_bfloat16> got_bf(h_q.size());
        download_vec(got_bf, dout, exec);
        dev.synchronize(StreamDomain::Compute);
        std::vector<float> got(h_q.size());
        for (std::size_t i = 0; i < got.size(); ++i) { got[i] = __bfloat162float(got_bf[i]); }

        // FP64 reference
        auto apply_rope_ref = [&](const std::vector<__nv_bfloat16>& src) {
            std::vector<double> out(src.size());
            const int half = D / 2;
            for (int ti = 0; ti < T; ++ti) {
                for (int hi = 0; hi < H; ++hi) {
                    const std::size_t base = (static_cast<std::size_t>(ti) * H + hi) * D;
                    for (int i = 0; i < half; ++i) {
                        const double inv = std::pow(10000.0, -2.0 * i / D);
                        const double ang = (Off + ti) * inv;
                        const double c   = std::cos(ang);
                        const double s   = std::sin(ang);
                        const double x0  = __bfloat162float(src[base + i]);
                        const double x1  = __bfloat162float(src[base + i + half]);
                        out[base + i]        = x0 * c - x1 * s;
                        out[base + i + half] = x1 * c + x0 * s;
                    }
                }
            }
            return out;
        };
        const auto rq = apply_rope_ref(h_q);
        const auto rk = apply_rope_ref(h_k);
        std::vector<double> ref(h_q.size(), 0.0);
        for (int hi = 0; hi < H; ++hi) {
            for (int qi = 0; qi < T; ++qi) {
                std::vector<double> sc(static_cast<std::size_t>(qi + 1));
                double smax = -1e30;
                for (int kj = 0; kj <= qi; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += rq[(qi * H + hi) * D + d] * rk[(kj * H + hi) * D + d];
                    }
                    sc[static_cast<std::size_t>(kj)] = dot * scale;
                    smax = std::max(smax, sc[static_cast<std::size_t>(kj)]);
                }
                double ssum = 0.0;
                for (double& s : sc) {
                    s = std::exp(s - smax);
                    ssum += s;
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj <= qi; ++kj) {
                        acc += (sc[static_cast<std::size_t>(kj)] / ssum) *
                               __bfloat162float(h_v[(kj * H + hi) * D + d]);
                    }
                    ref[(qi * H + hi) * D + d] = acc;
                }
            }
        }
        CHECK(max_abs_diff(got, ref) < 1.0e-2F);
    }

    // 2. pack_dit_cfg_input_f32 + cfg_euler_step_f32
    {
        constexpr std::int32_t C = 80, T = 13;
        const auto h_x    = make_random_f32(static_cast<std::size_t>(C) * T, 81, 1.0F);
        const auto h_mu   = make_random_f32(static_cast<std::size_t>(C) * T, 82, 1.0F);
        const auto h_spks = make_random_f32(C, 83, 1.0F);
        const auto h_cond = make_random_f32(static_cast<std::size_t>(C) * T, 84, 1.0F);
        const auto h_dphi = make_random_f32(static_cast<std::size_t>(C) * T * 2, 85, 1.0F);

        DeviceBuffer dx(0, h_x.size() * 4), dmu(0, h_mu.size() * 4), dsp(0, h_spks.size() * 4),
            dc(0, h_cond.size() * 4), dpack(0, static_cast<std::size_t>(4) * C * T * 2 * 4),
            ddphi(0, h_dphi.size() * 4);
        upload_vec(dx, h_x, exec);
        upload_vec(dmu, h_mu, exec);
        upload_vec(dsp, h_spks, exec);
        upload_vec(dc, h_cond, exec);
        upload_vec(ddphi, h_dphi, exec);

        Tensor tx(dx.span(), DType::FP32, {C, T});
        Tensor tmu(dmu.span(), DType::FP32, {C, T});
        Tensor tsp(dsp.span(), DType::FP32, {C});
        Tensor tc(dc.span(), DType::FP32, {C, T});
        Tensor tpack(dpack.span(), DType::FP32, {4 * C, T, 2});
        Tensor tdphi(ddphi.span(), DType::FP32, {C, T, 2});

        ops::pack_dit_cfg_input_f32(tx, tmu, tsp, tc, tpack, exec);
        ops::cfg_euler_step_f32(tdphi, tx, 0.12F, 0.7F, exec);
        dev.synchronize(StreamDomain::Compute);

        std::vector<float> got_pack(static_cast<std::size_t>(4) * C * T * 2);
        std::vector<float> got_x(h_x.size());
        download_vec(got_pack, dpack, exec);
        download_vec(got_x, dx, exec);
        dev.synchronize(StreamDomain::Compute);

        CHECK(got_pack[0] == doctest::Approx(h_x[0]));
        CHECK(got_pack[C] == doctest::Approx(h_mu[0]));
        CHECK(got_pack[2 * C] == doctest::Approx(h_spks[0]));
        CHECK(got_pack[3 * C] == doctest::Approx(h_cond[0]));
        CHECK(got_pack[static_cast<std::size_t>(4) * C * T] == doctest::Approx(h_x[0]));
        CHECK(got_pack[static_cast<std::size_t>(4) * C * T + C] == doctest::Approx(0.0F));

        std::vector<double> ref_x(h_x.size());
        for (std::size_t i = 0; i < h_x.size(); ++i) {
            const double d = 1.7 * h_dphi[i] - 0.7 * h_dphi[h_x.size() + i];
            ref_x[i]       = h_x[i] + 0.12 * d;
        }
        CHECK(max_abs_diff(got_x, ref_x) < 1.0e-5F);
    }
}
