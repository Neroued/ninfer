#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/rope.h"
#include "common/testing/linear/reference.h"
#include "common/target_hardware.h"
#include "common/testing/linear/weight_factory.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

// Exact FP64 reference RoPE (supports 1D/2D/3D, SplitHalf/Interleaved, partial rotary_dim,
// custom inv_freq, attention_scale, mrope_sections, vision_2d_swap_axes)
void rotate_f64(std::vector<double>& out, const std::vector<std::int32_t>& positions, int pos_dims,
                int head_dim, int heads, int tokens, const RopeSpec& spec,
                const std::vector<float>* inv_freq_host) {
    const int rotary_dim = spec.rotary_dim == 0 ? head_dim : spec.rotary_dim;
    const int half_r     = rotary_dim / 2;
    const double log_th  = std::log(static_cast<double>(spec.theta));
    const int sec_sum    = spec.mrope_sections[0] + spec.mrope_sections[1] + spec.mrope_sections[2];
    const bool sectioned = sec_sum != 0;
    const bool inter     = spec.layout == RopeLayout::Interleaved;

    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base =
                (static_cast<std::size_t>(t) * heads + h) * head_dim + spec.rotary_offset;
            for (int pair = 0; pair < half_r; ++pair) {
                double freq = 0.0;
                int pos     = 0;
                if (pos_dims == 1) {
                    pos  = positions[t];
                    freq = inv_freq_host
                               ? static_cast<double>((*inv_freq_host)[pair])
                               : std::exp(-log_th * (2.0 * pair / static_cast<double>(rotary_dim)));
                } else if (pos_dims == 2) {
                    const int hp    = half_r / 2;
                    const bool sec2 = pair >= hp;
                    const int axis  = spec.vision_2d_swap_axes ? (sec2 ? 0 : 1) : (sec2 ? 1 : 0);
                    const int lp    = sec2 ? (pair - hp) : pair;
                    pos             = positions[static_cast<std::size_t>(axis) * tokens + t];
                    freq            = inv_freq_host ? static_cast<double>((*inv_freq_host)[pair])
                                                    : std::exp(-log_th * (static_cast<double>(lp) / hp));
                } else {
                    int axis = pair % 3;
                    if (sectioned) {
                        if (pair < spec.mrope_sections[0])
                            axis = 0;
                        else if (pair < spec.mrope_sections[0] + spec.mrope_sections[1])
                            axis = 1;
                        else
                            axis = 2;
                    }
                    pos  = positions[static_cast<std::size_t>(axis) * tokens + t];
                    freq = inv_freq_host
                               ? static_cast<double>((*inv_freq_host)[pair])
                               : std::exp(-log_th * (2.0 * pair / static_cast<double>(rotary_dim)));
                }
                const double angle = (spec.inverse ? -1. : 1.) * pos * freq;
                const double cs    = std::cos(angle) * static_cast<double>(spec.attention_scale);
                const double sn    = std::sin(angle) * static_cast<double>(spec.attention_scale);
                const int i0       = inter ? (2 * pair) : pair;
                const int i1       = inter ? (2 * pair + 1) : (pair + half_r);
                const double x0    = out[base + i0];
                const double x1    = out[base + i1];
                out[base + i0]     = x0 * cs - x1 * sn;
                out[base + i1]     = x1 * cs + x0 * sn;
            }
        }
    }
}

void reference_rope_f64(const std::vector<std::uint16_t>& in_bf16,
                        const std::vector<std::int32_t>& positions, int pos_dims, int head_dim,
                        int heads, int tokens, const RopeSpec& spec,
                        const std::vector<float>* inv_freq_host, std::vector<double>& out) {
    out.resize(in_bf16.size());
    for (std::size_t i = 0; i < in_bf16.size(); ++i) {
        out[i] = static_cast<double>(bf16_bits_to_float(in_bf16[i]));
    }
    rotate_f64(out, positions, pos_dims, head_dim, heads, tokens, spec, inv_freq_host);
}

void reference_rmsnorm_rope_f64(const std::vector<std::uint16_t>& in_bf16,
                                const std::vector<double>& w_f64, bool unit_offset, double eps,
                                const std::vector<std::int32_t>& positions, int pos_dims,
                                int head_dim, int heads, int tokens, const RopeSpec& spec,
                                const std::vector<float>* inv_freq_host, std::vector<double>& out) {
    // Apply per-head RMSNorm in FP64, then RoPE in FP64 (matching fused FP32 kernel)
    out.resize(in_bf16.size());
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * head_dim;
            double sum_sq          = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                const double x = static_cast<double>(bf16_bits_to_float(in_bf16[base + d]));
                sum_sq += x * x;
            }
            const double inv = 1.0 / std::sqrt(sum_sq / head_dim + eps);
            for (int d = 0; d < head_dim; ++d) {
                const double x  = static_cast<double>(bf16_bits_to_float(in_bf16[base + d]));
                const double wt = unit_offset ? (1.0 + w_f64[d]) : w_f64[d];
                out[base + d]   = x * inv * wt;
            }
        }
    }
    rotate_f64(out, positions, pos_dims, head_dim, heads, tokens, spec, inv_freq_host);
}

// Exact normalized Sylvester D256 Hadamard in FP64 (self-inverse: H^T = H, H*H = I)
void hadamard_d256_f64(double (&v)[256]) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int base = 0; base < 256; base += 2 * len) {
            for (int i = 0; i < len; ++i) {
                const double a = v[base + i];
                const double b = v[base + i + len];
                v[base + i]       = a + b;
                v[base + i + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) { v[i] *= (1.0 / 16.0); }
}

// Decode one head slot from a compound paged KV page back to FP64 (undoing Hadamard if requested)
void decode_paged_slot_f64(const std::uint8_t* page_ptr, const PagedKvTrackView& track,
                           std::uint32_t data_plane, std::uint32_t scale_plane,
                           std::uint32_t layer_idx, int d, int head, std::uint32_t tok_in_page,
                           bool store_as_f16, bool undo_hadamard, std::vector<double>& out) {
    const auto& dp = track.planes[data_plane];
    const std::size_t slot_row =
        static_cast<std::size_t>(head) * track.block_tokens + tok_in_page;
    const std::uint8_t* data_base =
        page_ptr + dp.offset_bytes + static_cast<std::size_t>(layer_idx) * dp.layer_stride_bytes;
    const std::uint8_t* scale_base =
        scale_plane != UINT32_MAX
            ? (page_ptr + track.planes[scale_plane].offset_bytes +
               static_cast<std::size_t>(layer_idx) * track.planes[scale_plane].layer_stride_bytes)
            : nullptr;

    out.assign(static_cast<std::size_t>(d), 0.0);
    if (dp.quant == context::KvQuantFormat::None) {
        if (store_as_f16) {
            const auto* src = reinterpret_cast<const std::uint16_t*>(data_base) + slot_row * d;
            for (int i = 0; i < d; ++i) { out[i] = static_cast<double>(fp16_bits_to_float(src[i])); }
        } else {
            const auto* src = reinterpret_cast<const std::uint16_t*>(data_base) + slot_row * d;
            for (int i = 0; i < d; ++i) { out[i] = static_cast<double>(bf16_bits_to_float(src[i])); }
        }
    } else if (dp.quant == context::KvQuantFormat::Int8Group64F16) {
        const int groups = d / 64;
        const auto* q    = reinterpret_cast<const std::int8_t*>(data_base) + slot_row * d;
        const auto* sc   = reinterpret_cast<const std::uint16_t*>(scale_base) + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            const double s = static_cast<double>(fp16_bits_to_float(sc[g]));
            for (int j = 0; j < 64; ++j) { out[g * 64 + j] = static_cast<double>(q[g * 64 + j]) * s; }
        }
    } else if (dp.quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        const int groups = d / 128;
        const auto* q    = data_base + slot_row * d;
        const auto* sc   = scale_base + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            const double s = static_cast<double>(ue8m0_to_float(sc[g]));
            for (int j = 0; j < 128; ++j) {
                out[g * 128 + j] = static_cast<double>(fp8_e4m3fn_to_float(q[g * 128 + j])) * s;
            }
        }
    } else if (dp.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        const int groups = d / 16;
        const auto* q    = data_base + slot_row * (d / 2);
        const auto* sc   = scale_base + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            const double s = static_cast<double>(fp8_e4m3fn_to_float(sc[g]));
            for (int b = 0; b < 8; ++b) {
                const std::uint8_t packed = q[g * 8 + b];
                out[g * 16 + 2 * b]       = static_cast<double>(fp4_e2m1_to_float(packed & 0x0FU)) * s;
                out[g * 16 + 2 * b + 1]   = static_cast<double>(fp4_e2m1_to_float(packed >> 4)) * s;
            }
        }
    }

    if (undo_hadamard) {
        REQUIRE(d == 256);
        double tmp[256];
        for (int i = 0; i < 256; ++i) { tmp[i] = out[i]; }
        hadamard_d256_f64(tmp);
        for (int i = 0; i < 256; ++i) { out[i] = tmp[i]; }
    }
}

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) & ~(a - 1); }

// Build a valid compound PagedKvTrackView layout for K+V with configurable quant formats
PagedKvTrackView make_kv_track_layout(MemorySpan arena, const Tensor& page_table,
                                      context::TrackResidency residency, std::uint32_t layers,
                                      std::uint32_t block_tokens, std::uint32_t max_pages,
                                      std::uint32_t d, std::uint32_t hkv,
                                      context::KvQuantFormat k_quant,
                                      context::KvQuantFormat v_quant,
                                      std::uint32_t swa_blocks = 0, std::uint32_t cp_rank = 0,
                                      std::uint32_t cp_size = 1) {
    auto plane_data_bytes = [&](context::KvQuantFormat q) -> std::size_t {
        const std::size_t rows = static_cast<std::size_t>(hkv) * block_tokens;
        switch (q) {
        case context::KvQuantFormat::None: return rows * d * 2ULL;
        case context::KvQuantFormat::Int8Group64F16: return rows * d;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return rows * d;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return rows * (d / 2);
        default: return 0;
        }
    };
    auto plane_scale_bytes = [&](context::KvQuantFormat q) -> std::size_t {
        const std::size_t rows = static_cast<std::size_t>(hkv) * block_tokens;
        switch (q) {
        case context::KvQuantFormat::Int8Group64F16: return rows * (d / 64) * 2ULL;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return rows * (d / 128);
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return rows * (d / 16);
        default: return 0;
        }
    };

    PagedKvTrackView tr{};
    tr.arena_base            = arena;
    tr.page_table            = page_table;
    tr.residency             = residency;
    tr.block_tokens          = block_tokens;
    tr.max_pages_per_seq     = max_pages;
    tr.sliding_window_blocks = swa_blocks;
    tr.cp_rank               = cp_rank;
    tr.cp_size               = cp_size;

    std::size_t cur = 0;
    auto add_plane  = [&](std::size_t per_layer, context::KvQuantFormat q, DType dt) {
        cur             = align_up(cur, 256);
        const auto idx  = tr.num_planes++;
        tr.planes[idx]  = PagedPlaneView{
            .offset_bytes       = cur,
            .layer_stride_bytes = align_up(per_layer, 256),
            .dtype              = dt,
            .quant              = q,
            .leading_extent     = d,
            .head_extent        = hkv,
            .tokens_per_row     = block_tokens,
            .layers             = layers,
        };
        cur += tr.planes[idx].layer_stride_bytes * layers;
    };

    add_plane(plane_data_bytes(k_quant), k_quant, DType::BF16);
    add_plane(plane_data_bytes(v_quant), v_quant, DType::BF16);
    if (k_quant != context::KvQuantFormat::None) {
        add_plane(plane_scale_bytes(k_quant), context::KvQuantFormat::None, DType::U8);
    }
    if (v_quant != context::KvQuantFormat::None) {
        add_plane(plane_scale_bytes(v_quant), context::KvQuantFormat::None, DType::U8);
    }
    tr.record_bytes = align_up(cur, 256);
    return tr;
}

} // namespace

TEST_CASE("rope: 1D (SplitHalf/Interleaved/partial/inv_freq/YaRN), 2D Vision, 3D M-RoPE, and fused rmsnorm_rope") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. 1D Text: full & partial rotary_dim, SplitHalf & Interleaved, custom inv_freq + attention_scale, padded token stride
    {
        const int d = 128, hq = 8, hk = 4, t = 19;
        const int pad_d_q = d * hq + 32; // test non-compact token stride on Q
        auto h_q_pad      = make_host_bf16(static_cast<std::size_t>(pad_d_q) * t, 1001ULL, 1.0F);
        auto h_k          = make_host_bf16(static_cast<std::size_t>(d) * hk * t, 1002ULL, 1.0F);
        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(d) * hq * t);
        for (int ti = 0; ti < t; ++ti) {
            std::memcpy(h_q.data() + static_cast<std::size_t>(ti) * d * hq,
                        h_q_pad.data() + static_cast<std::size_t>(ti) * pad_d_q,
                        static_cast<std::size_t>(d) * hq * 2);
        }
        std::vector<std::int32_t> h_pos(t);
        for (int ti = 0; ti < t; ++ti) { h_pos[ti] = ti * 53 + 7; }
        std::vector<float> h_inv_freq(32); // partial rotary_dim = 64
        for (int i = 0; i < 32; ++i) {
            h_inv_freq[i] = static_cast<float>(std::pow(500000.0, -2.0 * i / 64.0) * 0.85);
        }

        CanaryDeviceBuffer d_q(dev0, h_q_pad.size() * 2);
        CanaryDeviceBuffer d_k(dev0, h_k.size() * 2);
        DeviceBuffer d_pos(dev0, h_pos.size() * 4);
        DeviceBuffer d_inv(dev0, h_inv_freq.size() * 4);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        h2d_sync(d_inv.data(), h_inv_freq.data(), h_inv_freq.size() * 4);
        Tensor tpos(d_pos.span(), DType::I32, {t});
        Tensor tinv(d_inv.span(), DType::FP32, {32});

        for (RopeLayout layout : {RopeLayout::SplitHalf, RopeLayout::Interleaved}) {
            h2d_sync(d_q.span().data, h_q_pad.data(), h_q_pad.size() * 2);
            h2d_sync(d_k.span().data, h_k.data(), h_k.size() * 2);
            Tensor tq(d_q.span(), DType::BF16, {d, hq, t});
            tq.nb[2] = static_cast<std::int64_t>(pad_d_q) * 2;
            tq.nb[3] = tq.nb[2] * t;
            Tensor tk(d_k.span(), DType::BF16, {d, hk, t});

            RopeSpec spec{};
            spec.layout          = layout;
            spec.rotary_dim      = 64;
            spec.theta           = 500000.0F;
            spec.attention_scale = 1.15F;
            spec.inv_freq        = &tinv;

            capture_and_replay_graph(cuda_stream_of(exec), [&]() { rope(tpos, spec, tq, tk, exec); });
            CHECK(d_q.verify_guards());
            CHECK(d_k.verify_guards());

            std::vector<std::uint16_t> got_q_pad(h_q_pad.size()), got_k(h_k.size());
            CUDA_CHECK(cudaMemcpy(got_q_pad.data(), d_q.span().data, got_q_pad.size() * 2,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_k.data(), d_k.span().data, got_k.size() * 2,
                                  cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> got_q(h_q.size());
            for (int ti = 0; ti < t; ++ti) {
                std::memcpy(got_q.data() + static_cast<std::size_t>(ti) * d * hq,
                            got_q_pad.data() + static_cast<std::size_t>(ti) * pad_d_q,
                            static_cast<std::size_t>(d) * hq * 2);
            }
            std::vector<double> ref_q, ref_k;
            reference_rope_f64(h_q, h_pos, 1, d, hq, t, spec, &h_inv_freq, ref_q);
            reference_rope_f64(h_k, h_pos, 1, d, hk, t, spec, &h_inv_freq, ref_k);
            CHECK(compare_bf16_vs_f64(got_q, ref_q).rel_l2 < 1e-2);
            CHECK(compare_bf16_vs_f64(got_k, ref_k).rel_l2 < 1e-2);
        }
    }

    // 2. 2D Vision RoPE (SplitHalf & Interleaved, vision_2d_swap_axes = false/true)
    for (int side : {4, 24, 48}) {
        const int d = side == 4 ? 64 : 72, h = side == 4 ? 6 : 16, t = side * side;
        auto h_x = make_host_bf16(static_cast<std::size_t>(d) * h * t, 2001ULL, 1.0F);
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(t) * 2);
        for (int ti = 0; ti < t; ++ti) {
            h_pos[ti]     = ti / side; // row
            h_pos[t + ti] = ti % side; // col
        }
        CanaryDeviceBuffer d_x(dev0, h_x.size() * 2);
        DeviceBuffer d_pos(dev0, h_pos.size() * 4);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        Tensor tpos(d_pos.span(), DType::I32, {t, 2});

        for (bool swap : {false, true}) {
            h2d_sync(d_x.span().data, h_x.data(), h_x.size() * 2);
            Tensor tx(d_x.span(), DType::BF16, {d, h, t});
            RopeSpec spec{};
            spec.layout              = swap ? RopeLayout::Interleaved : RopeLayout::SplitHalf;
            spec.theta               = 10000.0F;
            spec.vision_2d_swap_axes = swap;
            rope(tpos, spec, tx, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(d_x.verify_guards());
            std::vector<std::uint16_t> got(h_x.size());
            CUDA_CHECK(cudaMemcpy(got.data(), tx.data, got.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            reference_rope_f64(h_x, h_pos, 2, d, h, t, spec, nullptr, ref);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
        }
    }

    // 3. 3D M-RoPE (interleaved pair % 3 AND sectioned {16, 24, 24})
    {
        const int d = 128, h = 4, t = 11;
        auto h_x = make_host_bf16(static_cast<std::size_t>(d) * h * t, 3001ULL, 1.0F);
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(t) * 3);
        for (int ti = 0; ti < t; ++ti) {
            h_pos[ti]         = ti;
            h_pos[t + ti]     = ti * 2 + 1;
            h_pos[2 * t + ti] = ti * 3 + 2;
        }
        CanaryDeviceBuffer d_x(dev0, h_x.size() * 2);
        DeviceBuffer d_pos(dev0, h_pos.size() * 4);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        Tensor tpos(d_pos.span(), DType::I32, {t, 3});

        for (std::array<std::int32_t, 3> secs :
             std::vector<std::array<std::int32_t, 3>>{{0, 0, 0}, {16, 24, 24}}) {
            h2d_sync(d_x.span().data, h_x.data(), h_x.size() * 2);
            Tensor tx(d_x.span(), DType::BF16, {d, h, t});
            RopeSpec spec{};
            spec.theta          = 1000000.0F;
            spec.mrope_sections = secs;
            rope(tpos, spec, tx, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(d_x.verify_guards());
            std::vector<std::uint16_t> got(h_x.size());
            CUDA_CHECK(cudaMemcpy(got.data(), tx.data, got.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            reference_rope_f64(h_x, h_pos, 3, d, h, t, spec, nullptr, ref);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
        }

        // Eight complete T/H/W triples followed by eight time pairs. Keep the
        // frequency constant so even late pairs (especially 25) distinguish axes.
        std::vector<float> freqs(32, 0.25F);
        DeviceBuffer d_freq(dev0, freqs.size() * sizeof(float));
        h2d_sync(d_freq.data(), freqs.data(), freqs.size() * sizeof(float));
        Tensor freq(d_freq.span(), DType::FP32, {32});
        Tensor tx(d_x.span(), DType::BF16, {d, h, t});
        RopeSpec spec{.rotary_dim = 64, .inv_freq = &freq, .mrope_sections = {16, 8, 8},
                      .mrope_interleaved = true};
        h2d_sync(tx.data, h_x.data(), h_x.size() * 2);
        rope(tpos, spec, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<std::uint16_t> got(h_x.size());
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, got.size() * 2, cudaMemcpyDeviceToHost));
        for (int tok = 0; tok < t; ++tok) {
            for (int head = 0; head < h; ++head) {
                for (int pair = 0; pair < 32; ++pair) {
                    const int axis = pair < 24 ? pair % 3 : 0;
                    const double angle = h_pos[axis * t + tok] * 0.25;
                    const int i = (tok * h + head) * d + pair;
                    const double x = bf16_bits_to_float(h_x[i]);
                    const double y = bf16_bits_to_float(h_x[i + 32]);
                    CHECK(std::abs(bf16_bits_to_float(got[i]) -
                                   (x * std::cos(angle) - y * std::sin(angle))) < 0.005);
                    CHECK(std::abs(bf16_bits_to_float(got[i + 32]) -
                                   (x * std::sin(angle) + y * std::cos(angle))) < 0.005);
                }
            }
        }
    }

    // 4. Fused rmsnorm_rope: warp path (D=64, 128, 256, 320),
    //    BF16 & FP32 norm weights, unit_offset=false/true, Q+K and single-tensor
    for (int d : {64, 128, 256, 320}) {
        const int hq = 6, hk = 2, t = 9;
        auto h_q   = make_host_bf16(static_cast<std::size_t>(d) * hq * t, 4000ULL ^ d, 1.2F);
        auto h_k   = make_host_bf16(static_cast<std::size_t>(d) * hk * t, 4100ULL ^ d, 1.2F);
        auto h_qw  = make_host_bf16(d, 4200ULL ^ d, 0.8F);
        auto h_kw  = make_host_f32(d, 4300ULL ^ d, 0.8F);
        std::vector<std::int32_t> h_pos(t);
        for (int ti = 0; ti < t; ++ti) { h_pos[ti] = ti * 11 + 3; }

        CanaryDeviceBuffer d_q(dev0, h_q.size() * 2);
        CanaryDeviceBuffer d_k(dev0, h_k.size() * 2);
        DeviceBuffer d_pos(dev0, h_pos.size() * 4);
        DeviceBuffer d_qwb(dev0, static_cast<std::size_t>(d) * 2);
        DeviceBuffer d_kwf(dev0, static_cast<std::size_t>(d) * 4);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        h2d_sync(d_qwb.data(), h_qw.data(), static_cast<std::size_t>(d) * 2);
        h2d_sync(d_kwf.data(), h_kw.data(), static_cast<std::size_t>(d) * 4);
        Tensor tpos(d_pos.span(), DType::I32, {t});
        Tensor tqwb(d_qwb.span(), DType::BF16, {d});
        Tensor tkwf(d_kwf.span(), DType::FP32, {d});

        // Q+K with BF16 weights + unit_offset = true + partial rotary_dim
        {
            h2d_sync(d_q.span().data, h_q.data(), h_q.size() * 2);
            h2d_sync(d_k.span().data, h_k.data(), h_k.size() * 2);
            Tensor tq(d_q.span(), DType::BF16, {d, hq, t});
            Tensor tk(d_k.span(), DType::BF16, {d, hk, t});
            RopeSpec spec{};
            spec.rotary_dim = (d >= 128) ? 64 : d;
            spec.layout     = (d == 320) ? RopeLayout::Interleaved : RopeLayout::SplitHalf;
            capture_and_replay_graph(cuda_stream_of(exec), [&]() {
                rmsnorm_rope(tpos, tqwb, tqwb, 1e-6F, spec, tq, tk, exec, true);
            });
            CHECK(d_q.verify_guards());
            CHECK(d_k.verify_guards());

            std::vector<std::uint16_t> got_q(h_q.size()), got_k(h_k.size());
            CUDA_CHECK(cudaMemcpy(got_q.data(), tq.data, got_q.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_k.data(), tk.data, got_k.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> w_f64(d), ref_q, ref_k;
            for (int i = 0; i < d; ++i) { w_f64[i] = static_cast<double>(bf16_bits_to_float(h_qw[i])); }
            reference_rmsnorm_rope_f64(h_q, w_f64, true, 1e-6, h_pos, 1, d, hq, t, spec, nullptr,
                                       ref_q);
            reference_rmsnorm_rope_f64(h_k, w_f64, true, 1e-6, h_pos, 1, d, hk, t, spec, nullptr,
                                       ref_k);
            CHECK(compare_bf16_vs_f64(got_q, ref_q).rel_l2 < 1e-2);
            CHECK(compare_bf16_vs_f64(got_k, ref_k).rel_l2 < 1e-2);
        }

        // Single tensor with FP32 norm weights + unit_offset = false
        {
            h2d_sync(d_k.span().data, h_k.data(), h_k.size() * 2);
            Tensor tk(d_k.span(), DType::BF16, {d, hk, t});
            RopeSpec spec{};
            rmsnorm_rope(tpos, tkwf, 1e-6F, spec, tk, exec, false);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(d_k.verify_guards());
            std::vector<std::uint16_t> got_k(h_k.size());
            CUDA_CHECK(cudaMemcpy(got_k.data(), tk.data, got_k.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> w_f64(d), ref_k;
            for (int i = 0; i < d; ++i) { w_f64[i] = static_cast<double>(h_kw[i]); }
            reference_rmsnorm_rope_f64(h_k, w_f64, false, 1e-6, h_pos, 1, d, hk, t, spec, nullptr,
                                       ref_k);
            CHECK(compare_bf16_vs_f64(got_k, ref_k).rel_l2 < 1e-2);
        }
    }

    // Fused axial Q/K with independent direct gains and distinct height/width coordinates.
    for (int d : {64, 72}) {
        CAPTURE(d);
        constexpr int h = 16, t = 29;
        constexpr float eps     = 1e-5F;
        const std::size_t count = static_cast<std::size_t>(d) * h * t;
        const auto q            = make_host_bf16(count, 4401, 2.0F);
        const auto k            = make_host_bf16(count, 4402, 2.0F);
        const auto qw           = make_host_bf16(d, 4403, 1.5F);
        const auto kw           = make_host_bf16(d, 4404, 1.5F);
        std::vector<std::int32_t> pos(2 * t);
        for (int i = 0; i < t; ++i) {
            pos[i]     = i / 7;
            pos[t + i] = 11 + 3 * (i % 7);
        }
        DeviceBuffer dp(dev0, pos.size() * 4), dqw(dev0, d * 2), dkw(dev0, d * 2);
        CanaryDeviceBuffer dq(dev0, count * 2), dk(dev0, count * 2);
        h2d_sync(dp.data(), pos.data(), pos.size() * 4);
        h2d_sync(dqw.data(), qw.data(), d * 2);
        h2d_sync(dkw.data(), kw.data(), d * 2);
        h2d_sync(dq.span().data, q.data(), count * 2);
        h2d_sync(dk.span().data, k.data(), count * 2);
        Tensor tp(dp.span(), DType::I32, {t, 2});
        Tensor tqw(dqw.span(), DType::BF16, {d}), tkw(dkw.span(), DType::BF16, {d});
        Tensor tq(dq.span(), DType::BF16, {d, h, t}), tk(dk.span(), DType::BF16, {d, h, t});
        const RopeSpec spec{
            .layout = RopeLayout::SplitHalf, .theta = 10000.F, .vision_2d_swap_axes = false};
        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            rmsnorm_rope(tp, tqw, tkw, eps, spec, tq, tk, exec, false);
        });
        const auto check = [&](const Tensor& out, const auto& input, const auto& gain) {
            std::vector<std::uint16_t> got(count);
            CUDA_CHECK(cudaMemcpy(got.data(), out.data, count * 2, cudaMemcpyDeviceToHost));
            std::vector<double> w(d), ref;
            for (int i = 0; i < d; ++i) { w[i] = bf16_bits_to_float(gain[i]); }
            reference_rmsnorm_rope_f64(input, w, false, eps, pos, 2, d, h, t, spec, nullptr, ref);
            const auto err = compare_bf16_vs_f64(got, ref);
            CHECK(err.rel_l2 < 0.003);
            CHECK(err.max_abs < 0.016);
        };
        check(tq, q, qw);
        check(tk, k, kw);
        CHECK(dq.verify_guards());
        CHECK(dk.verify_guards());
    }

    // 5. Negative error checks
    {
        DeviceBuffer d_bad(dev0, 256);
        Tensor bad_odd(d_bad.span(), DType::BF16, {63, 1, 1});
        Tensor pos(d_bad.span().subspan(0, 4), DType::I32, {1});
        RopeSpec spec{};
        CHECK_THROWS_AS(rope(pos, spec, bad_odd, exec), std::invalid_argument);
        spec.theta = 0.0F;
        Tensor good(d_bad.span().subspan(0, 128), DType::BF16, {64, 1, 1});
        CHECK_THROWS_AS(rope(pos, spec, good, exec), std::invalid_argument);
        Tensor separate_pos(d_bad.span().subspan(128, 4), DType::I32, {1});
        for (int off : {-1, 33})
            CHECK_THROWS_AS(
                rope(separate_pos, RopeSpec{.rotary_dim = 32, .rotary_offset = off}, good, exec),
                std::invalid_argument);
    }
}

TEST_CASE("rope: rotary windows, inverse, fused single rounding and graph replay") {
    DeviceContext dev(0);
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int id      = dev.device_id();

    struct Shape {
        int d, r, off, hq, hk, pad, axes;
        bool custom;
        int tokens = 5;
    };

    for (auto [d, r, off, hq, hk, pad, axes, custom, t] :
         std::array{Shape{512, 64, 448, 32, 0, 8, 1, false, 65},
                    Shape{512, 64, 448, 32, 1, 8, 1, false}, Shape{512, 64, 448, 64, 0, 0, 1, true},
                    Shape{512, 64, 448, 1, 0, 3, 1, true}, Shape{512, 64, 447, 3, 1, 0, 1, false},
                    Shape{512, 512, 0, 3, 1, 0, 1, false}, Shape{384, 128, 58, 4, 0, 2, 3, true},
                    Shape{256, 256, 0, 8, 1, 0, 1, false}, Shape{128, 64, 64, 32, 1, 0, 1, false},
                    Shape{128, 64, 0, 32, 1, 4, 1, true}, Shape{128, 64, 30, 7, 2, 2, 2, true},
                    Shape{128, 62, 3, 1, 0, 0, 1, true}, Shape{640, 320, 13, 5, 2, 1, 1, false}}) {
        INFO("T=", t, " D=", d, " R=", r, " offset=", off, " H=", hq, "+", hk, " pad=", pad,
             " axes=", axes);
        const auto freq = make_host_f32(r / 2, 717, 0.9F);
        DeviceBuffer dp(id, t * axes * 4), df(id, r * 2), dwq(id, d * 4), dwk(id, d * 4);
        h2d_sync(df.data(), freq.data(), df.size());
        Tensor tp(dp.span(), DType::I32, {t, axes}), tf(df.span(), DType::FP32, {r / 2});
        CanaryDeviceBuffer dq(id, (d * hq + pad) * t * 2), dk(id, (d * hk + pad + 8) * t * 2);
        Tensor q(dq.span(), DType::BF16, {d, hq, t}), k;
        q.nb[2] += pad * 2;
        q.nb[3] = t * q.nb[2];
        if (hk) {
            k = Tensor(dk.span(), DType::BF16, {d, hk, t});
            k.nb[2] += (pad + 8) * 2;
            k.nb[3] = t * k.nb[2];
        }
        for (auto layout : {RopeLayout::SplitHalf, RopeLayout::Interleaved}) {
            for (bool inverse : {false, true}) {
                RopeSpec spec{.layout          = layout,
                              .rotary_dim      = r,
                              .theta           = 160000.F,
                              .attention_scale = custom ? 1.17F : 1.F,
                              .inv_freq        = custom ? &tf : nullptr,
                              .rotary_offset   = off,
                              .inverse         = inverse};
                for (int mode : {0, 1, 2}) {
                    INFO("layout=", int(layout), " inverse=", inverse, " mode=", mode);
                    const bool fused = mode != 0, unit = mode == 1;
                    const float eps  = unit ? 1e-20F : 1e-6F;
                    const DType type = mode == 2 ? DType::FP32 : DType::BF16;
                    auto weights     = [&](DeviceBuffer& buf, int seed) {
                        std::vector<double> w(d);
                        if (type == DType::FP32) {
                            const auto v = make_host_f32(d, seed, 0.8F);
                            h2d_sync(buf.data(), v.data(), d * 4);
                            std::copy(v.begin(), v.end(), w.begin());
                        } else {
                            const auto v = make_host_bf16(d, seed, 0.8F);
                            h2d_sync(buf.data(), v.data(), d * 2);
                            for (int i = 0; i < d; ++i) w[i] = bf16_bits_to_float(v[i]);
                        }
                        return w;
                    };
                    const auto wq = weights(dwq, 718), wk = weights(dwk, 719);
                    Tensor qw(dwq.span(), type, {d}), kw(dwk.span(), type, {d});
                    auto input = [&](Tensor& x, int seed) {
                        const int stride = x.nb[2] / 2;
                        auto v           = make_host_bf16(stride * t, seed, 1.F);
                        for (int i = 0; i < stride * t; ++i) {
                            const int j = i % stride, col = j % d;
                            if (j >= d * x.ne[1] || (!fused && (col < off || col >= off + r)))
                                v[i] = static_cast<std::uint16_t>(0x7f81 + i % 127);
                            else if (fused && i < d)
                                v[i] = float_to_bf16_bits_rn(bf16_bits_to_float(v[i]) * 1e-10F);
                        }
                        return v;
                    };
                    const auto iq          = input(q, 720),
                               ik          = hk ? input(k, 721) : std::vector<std::uint16_t>{};
                    cudaGraph_t graph      = nullptr;
                    cudaGraphExec_t replay = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    if (fused) {
                        if (hk)
                            rmsnorm_rope(tp, qw, kw, eps, spec, q, k, exec, unit);
                        else
                            rmsnorm_rope(tp, qw, eps, spec, q, exec, unit);
                    } else {
                        if (hk)
                            rope(tp, spec, q, k, exec);
                        else
                            rope(tp, spec, q, exec);
                    }
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
                    for (int pass = 0; pass < 2; ++pass) {
                        std::vector<int> pos(t * axes);
                        for (int i = 0; i < t * axes; ++i)
                            pos[i] = pass ? 1000000 - 13713 * i : 17 * i;
                        h2d_sync(dp.data(), pos.data(), dp.size());
                        h2d_sync(q.data, iq.data(), iq.size() * 2);
                        if (hk) h2d_sync(k.data, ik.data(), ik.size() * 2);
                        CUDA_CHECK(cudaGraphLaunch(replay, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        auto check = [&](const Tensor& x, const auto& in, const auto& w) {
                            const int stride = x.nb[2] / 2, n = d * x.ne[1];
                            std::vector<std::uint16_t> got(in.size()), compact(n * t);
                            CUDA_CHECK(cudaMemcpy(got.data(), x.data, in.size() * 2,
                                                  cudaMemcpyDeviceToHost));
                            for (int i = 0; i < t; ++i)
                                std::copy_n(in.data() + i * stride, n, compact.data() + i * n);
                            std::vector<double> ref;
                            if (fused)
                                reference_rmsnorm_rope_f64(compact, w, unit, eps, pos, axes, d,
                                                           x.ne[1], t, spec,
                                                           custom ? &freq : nullptr, ref);
                            else
                                reference_rope_f64(compact, pos, axes, d, x.ne[1], t, spec,
                                                   custom ? &freq : nullptr, ref);
                            for (int i = 0; i < stride * t; ++i) {
                                const int j = i % stride, col = j % d;
                                if (j >= n || (!fused && (col < off || col >= off + r))) {
                                    if (in[i] != got[i]) FAIL("modified protected feature ", i);
                                } else {
                                    const double expected = ref[(i / stride) * n + j];
                                    const double actual   = bf16_bits_to_float(got[i]);
                                    const double err      = std::abs(actual - expected);
                                    // One BF16 rounding plus FP32 arithmetic and phase error.
                                    if (!(err <= 0.003907 * std::abs(expected) + 5.e-6))
                                        FAIL("at ", i, " expected ", expected, " got ", actual);
                                }
                            }
                        };
                        check(q, iq, wq);
                        if (hk) check(k, ik, wk);
                        if (!fused && !inverse && spec.attention_scale == 1.F) {
                            auto undo    = spec;
                            undo.inverse = true;
                            rope(tp, undo, q, exec);
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            auto got = iq;
                            CUDA_CHECK(cudaMemcpy(got.data(), q.data, got.size() * 2,
                                                  cudaMemcpyDeviceToHost));
                            const int stride = q.nb[2] / 2;
                            for (int i = 0; i < stride * t; ++i) {
                                const int j = i % stride;
                                if (j >= d * hq || j % d < off || j % d >= off + r) {
                                    if (got[i] != iq[i])
                                        FAIL("round-trip modified protected feature ", i);
                                } else if (!(std::abs(bf16_bits_to_float(got[i]) -
                                                      bf16_bits_to_float(iq[i])) <= 0.008F))
                                    FAIL("round-trip error at ", i);
                            }
                        }
                        CHECK(dq.verify_guards());
                        CHECK(dk.verify_guards());
                    }
                    CUDA_CHECK(cudaGraphExecDestroy(replay));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                }
            }
        }
    }
}

TEST_CASE("kv_cache: paged all quant formats + Hadamard + SWA + CP + HostDirect + prefix + multi-plane") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. Test ALL KV quant formats on D=256 (with Hadamard) AND D=128 (general path):
    //    None (BF16/FP16 & BF16/BF16), Int8Group64F16, Fp8Group128Ue8m0, Nvfp4Group16Ue4m3, Mixed K8V4
    struct QuantCase {
        int d;
        context::KvQuantFormat kq;
        context::KvQuantFormat vq;
        bool hadamard;
        bool v_f16;
        double tol_k;
        double tol_v;
    };
    const std::vector<QuantCase> cases = {
        {256, context::KvQuantFormat::None, context::KvQuantFormat::None, false, true, 1e-5, 2e-3},
        {256, context::KvQuantFormat::None, context::KvQuantFormat::None, false, false, 1e-5, 1e-5},
        {256, context::KvQuantFormat::Int8Group64F16, context::KvQuantFormat::Int8Group64F16, true, false, 2e-2, 2e-2},
        {256, context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0, true, false, 8e-2, 8e-2},
        {256, context::KvQuantFormat::Nvfp4Group16Ue4m3, context::KvQuantFormat::Nvfp4Group16Ue4m3, true, false, 0.22, 0.22},
        {256, context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Nvfp4Group16Ue4m3, true, false, 8e-2, 0.22},
        {128, context::KvQuantFormat::None, context::KvQuantFormat::None, false, true, 1e-5, 2e-3},
        {128, context::KvQuantFormat::Int8Group64F16, context::KvQuantFormat::Int8Group64F16, false, false, 2e-2, 2e-2},
        {128, context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0, false, false, 8e-2, 8e-2},
        {128, context::KvQuantFormat::Nvfp4Group16Ue4m3, context::KvQuantFormat::Nvfp4Group16Ue4m3, false, false, 0.22, 0.22},
    };

    const int num_seqs = 3, hkv = 4, block_tokens = 16, layers = 2, layer_idx = 1;
    const std::vector<std::int32_t> h_cu  = {0, 3, 8, 12};
    const std::vector<std::int32_t> h_row = {0, 2, 1};
    // Positions span multiple blocks (including page 0, 1, 2)
    const std::vector<std::int32_t> h_pos = {0, 15, 16, 2, 17, 31, 32, 33, 5, 6, 20, 40};
    const int total_tokens                = 12;
    const std::uint32_t max_pages         = 4;
    const int num_rows                    = 3;

    DeviceBuffer d_cu(dev0, h_cu.size() * 4), d_row(dev0, h_row.size() * 4),
        d_pos(dev0, h_pos.size() * 4);
    h2d_sync(d_cu.data(), h_cu.data(), h_cu.size() * 4);
    h2d_sync(d_row.data(), h_row.data(), h_row.size() * 4);
    h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);

    RaggedBatchView batch{};
    batch.cu_seqlens   = Tensor(d_cu.span(), DType::I32, {num_seqs + 1});
    batch.table_rows   = Tensor(d_row.span(), DType::I32, {num_seqs});
    batch.positions    = Tensor(d_pos.span(), DType::I32, {total_tokens});
    batch.num_seqs     = num_seqs;
    batch.total_tokens = total_tokens;
    batch.max_seqlen   = 5;

    for (const auto& c : cases) {
        auto h_k = make_host_bf16(static_cast<std::size_t>(c.d) * hkv * total_tokens, 5001ULL ^ c.d, 1.5F);
        auto h_v = make_host_bf16(static_cast<std::size_t>(c.d) * hkv * total_tokens, 5002ULL ^ c.d, 1.5F);
        DeviceBuffer d_k(dev0, h_k.size() * 2), d_v(dev0, h_v.size() * 2);
        h2d_sync(d_k.data(), h_k.data(), h_k.size() * 2);
        h2d_sync(d_v.data(), h_v.data(), h_v.size() * 2);
        Tensor tk(d_k.span(), DType::BF16, {c.d, hkv, total_tokens});
        Tensor tv(d_v.span(), DType::BF16, {c.d, hkv, total_tokens});

        // Allocate 12 physical pages in a Canary arena with non-trivial PageOffset256 mapping
        DeviceBuffer d_pt(dev0, static_cast<std::size_t>(max_pages) * num_rows * 4);
        Tensor t_pt(d_pt.span(), DType::I32, {static_cast<int>(max_pages), num_rows});
        auto dummy_tr = make_kv_track_layout({}, t_pt, context::TrackResidency::DeviceResident,
                                             layers, block_tokens, max_pages, c.d, hkv, c.kq, c.vq);
        const std::size_t page_bytes  = dummy_tr.record_bytes;
        const std::size_t total_pages = 12;
        CanaryDeviceBuffer arena(dev0, page_bytes * total_pages);
        auto tr = make_kv_track_layout(arena.span(), t_pt, context::TrackResidency::DeviceResident,
                                       layers, block_tokens, max_pages, c.d, hkv, c.kq, c.vq);

        std::vector<std::uint32_t> h_pt(static_cast<std::size_t>(max_pages) * num_rows,
                                        context::PageOffset256::kInvalidRaw);
        for (int r = 0; r < num_rows; ++r) {
            for (std::uint32_t p = 0; p < max_pages; ++p) {
                const std::uint32_t phys = static_cast<std::uint32_t>((r * max_pages + (max_pages - 1 - p)) % total_pages);
                h_pt[static_cast<std::size_t>(r) * max_pages + p] =
                    context::PageOffset256::from_bytes_checked(static_cast<std::uint64_t>(phys) * page_bytes).raw;
            }
        }
        h2d_sync(d_pt.data(), h_pt.data(), h_pt.size() * 4);

        KvAppendOptions opts{};
        opts.hadamard_k     = c.hadamard;
        opts.hadamard_v     = c.hadamard;
        opts.store_v_as_f16 = c.v_f16;
        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            kv_cache_append(tk, tv, tr, layer_idx, batch, exec, opts);
        });
        CHECK(arena.verify_guards());

        std::vector<std::uint8_t> h_arena(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(h_arena.data(), arena.span().data, h_arena.size(),
                              cudaMemcpyDeviceToHost));

        const std::uint32_t ks = c.kq != context::KvQuantFormat::None ? 2U : UINT32_MAX;
        const std::uint32_t vs = c.vq != context::KvQuantFormat::None ? (ks == 2U ? 3U : 2U) : UINT32_MAX;

        double max_rel_k = 0.0, max_rel_v = 0.0;
        for (int s = 0; s < num_seqs; ++s) {
            const int row = h_row[s];
            for (int tok = h_cu[s]; tok < h_cu[s + 1]; ++tok) {
                const int pos            = h_pos[tok];
                const std::uint32_t page = static_cast<std::uint32_t>(pos) / block_tokens;
                const std::uint32_t tip  = static_cast<std::uint32_t>(pos) % block_tokens;
                const std::uint64_t off  = context::PageOffset256{h_pt[row * max_pages + page]}.bytes();
                for (int hd = 0; hd < hkv; ++hd) {
                    std::vector<double> dk, dv;
                    decode_paged_slot_f64(h_arena.data() + off, tr, 0, ks, layer_idx, c.d, hd, tip,
                                          false, c.hadamard, dk);
                    decode_paged_slot_f64(h_arena.data() + off, tr, 1, vs, layer_idx, c.d, hd, tip,
                                          c.v_f16, c.hadamard, dv);
                    double ek = 0.0, rk = 0.0, ev = 0.0, rv = 0.0;
                    const std::size_t src_base = (static_cast<std::size_t>(tok) * hkv + hd) * c.d;
                    for (int i = 0; i < c.d; ++i) {
                        const double tk_r = static_cast<double>(bf16_bits_to_float(h_k[src_base + i]));
                        const double tv_r = static_cast<double>(bf16_bits_to_float(h_v[src_base + i]));
                        ek += (dk[i] - tk_r) * (dk[i] - tk_r);
                        rk += tk_r * tk_r;
                        ev += (dv[i] - tv_r) * (dv[i] - tv_r);
                        rv += tv_r * tv_r;
                    }
                    max_rel_k = std::max(max_rel_k, std::sqrt(ek / std::max(rk, 1e-12)));
                    max_rel_v = std::max(max_rel_v, std::sqrt(ev / std::max(rv, 1e-12)));
                }
            }
        }
        CHECK(max_rel_k < c.tol_k);
        CHECK(max_rel_v < c.tol_v);
    }

    // 2. SWA wrap-around (sliding_window_blocks = 2) + Context Parallelism (cp_size = 2, rank 0 & 1)
    {
        const int d = 64, h = 2, bt = 8;
        // 1 seq with 4 tokens at positions 1 (blk 0), 10 (blk 1), 18 (blk 2 -> rank0 local 1), 27 (blk 3 -> rank1 local 1)
        const std::vector<std::int32_t> cu = {0, 4}, rw = {0}, ps = {1, 10, 18, 27};
        auto hk = make_host_bf16(d * h * 4, 6001ULL, 1.0F);
        auto hv = make_host_bf16(d * h * 4, 6002ULL, 1.0F);
        DeviceBuffer dk(dev0, hk.size() * 2), dv(dev0, hv.size() * 2);
        DeviceBuffer dcu(dev0, cu.size() * 4), drw(dev0, rw.size() * 4), dps(dev0, ps.size() * 4);
        h2d_sync(dk.data(), hk.data(), hk.size() * 2);
        h2d_sync(dv.data(), hv.data(), hv.size() * 2);
        h2d_sync(dcu.data(), cu.data(), cu.size() * 4);
        h2d_sync(drw.data(), rw.data(), rw.size() * 4);
        h2d_sync(dps.data(), ps.data(), ps.size() * 4);
        Tensor tk(dk.span(), DType::BF16, {d, h, 4}), tv(dv.span(), DType::BF16, {d, h, 4});
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {2}), Tensor(drw.span(), DType::I32, {1}),
                           Tensor(dps.span(), DType::I32, {4}), 1, 4, 4};

        DeviceBuffer dpt(dev0, 2 * 4);
        Tensor tpt(dpt.span(), DType::I32, {2, 1});
        auto dummy = make_kv_track_layout({}, tpt, context::TrackResidency::DeviceResident, 1, bt, 2,
                                          d, h, context::KvQuantFormat::None,
                                          context::KvQuantFormat::None, 2, 0, 2);
        std::vector<std::uint32_t> hpt = {
            context::PageOffset256::from_bytes_checked(0).raw,
            context::PageOffset256::from_bytes_checked(dummy.record_bytes).raw};
        h2d_sync(dpt.data(), hpt.data(), 8);

        for (std::uint32_t rank : {0U, 1U}) {
            CanaryDeviceBuffer arena(dev0, dummy.record_bytes * 2);
            auto tr = make_kv_track_layout(arena.span(), tpt, context::TrackResidency::DeviceResident,
                                           1, bt, 2, d, h, context::KvQuantFormat::None,
                                           context::KvQuantFormat::None, 2, rank, 2);
            kv_cache_append(tk, tv, tr, 0, rb, exec, {.store_v_as_f16 = false});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(arena.verify_guards());
            std::vector<std::uint8_t> ha(arena.payload_bytes);
            CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));

            // rank 0 owns logical blocks 0 (pos=1 -> slot 0, tip=1) and 2 (pos=18 -> slot 1, tip=2)
            // rank 1 owns logical blocks 1 (pos=10 -> slot 0, tip=2) and 3 (pos=27 -> slot 1, tip=3)
            const int tok_a = rank == 0 ? 0 : 1;
            const int tok_b = rank == 0 ? 2 : 3;
            const std::uint32_t tip_a = static_cast<std::uint32_t>(ps[tok_a] % bt);
            const std::uint32_t tip_b = static_cast<std::uint32_t>(ps[tok_b] % bt);
            std::vector<double> got_a, got_b;
            decode_paged_slot_f64(ha.data(), tr, 0, UINT32_MAX, 0, d, 0, tip_a, false, false, got_a);
            decode_paged_slot_f64(ha.data() + dummy.record_bytes, tr, 0, UINT32_MAX, 0, d, 0, tip_b,
                                  false, false, got_b);
            double max_err = 0.0;
            for (int i = 0; i < d; ++i) {
                max_err = std::max(max_err, std::abs(got_a[i] - bf16_bits_to_float(hk[tok_a * h * d + i])));
                max_err = std::max(max_err, std::abs(got_b[i] - bf16_bits_to_float(hk[tok_b * h * d + i])));
            }
            CHECK(max_err < 1e-5);
            // Verify untouched tip from the OTHER rank still holds Canary poison 0xA5A5!
            const std::uint32_t other_tip = rank == 0 ? 2U : 1U;
            const auto* k_plane = reinterpret_cast<const std::uint16_t*>(ha.data() + tr.planes[0].offset_bytes);
            CHECK(k_plane[other_tip * d] == 0xA5A5U);
        }
    }

    // 3. HostDirect (PinnedHostBuffer + I64 byte-offset page_table)
    {
        const int d = 64, h = 2, bt = 8;
        auto hk = make_host_bf16(d * h * 3, 7001ULL, 1.0F);
        auto hv = make_host_bf16(d * h * 3, 7002ULL, 1.0F);
        DeviceBuffer dk(dev0, hk.size() * 2), dv(dev0, hv.size() * 2);
        h2d_sync(dk.data(), hk.data(), hk.size() * 2);
        h2d_sync(dv.data(), hv.data(), hv.size() * 2);
        const std::vector<std::int32_t> cu = {0, 3}, rw = {0}, ps = {0, 4, 9};
        DeviceBuffer dcu(dev0, 8), drw(dev0, 4), dps(dev0, 12);
        h2d_sync(dcu.data(), cu.data(), 8);
        h2d_sync(drw.data(), rw.data(), 4);
        h2d_sync(dps.data(), ps.data(), 12);
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {2}), Tensor(drw.span(), DType::I32, {1}),
                           Tensor(dps.span(), DType::I32, {3}), 1, 3, 3};

        DeviceBuffer dpt(dev0, 2 * 8);
        Tensor tpt(dpt.span(), DType::I64, {2, 1});
        auto dummy = make_kv_track_layout({}, tpt, context::TrackResidency::HostDirect, 1, bt, 2, d,
                                          h, context::KvQuantFormat::None,
                                          context::KvQuantFormat::None);
        PinnedHostBuffer host_arena(dummy.record_bytes * 2);
        std::memset(host_arena.data(), 0x5A, host_arena.size());
        const std::vector<std::int64_t> hpt = {static_cast<std::int64_t>(dummy.record_bytes), 0};
        h2d_sync(dpt.data(), hpt.data(), 16);

        auto tr = make_kv_track_layout(host_arena.span(), tpt, context::TrackResidency::HostDirect,
                                       1, bt, 2, d, h, context::KvQuantFormat::None,
                                       context::KvQuantFormat::None);
        Tensor tk(dk.span(), DType::BF16, {d, h, 3}), tv(dv.span(), DType::BF16, {d, h, 3});
        kv_cache_append(tk, tv, tr, 0, rb, exec, {.store_v_as_f16 = false});
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<double> got_k;
        decode_paged_slot_f64(reinterpret_cast<const std::uint8_t*>(host_arena.data()) + 0, tr, 0,
                              UINT32_MAX, 0, d, 1, 1, false, false, got_k); // pos=9 -> page 1 (offset 0), tip 1
        double max_err = 0.0;
        for (int i = 0; i < d; ++i) {
            max_err = std::max(max_err, std::abs(got_k[i] - bf16_bits_to_float(hk[(2 * h + 1) * d + i])));
        }
        CHECK(max_err < 1e-5);
    }

    // 4. kv_cache_append_prefix (device-selected [0, counts[b]) with untouched rejected tail)
    {
        const int d = 64, h = 2, width = 5, bs = 2, bt = 16;
        auto hk = make_host_bf16(d * h * width * bs, 8001ULL, 1.0F);
        auto hv = make_host_bf16(d * h * width * bs, 8002ULL, 1.0F);
        const std::vector<std::int32_t> h_pos = {0, 1, 2, 3, 4, 10, 11, 12, 13, 14};
        const std::vector<std::int32_t> h_cnt = {2, 3}; // reject tail [2..4] for b=0 and [3..4] for b=1
        const std::vector<std::int32_t> h_rw  = {0, 1};

        DeviceBuffer dk(dev0, hk.size() * 2), dv(dev0, hv.size() * 2), dp(dev0, h_pos.size() * 4),
            dc(dev0, h_cnt.size() * 4), dr(dev0, h_rw.size() * 4), dpt(dev0, 2 * 4);
        h2d_sync(dk.data(), hk.data(), hk.size() * 2);
        h2d_sync(dv.data(), hv.data(), hv.size() * 2);
        h2d_sync(dp.data(), h_pos.data(), h_pos.size() * 4);
        h2d_sync(dc.data(), h_cnt.data(), h_cnt.size() * 4);
        h2d_sync(dr.data(), h_rw.data(), h_rw.size() * 4);

        Tensor tpt(dpt.span(), DType::I32, {1, 2});
        auto dummy = make_kv_track_layout({}, tpt, context::TrackResidency::DeviceResident, 1, bt, 1,
                                          d, h, context::KvQuantFormat::None,
                                          context::KvQuantFormat::None);
        CanaryDeviceBuffer arena(dev0, dummy.record_bytes * 2);
        const std::vector<std::uint32_t> hpt = {
            context::PageOffset256::from_bytes_checked(0).raw,
            context::PageOffset256::from_bytes_checked(dummy.record_bytes).raw};
        h2d_sync(dpt.data(), hpt.data(), 8);

        auto tr = make_kv_track_layout(arena.span(), tpt, context::TrackResidency::DeviceResident, 1,
                                       bt, 1, d, h, context::KvQuantFormat::None,
                                       context::KvQuantFormat::None);
        Tensor tk(dk.span(), DType::BF16, {d, h, width, bs});
        Tensor tv(dv.span(), DType::BF16, {d, h, width, bs});
        Tensor tp(dp.span(), DType::I32, {width, bs});
        Tensor tc(dc.span(), DType::I32, {bs});
        Tensor trw(dr.span(), DType::I32, {bs});

        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            kv_cache_append_prefix(tk, tv, tp, tc, trw, KvPrefixEnvelope{0, 4}, tr, 0, exec,
                                   {.store_v_as_f16 = false});
        });
        CHECK(arena.verify_guards());
        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));

        // Verify accepted slot (b=1, i=2 -> pos=12) written, rejected slot (b=0, i=2 -> pos=2) still 0xA5A5
        std::vector<double> got;
        decode_paged_slot_f64(ha.data() + dummy.record_bytes, tr, 0, UINT32_MAX, 0, d, 0, 12, false,
                              false, got);
        double max_err = 0.0;
        for (int i = 0; i < d; ++i) {
            max_err = std::max(max_err, std::abs(got[i] - bf16_bits_to_float(hk[((1 * width + 2) * h + 0) * d + i])));
        }
        CHECK(max_err < 1e-5);
        const auto* k0 = reinterpret_cast<const std::uint16_t*>(ha.data() + tr.planes[0].offset_bytes);
        CHECK(k0[2 * d] == 0xA5A5U);
    }

    // 5. 3-plane MLA / Index append via kv_cache_append_planes
    {
        const int bt = 8, n = 4;
        auto h_ckv = make_host_bf16(512 * 1 * n, 9001ULL, 1.0F);
        auto h_kpe = make_host_bf16(64 * 1 * n, 9002ULL, 1.0F);
        auto h_idx = make_host_bf16(128 * 4 * n, 9003ULL, 1.0F);
        DeviceBuffer d_ckv(dev0, h_ckv.size() * 2), d_kpe(dev0, h_kpe.size() * 2),
            d_idx(dev0, h_idx.size() * 2);
        h2d_sync(d_ckv.data(), h_ckv.data(), h_ckv.size() * 2);
        h2d_sync(d_kpe.data(), h_kpe.data(), h_kpe.size() * 2);
        h2d_sync(d_idx.data(), h_idx.data(), h_idx.size() * 2);
        const std::vector<std::int32_t> cu = {0, 4}, rw = {0}, ps = {0, 2, 5, 7};
        DeviceBuffer dcu(dev0, 8), drw(dev0, 4), dps(dev0, 16), dpt(dev0, 4);
        h2d_sync(dcu.data(), cu.data(), 8);
        h2d_sync(drw.data(), rw.data(), 4);
        h2d_sync(dps.data(), ps.data(), 16);
        const std::uint32_t pt0 = 0;
        h2d_sync(dpt.data(), &pt0, 4);

        PagedKvTrackView tr{};
        tr.page_table        = Tensor(dpt.span(), DType::I32, {1, 1});
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.block_tokens      = bt;
        tr.max_pages_per_seq = 1;
        tr.num_planes        = 3;
        std::size_t off      = 0;
        tr.planes[0] = {off, align_up(512ULL * bt * 2, 256), DType::BF16, context::KvQuantFormat::None, 512, 1, bt, 1};
        off += tr.planes[0].layer_stride_bytes;
        tr.planes[1] = {off, align_up(64ULL * bt * 2, 256), DType::BF16, context::KvQuantFormat::None, 64, 1, bt, 1};
        off += tr.planes[1].layer_stride_bytes;
        tr.planes[2] = {off, align_up(128ULL * 4 * bt * 2, 256), DType::BF16, context::KvQuantFormat::None, 128, 4, bt, 1};
        off += tr.planes[2].layer_stride_bytes;
        tr.record_bytes = off;

        CanaryDeviceBuffer arena(dev0, tr.record_bytes);
        tr.arena_base = arena.span();

        Tensor t_ckv(d_ckv.span(), DType::BF16, {512, 1, n});
        Tensor t_kpe(d_kpe.span(), DType::BF16, {64, 1, n});
        Tensor t_idx(d_idx.span(), DType::BF16, {128, 4, n});
        const KvPlaneInput inputs[3] = {
            {.src = &t_ckv, .data_plane = 0, .scale_plane = UINT32_MAX, .hadamard = false, .store_as_f16 = false},
            {.src = &t_kpe, .data_plane = 1, .scale_plane = UINT32_MAX, .hadamard = false, .store_as_f16 = false},
            {.src = &t_idx, .data_plane = 2, .scale_plane = UINT32_MAX, .hadamard = false, .store_as_f16 = false},
        };
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {2}), Tensor(drw.span(), DType::I32, {1}),
                           Tensor(dps.span(), DType::I32, {4}), 1, 4, 4};
        kv_cache_append_planes(inputs, tr, 0, rb, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(arena.verify_guards());

        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));
        std::vector<double> g_ckv, g_kpe, g_idx;
        decode_paged_slot_f64(ha.data(), tr, 0, UINT32_MAX, 0, 512, 0, 5, false, false, g_ckv); // tok=2, pos=5
        decode_paged_slot_f64(ha.data(), tr, 1, UINT32_MAX, 0, 64, 0, 5, false, false, g_kpe);
        decode_paged_slot_f64(ha.data(), tr, 2, UINT32_MAX, 0, 128, 3, 7, false, false, g_idx); // tok=3, pos=7, head=3
        double max_e = 0.0;
        for (int i = 0; i < 512; ++i) max_e = std::max(max_e, std::abs(g_ckv[i] - bf16_bits_to_float(h_ckv[2 * 512 + i])));
        for (int i = 0; i < 64; ++i) max_e = std::max(max_e, std::abs(g_kpe[i] - bf16_bits_to_float(h_kpe[2 * 64 + i])));
        for (int i = 0; i < 128; ++i) max_e = std::max(max_e, std::abs(g_idx[i] - bf16_bits_to_float(h_idx[(3 * 4 + 3) * 128 + i])));
        CHECK(max_e < 1e-5);
    }
}

TEST_CASE("kv_cache: cyclic StateImage append and dynamic multi-layer context_kv_materialize") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. Cyclic StateImage append (ragged + prefix, wrap-around pos % capacity, padded_capacity stride)
    {
        const int d = 64, hkv = 2, cap = 6, pcap = 8, num_seqs = 2;
        const std::size_t plane_bytes = static_cast<std::size_t>(d) * pcap * hkv * 2ULL;
        const std::size_t img_bytes   = align_up(plane_bytes * 2, 256);
        CanaryDeviceBuffer arena(dev0, img_bytes * 2);

        const std::vector<std::int64_t> h_offs = {0, static_cast<std::int64_t>(img_bytes)};
        DeviceBuffer d_offs(dev0, 16);
        h2d_sync(d_offs.data(), h_offs.data(), 16);
        StateImageBatchView state{arena.span(), Tensor(d_offs.span(), DType::I64, {2}),
                                  Tensor(d_offs.span(), DType::I64, {2}), img_bytes, num_seqs};
        StateFieldSlice kf{0, plane_bytes, plane_bytes, DType::BF16, 1};
        StateFieldSlice vf{plane_bytes, plane_bytes, plane_bytes, DType::FP16, 1};

        // Ragged: seq0 has pos {5, 6 -> slot 0}, seq1 has pos {7 -> slot 1, 13 -> slot 1 overwrite}
        const std::vector<std::int32_t> cu = {0, 2, 4}, pos = {5, 6, 7, 13};
        auto hk = make_host_bf16(d * hkv * 4, 11001ULL, 1.0F);
        auto hv = make_host_bf16(d * hkv * 4, 11002ULL, 1.0F);
        DeviceBuffer dk(dev0, hk.size() * 2), dv(dev0, hv.size() * 2), dcu(dev0, 12), dpos(dev0, 16);
        h2d_sync(dk.data(), hk.data(), hk.size() * 2);
        h2d_sync(dv.data(), hv.data(), hv.size() * 2);
        h2d_sync(dcu.data(), cu.data(), 12);
        h2d_sync(dpos.data(), pos.data(), 16);
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {3}), {}, Tensor(dpos.span(), DType::I32, {4}),
                           num_seqs, 4, 2};
        Tensor tk(dk.span(), DType::BF16, {d, hkv, 4}), tv(dv.span(), DType::BF16, {d, hkv, 4});
        kv_cache_append_cyclic(tk, tv, rb, state, kf, vf, 0, cap, pcap, exec, true);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(arena.verify_guards());

        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));
        // seq0, head=1, pos=6 -> slot=0
        const auto* k0 = reinterpret_cast<const std::uint16_t*>(ha.data()) + (1 * pcap + 0) * d;
        const auto* v0 = reinterpret_cast<const std::uint16_t*>(ha.data() + plane_bytes) + (1 * pcap + 0) * d;
        double ek = 0.0, ev = 0.0;
        for (int i = 0; i < d; ++i) {
            ek = std::max(ek, std::abs(double(bf16_bits_to_float(k0[i])) - bf16_bits_to_float(hk[(1 * hkv + 1) * d + i])));
            ev = std::max(ev, std::abs(double(fp16_bits_to_float(v0[i])) - bf16_bits_to_float(hv[(1 * hkv + 1) * d + i])));
        }
        CHECK(ek < 1e-5);
        CHECK(ev < 2e-3);

        // Prefix form (device counts = {1, 2})
        const std::vector<std::int32_t> ppos = {2, 3, 4, 5}, pcnt = {1, 2};
        DeviceBuffer dpp(dev0, 16), dpc(dev0, 8);
        h2d_sync(dpp.data(), ppos.data(), 16);
        h2d_sync(dpc.data(), pcnt.data(), 8);
        Tensor tkp(dk.span(), DType::BF16, {d, hkv, 2, 2});
        Tensor tvp(dv.span(), DType::BF16, {d, hkv, 2, 2});
        kv_cache_append_cyclic_prefix(tkp, tvp, Tensor(dpp.span(), DType::I32, {2, 2}),
                                      Tensor(dpc.span(), DType::I32, {2}), KvPrefixEnvelope{0, 2},
                                      state, kf, vf, 0, cap, pcap, exec, false);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(arena.verify_guards());
    }

    // 2. Dynamic multi-layer context_kv_materialize (3 layers: BF16, Q8_G32_FP16, FP8_E4M3FN_ROW_BF16)
    //    Tests BOTH batched-prefix form AND ragged form against FP64 reference!
    {
        const int hidden = 128, head_dim = 64, hkv = 2, kv_rows = head_dim * hkv;
        const int num_layers = 3, cap = 16, pcap = 16, num_seqs = 2, width = 4;
        const std::size_t plane_bytes = static_cast<std::size_t>(head_dim) * pcap * hkv * 2ULL;
        const std::size_t layer_str   = align_up(plane_bytes, 256);
        const std::size_t k_base_off  = 0;
        const std::size_t v_base_off  = layer_str * num_layers;
        const std::size_t img_bytes   = v_base_off + layer_str * num_layers;

        CanaryDeviceBuffer arena(dev0, img_bytes * num_seqs);
        const std::vector<std::int64_t> h_offs = {0, static_cast<std::int64_t>(img_bytes)};
        DeviceBuffer d_offs(dev0, 16);
        h2d_sync(d_offs.data(), h_offs.data(), 16);
        StateImageBatchView state{arena.span(), Tensor(d_offs.span(), DType::I64, {num_seqs}),
                                  Tensor(d_offs.span(), DType::I64, {num_seqs}), img_bytes, num_seqs};
        StateFieldSlice kf{k_base_off, layer_str, plane_bytes, DType::BF16, num_layers};
        StateFieldSlice vf{v_base_off, layer_str, plane_bytes, DType::FP16, num_layers};

        const auto& caps = common::target_capabilities();
        REQUIRE(caps.kv_materialize_qtypes.size() >= 3U);
        const std::array<QType, 3> qtypes = {caps.kv_materialize_qtypes[0],
                                             caps.kv_materialize_qtypes[1],
                                             caps.kv_materialize_qtypes[2]};
        std::vector<TestWeightBundle> wk_b, wv_b;
        std::vector<DeviceBuffer> nw_bufs;
        std::vector<std::vector<double>> nw_f64(num_layers);
        std::vector<KvMaterializeLayer> layers(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            wk_b.push_back(make_test_weight(dev, qtypes[l], kv_rows, hidden, 12000ULL + l * 10, 0.2F));
            wv_b.push_back(make_test_weight(dev, qtypes[l], kv_rows, hidden, 12005ULL + l * 10, 0.2F));
            if (l == 1) {
                auto h_nw = make_host_f32(head_dim, 12100ULL + l, 0.5F);
                nw_f64[l].resize(head_dim);
                for (int i = 0; i < head_dim; ++i) nw_f64[l][i] = h_nw[i];
                nw_bufs.emplace_back(dev0, static_cast<std::size_t>(head_dim) * 4);
                h2d_sync(nw_bufs.back().data(), h_nw.data(), head_dim * 4);
                layers[l].key_norm_weight = Tensor(nw_bufs.back().span(), DType::FP32, {head_dim});
            } else {
                auto h_nw = make_host_bf16(head_dim, 12100ULL + l, 0.5F);
                nw_f64[l].resize(head_dim);
                for (int i = 0; i < head_dim; ++i) nw_f64[l][i] = bf16_bits_to_float(h_nw[i]);
                nw_bufs.emplace_back(dev0, static_cast<std::size_t>(head_dim) * 2);
                h2d_sync(nw_bufs.back().data(), h_nw.data(), head_dim * 2);
                layers[l].key_norm_weight = Tensor(nw_bufs.back().span(), DType::BF16, {head_dim});
            }
            layers[l].key_weight      = wk_b.back().weight;
            layers[l].value_weight    = wv_b.back().weight;
            layers[l].state           = state;
            layers[l].k_field         = kf;
            layers[l].v_field         = vf;
            layers[l].layer_idx       = static_cast<std::uint32_t>(l);
            layers[l].capacity        = cap;
            layers[l].padded_capacity = pcap;
        }

        KvMaterializeSpec spec{};
        spec.hidden_size      = hidden;
        spec.head_dim         = head_dim;
        spec.kv_heads         = hkv;
        spec.epsilon          = 1e-6F;
        spec.rope.theta       = 100000.0F;
        spec.rope.rotary_dim  = 32; // partial RoPE too!
        spec.unit_offset      = true;
        spec.store_v_as_f16   = true;
        const std::size_t ws_cap_1 = context_kv_materialize_workspace_capacity_bytes(spec, 16, 1);
        const std::size_t ws_cap_2 = context_kv_materialize_workspace_capacity_bytes(spec, 64, 1);
        const std::size_t ws_cap_3 = context_kv_materialize_workspace_capacity_bytes(spec, 64, 5);
        CHECK(ws_cap_1 > 0);
        CHECK(ws_cap_2 >= ws_cap_1);
        CHECK(ws_cap_3 >= ws_cap_2);

        auto h_ctx = make_host_bf16(hidden * width * num_seqs, 13001ULL, 0.8F);
        const std::vector<std::int32_t> h_pos = {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<std::int32_t> h_cnt = {2, 3};
        DeviceBuffer d_ctx(dev0, h_ctx.size() * 2), d_pos(dev0, h_pos.size() * 4),
            d_cnt(dev0, h_cnt.size() * 4);
        h2d_sync(d_ctx.data(), h_ctx.data(), h_ctx.size() * 2);
        h2d_sync(d_pos.data(), h_pos.data(), h_pos.size() * 4);
        h2d_sync(d_cnt.data(), h_cnt.data(), h_cnt.size() * 4);

        Tensor t_ctx(d_ctx.span(), DType::BF16, {hidden, width, num_seqs});
        Tensor t_pos(d_pos.span(), DType::I32, {width, num_seqs});
        Tensor t_cnt(d_cnt.span(), DType::I32, {num_seqs});
        DeviceBuffer d_ws1(dev0, context_kv_materialize_workspace_capacity_bytes(spec, width * num_seqs, num_layers));
        WorkspaceArena ws(d_ws1.span());

        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            context_kv_materialize(t_ctx, t_pos, t_cnt, KvPrefixEnvelope{0, 3}, layers, spec, ws,
                                   exec);
        });
        CHECK(arena.verify_guards());

        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));

        // Verify all 3 layers (BF16, Q8, FP8) against FP64 reference!
        std::vector<std::int32_t> all_rows(kv_rows);
        for (int r = 0; r < kv_rows; ++r) all_rows[r] = r;
        for (int l = 0; l < num_layers; ++l) {
            std::vector<double> k_proj, v_proj;
            reference_linear_f64(wk_b[l].host_view, h_ctx.data(), width * num_seqs, nullptr,
                                 nullptr, all_rows, k_proj);
            reference_linear_f64(wv_b[l].host_view, h_ctx.data(), width * num_seqs, nullptr,
                                 nullptr, all_rows, v_proj);

            double max_rel_k = 0.0, max_rel_v = 0.0;
            for (int b = 0; b < num_seqs; ++b) {
                for (int i = 0; i < h_cnt[b]; ++i) {
                    const int tok  = b * width + i;
                    const int pos  = h_pos[tok];
                    const int slot = pos % cap;
                    const std::uint8_t* rec = ha.data() + b * img_bytes;
                    const auto* k_base = reinterpret_cast<const std::uint16_t*>(rec + k_base_off + l * layer_str);
                    const auto* v_base = reinterpret_cast<const std::uint16_t*>(rec + v_base_off + l * layer_str);

                    for (int hd = 0; hd < hkv; ++hd) {
                        // Reference per-head RMSNorm + RoPE on K
                        double k_head[64];
                        double sum_sq = 0.0;
                        for (int d = 0; d < head_dim; ++d) {
                            k_head[d] = k_proj[tok * kv_rows + hd * head_dim + d];
                            sum_sq += k_head[d] * k_head[d];
                        }
                        const double inv = 1.0 / std::sqrt(sum_sq / head_dim + spec.epsilon);
                        for (int d = 0; d < head_dim; ++d) {
                            k_head[d] = k_head[d] * inv * (1.0 + nw_f64[l][d]);
                        }
                        const double log_th = std::log(static_cast<double>(spec.rope.theta));
                        for (int p = 0; p < spec.rope.rotary_dim / 2; ++p) {
                            const double angle =
                                pos * std::exp(-log_th * (2.0 * p / spec.rope.rotary_dim));
                            const double cs = std::cos(angle), sn = std::sin(angle);
                            const double a = k_head[p], bb = k_head[p + spec.rope.rotary_dim / 2];
                            k_head[p]                            = a * cs - bb * sn;
                            k_head[p + spec.rope.rotary_dim / 2] = bb * cs + a * sn;
                        }
                        const auto* k_got = k_base + (hd * pcap + slot) * head_dim;
                        const auto* v_got = v_base + (hd * pcap + slot) * head_dim;
                        double ek = 0.0, rk = 0.0, ev = 0.0, rv = 0.0;
                        for (int d = 0; d < head_dim; ++d) {
                            const double kg = bf16_bits_to_float(k_got[d]);
                            const double vg = fp16_bits_to_float(v_got[d]);
                            const double vr = v_proj[tok * kv_rows + hd * head_dim + d];
                            ek += (kg - k_head[d]) * (kg - k_head[d]);
                            rk += k_head[d] * k_head[d];
                            ev += (vg - vr) * (vg - vr);
                            rv += vr * vr;
                        }
                        max_rel_k = std::max(max_rel_k, std::sqrt(ek / std::max(rk, 1e-12)));
                        max_rel_v = std::max(max_rel_v, std::sqrt(ev / std::max(rv, 1e-12)));
                    }
                }
            }
            CHECK(max_rel_k < 2e-2);
            CHECK(max_rel_v < 2e-2);
        }

        // Also test ragged form of context_kv_materialize!
        const std::vector<std::int32_t> r_cu = {0, 2, 5}, r_pos = {8, 9, 10, 11, 12};
        DeviceBuffer d_rcu(dev0, 12), d_rpos(dev0, 20);
        h2d_sync(d_rcu.data(), r_cu.data(), 12);
        h2d_sync(d_rpos.data(), r_pos.data(), 20);
        Tensor t_rctx(d_ctx.span().subspan(0, static_cast<std::size_t>(hidden) * 5 * 2), DType::BF16,
                      {hidden, 5});
        RaggedBatchView rbatch{Tensor(d_rcu.span(), DType::I32, {3}), {},
                               Tensor(d_rpos.span(), DType::I32, {5}), num_seqs, 5, 3};
        context_kv_materialize(t_rctx, rbatch, layers, spec, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(arena.verify_guards());
    }
}

TEST_CASE("kv_cache: context_kv_materialize Prefill MMA (BT=16/32/64, BF16/Q8/FP8, Batched & Ragged)") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();
    const auto& caps   = common::target_capabilities();
    REQUIRE(caps.kv_materialize_qtypes.size() >= 3U);
    const std::array<QType, 3> qtypes = {caps.kv_materialize_qtypes[0],
                                         caps.kv_materialize_qtypes[1],
                                         caps.kv_materialize_qtypes[2]};

    auto run_case = [&](int hidden, int hkv, int head_dim, int total_tokens, bool is_ragged,
                        bool unit_offset, bool interleaved, bool store_v_f16) {
        const int kv_rows             = head_dim * hkv;
        const int num_layers          = 3;
        const int num_seqs            = 2;
        const int cap                 = total_tokens + 64;
        const int pcap                = cap;
        const std::size_t plane_bytes = static_cast<std::size_t>(head_dim) * pcap * hkv * 2ULL;
        const std::size_t layer_str   = align_up(plane_bytes, 256);
        const std::size_t k_base_off  = 0;
        const std::size_t v_base_off  = layer_str * num_layers;
        const std::size_t img_bytes   = v_base_off + layer_str * num_layers;

        CanaryDeviceBuffer arena(dev0, img_bytes * num_seqs);
        const std::vector<std::int64_t> h_offs = {0, static_cast<std::int64_t>(img_bytes)};
        DeviceBuffer d_offs(dev0, 16);
        h2d_sync(d_offs.data(), h_offs.data(), 16);
        StateImageBatchView state{arena.span(), Tensor(d_offs.span(), DType::I64, {num_seqs}),
                                  Tensor(d_offs.span(), DType::I64, {num_seqs}), img_bytes,
                                  num_seqs};
        StateFieldSlice kf{k_base_off, layer_str, plane_bytes, DType::BF16, num_layers};
        StateFieldSlice vf{v_base_off, layer_str, plane_bytes,
                           store_v_f16 ? DType::FP16 : DType::BF16, num_layers};

        std::vector<TestWeightBundle> wk_b, wv_b;
        std::vector<DeviceBuffer> nw_bufs;
        std::vector<std::vector<double>> nw_f64(num_layers);
        std::vector<KvMaterializeLayer> layers(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            wk_b.push_back(make_test_weight(dev, qtypes[l], kv_rows, hidden, 22000ULL + l * 10, 0.2F));
            wv_b.push_back(make_test_weight(dev, qtypes[l], kv_rows, hidden, 22005ULL + l * 10, 0.2F));
            if (l == 1) {
                auto h_nw = make_host_f32(head_dim, 22100ULL + l, 0.5F);
                nw_f64[l].assign(h_nw.begin(), h_nw.end());
                nw_bufs.emplace_back(dev0, static_cast<std::size_t>(head_dim) * 4);
                h2d_sync(nw_bufs.back().data(), h_nw.data(), head_dim * 4);
                layers[l].key_norm_weight = Tensor(nw_bufs.back().span(), DType::FP32, {head_dim});
            } else {
                auto h_nw = make_host_bf16(head_dim, 22100ULL + l, 0.5F);
                nw_f64[l].resize(head_dim);
                for (int i = 0; i < head_dim; ++i) nw_f64[l][i] = bf16_bits_to_float(h_nw[i]);
                nw_bufs.emplace_back(dev0, static_cast<std::size_t>(head_dim) * 2);
                h2d_sync(nw_bufs.back().data(), h_nw.data(), head_dim * 2);
                layers[l].key_norm_weight = Tensor(nw_bufs.back().span(), DType::BF16, {head_dim});
            }
            layers[l].key_weight      = wk_b.back().weight;
            layers[l].value_weight    = wv_b.back().weight;
            layers[l].state           = state;
            layers[l].k_field         = kf;
            layers[l].v_field         = vf;
            layers[l].layer_idx       = static_cast<std::uint32_t>(l);
            layers[l].capacity        = static_cast<std::uint32_t>(cap);
            layers[l].padded_capacity = static_cast<std::uint32_t>(pcap);
        }

        KvMaterializeSpec spec{};
        spec.hidden_size      = hidden;
        spec.head_dim         = head_dim;
        spec.kv_heads         = hkv;
        spec.epsilon          = 1e-6F;
        spec.rope.theta       = 100000.0F;
        spec.rope.rotary_dim  = head_dim / 2;
        spec.rope.layout      = interleaved ? RopeLayout::Interleaved : RopeLayout::SplitHalf;
        spec.unit_offset      = unit_offset;
        spec.store_v_as_f16   = store_v_f16;

        auto h_ctx = make_host_bf16(hidden * total_tokens, 23001ULL + total_tokens, 0.8F);
        DeviceBuffer d_ctx(dev0, h_ctx.size() * 2);
        h2d_sync(d_ctx.data(), h_ctx.data(), h_ctx.size() * 2);
        DeviceBuffer d_ws2(dev0, context_kv_materialize_workspace_capacity_bytes(spec, total_tokens, num_layers));
        WorkspaceArena ws(d_ws2.span());

        std::vector<std::int32_t> h_pos(total_tokens);
        std::vector<int> tok_seq(total_tokens);
        const int width = total_tokens / num_seqs;
        const std::vector<std::int32_t> h_cnt = {width, width - 3};

        if (is_ragged) {
            const int s0 = total_tokens / 2 + 3;
            const std::vector<std::int32_t> h_cu = {0, s0, total_tokens};
            for (int t = 0; t < total_tokens; ++t) {
                tok_seq[t] = (t < s0) ? 0 : 1;
                h_pos[t]   = (t < s0) ? (t + 5) : (t - s0 + 11);
            }
            DeviceBuffer d_cu(dev0, 12), d_pos(dev0, total_tokens * 4);
            h2d_sync(d_cu.data(), h_cu.data(), 12);
            h2d_sync(d_pos.data(), h_pos.data(), total_tokens * 4);
            Tensor t_ctx(d_ctx.span(), DType::BF16, {hidden, total_tokens});
            RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {3}), {},
                               Tensor(d_pos.span(), DType::I32, {total_tokens}), num_seqs,
                               total_tokens, std::max(s0, total_tokens - s0)};
            capture_and_replay_graph(cuda_stream_of(exec), [&]() {
                context_kv_materialize(t_ctx, rb, layers, spec, ws, exec);
            });
        } else {
            for (int b = 0; b < num_seqs; ++b) {
                for (int i = 0; i < width; ++i) {
                    const int tok = b * width + i;
                    tok_seq[tok]  = b;
                    h_pos[tok]    = (b == 0 && i == 1) ? -1 : (i + b * 7 + 3);
                }
            }
            DeviceBuffer d_cnt(dev0, 8), d_pos(dev0, total_tokens * 4);
            h2d_sync(d_cnt.data(), h_cnt.data(), 8);
            h2d_sync(d_pos.data(), h_pos.data(), total_tokens * 4);
            Tensor t_ctx(d_ctx.span(), DType::BF16, {hidden, width, num_seqs});
            Tensor t_pos(d_pos.span(), DType::I32, {width, num_seqs});
            Tensor t_cnt(d_cnt.span(), DType::I32, {num_seqs});
            capture_and_replay_graph(cuda_stream_of(exec), [&]() {
                context_kv_materialize(t_ctx, t_pos, t_cnt,
                                       KvPrefixEnvelope{0, static_cast<std::uint32_t>(width)},
                                       layers, spec, ws, exec);
            });
        }
        CHECK(arena.verify_guards());

        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));

        std::vector<std::int32_t> all_rows(kv_rows);
        for (int r = 0; r < kv_rows; ++r) all_rows[r] = r;
        const double log_theta = std::log(static_cast<double>(spec.rope.theta));
        const int half_r       = spec.rope.rotary_dim / 2;

        for (int l = 0; l < num_layers; ++l) {
            std::vector<double> k_proj, v_proj;
            reference_linear_f64(wk_b[l].host_view, h_ctx.data(), total_tokens, nullptr, nullptr,
                                 all_rows, k_proj);
            reference_linear_f64(wv_b[l].host_view, h_ctx.data(), total_tokens, nullptr, nullptr,
                                 all_rows, v_proj);

            double max_rel_k = 0.0, max_rel_v = 0.0;
            for (int tok = 0; tok < total_tokens; ++tok) {
                const int b = tok_seq[tok];
                if (!is_ragged && (tok - b * width) >= h_cnt[b]) continue;
                const int pos = h_pos[tok];
                if (pos < 0) continue;
                const int slot = pos % cap;
                const auto* k_base = reinterpret_cast<const std::uint16_t*>(
                    ha.data() + static_cast<std::size_t>(b) * img_bytes + k_base_off +
                    static_cast<std::size_t>(l) * layer_str);
                const auto* v_base = reinterpret_cast<const std::uint16_t*>(
                    ha.data() + static_cast<std::size_t>(b) * img_bytes + v_base_off +
                    static_cast<std::size_t>(l) * layer_str);

                for (int hd = 0; hd < hkv; ++hd) {
                    std::vector<double> k_raw(head_dim), k_head(head_dim);
                    double ss = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        k_raw[d] = k_proj[static_cast<std::size_t>(tok) * kv_rows + hd * head_dim + d];
                        ss += k_raw[d] * k_raw[d];
                    }
                    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) +
                                                       static_cast<double>(spec.epsilon));
                    for (int pair = 0; pair < head_dim / 2; ++pair) {
                        const bool in_rot = pair < half_r;
                        const int i0 = (in_rot && interleaved) ? (2 * pair)
                                       : (in_rot ? pair : (spec.rope.rotary_dim + 2 * (pair - half_r)));
                        const int i1 = (in_rot && interleaved) ? (2 * pair + 1)
                                       : (in_rot ? (pair + half_r) : (i0 + 1));
                        const double w0 = unit_offset ? (1.0 + nw_f64[l][i0]) : nw_f64[l][i0];
                        const double w1 = unit_offset ? (1.0 + nw_f64[l][i1]) : nw_f64[l][i1];
                        const double n0 = k_raw[i0] * inv * w0;
                        const double n1 = k_raw[i1] * inv * w1;
                        if (in_rot) {
                            const double freq =
                                std::exp(-log_theta * (2.0 * pair / static_cast<double>(spec.rope.rotary_dim)));
                            const double ang = static_cast<double>(pos) * freq;
                            const double cs = std::cos(ang), sn = std::sin(ang);
                            k_head[i0] = n0 * cs - n1 * sn;
                            k_head[i1] = n1 * cs + n0 * sn;
                        } else {
                            k_head[i0] = n0;
                            k_head[i1] = n1;
                        }
                    }
                    const auto* k_got =
                        k_base + (static_cast<std::size_t>(hd) * pcap + slot) * head_dim;
                    const auto* v_got =
                        v_base + (static_cast<std::size_t>(hd) * pcap + slot) * head_dim;
                    double ek = 0.0, rk = 0.0, ev = 0.0, rv = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        const double kg = bf16_bits_to_float(k_got[d]);
                        const double vg = store_v_f16 ? fp16_bits_to_float(v_got[d])
                                                      : bf16_bits_to_float(v_got[d]);
                        const double vr =
                            v_proj[static_cast<std::size_t>(tok) * kv_rows + hd * head_dim + d];
                        ek += (kg - k_head[d]) * (kg - k_head[d]);
                        rk += k_head[d] * k_head[d];
                        ev += (vg - vr) * (vg - vr);
                        rv += vr * vr;
                    }
                    max_rel_k = std::max(max_rel_k, std::sqrt(ek / std::max(rk, 1e-12)));
                    max_rel_v = std::max(max_rel_v, std::sqrt(ev / std::max(rv, 1e-12)));
                }
            }
            CHECK(max_rel_k < 2e-2);
            CHECK(max_rel_v < 2e-2);
        }
    };

    // BT=16 Batched (jagged counts + pos=-1), head_dim=128
    run_case(256, 2, 128, 40, false, false, false, true);
    // BT=32 Ragged, head_dim=256 (max head_dim!), interleaved, BF16 V
    run_case(256, 2, 256, 96, true, false, true, false);
    // BT=64 Ragged, head_dim=128, unit_offset=true, F16 V
    run_case(256, 2, 128, 320, true, true, false, true);
    // Small-T SIMT GEMV (T=2, T=4) + Split-K MMA (T=16, T=64) + Large-T 64x128 MMA (T=256)
    run_case(512, 4, 128, 2, true, false, false, true);
    run_case(512, 4, 128, 4, false, true, false, true);
    run_case(512, 4, 128, 16, true, false, false, true);
    run_case(512, 4, 128, 24, true, false, false, true);
    run_case(512, 4, 128, 64, true, false, true, false);
    run_case(512, 4, 128, 98, true, true, false, true);
    run_case(512, 4, 128, 256, true, false, false, true);
    run_case(128, 2, 128, 514, true, false, false, false);

    // 5-layer homogeneous multi-layer batching (matches production DFlash 5L) across BF16/Q8/FP8
    for (QType qt : qtypes) {
        const int hidden = 512, hkv = 4, head_dim = 128, kv_rows = hkv * head_dim;
        const int num_layers = 5, total_tokens = 16, cap = 64, pcap = 64;
        const std::size_t plane_bytes = static_cast<std::size_t>(head_dim) * pcap * hkv * 2ULL;
        const std::size_t layer_str   = align_up(plane_bytes, 256);
        const std::size_t k_base_off  = 0;
        const std::size_t v_base_off  = layer_str * num_layers;
        const std::size_t img_bytes   = v_base_off + layer_str * num_layers;
        CanaryDeviceBuffer arena(dev0, img_bytes);
        const std::int64_t zero_off = 0;
        DeviceBuffer d_offs(dev0, 8);
        h2d_sync(d_offs.data(), &zero_off, 8);
        StateImageBatchView state{arena.span(), Tensor(d_offs.span(), DType::I64, {1}),
                                  Tensor(d_offs.span(), DType::I64, {1}), img_bytes, 1};
        StateFieldSlice kf{k_base_off, layer_str, plane_bytes, DType::BF16, num_layers};
        StateFieldSlice vf{v_base_off, layer_str, plane_bytes, DType::FP16, num_layers};
        std::vector<TestWeightBundle> wk_b, wv_b;
        std::vector<DeviceBuffer> nw_bufs;
        std::vector<std::vector<double>> nw_f64(num_layers);
        std::vector<KvMaterializeLayer> layers(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            wk_b.push_back(make_test_weight(dev, qt, kv_rows, hidden, 33000ULL + l * 10, 0.2F));
            wv_b.push_back(make_test_weight(dev, qt, kv_rows, hidden, 33005ULL + l * 10, 0.2F));
            auto h_nw = make_host_bf16(head_dim, 33100ULL + l, 0.5F);
            nw_f64[l].resize(head_dim);
            for (int i = 0; i < head_dim; ++i) nw_f64[l][i] = bf16_bits_to_float(h_nw[i]);
            nw_bufs.emplace_back(dev0, static_cast<std::size_t>(head_dim) * 2);
            h2d_sync(nw_bufs.back().data(), h_nw.data(), head_dim * 2);
            layers[l] = {wk_b.back().weight, wv_b.back().weight,
                         Tensor(nw_bufs.back().span(), DType::BF16, {head_dim}), state, kf, vf,
                         static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(cap),
                         static_cast<std::uint32_t>(pcap)};
        }
        KvMaterializeSpec spec{};
        spec.hidden_size = hidden; spec.head_dim = head_dim; spec.kv_heads = hkv;
        spec.epsilon = 1e-6F; spec.rope.theta = 100000.0F; spec.rope.rotary_dim = 128;
        spec.store_v_as_f16 = true;
        auto h_ctx = make_host_bf16(hidden * total_tokens, 34001ULL, 0.7F);
        std::vector<std::int32_t> h_cu = {0, total_tokens}, h_pos(total_tokens);
        for (int t = 0; t < total_tokens; ++t) h_pos[t] = t + 3;
        DeviceBuffer d_ctx(dev0, h_ctx.size() * 2), d_cu(dev0, 8), d_pos(dev0, total_tokens * 4);
        h2d_sync(d_ctx.data(), h_ctx.data(), h_ctx.size() * 2);
        h2d_sync(d_cu.data(), h_cu.data(), 8);
        h2d_sync(d_pos.data(), h_pos.data(), total_tokens * 4);
        Tensor t_ctx(d_ctx.span(), DType::BF16, {hidden, total_tokens});
        RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}), {},
                           Tensor(d_pos.span(), DType::I32, {total_tokens}), 1, total_tokens,
                           total_tokens};
        DeviceBuffer d_ws(dev0, context_kv_materialize_workspace_capacity_bytes(spec, total_tokens, num_layers));
        WorkspaceArena ws(d_ws.span());
        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            context_kv_materialize(t_ctx, rb, layers, spec, ws, exec);
        });
        CHECK(arena.verify_guards());
        // Verify layer 0 & layer 4 V against FP64 reference
        std::vector<std::uint8_t> ha(arena.payload_bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), arena.span().data, ha.size(), cudaMemcpyDeviceToHost));
        std::vector<std::int32_t> all_rows(kv_rows);
        for (int r = 0; r < kv_rows; ++r) all_rows[r] = r;
        for (int l : {0, 4}) {
            std::vector<double> v_proj;
            reference_linear_f64(wv_b[l].host_view, h_ctx.data(), total_tokens, nullptr, nullptr,
                                 all_rows, v_proj);
            const auto* v_base = reinterpret_cast<const std::uint16_t*>(
                ha.data() + v_base_off + static_cast<std::size_t>(l) * layer_str);
            double ev = 0.0, rv = 0.0;
            for (int tok = 0; tok < total_tokens; ++tok) {
                const int slot = h_pos[tok] % cap;
                for (int hd = 0; hd < hkv; ++hd) {
                    const auto* vg = v_base + (static_cast<std::size_t>(hd) * pcap + slot) * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        const double g = fp16_bits_to_float(vg[d]);
                        const double r = v_proj[static_cast<std::size_t>(tok) * kv_rows + hd * head_dim + d];
                        ev += (g - r) * (g - r);
                        rv += r * r;
                    }
                }
            }
            CHECK(std::sqrt(ev / std::max(rv, 1e-12)) < 2e-2);
        }
        // Also verify 0-byte WorkspaceArena fallback still works cleanly!
        WorkspaceArena empty_ws{};
        context_kv_materialize(t_ctx, rb, std::span<const KvMaterializeLayer>(layers.data(), 1),
                               spec, empty_ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(arena.verify_guards());
    }
}

TEST_CASE("rope: D=512 Hq=64 rotary_offset=448 R=64 inverse and pos=1048575 exact accuracy") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    const int id    = dev.device_id();
    constexpr int D = 512, Hq = 64, R = 64, Off = 448;

    const auto freq = make_host_f32(R / 2, 1201, 0.7F);
    DeviceBuffer df(id, static_cast<std::size_t>(R / 2) * 4);
    h2d_sync(df.data(), freq.data(), df.size());
    Tensor tf(df.span(), DType::FP32, {R / 2});

    for (int T : {1, 6, 16, 64, 256}) {
        std::vector<int> pos(T);
        for (int t = 0; t < T; ++t) { pos[t] = 1048575 - t * 97; }
        DeviceBuffer dp(id, static_cast<std::size_t>(T) * 4);
        h2d_sync(dp.data(), pos.data(), dp.size());
        Tensor tp(dp.span(), DType::I32, {T});

        auto init_q = make_host_bf16(static_cast<std::size_t>(T) * Hq * D, 1300 + T, 0.7F);
        // Poison untouched [0..447] with quiet NaN sentinel on head 0 to prove zero touch!
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < Off; ++d) {
                init_q[(static_cast<std::size_t>(t) * Hq) * D + d] = 0x7f81U;
            }
        }
        DeviceBuffer dq(id, init_q.size() * 2);
        Tensor q(dq.span(), DType::BF16, {D, Hq, T});

        for (auto layout : {RopeLayout::Interleaved, RopeLayout::SplitHalf}) {
            for (bool inverse : {false, true}) {
                for (bool custom_freq : {false, true}) {
                    INFO("T=" << T << " layout=" << int(layout) << " inv=" << inverse
                              << " custom=" << custom_freq);
                    RopeSpec spec{};
                    spec.rotary_dim    = R;
                    spec.rotary_offset = Off;
                    spec.theta         = 1000000.0F;
                    spec.layout        = layout;
                    spec.inverse       = inverse;
                    spec.inv_freq      = custom_freq ? &tf : nullptr;

                    h2d_sync(q.data, init_q.data(), init_q.size() * 2);
                    rope(tp, spec, q, exec);
                    dev.synchronize();

                    std::vector<std::uint16_t> got(init_q.size());
                    CUDA_CHECK(cudaMemcpy(got.data(), q.data, got.size() * 2,
                                          cudaMemcpyDeviceToHost));
                    std::vector<double> ref;
                    reference_rope_f64(init_q, pos, 1, D, Hq, T, spec,
                                       custom_freq ? &freq : nullptr, ref);

                    double max_abs = 0.0;
                    for (std::size_t i = 0; i < init_q.size(); ++i) {
                        const int col = static_cast<int>(i % D);
                        if (col < Off || col >= Off + R) {
                            REQUIRE(got[i] == init_q[i]);
                        } else {
                            const double err = std::abs(bf16_bits_to_float(got[i]) - ref[i]);
                            max_abs          = std::max(max_abs, err);
                            REQUIRE(err <= 0.003907 * std::abs(ref[i]) + 5.0e-6);
                        }
                    }
                    CHECK(max_abs < 0.004);
                }
            }
        }
    }
}

TEST_CASE("kv_cache_append: >4GiB 64-bit PageOffset256 arena offsets") {
    DeviceContext dev(0);
    const int dev0   = dev.device_id();
    const auto exec  = dev.compute_view();
    constexpr std::size_t kBaseOff = (1ULL << 32) + (1ULL << 31) + (16ULL << 20); // > 6 GiB

    for (const auto q : {context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::None}) {
        const int d = 128, hkv = 2, num_layers = 2, layer_idx = 1;
        const std::uint32_t bt = 16, max_pages = 2;
        const std::vector<std::int32_t> h_cu = {0, 3, 5};
        const std::vector<std::int32_t> h_row = {0, 1};
        const std::vector<std::int32_t> h_pos = {2, 17, 30, 5, 22};
        const int num_seqs = 2, total_tokens = 5;

        auto h_k = make_host_bf16(static_cast<std::size_t>(d) * hkv * total_tokens, 9101ULL, 1.0F);
        auto h_v = make_host_bf16(static_cast<std::size_t>(d) * hkv * total_tokens, 9202ULL, 1.0F);
        DeviceBuffer dk(dev0, h_k.size() * 2), dv(dev0, h_v.size() * 2);
        DeviceBuffer dcu(dev0, h_cu.size() * 4), drow(dev0, h_row.size() * 4),
            dpos(dev0, h_pos.size() * 4);
        h2d_sync(dk.data(), h_k.data(), h_k.size() * 2);
        h2d_sync(dv.data(), h_v.data(), h_v.size() * 2);
        h2d_sync(dcu.data(), h_cu.data(), h_cu.size() * 4);
        h2d_sync(drow.data(), h_row.data(), h_row.size() * 4);
        h2d_sync(dpos.data(), h_pos.data(), h_pos.size() * 4);
        Tensor tk(dk.span(), DType::BF16, {d, hkv, total_tokens});
        Tensor tv(dv.span(), DType::BF16, {d, hkv, total_tokens});
        RaggedBatchView rb{Tensor(dcu.span(), DType::I32, {num_seqs + 1}),
                           Tensor(drow.span(), DType::I32, {num_seqs}),
                           Tensor(dpos.span(), DType::I32, {total_tokens}), num_seqs, total_tokens,
                           3};

        DeviceBuffer dpt(dev0, static_cast<std::size_t>(num_seqs) * max_pages * 4);
        Tensor tpt(dpt.span(), DType::I32, {static_cast<std::int32_t>(max_pages), num_seqs});
        const auto dummy = make_kv_track_layout({}, tpt, context::TrackResidency::DeviceResident,
                                                num_layers, bt, max_pages, d, hkv, q, q, 0, 0, 1);
        const std::size_t page_bytes = dummy.record_bytes;
        const std::size_t total_pages = static_cast<std::size_t>(num_seqs) * max_pages;
        DeviceBuffer big_arena(dev0, kBaseOff + total_pages * page_bytes);
        CUDA_CHECK(cudaMemset(big_arena.span().data + kBaseOff, 0xA5, total_pages * page_bytes));

        std::vector<std::uint32_t> hpt(total_pages);
        for (std::size_t i = 0; i < total_pages; ++i) {
            const std::uint64_t off = kBaseOff + (total_pages - 1U - i) * page_bytes;
            hpt[i] = context::PageOffset256::from_bytes_checked(off).raw;
        }
        h2d_sync(dpt.data(), hpt.data(), hpt.size() * 4);

        auto tr = make_kv_track_layout(big_arena.span(), tpt,
                                       context::TrackResidency::DeviceResident, num_layers, bt,
                                       max_pages, d, hkv, q, q, 0, 0, 1);
        kv_cache_append(tk, tv, tr, layer_idx, rb, exec, {});
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint8_t> tail(total_pages * page_bytes);
        CUDA_CHECK(cudaMemcpy(tail.data(), big_arena.span().data + kBaseOff, tail.size(),
                              cudaMemcpyDeviceToHost));

        const std::uint32_t ks = q != context::KvQuantFormat::None ? 2U : UINT32_MAX;
        const std::uint32_t vs = q != context::KvQuantFormat::None ? 3U : UINT32_MAX;
        const double tol       = q != context::KvQuantFormat::None ? 0.08 : 1e-3;
        for (int s = 0; s < num_seqs; ++s) {
            for (int tok = h_cu[s]; tok < h_cu[s + 1]; ++tok) {
                const int pos            = h_pos[tok];
                const std::uint32_t page = static_cast<std::uint32_t>(pos) / bt;
                const std::uint32_t tip  = static_cast<std::uint32_t>(pos) % bt;
                const std::uint64_t off =
                    context::PageOffset256{hpt[static_cast<std::size_t>(h_row[s]) * max_pages + page]}.bytes() -
                    kBaseOff;
                for (int hd = 0; hd < hkv; ++hd) {
                    std::vector<double> dk_f64, dv_f64;
                    decode_paged_slot_f64(tail.data() + off, tr, 0, ks, layer_idx, d, hd, tip,
                                          false, false, dk_f64);
                    decode_paged_slot_f64(tail.data() + off, tr, 1, vs, layer_idx, d, hd, tip,
                                          q == context::KvQuantFormat::None, false, dv_f64);
                    double ek = 0.0, rk = 0.0, ev = 0.0, rv = 0.0;
                    const std::size_t sb = (static_cast<std::size_t>(tok) * hkv + hd) * d;
                    for (int i = 0; i < d; ++i) {
                        const double kr = bf16_bits_to_float(h_k[sb + i]);
                        const double vr = bf16_bits_to_float(h_v[sb + i]);
                        ek += (dk_f64[i] - kr) * (dk_f64[i] - kr);
                        rk += kr * kr;
                        ev += (dv_f64[i] - vr) * (dv_f64[i] - vr);
                        rv += vr * vr;
                    }
                    CHECK(std::sqrt(ek / std::max(rk, 1e-12)) < tol);
                    CHECK(std::sqrt(ev / std::max(rv, 1e-12)) < tol);
                }
            }
        }
    }
}
