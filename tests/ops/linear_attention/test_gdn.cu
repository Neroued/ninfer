#include "cuda_bridge.h"
#include <cuda_bf16.h>
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "../common/poison_arena.cuh"
#include "test_helpers.cuh"

#include <cmath>
#include <doctest.h>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::la_test;

namespace {

std::vector<float> make_gdn_g(std::size_t n, std::uint64_t seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = uniform_f32(i, seed, -0.35F, -0.02F); }
    return v;
}

std::vector<float> make_gdn_beta(std::size_t n, std::uint64_t seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = uniform_f32(i, seed, 0.05F, 0.65F); }
    return v;
}

__global__ void pdl_delayed_copy_bf16_kernel(const std::uint16_t* src, std::uint16_t* dst,
                                             std::size_t count) {
    if (threadIdx.x == 0) {
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
    const unsigned long long start = clock64();
    while (clock64() - start < 8000ULL) {}
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

} // namespace

TEST_SUITE("ops_linear_attention_gdn") {

TEST_CASE("GDN direct: recurrent & L2-windowed chunked (FP32 & BF16 state, alias/CoW/zero-init, arbitrary geometry)") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct Case {
        LinearAttentionGeometry g;
        std::int32_t T;
        DType st_dtype;
        int init_mode; // 0=CoW, 1=alias, 2=zero-init
        bool norm_qk;
    };
    const std::vector<Case> cases = {
        {{128, 128, 1, 2}, 1, DType::FP32, 0, true},
        {{128, 128, 1, 2}, 5, DType::BF16, 1, true},
        {{128, 128, 4, 12}, 15, DType::FP32, 2, false},
        {{128, 128, 2, 6}, 16, DType::FP32, 0, true},
        {{128, 128, 2, 6}, 37, DType::BF16, 1, true},
        {{128, 128, 4, 8}, 130, DType::FP32, 2, false},
        // Long multi-window BF16 test (exercises L2 windowing + FP32 carry slot!)
        {{128, 128, 8, 24}, 2048, DType::BF16, 0, true},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        CAPTURE(tc.T);
        CAPTURE(tc.g.value_heads);

        const auto hq   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.qk_heads * tc.T, 1000 + ci, 0.6F);
        const auto hk   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.qk_heads * tc.T, 2000 + ci, 0.6F);
        const auto hv   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.value_heads * tc.T, 3000 + ci, 0.6F);
        const auto hg   = make_gdn_g(static_cast<std::size_t>(tc.g.value_heads) * tc.T, 4000 + ci);
        const auto hb   = make_gdn_beta(static_cast<std::size_t>(tc.g.value_heads) * tc.T, 5000 + ci);

        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * tc.g.value_heads;
        std::vector<float> hsi_f32;
        std::vector<std::uint16_t> hsi_bf16;
        std::vector<double> si_f64;
        if (tc.init_mode != 2) {
            if (tc.st_dtype == DType::FP32) {
                hsi_f32 = make_host_f32(st_n, 6000 + ci, 0.3F);
                si_f64  = f32_to_f64_vec(hsi_f32);
            } else {
                hsi_bf16 = make_host_bf16(st_n, 6000 + ci, 0.3F);
                si_f64   = bf16_to_f64_vec(hsi_bf16);
            }
        }

        const float scale = 1.0F / std::sqrt(128.0F);
        std::vector<double> ref_so, ref_out;
        common::reference_gdn_sequence_f64(hq, hk, hv, hg, hb, tc.g, tc.T, scale, tc.norm_qk,
                                           tc.st_dtype, si_f64, ref_so, ref_out);

        auto dq = upload_bf16(dev, {128, tc.g.qk_heads, tc.T}, hq);
        auto dk = upload_bf16(dev, {128, tc.g.qk_heads, tc.T}, hk);
        auto dv = upload_bf16(dev, {128, tc.g.value_heads, tc.T}, hv);
        auto dg = upload_f32(dev, {tc.g.value_heads, tc.T}, hg);
        auto db = upload_f32(dev, {tc.g.value_heads, tc.T}, hb);

        OwnedTensor dsi = (tc.init_mode == 2)
                              ? OwnedTensor{DeviceBuffer(0, 16), Tensor{}}
                              : (tc.st_dtype == DType::FP32
                                     ? upload_f32(dev, {128, 128, tc.g.value_heads}, hsi_f32)
                                     : upload_bf16(dev, {128, 128, tc.g.value_heads}, hsi_bf16));
        auto dso        = (tc.init_mode == 1) ? OwnedTensor{DeviceBuffer(0, 16), dsi.tensor}
                                              : alloc_tensor(dev, tc.st_dtype, {128, 128, tc.g.value_heads});
        Tensor& so_arg  = (tc.init_mode == 1) ? dsi.tensor : dso.tensor;

        const std::size_t ws_bytes = gdn_workspace_capacity_bytes(tc.g, 1, tc.T, tc.st_dtype);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());

        CanaryDeviceBuffer out_c(dev.device_id(),
                                 static_cast<std::size_t>(128) * tc.g.value_heads * tc.T *
                                     sizeof(std::uint16_t));
        test_poison::poison_bf16_qnan(out_c.span(), cuda_stream_of(exec));
        Tensor dout(out_c.span(), DType::BF16, {128, tc.g.value_heads, tc.T});

        gated_delta_net(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, tc.g, dsi.tensor,
                        so_arg, ws, dout, exec, GdnOptions{.scale = 0.0F, .normalize_qk = tc.norm_qk});
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(out_c.verify_guards());

        auto got_out = download_vec<std::uint16_t>(dout.data, ref_out.size());
        auto o_stats = compare_bf16_vs_f64(got_out, ref_out);
        const double o_tol = tc.T >= 16 ? 2.0e-2 : 6.0e-3;
        CHECK(o_stats.rel_l2 < o_tol);

        if (tc.st_dtype == DType::FP32) {
            auto got_so  = download_vec<float>(so_arg.data, st_n);
            auto s_stats = compare_f32_vs_f64(got_so, ref_so);
            CHECK(s_stats.rel_l2 < (tc.T >= 16 ? 2.0e-2 : 1.0e-3));
        } else {
            auto got_so  = download_vec<std::uint16_t>(so_arg.data, st_n);
            auto s_stats = compare_bf16_vs_f64(got_so, ref_so);
            CHECK(s_stats.rel_l2 < (tc.T >= 16 ? 2.5e-2 : 8.0e-3));
        }
    }
}

TEST_CASE("GDN batched L3 StateImage: decode & verify, FP32/BF16, CoW/alias/zero-init, graph replay") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    for (const auto& [st_dt, W, valid, masked] : masked_batches()) {
        INFO("masked=" << masked << " W=" << W << " valid[1]=" << valid[1] << " BF16=" << (st_dt == DType::BF16));
        const LinearAttentionGeometry g{128, 128, 4, 12};
        const int B = static_cast<int>(valid.size());
        const std::vector<std::int32_t> src_s = {-1, 1, -1, 3};
        const std::vector<std::int32_t> dst_s = {0, 1, 2, 4};
        auto arena = make_state_arena(dev, 5, 2, 0, g, st_dt, src_s, dst_s);
        const auto init_f64 = seed_recurrent_sources(arena, 1, src_s, 7000, 0.3F);
        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * g.value_heads;

        auto hq = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * W * B, 7100, 0.6F);
        auto hk = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * W * B, 7200, 0.6F);
        auto hv = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * W * B, 7300, 0.6F);
        auto hg = make_gdn_g(static_cast<std::size_t>(g.value_heads) * W * B, 7400);
        auto hb = make_gdn_beta(static_cast<std::size_t>(g.value_heads) * W * B, 7500);

        poison_padding(hq, W, valid);
        poison_padding(hk, W, valid);
        poison_padding(hv, W, valid);
        poison_padding(hg, W, valid);
        poison_padding(hb, W, valid);

        auto dq   = upload_bf16(dev, {128, g.qk_heads, W, B}, hq);
        auto dk   = upload_bf16(dev, {128, g.qk_heads, W, B}, hk);
        auto dv   = upload_bf16(dev, {128, g.value_heads, W, B}, hv);
        auto dg   = upload_f32(dev, {g.value_heads, W, B}, hg);
        auto db   = upload_f32(dev, {g.value_heads, W, B}, hb);
        auto dval = masked ? upload_i32(dev, {B}, valid) : OwnedTensor{};
        auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, W, B});

        DeviceBuffer ws_buf(dev.device_id(), 256);
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());
        auto view = arena.rec_view(1, B);

        const auto layout = plan_linear_replay_records(
            {LinearReplayKind::Gdn, 1, B, W, 0, g, true});
        DeviceBuffer backing(dev.device_id(), layout.total_bytes);
        test_poison::poison_u8_ff(backing, cuda_stream_of(exec));
        auto records = bind_linear_replay_records(backing.span(), layout);
        auto record_out = alloc_tensor(dev, DType::BF16, {128, g.value_heads, W, B});
        const auto before = download_vec<std::byte>(arena.arena.data(), arena.arena.size());
        gated_delta_net_replay_record(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor,
                                      dval.tensor, g, view, records.layer(0, B).recurrence,
                                      record_out.tensor, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(download_vec<std::byte>(arena.arena.data(), arena.arena.size()) == before);
        const auto recorded = download_vec<std::uint16_t>(record_out.tensor.data, hv.size());

        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            gated_delta_net(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dval.tensor, g,
                            view, ws, dout.tensor, exec);
        });

        // An inactive row with a real destination must leave the whole image untouched.
        if (valid[0] == 0) {
            const auto inactive = download_vec<std::byte>(arena.arena.data(), arena.image_bytes);
            CHECK(std::equal(inactive.begin(), inactive.end(), before.begin()));
        }

        auto got_out = download_vec<std::uint16_t>(dout.tensor.data, hv.size());
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int b = 0; b < B; ++b) {
            const int vlen = valid[b];
            const std::size_t qk_b = static_cast<std::size_t>(b) * W * g.qk_heads * 128;
            const std::size_t v_b  = static_cast<std::size_t>(b) * W * g.value_heads * 128;
            const std::size_t g_b  = static_cast<std::size_t>(b) * W * g.value_heads;
            if (vlen > 0) {
                std::vector<double> empty_si;
                std::span<const double> si =
                    src_s[b] < 0 ? std::span<const double>(empty_si)
                                 : std::span<const double>(init_f64[src_s[b]]);
                std::vector<double> ref_so, ref_o;
                common::reference_gdn_sequence_f64(
                    std::span<const std::uint16_t>(hq.data() + qk_b,
                                                   static_cast<std::size_t>(vlen) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(hk.data() + qk_b,
                                                   static_cast<std::size_t>(vlen) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(hv.data() + v_b,
                                                   static_cast<std::size_t>(vlen) * g.value_heads * 128),
                    std::span<const float>(hg.data() + g_b, static_cast<std::size_t>(vlen) * g.value_heads),
                    std::span<const float>(hb.data() + g_b, static_cast<std::size_t>(vlen) * g.value_heads),
                    g, vlen, scale, true, st_dt, si, ref_so, ref_o);
                std::vector<std::uint16_t> got_b(
                    got_out.begin() + v_b,
                    got_out.begin() + v_b + static_cast<std::size_t>(vlen) * g.value_heads * 128);
                CHECK(compare_bf16_vs_f64(got_b, ref_o).rel_l2 < 6.0e-3);
                const std::vector<std::uint16_t> record_b(recorded.begin() + v_b,
                                                          recorded.begin() + v_b + got_b.size());
                CHECK(compare_bf16_vs_f64(record_b, ref_o).rel_l2 < 6.0e-3);
                if (st_dt == DType::FP32) {
                    auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[b], 1), st_n);
                    CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < 1.0e-3);
                } else {
                    auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[b], 1), st_n);
                    CHECK(compare_bf16_vs_f64(gs, ref_so).rel_l2 < 8.0e-3);
                }
            }
            for (int t = vlen; t < W; ++t) {
                for (int e = 0; e < g.value_heads * 128; ++e) {
                    const auto idx = v_b + static_cast<std::size_t>(t) * g.value_heads * 128 + e;
                    CHECK(got_out[idx] == 0x0000U);
                    CHECK(recorded[idx] == 0x0000U);
                }
            }
        }
    }
}

TEST_CASE("GDN pure-Device ragged: zero-ws short, mixed empty + short + multi-window BF16/FP32, dynamic graph") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    const LinearAttentionGeometry g{128, 128, 4, 12};
    // 1. Pure-short zero-workspace ragged (total_tokens = 4 < 16)
    {
        const std::vector<std::int32_t> cu = {0, 1, 2, 3, 4};
        auto arena = make_state_arena(dev, 4, 1, 0, g, DType::BF16, {0, 1, -1, 3}, {0, 1, 2, 3});
        const auto hq = make_host_bf16(128 * g.qk_heads * 4, 8001, 0.5F);
        const auto hk = make_host_bf16(128 * g.qk_heads * 4, 8002, 0.5F);
        const auto hv = make_host_bf16(128 * g.value_heads * 4, 8003, 0.5F);
        const auto hg = make_gdn_g(g.value_heads * 4, 8004);
        const auto hb = make_gdn_beta(g.value_heads * 4, 8005);
        auto dq = upload_bf16(dev, {128, g.qk_heads, 4}, hq);
        auto dk = upload_bf16(dev, {128, g.qk_heads, 4}, hk);
        auto dv = upload_bf16(dev, {128, g.value_heads, 4}, hv);
        auto dg = upload_f32(dev, {g.value_heads, 4}, hg);
        auto db = upload_f32(dev, {g.value_heads, 4}, hb);
        auto dcu = upload_i32(dev, {5}, cu);
        auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, 4});
        CHECK(gdn_ragged_workspace_capacity_bytes(g, 1, 4, 1, 4, DType::BF16) == 0);
        WorkspaceArena empty_ws{};
        RaggedBatchView rb{.cu_seqlens = dcu.tensor, .table_rows = {}, .positions = {}, .num_seqs = 4, .total_tokens = 4, .max_seqlen = 1};
        gated_delta_net(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, rb, g,
                        arena.rec_view(0, 4), empty_ws, dout.tensor, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    // 2. Mixed empty + short + multi-window long segments (BF16 ping-pong carry + FP32)
    for (DType st_dt : {DType::FP32, DType::BF16}) {
        const std::vector<std::int32_t> lens = {0, 1, 5, 16, 37, 0, 1600, 65};
        const std::int32_t S                 = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(S + 1, 0);
        for (int s = 0; s < S; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t N = cu.back();

        const std::vector<std::int32_t> src_s = {0, 1, -1, 3, 4, -1, -1, 7};
        const std::vector<std::int32_t> dst_s = {8, 1, 9, 10, 4, 11, 6, 12};
        auto arena = make_state_arena(dev, 13, 1, 0, g, st_dt, src_s, dst_s);

        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * g.value_heads;
        const auto init_f64 = seed_recurrent_sources(arena, 0, src_s, 8100, 0.25F);
        const auto hq = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * N, 8200, 0.6F);
        const auto hk = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * N, 8300, 0.6F);
        const auto hv = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * N, 8400, 0.6F);
        const auto hg = make_gdn_g(static_cast<std::size_t>(g.value_heads) * N, 8500);
        const auto hb = make_gdn_beta(static_cast<std::size_t>(g.value_heads) * N, 8600);

        auto dq  = upload_bf16(dev, {128, g.qk_heads, N}, hq);
        auto dk  = upload_bf16(dev, {128, g.qk_heads, N}, hk);
        auto dv  = upload_bf16(dev, {128, g.value_heads, N}, hv);
        auto dg  = upload_f32(dev, {g.value_heads, N}, hg);
        auto db  = upload_f32(dev, {g.value_heads, N}, hb);
        auto dcu = upload_i32(dev, {S + 1}, cu);
        auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, N});

        const std::size_t ws_bytes = gdn_ragged_workspace_capacity_bytes(g, 1, N, 1, S, st_dt);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());
        RaggedBatchView rb{.cu_seqlens = dcu.tensor, .table_rows = {}, .positions = {}, .num_seqs = S, .total_tokens = N, .max_seqlen = 1600};

        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            ws.reset();
            gated_delta_net(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, rb, g,
                            arena.rec_view(0, S), ws, dout.tensor, exec);
        });

        auto got_out = download_vec<std::uint16_t>(dout.tensor.data, hv.size());
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int s = 0; s < S; ++s) {
            if (lens[s] == 0) {
                // Empty segments transfer the history unchanged, including cold-start zeros.
                const auto bytes = arena.rec_field.per_layer_bytes;
                const auto expected = src_s[s] < 0 ? std::vector<std::byte>(bytes)
                    : download_vec<std::byte>(arena.slot_rec_ptr(src_s[s], 0), bytes);
                CHECK(download_vec<std::byte>(arena.slot_rec_ptr(dst_s[s], 0), bytes) == expected);
                continue;
            }
            std::vector<double> empty_si;
            std::span<const double> si =
                src_s[s] < 0 ? std::span<const double>(empty_si)
                             : std::span<const double>(init_f64[src_s[s]]);
            std::vector<double> ref_so, ref_o;
            common::reference_gdn_sequence_f64(
                std::span<const std::uint16_t>(hq.data() + static_cast<std::size_t>(cu[s]) * g.qk_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.qk_heads * 128),
                std::span<const std::uint16_t>(hk.data() + static_cast<std::size_t>(cu[s]) * g.qk_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.qk_heads * 128),
                std::span<const std::uint16_t>(hv.data() + static_cast<std::size_t>(cu[s]) * g.value_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.value_heads * 128),
                std::span<const float>(hg.data() + static_cast<std::size_t>(cu[s]) * g.value_heads,
                                       static_cast<std::size_t>(lens[s]) * g.value_heads),
                std::span<const float>(hb.data() + static_cast<std::size_t>(cu[s]) * g.value_heads,
                                       static_cast<std::size_t>(lens[s]) * g.value_heads),
                g, lens[s], scale, true, st_dt, si, ref_so, ref_o);

            std::vector<std::uint16_t> got_seg(
                got_out.begin() + static_cast<std::size_t>(cu[s]) * g.value_heads * 128,
                got_out.begin() + static_cast<std::size_t>(cu[s + 1]) * g.value_heads * 128);
            CHECK(compare_bf16_vs_f64(got_seg, ref_o).rel_l2 < (lens[s] >= 16 ? 2.0e-2 : 6.0e-3));
            if (st_dt == DType::FP32) {
                auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[s], 0), st_n);
                CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < (lens[s] >= 16 ? 2.0e-2 : 1.0e-3));
            } else {
                auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[s], 0), st_n);
                CHECK(compare_bf16_vs_f64(gs, ref_so).rel_l2 < (lens[s] >= 16 ? 2.5e-2 : 8.0e-3));
            }
        }
    }
}

TEST_CASE("GDN ReplaySSM: multi-layer record + device/host fold, conv tail3, extreme decay, commit>16, norm_qk false") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct ReplayCfg {
        DType st_dt;
        std::int32_t W;
        std::int32_t conv_c;
        bool norm_qk;
        bool host_fold;
        bool extreme_decay;
    };
    const std::vector<ReplayCfg> cfgs = {
        {DType::FP32, 6, 256, true, false, false},
        {DType::BF16, 6, 256, true, true, false},
        {DType::FP32, 8, 0, false, false, true},  // recurrent-only + normalize_qk=false + g=-100 fallback!
        {DType::FP32, 20, 128, true, false, false}, // commit > 16 multi-tile fold!
    };

    for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& cfg = cfgs[ci];
        CAPTURE(ci);
        const std::int32_t L = 3, B = 4, cap = 6, row_begin = 1;
        const LinearAttentionGeometry g{128, 128, 2, 6};
        const std::vector<std::int32_t> valid = {cfg.W, cfg.W - 1, cfg.W, cfg.W};
        const std::vector<std::int32_t> commit = {
            0, 1, cfg.W >= 20 ? 19 : (cfg.W - 1), cfg.W >= 20 ? 17 : 3};
        const std::vector<std::int32_t> src_s = {0, 1, -1, 3};
        const std::vector<std::int32_t> dst_s = {4, 1, 5, 6};

        auto arena = make_state_arena(dev, 8, L, cfg.conv_c, g, cfg.st_dt, src_s, dst_s);
        test_poison::poison_u8_ff(arena.arena);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * g.value_heads;

        LinearReplayRecordSpec spec{
            .kind            = LinearReplayKind::Gdn,
            .layers          = L,
            .record_capacity = cap,
            .width           = cfg.W,
            .conv_channels   = cfg.conv_c,
            .geometry        = g,
            .normalize_qk    = cfg.norm_qk,
        };
        const auto layout = plan_linear_replay_records(spec);
        DeviceBuffer rec_buf(dev.device_id(), layout.total_bytes);
        test_poison::poison_u8_ff(rec_buf, cuda_stream_of(exec));
        auto rec_view = bind_linear_replay_records(rec_buf.span(), layout);

        // Prepare per-layer inputs & initial states
        std::vector<std::vector<std::vector<double>>> init_rec(L, std::vector<std::vector<double>>(8));
        std::vector<std::vector<std::vector<std::uint16_t>>> init_conv(L, std::vector<std::vector<std::uint16_t>>(8));
        std::vector<std::vector<std::uint16_t>> l_hq(L), l_hk(L), l_hv(L), l_hx(L);
        std::vector<std::vector<float>> l_hg(L), l_hb(L);
        const auto dvalid = upload_i32(dev, {B}, valid);
        const auto dconv_w = upload_bf16(dev, {std::max(1, cfg.conv_c), 4},
                                         make_host_bf16(static_cast<std::size_t>(std::max(1, cfg.conv_c)) * 4, 9000, 0.3F));

        for (int l = 0; l < L; ++l) {
            for (int s : src_s) {
                if (s < 0) { continue; }
                if (cfg.st_dt == DType::FP32) {
                    auto hs = make_host_f32(st_n, 9100 + ci * 100 + l * 10 + s, 0.25F);
                    init_rec[l][s] = f32_to_f64_vec(hs);
                    h2d_sync(arena.slot_rec_ptr(s, l), hs.data(), st_n * sizeof(float));
                } else {
                    auto hs = make_host_bf16(st_n, 9100 + ci * 100 + l * 10 + s, 0.25F);
                    init_rec[l][s] = bf16_to_f64_vec(hs);
                    h2d_sync(arena.slot_rec_ptr(s, l), hs.data(), st_n * sizeof(std::uint16_t));
                }
                if (cfg.conv_c > 0) {
                    init_conv[l][s] = make_host_bf16(static_cast<std::size_t>(cfg.conv_c) * 3,
                                                     9200 + ci * 100 + l * 10 + s, 0.4F);
                    h2d_sync(arena.slot_conv_ptr(s, l), init_conv[l][s].data(),
                             init_conv[l][s].size() * sizeof(std::uint16_t));
                }
            }
            l_hq[l] = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * cfg.W * B, 9300 + l, 0.5F);
            l_hk[l] = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * cfg.W * B, 9400 + l, 0.5F);
            l_hv[l] = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * cfg.W * B, 9500 + l, 0.5F);
            l_hg[l] = cfg.extreme_decay
                          ? std::vector<float>(static_cast<std::size_t>(g.value_heads) * cfg.W * B, -45.0F)
                          : make_gdn_g(static_cast<std::size_t>(g.value_heads) * cfg.W * B, 9600 + l);
            l_hb[l] = make_gdn_beta(static_cast<std::size_t>(g.value_heads) * cfg.W * B, 9700 + l);

            poison_padding(l_hq[l], cfg.W, valid);
            poison_padding(l_hk[l], cfg.W, valid);
            poison_padding(l_hv[l], cfg.W, valid);
            poison_padding(l_hg[l], cfg.W, valid);
            poison_padding(l_hb[l], cfg.W, valid);

            auto dq = upload_bf16(dev, {128, g.qk_heads, cfg.W, B}, l_hq[l]);
            auto dk = upload_bf16(dev, {128, g.qk_heads, cfg.W, B}, l_hk[l]);
            auto dv = upload_bf16(dev, {128, g.value_heads, cfg.W, B}, l_hv[l]);
            auto dg = upload_f32(dev, {g.value_heads, cfg.W, B}, l_hg[l]);
            auto db = upload_f32(dev, {g.value_heads, cfg.W, B}, l_hb[l]);
            auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, cfg.W, B});

            // Offset into row_begin inside rec_view
            auto layer_full = rec_view.layer(l, row_begin + B);
            const auto planes = common::LinearReplayRecordAccess::planes(layer_full.recurrence);
            auto sub_rec = common::LinearReplayRecordAccess::make_view(
                LinearReplayKind::Gdn, cfg.norm_qk, planes.key.slice(3, row_begin, B),
                planes.delta.slice(3, row_begin, B), planes.alpha.slice(2, row_begin, B));

            if (cfg.conv_c > 0) {
                l_hx[l] = make_host_bf16(static_cast<std::size_t>(cfg.conv_c) * cfg.W * B, 9800 + l, 0.5F);
                poison_padding(l_hx[l], cfg.W, valid);
                auto dx = upload_bf16(dev, {cfg.conv_c, cfg.W, B}, l_hx[l]);
                auto dco = alloc_tensor(dev, DType::BF16, {cfg.conv_c, cfg.W, B});
                Tensor conv_rec_slice = layer_full.conv.slice(2, row_begin, B);
                causal_conv1d_silu_record(dx.tensor, dconv_w.tensor, arena.conv_view(l, B),
                                          dvalid.tensor, conv_rec_slice, dco.tensor, exec);
            }
            gated_delta_net_replay_record(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor,
                                          dvalid.tensor, g, arena.rec_view(l, B), sub_rec,
                                          dout.tensor, exec,
                                          GdnOptions{.scale = 0.0F, .normalize_qk = cfg.norm_qk});
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        // Verify record left source state strictly untouched
        for (int l = 0; l < L; ++l) {
            if (cfg.st_dt == DType::FP32) {
                auto s0 = download_vec<float>(arena.slot_rec_ptr(0, l), st_n);
                CHECK(compare_f32_vs_f64(s0, init_rec[l][0]).max_abs == 0.0);
            }
        }

        // Execute single-launch All-Layers Fold!
        auto all_v = arena.all_layers_view(B, cfg.conv_c > 0);
        if (cfg.host_fold) {
            std::vector<LinearReplayFoldRow> hrows(B);
            for (int b = 0; b < B; ++b) {
                hrows[b] = {
                    src_s[b] < 0 ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                                 : static_cast<std::int64_t>(src_s[b] * arena.image_bytes),
                    static_cast<std::int64_t>(dst_s[b] * arena.image_bytes),
                    commit[b],
                };
            }
            gated_delta_net_replay_fold(rec_view, all_v, hrows, exec, row_begin);
        } else {
            auto dcommit = upload_i32(dev, {B}, commit);
            capture_and_replay_graph(cuda_stream_of(exec), [&] {
                gated_delta_net_replay_fold(rec_view, all_v, dcommit.tensor, exec, row_begin);
            });
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const auto inactive = download_vec<std::uint8_t>(
            arena.arena.span().data + dst_s[0] * arena.image_bytes, arena.image_bytes);
        CHECK(std::all_of(inactive.begin(), inactive.end(),
                          [](auto v) { return v == test_poison::kU8AllOnes; }));
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int l = 0; l < L; ++l) {
            for (int b = 0; b < B; ++b) {
                if (commit[b] == 0) { continue; } // 0 => strict no-op
                const std::size_t qk_b = static_cast<std::size_t>(b) * cfg.W * g.qk_heads * 128;
                const std::size_t v_b  = static_cast<std::size_t>(b) * cfg.W * g.value_heads * 128;
                const std::size_t g_b  = static_cast<std::size_t>(b) * cfg.W * g.value_heads;
                std::vector<double> empty_si;
                std::span<const double> si =
                    src_s[b] < 0 ? std::span<const double>(empty_si)
                                 : std::span<const double>(init_rec[l][src_s[b]]);
                std::vector<double> ref_so, ref_o;
                common::reference_gdn_sequence_f64(
                    std::span<const std::uint16_t>(l_hq[l].data() + qk_b,
                                                   static_cast<std::size_t>(commit[b]) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(l_hk[l].data() + qk_b,
                                                   static_cast<std::size_t>(commit[b]) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(l_hv[l].data() + v_b,
                                                   static_cast<std::size_t>(commit[b]) * g.value_heads * 128),
                    std::span<const float>(l_hg[l].data() + g_b,
                                           static_cast<std::size_t>(commit[b]) * g.value_heads),
                    std::span<const float>(l_hb[l].data() + g_b,
                                           static_cast<std::size_t>(commit[b]) * g.value_heads),
                    g, commit[b], scale, cfg.norm_qk, cfg.st_dt, si, ref_so, ref_o);

                if (cfg.st_dt == DType::FP32) {
                    auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[b], l), st_n);
                    CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < 1.5e-3);
                } else {
                    auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[b], l), st_n);
                    CHECK(compare_bf16_vs_f64(gs, ref_so).rel_l2 < 8.0e-3);
                }

                if (cfg.conv_c > 0) {
                    // Verify exact tail-3 conv state
                    std::vector<std::uint16_t> expected_conv(static_cast<std::size_t>(cfg.conv_c) * 3, 0);
                    const int m = commit[b];
                    const std::uint16_t* xb =
                        l_hx[l].data() + static_cast<std::size_t>(b) * cfg.W * cfg.conv_c;
                    for (int j = 0; j < 3; ++j) {
                        const int src_col = m - 3 + j;
                        for (int c = 0; c < cfg.conv_c; ++c) {
                            if (src_col >= 0) {
                                expected_conv[j * cfg.conv_c + c] = xb[src_col * cfg.conv_c + c];
                            } else if (src_s[b] >= 0) {
                                expected_conv[j * cfg.conv_c + c] =
                                    init_conv[l][src_s[b]][(3 + src_col) * cfg.conv_c + c];
                            }
                        }
                    }
                    auto got_conv = download_vec<std::uint16_t>(
                        arena.slot_conv_ptr(dst_s[b], l), static_cast<std::size_t>(cfg.conv_c) * 3);
                    CHECK(got_conv == expected_conv);
                }
            }
        }
    }
}

TEST_CASE("GDN control, control_proj & norm_control_proj (paired & combined, small & large M, unit_offset)") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    // 1. gdn_control
    {
        const std::int32_t H = 48, M = 37;
        const auto ha    = make_host_bf16(H * M, 1101, 1.5F);
        const auto hb    = make_host_bf16(H * M, 1102, 1.5F);
        const auto halog = make_host_f32(H, 1103, 0.5F);
        const auto hdt   = make_host_f32(H, 1104, 0.5F);
        std::vector<double> ref_g, ref_b;
        common::reference_gdn_control_f64(ha, hb, halog, hdt, H, M, ref_g, ref_b);
        auto da = upload_bf16(dev, {H, M}, ha);
        auto db = upload_bf16(dev, {H, M}, hb);
        auto dal = upload_f32(dev, {H}, halog);
        auto ddt = upload_f32(dev, {H}, hdt);
        auto dg  = alloc_tensor(dev, DType::FP32, {H, M});
        auto dbe = alloc_tensor(dev, DType::FP32, {H, M});
        gdn_control(da.tensor, db.tensor, dal.tensor, ddt.tensor, {dg.tensor, dbe.tensor}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(compare_f32_vs_f64(download_vec<float>(dg.tensor.data, H * M), ref_g).rel_l2 < 1.0e-5);
        CHECK(compare_f32_vs_f64(download_vec<float>(dbe.tensor.data, H * M), ref_b).rel_l2 < 1.0e-5);
    }

    // 2. gdn_control_proj & gdn_norm_control_proj across M in {1, 4, 17, 96}
    for (int M : {1, 4, 17, 96}) {
        for (bool with_norm : {false, true}) {
            for (bool combined : {false, true}) {
                const std::int32_t H = 24, K = 512;
                const bool unit_off = (M % 2 == 1);
                const float eps     = 1.0e-6F;
                const auto hx       = make_host_bf16(static_cast<std::size_t>(K) * M, 1200 + M, 0.8F);
                const auto hnw      = make_host_bf16(K, 1210, 0.3F);
                const auto haw      = make_host_bf16(static_cast<std::size_t>(K) * H, 1220, 0.25F);
                const auto hbw      = make_host_bf16(static_cast<std::size_t>(K) * H, 1230, 0.25F);
                const auto halog    = make_host_f32(H, 1240, 0.4F);
                const auto hdt      = make_host_f32(H, 1250, 0.4F);

                std::vector<double> ref_norm, ref_g, ref_b;
                std::vector<std::uint16_t> empty_nw;
                common::reference_gdn_control_proj_f64(
                    hx, with_norm ? std::span<const std::uint16_t>(hnw) : empty_nw, eps, unit_off,
                    haw, hbw, halog, hdt, H, K, M, with_norm ? &ref_norm : nullptr, ref_g, ref_b);

                auto dx   = upload_bf16(dev, {K, M}, hx);
                auto dnw  = upload_bf16(dev, {K}, hnw);
                auto daw  = upload_bf16(dev, {K, H}, haw);
                auto dbw  = upload_bf16(dev, {K, H}, hbw);
                std::vector<std::uint16_t> hab = haw;
                hab.insert(hab.end(), hbw.begin(), hbw.end());
                auto dabw = upload_bf16(dev, {K, 2 * H}, hab);
                auto dal  = upload_f32(dev, {H}, halog);
                auto ddt  = upload_f32(dev, {H}, hdt);
                auto dno  = alloc_tensor(dev, DType::BF16, {K, M});
                auto dg   = alloc_tensor(dev, DType::FP32, {H, M});
                auto dbe  = alloc_tensor(dev, DType::FP32, {H, M});
                WorkspaceArena ws{};

                if (with_norm) {
                    if (combined) {
                        gdn_norm_control_proj(dx.tensor, dnw.tensor, eps, dabw.tensor, dal.tensor,
                                              ddt.tensor, dno.tensor, {dg.tensor, dbe.tensor}, ws,
                                              exec, unit_off);
                    } else {
                        gdn_norm_control_proj(dx.tensor, dnw.tensor, eps, daw.tensor, dbw.tensor,
                                              dal.tensor, ddt.tensor, dno.tensor,
                                              {dg.tensor, dbe.tensor}, ws, exec, unit_off);
                    }
                } else {
                    if (combined) {
                        gdn_control_proj(dx.tensor, dabw.tensor, dal.tensor, ddt.tensor,
                                         {dg.tensor, dbe.tensor}, ws, exec);
                    } else {
                        gdn_control_proj(dx.tensor, daw.tensor, dbw.tensor, dal.tensor, ddt.tensor,
                                         {dg.tensor, dbe.tensor}, ws, exec);
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                CHECK(compare_f32_vs_f64(download_vec<float>(dg.tensor.data, H * M), ref_g).rel_l2 < 8.0e-3);
                CHECK(compare_f32_vs_f64(download_vec<float>(dbe.tensor.data, H * M), ref_b).rel_l2 < 8.0e-3);
                if (with_norm) {
                    CHECK(compare_bf16_vs_f64(download_vec<std::uint16_t>(dno.tensor.data, K * M),
                                              ref_norm)
                              .rel_l2 < 5.0e-3);
                }
            }
        }
    }
}

TEST_CASE("GDN negative error checks (D!=128 fail-fast, dtype, geometry)") {
    CHECK_THROWS_AS((void)gdn_workspace_capacity_bytes({64, 64, 4, 8}, 1, 64), std::invalid_argument);
    CHECK_THROWS_AS((void)gdn_workspace_capacity_bytes({128, 128, 3, 8}, 1, 64), std::invalid_argument);
    CHECK_THROWS_AS((void)gdn_workspace_capacity_bytes({128, 128, 4, 8}, 1, 64, DType::FP16),
                    std::invalid_argument);
}


TEST_CASE("GDN norm_control_proj fused pre-residual (out-of-place, in-place, null residual_out)") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    constexpr float eps = 1.0e-6F;
    constexpr int H     = 16;
    constexpr int K     = 2048;

    for (int M : {1, 4, 16, 48, 128}) {
        for (bool unit_off : {false, true}) {
            for (int mode = 0; mode < 3; ++mode) { // 0=out-of-place, 1=in-place, 2=null res_out
                const std::uint64_t seed = 91000ULL + M * 31ULL + (unit_off ? 7 : 0) + mode;
                auto hx    = make_host_bf16(static_cast<std::size_t>(K) * M, seed + 1, 0.4F);
                auto hres  = make_host_bf16(static_cast<std::size_t>(K) * M, seed + 2, 0.4F);
                auto hnw   = make_host_bf16(K, seed + 3, 0.3F);
                auto haw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 4, 0.2F);
                auto hbw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 5, 0.2F);
                auto halog = make_host_f32(H, seed + 6, 0.5F);
                auto hdt   = make_host_f32(H, seed + 7, 0.5F);

                // Compute exact BF16 residual sum reference
                std::vector<std::uint16_t> hsum(static_cast<std::size_t>(K) * M);
                for (std::size_t i = 0; i < hsum.size(); ++i) {
                    const float s = common::bf16_bits_to_float(hx[i]) + common::bf16_bits_to_float(hres[i]);
                    hsum[i]       = __bfloat16_as_ushort(__float2bfloat16_rn(s));
                }
                std::vector<double> ref_norm(static_cast<std::size_t>(K) * M);
                std::vector<double> ref_g(static_cast<std::size_t>(H) * M);
                std::vector<double> ref_b(static_cast<std::size_t>(H) * M);
                for (int t = 0; t < M; ++t) {
                    double ss = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double v = common::bf16_bits_to_float(hsum[static_cast<std::size_t>(t) * K + k]);
                        ss += v * v;
                    }
                    const double inv = 1.0 / std::sqrt(ss / K + eps);
                    for (int k = 0; k < K; ++k) {
                        const double v = common::bf16_bits_to_float(hsum[static_cast<std::size_t>(t) * K + k]);
                        const double w = common::bf16_bits_to_float(hnw[k]);
                        ref_norm[static_cast<std::size_t>(t) * K + k] =
                            v * inv * (unit_off ? (1.0 + w) : w);
                    }
                    for (int h = 0; h < H; ++h) {
                        double a = 0.0, b = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double nv = ref_norm[static_cast<std::size_t>(t) * K + k];
                            a += nv * common::bf16_bits_to_float(haw[static_cast<std::size_t>(h) * K + k]);
                            b += nv * common::bf16_bits_to_float(hbw[static_cast<std::size_t>(h) * K + k]);
                        }
                        const double sp = std::log1p(std::exp(a + halog[h] * 0.0 + hdt[h]));
                        ref_g[static_cast<std::size_t>(t) * H + h] = -std::exp(static_cast<double>(halog[h])) * sp;
                        ref_b[static_cast<std::size_t>(t) * H + h] = 1.0 / (1.0 + std::exp(-b));
                    }
                }

                auto dx   = upload_bf16(dev, {K, M}, hx);
                auto dres = upload_bf16(dev, {K, M}, hres);
                auto dro  = alloc_tensor(dev, DType::BF16, {K, M});
                auto dnw  = upload_bf16(dev, {K}, hnw);
                std::vector<std::uint16_t> hab = haw;
                hab.insert(hab.end(), hbw.begin(), hbw.end());
                auto dabw = upload_bf16(dev, {K, 2 * H}, hab);
                auto dal  = upload_f32(dev, {H}, halog);
                auto ddt  = upload_f32(dev, {H}, hdt);
                auto dno  = alloc_tensor(dev, DType::BF16, {K, M});
                auto dg   = alloc_tensor(dev, DType::FP32, {H, M});
                auto dbe  = alloc_tensor(dev, DType::FP32, {H, M});
                WorkspaceArena ws{};

                Tensor* res_out_ptr = (mode == 0) ? &dro.tensor : (mode == 1 ? &dres.tensor : nullptr);
                gdn_norm_control_proj(dx.tensor, dnw.tensor, eps, dabw.tensor, dal.tensor,
                                      ddt.tensor, dno.tensor, {dg.tensor, dbe.tensor}, ws, exec,
                                      unit_off, &dres.tensor, res_out_ptr);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                CHECK(compare_f32_vs_f64(download_vec<float>(dg.tensor.data, H * M), ref_g).rel_l2 < 8.0e-3);
                CHECK(compare_f32_vs_f64(download_vec<float>(dbe.tensor.data, H * M), ref_b).rel_l2 < 8.0e-3);
                CHECK(compare_bf16_vs_f64(download_vec<std::uint16_t>(dno.tensor.data, K * M), ref_norm).rel_l2 < 5.0e-3);
                if (res_out_ptr != nullptr) {
                    auto got_res = download_vec<std::uint16_t>(res_out_ptr->data, static_cast<std::size_t>(K) * M);
                    CHECK(got_res == hsum);
                }
            }
        }
    }
}

TEST_CASE("GDN control_proj PDL CUDA Graph replay respects ACQBULK under poisoned producer") {
    DeviceContext dev(0);
    auto exec         = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H   = 16;
    constexpr int kReplays = 8;

    // 1. External PDL producer -> gdn_control_proj_gemv_kernel (both vec8 K=2048 and scalar K=2052)
    for (int K : {2048, 2052}) {
        for (int M : {1, 4}) {
            const std::uint64_t seed = 95000ULL + K * 7ULL + M;
            auto hx    = make_host_bf16(static_cast<std::size_t>(K) * M, seed + 1, 0.4F);
            auto haw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 2, 0.2F);
            auto hbw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 3, 0.2F);
            auto halog = make_host_f32(H, seed + 4, 0.5F);
            auto hdt   = make_host_f32(H, seed + 5, 0.5F);

            auto dx_src = upload_bf16(dev, {K, M}, hx);
            auto dx_dst = alloc_tensor(dev, DType::BF16, {K, M});
            auto daw    = upload_bf16(dev, {K, H}, haw);
            auto dbw    = upload_bf16(dev, {K, H}, hbw);
            auto dal    = upload_f32(dev, {H}, halog);
            auto ddt    = upload_f32(dev, {H}, hdt);
            auto dg_ref = alloc_tensor(dev, DType::FP32, {H, M});
            auto db_ref = alloc_tensor(dev, DType::FP32, {H, M});
            auto dg     = alloc_tensor(dev, DType::FP32, {H, M});
            auto db     = alloc_tensor(dev, DType::FP32, {H, M});
            WorkspaceArena ws{};

            gdn_control_proj(dx_src.tensor, daw.tensor, dbw.tensor, dal.tensor, ddt.tensor,
                             {dg_ref.tensor, db_ref.tensor}, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto g_ref_f = download_vec<float>(dg_ref.tensor.data, static_cast<std::size_t>(H) * M);
            const auto b_ref_f = download_vec<float>(db_ref.tensor.data, static_cast<std::size_t>(H) * M);
            std::vector<double> g_ref(g_ref_f.begin(), g_ref_f.end());
            std::vector<double> b_ref(b_ref_f.begin(), b_ref_f.end());

            const std::size_t count = static_cast<std::size_t>(K) * M;
            const unsigned grid     = static_cast<unsigned>((count + 255) / 256);
            cudaGraph_t graph{};
            cudaGraphExec_t gexec{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            pdl_delayed_copy_bf16_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const std::uint16_t*>(dx_src.tensor.data),
                static_cast<std::uint16_t*>(dx_dst.tensor.data), count);
            gdn_control_proj(dx_dst.tensor, daw.tensor, dbw.tensor, dal.tensor, ddt.tensor,
                             {dg.tensor, db.tensor}, ws, exec,
                             GdnControlProjOptions{.pdl_dependent = true});
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));

            for (int r = 0; r < kReplays; ++r) {
                CUDA_CHECK(cudaMemsetAsync(dx_dst.tensor.data, 0x5A, count * 2U, stream));
                CUDA_CHECK(cudaMemsetAsync(dg.tensor.data, 0x5A, static_cast<std::size_t>(H) * M * 4U, stream));
                CUDA_CHECK(cudaMemsetAsync(db.tensor.data, 0x5A, static_cast<std::size_t>(H) * M * 4U, stream));
                CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                INFO("K=" << K << " M=" << M << " replay=" << r);
                CHECK(compare_f32_vs_f64(download_vec<float>(dg.tensor.data, H * M), g_ref).rel_l2 < 1.0e-5);
                CHECK(compare_f32_vs_f64(download_vec<float>(db.tensor.data, H * M), b_ref).rel_l2 < 1.0e-5);
            }
            CUDA_CHECK(cudaGraphExecDestroy(gexec));
        }
    }

    // 2. Internal PDL: gdn_norm_control_proj with in-place residual (launch_norm -> gemv_pdl=true)
    for (int M : {1, 4}) {
        constexpr int K = 2048;
        constexpr float eps = 1.0e-6F;
        const std::uint64_t seed = 96000ULL + M;
        auto hx    = make_host_bf16(static_cast<std::size_t>(K) * M, seed + 1, 0.4F);
        auto hres  = make_host_bf16(static_cast<std::size_t>(K) * M, seed + 2, 0.4F);
        auto hnw   = make_host_bf16(K, seed + 3, 0.3F);
        auto haw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 4, 0.2F);
        auto hbw   = make_host_bf16(static_cast<std::size_t>(K) * H, seed + 5, 0.2F);
        auto halog = make_host_f32(H, seed + 6, 0.5F);
        auto hdt   = make_host_f32(H, seed + 7, 0.5F);

        auto dx     = upload_bf16(dev, {K, M}, hx);
        auto dres0  = upload_bf16(dev, {K, M}, hres);
        auto dres   = upload_bf16(dev, {K, M}, hres);
        auto dnw    = upload_bf16(dev, {K}, hnw);
        auto daw    = upload_bf16(dev, {K, H}, haw);
        auto dbw    = upload_bf16(dev, {K, H}, hbw);
        auto dal    = upload_f32(dev, {H}, halog);
        auto ddt    = upload_f32(dev, {H}, hdt);
        auto dno_r  = alloc_tensor(dev, DType::BF16, {K, M});
        auto dg_r   = alloc_tensor(dev, DType::FP32, {H, M});
        auto db_r   = alloc_tensor(dev, DType::FP32, {H, M});
        auto dno    = alloc_tensor(dev, DType::BF16, {K, M});
        auto dg     = alloc_tensor(dev, DType::FP32, {H, M});
        auto db     = alloc_tensor(dev, DType::FP32, {H, M});
        WorkspaceArena ws{};

        gdn_norm_control_proj(dx.tensor, dnw.tensor, eps, daw.tensor, dbw.tensor, dal.tensor,
                              ddt.tensor, dno_r.tensor, {dg_r.tensor, db_r.tensor}, ws, exec, true,
                              &dres.tensor, &dres.tensor);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto g_ref_f = download_vec<float>(dg_r.tensor.data, static_cast<std::size_t>(H) * M);
        const auto b_ref_f = download_vec<float>(db_r.tensor.data, static_cast<std::size_t>(H) * M);
        std::vector<double> g_ref(g_ref_f.begin(), g_ref_f.end());
        std::vector<double> b_ref(b_ref_f.begin(), b_ref_f.end());

        cudaGraph_t graph{};
        cudaGraphExec_t gexec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        gdn_norm_control_proj(dx.tensor, dnw.tensor, eps, daw.tensor, dbw.tensor, dal.tensor,
                              ddt.tensor, dno.tensor, {dg.tensor, db.tensor}, ws, exec, true,
                              &dres.tensor, &dres.tensor);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));

        for (int r = 0; r < kReplays; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(dres.tensor.data, dres0.tensor.data,
                                       static_cast<std::size_t>(K) * M * 2U,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(dno.tensor.data, 0x5A, static_cast<std::size_t>(K) * M * 2U, stream));
            CUDA_CHECK(cudaMemsetAsync(dg.tensor.data, 0x5A, static_cast<std::size_t>(H) * M * 4U, stream));
            CUDA_CHECK(cudaMemsetAsync(db.tensor.data, 0x5A, static_cast<std::size_t>(H) * M * 4U, stream));
            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            INFO("inplace M=" << M << " replay=" << r);
            CHECK(compare_f32_vs_f64(download_vec<float>(dg.tensor.data, H * M), g_ref).rel_l2 < 1.0e-5);
            CHECK(compare_f32_vs_f64(download_vec<float>(db.tensor.data, H * M), b_ref).rel_l2 < 1.0e-5);
        }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
    }
}

} // TEST_SUITE
