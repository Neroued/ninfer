#include "cuda_bridge.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "../common/poison_arena.cuh"
#include "test_helpers.cuh"

#include <cmath>
#include <doctest.h>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::la_test;

TEST_SUITE("ops_linear_attention_kda") {

TEST_CASE("KDA direct: recurrent & Register-Direct chunked (FP32 & BF16 state, alias/CoW/zero-init, lower_bound)") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct Case {
        LinearAttentionGeometry g;
        std::int32_t T;
        DType st_dtype;
        int init_mode; // 0=CoW, 1=alias, 2=zero-init
        bool norm_qk;
        float lb;
    };
    const std::vector<Case> cases = {
        {{128, 128, 1, 2}, 1, DType::FP32, 0, true, -5.0F},
        {{128, 128, 2, 2}, 5, DType::BF16, 1, true, -2.5F},
        {{128, 128, 4, 4}, 11, DType::FP32, 2, false, -5.0F},
        {{128, 128, 2, 4}, 12, DType::FP32, 0, true, -5.0F},
        {{128, 128, 4, 4}, 37, DType::BF16, 1, true, -3.0F},
        {{128, 128, 4, 8}, 130, DType::FP32, 2, false, -5.0F},
        {{128, 128, 8, 8}, 2048, DType::BF16, 0, true, -5.0F},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        CAPTURE(tc.T);
        CAPTURE(tc.g.value_heads);

        const auto hq   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.qk_heads * tc.T, 10000 + ci, 0.6F);
        const auto hk   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.qk_heads * tc.T, 11000 + ci, 0.6F);
        const auto hv   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.value_heads * tc.T, 12000 + ci, 0.6F);
        const auto hg   = make_host_bf16(static_cast<std::size_t>(128) * tc.g.value_heads * tc.T, 13000 + ci, 1.0F);
        const auto hb   = make_host_bf16(static_cast<std::size_t>(tc.g.value_heads) * tc.T, 14000 + ci, 1.0F);
        const auto hal  = make_host_f32(tc.g.value_heads, 15000 + ci, 0.4F);
        const auto hdt  = make_host_f32(static_cast<std::size_t>(128) * tc.g.value_heads, 16000 + ci, 0.5F);

        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * tc.g.value_heads;
        std::vector<float> hsi_f32;
        std::vector<std::uint16_t> hsi_bf16;
        std::vector<double> si_f64;
        if (tc.init_mode != 2) {
            if (tc.st_dtype == DType::FP32) {
                hsi_f32 = make_host_f32(st_n, 17000 + ci, 0.3F);
                si_f64  = f32_to_f64_vec(hsi_f32);
            } else {
                hsi_bf16 = make_host_bf16(st_n, 17000 + ci, 0.3F);
                si_f64   = bf16_to_f64_vec(hsi_bf16);
            }
        }

        const float scale = 1.0F / std::sqrt(128.0F);
        std::vector<double> ref_so, ref_out;
        common::reference_kda_sequence_f64(hq, hk, hv, hg, hb, hal, hdt, tc.g, tc.T, tc.lb, scale,
                                           tc.norm_qk, tc.st_dtype, si_f64, ref_so, ref_out);

        auto dq  = upload_bf16(dev, {128, tc.g.qk_heads, tc.T}, hq);
        auto dk  = upload_bf16(dev, {128, tc.g.qk_heads, tc.T}, hk);
        auto dv  = upload_bf16(dev, {128, tc.g.value_heads, tc.T}, hv);
        auto dg  = upload_bf16(dev, {128, tc.g.value_heads, tc.T}, hg);
        auto db  = upload_bf16(dev, {tc.g.value_heads, tc.T}, hb);
        auto dal = upload_f32(dev, {tc.g.value_heads}, hal);
        auto ddt = upload_f32(dev, {128, tc.g.value_heads}, hdt);

        OwnedTensor dsi = (tc.init_mode == 2)
                              ? OwnedTensor{DeviceBuffer(0, 16), Tensor{}}
                              : (tc.st_dtype == DType::FP32
                                     ? upload_f32(dev, {128, 128, tc.g.value_heads}, hsi_f32)
                                     : upload_bf16(dev, {128, 128, tc.g.value_heads}, hsi_bf16));
        auto dso        = (tc.init_mode == 1) ? OwnedTensor{DeviceBuffer(0, 16), dsi.tensor}
                                              : alloc_tensor(dev, tc.st_dtype, {128, 128, tc.g.value_heads});
        Tensor& so_arg  = (tc.init_mode == 1) ? dsi.tensor : dso.tensor;

        const std::size_t ws_bytes = kda_workspace_capacity_bytes(tc.g, 1, tc.T, tc.st_dtype);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());

        CanaryDeviceBuffer out_c(dev.device_id(),
                                 static_cast<std::size_t>(128) * tc.g.value_heads * tc.T *
                                     sizeof(std::uint16_t));
        test_poison::poison_bf16_qnan(out_c.span(), cuda_stream_of(exec));
        Tensor dout(out_c.span(), DType::BF16, {128, tc.g.value_heads, tc.T});

        kimi_delta_attention(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dal.tensor,
                             ddt.tensor, tc.g, dsi.tensor, so_arg, ws, dout, exec,
                             KdaOptions{.lower_bound = tc.lb, .scale = 0.0F, .normalize_qk = tc.norm_qk});
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(out_c.verify_guards());

        auto got_out = download_vec<std::uint16_t>(dout.data, ref_out.size());
        auto o_stats = compare_bf16_vs_f64(got_out, ref_out);
        CHECK(o_stats.rel_l2 < (tc.T >= 12 ? 2.5e-2 : 6.0e-3));

        if (tc.st_dtype == DType::FP32) {
            auto got_so  = download_vec<float>(so_arg.data, st_n);
            auto s_stats = compare_f32_vs_f64(got_so, ref_so);
            CHECK(s_stats.rel_l2 < (tc.T >= 12 ? 2.5e-2 : 1.5e-3));
        } else {
            auto got_so  = download_vec<std::uint16_t>(so_arg.data, st_n);
            auto s_stats = compare_bf16_vs_f64(got_so, ref_so);
            CHECK(s_stats.rel_l2 < (tc.T >= 12 ? 3.0e-2 : 8.0e-3));
        }
    }
}

TEST_CASE("KDA batched L3 StateImage & pure-Device ragged mixed batch (FP32 & BF16, graph capture)") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    const LinearAttentionGeometry g{128, 128, 4, 8};
    const std::size_t st_n = static_cast<std::size_t>(128) * 128 * g.value_heads;
    const auto hal         = make_host_f32(g.value_heads, 18001, 0.4F);
    const auto hdt         = make_host_f32(static_cast<std::size_t>(128) * g.value_heads, 18002, 0.5F);
    auto dal               = upload_f32(dev, {g.value_heads}, hal);
    auto ddt               = upload_f32(dev, {128, g.value_heads}, hdt);

    // 1. Batched decode and verification with valid_columns and graph capture
    auto batches = masked_batches();
    batches.push_back({DType::FP32, 1, std::vector<int>(16, 1), std::vector<int>(16, 16)});
    // A shared input history fits in L2 even when the output batch spills.
    batches.push_back({DType::FP32, 1, std::vector<int>(32, 1), std::vector<int>(32, 32)});
    batches.push_back({DType::BF16, 1, std::vector<int>(64, 1), std::vector<int>(64, 64)});
    // Large state images exercise streaming loads and stores with shared CoW sources.
    for (auto dt : {DType::FP32, DType::BF16}) {
        std::vector<int> valid(256, 1);
        std::vector<int> sources(256, 256);
        sources[0] = -1;
        sources[1] = 1;
        sources[2] = -1;
        batches.push_back({dt, 1, valid, sources, false});
        valid.front() = 0;
        valid.back() = 0;
        batches.push_back({dt, 1, valid, sources});
    }
    for (const auto& [st_dt, W, valid, src_s, masked] : batches) {
        INFO("masked=" << masked << " W=" << W << " valid[1]=" << valid[1] << " BF16=" << (st_dt == DType::BF16));
        const int B = static_cast<int>(valid.size());
        std::vector<std::int32_t> dst_s(B);
        std::iota(dst_s.begin(), dst_s.end(), 0);
        auto arena = make_state_arena(dev, B + 1, 1, 0, g, st_dt, src_s, dst_s);
        const auto init_f64 = seed_recurrent_sources(arena, 0, src_s, 18100, 0.25F);

        auto hq = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * W * B, 18200, 0.6F);
        auto hk = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * W * B, 18300, 0.6F);
        auto hv = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * W * B, 18400, 0.6F);
        auto hg = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * W * B, 18500, 1.0F);
        auto hb = make_host_bf16(static_cast<std::size_t>(g.value_heads) * W * B, 18600, 1.0F);
        poison_padding(hq, W, valid);
        poison_padding(hk, W, valid);
        poison_padding(hv, W, valid);
        poison_padding(hg, W, valid);
        poison_padding(hb, W, valid);

        auto dq   = upload_bf16(dev, {128, g.qk_heads, W, B}, hq);
        auto dk   = upload_bf16(dev, {128, g.qk_heads, W, B}, hk);
        auto dv   = upload_bf16(dev, {128, g.value_heads, W, B}, hv);
        auto dg   = upload_bf16(dev, {128, g.value_heads, W, B}, hg);
        auto db   = upload_bf16(dev, {g.value_heads, W, B}, hb);
        auto dval = masked ? upload_i32(dev, {B}, valid) : OwnedTensor{};
        auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, W, B});
        WorkspaceArena ws{};
        auto view = arena.rec_view(0, B);
        const auto layout = plan_linear_replay_records(
            {LinearReplayKind::Kda, 1, B, W, 0, g, true});
        DeviceBuffer backing(dev.device_id(), layout.total_bytes);
        test_poison::poison_u8_ff(backing, cuda_stream_of(exec));
        auto records = bind_linear_replay_records(backing.span(), layout);
        auto record_out = alloc_tensor(dev, DType::BF16, {128, g.value_heads, W, B});
        const auto before = download_vec<std::byte>(arena.arena.data(), arena.arena.size());
        kimi_delta_attention_replay_record(
            dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dal.tensor, ddt.tensor,
            dval.tensor, g, view, records.layer(0, B).recurrence, record_out.tensor, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(download_vec<std::byte>(arena.arena.data(), arena.arena.size()) == before);
        const auto recorded = download_vec<std::uint16_t>(record_out.tensor.data, hv.size());

        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            kimi_delta_attention(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dal.tensor,
                                 ddt.tensor, dval.tensor, g, view, ws, dout.tensor, exec);
        });

        check_preserved_images(arena, valid, before);

        auto got_out      = download_vec<std::uint16_t>(dout.tensor.data, hv.size());
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int b = 0; b < B; ++b) {
            const int vlen         = valid[b];
            const std::size_t qk_b = static_cast<std::size_t>(b) * W * g.qk_heads * 128;
            const std::size_t v_b  = static_cast<std::size_t>(b) * W * g.value_heads * 128;
            const std::size_t b_b  = static_cast<std::size_t>(b) * W * g.value_heads;
            if (vlen > 0) {
                std::vector<double> empty_si;
                std::span<const double> si =
                    src_s[b] < 0 ? std::span<const double>(empty_si)
                                 : std::span<const double>(init_f64[src_s[b]]);
                std::vector<double> ref_so, ref_o;
                common::reference_kda_sequence_f64(
                    std::span<const std::uint16_t>(hq.data() + qk_b,
                                                   static_cast<std::size_t>(vlen) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(hk.data() + qk_b,
                                                   static_cast<std::size_t>(vlen) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(hv.data() + v_b,
                                                   static_cast<std::size_t>(vlen) * g.value_heads * 128),
                    std::span<const std::uint16_t>(hg.data() + v_b,
                                                   static_cast<std::size_t>(vlen) * g.value_heads * 128),
                    std::span<const std::uint16_t>(hb.data() + b_b,
                                                   static_cast<std::size_t>(vlen) * g.value_heads),
                    hal, hdt, g, vlen, -5.0F, scale, true, st_dt, si, ref_so, ref_o);
                std::vector<std::uint16_t> got_b(
                    got_out.begin() + v_b,
                    got_out.begin() + v_b + static_cast<std::size_t>(vlen) * g.value_heads * 128);
                CHECK(compare_bf16_vs_f64(got_b, ref_o).rel_l2 < 6.0e-3);
                const std::vector<std::uint16_t> record_b(recorded.begin() + v_b,
                                                          recorded.begin() + v_b + got_b.size());
                CHECK(compare_bf16_vs_f64(record_b, ref_o).rel_l2 < 6.0e-3);
                if (st_dt == DType::FP32) {
                    auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[b], 0), st_n);
                    CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < 1.0e-3);
                } else {
                    auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[b], 0), st_n);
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

    // 2. Ragged mixed batch (empty + short + long multi-window BF16 ping-pong carry)
    struct RaggedCase {
        DType state_dtype;
        int longest;
        int extra_singletons = 0;
    };
    const RaggedCase cases[] = {{DType::FP32, 1200}, {DType::BF16, 1200},
                                {DType::BF16, 8193}, {DType::FP32, 48, 48}};
    for (const auto& [st_dt, longest, extra] : cases) {
        CAPTURE(longest);
        std::vector<std::int32_t> lens = {0, 1, 5, 12, 37, 0, longest, 48, 0};
        lens.insert(lens.end(), extra, 1);
        const std::int32_t S                 = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(S + 1, 0);
        for (int s = 0; s < S; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t N = cu.back();

        std::vector<std::int32_t> src_s = {0, 1, -1, 3, 4, -1, -1, 7, 2};
        std::vector<std::int32_t> dst_s = {8, 1, 9, 10, 4, 11, 6, 12, 2};
        for (int i = 0; i < extra; ++i) {
            src_s.push_back(0);
            dst_s.push_back(13 + i);
        }
        auto arena = make_state_arena(dev, 13 + extra, 1, 0, g, st_dt, src_s, dst_s);

        const auto init_f64 = seed_recurrent_sources(arena, 0, src_s, 19000, 0.25F);
        const auto before = download_vec<std::byte>(arena.arena.data(), arena.arena.size());
        const auto hq = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * N, 19100, 0.6F);
        const auto hk = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * N, 19200, 0.6F);
        const auto hv = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * N, 19300, 0.6F);
        const auto hg = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * N, 19400, 1.0F);
        const auto hb = make_host_bf16(static_cast<std::size_t>(g.value_heads) * N, 19500, 1.0F);

        auto dq   = upload_bf16(dev, {128, g.qk_heads, N}, hq);
        auto dk   = upload_bf16(dev, {128, g.qk_heads, N}, hk);
        auto dv   = upload_bf16(dev, {128, g.value_heads, N}, hv);
        auto dg   = upload_bf16(dev, {128, g.value_heads, N}, hg);
        auto db   = upload_bf16(dev, {g.value_heads, N}, hb);
        auto dcu  = upload_i32(dev, {S + 1}, cu);
        auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, N});

        const std::size_t ws_bytes = kda_ragged_workspace_capacity_bytes(g, 1, N, 1, S, st_dt);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());
        RaggedBatchView rb{dcu.tensor, {}, {}, S, N, longest};
        capture_and_replay_graph(cuda_stream_of(exec), [&] {
            ws.reset();
            kimi_delta_attention(dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dal.tensor,
                                 ddt.tensor, rb, g, arena.rec_view(0, S), ws, dout.tensor, exec);
        });

        auto got_out      = download_vec<std::uint16_t>(dout.tensor.data, hv.size());
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int s = 0; s < S; ++s) {
            if (lens[s] == 0) {
                // Empty segments transfer the history unchanged, including cold-start zeros.
                const auto bytes = arena.rec_field.per_layer_bytes;
                const auto got = download_vec<std::byte>(arena.slot_rec_ptr(dst_s[s], 0), bytes);
                if (src_s[s] < 0) {
                    CHECK(std::all_of(got.begin(), got.end(), [](auto b) { return b == std::byte{}; }));
                } else {
                    const auto offset = arena.slot_rec_ptr(src_s[s], 0) - arena.arena.span().data;
                    CHECK(std::equal(got.begin(), got.end(), before.begin() + offset));
                }
                continue;
            }
            std::vector<double> empty_si;
            std::span<const double> si =
                src_s[s] < 0 ? std::span<const double>(empty_si)
                             : std::span<const double>(init_f64[src_s[s]]);
            std::vector<double> ref_so, ref_o;
            common::reference_kda_sequence_f64(
                std::span<const std::uint16_t>(hq.data() + static_cast<std::size_t>(cu[s]) * g.qk_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.qk_heads * 128),
                std::span<const std::uint16_t>(hk.data() + static_cast<std::size_t>(cu[s]) * g.qk_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.qk_heads * 128),
                std::span<const std::uint16_t>(hv.data() + static_cast<std::size_t>(cu[s]) * g.value_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.value_heads * 128),
                std::span<const std::uint16_t>(hg.data() + static_cast<std::size_t>(cu[s]) * g.value_heads * 128,
                                               static_cast<std::size_t>(lens[s]) * g.value_heads * 128),
                std::span<const std::uint16_t>(hb.data() + static_cast<std::size_t>(cu[s]) * g.value_heads,
                                               static_cast<std::size_t>(lens[s]) * g.value_heads),
                hal, hdt, g, lens[s], -5.0F, scale, true, st_dt, si, ref_so, ref_o);
            std::vector<std::uint16_t> got_seg(
                got_out.begin() + static_cast<std::size_t>(cu[s]) * g.value_heads * 128,
                got_out.begin() + static_cast<std::size_t>(cu[s + 1]) * g.value_heads * 128);
            CHECK(compare_bf16_vs_f64(got_seg, ref_o).rel_l2 < (lens[s] >= 12 ? 2.5e-2 : 6.0e-3));
            if (st_dt == DType::FP32) {
                auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[s], 0), st_n);
                CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < (lens[s] >= 12 ? 3.0e-2 : 1.0e-3));
            } else {
                auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[s], 0), st_n);
                CHECK(compare_bf16_vs_f64(gs, ref_so).rel_l2 < (lens[s] >= 12 ? 3.0e-2 : 8.0e-3));
            }
        }
    }
}

TEST_CASE("KDA ReplaySSM: multi-layer record + device/host fold, conv tail3, commit>16, norm_qk false") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct ReplayCfg {
        DType st_dt;
        std::int32_t W;
        std::int32_t conv_c;
        bool norm_qk;
        bool host_fold;
        int heads  = 4;
        int layers = 3;
        int batch  = 4;
    };

    std::vector<ReplayCfg> cfgs = {
        {DType::FP32, 6, 256, true, false},
        {DType::BF16, 6, 256, true, true},
        {DType::FP32, 6, 0, false, false},
        {DType::BF16, 12, 129, true, false},
        {DType::BF16, 20, 128, true, false},
        {DType::FP32, 20, 128, true, false},
        {DType::FP32, 4, 256, true, false, 32, 1},
        {DType::FP32, 4, 256, true, true, 128, 1},
        {DType::BF16, 8, 256, true, true, 32, 2},
        // Check complete eight- and sixteen-column folds against the FP64 recurrence.
        {DType::FP32, 9, 256, true, false, 64, 2},
        {DType::BF16, 17, 256, true, true, 32, 1},
        {DType::BF16, 4, 256, true, false, 32, 1, 16},
    };

    // Exercise short replay at every width with the production channel geometry.
    for (auto dt : {DType::BF16, DType::FP32}) {
        for (int heads : {32, 64}) {
            for (int width = 1; width <= 8; ++width) {
                cfgs.push_back({dt, width, 3 * heads * 128, true, false, heads, 1, 8});
            }
            for (int batch : {1, 4, 16, 32}) {
                cfgs.push_back({dt, 6, 3 * heads * 128, true, false, heads, 1, batch});
            }
        }
    }
    for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& cfg        = cfgs[ci];
        const std::int32_t L = cfg.layers, B = cfg.batch, cap = B + 2, row_begin = 1;
        const LinearAttentionGeometry g{128, 128, cfg.heads, cfg.heads};
        std::vector<std::int32_t> valid = {cfg.W, std::max(1, cfg.W - 1), cfg.W, cfg.W};
        std::vector<std::int32_t> commit = {
            0, 1, cfg.W >= 20 ? 19 : std::max(1, cfg.W - 1), cfg.W >= 20 ? 17 : std::min(3, cfg.W)};
        std::vector<std::int32_t> src_s = {0, 1, -1, 3};
        std::vector<std::int32_t> dst_s = {4, 1, 5, 6};
        if (B == 1) {
            valid  = {cfg.W};
            commit = {cfg.W};
            src_s  = {0};
            dst_s  = {4};
        }
        for (int b = 4; b < B; ++b) {
            valid.push_back(cfg.W);
            commit.push_back(cfg.W);
            src_s.push_back(0);
            dst_s.push_back(b + 4);
        }

        auto arena = make_state_arena(dev, B + 4, L, cfg.conv_c, g, cfg.st_dt, src_s, dst_s);
        test_poison::poison_u8_ff(arena.arena);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const std::size_t st_n = static_cast<std::size_t>(128) * 128 * g.value_heads;

        LinearReplayRecordSpec spec{
            .kind            = LinearReplayKind::Kda,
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

        const auto hal = make_host_f32(g.value_heads, 20001 + ci, 0.4F);
        const auto hdt = make_host_f32(static_cast<std::size_t>(128) * g.value_heads, 20002 + ci, 0.5F);
        auto dal       = upload_f32(dev, {g.value_heads}, hal);
        auto ddt       = upload_f32(dev, {128, g.value_heads}, hdt);

        std::vector<std::vector<std::vector<double>>> init_rec(
            L, std::vector<std::vector<double>>(B + 4));
        std::vector<std::vector<std::vector<std::uint16_t>>> init_conv(
            L, std::vector<std::vector<std::uint16_t>>(B + 4));
        std::vector<std::vector<std::uint16_t>> l_hq(L), l_hk(L), l_hv(L), l_hg(L), l_hb(L), l_hx(L);
        const auto dvalid  = upload_i32(dev, {B}, valid);
        const auto dconv_w = upload_bf16(dev, {std::max(1, cfg.conv_c), 4},
                                         make_host_bf16(static_cast<std::size_t>(std::max(1, cfg.conv_c)) * 4, 20100, 0.3F));

        for (int l = 0; l < L; ++l) {
            for (int s : src_s) {
                if (s < 0 || !init_rec[l][s].empty()) { continue; }
                if (cfg.st_dt == DType::FP32) {
                    auto hs = make_host_f32(st_n, 20200 + ci * 100 + l * 10 + s, 0.25F);
                    init_rec[l][s] = f32_to_f64_vec(hs);
                    h2d_sync(arena.slot_rec_ptr(s, l), hs.data(), st_n * sizeof(float));
                } else {
                    auto hs = make_host_bf16(st_n, 20200 + ci * 100 + l * 10 + s, 0.25F);
                    init_rec[l][s] = bf16_to_f64_vec(hs);
                    h2d_sync(arena.slot_rec_ptr(s, l), hs.data(), st_n * sizeof(std::uint16_t));
                }
                if (cfg.conv_c > 0) {
                    init_conv[l][s] = make_host_bf16(static_cast<std::size_t>(cfg.conv_c) * 3,
                                                     20300 + ci * 100 + l * 10 + s, 0.4F);
                    h2d_sync(arena.slot_conv_ptr(s, l), init_conv[l][s].data(),
                             init_conv[l][s].size() * sizeof(std::uint16_t));
                }
            }
            l_hq[l] = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * cfg.W * B, 20400 + l, 0.5F);
            l_hk[l] = make_host_bf16(static_cast<std::size_t>(128) * g.qk_heads * cfg.W * B, 20500 + l, 0.5F);
            l_hv[l] = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * cfg.W * B, 20600 + l, 0.5F);
            l_hg[l] = make_host_bf16(static_cast<std::size_t>(128) * g.value_heads * cfg.W * B, 20700 + l, 1.0F);
            l_hb[l] = make_host_bf16(static_cast<std::size_t>(g.value_heads) * cfg.W * B, 20800 + l, 1.0F);

            poison_padding(l_hq[l], cfg.W, valid);
            poison_padding(l_hk[l], cfg.W, valid);
            poison_padding(l_hv[l], cfg.W, valid);
            poison_padding(l_hg[l], cfg.W, valid);
            poison_padding(l_hb[l], cfg.W, valid);

            auto dq   = upload_bf16(dev, {128, g.qk_heads, cfg.W, B}, l_hq[l]);
            auto dk   = upload_bf16(dev, {128, g.qk_heads, cfg.W, B}, l_hk[l]);
            auto dv   = upload_bf16(dev, {128, g.value_heads, cfg.W, B}, l_hv[l]);
            auto dg   = upload_bf16(dev, {128, g.value_heads, cfg.W, B}, l_hg[l]);
            auto db   = upload_bf16(dev, {g.value_heads, cfg.W, B}, l_hb[l]);
            auto dout = alloc_tensor(dev, DType::BF16, {128, g.value_heads, cfg.W, B});

            auto layer_full   = rec_view.layer(l, row_begin + B);
            const auto planes = common::LinearReplayRecordAccess::planes(layer_full.recurrence);
            auto sub_rec      = common::LinearReplayRecordAccess::make_view(
                LinearReplayKind::Kda, cfg.norm_qk, planes.key.slice(3, row_begin, B),
                planes.delta.slice(3, row_begin, B), planes.alpha.slice(3, row_begin, B));

            if (cfg.conv_c > 0) {
                l_hx[l] = make_host_bf16(static_cast<std::size_t>(cfg.conv_c) * cfg.W * B, 20900 + l, 0.5F);
                poison_padding(l_hx[l], cfg.W, valid);
                auto dx = upload_bf16(dev, {cfg.conv_c, cfg.W, B}, l_hx[l]);
                auto dco = alloc_tensor(dev, DType::BF16, {cfg.conv_c, cfg.W, B});
                Tensor conv_rec_slice = layer_full.conv.slice(2, row_begin, B);
                causal_conv1d_silu_record(dx.tensor, dconv_w.tensor, arena.conv_view(l, B),
                                          dvalid.tensor, conv_rec_slice, dco.tensor, exec);
            }
            kimi_delta_attention_replay_record(
                dq.tensor, dk.tensor, dv.tensor, dg.tensor, db.tensor, dal.tensor, ddt.tensor,
                dvalid.tensor, g, arena.rec_view(l, B), sub_rec, dout.tensor, exec,
                KdaOptions{.lower_bound = -5.0F, .scale = 0.0F, .normalize_qk = cfg.norm_qk});
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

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
            kimi_delta_attention_replay_fold(rec_view, all_v, hrows, exec, row_begin);
        } else {
            auto dcommit = upload_i32(dev, {B}, commit);
            capture_and_replay_graph(cuda_stream_of(exec), [&] {
                kimi_delta_attention_replay_fold(rec_view, all_v, dcommit.tensor, exec, row_begin);
            });
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        if (commit[0] == 0) {
            const auto inactive = download_vec<std::uint8_t>(
                arena.arena.span().data + dst_s[0] * arena.image_bytes, arena.image_bytes);
            CHECK(std::all_of(inactive.begin(), inactive.end(),
                              [](auto v) { return v == test_poison::kU8AllOnes; }));
        }
        const float scale = 1.0F / std::sqrt(128.0F);
        for (int l = 0; l < L; ++l) {
            for (int b = 0; b < B; ++b) {
                if (commit[b] == 0) { continue; }
                const std::size_t qk_b = static_cast<std::size_t>(b) * cfg.W * g.qk_heads * 128;
                const std::size_t v_b  = static_cast<std::size_t>(b) * cfg.W * g.value_heads * 128;
                const std::size_t b_b  = static_cast<std::size_t>(b) * cfg.W * g.value_heads;
                std::vector<double> empty_si;
                std::span<const double> si =
                    src_s[b] < 0 ? std::span<const double>(empty_si)
                                 : std::span<const double>(init_rec[l][src_s[b]]);
                std::vector<double> ref_so, ref_o;
                common::reference_kda_sequence_f64(
                    std::span<const std::uint16_t>(l_hq[l].data() + qk_b,
                                                   static_cast<std::size_t>(commit[b]) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(l_hk[l].data() + qk_b,
                                                   static_cast<std::size_t>(commit[b]) * g.qk_heads * 128),
                    std::span<const std::uint16_t>(l_hv[l].data() + v_b,
                                                   static_cast<std::size_t>(commit[b]) * g.value_heads * 128),
                    std::span<const std::uint16_t>(l_hg[l].data() + v_b,
                                                   static_cast<std::size_t>(commit[b]) * g.value_heads * 128),
                    std::span<const std::uint16_t>(l_hb[l].data() + b_b,
                                                   static_cast<std::size_t>(commit[b]) * g.value_heads),
                    hal, hdt, g, commit[b], -5.0F, scale, cfg.norm_qk, cfg.st_dt, si, ref_so, ref_o);

                if (cfg.st_dt == DType::FP32) {
                    auto gs = download_vec<float>(arena.slot_rec_ptr(dst_s[b], l), st_n);
                    CHECK(compare_f32_vs_f64(gs, ref_so).rel_l2 < 1.5e-3);
                } else {
                    auto gs = download_vec<std::uint16_t>(arena.slot_rec_ptr(dst_s[b], l), st_n);
                    CHECK(compare_bf16_vs_f64(gs, ref_so).rel_l2 < 8.0e-3);
                }
                if (cfg.conv_c > 0) {
                    const auto history = src_s[b] < 0 ? std::span<const std::uint16_t>{}
                        : std::span<const std::uint16_t>(init_conv[l][src_s[b]]);
                    const auto input = std::span(l_hx[l]).subspan(b * cfg.W * cfg.conv_c,
                                                                  cfg.W * cfg.conv_c);
                    check_replay_conv_tail(arena.slot_conv_ptr(dst_s[b], l), cfg.conv_c,
                                           commit[b], history, input);
                }
            }
        }
    }
}

TEST_CASE("KDA negative error checks (D!=128 fail-fast, lower_bound out of range)") {
    CHECK_THROWS_AS((void)kda_workspace_capacity_bytes({64, 64, 4, 4}, 1, 64), std::invalid_argument);
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    const LinearAttentionGeometry g{128, 128, 2, 2};
    auto q   = alloc_tensor(dev, DType::BF16, {128, 2, 4});
    auto k   = alloc_tensor(dev, DType::BF16, {128, 2, 4});
    auto v   = alloc_tensor(dev, DType::BF16, {128, 2, 4});
    auto gg  = alloc_tensor(dev, DType::BF16, {128, 2, 4});
    auto b   = alloc_tensor(dev, DType::BF16, {2, 4});
    auto al  = alloc_tensor(dev, DType::FP32, {2});
    auto dt  = alloc_tensor(dev, DType::FP32, {128, 2});
    auto st  = alloc_tensor(dev, DType::FP32, {128, 128, 2});
    auto out = alloc_tensor(dev, DType::BF16, {128, 2, 4});
    WorkspaceArena ws{};
    CHECK_THROWS_AS(kimi_delta_attention(q.tensor, k.tensor, v.tensor, gg.tensor, b.tensor,
                                         al.tensor, dt.tensor, g, st.tensor, st.tensor, ws,
                                         out.tensor, exec, KdaOptions{.lower_bound = -6.0F}),
                    std::invalid_argument);
    CHECK_THROWS_AS(kimi_delta_attention(q.tensor, k.tensor, v.tensor, gg.tensor, b.tensor,
                                         al.tensor, dt.tensor, g, st.tensor, st.tensor, ws,
                                         out.tensor, exec, KdaOptions{.lower_bound = 0.5F}),
                    std::invalid_argument);
}

} // TEST_SUITE
