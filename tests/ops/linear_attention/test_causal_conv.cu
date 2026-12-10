#include "cuda_bridge.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "test_helpers.cuh"

#include <doctest.h>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::la_test;

TEST_SUITE("ops_linear_attention_causal_conv") {

TEST_CASE("causal_conv1d_silu direct: aligned & odd C, BF16/FP32 weight, silu on/off, alias/CoW/zero-init, split") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    struct Case {
        std::int32_t C;
        std::int32_t T;
        bool fp32_w;
        bool silu;
        int init_mode; // 0=CoW, 1=in-place, 2=zero-init
        bool split;
        std::int32_t c0, c1, c2;
    };
    const std::vector<Case> cases = {
        {128, 1, false, true, 0, false, 0, 0, 0},
        {128, 3, true, true, 1, false, 0, 0, 0},
        {128, 4, false, false, 2, false, 0, 0, 0},
        {307, 17, false, true, 0, false, 0, 0, 0},    // odd non-multiple-of-8 channels
        {307, 130, true, false, 1, true, 37, 51, 219}, // unaligned 3-way split
        {2048, 64, false, true, 0, true, 512, 512, 1024},
        {4096, 257, true, true, 2, true, 1024, 1024, 2048},
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        CAPTURE(ci);
        CAPTURE(tc.C);
        CAPTURE(tc.T);

        const auto hx  = make_host_bf16(static_cast<std::size_t>(tc.C) * tc.T, 100 + ci, 0.8F);
        const auto hsi = make_host_bf16(static_cast<std::size_t>(tc.C) * 3, 200 + ci, 0.6F);
        const auto hw_bf16 = make_host_bf16(static_cast<std::size_t>(tc.C) * 4, 300 + ci, 0.4F);
        const auto hw_f32  = make_host_f32(static_cast<std::size_t>(tc.C) * 4, 300 + ci, 0.4F);

        std::vector<double> w_ref(static_cast<std::size_t>(tc.C) * 4);
        for (std::size_t i = 0; i < w_ref.size(); ++i) {
            w_ref[i] = tc.fp32_w ? hw_f32[i] : common::bf16_bits_to_float(hw_bf16[i]);
        }
        std::vector<std::uint16_t> empty_si;
        std::vector<std::uint16_t> ref_so;
        std::vector<double> ref_out;
        common::reference_causal_conv1d_f64(
            hx, w_ref, tc.init_mode == 2 ? std::span<const std::uint16_t>(empty_si) : hsi, tc.C,
            tc.T, 4, tc.silu, ref_so, ref_out);

        auto dx  = upload_bf16(dev, {tc.C, tc.T}, hx);
        auto dw  = tc.fp32_w ? upload_f32(dev, {tc.C, 4}, hw_f32)
                             : upload_bf16(dev, {tc.C, 4}, hw_bf16);
        auto dsi = upload_bf16(dev, {tc.C, 3}, hsi);
        auto dso = (tc.init_mode == 1) ? OwnedTensor{DeviceBuffer(0, 16), dsi.tensor}
                                       : alloc_tensor(dev, DType::BF16, {tc.C, 3});
        const Tensor state_in_arg =
            (tc.init_mode == 2) ? Tensor{} : dsi.tensor;
        Tensor& state_out_arg = (tc.init_mode == 1) ? dsi.tensor : dso.tensor;

        CausalConvOptions opts{.width = 4, .apply_silu = tc.silu, .pdl_dependent = false};

        if (!tc.split) {
            CanaryDeviceBuffer out_c(dev.device_id(),
                                     static_cast<std::size_t>(tc.C) * tc.T * sizeof(std::uint16_t));
            Tensor dout(out_c.span(), DType::BF16, {tc.C, tc.T});
            causal_conv1d_silu(dx.tensor, dw.tensor, state_in_arg, state_out_arg, dout, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(out_c.verify_guards());

            auto got_out = download_vec<std::uint16_t>(dout.data, static_cast<std::size_t>(tc.C) * tc.T);
            auto stats   = compare_bf16_vs_f64(got_out, ref_out);
            CHECK(stats.rel_l2 < 5.0e-3);
            CHECK(stats.max_abs < 3.0e-2);
        } else {
            auto o0 = alloc_tensor(dev, DType::BF16, {tc.c0, tc.T});
            auto o1 = alloc_tensor(dev, DType::BF16, {tc.c1, tc.T});
            auto o2 = alloc_tensor(dev, DType::BF16, {tc.c2, tc.T});
            causal_conv1d_silu(dx.tensor, dw.tensor, state_in_arg, state_out_arg,
                               CausalConvSplitOutputs{o0.tensor, o1.tensor, o2.tensor}, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            auto g0 = download_vec<std::uint16_t>(o0.tensor.data, static_cast<std::size_t>(tc.c0) * tc.T);
            auto g1 = download_vec<std::uint16_t>(o1.tensor.data, static_cast<std::size_t>(tc.c1) * tc.T);
            auto g2 = download_vec<std::uint16_t>(o2.tensor.data, static_cast<std::size_t>(tc.c2) * tc.T);
            std::vector<std::uint16_t> merged(static_cast<std::size_t>(tc.C) * tc.T);
            for (std::int32_t t = 0; t < tc.T; ++t) {
                for (std::int32_t c = 0; c < tc.c0; ++c)
                    merged[t * tc.C + c] = g0[t * tc.c0 + c];
                for (std::int32_t c = 0; c < tc.c1; ++c)
                    merged[t * tc.C + tc.c0 + c] = g1[t * tc.c1 + c];
                for (std::int32_t c = 0; c < tc.c2; ++c)
                    merged[t * tc.C + tc.c0 + tc.c1 + c] = g2[t * tc.c2 + c];
            }
            auto stats = compare_bf16_vs_f64(merged, ref_out);
            CHECK(stats.rel_l2 < 5.0e-3);
            CHECK(stats.max_abs < 3.0e-2);
        }

        auto got_so = download_vec<std::uint16_t>(state_out_arg.data, static_cast<std::size_t>(tc.C) * 3);
        CHECK(got_so == ref_so);
    }
}

TEST_CASE("causal_conv1d_silu batched & record: valid_columns, CoW, zero-init, read-only state, graph capture") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    const std::int32_t C = 256, W = 5, B = 6;
    const std::vector<std::int32_t> valid = {0, 1, 2, 3, 5, 4};
    // Mix of in-place (0->0), CoW (1->6, 2->7), zero-init (-1->8, -1->9), in-place (5->5)
    const std::vector<std::int32_t> src_slots = {0, 1, 2, -1, -1, 5};
    const std::vector<std::int32_t> dst_slots = {0, 6, 7, 8, 9, 5};
    auto arena = make_state_arena(dev, 10, 2, C, {128, 128, 1, 1}, DType::FP32, src_slots, dst_slots);

    const auto hx = make_host_bf16(static_cast<std::size_t>(C) * W * B, 401, 0.7F);
    const auto hw = make_host_bf16(static_cast<std::size_t>(C) * 4, 402, 0.4F);
    std::vector<double> w_ref(static_cast<std::size_t>(C) * 4);
    for (std::size_t i = 0; i < w_ref.size(); ++i) w_ref[i] = common::bf16_bits_to_float(hw[i]);

    std::vector<std::vector<std::uint16_t>> init_states(10);
    for (int s = 0; s < 10; ++s) {
        init_states[s] = make_host_bf16(static_cast<std::size_t>(C) * 3, 500 + s, 0.5F);
        h2d_sync(arena.slot_conv_ptr(s, 1), init_states[s].data(),
                 init_states[s].size() * sizeof(std::uint16_t));
    }

    auto dx = upload_bf16(dev, {C, W, B}, hx);
    auto dw = upload_bf16(dev, {C, 4}, hw);
    auto dv = upload_i32(dev, {B}, valid);

    // 1. Test Record first (must keep source slots bit-identical!)
    auto drec = alloc_tensor(dev, DType::BF16, {C, W, B});
    auto dro  = alloc_tensor(dev, DType::BF16, {C, W, B});
    causal_conv1d_silu_record(dx.tensor, dw.tensor, arena.conv_view(1, B), dv.tensor, drec.tensor,
                              dro.tensor, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    auto got_rec = download_vec<std::uint16_t>(drec.tensor.data, static_cast<std::size_t>(C) * W * B);
    auto got_ro  = download_vec<std::uint16_t>(dro.tensor.data, static_cast<std::size_t>(C) * W * B);
    for (int s : {0, 1, 2, 5}) {
        auto after = download_vec<std::uint16_t>(arena.slot_conv_ptr(s, 1), static_cast<std::size_t>(C) * 3);
        CHECK(after == init_states[s]); // strictly read-only!
    }

    // 2. Test Batched update via CUDA Graph capture & replay
    auto dout = alloc_tensor(dev, DType::BF16, {C, W, B});
    auto view = arena.conv_view(1, B);
    capture_and_replay_graph(cuda_stream_of(exec), [&] {
        causal_conv1d_silu(dx.tensor, dw.tensor, view, dv.tensor, dout.tensor, exec);
    });

    auto got_out = download_vec<std::uint16_t>(dout.tensor.data, static_cast<std::size_t>(C) * W * B);
    CHECK(got_out == got_ro); // record output bit-identical to update output!

    for (int b = 0; b < B; ++b) {
        const int vlen = valid[b];
        std::vector<std::uint16_t> empty_si;
        const std::span<const std::uint16_t> si_span =
            src_slots[b] < 0 ? std::span<const std::uint16_t>(empty_si)
                             : std::span<const std::uint16_t>(init_states[src_slots[b]]);
        std::vector<std::uint16_t> ref_so;
        std::vector<double> ref_o;
        if (vlen > 0) {
            std::span<const std::uint16_t> xb(
                hx.data() + static_cast<std::size_t>(b) * W * C,
                static_cast<std::size_t>(vlen) * C);
            common::reference_causal_conv1d_f64(xb, w_ref, si_span, C, vlen, 4, true, ref_so, ref_o);
            std::vector<std::uint16_t> got_b(
                got_out.begin() + static_cast<std::size_t>(b) * W * C,
                got_out.begin() + static_cast<std::size_t>(b) * W * C + static_cast<std::size_t>(vlen) * C);
            auto st = compare_bf16_vs_f64(got_b, ref_o);
            CHECK(st.rel_l2 < 5.0e-3);
            // Verify conv_record holds exact x for valid columns
            for (std::size_t i = 0; i < static_cast<std::size_t>(vlen) * C; ++i) {
                CHECK(got_rec[static_cast<std::size_t>(b) * W * C + i] == xb[i]);
            }
            auto got_so = download_vec<std::uint16_t>(arena.slot_conv_ptr(dst_slots[b], 1),
                                                      static_cast<std::size_t>(C) * 3);
            CHECK(got_so == ref_so);
        }
        // Tail columns [vlen, W) must be exact BF16 +0
        for (int t = vlen; t < W; ++t) {
            for (int c = 0; c < C; ++c) {
                CHECK(got_out[(static_cast<std::size_t>(b) * W + t) * C + c] == 0x0000U);
            }
        }
    }
}

TEST_CASE("causal_conv1d_silu ragged: empty + short + long segments, split, CoW, zero-init") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    const std::int32_t C = 512;
    const std::vector<std::int32_t> lens = {0, 1, 2, 3, 17, 130};
    const std::int32_t S                 = static_cast<std::int32_t>(lens.size());
    std::vector<std::int32_t> cu(S + 1, 0);
    for (int s = 0; s < S; ++s) cu[s + 1] = cu[s] + lens[s];
    const std::int32_t N = cu.back();

    const std::vector<std::int32_t> src_slots = {0, -1, 2, 3, 4, -1};
    const std::vector<std::int32_t> dst_slots = {6, 7, 2, 8, 9, 5};
    auto arena = make_state_arena(dev, 10, 1, C, {128, 128, 1, 1}, DType::FP32, src_slots, dst_slots);

    std::vector<std::vector<std::uint16_t>> init_s(10);
    for (int s = 0; s < 10; ++s) {
        init_s[s] = make_host_bf16(static_cast<std::size_t>(C) * 3, 600 + s, 0.5F);
        h2d_sync(arena.slot_conv_ptr(s, 0), init_s[s].data(), init_s[s].size() * sizeof(std::uint16_t));
    }
    const auto hx = make_host_bf16(static_cast<std::size_t>(C) * N, 650, 0.7F);
    const auto hw = make_host_bf16(static_cast<std::size_t>(C) * 4, 651, 0.4F);
    std::vector<double> w_ref(static_cast<std::size_t>(C) * 4);
    for (std::size_t i = 0; i < w_ref.size(); ++i) w_ref[i] = common::bf16_bits_to_float(hw[i]);

    auto dx  = upload_bf16(dev, {C, N}, hx);
    auto dw  = upload_bf16(dev, {C, 4}, hw);
    auto dcu = upload_i32(dev, {S + 1}, cu);
    auto o0  = alloc_tensor(dev, DType::BF16, {128, N});
    auto o1  = alloc_tensor(dev, DType::BF16, {128, N});
    auto o2  = alloc_tensor(dev, DType::BF16, {256, N});

    RaggedBatchView rb{.cu_seqlens = dcu.tensor, .table_rows = {}, .positions = {}, .num_seqs = S, .total_tokens = N, .max_seqlen = 130};
    causal_conv1d_silu(dx.tensor, dw.tensor, rb, arena.conv_view(0, S),
                       CausalConvSplitOutputs{o0.tensor, o1.tensor, o2.tensor}, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    auto g0 = download_vec<std::uint16_t>(o0.tensor.data, static_cast<std::size_t>(128) * N);
    auto g1 = download_vec<std::uint16_t>(o1.tensor.data, static_cast<std::size_t>(128) * N);
    auto g2 = download_vec<std::uint16_t>(o2.tensor.data, static_cast<std::size_t>(256) * N);

    for (int s = 0; s < S; ++s) {
        if (lens[s] == 0) {
            // Segment 0 is empty CoW (0->6): state_out should match state_in (slot 0)
            auto got_so = download_vec<std::uint16_t>(arena.slot_conv_ptr(dst_slots[s], 0),
                                                      static_cast<std::size_t>(C) * 3);
            CHECK(got_so == init_s[src_slots[s]]);
            continue;
        }
        std::vector<std::uint16_t> empty_si;
        const std::span<const std::uint16_t> si =
            src_slots[s] < 0 ? std::span<const std::uint16_t>(empty_si)
                             : std::span<const std::uint16_t>(init_s[src_slots[s]]);
        std::span<const std::uint16_t> xs(hx.data() + static_cast<std::size_t>(cu[s]) * C,
                                          static_cast<std::size_t>(lens[s]) * C);
        std::vector<std::uint16_t> ref_so;
        std::vector<double> ref_o;
        common::reference_causal_conv1d_f64(xs, w_ref, si, C, lens[s], 4, true, ref_so, ref_o);

        std::vector<std::uint16_t> got_seg(static_cast<std::size_t>(lens[s]) * C);
        for (int t = 0; t < lens[s]; ++t) {
            const int gt = cu[s] + t;
            for (int c = 0; c < 128; ++c) got_seg[t * C + c] = g0[gt * 128 + c];
            for (int c = 0; c < 128; ++c) got_seg[t * C + 128 + c] = g1[gt * 128 + c];
            for (int c = 0; c < 256; ++c) got_seg[t * C + 256 + c] = g2[gt * 256 + c];
        }
        auto st = compare_bf16_vs_f64(got_seg, ref_o);
        CHECK(st.rel_l2 < 5.0e-3);

        auto got_so = download_vec<std::uint16_t>(arena.slot_conv_ptr(dst_slots[s], 0),
                                                  static_cast<std::size_t>(C) * 3);
        CHECK(got_so == ref_so);
    }
}

TEST_CASE("causal_conv1d_silu negative validation checks") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    auto x    = alloc_tensor(dev, DType::BF16, {64, 4});
    auto w    = alloc_tensor(dev, DType::BF16, {64, 4});
    auto s    = alloc_tensor(dev, DType::BF16, {64, 3});
    auto o    = alloc_tensor(dev, DType::BF16, {64, 4});
    CHECK_THROWS_AS(causal_conv1d_silu(x.tensor, w.tensor, s.tensor, s.tensor, o.tensor, exec,
                                       CausalConvOptions{.width = 3}),
                    std::invalid_argument);
    auto o_bad = alloc_tensor(dev, DType::BF16, {32, 4});
    CHECK_THROWS_AS(
        causal_conv1d_silu(x.tensor, w.tensor, s.tensor, s.tensor,
                           CausalConvSplitOutputs{o_bad.tensor, o_bad.tensor, o_bad.tensor}, exec),
        std::invalid_argument);
}


TEST_CASE("dynamic_grouped_conv side 0/1, residual in/out-of-place, valid_columns, PDL + Graph") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    auto run_case = [&](int H, int W, int B, int group_size, int side, bool combined_delta,
                        bool with_res, bool inplace_res, bool with_valid, bool pdl_dep,
                        bool use_graph) {
        const int G = H / group_size;
        const std::uint64_t seed =
            77000ULL + H * 7ULL + W * 13ULL + B * 29ULL + side * 101ULL + (with_res ? 3 : 0);
        auto hx    = make_host_bf16(static_cast<std::size_t>(H) * W * B, seed + 1, 0.5F);
        auto hbase = make_host_bf16(static_cast<std::size_t>(H) * 2 * 2, seed + 2, 0.5F);
        const int d_rows = combined_delta ? (4 * G) : (2 * G);
        auto hdel  = make_host_bf16(static_cast<std::size_t>(d_rows) * W * B, seed + 3, 0.3F);
        auto hres  = make_host_bf16(static_cast<std::size_t>(H) * W * B, seed + 4, 0.5F);
        std::vector<std::int32_t> hvalid(B);
        for (int b = 0; b < B; ++b) { hvalid[b] = std::max(1, W - (b % W)); }

        // CPU fp64 reference
        std::vector<double> ref(static_cast<std::size_t>(H) * W * B, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < W; ++i) {
                const std::size_t col = static_cast<std::size_t>(b) * W + i;
                if (with_valid && i >= hvalid[b]) {
                    for (int h = 0; h < H; ++h) {
                        ref[col * H + h] = with_res ? common::bf16_bits_to_float(hres[col * H + h]) : 0.0;
                    }
                    continue;
                }
                const std::size_t b0_off = static_cast<std::size_t>(side) * 2 * H;
                const std::size_t b1_off = b0_off + H;
                const std::size_t d_off  = col * d_rows + (combined_delta ? (side * 2 * G) : 0);
                for (int h = 0; h < H; ++h) {
                    const int g = h / group_size;
                    const double w0 = common::bf16_bits_to_float(hbase[b0_off + h]) +
                                      common::bf16_bits_to_float(hdel[d_off + g]);
                    double acc = w0 * common::bf16_bits_to_float(hx[col * H + h]);
                    if (i > 0) {
                        const double w1 = common::bf16_bits_to_float(hbase[b1_off + h]) +
                                          common::bf16_bits_to_float(hdel[d_off + G + g]);
                        acc += w1 * common::bf16_bits_to_float(hx[(col - 1) * H + h]);
                    }
                    if (with_res) { acc += common::bf16_bits_to_float(hres[col * H + h]); }
                    ref[col * H + h] = acc;
                }
            }
        }

        auto dx    = upload_bf16(dev, {H, W, B}, hx);
        auto dbase = upload_bf16(dev, {H, 2, 2}, hbase);
        auto ddel  = upload_bf16(dev, {d_rows, W, B}, hdel);
        auto dres  = upload_bf16(dev, {H, W, B}, hres);
        auto dout  = alloc_tensor(dev, DType::BF16, {H, W, B});
        auto dval  = alloc_tensor(dev, DType::I32, {B});
        CUDA_CHECK(cudaMemcpy(dval.tensor.data, hvalid.data(),
                              static_cast<std::size_t>(B) * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));

        Tensor& out_ref = (with_res && inplace_res) ? dres.tensor : dout.tensor;
        DynamicGroupedConvOptions opts{};
        opts.group_size    = group_size;
        opts.side          = side;
        opts.residual      = with_res ? &dres.tensor : nullptr;
        opts.valid_columns = with_valid ? &dval.tensor : nullptr;
        opts.pdl_dependent = pdl_dep;

        if (use_graph) {
            cudaGraph_t graph{};
            cudaGraphExec_t graph_exec{};
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
            dynamic_grouped_conv(dx.tensor, dbase.tensor, ddel.tensor, out_ref, exec, opts);
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(graph_exec, cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            dynamic_grouped_conv(dx.tensor, dbase.tensor, ddel.tensor, out_ref, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }

        auto got = download_vec<std::uint16_t>(out_ref.data, static_cast<std::size_t>(H) * W * B);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 5.0e-3);
    };

    // Real DFlash2 Qwen3.8-27B geometry (H=5120, W=8, B=4, group_size=16)
    run_case(5120, 8, 4, 16, 0, true, false, false, false, false, false);
    run_case(5120, 8, 4, 16, 1, true, true, false, false, true, false);
    run_case(5120, 8, 4, 16, 1, false, true, true, true, true, true);
    // Non-aligned / small group_size scalar & non-8-group path
    run_case(60, 4, 3, 4, 0, true, false, false, true, false, false);
    run_case(64, 5, 2, 4, 1, false, true, true, false, false, false);
}

} // TEST_SUITE
