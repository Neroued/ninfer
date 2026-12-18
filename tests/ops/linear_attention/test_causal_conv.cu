#include "cuda_bridge.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "../common/poison_arena.cuh"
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
        {307, 17, false, true, 0, false, 0, 0, 0},     // odd non-multiple-of-8 channels
        {307, 130, true, false, 1, true, 37, 51, 219}, // unaligned 3-way split
        {4096, 25, false, true, 1, true, 1024, 1024, 2048},
        {2048, 64, false, true, 0, true, 512, 512, 1024},
        {2048, 131, true, true, 1, true, 512, 512, 1024},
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
            test_poison::poison_bf16_qnan(out_c.span(), cuda_stream_of(exec));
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

    auto run = [&](int C, int W, const std::vector<int>& valid, bool split, bool alias_edges = false) {
        INFO("C=" << C << " W=" << W << " split=" << split);
        const int B = static_cast<int>(valid.size());
        std::vector<int> src(B), dst(B);
        for (int b = 0; b < B; ++b) {
            src[b] = b % 2 ? b : -1;
            dst[b] = b == 1 ? b : B + b;
        }
        if (valid.front() == 0 && valid.back() == 0) {
            src.front() = 0;
            src.back() = B - 1;
            if (alias_edges) {
                dst.front() = src.front();
                dst.back() = src.back();
            }
        }
        auto arena = make_state_arena(dev, 2 * B, 2, C, {128, 128, 1, 1}, DType::FP32, src, dst);
        test_poison::poison_bf16_qnan(arena.arena);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        std::vector<std::vector<std::uint16_t>> history(B);
        for (int b = 0; b < B; ++b) {
            if (src[b] < 0) { continue; }
            history[b] = make_host_bf16(C * 3, 500 + b, 0.5F);
            h2d_sync(arena.slot_conv_ptr(src[b], 1), history[b].data(), C * 3 * sizeof(std::uint16_t));
        }

        auto hx = make_host_bf16(C * W * B, 401, 0.7F);
        poison_padding(hx, W, valid);
        const auto hw = make_host_bf16(C * 4, 402, 0.4F);
        const auto weights = bf16_to_f64_vec(hw);
        auto dx = upload_bf16(dev, {C, W, B}, hx);
        auto dw = upload_bf16(dev, {C, 4}, hw);
        auto dv = upload_i32(dev, {B}, valid);
        auto view = arena.conv_view(1, B);
        const auto before = download_vec<std::byte>(arena.arena.data(), arena.arena.size());

        // Record first, then update from the same history. Re-poison every output.
        for (bool record : {true, false}) {
            CAPTURE(record);
            auto rec = alloc_tensor(dev, DType::BF16, {C, W, B});
            std::vector<OwnedTensor> parts;
            const int n = C / 4;
            const auto sizes = split ? std::vector<int>{n, n, C - 2 * n} : std::vector<int>{C};
            for (int count : sizes) {
                parts.push_back(alloc_tensor(dev, DType::BF16, {count, W, B}));
            }
            capture_and_replay_graph(cuda_stream_of(exec), [&] {
                auto launch = [&](auto& out) {
                    if (record) {
                        causal_conv1d_silu_record(dx.tensor, dw.tensor, view, dv.tensor, rec.tensor,
                                                  out, exec);
                    } else {
                        causal_conv1d_silu(dx.tensor, dw.tensor, view, dv.tensor, out, exec);
                    }
                };
                if (split) {
                    CausalConvSplitOutputs out{parts[0].tensor, parts[1].tensor, parts[2].tensor};
                    launch(out);
                } else {
                    launch(parts[0].tensor);
                }
            });
            const auto after = download_vec<std::byte>(arena.arena.data(), arena.arena.size());
            if (record) { CHECK(after == before); }
            std::vector<std::uint16_t> got(hx.size());
            int channel = 0;
            for (const auto& part : parts) {
                const int count = part.tensor.ne[0];
                auto values = download_vec<std::uint16_t>(part.tensor.data, count * W * B);
                for (int col = 0; col < W * B; ++col) {
                    std::copy_n(values.begin() + col * count, count, got.begin() + col * C + channel);
                }
                channel += count;
            }

            const auto saved = download_vec<std::uint16_t>(rec.tensor.data, hx.size());
            for (int b = 0; b < B; ++b) {
                CAPTURE(b);
                const int first = b * W * C;
                const int end = first + valid[b] * C;
                CHECK(std::all_of(got.begin() + end, got.begin() + first + W * C,
                                  [](auto x) { return x == 0x0000U; }));
                if (src[b] >= 0 && src[b] != dst[b]) {
                    CHECK(download_vec<std::uint16_t>(arena.slot_conv_ptr(src[b], 1), C * 3) == history[b]);
                }
                if (!valid[b]) {
                    const auto offset = dst[b] * arena.image_bytes;
                    CHECK(std::equal(before.begin() + offset, before.begin() + offset + arena.image_bytes,
                                     after.begin() + offset));
                    continue;
                }
                const auto input = std::span(hx).subspan(first, end - first);
                std::vector<std::uint16_t> tail;
                std::vector<double> ref;
                common::reference_causal_conv1d_f64(input, weights, history[b], C, valid[b], 4,
                                                     true, tail, ref);
                const std::vector<std::uint16_t> live(got.begin() + first, got.begin() + end);
                CHECK(compare_bf16_vs_f64(live, ref).rel_l2 < 5.0e-3);
                if (record) {
                    CHECK(std::equal(input.begin(), input.end(), saved.begin() + first));
                } else {
                    CHECK(download_vec<std::uint16_t>(arena.slot_conv_ptr(dst[b], 1), C * 3) == tail);
                }
            }
        }
    };
    for (bool split : {false, true}) {
        for (int channels : {256, 259}) {
            run(channels, 4, {0, 1, 2, 4}, split);
            run(channels, 1, {0, 1}, split);
            for (bool alias : {false, true}) {
                run(channels, 1, {0, 1, 0}, split, alias);
                run(channels, 4, {0, 2, 4, 3, 0}, split, alias);
            }
        }
        run(256, 5, {0, 1, 2, 3, 5, 4}, split);
    }
}

TEST_CASE("causal_conv1d_silu ragged: empty + short + long segments, split, CoW, zero-init") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    auto run = [&](int C, const std::vector<int>& lens) {
        const std::int32_t S                 = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(S + 1, 0);
        for (int s = 0; s < S; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t N = cu.back();

        const std::vector<std::int32_t> src_slots = {0, -1, 2, 3, 4, -1};
        const std::vector<std::int32_t> dst_slots = {6, 7, 2, 8, 9, 5};
        auto arena = make_state_arena(dev, 10, 1, C, {128, 128, 1, 1}, DType::FP32, src_slots, dst_slots);

        std::vector<std::vector<std::uint16_t>> init_s(10);
        test_poison::poison_u8_ff(arena.arena);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        for (int s : src_slots) {
            if (s < 0) { continue; }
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
        auto o2  = alloc_tensor(dev, DType::BF16, {C - 256, N});

        RaggedBatchView rb{dcu.tensor, {}, {}, S, N, *std::max_element(lens.begin(), lens.end())};
        causal_conv1d_silu(dx.tensor, dw.tensor, rb, arena.conv_view(0, S),
                           CausalConvSplitOutputs{o0.tensor, o1.tensor, o2.tensor}, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        auto g0 = download_vec<std::uint16_t>(o0.tensor.data, static_cast<std::size_t>(128) * N);
        auto g1 = download_vec<std::uint16_t>(o1.tensor.data, static_cast<std::size_t>(128) * N);
        auto g2 = download_vec<std::uint16_t>(o2.tensor.data, static_cast<std::size_t>(C - 256) * N);

        for (int s = 0; s < S; ++s) {
            if (lens[s] == 0) {
                // A compact empty segment transfers its history to the destination.
                auto got_so = download_vec<std::uint16_t>(arena.slot_conv_ptr(dst_slots[s], 0),
                                                          static_cast<std::size_t>(C) * 3);
                if (src_slots[s] < 0) {
                    CHECK(std::all_of(got_so.begin(), got_so.end(), [](auto x) { return x == 0; }));
                } else {
                    CHECK(got_so == init_s[src_slots[s]]);
                }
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
                std::copy_n(g2.begin() + gt * (C - 256), C - 256, got_seg.begin() + t * C + 256);
            }
            auto st = compare_bf16_vs_f64(got_seg, ref_o);
            CHECK(st.rel_l2 < 5.0e-3);

            auto got_so = download_vec<std::uint16_t>(arena.slot_conv_ptr(dst_slots[s], 0),
                                                      static_cast<std::size_t>(C) * 3);
            CHECK(got_so == ref_so);
        }
    };
    for (int channels : {512, 513}) {
        run(channels, {0, 1, 2, 0, 17, 130});
        run(channels, {0, 1, 2, 0, 1, 0});
        run(channels, {0, 0, 0, 1, 65, 0});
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

TEST_CASE("causal_conv1d_silu direct 256K width respects CUDA grid Y limit") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    constexpr int C = 32, W = 262144;
    auto x = alloc_tensor(dev, DType::BF16, {C, W});
    auto w = alloc_tensor(dev, DType::BF16, {C, 4});
    auto s = alloc_tensor(dev, DType::BF16, {C, 3});
    auto o = alloc_tensor(dev, DType::BF16, {C, W});
    CUDA_CHECK(cudaMemsetAsync(x.buf.data(), 0, x.buf.size(), cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemsetAsync(w.buf.data(), 0, w.buf.size(), cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemsetAsync(s.buf.data(), 0, s.buf.size(), cuda_stream_of(exec)));
    CHECK_NOTHROW(causal_conv1d_silu(x.tensor, w.tensor, s.tensor, s.tensor, o.tensor, exec));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
}


} // TEST_SUITE
