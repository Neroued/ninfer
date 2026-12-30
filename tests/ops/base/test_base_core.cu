#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/normalization.h"
#include "common/testing/base/reference.h"
#include "common/target_hardware.h"
#include "common/testing/linear/weight_factory.h"

#include <cuda_fp16.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

TEST_CASE("elementwise: residual_add, scaled_residual_add, add_bias, silu_mul, sigmoid_mul, gelu, softcap, cast, sum_contributions, scalars/positions") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // Test both aligned vec8 (D=512, T=17) and odd unaligned scalar fallback (D=77, T=5)
    for (const auto& [d, t] : std::vector<std::pair<int, int>>{{512, 17}, {77, 5}}) {
        const std::size_t n = static_cast<std::size_t>(d) * t;
        auto h_x            = make_host_bf16(n, 101ULL ^ d, 1.5F);
        auto h_y            = make_host_bf16(n, 202ULL ^ d, 1.2F);
        auto h_bias         = make_host_bf16(d, 303ULL ^ d, 0.4F);

        DeviceBuffer d_y(dev0, n * 2), d_b(dev0, static_cast<std::size_t>(d) * 2);
        CanaryDeviceBuffer d_x(dev0, n * 2);
        h2d_sync(d_x.span().data, h_x.data(), n * 2);
        h2d_sync(d_y.data(), h_y.data(), n * 2);
        h2d_sync(d_b.data(), h_bias.data(), static_cast<std::size_t>(d) * 2);

        Tensor tx(d_x.span(), DType::BF16, {d, t});
        Tensor ty(d_y.span(), DType::BF16, {d, t});
        Tensor tb(d_b.span(), DType::BF16, {d});

        // 1. residual_add with scale = 0.75
        residual_add(ty, tx, exec, 0.75F);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_x.verify_guards());
        std::vector<std::uint16_t> got(n);
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_residual_add_f64(h_y, h_x, 0.75F, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);

        // 2. add_bias
        h2d_sync(tx.data, h_x.data(), n * 2);
        add_bias(tb, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
        ref.resize(n);
        for (int ti = 0; ti < t; ++ti) {
            for (int di = 0; di < d; ++di) {
                ref[static_cast<std::size_t>(ti) * d + di] =
                    static_cast<double>(bf16_bits_to_float(h_x[static_cast<std::size_t>(ti) * d + di])) +
                    static_cast<double>(bf16_bits_to_float(h_bias[di]));
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);

        // 3. silu_mul (unclamped + clamped + Graph replay)
        CanaryDeviceBuffer d_out(dev0, n * 2);
        Tensor tout(d_out.span(), DType::BF16, {d, t});
        h2d_sync(tx.data, h_x.data(), n * 2);
        capture_and_replay_graph(cuda_stream_of(exec), [&]() { silu_mul(tx, ty, tout, exec, 2.0F); });
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
        reference_silu_mul_f64(h_x, h_y, 2.0F, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);

        // 4. sigmoid_mul
        h2d_sync(tx.data, h_x.data(), n * 2);
        sigmoid_mul(ty, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
        reference_sigmoid_mul_f64(h_y, h_x, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);

        // 5. gelu Exact & Tanh (both out-of-place and in-place exact alias)
        for (const auto mode : {GeluMode::Exact, GeluMode::Tanh}) {
            h2d_sync(tx.data, h_x.data(), n * 2);
            gelu(tx, tx, mode, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
            reference_gelu_f64(h_x, mode, ref);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
        }

        // 5b. relu (out-of-place + in-place exact alias + Graph replay)
        h2d_sync(tx.data, h_x.data(), n * 2);
        capture_and_replay_graph(cuda_stream_of(exec), [&]() { relu(tx, tout, exec); });
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
        reference_relu_f64(h_x, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-6);
        relu(tx, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-6);

        // 6. logit_softcap (BF16 in-place + FP32 out-of-place)
        h2d_sync(tx.data, h_x.data(), n * 2);
        logit_softcap(tx, 3.0F, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, n * 2, cudaMemcpyDeviceToHost));
        std::vector<double> hx_d(n);
        for (std::size_t i = 0; i < n; ++i) hx_d[i] = bf16_bits_to_float(h_x[i]);
        reference_logit_softcap_f64(hx_d, 3.0F, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);

        // 7. cast FP32 -> BF16 -> FP16 -> FP32
        auto h_f32 = make_host_f32(n, 404ULL ^ d, 2.0F);
        DeviceBuffer d_f32(dev0, n * 4), d_f16(dev0, n * 2), d_f32_back(dev0, n * 4);
        h2d_sync(d_f32.data(), h_f32.data(), n * 4);
        Tensor tf32(d_f32.span(), DType::FP32, {d, t});
        Tensor tf16(d_f16.span(), DType::FP16, {d, t});
        Tensor tf32_back(d_f32_back.span(), DType::FP32, {d, t});
        cast(tf32, tout, exec);
        cast(tout, tf16, exec);
        cast(tf16, tf32_back, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<float> got_f32(n);
        CUDA_CHECK(cudaMemcpy(got_f32.data(), tf32_back.data, n * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref_f64(n);
        for (std::size_t i = 0; i < n; ++i) ref_f64[i] = h_f32[i];
        CHECK(compare_f32_vs_f64(got_f32, ref_f64).rel_l2 < 1.5e-2);
    }

    // 8. scaled_residual_add (FP32 gamma), sum_contributions (with valid_columns mask), scalars & positions
    {
        constexpr int d = 64, p = 2, tpr = 3, t = p * tpr;
        auto c0 = make_host_f32(d * t, 501ULL, 1.0F);
        auto c1 = make_host_f32(d * t, 502ULL, 1.0F);
        auto hr = make_host_bf16(d * t, 503ULL, 0.5F);
        const std::vector<std::int32_t> vc = {2, 1};
        DeviceBuffer dc0(dev0, c0.size() * 4), dc1(dev0, c1.size() * 4), dr(dev0, hr.size() * 2),
            dvc(dev0, vc.size() * 4);
        CanaryDeviceBuffer dd(dev0, hr.size() * 2);
        h2d_sync(dc0.data(), c0.data(), c0.size() * 4);
        h2d_sync(dc1.data(), c1.data(), c1.size() * 4);
        h2d_sync(dr.data(), hr.data(), hr.size() * 2);
        h2d_sync(dvc.data(), vc.data(), vc.size() * 4);
        const Tensor contribs[] = {Tensor(dc0.span(), DType::FP32, {d, t}),
                                   Tensor(dc1.span(), DType::FP32, {d, t})};
        Tensor tr(dr.span(), DType::BF16, {d, t});
        Tensor td(dd.span(), DType::BF16, {d, t});
        Tensor tvc(dvc.span(), DType::I32, {p});
        sum_contributions(contribs, &tr, td, tvc, tpr, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dd.verify_guards());
        std::vector<std::uint16_t> got(d * t);
        CUDA_CHECK(cudaMemcpy(got.data(), td.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref(d * t);
        for (int tok = 0; tok < t; ++tok) {
            const int row  = tok / tpr;
            const int col  = tok % tpr;
            const bool act = col < vc[row];
            for (int i = 0; i < d; ++i) {
                const int idx = tok * d + i;
                ref[idx]      = act ? (static_cast<double>(c0[idx]) + c1[idx] +
                                       bf16_bits_to_float(hr[idx]))
                                    : static_cast<double>(bf16_bits_to_float(hr[idx]));
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    // 9. Scalar and position integer helpers
    {
        DeviceBuffer ds0(dev0, 4), ds1(dev0, 4), ds2(dev0, 4), ds64(dev0, 8), dpos(dev0, 16 * 4);
        Tensor s0(ds0.span(), DType::I32, {1}), s1(ds1.span(), DType::I32, {1}),
            s2(ds2.span(), DType::I32, {1}), s64(ds64.span(), DType::I64, {1}),
            pos(dpos.span(), DType::I32, {16});
        memset_sync(s64.data, 0, 8);
        set_i32_scalar(s0, 7, exec);
        assign_i32_scalar(s0, s1, exec);
        increment_i32_scalar(s1, exec); // s1 = 8
        add_i32_scalars(s0, s1, s2, exec); // s2 = 15
        increment_i64_scalar(s64, exec);   // s64 = 1
        fill_i32_positions(pos, 10, exec);
        offset_i32_positions(pos, s2, pos, exec); // 25..40
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::int32_t h_s2 = 0;
        std::int64_t h_64 = 0;
        std::vector<std::int32_t> h_pos(16);
        CUDA_CHECK(cudaMemcpy(&h_s2, s2.data, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_64, s64.data, 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pos.data(), pos.data, 64, cudaMemcpyDeviceToHost));
        CHECK(h_s2 == 15);
        CHECK(h_64 == 1);
        int bad_pos = 0;
        for (int i = 0; i < 16; ++i) {
            if (h_pos[i] != 25 + i) { ++bad_pos; }
        }
        CHECK(bad_pos == 0);
    }
}

TEST_CASE("embedding: BF16, Q8_G32_FP16, Q6_G64_FP16, FP8_ROW with vocab_begin, scale, add_to, and interpolate_add") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    constexpr int vocab = 64, d = 256, tokens = 6;
    const std::vector<std::int32_t> h_ids = {100, 105, 99, 164, 163, 120}; // shard [100, 164)
    DeviceBuffer d_ids(dev0, h_ids.size() * 4);
    h2d_sync(d_ids.data(), h_ids.data(), h_ids.size() * 4);
    Tensor tids(d_ids.span(), DType::I32, {tokens});

    const auto& caps = common::target_capabilities();
    REQUIRE(!caps.embedding_qtypes.empty());
    CHECK(caps.supports_embedding(QType::BF16));
    for (const QType qt : caps.embedding_qtypes) {
        auto wb   = make_test_weight(dev, qt, vocab, d, 0x9900ULL ^ static_cast<int>(qt), 0.25F);
        auto init = make_host_bf16(static_cast<std::size_t>(d) * tokens, 0x9911ULL, 0.3F);

        CanaryDeviceBuffer d_out(dev0, static_cast<std::size_t>(d) * tokens * 2);
        h2d_sync(d_out.span().data, init.data(), init.size() * 2);
        Tensor tout(d_out.span(), DType::BF16, {d, tokens});

        const EmbeddingOptions opts{.vocab_begin = 100, .scale = 1.5F, .add_to = true};
        embedding(tids, wb.weight, tout, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(static_cast<std::size_t>(d) * tokens);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref(got.size()), row_dec(d);
        for (int ti = 0; ti < tokens; ++ti) {
            const int local_id = h_ids[ti] - opts.vocab_begin;
            const bool in_rng  = local_id >= 0 && local_id < vocab;
            if (in_rng) { decode_weight_row_f64(wb.host_view, local_id, row_dec.data()); }
            for (int di = 0; di < d; ++di) {
                const std::size_t idx = static_cast<std::size_t>(ti) * d + di;
                const double base     = static_cast<double>(bf16_bits_to_float(init[idx]));
                ref[idx]              = in_rng ? (base + row_dec[di] * opts.scale) : base;
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1.5e-2);
    }

    // embedding_interpolate_add
    {
        constexpr int d_v = 128, rows_v = 16, pts = 5;
        auto h_tab = make_host_bf16(d_v * rows_v, 801ULL, 0.5F);
        auto h_x   = make_host_bf16(d_v * pts, 802ULL, 0.4F);
        std::vector<std::int32_t> h_idx(4 * pts);
        std::vector<float> h_w(4 * pts);
        for (int p = 0; p < pts; ++p) {
            for (int c = 0; c < 4; ++c) {
                h_idx[p * 4 + c] = (p * 3 + c) % rows_v;
                h_w[p * 4 + c]   = 0.25F;
            }
        }
        DeviceBuffer dt(dev0, h_tab.size() * 2), di(dev0, h_idx.size() * 4), dw(dev0, h_w.size() * 4);
        CanaryDeviceBuffer dx(dev0, h_x.size() * 2);
        h2d_sync(dt.data(), h_tab.data(), h_tab.size() * 2);
        h2d_sync(di.data(), h_idx.data(), h_idx.size() * 4);
        h2d_sync(dw.data(), h_w.data(), h_w.size() * 4);
        h2d_sync(dx.span().data, h_x.data(), h_x.size() * 2);
        Tensor tt(dt.span(), DType::BF16, {d_v, rows_v}), ti_t(di.span(), DType::I32, {4, pts}),
            tw(dw.span(), DType::FP32, {4, pts}), tx(dx.span(), DType::BF16, {d_v, pts});
        embedding_interpolate_add(tt, ti_t, tw, tx, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dx.verify_guards());
        std::vector<std::uint16_t> got(h_x.size());
        CUDA_CHECK(cudaMemcpy(got.data(), tx.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref(h_x.size());
        for (int p = 0; p < pts; ++p) {
            for (int di_i = 0; di_i < d_v; ++di_i) {
                double acc = bf16_bits_to_float(h_x[p * d_v + di_i]);
                for (int c = 0; c < 4; ++c) {
                    acc += bf16_bits_to_float(h_tab[h_idx[p * 4 + c] * d_v + di_i]) * h_w[p * 4 + c];
                }
                ref[p * d_v + di_i] = acc;
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }
}

TEST_CASE("indexing: dtype-generic scatter/gather/concat/split/extract/remap & L3 StateImageBatchView") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. concat_features + split_features + extract_features (BF16 & I32)
    {
        constexpr int d1 = 32, d2 = 48, t = 7;
        auto h1 = make_host_bf16(d1 * t, 601ULL), h2 = make_host_bf16(d2 * t, 602ULL);
        DeviceBuffer df1(dev0, h1.size() * 2), df2(dev0, h2.size() * 2);
        CanaryDeviceBuffer dcat(dev0, (d1 + d2) * t * 2), ds1(dev0, h1.size() * 2),
            ds2(dev0, h2.size() * 2), dext(dev0, 16 * t * 2);
        h2d_sync(df1.data(), h1.data(), h1.size() * 2);
        h2d_sync(df2.data(), h2.data(), h2.size() * 2);
        Tensor t1(df1.span(), DType::BF16, {d1, t}), t2(df2.span(), DType::BF16, {d2, t}),
            tcat(dcat.span(), DType::BF16, {d1 + d2, t}),
            ts1(ds1.span(), DType::BF16, {d1, t}), ts2(ds2.span(), DType::BF16, {d2, t}),
            text(dext.span(), DType::BF16, {16, t});
        concat_features(t1, t2, tcat, exec);
        const Tensor outs[] = {ts1, ts2};
        split_features(tcat, outs, exec);
        extract_features(tcat, d1, text, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dcat.verify_guards());
        CHECK(ds1.verify_guards());
        CHECK(ds2.verify_guards());
        CHECK(dext.verify_guards());
        std::vector<std::uint16_t> g1(h1.size()), g2(h2.size()), ge(16 * t);
        CUDA_CHECK(cudaMemcpy(g1.data(), ts1.data, g1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), ts2.data, g2.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ge.data(), text.data, ge.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(g1 == h1);
        CHECK(g2 == h2);
        int ext_mismatch = 0;
        for (int ti = 0; ti < t; ++ti)
            for (int di = 0; di < 16; ++di)
                if (ge[ti * 16 + di] != h2[ti * d2 + di]) ++ext_mismatch;
        CHECK(ext_mismatch == 0);
    }

    // 2. L3 StateImageBatchView: scatter_state_field -> gather_state_field (with zero-init CoW offset & active mask)
    {
        constexpr int d = 64, batch = 4, layers = 2;
        constexpr std::size_t image_bytes = 4096;
        DeviceBuffer arena(dev0, image_bytes * 6);
        memset_sync(arena.data(), 0x33, arena.size());

        const StateFieldSlice field{
            .offset_bytes       = 256,
            .layer_stride_bytes = 512,
            .per_layer_bytes    = d * 4,
            .dtype              = DType::FP32,
            .layers             = layers,
        };
        const std::vector<std::int64_t> h_dst_off = {0, 4096, 8192, 12288};
        const std::vector<std::int64_t> h_src_off = {
            0, 4096, static_cast<std::int64_t>(context::kInvalidByteOffset), 12288};
        const std::vector<std::int32_t> h_active = {1, 0, 1, 1};
        auto h_src_f32                           = make_host_f32(d * batch, 701ULL, 1.0F);

        DeviceBuffer d_src_off(dev0, 32), d_dst_off(dev0, 32), d_act(dev0, 16),
            d_src(dev0, h_src_f32.size() * 4);
        CanaryDeviceBuffer d_out(dev0, h_src_f32.size() * 4);
        h2d_sync(d_src_off.data(), h_src_off.data(), 32);
        h2d_sync(d_dst_off.data(), h_dst_off.data(), 32);
        h2d_sync(d_act.data(), h_active.data(), 16);
        h2d_sync(d_src.data(), h_src_f32.data(), h_src_f32.size() * 4);

        StateImageBatchView state{
            .arena_base  = arena.span(),
            .src_offsets = Tensor(d_src_off.span(), DType::I64, {batch}),
            .dst_offsets = Tensor(d_dst_off.span(), DType::I64, {batch}),
            .image_bytes = image_bytes,
            .num_seqs    = batch,
        };
        Tensor tsrc(d_src.span(), DType::FP32, {d, batch});
        Tensor tact(d_act.span(), DType::I32, {batch});
        Tensor tout(d_out.span(), DType::FP32, {d, batch});

        scatter_state_field(tsrc, state, field, /*layer=*/1, Tensor{}, exec);
        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            gather_state_field(state, field, /*layer=*/1, tact, tout, exec);
        });
        CHECK(d_out.verify_guards());

        std::vector<float> got(d * batch);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 4, cudaMemcpyDeviceToHost));
        int mismatches = 0;
        for (int b = 0; b < batch; ++b) {
            const bool expect_zero = (b == 1 || b == 2); // b=1 inactive, b=2 kInvalidByteOffset
            for (int i = 0; i < d; ++i) {
                const float exp_v = expect_zero ? 0.0F : h_src_f32[b * d + i];
                if (got[b * d + i] != exp_v) { ++mismatches; }
            }
        }
        CHECK(mismatches == 0);
    }
}

TEST_CASE("normalization: packet binding permits in-place sums and a BF16 tail") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int k = 256, t = 2;
    const auto& caps = common::target_capabilities();
    const ActivationConsumerDesc consumer =
        caps.supports_linear(QType::NVFP4, QuantLayout::BlockScaleK16M128x4)
            ? ActivationConsumerDesc{QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                     ActivationPolicy::AllowA4, k, 1.0F, 1024}
            : ActivationConsumerDesc{QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                                     ActivationPolicy::AllowA8, k, 1.0F, 1024};
    const ActivationConsumerDesc consumers[] = {consumer};
    const auto plan = plan_activation_packet(consumers, t, t, {.allow_alias_bf16 = false,
                                                             .require_bf16 = true});
    const auto stride = std::max<std::size_t>(plan.packet_bytes, k * t * sizeof(std::uint16_t));
    DeviceBuffer storage(dev.device_id(), 8 * stride);
    storage.fill(0);
    auto span = [&](int i) { return storage.span().subspan(i * stride, stride); };
    Tensor x(span(0), DType::BF16, {k, t}), res(span(1), DType::BF16, {k, t}),
        gate(span(2), DType::BF16, {k, t}), weight(span(3), DType::FP32, {k}),
        sum(span(4), DType::BF16, {k, t}), bf16(span(5), DType::BF16, {k, t}),
        inv(span(6), DType::FP32, {t});
    for (bool gated : {false, true}) {
        INFO("gated=" << gated);
        RmsNormOptions opts{.write_bf16 = true, .residual = &res, .residual_out = &sum,
                            .inv_rms_out = &inv};
        auto emit = [&](MemorySpan opaque, Tensor view) {
            ActivationPacket packet{view, opaque};
            if (gated) {
                gated_rmsnorm_to_packet(x, weight, gate, NormGateKind::SiLU, plan, packet, exec, opts);
            } else {
                rmsnorm_to_packet(x, weight, plan, packet, exec, opts);
            }
            return packet;
        };
        const auto payload = span(7);
        // Both permitted in-place sums and the automatically bound BF16 tail remain valid.
        opts.residual_out = &x;
        CHECK_NOTHROW(emit(payload, bf16));
        opts.residual_out = &res;
        auto packed = emit(payload, {});
        dev.synchronize();
        CHECK(packed.bf16_view.data != nullptr);
    }
}

TEST_CASE("normalization: rmsnorm (warp/cta/generic, unit_offset, FP32 weight, residual, inv_rms, gated), layer_norm, l2norm, and structural fusions") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // Cover warp (128), CTA 256x2 (2048, 4096), CTA 512x4 (5120), CTA 512x8 (20480), and generic odd (137)
    for (const auto& [d, rows] : std::vector<std::pair<int, int>>{
             {128, 13}, {137, 7}, {4097, 5}, {2048, 5}, {4096, 4}, {5120, 3}, {20480, 2}}) {
        const std::size_t n = static_cast<std::size_t>(d) * rows;
        auto h_x            = make_host_bf16(n, 1001ULL ^ d, 1.5F);
        auto h_r            = make_host_bf16(n, 1002ULL ^ d, 1.0F);
        auto h_g            = make_host_bf16(n, 1003ULL ^ d, 1.2F);
        auto h_wf32         = make_host_f32(d, 1004ULL ^ d, 0.5F);
        std::vector<double> w_f64(d);
        for (int i = 0; i < d; ++i) w_f64[i] = h_wf32[i];

        DeviceBuffer dx(dev0, n * 2), dr(dev0, n * 2), dg(dev0, n * 2), dw(dev0, d * 4);
        CanaryDeviceBuffer dout(dev0, n * 2), drout(dev0, n * 2), dinv(dev0, rows * 4);
        h2d_sync(dx.data(), h_x.data(), n * 2);
        h2d_sync(dr.data(), h_r.data(), n * 2);
        h2d_sync(dg.data(), h_g.data(), n * 2);
        h2d_sync(dw.data(), h_wf32.data(), d * 4);

        Tensor tx(dx.span(), DType::BF16, {d, rows}), tr(dr.span(), DType::BF16, {d, rows}),
            tg(dg.span(), DType::BF16, {d, rows}), tw(dw.span(), DType::FP32, {d}),
            tout(dout.span(), DType::BF16, {d, rows}), trout(drout.span(), DType::BF16, {d, rows}),
            tinv(dinv.span(), DType::FP32, {rows});

        std::vector<std::uint16_t> got(n), got_res(n);
        std::vector<float> got_inv(rows);
        std::vector<double> ref, ref_res, ref_inv;
        for (auto [res, dest] : {std::pair{&tr, &trout}, std::pair{&tr, &tr},
                                 std::pair{&tr, &tx}, std::pair{&tx, &tx}}) {
            INFO("D=" << d << " residual_out aliases x=" << (dest == &tx)
                      << " residual=" << (dest == res));
            reference_rmsnorm_f64(h_x, w_f64, d, rows, 1e-6F, true, res == &tx ? h_x : h_r,
                                  {}, false, NormGateKind::SiLU, ref, &ref_res, &ref_inv);
            rmsnorm(tx, tw, tout, exec, {.epsilon = 1e-6F, .unit_offset = true,
                                         .residual = res, .residual_out = dest, .inv_rms_out = &tinv});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(dout.verify_guards());
            CHECK(drout.verify_guards());
            CHECK(dinv.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_res.data(), dest->data, n * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_inv.data(), tinv.data, rows * 4, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
            CHECK(compare_bf16_vs_f64(got_res, ref_res).max_abs < 1e-5);
            CHECK(compare_f32_vs_f64(got_inv, ref_inv).rel_l2 < 1e-5);
            if (dest == &tr) { h2d_sync(dr.data(), h_r.data(), n * 2); }
            if (dest == &tx) { h2d_sync(dx.data(), h_x.data(), n * 2); }
        }

        // SiLU & Sigmoid gated_rmsnorm
        for (const auto gk : {NormGateKind::SiLU, NormGateKind::Sigmoid}) {
            gated_rmsnorm(tx, tw, tg, tout, gk, exec, {.epsilon = 1e-6F, .unit_offset = false});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
            reference_rmsnorm_f64(h_x, w_f64, d, rows, 1e-6F, false, {}, h_g, true, gk, ref);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
        }
    }

    // Direct BF16 gains, with the rounded residual published in place.
    for (int d : {1152, 1536, 4096}) {
        CAPTURE(d);
        constexpr int rows  = 7;
        const std::size_t n = d * rows;
        const auto x        = make_host_bf16(n, 1301, 1.5F);
        const auto r        = make_host_bf16(n, 1302, 1.0F);
        const auto w        = make_host_bf16(d, 1303, 1.2F);
        const auto b        = make_host_bf16(d, 1304, 0.2F);
        DeviceBuffer dx(dev0, n * 2), dr(dev0, n * 2), dw(dev0, d * 2), db(dev0, d * 2);
        CanaryDeviceBuffer out(dev0, n * 2);
        h2d_sync(dx.data(), x.data(), n * 2);
        h2d_sync(dr.data(), r.data(), n * 2);
        h2d_sync(dw.data(), w.data(), d * 2);
        h2d_sync(db.data(), b.data(), d * 2);
        Tensor tx(dx.span(), DType::BF16, {d, rows}), tr(dr.span(), DType::BF16, {d, rows}),
            tw(dw.span(), DType::BF16, {d}), tb(db.span(), DType::BF16, {d}),
            tout(out.span(), DType::BF16, {d, rows});
        std::vector<double> wd(d), bd(d), ref, ref_res;
        for (int i = 0; i < d; ++i) {
            wd[i] = bf16_bits_to_float(w[i]);
            bd[i] = bf16_bits_to_float(b[i]);
        }
        std::vector<std::uint16_t> got(n);
        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            rmsnorm(tx, tw, tout, exec, {.residual = &tr, .residual_out = &tr});
        });
        reference_rmsnorm_f64(x, wd, d, rows, 1e-6F, false, r, {}, false, NormGateKind::SiLU, ref,
                              &ref_res);
        CUDA_CHECK(cudaMemcpy(got.data(), tr.data, n * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref_res).max_abs < 1e-5);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 0.003);
        CHECK(out.verify_guards());

        capture_and_replay_graph(cuda_stream_of(exec), [&]() {
            layer_norm(tx, tw, &tb, tout, exec, {.epsilon = 1e-6F});
        });
        reference_layer_norm_f64(x, wd, bd, d, rows, 1e-6F, {}, {}, ref);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 0.003);
        CHECK(out.verify_guards());
    }

    // LayerNorm (+ scaled_residual_add) & L2Norm
    for (auto [d, rows] : {std::pair{256, 9}, std::pair{4097, 5}}) {
        const std::size_t n = d * rows;
        auto h_x = make_host_bf16(n, 2001ULL, 1.5F), h_r = make_host_bf16(n, 2002ULL, 1.0F);
        auto h_w = make_host_f32(d, 2003ULL, 0.8F), h_b = make_host_f32(d, 2004ULL, 0.2F),
             h_g = make_host_f32(d, 2005ULL, 0.6F);
        DeviceBuffer dx(dev0, n * 2), dr(dev0, n * 2), dw(dev0, d * 4), db(dev0, d * 4),
            dg(dev0, d * 4);
        CanaryDeviceBuffer dout(dev0, n * 2), drout(dev0, n * 2);
        h2d_sync(dx.data(), h_x.data(), n * 2);
        h2d_sync(dr.data(), h_r.data(), n * 2);
        h2d_sync(dw.data(), h_w.data(), d * 4);
        h2d_sync(db.data(), h_b.data(), d * 4);
        h2d_sync(dg.data(), h_g.data(), d * 4);
        Tensor tx(dx.span(), DType::BF16, {d, rows}), tr(dr.span(), DType::BF16, {d, rows}),
            tw(dw.span(), DType::FP32, {d}), tb(db.span(), DType::FP32, {d}),
            tg(dg.span(), DType::FP32, {d}), tout(dout.span(), DType::BF16, {d, rows}),
            trout(drout.span(), DType::BF16, {d, rows});

        std::vector<std::uint16_t> got(n), got_r(n);
        std::vector<double> wd(h_w.begin(), h_w.end()), bd(h_b.begin(), h_b.end()),
            gd(h_g.begin(), h_g.end()), ref, ref_r;
        reference_layer_norm_f64(h_x, wd, bd, d, rows, 1e-5F, h_r, gd, ref, &ref_r);
        for (auto* dest : {&trout, &tr}) {
            layer_norm(tx, tw, &tb, tout, exec,
                       {.epsilon = 1e-5F, .residual = &tr, .residual_gamma = &tg, .residual_out = dest});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(dout.verify_guards());
            CHECK(drout.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_r.data(), dest->data, n * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
            CHECK(compare_bf16_vs_f64(got_r, ref_r).max_abs < 1e-5);
        }

        l2norm(tx, 1e-6F, tout, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, n * 2, cudaMemcpyDeviceToHost));
        reference_l2norm_f64(h_x, d, rows, 1e-6F, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    // Structural fusions: rmsnorm_pack_tail, paired_rmsnorm_concat, rmsnorm_gathered_features, weighted_sum_rmsnorm
    {
        constexpr int d = 192, m = 4;
        auto h_e  = make_host_bf16(d * m, 3001ULL), h_h = make_host_bf16(d * m, 3002ULL);
        auto h_ew = make_host_bf16(d, 3003ULL), h_hw = make_host_bf16(d, 3004ULL);
        const std::vector<std::int32_t> h_en = {1, 0, 1, 0};
        DeviceBuffer de(dev0, h_e.size() * 2), dh(dev0, h_h.size() * 2), dew(dev0, d * 2),
            dhw(dev0, d * 2), den(dev0, m * 4);
        CanaryDeviceBuffer dout(dev0, 2 * d * m * 2);
        h2d_sync(de.data(), h_e.data(), h_e.size() * 2);
        h2d_sync(dh.data(), h_h.data(), h_h.size() * 2);
        h2d_sync(dew.data(), h_ew.data(), d * 2);
        h2d_sync(dhw.data(), h_hw.data(), d * 2);
        h2d_sync(den.data(), h_en.data(), m * 4);
        Tensor te(de.span(), DType::BF16, {d, m}), th(dh.span(), DType::BF16, {d, m}),
            tew(dew.span(), DType::BF16, {d}), thw(dhw.span(), DType::BF16, {d}),
            ten(den.span(), DType::I32, {m}), tout(dout.span(), DType::BF16, {2 * d, m});
        paired_rmsnorm_concat(te, th, tew, thw, ten, 1e-6F, tout, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dout.verify_guards());
        std::vector<std::uint16_t> got(2 * d * m);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ewd(d), hwd(d), ref_e, ref_h;
        for (int i = 0; i < d; ++i) { ewd[i] = bf16_bits_to_float(h_ew[i]); hwd[i] = bf16_bits_to_float(h_hw[i]); }
        reference_rmsnorm_f64(h_e, ewd, d, m, 1e-6F, false, {}, {}, false, NormGateKind::SiLU, ref_e);
        reference_rmsnorm_f64(h_h, hwd, d, m, 1e-6F, false, {}, {}, false, NormGateKind::SiLU, ref_h);
        std::vector<double> ref(2 * d * m);
        for (int c = 0; c < m; ++c) {
            for (int i = 0; i < d; ++i) {
                ref[c * 2 * d + i]     = h_en[c] ? ref_e[c * d + i] : 0.0;
                ref[c * 2 * d + d + i] = ref_h[c * d + i];
            }
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    // rmsnorm_pack_tail + rmsnorm_gathered_features + weighted_sum_rmsnorm
    {
        constexpr int d = 128, w_dim = 4, b = 3, g = 2;
        auto h_in = make_host_bf16(d * w_dim * b, 3101ULL);
        auto h_w  = make_host_bf16(d, 3102ULL);
        DeviceBuffer din(dev0, h_in.size() * 2), dw(dev0, d * 2);
        CanaryDeviceBuffer dout(dev0, d * g * b * 2);
        h2d_sync(din.data(), h_in.data(), h_in.size() * 2);
        h2d_sync(dw.data(), h_w.data(), d * 2);
        Tensor tin(din.span(), DType::BF16, {d, w_dim, b}), tw(dw.span(), DType::BF16, {d}),
            tout(dout.span(), DType::BF16, {d, g * b});
        rmsnorm_pack_tail(tin, tw, 1e-6F, tout, exec, false);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dout.verify_guards());
        std::vector<std::uint16_t> got(d * g * b);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> packed_in(d * g * b);
        for (int bi = 0; bi < b; ++bi)
            for (int gi = 0; gi < g; ++gi)
                for (int di = 0; di < d; ++di)
                    packed_in[(bi * g + gi) * d + di] = h_in[(bi * w_dim + gi + 1) * d + di];
        std::vector<double> wd(d), ref;
        for (int i = 0; i < d; ++i) wd[i] = bf16_bits_to_float(h_w[i]);
        reference_rmsnorm_f64(packed_in, wd, d, g * b, 1e-6F, false, {}, {}, false,
                              NormGateKind::SiLU, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    {
        constexpr int d_loc = 96, m = 5, ranks = 3, d_full = d_loc * ranks;
        auto h_gath = make_host_bf16(d_loc * m * ranks, 3201ULL);
        auto h_gam  = make_host_bf16(d_full, 3202ULL);
        DeviceBuffer dg(dev0, h_gath.size() * 2), dgam(dev0, d_full * 2);
        CanaryDeviceBuffer dout(dev0, d_full * m * 2);
        h2d_sync(dg.data(), h_gath.data(), h_gath.size() * 2);
        h2d_sync(dgam.data(), h_gam.data(), d_full * 2);
        Tensor tg(dg.span(), DType::BF16, {d_loc, m, ranks}), tgam(dgam.span(), DType::BF16, {d_full}),
            tout(dout.span(), DType::BF16, {d_full, m});
        rmsnorm_gathered_features(tg, tgam, 1e-6F, tout, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dout.verify_guards());
        std::vector<std::uint16_t> got(d_full * m), flat(d_full * m);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        for (int col = 0; col < m; ++col)
            for (int r = 0; r < ranks; ++r)
                for (int i = 0; i < d_loc; ++i)
                    flat[col * d_full + r * d_loc + i] = h_gath[(r * m + col) * d_loc + i];
        std::vector<double> wd(d_full), ref;
        for (int i = 0; i < d_full; ++i) wd[i] = bf16_bits_to_float(h_gam[i]);
        reference_rmsnorm_f64(flat, wd, d_full, m, 1e-6F, false, {}, {}, false, NormGateKind::SiLU, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    {
        constexpr int d = 128, k_taps = 4, m = 5;
        auto h_in = make_host_bf16(d * k_taps * m, 3301ULL);
        auto h_al = make_host_f32(k_taps, 3302ULL, 0.7F);
        auto h_w  = make_host_bf16(d, 3303ULL);
        DeviceBuffer din(dev0, h_in.size() * 2), dal(dev0, k_taps * 4), dw(dev0, d * 2);
        CanaryDeviceBuffer dout(dev0, d * m * 2);
        h2d_sync(din.data(), h_in.data(), h_in.size() * 2);
        h2d_sync(dal.data(), h_al.data(), k_taps * 4);
        h2d_sync(dw.data(), h_w.data(), d * 2);
        Tensor tin(din.span(), DType::BF16, {d, k_taps, m}), tal(dal.span(), DType::FP32, {k_taps}),
            tw(dw.span(), DType::BF16, {d}), tout(dout.span(), DType::BF16, {d, m});
        weighted_sum_rmsnorm(tin, tal, tw, 1e-6F, tout, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dout.verify_guards());
        std::vector<std::uint16_t> got(d * m);
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref(d * m);
        for (int col = 0; col < m; ++col) {
            std::vector<double> mix(d, 0.0);
            double sum_sq = 0.0;
            for (int i = 0; i < d; ++i) {
                for (int kt = 0; kt < k_taps; ++kt) {
                    mix[i] += static_cast<double>(h_al[kt]) *
                              bf16_bits_to_float(h_in[(col * k_taps + kt) * d + i]);
                }
                sum_sq += mix[i] * mix[i];
            }
            const double inv = 1.0 / std::sqrt(sum_sq / d + 1e-6);
            for (int i = 0; i < d; ++i) ref[col * d + i] = mix[i] * inv * bf16_bits_to_float(h_w[i]);
        }
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    // Stage 3-1: paired_rmsnorm_concat with unit_offset=true (Qwen3.5/3.6/3.8 MTP stem)
    for (const auto& [d, m] : {std::pair{256, 7}, std::pair{4096, 7}, std::pair{4096, 16}}) {
        for (bool unit_off : {false, true}) {
            auto ha  = make_host_bf16(d * m, 3401ULL + (unit_off ? 10 : 0));
            auto hb  = make_host_bf16(d * m, 3402ULL + (unit_off ? 10 : 0));
            auto hwa = make_host_bf16(d, 3403ULL);
            auto hwb = make_host_bf16(d, 3404ULL);
            DeviceBuffer da(dev0, ha.size() * 2), db(dev0, hb.size() * 2),
                dwa(dev0, hwa.size() * 2), dwb(dev0, hwb.size() * 2);
            CanaryDeviceBuffer dout(dev0, 2 * d * m * 2);
            h2d_sync(da.data(), ha.data(), ha.size() * 2);
            h2d_sync(db.data(), hb.data(), hb.size() * 2);
            h2d_sync(dwa.data(), hwa.data(), hwa.size() * 2);
            h2d_sync(dwb.data(), hwb.data(), hwb.size() * 2);
            std::vector<std::int32_t> hen(m, 1);
            for (int i = 1; i < m; i += 3) { hen[i] = 0; }
            DeviceBuffer den(dev0, hen.size() * sizeof(std::int32_t));
            h2d_sync(den.data(), hen.data(), hen.size() * sizeof(std::int32_t));
            Tensor ta(da.span(), DType::BF16, {d, m}), tb(db.span(), DType::BF16, {d, m}),
                twa(dwa.span(), DType::BF16, {d}), twb(dwb.span(), DType::BF16, {d}),
                ten(den.span(), DType::I32, {m}), tout(dout.span(), DType::BF16, {2 * d, m});
            paired_rmsnorm_concat(ta, tb, twa, twb, ten, 1e-6F, tout, exec, unit_off);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(dout.verify_guards());
            std::vector<std::uint16_t> got(2 * d * m);
            CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> wa_d(d), wb_d(d), ref_a, ref_b;
            for (int i = 0; i < d; ++i) {
                wa_d[i] = bf16_bits_to_float(hwa[i]);
                wb_d[i] = bf16_bits_to_float(hwb[i]);
            }
            reference_rmsnorm_f64(ha, wa_d, d, m, 1e-6F, unit_off, {}, {}, false,
                                  NormGateKind::SiLU, ref_a);
            reference_rmsnorm_f64(hb, wb_d, d, m, 1e-6F, unit_off, {}, {}, false,
                                  NormGateKind::SiLU, ref_b);
            std::vector<double> ref(2 * d * m);
            for (int col = 0; col < m; ++col) {
                for (int i = 0; i < d; ++i) {
                    ref[col * (2 * d) + i]     = hen[col] ? ref_a[col * d + i] : 0.0;
                    ref[col * (2 * d) + d + i] = ref_b[col * d + i];
                }
            }
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
        }
    }
}

TEST_CASE("indexing: vision_unfold_3x3 bit-exact C-order [C, 3, 3] single/multi-image & graph replay") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    struct UnfoldCase {
        std::int32_t C;
        std::vector<std::int32_t> grid_hw;
        bool graph;
    };
    const std::vector<UnfoldCase> cases = {
        {1024, {12, 12}, false},                                   // Exact multiple of 3, single image
        {1024, {13, 14}, true},                                    // Non-divisible right+bottom pad + Graph
        {1024, {1, 1, 2, 5, 7, 3, 27, 35, 64, 64}, true},          // Multi-image mixed shapes
        {17, {4, 5, 3, 2}, false},                                 // Non-vectorized odd C fallback
        {8, {1, 1, 3, 1, 1, 3, 3, 3}, false},                      // Min vec8 boundary grids
        {264, {5, 7, 6, 6}, true},                                 // Chunk + partial vec8 tail + Graph
    };

    // All-empty tensors must be an explicit no-op.
    {
        Tensor empty_in{}, empty_hw{}, empty_out{};
        CHECK_NOTHROW(vision_unfold_3x3(empty_in, empty_hw, empty_out, exec));
    }

    for (const auto& tc : cases) {
        const std::int32_t num_images = static_cast<std::int32_t>(tc.grid_hw.size() / 2);
        std::int32_t total_patches    = 0;
        std::int32_t total_out_tokens = 0;
        for (int i = 0; i < num_images; ++i) {
            const int gh = tc.grid_hw[i * 2];
            const int gw = tc.grid_hw[i * 2 + 1];
            total_patches += gh * gw;
            total_out_tokens += ((gh + 2) / 3) * ((gw + 2) / 3);
        }

        std::vector<std::uint16_t> h_in(static_cast<std::size_t>(total_patches) * tc.C);
        for (std::size_t i = 0; i < h_in.size(); ++i) {
            h_in[i] = static_cast<std::uint16_t>(((i * 2654435761ULL) >> 16) & 0xFFFFU);
            if (h_in[i] == 0U) { h_in[i] = 0x3C00U; } // Non-zero payload so padding 0x0000 is distinct!
        }

        const auto expected = reference_vision_unfold_3x3_u16(h_in, tc.grid_hw, tc.C);
        REQUIRE(expected.size() == static_cast<std::size_t>(total_out_tokens) * 9 * tc.C);

        CanaryDeviceBuffer d_in(dev0, h_in.size() * 2);
        CanaryDeviceBuffer d_hw(dev0, tc.grid_hw.size() * 4);
        CanaryDeviceBuffer d_out(dev0, expected.size() * 2);
        h2d_sync(d_in.span().data, h_in.data(), h_in.size() * 2);
        h2d_sync(d_hw.span().data, tc.grid_hw.data(), tc.grid_hw.size() * 4);
        memset_sync(d_out.span().data, 0xEE, expected.size() * 2);

        Tensor t_in(d_in.span(), DType::BF16, {tc.C, total_patches});
        Tensor t_hw(d_hw.span(), DType::I32, {2, num_images});
        Tensor t_out(d_out.span(), DType::BF16, {9 * tc.C, total_out_tokens});

        if (tc.graph) {
            capture_and_replay_graph(cuda_stream_of(exec),
                                     [&]() { vision_unfold_3x3(t_in, t_hw, t_out, exec); });
        } else {
            vision_unfold_3x3(t_in, t_hw, t_out, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }
        CHECK(d_in.verify_guards());
        CHECK(d_hw.verify_guards());
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(expected.size());
        CUDA_CHECK(cudaMemcpy(got.data(), t_out.data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(got == expected); // 100% bit-exact including 0x0000 padding!
    }
}

TEST_CASE("indexing: mean_pool_columns matches FP64 reference across exact, tail-truncated, and graph cases") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    struct PoolCase {
        std::int32_t rows;
        std::int32_t cols;
        std::int32_t group_size;
        bool graph;
    };
    const std::vector<PoolCase> cases = {
        {1152, 1024, 4, true}, // MiniCPM vit_merger 2x2 window residual
        {2048, 50, 5, false},  // Whisper Audio avg_pool1d(5) exact
        {2048, 53, 5, true},   // Whisper Audio avg_pool1d(5) trailing tail ignored
        {77, 15, 4, false},    // Odd unaligned dimensions
    };
    for (const auto& tc : cases) {
        const std::int32_t groups = tc.cols / tc.group_size;
        auto h_in = make_host_bf16(static_cast<std::size_t>(tc.rows) * tc.cols,
                                   707ULL ^ tc.rows ^ tc.cols, 2.0F);
        std::vector<double> ref;
        reference_mean_pool_columns_f64(h_in, tc.rows, tc.cols, tc.group_size, ref);

        CanaryDeviceBuffer d_in(dev0, h_in.size() * 2);
        CanaryDeviceBuffer d_out(dev0, ref.size() * 2);
        h2d_sync(d_in.span().data, h_in.data(), h_in.size() * 2);
        Tensor t_in(d_in.span(), DType::BF16, {tc.rows, tc.cols});
        Tensor t_out(d_out.span(), DType::BF16, {tc.rows, groups});

        if (tc.graph) {
            capture_and_replay_graph(cuda_stream_of(exec),
                                     [&]() { mean_pool_columns(t_in, tc.group_size, t_out, exec); });
        } else {
            mean_pool_columns(t_in, tc.group_size, t_out, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }
        CHECK(d_in.verify_guards());
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), t_out.data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }
}

TEST_CASE("conv1d: BF16 Whisper stems and FP32 dilated causal convolutions match FP64 reference") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    // 1. BF16 Whisper conv1 (80->1024, k=3, s=1, p=1) and conv2 (1024->1024, k=3, s=2, p=1) + Graph
    struct Bf16Case {
        std::int32_t c_in, t_in, k, c_out;
        Conv1dOptions opts;
        bool with_bias;
        bool graph;
    };
    const std::vector<Bf16Case> bf16_cases = {
        {80, 125, 3, 1024, {.stride = 1, .pad_left = 1, .pad_right = 1, .dilation = 1}, true, false},
        {1024, 125, 3, 1024, {.stride = 2, .pad_left = 1, .pad_right = 1, .dilation = 1}, true, true},
        {37, 41, 5, 53, {.stride = 1, .pad_left = 4, .pad_right = 0, .dilation = 1}, false, false},
    };
    for (const auto& tc : bf16_cases) {
        const std::int32_t eff_k = tc.opts.dilation * (tc.k - 1) + 1;
        const std::int32_t t_out =
            (tc.t_in + tc.opts.pad_left + tc.opts.pad_right - eff_k) / tc.opts.stride + 1;
        const std::uint64_t seed = 909ULL ^ (static_cast<std::uint64_t>(tc.c_in) << 16) ^ tc.c_out;
        auto h_x = make_host_bf16(static_cast<std::size_t>(tc.c_in) * tc.t_in, seed, 0.5F);
        auto h_w = make_host_bf16(static_cast<std::size_t>(tc.k) * tc.c_in * tc.c_out, seed + 1, 0.1F);
        auto h_b = tc.with_bias ? make_host_bf16(static_cast<std::size_t>(tc.c_out), seed + 2, 0.2F)
                                : std::vector<std::uint16_t>{};

        std::vector<double> x_f64(h_x.size()), w_f64(h_w.size()), b_f64(h_b.size()), ref;
        for (std::size_t i = 0; i < h_x.size(); ++i) x_f64[i] = bf16_bits_to_float(h_x[i]);
        for (std::size_t i = 0; i < h_w.size(); ++i) w_f64[i] = bf16_bits_to_float(h_w[i]);
        for (std::size_t i = 0; i < h_b.size(); ++i) b_f64[i] = bf16_bits_to_float(h_b[i]);
        reference_conv1d_f64(x_f64, w_f64, b_f64, tc.c_in, tc.t_in, tc.k, tc.c_out, tc.opts, ref);

        DeviceBuffer dx(dev0, h_x.size() * 2), dw(dev0, h_w.size() * 2);
        DeviceBuffer db = tc.with_bias ? DeviceBuffer(dev0, h_b.size() * 2) : DeviceBuffer();
        CanaryDeviceBuffer dout(dev0, ref.size() * 2);
        h2d_sync(dx.data(), h_x.data(), h_x.size() * 2);
        h2d_sync(dw.data(), h_w.data(), h_w.size() * 2);
        if (tc.with_bias) { h2d_sync(db.data(), h_b.data(), h_b.size() * 2); }
        Tensor tx(dx.span(), DType::BF16, {tc.c_in, tc.t_in});
        Tensor tw(dw.span(), DType::BF16, {tc.k, tc.c_in, tc.c_out});
        Tensor tb = tc.with_bias ? Tensor(db.span(), DType::BF16, {tc.c_out}) : Tensor{};
        Tensor tout(dout.span(), DType::BF16, {tc.c_out, t_out});

        if (tc.graph) {
            capture_and_replay_graph(cuda_stream_of(exec),
                                     [&]() { conv1d(tx, tw, tb, tout, tc.opts, exec); });
        } else {
            conv1d(tx, tw, tb, tout, tc.opts, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }
        CHECK(dout.verify_guards());
        std::vector<std::uint16_t> got(ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1e-2);
    }

    // 2. FP32 dilated convolution (HiFT ResBlock dilation=5, k=7, pad=15)
    {
        constexpr std::int32_t c_in = 64, t_in = 97, k = 7, c_out = 64;
        const Conv1dOptions opts{.stride = 1, .pad_left = 15, .pad_right = 15, .dilation = 5};
        auto h_x = make_host_f32(static_cast<std::size_t>(c_in) * t_in, 1201ULL, 0.5F);
        auto h_w = make_host_f32(static_cast<std::size_t>(k) * c_in * c_out, 1202ULL, 0.1F);
        auto h_b = make_host_f32(static_cast<std::size_t>(c_out), 1203ULL, 0.2F);
        std::vector<double> x_f64(h_x.begin(), h_x.end()), w_f64(h_w.begin(), h_w.end()),
            b_f64(h_b.begin(), h_b.end()), ref;
        reference_conv1d_f64(x_f64, w_f64, b_f64, c_in, t_in, k, c_out, opts, ref);

        DeviceBuffer dx(dev0, h_x.size() * 4), dw(dev0, h_w.size() * 4), db(dev0, h_b.size() * 4);
        CanaryDeviceBuffer dout(dev0, ref.size() * 4);
        h2d_sync(dx.data(), h_x.data(), h_x.size() * 4);
        h2d_sync(dw.data(), h_w.data(), h_w.size() * 4);
        h2d_sync(db.data(), h_b.data(), h_b.size() * 4);
        Tensor tx(dx.span(), DType::FP32, {c_in, t_in});
        Tensor tw(dw.span(), DType::FP32, {k, c_in, c_out});
        Tensor tb(db.span(), DType::FP32, {c_out});
        Tensor tout(dout.span(), DType::FP32, {c_out, t_in});

        conv1d(tx, tw, tb, tout, opts, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(dout.verify_guards());
        std::vector<float> got(ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), tout.data, got.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(compare_f32_vs_f64(got, ref).max_abs < 1e-4);
    }
}
