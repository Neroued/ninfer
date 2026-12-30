#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "decode_graph.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"
#include "common/testing/parallel_for.h"

#include <doctest.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

struct OwnedTensor {
    DeviceBuffer buf;
    Tensor tensor;
};

OwnedTensor upload_bf16(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                        const std::vector<std::uint16_t>& h) {
    DeviceBuffer buf(dev.device_id(), h.size() * sizeof(std::uint16_t));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::uint16_t));
    Tensor t(buf.span(), DType::BF16, shape);
    return {std::move(buf), t};
}

OwnedTensor upload_i32(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                       const std::vector<std::int32_t>& h) {
    DeviceBuffer buf(dev.device_id(), h.size() * sizeof(std::int32_t));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::int32_t));
    Tensor t(buf.span(), DType::I32, shape);
    return {std::move(buf), t};
}

void d2h_sync(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void run_packed_case(const DeviceContext& dev, AttentionHeadGeometry g,
                     const std::vector<std::int32_t>& seg_lens, bool uniform, bool causal,
                     bool with_lse, bool with_modifiers, std::uint64_t seed,
                     bool replay = false, std::int32_t causal_block_size = 0) {
    const auto exec = dev.compute_view();
    std::vector<std::int32_t> cu{0};
    for (auto l : seg_lens) { cu.push_back(cu.back() + l); }
    const std::int32_t T = cu.back();
    const std::int32_t S = static_cast<std::int32_t>(seg_lens.size());

    const std::size_t q_el  = static_cast<std::size_t>(g.head_dim) * g.query_heads * T;
    const std::size_t kv_el = static_cast<std::size_t>(g.head_dim) * g.kv_heads * T;
    std::vector<std::uint16_t> hq(q_el), hk(kv_el), hv(kv_el), hgate;
    for (std::size_t i = 0; i < q_el; ++i)
        hq[i] = float_to_bf16_bits_rn(uniform_f32(i, seed, -0.8F, 0.8F));
    for (std::size_t i = 0; i < kv_el; ++i) {
        hk[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 1, -0.8F, 0.8F));
        hv[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 2, -0.8F, 0.8F));
    }

    auto dq = upload_bf16(dev, {g.head_dim, g.query_heads, T}, hq);
    auto dk = upload_bf16(dev, {g.head_dim, g.kv_heads, T}, hk);
    auto dv = upload_bf16(dev, {g.head_dim, g.kv_heads, T}, hv);
    CanaryDeviceBuffer out_canary(dev.device_id(), q_el * 2);
    Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, T});

    AttentionMathOptions opts{};
    ReferenceAttentionModifiers rmods{};
    opts.causal_block_size  = causal_block_size;
    rmods.causal_block_size = causal_block_size;
    DeviceBuffer dlse_buf, dsink_buf, dgate_buf;
    Tensor dlse, dsink, dgate;
    std::vector<double> hsinks_d;
    if (with_lse) {
        dlse_buf = DeviceBuffer(dev.device_id(), static_cast<std::size_t>(g.query_heads) * T * sizeof(float));
        dlse     = Tensor(dlse_buf.span(), DType::FP32, {g.query_heads, T});
        opts.lse_out = &dlse;
    }
    if (with_modifiers) {
        opts.logit_softcap  = 30.0F;
        rmods.logit_softcap = 30.0F;
        std::vector<float> hsinks_f(static_cast<std::size_t>(g.query_heads));
        hsinks_d.resize(static_cast<std::size_t>(g.query_heads));
        for (int h = 0; h < g.query_heads; ++h) {
            hsinks_f[static_cast<std::size_t>(h)] =
                uniform_f32(static_cast<std::uint64_t>(h), seed + 3, -0.5F, 0.5F);
            hsinks_d[static_cast<std::size_t>(h)] = hsinks_f[static_cast<std::size_t>(h)];
        }
        dsink_buf = DeviceBuffer(dev.device_id(), hsinks_f.size() * sizeof(float));
        h2d_sync(dsink_buf.data(), hsinks_f.data(), hsinks_f.size() * sizeof(float));
        dsink       = Tensor(dsink_buf.span(), DType::FP32, {g.query_heads});
        opts.sinks  = &dsink;
        rmods.sinks = hsinks_d;

        hgate.resize(q_el);
        for (std::size_t i = 0; i < q_el; ++i)
            hgate[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 4, -1.0F, 1.0F));
        dgate_buf = DeviceBuffer(dev.device_id(), q_el * 2);
        h2d_sync(dgate_buf.data(), hgate.data(), q_el * 2);
        dgate            = Tensor(dgate_buf.span(), DType::BF16, {g.head_dim, g.query_heads, T});
        opts.output_gate = &dgate;
        rmods.gate       = hgate;
    }

    test_poison::poison_bf16_qnan(out_canary.span(), cuda_stream_of(exec));
    test_poison::poison_f32_qnan(dlse_buf, cuda_stream_of(exec));
    if (S == 1 && !uniform) {
        dense_attention(dq.tensor, dk.tensor, dv.tensor, g, dout, exec, opts, causal);
    } else if (uniform) {
        packed_attention(dq.tensor, dk.tensor, dv.tensor, seg_lens[0], g, dout, exec, opts, causal);
    } else {
        const std::size_t ws_bytes =
            packed_attention_workspace_capacity_bytes(g, 1, T, 1, S, causal);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());
        auto dcu = upload_i32(dev, {S + 1}, cu);
        auto launch = [&] {
            packed_attention(dq.tensor, dk.tensor, dv.tensor, dcu.tensor, g, ws, dout, exec, opts,
                             causal);
        };
        if (replay) {
            const auto stream = cuda_stream_of(exec);
            DecodeGraphDefinition def;
            def.capture(stream, launch);
            DecodeGraphExecutable graph;
            graph.instantiate(def);
            graph.launch(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            test_poison::poison_bf16_qnan(out_canary.span(), stream);
            test_poison::poison_f32_qnan(dlse_buf, stream);
            test_poison::poison_u8_ff(ws_buf, stream);
            graph.launch(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            launch();
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(out_canary.verify_guards());

    std::vector<double> ref_out, ref_lse;
    if (T >= 576 && g.query_heads == g.kv_heads && !with_modifiers && !with_lse) {
        // Full FP64 reference, one independent head per task for long images.
        const int stride = g.head_dim * g.query_heads;
        ref_out.resize(q_el);
        parallel_for_range(g.query_heads, q_el * T, [&](std::size_t lo, std::size_t hi) {
            std::vector<double> head;
            for (auto h = lo; h < hi; ++h) {
                const auto offset = h * g.head_dim;
                reference_packed_attention_f64(
                    std::span(hq).subspan(offset), stride, std::span(hk).subspan(offset), stride,
                    std::span(hv).subspan(offset), stride, cu, {g.head_dim, 1, 1}, causal, rmods,
                    head, nullptr);
                for (int t = 0; t < T; ++t) {
                    std::copy_n(head.data() + t * g.head_dim, g.head_dim,
                                ref_out.data() + t * stride + offset);
                }
            }
        });
    } else {
        reference_packed_attention_f64(hq, static_cast<std::int64_t>(g.head_dim) * g.query_heads, hk,
                                       static_cast<std::int64_t>(g.head_dim) * g.kv_heads, hv,
                                       static_cast<std::int64_t>(g.head_dim) * g.kv_heads, cu, g,
                                       causal, rmods, ref_out, with_lse ? &ref_lse : nullptr);
    }

    std::vector<std::uint16_t> got(q_el);
    d2h_sync(got.data(), dout.data, q_el * 2);
    CHECK(std::all_of(got.begin(), got.end(), [](auto x) { return std::isfinite(bf16_bits_to_float(x)); }));
    const auto err = compare_bf16_vs_f64(got, ref_out);
    CHECK(err.max_abs < 8e-3);
    CHECK(err.rel_l2 < 4e-3);

    if (with_lse) {
        std::vector<float> got_lse(static_cast<std::size_t>(g.query_heads) * T);
        d2h_sync(got_lse.data(), dlse.data, got_lse.size() * sizeof(float));
        CHECK(std::all_of(got_lse.begin(), got_lse.end(), [](float x) { return std::isfinite(x); }));
        const auto lerr = compare_f32_vs_f64(got_lse, ref_lse);
        CHECK(lerr.max_abs < 3e-3);
    }
}

} // namespace

TEST_CASE("dense_attention and packed_attention match FP64 across D=64/72/128/96, GQA, causal, and modifiers") {
    DeviceContext dev(0);
    run_packed_case(dev, {64, 16, 16}, {1, 1, 1, 1}, true, false, false, false, 101);
    run_packed_case(dev, {64, 16, 16}, {17, 17, 17}, true, false, true, false, 102);
    run_packed_case(dev, {64, 16, 16}, {13, 65, 129, 7}, false, false, true, false, 103);
    run_packed_case(dev, {72, 16, 16}, {257}, false, false, true, false, 104);
    run_packed_case(dev, {72, 16, 16}, {33, 33, 33}, true, false, false, false, 105);
    run_packed_case(dev, {72, 16, 16}, {19, 80, 64, 5}, false, true, true, false, 106);
    run_packed_case(dev, {64, 16, 16}, {129, 129}, true, false, false, false, 111);
    run_packed_case(dev, {72, 16, 16}, {1, 63, 129, 9}, false, false, false, false, 112, true);
    run_packed_case(dev, {72, 16, 16}, {16, 16}, true, false, false, false, 114);
    run_packed_case(dev, {72, 16, 16}, {31, 31}, true, false, false, false, 115);
    run_packed_case(dev, {72, 16, 16}, {513, 513}, true, false, false, false, 113);
    run_packed_case(dev, {128, 16, 4}, {96, 96}, true, true, true, false, 107);
    run_packed_case(dev, {96, 8, 2}, {23, 41}, false, true, true, true, 108);
    run_packed_case(dev, {128, 8, 2}, {1, 63, 64, 65, 127, 129}, false, false, true, false, 110,
                    true);
    run_packed_case(dev, {64, 8, 2}, {37}, false, false, true, true, 109);
}

TEST_CASE("ViT non-causal attention matches FP64 for full images and packed segments") {
    DeviceContext dev(0);
    constexpr AttentionHeadGeometry geometry{72, 16, 16};
    for (const int tokens : {576, 2304, 9216}) {
        CAPTURE(tokens);
        run_packed_case(dev, geometry, {tokens}, false, false, false, false, 200 + tokens);
    }
    run_packed_case(dev, geometry, {576, 1024, 2304}, false, false, false, false, 201, true);
}

TEST_CASE("block-causal attention matches FP64 for Whisper audio chunks and packed segments") {
    DeviceContext dev(0);
    // Whisper-medium: D=64, H=16, chunk_size=50 frames (1.0s), non-multiple T=301 (6.02s).
    run_packed_case(dev, {64, 16, 16}, {301}, false, false, true, false, 301, false, 50);
    // Packed multi-segment block-causal with CUDA Graph replay.
    run_packed_case(dev, {64, 16, 16}, {49, 123, 50}, false, false, false, false, 302, true, 50);
    // Block size 1 must equal exact causal attention on D=128 GQA.
    run_packed_case(dev, {128, 16, 4}, {73}, false, false, true, false, 303, false, 1);
}
