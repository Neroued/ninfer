#include "ninfer/artifact/materializer.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/testing/linear/reference.h"
#include "../common/test_support.h"
#include "ninfer/ops/weight_preparer.h"
#include "common/target_hardware.h"
#include "common/testing/linear/weight_factory.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

DeviceContext& gpu() {
    static DeviceContext ctx(0);
    return ctx;
}

void verify_bf16_linear_case(std::int32_t n, std::int32_t k, std::int32_t tokens,
                             bool with_bias, bool with_residual, bool in_place_residual,
                             bool test_graph = false) {
    auto& dev  = gpu();
    auto exec  = dev.compute_view();
    auto wb    = make_test_weight(dev, QType::BF16, n, k, 0x101ULL ^ (n * 17 + k));
    auto h_x   = make_host_bf16(static_cast<std::size_t>(k) * tokens, 0x202ULL ^ tokens);
    auto h_b   = make_host_bf16(static_cast<std::size_t>(n), 0x303ULL);
    auto h_res = make_host_bf16(static_cast<std::size_t>(n) * tokens, 0x404ULL);

    CanaryDeviceBuffer d_x_buf(dev.device_id(), h_x.size() * 2);
    CanaryDeviceBuffer d_out_buf(dev.device_id(), static_cast<std::size_t>(n) * tokens * 2);
    CanaryDeviceBuffer d_b_buf(dev.device_id(), h_b.size() * 2);
    CanaryDeviceBuffer d_res_buf(dev.device_id(), h_res.size() * 2);

    CUDA_CHECK(cudaMemcpy(d_x_buf.span().data, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(cudaMemcpy(d_b_buf.span().data, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(
        cudaMemcpy(d_res_buf.span().data, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    if (in_place_residual) {
        CUDA_CHECK(cudaMemcpy(d_out_buf.span().data, h_res.data(), h_res.size() * 2,
                              cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    Tensor x_t(d_x_buf.span(), DType::BF16, {k, tokens});
    Tensor out_t(d_out_buf.span(), DType::BF16, {n, tokens});
    Tensor b_t(d_b_buf.span(), DType::BF16, {n});
    Tensor res_t(d_res_buf.span(), DType::BF16, {n, tokens});

    const std::size_t ws_exact = linear_workspace_capacity_bytes(
        QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, tokens, tokens,
        with_bias, with_residual);
    const std::size_t ws_range = linear_workspace_capacity_bytes(
        QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, 1,
        std::max(tokens, 64), with_bias, with_residual);
    CHECK(ws_range >= ws_exact);

    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_exact, 256));
    WorkspaceArena ws(ws_buf.span());

    LinearEpilogue ep{};
    if (with_bias) { ep.bias = &b_t; }
    if (with_residual) { ep.residual = in_place_residual ? &out_t : &res_t; }

    linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, ep);
    dev.synchronize();

    CHECK(d_x_buf.verify_guards());
    CHECK(d_out_buf.verify_guards());
    CHECK(ws_buf.verify_guards());

    // Input immutability check
    std::vector<std::uint16_t> h_x_after(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_x_after.data(), d_x_buf.span().data, h_x.size() * 2,
                          cudaMemcpyDeviceToHost));
    CHECK(h_x_after == h_x);

    std::vector<std::uint16_t> h_got(static_cast<std::size_t>(n) * tokens);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_buf.span().data, h_got.size() * 2,
                          cudaMemcpyDeviceToHost));
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), tokens, with_bias ? h_b.data() : nullptr,
                         with_residual ? h_res.data() : nullptr, {}, ref);
    const auto err = compare_bf16_vs_f64(h_got, ref);
    CHECK(err.rel_l2 < 1.5e-2);
    CHECK(err.max_abs < 0.08);

    // CUDA Graph capture + mutated input replay verification
    if (test_graph && !in_place_residual) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
        linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, ep);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        // Mutate input X completely and replay captured graph
        auto h_x2 = make_host_bf16(h_x.size(), 0x9999ULL ^ tokens);
        CUDA_CHECK(cudaMemcpyAsync(d_x_buf.span().data, h_x2.data(), h_x2.size() * 2,
                                   cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, cuda_stream_of(exec)));
        dev.synchronize();

        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_buf.span().data, h_got.size() * 2,
                              cudaMemcpyDeviceToHost));
        reference_linear_f64(wb.host_view, h_x2.data(), tokens, with_bias ? h_b.data() : nullptr,
                             with_residual ? h_res.data() : nullptr, {}, ref);
        INFO("shape n=" << n << " k=" << k << " t=" << tokens << " bias=" << with_bias << " res=" << with_residual);
        const auto err2 = compare_bf16_vs_f64(h_got, ref);
        CHECK(err2.rel_l2 < 1.5e-2);
        CHECK(err2.max_abs < 0.08);
        CHECK(d_out_buf.verify_guards());

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

} // namespace

TEST_CASE("BF16 linear covers full token sweep, arbitrary non-aligned shapes, all 4 epilogues, and CUDA Graph") {
    // Full token sweep across all 5 archetypes (GEMV, SIMT, SlicedK, CpAsync, TMA)
    for (std::int32_t t : {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 80,
                           96, 127, 128, 129, 192, 255, 256, 320}) {
        verify_bf16_linear_case(256, 512, t, false, false, false, (t == 1 || t == 16 || t == 129));
    }
    for (int t : {1, 3, 16, 17, 32}) {
        verify_bf16_linear_case(4096, 128, t, t == 3, t == 17, false, t == 1);
    }
    for (int t : {1, 2, 3, 4, 6, 8}) {
        verify_bf16_linear_case(1024, 4096, t, t == 3, t == 6, t == 8);
    }
    for (int k : {2048, 4096, 6144, 12288}) {
        verify_bf16_linear_case(4096, k, 48, false, false, false);
    }
    verify_bf16_linear_case(4096, 6144, 128, false, false, false);
    // Arbitrary non-aligned unseen shapes (including odd M and odd K!)
    verify_bf16_linear_case(333, 768, 19, true, false, false, true);
    verify_bf16_linear_case(257, 333, 17, false, true, false, true);
    verify_bf16_linear_case(512, 1024, 65, true, true, false, true);
    verify_bf16_linear_case(512, 1024, 33, true, true, true, false);
}

TEST_CASE("BF16 linear_split, linear_swiglu, linear_candidates, and ActivationPacket contracts") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    // 1. linear_split (3 segments including slice into a shared destination tensor + bias)
    {
        const std::int32_t s0 = 128, s1 = 64, s2 = 192, n = s0 + s1 + s2, k = 512, t = 65;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xA1A1ULL);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA2A2ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA3A3ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        CanaryDeviceBuffer d_q(dev.device_id(), static_cast<std::size_t>(s0) * t * 2);
        CanaryDeviceBuffer d_kv(dev.device_id(), static_cast<std::size_t>(s1 + s2) * t * 2);
        Tensor q_t(d_q.span(), DType::BF16, {s0, t});
        Tensor kv_t(d_kv.span(), DType::BF16, {s1 + s2, t});

        const std::int32_t segs[3] = {s0, s1, s2};
        const std::size_t ws_bytes = linear_split_workspace_capacity_bytes(
            QType::BF16, QuantLayout::Contiguous, segs, k, ActivationPolicy::A16Only, 1, t, true);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        const SplitOutputSlice slices[3] = {
            {.dst = q_t, .row_offset = 0, .rows = s0},
            {.dst = kv_t, .row_offset = 0, .rows = s1},
            {.dst = kv_t, .row_offset = s1, .rows = s2},
        };
        linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);
        dev.synchronize();
        CHECK(d_q.verify_guards());
        CHECK(d_kv.verify_guards());

        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref);
        std::vector<std::uint16_t> h_q(s0 * t), h_kv((s1 + s2) * t);
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.span().data, h_q.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(h_kv.data(), d_kv.span().data, h_kv.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> merged(n * t);
        for (int tok = 0; tok < t; ++tok) {
            for (int r = 0; r < s0; ++r) merged[tok * n + r] = h_q[tok * s0 + r];
            for (int r = 0; r < s1 + s2; ++r)
                merged[tok * n + s0 + r] = h_kv[tok * (s1 + s2) + r];
        }
        CHECK(compare_bf16_vs_f64(merged, ref).rel_l2 < 1.5e-2);
    }

    // 2. linear_swiglu (clamped + bias + ActivationPacket non-alias)
    {
        const std::int32_t half_n = 192, n = 2 * half_n, k = 512, t = 33;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xB1B1ULL);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xB2B2ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xB3B3ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        const ActivationConsumerDesc cons[1] = {
            {QType::BF16, QuantLayout::Contiguous, ActivationPolicy::A16Only, k}};
        const auto pkt_plan = plan_activation_packet(cons, 1, t, ActivationPacketPlanOptions{.allow_alias_bf16 = false});
        DeviceBuffer pkt_buf(dev.device_id(), std::max<std::size_t>(pkt_plan.packet_bytes, 256));
        DeviceBuffer ws_buf(dev.device_id(),
                            linear_swiglu_workspace_capacity_bytes(
                                QType::BF16, QuantLayout::Contiguous, n, k,
                                ActivationPolicy::A16Only, 1, t, true) +
                                pkt_plan.prepare_scratch_bytes + 4096);
        WorkspaceArena ws(ws_buf.span());
        ActivationPacket pkt{};
        pkt.opaque_storage = pkt_buf.span();
        prepare_activation_packet(x_t, pkt_plan, pkt, ws, exec);

        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {half_n, t});
        linear_swiglu(pkt, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
        dev.synchronize();
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> h_got(static_cast<std::size_t>(half_n) * t);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2,
                              cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref);
        CHECK(compare_bf16_vs_f64(h_got, ref).rel_l2 < 1.5e-2);
    }

    // 3. linear_candidates (Top1, Top1WithLse, TopK + row_to_global_ids)
    {
        const std::int32_t n = 512, k = 256, t = 9;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xC1C1ULL, 0.25F);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xC2C2ULL, 1.0F);
        std::vector<std::int32_t> h_map(n);
        for (int i = 0; i < n; ++i) { h_map[i] = 10000 + (n - 1 - i) * 3; }

        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_map.data(), h_map.data(), h_map.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor map_t(d_map.span(), DType::I32, {n});

        // Top1WithLse
        {
            CandidateSpec spec{.kind = CandidateKind::Top1WithLse,
                               .k = 1,
                               .token_begin = 500,
                               .token_domain = 500 + n - 10};
            const std::size_t ws_b = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer ws_buf(dev.device_id(), ws_b + 4096);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(2) * t * 8);
            Tensor out_t(d_out.span(), DType::I64, {2, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(2 * t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, nullptr, spec, nullptr,
                                            h_ref);
            for (int tok = 0; tok < t; ++tok) {
                const auto g_id = unpack_candidate_id(static_cast<std::uint64_t>(h_got[tok * 2]));
                const auto r_id = unpack_candidate_id(static_cast<std::uint64_t>(h_ref[tok * 2]));
                CHECK(g_id == r_id);
                const double g_lse = std::bit_cast<double>(h_got[tok * 2 + 1]);
                const double r_lse = std::bit_cast<double>(h_ref[tok * 2 + 1]);
                CHECK(std::abs(g_lse - r_lse) < 0.05);
            }
        }

        // TopK (k=16) with row_to_global_ids
        {
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = 16, .row_to_global_ids = &map_t};
            const std::size_t ws_b = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer ws_buf(dev.device_id(), ws_b + 4096);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(16) * t * 8);
            Tensor out_t(d_out.span(), DType::I64, {16, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(16 * t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, nullptr, spec,
                                            h_map.data(), h_ref);
            for (int tok = 0; tok < t; ++tok) {
                // Top-1 ID must match; keys must be strictly descending.
                CHECK(unpack_candidate_id(static_cast<std::uint64_t>(h_got[tok * 16])) ==
                      unpack_candidate_id(static_cast<std::uint64_t>(h_ref[tok * 16])));
                for (int r = 1; r < 16; ++r) {
                    CHECK(static_cast<std::uint64_t>(h_got[tok * 16 + r - 1]) >
                          static_cast<std::uint64_t>(h_got[tok * 16 + r]));
                }
            }
        }
    }
}

// Independently round the allowed activation representation before the
// FP64 dot product. A row scale stays in FP32 until after accumulation.
static std::vector<double> a8_candidate_logits(const HostWeightView& w,
                                             std::vector<std::uint16_t> x, int tokens,
                                             const std::uint16_t* bias) {
    const bool rowwise = w.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const int group = rowwise ? w.k : 32;
    std::vector<float> scales(tokens, 1.0F);
    for (std::size_t i = 0; i < x.size(); i += group) {
        float maximum = 0;
        for (int j = 0; j < group; ++j)
            maximum = std::max(maximum, std::abs(bf16_bits_to_float(x[i + j])));
        if (maximum == 0) continue;
        const float scale = rowwise ? maximum / 448.0F
                                    : std::exp2(std::ceil(std::log2(maximum / 448.0F)));
        if (rowwise) scales[i / group] = scale;
        for (int j = 0; j < group; ++j) {
            const auto code = test_util::detail::float_to_fp8_e4m3fn_rn(
                bf16_bits_to_float(x[i + j]) * (1.0F / scale));
            const float value = fp8_e4m3fn_to_float(code);
            x[i + j] = float_to_bf16_bits_rn(rowwise ? value : value * scale);
        }
    }
    std::vector<double> scores;
    reference_linear_f64(w, x.data(), tokens, nullptr, nullptr, {}, scores);
    for (int t = 0; t < tokens; ++t) {
        for (int row = 0; row < w.n; ++row) {
            auto& score = scores[std::size_t(t) * w.n + row];
            score = score * scales[t] + (bias ? bf16_bits_to_float(bias[row]) : 0.0F);
        }
    }
    return scores;
}

TEST_CASE("Fused single-pass linear_candidates: Q4/FP8_ROW/BF16/MXFP8, Top1/Top1WithLse/TopK, arbitrary T, partial rows, bias, Graph") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    struct FusedCandCase {
        QType qtype;
        std::int32_t n;
        std::int32_t k;
        std::int32_t t;
        bool with_bias;
    };
    std::vector<FusedCandCase> cases = {
        {QType::Q4_G64_FP16, 128, 512, 1, false},
        {QType::Q4_G64_FP16, 300, 512, 7, true},
        {QType::Q4_G64_FP16, 1024, 512, 17, true},
        {QType::FP8_E4M3FN_ROW_BF16, 128, 256, 4, true},
        {QType::FP8_E4M3FN_ROW_BF16, 300, 512, 16, false},
        {QType::FP8_E4M3FN_ROW_BF16, 1024, 512, 25, true},
        {QType::BF16, 128, 256, 8, false},
        {QType::BF16, 300, 512, 19, true},
        {QType::BF16, 1024, 256, 33, true},
        {QType::BF16, 137, 1024, 1, false},
        {QType::BF16, 137, 1024, 16, true},
        {QType::BF16, 137, 1024, 17, false},
        {QType::BF16, 137, 1024, 48, true},
        {QType::MXFP8, 128, 4096, 1, true},
        {QType::MXFP8, 129, 4096, 16, false},
        {QType::MXFP8, 257, 4096, 17, true},
        {QType::MXFP8, 257, 4096, 48, false},
        {QType::MXFP8, 257, 4096, 64, true},
    };

    for (int t = 1; t <= 64; ++t) {
        cases.push_back({QType::MXFP8, 75, 384, t, t % 2 == 0});
    }
    cases.push_back({QType::BF16, 128, 4096, 1, true});
    cases.push_back({QType::Q4_G64_FP16, 144, 512, 3, true});
    cases.push_back({QType::Q4_G64_FP16, 4112, 256, 8, true});
    cases.push_back({QType::Q4_G64_FP16, 144, 512, 9, false});
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        CAPTURE(ci);
        if (!ninfer::ops::common::target_capabilities().supports_linear_qtype(c.qtype)) {
            continue;
        }
        auto wb  = make_test_weight(dev, c.qtype, c.n, c.k, 0xD700ULL + ci * 13, 0.20F);
        auto h_x = make_host_bf16(static_cast<std::size_t>(c.k) * c.t, 0xD800ULL + ci * 17, 1.0F);
        auto h_b = make_host_bf16(static_cast<std::size_t>(c.n), 0xD900ULL + ci * 19, 0.5F);
        std::vector<std::int32_t> h_map(c.n);
        for (int i = 0; i < c.n; ++i) { h_map[i] = 50000 + (c.n - 1 - i) * 7; }

        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_map.data(), h_map.data(), h_map.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {c.k, c.t});
        Tensor b_t(d_b.span(), DType::BF16, {c.n});
        Tensor map_t(d_map.span(), DType::I32, {c.n});
        const Tensor* bias_ptr   = c.with_bias ? &b_t : nullptr;
        const std::uint16_t* hb  = c.with_bias ? h_b.data() : nullptr;

        // The single-pass path ranks FP32 scores. The two-pass path ranks
        // materialized BF16 logits. Resolve the latter's ties by global ID.
        std::vector<double> scores;
        reference_linear_f64(wb.host_view, h_x.data(), c.t, hb, nullptr, {}, scores);
        std::vector<double> a8_scores;
        if (c.qtype == QType::MXFP8 || c.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            a8_scores = a8_candidate_logits(wb.host_view, h_x, c.t, hb);
        }
        auto check_winners = [&](const auto& actual, const auto& expected, int stride,
                                 const CandidateSpec& spec) {
            const bool mapped = spec.row_to_global_ids != nullptr;
            const int limit = mapped ? c.n : spec.token_domain - spec.token_begin;
            auto matches = [](std::uint64_t got, std::uint64_t ref) {
                const float score = unpack_candidate_score(ref);
                return unpack_candidate_id(got) == unpack_candidate_id(ref) &&
                       std::abs(unpack_candidate_score(got) - score) <=
                           0.01F * std::max(1.0F, std::abs(score));
            };
            auto materialized = [&](const std::vector<double>& logits) {
                if (logits.empty()) return false;
                // Resolve ties after rounding. Only the score comparison
                // allows differences from parallel reduction order.
                for (int tok = 0; tok < c.t; ++tok) {
                    std::uint64_t best = 0;
                    for (int row = 0; row < limit; ++row) {
                        const float value = bf16_bits_to_float(float_to_bf16_bits_rn(
                            static_cast<float>(logits[std::size_t(tok) * c.n + row])));
                        best = std::max(best, pack_candidate_order_key(
                            value, mapped ? h_map[row] : row + spec.token_begin));
                    }
                    const auto got = static_cast<std::uint64_t>(actual[tok * stride]);
                    const float value = unpack_candidate_score(got);
                    if (bf16_bits_to_float(float_to_bf16_bits_rn(value)) != value ||
                        !matches(got, best)) return false;
                }
                return true;
            };
            bool fused = true;
            for (int tok = 0; tok < c.t; ++tok) {
                fused &= matches(actual[tok * stride], expected[tok * stride]);
            }
            // A single numerical path must explain the entire batch.
            CAPTURE(stride);
            const bool valid = fused || materialized(scores) || materialized(a8_scores);
            CHECK(valid);
        };

        // 1. Top1
        {
            CandidateSpec spec{.kind = CandidateKind::Top1,
                               .k = 1,
                               .token_begin = 100,
                               .token_domain = 100 + c.n - 5};
            const std::size_t ws_b = std::max<std::size_t>(
                256, linear_candidates_workspace_capacity_bytes(
                         c.qtype, wb.weight.layout, c.n, c.k, spec, ActivationPolicy::AllowA8, 1,
                         c.t, c.with_bias));
            CanaryDeviceBuffer ws_buf(dev.device_id(), ws_b);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(c.t) * 8);
            Tensor out_t(d_out.span(), DType::I64, {1, c.t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::AllowA8, ws, exec,
                              bias_ptr);
            dev.synchronize();
            CHECK(ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            std::vector<std::int64_t> h_got(c.t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), c.t, hb, spec, nullptr, h_ref);
            check_winners(h_got, h_ref, 1, spec);
        }

        // 2. Top1WithLse
        {
            CandidateSpec spec{.kind = CandidateKind::Top1WithLse,
                               .k = 1,
                               .token_begin = 200,
                               .token_domain = 200 + c.n - 3};
            const std::size_t ws_b = std::max<std::size_t>(
                256, linear_candidates_workspace_capacity_bytes(
                         c.qtype, wb.weight.layout, c.n, c.k, spec, ActivationPolicy::AllowA8, 1,
                         c.t, c.with_bias));
            CanaryDeviceBuffer ws_buf(dev.device_id(), ws_b);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(2) * c.t * 8);
            Tensor out_t(d_out.span(), DType::I64, {2, c.t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::AllowA8, ws, exec,
                              bias_ptr);
            dev.synchronize();
            CHECK(ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            std::vector<std::int64_t> h_got(2 * c.t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), c.t, hb, spec, nullptr, h_ref);
            check_winners(h_got, h_ref, 2, spec);
            for (int tok = 0; tok < c.t; ++tok) {
                const double g_lse = std::bit_cast<double>(h_got[tok * 2 + 1]);
                const double r_lse = std::bit_cast<double>(h_ref[tok * 2 + 1]);
                CHECK(std::abs(g_lse - r_lse) < 0.08);
            }
        }

        // 3. TopK (k=16 and k=32) with row_to_global_ids (+ CUDA Graph capture on ci == 2)
        for (int topk : {5, 16, 32}) {
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = topk, .row_to_global_ids = &map_t};
            const std::size_t ws_b = std::max<std::size_t>(
                256, linear_candidates_workspace_capacity_bytes(
                         c.qtype, wb.weight.layout, c.n, c.k, spec, ActivationPolicy::AllowA8, 1,
                         std::max(32, c.t), c.with_bias));
            CanaryDeviceBuffer ws_buf(dev.device_id(), ws_b);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(topk) * c.t * 8);
            Tensor out_t(d_out.span(), DType::I64, {topk, c.t});

            if ((ci == 2 || (c.qtype == QType::MXFP8 && c.t == 17) ||
                 (c.qtype == QType::Q4_G64_FP16 && c.t == 8)) && topk == 16) {
                cudaGraph_t graph      = nullptr;
                cudaGraphExec_t gexec  = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
                linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::AllowA8, ws, exec,
                                  bias_ptr);
                CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
                CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
                dev.synchronize();
                CUDA_CHECK(cudaGraphExecDestroy(gexec));
                CUDA_CHECK(cudaGraphDestroy(graph));
            } else {
                linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::AllowA8, ws, exec,
                                  bias_ptr);
                dev.synchronize();
            }
            CHECK(ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            std::vector<std::int64_t> h_got(static_cast<std::size_t>(topk) * c.t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), c.t, hb, spec, h_map.data(),
                                            h_ref);
            check_winners(h_got, h_ref, topk, spec);
            for (int tok = 0; tok < c.t; ++tok) {
                for (int r = 1; r < topk; ++r) {
                    CHECK(static_cast<std::uint64_t>(h_got[tok * topk + r - 1]) >
                          static_cast<std::uint64_t>(h_got[tok * topk + r]));
                }
            }
        }
    }
}

TEST_CASE("MXFP8 candidate heads preserve score order, ID ties and LSE over the full vocabulary") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr int k = 4096;
    constexpr int max_t = 64;
    constexpr int top = 16;
    // A sparse activation makes an independent FP64 reference affordable at
    // production widths. Probe both ends and interior UE8M0 groups. Powers of
    // two keep the ties exact even when the device changes reduction order.
    std::vector<std::uint16_t> hx(k * max_t, 0);
    for (int t = 0; t < max_t; ++t) {
        hx[t * k + t * 32] = float_to_bf16_bits_rn(1.0F);
        hx[t * k + k - 1 - t * 32] = float_to_bf16_bits_rn(-0.5F);
    }
    DeviceBuffer dx(dev.device_id(), hx.size() * 2);
    CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), dx.size(), cudaMemcpyHostToDevice));
    for (int n : {77440, 154880}) {
        CAPTURE(n);
        auto wb = make_test_weight(dev, QType::MXFP8, n, k, 0xCA11ULL);
        const auto* codes = static_cast<const std::uint8_t*>(wb.host_view.qdata);
        const auto* scales = static_cast<const std::uint8_t*>(wb.host_view.scales);
        std::vector<std::uint16_t> hb(n);
        for (int r = 0; r < n; ++r) { hb[r] = float_to_bf16_bits_rn((r % 31 - 15) / 256.0F); }
        DeviceBuffer db(dev.device_id(), hb.size() * 2);
        CUDA_CHECK(cudaMemcpy(db.data(), hb.data(), db.size(), cudaMemcpyHostToDevice));
        Tensor bias(db.span(), DType::BF16, {n});
        for (auto kind : {CandidateKind::Top1, CandidateKind::Top1WithLse, CandidateKind::TopK}) {
            const int tokens = kind == CandidateKind::TopK ? max_t :
                               kind == CandidateKind::Top1 ? 1 : 17;
            const int width = kind == CandidateKind::Top1WithLse ? 2 :
                              kind == CandidateKind::TopK ? top : 1;
            CAPTURE(tokens);
            const CandidateSpec spec{.kind = kind, .k = kind == CandidateKind::TopK ? top : 1};
            constexpr auto policy = ActivationPolicy::AllowA8;
            const auto bytes = linear_candidates_workspace_capacity_bytes(
                wb.weight.qtype, wb.weight.layout, n, k, spec, policy, 1, max_t, true);
            CanaryDeviceBuffer scratch(dev.device_id(), bytes);
            WorkspaceArena ws(scratch.span());
            CanaryDeviceBuffer out(dev.device_id(), width * tokens * sizeof(std::int64_t));
            Tensor x(dx.span(), DType::BF16, {k, tokens});
            Tensor y(out.span(), DType::I64, {width, tokens});
            linear_candidates(x, wb.weight, y, spec, policy, ws, exec, &bias);
            dev.synchronize();
            REQUIRE(scratch.verify_guards());
            REQUIRE(out.verify_guards());
            std::vector<std::uint64_t> got(width * tokens), ref(n);
            CUDA_CHECK(cudaMemcpy(got.data(), y.data, got.size() * sizeof(std::uint64_t),
                                  cudaMemcpyDeviceToHost));
            for (int t = 0; t < tokens; ++t) {
                double sum = 0;
                for (int r = 0; r < n; ++r) {
                    auto value = [&](int c) {
                        const int idx = r * k + c;
                        return static_cast<double>(fp8_e4m3fn_to_float(codes[idx])) *
                               ue8m0_to_float(scales[idx / 32]);
                    };
                    const double score = value(t * 32) - 0.5 * value(k - 1 - t * 32) +
                                         bf16_bits_to_float(hb[r]);
                    ref[r] = pack_candidate_order_key(static_cast<float>(score), r);
                    if (kind == CandidateKind::Top1WithLse) { sum += std::exp(score); }
                }
                std::partial_sort(ref.begin(), ref.begin() + spec.k, ref.end(), std::greater<>{});
                for (int j = 0; j < spec.k; ++j) {
                    const auto key = got[t * width + j];
                    CHECK(unpack_candidate_id(key) == unpack_candidate_id(ref[j]));
                    CHECK(std::abs(unpack_candidate_score(key) - unpack_candidate_score(ref[j])) < 1e-6F);
                }
                if (kind == CandidateKind::Top1WithLse) {
                    CHECK(std::abs(std::bit_cast<double>(got[t * width + 1]) - std::log(sum)) < 1e-9);
                }
            }
        }
    }
}

TEST_CASE("Paired linear covers independent projections, graph replay and scoped fallback") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    struct Shape {
        QType type;
        int n, k, tokens;
        bool with_epilogue = false;
        bool share_reads = false;
        bool share_input = false;
    };
    const Shape cases[] = {
        {QType::BF16, 2048, 128, 4},
        {QType::BF16, 4096, 128, 1},
        {QType::BF16, 4096, 128, 48},
        {QType::BF16, 2048, 128, 129},
        {QType::BF16, 4096, 128, 256},
        {QType::BF16, 4096, 128, 257, false, false, true},
        {QType::BF16, 2048, 128, 575},
        {QType::BF16, 2048, 128, 512, false, true},
        {QType::BF16, 8192, 128, 1},
        {QType::BF16, 4096, 128, 16, false, true},
        {QType::BF16, 512, 128, 17},
        {QType::BF16, 512, 128, 32},
        {QType::BF16, 512, 128, 33},
        {QType::BF16, 512, 128, 65},
        {QType::BF16, 512, 128, 128},
        {QType::BF16, 512, 128, 129},
        {QType::BF16, 512, 128, 192},
        {QType::BF16, 512, 128, 193},
        {QType::BF16, 576, 128, 257},
        {QType::BF16, 512, 128, 257, false, true},
        {QType::BF16, 128, 128, 1537},
        {QType::BF16, 512, 128, 512},
        {QType::BF16, 512, 128, 513},
        {QType::BF16, 512, 128, 8, true},
        {QType::BF16, 129, 128, 3},
        {QType::BF16, 288, 4096, 128, true, true},
        {QType::FP8_E4M3FN_ROW_BF16, 256, 1024, 97, true},
        {QType::MXFP8, 256, 1024, 97, true},
    };
    CHECK_THROWS_AS((void)linear_pair_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous,
                                                         128, 128, ActivationPolicy::A16Only, 0, 1),
                    std::invalid_argument);
    for (const auto& c : cases) {
        CAPTURE(c.n);
        CAPTURE(c.tokens);
        const auto policy = c.type == QType::BF16 ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8;
        auto w0 = make_test_weight(dev, c.type, c.n, c.k, 6161);
        auto w1 = make_test_weight(dev, c.type, c.n, c.k, 6162);
        auto a = make_host_bf16(static_cast<std::size_t>(c.k) * c.tokens, 101);
        auto b = make_host_bf16(a.size(), 102);
        auto bias = make_host_bf16(c.n, 103);
        auto residual = make_host_bf16(static_cast<std::size_t>(c.n) * c.tokens, 104);
        DeviceBuffer da(dev.device_id(), a.size() * 2), db(dev.device_id(), b.size() * 2);
        DeviceBuffer dk(dev.device_id(), bias.size() * 2);
        da.copy_from_host(a.data(), da.size());
        db.copy_from_host(b.data(), db.size());
        dk.copy_from_host(bias.data(), dk.size());
        Tensor x0(da.span(), DType::BF16, {c.k, c.tokens});
        Tensor x1(db.span(), DType::BF16, {c.k, c.tokens});
        Tensor bias_tensor(dk.span(), DType::BF16, {c.n});
        CanaryDeviceBuffer dy0(dev.device_id(), residual.size() * 2);
        CanaryDeviceBuffer dy1(dev.device_id(), residual.size() * 2);
        Tensor y0(dy0.span(), DType::BF16, {c.n, c.tokens});
        Tensor y1(dy1.span(), DType::BF16, {c.n, c.tokens});
        CUDA_CHECK(cudaMemcpy(y1.data, residual.data(), residual.size() * 2, cudaMemcpyHostToDevice));
        const auto capacity = linear_pair_workspace_capacity_bytes(
            c.type, w0.weight.layout, c.n, c.k, policy, c.tokens, c.tokens,
            c.with_epilogue, c.with_epilogue);
        CanaryDeviceBuffer scratch(dev.device_id(), std::max<std::size_t>(capacity, 256));
        WorkspaceArena ws(scratch.span().subspan(0, capacity));
        const auto free = ws.remaining_bytes();
        const LinearEpilogue first{.bias = c.with_epilogue ? &bias_tensor : nullptr};
        const LinearEpilogue second{.residual = c.with_epilogue ? &y1 : nullptr};
        const auto& rhs = c.share_reads ? w0 : w1;
        auto run = [&] {
            linear_pair(x0, (c.share_reads || c.share_input) ? x0 : x1, w0.weight, rhs.weight, y0, y1,
                        policy, ws, exec, first, second);
        };
        if (c.tokens == 1 || c.tokens == 65 || c.tokens == 256) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t replay = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
            run();
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(replay, cuda_stream_of(exec)));
            dev.synchronize();
            CUDA_CHECK(cudaGraphExecDestroy(replay));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            run();
            dev.synchronize();
        }
        CHECK(ws.remaining_bytes() == free);
        REQUIRE(scratch.verify_guards());
        REQUIRE(dy0.verify_guards());
        REQUIRE(dy1.verify_guards());
        for (int lane = 0; lane < 2; ++lane) {
            CAPTURE(lane);
            std::vector<std::uint16_t> values(residual.size());
            CUDA_CHECK(cudaMemcpy(values.data(), lane == 0 ? y0.data : y1.data,
                                  values.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            reference_linear_f64(lane == 0 ? w0.host_view : rhs.host_view,
                                 lane == 0 || c.share_reads || c.share_input ? a.data() : b.data(), c.tokens,
                                 lane == 0 && c.with_epilogue ? bias.data() : nullptr,
                                 lane == 1 && c.with_epilogue ? residual.data() : nullptr, {}, ref);
            CHECK(compare_bf16_vs_f64(values, ref).rel_l2 < (c.type == QType::BF16 ? 0.015 : 0.08));
        }
        CHECK_THROWS_AS(linear_pair(x0, x1, w0.weight, w1.weight, y0, y1, policy, ws, exec,
                                    {}, {.residual = &y0}), std::invalid_argument);
        CHECK_THROWS_AS(linear_pair(x0, x1, w0.weight, w1.weight, y0, y0,
                                    policy, ws, exec), std::invalid_argument);
    }
}

TEST_CASE("FP8_ROW proposal head Top1 and TopK use raw and prepared activations") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr auto qtype = QType::FP8_E4M3FN_ROW_BF16;
    constexpr int n = 9680, k = 4096, max_t = 129;
    auto w = make_test_weight(dev, qtype, n, k, 9123);
    // Alternate two dense sign vectors. Their entries are exactly representable
    // after row quantization, isolating accumulation and logit rounding error.
    auto host = make_host_bf16(2 * k, 9124);
    for (auto& v : host) v = float_to_bf16_bits_rn(bf16_bits_to_float(v) < 0 ? -1.F : 1.F);
    std::vector<double> scores;
    reference_linear_f64(w.host_view, host.data(), 2, nullptr, nullptr, {}, scores);
    auto ranks = scores;
    for (int i : {0, n}) {
        auto start = ranks.begin() + i;
        std::partial_sort(start, start + 16, start + n, std::greater<>{});
    }
    host.resize(k * max_t);
    for (int t = 2; t < max_t; ++t)
        std::copy_n(host.data() + (t % 2) * k, k, host.data() + t * k);
    DeviceBuffer input(dev.device_id(), host.size() * 2);
    input.copy_from_host(host.data(), input.size());
    for (auto policy : {ActivationPolicy::AllowA8, ActivationPolicy::A16Only}) {
        for (int t : {1, 16, max_t}) {
            CAPTURE(t);
            Tensor x(input.span(), DType::BF16, {k, t});
            const ActivationConsumerDesc consumer{.weight_qtype = qtype,
                                                   .weight_layout = w.weight.layout,
                                                   .policy = policy,
                                                   .k = k, .n = n};
            const auto plan = plan_activation_packet({&consumer, 1}, t, t, {.allow_alias_bf16 = false});
            DeviceBuffer storage(dev.device_id(), plan.packet_bytes);
            ActivationPacket packet{};
            packet.opaque_storage = storage.span();
            DeviceBuffer prep(dev.device_id(), std::max<std::size_t>(256, plan.prepare_scratch_bytes));
            WorkspaceArena scratch(prep.span());
            prepare_activation_packet(x, plan, packet, scratch, exec);
            for (int count : {1, 16}) {
                CAPTURE(count);
                const CandidateSpec spec{.kind = count == 1 ? CandidateKind::Top1 : CandidateKind::TopK,
                                         .k = count, .token_begin = n, .token_domain = 2 * n};
                const auto capacity = linear_candidates_workspace_capacity_bytes(
                    qtype, w.weight.layout, n, k, spec, policy, t, t);
                CanaryDeviceBuffer work(dev.device_id(), std::max<std::size_t>(256, capacity));
                WorkspaceArena ws(work.span().subspan(0, capacity));
                std::vector<std::int64_t> got(count * t);
                CanaryDeviceBuffer keys(dev.device_id(), got.size() * sizeof(std::int64_t));
                Tensor out(keys.span(), DType::I64, {count, t});
                for (bool prepared : {false, true}) {
                    CAPTURE(prepared);
                    if (prepared)
                        linear_candidates(packet, w.weight, out, spec, policy, ws, exec);
                    else
                        linear_candidates(x, w.weight, out, spec, policy, ws, exec);
                    dev.synchronize();
                    CHECK(ws.remaining_bytes() == capacity);
                    REQUIRE(work.verify_guards());
                    REQUIRE(keys.verify_guards());
                    CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * sizeof(std::int64_t),
                                          cudaMemcpyDeviceToHost));
                    for (int tok = 0; tok < t; ++tok) {
                        const int base = (tok % 2) * n;
                        for (int rank = 0; rank < count; ++rank) {
                            const int idx = tok * count + rank;
                            const auto key = static_cast<std::uint64_t>(got[idx]);
                            const int row = unpack_candidate_id(key) - n;
                            REQUIRE(row >= 0);
                            REQUIRE(row < n);
                            if (rank) CHECK(static_cast<std::uint64_t>(got[idx - 1]) > key);
                            const double score = unpack_candidate_score(key);
                            CHECK(std::abs(score - scores[base + row]) < 0.01 * std::abs(scores[base + row]));
                            CHECK(std::abs(score - ranks[base + rank]) < 0.01 * std::abs(ranks[base + rank]));
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("linear_split writes narrow, strided slices in eager and graph execution") {
    auto& dev        = gpu();
    const auto exec  = dev.compute_view();
    auto check       = [&](QType qtype, int n, int k, int t, int width, ActivationPolicy policy,
                           bool packet, double tolerance) {
        CAPTURE(qtype);
        CAPTURE(t);
        CAPTURE(width);
        CAPTURE(packet);
        auto wb = make_test_weight(dev, qtype, n, k, 0xA101ULL);
        prepare_test_weight(wb, exec);
        const int rows[]    = {width, n - width};
        const auto capacity = linear_split_workspace_capacity_bytes(qtype, wb.weight.layout, rows,
                                                                    k, policy, t, t, true);
        CHECK(linear_split_workspace_capacity_bytes(qtype, wb.weight.layout, rows, k, policy, 1, t,
                                                    true) >= capacity);
        CanaryDeviceBuffer scratch(dev.device_id(), capacity);
        CanaryDeviceBuffer input(dev.device_id(), std::size_t(k) * t * 2);
        CanaryDeviceBuffer output(dev.device_id(), std::size_t(n) * t * 2);
        const auto bias = make_host_bf16(n, 0xA102ULL);
        DeviceBuffer db(dev.device_id(), bias.size() * 2);
        db.copy_from_host(bias.data(), bias.size() * 2);
        Tensor x(input.span(), DType::BF16, {k, t});
        Tensor b(db.span(), DType::BF16, {n});
        Tensor y(output.span(), DType::BF16, {n, t});
        // Reverse the two slices so a dense store cannot satisfy the contract.
        const SplitOutputSlice slices[]          = {{y, n - width, width}, {y, 0, n - width}};
        const ActivationConsumerDesc consumers[] = {{qtype, wb.weight.layout, policy, k, 1.0F, n}};
        const auto plan = packet ? plan_activation_packet(consumers, t, t) : ActivationPacketPlan{};
        CanaryDeviceBuffer storage(dev.device_id(), plan.packet_bytes);
        CanaryDeviceBuffer prep(dev.device_id(), plan.prepare_scratch_bytes);
        for (bool graph : {false, true}) {
            CAPTURE(graph);
            const auto h = make_host_bf16(std::size_t(k) * t, graph ? 0xA103ULL : 0xA104ULL);
            CUDA_CHECK(cudaMemcpyAsync(x.data, h.data(), x.bytes(), cudaMemcpyHostToDevice,
                                       cuda_stream_of(exec)));
            ActivationPacket pkt{};
            pkt.opaque_storage = storage.span();
            WorkspaceArena pws(prep.span());
            if (packet) prepare_activation_packet(x, plan, pkt, pws, exec);
            WorkspaceArena ws(scratch.span());
            auto launch = [&] {
                if (packet) {
                    linear_split(pkt, wb.weight, slices, policy, ws, exec, &b);
                } else {
                    linear_split(x, wb.weight, slices, policy, ws, exec, &b);
                }
            };
            if (graph)
                capture_and_replay_graph(cuda_stream_of(exec), launch);
            else
                launch();
            dev.synchronize();
            CHECK(input.verify_guards());
            CHECK(output.verify_guards());
            CHECK(scratch.verify_guards());
            CHECK(storage.verify_guards());
            CHECK(prep.verify_guards());

            std::vector<std::uint16_t> got(std::size_t(n) * t);
            CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
            for (int i = 0; i < t; ++i) {
                auto first = got.begin() + i * n;
                std::rotate(first, first + n - width, first + n);
            }
            std::vector<double> ref;
            reference_linear_f64(wb.host_view, h.data(), t, bias.data(), nullptr, {}, ref);
            CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < tolerance);
        }
    };

    for (int t : {1, 2, 16, 32, 33, 130, 512, 2048, 8192}) {
        check(QType::BF16, 80, 512, t, 16, ActivationPolicy::A16Only, false, 0.015);
    }
    check(QType::BF16, 32, 4096, 130, 16, ActivationPolicy::A16Only, false, 0.015);
    check(QType::BF16, 80, 4096, 2048, 16, ActivationPolicy::A16Only, false, 0.015);
}

TEST_CASE("Split projections preserve parent bias indices and independent segment strides") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    struct Shape {
        QType qtype;
        int k, tokens;
        std::vector<int> rows;
        int padding;
        ActivationPolicy policy;
    };
    constexpr auto a8 = ActivationPolicy::AllowA8;
    constexpr auto a16 = ActivationPolicy::A16Only;
    const Shape cases[] = {
        {QType::MXFP8, 4096, 4096, {4096, 4096, 4096}, 0, a8},
        {QType::MXFP8, 4096, 64, {4096, 4096, 4096}, 0, a16},
        {QType::MXFP8, 1024, 384, {1024, 1024, 1024}, 0, a8},
        {QType::MXFP8, 1024, 513, {1023, 1026, 1023}, 1, a8},
        {QType::BF16, 4096, 2048, {32, 128, 128}, 0, a16},
        {QType::MXFP8, 1024, 32, {129, 254, 129}, 1, a16},
        {QType::MXFP8, 1024, 257, {129, 254, 129}, 1, a8},
        {QType::MXFP8, 1024, 129, {64, 128, 320}, 2, a8},
        {QType::BF16, 4096, 192, {63, 65, 128}, 1, a16},
        {QType::BF16, 128, 7, {96, 64, 96}, 2, a16},
        {QType::BF16, 128, 7, {96, 64, 96}, 8, a16},
        {QType::BF16, 4096, 1, {512, 128, 128}, 0, a16},
        {QType::BF16, 4096, 8, {512, 128, 128, 1536}, 0, a16},
        {QType::BF16, 4096, 64, {512, 128, 128, 1536, 32}, 0, a16},
        {QType::BF16, 4096, 256, {512, 128, 128, 1536, 32}, 0, a16},
        {QType::Q8_G32_FP16, 1024, 127, {129, 254, 129}, 1, a16},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, 1024, 128, {160, 192, 160}, 0, a8},
        {QType::NVFP4, 1024, 128, {160, 192, 160}, 0, ActivationPolicy::AllowA4},
    };
    for (const auto& c : cases) {
        const int n = std::accumulate(c.rows.begin(), c.rows.end(), 0);
        CAPTURE(n);
        CAPTURE(c.tokens);
        auto wb = make_test_weight(dev, c.qtype, n, c.k, 0x6348ULL);
        auto hx = make_host_bf16(static_cast<std::size_t>(c.tokens) * c.k, 0x44ULL);
        auto hb = make_host_bf16(n, 0x47ULL);
        DeviceBuffer dx(dev.device_id(), hx.size() * 2);
        DeviceBuffer db(dev.device_id(), hb.size() * 2);
        dx.copy_from_host(hx.data(), dx.size());
        db.copy_from_host(hb.data(), db.size());
        Tensor x(dx.span(), DType::BF16, {c.k, c.tokens});
        Tensor bias(db.span(), DType::BF16, {n});
        const auto capacity = [&] {
            return linear_split_workspace_capacity_bytes(
                c.qtype, wb.weight.layout, c.rows, c.k, c.policy, c.tokens, c.tokens, true);
        };
        const bool invalid_width = std::any_of(c.rows.begin(), c.rows.end(),
                                               [](int r) { return r % 8 != 0; });
        if (invalid_width) { CHECK_THROWS_AS(capacity(), std::invalid_argument); }
        const auto bytes = invalid_width ? 0 : capacity();
        CanaryDeviceBuffer scratch(dev.device_id(), std::max<std::size_t>(bytes, 256));
        WorkspaceArena ws(scratch.span());
        std::vector<SplitOutputSlice> slices(c.rows.size());
        std::vector<DeviceBuffer> buffers;
        for (std::size_t j = 0; j < slices.size(); ++j) {
            const int ld = c.rows[j] + 2 * c.padding;
            buffers.emplace_back(dev.device_id(), static_cast<std::size_t>(ld) * c.tokens * 2);
            buffers.back().fill(0x55);
            slices[j] = {Tensor(buffers.back().span(), DType::BF16, {ld, c.tokens}),
                         c.padding, c.rows[j]};
        }
        if (invalid_width || c.padding % 8) {
            CHECK_THROWS_AS(linear_split(x, wb.weight, slices, c.policy, ws, exec, &bias),
                            std::invalid_argument);
            continue;
        }
        linear_split(x, wb.weight, slices, c.policy, ws, exec, &bias);
        dev.synchronize();
        REQUIRE(scratch.verify_guards());
        int begin = 0;
        for (std::size_t j = 0; j < slices.size(); ++j) {
            const int ld = slices[j].dst.ne[0];
            std::vector<std::uint16_t> data(static_cast<std::size_t>(ld) * c.tokens);
            buffers[j].copy_to_host(data.data(), buffers[j].size());
            const std::array<int, 6> rows = {begin, begin + 1, begin + 15, begin + c.rows[j] / 2,
                                             begin + c.rows[j] - 2, begin + c.rows[j] - 1};
            std::vector<double> ref;
            reference_linear_f64(wb.host_view, hx.data(), c.tokens, hb.data(), nullptr, rows, ref);
            std::vector<std::uint16_t> selected;
            for (int t = 0; t < c.tokens; ++t) {
                for (int pad = 0; pad < c.padding; ++pad) {
                    CHECK(data[t * ld + pad] == 0x5555);
                    CHECK(data[(t + 1) * ld - 1 - pad] == 0x5555);
                }
                for (int r : rows) { selected.push_back(data[t * ld + c.padding + r - begin]); }
            }
            const auto error = compare_bf16_vs_f64(selected, ref);
            CHECK(error.rel_l2 < (c.policy == a16 ? 0.015 : c.policy == a8 ? 0.08 : 0.25));
            begin += c.rows[j];
        }
    }
}

TEST_CASE("Negative validation throws on bad arguments and unsupported QTypes") {
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, 0, 64,
                                                 ActivationPolicy::A16Only, 1, 8));
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, 64, 64,
                                                 ActivationPolicy::A16Only, 16, 8));
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::FP4_E2M1_G256_FP32, QuantLayout::Contiguous,
                                                 64, 64, ActivationPolicy::A16Only, 1, 8));
}


TEST_CASE("NVFP4 and NVFP4_MUL cover A16Only, AllowA4, all 4 epilogues, Split, SwiGLU, Candidates, ActivationPacket 1->N, and CUDA Graph") {
    if (!common::target_capabilities().supports_linear_qtype(QType::NVFP4)) { return; }
    auto& dev = gpu();
    auto exec = dev.compute_view();

    struct Case {
        QType qt;
        ActivationPolicy pol;
        std::int32_t n, k, t;
        double rel_tol;
    };
    const Case cases[] = {
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 1,   2.0e-2},
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 4,   2.0e-2},
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 33,  2.0e-2},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 17,  1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 129, 1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 260, 1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 320,  32,  1.2e-1},
        {QType::NVFP4_MUL, ActivationPolicy::A16Only, 256, 1024, 1,   2.0e-2},
        {QType::NVFP4_MUL, ActivationPolicy::A16Only, 256, 1024, 65,  2.0e-2},
        {QType::NVFP4_MUL, ActivationPolicy::AllowA4, 256, 1024, 65,   1.2e-1},
    };
    for (const auto& sc : cases) {
        auto wb  = make_test_weight(dev, sc.qt, sc.n, sc.k, 0x771ULL ^ sc.t);
        if (sc.qt == QType::NVFP4_MUL && sc.pol == ActivationPolicy::AllowA4) {
            wb.weight.input_scale = 16.0F;
        }
        auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * sc.t, 0x882ULL ^ sc.t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
        Tensor x_t(d_x.span(), DType::BF16, {sc.k, sc.t});

        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), sc.t, nullptr, nullptr, {}, ref);

        const auto bytes = linear_workspace_capacity_bytes(
            sc.qt, wb.weight.layout, sc.n, sc.k, sc.pol, sc.t, sc.t);
        CanaryDeviceBuffer workspace(dev.device_id(), bytes);
        WorkspaceArena ws(workspace.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * sc.t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {sc.n, sc.t});
        linear(x_t, wb.weight, out_t, sc.pol, ws, exec);
        dev.synchronize();
        CHECK(workspace.verify_guards());
        CHECK(d_out.verify_guards());
        std::vector<std::uint16_t> got(static_cast<std::size_t>(sc.n) * sc.t);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < sc.rel_tol);
    }

    // Test ActivationPacket 1->N fan-out (prequantized A4 reuse across 2 weights + Split + SwiGLU + Candidates + CUDA Graph!)
    const std::int32_t n = 256, k = 1024, t = 140;
    auto wb1 = make_test_weight(dev, QType::NVFP4, n, k, 0xA101ULL);
    auto wb2 = make_test_weight(dev, QType::NVFP4, n, k, 0xA202ULL);
    wb2.weight.input_scale = wb1.weight.input_scale; // shared activation scale across Q/K/V
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA303ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA404ULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xA505ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemcpyAsync(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemcpyAsync(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::array<ActivationConsumerDesc, 2> consumers = {{
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, k, wb1.weight.input_scale},
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, k, wb2.weight.input_scale},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 256, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::NVFP4, wb1.weight.layout, n, k, ActivationPolicy::AllowA4, 1, 256, true, true),
        linear_swiglu_workspace_capacity_bytes(QType::NVFP4, wb1.weight.layout, n, k, ActivationPolicy::AllowA4, 1, 256, true));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());

    // Fan-out 1: BiasResidual epilogue with prequantized packet
    CanaryDeviceBuffer d_out1(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out1_t(d_out1.span(), DType::BF16, {n, t});
    linear(pkt, wb1.weight, out1_t, ActivationPolicy::AllowA4, ws, exec, {&b_t, &r_t});

    // Fan-out 2: Split output (128 + 128) with prequantized packet
    CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
    Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
    const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
    linear_split(pkt, wb2.weight, slices, ActivationPolicy::AllowA4, ws, exec, &b_t);

    // Fan-out 3: SwiGLU with prequantized packet
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(pkt, wb1.weight, sw_t, ActivationPolicy::AllowA4, ws, exec, &b_t, 5.0F);
    dev.synchronize();

    CHECK(pkt_buf.verify_guards());
    CHECK(ws_buf.verify_guards());
    CHECK(d_out1.verify_guards());
    CHECK(d_s1.verify_guards());
    CHECK(d_s2.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref1, ref2, ref_sw;
    reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref1);
    reference_linear_f64(wb2.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref2);
    reference_linear_swiglu_f64(wb1.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);

    std::vector<std::uint16_t> got1(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out1.span().data, got1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(got1, ref1).rel_l2 < 1.2e-1);

    std::vector<std::uint16_t> got_s1(static_cast<std::size_t>(128) * t), got_s2(static_cast<std::size_t>(128) * t);
    CUDA_CHECK(cudaMemcpy(got_s1.data(), d_s1.span().data, got_s1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_s2.data(), d_s2.span().data, got_s2.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> merged(static_cast<std::size_t>(n) * t);
    for (int col = 0; col < t; ++col) {
        std::copy_n(got_s1.data() + col * 128, 128, merged.data() + col * n);
        std::copy_n(got_s2.data() + col * 128, 128, merged.data() + col * n + 128);
    }
    CHECK(compare_bf16_vs_f64(merged, ref2).rel_l2 < 1.2e-1);

    std::vector<std::uint16_t> got_sw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(got_sw.data(), d_sw.span().data, got_sw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(got_sw, ref_sw).rel_l2 < 1.5e-1);

    // CUDA Graph capture + mutated input replay for NVFP4 AllowA4!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb1.weight, out1_t, ActivationPolicy::AllowA4, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xBEEFULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cuda_stream_of(exec)));
    dev.synchronize();
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out1.span().data, got1.size() * 2, cudaMemcpyDeviceToHost));
    reference_linear_f64(wb1.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref1);
    CHECK(compare_bf16_vs_f64(got1, ref1).rel_l2 < 1.2e-1);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("Q8_G32_FP16 linear engine: epilogues, odd shapes, split, swiglu, graph") {
    if (!common::target_capabilities().supports_linear_qtype(QType::Q8_G32_FP16)) { return; }
    DeviceContext dev(0);
    auto exec = dev.execution_view();

    // Bias and residual on aligned weights and weights with row or K padding.
    struct ShapeCfg { int n; int k; std::vector<int> tokens; };
    const std::vector<ShapeCfg> shapes = {
        {256, 1024, {1, 2, 4, 8, 16, 33, 64, 129}},
        {96,  192,  {1, 3, 17, 65}}, // unseen odd N (not %128) & padded K (192 -> 256)!
    };
    for (const auto& sc : shapes) {
        auto wb = make_test_weight(dev, QType::Q8_G32_FP16, sc.n, sc.k, 0x8100ULL + sc.n);
        for (int t : sc.tokens) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * t, 0x8200ULL + t);
            auto h_b = make_host_bf16(static_cast<std::size_t>(sc.n), 0x8300ULL + sc.n);
            auto h_r = make_host_bf16(static_cast<std::size_t>(sc.n) * t, 0x8400ULL + t);

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
            DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Tensor x_t(d_x.span(), DType::BF16, {sc.k, t});
            Tensor b_t(d_b.span(), DType::BF16, {sc.n});
            Tensor r_t(d_r.span(), DType::BF16, {sc.n, t});

            std::vector<double> ref_br;
            reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

            const auto bytes = linear_workspace_capacity_bytes(
                wb.weight.qtype, wb.weight.layout, sc.n, sc.k, ActivationPolicy::A16Only,
                t, t, true, true);
            CanaryDeviceBuffer workspace(dev.device_id(), bytes);
            WorkspaceArena ws(workspace.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sc.n, t});
            std::vector<std::uint16_t> got(static_cast<std::size_t>(sc.n) * t);
            // Default dispatch + BiasResidual epilogue
            linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 1.5e-2);
        }
    }

    // 2. Split + SwiGLU + Candidates + ActivationPacket + CUDA Graph mutated replay
    const int n = 256, k = 1024, t = 65;
    auto wb = make_test_weight(dev, QType::Q8_G32_FP16, n, k, 0x8800ULL);
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x8810ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x8820ULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0x8830ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true, true),
        std::max(
            linear_swiglu_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true),
            linear_candidates_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, CandidateSpec{CandidateKind::TopK, 8, false}, ActivationPolicy::A16Only, 1, 128, true)));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());

    // Split
    CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
    Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
    const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
    linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);

    // SwiGLU
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(ws_buf.verify_guards());
    CHECK(d_s1.verify_guards());
    CHECK(d_s2.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref_sp, ref_sw;
    reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref_sp);
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);

    std::vector<std::uint16_t> gs1(static_cast<std::size_t>(128) * t), gs2(static_cast<std::size_t>(128) * t);
    CUDA_CHECK(cudaMemcpy(gs1.data(), d_s1.span().data, gs1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gs2.data(), d_s2.span().data, gs2.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> merged(static_cast<std::size_t>(n) * t);
    for (int col = 0; col < t; ++col) {
        std::copy_n(gs1.data() + col * 128, 128, merged.data() + col * n);
        std::copy_n(gs2.data() + col * 128, 128, merged.data() + col * n + 128);
    }
    CHECK(compare_bf16_vs_f64(merged, ref_sp).rel_l2 < 1.5e-2);

    std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.0e-2);

    // CUDA Graph capture + mutated replay
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
    linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0x8999ULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cuda_stream_of(exec)));
    dev.synchronize();
    CHECK(d_out.verify_guards());
    std::vector<std::uint16_t> got_g(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got_g.data(), d_out.span().data, got_g.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref_g;
    reference_linear_f64(wb.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref_g);
    CHECK(compare_bf16_vs_f64(got_g, ref_g).rel_l2 < 1.5e-2);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("FP8_E4M3FN_ROW_BF16 linear engine: A16 & A8, ActivationPacket 1->N, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb1 = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, n, k, 0xF801ULL);
    auto wb2 = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, n, k, 0xF802ULL);

    // Bias and residual across decode and prefill sizes.
    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF810ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xF820ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xF830ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_br;
        reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        const std::size_t ws_cap = linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 256, true, true);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        // BiasResidual epilogue via public API
        linear(x_t, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
        dev.synchronize();
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 8.0e-2);
    }

    // 2. True ActivationPacket 1->N A8 fan-out + Split + SwiGLU + CUDA Graph replay!
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF899ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xF8AAULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xF8BBULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::array<ActivationConsumerDesc, 2> consumers = {{
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, k, 1.0F},
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, k, 1.0F},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 128, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 128, true, true),
        linear_swiglu_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 128, true));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});

    linear(pkt, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
    linear_swiglu(pkt, wb2.weight, sw_t, ActivationPolicy::AllowA8, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(pkt_buf.verify_guards());
    CHECK(ws_buf.verify_guards());
    CHECK(d_out.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref1, ref_sw;
    reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref1);
    reference_linear_swiglu_f64(wb2.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
    std::vector<std::uint16_t> g1(static_cast<std::size_t>(n) * t), gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(g1.data(), d_out.span().data, g1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(g1, ref1).rel_l2 < 8.0e-2);
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 1.0e-1);

    // CUDA Graph capture + mutated replay
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF8CCULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
    dev.synchronize();
    CUDA_CHECK(cudaMemcpy(g1.data(), d_out.span().data, g1.size() * 2, cudaMemcpyDeviceToHost));
    reference_linear_f64(wb1.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref1);
    CHECK(compare_bf16_vs_f64(g1, ref1).rel_l2 < 8.0e-2);
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("MXFP8 linear engine: A16 & A8, ActivationPacket 1->N, Split, SwiGLU, Graph") {
    if (!common::target_capabilities().supports_linear_qtype(QType::MXFP8)) { return; }
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb = make_test_weight(dev, QType::MXFP8, n, k, 0xA801ULL);

    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA810ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA820ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xA830ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_br;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        const std::size_t ws_cap = linear_workspace_capacity_bytes(
            QType::MXFP8, wb.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 256, true, true);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        linear(x_t, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
        dev.synchronize();
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 8.0e-2);
    }

    // ActivationPacket 1->N + CUDA Graph replay
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA899ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});

    const std::array<ActivationConsumerDesc, 1> consumers = {{
        {QType::MXFP8, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, k, 1.0F},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 128, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    DeviceBuffer ws_buf(dev.device_id(), 4096);
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {});
    CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA8BBULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
    dev.synchronize();
    CHECK(pkt_buf.verify_guards());
    CHECK(d_out.verify_guards());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref2;
    reference_linear_f64(wb.host_view, h_x2.data(), t, nullptr, nullptr, {}, ref2);
    CHECK(compare_bf16_vs_f64(got, ref2).rel_l2 < 8.0e-2);
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("FP8_E4M3FN_BLOCK128X128_BF16 linear engine: A16/A8, Bias+Residual, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb = make_test_weight(dev, QType::FP8_E4M3FN_BLOCK128X128_BF16, n, k, 0xFB81ULL);

    for (int t : {1, 4, 16, 64, 129, 256}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB90ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xFBA0ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xFBB0ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_br;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        for (ActivationPolicy pol : {ActivationPolicy::A16Only, ActivationPolicy::AllowA8}) {
            const std::size_t ws_bytes = std::max<std::size_t>(
                4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_BF16,
                                                      wb.weight.layout, n, k, pol, 1, t, true, true));
            CanaryDeviceBuffer ws_buf(dev.device_id(), ws_bytes);
            WorkspaceArena ws(ws_buf.span());
            linear(x_t, wb.weight, out_t, pol, ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 6.0e-2);
        }
    }

    // Split output + SwiGLU check (exercises SMEM-staged SplitBf16Output epilogue + BF16 scales)
    const int t = 128;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFBC1ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});

    CanaryDeviceBuffer d_s0(dev.device_id(), 128ULL * t * 2);
    CanaryDeviceBuffer d_s1(dev.device_id(), 128ULL * t * 2);
    Tensor s0(d_s0.span(), DType::BF16, {128, t});
    Tensor s1(d_s1.span(), DType::BF16, {128, t});
    SplitOutputSlice splits[2] = {{s0, 0, 128}, {s1, 0, 128}};
    const std::size_t ws_bytes = std::max<std::size_t>(
        4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_BF16, wb.weight.layout,
                                              n, k, ActivationPolicy::AllowA8, 1, t, true, true));
    CanaryDeviceBuffer ws_buf(dev.device_id(), ws_bytes);
    WorkspaceArena ws(ws_buf.span());
    linear_split(x_t, wb.weight, splits, ActivationPolicy::AllowA8, ws, exec);
    dev.synchronize();
    CHECK(ws_buf.verify_guards());
    CHECK(d_s0.verify_guards());
    CHECK(d_s1.verify_guards());
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref);
    std::vector<std::uint16_t> got_s0(128ULL * t), got_s1(128ULL * t), merged(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got_s0.data(), d_s0.span().data, got_s0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_s1.data(), d_s1.span().data, got_s1.size() * 2, cudaMemcpyDeviceToHost));
    for (int col = 0; col < t; ++col) {
        std::copy_n(got_s0.data() + col * 128, 128, merged.data() + col * n);
        std::copy_n(got_s1.data() + col * 128, 128, merged.data() + col * n + 128);
    }
    CHECK(compare_bf16_vs_f64(merged, ref).rel_l2 < 6.0e-2);

    // SwiGLU check
    CanaryDeviceBuffer d_sw(dev.device_id(), 128ULL * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {128, t});
    ws.reset();
    linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::AllowA8, ws, exec);
    dev.synchronize();
    CHECK(d_sw.verify_guards());
    std::vector<double> ref_sw;
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, nullptr, 0.0F, {}, ref_sw);
    std::vector<std::uint16_t> got_sw(128ULL * t);
    CUDA_CHECK(cudaMemcpy(got_sw.data(), d_sw.span().data, got_sw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(got_sw, ref_sw).rel_l2 < 6.0e-2);
}

TEST_CASE("FP8_E4M3FN_BLOCK128X128_FP32 linear engine: epilogues, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb = make_test_weight(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, n, k, 0xFB01ULL);

    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB10ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xFB20ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xFB30ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_br;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        for (ActivationPolicy pol : {ActivationPolicy::A16Only, ActivationPolicy::AllowA8}) {
            const std::size_t prod_ws_bytes = std::max<std::size_t>(
                4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                      wb.weight.layout, n, k, pol, 1, t, true, true));
            CanaryDeviceBuffer prod_ws_buf(dev.device_id(), prod_ws_bytes);
            WorkspaceArena prod_ws(prod_ws_buf.span());
            linear(x_t, wb.weight, out_t, pol, prod_ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(prod_ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 6.0e-2);
        }
    }

    // Split + SwiGLU + CUDA Graph
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB99ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xFBAAULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    const std::size_t ws_cap = linear_swiglu_workspace_capacity_bytes(
        QType::FP8_E4M3FN_BLOCK128X128_FP32, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true);
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(ws_buf.verify_guards());
    CHECK(d_sw.verify_guards());
    std::vector<double> ref_sw;
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
    std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.5e-2);

    // FP8_BLOCK ActivationPacket 1->N + AllowA8 + CUDA Graph replay
    {
        const std::array<ActivationConsumerDesc, 1> consumers = {{
            {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128,
             ActivationPolicy::AllowA8, k, 1.0F},
        }};
        const auto plan = plan_activation_packet(consumers, 1, 128, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
        CHECK(plan.packet_bytes > 0);
        CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
        ActivationPacket pkt{};
        pkt.opaque_storage = pkt_buf.span();
        DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
        WorkspaceArena prep_ws(prep_ws_buf.span());
        const std::size_t a8_ws_cap = std::max<std::size_t>(
            4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                  wb.weight.layout, n, k,
                                                  ActivationPolicy::AllowA8, 1, 128, false, false));
        CanaryDeviceBuffer a8_ws_buf(dev.device_id(), a8_ws_cap);
        WorkspaceArena a8_ws(a8_ws_buf.span());
        CanaryDeviceBuffer d_pout(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor pout_t(d_pout.span(), DType::BF16, {n, t});

        cudaGraph_t pgraph     = nullptr;
        cudaGraphExec_t pgexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
        prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
        linear(pkt, wb.weight, pout_t, ActivationPolicy::AllowA8, a8_ws, exec, {});
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &pgraph));
        CUDA_CHECK(cudaGraphInstantiate(&pgexec, pgraph, nullptr, nullptr, 0));
        auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB88ULL);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice,
                                   cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphLaunch(pgexec, cuda_stream_of(exec)));
        dev.synchronize();
        CHECK(pkt_buf.verify_guards());
        CHECK(a8_ws_buf.verify_guards());
        CHECK(d_pout.verify_guards());
        std::vector<std::uint16_t> pgot(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(pgot.data(), d_pout.span().data, pgot.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref2;
        reference_linear_f64(wb.host_view, h_x2.data(), t, nullptr, nullptr, {}, ref2);
        CHECK(compare_bf16_vs_f64(pgot, ref2).rel_l2 < 6.0e-2);
        CUDA_CHECK(cudaGraphExecDestroy(pgexec));
        CUDA_CHECK(cudaGraphDestroy(pgraph));
    }
}

TEST_CASE("Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16 independent engines: epilogues, Split, SwiGLU, Graph") {
    if (!common::target_capabilities().supports_linear_qtype(QType::Q4_G64_FP16)) { return; }
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    for (QType qt : {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16}) {
        auto wb = make_test_weight(dev, qt, n, k, 0x4560ULL + static_cast<int>(qt) * 100);
        for (int t : {1, 2, 3, 4, 8, 16, 33, 64, 129}) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4570ULL + t);
            auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x4580ULL);
            auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0x4590ULL + t);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
            DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Tensor x_t(d_x.span(), DType::BF16, {k, t});
            Tensor b_t(d_b.span(), DType::BF16, {n});
            Tensor r_t(d_r.span(), DType::BF16, {n, t});

            std::vector<double> ref_br;
            reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

            const std::size_t prod_ws_bytes = std::max<std::size_t>(
                4096, linear_workspace_capacity_bytes(qt, wb.weight.layout, n, k,
                                                      ActivationPolicy::A16Only, 1, t, true, true));
            CanaryDeviceBuffer prod_ws_buf(dev.device_id(), prod_ws_bytes);
            WorkspaceArena prod_ws(prod_ws_buf.span());
            linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, prod_ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(prod_ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 1.5e-2);
        }

        // Split + SwiGLU + CUDA Graph mutated replay
        const int t = 65;
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4600ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x4610ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        const std::size_t ws_cap = linear_swiglu_workspace_capacity_bytes(
            qt, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());

        CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
        CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
        Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
        Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
        const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
        linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);

        CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
        Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
        linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
        dev.synchronize();
        CHECK(ws_buf.verify_guards());
        CHECK(d_s1.verify_guards());
        CHECK(d_s2.verify_guards());
        CHECK(d_sw.verify_guards());

        std::vector<double> ref_sw;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
        std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
        CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.0e-2);

        // CUDA Graph capture + mutated replay
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
        linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, nullptr});
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4699ULL);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
        dev.synchronize();
        std::vector<std::uint16_t> gg(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(gg.data(), d_out.span().data, gg.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref_g;
        reference_linear_f64(wb.host_view, h_x2.data(), t, h_b.data(), nullptr, {}, ref_g);
        CHECK(compare_bf16_vs_f64(gg, ref_g).rel_l2 < 1.5e-2);
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

TEST_CASE("linear_candidates 2-stage parallel TopK (N=8192 > 4096, K=16 and K=64)") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 8192, k = 128;
    auto wb = make_test_weight(dev, QType::BF16, n, k, 0x9911ULL, 0.1F, /*host_mirror=*/true);
    for (int t : {1, 3}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x9922ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});

        // Compute exact BF16-rounded logits reference via linear() + host sort
        auto lin_ws_bytes = linear_workspace_capacity_bytes(
            QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, 1, t);
        DeviceBuffer d_lws(dev.device_id(), std::max<std::size_t>(lin_ws_bytes, 4096));
        WorkspaceArena lws(d_lws.span());
        DeviceBuffer d_logits(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor logits_t(d_logits.span(), DType::BF16, {n, t});
        linear(x_t, wb.weight, logits_t, ActivationPolicy::A16Only, lws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<std::uint16_t> h_logits(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits.data(), h_logits.size() * 2,
                              cudaMemcpyDeviceToHost));

        for (int topk : {16, 64}) {
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = topk};
            auto ws_bytes = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 4096));
            WorkspaceArena ws(d_ws.span());
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(topk) * t * sizeof(std::int64_t));
            Tensor out_t(d_out.span(), DType::I64, {topk, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::int64_t> h_out(static_cast<std::size_t>(topk) * t);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost));
            std::vector<std::int64_t> ref_f64;
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, nullptr, spec, nullptr, ref_f64);
            for (int ti = 0; ti < t; ++ti) {
                if (topk > 32) {
                    // 2-pass BF16 path: bit-exact against linear() BF16 logits + host sort
                    std::vector<std::uint64_t> ref;
                    ref.reserve(static_cast<std::size_t>(n));
                    for (int r = 0; r < n; ++r) {
                        const float v = bf16_bits_to_float(h_logits[static_cast<std::size_t>(ti) * n + r]);
                        ref.push_back(pack_candidate_order_key(v, r));
                    }
                    std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), std::greater<>{});
                    for (int r = 0; r < topk; ++r) {
                        CHECK(static_cast<std::uint64_t>(h_out[static_cast<std::size_t>(ti) * topk + r]) == ref[r]);
                    }
                } else {
                    // Fused single-pass FP32 path: strictly higher precision than BF16 rounding;
                    // verify descending order, valid unique IDs, and FP32 score accuracy vs FP64 ref.
                    for (int r = 0; r < topk; ++r) {
                        const auto gk = static_cast<std::uint64_t>(h_out[static_cast<std::size_t>(ti) * topk + r]);
                        const auto rk = static_cast<std::uint64_t>(ref_f64[static_cast<std::size_t>(ti) * topk + r]);
                        CHECK(gk > 0ULL);
                        if (r > 0) {
                            const auto prev = static_cast<std::uint64_t>(h_out[static_cast<std::size_t>(ti) * topk + r - 1]);
                            CHECK(prev > gk);
                        }
                        CHECK(std::abs(unpack_candidate_score(gk) - unpack_candidate_score(rk)) < 1e-3);
                    }
                    CHECK(unpack_candidate_id(static_cast<std::uint64_t>(h_out[static_cast<std::size_t>(ti) * topk])) ==
                          unpack_candidate_id(static_cast<std::uint64_t>(ref_f64[static_cast<std::size_t>(ti) * topk])));
                }
            }
        }
    }
}


TEST_CASE("Two-pass candidate order handles signed ties and a partial token domain") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr int n = 4352, k = 128, t = 65, first = 131;
    constexpr auto policy = ActivationPolicy::A16Only;
    auto wb = make_test_weight(dev, QType::BF16, n, k, 0x19B7ULL);
    std::vector<std::uint16_t> input(k * t, 0), values(n);
    DeviceBuffer dx(dev.device_id(), input.size() * 2);
    DeviceBuffer db(dev.device_id(), values.size() * 2);
    dx.copy_from_host(input.data(), dx.size());
    Tensor x(dx.span(), DType::BF16, {k, t});
    Tensor bias(db.span(), DType::BF16, {n});
    struct Case {
        int top, rows, offset;
    };
    for (const auto c : {Case{8, 4095, -64}, Case{16, 4101, -31}, Case{32, 4231, 0}}) {
        CAPTURE(c.top);
        CAPTURE(c.rows);
        const CandidateSpec spec{.kind = CandidateKind::TopK, .k = c.top,
                                 .token_begin = first, .token_domain = first + c.rows};
        std::vector<std::uint64_t> ref;
        for (int r = 0; r < n; ++r) {
            const float score = r < c.rows ? static_cast<float>((r * 7) % 32 + c.offset) : 64.0F;
            values[r] = float_to_bf16_bits_rn(score);
            if (r < c.rows) { ref.push_back(pack_candidate_order_key(score, first + r)); }
        }
        std::sort(ref.begin(), ref.end(), std::greater<>{});
        db.copy_from_host(values.data(), db.size());
        const auto bytes = linear_candidates_workspace_capacity_bytes(
            QType::BF16, wb.weight.layout, n, k, spec, policy, 1, t, true);
        CanaryDeviceBuffer scratch(dev.device_id(), bytes);
        WorkspaceArena ws(scratch.span());
        std::vector<std::uint64_t> got(t * c.top);
        CanaryDeviceBuffer dy(dev.device_id(), got.size() * sizeof(std::uint64_t));
        Tensor y(dy.span(), DType::I64, {c.top, t});
        linear_candidates(x, wb.weight, y, spec, policy, ws, exec, &bias);
        dev.synchronize();
        REQUIRE(scratch.verify_guards());
        REQUIRE(dy.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, got.size() * sizeof(std::uint64_t),
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < t; ++i) {
            CHECK(std::equal(ref.begin(), ref.begin() + c.top, got.begin() + i * c.top));
        }
    }
}

TEST_CASE("Linear handles odd dimensions and executes within its queried workspace capacity") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr auto a16 = ActivationPolicy::A16Only;
    constexpr auto a8 = ActivationPolicy::AllowA8;
    struct Case {
        QType qtype;
        int n, k, tokens, max_tokens;
        ActivationPolicy policy;
        double tolerance;
    };
    const Case cases[] = {
        {QType::BF16, 128, 4097, 1, 1, a16, 1.5e-2},
        {QType::Q8_G32_FP16, 128, 2816, 1024, 1024, a16, 1.5e-2},
        {QType::Q8_G32_FP16, 1024, 128, 128, 128, a16, 1.5e-2},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, 192, 128, 2048, 2048, a16, 2.0e-2},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, 128, 8192, 249, 256, a8, 6.0e-2},
    };
    const auto& caps = common::target_capabilities();
    int tested = 0;
    for (const auto& sc : cases) {
        if (!caps.supports_linear_qtype(sc.qtype)) { continue; }
        ++tested;
        CAPTURE(sc.n);
        CAPTURE(sc.k);
        CAPTURE(sc.tokens);
        auto wb = make_test_weight(dev, sc.qtype, sc.n, sc.k, 0x1221ULL);
        if (sc.qtype == QType::BF16) {
            const auto preparer = make_weight_preparer();
            REQUIRE(preparer);
            const std::uint64_t shape[]{static_cast<std::uint64_t>(sc.n),
                                       static_cast<std::uint64_t>(sc.k)};
            const auto bytes = wb.dev_buf.span();
            const WeightParent parent{weight_geometry(sc.qtype, wb.weight.layout, shape),
                                      bytes.kind, bytes.device_id, bytes.data, {}};
            preparer->prepare_device_weight(parent, bytes, exec);
        }

        const auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * sc.tokens, 0x1222ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * sizeof(h_x[0]));
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice, cuda_stream_of(exec)));
        Tensor x(d_x.span(), DType::BF16, {sc.k, sc.tokens});

        const auto capacity = linear_workspace_capacity_bytes(
            sc.qtype, wb.weight.layout, sc.n, sc.k, sc.policy, 1, sc.max_tokens);
        const auto required = linear_workspace_capacity_bytes(
            sc.qtype, wb.weight.layout, sc.n, sc.k, sc.policy, sc.tokens, sc.tokens);
        REQUIRE(capacity >= required);
        CanaryDeviceBuffer d_ws(dev.device_id(), capacity);
        WorkspaceArena ws(d_ws.span());

        std::vector<std::uint16_t> got(static_cast<std::size_t>(sc.n) * sc.tokens);
        CanaryDeviceBuffer d_out(dev.device_id(), got.size() * sizeof(got[0]));
        Tensor out(d_out.span(), DType::BF16, {sc.n, sc.tokens});
        linear(x, wb.weight, out, sc.policy, ws, exec);
        dev.synchronize();
        CHECK(d_ws.verify_guards());
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * sizeof(got[0]),
                              cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), sc.tokens, nullptr, nullptr, {}, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < sc.tolerance);
    }
    CHECK(tested >= 2);
}

TEST_CASE("Linear planning rejects unsupported block scale types and MXFP8 geometry") {
    const auto& caps      = common::target_capabilities();
    constexpr auto policy = ActivationPolicy::A16Only;
    if (!caps.supports_linear(QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128)) {
        CHECK_THROWS_WITH_AS(
            (void)linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_BF16,
                                                 QuantLayout::BlockScaleM128K128, 128, 128, policy, 1, 8),
            doctest::Contains("unsupported QType"), std::invalid_argument);
    }
    if (caps.supports_linear(QType::MXFP8, QuantLayout::RowGroupScale)) {
        auto& dev = gpu();
        const auto exec = dev.compute_view();
        auto wb = make_test_weight(dev, QType::MXFP8, 128, 32, 0x1223ULL);
        DeviceBuffer d_x(dev.device_id(), 32 * sizeof(std::uint16_t));
        DeviceBuffer d_out(dev.device_id(), 128 * sizeof(std::uint16_t));
        Tensor x(d_x.span(), DType::BF16, {32, 1});
        Tensor out(d_out.span(), DType::BF16, {128, 1});
        WorkspaceArena ws;
        const auto no_kernel = doctest::Contains("no eligible kernel");
        CHECK_THROWS_WITH_AS(
            (void)linear_workspace_capacity_bytes(wb.weight.qtype, wb.weight.layout, 128, 32, policy, 1, 1),
            no_kernel, std::invalid_argument);
        CHECK_THROWS_WITH_AS(linear(x, wb.weight, out, policy, ws, exec), no_kernel, std::invalid_argument);
    }
}

TEST_CASE("NVFP4 requantizes packets when the activation scales differ") {
    if (!common::target_capabilities().supports_linear_qtype(QType::NVFP4)) { return; }
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr int n = 1024, k = 1024, t = 128;
    constexpr auto policy = ActivationPolicy::AllowA4;
    auto wb = make_test_weight(dev, QType::NVFP4, n, k, 0x1224ULL);
    wb.weight.input_scale = 0x1p-17F;
    // Both packet scales can encode this magnitude exactly, with different block scales.
    constexpr float magnitude = 0x1.8p17F;
    const auto positive = float_to_bf16_bits_rn(magnitude);
    const auto negative = float_to_bf16_bits_rn(-magnitude);
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(k) * t);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = (splitmix64(i ^ 0x1225ULL) & 1U) != 0 ? positive : negative;
    }
    DeviceBuffer d_x(dev.device_id(), h_x.size() * sizeof(h_x[0]));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    Tensor x(d_x.span(), DType::BF16, {k, t});

    const ActivationConsumerDesc consumer{QType::NVFP4, wb.weight.layout, policy, k, 0x1p-18F};
    const auto plan = plan_activation_packet(std::span(&consumer, 1), t, t, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
    REQUIRE(plan.packet_bytes > 0);
    CanaryDeviceBuffer packet_storage(dev.device_id(), plan.packet_bytes);
    ActivationPacket packet{};
    packet.opaque_storage = packet_storage.span();
    CanaryDeviceBuffer scratch(dev.device_id(), plan.prepare_scratch_bytes);
    WorkspaceArena scratch_ws(scratch.span());
    prepare_activation_packet(x, plan, packet, scratch_ws, exec);

    const auto capacity = linear_workspace_capacity_bytes(wb.weight.qtype, wb.weight.layout,
                                                           n, k, policy, t, t);
    CanaryDeviceBuffer d_ws(dev.device_id(), capacity);
    WorkspaceArena ws(d_ws.span());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);
    DeviceBuffer d_out(dev.device_id(), got.size() * sizeof(got[0]));
    Tensor out(d_out.span(), DType::BF16, {n, t});

    linear(packet, wb.weight, out, policy, ws, exec);
    dev.synchronize();
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref);
    CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 1.0e-2);
    CHECK(packet_storage.verify_guards());
    CHECK(d_ws.verify_guards());
}

TEST_CASE("Top1WithLse covers the last partial token band against FP64") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr int n = 384, k = 4096, max_t = 6145, patterns = 7;
    constexpr auto policy = ActivationPolicy::A16Only;
    const CandidateSpec spec{.kind = CandidateKind::Top1WithLse};
    // A signed power-of-two impulse makes the dot product exact in FP32.
    // A non-tile-sized cycle makes any repetition or shift at a band boundary visible.
    std::vector<std::uint16_t> hx(std::size_t(k) * max_t);
    for (int i = 0; i < max_t; ++i) {
        const int pattern = i % patterns;
        hx[std::size_t(i) * k + 503 * pattern] =
            float_to_bf16_bits_rn(pattern % 2 ? -2.0F : 1.0F);
    }
    DeviceBuffer dx(dev.device_id(), hx.size() * sizeof(hx[0]));
    dx.copy_from_host(hx.data(), dx.size());
    for (auto q : {QType::BF16, QType::FP8_E4M3FN_ROW_BF16, QType::MXFP8, QType::Q4_G64_FP16}) {
        CAPTURE(q);
        auto wb = make_test_weight(dev, q, n, k, 0x2E57ULL, 0.125F);
        prepare_test_weight(wb, exec);
        std::vector<std::int64_t> ref;
        reference_linear_candidates_f64(wb.host_view, hx.data(), patterns, nullptr, spec, nullptr, ref);
        // An exact impulse lets us independently check both FP32 scores and
        // the BF16 logits materialized by a two-pass route, including ID ties.
        std::vector<double> scores;
        reference_linear_f64(wb.host_view, hx.data(), patterns, nullptr, nullptr, {}, scores);
        std::array<double, patterns> rounded_lse{};
        std::array<std::uint64_t, patterns> rounded_best{};
        for (int pattern = 0; pattern < patterns; ++pattern) {
            double sum = 0.;
            for (int row = 0; row < n; ++row) {
                const float value = bf16_bits_to_float(float_to_bf16_bits_rn(
                    static_cast<float>(scores[pattern * n + row])));
                sum += std::exp(double(value));
                rounded_best[pattern] = std::max(rounded_best[pattern],
                                                  pack_candidate_order_key(value, row));
            }
            rounded_lse[pattern] = std::log(sum);
        }
        for (int t : {8, 15, 32, 33, max_t}) {
            CAPTURE(t);
            const Tensor x(dx.span(), DType::BF16, {k, t});
            const auto size = linear_candidates_workspace_capacity_bytes(
                q, wb.weight.layout, n, k, spec, policy, t, t, false);
            CanaryDeviceBuffer scratch(dev.device_id(), size);
            WorkspaceArena ws(scratch.span());
            std::vector<std::int64_t> got(2 * t);
            CanaryDeviceBuffer dy(dev.device_id(), got.size() * sizeof(got[0]));
            Tensor out(dy.span(), DType::I64, {2, t});
            linear_candidates(x, wb.weight, out, spec, policy, ws, exec);
            dev.synchronize();
            CHECK(scratch.verify_guards());
            CHECK(dy.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * sizeof(got[0]),
                                  cudaMemcpyDeviceToHost));
            bool fused = true, materialized = true;
            for (int i = 0; i < t; ++i) {
                const int p = i % patterns;
                const auto id = unpack_candidate_id(got[2 * i]);
                const double actual = std::bit_cast<double>(got[2 * i + 1]);
                const double expected = std::bit_cast<double>(ref[2 * p + 1]);
                fused &= id == unpack_candidate_id(ref[2 * p]) &&
                         std::abs(actual - expected) < 1e-12;
                materialized &= id == unpack_candidate_id(rounded_best[p]) &&
                                std::abs(actual - rounded_lse[p]) < 1e-12 &&
                                std::abs(actual - expected) < 0.05;
            }
            REQUIRE((fused || materialized));
        }
    }
}

TEST_CASE("Candidate keys and log-sum-exp agree on NaNs, signed zero and infinities") {
    auto& dev = gpu();
    const auto exec = dev.compute_view();
    constexpr int n = 4, k = 32, t = 1;
    constexpr auto qtype = QType::BF16;
    constexpr auto policy = ActivationPolicy::A16Only;
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    CHECK(pack_candidate_order_key(-0.0F, 1) == pack_candidate_order_key(0.0F, 1));
    CHECK(pack_candidate_order_key(nan, 1) == 0);

    auto wb = make_test_weight(dev, qtype, n, k, 0x1226ULL);
    const std::array<std::uint16_t, k> h_x{};
    DeviceBuffer d_x(dev.device_id(), sizeof(h_x));
    CUDA_CHECK(cudaMemsetAsync(d_x.data(), 0, d_x.size(), cuda_stream_of(exec)));
    const Tensor x(d_x.span(), DType::BF16, {k, t});

    std::array<std::uint16_t, n> h_bias{};
    DeviceBuffer d_bias(dev.device_id(), sizeof(h_bias));
    const Tensor bias(d_bias.span(), DType::BF16, {n});
    const std::array<float, n> biases[] = {
        {nan, -0.0F, 0.0F, -1.0F},
        {nan, 0.0F, inf, inf},
        {nan, nan, nan, nan},
        {-inf, nan, -inf, -inf},
    };
    const CandidateSpec specs[] = {
        {.kind = CandidateKind::Top1WithLse},
        {.kind = CandidateKind::TopK, .k = n},
    };
    for (const auto& spec : specs) {
        const int rows = spec.kind == CandidateKind::TopK ? spec.k : 2;
        const auto bytes = linear_candidates_workspace_capacity_bytes(
            qtype, wb.weight.layout, n, k, spec, policy, t, t, true);
        CanaryDeviceBuffer d_ws(dev.device_id(), bytes);
        WorkspaceArena ws(d_ws.span());
        std::vector<std::int64_t> got(rows);
        DeviceBuffer d_out(dev.device_id(), got.size() * sizeof(got[0]));
        Tensor out(d_out.span(), DType::I64, {rows, t});
        for (const auto& values : biases) {
            std::transform(values.begin(), values.end(), h_bias.begin(), float_to_bf16_bits_rn);
            CUDA_CHECK(cudaMemcpyAsync(d_bias.data(), h_bias.data(), d_bias.size(), cudaMemcpyHostToDevice,
                                       cuda_stream_of(exec)));
            linear_candidates(x, wb.weight, out, spec, policy, ws, exec, &bias);
            dev.synchronize();
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
            std::vector<std::int64_t> ref;
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, h_bias.data(), spec, nullptr, ref);
            if (spec.kind == CandidateKind::TopK) {
                CHECK(got == ref);
            } else {
                CHECK(got[0] == ref[0]);
                const auto lse = std::bit_cast<double>(got[1]);
                const auto expected = std::bit_cast<double>(ref[1]);
                if (std::isinf(expected)) {
                    CHECK(lse == expected);
                } else {
                    CHECK(lse == doctest::Approx(expected).epsilon(1e-12));
                }
            }
        }
        CHECK(d_ws.verify_guards());
    }
}

TEST_CASE("ActivationPacket requires_bf16=false executes cleanly with empty bf16_view and rejects BF16 fallback") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();

    constexpr std::int32_t k = 1024;
    constexpr std::int32_t n = 1024;
    constexpr std::int32_t t = 256;

    const auto& caps          = common::target_capabilities();
    const bool use_mxfp8      = caps.supports_linear(QType::MXFP8, QuantLayout::RowGroupScale);
    const QType pkt_qt        = use_mxfp8 ? QType::MXFP8 : QType::FP8_E4M3FN_ROW_BF16;
    const QuantLayout pkt_lay = use_mxfp8 ? QuantLayout::RowGroupScale : QuantLayout::RowScale;
    REQUIRE(caps.supports_linear(pkt_qt, pkt_lay));

    auto wb  = make_test_weight(dev, pkt_qt, n, k, 0x7711ULL, 0.08F);
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x7722ULL, 0.4F);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});

    const ActivationConsumerDesc cons[] = {{
        .weight_qtype  = pkt_qt,
        .weight_layout = pkt_lay,
        .policy        = ActivationPolicy::AllowA8,
        .k             = k,
        .n             = n,
    }};
    // The selected decode route may consume either a packed activation or
    // the BF16 view. Exercise the consumer using exactly the planned storage.
    const auto decode = plan_activation_packet(
        cons, 1, 1, ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = false});
    DeviceBuffer storage(dev.device_id(), decode.packet_bytes);
    ActivationPacket packet{};
    packet.opaque_storage = storage.span();
    const auto capacity = std::max(
        decode.prepare_scratch_bytes,
        linear_workspace_capacity_bytes(pkt_qt, pkt_lay, n, k, ActivationPolicy::AllowA8, 1, 1));
    CanaryDeviceBuffer scratch(dev.device_id(), capacity);
    WorkspaceArena decode_ws(scratch.span());
    const Tensor x_one(d_x.span().subspan(0, k * 2), DType::BF16, {k, 1});
    prepare_activation_packet(x_one, decode, packet, decode_ws, exec);
    CHECK((packet.bf16_view.data != nullptr) == decode.requires_bf16);
    CanaryDeviceBuffer y(dev.device_id(), n * 2);
    Tensor y_one(y.span(), DType::BF16, {n, 1});
    decode_ws.reset();
    linear(packet, wb.weight, y_one, ActivationPolicy::AllowA8, decode_ws, exec);
    dev.synchronize();
    CHECK(y.verify_guards());
    CHECK(scratch.verify_guards());
    std::vector<std::uint16_t> actual(n);
    CUDA_CHECK(cudaMemcpy(actual.data(), y_one.data, n * 2, cudaMemcpyDeviceToHost));
    std::vector<double> expected;
    reference_linear_f64(wb.host_view, h_x.data(), 1, nullptr, nullptr, {}, expected);
    CHECK(compare_bf16_vs_f64(actual, expected).rel_l2 < 0.035);

    // Exercise a packed-only plan at prefill.
    const auto plan_no_bf16 = plan_activation_packet(
        cons, t, t, ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = false});
    CHECK_FALSE(plan_no_bf16.requires_bf16);

    const auto plan_force_bf16 = plan_activation_packet(
        cons, t, t, ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = true});
    CHECK(plan_force_bf16.requires_bf16);
    CHECK(plan_force_bf16.packet_bytes > plan_no_bf16.packet_bytes);

    DeviceBuffer d_pkt(dev.device_id(), std::max<std::size_t>(plan_no_bf16.packet_bytes, 4096));
    const std::size_t ws_cap = std::max(
        plan_no_bf16.prepare_scratch_bytes,
        linear_workspace_capacity_bytes(pkt_qt, pkt_lay, n, k,
                                        ActivationPolicy::AllowA8, t, t));
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(d_ws.span());

    ActivationPacket pkt{};
    pkt.opaque_storage = d_pkt.span();
    prepare_activation_packet(x_t, plan_no_bf16, pkt, ws, exec);
    // Zero-BF16-roundtrip producer contract: bf16_view is empty
    CHECK(pkt.bf16_view.data == nullptr);

    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});
    ws.reset();
    linear(pkt, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(d_out.verify_guards());

    std::vector<std::uint16_t> got_full(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got_full.data(), out_t.data, got_full.size() * 2, cudaMemcpyDeviceToHost));
    const std::int32_t sample_rows[] = {0, 1, 17, 127, 256, 511, 777, 1023};
    std::vector<std::uint16_t> got_sub(std::size(sample_rows) * static_cast<std::size_t>(t));
    for (std::int32_t ti = 0; ti < t; ++ti) {
        for (std::size_t ri = 0; ri < std::size(sample_rows); ++ri) {
            got_sub[static_cast<std::size_t>(ti) * std::size(sample_rows) + ri] =
                got_full[static_cast<std::size_t>(ti) * n + sample_rows[ri]];
        }
    }
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, sample_rows, ref);
    const auto err = compare_bf16_vs_f64(got_sub, ref);
    CHECK(err.rel_l2 < 0.035);

    // Negative test: empty bf16_view packet passed to a BF16 weight must throw, not crash.
    auto wb_bf16 = make_test_weight(dev, QType::BF16, n, k, 0x7733ULL, 0.08F, /*host_mirror=*/false);
    ws.reset();
    CHECK_THROWS_AS(linear(pkt, wb_bf16.weight, out_t, ActivationPolicy::A16Only, ws, exec),
                    std::invalid_argument);
}

TEST_CASE("Fused linear_swiglu covers all 10 QTypes, odd fallback, Split-K, and workspace bounds") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    struct SwiGluSpec {
        QType qtype;
        ActivationPolicy policy;
        std::int32_t half_n;
        std::int32_t k;
        double max_rel_l2;
        bool check_odd;
    };
    const SwiGluSpec specs[] = {
        {QType::BF16, ActivationPolicy::A16Only, 256, 512, 0.015, true},
        {QType::Q4_G64_FP16, ActivationPolicy::A16Only, 256, 512, 0.025, true},
        {QType::Q5_G64_FP16, ActivationPolicy::A16Only, 256, 512, 0.020, true},
        {QType::Q6_G64_FP16, ActivationPolicy::A16Only, 256, 512, 0.020, true},
        {QType::Q8_G32_FP16, ActivationPolicy::A16Only, 256, 512, 0.015, true},
        {QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 256, 512, 0.065, false},
        {QType::MXFP8, ActivationPolicy::AllowA8, 256, 512, 0.055, false},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, ActivationPolicy::AllowA8, 256, 512, 0.055, false},
        {QType::NVFP4, ActivationPolicy::AllowA4, 512, 512, 0.18, false},
        {QType::NVFP4_MUL, ActivationPolicy::AllowA4, 512, 512, 0.18, false},
        {QType::FP8_E4M3FN_BLOCK128X128_BF16, ActivationPolicy::AllowA8, 256, 512, 0.065, false},
        {QType::FP4_E2M1_G256_FP32, ActivationPolicy::AllowA8, 256, 512, 0.085, false},
        {QType::INT8_ROW_FP32, ActivationPolicy::AllowA8, 256, 512, 0.065, false},
        {QType::INT4_ROW_FP32, ActivationPolicy::AllowA8, 256, 512, 0.080, false},
        {QType::INT4_G128_FP32, ActivationPolicy::AllowA8, 256, 512, 0.080, false},
        {QType::INT4_G256_FP32, ActivationPolicy::AllowA8, 256, 512, 0.080, false},
    };
    const auto& caps = common::target_capabilities();
    int tested_swiglu = 0;
    const std::int32_t sample_rows[] = {0, 1, 15, 63, 127, 255};

    for (const auto& sp : specs) {
        if (!caps.supports_linear_qtype(sp.qtype)) { continue; }
        ++tested_swiglu;
        const std::int32_t n = sp.half_n * 2;
        auto wb = make_test_weight(dev, sp.qtype, n, sp.k,
                                   0x5100ULL ^ static_cast<std::uint64_t>(sp.qtype), 0.12F);
        prepare_test_weight(wb, exec);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x5200ULL, 0.25F);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        Tensor b_t(d_b.span(), DType::BF16, {n});

        const std::size_t ws_cap = linear_swiglu_workspace_capacity_bytes(
            sp.qtype, wb.weight.layout, n, sp.k, sp.policy, 1, 300, true);
        CanaryDeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));

        for (const std::int32_t t : {1, 33, 137, 300}) {
            const bool general = (t == 33 || t == 137);
            const float clamp  = general ? 3.5F : 0.0F;
            auto h_x = make_host_bf16(static_cast<std::size_t>(sp.k) * t, 0x5300ULL ^ t, 0.35F);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            Tensor x_t(d_x.span(), DType::BF16, {sp.k, t});
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sp.half_n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sp.half_n, t});

            CUDA_CHECK(cudaMemsetAsync(d_ws.span().data, 0xCD, d_ws.span().bytes, cuda_stream_of(exec)));
            WorkspaceArena ws(d_ws.span());
            linear_swiglu(x_t, wb.weight, out_t, sp.policy, ws, exec, general ? &b_t : nullptr,
                          clamp);
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CHECK(d_ws.verify_guards());

            std::vector<std::uint16_t> got_full(static_cast<std::size_t>(sp.half_n) * t);
            CUDA_CHECK(cudaMemcpy(got_full.data(), out_t.data, got_full.size() * 2,
                                  cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> got_sub(std::size(sample_rows) * static_cast<std::size_t>(t));
            for (std::int32_t ti = 0; ti < t; ++ti) {
                for (std::size_t ri = 0; ri < std::size(sample_rows); ++ri) {
                    got_sub[static_cast<std::size_t>(ti) * std::size(sample_rows) + ri] =
                        got_full[static_cast<std::size_t>(ti) * sp.half_n + sample_rows[ri]];
                }
            }
            std::vector<double> ref;
            reference_linear_swiglu_f64(wb.host_view, h_x.data(), t,
                                        general ? h_b.data() : nullptr, clamp, sample_rows, ref);
            CHECK(compare_bf16_vs_f64(got_sub, ref).rel_l2 < sp.max_rel_l2);
        }

        if (sp.check_odd) {
            constexpr std::int32_t oh = 13, on = 26, ok = 256, ot = 17;
            auto wbo = make_test_weight(dev, sp.qtype, on, ok, 0x5400ULL, 0.12F);
            prepare_test_weight(wbo, exec);
            auto hxo = make_host_bf16(static_cast<std::size_t>(ok) * ot, 0x5401ULL, 0.35F);
            DeviceBuffer dxo(dev.device_id(), hxo.size() * 2);
            CUDA_CHECK(cudaMemcpy(dxo.data(), hxo.data(), hxo.size() * 2, cudaMemcpyHostToDevice));
            Tensor xo(dxo.span(), DType::BF16, {ok, ot});
            CanaryDeviceBuffer doo(dev.device_id(), static_cast<std::size_t>(oh) * ot * 2);
            Tensor oo(doo.span(), DType::BF16, {oh, ot});
            CanaryDeviceBuffer dwso(dev.device_id(),
                                    std::max<std::size_t>(
                                        linear_swiglu_workspace_capacity_bytes(
                                            sp.qtype, wbo.weight.layout, on, ok, sp.policy, 1, ot),
                                        4096));
            WorkspaceArena wso(dwso.span());
            linear_swiglu(xo, wbo.weight, oo, sp.policy, wso, exec);
            dev.synchronize();
            CHECK(doo.verify_guards());
            std::vector<std::uint16_t> goto_v(static_cast<std::size_t>(oh) * ot);
            CUDA_CHECK(cudaMemcpy(goto_v.data(), oo.data, goto_v.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> refo;
            reference_linear_swiglu_f64(wbo.host_view, hxo.data(), ot, nullptr, 0.0F, {}, refo);
            CHECK(compare_bf16_vs_f64(goto_v, refo).rel_l2 < sp.max_rel_l2);
        }
    }

    // A full K32 raster group. Sample both ends of each reduction panel.
    if (caps.supports_linear_qtype(QType::Q8_G32_FP16)) {
        constexpr int n = 2048, k = 4096, t = 4096;
        constexpr auto policy = ActivationPolicy::A16Only;
        constexpr float clamp = 10.0F;
        auto wb = make_test_weight(dev, QType::Q8_G32_FP16, n, k, 0x5431ULL, 0.25F);
        auto hx = make_host_bf16(static_cast<std::size_t>(k) * t, 0x5432ULL, 1.0F);
        DeviceBuffer dx(dev.device_id(), hx.size() * 2);
        dx.copy_from_host(hx.data(), dx.size());
        Tensor x(dx.span(), DType::BF16, {k, t});
        CanaryDeviceBuffer dy(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
        Tensor y(dy.span(), DType::BF16, {n / 2, t});
        const auto bytes = linear_swiglu_workspace_capacity_bytes(
            wb.weight.qtype, wb.weight.layout, n, k, policy, t, t);
        CanaryDeviceBuffer scratch(dev.device_id(), std::max<std::size_t>(256, bytes));
        WorkspaceArena ws(scratch.span());
        linear_swiglu(x, wb.weight, y, policy, ws, exec, nullptr, clamp);
        dev.synchronize();
        REQUIRE(dy.verify_guards());
        REQUIRE(scratch.verify_guards());
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n / 2) * t);
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, got.size() * 2, cudaMemcpyDeviceToHost));
        const int rows[] = {0, 15, 63, 64, 127, 128, 511, 512, n / 2 - 1};
        std::vector<std::uint16_t> sampled;
        for (int token = 0; token < t; ++token) {
            for (int r : rows) { sampled.push_back(got[token * (n / 2) + r]); }
        }
        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, hx.data(), t, nullptr, clamp, rows, ref);
        CHECK(compare_bf16_vs_f64(sampled, ref).rel_l2 < 0.025);
    }

    // BF16 Split-K SwiGLU + fused workspace elimination bounds
    {
        constexpr std::int32_t half_n = 256, n = 512, k = 4096, t = 33;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0x5501ULL, 0.05F);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x5502ULL, 0.25F);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {half_n, t});
        CanaryDeviceBuffer d_ws(
            dev.device_id(),
            std::max<std::size_t>(linear_swiglu_workspace_capacity_bytes(
                                      QType::BF16, QuantLayout::Contiguous, n, k,
                                      ActivationPolicy::A16Only, 1, t),
                                  4096));
        WorkspaceArena ws(d_ws.span());
        linear_swiglu(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec);
        dev.synchronize();
        CHECK(d_out.verify_guards());
        std::vector<std::uint16_t> got(static_cast<std::size_t>(half_n) * t);
        CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, nullptr, 0.0F, {}, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 0.02);

        CHECK(tested_swiglu >= 2);
        if (caps.supports_linear(QType::NVFP4, QuantLayout::BlockScaleK16M128x4)) {
            CHECK(linear_swiglu_workspace_capacity_bytes(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                                         34816, 5120, ActivationPolicy::AllowA4, 1,
                                                         1024) < (34816ULL * 1024ULL * 2ULL) / 4ULL);
        }
        if (caps.has_fused_bf16_swiglu) {
            CHECK(linear_swiglu_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, 20480,
                                                         4096, ActivationPolicy::A16Only, 1, 2048) <
                  (20480ULL * 2048ULL * 2ULL) / 4ULL);
        }
    }
}

TEST_CASE("linear_swiglu_to_packet covers NVFP4 cross-layout, MXFP8, BF16, 2-hop packet chain, and CUDA Graph") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    auto check_chain = [&](QType qtype, ActivationPolicy policy, std::int32_t half_n, std::int32_t t,
                           bool use_in_pkt, bool use_bias_clamp, double tol, bool test_graph) {
        constexpr std::int32_t k = 512, out_n = 512;
        auto wb_gu = make_test_weight(dev, qtype, half_n * 2, k, 0x6100ULL ^ t, 0.12F);
        auto wb_dn = make_test_weight(dev, qtype, out_n, half_n, 0x6200ULL ^ t, 0.12F);
        prepare_test_weight(wb_gu, exec);
        prepare_test_weight(wb_dn, exec);
        auto h_x   = make_host_bf16(static_cast<std::size_t>(k) * t, 0x6300ULL ^ t, 0.35F);
        auto h_b   = make_host_bf16(static_cast<std::size_t>(half_n * 2), 0x6400ULL ^ t, 0.20F);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {half_n * 2});

        const ActivationConsumerDesc dn_c[] = {
            {qtype, wb_dn.weight.layout, policy, half_n,
             wb_dn.weight.input_scale > 0.0F ? wb_dn.weight.input_scale : 1.0F, out_n}};
        const ActivationConsumerDesc gu_c[] = {
            {qtype, wb_gu.weight.layout, policy, k,
             wb_gu.weight.input_scale > 0.0F ? wb_gu.weight.input_scale : 1.0F, half_n * 2}};
        const ActivationPacketPlanOptions opts{.allow_alias_bf16 = false, .require_bf16 = false};
        const auto mid_plan = plan_activation_packet(dn_c, t, t, opts);
        const auto in_plan  = plan_activation_packet(gu_c, t, t, opts);

        const std::size_t ws_cap = std::max({
            linear_swiglu_to_packet_workspace_capacity_bytes(
                qtype, wb_gu.weight.layout, half_n * 2, k, mid_plan, policy, t, t, use_bias_clamp),
            linear_workspace_capacity_bytes(qtype, wb_dn.weight.layout, out_n, half_n, policy, t, t),
            in_plan.prepare_scratch_bytes,
            mid_plan.prepare_scratch_bytes,
            std::size_t{4096},
        });
        CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
        CanaryDeviceBuffer d_mp(dev.device_id(), std::max<std::size_t>(mid_plan.packet_bytes, 4096));
        CanaryDeviceBuffer d_ip(dev.device_id(), std::max<std::size_t>(in_plan.packet_bytes, 4096));
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(out_n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {out_n, t});
        CUDA_CHECK(cudaMemsetAsync(d_ws.span().data, 0xCD, d_ws.span().bytes, cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemsetAsync(d_mp.span().data, 0xCD, d_mp.span().bytes, cuda_stream_of(exec)));

        const float clamp = use_bias_clamp ? 3.0F : 0.0F;
        ActivationPacket in_pkt{};
        if (use_in_pkt) {
            in_pkt.opaque_storage = d_ip.span();
            WorkspaceArena ws(d_ws.span());
            prepare_activation_packet(x_t, in_plan, in_pkt, ws, exec);
        }

        auto run_chain = [&](ActivationPacket& mp) {
            {
                WorkspaceArena ws(d_ws.span());
                if (use_in_pkt) {
                    linear_swiglu_to_packet(in_pkt, wb_gu.weight, mid_plan, mp, policy, ws, exec,
                                            use_bias_clamp ? &b_t : nullptr, clamp);
                } else {
                    linear_swiglu_to_packet(x_t, wb_gu.weight, mid_plan, mp, policy, ws, exec,
                                            use_bias_clamp ? &b_t : nullptr, clamp);
                }
            }
            WorkspaceArena ws(d_ws.span());
            linear(mp, wb_dn.weight, out_t, policy, ws, exec);
        };

        ActivationPacket mid_pkt{};
        mid_pkt.opaque_storage = d_mp.span();
        if (test_graph) {
            cudaGraph_t g{};
            cudaGraphExec_t ge{};
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
            run_chain(mid_pkt);
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
            dev.synchronize();
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            run_chain(mid_pkt);
            dev.synchronize();
        }
        if (!mid_plan.requires_bf16) { CHECK(mid_pkt.bf16_view.data == nullptr); }
        CHECK(d_ws.verify_guards());
        CHECK(d_mp.verify_guards());
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got_full(static_cast<std::size_t>(out_n) * t);
        CUDA_CHECK(cudaMemcpy(got_full.data(), out_t.data, got_full.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> mid_f64;
        reference_linear_swiglu_f64(wb_gu.host_view, h_x.data(), t,
                                    use_bias_clamp ? h_b.data() : nullptr, clamp, {}, mid_f64);
        std::vector<std::uint16_t> mid_bf16(mid_f64.size());
        for (std::size_t i = 0; i < mid_f64.size(); ++i) {
            mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(mid_f64[i]));
        }
        const std::int32_t srows[] = {0, 17, 127, 255, out_n - 1};
        std::vector<std::uint16_t> got_sub(std::size(srows) * static_cast<std::size_t>(t));
        for (std::int32_t ti = 0; ti < t; ++ti) {
            for (std::size_t ri = 0; ri < std::size(srows); ++ri) {
                got_sub[static_cast<std::size_t>(ti) * std::size(srows) + ri] =
                    got_full[static_cast<std::size_t>(ti) * out_n + srows[ri]];
            }
        }
        std::vector<double> ref_out;
        reference_linear_f64(wb_dn.host_view, mid_bf16.data(), t, nullptr, nullptr, srows, ref_out);
        CHECK(compare_bf16_vs_f64(got_sub, ref_out).rel_l2 < tol);
    };

    const auto& caps = common::target_capabilities();
    if (caps.supports_linear_qtype(QType::NVFP4)) {
        check_chain(QType::NVFP4, ActivationPolicy::AllowA4, 512, 1, false, false, 0.20, false);
        check_chain(QType::NVFP4, ActivationPolicy::AllowA4, 512, 137, true, false, 0.20, true);
        check_chain(QType::NVFP4, ActivationPolicy::AllowA4, 512, 300, true, true, 0.20, true);
    }
    if (caps.supports_linear_qtype(QType::MXFP8)) {
        check_chain(QType::MXFP8, ActivationPolicy::AllowA8, 512, 137, true, true, 0.08, false);
    }
    if (caps.supports_linear_qtype(QType::FP8_E4M3FN_ROW_BF16)) {
        check_chain(QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 512, 137, true, true, 0.08, true);
    }
    if (caps.supports_linear_qtype(QType::INT8_ROW_FP32)) {
        check_chain(QType::INT8_ROW_FP32, ActivationPolicy::AllowA8, 512, 1, false, false, 0.08, false);
        check_chain(QType::INT8_ROW_FP32, ActivationPolicy::AllowA8, 512, 137, true, true, 0.08, true);
    }
    if (caps.supports_linear_qtype(QType::FP8_E4M3FN_BLOCK128X128_BF16)) {
        check_chain(QType::FP8_E4M3FN_BLOCK128X128_BF16, ActivationPolicy::AllowA8, 512, 1, false, false, 0.08, false);
        check_chain(QType::FP8_E4M3FN_BLOCK128X128_BF16, ActivationPolicy::AllowA8, 512, 137, true, true, 0.08, true);
    }
    if (caps.supports_linear_qtype(QType::FP8_E4M3FN_BLOCK128X128_FP32)) {
        check_chain(QType::FP8_E4M3FN_BLOCK128X128_FP32, ActivationPolicy::AllowA8, 512, 137, false, true, 0.08, false);
    }
    if (caps.supports_linear_qtype(QType::INT4_ROW_FP32)) {
        check_chain(QType::INT4_ROW_FP32, ActivationPolicy::AllowA8, 512, 1, false, false, 0.12, false);
        check_chain(QType::INT4_ROW_FP32, ActivationPolicy::AllowA8, 512, 137, true, true, 0.12, false);
    }
    if (caps.supports_linear_qtype(QType::INT4_G128_FP32)) {
        check_chain(QType::INT4_G128_FP32, ActivationPolicy::AllowA8, 512, 1, false, false, 0.12, false);
        check_chain(QType::INT4_G128_FP32, ActivationPolicy::AllowA8, 512, 137, true, true, 0.12, true);
    }
    if (caps.supports_linear_qtype(QType::INT4_G256_FP32)) {
        check_chain(QType::INT4_G256_FP32, ActivationPolicy::AllowA8, 512, 137, true, true, 0.12, false);
    }
    if (caps.supports_linear_qtype(QType::FP4_E2M1_G256_FP32)) {
        check_chain(QType::FP4_E2M1_G256_FP32, ActivationPolicy::AllowA8, 512, 137, true, true, 0.14, false);
    }
    check_chain(QType::BF16, ActivationPolicy::A16Only, 256, 33, false, true, 0.025, false);
}

TEST_CASE("Raw and packet linear_candidates match host logits for Top1, Top1WithLse and TopK") {
    auto& dev        = gpu();
    auto exec        = dev.compute_view();
    const auto& caps = common::target_capabilities();
    struct CandCfg {
        QType qtype;
        ActivationPolicy policy;
    };
    const CandCfg cfgs[] = {
        {QType::BF16, ActivationPolicy::A16Only},
        {QType::MXFP8, ActivationPolicy::AllowA8},
        {QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8},
        {QType::FP8_E4M3FN_BLOCK128X128_BF16, ActivationPolicy::AllowA8},
        {QType::INT8_ROW_FP32, ActivationPolicy::AllowA8},
    };
    constexpr std::int32_t n = 1024;
    constexpr std::int32_t k = 512;

    for (const auto& cc : cfgs) {
        if (!caps.supports_linear_qtype(cc.qtype)) { continue; }
        auto wb = make_test_weight(dev, cc.qtype, n, k,
                                   0x9100ULL ^ static_cast<std::uint64_t>(cc.qtype), 0.12F);
        prepare_test_weight(wb, exec);

        for (const std::int32_t t : {1, 33, 137}) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x9200ULL ^ t, 0.35F);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            Tensor x_t(d_x.span(), DType::BF16, {k, t});

            std::vector<double> logits;
            reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, logits);

            const ActivationConsumerDesc cdesc[] = {
                {cc.qtype, wb.weight.layout, cc.policy, k,
                 wb.weight.input_scale > 0.0F ? wb.weight.input_scale : 1.0F, n}};
            const auto pkt_plan = plan_activation_packet(
                cdesc, t, t, {.allow_alias_bf16 = false, .require_bf16 = false});
            CanaryDeviceBuffer d_pkt(dev.device_id(), std::max<std::size_t>(pkt_plan.packet_bytes, 4096));
            ActivationPacket pkt{};
            pkt.opaque_storage = d_pkt.span();
            {
                CanaryDeviceBuffer d_pws(dev.device_id(),
                                         std::max<std::size_t>(pkt_plan.prepare_scratch_bytes, 4096));
                WorkspaceArena pws(d_pws.span());
                prepare_activation_packet(x_t, pkt_plan, pkt, pws, exec);
            }

            const CandidateSpec specs[] = {
                {.kind = CandidateKind::Top1, .k = 1, .token_begin = 100, .token_domain = 100 + n},
                {.kind = CandidateKind::Top1, .k = 1, .token_begin = 100, .token_domain = 100 + n - 13},
                {.kind = CandidateKind::Top1WithLse, .k = 1, .token_begin = 100, .token_domain = 100 + n},
                {.kind = CandidateKind::TopK, .k = 16, .token_begin = 100, .token_domain = 100 + n},
                {.kind = CandidateKind::TopK, .k = 32, .token_begin = 100, .token_domain = 100 + n - 13},
            };

            for (const auto& sp : specs) {
                const std::int32_t out_cols =
                    (sp.kind == CandidateKind::Top1WithLse) ? 2 : sp.k;
                const std::size_t ws_cap = std::max<std::size_t>(
                    linear_candidates_workspace_capacity_bytes(
                        cc.qtype, wb.weight.layout, n, k, sp, cc.policy, t, t, false),
                    4096);
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
                CanaryDeviceBuffer d_out(dev.device_id(),
                                         static_cast<std::size_t>(out_cols) * t * sizeof(std::int64_t));
                Tensor out_t(d_out.span(), DType::I64, {out_cols, t});

                for (bool use_pkt : {false, true}) {
                    WorkspaceArena ws(d_ws.span());
                    if (use_pkt) {
                        linear_candidates(pkt, wb.weight, out_t, sp, cc.policy, ws, exec);
                    } else {
                        linear_candidates(x_t, wb.weight, out_t, sp, cc.policy, ws, exec);
                    }
                    dev.synchronize();
                    CHECK(d_ws.verify_guards());
                    CHECK(d_out.verify_guards());

                    std::vector<std::int64_t> got(static_cast<std::size_t>(out_cols) * t);
                    CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, got.size() * sizeof(std::int64_t),
                                          cudaMemcpyDeviceToHost));

                    // A8 rounding can swap close scores. Check the rank and the returned row
                    // independently against unrounded host logits, including clipped domains.
                    const int active = sp.token_domain - sp.token_begin;
                    const double tol = cc.qtype == QType::BF16 ? 0.01 : 0.05;
                    for (int ti = 0; ti < t; ++ti) {
                        const auto* row = logits.data() + ti * n;
                        std::vector<double> ranked(row, row + active);
                        std::partial_sort(ranked.begin(), ranked.begin() + sp.k, ranked.end(),
                                          std::greater<double>{});
                        const auto* keys = got.data() + ti * out_cols;
                        for (int j = 0; j < sp.k; ++j) {
                            const auto key = static_cast<std::uint64_t>(keys[j]);
                            const auto id = unpack_candidate_id(key) - sp.token_begin;
                            REQUIRE(id >= 0);
                            REQUIRE(id < active);
                            if (j) { CHECK(key < static_cast<std::uint64_t>(keys[j - 1])); }
                            CHECK(std::abs(unpack_candidate_score(key) - ranked[j]) <= tol);
                            CHECK(std::abs(unpack_candidate_score(key) - row[id]) <= tol);
                        }
                        if (sp.kind == CandidateKind::Top1WithLse) {
                            double sum = 0;
                            for (int j = 0; j < active; ++j) { sum += std::exp(row[j]); }
                            CHECK(std::abs(std::bit_cast<double>(keys[1]) - std::log(sum)) <= tol);
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("Standard INT8/INT4 and FP4_E2M1_G256 linear engines: accuracy and prepared weight layout") {
    const auto& caps = common::target_capabilities();
    struct QuantSpec {
        QType qtype;
        ActivationPolicy policy;
        double max_rel_l2;
    };
    const QuantSpec specs[] = {
        {QType::FP8_E4M3FN_BLOCK128X128_BF16, ActivationPolicy::AllowA8, 0.065},
        {QType::FP4_E2M1_G256_FP32, ActivationPolicy::AllowA8, 0.090},
        {QType::INT8_ROW_FP32, ActivationPolicy::AllowA8, 0.065},
        {QType::INT4_ROW_FP32, ActivationPolicy::AllowA8, 0.085},
        {QType::INT4_G128_FP32, ActivationPolicy::AllowA8, 0.085},
        {QType::INT4_G256_FP32, ActivationPolicy::AllowA8, 0.085},
    };
    auto& dev = gpu();
    auto exec = dev.compute_view();
    constexpr std::int32_t n = 512;
    constexpr std::int32_t k = 512;
    const std::int32_t sample_rows[] = {0, 1, 17, 127, 255, 511};

    for (const auto& sp : specs) {
        if (!caps.supports_linear_qtype(sp.qtype)) { continue; }
        auto wb = make_test_weight(dev, sp.qtype, n, k,
                                   0x8800ULL ^ static_cast<std::uint64_t>(sp.qtype), 0.12F);
        prepare_test_weight(wb, exec);

        for (const std::int32_t t : {1, 33, 137}) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x8900ULL ^ t, 0.35F);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            Tensor x_t(d_x.span(), DType::BF16, {k, t});

            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            const std::size_t ws_cap = std::max<std::size_t>(
                linear_workspace_capacity_bytes(sp.qtype, wb.weight.layout, n, k, sp.policy, t, t),
                4096);
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
            WorkspaceArena ws(d_ws.span());

            linear(x_t, wb.weight, out_t, sp.policy, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CHECK(d_ws.verify_guards());

            std::vector<std::uint16_t> got_full(static_cast<std::size_t>(n) * t);
            CUDA_CHECK(cudaMemcpy(got_full.data(), out_t.data, got_full.size() * 2,
                                  cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> got_sub(std::size(sample_rows) * static_cast<std::size_t>(t));
            for (std::int32_t ti = 0; ti < t; ++ti) {
                for (std::size_t ri = 0; ri < std::size(sample_rows); ++ri) {
                    got_sub[static_cast<std::size_t>(ti) * std::size(sample_rows) + ri] =
                        got_full[static_cast<std::size_t>(ti) * n + sample_rows[ri]];
                }
            }
            std::vector<double> ref;
            reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, sample_rows, ref);
            CHECK(compare_bf16_vs_f64(got_sub, ref).rel_l2 < sp.max_rel_l2);
        }
    }
}


TEST_CASE("linear_swiglu_all_qtypes_workspace_sweep_no_overflow") {
    const auto& caps = common::target_capabilities();
    auto& dev       = gpu();
    auto exec       = dev.compute_view();

    const QType qtypes[] = {
        QType::BF16,
        QType::FP8_E4M3FN_ROW_BF16,
        QType::MXFP8,
        QType::FP8_E4M3FN_BLOCK128X128_BF16,
        QType::NVFP4,
        QType::FP4_E2M1_G256_FP32,
        QType::INT8_ROW_FP32,
        QType::INT4_ROW_FP32,
        QType::INT4_G128_FP32,
        QType::INT4_G256_FP32,
        QType::Q8_G32_FP16,
        QType::Q4_G64_FP16,
    };
    // Shapes covering standard FFN (even N = 2*M) across T = 1..4096 with EXACT workspace capacity!
    constexpr std::int32_t k = 512;
    constexpr std::int32_t n = 1024; // 2 * 512
    const std::int32_t ts[]  = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};

    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * 4096U, 0xA101ULL, 0.25F);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice));
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n / 2) * 4096U * 2U);

    for (const QType qt : qtypes) {
        if (!caps.supports_linear_qtype(qt)) { continue; }
        auto wb = make_test_weight(dev, qt, n, k, 0xB200ULL ^ static_cast<std::uint64_t>(qt), 0.12F);
        prepare_test_weight(wb, exec);
        for (const ActivationPolicy pol : {ActivationPolicy::A16Only, ActivationPolicy::AllowA8, ActivationPolicy::AllowA4}) {
            for (const std::int32_t t : ts) {
                Tensor x_t(d_x.span().subspan(0, static_cast<std::size_t>(k) * t * 2U), DType::BF16, {k, t});
                Tensor out_t(d_out.span().subspan(0, static_cast<std::size_t>(n / 2) * t * 2U), DType::BF16, {n / 2, t});
                const std::size_t ws_cap = std::max<std::size_t>(
                    linear_swiglu_workspace_capacity_bytes(qt, wb.weight.layout, n, k, pol, t, t),
                    4096U);
                CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
                WorkspaceArena ws(d_ws.span());
                linear_swiglu(x_t, wb.weight, out_t, pol, ws, exec);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
            }
        }
    }
}

TEST_CASE("FP8_BLOCK opaque A8 SwiGLU covers paired and two-pass workspace at row boundaries") {
    const auto& caps = common::target_capabilities();
    if (!caps.supports_linear(QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128)) {
        return;
    }
    auto& dev = gpu();
    auto exec = dev.compute_view();
    for (int gate_up_rows : {1568, 1600}) {
        CAPTURE(gate_up_rows);
        constexpr std::int32_t k = 4096, t = 48;
        auto wb = make_test_weight(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, gate_up_rows, k, 0xF816ULL, 0.08F);
        prepare_test_weight(wb, exec);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF817ULL, 0.3F);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice, cuda_stream_of(exec)));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});

        const ActivationConsumerDesc cons[] = {{
            .weight_qtype  = QType::FP8_E4M3FN_BLOCK128X128_FP32,
            .weight_layout = QuantLayout::BlockScaleM128K128,
            .policy        = ActivationPolicy::AllowA8,
            .k             = k,
            .n             = gate_up_rows,
        }};
        const auto plan = plan_activation_packet(cons, t, t, ActivationPacketPlanOptions{false, false});
        DeviceBuffer d_pkt(dev.device_id(), std::max<std::size_t>(plan.packet_bytes, 4096U));
        DeviceBuffer d_prep(dev.device_id(), std::max<std::size_t>(plan.prepare_scratch_bytes, 4096U));
        WorkspaceArena prep_ws(d_prep.span());
        ActivationPacket pkt{};
        pkt.opaque_storage = d_pkt.span();
        prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);

        const std::size_t exact_ws = linear_swiglu_workspace_capacity_bytes(
            QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128, gate_up_rows, k,
            ActivationPolicy::AllowA8, t, t, false);
        pkt.bf16_view = {};
        CanaryDeviceBuffer d_ws(dev.device_id(), exact_ws);
        WorkspaceArena ws(d_ws.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(gate_up_rows / 2) * t * 2U);
        Tensor out_t(d_out.span(), DType::BF16, {gate_up_rows / 2, t});

        CHECK_NOTHROW(linear_swiglu(pkt, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec));
        dev.synchronize();
        CHECK(d_ws.verify_guards());
        CHECK(d_out.verify_guards());
        std::vector<std::uint16_t> got(std::size_t(gate_up_rows / 2) * t);
        CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, nullptr, 0.0F, {}, ref);
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 0.055);
    }
}

TEST_CASE("Q8 linear_swiglu handles non-block-multiple rows with bias, clamp, and fused tail drain") {
    const auto& caps = common::target_capabilities();
    if (!caps.supports_linear_qtype(QType::Q8_G32_FP16)) { return; }
    auto& dev = gpu();
    auto exec = dev.compute_view();

    struct Case {
        std::int32_t rows;
        std::int32_t k;
        std::int32_t t;
    };
    const Case cases[] = {
        {38, 128, 4},    // half_rows = 19 (unaligned tail + single-tile non-multiple)
        {5460, 256, 8},  // half_rows = 2730 (multi-CTA non-multiple, half_rows % 8 != 0)
    };
    for (const auto& sc : cases) {
        CAPTURE(sc.rows);
        CAPTURE(sc.k);
        CAPTURE(sc.t);
        const std::int32_t half_rows = sc.rows / 2;
        auto wb  = make_test_weight(dev, QType::Q8_G32_FP16, sc.rows, sc.k, 0x9101ULL ^ sc.rows, 0.10F);
        prepare_test_weight(wb, exec);
        auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * sc.t, 0x9102ULL ^ sc.rows, 0.30F);
        auto h_b = make_host_bf16(static_cast<std::size_t>(sc.rows), 0x9103ULL ^ sc.rows, 0.25F);
        CanaryDeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        CanaryDeviceBuffer d_b(dev.device_id(), h_b.size() * 2U);
        CUDA_CHECK(cudaMemcpy(d_x.span().data, h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.span().data, h_b.data(), h_b.size() * 2U, cudaMemcpyHostToDevice));
        const Tensor x_t(d_x.span(), DType::BF16, {sc.k, sc.t});
        const Tensor b_t(d_b.span(), DType::BF16, {sc.rows});
        constexpr float clamp = 3.0F;

        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), sc.t, h_b.data(), clamp, {}, ref);

        const std::size_t full_ws = std::max<std::size_t>(
            linear_swiglu_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, sc.rows,
                                                   sc.k, ActivationPolicy::A16Only, sc.t, sc.t,
                                                   true),
            4096U);
        // Tight workspace (< logits bytes) guarantees direct fused Q8 MMA SwiGLU execution.
        const std::size_t ws_sizes[] = {256U, full_ws};
        for (const std::size_t ws_bytes : ws_sizes) {
            CAPTURE(ws_bytes);
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_rows) * sc.t * 2U);
            CUDA_CHECK(cudaMemsetAsync(d_out.span().data, 0xCD, d_out.span().bytes, cuda_stream_of(exec)));
            Tensor out_t(d_out.span(), DType::BF16, {half_rows, sc.t});
            WorkspaceArena ws(d_ws.span());

            linear_swiglu(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, &b_t, clamp);
            dev.synchronize();
            CHECK(d_x.verify_guards());
            CHECK(d_b.verify_guards());
            CHECK(d_ws.verify_guards());
            CHECK(d_out.verify_guards());

            std::vector<std::uint16_t> got(static_cast<std::size_t>(half_rows) * sc.t);
            CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, got.size() * 2U, cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(got, ref);
            CHECK(err.rel_l2 < 2.5e-2);
            CHECK(err.max_abs < 0.15);
        }
    }
}

TEST_CASE("NVFP4 linear_swiglu handles pure opaque Tiled128 packet at small T without throwing") {
    const auto& caps = common::target_capabilities();
    if (!caps.supports_linear_qtype(QType::NVFP4)) { return; }
    auto& dev = gpu();
    auto exec = dev.compute_view();

    constexpr std::int32_t gate_up_rows = 512;
    constexpr std::int32_t half_rows    = gate_up_rows / 2;
    constexpr std::int32_t k            = 512;
    constexpr std::int32_t t            = 16; // <= 64: no Tiled128 linear kernel, fused SwiGLU is eligible

    auto wb = make_test_weight(dev, QType::NVFP4, gate_up_rows, k, 0x9201ULL, 0.12F);
    prepare_test_weight(wb, exec);
    const float act_scale = wb.weight.input_scale > 0.0F ? wb.weight.input_scale : 1.0F;

    // Plan a pure opaque Tiled128 NVFP4 packet (requires_bf16 == false).
    ActivationPacketPlan tiled128_plan{};
    bool found_t128 = false;
    ActivationPacketPlan fallback_t256{};
    bool found_t256 = false;
    for (const std::int32_t tp : {112, 368, 624, 300, 96}) {
        for (const std::int32_t pr_n : {512, 1024, 2048, 4096, 8192, 16384}) {
            const ActivationConsumerDesc cons[] = {
                {QType::NVFP4, wb.weight.layout, ActivationPolicy::AllowA4, k, act_scale, pr_n}};
            const auto p = plan_activation_packet(
                cons, tp, tp, {.allow_alias_bf16 = false, .require_bf16 = false});
            const std::size_t cb = common::align_up<256>(static_cast<std::size_t>(tp) * (k / 2U));
            const std::size_t sb128 =
                common::align_up<256>(static_cast<std::size_t>(common::round_up(tp, 128)) * (k / 16U));
            const std::size_t sb256 =
                common::align_up<256>(static_cast<std::size_t>(common::round_up(tp, 256)) * (k / 16U));
            const std::size_t sbrm =
                common::align_up<256>(static_cast<std::size_t>(tp) * (k / 16U));
            if (!found_t128 && !p.requires_bf16 && p.packet_bytes == cb + sb128 &&
                sb128 != sb256 && sb128 != sbrm) {
                tiled128_plan = p;
                found_t128    = true;
            }
            if (!found_t256 && !p.requires_bf16 && p.packet_bytes == cb + sb256 &&
                sb256 != sb128 && sb256 != sbrm) {
                fallback_t256 = p;
                found_t256    = true;
            }
            if (found_t128) { break; }
        }
        if (found_t128) { break; }
    }
    if (!found_t128) {
        // On targets where Tiled256 dominates standalone linear planning (e.g. Spark), obtain the
        // runtime Tiled128 tag via Auto-plan preparation at t=137 (128 < t < 256, k % 256 == 0).
        REQUIRE(found_t256);
        constexpr std::int32_t probe_t = 137;
        const ActivationConsumerDesc cons[] = {
            {QType::NVFP4, wb.weight.layout, ActivationPolicy::AllowA4, k, act_scale, 512}};
        const auto auto_plan = plan_activation_packet(
            cons, 1, probe_t, {.allow_alias_bf16 = false, .require_bf16 = false});
        DeviceBuffer d_px(dev.device_id(), static_cast<std::size_t>(k) * probe_t * 2U);
        CUDA_CHECK(cudaMemsetAsync(d_px.data(), 0, d_px.size(), cuda_stream_of(exec)));
        const Tensor px_t(d_px.span(), DType::BF16, {k, probe_t});
        DeviceBuffer d_pp(dev.device_id(), std::max<std::size_t>(auto_plan.packet_bytes, 4096U));
        DeviceBuffer d_ps(dev.device_id(), std::max<std::size_t>(auto_plan.prepare_scratch_bytes, 4096U));
        ActivationPacket tmp_pkt{};
        tmp_pkt.opaque_storage = d_pp.span();
        WorkspaceArena pws(d_ps.span());
        prepare_activation_packet(px_t, auto_plan, tmp_pkt, pws, exec);
        dev.synchronize();
        tiled128_plan                     = fallback_t256;
        tiled128_plan.opaque_encoding_tag = tmp_pkt.opaque_encoding_tag;
        tiled128_plan.requires_bf16       = false;
        found_t128                        = true;
    }
    REQUIRE(found_t128);

    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x9202ULL, 0.30F);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice));
    const Tensor x_t(d_x.span(), DType::BF16, {k, t});

    CanaryDeviceBuffer d_pkt(dev.device_id(), std::max<std::size_t>(tiled128_plan.packet_bytes, 4096U));
    CanaryDeviceBuffer d_prep(dev.device_id(), std::max<std::size_t>(tiled128_plan.prepare_scratch_bytes, 4096U));
    ActivationPacket pkt{};
    pkt.opaque_storage = d_pkt.span();
    {
        WorkspaceArena prep_ws(d_prep.span());
        prepare_activation_packet(x_t, tiled128_plan, pkt, prep_ws, exec);
    }
    REQUIRE(pkt.bf16_view.data == nullptr);

    std::vector<double> ref;
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, nullptr, 0.0F, {}, ref);

    const std::size_t logits = common::align_up<256>(static_cast<std::size_t>(gate_up_rows) * t * 2U);
    // Test both exact-logits tight workspace (ws == logits) and ample workspace (ws > logits):
    // both enter the speculative linear lookup in try_execute_fused_swiglu and must not throw.
    for (const std::size_t ws_bytes : {logits, logits + 4096U, std::size_t{1U << 20}}) {
        CAPTURE(ws_bytes);
        CanaryDeviceBuffer d_ws(dev.device_id(), ws_bytes);
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_rows) * t * 2U);
        Tensor out_t(d_out.span(), DType::BF16, {half_rows, t});
        WorkspaceArena ws(d_ws.span());

        CHECK_NOTHROW(linear_swiglu(pkt, wb.weight, out_t, ActivationPolicy::AllowA4, ws, exec));
        dev.synchronize();
        CHECK(d_pkt.verify_guards());
        CHECK(d_ws.verify_guards());
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got(static_cast<std::size_t>(half_rows) * t);
        CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, got.size() * 2U, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < 0.20);
    }

    // Confirm cached non-throwing linear miss still throws when linear() is explicitly called.
    CanaryDeviceBuffer d_lin_out(dev.device_id(), static_cast<std::size_t>(gate_up_rows) * t * 2U);
    Tensor lin_out_t(d_lin_out.span(), DType::BF16, {gate_up_rows, t});
    CanaryDeviceBuffer d_lin_ws(dev.device_id(), 4096U);
    WorkspaceArena lin_ws(d_lin_ws.span());
    CHECK_THROWS_AS(linear(pkt, wb.weight, lin_out_t, ActivationPolicy::AllowA4, lin_ws, exec),
                    std::invalid_argument);
}

TEST_CASE("Sliced linear_candidates publish-all masks INT_MAX vocab tail rows") {
    const auto& caps = common::target_capabilities();
    auto& dev        = gpu();
    auto exec        = dev.compute_view();

    constexpr std::int32_t n            = 512;
    constexpr std::int32_t k            = 2048;
    constexpr std::int32_t t            = 1;
    constexpr std::int32_t topk         = 16;
    constexpr std::int32_t token_domain = n - 7; // rows [505..511] map to INT_MAX

    const QType qtypes[] = {QType::Q4_G64_FP16, QType::MXFP8, QType::BF16};
    for (const QType qt : qtypes) {
        if (!caps.supports_linear_qtype(qt)) { continue; }
        CAPTURE(static_cast<int>(qt));

        auto wb = make_test_weight(dev, qt, n, k, 0x9301ULL ^ static_cast<std::uint64_t>(qt), 0.08F);
        prepare_test_weight(wb, exec);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x9302ULL, 0.25F);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x9303ULL, 0.20F);
        // Inject huge positive bias on masked tail rows so any unmasked INT_MAX row wins TopK.
        for (std::int32_t r = token_domain; r < n; ++r) {
            h_b[static_cast<std::size_t>(r)] = float_to_bf16_bits_rn(100.0F);
        }
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2U);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2U, cudaMemcpyHostToDevice));
        const Tensor x_t(d_x.span(), DType::BF16, {k, t});
        const Tensor b_t(d_b.span(), DType::BF16, {n});

        const CandidateSpec spec{
            .kind         = CandidateKind::TopK,
            .k            = topk,
            .token_begin  = 0,
            .token_domain = token_domain,
        };
        const std::size_t ws_cap = std::max<std::size_t>(
            linear_candidates_workspace_capacity_bytes(qt, wb.weight.layout, n, k, spec,
                                                       ActivationPolicy::A16Only, t, t, true),
            4096U);
        CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
        CanaryDeviceBuffer d_keys(dev.device_id(), static_cast<std::size_t>(topk) * t * sizeof(std::int64_t));
        Tensor keys_t(d_keys.span(), DType::I64, {topk, t});
        WorkspaceArena ws(d_ws.span());

        linear_candidates(x_t, wb.weight, keys_t, spec, ActivationPolicy::A16Only, ws, exec, &b_t);
        dev.synchronize();
        CHECK(d_ws.verify_guards());
        CHECK(d_keys.verify_guards());

        std::vector<std::int64_t> got_keys(static_cast<std::size_t>(topk));
        CUDA_CHECK(cudaMemcpy(got_keys.data(), keys_t.data, got_keys.size() * sizeof(std::int64_t),
                              cudaMemcpyDeviceToHost));

        std::vector<double> ref_logits;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref_logits);
        std::vector<std::pair<double, std::int32_t>> ranked;
        ranked.reserve(static_cast<std::size_t>(token_domain));
        for (std::int32_t r = 0; r < token_domain; ++r) {
            ranked.emplace_back(ref_logits[static_cast<std::size_t>(r)], r);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        for (std::int32_t i = 0; i < topk; ++i) {
            const std::uint64_t key = static_cast<std::uint64_t>(got_keys[static_cast<std::size_t>(i)]);
            const std::int32_t id   = unpack_candidate_id(key);
            CAPTURE(i);
            CAPTURE(id);
            CHECK(key != 0ULL);
            CHECK(id >= 0);
            CHECK(id < token_domain);
            CHECK(id != std::numeric_limits<std::int32_t>::max());
        }
        // Verify top-16 ID set matches reference (allowing tie-order tolerance for BF16 rounding).
        std::vector<std::int32_t> got_ids, ref_ids;
        for (std::int32_t i = 0; i < topk; ++i) {
            got_ids.push_back(unpack_candidate_id(static_cast<std::uint64_t>(got_keys[static_cast<std::size_t>(i)])));
            ref_ids.push_back(ranked[static_cast<std::size_t>(i)].second);
        }
        std::sort(got_ids.begin(), got_ids.end());
        std::sort(ref_ids.begin(), ref_ids.end());
        CHECK(got_ids == ref_ids);
    }
}

TEST_CASE("Cross-dtype linear_swiglu_to_packet zeroes NVFP4 Tiled128 and Tiled256 padded scale rows") {
    const auto& caps = common::target_capabilities();
    if (!caps.supports_linear_qtype(QType::NVFP4)) { return; }
    auto& dev = gpu();
    auto exec = dev.compute_view();

    constexpr std::int32_t half_n = 512;
    constexpr std::int32_t k      = 512;
    constexpr std::int32_t out_n  = 512;

    auto wb_dn = make_test_weight(dev, QType::NVFP4, out_n, half_n, 0x9401ULL, 0.12F);
    prepare_test_weight(wb_dn, exec);
    const float dn_scale = wb_dn.weight.input_scale > 0.0F ? wb_dn.weight.input_scale : 1.0F;

    auto find_tiled_plan = [&](int tile_tokens, ActivationPacketPlan& out_plan) -> bool {
        const std::int32_t tps[] = {112, 368, 624, 300, 320, 560, 1056, 96};
        const std::int32_t ns[]  = {512, 1024, 2048, 4096, 8192, 16384};
        for (const std::int32_t tp : tps) {
            for (const std::int32_t pr_n : ns) {
                const ActivationConsumerDesc cons[] = {
                    {QType::NVFP4, wb_dn.weight.layout, ActivationPolicy::AllowA4, half_n, dn_scale, pr_n}};
                const auto p = plan_activation_packet(cons, tp, tp,
                                                      {.allow_alias_bf16 = false, .require_bf16 = false});
                const std::size_t cb = common::align_up<256>(static_cast<std::size_t>(tp) * (half_n / 2U));
                const std::size_t sb_want =
                    common::align_up<256>(static_cast<std::size_t>(common::round_up(tp, tile_tokens)) * (half_n / 16U));
                const int other_tile = tile_tokens == 128 ? 256 : 128;
                const std::size_t sb_other =
                    common::align_up<256>(static_cast<std::size_t>(common::round_up(tp, other_tile)) * (half_n / 16U));
                const std::size_t sb_rm =
                    common::align_up<256>(static_cast<std::size_t>(tp) * (half_n / 16U));
                if (!p.requires_bf16 && p.packet_bytes == cb + sb_want && sb_want != sb_other &&
                    sb_want != sb_rm) {
                    out_plan = p;
                    return true;
                }
            }
        }
        return false;
    };

    ActivationPacketPlan plan128{}, plan256{};
    REQUIRE(find_tiled_plan(256, plan256));
    if (!find_tiled_plan(128, plan128)) {
        // On targets where Tiled256 dominates standalone linear planning (e.g. Spark), obtain the
        // runtime Tiled128 tag via Auto-plan preparation at t=137 (128 < t < 256, half_n % 256 == 0).
        constexpr std::int32_t probe_t = 137;
        const ActivationConsumerDesc cons[] = {
            {QType::NVFP4, wb_dn.weight.layout, ActivationPolicy::AllowA4, half_n, dn_scale, out_n}};
        const auto auto_plan = plan_activation_packet(
            cons, 1, probe_t, {.allow_alias_bf16 = false, .require_bf16 = false});
        DeviceBuffer d_px(dev.device_id(), static_cast<std::size_t>(half_n) * probe_t * 2U);
        CUDA_CHECK(cudaMemsetAsync(d_px.data(), 0, d_px.size(), cuda_stream_of(exec)));
        const Tensor px_t(d_px.span(), DType::BF16, {half_n, probe_t});
        DeviceBuffer d_pp(dev.device_id(), std::max<std::size_t>(auto_plan.packet_bytes, 4096U));
        DeviceBuffer d_ps(dev.device_id(), std::max<std::size_t>(auto_plan.prepare_scratch_bytes, 4096U));
        ActivationPacket tmp_pkt{};
        tmp_pkt.opaque_storage = d_pp.span();
        WorkspaceArena pws(d_ps.span());
        prepare_activation_packet(px_t, auto_plan, tmp_pkt, pws, exec);
        dev.synchronize();
        plan128                     = plan256;
        plan128.opaque_encoding_tag = tmp_pkt.opaque_encoding_tag;
        plan128.requires_bf16       = false;
    }

    auto verify_padded_scale_zeroes = [&](const std::vector<std::uint8_t>& raw, std::int32_t t,
                                          int tile_tokens) {
        const std::size_t code_bytes  = common::align_up<256>(static_cast<std::size_t>(t) * (half_n / 2U));
        const int padded_tokens       = common::round_up(t, tile_tokens);
        const int groups_per_row      = half_n / 16;
        constexpr int kGroupsPerTile  = 16;
        const int tiles_per_plane     = groups_per_row / kGroupsPerTile;
        const std::uint8_t* scales    = raw.data() + code_bytes;
        std::size_t nonzero_pad_bytes = 0;
        for (int tok = t; tok < padded_tokens; ++tok) {
            const int token_tile = tok / tile_tokens;
            for (int grp = 0; grp < groups_per_row; ++grp) {
                const int group_tile = grp / kGroupsPerTile;
                const int tile       = token_tile * tiles_per_plane + group_tile;
                const std::size_t off =
                    static_cast<std::size_t>(tile) * tile_tokens * kGroupsPerTile +
                    static_cast<std::size_t>(tok - token_tile * tile_tokens) * kGroupsPerTile +
                    static_cast<std::size_t>(grp - group_tile * kGroupsPerTile);
                if (scales[off] != 0U) { ++nonzero_pad_bytes; }
            }
        }
        CHECK(nonzero_pad_bytes == 0U);
    };

    struct ProducerSpec {
        QType qtype;
        ActivationPolicy policy;
    };
    const ProducerSpec producers[] = {
        {QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8},
        {QType::Q8_G32_FP16, ActivationPolicy::A16Only},
    };
    for (const auto& prod : producers) {
        if (!caps.supports_linear_qtype(prod.qtype)) { continue; }
        CAPTURE(static_cast<int>(prod.qtype));
        auto wb_gu = make_test_weight(dev, prod.qtype, half_n * 2, k, 0x9410ULL ^ static_cast<std::uint64_t>(prod.qtype), 0.12F);
        prepare_test_weight(wb_gu, exec);

        struct TileRun {
            const ActivationPacketPlan* plan;
            int tile_tokens;
            std::int32_t t;
            bool run_down_proj;
        };
        const TileRun runs[] = {
            {&plan128, 128, 17, false},  // t=17 < 64: tests pad zeroing across [64, 128)
            {&plan256, 256, 17, false},  // t=17 < 64: tests pad zeroing across [64, 256)
            {&plan128, 128, 70, true},   // 65 <= t < 128: pad zeroing + Tiled128 NVFP4 down-proj
            {&plan256, 256, 137, true},  // 129 <= t < 256: pad zeroing + Tiled256 NVFP4 down-proj
        };
        for (const auto& run : runs) {
            CAPTURE(run.tile_tokens);
            CAPTURE(run.t);
            auto h_x = make_host_bf16(static_cast<std::size_t>(k) * run.t, 0x9420ULL ^ run.t, 0.30F);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2U, cudaMemcpyHostToDevice));
            const Tensor x_t(d_x.span(), DType::BF16, {k, run.t});

            const std::size_t ws_cap = std::max({
                linear_swiglu_to_packet_workspace_capacity_bytes(
                    prod.qtype, wb_gu.weight.layout, half_n * 2, k, *run.plan, prod.policy, run.t,
                    run.t, false),
                linear_workspace_capacity_bytes(QType::NVFP4, wb_dn.weight.layout, out_n, half_n,
                                                ActivationPolicy::AllowA4, run.t, run.t),
                std::size_t{4096},
            });
            CanaryDeviceBuffer d_ws(dev.device_id(), ws_cap);
            CanaryDeviceBuffer d_mp(dev.device_id(), std::max<std::size_t>(run.plan->packet_bytes, 4096U));
            CUDA_CHECK(cudaMemsetAsync(d_mp.span().data, 0xCD, d_mp.span().bytes, cuda_stream_of(exec)));

            ActivationPacket mid_pkt{};
            mid_pkt.opaque_storage = d_mp.span();
            {
                WorkspaceArena ws(d_ws.span());
                linear_swiglu_to_packet(x_t, wb_gu.weight, *run.plan, mid_pkt, prod.policy, ws, exec);
            }
            dev.synchronize();
            CHECK(mid_pkt.bf16_view.data == nullptr);
            CHECK(d_ws.verify_guards());
            CHECK(d_mp.verify_guards());

            const std::size_t code_bytes =
                common::align_up<256>(static_cast<std::size_t>(run.t) * (half_n / 2U));
            const std::size_t scale_bytes =
                static_cast<std::size_t>(common::round_up(run.t, run.tile_tokens)) * (half_n / 16U);
            std::vector<std::uint8_t> h_pkt(code_bytes + scale_bytes);
            CUDA_CHECK(cudaMemcpy(h_pkt.data(), d_mp.span().data, h_pkt.size(), cudaMemcpyDeviceToHost));
            verify_padded_scale_zeroes(h_pkt, run.t, run.tile_tokens);

            if (run.run_down_proj) {
                CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(out_n) * run.t * 2U);
                Tensor out_t(d_out.span(), DType::BF16, {out_n, run.t});
                WorkspaceArena ws(d_ws.span());
                linear(mid_pkt, wb_dn.weight, out_t, ActivationPolicy::AllowA4, ws, exec);
                dev.synchronize();
                CHECK(d_ws.verify_guards());
                CHECK(d_out.verify_guards());

                std::vector<std::uint16_t> got_full(static_cast<std::size_t>(out_n) * run.t);
                CUDA_CHECK(cudaMemcpy(got_full.data(), out_t.data, got_full.size() * 2U, cudaMemcpyDeviceToHost));
                std::vector<double> mid_f64;
                reference_linear_swiglu_f64(wb_gu.host_view, h_x.data(), run.t, nullptr, 0.0F, {}, mid_f64);
                std::vector<std::uint16_t> mid_bf16(mid_f64.size());
                for (std::size_t i = 0; i < mid_f64.size(); ++i) {
                    mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(mid_f64[i]));
                }
                const std::int32_t srows[] = {0, 17, 127, 255, out_n - 1};
                std::vector<std::uint16_t> got_sub(std::size(srows) * static_cast<std::size_t>(run.t));
                for (std::int32_t ti = 0; ti < run.t; ++ti) {
                    for (std::size_t ri = 0; ri < std::size(srows); ++ri) {
                        got_sub[static_cast<std::size_t>(ti) * std::size(srows) + ri] =
                            got_full[static_cast<std::size_t>(ti) * out_n + srows[ri]];
                    }
                }
                std::vector<double> ref_out;
                reference_linear_f64(wb_dn.host_view, mid_bf16.data(), run.t, nullptr, nullptr, srows, ref_out);
                CHECK(compare_bf16_vs_f64(got_sub, ref_out).rel_l2 < 0.22);
            }
        }
    }
}
