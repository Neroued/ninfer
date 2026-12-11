#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/normalization.h"
#include "common/testing/base/reference.h"
#include "common/target_hardware.h"
#include "common/testing/linear/weight_factory.h"

#include <doctest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

TEST_CASE("Fused rmsnorm_to_packet, gated_rmsnorm_to_packet, and silu_mul_to_packet feed ops::linear with ZERO BF16 roundtrip across FP8_ROW/MXFP8/FP8_BLOCK/NVFP4") {
    DeviceContext dev(0);
    auto exec      = dev.compute_view();
    const int dev0 = dev.device_id();

    constexpr int k = 1024, n = 1024, t = 256;
    struct PktCase {
        QType qtype;
        QuantLayout layout;
        ActivationPolicy policy;
        double max_rel_l2;
    };
    const PktCase cases[] = {
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, 0.055},
        {QType::MXFP8, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, 0.045},
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128,
         ActivationPolicy::AllowA8, 0.055},
        {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128,
         ActivationPolicy::AllowA8, 0.060},
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, 0.11},
        {QType::FP4_E2M1_G256_FP32, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, 0.075},
        {QType::INT8_ROW_FP32, QuantLayout::RowScale, ActivationPolicy::AllowA8, 0.055},
        {QType::INT4_ROW_FP32, QuantLayout::RowScale, ActivationPolicy::AllowA8, 0.070},
        {QType::INT4_G128_FP32, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, 0.070},
        {QType::INT4_G256_FP32, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, 0.070},
    };
    const auto& caps = common::target_capabilities();
    int tested_cases = 0;

    auto h_x    = make_host_bf16(static_cast<std::size_t>(k) * t, 4001ULL, 0.6F);
    auto h_gate = make_host_bf16(static_cast<std::size_t>(k) * t, 4002ULL, 0.6F);
    auto h_w    = make_host_bf16(k, 4003ULL, 0.8F);
    DeviceBuffer d_x(dev0, h_x.size() * 2), d_gate(dev0, h_gate.size() * 2), d_w(dev0, k * 2);
    h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2);
    h2d_sync(d_gate.data(), h_gate.data(), h_gate.size() * 2);
    h2d_sync(d_w.data(), h_w.data(), k * 2);
    Tensor tx(d_x.span(), DType::BF16, {k, t}), tg(d_gate.span(), DType::BF16, {k, t}),
        tw(d_w.span(), DType::BF16, {k});

    const std::int32_t sample_rows[] = {0, 1, 17, 127, 256, 511, 777, 1023};
    std::vector<double> w_f64(k);
    for (int i = 0; i < k; ++i) w_f64[i] = bf16_bits_to_float(h_w[i]);

    // Precompute FP64 references for rmsnorm(x) and silu_mul(gate, x)
    std::vector<double> norm_ref_f64, swiglu_ref_f64;
    reference_rmsnorm_f64(h_x, w_f64, k, t, 1e-6F, false, {}, {}, false, NormGateKind::SiLU,
                          norm_ref_f64);
    reference_silu_mul_f64(h_gate, h_x, 0.0F, swiglu_ref_f64);
    std::vector<std::uint16_t> norm_bf16(h_x.size()), swiglu_bf16(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        norm_bf16[i]   = float_to_bf16_bits_rn(static_cast<float>(norm_ref_f64[i]));
        swiglu_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(swiglu_ref_f64[i]));
    }

    for (const auto& pc : cases) {
        if (!caps.supports_linear(pc.qtype, pc.layout)) { continue; }
        ++tested_cases;
        auto wb = make_test_weight(dev, pc.qtype, n, k, 4100ULL ^ static_cast<int>(pc.qtype), 0.06F);
        prepare_test_weight(wb, exec);
        const ActivationConsumerDesc cons[] = {{
            .weight_qtype     = pc.qtype,
            .weight_layout    = pc.layout,
            .policy           = pc.policy,
            .k                = k,
            .activation_scale = wb.weight.input_scale,
            .n                = n,
        }};
        const auto plan = plan_activation_packet(
            cons, t, t, ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = false});
        CHECK_FALSE(plan.requires_bf16);

        DeviceBuffer d_pkt(dev0, std::max<std::size_t>(plan.packet_bytes, 4096));
        const std::size_t ws_cap =
            linear_workspace_capacity_bytes(pc.qtype, pc.layout, n, k, pc.policy, t, t);
        DeviceBuffer d_ws(dev0, std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(d_ws.span());
        CanaryDeviceBuffer d_out(dev0, static_cast<std::size_t>(n) * t * 2);
        Tensor tout(d_out.span(), DType::BF16, {n, t});

        // A. rmsnorm_to_packet (bf16_view stays NULL!) -> linear(pkt)
        ActivationPacket pkt{};
        pkt.opaque_storage = d_pkt.span();
        rmsnorm_to_packet(tx, tw, plan, pkt, exec, {.epsilon = 1e-6F});
        CHECK(pkt.bf16_view.data == nullptr);
        ws.reset();
        linear(pkt, wb.weight, tout, pc.policy, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> got_full(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(got_full.data(), tout.data, got_full.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> got_sub(std::size(sample_rows) * t);
        for (int ti = 0; ti < t; ++ti)
            for (std::size_t ri = 0; ri < std::size(sample_rows); ++ri)
                got_sub[ti * std::size(sample_rows) + ri] = got_full[ti * n + sample_rows[ri]];
        std::vector<double> lin_ref;
        reference_linear_f64(wb.host_view, norm_bf16.data(), t, nullptr, nullptr, sample_rows,
                             lin_ref);
        CHECK(compare_bf16_vs_f64(got_sub, lin_ref).rel_l2 < pc.max_rel_l2);

        // B. silu_mul_to_packet (bf16_view stays NULL!) -> linear(pkt)
        pkt                = ActivationPacket{};
        pkt.opaque_storage = d_pkt.span();
        silu_mul_to_packet(tg, tx, plan, pkt, exec);
        CHECK(pkt.bf16_view.data == nullptr);
        ws.reset();
        linear(pkt, wb.weight, tout, pc.policy, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(d_out.verify_guards());

        CUDA_CHECK(cudaMemcpy(got_full.data(), tout.data, got_full.size() * 2, cudaMemcpyDeviceToHost));
        for (int ti = 0; ti < t; ++ti)
            for (std::size_t ri = 0; ri < std::size(sample_rows); ++ri)
                got_sub[ti * std::size(sample_rows) + ri] = got_full[ti * n + sample_rows[ri]];
        reference_linear_f64(wb.host_view, swiglu_bf16.data(), t, nullptr, nullptr, sample_rows,
                             lin_ref);
        CHECK(compare_bf16_vs_f64(got_sub, lin_ref).rel_l2 < pc.max_rel_l2);
    }
    CHECK(tested_cases >= 2);
}
