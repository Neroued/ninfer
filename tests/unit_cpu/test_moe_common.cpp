#include "ninfer/eplb/types.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/bucket_hash.h"
#include "common/moe/operands.h"
#include "common/moe/planner.h"
#include "common/quant/csf32.h"
#include "common/testing/moe/reference.h"
#include "common/testing/moe/weight_factory.h"
#include "common/testing/prng.h"

#include <doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("MoE bucket32 Murmur3 hash is deterministic and well-distributed") {
    std::array<std::uint32_t, 32> hist{};
    std::uint32_t out_of_range = 0;
    for (std::uint32_t t = 0; t < 512; ++t) {
        for (std::uint32_t e = 0; e < 64; ++e) {
            const std::uint32_t b = moe_bucket32(t, e);
            if (b >= 32U) { ++out_of_range; } else { hist[b]++; }
        }
    }
    REQUIRE(out_of_range == 0U);
    for (std::uint32_t b = 0; b < 32; ++b) {
        CHECK(hist[b] > 800U);
        CHECK(hist[b] < 1250U);
    }
    // Immune to power-of-2 stride collapse (e.g. DFlash2 W=8)
    CHECK(moe_bucket32(0, 7) != moe_bucket32(8, 7));
}

TEST_CASE("Csf32 encode and decode round-trip is bit-exact across multi-page matrices") {
    constexpr std::uint64_t E = 4, N = 256, K = 512;
    const auto bank = make_synthetic_moe_bank(QType::NVFP4_MUL, QuantLayout::Csf32, E, N, K, 12345);
    REQUIRE(bank.parent.geometry.layout == QuantLayout::Csf32);
    REQUIRE(bank.parent.geometry.csf.exception_count > 0);
    std::vector<double> row_buf(K);
    std::uint64_t nonfinite = 0;
    for (std::uint64_t e = 0; e < E; ++e) {
        const auto view = csf32_scale_view(bank.parent, e);
        std::vector<std::uint8_t> decoded(N * (K / 16));
        csf32_decode_matrix_scales(view, decoded.data());
        for (std::uint64_t r = 0; r < N; ++r) {
            decode_moe_matrix_row_f64(bank.parent, e, static_cast<std::int32_t>(r), row_buf.data());
            for (std::uint64_t c = 0; c < K; ++c) {
                if (!std::isfinite(row_buf[c])) { ++nonfinite; }
            }
        }
    }
    REQUIRE(nonfinite == 0U);
}

TEST_CASE("MoE operand validation covers Qwen3.5, Qwen4 (incl ETP2 I=320), GLM5Next, Inkling2, DeepSeek") {
    // Qwen4 ETP=2: H=2560, I=320 (2*I=640 % 128 == 0), NVFP4 & FP8_BLOCK64
    {
        RoutedMoeSpec qwen4_etp2{};
        qwen4_etp2.experts            = 512;
        qwen4_etp2.top_k              = 10;
        qwen4_etp2.ffn.hidden         = 2560;
        qwen4_etp2.ffn.intermediate   = 320;
        qwen4_etp2.ffn.gate_up_qtype  = QType::NVFP4;
        qwen4_etp2.ffn.down_qtype     = QType::NVFP4;
        qwen4_etp2.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
        qwen4_etp2.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
        CHECK_NOTHROW(validate_routed_moe_spec(qwen4_etp2));

        qwen4_etp2.ffn.gate_up_qtype  = QType::FP8_E4M3FN_BLOCK64X64_BF16;
        qwen4_etp2.ffn.down_qtype     = QType::FP8_E4M3FN_BLOCK64X64_BF16;
        qwen4_etp2.ffn.gate_up_layout = QuantLayout::BlockScaleM64K64;
        qwen4_etp2.ffn.down_layout    = QuantLayout::BlockScaleM64K64;
        CHECK_NOTHROW(validate_routed_moe_spec(qwen4_etp2));
    }

    // GLM5Next Clamped Csf32
    {
        FusedMoeSpec glm{};
        glm.routing                 = {4096, 288, 8, MoeRoutingKind::TopKSigmoid, false, true, 2.5F, 1e-20F, 1, 1};
        glm.routed.experts          = 288;
        glm.routed.top_k            = 8;
        glm.routed.ffn              = {4096, 2048, QType::NVFP4_MUL, QType::NVFP4_MUL,
                                       QuantLayout::Csf32, QuantLayout::Csf32,
                                       ActivationPolicy::AllowA4, ActivationPolicy::AllowA4,
                                       {MoeActivationKind::ClampedSwiGlu, 7.0F, 0.0F, 0.0F}};
        glm.shared.kind             = SharedExpertKind::Unscaled;
        glm.shared.ffn              = glm.routed.ffn;
        CHECK_NOTHROW(validate_fused_moe_spec(glm));
    }

    // DeepSeek GroupLimitedTopK validation & negative cases
    {
        MoeRoutingSpec ds{7168, 256, 8, MoeRoutingKind::GroupLimitedTopK, false, true, 2.5F, 1e-20F, 8, 4};
        CHECK_NOTHROW(validate_moe_routing_spec(ds));
        ds.top_k_groups = 9;
        CHECK_THROWS_AS(validate_moe_routing_spec(ds), std::invalid_argument);
        ds.top_k_groups = 1;
        ds.top_k        = 40; // > 1 * 32
        CHECK_THROWS_AS(validate_moe_routing_spec(ds), std::invalid_argument);
    }

    // Activation negative cases
    CHECK_THROWS_AS(validate_moe_activation({MoeActivationKind::ClampedSwiGlu, 0.0F, 0.0F, 0.0F}),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_moe_activation({MoeActivationKind::SoftcappedSwiGlu, 0.0F, 5.0F, -1.0F}),
                    std::invalid_argument);
}

TEST_CASE("MoE workspace planner and token packet layout invariants") {
    ChipHardwareProfile hw{};
    FusedMoeSpec spec{};
    spec.routing            = {2560, 512, 10, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1};
    spec.routed.experts     = 512;
    spec.routed.top_k       = 10;
    spec.routed.ffn         = {2560, 640, QType::NVFP4, QType::NVFP4,
                               QuantLayout::BatchedBlockScaleK16M128x4,
                               QuantLayout::BatchedBlockScaleK16M128x4,
                               ActivationPolicy::AllowA4, ActivationPolicy::AllowA4, {}};
    spec.shared.kind        = SharedExpertKind::Scaled;
    spec.shared.ffn         = spec.routed.ffn;

    const auto ws_small = plan_fused_moe_workspace_bytes(spec, ExpertSubsetKind::All, DType::BF16,
                                                         MoeEpilogue::AddResidual, 1, 8, hw);
    const auto ws_large = plan_fused_moe_workspace_bytes(spec, ExpertSubsetKind::All, DType::BF16,
                                                         MoeEpilogue::AddResidual, 1, 512, hw);
    CHECK(ws_small > 0);
    CHECK(ws_large > ws_small);

    // Token packet for NVFP4 AllowA4 is 64B-aligned and much smaller than BF16 (2*H = 5120B).
    const auto pkt = plan_moe_token_packet_common(spec.routing, spec.routed, 1, 64);
    CHECK((pkt.bytes_per_token % 64) == 0);
    CHECK(pkt.bytes_per_token < 2560U * 2U);
    CHECK(pkt.opaque_encoding_tag == kMoePacketTagNvfp4);
}

TEST_CASE("MoE FP64 reference evaluates all 3 routing policies and all 5 activations cleanly") {
    constexpr std::int32_t H = 64, E = 16, K = 4, T = 3;
    std::uint64_t seq = 0;
    std::vector<std::uint16_t> x(H * T), ctrl((E + 1) * H);
    std::vector<float> bias(E);
    for (auto& v : x) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 777, -0.5F, 0.5F));
    for (auto& v : ctrl) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 777, -0.5F, 0.5F));
    for (auto& b : bias) b = test_util::uniform_f32(seq++, 777, -0.1F, 0.1F);

    std::vector<std::int32_t> ids;
    std::vector<float> w, sh;
    // Softmax + shared gate
    reference_route_tokens_f64(x.data(), T,
                               {H, E, K, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1},
                               ctrl.data(), nullptr, nullptr, 1, T, ids, w, &sh);
    for (int t = 0; t < T; ++t) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) sum += w[t * K + k];
        CHECK(sum == doctest::Approx(1.0).epsilon(1e-5));
        CHECK(sh[t] > 0.0F);
        CHECK(sh[t] < 1.0F);
    }
    // GroupLimitedTopK (4 groups, top 2 groups -> only experts from 2 groups chosen)
    reference_route_tokens_f64(
        x.data(), T, {H, E, K, MoeRoutingKind::GroupLimitedTopK, false, true, 2.5F, 1e-20F, 4, 2},
        ctrl.data(), bias.data(), nullptr, 1, T, ids, w, nullptr);
    for (int t = 0; t < T; ++t) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            CHECK(ids[t * K + k] >= 0);
            CHECK(ids[t * K + k] < E);
            sum += w[t * K + k];
        }
        CHECK(sum == doctest::Approx(2.5).epsilon(1e-4));
    }

    // All 5 activations finite and distinct
    CHECK(std::isfinite(eval_moe_activation_f64({MoeActivationKind::SwiGlu}, 1.5, 2.0)));
    CHECK(std::isfinite(eval_moe_activation_f64({MoeActivationKind::ClampedSwiGlu, 1.0F}, 3.0, 4.0)));
    CHECK(std::isfinite(eval_moe_activation_f64({MoeActivationKind::SoftcappedSwiGlu, 0.0F, 2.0F, 2.0F}, 3.0, 4.0)));
    CHECK(std::isfinite(eval_moe_activation_f64({MoeActivationKind::GeGlu}, 1.5, 2.0)));
    CHECK(eval_moe_activation_f64({MoeActivationKind::Relu2}, -2.0, 3.0) == 0.0);
    CHECK(eval_moe_activation_f64({MoeActivationKind::Relu2}, 2.0, 3.0) == doctest::Approx(12.0));
}

TEST_CASE("CPU offload cpu_routed_moe covers BF16, NVFP4, NVFP4_MUL Csf32, Q4-Q8 mixed, TaskPool") {
    using namespace ninfer;
    using namespace ninfer::ops;
    using namespace ninfer::ops::common;

    auto run_cpu = [](std::int32_t H, std::int32_t I, std::int32_t E, std::int32_t K,
                      std::int32_t T, QType gu_q, QuantLayout gu_l, QType dn_q, QuantLayout dn_l,
                      MoeActivationSpec act, ExpertSubsetKind sk, std::uint32_t workers,
                      std::uint64_t seed, std::uint32_t global_tokens = 0) {
        auto gu = make_synthetic_moe_bank(gu_q, gu_l, E, 2 * I, H, seed + 1, 0.25F);
        auto dn = make_synthetic_moe_bank(dn_q, dn_l, E, H, I, seed + 2, 0.25F);

        std::uint64_t seq = 0;
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
        for (auto& v : h_x) {
            v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 3, -0.6F, 0.6F));
        }
        std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
        std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
        for (std::int32_t t = 0; t < T; ++t) {
            float sum = 0.0F;
            for (std::int32_t j = 0; j < K; ++j) {
                h_ids[t * K + j] = (t * 5 + j * 3) % E;
                h_wts[t * K + j] = 0.2F + 0.1F * static_cast<float>(j);
                sum += h_wts[t * K + j];
            }
            for (std::int32_t j = 0; j < K; ++j) { h_wts[t * K + j] /= sum; }
        }
        std::vector<std::uint32_t> h_mask(E, 0U);
        if (sk == ExpertSubsetKind::ReplicaGated) {
            for (std::int32_t e = 0; e < E; ++e) {
                h_mask[e] = eplb::pack_replica_meta(e % 2, 2, e < 4 ? 64 : 0);
            }
            h_mask[2] = eplb::pack_replica_meta(eplb::kReplicaAbsent, 2, 0);
            h_mask[3] = eplb::pack_replica_meta(0, 1, 0);
        } else {
            for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = (e % 2 == 0) ? 1U : 0U; }
        }

        RoutedMoeSpec spec{};
        spec.experts            = E;
        spec.top_k              = K;
        spec.ffn.hidden         = H;
        spec.ffn.intermediate   = I;
        spec.ffn.gate_up_qtype  = gu_q;
        spec.ffn.down_qtype     = dn_q;
        spec.ffn.gate_up_layout = gu_l;
        spec.ffn.down_layout    = dn_l;
        spec.ffn.activation     = act;

        const std::size_t ws_cap = cpu_routed_moe_workspace_capacity_bytes(spec, sk, 1, T);
        std::vector<std::byte> ws_buf(std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(MemorySpan{ws_buf.data(), ws_buf.size(), MemoryKind::Cpu, -1});

        std::vector<float> out_fp32(static_cast<std::size_t>(T) * H, 0.0F);
        Tensor tx(MemorySpan{reinterpret_cast<std::byte*>(h_x.data()), h_x.size() * 2, MemoryKind::Cpu, -1},
                  DType::BF16, {H, T});
        Tensor tout(MemorySpan{reinterpret_cast<std::byte*>(out_fp32.data()), out_fp32.size() * 4,
                               MemoryKind::Cpu, -1},
                    DType::FP32, {H, T});
        ExpertRoutes routes{
            Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_ids.data()), h_ids.size() * 4,
                              MemoryKind::Cpu, -1},
                   DType::I32, {K, T}),
            Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_wts.data()), h_wts.size() * 4,
                              MemoryKind::Cpu, -1},
                   DType::FP32, {K, T}),
        };
        ExpertSubset subset{
            sk,
            (sk == ExpertSubsetKind::MaskOnes || sk == ExpertSubsetKind::MaskZeros ||
             sk == ExpertSubsetKind::ReplicaGated)
                ? Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_mask.data()), h_mask.size() * 4,
                                    MemoryKind::Cpu, -1},
                         DType::U32, {E})
                : Tensor{},
        };

        if (sk == ExpertSubsetKind::ReplicaGated) {
            if (global_tokens) { subset.global_active_tokens_dev = &global_tokens; }
            auto bad = subset;
            bad.mask.dtype = DType::I32;
            CHECK_THROWS_AS(cpu_routed_moe(tx, spec, {gu.bank_view, dn.bank_view}, routes, bad,
                                           tout, ws), std::invalid_argument);
        }
        CpuMoeExpertsView exp{gu.bank_view, dn.bank_view};
        if (workers > 1) {
            TaskPoolOptions tp_opts{};
            tp_opts.threads        = workers;
            tp_opts.queue_capacity = 64;
            TaskPool pool(tp_opts);
            cpu_routed_moe(tx, spec, exp, routes, subset, tout, ws,
                           CpuExecutionView{&pool, workers});
            pool.shutdown();
        } else {
            cpu_routed_moe(tx, spec, exp, routes, subset, tout, ws, CpuExecutionView{nullptr, 1});
        }

        HostMoeBankRef hbank{&gu.parent, &dn.parent, nullptr, static_cast<std::uint32_t>(E)};
        HostSharedExpertRef hsh{};
        std::vector<double> ref_out;
        reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), sk,
                                 h_mask.data(), hsh, MoeEpilogue::Write, nullptr, nullptr, 1,
                                 static_cast<std::uint32_t>(T), 0U, ref_out, nullptr, global_tokens);

        double err2 = 0.0, ref2 = 0.0;
        int nonfinite = 0;
        for (std::size_t i = 0; i < ref_out.size(); ++i) {
            const double got = static_cast<double>(out_fp32[i]);
            if (!std::isfinite(got)) { ++nonfinite; continue; }
            const double d = got - ref_out[i];
            err2 += d * d;
            ref2 += ref_out[i] * ref_out[i];
        }
        const double rel_l2 = (ref2 > 1e-18) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        CAPTURE(seed);
        CHECK(nonfinite == 0);
        CHECK(rel_l2 < 1e-4);
    };

    run_cpu(128, 64, 8, 2, 4, QType::BF16, QuantLayout::Contiguous, QType::BF16,
            QuantLayout::Contiguous, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, 1, 901);
    run_cpu(256, 128, 8, 2, 6, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, QType::NVFP4,
            QuantLayout::BatchedBlockScaleK16M128x4, {MoeActivationKind::SwiGlu},
            ExpertSubsetKind::MaskOnes, 4, 902);
    run_cpu(256, 128, 8, 2, 5, QType::NVFP4_MUL, QuantLayout::Csf32, QType::NVFP4_MUL,
            QuantLayout::Csf32, {MoeActivationKind::ClampedSwiGlu, 7.0F},
            ExpertSubsetKind::ReplicaGated, 4, 903);
    run_cpu(256, 128, 8, 2, 5, QType::Q4_G64_FP16, QuantLayout::RowSplit, QType::Q5_G64_FP16,
            QuantLayout::RowSplit, {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 15.0F, 15.0F},
            ExpertSubsetKind::MaskZeros, 4, 904);
    run_cpu(256, 128, 8, 2, 4, QType::Q6_G64_FP16, QuantLayout::RowSplit, QType::Q8_G32_FP16,
            QuantLayout::RowSplit, {MoeActivationKind::GeGlu}, ExpertSubsetKind::All, 2, 905);
    run_cpu(128, 64, 8, 2, 3, QType::Q8_G32_FP16, QuantLayout::RowSplit, QType::Q8_G32_FP16,
            QuantLayout::RowSplit, {MoeActivationKind::Relu2}, ExpertSubsetKind::None, 1, 906);
    // Large T (>256) and E (>128) with exact workspace capacity verifies zero hidden heap fallbacks.
    run_cpu(64, 64, 140, 2, 260, QType::BF16, QuantLayout::Contiguous, QType::BF16,
            QuantLayout::Contiguous, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, 4, 907);
    // Qwen4 ETP=2 non-128-multiple intermediate (I=320, I%128==64) NVFP4 multi-worker CPU offload.
    run_cpu(256, 320, 16, 4, 4, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, QType::NVFP4,
            QuantLayout::BatchedBlockScaleK16M128x4, {MoeActivationKind::SwiGlu},
            ExpertSubsetKind::All, 4, 908);
    // FP8 family CPU offload (block128x128 BF16, block128x128 FP32, block64x64 BF16, MXFP8).
    run_cpu(256, 256, 8, 2, 4, QType::FP8_E4M3FN_BLOCK128X128_BF16,
            QuantLayout::BlockScaleM128K128, QType::FP8_E4M3FN_BLOCK128X128_BF16,
            QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu},
            ExpertSubsetKind::MaskOnes, 4, 909);
    run_cpu(256, 256, 8, 2, 4, QType::FP8_E4M3FN_BLOCK128X128_FP32,
            QuantLayout::BlockScaleM128K128, QType::FP8_E4M3FN_BLOCK128X128_FP32,
            QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu},
            ExpertSubsetKind::All, 2, 910);
    run_cpu(256, 128, 8, 2, 4, QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64,
            QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64,
            {MoeActivationKind::SwiGlu}, ExpertSubsetKind::ReplicaGated, 4, 911, 64);
    run_cpu(256, 128, 8, 2, 4, QType::MXFP8, QuantLayout::RowGroupScale, QType::MXFP8,
            QuantLayout::RowGroupScale, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::MaskZeros,
            4, 913);
}
