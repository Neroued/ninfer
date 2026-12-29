#include "ninfer/eplb/types.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "moe_test_helpers.cuh"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "common/target_hardware.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

void run_fp8_case(DeviceContext& ctx, std::int32_t H, std::int32_t I, std::int32_t E,
                  std::int32_t K, std::int32_t T, QType qtype, QuantLayout layout,
                  MoeActivationSpec act, ExpertSubsetKind subset_kind, MoeEpilogue epilogue,
                  DType out_dtype, bool with_shared, bool with_indexed_absent, bool test_graph,
                  std::uint64_t seed, bool single_expert_replay = false) {
    if (!common::target_capabilities().supports_moe(qtype, layout)) { return; }
    const std::int32_t phys_e = with_indexed_absent ? (E - 2) : E;
    auto gu_bank = DeviceSyntheticBank::create(ctx, qtype, layout, phys_e, 2 * I, H, seed + 1, 0.25F);
    auto dn_bank = DeviceSyntheticBank::create(ctx, qtype, layout, phys_e, H, I, seed + 2, 0.25F);

    std::vector<std::uint32_t> h_perm(E);
    for (std::int32_t e = 0; e < E; ++e) {
        h_perm[e] = with_indexed_absent
                        ? ((e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX)
                        : static_cast<std::uint32_t>(e);
    }
    DeviceBuffer d_perm;
    if (with_indexed_absent) {
        d_perm = DeviceBuffer(ctx.device_id(), h_perm.size() * sizeof(std::uint32_t));
        CUDA_CHECK(cudaMemcpy(d_perm.data(), h_perm.data(), d_perm.size(), cudaMemcpyHostToDevice));
        gu_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());
        dn_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());
    }

    DeviceSyntheticBank sh_gu, sh_dn;
    if (with_shared) {
        sh_gu = DeviceSyntheticBank::create(ctx, qtype, layout, 1, 2 * I, H, seed + 10, 0.22F);
        sh_dn = DeviceSyntheticBank::create(ctx, qtype, layout, 1, H, I, seed + 11, 0.22F);
    }

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
    for (auto& v : h_x) {
        v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 3, -0.75F, 0.75F));
    }

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
    std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
    // A stride coprime to E visits distinct experts throughout each top-K row.
    const int expert_stride = E % 3 == 0 ? 1 : 3;
    for (std::int32_t t = 0; t < T; ++t) {
        float sum = 0.0F;
        for (std::int32_t j = 0; j < K; ++j) {
            h_ids[t * K + j] = (t * 5 + j * expert_stride) % E;
            h_wts[t * K + j] = 0.15F + 0.1F * static_cast<float>((t + j) % 5);
            sum += h_wts[t * K + j];
        }
        for (std::int32_t j = 0; j < K; ++j) { h_wts[t * K + j] /= sum; }
    }

    if (single_expert_replay) {
        REQUIRE(K == 1);
        std::fill(h_ids.begin(), h_ids.end(), 0);
    }

    std::vector<std::uint32_t> h_mask(E, 0U);
    if (subset_kind == ExpertSubsetKind::ReplicaGated) {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0); }
    } else {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = (e % 3 == 0) ? 1U : 0U; }
    }
    std::vector<float> h_sh_coeff(T, 0.75F);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * sizeof(std::int32_t));
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * sizeof(float));
    DeviceBuffer d_mask(ctx.device_id(), h_mask.size() * sizeof(std::uint32_t));
    DeviceBuffer d_hits(ctx.device_id(), static_cast<std::size_t>(E) * sizeof(std::uint32_t));
    DeviceBuffer d_shc(ctx.device_id(), h_sh_coeff.size() * sizeof(float));
    DeviceBuffer d_out(ctx.device_id(), static_cast<std::size_t>(T) * H * dtype_size(out_dtype));

    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.data(), h_ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), h_wts.data(), d_wts.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask.data(), h_mask.data(), d_mask.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
    CUDA_CHECK(cudaMemcpy(d_shc.data(), h_sh_coeff.data(), d_shc.size(), cudaMemcpyHostToDevice));

    std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
    if (epilogue == MoeEpilogue::AddResidual) {
        if (out_dtype == DType::BF16) {
            std::vector<std::uint16_t> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 99, -0.4F, 0.4F));
                h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = test_util::uniform_f32(seq++, seed + 99, -0.4F, 0.4F);
                h_res_f64[i] = static_cast<double>(h_res[i]);
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = qtype;
    spec.ffn.down_qtype     = qtype;
    spec.ffn.gate_up_layout = layout;
    spec.ffn.down_layout    = layout;
    spec.ffn.gate_up_policy = ActivationPolicy::AllowA8;
    spec.ffn.down_policy    = ActivationPolicy::AllowA8;
    spec.ffn.activation     = act;

    SharedExpertSpec sh_spec{};
    SharedExpertTerm sh_term{};
    if (with_shared) {
        sh_spec.kind            = SharedExpertKind::Scaled;
        sh_spec.ffn             = spec.ffn;
        sh_term.kind            = SharedExpertKind::Scaled;
        sh_term.weights.gate_up = sh_gu.dev_single_weight;
        sh_term.weights.down    = sh_dn.dev_single_weight;
        sh_term.coefficients    = make_dev_tensor(d_shc, DType::FP32, {T});
        sh_term.gate_up_policy  = sh_spec.ffn.gate_up_policy;
        sh_term.down_policy     = sh_spec.ffn.down_policy;
    }

    ExpertBankDeviceView bank{};
    bank.gate_up     = gu_bank.dev_matrix_view;
    bank.down        = dn_bank.dev_matrix_view;
    bank.count       = static_cast<std::uint32_t>(E);
    bank.memory_kind = MemoryKind::Device;
    bank.device_id   = ctx.device_id();

    MoeExpertsView experts{};
    experts.bank = bank;

    Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
    Tensor t_out = make_dev_tensor(d_out, out_dtype, {H, T});
    ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                        make_dev_tensor(d_wts, DType::FP32, {K, T})};
    ExpertSubset subset{subset_kind,
                        (subset_kind == ExpertSubsetKind::MaskOnes ||
                         subset_kind == ExpertSubsetKind::MaskZeros ||
                         subset_kind == ExpertSubsetKind::ReplicaGated)
                            ? make_dev_tensor(d_mask, DType::U32, {E})
                            : Tensor{}};

    MoeExecOptions opts{};
    opts.hit_counter = MoeHitCounter{reinterpret_cast<std::uint32_t*>(d_hits.data()), nullptr, 0U};

    const std::size_t ws_bytes =
        routed_moe_workspace_capacity_bytes(spec, sh_spec, subset_kind, out_dtype, epilogue, 1, T);
    DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(d_ws.span());
    auto exec = ctx.compute_view();

    HostMoeBankRef hbank{};
    hbank.gate_up_parent = &gu_bank.host.parent;
    hbank.down_parent    = &dn_bank.host.parent;
    hbank.expert_indices = with_indexed_absent ? h_perm.data() : nullptr;
    hbank.experts        = static_cast<std::uint32_t>(E);

    HostSharedExpertRef hsh{with_shared ? SharedExpertKind::Scaled : SharedExpertKind::None,
                            with_shared ? &sh_gu.host.parent : nullptr,
                            with_shared ? &sh_dn.host.parent : nullptr,
                            with_shared ? h_sh_coeff.data() : nullptr, act};

    auto check_result = [&](std::uint32_t live) {
        INFO("T=" << T << " active=" << live << " qtype=" << static_cast<int>(qtype));
        std::vector<double> ref_out;
        std::vector<std::uint32_t> ref_hits;
        reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), subset_kind,
                                 h_mask.data(), hsh, epilogue,
                                 epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                                 nullptr, 1, live, 0U, ref_out, &ref_hits);

        CompareMetrics m{};
        if (out_dtype == DType::BF16) {
            std::vector<std::uint16_t> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
            m = compare_f64_vs_bf16(ref_out, got);
            if (live < static_cast<std::uint32_t>(T)) {
                CHECK(std::all_of(got.begin() + live * H, got.end(),
                                  [](std::uint16_t v) { return v == 0; }));
            }
        } else {
            std::vector<float> got(ref_out.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
            m = compare_f64_vs_fp32(ref_out, got);
        }

        // AllowA8 also applies to the shared projections. In particular, the
        // block-128 paired SwiGLU path can quantize even a single token.
        const bool is_a8 =
            T > 2 || (with_shared && sh_term.gate_up_policy == ActivationPolicy::AllowA8 &&
                      sh_term.down_policy == ActivationPolicy::AllowA8);
        CHECK(m.nonfinite == 0);
        CHECK(m.cosine > (is_a8 ? 0.996 : 0.9995));
        CHECK(m.rel_l2 < (is_a8 ? 0.08 : 0.015));

        if (subset_kind != ExpertSubsetKind::None) {
            std::vector<std::uint32_t> got_hits(E);
            CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
            int hit_mismatches = 0;
            for (std::int32_t e = 0; e < E; ++e) {
                if (got_hits[e] != ref_hits[e]) { ++hit_mismatches; }
            }
            CHECK(hit_mismatches == 0);
        }
    };

    if (test_graph) {
        DeviceBuffer active;
        if (single_expert_replay) {
            active = DeviceBuffer(ctx.device_id(), sizeof(std::int32_t));
            opts.validity.active_limit = make_dev_tensor(active, DType::I32, {1});
        }
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        auto replay = [&](std::uint32_t live) {
            if (single_expert_replay) {
                const std::int32_t live_i = static_cast<std::int32_t>(live);
                active.copy_from_host(&live_i, sizeof(live_i));
                CUDA_CHECK(cudaMemsetAsync(d_hits.data(), 0, d_hits.size(), cuda_stream_of(exec)));
            }
            CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            check_result(live);
        };
        // Start with a fresh, partially used workspace, then shrink after a full replay.
        if (single_expert_replay) { replay(7); }
        replay(T);
        if (single_expert_replay) { replay(13); }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        check_result(T);
    }
}

} // namespace

TEST_CASE("FP8 MoE single-expert graph replay with changing active tokens") {
    DeviceContext ctx(0);
    for (auto [qtype, layout] : {std::pair{QType::FP8_E4M3FN_BLOCK128X128_BF16,
                                          QuantLayout::BlockScaleM128K128},
                                 std::pair{QType::MXFP8, QuantLayout::RowGroupScale}}) {
        run_fp8_case(ctx, 256, 1024, 2, 1, 64, qtype, layout, {MoeActivationKind::SwiGlu},
                     ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false,
                     true, 901, true);
    }
}

TEST_CASE("FP8 (Block128 BF16/FP32, Block64 BF16, Row BF16) and MXFP8 MoE") {
    DeviceContext ctx(0);

    // 1. Block128_BF16: Decode T=1, 4 + Grouped T=24 + Atomic T=72 + Graph + Shared
    run_fp8_case(ctx, 256, 128, 8, 2, 1, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, true, false, false, 101);
    run_fp8_case(ctx, 256, 128, 2, 2, 2, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::ClampedSwiGlu, 10.0F},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false, true, 104);
    // Paired and unpaired ranks, selected independently for each token.
    for (const auto& [experts, k, subset, dtype] :
         {std::tuple{8, 8, ExpertSubsetKind::All, DType::BF16},
          {19, 16, ExpertSubsetKind::ReplicaGated, DType::FP32},
          {17, 5, ExpertSubsetKind::MaskZeros, DType::BF16}}) {
        CAPTURE(experts);
        CAPTURE(k);
        run_fp8_case(ctx, 256, 128, experts, k, 2, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                     QuantLayout::BlockScaleM128K128, {MoeActivationKind::ClampedSwiGlu, 10.F},
                     subset, MoeEpilogue::AddResidual, dtype, true, true, true, 106 + k);
    }
    run_fp8_case(ctx, 256, 128, 8, 2, 24, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::ClampedSwiGlu, 7.0F},
                 ExpertSubsetKind::MaskOnes, MoeEpilogue::AddResidual, DType::BF16, true, false,
                 true, 102);
    run_fp8_case(ctx, 256, 128, 8, 2, 72, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 15.0F, 15.0F},
                 ExpertSubsetKind::ReplicaGated, MoeEpilogue::Write, DType::FP32, false, true,
                 false, 103);

    // 2. Block128_FP32: Decode T=4 + Grouped T=32
    run_fp8_case(ctx, 256, 128, 8, 2, 4, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false, false, 201);
    run_fp8_case(ctx, 256, 128, 8, 2, 32, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::GeGlu},
                 ExpertSubsetKind::All, MoeEpilogue::AddResidual, DType::BF16, true, false, false,
                 202);

    // 3. Block64_BF16 including Qwen4 ETP=2 non-128-multiple I=320!
    run_fp8_case(ctx, 256, 320, 8, 2, 2, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::SwiGlu},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false, false, 301);
    run_fp8_case(ctx, 256, 320, 8, 2, 32, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::SwiGlu},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, true, false, false, 302);
    run_fp8_case(ctx, 256, 320, 8, 2, 72, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::Relu2},
                 ExpertSubsetKind::MaskZeros, MoeEpilogue::AddResidual, DType::BF16, false, true,
                 false, 303);

    // 4. Row_BF16: Decode T=4 + Grouped T=32 + Atomic T=72
    run_fp8_case(ctx, 256, 128, 8, 2, 4, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                 DType::BF16, true, false, false, 401);
    run_fp8_case(ctx, 256, 128, 8, 2, 32, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::AddResidual,
                 DType::BF16, true, false, false, 402);
    run_fp8_case(ctx, 256, 128, 8, 2, 72, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                 {MoeActivationKind::GeGlu}, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16,
                 false, false, false, 403);

    // 5. MXFP8 (Hardware mma_fp8_e4m3_scaled UE8M0): Decode T=2, Grouped T=32, Atomic T=72, I=320
    run_fp8_case(ctx, 256, 128, 8, 2, 2, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                 DType::BF16, true, false, false, 501);
    run_fp8_case(ctx, 256, 320, 8, 2, 32, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::AddResidual,
                 DType::BF16, true, false, true, 502);
    run_fp8_case(ctx, 256, 128, 8, 2, 72, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::ClampedSwiGlu, 7.0F}, ExpertSubsetKind::ReplicaGated,
                 MoeEpilogue::Write, DType::FP32, false, true, false, 503);

    // 6. High-load Warp-Specialized TMA paths (avg_load = 64*2/4 = 32 >= 24)
    run_fp8_case(ctx, 256, 128, 4, 2, 128, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 7.0F, 1.0F}, ExpertSubsetKind::All,
                 MoeEpilogue::AddResidual, DType::BF16, true, false, true, 601);
    run_fp8_case(ctx, 384, 384, 4, 2, 128, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::Write, DType::BF16, false, false, false, 605);
    for (int tokens : {3, 48, 129}) {
        run_fp8_case(ctx, 128, 128, 4, 1, tokens, QType::MXFP8, QuantLayout::RowGroupScale,
                     {MoeActivationKind::ClampedSwiGlu, 10.0F}, ExpertSubsetKind::All,
                     MoeEpilogue::Write, DType::BF16, true, false, tokens > 7, 607, tokens > 7);
    }
    // Exercise MXFP8 shared ShortDown (T=48, 96) and K64 Prefill (T=400, 544) with non-multiple-of-96 H and non-multiple-of-512 I.
    for (int tokens : {48, 96, 400, 544}) {
        run_fp8_case(ctx, 512, 384, 4, 1, tokens, QType::MXFP8, QuantLayout::RowGroupScale,
                     {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                     tokens == 544 ? MoeEpilogue::AddResidual : MoeEpilogue::Write, DType::BF16,
                     true, false, tokens == 96, 608 + tokens);
    }
    run_fp8_case(ctx, 256, 128, 4, 1, 129, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::ClampedSwiGlu, 10.0F},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false, true,
                 606, true);
    run_fp8_case(ctx, 256, 128, 4, 2, 128, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::ClampedSwiGlu, 7.0F},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false, false, 602);
    run_fp8_case(ctx, 256, 128, 4, 2, 128, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::GeGlu},
                 ExpertSubsetKind::All, MoeEpilogue::Write, DType::FP32, false, false, false, 603);
    run_fp8_case(ctx, 256, 128, 4, 2, 128, QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                 DType::BF16, false, false, false, 604);

    // 7. Qwen4 Flash-Next MTP FP8_BLOCK128_BF16 geometry: H=2560, I=640 (full) & I=320 (ETP=2), K=10 + Scaled shared
    run_fp8_case(ctx, 2560, 640, 24, 10, 1, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::Write, DType::BF16, true, false, true, 701);
    run_fp8_case(ctx, 2560, 640, 24, 10, 8, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::AddResidual, DType::BF16, true, false, true, 702);
    run_fp8_case(ctx, 2560, 640, 24, 10, 32, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                 QuantLayout::BlockScaleM128K128, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::AddResidual, DType::BF16, true, false, false, 703);
    run_fp8_case(ctx, 2560, 320, 24, 10, 4, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::Write, DType::BF16, true, false, false, 704);
    run_fp8_case(ctx, 2560, 320, 24, 10, 32, QType::FP8_E4M3FN_BLOCK64X64_BF16,
                 QuantLayout::BlockScaleM64K64, {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::AddResidual, DType::BF16, true, false, false, 705);
}

TEST_CASE("FP8 activation policies preserve A16 for either projection in shared and routed MoE") {
    DeviceContext ctx(0);
    const auto exec = ctx.compute_view();
    constexpr int H = 128, I = 1024;
    constexpr auto qt = QType::FP8_E4M3FN_BLOCK128X128_BF16;
    constexpr auto layout = QuantLayout::BlockScaleM128K128;
    constexpr auto a16 = ActivationPolicy::A16Only;
    constexpr auto a8 = ActivationPolicy::AllowA8;
    auto gu = DeviceSyntheticBank::create(ctx, qt, layout, 1, 2 * I, H, 810);
    auto dn = DeviceSyntheticBank::create(ctx, qt, layout, 1, H, I, 811);
    auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, 1, H, 812);
    FusedMoeWeights weights{};
    weights.routing.control = ctrl.dev_single_weight;
    weights.routed.bank = {gu.dev_matrix_view, dn.dev_matrix_view, 1, MemoryKind::Device, 0};
    weights.shared = {gu.dev_single_weight, dn.dev_single_weight};
    FusedMoeSpec spec{};
    spec.routing = {H, 1, 1};
    spec.routed = {{H, I, qt, qt, layout, layout}, 1, 1};
    spec.shared = {SharedExpertKind::Unscaled, spec.routed.ffn};
    for (int T : {1, 9, 24, 64}) {
        std::vector<std::uint16_t> hx(T * H), got(T * H);
        for (std::size_t i = 0; i < hx.size(); ++i) {
            hx[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 813, -0.7F, 0.7F));
        }
        DeviceBuffer dx(0, T * H * 2), dy(0, T * H * 2);
        CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), dx.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x = make_dev_tensor(dx, DType::BF16, {H, T});
        Tensor y = make_dev_tensor(dy, DType::BF16, {H, T});

        // A single selected expert has unit weight and the same mathematical
        // result as the unscaled shared expert with no routed contribution.
        const std::vector<int> ids(T, 0);
        const std::vector<float> coeff(T, 1.0F);
        std::vector<double> ref;
        const HostMoeBankRef bank{&gu.host.parent, &dn.host.parent, nullptr, 1};
        reference_routed_moe_f64(hx.data(), T, spec.routed, bank, ids.data(), coeff.data(),
                                 ExpertSubsetKind::All, nullptr, {}, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, T, 0, ref);
        auto check_output = [&](bool allow_a8) {
            ctx.synchronize();
            CUDA_CHECK(cudaMemcpy(got.data(), dy.data(), dy.size(), cudaMemcpyDeviceToHost));
            const auto m = compare_f64_vs_bf16(ref, got);
            CHECK(m.nonfinite == 0);
            CHECK(m.rel_l2 < (allow_a8 ? 0.08 : 0.015));
            CHECK(m.cosine > (allow_a8 ? 0.996 : 0.9995));
        };

        for (auto [gate, down] : {std::pair{a16, a16}, std::pair{a16, a8}, std::pair{a8, a16},
                                  std::pair{a8, a8}}) {
            INFO("T=" << T << " gate A16=" << (gate == a16) << " down A16=" << (down == a16));
            spec.shared.ffn.gate_up_policy = spec.routed.ffn.gate_up_policy = gate;
            spec.shared.ffn.down_policy = spec.routed.ffn.down_policy = down;
            const auto bytes = fused_moe_workspace_capacity_bytes(
                spec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, 1, T);
            DeviceBuffer shared_ws(0, bytes);
            WorkspaceArena arena(shared_ws.span());
            fused_moe(x, spec, weights, {ExpertSubsetKind::None, {}}, MoeEpilogue::Write,
                      y, arena, exec);
            check_output(gate == a8 && down == a8);

            const auto plan = plan_moe_token_packet(spec.routing, spec.routed, 1, T);
            const auto routed_bytes = routed_moe_workspace_capacity_bytes(
                spec.routed, {}, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1, T);
            DeviceBuffer routed_ws(0, std::max(plan.prepare_scratch_bytes, routed_bytes));
            DeviceBuffer storage(0, T * plan.bytes_per_token);
            WorkspaceArena ws(routed_ws.span());
            MoeTokenPacket packet{};
            packet.opaque_storage = storage.span();
            route_and_pack_tokens(x, spec.routing, weights.routing, plan, packet, nullptr, ws, exec);
            CUDA_CHECK(cudaMemsetAsync(dy.data(), 0, dy.size(), cuda_stream_of(exec)));
            routed_moe(packet, spec.routed, weights.routed, {}, {}, MoeEpilogue::Write, y, ws, exec);
            check_output(gate == a8 && down == a8);
        }
    }
}

TEST_CASE("FP8 and MXFP8 MoE direct ActivationPacket and MoeTokenPacket consumption") {
    DeviceContext ctx(0);
    constexpr std::int32_t H = 256, I = 128, E = 8, K = 2, T = 64;

    struct Case { QType qt; QuantLayout lay; std::uint64_t seed; };
    const Case cases[] = {
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128, 601},
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 651},
        {QType::MXFP8, QuantLayout::RowGroupScale, 701},
    };
    for (const auto& c : cases) {
        const QType qt        = c.qt;
        const QuantLayout lay = c.lay;
        if (!common::target_capabilities().supports_moe(qt, lay)) { continue; }
        const bool is_mx      = (qt == QType::MXFP8);

        auto gu_bank = DeviceSyntheticBank::create(ctx, qt, lay, E, 2 * I, H, c.seed, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(ctx, qt, lay, E, H, I, c.seed + 1, 0.25F);
        auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H,
                                                603, 0.2F);

        std::uint64_t seq = 0;
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
        for (auto& v : h_x) {
            v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 604, -0.7F, 0.7F));
        }

        DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_out_ref(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_out_act(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_out_pkt(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_ids(ctx.device_id(), static_cast<std::size_t>(T) * K * 4);
        DeviceBuffer d_wts(ctx.device_id(), static_cast<std::size_t>(T) * K * 4);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));

        Tensor t_x       = make_dev_tensor(d_x, DType::BF16, {H, T});
        Tensor t_out_ref = make_dev_tensor(d_out_ref, DType::BF16, {H, T});
        Tensor t_out_act = make_dev_tensor(d_out_act, DType::BF16, {H, T});
        Tensor t_out_pkt = make_dev_tensor(d_out_pkt, DType::BF16, {H, T});
        ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                            make_dev_tensor(d_wts, DType::FP32, {K, T})};

        MoeRoutingSpec rspec{}; rspec.kind = MoeRoutingKind::TopKSoftmax; rspec.hidden = H; rspec.experts = E; rspec.top_k = K;
        RoutedMoeSpec mspec{};
        mspec.experts            = E;
        mspec.top_k              = K;
        mspec.ffn.hidden         = H;
        mspec.ffn.intermediate   = I;
        mspec.ffn.gate_up_qtype  = qt;
        mspec.ffn.down_qtype     = qt;
        mspec.ffn.gate_up_layout = lay;
        mspec.ffn.down_layout    = lay;
        mspec.ffn.gate_up_policy = ActivationPolicy::AllowA8;
        mspec.ffn.down_policy    = ActivationPolicy::AllowA8;

        MoeExpertsView experts{};
        experts.bank.gate_up     = gu_bank.dev_matrix_view;
        experts.bank.down        = dn_bank.dev_matrix_view;
        experts.bank.count       = static_cast<std::uint32_t>(E);
        experts.bank.memory_kind = MemoryKind::Device;
        experts.bank.device_id   = ctx.device_id();

        const auto tplan = plan_moe_token_packet(rspec, mspec, 1, T);
        const std::size_t ws_cap = std::max<std::size_t>({
            route_tokens_workspace_capacity_bytes(rspec, 1, T),
            routed_moe_workspace_capacity_bytes(mspec, {}, ExpertSubsetKind::All, DType::BF16,
                                                MoeEpilogue::Write, 1, T),
            tplan.prepare_scratch_bytes,
        });
        DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_cap * 2, 65536));
        WorkspaceArena ws(d_ws.span());
        auto exec = ctx.compute_view();

        MoeRoutingInputs r_in{ctrl.dev_single_weight, Tensor{}};
        route_tokens(t_x, rspec, r_in, routes, nullptr, ws, exec);
        routed_moe(t_x, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{},
                   MoeEpilogue::Write, t_out_ref, ws, exec);

        // ActivationPacket (direct zero-copy A8 without BF16!)
        ActivationConsumerDesc cdesc{qt, lay, ActivationPolicy::AllowA8, H, 1.0F, 2 * I};
        const auto aplan = plan_activation_packet(std::span<const ActivationConsumerDesc>(&cdesc, 1),
                                                  T, T, ActivationPacketPlanOptions{false, false});
        DeviceBuffer d_apkt(ctx.device_id(), std::max<std::size_t>(aplan.packet_bytes, 256));
        ActivationPacket apkt{};
        apkt.opaque_storage = d_apkt.span();
        prepare_activation_packet(t_x, aplan, apkt, ws, exec);
        apkt.bf16_view = Tensor{};
        routed_moe(apkt, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{},
                   MoeEpilogue::Write, t_out_act, ws, exec);

        // MoeTokenPacket (route_and_pack_tokens -> routed_moe(packet))
        DeviceBuffer d_tpkt(ctx.device_id(), tplan.bytes_per_token * static_cast<std::size_t>(T));
        MoeTokenPacket tpkt{};
        tpkt.opaque_storage = d_tpkt.span();
        route_and_pack_tokens(t_x, rspec, r_in, tplan, tpkt, nullptr, ws, exec);
        routed_moe(tpkt, mspec, experts, ExpertSubset{}, SharedExpertTerm{}, MoeEpilogue::Write,
                   t_out_pkt, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        // A packet planned for a different policy cannot supply the original BF16 input.
        auto strict = mspec;
        strict.ffn.down_policy = ActivationPolicy::A16Only;
        CHECK_THROWS_AS(routed_moe(apkt, strict, experts, routes, {}, {}, MoeEpilogue::Write,
                                   t_out_act, ws, exec), std::invalid_argument);
        CHECK_THROWS_AS(routed_moe(tpkt, strict, experts, {}, {}, MoeEpilogue::Write,
                                   t_out_pkt, ws, exec), std::invalid_argument);

        std::vector<std::uint16_t> h_ref(h_x.size()), h_act(h_x.size()), h_pkt(h_x.size());
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref.data(), d_out_ref.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_act.data(), d_out_act.data(), d_out_act.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pkt.data(), d_out_pkt.data(), d_out_pkt.size(), cudaMemcpyDeviceToHost));
        std::vector<double> ref_d(h_ref.size());
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            ref_d[i] = static_cast<double>(bf16_bits_to_float(h_ref[i]));
        }
        const auto ma = compare_f64_vs_bf16(ref_d, h_act);
        const auto mp = compare_f64_vs_bf16(ref_d, h_pkt);
        CHECK(ma.nonfinite == 0);
        CHECK(ma.cosine > (is_mx ? 0.99999 : 0.998));
        CHECK(ma.rel_l2 < (is_mx ? 1e-4 : 0.06));
        CHECK(mp.nonfinite == 0);
        CHECK(mp.cosine > (is_mx ? 0.99999 : 0.998));
        CHECK(mp.rel_l2 < (is_mx ? 1e-4 : 0.06));
    }
}

TEST_CASE("MoE poisoned validity and route domain - fp8") {
    DeviceContext ctx(0);
    for (auto [q, layout] : {std::pair{QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
                             std::pair{QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
                             std::pair{QType::MXFP8, QuantLayout::RowGroupScale}}) {
        if (!common::target_capabilities().supports_moe(q, layout)) {
            MESSAGE("Unsupported MoE FP8 format " << static_cast<int>(q));
            continue;
        }
        const MoeFfnSpec ffn{128, 128, q, q, layout, layout, ActivationPolicy::AllowA8,
                             ActivationPolicy::AllowA8};
        for (int t : {2, 4, 28, 128}) { check_poisoned_routes(ctx, ffn, ffn, t, t - 1); }
    }
}

TEST_CASE("MoE FP8 block ActivationPacket scale layout and shared-only MXFP8 token packet workspace") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    // 1. Distinct per-token / per-block magnitudes verify block-major [K/128, T] Fp8BlockA8 scales
    //    on both grouped (T=16) and TMA (T=64) routed MoE paths without shared expert.
    if (common::target_capabilities().supports_moe(QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                   QuantLayout::BlockScaleM128K128)) {
        constexpr int E = 4, K = 2, H = 512, I = 256;
        auto gu_bank = DeviceSyntheticBank::create(ctx, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                   QuantLayout::BlockScaleM128K128, E, 2 * I, H, 911, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(ctx, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                   QuantLayout::BlockScaleM128K128, E, H, I, 912, 0.25F);
        auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 913, 0.2F);

        for (const int T : {16, 64}) {
            std::uint64_t seq = 0;
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
            for (int tok = 0; tok < T; ++tok) {
                for (int blk = 0; blk < H / 128; ++blk) {
                    const float mag = (((tok + blk) & 1) == 0) ? 0.05F : 4.0F;
                    for (int i = 0; i < 128; ++i) {
                        const float v = test_util::uniform_f32(seq++, 914 + T, -mag, mag);
                        h_x[static_cast<std::size_t>(tok) * H + blk * 128 + i] = float_to_bf16_bits_rn(v);
                    }
                }
            }
            DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
            DeviceBuffer d_ref(ctx.device_id(), h_x.size() * 2);
            DeviceBuffer d_act(ctx.device_id(), h_x.size() * 2);
            DeviceBuffer d_ids(ctx.device_id(), static_cast<std::size_t>(T) * K * 4);
            DeviceBuffer d_wts(ctx.device_id(), static_cast<std::size_t>(T) * K * 4);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
            Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
            Tensor t_ref = make_dev_tensor(d_ref, DType::BF16, {H, T});
            Tensor t_act = make_dev_tensor(d_act, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                                make_dev_tensor(d_wts, DType::FP32, {K, T})};

            MoeRoutingSpec rspec{};
            rspec.kind = MoeRoutingKind::TopKSoftmax; rspec.hidden = H; rspec.experts = E; rspec.top_k = K;
            RoutedMoeSpec mspec{};
            mspec.experts = E; mspec.top_k = K;
            mspec.ffn.hidden = H; mspec.ffn.intermediate = I;
            mspec.ffn.gate_up_qtype = QType::FP8_E4M3FN_BLOCK128X128_FP32;
            mspec.ffn.down_qtype    = QType::FP8_E4M3FN_BLOCK128X128_FP32;
            mspec.ffn.gate_up_layout = QuantLayout::BlockScaleM128K128;
            mspec.ffn.down_layout    = QuantLayout::BlockScaleM128K128;
            mspec.ffn.gate_up_policy = ActivationPolicy::AllowA8;
            mspec.ffn.down_policy    = ActivationPolicy::AllowA8;

            MoeExpertsView experts{};
            experts.bank.gate_up = gu_bank.dev_matrix_view;
            experts.bank.down    = dn_bank.dev_matrix_view;
            experts.bank.count   = static_cast<std::uint32_t>(E);
            experts.bank.memory_kind = MemoryKind::Device;
            experts.bank.device_id   = ctx.device_id();

            const std::size_t ws_cap = std::max(
                route_tokens_workspace_capacity_bytes(rspec, 1, T),
                routed_moe_workspace_capacity_bytes(mspec, {}, ExpertSubsetKind::All, DType::BF16,
                                                    MoeEpilogue::Write, 1, T));
            DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_cap, 4096));
            WorkspaceArena ws(d_ws.span());
            MoeRoutingInputs r_in{ctrl.dev_single_weight, Tensor{}};
            route_tokens(t_x, rspec, r_in, routes, nullptr, ws, exec);
            routed_moe(t_x, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{},
                       MoeEpilogue::Write, t_ref, ws, exec);

            ActivationConsumerDesc cdesc{QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                         QuantLayout::BlockScaleM128K128, ActivationPolicy::AllowA8,
                                         H, 1.0F, 2 * I};
            const auto aplan = plan_activation_packet(std::span<const ActivationConsumerDesc>(&cdesc, 1),
                                                      T, T, ActivationPacketPlanOptions{false, false});
            DeviceBuffer d_apkt(ctx.device_id(), std::max<std::size_t>(aplan.packet_bytes, 256));
            ActivationPacket apkt{};
            apkt.opaque_storage = d_apkt.span();
            prepare_activation_packet(t_x, aplan, apkt, ws, exec);
            apkt.bf16_view = Tensor{};
            routed_moe(apkt, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{},
                       MoeEpilogue::Write, t_act, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            std::vector<std::uint16_t> h_ref(h_x.size()), h_act(h_x.size());
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.data(), d_ref.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_act.data(), d_act.data(), d_act.size(), cudaMemcpyDeviceToHost));
            std::vector<double> ref_d(h_ref.size());
            for (std::size_t i = 0; i < h_ref.size(); ++i) ref_d[i] = static_cast<double>(bf16_bits_to_float(h_ref[i]));
            const auto m = compare_f64_vs_bf16(ref_d, h_act);
            CHECK(m.nonfinite == 0);
            CHECK(m.cosine > 0.998);
            CHECK(m.rel_l2 < 0.06);
        }
    }

    // 2. Shared-only MXFP8 MoeTokenPacket execution must fit within exact planned workspace.
    if (common::target_capabilities().supports_moe(QType::MXFP8, QuantLayout::RowGroupScale)) {
        constexpr int E = 8, K = 8, T = 8, H = 512, I = 512;
        auto gu_bank = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, E, 2 * I, H, 921, 0.25F);
        auto dn_bank = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, E, H, I, 922, 0.25F);
        auto sh_gu   = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, 1, 2 * I, H, 923, 0.25F);
        auto sh_dn   = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, 1, H, I, 924, 0.25F);
        auto ctrl    = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 925, 0.2F);

        std::uint64_t seq = 0;
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
        for (auto& v : h_x) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 926, -0.5F, 0.5F));
        DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_out(ctx.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
        Tensor t_out = make_dev_tensor(d_out, DType::BF16, {H, T});

        MoeRoutingSpec rspec{};
        rspec.kind = MoeRoutingKind::TopKSoftmax; rspec.hidden = H; rspec.experts = E; rspec.top_k = K;
        RoutedMoeSpec mspec{};
        mspec.experts = E; mspec.top_k = K;
        mspec.ffn.hidden = H; mspec.ffn.intermediate = I;
        mspec.ffn.gate_up_qtype = QType::MXFP8; mspec.ffn.down_qtype = QType::MXFP8;
        mspec.ffn.gate_up_layout = QuantLayout::RowGroupScale; mspec.ffn.down_layout = QuantLayout::RowGroupScale;
        mspec.ffn.gate_up_policy = ActivationPolicy::AllowA8; mspec.ffn.down_policy = ActivationPolicy::AllowA8;

        SharedExpertSpec sspec{};
        sspec.kind = SharedExpertKind::Unscaled;
        sspec.ffn  = mspec.ffn;

        MoeExpertsView experts{};
        experts.bank.gate_up = gu_bank.dev_matrix_view;
        experts.bank.down    = dn_bank.dev_matrix_view;
        experts.bank.count   = static_cast<std::uint32_t>(E);
        experts.bank.memory_kind = MemoryKind::Device;
        experts.bank.device_id   = ctx.device_id();

        SharedExpertTerm sterm{};
        sterm.kind            = SharedExpertKind::Unscaled;
        sterm.weights.gate_up = sh_gu.dev_single_weight;
        sterm.weights.down    = sh_dn.dev_single_weight;

        const auto tplan = plan_moe_token_packet(rspec, mspec, T, T);
        DeviceBuffer d_prep_ws(ctx.device_id(), std::max<std::size_t>(tplan.prepare_scratch_bytes, 256));
        WorkspaceArena prep_ws(d_prep_ws.span());
        DeviceBuffer d_tpkt(ctx.device_id(), tplan.bytes_per_token * static_cast<std::size_t>(T));
        MoeTokenPacket tpkt{};
        tpkt.opaque_storage = d_tpkt.span();
        MoeRoutingInputs r_in{ctrl.dev_single_weight, Tensor{}};
        route_and_pack_tokens(t_x, rspec, r_in, tplan, tpkt, nullptr, prep_ws, exec);

        // Allocate EXACT planned bytes (no multiplier) for ExpertSubsetKind::None.
        const std::size_t exact_ws = routed_moe_workspace_capacity_bytes(
            mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer d_exact_ws(ctx.device_id(), exact_ws);
        WorkspaceArena exact_arena(d_exact_ws.span());
        ExpertSubset empty_subset{};
        empty_subset.kind = ExpertSubsetKind::None;
        CHECK_NOTHROW(routed_moe(tpkt, mspec, experts, empty_subset, sterm, MoeEpilogue::Write,
                                 t_out, exact_arena, exec));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }
}

TEST_CASE("FP8 block shared expert standalone and NVFP4 CSF32 joined regimes") {
    DeviceContext ctx(0);
    const int dev     = ctx.device_id();
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    if (!common::target_capabilities().supports_moe(QType::FP8_E4M3FN_BLOCK128X128_BF16,
                                                    QuantLayout::BlockScaleM128K128) ||
        !common::target_capabilities().supports_moe(QType::NVFP4_MUL, QuantLayout::Csf32)) {
        return;
    }

    auto run_matrix = [&](int H, int I, QType sh_qtype, MoeActivationSpec act,
                          std::initializer_list<int> token_list, bool test_allow_a4,
                          std::uint64_t seed) {
        constexpr int E = 2, K = 1, Period = 2;
        auto gu = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, 2 * I,
                                              H, seed + 1, 0.14F);
        auto dn = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, H, I,
                                              seed + 2, 0.14F);
        auto sg = DeviceSyntheticBank::create(ctx, sh_qtype, QuantLayout::BlockScaleM128K128, 1,
                                              2 * I, H, seed + 3, 0.18F);
        auto sd = DeviceSyntheticBank::create(ctx, sh_qtype, QuantLayout::BlockScaleM128K128, 1, H,
                                              I, seed + 4, 0.18F);
        MoeExpertsView experts{{gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev},
                               {}};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr, E};

        std::vector<std::uint16_t> h_x_period(static_cast<std::size_t>(Period) * H);
        std::vector<std::int32_t> h_ids_period(static_cast<std::size_t>(Period) * K);
        std::vector<float> h_wts_period(static_cast<std::size_t>(Period) * K, 0.75F);
        std::vector<float> h_coeff_period{0.8125F, 0.375F};
        for (int p = 0; p < Period; ++p) {
            h_ids_period[p] = p % E;
            for (int h = 0; h < H; ++h) {
                h_x_period[static_cast<std::size_t>(p) * H + h] = float_to_bf16_bits_rn(
                    test_util::uniform_f32(static_cast<std::uint64_t>(p) * H + h, seed + 5, -0.7F,
                                           0.7F));
            }
        }

        const SharedExpertSpec sh_unscaled{
            SharedExpertKind::Unscaled,
            {H, I, sh_qtype, sh_qtype, QuantLayout::BlockScaleM128K128,
             QuantLayout::BlockScaleM128K128, ActivationPolicy::A16Only, ActivationPolicy::A16Only,
             act}};
        const SharedExpertSpec sh_scaled{SharedExpertKind::Scaled, sh_unscaled.ffn};
        const RoutedMoeSpec rspec_a16{{H, I, QType::NVFP4_MUL, QType::NVFP4_MUL,
                                       QuantLayout::Csf32, QuantLayout::Csf32,
                                       ActivationPolicy::A16Only, ActivationPolicy::A16Only, act},
                                      E,
                                      K};
        const RoutedMoeSpec rspec_a4{{H, I, QType::NVFP4_MUL, QType::NVFP4_MUL, QuantLayout::Csf32,
                                      QuantLayout::Csf32, ActivationPolicy::AllowA4,
                                      ActivationPolicy::AllowA4, act},
                                     E,
                                     K};

        std::vector<double> ref_standalone, ref_joined_scaled;
        const HostSharedExpertRef href_unscaled{SharedExpertKind::Unscaled, &sg.host.parent,
                                                &sd.host.parent, nullptr, act};
        const HostSharedExpertRef href_scaled{SharedExpertKind::Scaled, &sg.host.parent,
                                              &sd.host.parent, h_coeff_period.data(), act};
        reference_routed_moe_f64(h_x_period.data(), Period, rspec_a16, hbank, h_ids_period.data(),
                                 h_wts_period.data(), ExpertSubsetKind::None, nullptr,
                                 href_unscaled, MoeEpilogue::Write, nullptr, nullptr, 1, Period, 0,
                                 ref_standalone);
        reference_routed_moe_f64(h_x_period.data(), Period, rspec_a16, hbank, h_ids_period.data(),
                                 h_wts_period.data(), ExpertSubsetKind::All, nullptr, href_scaled,
                                 MoeEpilogue::Write, nullptr, nullptr, 1, Period, 0,
                                 ref_joined_scaled);

        for (int T : token_list) {
            CAPTURE(H);
            CAPTURE(I);
            CAPTURE(T);
            INFO("qtype=" << static_cast<int>(sh_qtype)
                          << " act=" << static_cast<int>(act.kind));
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * H);
            std::vector<std::int32_t> hids(static_cast<std::size_t>(T) * K);
            std::vector<float> hwts(static_cast<std::size_t>(T) * K);
            std::vector<float> hcoeff(static_cast<std::size_t>(T));
            for (int t = 0; t < T; ++t) {
                const int p = t % Period;
                std::copy_n(h_x_period.begin() + static_cast<std::size_t>(p) * H, H,
                            hx.begin() + static_cast<std::size_t>(t) * H);
                hids[t]   = h_ids_period[p];
                hwts[t]   = h_wts_period[p];
                hcoeff[t] = h_coeff_period[p];
            }
            DeviceBuffer dx(dev, hx.size() * 2), dids(dev, hids.size() * 4),
                dwts(dev, hwts.size() * 4), dcoeff(dev, hcoeff.size() * 4);
            dx.copy_from_host(hx.data(), dx.size());
            dids.copy_from_host(hids.data(), dids.size());
            dwts.copy_from_host(hwts.data(), dwts.size());
            dcoeff.copy_from_host(hcoeff.data(), dcoeff.size());
            const auto tx = make_dev_tensor(dx, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(dids, DType::I32, {K, T}),
                                make_dev_tensor(dwts, DType::FP32, {K, T})};

            auto check_mode = [&](const RoutedMoeSpec& rspec, const SharedExpertSpec& sspec,
                                  ExpertSubsetKind sub_kind, const std::vector<double>& ref_p,
                                  double cos_min, double l2_max) {
                const std::size_t bytes = routed_moe_workspace_capacity_bytes(
                    rspec, sspec, sub_kind, DType::BF16, MoeEpilogue::Write, 1, T);
                test_util::CanaryDeviceBuffer arena(dev, bytes), out_buf(dev, hx.size() * 2);
                WorkspaceArena ws(arena.span());
                Tensor ty(out_buf.span(), DType::BF16, {H, T});
                test_poison::poison_u8_ff(arena.span(), stream);
                test_poison::poison_bf16_qnan(out_buf.span(), stream);
                SharedExpertTerm sterm{
                    sspec.kind,
                    {sg.dev_single_weight, sd.dev_single_weight},
                    sspec.kind == SharedExpertKind::Scaled
                        ? make_dev_tensor(dcoeff, DType::FP32, {T})
                        : Tensor{},
                    ActivationPolicy::A16Only,
                    ActivationPolicy::A16Only};
                routed_moe(tx, rspec, experts, routes, ExpertSubset{sub_kind, {}}, sterm,
                           MoeEpilogue::Write, ty, ws, exec);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(arena.verify_guards());
                CHECK(out_buf.verify_guards());
                std::vector<std::uint16_t> got(hx.size());
                CUDA_CHECK(cudaMemcpy(got.data(), ty.data, hx.size() * 2,
                                      cudaMemcpyDeviceToHost));
                std::vector<double> expected(hx.size());
                for (int t = 0; t < T; ++t) {
                    const int p = t % Period;
                    std::copy_n(ref_p.begin() + static_cast<std::size_t>(p) * H, H,
                                expected.begin() + static_cast<std::size_t>(t) * H);
                }
                const auto m = compare_f64_vs_bf16(expected, got);
                CHECK(m.nonfinite == 0);
                CHECK(m.cosine > cos_min);
                CHECK(m.rel_l2 < l2_max);
            };

            // 1. Standalone FP8_BLOCK shared expert (ExpertSubsetKind::None)
            check_mode(rspec_a16, sh_unscaled, ExpertSubsetKind::None, ref_standalone, 0.999,
                       0.02);
            // 2. Joined FP8_BLOCK shared + NVFP4 CSF32 A16Only routed (defer_shared_down for T>=2)
            check_mode(rspec_a16, sh_scaled, ExpertSubsetKind::All, ref_joined_scaled, 0.999, 0.02);
            // 3. Production NVFP4 CSF32 AllowA4 routed + FP8_BLOCK shared
            if (test_allow_a4 && (T == 1 || T == 8 || T == 16 || T == 32 || T == 64 || T == 128 ||
                                  T == 256 || T == 512)) {
                check_mode(rspec_a4, sh_scaled, ExpertSubsetKind::All, ref_joined_scaled, 0.975,
                           nvfp4_a4_l2_limit(T));
            }
        }
    };

    const std::initializer_list<int> full_tokens = {1,  2,  4,  8,   9,   16,  24,
                                                    32, 48, 64, 96, 128, 256, 512};
    run_matrix(512, 256, QType::FP8_E4M3FN_BLOCK128X128_BF16,
               MoeActivationSpec{MoeActivationKind::ClampedSwiGlu, 7.0F}, full_tokens, true, 9300);
    run_matrix(512, 256, QType::FP8_E4M3FN_BLOCK128X128_FP32,
               MoeActivationSpec{MoeActivationKind::SwiGlu}, full_tokens, false, 9400);
    // Specialized H=4096, I=1024 GLM5Next shared expert dimensions.
    run_matrix(4096, 1024, QType::FP8_E4M3FN_BLOCK128X128_BF16,
               MoeActivationSpec{MoeActivationKind::ClampedSwiGlu, 7.0F},
               {1, 2, 8, 9, 16, 24, 32, 64, 128, 256, 512}, true, 9500);
}

TEST_CASE("FP8 block shared expert DeviceValidity, residual preservation, and scaled join") {
    DeviceContext ctx(0);
    const int dev     = ctx.device_id();
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    if (!common::target_capabilities().supports_moe(QType::FP8_E4M3FN_BLOCK128X128_BF16,
                                                    QuantLayout::BlockScaleM128K128) ||
        !common::target_capabilities().supports_moe(QType::NVFP4_MUL, QuantLayout::Csf32)) {
        return;
    }

    auto run_validity_suite = [&](int H, int I, QType sh_qtype,
                                  std::initializer_list<int> token_list, std::uint64_t seed) {
        constexpr int E = 2, K = 1, Period = 4;
        const MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 7.0F};
        auto gu = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, 2 * I,
                                              H, seed + 1, 0.14F);
        auto dn = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, H, I,
                                              seed + 2, 0.14F);
        auto sg = DeviceSyntheticBank::create(ctx, sh_qtype, QuantLayout::BlockScaleM128K128, 1,
                                              2 * I, H, seed + 3, 0.18F);
        auto sd = DeviceSyntheticBank::create(ctx, sh_qtype, QuantLayout::BlockScaleM128K128, 1, H,
                                              I, seed + 4, 0.18F);
        MoeExpertsView experts{{gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev},
                               {}};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr, E};
        const RoutedMoeSpec rspec{{H, I, QType::NVFP4_MUL, QType::NVFP4_MUL, QuantLayout::Csf32,
                                   QuantLayout::Csf32, ActivationPolicy::A16Only,
                                   ActivationPolicy::A16Only, act},
                                  E,
                                  K};
        const SharedExpertSpec sspec{
            SharedExpertKind::Scaled,
            {H, I, sh_qtype, sh_qtype, QuantLayout::BlockScaleM128K128,
             QuantLayout::BlockScaleM128K128, ActivationPolicy::A16Only, ActivationPolicy::A16Only,
             act}};

        // Precompute Period=4 clean FP64 reference rows (both standalone and joined).
        std::vector<std::uint16_t> h_x_p(static_cast<std::size_t>(Period) * H);
        std::vector<std::uint16_t> h_res_p(static_cast<std::size_t>(Period) * H);
        std::vector<double> h_res_f64_p(static_cast<std::size_t>(Period) * H);
        std::vector<std::int32_t> h_ids_p(Period);
        std::vector<float> h_wts_p(Period, 0.625F);
        std::vector<float> h_coeff_p{0.875F, 0.3125F, 1.125F, 0.5F};
        for (int p = 0; p < Period; ++p) {
            h_ids_p[p] = p % E;
            for (int h = 0; h < H; ++h) {
                const std::size_t idx = static_cast<std::size_t>(p) * H + h;
                h_x_p[idx] = float_to_bf16_bits_rn(test_util::uniform_f32(idx, seed + 5, -0.7F, 0.7F));
                h_res_p[idx] =
                    float_to_bf16_bits_rn(test_util::uniform_f32(idx, seed + 6, -0.35F, 0.35F));
                h_res_f64_p[idx] = static_cast<double>(bf16_bits_to_float(h_res_p[idx]));
            }
        }
        const HostSharedExpertRef href{SharedExpertKind::Scaled, &sg.host.parent, &sd.host.parent,
                                       h_coeff_p.data(), act};
        std::vector<double> ref_none_write, ref_none_add, ref_all_write, ref_all_add;
        reference_routed_moe_f64(h_x_p.data(), Period, rspec, hbank, h_ids_p.data(), h_wts_p.data(),
                                 ExpertSubsetKind::None, nullptr, href, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, Period, 0, ref_none_write);
        reference_routed_moe_f64(h_x_p.data(), Period, rspec, hbank, h_ids_p.data(), h_wts_p.data(),
                                 ExpertSubsetKind::None, nullptr, href, MoeEpilogue::AddResidual,
                                 h_res_f64_p.data(), nullptr, 1, Period, 0, ref_none_add);
        reference_routed_moe_f64(h_x_p.data(), Period, rspec, hbank, h_ids_p.data(), h_wts_p.data(),
                                 ExpertSubsetKind::All, nullptr, href, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, Period, 0, ref_all_write);
        reference_routed_moe_f64(h_x_p.data(), Period, rspec, hbank, h_ids_p.data(), h_wts_p.data(),
                                 ExpertSubsetKind::All, nullptr, href, MoeEpilogue::AddResidual,
                                 h_res_f64_p.data(), nullptr, 1, Period, 0, ref_all_add);

        const float f32_qnan = std::bit_cast<float>(test_poison::kF32QuietNaN);

        for (int T : token_list) {
            CAPTURE(H);
            CAPTURE(I);
            CAPTURE(T);
            INFO("qtype=" << static_cast<int>(sh_qtype));
            const int stride      = (T % 2 == 0) ? 2 : 1;
            const int groups      = T / stride;
            const int offset      = 5;
            const int live_prefix = (T == 1) ? 1 : (T - 1);

            std::vector<std::int32_t> h_cols(groups, stride);
            for (int g = 0; g < groups; ++g) {
                // Make odd slots in even groups inactive, and when T>=4 make group 0 completely
                // inactive (so token 0 itself is inactive + poisoned/uninitialized!).
                if (T >= 4 && g == 0) {
                    h_cols[g] = 0;
                } else if (g % 2 == 0) {
                    h_cols[g] = (stride == 1 && T > 1) ? 0 : 1;
                }
            }
            auto is_col_valid = [&](int t, int live) -> bool {
                if (t >= live) return false;
                const int g = t / stride;
                return (t - g * stride) < h_cols[g];
            };

            std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * H,
                                          test_poison::kBf16QuietNaN);
            std::vector<std::uint16_t> hres(static_cast<std::size_t>(T) * H);
            std::vector<std::int32_t> hids(static_cast<std::size_t>(T) * K, 0);
            std::vector<float> hwts(static_cast<std::size_t>(T) * K, f32_qnan);
            std::vector<float> hcoeff(static_cast<std::size_t>(T), f32_qnan);
            for (int t = 0; t < T; ++t) {
                const int p = t % Period;
                if (is_col_valid(t, live_prefix)) {
                    std::copy_n(h_x_p.begin() + static_cast<std::size_t>(p) * H, H,
                                hx.begin() + static_cast<std::size_t>(t) * H);
                    std::copy_n(h_res_p.begin() + static_cast<std::size_t>(p) * H, H,
                                hres.begin() + static_cast<std::size_t>(t) * H);
                    hids[t]   = h_ids_p[p];
                    hwts[t]   = h_wts_p[p];
                    hcoeff[t] = h_coeff_p[p];
                } else {
                    // Distinct sentinel raw bit patterns (quiet NaN payload 0xFFFF and -0.0 0x8000)
                    // that must survive untouched on inactive rows under AddResidual.
                    for (int h = 0; h < H; ++h) {
                        hres[static_cast<std::size_t>(t) * H + h] =
                            (h == 0) ? 0xFFFFU : ((h == 1) ? 0x8000U : 0x3F3FU);
                    }
                    hids[t] = (t % 2 == 0) ? -1 : E;
                }
            }

            DeviceBuffer dx(dev, hx.size() * 2), dres(dev, hres.size() * 2),
                dids(dev, hids.size() * 4), dwts(dev, hwts.size() * 4),
                dcoeff(dev, hcoeff.size() * 4), dcols(dev, h_cols.size() * 4), dlimit(dev, 4);
            dx.copy_from_host(hx.data(), dx.size());
            dres.copy_from_host(hres.data(), dres.size());
            dids.copy_from_host(hids.data(), dids.size());
            dwts.copy_from_host(hwts.data(), dwts.size());
            dcoeff.copy_from_host(hcoeff.data(), dcoeff.size());
            dcols.copy_from_host(h_cols.data(), dcols.size());

            // Also prepare a genuinely uninitialized-inactive-row input buffer for initcheck.
            DeviceBuffer dx_uninit(dev, hx.size() * 2);
            for (int t = 0; t < T; ++t) {
                if (is_col_valid(t, live_prefix)) {
                    CUDA_CHECK(cudaMemcpy(
                        static_cast<std::byte*>(dx_uninit.data()) + static_cast<std::size_t>(t) * H * 2,
                        hx.data() + static_cast<std::size_t>(t) * H,
                        static_cast<std::size_t>(H) * 2, cudaMemcpyHostToDevice));
                }
            }

            const auto tx        = make_dev_tensor(dx, DType::BF16, {H, T});
            const auto tx_uninit = make_dev_tensor(dx_uninit, DType::BF16, {H, T});
            const auto tres      = make_dev_tensor(dres, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(dids, DType::I32, {K, T}),
                                make_dev_tensor(dwts, DType::FP32, {K, T})};
            SharedExpertTerm sterm{SharedExpertKind::Scaled,
                                   {sg.dev_single_weight, sd.dev_single_weight},
                                   make_dev_tensor(dcoeff, DType::FP32, {T}),
                                   ActivationPolicy::A16Only,
                                   ActivationPolicy::A16Only};

            for (auto sub_kind : {ExpertSubsetKind::None, ExpertSubsetKind::All}) {
                const bool is_joined = (sub_kind == ExpertSubsetKind::All);
                // Mode 0: Write, Mode 1: AddResidual out-of-place, Mode 2: AddResidual in-place
                for (int ep_mode : {0, 1, 2}) {
                    const MoeEpilogue ep =
                        (ep_mode == 0) ? MoeEpilogue::Write : MoeEpilogue::AddResidual;
                    const bool out_of_place_res = (ep_mode == 1);
                    const bool in_place_res     = (ep_mode == 2);
                    const auto& ref_p =
                        is_joined ? (ep_mode == 0 ? ref_all_write : ref_all_add)
                                  : (ep_mode == 0 ? ref_none_write : ref_none_add);

                    const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
                        rspec, sspec, sub_kind, DType::BF16, ep, 1, T);
                    test_util::CanaryDeviceBuffer arena(dev, ws_bytes), out_buf(dev, hx.size() * 2);
                    WorkspaceArena ws(arena.span());
                    Tensor ty(out_buf.span(), DType::BF16, {H, T});

                    MoeExecOptions opts{};
                    opts.validity     = {make_dev_tensor(dcols, DType::I32, {groups}), stride,
                                         make_dev_tensor(dlimit, DType::I32, {1}), offset};
                    opts.aux_residual = out_of_place_res ? &tres : nullptr;

                    // Test CUDA Graph capture + replay (live_prefix then 0) on the NaN-poisoned input,
                    // plus one eager run on dx_uninit (truly uninitialized inactive rows for initcheck).
                    const bool run_graph = (T == 2 || T == 8 || T == 16 || T == 32 || T == 64 || T == 256);
                    cudaGraph_t graph{};
                    cudaGraphExec_t replay{};
                    if (run_graph) {
                        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                        routed_moe(tx, rspec, experts, routes, ExpertSubset{sub_kind, {}}, sterm,
                                   ep, ty, ws, exec, opts);
                        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                        CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
                    }

                    auto verify_run = [&](int live, bool use_uninit, bool use_graph_replay) {
                        CAPTURE(is_joined);
                        CAPTURE(ep_mode);
                        CAPTURE(live);
                        CAPTURE(use_uninit);
                        const int limit_val = offset + live;
                        CUDA_CHECK(cudaMemcpyAsync(dlimit.data(), &limit_val, 4,
                                                   cudaMemcpyHostToDevice, stream));
                        test_poison::poison_u8_ff(arena.span(), stream);
                        if (in_place_res) {
                            CUDA_CHECK(cudaMemcpyAsync(ty.data, dres.data(), dres.size(),
                                                       cudaMemcpyDeviceToDevice, stream));
                        } else {
                            test_poison::poison_bf16_qnan(out_buf.span(), stream);
                        }
                        if (use_graph_replay) {
                            CUDA_CHECK(cudaGraphLaunch(replay, stream));
                        } else {
                            routed_moe(use_uninit ? tx_uninit : tx, rspec, experts, routes,
                                       ExpertSubset{sub_kind, {}}, sterm, ep, ty, ws, exec, opts);
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        CHECK(arena.verify_guards());
                        CHECK(out_buf.verify_guards());

                        std::vector<std::uint16_t> got(hx.size());
                        CUDA_CHECK(cudaMemcpy(got.data(), ty.data, hx.size() * 2,
                                              cudaMemcpyDeviceToHost));
                        int inactive_mismatches = 0;
                        std::vector<std::uint16_t> active_got;
                        std::vector<double> active_ref;
                        active_got.reserve(hx.size());
                        active_ref.reserve(hx.size());
                        for (int t = 0; t < T; ++t) {
                            const bool act_tok = is_col_valid(t, live);
                            const int p        = t % Period;
                            for (int h = 0; h < H; ++h) {
                                const std::size_t idx = static_cast<std::size_t>(t) * H + h;
                                if (!act_tok) {
                                    const std::uint16_t exp_bits =
                                        (ep == MoeEpilogue::AddResidual) ? hres[idx] : 0U;
                                    if (got[idx] != exp_bits) { ++inactive_mismatches; }
                                } else {
                                    active_got.push_back(got[idx]);
                                    active_ref.push_back(ref_p[static_cast<std::size_t>(p) * H + h]);
                                }
                            }
                        }
                        CHECK(inactive_mismatches == 0);
                        if (!active_ref.empty()) {
                            const auto m = compare_f64_vs_bf16(active_ref, active_got);
                            CHECK(m.nonfinite == 0);
                            CHECK(m.cosine > 0.999);
                            CHECK(m.rel_l2 < 0.02);
                        }
                    };

                    verify_run(live_prefix, false, run_graph);
                    if (run_graph) { verify_run(0, false, true); }
                    // Run genuinely uninitialized-inactive-row check for initcheck coverage.
                    if (ep_mode == 2 && is_joined) { verify_run(live_prefix, true, false); }

                    if (run_graph) {
                        CUDA_CHECK(cudaGraphExecDestroy(replay));
                        CUDA_CHECK(cudaGraphDestroy(graph));
                    }
                }
            }
        }
    };

    run_validity_suite(512, 256, QType::FP8_E4M3FN_BLOCK128X128_BF16,
                       {1, 2, 4, 8, 9, 16, 24, 32, 48, 64, 128, 256, 512}, 9600);
    run_validity_suite(512, 256, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                       {2, 8, 16, 32, 64, 256}, 9650);
    run_validity_suite(4096, 1024, QType::FP8_E4M3FN_BLOCK128X128_BF16, {2, 8, 16, 32, 64, 256},
                       9700);
}

TEST_CASE("Shared-only Write consumes FP8 row packets and masks inactive rows on replay") {
    DeviceContext ctx(0);
    const auto exec       = ctx.compute_view();
    const auto stream     = cuda_stream_of(exec);
    constexpr auto qt     = QType::FP8_E4M3FN_ROW_BF16;
    constexpr auto layout = QuantLayout::RowScale;
    constexpr auto policy = ActivationPolicy::AllowA8;
    if (!common::target_capabilities().supports_moe(qt, layout)) { return; }
    constexpr int H = 512, I = 256, T = 24, W = 6;
    auto gu = DeviceSyntheticBank::create(ctx, qt, layout, 1, 2 * I, H, 833);
    auto dn = DeviceSyntheticBank::create(ctx, qt, layout, 1, H, I, 834);
    const RoutedMoeSpec spec{{H, I, qt, qt, layout, layout, policy, policy}, 1, 1};
    const SharedExpertTerm term{SharedExpertKind::Unscaled,
                                {gu.dev_single_weight, dn.dev_single_weight},
                                {},
                                policy,
                                policy};
    const ExpertSubset subset{ExpertSubsetKind::None, {}};
    const auto bytes = routed_moe_workspace_capacity_bytes(spec, {term.kind, spec.ffn}, subset.kind,
                                                           DType::BF16, MoeEpilogue::Write, T, T);
    const ActivationConsumerDesc consumer{qt, layout, policy, H, 1.0F, 2 * I};
    const auto plan = plan_activation_packet({&consumer, 1}, T, T);
    REQUIRE(plan.packet_bytes > 0);
    DeviceBuffer storage(0, plan.packet_bytes),
        scratch(0, std::max(bytes, plan.prepare_scratch_bytes));
    DeviceBuffer dx(0, H * T * 2), dy(0, H * T * 2), valid(0, T / W * 4), limit(0, 4);
    WorkspaceArena arena(scratch.span());
    std::vector<std::uint16_t> hx(T * H), got(T * H);
    for (std::size_t i = 0; i < hx.size(); ++i) {
        hx[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 835, -0.8F, 0.8F));
    }
    dx.copy_from_host(hx.data(), dx.size());
    auto x = make_dev_tensor(dx, DType::BF16, {H, T});
    auto y = make_dev_tensor(dy, DType::BF16, {H, T});
    ActivationPacket packet{};
    packet.opaque_storage = storage.span();
    prepare_activation_packet(x, plan, packet, arena, exec);
    routed_moe(packet, spec, {}, {}, subset, term, MoeEpilogue::Write, y, arena, exec);
    ctx.synchronize();
    dy.copy_to_host(got.data(), dy.size());
    std::vector<double> ref;
    for (auto v : got) { ref.push_back(bf16_bits_to_float(v)); }
    REQUIRE(std::any_of(ref.begin(), ref.end(), [](double v) { return std::abs(v) > 0.001; }));

    const std::array<int, T / W> counts{6, 2, 0, 5};
    valid.copy_from_host(counts.data(), valid.size());
    MoeExecOptions opts{};
    opts.validity = {make_dev_tensor(valid, DType::I32, {T / W}), W,
                     make_dev_tensor(limit, DType::I32, {1}), 1};
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    routed_moe(packet, spec, {}, {}, subset, term, MoeEpilogue::Write, y, arena, exec, opts);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    for (int end : {T + 1, 4, 0, T}) {
        limit.copy_from_host(&end, sizeof(end));
        test_poison::poison_bf16_qnan(dy, stream);
        CUDA_CHECK(cudaGraphLaunch(replay, stream));
        ctx.synchronize();
        dy.copy_to_host(got.data(), dy.size());
        auto expected      = ref;
        bool inactive_zero = true;
        for (int i = 0; i < T * H; ++i) {
            const int t = i / H;
            if (t + 1 >= end || t % W >= counts[t / W]) {
                inactive_zero &= got[i] == 0;
                expected[i] = 0.0;
            }
        }
        const auto metrics = compare_f64_vs_bf16(expected, got);
        CHECK(inactive_zero);
        CHECK(metrics.nonfinite == 0);
        CHECK(metrics.rel_l2 < 0.01);
    }
    CUDA_CHECK(cudaGraphExecDestroy(replay));
    CUDA_CHECK(cudaGraphDestroy(graph));
}
