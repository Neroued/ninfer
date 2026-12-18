#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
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
    if (subset_kind == ExpertSubsetKind::BucketMask32) {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = (e % 2 == 0) ? 0x0000FFFFU : 0xFFFF0000U; }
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
                         subset_kind == ExpertSubsetKind::BucketMask32)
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
          {19, 16, ExpertSubsetKind::BucketMask32, DType::FP32},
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
                 ExpertSubsetKind::BucketMask32, MoeEpilogue::Write, DType::FP32, false, true,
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
                 {MoeActivationKind::ClampedSwiGlu, 7.0F}, ExpertSubsetKind::BucketMask32,
                 MoeEpilogue::Write, DType::FP32, false, true, false, 503);

    // 6. High-load Warp-Specialized TMA paths (avg_load = 64*2/4 = 32 >= 24)
    run_fp8_case(ctx, 256, 128, 4, 2, 128, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 7.0F, 1.0F}, ExpertSubsetKind::All,
                 MoeEpilogue::AddResidual, DType::BF16, true, false, true, 601);
    run_fp8_case(ctx, 384, 384, 4, 2, 128, QType::MXFP8, QuantLayout::RowGroupScale,
                 {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                 MoeEpilogue::Write, DType::BF16, false, false, false, 605);
    for (int tokens : {3, 129}) {
        run_fp8_case(ctx, 128, 128, 4, 1, tokens, QType::MXFP8, QuantLayout::RowGroupScale,
                     {MoeActivationKind::ClampedSwiGlu, 10.0F}, ExpertSubsetKind::All,
                     MoeEpilogue::Write, DType::BF16, true, false, tokens > 7, 607, tokens > 7);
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
