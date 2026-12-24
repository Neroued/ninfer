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
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <tuple>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

void run_nvfp4_case(DeviceContext& ctx, std::int32_t H, std::int32_t I, std::int32_t E,
                    std::int32_t K, std::int32_t T, QType qtype, QuantLayout layout,
                    MoeActivationSpec act, ExpertSubsetKind subset_kind, MoeEpilogue epilogue,
                    DType out_dtype, bool with_shared, bool with_cal, bool with_indexed_absent,
                    bool test_graph, std::uint64_t seed, bool single_expert_replay = false) {
    const std::int32_t phys_e = with_indexed_absent ? (E - 2) : E;
    auto gu_bank = DeviceSyntheticBank::create(ctx, qtype, layout, phys_e, 2 * I, H, seed + 1, 0.28F);
    auto dn_bank = DeviceSyntheticBank::create(ctx, qtype, layout, phys_e, H, I, seed + 2, 0.28F);

    std::vector<std::uint32_t> h_perm(E);
    for (std::int32_t e = 0; e < E; ++e) {
        h_perm[e] = with_indexed_absent
                        ? ((e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e)
                                        : UINT32_MAX)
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

    const QuantLayout sh_layout = (layout == QuantLayout::BatchedBlockScaleK16M128x4)
                                      ? QuantLayout::BlockScaleK16M128x4
                                      : layout;
    DeviceSyntheticBank sh_gu, sh_dn;
    if (with_shared) {
        sh_gu = DeviceSyntheticBank::create(ctx, qtype, sh_layout, 1, 2 * I, H, seed + 10, 0.25F);
        sh_dn = DeviceSyntheticBank::create(ctx, qtype, sh_layout, 1, H, I, seed + 11, 0.25F);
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
            h_ids[t * K + j] = (t * 7 + j * expert_stride) % E;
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
    std::vector<float> h_sh_coeff(T, 0.85F);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * sizeof(std::int32_t));
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * sizeof(float));
    DeviceBuffer d_mask(ctx.device_id(), h_mask.size() * sizeof(std::uint32_t));
    DeviceBuffer d_hits(ctx.device_id(), static_cast<std::size_t>(E) * sizeof(std::uint32_t));
    DeviceBuffer d_shc(ctx.device_id(), h_sh_coeff.size() * sizeof(float));
    DeviceBuffer d_out(ctx.device_id(), static_cast<std::size_t>(T) * H * dtype_size(out_dtype));
    DeviceBuffer d_per_exp_cal(ctx.device_id(), static_cast<std::size_t>(E) * sizeof(float));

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
                h_res[i]     = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 99, -0.5F, 0.5F));
                h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = test_util::uniform_f32(seq++, seed + 99, -0.5F, 0.5F);
                h_res_f64[i] = static_cast<double>(h_res[i]);
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
        }
    }

    std::vector<float> h_dn_cal(E);
    for (std::int32_t e = 0; e < E; ++e) { h_dn_cal[e] = 1.0F + 0.25F * static_cast<float>(e % 4); }
    CUDA_CHECK(cudaMemcpy(d_per_exp_cal.data(), h_dn_cal.data(), d_per_exp_cal.size(),
                          cudaMemcpyHostToDevice));

    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = qtype;
    spec.ffn.down_qtype     = qtype;
    spec.ffn.gate_up_layout = layout;
    spec.ffn.down_layout    = layout;
    spec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
    spec.ffn.down_policy    = ActivationPolicy::AllowA4;
    spec.ffn.activation     = act;

    SharedExpertSpec sh_spec{};
    SharedExpertTerm sh_term{};
    if (with_shared) {
        sh_spec.kind               = SharedExpertKind::Scaled;
        sh_spec.ffn                = spec.ffn;
        sh_spec.ffn.gate_up_layout = sh_layout;
        sh_spec.ffn.down_layout    = sh_layout;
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
    if (with_cal) {
        experts.calibration.gate_up_scalar = 1.5F;
        experts.calibration.down_scalar    = 1.25F;
        experts.calibration.down_scales    = reinterpret_cast<const float*>(d_per_exp_cal.data());
        experts.calibration.down_count     = static_cast<std::uint32_t>(E);
        if (layout == QuantLayout::Csf32) {
            experts.calibration.gate_up_scales = experts.calibration.down_scales;
            experts.calibration.gate_up_count  = experts.calibration.down_count;
        }
    }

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

    if (single_expert_replay) {
        // Only expert 0 is used, so the shared-factor representation has the same reference.
        if (with_cal) {
            experts.bank.gate_up.matrix_scale_stride = 0;
            experts.bank.down.matrix_scale_stride = 0;
            experts.calibration.gate_up_scales = experts.calibration.down_scales;
            experts.calibration.gate_up_count = experts.calibration.down_count;
        }
    }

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

        // Targets with smaller SM counts (e.g., GB10 Spark) switch from A16 to A4 at T=2.
        const bool is_a4  = (T > 1);
        const bool tiny_t = (T == 2);
        CHECK(m.nonfinite == 0);
        CHECK(m.cosine > (is_a4 ? (tiny_t ? 0.970 : 0.980) : 0.9995));
        CHECK(m.rel_l2 < (is_a4 ? nvfp4_a4_l2_limit(T) : 0.015));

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
        if (single_expert_replay) {
            replay(7);
            if (layout == QuantLayout::Csf32) {
                for (int prefix : {48, 96, 192, 513}) {
                    if (prefix < T) { replay(prefix); }
                }
            }
        }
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

TEST_CASE("NVFP4 MoE single-expert graph replay with changing active tokens") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    DeviceContext ctx(0);
    for (auto qtype : {QType::NVFP4, QType::NVFP4_MUL}) {
        run_nvfp4_case(ctx, 256, 1024, 2, 1, 32, qtype, QuantLayout::BatchedBlockScaleK16M128x4,
                       {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                       DType::BF16, false, qtype == QType::NVFP4_MUL, false, true, 901, true);
    }
    run_nvfp4_case(ctx, 1024, 512, 2, 1, 27, QType::NVFP4,
                   QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::ClampedSwiGlu, 10.F}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, false, false, false, true, 902, true);
}

TEST_CASE("NVFP4 CPU expert factors cover the selected matrices including shared scalars") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    constexpr int H = 128, I = 128, E = 2;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;
    std::vector<std::uint16_t> input(H, float_to_bf16_bits_rn(0.5F));
    std::vector<float> output(H);
    int id = 1;
    float coeff = 1.0F;
    Tensor x(input.data(), MemoryKind::Cpu, -1, DType::BF16, {H, 1});
    Tensor y(output.data(), MemoryKind::Cpu, -1, DType::FP32, {H, 1});
    ExpertRoutes routes{Tensor(&id, MemoryKind::Cpu, -1, DType::I32, {1, 1}),
                        Tensor(&coeff, MemoryKind::Cpu, -1, DType::FP32, {1, 1})};
    for (auto qtype : {QType::NVFP4, QType::NVFP4_MUL}) {
        RoutedMoeSpec spec{{H, I, qtype, qtype, layout, layout}, E, 1};
        auto gu = make_synthetic_moe_bank(qtype, layout, E, 2 * I, H, 903, 0.25F);
        auto dn = make_synthetic_moe_bank(qtype, layout, E, H, I, 904, 0.25F);
        std::vector<std::byte> storage(
            cpu_routed_moe_workspace_capacity_bytes(spec, ExpertSubsetKind::All, 1, 1));
        WorkspaceArena ws({storage.data(), storage.size(), MemoryKind::Cpu, -1});
        auto shared_gu = make_synthetic_moe_bank(qtype, layout, 1, E * 2 * I, H, 903, 0.25F);
        auto shared_dn = make_synthetic_moe_bank(qtype, layout, 1, E * H, I, 904, 0.25F);
        auto bind_shared = [](const auto& storage, const auto& bank) {
            return bind_weight_bank(storage.parent,
                                    describe_weight_bank(storage.parent.geometry, bank.bank_layout.region));
        };
        CpuMoeExpertsView experts{bind_weight_bank(gu.parent, gu.bank_layout),
                                  bind_weight_bank(dn.parent, dn.bank_layout)};
        auto run = [&]() { cpu_routed_moe(x, spec, experts, routes, {}, y, ws, {}); };
        CHECK_NOTHROW(run());
        experts.gate_up = bind_shared(shared_gu, gu);
        CHECK_NOTHROW(run());
        experts.down = bind_shared(shared_dn, dn);
        CHECK_NOTHROW(run());
    }
}

TEST_CASE("NVFP4 & NVFP4_MUL MoE (Swizzled & Csf32, Decode & Grouped MMA, All Activations)") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    DeviceContext ctx(0);

    // 1. Swizzled NVFP4 Decode (T=1, 4) & Medium Grouped (T=24) & Large Atomic (T=72)
    run_nvfp4_case(ctx, 256, 128, 8, 2, 1, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, true, false, false, false, 101);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 4, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::SwiGlu}, ExpertSubsetKind::MaskOnes,
                   MoeEpilogue::AddResidual, DType::BF16, true, true, false, true, 102);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 24, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, true, true, false, false, 103);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 72, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::GeGlu}, ExpertSubsetKind::ReplicaGated,
                   MoeEpilogue::AddResidual, DType::FP32, false, true, false, false, 104);
    // Each expert receives 24 assignments. The fifth row tile ends a partial window.
    run_nvfp4_case(ctx, 640, 128, 64, 8, 192, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::ClampedSwiGlu, 10.F}, ExpertSubsetKind::All,
                   MoeEpilogue::AddResidual, DType::BF16, false, false, false, true, 105);

    // 2. Qwen4 ETP=2 non-128-multiple I=320 (I % 64 == 0, I % 128 == 64!)
    run_nvfp4_case(ctx, 256, 320, 8, 2, 2, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, false, false, false, false, 201);
    run_nvfp4_case(ctx, 256, 320, 8, 2, 32, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, false, true, false, false, 202);

    // 3. GLM-5Next style: NVFP4_MUL + Csf32 + ClampedSwiGlu (Decode T=4 & Grouped T=32 & Atomic T=72)
    MoeActivationSpec clamped{MoeActivationKind::ClampedSwiGlu, 7.0F};
    run_nvfp4_case(ctx, 256, 128, 8, 2, 4, QType::NVFP4_MUL, QuantLayout::Csf32, clamped,
                   ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, true, false, false,
                   false, 301);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 32, QType::NVFP4_MUL, QuantLayout::Csf32, clamped,
                   ExpertSubsetKind::All, MoeEpilogue::AddResidual, DType::BF16, true, true, false,
                   true, 302);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 72, QType::NVFP4_MUL, QuantLayout::Csf32, clamped,
                   ExpertSubsetKind::MaskZeros, MoeEpilogue::Write, DType::BF16, false, true, true,
                   false, 303);

    // The fifth token raises two of four experts from two to three assignments.
    for (int tokens : {4, 5, 34}) {
        run_nvfp4_case(ctx, 1024, 1024, 4, 2, tokens, QType::NVFP4_MUL, QuantLayout::Csf32, clamped,
                       ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, true, false,
                       true, 304);
    }
    run_nvfp4_case(ctx, 256, 128, 4, 2, 2, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false,
                   false, true, 305);

    // 4. Inkling2 style: SoftcappedSwiGlu + Relu2 + Indexed absent expert in decode
    MoeActivationSpec softcap{MoeActivationKind::SoftcappedSwiGlu, 0.0F, 15.0F, 15.0F};
    run_nvfp4_case(ctx, 256, 128, 8, 2, 2, QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4,
                   softcap, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false,
                   true, false, 401);
    run_nvfp4_case(ctx, 256, 128, 8, 2, 24, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   MoeActivationSpec{MoeActivationKind::Relu2}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, false, false, false, false, 402);

    // 5. Exercise both sides of the dense threshold, including a partial
    // second tile with scalar and per-expert input calibration.
    run_nvfp4_case(ctx, 256, 128, 4, 2, 128, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::ClampedSwiGlu, 7.0F}, ExpertSubsetKind::All,
                   MoeEpilogue::AddResidual, DType::BF16, true, false, false, true, 801);
    run_nvfp4_case(ctx, 384, 256, 4, 2, 128, QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 7.0F, 1.0F}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::FP32, false, false, false, false, 802);
    run_nvfp4_case(ctx, 256, 128, 4, 2, 128, QType::NVFP4_MUL, QuantLayout::Csf32,
                   {MoeActivationKind::ClampedSwiGlu, 7.0F}, ExpertSubsetKind::All,
                   MoeEpilogue::AddResidual, DType::BF16, true, false, false, false, 803);
    for (auto layout : {QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::Csf32}) {
        run_nvfp4_case(ctx, 512, 256, 2, 2, 129, QType::NVFP4_MUL, layout,
                       {MoeActivationKind::ClampedSwiGlu, 10.F}, ExpertSubsetKind::All,
                       MoeEpilogue::Write, DType::BF16, false, true, false, true, 804);
    }

    // Two tokens reuse weight blocks with sparse and dense exception pages.
    for (const auto& [hidden, intermediate] : {std::pair{1024, 1024}, std::pair{4096, 2048}}) {
        run_nvfp4_case(ctx, hidden, intermediate, 2, 2, 2, QType::NVFP4_MUL, QuantLayout::Csf32,
                       {MoeActivationKind::ClampedSwiGlu, 10.F}, ExpertSubsetKind::All,
                       MoeEpilogue::Write, DType::BF16, false, true, false, true, 807);
    }

    // The live prefix crosses both scale-cache reuse thresholds on replay.
    run_nvfp4_case(ctx, 512, 512, 2, 1, 1025, QType::NVFP4_MUL, QuantLayout::Csf32,
                   {MoeActivationKind::ClampedSwiGlu, 10.F}, ExpertSubsetKind::All,
                   MoeEpilogue::Write, DType::BF16, false, true, false, true, 805, true);
    run_nvfp4_case(ctx, 512, 256, 4, 2, 1, QType::NVFP4_MUL, QuantLayout::Csf32,
                   clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, false,
                   false, true, 806);

    // 6. Qwen4 decode/multi-token PDL & MaxT=8 NVFP4 shared expert (H=2560, I=640 / I=320, K=10)
    run_nvfp4_case(ctx, 2560, 640, 24, 10, 1, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                   DType::BF16, true, true, false, true, 811);
    run_nvfp4_case(ctx, 2560, 640, 24, 10, 8, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::AddResidual,
                   DType::BF16, true, true, false, true, 812);
    run_nvfp4_case(ctx, 2560, 320, 24, 10, 4, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                   {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                   DType::BF16, true, false, false, false, 813);
}

TEST_CASE("NVFP4 MoE direct ActivationPacket and MoeTokenPacket consumption") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    DeviceContext ctx(0);
    constexpr std::int32_t H = 256, I = 128, E = 8, K = 2, T = 64;

    auto gu_bank = DeviceSyntheticBank::create(ctx, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                                               E, 2 * I, H, 501, 0.25F);
    auto dn_bank = DeviceSyntheticBank::create(ctx, QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4,
                                               E, H, I, 502, 0.25F);
    auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 503,
                                            0.2F);

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
    for (auto& v : h_x) {
        v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 504, -0.7F, 0.7F));
    }

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_out_ref(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_out_act(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_out_pkt(ctx.device_id(), h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_ids(ctx.device_id(), static_cast<std::size_t>(T) * K * sizeof(std::int32_t));
    DeviceBuffer d_wts(ctx.device_id(), static_cast<std::size_t>(T) * K * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));

    Tensor t_x       = make_dev_tensor(d_x, DType::BF16, {H, T});
    Tensor t_out_ref = make_dev_tensor(d_out_ref, DType::BF16, {H, T});
    Tensor t_out_act = make_dev_tensor(d_out_act, DType::BF16, {H, T});
    Tensor t_out_pkt = make_dev_tensor(d_out_pkt, DType::BF16, {H, T});
    ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                        make_dev_tensor(d_wts, DType::FP32, {K, T})};

    MoeRoutingSpec rspec{};
    rspec.kind    = MoeRoutingKind::TopKSoftmax;
    rspec.hidden  = H;
    rspec.experts = E;
    rspec.top_k   = K;

    RoutedMoeSpec mspec{};
    mspec.experts            = E;
    mspec.top_k              = K;
    mspec.ffn.hidden         = H;
    mspec.ffn.intermediate   = I;
    mspec.ffn.gate_up_qtype  = QType::NVFP4;
    mspec.ffn.down_qtype     = QType::NVFP4;
    mspec.ffn.gate_up_layout = QuantLayout::BatchedBlockScaleK16M128x4;
    mspec.ffn.down_layout    = QuantLayout::BatchedBlockScaleK16M128x4;
    mspec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
    mspec.ffn.down_policy    = ActivationPolicy::AllowA4;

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
    routed_moe(t_x, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{}, MoeEpilogue::Write,
               t_out_ref, ws, exec);

    // Path A: ActivationPacket (NVFP4 RowMajor, NO bf16_view!)
    ActivationConsumerDesc cdesc{QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                 ActivationPolicy::AllowA4, H, 1.0F, 2 * I};
    const auto aplan = plan_activation_packet(std::span<const ActivationConsumerDesc>(&cdesc, 1), T,
                                              T, ActivationPacketPlanOptions{false, false});
    DeviceBuffer d_apkt(ctx.device_id(), std::max<std::size_t>(aplan.packet_bytes, 256));
    ActivationPacket apkt{};
    apkt.opaque_storage = d_apkt.span();
    prepare_activation_packet(t_x, aplan, apkt, ws, exec);
    apkt.bf16_view = Tensor{}; // prove direct NVFP4 packet consumption without BF16!
    routed_moe(apkt, mspec, experts, routes, ExpertSubset{}, SharedExpertTerm{}, MoeEpilogue::Write,
               t_out_act, ws, exec);

    // Path B: MoeTokenPacket (route_and_pack_tokens -> routed_moe(packet))
    DeviceBuffer d_tpkt(ctx.device_id(), tplan.bytes_per_token * static_cast<std::size_t>(T));
    MoeTokenPacket tpkt{};
    tpkt.opaque_storage = d_tpkt.span();
    route_and_pack_tokens(t_x, rspec, r_in, tplan, tpkt, nullptr, ws, exec);
    routed_moe(tpkt, mspec, experts, ExpertSubset{}, SharedExpertTerm{}, MoeEpilogue::Write,
               t_out_pkt, ws, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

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
    CHECK(ma.rel_l2 < 1e-4);
    CHECK(mp.nonfinite == 0);
    CHECK(mp.rel_l2 < 1e-4);

    {
        DeviceBuffer table(ctx.device_id(), E * sizeof(float));
        const std::vector<float> scales(E, 512.0F);
        CUDA_CHECK(cudaMemcpy(table.data(), scales.data(), table.size(), cudaMemcpyHostToDevice));
        const auto* ptr = reinterpret_cast<const float*>(table.data());
        const MoeExpertsView per_expert{experts.bank, {.gate_up_scales = ptr, .gate_up_count = E}};
        CHECK_THROWS_AS(routed_moe(tpkt, mspec, per_expert, {}, {}, MoeEpilogue::Write,
                                   t_out_pkt, ws, exec), std::invalid_argument);
        CHECK_THROWS_AS(routed_moe(apkt, mspec, per_expert, routes, {}, {}, MoeEpilogue::Write,
                                   t_out_act, ws, exec), std::invalid_argument);

        for (auto [format, layout] : {
                 std::pair{QType::MXFP8, QuantLayout::RowGroupScale},
                 std::pair{QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
                 std::pair{QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64}}) {
            auto gu = DeviceSyntheticBank::create(ctx, format, layout, E, 2 * I, H, 690);
            auto dn = DeviceSyntheticBank::create(ctx, format, layout, E, H, I, 691);
            const RoutedMoeSpec fp8{{H, I, format, format, layout, layout, ActivationPolicy::AllowA8,
                                     ActivationPolicy::AllowA8}, E, K};
            for (auto cal : {ExpertActivationCalibration{.gate_up_scales = ptr, .gate_up_count = E},
                             ExpertActivationCalibration{.down_scalar = 2.0F}}) {
                const MoeExpertsView invalid{
                    {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, ctx.device_id()}, cal};
                CHECK_THROWS_AS(routed_moe(t_x, fp8, invalid, routes, {}, {}, MoeEpilogue::Write,
                                           t_out_act, ws, exec), std::invalid_argument);
            }
        }
    }

    // P0 regression: MoeTokenPacket with non-unit calibration.gate_up_scalar + SharedExpert using EXACT workspace.
    {
        auto cal_experts                       = experts;
        cal_experts.calibration.gate_up_scalar = 2.5F;
        auto d_sgu = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1,
                                                 2 * I, H, 7711, 0.25F);
        auto d_sdn = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1,
                                                 H, I, 7712, 0.25F);
        SharedExpertSpec sh_spec{};
        sh_spec.kind             = SharedExpertKind::Unscaled;
        sh_spec.ffn.hidden       = H;
        sh_spec.ffn.intermediate = I;
        sh_spec.ffn.activation   = mspec.ffn.activation;
        SharedExpertTerm sh_term{SharedExpertKind::Unscaled,
                                 {d_sgu.dev_single_weight, d_sdn.dev_single_weight},
                                 Tensor{}};

        const std::size_t exact_ws = routed_moe_workspace_capacity_bytes(
            mspec, sh_spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1, T);
        DeviceBuffer d_exact_ws(ctx.device_id(), exact_ws);
        WorkspaceArena exact_arena(d_exact_ws.span());

        DeviceBuffer d_ref_cal(ctx.device_id(), h_x.size() * 2);
        DeviceBuffer d_pkt_cal(ctx.device_id(), h_x.size() * 2);
        Tensor t_ref_cal = make_dev_tensor(d_ref_cal, DType::BF16, {H, T});
        Tensor t_pkt_cal = make_dev_tensor(d_pkt_cal, DType::BF16, {H, T});

        // (a) Without shared expert: MoeTokenPacket with gate_up_scalar=2.5 must match unit-packed ref bit-tightly!
        routed_moe(tpkt, mspec, cal_experts, ExpertSubset{}, SharedExpertTerm{}, MoeEpilogue::Write,
                   t_pkt_cal, exact_arena, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<std::uint16_t> h_pc(h_x.size());
        CUDA_CHECK(cudaMemcpy(h_pc.data(), d_pkt_cal.data(), d_pkt_cal.size(), cudaMemcpyDeviceToHost));
        const auto mp_cal = compare_f64_vs_bf16(ref_d, h_pc);
        CHECK(mp_cal.nonfinite == 0);
        CHECK(mp_cal.rel_l2 < 1e-4);

        // (b) With BF16 SharedExpert + non-unit calibration + EXACT workspace (tests simultaneous BF16+A4 staging).
        routed_moe(t_x, mspec, cal_experts, routes, ExpertSubset{}, sh_term, MoeEpilogue::Write,
                   t_ref_cal, exact_arena, exec);
        routed_moe(tpkt, mspec, cal_experts, ExpertSubset{}, sh_term, MoeEpilogue::Write,
                   t_pkt_cal, exact_arena, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> h_rc(h_x.size());
        CUDA_CHECK(cudaMemcpy(h_rc.data(), d_ref_cal.data(), d_ref_cal.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pc.data(), d_pkt_cal.data(), d_pkt_cal.size(), cudaMemcpyDeviceToHost));
        std::vector<double> rc_d(h_rc.size());
        for (std::size_t i = 0; i < h_rc.size(); ++i) {
            rc_d[i] = static_cast<double>(bf16_bits_to_float(h_rc[i]));
        }
        const auto mcal = compare_f64_vs_bf16(rc_d, h_pc);
        CHECK(mcal.nonfinite == 0);
        CHECK(mcal.cosine > 0.980);
        CHECK(mcal.rel_l2 < 0.20);
    }

    // A16 down requires the FP32 intermediate even when gate-up permits A4.
    for (auto gate_policy : {ActivationPolicy::A16Only, ActivationPolicy::AllowA4}) {
        constexpr std::int32_t T40  = 40;
        RoutedMoeSpec a16_spec      = mspec;
        a16_spec.ffn.gate_up_policy = gate_policy;
        a16_spec.ffn.down_policy    = ActivationPolicy::A16Only;

        const std::size_t exact_ws = routed_moe_workspace_capacity_bytes(
            a16_spec, SharedExpertSpec{}, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1,
            T40);
        DeviceBuffer d_ws40(ctx.device_id(), exact_ws);
        WorkspaceArena arena40(d_ws40.span());

        std::uint64_t s40 = 0;
        std::vector<std::uint16_t> hx40(static_cast<std::size_t>(H) * T40);
        for (auto& v : hx40) {
            v = float_to_bf16_bits_rn(test_util::uniform_f32(s40++, 7721, -0.7F, 0.7F));
        }
        std::vector<std::int32_t> hids40(static_cast<std::size_t>(K) * T40);
        std::vector<float> hwts40(static_cast<std::size_t>(K) * T40);
        for (std::int32_t t = 0; t < T40; ++t) {
            for (std::int32_t j = 0; j < K; ++j) {
                hids40[static_cast<std::size_t>(t) * K + j] = (t * 3 + j * 2) % E;
                hwts40[static_cast<std::size_t>(t) * K + j] = (j == 0) ? 0.6F : 0.4F;
            }
        }
        DeviceBuffer dx40(ctx.device_id(), hx40.size() * 2);
        DeviceBuffer did40(ctx.device_id(), hids40.size() * 4);
        DeviceBuffer dwt40(ctx.device_id(), hwts40.size() * 4);
        DeviceBuffer dout40(ctx.device_id(), hx40.size() * 2);
        CUDA_CHECK(cudaMemcpy(dx40.data(), hx40.data(), dx40.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(did40.data(), hids40.data(), did40.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwt40.data(), hwts40.data(), dwt40.size(), cudaMemcpyHostToDevice));

        Tensor tx40   = make_dev_tensor(dx40, DType::BF16, {H, T40});
        Tensor tout40 = make_dev_tensor(dout40, DType::BF16, {H, T40});
        ExpertRoutes rt40{make_dev_tensor(did40, DType::I32, {K, T40}),
                          make_dev_tensor(dwt40, DType::FP32, {K, T40})};
        routed_moe(tx40, a16_spec, experts, rt40, ExpertSubset{}, SharedExpertTerm{},
                   MoeEpilogue::Write, tout40, arena40, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> got40(hx40.size());
        CUDA_CHECK(cudaMemcpy(got40.data(), dout40.data(), dout40.size(), cudaMemcpyDeviceToHost));
        std::vector<double> ref40;
        HostMoeBankRef hbank{&gu_bank.host.parent, &dn_bank.host.parent, nullptr,
                             static_cast<std::uint32_t>(E)};
        reference_routed_moe_f64(hx40.data(), T40, a16_spec, hbank, hids40.data(), hwts40.data(),
                                 ExpertSubsetKind::All, nullptr, HostSharedExpertRef{},
                                 MoeEpilogue::Write, nullptr, nullptr, 1,
                                 static_cast<std::uint32_t>(T40), 0U, ref40, nullptr);
        const auto m40 = compare_f64_vs_bf16(ref40, got40);
        CHECK(m40.nonfinite == 0);
        CHECK(m40.cosine > 0.9995);
        CHECK(m40.rel_l2 < 0.015);
    }

    // Device-only gate_up_scales array (gate_up_scalar == 0) must drive both inline input
    // quantization and grouped/TMA MMA unscaling without E4M3 underflow on small activations.
    for (auto qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        CAPTURE(qt);
        constexpr std::int32_t T_cal = 64;
        auto gu_dev_bank = DeviceSyntheticBank::create(
            ctx, qt, QuantLayout::BatchedBlockScaleK16M128x4, E, 2 * I, H, 8801, 0.25F);
        auto dn_dev_bank = DeviceSyntheticBank::create(
            ctx, qt, QuantLayout::BatchedBlockScaleK16M128x4, E, H, I, 8802, 0.25F);

        std::uint64_t s_cal = 0;
        std::vector<std::uint16_t> hx_small(static_cast<std::size_t>(H) * T_cal);
        for (auto& v : hx_small) {
            // Magnitude ~2e-3: with divisor 1.0 -> max_abs/6 ~= 3.3e-4 < E4M3 min subnormal (2^-9),
            // rounding to ZERO unless device gate_up_scales (~512.0F) is actually applied!
            v = float_to_bf16_bits_rn(test_util::uniform_f32(s_cal++, 8803, -2.5e-3F, 2.5e-3F));
        }
        std::vector<std::int32_t> hids_c(static_cast<std::size_t>(K) * T_cal);
        std::vector<float> hwts_c(static_cast<std::size_t>(K) * T_cal);
        for (std::int32_t t = 0; t < T_cal; ++t) {
            for (std::int32_t j = 0; j < K; ++j) {
                hids_c[static_cast<std::size_t>(t) * K + j] = (t * 3 + j) % E;
                hwts_c[static_cast<std::size_t>(t) * K + j] = (j == 0) ? 0.65F : 0.35F;
            }
        }
        std::vector<float> h_gu_cal(E, 512.0F);
        std::vector<float> h_dn_cal(E);
        for (std::int32_t e = 0; e < E; ++e) {
            // SwiGLU(gate, up) scales quadratically (~5e-5 for x ~ 2.5e-3), so calibrate down accordingly.
            h_dn_cal[e] = 8192.0F + 1024.0F * static_cast<float>(e);
        }

        DeviceBuffer dx_c(ctx.device_id(), hx_small.size() * 2);
        DeviceBuffer did_c(ctx.device_id(), hids_c.size() * 4);
        DeviceBuffer dwt_c(ctx.device_id(), hwts_c.size() * 4);
        DeviceBuffer dgu_c(ctx.device_id(), h_gu_cal.size() * 4);
        DeviceBuffer ddn_c(ctx.device_id(), h_dn_cal.size() * 4);
        DeviceBuffer dout_c(ctx.device_id(), hx_small.size() * 2);
        CUDA_CHECK(cudaMemcpy(dx_c.data(), hx_small.data(), dx_c.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(did_c.data(), hids_c.data(), did_c.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwt_c.data(), hwts_c.data(), dwt_c.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dgu_c.data(), h_gu_cal.data(), dgu_c.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddn_c.data(), h_dn_cal.data(), ddn_c.size(), cudaMemcpyHostToDevice));

        RoutedMoeSpec cal_spec      = mspec;
        cal_spec.ffn.gate_up_qtype  = qt;
        cal_spec.ffn.down_qtype     = qt;
        cal_spec.ffn.gate_up_policy = ActivationPolicy::AllowA4;
        cal_spec.ffn.down_policy    = ActivationPolicy::AllowA4;

        MoeExpertsView cal_exp{};
        cal_exp.bank.gate_up                = gu_dev_bank.dev_matrix_view;
        cal_exp.bank.down                   = dn_dev_bank.dev_matrix_view;
        cal_exp.bank.count                  = static_cast<std::uint32_t>(E);
        cal_exp.bank.memory_kind            = MemoryKind::Device;
        cal_exp.bank.device_id              = ctx.device_id();
        cal_exp.calibration.gate_up_scalar  = 0.0F;
        cal_exp.calibration.down_scalar     = 0.0F;
        cal_exp.calibration.gate_up_scales  = reinterpret_cast<const float*>(dgu_c.data());
        cal_exp.calibration.gate_up_count   = static_cast<std::uint32_t>(E);
        cal_exp.calibration.down_scales     = reinterpret_cast<const float*>(ddn_c.data());
        cal_exp.calibration.down_count      = static_cast<std::uint32_t>(E);

        const std::size_t ws_c = routed_moe_workspace_capacity_bytes(
            cal_spec, SharedExpertSpec{}, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1,
            T_cal);
        DeviceBuffer dws_c(ctx.device_id(), ws_c);
        WorkspaceArena arena_c(dws_c.span());

        Tensor tx_c   = make_dev_tensor(dx_c, DType::BF16, {H, T_cal});
        Tensor tout_c = make_dev_tensor(dout_c, DType::BF16, {H, T_cal});
        ExpertRoutes rt_c{make_dev_tensor(did_c, DType::I32, {K, T_cal}),
                          make_dev_tensor(dwt_c, DType::FP32, {K, T_cal})};
        routed_moe(tx_c, cal_spec, cal_exp, rt_c, ExpertSubset{}, SharedExpertTerm{},
                   MoeEpilogue::Write, tout_c, arena_c, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> got_c(hx_small.size());
        CUDA_CHECK(cudaMemcpy(got_c.data(), dout_c.data(), dout_c.size(), cudaMemcpyDeviceToHost));
        std::vector<double> ref_c;
        HostMoeBankRef hbank_c{&gu_dev_bank.host.parent, &dn_dev_bank.host.parent, nullptr,
                               static_cast<std::uint32_t>(E)};
        reference_routed_moe_f64(hx_small.data(), T_cal, cal_spec, hbank_c, hids_c.data(),
                                 hwts_c.data(), ExpertSubsetKind::All, nullptr,
                                 HostSharedExpertRef{}, MoeEpilogue::Write, nullptr, nullptr, 1,
                                 static_cast<std::uint32_t>(T_cal), 0U, ref_c, nullptr);
        const auto mc = compare_f64_vs_bf16(ref_c, got_c);
        CHECK(mc.nonfinite == 0);
        CHECK(mc.cosine > 0.980);
        CHECK(mc.rel_l2 < 0.20);
    }
}

namespace {

// Each group has 16 identical nonnegative entries. Select the nearest
// representable values from the two codebooks, breaking ties to even.
double represented_uniform_group(double x, double divisor) {
    auto nearest = [](double value, int last, auto decode) {
        int best = 0;
        for (int code = 1; code <= last; ++code) {
            const double error = std::abs(value - decode(code));
            const double prev = std::abs(value - decode(best));
            if (error < prev || (error == prev && code % 2 == 0)) { best = code; }
        }
        return static_cast<double>(decode(best));
    };
    const double scale = nearest(x * divisor / 6.0, 126, fp8_e4m3fn_to_float);
    if (scale == 0.0) { return 0.0; }
    return nearest(x * divisor / scale, 7, fp4_e2m1_to_float) * scale / divisor;
}

void check_calibrated_moe(DeviceContext& ctx, QType qt, int tokens) {
    CAPTURE(qt);
    CAPTURE(tokens);
    constexpr int H = 128, I = 128, E = 8, K = 2;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;
    const bool mul = qt == QType::NVFP4_MUL;
    auto exec = ctx.compute_view();
    const auto device = ctx.device_id();
    const auto stream = cuda_stream_of(exec);
    const RoutedMoeSpec spec{{H, I, qt, qt, layout, layout, ActivationPolicy::AllowA4,
                              ActivationPolicy::AllowA4, {MoeActivationKind::Relu2}}, E, K};

    // All represented matrix entries are +1 before the per-physical-slot
    // matrix factors. This gives a closed form for every output channel.
    auto gu = DeviceSyntheticBank::create(ctx, qt, layout, E, 2 * I, H, 1021);
    auto dn = DeviceSyntheticBank::create(ctx, qt, layout, E, H, I, 1022);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    for (auto* bank : {&gu, &dn}) {
        const auto& view = bank->dev_matrix_view;
        CUDA_CHECK(cudaMemsetAsync(bank->dev_buf.data(), 0x22, E * view.code_stride, stream));
        CUDA_CHECK(cudaMemsetAsync(bank->dev_buf.data() + bank->host.parent.geometry.scale_offset,
                                   0x38, E * view.scale_stride, stream));
    }
    std::vector<std::uint32_t> slots{7, 6, 5, 4, 3, 2, 1, 0};
    std::vector<float> gate_w{1, 1, 1, 1, 1, 2, 0.5F, 1};
    std::vector<float> down_w{1, 1, 1, 1, 1, 4, 2, 0.5F};
    std::vector<float> gate_div{1, 512, 8, 128, 32, 64, 256, 16};
    std::vector<float> down_div{1, 0x1p18F, 0x1p20F, 0x1p16F, 1, 1, 1, 1};
    std::vector<std::uint16_t> input(tokens * H);
    std::vector<int> ids(tokens * K);
    std::vector<float> weights(tokens * K), result(tokens * H);
    DeviceBuffer dx(device, input.size() * 2), dy(device, result.size() * 4);
    DeviceBuffer did(device, ids.size() * 4), dwt(device, weights.size() * 4);
    DeviceBuffer dslots(device, E * 4), dgu(device, E * 4), ddn(device, E * 4);
    const auto upload = [stream](DeviceBuffer& d, const auto& v) {
        CUDA_CHECK(cudaMemcpyAsync(d.data(), v.data(), d.size(), cudaMemcpyHostToDevice, stream));
    };
    gu.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(dslots.data());
    dn.dev_matrix_view.expert_indices = gu.dev_matrix_view.expert_indices;
    const MoeExpertsView experts{
        {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, device},
        {reinterpret_cast<const float*>(dgu.data()), reinterpret_cast<const float*>(ddn.data()),
         E, E, 16.0F, 8.0F}};
    auto x = make_dev_tensor(dx, DType::BF16, {H, tokens});
    auto y = make_dev_tensor(dy, DType::FP32, {H, tokens});
    const ExpertRoutes routes{make_dev_tensor(did, DType::I32, {K, tokens}),
                              make_dev_tensor(dwt, DType::FP32, {K, tokens})};
    DeviceBuffer scratch(device, routed_moe_workspace_capacity_bytes(
        spec, {}, ExpertSubsetKind::All, DType::FP32, MoeEpilogue::Write, tokens, tokens));
    WorkspaceArena ws(scratch.span());

    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    routed_moe(x, spec, experts, routes, {}, {}, MoeEpilogue::Write, y, ws, exec);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));

    for (int pass = 0; pass < 4; ++pass) {
        CAPTURE(pass);
        // Change only a non-leading divisor, then change routes and slots.
        if (pass == 1) { gate_div[2] = 64; }
        if (pass == 2) { std::swap(slots[1], slots[2]); }
        const bool extreme = pass == 3;
        if (extreme) {
            // The FP32 down divisor product or multiplier ratio overflows.
            // For MUL even the unweighted result overflows before routing.
            std::fill(gate_w.begin(), gate_w.end(), 1.0F);
            std::fill(down_w.begin(), down_w.end(), 0x1p64F);
            std::fill(gate_div.begin(), gate_div.end(), mul ? 0x1p-12F : 0x1p27F);
            std::fill(down_div.begin(), down_div.end(), mul ? 0x1p-64F : 0x1p64F);
        }
        for (int t = 0; t < tokens; ++t) {
            const float value = extreme ? (mul ? 0x1p12F : 0x1p-27F) : (1 + t % 3) * 0x1p-13F;
            std::fill_n(input.begin() + t * H, H, float_to_bf16_bits_rn(value));
            ids[t * K] = pass < 2 ? 0 : 3;
            ids[t * K + 1] = 1 + ((t + (pass >= 2)) % 2);
            weights[t * K] = extreme ? 0.0625F : 0.25F;
            weights[t * K + 1] = extreme ? 0.125F : 0.75F;
        }
        upload(dx, input);
        upload(did, ids);
        upload(dwt, weights);
        upload(dgu, gate_div);
        upload(ddn, down_div);
        upload(dslots, slots);
        upload(gu.dev_matrix_scales, gate_w);
        upload(dn.dev_matrix_scales, down_w);

        auto verify = [&] {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(result.data(), dy.data(), dy.size(), cudaMemcpyDeviceToHost));
            for (int t = 0; t < tokens; ++t) {
                CAPTURE(t);
                double expected = 0;
                for (int j = 0; j < K; ++j) {
                    const auto e = ids[t * K + j];
                    const auto slot = slots[e];
                    const auto factor = [mul](double w) { return mul ? w : 1.0 / w; };
                    const double q = represented_uniform_group(bf16_bits_to_float(input[t * H]), gate_div[e]);
                    const double gate = H * q * factor(gate_w[slot]);
                    const double mid = represented_uniform_group(gate * gate * gate, down_div[e]);
                    expected += weights[t * K + j] * I * mid * factor(down_w[slot]);
                }
                if (extreme) { REQUIRE(expected > 0.0); }
                for (int h = 0; h < H; ++h) {
                    const double actual = result[t * H + h];
                    REQUIRE(std::isfinite(actual));
                    REQUIRE(std::abs(actual - expected) <= std::abs(expected) * 1e-5);
                }
            }
        };
        CUDA_CHECK(cudaGraphLaunch(replay, stream));
        verify();

        if (pass == 1 && !mul) {
            // Unit-divisor packing erases these inputs. The BF16 fallback
            // must recover them for expert-specific quantization.
            const ActivationConsumerDesc desc{qt, QuantLayout::BlockScaleK16M128x4,
                                                ActivationPolicy::AllowA4, H, 1.0F, 2 * I};
            const auto plan = plan_activation_packet({&desc, 1}, tokens, tokens);
            REQUIRE(plan.packet_bytes > 0);
            DeviceBuffer packed(device, plan.packet_bytes);
            ActivationPacket packet{};
            packet.opaque_storage = packed.span();
            prepare_activation_packet(x, plan, packet, ws, exec);
            packet.bf16_view = x;
            routed_moe(packet, spec, experts, routes, {}, {}, MoeEpilogue::Write, y, ws, exec);
            verify();
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(replay));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

} // namespace

TEST_CASE("NVFP4 logical calibration and extreme rescaling across grouped and TMA routes") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    DeviceContext ctx(0);
    for (auto qt : {QType::NVFP4, QType::NVFP4_MUL}) {
        for (int tokens : {8, 64}) { check_calibrated_moe(ctx, qt, tokens); }
    }
}

TEST_CASE("NVFP4 fused_moe CUDA Graph replay matches eager without PDL workspace aliasing") {
    if (!common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    DeviceContext ctx(0);
    auto exec             = ctx.compute_view();
    const int dev         = ctx.device_id();
    const auto stream     = cuda_stream_of(exec);
    constexpr int H       = 2048;
    constexpr int I       = 512;
    constexpr int E       = 256;
    constexpr int K       = 8;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;

    auto gu_bank = DeviceSyntheticBank::create(ctx, QType::NVFP4, layout, E, 2 * I, H, 7101, 0.22F);
    auto dn_bank = DeviceSyntheticBank::create(ctx, QType::NVFP4, layout, E, H, I, 7102, 0.22F);
    auto sh_gu   = DeviceSyntheticBank::create(ctx, QType::FP8_E4M3FN_ROW_BF16,
                                               QuantLayout::RowScale, 1, 2 * I, H, 7103, 0.20F);
    auto sh_dn   = DeviceSyntheticBank::create(ctx, QType::FP8_E4M3FN_ROW_BF16,
                                               QuantLayout::RowScale, 1, H, I, 7104, 0.20F);

    // Control matrix [H, E + 1] in BF16 (last row = shared expert sigmoid gate).
    auto ctrl_bank =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E + 1, H, 7105, 0.35F);
    std::uint64_t seq = 0;

    FusedMoeSpec fspec{};
    fspec.routing = {H, E, K, MoeRoutingKind::TopKSoftmax, true, true};
    fspec.routed  = {{H, I, QType::NVFP4, QType::NVFP4, layout, layout, ActivationPolicy::AllowA4,
                      ActivationPolicy::AllowA4},
                     E,
                     K};
    fspec.shared  = {SharedExpertKind::Scaled,
                     {H, I, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_BF16,
                      QuantLayout::RowScale, QuantLayout::RowScale, ActivationPolicy::AllowA8,
                      ActivationPolicy::AllowA8}};
    const FusedMoeWeights fweights{
        MoeRoutingInputs{ctrl_bank.dev_single_weight, {}},
        MoeExpertsView{
            {gu_bank.dev_matrix_view, dn_bank.dev_matrix_view, static_cast<std::uint32_t>(E),
             MemoryKind::Device, dev},
            {}},
        SharedExpertWeights{sh_gu.dev_single_weight, sh_dn.dev_single_weight}};

    for (int T : {8, 16, 24, 32, 48}) {
        CAPTURE(T);
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
        for (auto& v : h_x) {
            v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 7200 + T, -0.8F, 0.8F));
        }
        DeviceBuffer d_x(dev, h_x.size() * sizeof(std::uint16_t));
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        auto t_x = make_dev_tensor(d_x, DType::BF16, {H, T});

        constexpr int kSteps = 12;
        DeviceBuffer d_ref(dev, static_cast<std::size_t>(T) * H * sizeof(std::uint16_t));
        DeviceBuffer d_out(dev, static_cast<std::size_t>(kSteps) * T * H * sizeof(std::uint16_t));
        auto t_ref = make_dev_tensor(d_ref, DType::BF16, {H, T});

        const std::size_t ws_bytes = fused_moe_workspace_capacity_bytes(
            fspec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer d_ws(dev, ws_bytes);
        WorkspaceArena ws(d_ws.span());

        // Eager reference (single step on same input).
        fused_moe(t_x, fspec, fweights, {}, MoeEpilogue::Write, t_ref, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint16_t> h_ref(static_cast<std::size_t>(T) * H);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.data(), d_ref.size(), cudaMemcpyDeviceToHost));
        std::vector<double> ref_f64(h_ref.size());
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            ref_f64[i] = static_cast<double>(bf16_bits_to_float(h_ref[i]));
            REQUIRE(std::isfinite(ref_f64[i]));
        }

        // Capture kSteps consecutive fused_moe calls sharing one WorkspaceArena (mirrors multi-layer decode/verify).
        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        for (int step = 0; step < kSteps; ++step) {
            const std::size_t byte_off =
                static_cast<std::size_t>(step) * T * H * sizeof(std::uint16_t);
            Tensor t_step(d_out.span().subspan(byte_off, static_cast<std::size_t>(T) * H * 2U),
                          DType::BF16, {H, T});
            fused_moe(t_x, fspec, fweights, {}, MoeEpilogue::Write, t_step, ws, exec);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        std::vector<std::uint16_t> h_got(static_cast<std::size_t>(kSteps) * T * H);
        for (int rep = 0; rep < 6; ++rep) {
            CAPTURE(rep);
            CUDA_CHECK(cudaMemsetAsync(d_out.data(), 0, d_out.size(), stream));
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
            for (int step = 0; step < kSteps; ++step) {
                CAPTURE(step);
                for (int t = 0; t < T; ++t) {
                    CAPTURE(t);
                    std::vector<double> tok_ref(ref_f64.begin() + static_cast<std::ptrdiff_t>(t) * H,
                                                ref_f64.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                    std::vector<std::uint16_t> tok_got(
                        h_got.begin() + static_cast<std::ptrdiff_t>(step * T + t) * H,
                        h_got.begin() + static_cast<std::ptrdiff_t>(step * T + t + 1) * H);
                    const auto m = compare_f64_vs_bf16(tok_ref, tok_got);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine > 0.999);
                    CHECK(m.rel_l2 < 0.02);
                    if (m.nonfinite > 0 || m.cosine <= 0.999 || m.rel_l2 >= 0.02) { break; }
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

TEST_CASE("MoE poisoned validity and route domain - nvfp4") {
    DeviceContext ctx(0);
    for (auto layout : {QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::Csf32}) {
        const auto q = layout == QuantLayout::Csf32 ? QType::NVFP4_MUL : QType::NVFP4;
        if (!common::target_capabilities().supports_moe(q, layout)) {
            MESSAGE("Unsupported MoE NVFP4 format " << static_cast<int>(q));
            continue;
        }
        MoeFfnSpec ffn{128, 128, q, q, layout, layout, ActivationPolicy::AllowA4,
                       ActivationPolicy::AllowA4};
        auto shared = ffn;
        if (layout != QuantLayout::Csf32) {
            shared.gate_up_layout = shared.down_layout = QuantLayout::BlockScaleK16M128x4;
        }
        for (int t : {2, 4, 28, 128}) { check_poisoned_routes(ctx, ffn, shared, t, t - 1); }
        if (layout == QuantLayout::Csf32) { continue; }
        // At the same small batch, a logical calibration table requires
        // assignment-wise A4 quantization even when A16 decode is available.
        const float divisors[] = {1.0F, 1.25F, 1.5F, 2.0F};
        DeviceBuffer table(ctx.device_id(), sizeof(divisors));
        CUDA_CHECK(cudaMemcpy(table.data(), divisors, table.size(), cudaMemcpyHostToDevice));
        check_poisoned_routes(ctx, ffn, shared, 2, 1,
                              {.gate_up_scales = reinterpret_cast<const float*>(table.data()),
                               .gate_up_count = 4});
        ffn.hidden = 512;
        const MoeFfnSpec row{512, 128, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_BF16,
                             QuantLayout::RowScale, QuantLayout::RowScale,
                             ActivationPolicy::AllowA8, ActivationPolicy::AllowA8};
        check_poisoned_routes(ctx, ffn, row, 260, 35);
    }
}

namespace {
void check_grouped_a16(DeviceContext& ctx, int H, int I, int T, QuantLayout layout, bool fused,
                       std::initializer_list<int> hot_counts) {
    CAPTURE(H);
    CAPTURE(T);
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int dev     = ctx.device_id();
    constexpr int K = 2, E = 4, period = 6;
    constexpr auto q = QType::NVFP4_MUL;
    constexpr MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.F};
    auto ctrl =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 9100);
    std::vector<std::uint16_t> diagonal(E * H);
    for (int e = 0; e < E; ++e) diagonal[e * (H + 1)] = float_to_bf16_bits_rn(1.F);
    ctrl.dev_buf.copy_from_host(diagonal.data(), diagonal.size() * 2);
    DeviceBuffer bias(dev, E * sizeof(float));
    const std::array<float, E> zeros{};
    bias.copy_from_host(zeros.data(), bias.size());
    constexpr auto sh_type   = QType::FP8_E4M3FN_BLOCK128X128_FP32;
    constexpr auto sh_layout = QuantLayout::BlockScaleM128K128;
    auto sg = DeviceSyntheticBank::create(ctx, sh_type, sh_layout, 1, 256, H, 9101, 0.06F);
    auto sd = DeviceSyntheticBank::create(ctx, sh_type, sh_layout, 1, H, 128, 9102, 0.06F);
    DeviceBuffer input(dev, T * H * 2), ids(dev, T * K * 4), weights(dev, T * K * 4),
        active(dev, 4);
    const auto x = make_dev_tensor(input, DType::BF16, {H, T});
    ExpertRoutes routes{make_dev_tensor(ids, DType::I32, {K, T}),
                        make_dev_tensor(weights, DType::FP32, {K, T})};
    MoeExecOptions opts{};
    opts.validity.active_limit = make_dev_tensor(active, DType::I32, {1});
    test_util::CanaryDeviceBuffer output(dev, T * H * 2);
    Tensor y(output.span(), DType::BF16, {H, T});
    CAPTURE(I);
    INFO("layout=" << static_cast<int>(layout));
    auto gu = DeviceSyntheticBank::create(ctx, q, layout, E, 2 * I, H, 9103, 0.20F);
    auto dn = DeviceSyntheticBank::create(ctx, q, layout, E, H, I, 9104, 0.20F);
    const HostMoeBankRef bank{&gu.host.parent, &dn.host.parent, nullptr, E};
    FusedMoeSpec spec{};
    spec.routing = {H, E, K, MoeRoutingKind::TopKSigmoid, false, true, 2.5F, 1e-20F, 1, 1};
    spec.routed  = {
        {H, I, q, q, layout, layout, ActivationPolicy::A16Only, ActivationPolicy::A16Only, act},
        E,
        K};
    spec.shared = {SharedExpertKind::Unscaled,
                   {H, 128, sh_type, sh_type, sh_layout, sh_layout, ActivationPolicy::A16Only,
                    ActivationPolicy::A16Only, act}};
    const FusedMoeWeights fw{
        {ctrl.dev_single_weight, make_dev_tensor(bias, DType::FP32, {E})},
        {{gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev}, {}},
        {sg.dev_single_weight, sd.dev_single_weight}};
    CAPTURE(fused);
    const auto bytes =
        fused ? fused_moe_workspace_capacity_bytes(spec, ExpertSubsetKind::All, DType::BF16,
                                                   MoeEpilogue::Write, T, T)
              : routed_moe_workspace_capacity_bytes(spec.routed, {}, ExpertSubsetKind::All,
                                                    DType::BF16, MoeEpilogue::Write, T, T);
    test_util::CanaryDeviceBuffer scratch(dev, bytes);
    WorkspaceArena ws(scratch.span());
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    if (fused)
        fused_moe(x, spec, fw, {}, MoeEpilogue::Write, y, ws, exec, opts);
    else
        routed_moe(x, spec.routed, fw.routed, routes, {}, {}, MoeEpilogue::Write, y, ws, exec,
                   opts);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    // The diagonal router picks both requested experts. Six distinct
    // input rows repeat so one FP64 reference covers the full batch.
    for (int hot : hot_counts) {
        CAPTURE(hot);
        std::vector<std::uint16_t> hx(T * H);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h)
                hx[t * H + h] = float_to_bf16_bits_rn(
                    h < E ? -1.F : test_util::uniform_f32((t % period) * H + h, 9105, -0.8F, 0.8F));
            for (int j = 0; j < K; ++j) {
                const int e   = j < hot ? j : hot + (t * (K - hot) + j - hot) % (E - hot);
                hx[t * H + e] = float_to_bf16_bits_rn(1.F - j * 0.5F);
            }
        }
        std::vector<int> hi;
        std::vector<float> hw;
        reference_route_tokens_f64(hx.data(), T, spec.routing, diagonal.data(), nullptr, nullptr, 1,
                                   T, hi, hw);
        input.copy_from_host(hx.data(), input.size());
        ids.copy_from_host(hi.data(), ids.size());
        weights.copy_from_host(hw.data(), weights.size());
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const HostSharedExpertRef sh{fused ? SharedExpertKind::Unscaled : SharedExpertKind::None,
                                     &sg.host.parent, &sd.host.parent, nullptr, act};
        std::vector<double> ref;
        reference_routed_moe_f64(hx.data(), period, spec.routed, bank, hi.data(), hw.data(),
                                 ExpertSubsetKind::All, nullptr, sh, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, period, 0, ref);
        for (int live : {T, 1, 2, 3, 8, 9, 32, 33, 64, 65, 96, 128, 129, 192, 193, 0}) {
            if (live > T || (hot != 2 && live != T && live != 3)) continue;
            CAPTURE(live);
            CUDA_CHECK(cudaMemcpyAsync(active.data(), &live, sizeof(live), cudaMemcpyHostToDevice,
                                       stream));
            test_poison::poison_u8_ff(scratch.span(), stream);
            test_poison::poison_bf16_qnan(output.span(), stream);
            CUDA_CHECK(cudaGraphLaunch(replay, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(scratch.verify_guards());
            CHECK(output.verify_guards());
            std::vector<std::uint16_t> got(T * H);
            CUDA_CHECK(cudaMemcpy(got.data(), y.data, T * H * 2, cudaMemcpyDeviceToHost));
            CHECK(std::all_of(got.begin() + live * H, got.end(), [](auto v) { return v == 0; }));
            if (live) {
                std::vector<double> expected(live * H);
                for (int t = 0; t < live; ++t)
                    std::copy_n(ref.begin() + (t % period) * H, H, expected.begin() + t * H);
                got.resize(live * H);
                const auto metrics = compare_f64_vs_bf16(expected, got);
                CHECK(metrics.nonfinite == 0);
                CHECK(metrics.cosine > 0.9995);
                CHECK(metrics.rel_l2 < 0.015);
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(replay));
    CUDA_CHECK(cudaGraphDestroy(graph));
}
} // namespace

TEST_CASE("Grouped A16 experts reuse weights across changing loads and graph replays") {
    DeviceContext ctx(0);
    for (auto layout : {QuantLayout::BatchedBlockScaleK16M128x4, QuantLayout::Csf32}) {
        for (int I : {1024, 2048}) {
            for (bool fused : {false, true}) {
                check_grouped_a16(ctx, 256, I, 201, layout, fused, {2, 1, 0});
            }
        }
    }
    // A full and partial pair of column tiles with the short down projection.
    check_grouped_a16(ctx, 4096, 1024, 128, QuantLayout::BatchedBlockScaleK16M128x4, false, {2});
}

TEST_CASE(
    "Scaled MXFP8 and Q8 shared projections preserve the residual across live-prefix replays") {
    DeviceContext ctx(0);
    const int dev     = ctx.device_id();
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H = 512, I = 128, E = 2, K = 1, Shared = 1024, Period = 2;
    constexpr auto q      = QType::NVFP4_MUL;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;
    constexpr MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.F};
    auto gu = DeviceSyntheticBank::create(ctx, q, layout, E, 2 * I, H, 9750, 0.1F);
    auto dn = DeviceSyntheticBank::create(ctx, q, layout, E, H, I, 9751, 0.1F);
    MoeExpertsView experts{{gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev},
                           {}};
    const HostMoeBankRef bank{&gu.host.parent, &dn.host.parent, nullptr, E};
    for (auto mx : {QType::MXFP8, QType::Q8_G32_FP16}) {
        const bool is_mx      = mx == QType::MXFP8;
        const auto scales     = is_mx ? QuantLayout::RowGroupScale : QuantLayout::RowSplit;
        const auto activation = is_mx ? ActivationPolicy::AllowA8 : ActivationPolicy::A16Only;
        INFO("shared type=" << static_cast<int>(mx));
        auto sg = DeviceSyntheticBank::create(ctx, mx, scales, 1, 2 * Shared, H, 9752, 0.12F);
        auto sd = DeviceSyntheticBank::create(ctx, mx, scales, 1, H, Shared, 9753, 0.12F);
        SharedExpertSpec shared{SharedExpertKind::Scaled,
                                {H, Shared, mx, mx, scales, scales, activation, activation, act}};
        for (const auto& [tokens, policy, separate] :
             {std::tuple{3, ActivationPolicy::A16Only, false},
              {7, ActivationPolicy::A16Only, true},
              {13, ActivationPolicy::A16Only, true},
              {65, ActivationPolicy::AllowA4, false},
              {257, ActivationPolicy::A16Only, false},
              {385, ActivationPolicy::A16Only, true},
              {512, ActivationPolicy::A16Only, false},
              {514, ActivationPolicy::A16Only, true},
              {1025, ActivationPolicy::A16Only, false}}) {
            CAPTURE(tokens);
            CAPTURE(separate);
            const RoutedMoeSpec spec{{H, I, q, q, layout, layout, policy, policy, act}, E, K};
            constexpr auto add = MoeEpilogue::AddResidual;
            const auto bytes   = routed_moe_workspace_capacity_bytes(
                spec, shared, ExpertSubsetKind::All, DType::BF16, add, 1, tokens);
            test_util::CanaryDeviceBuffer arena(dev, bytes), output(dev, tokens * H * 2);
            WorkspaceArena ws(arena.span());
            DeviceBuffer dx(dev, tokens * H * 2), dr(dev, tokens * H * 2), di(dev, tokens * 4),
                dc(dev, tokens * 4), dw(dev, tokens * 4), limit(dev, 4);
            std::vector<std::uint16_t> x(tokens * H), res(tokens * H);
            std::vector<int> ids(tokens);
            std::vector<float> w(tokens, 0.75F), coeff(tokens);
            std::vector<double> residual(Period * H);
            for (int t = 0; t < tokens; ++t) {
                ids[t]   = t % Period;
                coeff[t] = t % Period ? 0.8125F : 0.25F;
                for (int h = 0; h < H; ++h) {
                    int j = t * H + h, k = j % (Period * H);
                    x[j]   = float_to_bf16_bits_rn(test_util::uniform_f32(k, 9754, -0.8F, 0.8F));
                    res[j] = float_to_bf16_bits_rn(test_util::uniform_f32(k, 9755, -0.1F, 0.1F));
                    residual[k] = bf16_bits_to_float(res[j]);
                }
            }
            dx.copy_from_host(x.data(), dx.size());
            dr.copy_from_host(res.data(), dr.size());
            di.copy_from_host(ids.data(), di.size());
            dw.copy_from_host(w.data(), dw.size());
            dc.copy_from_host(coeff.data(), dc.size());
            const auto input    = make_dev_tensor(dx, DType::BF16, {H, tokens});
            const auto original = make_dev_tensor(dr, DType::BF16, {H, tokens});
            Tensor out(output.span(), DType::BF16, {H, tokens});
            ExpertRoutes routes{make_dev_tensor(di, DType::I32, {K, tokens}),
                                make_dev_tensor(dw, DType::FP32, {K, tokens})};
            SharedExpertTerm term{shared.kind,
                                  {sg.dev_single_weight, sd.dev_single_weight},
                                  make_dev_tensor(dc, DType::FP32, {tokens}),
                                  activation,
                                  activation};
            MoeExecOptions opts{};
            if (is_mx) opts.validity.active_limit = make_dev_tensor(limit, DType::I32, {1});
            opts.aux_residual = separate ? &original : nullptr;
            HostSharedExpertRef sh{shared.kind, &sg.host.parent, &sd.host.parent, coeff.data(),
                                   act};
            std::vector<double> ref;
            reference_routed_moe_f64(x.data(), Period, spec, bank, ids.data(), w.data(),
                                     ExpertSubsetKind::All, nullptr, sh, add, residual.data(),
                                     nullptr, 1, Period, 0, ref);
            cudaGraph_t graph{};
            cudaGraphExec_t replay{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            routed_moe(input, spec, experts, routes, {}, term, add, out, ws, exec, opts);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
            for (int live : {tokens, tokens - 1, 0}) {
                if (!is_mx && live != tokens) break;
                CAPTURE(live);
                limit.copy_from_host(&live, 4);
                test_poison::poison_u8_ff(arena.span(), stream);
                if (separate)
                    test_poison::poison_bf16_qnan(output.span(), stream);
                else
                    CUDA_CHECK(cudaMemcpyAsync(out.data, dr.data(), dr.size(),
                                               cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(replay, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(arena.verify_guards());
                CHECK(output.verify_guards());
                std::vector<std::uint16_t> got(tokens * H);
                CUDA_CHECK(cudaMemcpy(got.data(), out.data, dr.size(), cudaMemcpyDeviceToHost));
                CHECK(std::equal(got.begin() + live * H, got.end(), res.begin() + live * H));
                if (live) {
                    got.resize(live * H);
                    std::vector<double> expected(live * H);
                    for (int j = 0; j < live * H; ++j) expected[j] = ref[j % (Period * H)];
                    const auto m = compare_f64_vs_bf16(expected, got);
                    CHECK(m.nonfinite == 0);
                    CHECK(m.cosine >
                          (policy == ActivationPolicy::AllowA4 ? 0.98 : (is_mx ? 0.996 : 0.9995)));
                    CHECK(m.rel_l2 < (policy == ActivationPolicy::AllowA4
                                          ? nvfp4_a4_l2_limit(tokens)
                                          : (is_mx ? 0.08 : 0.015)));
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(replay));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
}

TEST_CASE("NVFP4 CSF32 calibrated contraction H=4096 I=1024 and I=2048 across T=2..128") {
    DeviceContext ctx(0);
    const int dev     = ctx.device_id();
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    if (!common::target_capabilities().supports_moe(QType::NVFP4_MUL, QuantLayout::Csf32)) {
        return;
    }

    constexpr int H = 4096, E = 8, K = 2, Period = 4;
    const MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.0F};
    for (int I : {1024, 2048}) {
        CAPTURE(I);
        auto gu = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, 2 * I,
                                              H, 9810 + static_cast<std::uint64_t>(I), 0.16F);
        auto dn = DeviceSyntheticBank::create(ctx, QType::NVFP4_MUL, QuantLayout::Csf32, E, H, I,
                                              9820 + static_cast<std::uint64_t>(I), 0.16F);
        std::vector<float> h_cal(E);
        for (int e = 0; e < E; ++e) { h_cal[e] = 0.85F + 0.15F * static_cast<float>(e % 4); }
        DeviceBuffer d_cal(dev, h_cal.size() * sizeof(float));
        d_cal.copy_from_host(h_cal.data(), d_cal.size());

        MoeExpertsView experts{};
        experts.bank = {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, dev};
        experts.calibration.gate_up_scalar = 1.25F;
        experts.calibration.down_scalar    = 1.125F;
        experts.calibration.gate_up_scales = reinterpret_cast<const float*>(d_cal.data());
        experts.calibration.gate_up_count  = E;
        experts.calibration.down_scales    = reinterpret_cast<const float*>(d_cal.data());
        experts.calibration.down_count     = E;

        const RoutedMoeSpec spec{{H, I, QType::NVFP4_MUL, QType::NVFP4_MUL, QuantLayout::Csf32,
                                  QuantLayout::Csf32, ActivationPolicy::AllowA4,
                                  ActivationPolicy::AllowA4, act},
                                 E,
                                 K};
        const HostMoeBankRef hbank{&gu.host.parent, &dn.host.parent, nullptr, E};

        std::vector<std::uint16_t> h_x_p(static_cast<std::size_t>(Period) * H);
        std::vector<std::int32_t> h_ids_p(static_cast<std::size_t>(Period) * K);
        std::vector<float> h_wts_p(static_cast<std::size_t>(Period) * K);
        for (int p = 0; p < Period; ++p) {
            h_ids_p[p * K + 0] = (p * 2) % E;
            h_ids_p[p * K + 1] = (p * 2 + 1) % E;
            h_wts_p[p * K + 0] = 0.6F;
            h_wts_p[p * K + 1] = 0.4F;
            for (int h = 0; h < H; ++h) {
                h_x_p[static_cast<std::size_t>(p) * H + h] = float_to_bf16_bits_rn(
                    test_util::uniform_f32(static_cast<std::uint64_t>(p) * H + h, 9830, -0.7F,
                                           0.7F));
            }
        }
        std::vector<double> ref_p;
        reference_routed_moe_f64(h_x_p.data(), Period, spec, hbank, h_ids_p.data(), h_wts_p.data(),
                                 ExpertSubsetKind::All, nullptr, {}, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, Period, 0, ref_p);

        for (int T : {2, 4, 8, 16, 32, 64, 128}) {
            CAPTURE(T);
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(T) * H);
            std::vector<std::int32_t> hids(static_cast<std::size_t>(T) * K);
            std::vector<float> hwts(static_cast<std::size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                const int p = t % Period;
                std::copy_n(h_x_p.begin() + static_cast<std::size_t>(p) * H, H,
                            hx.begin() + static_cast<std::size_t>(t) * H);
                hids[t * K + 0] = h_ids_p[p * K + 0];
                hids[t * K + 1] = h_ids_p[p * K + 1];
                hwts[t * K + 0] = h_wts_p[p * K + 0];
                hwts[t * K + 1] = h_wts_p[p * K + 1];
            }
            DeviceBuffer dx(dev, hx.size() * 2), dids(dev, hids.size() * 4),
                dwts(dev, hwts.size() * 4);
            dx.copy_from_host(hx.data(), dx.size());
            dids.copy_from_host(hids.data(), dids.size());
            dwts.copy_from_host(hwts.data(), dwts.size());
            const auto tx = make_dev_tensor(dx, DType::BF16, {H, T});
            ExpertRoutes routes{make_dev_tensor(dids, DType::I32, {K, T}),
                                make_dev_tensor(dwts, DType::FP32, {K, T})};

            const std::size_t bytes = routed_moe_workspace_capacity_bytes(
                spec, {}, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1, T);
            test_util::CanaryDeviceBuffer arena(dev, bytes), out_buf(dev, hx.size() * 2);
            WorkspaceArena ws(arena.span());
            Tensor ty(out_buf.span(), DType::BF16, {H, T});
            test_poison::poison_u8_ff(arena.span(), stream);
            test_poison::poison_bf16_qnan(out_buf.span(), stream);

            routed_moe(tx, spec, experts, routes, {}, {}, MoeEpilogue::Write, ty, ws, exec);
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
            CHECK(m.cosine > 0.975);
            CHECK(m.rel_l2 < nvfp4_a4_l2_limit(T));
        }
    }
}
