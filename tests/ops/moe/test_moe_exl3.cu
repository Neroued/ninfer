#include "ninfer/eplb/types.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "moe_test_helpers.cuh"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

// Deterministic synthetic EXL3 bank with realistic mul1 trellis words and independent FP16 suh/svh.
struct DeviceExl3Bank {
    std::vector<std::byte> host_storage;
    WeightParent host_parent{};
    WeightBankLayout bank_layout{};
    DeviceBuffer dev_buf;
    WeightParent dev_parent{};
    WeightBankView dev_bank_view{};
    ExpertMatrixDeviceView dev_matrix_view{};

    static DeviceExl3Bank create(DeviceContext& ctx, QType format, QuantLayout layout,
                                 std::uint64_t matrices, std::uint64_t rows, std::uint64_t cols,
                                 std::uint64_t seed, float suh_scale = 0.25F, float svh_scale = 0.08F,
                                 bool flip_suh_signs = false) {
        DeviceExl3Bank out;
        const std::array<std::uint64_t, 3> dims{matrices, rows, cols};
        out.host_parent.geometry = weight_geometry(format, layout, dims);
        const auto& g            = out.host_parent.geometry;
        out.host_storage.assign(g.bytes, std::byte{0});

        auto* trellis = reinterpret_cast<std::uint16_t*>(out.host_storage.data());
        const std::size_t code_u16 = static_cast<std::size_t>(g.code_bytes / 2ULL);
        for (std::size_t i = 0; i < code_u16; ++i) {
            const std::uint64_t h = test_util::splitmix64(i ^ (seed * 0x9E3779B97F4A7C15ULL));
            trellis[i]            = static_cast<std::uint16_t>(h & 0xFFFFU);
        }

        // suh [matrices, cols] FP16: random Rademacher signs * smooth positive magnitude
        auto* suh = reinterpret_cast<std::uint16_t*>(out.host_storage.data() + g.high_offset);
        const std::size_t suh_n = static_cast<std::size_t>(matrices * cols);
        for (std::size_t i = 0; i < suh_n; ++i) {
            const std::uint64_t h =
                test_util::splitmix64((i + 17ULL) ^ ((seed + 101ULL) * 0xBF58476D1CE4E5B9ULL));
            const float sign = (((h & 1ULL) == 0ULL) ^ flip_suh_signs) ? 1.0F : -1.0F;
            const float mag  = suh_scale * (0.6F + 0.8F * static_cast<float>((h >> 8) & 255U) / 255.0F);
            suh[i]           = float_to_fp16_bits_host(sign * mag);
        }

        // svh [matrices, rows] FP16: per-output-channel scales
        auto* svh = reinterpret_cast<std::uint16_t*>(out.host_storage.data() + g.scale_offset);
        const std::size_t svh_n = static_cast<std::size_t>(matrices * rows);
        for (std::size_t i = 0; i < svh_n; ++i) {
            const std::uint64_t h =
                test_util::splitmix64((i + 53ULL) ^ ((seed + 211ULL) * 0x94D049BB133111EBULL));
            const float sign = ((h & 1ULL) == 0ULL) ? 1.0F : -1.0F;
            const float mag  = svh_scale * (0.5F + 1.0F * static_cast<float>((h >> 8) & 255U) / 255.0F);
            svh[i]           = float_to_fp16_bits_host(sign * mag);
        }

        out.host_parent.memory_kind = MemoryKind::Cpu;
        out.host_parent.device_id   = -1;
        out.host_parent.data        = out.host_storage.data();

        WeightBankRegion reg{};
        reg.row_begin  = 0;
        reg.count      = static_cast<std::uint32_t>(matrices);
        reg.rows       = rows;
        reg.row_stride = rows;
        out.bank_layout = describe_weight_bank(g, reg);

        out.dev_buf = DeviceBuffer(ctx.device_id(), out.host_storage.size());
        CUDA_CHECK(cudaMemcpy(out.dev_buf.data(), out.host_storage.data(),
                              out.host_storage.size(), cudaMemcpyHostToDevice));
        out.dev_parent             = out.host_parent;
        out.dev_parent.memory_kind = MemoryKind::Device;
        out.dev_parent.device_id   = ctx.device_id();
        out.dev_parent.data        = out.dev_buf.data();
        out.dev_bank_view          = bind_weight_bank(out.dev_parent, out.bank_layout);
        out.dev_matrix_view        = device_weight_bank(out.dev_bank_view);
        return out;
    }
};

struct Exl3CaseResult {
    CompareMetrics metrics{};
    int hit_mismatches = 0;
};

Exl3CaseResult run_exl3_case(DeviceContext& ctx, std::int32_t H, std::int32_t I, std::int32_t E,
                             std::int32_t K, std::int32_t T, QType gu_q, QType dn_q,
                             QuantLayout gu_lay, QuantLayout dn_lay, ActivationPolicy policy,
                             MoeActivationSpec act, ExpertSubsetKind subset_kind,
                             MoeEpilogue epilogue, DType out_dtype, bool with_shared,
                             QType shared_q, QuantLayout shared_lay, bool with_perm_absent,
                             bool hot_skew, bool test_graph, std::uint64_t seed,
                             bool with_aux_residual = false, std::uint32_t global_tok_off = 0U,
                             bool tiny_route_weights = false) {
    const std::int32_t phys_e = with_perm_absent ? std::max(1, E - 1) : E;
    // Scale svh slightly by 1/sqrt(H) / 1/sqrt(I) so activations stay realistic O(1..5) at H=5120!
    const float svh_gu = 1.6F / std::sqrt(static_cast<float>(H));
    const float svh_dn = 1.6F / std::sqrt(static_cast<float>(I));

    auto w1 = DeviceExl3Bank::create(ctx, gu_q, gu_lay, phys_e, I, H, seed + 1, 0.75F, svh_gu, false);
    auto w3 = DeviceExl3Bank::create(ctx, gu_q, gu_lay, phys_e, I, H, seed + 2, 0.75F, svh_gu, true);
    auto w2 = DeviceExl3Bank::create(ctx, dn_q, dn_lay, phys_e, H, I, seed + 3, 0.75F, svh_dn, false);

    std::vector<std::uint32_t> h_perm(E);
    for (std::int32_t e = 0; e < E; ++e) {
        h_perm[e] = with_perm_absent
                        ? ((e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX)
                        : static_cast<std::uint32_t>(e);
    }
    DeviceBuffer d_perm;
    if (with_perm_absent) {
        d_perm = DeviceBuffer(ctx.device_id(), h_perm.size() * sizeof(std::uint32_t));
        CUDA_CHECK(cudaMemcpy(d_perm.data(), h_perm.data(), d_perm.size(), cudaMemcpyHostToDevice));
        const auto* pptr = reinterpret_cast<const std::uint32_t*>(d_perm.data());
        w1.dev_matrix_view.expert_indices = pptr;
        w3.dev_matrix_view.expert_indices = pptr;
        w2.dev_matrix_view.expert_indices = pptr;
    }

    DeviceSyntheticBank sh_gu, sh_dn;
    if (with_shared) {
        const float sh_amp = 1.2F / std::sqrt(static_cast<float>(H));
        sh_gu = DeviceSyntheticBank::create(ctx, shared_q, shared_lay, 1, 2 * I, H, seed + 10, sh_amp);
        sh_dn = DeviceSyntheticBank::create(ctx, shared_q, shared_lay, 1, H, I, seed + 11, sh_amp);
    }

    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, seed + 20, -1.0F, 1.0F));
    }

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
    std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
    const int expert_stride = (E % 3 == 0) ? 1 : 3;
    for (std::int32_t t = 0; t < T; ++t) {
        float wsum = 0.0F;
        for (std::int32_t j = 0; j < K; ++j) {
            if (hot_skew && j == 0) {
                h_ids[t * K + j] = 0; // Expert 0 receives ALL T tokens (hot skew!)
            } else if (hot_skew && j == 1 && E > 1) {
                h_ids[t * K + j] = 1 + (t % (E - 1));
            } else {
                h_ids[t * K + j] = (t * 5 + j * expert_stride) % E;
            }
            if (tiny_route_weights) {
                h_wts[t * K + j] = (j == 0) ? 0.005F : (0.5F + 0.25F * static_cast<float>(j));
            } else {
                h_wts[t * K + j] = 0.15F + 0.12F * static_cast<float>((t + j) % 5);
            }
            wsum += h_wts[t * K + j];
        }
        if (!tiny_route_weights) {
            for (std::int32_t j = 0; j < K; ++j) { h_wts[t * K + j] = 1.5F * h_wts[t * K + j] / wsum; }
        }
    }

    std::vector<std::uint32_t> h_mask(E, 0U);
    if (subset_kind == ExpertSubsetKind::ReplicaGated) {
        for (std::int32_t e = 0; e < E; ++e) {
            h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0);
        }
    } else {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = (e % 2 == 0) ? 1U : 0U; }
    }

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * 4);
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * 4);
    DeviceBuffer d_mask(ctx.device_id(), h_mask.size() * 4);
    DeviceBuffer d_hits(ctx.device_id(), static_cast<std::size_t>(E) * 4);
    DeviceBuffer d_out(ctx.device_id(), static_cast<std::size_t>(T) * H * dtype_size(out_dtype));
    DeviceBuffer d_aux;

    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.data(), h_ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), h_wts.data(), d_wts.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask.data(), h_mask.data(), d_mask.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));

    std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
    Tensor t_aux{};
    if (epilogue == MoeEpilogue::AddResidual) {
        if (with_aux_residual) { d_aux = DeviceBuffer(ctx.device_id(), d_out.size()); }
        DeviceBuffer& res_dst = with_aux_residual ? d_aux : d_out;
        if (out_dtype == DType::BF16) {
            std::vector<std::uint16_t> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = float_to_bf16_bits_rn(test_util::uniform_f32(i, seed + 88, -0.5F, 0.5F));
                h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
            }
            CUDA_CHECK(cudaMemcpy(res_dst.data(), h_res.data(), res_dst.size(), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = test_util::uniform_f32(i, seed + 88, -0.5F, 0.5F);
                h_res_f64[i] = static_cast<double>(h_res[i]);
            }
            CUDA_CHECK(cudaMemcpy(res_dst.data(), h_res.data(), res_dst.size(), cudaMemcpyHostToDevice));
        }
        if (with_aux_residual) { t_aux = make_dev_tensor(d_aux, out_dtype, {H, T}); }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = gu_q;
    spec.ffn.down_qtype     = dn_q;
    spec.ffn.gate_up_layout = gu_lay;
    spec.ffn.down_layout    = dn_lay;
    spec.ffn.gate_up_policy = policy;
    spec.ffn.down_policy    = policy;
    spec.ffn.activation     = act;

    SharedExpertSpec sh_spec{};
    SharedExpertTerm sh_term{};
    if (with_shared) {
        sh_spec.kind               = SharedExpertKind::Unscaled;
        sh_spec.ffn.hidden         = H;
        sh_spec.ffn.intermediate   = I;
        sh_spec.ffn.gate_up_qtype  = shared_q;
        sh_spec.ffn.down_qtype     = shared_q;
        sh_spec.ffn.gate_up_layout = shared_lay;
        sh_spec.ffn.down_layout    = shared_lay;
        sh_spec.ffn.gate_up_policy =
            (shared_q == QType::MXFP8) ? ActivationPolicy::AllowA8 : ActivationPolicy::A16Only;
        sh_spec.ffn.down_policy    = sh_spec.ffn.gate_up_policy;
        sh_spec.ffn.activation     = act;

        sh_term.kind            = SharedExpertKind::Unscaled;
        sh_term.weights.gate_up = sh_gu.dev_single_weight;
        sh_term.weights.down    = sh_dn.dev_single_weight;
        sh_term.gate_up_policy  = sh_spec.ffn.gate_up_policy;
        sh_term.down_policy     = sh_spec.ffn.down_policy;
    }

    ExpertBankDeviceView bank{};
    bank.gate_up     = w1.dev_matrix_view;
    bank.up          = w3.dev_matrix_view;
    bank.down        = w2.dev_matrix_view;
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
    opts.global_token_offset = global_tok_off;
    opts.aux_residual        = with_aux_residual ? &t_aux : nullptr;
    opts.hit_counter         = MoeHitCounter{reinterpret_cast<std::uint32_t*>(d_hits.data()), nullptr, 0U};

    const std::size_t ws_bytes =
        routed_moe_workspace_capacity_bytes(spec, sh_spec, subset_kind, out_dtype, epilogue, 1, T);
    DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(d_ws.span());
    auto exec = ctx.compute_view();

    HostMoeBankRef hbank{};
    hbank.gate_up_parent = &w1.host_parent;
    hbank.up_parent      = &w3.host_parent;
    hbank.down_parent    = &w2.host_parent;
    hbank.expert_indices = with_perm_absent ? h_perm.data() : nullptr;
    hbank.experts        = static_cast<std::uint32_t>(E);

    HostSharedExpertRef hsh{with_shared ? SharedExpertKind::Unscaled : SharedExpertKind::None,
                            with_shared ? &sh_gu.host.parent : nullptr,
                            with_shared ? &sh_dn.host.parent : nullptr, nullptr, act};

    if (test_graph) {
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        // Replay twice (resetting hits & in-place residual before 2nd replay)
        for (int rep = 0; rep < 2; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(d_hits.data(), 0, d_hits.size(), cuda_stream_of(exec)));
            if (epilogue == MoeEpilogue::AddResidual && !with_aux_residual) {
                if (out_dtype == DType::BF16) {
                    std::vector<std::uint16_t> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i] = float_to_bf16_bits_rn(static_cast<float>(h_res_f64[i]));
                    }
                    CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
                } else {
                    std::vector<float> h_res(h_res_f64.size());
                    for (std::size_t i = 0; i < h_res.size(); ++i) {
                        h_res[i] = static_cast<float>(h_res_f64[i]);
                    }
                    CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), d_out.size(), cudaMemcpyHostToDevice));
                }
            }
            CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    std::vector<double> ref_out;
    std::vector<std::uint32_t> ref_hits;
    reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), subset_kind,
                             h_mask.data(), hsh, epilogue,
                             epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                             nullptr, 1, static_cast<std::uint32_t>(T), global_tok_off, ref_out,
                             &ref_hits);

    Exl3CaseResult res{};
    if (out_dtype == DType::BF16) {
        std::vector<std::uint16_t> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        res.metrics = compare_f64_vs_bf16(ref_out, got);
    } else {
        std::vector<float> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        res.metrics = compare_f64_vs_fp32(ref_out, got);
    }

    if (subset_kind != ExpertSubsetKind::None) {
        std::vector<std::uint32_t> got_hits(E);
        CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
        for (std::int32_t e = 0; e < E; ++e) {
            if (got_hits[e] != ref_hits[e]) { ++res.hit_mismatches; }
        }
    }
    return res;
}

} // namespace

// Fast small suite covering EVERY kernel variant (Small-T decode, Grouped F16, Grouped I8,
// B2/B3/B4, NMajor/KMajor) for compute-sanitizer --tool racecheck -tc="*small*".
TEST_CASE("EXL3 MoE small core matrix (B2/B3/B4, mixed, F16 & I8 TC)") {
    DeviceContext ctx(0);
    const MoeActivationSpec clamped{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};
    const MoeActivationSpec swiglu{MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};

    // 1. Small-T decode (T=1, 4) across B2, B3, B4, mixed B2+B3, both layouts
    struct SmallCfg {
        QType gu_q, dn_q;
        QuantLayout gu_l, dn_l;
        int T;
        MoeActivationSpec act;
        std::uint64_t seed;
    };
    const SmallCfg small_cfgs[] = {
        {QType::EXL3_MUL1_B2, QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, 1, clamped, 101},
        {QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, 1, clamped, 102},
        {QType::EXL3_MUL1_B4, QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, 1, swiglu,  103},
        {QType::EXL3_MUL1_B2, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, 4, clamped, 104},
        {QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B2, QuantLayout::Exl3TileKMajor, QuantLayout::Exl3TileNMajor, 4, swiglu,  105},
    };
    for (const auto& c : small_cfgs) {
        CAPTURE(static_cast<int>(c.gu_q));
        CAPTURE(static_cast<int>(c.dn_q));
        CAPTURE(c.T);
        const auto r = run_exl3_case(ctx, 256, 256, 6, 3, c.T, c.gu_q, c.dn_q, c.gu_l, c.dn_l,
                                     ActivationPolicy::A16Only, c.act, ExpertSubsetKind::All,
                                     MoeEpilogue::Write, DType::BF16, false, QType::BF16,
                                     QuantLayout::Contiguous, false, false, false, c.seed);
        CHECK(r.metrics.nonfinite == 0);
        CHECK(r.metrics.cosine > 0.9995);
        CHECK(r.metrics.rel_l2 < 0.015);
        CHECK(r.hit_mismatches == 0);
    }

    // 2. Grouped F16 TC (T=24) & Grouped INT8 TC (T=80, hot_skew -> m=80 triggers INT8 TC!)
    //    across all B2/B3/B4 so racecheck exercises every single kernel template!
    for (const QType qt : {QType::EXL3_MUL1_B2, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B4}) {
        const auto r_f16 = run_exl3_case(
            ctx, 256, 256, 4, 2, 24, qt, qt, QuantLayout::Exl3TileNMajor,
            QuantLayout::Exl3TileKMajor, ActivationPolicy::A16Only, clamped, ExpertSubsetKind::All,
            MoeEpilogue::Write, DType::BF16, false, QType::BF16, QuantLayout::Contiguous, false,
            false, false, 200 + static_cast<std::uint64_t>(qt));
        CHECK(r_f16.metrics.nonfinite == 0);
        CHECK(r_f16.metrics.cosine > 0.9995);
        CHECK(r_f16.metrics.rel_l2 < 0.015);
        CHECK(r_f16.hit_mismatches == 0);

        // Hot expert gets m=80 (> 48 -> INT8 TC!), cold experts get m=26 (FP16 TC!) in SAME launch!
        const auto r_i8 = run_exl3_case(
            ctx, 256, 256, 4, 2, 80, qt, qt, QuantLayout::Exl3TileNMajor,
            QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8, clamped, ExpertSubsetKind::All,
            MoeEpilogue::Write, DType::BF16, false, QType::BF16, QuantLayout::Contiguous, false,
            true, false, 300 + static_cast<std::uint64_t>(qt));
        std::printf("[EXL3 small INT8 TC] qtype=%d rel_l2=%.5f cosine=%.6f\n",
                    static_cast<int>(qt), r_i8.metrics.rel_l2, r_i8.metrics.cosine);
        CHECK(r_i8.metrics.nonfinite == 0);
        CHECK(r_i8.metrics.cosine > 0.998);
        CHECK(r_i8.metrics.rel_l2 < 0.045);
        CHECK(r_i8.hit_mismatches == 0);
    }
}

TEST_CASE("EXL3 MoE independent suh_w1 vs suh_w3 verification") {
    DeviceContext ctx(0);
    constexpr int H = 256, I = 256, E = 4, K = 2, T = 4;
    const MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};

    auto w1      = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 401, 0.8F, 0.1F, false);
    auto w3_good = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 402, 0.8F, 0.1F, true);
    auto w2      = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileKMajor, E, H, I, 403, 0.8F, 0.1F, false);

    // Construct w3_aliased_suh: identical trellis & svh to w3_good, EXCEPT suh copied from w1!
    auto w3_aliased_suh = w3_good.dev_matrix_view;
    w3_aliased_suh.high = w1.dev_matrix_view.high;

    std::vector<std::uint16_t> h_x(T * H);
    for (int i = 0; i < T * H; ++i) {
        h_x[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 404, -1.0F, 1.0F));
    }
    std::vector<std::int32_t> h_ids = {0, 1, 1, 2, 2, 3, 3, 0};
    std::vector<float> h_wts(T * K, 0.75F);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * 4);
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * 4);
    DeviceBuffer d_out_good(ctx.device_id(), T * H * 4);
    DeviceBuffer d_out_bad(ctx.device_id(), T * H * 4);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.data(), h_ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), h_wts.data(), d_wts.size(), cudaMemcpyHostToDevice));

    RoutedMoeSpec spec{{H, I, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor,
                        QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
                        ActivationPolicy::AllowA8, act},
                       E,
                       K};
    DeviceBuffer d_ws(ctx.device_id(),
                      routed_moe_workspace_capacity_bytes(spec, {}, ExpertSubsetKind::All,
                                                          DType::FP32, MoeEpilogue::Write, 1, T));
    WorkspaceArena ws(d_ws.span());
    auto exec = ctx.compute_view();

    Tensor tx    = make_dev_tensor(d_x, DType::BF16, {H, T});
    Tensor tgood = make_dev_tensor(d_out_good, DType::FP32, {H, T});
    Tensor tbad  = make_dev_tensor(d_out_bad, DType::FP32, {H, T});
    ExpertRoutes routes{make_dev_tensor(d_ids, DType::I32, {K, T}),
                        make_dev_tensor(d_wts, DType::FP32, {K, T})};

    MoeExpertsView exp_good{};
    exp_good.bank = {w1.dev_matrix_view, w2.dev_matrix_view, E, MemoryKind::Device, ctx.device_id(),
                     w3_good.dev_matrix_view};
    MoeExpertsView exp_bad = exp_good;
    exp_bad.bank.up        = w3_aliased_suh;

    routed_moe(tx, spec, exp_good, routes, {}, {}, MoeEpilogue::Write, tgood, ws, exec);
    ws.reset();
    routed_moe(tx, spec, exp_bad, routes, {}, {}, MoeEpilogue::Write, tbad, ws, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    HostMoeBankRef hbank{&w1.host_parent, &w2.host_parent, nullptr, E, &w3_good.host_parent};
    std::vector<double> ref;
    reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(),
                             ExpertSubsetKind::All, nullptr, {}, MoeEpilogue::Write, nullptr,
                             nullptr, 1, T, 0, ref);

    std::vector<float> got_good(T * H), got_bad(T * H);
    CUDA_CHECK(cudaMemcpy(got_good.data(), d_out_good.data(), d_out_good.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_bad.data(), d_out_bad.data(), d_out_bad.size(), cudaMemcpyDeviceToHost));

    const auto mg = compare_f64_vs_fp32(ref, got_good);
    const auto mb = compare_f64_vs_fp32(ref, got_bad);
    CHECK(mg.nonfinite == 0);
    CHECK(mg.rel_l2 < 0.005);
    CHECK(mg.cosine > 0.9999);
    // Explicitly assert ignoring/aliasing suh_w3 produces massive error (> 50% rel_l2)!
    CHECK(mb.rel_l2 > 0.50);
}

TEST_CASE("EXL3 MoE DeepSeek-V4.1 real dimensions (H=5120, I=1152 ETP=2 & I=2304, DSpark B4)") {
    DeviceContext ctx(0);
    const MoeActivationSpec clamped{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};

    // Real H=5120, I=1152 (ETP=2): B3/B3/B3, mixed B2/B3 (L18-L24), B3/B2, and DSpark B4!
    // Keep E=12 so CPU FP64 reference finishes in < 1s while exercising exact H=5120, I=1152/2304!
    for (const int T : {1, 2, 4, 6, 8, 16, 48, 64}) {
        CAPTURE(T);
        const auto r = run_exl3_case(
            ctx, 5120, 1152, 8, 6, T, QType::EXL3_MUL1_B2, QType::EXL3_MUL1_B3,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
            clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, QType::BF16,
            QuantLayout::Contiguous, false, false, T == 1 || T == 64, 500 + T);
        std::printf("[DSv4.1 H5120_I1152 B2/B3 T=%d] rel_l2=%.5f cosine=%.6f\n", T,
                    r.metrics.rel_l2, r.metrics.cosine);
        CHECK(r.metrics.nonfinite == 0);
        CHECK(r.metrics.cosine > 0.998);
        CHECK(r.metrics.rel_l2 < 0.045);
        CHECK(r.hit_mismatches == 0);
    }

    // Full I=2304 with H=5120 (B3) + DSpark B4 (K=3, I=1152)
    {
        const auto r_full = run_exl3_case(
            ctx, 5120, 2304, 6, 3, 2, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::A16Only,
            clamped, ExpertSubsetKind::All, MoeEpilogue::AddResidual, DType::BF16, false,
            QType::BF16, QuantLayout::Contiguous, false, false, false, 601, true);
        CHECK(r_full.metrics.nonfinite == 0);
        CHECK(r_full.metrics.cosine > 0.9995);
        CHECK(r_full.metrics.rel_l2 < 0.015);
    }
    {
        const auto r_dspark = run_exl3_case(
            ctx, 5120, 1152, 6, 3, 1, QType::EXL3_MUL1_B4, QType::EXL3_MUL1_B4,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
            clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, true, QType::MXFP8,
            QuantLayout::RowGroupScale, false, false, true, 602);
        CHECK(r_dspark.metrics.nonfinite == 0);
        CHECK(r_dspark.metrics.cosine > 0.996);
        CHECK(r_dspark.metrics.rel_l2 < 0.06);
    }
}

TEST_CASE("EXL3 MoE token sweep T=1..1024 crossing small-M to large-M INT8 TC + pre/post w2 weights") {
    DeviceContext ctx(0);
    const MoeActivationSpec clamped{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};

    double max_f16_l2 = 0.0, min_f16_cos = 1.0;
    double max_i8_l2  = 0.0, min_i8_cos  = 1.0;

    for (const int T : {1, 2, 4, 6, 8, 16, 32, 48, 64, 128, 256, 512, 1024}) {
        CAPTURE(T);
        // With E=8, K=2: at T=256 avg m=64, at T=512 avg m=128, at T=1024 avg m=256!
        const bool test_tiny_w = (T == 16 || T == 256);
        const auto rf = run_exl3_case(
            ctx, 256, 128, 8, 2, T, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::A16Only,
            clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, QType::BF16,
            QuantLayout::Contiguous, false, false, false, 700 + T, false, 0U, test_tiny_w);
        const auto ri = run_exl3_case(
            ctx, 256, 128, 8, 2, T, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
            clamped, ExpertSubsetKind::All, MoeEpilogue::Write, DType::BF16, false, QType::BF16,
            QuantLayout::Contiguous, false, false, T == 128, 700 + T, false, 0U, test_tiny_w);
        max_f16_l2  = std::max(max_f16_l2, rf.metrics.rel_l2);
        min_f16_cos = std::min(min_f16_cos, rf.metrics.cosine);
        max_i8_l2   = std::max(max_i8_l2, ri.metrics.rel_l2);
        min_i8_cos  = std::min(min_i8_cos, ri.metrics.cosine);
        CHECK(rf.metrics.nonfinite == 0);
        CHECK(rf.metrics.rel_l2 < 0.015);
        CHECK(rf.metrics.cosine > 0.9995);
        CHECK(ri.metrics.nonfinite == 0);
        CHECK(ri.metrics.rel_l2 < 0.045);
        CHECK(ri.metrics.cosine > 0.998);
    }
    std::printf("[EXL3 Sweep T=1..1024] FP16 TC max_rel_l2=%.5f min_cos=%.6f | "
                "INT8 TC max_rel_l2=%.5f min_cos=%.6f\n",
                max_f16_l2, min_f16_cos, max_i8_l2, min_i8_cos);
}

TEST_CASE("EXL3 MoE subsets, expert_indices, shared MXFP8/BF16, activations, epilogues & CUDA Graph") {
    DeviceContext ctx(0);
    const MoeActivationSpec clamped{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};

    // Subsets: All, None, MaskOnes, MaskZeros, ReplicaGated (with global_token_offset)
    for (const auto sk : {ExpertSubsetKind::All, ExpertSubsetKind::None, ExpertSubsetKind::MaskOnes,
                          ExpertSubsetKind::MaskZeros, ExpertSubsetKind::ReplicaGated}) {
        CAPTURE(static_cast<int>(sk));
        for (const int T : {4, 32, 96}) {
            const auto r = run_exl3_case(
                ctx, 256, 256, 8, 2, T, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B2,
                QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
                clamped, sk,
                (T == 32) ? MoeEpilogue::AddResidual : MoeEpilogue::Write,
                (T == 96) ? DType::FP32 : DType::BF16,
                T != 96, (T == 4) ? QType::BF16 : QType::MXFP8,
                (T == 4) ? QuantLayout::Contiguous : QuantLayout::RowGroupScale,
                true, T == 96, T == 32, 800 + T + static_cast<int>(sk) * 13,
                T == 32, 37U);
            CHECK(r.metrics.nonfinite == 0);
            CHECK(r.hit_mismatches == 0);
            if (sk != ExpertSubsetKind::None || T != 96) {
                CHECK(r.metrics.cosine > 0.995);
                CHECK(r.metrics.rel_l2 < 0.075);
            }
        }
    }

    // All MoeActivationKind variants
    for (const auto& act : {MoeActivationSpec{MoeActivationKind::SwiGlu},
                            MoeActivationSpec{MoeActivationKind::ClampedSwiGlu, 7.0F},
                            MoeActivationSpec{MoeActivationKind::SoftcappedSwiGlu, 0.0F, 12.0F, 12.0F},
                            MoeActivationSpec{MoeActivationKind::GeGlu},
                            MoeActivationSpec{MoeActivationKind::Relu2}}) {
        const auto r = run_exl3_case(
            ctx, 256, 128, 4, 2, 16, QType::EXL3_MUL1_B4, QType::EXL3_MUL1_B3,
            QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor, ActivationPolicy::A16Only,
            act, ExpertSubsetKind::All, MoeEpilogue::Write, DType::FP32, false, QType::BF16,
            QuantLayout::Contiguous, false, false, false, 900 + static_cast<int>(act.kind));
        CHECK(r.metrics.nonfinite == 0);
        CHECK(r.metrics.cosine > 0.999);
        CHECK(r.metrics.rel_l2 < 0.02);
    }
}

TEST_CASE("EXL3 MoE TokenValidity (valid_columns + active_limit + poisoned NaNs) & Graph dynamic replay") {
    DeviceContext ctx(0);
    using namespace test_poison;
    constexpr int H = 256, I = 256, E = 4, K = 2, offset = 5;
    const MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};
    const int dev     = ctx.device_id();
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);

    auto w1 = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 1001, 0.7F, 0.08F, false);
    auto w3 = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 1002, 0.7F, 0.08F, true);
    auto w2 = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B2, QuantLayout::Exl3TileKMajor, E, H, I, 1003, 0.7F, 0.08F, false);

    MoeExpertsView experts{};
    experts.bank = {w1.dev_matrix_view, w2.dev_matrix_view, E, MemoryKind::Device, dev, w3.dev_matrix_view};
    const HostMoeBankRef hbank{&w1.host_parent, &w2.host_parent, nullptr, E, &w3.host_parent};

    for (const int T : {4, 64}) {
        const int live_prefix = T - 1;
        const int stride      = 2;
        const RoutedMoeSpec spec{{H, I, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B2,
                                  QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
                                  ActivationPolicy::AllowA8, ActivationPolicy::AllowA8, act},
                                 E,
                                 K};
        std::vector<std::int32_t> columns(T / stride, stride), ids(T * K);
        std::vector<float> weights(T * K, std::bit_cast<float>(kF32QuietNaN));
        std::vector<std::uint16_t> x(static_cast<std::size_t>(T) * H, kBf16QuietNaN);
        for (int t = 0; t < T; ++t) {
            if (t % 4 == 0) { columns[t / stride] = 1; } // masks t = 1, 5, 9, ...
            ids[t * K + 0] = t % E;
            ids[t * K + 1] = (t % 4 == 0) ? -1 : ((t + 1) % E);
            if (t % 4 == 1 || t >= live_prefix) { continue; }
            weights[t * K + 0] = 0.75F;
            weights[t * K + 1] = (t % 4 == 0) ? 0.0F : 0.25F;
            for (int h = 0; h < H; ++h) {
                x[t * H + h] = float_to_bf16_bits_rn(test_util::uniform_f32(t * H + h, 1005 + T, -0.75F, 0.75F));
            }
        }

        DeviceBuffer dx(dev, x.size() * 2), di(dev, ids.size() * 4), dw(dev, weights.size() * 4);
        DeviceBuffer dv(dev, columns.size() * 4), dlim(dev, 4);
        DeviceBuffer dhits(dev, 2 * E * 4), dbank(dev, 4);
        DeviceBuffer dout(dev, x.size() * 2), daux(dev, x.size() * 2);
        CUDA_CHECK(cudaMemcpy(di.data(), ids.data(), di.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw.data(), weights.data(), dw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.data(), columns.data(), dv.size(), cudaMemcpyHostToDevice));
        const std::uint32_t bank_sel = 1U;
        CUDA_CHECK(cudaMemcpy(dbank.data(), &bank_sel, 4, cudaMemcpyHostToDevice));

        Tensor tx = make_dev_tensor(dx, DType::BF16, {H, T});
        Tensor ty = make_dev_tensor(dout, DType::BF16, {H, T});
        Tensor tr = make_dev_tensor(daux, DType::BF16, {H, T});
        ExpertRoutes routes{make_dev_tensor(di, DType::I32, {K, T}),
                            make_dev_tensor(dw, DType::FP32, {K, T})};

        MoeExecOptions opts{};
        opts.validity     = {make_dev_tensor(dv, DType::I32, {T / stride}), stride,
                             make_dev_tensor(dlim, DType::I32, {1}), offset};
        opts.hit_counter  = {reinterpret_cast<std::uint32_t*>(dhits.data()),
                             reinterpret_cast<const std::uint32_t*>(dbank.data()), E};
        opts.aux_residual = &tr;

        DeviceBuffer arena(dev, routed_moe_workspace_capacity_bytes(
                                    spec, {}, ExpertSubsetKind::All, DType::BF16,
                                    MoeEpilogue::AddResidual, 1, T));
        WorkspaceArena ws(arena.span());

        cudaGraph_t graph{};
        cudaGraphExec_t gexec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        routed_moe(tx, spec, experts, routes, {}, {}, MoeEpilogue::AddResidual, ty, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        for (const int live : {live_prefix, 0, live_prefix / 2}) {
            const int end = offset + live;
            CUDA_CHECK(cudaMemcpyAsync(dlim.data(), &end, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(dhits.data(), 0, dhits.size(), stream));
            if (live == 0) { poison_bf16_qnan(dx, stream); }
            else { CUDA_CHECK(cudaMemcpyAsync(dx.data(), x.data(), dx.size(), cudaMemcpyHostToDevice, stream)); }
            poison_bf16_qnan(dout, stream);
            CUDA_CHECK(cudaMemsetAsync(daux.data(), 0x3F, daux.size(), stream));
            // Put distinct NaN bit pattern on first inactive row to prove raw bit preservation!
            const std::size_t poison_idx = (live > 0) ? H : 0;
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(daux.data()) + poison_idx * 2, 0xFF, 2, stream));
            poison_u8_ff(arena, stream);

            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<double> ref_res(static_cast<std::size_t>(T) * H,
                                        static_cast<double>(bf16_bits_to_float(0x3F3FU)));
            std::vector<double> ref_out;
            std::vector<std::uint32_t> ref_hits;
            reference_routed_moe_f64(x.data(), T, spec, hbank, ids.data(), weights.data(),
                                     ExpertSubsetKind::All, nullptr, {}, MoeEpilogue::AddResidual,
                                     ref_res.data(), columns.data(), stride, live, 0, ref_out,
                                     &ref_hits);

            std::vector<std::uint32_t> got_hits(2 * E);
            CUDA_CHECK(cudaMemcpy(got_hits.data(), dhits.data(), dhits.size(), cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e) {
                CHECK(got_hits[e] == 0U);
                CHECK(got_hits[E + e] == ref_hits[e]);
            }

            std::vector<std::uint16_t> got(static_cast<std::size_t>(T) * H);
            CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            int invalid_bad = 0;
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const std::size_t idx = static_cast<std::size_t>(t) * H + h;
                    if (t >= live || t % 4 == 1) {
                        const std::uint16_t expect = (idx == poison_idx) ? 0xFFFFU : 0x3F3FU;
                        if (got[idx] != expect) { ++invalid_bad; }
                    } else {
                        const double v = static_cast<double>(bf16_bits_to_float(got[idx]));
                        const double d = v - ref_out[idx];
                        err2 += d * d;
                        ref2 += ref_out[idx] * ref_out[idx];
                    }
                }
            }
            CHECK(invalid_bad == 0);
            if (live > 0) { CHECK(std::sqrt(err2 / ref2) < 0.05); }
        }

        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

TEST_CASE("EXL3 MoE fused_moe and MoeTokenPacket integration") {
    DeviceContext ctx(0);
    constexpr int H = 256, I = 128, E = 8, K = 2, T = 16;
    const MoeActivationSpec act{MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};

    auto w1   = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 1101, 0.75F, 0.09F, false);
    auto w3   = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor, E, I, H, 1102, 0.75F, 0.09F, true);
    auto w2   = DeviceExl3Bank::create(ctx, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileKMajor, E, H, I, 1103, 0.75F, 0.09F, false);
    auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 1104, 0.2F);
    auto shg  = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, 1, 2 * I, H, 1105, 0.1F);
    auto shd  = DeviceSyntheticBank::create(ctx, QType::MXFP8, QuantLayout::RowGroupScale, 1, H, I, 1106, 0.1F);

    std::vector<std::uint16_t> hx(T * H);
    for (int i = 0; i < T * H; ++i) {
        hx[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 1107, -0.8F, 0.8F));
    }
    DeviceBuffer dx(ctx.device_id(), hx.size() * 2);
    DeviceBuffer dy_fused(ctx.device_id(), hx.size() * 2);
    DeviceBuffer dy_pkt(ctx.device_id(), hx.size() * 2);
    CUDA_CHECK(cudaMemcpy(dx.data(), hx.data(), dx.size(), cudaMemcpyHostToDevice));

    FusedMoeSpec fspec{};
    fspec.routing = {H, E, K, MoeRoutingKind::TopKSoftmax, false, true, 1.0F, 1e-20F, 1, 1};
    fspec.routed  = {{H, I, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor,
                      QuantLayout::Exl3TileKMajor, ActivationPolicy::AllowA8,
                      ActivationPolicy::AllowA8, act},
                     E,
                     K};
    fspec.shared  = {SharedExpertKind::Unscaled,
                     {H, I, QType::MXFP8, QType::MXFP8, QuantLayout::RowGroupScale,
                      QuantLayout::RowGroupScale, ActivationPolicy::AllowA8,
                      ActivationPolicy::AllowA8, act}};

    FusedMoeWeights fw{};
    fw.routing.control = ctrl.dev_single_weight;
    fw.routed.bank     = {w1.dev_matrix_view, w2.dev_matrix_view, E, MemoryKind::Device,
                          ctx.device_id(), w3.dev_matrix_view};
    fw.shared          = {shg.dev_single_weight, shd.dev_single_weight};

    const auto pplan = plan_moe_token_packet(fspec.routing, fspec.routed, 1, T);
    const std::size_t ws_cap = std::max<std::size_t>({
        fused_moe_workspace_capacity_bytes(fspec, ExpertSubsetKind::All, DType::BF16,
                                           MoeEpilogue::Write, 1, T),
        routed_moe_workspace_capacity_bytes(fspec.routed, fspec.shared, ExpertSubsetKind::All,
                                            DType::BF16, MoeEpilogue::Write, 1, T),
        pplan.prepare_scratch_bytes,
    });
    DeviceBuffer dws(ctx.device_id(), ws_cap);
    DeviceBuffer dpkt(ctx.device_id(), pplan.bytes_per_token * T);
    WorkspaceArena ws(dws.span());
    auto exec = ctx.compute_view();

    Tensor tx       = make_dev_tensor(dx, DType::BF16, {H, T});
    Tensor ty_fused = make_dev_tensor(dy_fused, DType::BF16, {H, T});
    Tensor ty_pkt   = make_dev_tensor(dy_pkt, DType::BF16, {H, T});

    fused_moe(tx, fspec, fw, {}, MoeEpilogue::Write, ty_fused, ws, exec);
    ws.reset();
    MoeTokenPacket pkt{};
    pkt.opaque_storage = dpkt.span();
    route_and_pack_tokens(tx, fspec.routing, fw.routing, pplan, pkt, nullptr, ws, exec);
    SharedExpertTerm sterm{SharedExpertKind::Unscaled, fw.shared, {}, ActivationPolicy::AllowA8,
                           ActivationPolicy::AllowA8};
    routed_moe(pkt, fspec.routed, fw.routed, {}, sterm, MoeEpilogue::Write, ty_pkt, ws, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::vector<std::uint16_t> hf(hx.size()), hp(hx.size());
    CUDA_CHECK(cudaMemcpy(hf.data(), dy_fused.data(), dy_fused.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hp.data(), dy_pkt.data(), dy_pkt.size(), cudaMemcpyDeviceToHost));
    std::vector<double> f_d(hf.size());
    for (std::size_t i = 0; i < hf.size(); ++i) { f_d[i] = static_cast<double>(bf16_bits_to_float(hf[i])); }
    const auto m = compare_f64_vs_bf16(f_d, hp);
    CHECK(m.nonfinite == 0);
    CHECK(m.cosine > 0.9999);
    CHECK(m.rel_l2 < 1e-3);
}
