#include "ninfer/eplb/types.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "common/moe/bucket_hash.h"
#include "common/target_hardware.h"
#include "decode_graph.h"
#include "moe_test_helpers.cuh"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

void run_bf16_routed_case(DeviceContext& ctx, std::int32_t H, std::int32_t I, std::int32_t E,
                          std::int32_t K, std::int32_t T, MoeActivationSpec act,
                          ExpertSubsetKind subset_kind, SharedExpertKind shared_kind,
                          DType out_dtype, MoeEpilogue epilogue, bool use_active_dev,
                          bool use_expert_indices, bool test_packet, bool test_graph,
                          std::uint64_t seed) {
    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = QType::BF16;
    spec.ffn.down_qtype     = QType::BF16;
    spec.ffn.gate_up_layout = QuantLayout::Contiguous;
    spec.ffn.down_layout    = QuantLayout::Contiguous;
    spec.ffn.activation     = act;

    SharedExpertSpec sh_spec{};
    sh_spec.kind = shared_kind;
    if (shared_kind != SharedExpertKind::None) {
        sh_spec.ffn = spec.ffn;
    }

    auto d_gu = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, 2 * I, H, seed + 1);
    auto d_dn = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, H, I, seed + 2);

    DeviceSyntheticBank d_sh_gu, d_sh_dn;
    if (shared_kind != SharedExpertKind::None) {
        d_sh_gu = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, 2 * I, H, seed + 3);
        d_sh_dn = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, H, I, seed + 4);
    }

    // Optional logical->physical permutation
    std::vector<std::uint32_t> h_perm(E);
    for (int e = 0; e < E; ++e) h_perm[e] = static_cast<std::uint32_t>((e * 7 + 3) % E);
    DeviceBuffer d_perm;
    if (use_expert_indices) {
        d_perm = DeviceBuffer(ctx.device_id(), h_perm.size() * 4);
        CUDA_CHECK(cudaMemcpy(d_perm.data(), h_perm.data(), h_perm.size() * 4, cudaMemcpyHostToDevice));
        d_gu.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());
        d_dn.dev_matrix_view.expert_indices = reinterpret_cast<const std::uint32_t*>(d_perm.data());
    }

    ExpertBankDeviceView bank{};
    bank.gate_up     = d_gu.dev_matrix_view;
    bank.down        = d_dn.dev_matrix_view;
    bank.count       = static_cast<std::uint32_t>(E);
    bank.memory_kind = MemoryKind::Device;
    bank.device_id   = ctx.device_id();

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T);
    for (auto& v : h_x) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 10, -0.5F, 0.5F));

    // Deterministic distinct route IDs per token
    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(K) * T);
    std::vector<float> h_wts(static_cast<std::size_t>(K) * T);
    for (int t = 0; t < T; ++t) {
        float sum = 0.0F;
        for (int k = 0; k < K; ++k) {
            h_ids[t * K + k] = (t * 5 + k * 3) % E;
            h_wts[t * K + k] = 0.1F + 0.05F * static_cast<float>(k + 1);
            sum += h_wts[t * K + k];
        }
        for (int k = 0; k < K; ++k) h_wts[t * K + k] /= sum;
    }

    std::vector<float> h_sh_coeff(T);
    for (int t = 0; t < T; ++t) h_sh_coeff[t] = 0.25F + 0.05F * static_cast<float>(t % 7);

    std::vector<std::uint32_t> h_mask(E, 0U);
    if (subset_kind == ExpertSubsetKind::MaskOnes || subset_kind == ExpertSubsetKind::MaskZeros) {
        for (int e = 0; e < E; ++e) h_mask[e] = (e % 2 == 0) ? 1U : 0U;
    } else if (subset_kind == ExpertSubsetKind::ReplicaGated) {
        for (int e = 0; e < E; ++e) h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0);
    }

    const std::uint32_t live_t = use_active_dev ? static_cast<std::uint32_t>(std::max(1, T / 2))
                                                : static_cast<std::uint32_t>(T);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * 4);
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * 4);
    DeviceBuffer d_shc(ctx.device_id(), h_sh_coeff.size() * 4);
    DeviceBuffer d_mask(ctx.device_id(), h_mask.size() * 4);
    DeviceBuffer d_active(ctx.device_id(), sizeof(std::uint32_t));
    DeviceBuffer d_hits(ctx.device_id(), static_cast<std::size_t>(E) * 2 * sizeof(std::uint32_t));
    DeviceBuffer d_bank_dev(ctx.device_id(), sizeof(std::uint32_t));
    DeviceBuffer d_count(ctx.device_id(), 8), d_sample(ctx.device_id(), 4 * K * 4);
    d_count.fill(0);
    d_sample.fill(0);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.data(), h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shc.data(), h_sh_coeff.data(), h_sh_coeff.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask.data(), h_mask.data(), h_mask.size() * 4, cudaMemcpyHostToDevice));
    const std::int32_t live_t_i32 = static_cast<std::int32_t>(live_t);
    CUDA_CHECK(cudaMemcpy(d_active.data(), &live_t_i32, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
    const std::uint32_t hit_bank = 1U;
    CUDA_CHECK(cudaMemcpy(d_bank_dev.data(), &hit_bank, sizeof(std::uint32_t), cudaMemcpyHostToDevice));

    const std::size_t out_bytes = static_cast<std::size_t>(H) * T * dtype_size(out_dtype);
    DeviceBuffer d_out(ctx.device_id(), out_bytes);
    std::vector<double> h_res_f64(static_cast<std::size_t>(H) * T, 0.0);
    if (epilogue == MoeEpilogue::AddResidual) {
        if (out_dtype == DType::BF16) {
            std::vector<std::uint16_t> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 99, -0.3F, 0.3F));
                h_res_f64[i] = static_cast<double>(bf16_bits_to_float(h_res[i]));
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), out_bytes, cudaMemcpyHostToDevice));
        } else {
            std::vector<float> h_res(h_res_f64.size());
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i]     = test_util::uniform_f32(seq++, seed + 99, -0.3F, 0.3F);
                h_res_f64[i] = static_cast<double>(h_res[i]);
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res.data(), out_bytes, cudaMemcpyHostToDevice));
        }
    }

    Tensor t_x   = make_dev_tensor(d_x, DType::BF16, {H, T});
    Tensor t_out = make_dev_tensor(d_out, out_dtype, {H, T});
    ExpertRoutes routes{
        make_dev_tensor(d_ids, DType::I32, {K, T}),
        make_dev_tensor(d_wts, DType::FP32, {K, T}),
    };
    ExpertSubset subset{
        subset_kind,
        (subset_kind == ExpertSubsetKind::All || subset_kind == ExpertSubsetKind::None)
            ? Tensor{}
            : make_dev_tensor(d_mask, DType::U32, {E}),
    };
    SharedExpertTerm sh_term{};
    sh_term.kind = shared_kind;
    if (shared_kind != SharedExpertKind::None) {
        sh_term.weights = {d_sh_gu.dev_single_weight, d_sh_dn.dev_single_weight};
        if (shared_kind == SharedExpertKind::Scaled) {
            sh_term.coefficients =
                make_dev_tensor(d_shc, DType::FP32, {T});
        }
    }

    MoeExecOptions opts{};
    if (use_active_dev) { opts.validity.active_limit = make_dev_tensor(d_active, DType::I32, {1}); }
    opts.global_token_offset = 17U;
    if (subset_kind != ExpertSubsetKind::None && !test_graph) {
        opts.hit_counter = {reinterpret_cast<std::uint32_t*>(d_hits.data()),
                            reinterpret_cast<const std::uint32_t*>(d_bank_dev.data()),
                            static_cast<std::uint32_t>(E),
                            reinterpret_cast<std::uint32_t*>(d_count.data()),
                            reinterpret_cast<std::int32_t*>(d_sample.data()), 4};
    }

    const std::size_t ws_bytes =
        routed_moe_workspace_capacity_bytes(spec, sh_spec, subset_kind, out_dtype, epilogue, 1, T);
    DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(d_ws.span());
    auto exec = ctx.compute_view();

    (void)test_packet;

    if (test_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
        routed_moe(t_x, spec, {bank, {}}, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        routed_moe(t_x, spec, {bank, {}}, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    HostMoeBankRef hbank{&d_gu.host.parent, &d_dn.host.parent,
                         use_expert_indices ? h_perm.data() : nullptr, static_cast<std::uint32_t>(E)};
    HostSharedExpertRef hsh{shared_kind, shared_kind != SharedExpertKind::None ? &d_sh_gu.host.parent : nullptr,
                            shared_kind != SharedExpertKind::None ? &d_sh_dn.host.parent : nullptr,
                            shared_kind == SharedExpertKind::Scaled ? h_sh_coeff.data() : nullptr, act};

    std::vector<double> ref_out;
    std::vector<std::uint32_t> ref_hits;
    reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), subset_kind,
                             h_mask.data(), hsh, epilogue,
                             epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                             nullptr, 1, live_t, opts.global_token_offset, ref_out,
                             opts.hit_counter.base ? &ref_hits : nullptr);

    if (out_dtype == DType::BF16) {
        std::vector<std::uint16_t> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), out_bytes, cudaMemcpyDeviceToHost));
        const auto m = compare_f64_vs_bf16(ref_out, got);
        CHECK(m.nonfinite == 0);
        CHECK(m.rel_l2 < 1.5e-2);
        CHECK(m.cosine > 0.9998);
    } else {
        std::vector<float> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), out_bytes, cudaMemcpyDeviceToHost));
        const auto m = compare_f64_vs_fp32(ref_out, got);
        CHECK(m.nonfinite == 0);
        CHECK(m.rel_l2 < 5e-3);
        CHECK(m.cosine > 0.9999);
    }

    if (opts.hit_counter.base) {
        std::vector<std::uint32_t> got_hits(static_cast<std::size_t>(E) * 2);
        CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), got_hits.size() * 4, cudaMemcpyDeviceToHost));
        int diff = 0;
        for (int e = 0; e < E; ++e) {
            if (got_hits[e] != 0U) ++diff;             // bank 0 untouched
            if (got_hits[E + e] != ref_hits[e]) ++diff; // bank 1 exact match
        }
        CHECK(diff == 0);
        std::array<unsigned, 2> count{};
        std::vector<int> sample(4 * K), expected(4 * K, -1);
        d_count.copy_to_host(count.data(), d_count.size());
        d_sample.copy_to_host(sample.data(), d_sample.size());
        std::copy_n(h_ids.begin(), std::min(4U, live_t) * K, expected.begin());
        CHECK(count[0] == 0U);
        CHECK(count[1] == live_t);
        CHECK(sample == expected);
    }
}

} // namespace

TEST_CASE("GPU BF16 routed_moe covers all activations, subsets, ReplicaGated, TokenValidity, HitCounter, Shared, Graph") {
    DeviceContext ctx(0);
    // Small-T direct-route (T=1, 4) & Medium-T grouped deterministic (T=20) & Large-T atomic (T=72)
    run_bf16_routed_case(ctx, 128, 64, 16, 4, 1, {MoeActivationKind::SwiGlu},
                         ExpertSubsetKind::All, SharedExpertKind::Scaled, DType::BF16,
                         MoeEpilogue::AddResidual, false, false, false, false, 101);
    run_bf16_routed_case(ctx, 128, 64, 16, 4, 4, {MoeActivationKind::ClampedSwiGlu, 0.5F},
                         ExpertSubsetKind::MaskOnes, SharedExpertKind::Unscaled, DType::FP32,
                         MoeEpilogue::Write, true, true, false, true, 102);
    run_bf16_routed_case(ctx, 128, 64, 16, 4, 20, {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 1.5F, 1.5F},
                         ExpertSubsetKind::ReplicaGated, SharedExpertKind::None, DType::BF16,
                         MoeEpilogue::AddResidual, true, true, false, false, 103);
    run_bf16_routed_case(ctx, 128, 64, 16, 4, 72, {MoeActivationKind::GeGlu},
                         ExpertSubsetKind::MaskZeros, SharedExpertKind::Scaled, DType::BF16,
                         MoeEpilogue::Write, false, false, false, true, 104);
    run_bf16_routed_case(ctx, 128, 64, 16, 4, 6, {MoeActivationKind::Relu2},
                         ExpertSubsetKind::None, SharedExpertKind::Unscaled, DType::BF16,
                         MoeEpilogue::AddResidual, false, false, false, false, 105);
    run_bf16_routed_case(ctx, 2560, 320, 16, 4, 8, {MoeActivationKind::SwiGlu},
                         ExpertSubsetKind::All, SharedExpertKind::Scaled, DType::BF16,
                         MoeEpilogue::AddResidual, false, false, false, true, 106);
}

TEST_CASE("GPU fused_moe, MoeTokenPacket end-to-end, and LocalResidentMoeBackend registry integration") {
    DeviceContext ctx(0);
    constexpr std::int32_t H = 128, I = 64, E = 16, K = 4, T = 12;

    FusedMoeSpec fspec{};
    fspec.routing            = {H, E, K, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1};
    fspec.routed.experts     = E;
    fspec.routed.top_k       = K;
    fspec.routed.ffn         = {H, I, QType::BF16, QType::BF16, QuantLayout::Contiguous,
                                QuantLayout::Contiguous, ActivationPolicy::A16Only,
                                ActivationPolicy::A16Only, {MoeActivationKind::SwiGlu}};
    fspec.shared.kind        = SharedExpertKind::Scaled;
    fspec.shared.ffn         = fspec.routed.ffn;

    auto d_ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E + 1, H, 501, 0.3F);
    auto d_gu   = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, 2 * I, H, 502);
    auto d_dn   = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, H, I, 503);
    auto d_sgu  = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, 2 * I, H, 504);
    auto d_sdn  = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, H, I, 505);

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(H * T);
    for (auto& v : h_x) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, 510, -0.5F, 0.5F));
    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    Tensor t_x = make_dev_tensor(d_x, DType::BF16, {H, T});

    ExpertBankDeviceView bank{d_gu.dev_matrix_view, d_dn.dev_matrix_view, E, MemoryKind::Device, ctx.device_id()};

    // 1. Reference via FP64 route + routed_moe
    std::vector<std::int32_t> ref_ids;
    std::vector<float> ref_wts, ref_sh;
    reference_route_tokens_f64(h_x.data(), T, fspec.routing,
                               reinterpret_cast<const std::uint16_t*>(d_ctrl.host.storage.data()),
                               nullptr, nullptr, 1, T, ref_ids, ref_wts, &ref_sh);
    std::vector<double> ref_out;
    HostMoeBankRef hbank{&d_gu.host.parent, &d_dn.host.parent, nullptr, E};
    HostSharedExpertRef hsh{SharedExpertKind::Scaled, &d_sgu.host.parent, &d_sdn.host.parent,
                            ref_sh.data(), fspec.shared.ffn.activation};
    reference_routed_moe_f64(h_x.data(), T, fspec.routed, hbank, ref_ids.data(), ref_wts.data(),
                             ExpertSubsetKind::All, nullptr, hsh, MoeEpilogue::Write, nullptr,
                             nullptr, 1, T, 0, ref_out);

    // 2. Run through comm::MoeBackendRegistry -> LocalResidentMoeBackend!
    comm::MoeTopologySpec topo{};
    topo.num_global_experts  = E;
    topo.top_k               = K;
    topo.hidden_size         = H;
    topo.intermediate_size   = I;
    topo.ep_size             = 1;
    topo.etp_size            = 1;
    topo.max_tokens_per_step = T;
    topo.routing             = fspec.routing;
    topo.shared              = fspec.shared;
    topo.epilogue            = MoeEpilogue::Write;

    auto plugin = comm::MoeBackendRegistry::instance().select(topo);
    REQUIRE(plugin != nullptr);
    CHECK(plugin->name() == "local_resident");
    auto backend = plugin->create(topo);
    backend->prepare(topo);

    const std::size_t ws_bytes = backend->workspace_bytes(topo);
    DeviceBuffer d_ws(ctx.device_id(), ws_bytes);
    DeviceBuffer d_out(ctx.device_id(), H * T * 2);
    Tensor t_out = make_dev_tensor(d_out, DType::BF16, {H, T});

    comm::MoeDispatchInput din{};
    din.hidden          = t_x;
    din.routing_weights = MoeRoutingInputs{d_ctrl.dev_single_weight, Tensor{}};
    din.shared_weights  = SharedExpertWeights{d_sgu.dev_single_weight, d_sdn.dev_single_weight};
    din.epilogue        = MoeEpilogue::Write;
    din.active_tokens   = T;

    auto exec = ctx.compute_view();
    const auto ovf = backend->dispatch_and_compute(din, bank, t_out, d_ws.span(), exec);
    CHECK(!ovf.overflowed);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::vector<std::uint16_t> got(H * T);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), H * T * 2, cudaMemcpyDeviceToHost));
    const auto m = compare_f64_vs_bf16(ref_out, got);
    CHECK(m.nonfinite == 0);
    CHECK(m.rel_l2 < 1.5e-2);
    CHECK(m.cosine > 0.9998);

    // 3. Test route_and_pack_tokens -> routed_moe(MoeTokenPacket) round-trip!
    const auto pkt_plan = plan_moe_token_packet(fspec.routing, fspec.routed, 1, T);
    DeviceBuffer d_pkt(ctx.device_id(), pkt_plan.bytes_per_token * T);
    DeviceBuffer d_shc(ctx.device_id(), T * 4);
    Tensor t_shc = make_dev_tensor(d_shc, DType::FP32, {T});
    MoeTokenPacket pkt{};
    pkt.opaque_storage = d_pkt.span();

    WorkspaceArena arena(d_ws.span());
    route_and_pack_tokens(t_x, fspec.routing, *din.routing_weights, pkt_plan, pkt, &t_shc, arena, exec);
    SharedExpertTerm sh_term{SharedExpertKind::Scaled, *din.shared_weights, t_shc};
    routed_moe(pkt, fspec.routed, {bank, {}}, ExpertSubset{ExpertSubsetKind::All, {}}, sh_term,
               MoeEpilogue::Write, t_out, arena, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), H * T * 2, cudaMemcpyDeviceToHost));
    const auto mp = compare_f64_vs_bf16(ref_out, got);
    CHECK(mp.nonfinite == 0);
    CHECK(mp.rel_l2 < 1.5e-2);
    CHECK(mp.cosine > 0.9998);

    // Submit from a fresh thread, then consume after that thread has exited.
    DeviceStream standalone(ctx);
    for (const auto view : {exec, standalone.view()}) {
        std::exception_ptr error;
        std::thread worker([&] {
            try {
                ctx.bind_to_current_thread();
                FusedMoeWeights fw{};
                fw.routing = *din.routing_weights;
                fw.routed  = {bank, {}};
                fw.shared  = *din.shared_weights;
                test_poison::poison_bf16_qnan(d_out, cuda_stream_of(view));
                fused_moe(t_x, fspec, fw, {}, MoeEpilogue::Write, t_out, arena, view);
            } catch (...) {
                error = std::current_exception();
            }
        });
        worker.join();
        if (error) { std::rethrow_exception(error); }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(view)));
        d_out.copy_to_host(got.data(), d_out.size());
        const auto result = compare_f64_vs_bf16(ref_out, got);
        CHECK(result.nonfinite == 0);
        CHECK(result.rel_l2 < 1.5e-2);
        CHECK(result.cosine > 0.9998);
    }

    // 4. P0 regression: fused_moe(subset=None) with has_shared_gate=true + Scaled shared using EXACT workspace!
    {
        const std::size_t exact_none_ws = fused_moe_workspace_capacity_bytes(
            fspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, 1, T);
        DeviceBuffer d_ws_none(ctx.device_id(), exact_none_ws);
        WorkspaceArena none_arena(d_ws_none.span());
        FusedMoeWeights fw{};
        fw.routing = *din.routing_weights;
        fw.routed  = {bank, {}};
        fw.shared  = *din.shared_weights;
        fused_moe(t_x, fspec, fw, ExpertSubset{ExpertSubsetKind::None, {}}, MoeEpilogue::Write,
                  t_out, none_arena, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), H * T * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref_none;
        reference_routed_moe_f64(h_x.data(), T, fspec.routed, hbank, ref_ids.data(), ref_wts.data(),
                                 ExpertSubsetKind::None, nullptr, hsh, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, static_cast<std::uint32_t>(T), 0U, ref_none, nullptr);
        const auto mn = compare_f64_vs_bf16(ref_none, got);
        CHECK(mn.nonfinite == 0);
        CHECK(mn.rel_l2 < 1.5e-2);
        CHECK(mn.cosine > 0.9998);
    }

    // Route, pack and unpack with a masked hole and a truncated final row.
    const std::int32_t columns[] = {2, 4, 4}, limit = 14;
    DeviceBuffer vc(ctx.device_id(), sizeof(columns)), end(ctx.device_id(), 4);
    CUDA_CHECK(cudaMemcpy(vc.data(), columns, vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(end.data(), &limit, 4, cudaMemcpyHostToDevice));
    MoeExecOptions opts{};
    opts.validity = {make_dev_tensor(vc, DType::I32, {3}), 4, make_dev_tensor(end, DType::I32, {1}), 5};
    const auto stream = cuda_stream_of(exec);
    for (int t : {2, 3, 9, 10, 11}) {
        test_poison::poison_bf16_qnan(d_x.span().subspan(t * H * 2, H * 2), stream);
        std::fill_n(ref_out.data() + t * H, H, 0.0);
    }
    for (bool pack : {true, false}) {
        test_poison::poison_bf16_qnan(d_out, stream);
        test_poison::poison_u8_ff(d_ws, stream);
        if (pack) {
            test_poison::poison_u8_ff(d_pkt, stream);
            test_poison::poison_f32_qnan(d_shc, stream);
            route_and_pack_tokens(t_x, fspec.routing, *din.routing_weights, pkt_plan, pkt, &t_shc,
                                  arena, exec, opts);
            test_poison::poison_f32_qnan(d_ws, stream);
            routed_moe(pkt, fspec.routed, {bank, {}}, {}, sh_term, MoeEpilogue::Write,
                       t_out, arena, exec, opts);
        } else {
            FusedMoeWeights fw{};
            fw.routing = *din.routing_weights;
            fw.routed = {bank, {}};
            fw.shared = *din.shared_weights;
            fused_moe(t_x, fspec, fw, {}, MoeEpilogue::Write, t_out, arena, exec, opts);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        const auto masked = compare_f64_vs_bf16(ref_out, got);
        CHECK(masked.nonfinite == 0);
        CHECK(masked.rel_l2 < 1.5e-2);
        for (int t : {2, 3, 9, 10, 11}) {
            CHECK(std::all_of(got.begin() + t * H, got.begin() + (t + 1) * H,
                              [](auto bits) { return bits == 0; }));
        }
    }
}

namespace {

// In-process collectives on a single GPU. Each source publishes its own immutable payload.
struct SimulatedEpExchange {
    struct Payload {
        comm::CollectiveCall call;
        std::vector<std::byte> bytes;
        std::vector<std::uint64_t> offsets;
    };

    std::vector<std::promise<Payload>> slots;
    std::vector<std::shared_future<Payload>> ready;

    explicit SimulatedEpExchange(unsigned size) : slots(size) {
        for (auto& slot : slots) { ready.push_back(slot.get_future().share()); }
    }
};

struct SimulatedEpGroup final : comm::CollectiveGroup {
    model::GroupId id_;
    std::uint32_t rank_, size_;
    std::shared_ptr<std::mutex> mu_;
    std::shared_ptr<std::unordered_map<std::uint64_t, std::shared_ptr<SimulatedEpExchange>>>
        rounds_;
    std::uint64_t seq_ = 0;
    std::vector<DeviceBuffer> windows;
    std::vector<comm::CommExecutionHint> gather_hints;
    comm::CommExecutionHint reduce_hint{};
    void* reduce_dst = nullptr;

    SimulatedEpGroup(
        model::GroupId id, std::uint32_t rank, std::shared_ptr<std::mutex> mu,
        std::shared_ptr<std::unordered_map<std::uint64_t, std::shared_ptr<SimulatedEpExchange>>>
            rounds,
        unsigned size = 2)
        : id_(id), rank_(rank), size_(size), mu_(std::move(mu)), rounds_(std::move(rounds)) {}

    std::string_view backend_name() const noexcept override { return "simulated_ep"; }

    model::GroupId group_id() const noexcept override { return id_; }

    std::uint32_t rank() const noexcept override { return rank_; }

    std::uint32_t size() const noexcept override { return size_; }

    StreamDomain stream_domain() const noexcept override { return StreamDomain::Compute; }

    Locality locality() const noexcept override { return Locality{}; }

    model::GroupFabricProfile fabric_profile() const noexcept override { return {}; }

    comm::SymmetricWindowHandle register_window(MemorySpan s) override { return {1, s}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    comm::SymmetricWindowHandle alloc_symmetric_window(std::size_t bytes, int device) override {
        auto& buffer = windows.emplace_back(device, bytes);
        return {windows.size(), buffer.span(), buffer.data()};
    }

    void exchange(std::span<const comm::PeerTransfer>, const ExecutionView*,
                  comm::CommExecutionHint) override {
        throw std::logic_error("unexpected exchange");
    }

    const SimulatedEpExchange& publish(SimulatedEpExchange::Payload payload) {
        std::shared_ptr<SimulatedEpExchange> round;
        {
            std::lock_guard lock(*mu_);
            auto& slot = (*rounds_)[seq_++];
            if (!slot) { slot = std::make_shared<SimulatedEpExchange>(size_); }
            round = slot;
        }
        round->slots[rank_].set_value(std::move(payload));
        for (const auto& packet : round->ready) {
            REQUIRE(packet.wait_for(std::chrono::seconds(30)) == std::future_status::ready);
        }
        return *round;
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll& desc, const ExecutionView* exec,
                             comm::CommExecutionHint) override {
        const auto stream = cuda_stream_of(*exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint64_t> lengths(size_), offsets(size_);
        const auto bytes = lengths.size() * sizeof(std::uint64_t);
        CUDA_CHECK(cudaMemcpy(lengths.data(), desc.send_bytes_dev, bytes, cudaMemcpyDeviceToHost));
        if (desc.send_offsets_dev) {
            CUDA_CHECK(
                cudaMemcpy(offsets.data(), desc.send_offsets_dev, bytes, cudaMemcpyDeviceToHost));
        } else {
            for (unsigned p = 0; p < size_; ++p) { offsets[p] = p * desc.send_peer_stride; }
        }
        SimulatedEpExchange::Payload payload{};
        payload.offsets.push_back(0);
        for (unsigned p = 0; p < size_; ++p) {
            if (p != rank_ && lengths[p]) {
                REQUIRE(lengths[p] <= desc.max_peer_send_bytes);
                const auto start = payload.bytes.size();
                payload.bytes.resize(start + lengths[p]);
                CUDA_CHECK(cudaMemcpy(payload.bytes.data() + start,
                                      static_cast<const std::byte*>(desc.send_base) + offsets[p],
                                      lengths[p], cudaMemcpyDeviceToHost));
            }
            payload.offsets.push_back(payload.bytes.size());
        }
        const auto& round = publish(std::move(payload));
        // ep_prepare_dispatch already placed the self packet in the receive window.
        for (unsigned p = 0; p < size_; ++p) {
            if (p == rank_) { continue; }
            const auto& peer  = round.ready[p].get();
            const auto offset = peer.offsets[rank_];
            lengths[p]        = peer.offsets[rank_ + 1] - offset;
            REQUIRE(lengths[p] <= desc.max_peer_receive_bytes);
            if (lengths[p]) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(desc.recv_base) + p * desc.recv_peer_stride,
                    peer.bytes.data() + offset, lengths[p], cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(desc.recv_bytes_dev + p, &lengths[p], sizeof(lengths[p]),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void enqueue(const comm::CollectiveCall& c, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView* exec, comm::CommExecutionHint hint) override {
        if (c.operation == comm::Collective::AllGather) {
            gather_hints.push_back(hint);
        } else {
            reduce_hint = hint;
            reduce_dst  = dst.data;
        }
        const auto stream = cuda_stream_of(*exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::byte> local(src.bytes);
        if (src.bytes > 0U) {
            CUDA_CHECK(cudaMemcpy(local.data(), src.data, src.bytes, cudaMemcpyDeviceToHost));
        }
        const auto& round = publish({c, std::move(local), {}});
        std::vector<std::byte> out(dst.bytes);
        for (const auto& packet : round.ready) {
            REQUIRE(packet.get().call == c);
            REQUIRE(packet.get().bytes.size() == src.bytes);
        }
        if (c.operation == comm::Collective::AllGather) {
            REQUIRE(dst.bytes == src.bytes * size_);
            for (unsigned p = 0; p < size_; ++p) {
                std::memcpy(out.data() + p * src.bytes, round.ready[p].get().bytes.data(),
                            src.bytes);
            }
        } else if (c.operation == comm::Collective::AllReduce ||
                   c.operation == comm::Collective::ReduceScatter) {
            REQUIRE(c.dtype == DType::BF16);
            const std::size_t off =
                (c.operation == comm::Collective::AllReduce) ? 0U : rank_ * dst.bytes;
            REQUIRE(off + dst.bytes <= src.bytes);
            for (std::size_t j = 0; j < dst.bytes; j += 2U) {
                float sum = 0;
                for (const auto& packet : round.ready) {
                    std::uint16_t value{};
                    std::memcpy(&value, packet.get().bytes.data() + off + j, 2U);
                    sum += bf16_bits_to_float(value);
                }
                const auto s = float_to_bf16_bits_rn(sum);
                std::memcpy(out.data() + j, &s, 2U);
            }
        } else {
            throw std::logic_error("unsupported collective in SimulatedEpGroup");
        }
        if (dst.bytes > 0U) {
            // The simulated collective must publish on the rank's nonblocking
            // stream before its next consumer, and retain the CPU buffer until copied.
            CUDA_CHECK(
                cudaMemcpyAsync(dst.data, out.data(), dst.bytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
};

} // namespace

TEST_CASE("EpDenseAgRs preserves non-unit uniform and per-expert NVFP4 calibration") {
    if (!ops::common::target_capabilities().supports_moe(
            QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4)) {
        return;
    }
    // Keep each simulated rank's producer and programmatic dependent adjacent
    // on its own compute stream, just as on independent EP devices.
    DeviceContext ctx(0), peer_ctx(0);
    constexpr std::int32_t H = 256, I = 256, E = 2, K = 1, T = 2;
    constexpr auto layout = QuantLayout::BatchedBlockScaleK16M128x4;

    // Construct +1.0 NVFP4 weights (code 0x22 -> +1.0, E4M3 scale 0x38 -> +1.0, matrix_scale = 1.0)
    // and a router control matrix that strictly routes every positive token to expert 0.
    auto d_gu = DeviceSyntheticBank::create(ctx, QType::NVFP4, layout, E, 2 * I, H, 9201);
    auto d_dn = DeviceSyntheticBank::create(ctx, QType::NVFP4, layout, E, H, I, 9202);
    for (auto* bank : {&d_gu, &d_dn}) {
        const auto& view = bank->dev_matrix_view;
        CUDA_CHECK(cudaMemset(bank->dev_buf.data(), 0x22, E * view.code_stride));
        CUDA_CHECK(cudaMemset(bank->dev_buf.data() + bank->host.parent.geometry.scale_offset,
                              0x38, E * view.scale_stride));
        const std::array<float, 2> ones{1.0F, 1.0F};
        CUDA_CHECK(cudaMemcpy(bank->dev_matrix_scales.data(), ones.data(), sizeof(ones),
                              cudaMemcpyHostToDevice));
    }

    // Router control: row 0 = +1, row 1 = -1 -> softmax strictly selects expert 0 with weight 1.0.
    auto d_ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H,
                                              9203, 0.1F);
    {
        std::vector<std::uint16_t> ctrl_h(static_cast<std::size_t>(E) * H);
        for (int h = 0; h < H; ++h) {
            ctrl_h[h]     = float_to_bf16_bits_rn(1.0F);
            ctrl_h[H + h] = float_to_bf16_bits_rn(-1.0F);
        }
        CUDA_CHECK(cudaMemcpy(d_ctrl.dev_buf.data(), ctrl_h.data(), ctrl_h.size() * 2U,
                              cudaMemcpyHostToDevice));
    }

    // Input x = 3/1024 everywhere:
    // - Under unit divisor d=1: E4M3(3/1024 / 6) = 2^-11 < 2^-10 (half of min subnormal 2^-9) -> 0!
    // - Under d=512: E4M3(512 * 3/1024 / 6) = E4M3(0.25) = 0.25 exact, E2M1 = 6 exact -> x = 3/1024!
    //   gate = up = 256 * (3/1024) = 0.75, SwiGLU(0.75, 0.75) = 0.75 * 0.75 / (1 + exp(-0.75)),
    //   out = 256 * SwiGLU(0.75, 0.75) ~= 97.798.
    constexpr float kX      = 3.0F / 1024.0F;
    const double gate_ref   = static_cast<double>(H) * static_cast<double>(kX);
    const double mid_ref    = gate_ref * gate_ref / (1.0 + std::exp(-gate_ref));
    const double expected_y = static_cast<double>(I) * mid_ref;

    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T, float_to_bf16_bits_rn(kX));
    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2U);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));

    DeviceBuffer d_cal_het(ctx.device_id(), 2U * sizeof(float));
    DeviceBuffer d_cal_one(ctx.device_id(), 1U * sizeof(float));
    const std::array<float, 2> h_het{512.0F, 256.0F};
    const std::array<float, 1> h_one{512.0F};
    CUDA_CHECK(cudaMemcpy(d_cal_het.data(), h_het.data(), sizeof(h_het), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cal_one.data(), h_one.data(), sizeof(h_one), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    ExpertBankDeviceView bank{d_gu.dev_matrix_view, d_dn.dev_matrix_view, E, MemoryKind::Device,
                              ctx.device_id()};
    auto plugin = comm::MoeBackendRegistry::instance().find("ep_dense_agrs");
    REQUIRE(plugin != nullptr);

    DeviceBuffer d_unit(ctx.device_id(), E * sizeof(float));
    const std::array<float, E> unit{1.F, 1.F};
    d_unit.copy_from_host(unit.data(), sizeof(unit));

    enum class CalMode { PerExpert512_256, UniformScalar512, SingleElemTable512, UnitScalar1, UnitPerExpert };
    for (bool replicated : {false, true}) {
        CAPTURE(replicated);
        for (auto mode : {CalMode::PerExpert512_256, CalMode::UniformScalar512,
                          CalMode::SingleElemTable512, CalMode::UnitScalar1,
                          CalMode::UnitPerExpert}) {
            CAPTURE(static_cast<int>(mode));
            auto mu     = std::make_shared<std::mutex>();
            auto rounds = std::make_shared<
                std::unordered_map<std::uint64_t, std::shared_ptr<SimulatedEpExchange>>>();
            SimulatedEpGroup g0(model::GroupId{7}, 0U, mu, rounds);
            SimulatedEpGroup g1(model::GroupId{7}, 1U, mu, rounds);

            auto make_topo = [&](std::uint32_t ep_rank, comm::CollectiveGroup* g) {
                comm::MoeTopologySpec s{};
                s.num_global_experts   = E;
                s.top_k                = K;
                s.hidden_size          = H;
                s.intermediate_size    = I;
                s.ep_rank              = ep_rank;
                s.ep_size              = 2U;
                s.etp_size             = 1U;
                s.max_tokens_per_step  = T;
                s.weight_qtype         = QType::NVFP4;
                s.down_weight_qtype    = QType::NVFP4;
                s.weight_layout        = layout;
                s.down_weight_layout   = layout;
                s.gate_up_policy       = ActivationPolicy::AllowA4;
                s.down_policy          = ActivationPolicy::AllowA4;
                s.routing              = {H, E, K, MoeRoutingKind::TopKSoftmax, false, true, 1.0F,
                                          1e-20F, 1, 1};
                s.shared.kind          = SharedExpertKind::None;
                s.epilogue             = MoeEpilogue::Write;
                s.ep_group             = g;
                s.device_context       = &ctx;
                s.ep_input_replicated  = replicated;
                s.calibrated_gate_up   = (mode != CalMode::UnitScalar1);
                return s;
            };
            const auto t0 = make_topo(0U, &g0);
            const auto t1 = make_topo(1U, &g1);
            auto b0       = plugin->create(t0);
            auto b1       = plugin->create(t1);
            b0->prepare(t0);
            b1->prepare(t1);

            DeviceBuffer ws0(ctx.device_id(), b0->workspace_bytes(t0));
            DeviceBuffer ws1(ctx.device_id(), b1->workspace_bytes(t1));
            DeviceBuffer out0(ctx.device_id(), H * T * 2U);
            DeviceBuffer out1(ctx.device_id(), H * T * 2U);

            comm::MoeDispatchInput din{};
            din.hidden              = make_dev_tensor(d_x, DType::BF16, {H, T});
            din.routing_weights     = MoeRoutingInputs{d_ctrl.dev_single_weight, Tensor{}};
            din.epilogue            = MoeEpilogue::Write;
            din.active_tokens       = T;
            din.slot_tokens         = T;
            din.ep_input_replicated = replicated;
            if (mode == CalMode::PerExpert512_256) {
                din.calibration.gate_up_scales = reinterpret_cast<const float*>(d_cal_het.data());
                din.calibration.gate_up_count  = E;
            } else if (mode == CalMode::UniformScalar512) {
                din.calibration.gate_up_scalar = 512.0F;
            } else if (mode == CalMode::SingleElemTable512) {
                din.calibration.gate_up_scales = reinterpret_cast<const float*>(d_cal_one.data());
                din.calibration.gate_up_count  = 1U;
            } else if (mode == CalMode::UnitPerExpert) {
                din.calibration.gate_up_scales = reinterpret_cast<const float*>(d_unit.data());
                din.calibration.gate_up_count  = E;
            } else {
                din.calibration.gate_up_scalar = 1.0F;
            }
            din.calibration.down_scalar = 1.0F;

            auto run_rank = [&](comm::MoeBackend& backend, DeviceBuffer& ws_buf,
                                DeviceBuffer& out_buf, const ExecutionView& exec) {
                Tensor to = make_dev_tensor(out_buf, DType::BF16, {H, T});
                const auto r = backend.dispatch_and_compute(din, bank, to, ws_buf.span(), exec);
                REQUIRE(!r.overflowed);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            };
            auto f1 = std::async(std::launch::async, [&] {
                run_rank(*b1, ws1, out1, peer_ctx.compute_view());
            });
            run_rank(*b0, ws0, out0, ctx.compute_view());
            f1.get();

            // Replication bypasses activation packing. AllowA4 also permits
            // BF16 decode, so compare a replicated scalar request with the
            // same local MoE. The unit table exercises per-expert quantization.
            double expected = mode == CalMode::UnitScalar1 || mode == CalMode::UnitPerExpert
                                  ? 0.0
                                  : expected_y;
            if (replicated && mode == CalMode::UnitScalar1) {
                const MoeFfnSpec ffn{H, I, QType::NVFP4, QType::NVFP4, layout, layout,
                                     ActivationPolicy::AllowA4, ActivationPolicy::AllowA4};
                const FusedMoeSpec spec{t0.routing, {ffn, E, K}, {}};
                DeviceBuffer tmp(ctx.device_id(), fused_moe_workspace_capacity_bytes(
                    spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, T, T));
                WorkspaceArena arena(tmp.span());
                DeviceBuffer local(ctx.device_id(), out0.size());
                Tensor y = make_dev_tensor(local, DType::BF16, {H, T});
                fused_moe(din.hidden, spec, {*din.routing_weights, {bank, din.calibration}, {}},
                          {}, MoeEpilogue::Write, y, arena, ctx.compute_view());
                ctx.synchronize();
                std::uint16_t word{};
                CUDA_CHECK(cudaMemcpy(&word, y.data, sizeof(word), cudaMemcpyDeviceToHost));
                expected = bf16_bits_to_float(word);
                CHECK((expected == 0.0 || std::abs(expected - expected_y) < 0.05 * expected_y));
            }
            for (auto* ob : {&out0, &out1}) {
                std::vector<std::uint16_t> got(static_cast<std::size_t>(H) * T);
                CUDA_CHECK(cudaMemcpy(got.data(), ob->data(), ob->size(), cudaMemcpyDeviceToHost));
                for (std::uint16_t bits : got) {
                    const float val = bf16_bits_to_float(bits);
                    CHECK(val == doctest::Approx(expected).epsilon(0.05));
                }
            }
        }
    }
}

TEST_CASE("slice_token_validity maps mid-row slices accurately") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();
    // 3 rows x W=2, valid_columns = [1, 2, 1] -> global bits [1, 0, 1, 1, 1, 0]
    const std::array<std::int32_t, 3> h_vcol{1, 2, 1};
    DeviceBuffer d_vcol(ctx.device_id(), sizeof(h_vcol));
    CUDA_CHECK(cudaMemcpy(d_vcol.data(), h_vcol.data(), sizeof(h_vcol), cudaMemcpyHostToDevice));
    Tensor t_vcol = make_dev_tensor(d_vcol, DType::I32, {3});

    DeviceBuffer d_out(ctx.device_id(), 3U * sizeof(std::int32_t));
    Tensor t_out = make_dev_tensor(d_out, DType::I32, {3});

    // Slice 0: [0..3) -> [1, 0, 1]
    slice_token_validity(t_vcol, 2, 0, t_out, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    std::array<std::int32_t, 3> got{};
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), sizeof(got), cudaMemcpyDeviceToHost));
    CHECK(got == std::array<std::int32_t, 3>{1, 0, 1});

    // Slice 1: [3..6) -> [1, 1, 0]
    slice_token_validity(t_vcol, 2, 3, t_out, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), sizeof(got), cudaMemcpyDeviceToHost));
    CHECK(got == std::array<std::int32_t, 3>{1, 1, 0});
}

TEST_CASE("MoE poisoned validity and route domain - bf16_backend") {
    DeviceContext ctx(0);
    const MoeFfnSpec ffn{128, 128};
    for (int t : {4, 28, 128}) { check_poisoned_routes(ctx, ffn, ffn, t, t - 1); }
}

TEST_CASE("Split shared output requires an unscaled EP Write backend") {
    DeviceContext ctx(0);
    auto& registry = comm::MoeBackendRegistry::instance();
    Tensor second{};
    comm::MoeDispatchInput in{};
    in.split_shared_output = &second;
    for (const auto* name : {"local_resident", "local_offload", "ep_varlen_a2a"}) {
        INFO(name);
        auto backend = registry.find(name)->create({});
        for (bool graph : {false, true}) {
            in.graph_capture_mode = graph;
            CHECK_THROWS_AS(backend->dispatch_and_compute(in, {}, {}, {}, ctx.compute_view()),
                            std::invalid_argument);
        }
    }
}

TEST_CASE("EpDenseAgRs split shared contributions survive short slots and ZeroSource") {
    DeviceContext ctx(0), peer(0);
    constexpr int H = 128, I = 128, E = 2, T = 4;
    auto make = [&](int count, int n, int k, int seed) {
        return DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, count, n, k,
                                           seed, 0.1F);
    };
    auto gate   = make(E, 2 * I, H, 150);
    auto down   = make(E, H, I, 151);
    auto sg     = make(1, 2 * I, H, 152);
    auto sd     = make(1, H, I, 153);
    auto router = make(1, E, H, 154);
    ExpertBankDeviceView bank{gate.dev_matrix_view, down.dev_matrix_view, E, MemoryKind::Device, 0};
    DeviceBuffer x(0, T * H * 2);
    std::vector<std::uint16_t> hx(T * H);
    for (std::size_t i = 0; i < hx.size(); ++i) {
        hx[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 155, -0.5F, 0.5F));
    }
    x.copy_from_host(hx.data(), x.size());
    const auto plugin = comm::MoeBackendRegistry::instance().find("ep_dense_agrs");
    for (int local : {T, T - 1, 0}) {
        CAPTURE(local);
        auto mu     = std::make_shared<std::mutex>();
        auto rounds = std::make_shared<
            std::unordered_map<std::uint64_t, std::shared_ptr<SimulatedEpExchange>>>();
        auto run = [&](DeviceContext& device, unsigned rank, int n) {
            SimulatedEpGroup group(model::GroupId{8}, rank, mu, rounds);
            comm::MoeTopologySpec spec{};
            spec.ep_size             = 2;
            spec.ep_rank             = rank;
            spec.num_global_experts  = E;
            spec.hidden_size         = H;
            spec.intermediate_size   = I;
            spec.max_tokens_per_step = T;
            spec.shared              = {SharedExpertKind::Unscaled, {H, I}};
            spec.ep_group            = &group;
            spec.device_context      = &device;
            auto backend             = plugin->create(spec);
            backend->prepare(spec);
            DeviceBuffer ws(0, backend->workspace_bytes(spec));
            DeviceBuffer y(0, x.size()), z(0, x.size()), ref(0, x.size());
            auto view = [&](DeviceBuffer& buf) {
                return n ? make_dev_tensor(buf, DType::BF16, {H, n}) : Tensor{};
            };
            comm::MoeDispatchInput in{};
            in.hidden          = view(x);
            in.owned_count     = n;
            in.slot_tokens     = T;
            in.routing_weights = MoeRoutingInputs{router.dev_single_weight, {}};
            if (n) {
                in.shared_weights = SharedExpertWeights{sg.dev_single_weight, sd.dev_single_weight};
            }
            auto exec = device.compute_view();
            backend->dispatch_and_compute(in, bank, view(ref), ws.span(), exec);
            auto shared            = view(z);
            in.split_shared_output = &shared;
            in.graph_capture_mode  = true;
            backend->dispatch_and_compute(in, bank, view(y), ws.span(), exec);
            device.synchronize();
            REQUIRE(group.gather_hints.size() == 2);
            CHECK(group.gather_hints.back().graph_captured);
            CHECK(group.gather_hints.back().overlap == comm::CommOverlapMode::ConcurrentCompute);
            CHECK(group.reduce_hint.overlap == comm::CommOverlapMode::Exclusive);
            if (n == T) { CHECK(group.reduce_dst == y.data()); }
            if (!n) { return; }
            std::vector<std::uint16_t> a(n * H), b(n * H), c(n * H);
            y.copy_to_host(a.data(), a.size() * 2);
            z.copy_to_host(b.data(), b.size() * 2);
            ref.copy_to_host(c.data(), c.size() * 2);
            std::vector<double> sum;
            for (int i = 0; i < n * H; ++i) {
                sum.push_back(bf16_bits_to_float(a[i]) + bf16_bits_to_float(b[i]));
            }
            const auto metrics = compare_f64_vs_bf16(sum, c);
            CHECK(metrics.nonfinite == 0);
            CHECK(metrics.rel_l2 < 0.01);
        };
        auto other = std::async(std::launch::async, [&] { run(peer, 1, T); });
        run(ctx, 0, local);
        other.get();
    }
}

TEST_CASE("ReplicaGated replays one CUDA graph with new layer metadata and token counts") {
    DeviceContext ctx(0);
    const auto exec = ctx.compute_view();
    constexpr int E = 8, K = 4, H = 128, I = 64;
    for (const int tokens : {1, 24}) {
        const RoutedMoeSpec spec{{H, I}, E, K};
        auto gu = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, 2 * I,
                                              H, 811);
        auto dn =
            DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, H, I, 812);
        const ExpertBankDeviceView bank{gu.dev_matrix_view, dn.dev_matrix_view, E,
                                        MemoryKind::Device, 0};
        std::vector<std::uint16_t> x(H * tokens);
        for (unsigned i = 0; i < x.size(); ++i) {
            x[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 813, -0.5F, 0.5F));
        }
        std::vector<int> ids(tokens * K);
        std::vector<float> weights(tokens * K, 0.25F);
        for (int i = 0; i < tokens * K; ++i) { ids[i] = (i + i / K) % E; }
        DeviceBuffer dx(0, x.size() * 2), dy(0, x.size() * 2), dids(0, ids.size() * 4);
        DeviceBuffer dw(0, weights.size() * 4), dmeta(0, E * 4), dtokens(0, 4);
        dx.copy_from_host(x.data(), dx.size());
        dids.copy_from_host(ids.data(), dids.size());
        dw.copy_from_host(weights.data(), dw.size());
        const ExpertRoutes routes{make_dev_tensor(dids, DType::I32, {K, tokens}),
                                  make_dev_tensor(dw, DType::FP32, {K, tokens})};
        const ExpertSubset subset{ExpertSubsetKind::ReplicaGated,
                                  make_dev_tensor(dmeta, DType::U32, {E}),
                                  reinterpret_cast<const unsigned*>(dtokens.data())};
        DeviceBuffer scratch(0,
                             routed_moe_workspace_capacity_bytes(spec, {}, subset.kind, DType::BF16,
                                                                 MoeEpilogue::Write, 1, tokens));
        WorkspaceArena arena(scratch.span());
        Tensor y      = make_dev_tensor(dy, DType::BF16, {H, tokens});
        const auto tx = make_dev_tensor(dx, DType::BF16, {H, tokens});
        MoeExecOptions opts{};
        opts.global_token_offset = 37;
        DecodeGraphDefinition definition;
        definition.capture(cuda_stream_of(exec), [&] {
            routed_moe(tx, spec, {bank, {}}, routes, subset, {}, MoeEpilogue::Write, y, arena, exec,
                       opts);
        });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        std::vector<std::uint16_t> got(x.size());
        for (const auto& [global, replica] : std::array<std::pair<unsigned, unsigned>, 5>{
                 {{63, 0}, {64, 0}, {64, 1}, {63, 1}, {512, 0}}}) {
            INFO("tokens=" << tokens << " global=" << global << " replica=" << replica);
            std::array<unsigned, E> meta{};
            meta.fill(eplb::pack_replica_meta(replica, 3, 64));
            meta[1] = eplb::pack_replica_meta(0, 1, 0);
            meta[2] = eplb::pack_replica_meta(eplb::kReplicaAbsent, 1, 0);
            meta[3] = eplb::pack_replica_meta(1, 2, 0);
            dmeta.copy_from_host(meta.data(), dmeta.size());
            dtokens.copy_from_host(&global, 4);
            graph.launch(cuda_stream_of(exec));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            dy.copy_to_host(got.data(), dy.size());
            std::vector<double> ref;
            reference_routed_moe_f64(
                x.data(), tokens, spec, {&gu.host.parent, &dn.host.parent, nullptr, E}, ids.data(),
                weights.data(), subset.kind, meta.data(), {}, MoeEpilogue::Write, nullptr, nullptr,
                1, tokens, opts.global_token_offset, ref, nullptr, global);
            const auto metrics = compare_f64_vs_bf16(ref, got);
            CHECK(metrics.nonfinite == 0);
            CHECK(metrics.rel_l2 < 0.015);
        }
    }
}

TEST_CASE(
    "ReplicaGated DenseAgRs and VarlenA2A agree on every owner, output and source observation") {
    constexpr unsigned P = 3, E = 6, H = 128, I = 64, K = 3, offset = 79;
    std::array<DeviceContext, P> devices{DeviceContext(0), DeviceContext(0), DeviceContext(0)};
    auto& ctx = devices[0];
    auto gate =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, 2 * I, H, 703);
    auto ctrl =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 704);
    // With x[0]=1 the only active intermediate equals 1. A separate output channel
    // for every (rank, expert) makes the executing replica observable after combine.
    const auto one = float_to_bf16_bits_rn(1.0F);
    std::vector<std::uint16_t> gu(E * 2 * I * H), router(E * H);
    for (unsigned e = 0; e < E; ++e) {
        gu[e * 2 * I * H] = gu[(e * 2 + 1) * I * H] = one;
        router[e * H]                               = float_to_bf16_bits_rn(float(E - e));
    }
    gate.dev_buf.copy_from_host(gu.data(), gu.size() * 2);
    ctrl.dev_buf.copy_from_host(router.data(), router.size() * 2);
    std::array<DeviceSyntheticBank, P> down;
    for (unsigned r = 0; r < P; ++r) {
        down[r] =
            DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, E, H, I, 705);
        std::vector<std::uint16_t> dn(E * H * I);
        for (unsigned e = 0; e < E; ++e) { dn[(e * H + r * E + e) * I] = one; }
        down[r].dev_buf.copy_from_host(dn.data(), dn.size() * 2);
    }

    auto verify = [&](unsigned total, unsigned replicas, bool replicated, bool packed) {
        INFO("global=" << total << " max_r=" << replicas << " replicated=" << replicated
                       << " router=" << packed);
        const auto slot = replicated ? total : (total + P - 1) / P;
        std::array<eplb::EplbA2aHeader, E> headers{};
        std::vector<std::uint16_t> owners;
        for (unsigned e = 0; e < E; ++e) {
            headers[e].owner_offset = owners.size();
            headers[e].max_r        = replicas;
            headers[e].t_wake_div8  = eplb::encode_t_wake_div8(64);
            for (unsigned j = 0; j < replicas; ++j) { owners.push_back((e + j) % P); }
        }
        DeviceBuffer dh(0, sizeof(headers)), dr(0, owners.size() * 2), dt(0, 4);
        dh.copy_from_host(headers.data(), dh.size());
        dr.copy_from_host(owners.data(), dr.size());
        dt.copy_from_host(&total, 4);

        for (const auto* name : {"ep_dense_agrs", "ep_varlen_a2a"}) {
            CAPTURE(name);
            const auto plugin = comm::MoeBackendRegistry::instance().find(name);
            REQUIRE(plugin);
            auto mu     = std::make_shared<std::mutex>();
            auto rounds = std::make_shared<
                std::unordered_map<std::uint64_t, std::shared_ptr<SimulatedEpExchange>>>();
            struct Result {
                std::array<unsigned, E> hits{};
                unsigned count = 0;
                std::array<int, 4 * K> sample{};
                std::vector<std::uint16_t> output;
            };
            auto tokens = [&](unsigned r) {
                return replicated ? total : std::min(slot, total - std::min(total, r * slot));
            };
            auto expert = [&](unsigned r, unsigned t, unsigned k) {
                return packed ? k : ((replicated ? 0U : r) + t + k) % E;
            };
            auto run = [&](unsigned r) {
                auto& dev = devices[r];
                SimulatedEpGroup group(model::GroupId{10}, r, mu, rounds, P);
                comm::MoeTopologySpec spec{};
                spec.num_global_experts  = E;
                spec.hidden_size         = H;
                spec.intermediate_size   = I;
                spec.top_k               = K;
                spec.routing             = {H, E, K};
                spec.activation.kind     = MoeActivationKind::Relu2;
                spec.ep_size             = P;
                spec.ep_rank             = r;
                spec.ep_group            = &group;
                spec.ep_input_replicated = replicated;
                spec.device_context      = &dev;
                spec.max_tokens_per_step = slot;
                auto backend             = plugin->create(spec);
                backend->prepare(spec);
                DeviceBuffer ws(0, backend->workspace_bytes(spec));
                const ExpertBankDeviceView bank{gate.dev_matrix_view, down[r].dev_matrix_view, E,
                                                MemoryKind::Device, 0};
                std::array<unsigned, E> meta{};
                for (unsigned e = 0; e < E; ++e) {
                    const auto idx = (r + P - e % P) % P;
                    meta[e] = eplb::pack_replica_meta(idx < replicas ? idx : eplb::kReplicaAbsent,
                                                      replicas, 64);
                }
                DeviceBuffer dm(0, sizeof(meta)), hits(0, E * 4), count(0, 8), sample(0, 4 * K * 4);
                dm.copy_from_host(meta.data(), dm.size());
                const eplb::MoeLayerEplbView view{
                    reinterpret_cast<const unsigned*>(dm.data()),
                    reinterpret_cast<const eplb::EplbA2aHeader*>(dh.data()),
                    reinterpret_cast<const std::uint16_t*>(dr.data()),
                    reinterpret_cast<const unsigned*>(dt.data()),
                    E,
                    static_cast<unsigned>(owners.size()),
                    1,
                    0};
                hits.fill(0);
                count.fill(0);
                sample.fill(0);
                comm::MoeDispatchInput input{};
                input.eplb_view                        = &view;
                input.ep_input_replicated              = replicated;
                input.slot_tokens                      = slot;
                input.exec_options.global_token_offset = offset;
                input.exec_options.hit_counter         = {reinterpret_cast<unsigned*>(hits.data()),
                                                          nullptr,
                                                          E,
                                                          reinterpret_cast<unsigned*>(count.data()),
                                                          reinterpret_cast<int*>(sample.data()),
                                                          4};
                const int n                            = tokens(r);
                DeviceBuffer dx(0, H * slot * 2), dy(0, H * slot * 2);
                DeviceBuffer dids(0, K * slot * 4), dw(0, K * slot * 4);
                Tensor output{};
                if (packed) {
                    input.routing_weights = MoeRoutingInputs{ctrl.dev_single_weight, {}};
                }
                if (n) {
                    std::vector<std::uint16_t> x(n * H);
                    std::vector<int> ids(n * K);
                    std::vector<float> weights(n * K, 0.25F);
                    for (int t = 0; t < n; ++t) {
                        x[t * H] = one;
                        for (unsigned k = 0; k < K; ++k) { ids[t * K + k] = expert(r, t, k); }
                    }
                    dx.copy_from_host(x.data(), x.size() * 2);
                    input.hidden = make_dev_tensor(dx, DType::BF16, {H, n});
                    output       = make_dev_tensor(dy, DType::BF16, {H, n});
                    if (!packed) {
                        dids.copy_from_host(ids.data(), ids.size() * 4);
                        dw.copy_from_host(weights.data(), weights.size() * 4);
                        input.topk_ids     = make_dev_tensor(dids, DType::I32, {K, n});
                        input.topk_weights = make_dev_tensor(dw, DType::FP32, {K, n});
                    }
                } else {
                    input.owned_count = 0;
                }
                const auto status = backend->dispatch_and_compute(input, bank, output, ws.span(),
                                                                  dev.compute_view());
                REQUIRE_FALSE(status.overflowed);
                dev.synchronize();
                Result result{};
                hits.copy_to_host(result.hits.data(), hits.size());
                count.copy_to_host(&result.count, 4);
                sample.copy_to_host(result.sample.data(), sample.size());
                result.output.resize(n * H);
                if (n) { dy.copy_to_host(result.output.data(), result.output.size() * 2); }
                return result;
            };

            std::array<std::future<Result>, P> ranks;
            for (unsigned r = 0; r < P; ++r) { ranks[r] = std::async(std::launch::async, run, r); }
            std::array<unsigned, E> actual{}, expected{};
            unsigned observed = 0;
            const auto active = eplb::active_replica_count(total, replicas, 64);
            for (unsigned r = 0; r < P; ++r) {
                CAPTURE(r);
                const auto result = ranks[r].get();
                observed += result.count;
                for (unsigned e = 0; e < E; ++e) { actual[e] += result.hits[e]; }
                if (r == 0) {
                    std::array<int, 4 * K> want{};
                    want.fill(-1);
                    for (unsigned i = 0; i < std::min(4U, tokens(r)) * K; ++i) {
                        want[i] = expert(r, i / K, i % K);
                    }
                    CHECK(result.sample == want);
                }
                unsigned ownership_errors = 0;
                std::vector<double> reference(result.output.size());
                for (unsigned t = 0; t < tokens(r); ++t) {
                    const unsigned global = offset + (replicated ? 0 : r * slot) + t;
                    for (unsigned k = 0; k < K; ++k) {
                        const auto e = expert(r, t, k);
                        if (!replicated || r == 0) { ++expected[e]; }
                        const auto owner = (e + moe_bucket32(global, e) % active) % P;
                        const auto pos   = t * H + owner * E + e;
                        reference[pos] =
                            packed ? std::exp(-double(k)) / (1 + std::exp(-1.) + std::exp(-2.))
                                   : 0.25;
                    }
                }
                for (std::size_t i = 0; i < reference.size(); ++i) {
                    ownership_errors +=
                        (reference[i] > 0) != (bf16_bits_to_float(result.output[i]) > 0);
                }
                CHECK(ownership_errors == 0U);
                const auto metrics = compare_f64_vs_bf16(reference, result.output);
                CHECK(metrics.nonfinite == 0);
                CHECK(metrics.rel_l2 < 0.01);
            }
            CHECK(observed == total);
            CHECK(actual == expected);
        }
    };
    for (const bool replicated : {false, true}) {
        for (const unsigned total : {1U, 64U, 512U, 4096U}) {
            for (const unsigned replicas : {1U, 2U, 3U}) {
                verify(total, replicas, replicated, false);
            }
        }
        verify(64, 3, replicated, true);
    }
}
