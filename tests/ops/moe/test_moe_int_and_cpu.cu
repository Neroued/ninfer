#include "ninfer/eplb/types.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "moe_test_helpers.cuh"
#include "ninfer/core/task_pool.h"
#include "ninfer/ops/moe/moe.h"
#include "common/target_hardware.h"

#include <doctest.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

void run_int_gpu_case(DeviceContext& ctx, std::int32_t H, std::int32_t I, std::int32_t E,
                      std::int32_t K, std::int32_t T, QType gu_q, QType dn_q,
                      MoeActivationSpec act, ExpertSubsetKind subset_kind, MoeEpilogue epilogue,
                      DType out_dtype, bool with_shared, bool with_indexed_absent, bool test_graph,
                      bool check_cpu_match, std::uint64_t seed, bool shared_q8 = false) {
    const std::int32_t phys_e = with_indexed_absent ? (E - 2) : E;
    auto gu_bank = DeviceSyntheticBank::create(ctx, gu_q, QuantLayout::RowSplit, phys_e, 2 * I, H,
                                               seed + 1, 0.25F);
    auto dn_bank = DeviceSyntheticBank::create(ctx, dn_q, QuantLayout::RowSplit, phys_e, H, I,
                                               seed + 2, 0.25F);

    std::vector<std::uint32_t> h_perm(E);
    for (std::int32_t e = 0; e < E; ++e) {
        h_perm[e] = with_indexed_absent
                        ? ((e < phys_e) ? static_cast<std::uint32_t>(phys_e - 1 - e) : UINT32_MAX)
                        : static_cast<std::uint32_t>(e);
    }
    DeviceBuffer d_perm;
    if (with_indexed_absent) {
        d_perm = DeviceBuffer(ctx.device_id(), h_perm.size() * 4);
        CUDA_CHECK(cudaMemcpy(d_perm.data(), h_perm.data(), d_perm.size(), cudaMemcpyHostToDevice));
        gu_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());
        dn_bank.dev_matrix_view.expert_indices =
            reinterpret_cast<const std::uint32_t*>(d_perm.data());
    }

    DeviceSyntheticBank sh_gu, sh_dn;
    const auto sh_gu_q = shared_q8 ? QType::Q8_G32_FP16 : gu_q;
    const auto sh_dn_q = shared_q8 ? QType::Q8_G32_FP16 : dn_q;
    if (with_shared) {
        sh_gu = DeviceSyntheticBank::create(ctx, sh_gu_q, QuantLayout::RowSplit, 1, 2 * I, H, seed + 10, 0.2F);
        sh_dn = DeviceSyntheticBank::create(ctx, sh_dn_q, QuantLayout::RowSplit, 1, H, I, seed + 11, 0.2F);
    }

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * H);
    for (auto& v : h_x) {
        v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 3, -0.7F, 0.7F));
    }

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(T) * K);
    std::vector<float> h_wts(static_cast<std::size_t>(T) * K);
    for (std::int32_t t = 0; t < T; ++t) {
        float sum = 0.0F;
        for (std::int32_t j = 0; j < K; ++j) {
            h_ids[t * K + j] = (t * 5 + j * 3) % E;
            h_wts[t * K + j] = 0.2F + 0.1F * static_cast<float>(j % 4);
            sum += h_wts[t * K + j];
        }
        for (std::int32_t j = 0; j < K; ++j) { h_wts[t * K + j] /= sum; }
    }

    std::vector<std::uint32_t> h_mask(E, 0U);
    if (subset_kind == ExpertSubsetKind::ReplicaGated) {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = eplb::pack_replica_meta(e % 2, 2, 0); }
    } else {
        for (std::int32_t e = 0; e < E; ++e) { h_mask[e] = (e % 3 == 0) ? 1U : 0U; }
    }
    std::vector<float> h_sh_coeff(T, 0.8F);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * 4);
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * 4);
    DeviceBuffer d_mask(ctx.device_id(), h_mask.size() * 4);
    DeviceBuffer d_hits(ctx.device_id(), static_cast<std::size_t>(E) * 4);
    DeviceBuffer d_shc(ctx.device_id(), h_sh_coeff.size() * 4);
    DeviceBuffer d_out(ctx.device_id(), static_cast<std::size_t>(T) * H * dtype_size(out_dtype));

    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids.data(), h_ids.data(), d_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts.data(), h_wts.data(), d_wts.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask.data(), h_mask.data(), d_mask.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits.data(), 0, d_hits.size()));
    CUDA_CHECK(cudaMemcpy(d_shc.data(), h_sh_coeff.data(), d_shc.size(), cudaMemcpyHostToDevice));

    std::vector<double> h_res_f64(static_cast<std::size_t>(T) * H, 0.0);
    std::vector<std::uint16_t> h_res_bf16(h_res_f64.size(), 0);
    std::vector<float> h_res_fp32(h_res_f64.size(), 0.0F);
    if (epilogue == MoeEpilogue::AddResidual) {
        if (out_dtype == DType::BF16) {
            for (std::size_t i = 0; i < h_res_bf16.size(); ++i) {
                h_res_bf16[i] = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed + 99, -0.4F, 0.4F));
                h_res_f64[i]  = static_cast<double>(bf16_bits_to_float(h_res_bf16[i]));
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res_bf16.data(), d_out.size(), cudaMemcpyHostToDevice));
        } else {
            for (std::size_t i = 0; i < h_res_fp32.size(); ++i) {
                h_res_fp32[i] = test_util::uniform_f32(seq++, seed + 99, -0.4F, 0.4F);
                h_res_f64[i]  = static_cast<double>(h_res_fp32[i]);
            }
            CUDA_CHECK(cudaMemcpy(d_out.data(), h_res_fp32.data(), d_out.size(), cudaMemcpyHostToDevice));
        }
    }

    RoutedMoeSpec spec{};
    spec.experts            = E;
    spec.top_k              = K;
    spec.ffn.hidden         = H;
    spec.ffn.intermediate   = I;
    spec.ffn.gate_up_qtype  = gu_q;
    spec.ffn.down_qtype     = dn_q;
    spec.ffn.gate_up_layout = QuantLayout::RowSplit;
    spec.ffn.down_layout    = QuantLayout::RowSplit;
    spec.ffn.activation     = act;

    SharedExpertSpec sh_spec{};
    SharedExpertTerm sh_term{};
    if (with_shared) {
        sh_spec.kind            = SharedExpertKind::Scaled;
        sh_spec.ffn             = spec.ffn;
        sh_spec.ffn.gate_up_qtype = sh_gu_q;
        sh_spec.ffn.down_qtype    = sh_dn_q;
        sh_term.kind            = SharedExpertKind::Scaled;
        sh_term.weights.gate_up = sh_gu.dev_single_weight;
        sh_term.weights.down    = sh_dn.dev_single_weight;
        sh_term.coefficients    = make_dev_tensor(d_shc, DType::FP32, {T});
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

    if (test_graph) {
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        routed_moe(t_x, spec, experts, routes, subset, sh_term, epilogue, t_out, ws, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    HostMoeBankRef hbank{&gu_bank.host.parent, &dn_bank.host.parent,
                         with_indexed_absent ? h_perm.data() : nullptr, static_cast<std::uint32_t>(E)};
    HostSharedExpertRef hsh{with_shared ? SharedExpertKind::Scaled : SharedExpertKind::None,
                            with_shared ? &sh_gu.host.parent : nullptr,
                            with_shared ? &sh_dn.host.parent : nullptr,
                            with_shared ? h_sh_coeff.data() : nullptr, act};

    std::vector<double> ref_out;
    std::vector<std::uint32_t> ref_hits;
    reference_routed_moe_f64(h_x.data(), T, spec, hbank, h_ids.data(), h_wts.data(), subset_kind,
                             h_mask.data(), hsh, epilogue,
                             epilogue == MoeEpilogue::AddResidual ? h_res_f64.data() : nullptr,
                             nullptr, 1, static_cast<std::uint32_t>(T), 0U, ref_out, &ref_hits);

    CompareMetrics m{};
    std::vector<std::uint16_t> gpu_bf16;
    if (out_dtype == DType::BF16) {
        gpu_bf16.resize(ref_out.size());
        CUDA_CHECK(cudaMemcpy(gpu_bf16.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        m = compare_f64_vs_bf16(ref_out, gpu_bf16);
    } else {
        std::vector<float> got(ref_out.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        m = compare_f64_vs_fp32(ref_out, got);
    }

    CHECK(m.nonfinite == 0);
    INFO("seed=" << seed << " T=" << T << " I=" << I << " gu=" << int(gu_q) << " dn=" << int(dn_q) << " cos=" << m.cosine << " rel_l2=" << m.rel_l2);
    CHECK(m.cosine > 0.999);
    CHECK(m.rel_l2 < 2.5e-2);

    if (subset_kind != ExpertSubsetKind::None) {
        std::vector<std::uint32_t> got_hits(E);
        CUDA_CHECK(cudaMemcpy(got_hits.data(), d_hits.data(), d_hits.size(), cudaMemcpyDeviceToHost));
        int hdiff = 0;
        for (std::int32_t e = 0; e < E; ++e) {
            if (got_hits[e] != ref_hits[e]) { ++hdiff; }
        }
        CHECK(hdiff == 0);
    }

    // Optional GPU vs CPU offload direct cross-check!
    if (check_cpu_match && !with_shared && !with_indexed_absent && out_dtype == DType::BF16) {
        const std::size_t cws_cap = cpu_routed_moe_workspace_capacity_bytes(spec, subset_kind, 1, T);
        std::vector<std::byte> cws_buf(std::max<std::size_t>(cws_cap, 256));
        WorkspaceArena cws(MemorySpan{cws_buf.data(), cws_buf.size(), MemoryKind::Cpu, -1});
        std::vector<float> cpu_out(ref_out.size(), 0.0F);
        Tensor cx(MemorySpan{reinterpret_cast<std::byte*>(h_x.data()), h_x.size() * 2, MemoryKind::Cpu, -1},
                  DType::BF16, {H, T});
        Tensor co(MemorySpan{reinterpret_cast<std::byte*>(cpu_out.data()), cpu_out.size() * 4, MemoryKind::Cpu, -1},
                  DType::FP32, {H, T});
        ExpertRoutes cr{
            Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_ids.data()), h_ids.size() * 4, MemoryKind::Cpu, -1},
                   DType::I32, {K, T}),
            Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_wts.data()), h_wts.size() * 4, MemoryKind::Cpu, -1},
                   DType::FP32, {K, T}),
        };
        ExpertSubset cs{
            subset_kind,
            (subset_kind == ExpertSubsetKind::MaskOnes || subset_kind == ExpertSubsetKind::MaskZeros ||
             subset_kind == ExpertSubsetKind::ReplicaGated)
                ? Tensor(MemorySpan{reinterpret_cast<std::byte*>(h_mask.data()), h_mask.size() * 4, MemoryKind::Cpu, -1},
                         DType::U32, {E})
                : Tensor{},
        };
        TaskPoolOptions tp_opts{};
        tp_opts.threads        = 4;
        tp_opts.queue_capacity = 64;
        TaskPool pool(tp_opts);
        cpu_routed_moe(cx, spec, CpuMoeExpertsView{gu_bank.host_bank_view(), dn_bank.host_bank_view()},
                       cr, cs, co, cws, CpuExecutionView{&pool, 4});
        pool.shutdown();

        std::vector<double> cpu_f64(cpu_out.size());
        for (std::size_t i = 0; i < cpu_out.size(); ++i) {
            cpu_f64[i] = static_cast<double>(cpu_out[i]) +
                         (epilogue == MoeEpilogue::AddResidual ? h_res_f64[i] : 0.0);
        }
        const auto cross = compare_f64_vs_bf16(cpu_f64, gpu_bf16);
        CHECK(cross.nonfinite == 0);
        CHECK(cross.cosine > 0.999);
        CHECK(cross.rel_l2 < 2.5e-2);
    }
}

} // namespace

TEST_CASE("GPU Groupwise-Int (Q4/Q5/Q6/Q8 & Mixed) MoE and GPU-vs-CPU Offload cross-check") {
    if (!common::target_capabilities().supports_moe_qtype(QType::Q4_G64_FP16)) { return; }
    DeviceContext ctx(0);

    // Cover eight routed experts and a fused Q8 shared expert with and without PDL.
    for (int t : {1, 4}) {
        run_int_gpu_case(ctx, 256, 128, 16, 8, t, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
                         {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                         DType::BF16, true, false, true, false, 107, true);
    }
    // 1. Q4 + Q4: Decode T=1 + Grouped T=20 + Atomic T=72 + Shared + Graph
    run_int_gpu_case(ctx, 256, 128, 8, 2, 1, QType::Q4_G64_FP16, QType::Q4_G64_FP16,
                     {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All, MoeEpilogue::Write,
                     DType::BF16, true, false, false, false, 101);
    run_int_gpu_case(ctx, 256, 128, 8, 2, 4, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
                     {MoeActivationKind::SwiGlu}, ExpertSubsetKind::MaskOnes,
                     MoeEpilogue::AddResidual, DType::BF16, false, false, true, true, 102);
    run_int_gpu_case(ctx, 256, 320, 8, 2, 20, QType::Q4_G64_FP16, QType::Q6_G64_FP16,
                     {MoeActivationKind::ClampedSwiGlu, 7.0F}, ExpertSubsetKind::All,
                     MoeEpilogue::Write, DType::BF16, true, false, false, false, 103);
    run_int_gpu_case(ctx, 256, 320, 8, 2, 4, QType::Q4_G64_FP16, QType::Q6_G64_FP16,
                     {MoeActivationKind::SwiGlu}, ExpertSubsetKind::All,
                     MoeEpilogue::Write, DType::BF16, false, false, false, true, 1031);
    run_int_gpu_case(ctx, 256, 128, 8, 2, 72, QType::Q5_G64_FP16, QType::Q5_G64_FP16,
                     {MoeActivationKind::SoftcappedSwiGlu, 0.0F, 15.0F, 15.0F},
                     ExpertSubsetKind::ReplicaGated, MoeEpilogue::AddResidual, DType::FP32, false,
                     true, false, false, 104);
    run_int_gpu_case(ctx, 256, 128, 8, 2, 20, QType::Q6_G64_FP16, QType::Q8_G32_FP16,
                     {MoeActivationKind::GeGlu}, ExpertSubsetKind::MaskZeros, MoeEpilogue::Write,
                     DType::BF16, false, false, false, true, 105);
    run_int_gpu_case(ctx, 256, 128, 8, 2, 4, QType::Q8_G32_FP16, QType::Q8_G32_FP16,
                     {MoeActivationKind::Relu2}, ExpertSubsetKind::All, MoeEpilogue::Write,
                     DType::BF16, true, false, false, false, 106);
}

TEST_CASE("fused integer MoE concurrent stream submission and simultaneous graph replay") {
    if (!common::target_capabilities().supports_moe_qtype(QType::Q8_G32_FP16)) { return; }
    DeviceContext ctx(0);
    constexpr int H = 128, I = 128, shared_i = 1024, E = 8, K = 2, T = 4;
    constexpr int replays = 4;
    constexpr auto qt = QType::Q8_G32_FP16;
    constexpr auto layout = QuantLayout::RowSplit;
    FusedMoeSpec spec{};
    spec.routing = {H, E, K, MoeRoutingKind::TopKSoftmax, true};
    spec.routed = {{H, I, qt, qt, layout, layout}, E, K};
    spec.shared = {SharedExpertKind::Scaled, {H, shared_i, qt, qt, layout, layout}};
    auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E + 1, H, 901);
    auto gu = DeviceSyntheticBank::create(ctx, qt, layout, E, 2 * I, H, 902);
    auto dn = DeviceSyntheticBank::create(ctx, qt, layout, E, H, I, 903);
    auto shared_gu = DeviceSyntheticBank::create(ctx, qt, layout, 1, 2 * shared_i, H, 904);
    auto shared_dn = DeviceSyntheticBank::create(ctx, qt, layout, 1, H, shared_i, 905);
    FusedMoeWeights weights{};
    weights.routing.control = ctrl.dev_single_weight;
    weights.routed.bank = {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, 0};
    weights.shared = {shared_gu.dev_single_weight, shared_dn.dev_single_weight};
    const auto capacity = fused_moe_workspace_capacity_bytes(
        spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, T, T);

    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    // Give each stream different inputs and an exact-size workspace. Keep
    // both captures open across submission to expose cross-capture events.
    std::barrier rendezvous(2);
    auto submit = [&](int seed) {
        try {
            ctx.bind_to_current_thread();
            DeviceStream stream(ctx);
            const auto exec = stream.view();
            const auto s = cuda_stream_of(exec);
            constexpr auto bytes = T * H * sizeof(std::uint16_t);
            DeviceBuffer dx(0, bytes), dy(0, bytes), scratch(0, capacity), results(0, bytes * (1 + replays));
            WorkspaceArena ws(scratch.span());
            Tensor x = make_dev_tensor(dx, DType::BF16, {H, T});
            Tensor y = make_dev_tensor(dy, DType::BF16, {H, T});
            std::vector<std::uint16_t> input(H * T);
            for (std::size_t i = 0; i < input.size(); ++i) {
                input[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, seed, -0.7F, 0.7F));
            }
            CUDA_CHECK(cudaMemcpyAsync(dx.data(), input.data(), bytes, cudaMemcpyHostToDevice, s));
            auto launch = [&] {
                fused_moe(x, spec, weights, {}, MoeEpilogue::Write, y, ws, exec);
            };
            rendezvous.arrive_and_wait();
            auto invalid = weights;
            invalid.routing.control = {};
            try {
                fused_moe(x, spec, invalid, {}, MoeEpilogue::Write, y, ws, exec);
                throw std::runtime_error("missing routing control was accepted");
            } catch (const std::invalid_argument&) {
                // The same scratch must be reusable after a failed submission.
            }
            launch();
            CUDA_CHECK(cudaMemcpyAsync(results.data(), y.data, bytes, cudaMemcpyDeviceToDevice, s));
            cudaGraph_t graph{};
            cudaGraphExec_t graph_exec{};
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            rendezvous.arrive_and_wait();
            // Reuse the same fork and join dependencies for consecutive layers.
            launch();
            CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0, capacity, s));
            launch();
            rendezvous.arrive_and_wait();
            CUDA_CHECK(cudaStreamEndCapture(s, &graph));
            rendezvous.arrive_and_wait();
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            // Re-record the dependencies in eager mode before replaying the graph.
            launch();
            rendezvous.arrive_and_wait();
            for (int i = 1; i <= replays; ++i) {
                CUDA_CHECK(cudaMemsetAsync(y.data, 0, bytes, s));
                CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0, capacity, s));
                CUDA_CHECK(cudaGraphLaunch(graph_exec, s));
                CUDA_CHECK(cudaMemcpyAsync(results.data() + i * bytes, y.data, bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            std::vector<std::uint16_t> got(H * T * (1 + replays));
            CUDA_CHECK(cudaMemcpy(got.data(), results.data(), results.size(), cudaMemcpyDeviceToHost));
            return std::pair{std::move(input), std::move(got)};
        } catch (...) {
            rendezvous.arrive_and_drop();
            throw;
        }
    };
    auto first = std::async(std::launch::async, submit, 910);
    auto second = std::async(std::launch::async, submit, 911);
    for (auto* task : {&first, &second}) {
        auto [input, outputs] = task->get();
        std::vector<int> ids;
        std::vector<float> coeff, gate;
        reference_route_tokens_f64(input.data(), T, spec.routing,
                                   reinterpret_cast<const std::uint16_t*>(ctrl.host.storage.data()),
                                   nullptr, nullptr, 1, T, ids, coeff, &gate);
        const HostMoeBankRef bank{&gu.host.parent, &dn.host.parent, nullptr, E};
        const HostSharedExpertRef shared{spec.shared.kind, &shared_gu.host.parent,
                                         &shared_dn.host.parent, gate.data(), spec.shared.ffn.activation};
        std::vector<double> ref;
        reference_routed_moe_f64(input.data(), T, spec.routed, bank, ids.data(), coeff.data(),
                                 ExpertSubsetKind::All, nullptr, shared, MoeEpilogue::Write, nullptr,
                                 nullptr, 1, T, 0, ref);
        for (int i = 0; i <= replays; ++i) {
            INFO("submission=" << i);
            const auto start = outputs.begin() + i * T * H;
            const std::vector<std::uint16_t> got(start, start + T * H);
            const auto m = compare_f64_vs_bf16(ref, got);
            CHECK(m.nonfinite == 0);
            CHECK(m.rel_l2 < 0.015);
            CHECK(m.cosine > 0.9995);
        }
    }
}

TEST_CASE("MoE poisoned validity and route domain - int_and_cpu") {
    DeviceContext ctx(0);
    const MoeFfnSpec ffn{128, 128, QType::Q4_G64_FP16, QType::Q5_G64_FP16,
                         QuantLayout::RowSplit, QuantLayout::RowSplit};
    const MoeFfnSpec q8{128, 128, QType::Q8_G32_FP16, QType::Q8_G32_FP16,
                        QuantLayout::RowSplit, QuantLayout::RowSplit};
    const auto& caps = common::target_capabilities();
    if (!caps.supports_moe(ffn.gate_up_qtype, ffn.gate_up_layout) ||
        !caps.supports_moe(ffn.down_qtype, ffn.down_layout)) {
        MESSAGE("Unsupported MoE Q4/Q5 RowSplit formats");
        return;
    }
    if (caps.supports_moe(q8.gate_up_qtype, q8.gate_up_layout)) {
        for (int t : {4, 28, 128}) { check_poisoned_routes(ctx, ffn, q8, t, t - 1); }
    }
    check_poisoned_routes(ctx, ffn, ffn, 4, 3);
    // Capacity crosses the 48 MiB FP32 sum boundary on RTX 5090. Keep a
    // short active prefix so the padded tail dominates the packed combine.
    auto wide = ffn;
    wide.hidden = 1024;
    check_poisoned_routes(ctx, wide, {}, 12292, 7);
}

TEST_CASE("fused integer MoE with fused Q8 shared matches eager under poisoned CUDA Graph replays") {
    if (!common::target_capabilities().supports_moe_qtype(QType::Q4_G64_FP16)) { return; }
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);

    constexpr int H = 2048, I = 512, E = 64, K = 8;
    constexpr int kReplays = 10;
    FusedMoeSpec spec{};
    spec.routing = {H, E, K, MoeRoutingKind::TopKSoftmax, true};
    spec.routed  = {{H, I, QType::Q4_G64_FP16, QType::Q5_G64_FP16, QuantLayout::RowSplit,
                     QuantLayout::RowSplit},
                    E,
                    K};
    spec.shared  = {SharedExpertKind::Scaled,
                    {H, I, QType::Q8_G32_FP16, QType::Q8_G32_FP16, QuantLayout::RowSplit,
                     QuantLayout::RowSplit}};

    auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E + 1, H,
                                            1101, 0.2F);
    auto gu = DeviceSyntheticBank::create(ctx, QType::Q4_G64_FP16, QuantLayout::RowSplit, E, 2 * I,
                                          H, 1102, 0.25F);
    auto dn = DeviceSyntheticBank::create(ctx, QType::Q5_G64_FP16, QuantLayout::RowSplit, E, H, I,
                                          1103, 0.25F);
    auto sh_gu = DeviceSyntheticBank::create(ctx, QType::Q8_G32_FP16, QuantLayout::RowSplit, 1,
                                             2 * I, H, 1104, 0.25F);
    auto sh_dn = DeviceSyntheticBank::create(ctx, QType::Q8_G32_FP16, QuantLayout::RowSplit, 1, H,
                                             I, 1105, 0.25F);

    FusedMoeWeights weights{};
    weights.routing.control = ctrl.dev_single_weight;
    weights.routed.bank     = {gu.dev_matrix_view, dn.dev_matrix_view, E, MemoryKind::Device, 0};
    weights.shared          = {sh_gu.dev_single_weight, sh_dn.dev_single_weight};

    const std::size_t ws_cap = fused_moe_workspace_capacity_bytes(
        spec, ExpertSubsetKind::All, DType::BF16, MoeEpilogue::Write, 1, 4);
    DeviceBuffer d_ws(ctx.device_id(), std::max<std::size_t>(ws_cap, 256));
    WorkspaceArena ws(d_ws.span());

    for (int T : {1, 2, 4}) {
        const std::size_t elems = static_cast<std::size_t>(H) * T;
        const std::size_t bytes = elems * sizeof(std::uint16_t);
        std::vector<std::uint16_t> h_x(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            h_x[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 1200 + T, -0.7F, 0.7F));
        }
        DeviceBuffer d_x(ctx.device_id(), bytes);
        DeviceBuffer d_eager(ctx.device_id(), bytes);
        DeviceBuffer d_graph(ctx.device_id(), bytes);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), bytes, cudaMemcpyHostToDevice));
        Tensor tx      = make_dev_tensor(d_x, DType::BF16, {H, T});
        Tensor t_eager = make_dev_tensor(d_eager, DType::BF16, {H, T});
        Tensor t_graph = make_dev_tensor(d_graph, DType::BF16, {H, T});

        CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0x5A, d_ws.size(), stream));
        fused_moe(tx, spec, weights, {}, MoeEpilogue::Write, t_eager, ws, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint16_t> eager_out(elems);
        CUDA_CHECK(cudaMemcpy(eager_out.data(), d_eager.data(), bytes, cudaMemcpyDeviceToHost));
        std::vector<double> eager_ref(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            eager_ref[i] = static_cast<double>(common::bf16_bits_to_float(eager_out[i]));
        }

        cudaGraph_t graph{};
        cudaGraphExec_t gexec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        fused_moe(tx, spec, weights, {}, MoeEpilogue::Write, t_graph, ws, exec);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));

        std::vector<std::uint16_t> got(elems);
        for (int r = 0; r < kReplays; ++r) {
            CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0x5A, d_ws.size(), stream));
            CUDA_CHECK(cudaMemsetAsync(d_graph.data(), 0x5A, bytes, stream));
            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got.data(), d_graph.data(), bytes, cudaMemcpyDeviceToHost));
            const auto m = compare_f64_vs_bf16(eager_ref, got);
            INFO("T=" << T << " replay=" << r << " rel_l2=" << m.rel_l2);
            CHECK(m.nonfinite == 0);
            CHECK(m.rel_l2 < 1.0e-3);
        }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
    }
}
