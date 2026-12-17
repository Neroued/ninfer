#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "moe_test_helpers.cuh"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <doctest.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::test::moe_util;

namespace {

void check_routing_case(DeviceContext& ctx, const MoeRoutingSpec& spec, std::int32_t T,
                        std::uint64_t seed, bool test_validity, bool test_graph) {
    const std::int32_t H = spec.hidden;
    const std::int32_t E = spec.experts;
    const std::int32_t K = spec.top_k;
    const std::int32_t ctrl_rows =
        E + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);

    std::uint64_t seq = 0;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T);
    for (auto& v : h_x) v = float_to_bf16_bits_rn(test_util::uniform_f32(seq++, seed, -0.6F, 0.6F));
    auto d_ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1,
                                              ctrl_rows, H, seed + 17, 0.35F);

    std::vector<float> h_bias(E, 0.0F);
    for (auto& b : h_bias) b = test_util::uniform_f32(seq++, seed + 33, -0.15F, 0.15F);

    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    DeviceBuffer d_bias(ctx.device_id(), h_bias.size() * 4);
    CUDA_CHECK(cudaMemcpy(d_bias.data(), h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));

    DeviceBuffer d_ids(ctx.device_id(), static_cast<std::size_t>(K) * T * 4);
    DeviceBuffer d_wts(ctx.device_id(), static_cast<std::size_t>(K) * T * 4);
    DeviceBuffer d_sh(ctx.device_id(), static_cast<std::size_t>(T) * 4);

    Tensor t_x     = make_dev_tensor(d_x, DType::BF16, {H, T});
    Tensor t_bias  = make_dev_tensor(d_bias, DType::FP32, {E});
    Tensor t_ids   = make_dev_tensor(d_ids, DType::I32, {K, T});
    Tensor t_wts   = make_dev_tensor(d_wts, DType::FP32, {K, T});
    Tensor t_sh    = make_dev_tensor(d_sh, DType::FP32, {T});

    MoeRoutingInputs inputs{};
    inputs.control = d_ctrl.dev_single_weight;
    if (spec.kind != MoeRoutingKind::TopKSoftmax) { inputs.correction_bias = t_bias; }

    const std::size_t ws_bytes = route_tokens_workspace_capacity_bytes(spec, 1, T);
    DeviceBuffer d_ws(ctx.device_id(), ws_bytes);
    WorkspaceArena ws(d_ws.span());

    MoeExecOptions opts{};
    std::vector<std::int32_t> h_valid;
    DeviceBuffer d_valid;
    std::int32_t w_per_row = 1;
    if (test_validity && T >= 4 && (T % 4) == 0) {
        w_per_row = 4;
        const int P = T / w_per_row;
        h_valid.resize(P);
        for (int p = 0; p < P; ++p) h_valid[p] = (p % 2 == 0) ? 2 : 4;
        d_valid = DeviceBuffer(ctx.device_id(), h_valid.size() * 4);
        CUDA_CHECK(cudaMemcpy(d_valid.data(), h_valid.data(), h_valid.size() * 4, cudaMemcpyHostToDevice));
        opts.validity.valid_columns =
            make_dev_tensor(d_valid, DType::I32, {P});
        opts.validity.stride_per_row = w_per_row;
    }

    ExpertRoutes routes{t_ids, t_wts};
    auto exec = ctx.compute_view();
    // H2D copies above ran on the default stream; make them visible to the non-blocking compute stream.
    CUDA_CHECK(cudaDeviceSynchronize());

    if (test_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeRelaxed));
        route_tokens(t_x, spec, inputs, routes, spec.has_shared_gate ? &t_sh : nullptr, ws, exec, opts);
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        route_tokens(t_x, spec, inputs, routes, spec.has_shared_gate ? &t_sh : nullptr, ws, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    std::vector<std::int32_t> got_ids(static_cast<std::size_t>(K) * T);
    std::vector<float> got_wts(static_cast<std::size_t>(K) * T);
    std::vector<float> got_sh(T, 0.0F);
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.data(), got_ids.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts.data(), got_wts.size() * 4, cudaMemcpyDeviceToHost));
    if (spec.has_shared_gate) {
        CUDA_CHECK(cudaMemcpy(got_sh.data(), d_sh.data(), got_sh.size() * 4, cudaMemcpyDeviceToHost));
    }

    std::vector<std::int32_t> ref_ids;
    std::vector<float> ref_wts, ref_sh;
    reference_route_tokens_f64(
        h_x.data(), T, spec, reinterpret_cast<const std::uint16_t*>(d_ctrl.host.storage.data()),
        spec.kind != MoeRoutingKind::TopKSoftmax ? h_bias.data() : nullptr,
        h_valid.empty() ? nullptr : h_valid.data(), w_per_row, static_cast<std::uint32_t>(T),
        ref_ids, ref_wts, spec.has_shared_gate ? &ref_sh : nullptr);

    int id_mismatch = 0;
    double max_w_err = 0.0, max_sh_err = 0.0;
    for (std::size_t i = 0; i < ref_ids.size(); ++i) {
        if (got_ids[i] != ref_ids[i]) { ++id_mismatch; }
        const double e = std::fabs(static_cast<double>(got_wts[i]) - static_cast<double>(ref_wts[i]));
        if (e > max_w_err) { max_w_err = e; }
    }
    if (spec.has_shared_gate) {
        for (int t = 0; t < T; ++t) {
            const double e = std::fabs(static_cast<double>(got_sh[t]) - static_cast<double>(ref_sh[t]));
            if (e > max_sh_err) { max_sh_err = e; }
        }
    }
    CHECK(id_mismatch == 0);
    CHECK(max_w_err < 1e-3);
    CHECK(max_sh_err < 1e-3);
}

} // namespace

TEST_CASE("GPU MoE route_tokens matches FP64 reference across all 3 policies, shapes, validity, and Graph") {
    DeviceContext ctx(0);
    // 1. Qwen3.5 TopKSoftmax + shared_gate across T=1 (GEMV), T=4 (TokenTile), T=8, T=32 (BF16 MMA)
    MoeRoutingSpec qwen{256, 64, 8, MoeRoutingKind::TopKSoftmax, true, true, 1.0F, 1e-20F, 1, 1};
    for (int T : {1, 4, 8, 32}) {
        check_routing_case(ctx, qwen, T, 1000 + T, T == 8, T == 4 || T == 32);
    }
    // 2. GLM5Next TopKSigmoid with correction_bias (E=288 non-power-of-2!)
    MoeRoutingSpec glm{512, 288, 8, MoeRoutingKind::TopKSigmoid, false, true, 2.5F, 1e-20F, 1, 1};
    for (int T : {1, 6, 40}) {
        check_routing_case(ctx, glm, T, 2000 + T, false, T == 40);
    }
    glm.hidden = 1024;
    for (int T : {1, 2, 17, 33, 65, 129, 257, 513, 768}) {
        check_routing_case(ctx, glm, T, 2100 + T, false, true);
    }
    // 3. DeepSeek GroupLimitedTopK (E=128, 8 groups, top 4 groups, K=8)
    MoeRoutingSpec ds{256, 128, 8, MoeRoutingKind::GroupLimitedTopK, false, true, 2.5F, 1e-20F, 8, 4};
    for (int T : {1, 5, 24}) {
        check_routing_case(ctx, ds, T, 3000 + T, T == 24, T == 24);
    }
}

TEST_CASE("MoE poisoned router rejects non-finite logits and writes every inactive slot") {
    using namespace ninfer::test_poison;
    DeviceContext ctx(0);
    const auto exec = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    struct Case {
        int tokens, experts, k, hidden;
        MoeRoutingKind kind;
        bool renormalize;
    };
    constexpr auto softmax = MoeRoutingKind::TopKSoftmax;
    for (auto [T, E, K, H, kind, renorm] :
         {Case{1, 64, 4, 128, softmax, true}, Case{4, 288, 8, 128, softmax, false},
          Case{12, 256, 8, 128, MoeRoutingKind::TopKSigmoid, true},
          Case{32, 64, 8, 256, MoeRoutingKind::GroupLimitedTopK, true},
          Case{32, 64, 8, 80, softmax, true}, Case{516, 64, 8, 256, softmax, true},
          Case{4, 520, 8, 128, softmax, false}, Case{4, 64, 36, 128, softmax, true},
          Case{4, 128, 65, 128, softmax, true}}) {
        const bool gate = kind == softmax;
        const int stride = T == 1 ? 1 : 2;
        const int rows = T / stride;
        const MoeRoutingSpec spec{H, E, K, kind, gate, renorm, 1.0F, 1e-20F, 4, 2};
        auto ctrl = DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1,
                                               E + gate, H, 753);
        DeviceBuffer x(0, T * H * 2), ids(0, T * K * 4), wts(0, T * K * 4), sh(0, T * 4);
        DeviceBuffer cols(0, rows * 4), end(0, 4), bias(0, E * 4);
        DeviceBuffer arena(0, route_tokens_workspace_capacity_bytes(spec, 1, T));
        auto tx = make_dev_tensor(x, DType::BF16, {H, T});
        ExpertRoutes routes{make_dev_tensor(ids, DType::I32, {K, T}),
                            make_dev_tensor(wts, DType::FP32, {K, T})};
        auto shared = make_dev_tensor(sh, DType::FP32, {T});
        MoeRoutingInputs inputs{ctrl.dev_single_weight, {}};
        if (!gate) { inputs.correction_bias = make_dev_tensor(bias, DType::FP32, {E}); }
        MoeExecOptions opts{};
        opts.validity = {make_dev_tensor(cols, DType::I32, {rows}), stride,
                         make_dev_tensor(end, DType::I32, {1}), 5U};
        std::vector<int> valid(rows, stride), got_ids(T * K);
        valid.front() = 1;
        std::vector<float> weights(T * K), gates(T);
        CUDA_CHECK(cudaMemcpyAsync(cols.data(), valid.data(), cols.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(bias.data(), 0, bias.size(), stream));
        // All missing, one finite, or all tied. A separate gate can itself be
        // NaN even when a routed expert is valid.
        for (int scenario : {-1, 0, 1, E}) {
            const int finite = std::max(0, scenario);
            INFO("T=" << T << " E=" << E << " finite=" << finite);
            std::vector<std::uint16_t> control((E + gate) * H, 0);
            for (int e = finite; e < E; ++e) {
                control[(e + 1) * H - 1] = scenario == 0 ? kBf16QuietNaN
                                                         : (e % 2 ? 0x7f80 : 0xff80);
            }
            if (gate && finite == 1) { control[E * H] = kBf16QuietNaN; }
            std::vector<std::uint16_t> input(T * H, kBf16QuietNaN);
            const int live = T == 1 ? (finite == 1 ? 0 : 1) : T - 1;
            const int limit = 5 + live;
            for (int t = 0; t < live; ++t) {
                if (t != 1) { std::fill_n(input.data() + t * H, H, 0x3f80U); }
            }
            CUDA_CHECK(cudaMemcpyAsync(end.data(), &limit, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(x.data(), input.data(), x.size(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ctrl.dev_buf.data(), control.data(), control.size() * 2,
                                       cudaMemcpyHostToDevice, stream));
            poison_u8_ff(arena, stream);
            poison_f32_qnan(ids, stream);
            poison_f32_qnan(wts, stream);
            poison_f32_qnan(sh, stream);
            WorkspaceArena ws(arena.span());
            route_tokens(tx, spec, inputs, routes, gate ? &shared : nullptr, ws, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got_ids.data(), ids.data(), ids.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(weights.data(), wts.data(), wts.size(), cudaMemcpyDeviceToHost));
            if (gate) { CUDA_CHECK(cudaMemcpy(gates.data(), sh.data(), sh.size(), cudaMemcpyDeviceToHost)); }
            for (int t = 0; t < T; ++t) {
                const bool active = t < live && t != 1;
                if (gate) { REQUIRE(gates[t] == (active && finite == E ? 0.5F : 0.0F)); }
                for (int j = 0; j < K; ++j) {
                    const int a = t * K + j;
                    if (active && j < finite) {
                        REQUIRE(got_ids[a] == j);
                        const int denom = gate && !renorm ? finite : std::min(finite, K);
                        REQUIRE(weights[a] == doctest::Approx(1.0F / denom));
                    } else {
                        REQUIRE(got_ids[a] == -1);
                        REQUIRE(std::bit_cast<std::uint32_t>(weights[a]) == 0U);
                    }
                }
            }
        }
    }
}
