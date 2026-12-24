#include "ninfer/eplb/types.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "moe_test_helpers.cuh"
#include "ninfer/ops/moe/ep_wire.h"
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
                        std::uint64_t seed, bool test_validity, bool test_graph, bool mixed = false) {
    INFO("H=" << spec.hidden << " E=" << spec.experts << " K=" << spec.top_k << " T=" << T);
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

    std::vector<float> h_vl(E);
    std::vector<std::uint8_t> h_mask(T);
    DeviceBuffer d_vl, d_mask;
    if (mixed) {
        for (auto& v : h_vl) { v = test_util::uniform_f32(seq++, seed + 69, -1.F, 1.F); }
        for (int t = 0; t < T; ++t) { h_mask[t] = (t & 1) ? 0 : 7; }
        d_vl = DeviceBuffer(ctx.device_id(), E * 4);
        d_mask = DeviceBuffer(ctx.device_id(), T);
        CUDA_CHECK(cudaMemcpy(d_vl.data(), h_vl.data(), E * 4, cudaMemcpyHostToDevice));
        inputs.correction_bias_vl = make_dev_tensor(d_vl, DType::FP32, {E});
        inputs.image_token_mask = make_dev_tensor(d_mask, DType::U8, {T});
        if (test_graph) {
            CUDA_CHECK(cudaMemset(d_mask.data(), 0, T));
        } else {
            CUDA_CHECK(cudaMemcpy(d_mask.data(), h_mask.data(), T, cudaMemcpyHostToDevice));
        }
    }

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
        if (mixed) {
            CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec)));
            CUDA_CHECK(cudaMemcpyAsync(d_mask.data(), h_mask.data(), T, cudaMemcpyHostToDevice,
                                       cuda_stream_of(exec)));
        }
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
        ref_ids, ref_wts, spec.has_shared_gate ? &ref_sh : nullptr,
        mixed ? h_vl.data() : nullptr, mixed ? h_mask.data() : nullptr);

    int id_mismatch = 0;
    double max_w_err = 0.0, max_sh_err = 0.0;
    for (std::size_t i = 0; i < ref_ids.size(); ++i) {
        REQUIRE(std::isfinite(got_wts[i]));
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

TEST_CASE("GPU MoE route_tokens matches FP64 reference across policies, shapes, validity, and Graph") {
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
    check_routing_case(ctx, glm, 24, 2201, true, true, true);
    // 3. DeepSeek GroupLimitedTopK (E=128, 8 groups, top 4 groups, K=8)
    MoeRoutingSpec ds{256, 128, 8, MoeRoutingKind::GroupLimitedTopK, false, true, 2.5F, 1e-20F, 8, 4};
    for (int T : {1, 5, 24}) {
        check_routing_case(ctx, ds, T, 3000 + T, T == 24, T == 24);
    }
    check_routing_case(ctx, ds, 24, 3030, true, true, true);

    // Check each decode tile and the transition to TMA, including token tails.
    MoeRoutingSpec sqrt_spec{5120, 384, 6, MoeRoutingKind::TopKSqrtSoftplus,
                             false, true, 1.5F, 1e-20F, 1, 1, 0.625F};
    for (int T : {1, 6, 16, 23, 48, 49, 128, 129}) {
        check_routing_case(ctx, sqrt_spec, T, 4000 + T, T == 48, true, T != 1);
    }
    sqrt_spec.hidden = 256;
    for (int T : {129, 256, 512, 2048}) {
        check_routing_case(ctx, sqrt_spec, T, 4800 + T, T % 4 == 0, true, true);
    }
    sqrt_spec.hidden = 5120;
    sqrt_spec.experts = 128;
    sqrt_spec.top_k = 3;
    for (int T : {1, 8, 16, 17, 31, 32, 33, 48, 49, 64, 65, 129, 256}) {
        check_routing_case(ctx, sqrt_spec, T, 4100 + T, T == 8, true, T != 48);
    }
    sqrt_spec.hidden = 128;
    sqrt_spec.renormalize = false;
    for (int T : {4, 517}) { check_routing_case(ctx, sqrt_spec, T, 4200 + T, false, true, true); }
    sqrt_spec.renormalize = true;
    for (auto [E, K] : {std::pair{80, 1}, {127, 5}, {144, 6}, {528, 3}, {65, 33}}) {
        sqrt_spec.experts = E;
        sqrt_spec.top_k = K;
        check_routing_case(ctx, sqrt_spec, 4, 4300 + E, false, true, true);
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
          Case{1, 384, 6, 5120, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{6, 384, 6, 5120, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{48, 128, 3, 128, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{32, 128, 3, 5120, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{48, 128, 3, 5120, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{64, 128, 3, 5120, MoeRoutingKind::TopKSqrtSoftplus, true},
          Case{68, 384, 6, 128, MoeRoutingKind::TopKSqrtSoftplus, true},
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

TEST_CASE("Sqrt-softplus keeps FP32 logits, breaks ties across tiles and scales unbiased scores") {
    DeviceContext ctx(0);
    const auto exec = ctx.compute_view();
    constexpr int H = 5120, E = 384, K = 6;
    auto ctrl =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 602);
    std::vector<std::uint16_t> w(H * E, 0);
    // 32 + 1/32 and 32 would round to the same BF16 logit. The first
    // five winners have identical nonzero logits in disjoint expert tiles.
    const int order[] = {15, 16, 31, 32, 383, 255};
    for (int e : order) { w[e * H] = float_to_bf16_bits_rn(32.F); }
    w[0]           = float_to_bf16_bits_rn(32.F);
    w[256 * H - 1] = float_to_bf16_bits_rn(0.03125F);
    std::vector<float> b(E, 0.F), vl(E, 0.F);
    for (int j = 0; j < K - 1; ++j) { b[order[j]] = 1.F; }
    vl[0] = 20.F;
    ctrl.dev_buf.copy_from_host(w.data(), w.size() * 2);
    DeviceBuffer text(0, E * 4), image(0, E * 4);
    text.copy_from_host(b.data(), E * 4);
    image.copy_from_host(vl.data(), E * 4);
    for (int T : {1, 6, 48, 128, 256, 512, 2049}) {
        const MoeRoutingSpec spec{
            H, E, K, MoeRoutingKind::TopKSqrtSoftplus, false, false, 1.5F, 1e-20F, 1, 1, 0.5F};
        std::vector<std::uint16_t> x(T * H, float_to_bf16_bits_rn(1.F));
        DeviceBuffer dx(0, T * H * 2), ids(0, T * K * 4), coeff(0, T * K * 4);
        DeviceBuffer scratch(0, route_tokens_workspace_capacity_bytes(spec, T, T));
        WorkspaceArena ws(scratch.span());
        dx.copy_from_host(x.data(), dx.size());
        const MoeRoutingInputs inputs{ctrl.dev_single_weight,
                                      make_dev_tensor(text, DType::FP32, {E}),
                                      make_dev_tensor(image, DType::FP32, {E}),
                                      {}};
        ExpertRoutes routes{make_dev_tensor(ids, DType::I32, {K, T}),
                            make_dev_tensor(coeff, DType::FP32, {K, T})};
        route_tokens(make_dev_tensor(dx, DType::BF16, {H, T}), spec, inputs, routes, nullptr, ws,
                     exec);
        ctx.synchronize();
        std::vector<int> got(T * K);
        std::vector<float> weights(T * K);
        ids.copy_to_host(got.data(), ids.size());
        coeff.copy_to_host(weights.data(), coeff.size());
        for (int i = 0; i < T * K; ++i) {
            const int j = i % K;
            REQUIRE(got[i] == order[j]);
            const double score = std::sqrt(j == K - 1 ? 64.0625 : 64.0);
            REQUIRE(weights[i] == doctest::Approx(1.5 * score));
        }
    }
}

TEST_CASE("Sqrt-softplus routes feed EP dispatch, packed and fused experts with logical hits") {
    DeviceContext ctx(0);
    const auto exec   = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H = 256, I = 128, E = 128, K = 3, T = 12;
    constexpr int active = 10, offset = 7, bad_token = 4;
    constexpr auto subset_kind = ExpertSubsetKind::ReplicaGated;
    const MoeRoutingSpec spec{
        H, E, K, MoeRoutingKind::TopKSqrtSoftplus, false, true, 1.5F, 1e-20F, 1, 1, 1.25F};
    auto ctrl =
        DeviceSyntheticBank::create(ctx, QType::BF16, QuantLayout::Contiguous, 1, E, H, 806);
    std::vector<std::uint16_t> hx(H * T), got(H * T);
    for (std::size_t i = 0; i < hx.size(); ++i) {
        hx[i] = float_to_bf16_bits_rn(test_util::uniform_f32(i, 801, -0.6F, 0.6F));
    }
    std::vector<float> text(E), vl(E);
    std::vector<std::uint8_t> image(T);
    std::vector<std::uint32_t> replica_meta(E);
    for (int e = 0; e < E; ++e) {
        text[e]    = e < K ? 2.F : 0.F;
        vl[e]      = e >= E - K ? 2.F : 0.F;
        replica_meta[e] = eplb::pack_replica_meta(e % 2, 2, 0);
    }
    for (int t = 0; t < T; ++t) { image[t] = t % 2; }
    const int columns[] = {3, 4, 4};
    const int limit     = offset + active;
    std::vector<int> expected_ids;
    std::vector<float> expected_weights;
    reference_route_tokens_f64(hx.data(), T, spec,
                               reinterpret_cast<const std::uint16_t*>(ctrl.host.storage.data()),
                               text.data(), columns, 4, active, expected_ids, expected_weights,
                               nullptr, vl.data(), image.data());
    // A live NaN row yields no assignments. Keep NaNs out of the reference sort.
    hx[bad_token * H] = test_poison::kBf16QuietNaN;
    std::fill_n(expected_ids.begin() + bad_token * K, K, -1);
    std::fill_n(expected_weights.begin() + bad_token * K, K, 0.F);

    DeviceBuffer dx(0, H * T * 2), dy(0, H * T * 2), dt(0, E * 4), dv(0, E * 4), dm(0, T);
    DeviceBuffer db(0, E * 4), dc(0, sizeof(columns)), dl(0, 4), hits(0, E * 4);
    dx.copy_from_host(hx.data(), dx.size());
    dt.copy_from_host(text.data(), dt.size());
    dv.copy_from_host(vl.data(), dv.size());
    dm.copy_from_host(image.data(), dm.size());
    db.copy_from_host(replica_meta.data(), db.size());
    dc.copy_from_host(columns, dc.size());
    dl.copy_from_host(&limit, dl.size());
    const auto x = make_dev_tensor(dx, DType::BF16, {H, T});
    auto y       = make_dev_tensor(dy, DType::BF16, {H, T});
    const MoeRoutingInputs inputs{ctrl.dev_single_weight, make_dev_tensor(dt, DType::FP32, {E}),
                                  make_dev_tensor(dv, DType::FP32, {E}),
                                  make_dev_tensor(dm, DType::BOOL, {T})};
    const ExpertSubset subset{subset_kind, make_dev_tensor(db, DType::U32, {E})};
    MoeExecOptions opts{};
    opts.validity = {make_dev_tensor(dc, DType::I32, {3}), 4, make_dev_tensor(dl, DType::I32, {1}),
                     offset};
    opts.global_token_offset = 311;
    DeviceBuffer observed(0, 8), sample(0, 4 * K * 4);
    opts.hit_counter = {reinterpret_cast<unsigned*>(hits.data()), nullptr, E,
                        reinterpret_cast<unsigned*>(observed.data()),
                        reinterpret_cast<int*>(sample.data()), 4};

    // Force text and image experts to different EP peers and verify the dispatch counts.
    {
        constexpr int peers = 2;
        const auto layout   = plan_ep_dispatch_meta(peers);
        const auto stride =
            ep_align256(sizeof(EpWireHeader) + T * H * 2 + T * K * sizeof(EpWireRoute));
        DeviceBuffer slab(0, layout.total_bytes), send(0, stride * peers), recv(0, stride * peers);
        DeviceBuffer pti(0, peers * T * 4), u2t(0, peers * T * 4), owner(0, E * 4);
        DeviceBuffer ids(0, T * K * 4), weights(0, T * K * 4);
        DeviceBuffer scratch(0, route_tokens_workspace_capacity_bytes(spec, T, T));
        WorkspaceArena ws(scratch.span());
        const auto meta = bind_ep_dispatch_meta(slab.data(), layout);
        std::vector<int> owners(E);
        for (int e = 0; e < E; ++e) { owners[e] = e / (E / peers); }
        owner.copy_from_host(owners.data(), owner.size());
        ExpertRoutes routes{make_dev_tensor(ids, DType::I32, {K, T}),
                            make_dev_tensor(weights, DType::FP32, {K, T})};
        route_tokens(x, spec, inputs, routes, nullptr, ws, exec, opts);
        ep_prepare_dispatch(x.data, reinterpret_cast<int*>(ids.data()),
                            reinterpret_cast<float*>(weights.data()),
                            {reinterpret_cast<int*>(owner.data())},
                            reinterpret_cast<int*>(pti.data()), reinterpret_cast<int*>(u2t.data()),
                            send.data(), recv.data(), stride, meta, H, 0, T, K, 0, exec);
        ctx.synchronize();
        std::uint32_t counts[peers]{}, expected[peers]{};
        CUDA_CHECK(cudaMemcpy(counts, meta.send_routes, sizeof(counts), cudaMemcpyDeviceToHost));
        for (int e : expected_ids) {
            if (e >= 0) { ++expected[owners[e]]; }
        }
        for (int i = 0; i < peers; ++i) { REQUIRE(counts[i] == expected[i]); }
    }

    struct Format {
        QType type;
        QuantLayout layout;
        ActivationPolicy policy;
        double max_rel_l2;
    };

    for (auto [type, layout, policy, max_rel_l2] :
         {Format{QType::BF16, QuantLayout::Contiguous, ActivationPolicy::A16Only, 0.015},
          Format{QType::Q4_G64_FP16, QuantLayout::RowSplit, ActivationPolicy::AllowA8, 0.04},
          Format{QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128,
                 ActivationPolicy::AllowA8, 0.08},
          Format{QType::MXFP8, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, 0.08},
          Format{QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, ActivationPolicy::AllowA4,
                 0.20}}) {
        INFO("QType=" << int(type));
        const RoutedMoeSpec consumer{{H, I, type, type, layout, layout, policy, policy}, E, K};
        const FusedMoeSpec fused{spec, consumer};
        auto gu = DeviceSyntheticBank::create(ctx, type, layout, E, 2 * I, H, 803);
        auto dn = DeviceSyntheticBank::create(ctx, type, layout, E, H, I, 804);
        const ExpertBankDeviceView bank{gu.dev_matrix_view, dn.dev_matrix_view, E,
                                        MemoryKind::Device, ctx.device_id()};
        const FusedMoeWeights fw{inputs, {bank, {}}};
        std::vector<double> expected;
        std::vector<std::uint32_t> expected_hits, got_hits(E);
        reference_routed_moe_f64(hx.data(), T, consumer,
                                 {&gu.host.parent, &dn.host.parent, nullptr, E},
                                 expected_ids.data(), expected_weights.data(), subset_kind,
                                 replica_meta.data(), {}, MoeEpilogue::Write, nullptr, columns, 4,
                                 active, opts.global_token_offset, expected, &expected_hits);
        // Direct decode consumes the router on a dependency edge for INT and NVFP4.
        // Token counts and padded samples remain independently usable without a histogram.
        for (const int n : {1, 2}) {
            auto decode_weights = fw;
            decode_weights.routing.image_token_mask = make_dev_tensor(dm, DType::BOOL, {n});
            auto decode_opts = opts;
            decode_opts.validity = {};
            decode_opts.hit_counter.base = nullptr;
            auto out = make_dev_tensor(dy, DType::BF16, {H, n});
            DeviceBuffer scratch(0, fused_moe_workspace_capacity_bytes(
                fused, subset_kind, DType::BF16, MoeEpilogue::Write, n, n));
            WorkspaceArena ws(scratch.span());
            observed.fill(0);
            sample.fill(0);
            fused_moe(make_dev_tensor(dx, DType::BF16, {H, n}), fused, decode_weights, subset,
                      MoeEpilogue::Write, out, ws, exec, decode_opts);
            ctx.synchronize();
            int count = 0;
            std::vector<int> tuples(4 * K), want(4 * K, -1);
            observed.copy_to_host(&count, 4);
            sample.copy_to_host(tuples.data(), sample.size());
            std::copy_n(expected_ids.begin(), n * K, want.begin());
            CHECK(count == n);
            CHECK(tuples == want);
        }
        const auto plan        = plan_moe_token_packet(spec, consumer, T, T);
        const auto fused_bytes = fused_moe_workspace_capacity_bytes(fused, subset_kind, DType::BF16,
                                                                    MoeEpilogue::Write, T, T);
        const auto routed_bytes = routed_moe_workspace_capacity_bytes(
            consumer, {}, subset_kind, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer packet_data(0, plan.bytes_per_token * T);
        MoeTokenPacket packet{packet_data.span()};
        for (bool packed : {false, true}) {
            INFO("packed=" << packed);
            DeviceBuffer scratch(0, packed ? std::max(plan.prepare_scratch_bytes, routed_bytes)
                                           : fused_bytes);
            WorkspaceArena ws(scratch.span());
            cudaGraph_t graph{};
            cudaGraphExec_t instance{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            CUDA_CHECK(cudaMemsetAsync(hits.data(), 0, hits.size(), stream));
            CUDA_CHECK(cudaMemsetAsync(observed.data(), 0, observed.size(), stream));
            if (packed) {
                route_and_pack_tokens(x, spec, inputs, plan, packet, nullptr, ws, exec, opts);
                routed_moe(packet, consumer, fw.routed, subset, {}, MoeEpilogue::Write, y, ws, exec,
                           opts);
            } else {
                fused_moe(x, fused, fw, subset, MoeEpilogue::Write, y, ws, exec, opts);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
            for (int i = 0; i < 2; ++i) {
                CUDA_CHECK(cudaMemsetAsync(scratch.data(), i ? 0xff : 0, scratch.size(), stream));
                CUDA_CHECK(cudaGraphLaunch(instance, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                hits.copy_to_host(got_hits.data(), hits.size());
                dy.copy_to_host(got.data(), dy.size());
                const auto m = compare_f64_vs_bf16(expected, got);
                CHECK(got_hits == expected_hits);
                unsigned count = 0;
                std::vector<int> tuples(4 * K);
                observed.copy_to_host(&count, 4);
                sample.copy_to_host(tuples.data(), sample.size());
                CHECK(count == 9U); // One masked hole, the live NaN row has zero assignments.
                std::vector<int> expected_sample(expected_ids.begin(), expected_ids.begin() + 3 * K);
                expected_sample.resize(4 * K, -1);
                CHECK(tuples == expected_sample);
                CHECK(m.nonfinite == 0);
                CHECK(m.rel_l2 < max_rel_l2);
            }
            CUDA_CHECK(cudaGraphExecDestroy(instance));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
}
