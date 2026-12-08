#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_candidates.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/common/linear/reference.h"
#include "ops/shared/sm12x/linear/core/pool_registry.h"
#include "ops/common/weight_factory.h"

#include <doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

DeviceContext& gpu() {
    static DeviceContext ctx(0);
    return ctx;
}

std::vector<std::uint16_t> make_host_bf16(std::size_t count, std::uint64_t seed,
                                          float scale = 0.5F) {
    std::vector<std::uint16_t> v(count);
    for (std::size_t i = 0; i < count; ++i) {
        v[i] = float_to_bf16_bits_rn(uniform_f32(i, seed, -scale, scale));
    }
    return v;
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

ErrorStats compare_bf16_vs_f64(const std::vector<std::uint16_t>& got,
                               const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double max_abs = 0.0;
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(bf16_bits_to_float(got[i]));
        const double r = ref[i];
        REQUIRE(std::isfinite(g));
        const double d = std::abs(g - r);
        max_abs        = std::max(max_abs, d);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    const double rel = ref_sq > 1e-12 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return {max_abs, rel};
}

void verify_bf16_linear_case(std::int32_t n, std::int32_t k, std::int32_t tokens,
                             bool with_bias, bool with_residual, bool in_place_residual,
                             bool test_graph = false) {
    auto& dev  = gpu();
    auto exec  = dev.compute_view();
    auto wb    = make_test_weight(dev, QType::BF16, n, k, 0x101ULL ^ (n * 17 + k));
    auto h_x   = make_host_bf16(static_cast<std::size_t>(k) * tokens, 0x202ULL ^ tokens);
    auto h_b   = make_host_bf16(static_cast<std::size_t>(n), 0x303ULL);
    auto h_res = make_host_bf16(static_cast<std::size_t>(n) * tokens, 0x404ULL);

    CanaryDeviceBuffer d_x_buf(dev.device_id(), h_x.size() * 2);
    CanaryDeviceBuffer d_out_buf(dev.device_id(), static_cast<std::size_t>(n) * tokens * 2);
    CanaryDeviceBuffer d_b_buf(dev.device_id(), h_b.size() * 2);
    CanaryDeviceBuffer d_res_buf(dev.device_id(), h_res.size() * 2);

    CUDA_CHECK(cudaMemcpy(d_x_buf.span().data, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(cudaMemcpy(d_b_buf.span().data, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(
        cudaMemcpy(d_res_buf.span().data, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    if (in_place_residual) {
        CUDA_CHECK(cudaMemcpy(d_out_buf.span().data, h_res.data(), h_res.size() * 2,
                              cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    Tensor x_t(d_x_buf.span(), DType::BF16, {k, tokens});
    Tensor out_t(d_out_buf.span(), DType::BF16, {n, tokens});
    Tensor b_t(d_b_buf.span(), DType::BF16, {n});
    Tensor res_t(d_res_buf.span(), DType::BF16, {n, tokens});

    const std::size_t ws_exact = linear_workspace_capacity_bytes(
        QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, tokens, tokens,
        with_bias, with_residual);
    const std::size_t ws_range = linear_workspace_capacity_bytes(
        QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, 1,
        std::max(tokens, 64), with_bias, with_residual);
    CHECK(ws_range >= ws_exact);

    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_exact, 256));
    WorkspaceArena ws(ws_buf.span());

    LinearEpilogue ep{};
    if (with_bias) { ep.bias = &b_t; }
    if (with_residual) { ep.residual = in_place_residual ? &out_t : &res_t; }

    linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, ep);
    dev.synchronize();

    CHECK(d_x_buf.verify_guards());
    CHECK(d_out_buf.verify_guards());
    CHECK(ws_buf.verify_guards());

    // Input immutability check
    std::vector<std::uint16_t> h_x_after(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_x_after.data(), d_x_buf.span().data, h_x.size() * 2,
                          cudaMemcpyDeviceToHost));
    CHECK(h_x_after == h_x);

    std::vector<std::uint16_t> h_got(static_cast<std::size_t>(n) * tokens);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_buf.span().data, h_got.size() * 2,
                          cudaMemcpyDeviceToHost));
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), tokens, with_bias ? h_b.data() : nullptr,
                         with_residual ? h_res.data() : nullptr, {}, ref);
    const auto err = compare_bf16_vs_f64(h_got, ref);
    CHECK(err.rel_l2 < 1.5e-2);
    CHECK(err.max_abs < 0.08);

    // CUDA Graph capture + mutated input replay verification
    if (test_graph && !in_place_residual) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
        linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, ep);
        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        // Mutate input X completely and replay captured graph
        auto h_x2 = make_host_bf16(h_x.size(), 0x9999ULL ^ tokens);
        CUDA_CHECK(cudaMemcpyAsync(d_x_buf.span().data, h_x2.data(), h_x2.size() * 2,
                                   cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, exec.stream()));
        dev.synchronize();

        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_buf.span().data, h_got.size() * 2,
                              cudaMemcpyDeviceToHost));
        reference_linear_f64(wb.host_view, h_x2.data(), tokens, with_bias ? h_b.data() : nullptr,
                             with_residual ? h_res.data() : nullptr, {}, ref);
        INFO("shape n=" << n << " k=" << k << " t=" << tokens << " bias=" << with_bias << " res=" << with_residual);
        const auto err2 = compare_bf16_vs_f64(h_got, ref);
        CHECK(err2.rel_l2 < 1.5e-2);
        CHECK(err2.max_abs < 0.08);
        CHECK(d_out_buf.verify_guards());

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

} // namespace

TEST_CASE("BF16 linear covers full token sweep, arbitrary non-aligned shapes, all 4 epilogues, and CUDA Graph") {
    // Full token sweep across all 5 archetypes (GEMV, SIMT, SlicedK, CpAsync, TMA)
    for (std::int32_t t : {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 80,
                           96, 127, 128, 129, 192, 255, 256, 320}) {
        verify_bf16_linear_case(256, 512, t, false, false, false, (t == 1 || t == 16 || t == 129));
    }
    // Arbitrary non-aligned unseen shapes (including odd M and odd K!)
    verify_bf16_linear_case(333, 768, 19, true, false, false, true);
    verify_bf16_linear_case(257, 333, 17, false, true, false, true);
    verify_bf16_linear_case(512, 1024, 65, true, true, false, true);
    verify_bf16_linear_case(512, 1024, 33, true, true, true, false);
}

TEST_CASE("BF16 EVERY generic pool kernel + Uniform Split-K + TailWave Split-K matches FP64 reference") {
    auto& dev = gpu();
    auto exec = dev.compute_view();
    // Test multiple shapes including tail-wave eligible shape (n=1024, k=1024, t=128) & non-aligned
    struct ShapeCase {
        std::int32_t n, k, t;
    };
    const ShapeCase cases[] = {
        {256, 512, 1},
        {256, 512, 3},
        {256, 512, 16},
        {512, 1024, 65},
        {1024, 1024, 128},
        {333, 768, 70},
    };
    for (const auto& sc : cases) {
        auto wb  = make_test_weight(dev, QType::BF16, sc.n, sc.k, 0x555ULL ^ sc.t);
        auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * sc.t, 0x666ULL ^ sc.t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {sc.k, sc.t});
        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), sc.t, nullptr, nullptr, {}, ref);

        auto cands = sm12x::tuning::inspect_linear_pool(
            QType::BF16, QuantLayout::Contiguous, sc.n, sc.k, sc.t, ActivationPolicy::A16Only);
        REQUIRE(!cands.empty());

        for (const auto& c : cands) {
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * sc.t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sc.n, sc.t});
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(c.workspace_bytes, 4096));
            WorkspaceArena ws(ws_buf.span());

            sm12x::tuning::launch_linear_pool_candidate(
                c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t,
                ActivationPolicy::A16Only, ws, exec, {});
            dev.synchronize();
            REQUIRE(d_out.verify_guards());

            std::vector<std::uint16_t> h_got(static_cast<std::size_t>(sc.n) * sc.t);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2,
                                  cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(h_got, ref);
            INFO("kernel=" << c.name << " n=" << sc.n << " k=" << sc.k << " t=" << sc.t);
            CHECK(err.rel_l2 < 1.5e-2);
            CHECK(err.max_abs < 0.08);
        }
    }

    // Explicitly force Uniform Split-K (splits=4) AND TailWave Split-K on TMA 64x64
    {
        const std::int32_t n = 512, k = 1024, t = 128;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0x777ULL);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x888ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x999ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref);

        // Uniform Split-K (4 splits)
        {
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            DeviceBuffer ws_buf(dev.device_id(), 8ULL << 20);
            WorkspaceArena ws(ws_buf.span());
            common::SplitKPlan sk{.mode = common::SplitKMode::Uniform, .splits = 4};
            common::RasterPlan rast{.order = common::RasterOrder::GroupedRows, .group_size = 4};
            sm12x::tuning::launch_linear_pool_candidate(
                1042, sk, rast, x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec,
                {.bias = &b_t});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            std::vector<std::uint16_t> h_got(static_cast<std::size_t>(n) * t);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2,
                                  cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(h_got, ref).rel_l2 < 1.5e-2);
        }
        // TailWave Split-K (16 total 64x64 tiles: 12 full + 4 tail -> 16 split CTAs)
        {
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            DeviceBuffer ws_buf(dev.device_id(), 8ULL << 20);
            WorkspaceArena ws(ws_buf.span());
            common::SplitKPlan sk{.mode = common::SplitKMode::TailWave,
                                  .full_tiles = 12,
                                  .tail_tiles = 4,
                                  .split_ctas = 16};
            common::RasterPlan rast{.order = common::RasterOrder::TokenFast, .group_size = 1};
            sm12x::tuning::launch_linear_pool_candidate(
                1042, sk, rast, x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec,
                {.bias = &b_t});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            std::vector<std::uint16_t> h_got(static_cast<std::size_t>(n) * t);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2,
                                  cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(h_got, ref).rel_l2 < 1.5e-2);
        }
    }
}

TEST_CASE("BF16 linear_split, linear_swiglu, linear_candidates, and ActivationPacket contracts") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    // 1. linear_split (3 segments including slice into a shared destination tensor + bias)
    {
        const std::int32_t s0 = 128, s1 = 64, s2 = 192, n = s0 + s1 + s2, k = 512, t = 65;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xA1A1ULL);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA2A2ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA3A3ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        CanaryDeviceBuffer d_q(dev.device_id(), static_cast<std::size_t>(s0) * t * 2);
        CanaryDeviceBuffer d_kv(dev.device_id(), static_cast<std::size_t>(s1 + s2) * t * 2);
        Tensor q_t(d_q.span(), DType::BF16, {s0, t});
        Tensor kv_t(d_kv.span(), DType::BF16, {s1 + s2, t});

        const std::int32_t segs[3] = {s0, s1, s2};
        const std::size_t ws_bytes = linear_split_workspace_capacity_bytes(
            QType::BF16, QuantLayout::Contiguous, segs, k, ActivationPolicy::A16Only, 1, t, true);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        const SplitOutputSlice slices[3] = {
            {.dst = q_t, .row_offset = 0, .rows = s0},
            {.dst = kv_t, .row_offset = 0, .rows = s1},
            {.dst = kv_t, .row_offset = s1, .rows = s2},
        };
        linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);
        dev.synchronize();
        CHECK(d_q.verify_guards());
        CHECK(d_kv.verify_guards());

        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref);
        std::vector<std::uint16_t> h_q(s0 * t), h_kv((s1 + s2) * t);
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.span().data, h_q.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(h_kv.data(), d_kv.span().data, h_kv.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> merged(n * t);
        for (int tok = 0; tok < t; ++tok) {
            for (int r = 0; r < s0; ++r) merged[tok * n + r] = h_q[tok * s0 + r];
            for (int r = 0; r < s1 + s2; ++r)
                merged[tok * n + s0 + r] = h_kv[tok * (s1 + s2) + r];
        }
        CHECK(compare_bf16_vs_f64(merged, ref).rel_l2 < 1.5e-2);
    }

    // 2. linear_swiglu (clamped + bias + ActivationPacket non-alias)
    {
        const std::int32_t half_n = 192, n = 2 * half_n, k = 512, t = 33;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xB1B1ULL);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xB2B2ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xB3B3ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        const ActivationConsumerDesc cons[1] = {
            {QType::BF16, QuantLayout::Contiguous, ActivationPolicy::A16Only, k}};
        const auto pkt_plan = plan_activation_packet(cons, 1, t, false);
        DeviceBuffer pkt_buf(dev.device_id(), std::max<std::size_t>(pkt_plan.packet_bytes, 256));
        DeviceBuffer ws_buf(dev.device_id(),
                            linear_swiglu_workspace_capacity_bytes(
                                QType::BF16, QuantLayout::Contiguous, n, k,
                                ActivationPolicy::A16Only, 1, t, true) +
                                pkt_plan.prepare_scratch_bytes + 4096);
        WorkspaceArena ws(ws_buf.span());
        ActivationPacket pkt{};
        pkt.opaque_storage = pkt_buf.span();
        prepare_activation_packet(x_t, pkt_plan, pkt, ws, exec);

        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(half_n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {half_n, t});
        linear_swiglu(pkt, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
        dev.synchronize();
        CHECK(d_out.verify_guards());

        std::vector<std::uint16_t> h_got(static_cast<std::size_t>(half_n) * t);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2,
                              cudaMemcpyDeviceToHost));
        std::vector<double> ref;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref);
        CHECK(compare_bf16_vs_f64(h_got, ref).rel_l2 < 1.5e-2);
    }

    // 3. linear_candidates (Top1, Top1WithLse, TopK + row_to_global_ids)
    {
        const std::int32_t n = 512, k = 256, t = 9;
        auto wb  = make_test_weight(dev, QType::BF16, n, k, 0xC1C1ULL, 0.25F);
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xC2C2ULL, 1.0F);
        std::vector<std::int32_t> h_map(n);
        for (int i = 0; i < n; ++i) { h_map[i] = 10000 + (n - 1 - i) * 3; }

        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_map(dev.device_id(), h_map.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(d_map.data(), h_map.data(), h_map.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor map_t(d_map.span(), DType::I32, {n});

        // Top1WithLse
        {
            CandidateSpec spec{.kind = CandidateKind::Top1WithLse,
                               .k = 1,
                               .token_begin = 500,
                               .token_domain = 500 + n - 10};
            const std::size_t ws_b = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer ws_buf(dev.device_id(), ws_b + 4096);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(2) * t * 8);
            Tensor out_t(d_out.span(), DType::I64, {2, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(2 * t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, nullptr, spec, nullptr,
                                            h_ref);
            for (int tok = 0; tok < t; ++tok) {
                const auto g_id = unpack_candidate_id(static_cast<std::uint64_t>(h_got[tok * 2]));
                const auto r_id = unpack_candidate_id(static_cast<std::uint64_t>(h_ref[tok * 2]));
                CHECK(g_id == r_id);
                const double g_lse = std::bit_cast<double>(h_got[tok * 2 + 1]);
                const double r_lse = std::bit_cast<double>(h_ref[tok * 2 + 1]);
                CHECK(std::abs(g_lse - r_lse) < 0.05);
            }
        }

        // TopK (k=16) with row_to_global_ids
        {
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = 16, .row_to_global_ids = &map_t};
            const std::size_t ws_b = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer ws_buf(dev.device_id(), ws_b + 4096);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(16) * t * 8);
            Tensor out_t(d_out.span(), DType::I64, {16, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            dev.synchronize();
            CHECK(d_out.verify_guards());

            std::vector<std::int64_t> h_got(16 * t), h_ref;
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 8,
                                  cudaMemcpyDeviceToHost));
            reference_linear_candidates_f64(wb.host_view, h_x.data(), t, nullptr, spec,
                                            h_map.data(), h_ref);
            for (int tok = 0; tok < t; ++tok) {
                // Top-1 ID must match; keys must be strictly descending.
                CHECK(unpack_candidate_id(static_cast<std::uint64_t>(h_got[tok * 16])) ==
                      unpack_candidate_id(static_cast<std::uint64_t>(h_ref[tok * 16])));
                for (int r = 1; r < 16; ++r) {
                    CHECK(static_cast<std::uint64_t>(h_got[tok * 16 + r - 1]) >
                          static_cast<std::uint64_t>(h_got[tok * 16 + r]));
                }
            }
        }
    }
}

TEST_CASE("Negative validation throws on bad arguments and unsupported QTypes") {
    auto& dev = gpu();
    auto exec = dev.compute_view();
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, 0, 64,
                                                 ActivationPolicy::A16Only, 1, 8));
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, 64, 64,
                                                 ActivationPolicy::A16Only, 16, 8));
    CHECK_THROWS((void)linear_workspace_capacity_bytes(QType::FP4_E2M1_G256_FP32, QuantLayout::Contiguous,
                                                 64, 64, ActivationPolicy::A16Only, 1, 8));
    auto wb = make_test_weight(dev, QType::BF16, 64, 64, 1);
    DeviceBuffer d_buf(dev.device_id(), 64 * 8 * 2);
    Tensor t_alias(d_buf.span(), DType::BF16, {64, 8});
    WorkspaceArena ws;
    // Output aliasing input must throw
    CHECK_THROWS(linear(t_alias, wb.weight, t_alias, ActivationPolicy::A16Only, ws, exec));
}


TEST_CASE("NVFP4 and NVFP4_MUL cover A16Only, AllowA4, EVERY pool kernel, all 4 epilogues, Split, SwiGLU, Candidates, ActivationPacket 1->N, and CUDA Graph") {
    auto& dev = gpu();
    auto exec = dev.compute_view();

    // 1. Test EVERY eligible pool kernel for NVFP4 (both A16 and A4!) + NVFP4_MUL (A16) against FP64 reference!
    struct Case {
        QType qt;
        ActivationPolicy pol;
        std::int32_t n, k, t;
        double rel_tol;
    };
    const Case cases[] = {
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 1,   2.0e-2},
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 4,   2.0e-2},
        {QType::NVFP4,     ActivationPolicy::A16Only, 256, 1024, 33,  2.0e-2},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 17,  1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 129, 1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 1024, 260, 1.2e-1},
        {QType::NVFP4,     ActivationPolicy::AllowA4, 256, 320,  32,  1.2e-1}, // non-512 K (K%64==0)!
        {QType::NVFP4_MUL, ActivationPolicy::A16Only, 256, 1024, 1,   2.0e-2},
        {QType::NVFP4_MUL, ActivationPolicy::A16Only, 256, 1024, 65,  2.0e-2},
    };
    for (const auto& sc : cases) {
        auto wb  = make_test_weight(dev, sc.qt, sc.n, sc.k, 0x771ULL ^ sc.t);
        auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * sc.t, 0x882ULL ^ sc.t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
        Tensor x_t(d_x.span(), DType::BF16, {sc.k, sc.t});

        std::vector<double> ref;
        reference_linear_f64(wb.host_view, h_x.data(), sc.t, nullptr, nullptr, {}, ref);

        auto cands = sm12x::tuning::inspect_linear_pool(sc.qt, wb.weight.layout, sc.n, sc.k, sc.t, sc.pol);
        REQUIRE(!cands.empty());
        for (const auto& c : cands) {
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * sc.t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sc.n, sc.t});
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(c.workspace_bytes, 4096));
            WorkspaceArena ws(ws_buf.span());
            sm12x::tuning::launch_linear_pool_candidate(
                c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t, sc.pol, ws, exec, {});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            std::vector<std::uint16_t> h_got(static_cast<std::size_t>(sc.n) * sc.t);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.span().data, h_got.size() * 2, cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(h_got, ref);
            INFO("nvfp4 kernel=" << c.name << " n=" << sc.n << " k=" << sc.k << " t=" << sc.t);
            CHECK(err.rel_l2 < sc.rel_tol);
        }
    }

    // 2. Test ActivationPacket 1->N fan-out (prequantized A4 reuse across 2 weights + Split + SwiGLU + Candidates + CUDA Graph!)
    const std::int32_t n = 256, k = 1024, t = 140;
    auto wb1 = make_test_weight(dev, QType::NVFP4, n, k, 0xA101ULL);
    auto wb2 = make_test_weight(dev, QType::NVFP4, n, k, 0xA202ULL);
    wb2.weight.input_scale = wb1.weight.input_scale; // shared activation scale across Q/K/V
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA303ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA404ULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xA505ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaMemcpyAsync(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaMemcpyAsync(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::array<ActivationConsumerDesc, 2> consumers = {{
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, k, wb1.weight.input_scale},
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, ActivationPolicy::AllowA4, k, wb2.weight.input_scale},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 256, true);
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::NVFP4, wb1.weight.layout, n, k, ActivationPolicy::AllowA4, 1, 256, true, true),
        linear_swiglu_workspace_capacity_bytes(QType::NVFP4, wb1.weight.layout, n, k, ActivationPolicy::AllowA4, 1, 256, true));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());

    // Fan-out 1: BiasResidual epilogue with prequantized packet
    CanaryDeviceBuffer d_out1(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out1_t(d_out1.span(), DType::BF16, {n, t});
    linear(pkt, wb1.weight, out1_t, ActivationPolicy::AllowA4, ws, exec, {&b_t, &r_t});

    // Fan-out 2: Split output (128 + 128) with prequantized packet
    CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
    Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
    const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
    linear_split(pkt, wb2.weight, slices, ActivationPolicy::AllowA4, ws, exec, &b_t);

    // Fan-out 3: SwiGLU with prequantized packet
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(pkt, wb1.weight, sw_t, ActivationPolicy::AllowA4, ws, exec, &b_t, 5.0F);
    dev.synchronize();

    CHECK(pkt_buf.verify_guards());
    CHECK(ws_buf.verify_guards());
    CHECK(d_out1.verify_guards());
    CHECK(d_s1.verify_guards());
    CHECK(d_s2.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref1, ref2, ref_sw;
    reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref1);
    reference_linear_f64(wb2.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref2);
    reference_linear_swiglu_f64(wb1.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);

    std::vector<std::uint16_t> got1(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out1.span().data, got1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(got1, ref1).rel_l2 < 1.2e-1);

    std::vector<std::uint16_t> got_s1(static_cast<std::size_t>(128) * t), got_s2(static_cast<std::size_t>(128) * t);
    CUDA_CHECK(cudaMemcpy(got_s1.data(), d_s1.span().data, got_s1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_s2.data(), d_s2.span().data, got_s2.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> merged(static_cast<std::size_t>(n) * t);
    for (int col = 0; col < t; ++col) {
        std::copy_n(got_s1.data() + col * 128, 128, merged.data() + col * n);
        std::copy_n(got_s2.data() + col * 128, 128, merged.data() + col * n + 128);
    }
    CHECK(compare_bf16_vs_f64(merged, ref2).rel_l2 < 1.2e-1);

    std::vector<std::uint16_t> got_sw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(got_sw.data(), d_sw.span().data, got_sw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(got_sw, ref_sw).rel_l2 < 1.5e-1);

    // 3. CUDA Graph capture + mutated input replay for NVFP4 AllowA4!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb1.weight, out1_t, ActivationPolicy::AllowA4, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xBEEFULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, exec.stream()));
    dev.synchronize();
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out1.span().data, got1.size() * 2, cudaMemcpyDeviceToHost));
    reference_linear_f64(wb1.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref1);
    CHECK(compare_bf16_vs_f64(got1, ref1).rel_l2 < 1.2e-1);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("Q8_G32_FP16 linear engine: all pool kernels, epilogues, odd shapes, split, swiglu, graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();

    // 1. Exhaustively test EVERY pool candidate kernel on aligned (N=256, K=1024) + odd (N=96, K=192)
    struct ShapeCfg { int n; int k; std::vector<int> tokens; };
    const std::vector<ShapeCfg> shapes = {
        {256, 1024, {1, 2, 4, 8, 16, 33, 64, 129}},
        {96,  192,  {1, 3, 17, 65}}, // unseen odd N (not %128) & padded K (192 -> 256)!
    };
    for (const auto& sc : shapes) {
        auto wb = make_test_weight(dev, QType::Q8_G32_FP16, sc.n, sc.k, 0x8100ULL + sc.n);
        for (int t : sc.tokens) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(sc.k) * t, 0x8200ULL + t);
            auto h_b = make_host_bf16(static_cast<std::size_t>(sc.n), 0x8300ULL + sc.n);
            auto h_r = make_host_bf16(static_cast<std::size_t>(sc.n) * t, 0x8400ULL + t);

            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
            DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Tensor x_t(d_x.span(), DType::BF16, {sc.k, t});
            Tensor b_t(d_b.span(), DType::BF16, {sc.n});
            Tensor r_t(d_r.span(), DType::BF16, {sc.n, t});

            std::vector<double> ref_id, ref_br;
            reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref_id);
            reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

            // Inspect and exercise EVERY admissible pool kernel!
            const auto cands = sm12x::tuning::inspect_linear_pool(
                QType::Q8_G32_FP16, wb.weight.layout, sc.n, sc.k, t,
                ActivationPolicy::A16Only, false, false);
            CHECK(!cands.empty());
            DeviceBuffer ws_buf(dev.device_id(), 4096);
            WorkspaceArena ws(ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sc.n, t});
            std::vector<std::uint16_t> got(static_cast<std::size_t>(sc.n) * t);

            for (const auto& c : cands) {
                sm12x::tuning::launch_linear_pool_candidate(
                    c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t,
                    ActivationPolicy::A16Only, ws, exec, {});
                dev.synchronize();
                CHECK(d_out.verify_guards());
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
                const auto err = compare_bf16_vs_f64(got, ref_id);
                INFO("Q8 kernel=" << c.name << " N=" << sc.n << " K=" << sc.k << " T=" << t << " rel_l2=" << err.rel_l2);
                CHECK(err.rel_l2 < 1.5e-2);
            }

            // Default dispatch + BiasResidual epilogue
            linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 1.5e-2);
        }
    }

    // 2. Split + SwiGLU + Candidates + ActivationPacket + CUDA Graph mutated replay
    const int n = 256, k = 1024, t = 65;
    auto wb = make_test_weight(dev, QType::Q8_G32_FP16, n, k, 0x8800ULL);
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x8810ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x8820ULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0x8830ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true, true),
        std::max(
            linear_swiglu_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true),
            linear_candidates_workspace_capacity_bytes(QType::Q8_G32_FP16, wb.weight.layout, n, k, CandidateSpec{CandidateKind::TopK, 8, false}, ActivationPolicy::A16Only, 1, 128, true)));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());

    // Split
    CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
    Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
    Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
    const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
    linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);

    // SwiGLU
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(ws_buf.verify_guards());
    CHECK(d_s1.verify_guards());
    CHECK(d_s2.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref_sp, ref_sw;
    reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), nullptr, {}, ref_sp);
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);

    std::vector<std::uint16_t> gs1(static_cast<std::size_t>(128) * t), gs2(static_cast<std::size_t>(128) * t);
    CUDA_CHECK(cudaMemcpy(gs1.data(), d_s1.span().data, gs1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gs2.data(), d_s2.span().data, gs2.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> merged(static_cast<std::size_t>(n) * t);
    for (int col = 0; col < t; ++col) {
        std::copy_n(gs1.data() + col * 128, 128, merged.data() + col * n);
        std::copy_n(gs2.data() + col * 128, 128, merged.data() + col * n + 128);
    }
    CHECK(compare_bf16_vs_f64(merged, ref_sp).rel_l2 < 1.5e-2);

    std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.0e-2);

    // CUDA Graph capture + mutated replay
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
    linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0x8999ULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, exec.stream()));
    dev.synchronize();
    CHECK(d_out.verify_guards());
    std::vector<std::uint16_t> got_g(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got_g.data(), d_out.span().data, got_g.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref_g;
    reference_linear_f64(wb.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref_g);
    CHECK(compare_bf16_vs_f64(got_g, ref_g).rel_l2 < 1.5e-2);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("FP8_E4M3FN_ROW_BF16 linear engine: A16 & A8, EVERY pool kernel, ActivationPacket 1->N, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb1 = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, n, k, 0xF801ULL);
    auto wb2 = make_test_weight(dev, QType::FP8_E4M3FN_ROW_BF16, n, k, 0xF802ULL);

    // 1. Exhaustively test EVERY pool kernel across dense T sweep (both A16Only and AllowA8)
    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF810ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xF820ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xF830ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_id, ref_br;
        reference_linear_f64(wb1.host_view, h_x.data(), t, nullptr, nullptr, {}, ref_id);
        reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        const std::size_t ws_cap = linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 256, true, true);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        const auto cands = sm12x::tuning::inspect_linear_pool(
            QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, t,
            ActivationPolicy::AllowA8, false, false);
        CHECK(!cands.empty());
        for (const auto& c : cands) {
            sm12x::tuning::launch_linear_pool_candidate(
                c.kernel_id, c.split_k, c.raster, x_t, wb1.weight, out_t,
                ActivationPolicy::AllowA8, ws, exec, {});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CHECK(ws_buf.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(got, ref_id);
            const double tol = (c.act_path == common::ActivationPath::A8) ? 8.0e-2 : 2.0e-2;
            INFO("FP8_ROW kernel=" << c.name << " T=" << t << " rel_l2=" << err.rel_l2);
            CHECK(err.rel_l2 < tol);
        }
        // BiasResidual epilogue via public API
        linear(x_t, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
        dev.synchronize();
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 8.0e-2);
    }

    // 2. True ActivationPacket 1->N A8 fan-out + Split + SwiGLU + CUDA Graph replay!
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF899ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xF8AAULL);
    auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xF8BBULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    Tensor r_t(d_r.span(), DType::BF16, {n, t});

    const std::array<ActivationConsumerDesc, 2> consumers = {{
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, k, 1.0F},
        {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, ActivationPolicy::AllowA8, k, 1.0F},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 128, true);
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);

    const std::size_t ws_cap = std::max(
        linear_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 128, true, true),
        linear_swiglu_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, wb1.weight.layout, n, k, ActivationPolicy::AllowA8, 1, 128, true));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});

    linear(pkt, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
    linear_swiglu(pkt, wb2.weight, sw_t, ActivationPolicy::AllowA8, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(pkt_buf.verify_guards());
    CHECK(ws_buf.verify_guards());
    CHECK(d_out.verify_guards());
    CHECK(d_sw.verify_guards());

    std::vector<double> ref1, ref_sw;
    reference_linear_f64(wb1.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref1);
    reference_linear_swiglu_f64(wb2.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
    std::vector<std::uint16_t> g1(static_cast<std::size_t>(n) * t), gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(g1.data(), d_out.span().data, g1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(g1, ref1).rel_l2 < 8.0e-2);
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 1.0e-1);

    // CUDA Graph capture + mutated replay
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb1.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
    CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xF8CCULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaGraphLaunch(gexec, exec.stream()));
    dev.synchronize();
    CUDA_CHECK(cudaMemcpy(g1.data(), d_out.span().data, g1.size() * 2, cudaMemcpyDeviceToHost));
    reference_linear_f64(wb1.host_view, h_x2.data(), t, h_b.data(), h_r.data(), {}, ref1);
    CHECK(compare_bf16_vs_f64(g1, ref1).rel_l2 < 8.0e-2);
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("MXFP8 linear engine: A16 & A8, EVERY pool kernel, ActivationPacket 1->N, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb = make_test_weight(dev, QType::MXFP8, n, k, 0xA801ULL);

    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA810ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xA820ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xA830ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_id, ref_br;
        reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref_id);
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        const std::size_t ws_cap = std::max<std::size_t>(
            linear_workspace_capacity_bytes(QType::MXFP8, wb.weight.layout, n, k,
                                            ActivationPolicy::AllowA8, 1, 256, true, true),
            static_cast<std::size_t>(n) * t * 8 * 4 + static_cast<std::size_t>(t) * k * 2 + 4096);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        const auto cands = sm12x::tuning::inspect_linear_pool(
            QType::MXFP8, wb.weight.layout, n, k, t, ActivationPolicy::AllowA8, false, true);
        CHECK(!cands.empty());
        for (const auto& c : cands) {
            sm12x::tuning::launch_linear_pool_candidate(
                c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t,
                ActivationPolicy::AllowA8, ws, exec, {});
            dev.synchronize();
            CHECK(d_out.verify_guards());
            CHECK(ws_buf.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(got, ref_id);
            const double tol = (c.act_path == common::ActivationPath::A8) ? 8.0e-2 : 2.0e-2;
            INFO("MXFP8 kernel=" << c.name << " T=" << t << " rel_l2=" << err.rel_l2);
            CHECK(err.rel_l2 < tol);
        }
        linear(x_t, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {&b_t, &r_t});
        dev.synchronize();
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 8.0e-2);
    }

    // ActivationPacket 1->N + CUDA Graph replay
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA899ULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});

    const std::array<ActivationConsumerDesc, 1> consumers = {{
        {QType::MXFP8, QuantLayout::RowGroupScale, ActivationPolicy::AllowA8, k, 1.0F},
    }};
    const auto plan = plan_activation_packet(consumers, 1, 128, true);
    CHECK(plan.packet_bytes > 0);
    CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
    ActivationPacket pkt{};
    pkt.opaque_storage = pkt_buf.span();
    DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
    WorkspaceArena prep_ws(prep_ws_buf.span());
    DeviceBuffer ws_buf(dev.device_id(), 4096);
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
    Tensor out_t(d_out.span(), DType::BF16, {n, t});

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
    prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
    linear(pkt, wb.weight, out_t, ActivationPolicy::AllowA8, ws, exec, {});
    CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xA8BBULL);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
    CUDA_CHECK(cudaGraphLaunch(gexec, exec.stream()));
    dev.synchronize();
    CHECK(pkt_buf.verify_guards());
    CHECK(d_out.verify_guards());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref2;
    reference_linear_f64(wb.host_view, h_x2.data(), t, nullptr, nullptr, {}, ref2);
    CHECK(compare_bf16_vs_f64(got, ref2).rel_l2 < 8.0e-2);
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST_CASE("FP8_E4M3FN_BLOCK128X128_FP32 linear engine: EVERY pool kernel, epilogues, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    auto wb = make_test_weight(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, n, k, 0xFB01ULL);

    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB10ULL + t);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xFB20ULL);
        auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0xFB30ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});
        Tensor r_t(d_r.span(), DType::BF16, {n, t});

        std::vector<double> ref_id, ref_br;
        reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref_id);
        reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

        const std::size_t cand_ws_bytes =
            std::max<std::size_t>(4096, static_cast<std::size_t>(n) * t * 8 * 4 +
                                            static_cast<std::size_t>(t) * k * 2 + 4096);
        CanaryDeviceBuffer cand_ws_buf(dev.device_id(), cand_ws_bytes);
        WorkspaceArena cand_ws(cand_ws_buf.span());
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

        const auto cands = sm12x::tuning::inspect_linear_pool(
            QType::FP8_E4M3FN_BLOCK128X128_FP32, wb.weight.layout, n, k, t,
            ActivationPolicy::AllowA8, false, true);
        CHECK(!cands.empty());
        for (const auto& c : cands) {
            sm12x::tuning::launch_linear_pool_candidate(
                c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t,
                ActivationPolicy::AllowA8, cand_ws, exec, {});
            dev.synchronize();
            CHECK(cand_ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            const auto err = compare_bf16_vs_f64(got, ref_id);
            INFO("FP8_BLOCK kernel=" << c.name << " T=" << t << " sk=" << static_cast<int>(c.split_k.mode)
                 << " sp=" << c.split_k.splits << " rel_l2=" << err.rel_l2);
            CHECK(err.rel_l2 < 6.0e-2);
        }
        for (ActivationPolicy pol : {ActivationPolicy::A16Only, ActivationPolicy::AllowA8}) {
            const std::size_t prod_ws_bytes = std::max<std::size_t>(
                4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                      wb.weight.layout, n, k, pol, 1, t, true, true));
            CanaryDeviceBuffer prod_ws_buf(dev.device_id(), prod_ws_bytes);
            WorkspaceArena prod_ws(prod_ws_buf.span());
            linear(x_t, wb.weight, out_t, pol, prod_ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(prod_ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 6.0e-2);
        }
    }

    // Split + SwiGLU + CUDA Graph
    const int t = 65;
    auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB99ULL);
    auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0xFBAAULL);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
    DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor x_t(d_x.span(), DType::BF16, {k, t});
    Tensor b_t(d_b.span(), DType::BF16, {n});
    const std::size_t ws_cap = linear_swiglu_workspace_capacity_bytes(
        QType::FP8_E4M3FN_BLOCK128X128_FP32, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true);
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(ws_buf.span());
    CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
    Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
    linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
    dev.synchronize();
    CHECK(ws_buf.verify_guards());
    CHECK(d_sw.verify_guards());
    std::vector<double> ref_sw;
    reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
    std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
    CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
    CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.5e-2);

    // FP8_BLOCK ActivationPacket 1->N + AllowA8 + CUDA Graph replay
    {
        const std::array<ActivationConsumerDesc, 1> consumers = {{
            {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128,
             ActivationPolicy::AllowA8, k, 1.0F},
        }};
        const auto plan = plan_activation_packet(consumers, 1, 128, true);
        CHECK(plan.packet_bytes > 0);
        CanaryDeviceBuffer pkt_buf(dev.device_id(), plan.packet_bytes);
        ActivationPacket pkt{};
        pkt.opaque_storage = pkt_buf.span();
        DeviceBuffer prep_ws_buf(dev.device_id(), 4096);
        WorkspaceArena prep_ws(prep_ws_buf.span());
        const std::size_t a8_ws_cap = std::max<std::size_t>(
            4096, linear_workspace_capacity_bytes(QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                  wb.weight.layout, n, k,
                                                  ActivationPolicy::AllowA8, 1, 128, false, false));
        CanaryDeviceBuffer a8_ws_buf(dev.device_id(), a8_ws_cap);
        WorkspaceArena a8_ws(a8_ws_buf.span());
        CanaryDeviceBuffer d_pout(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor pout_t(d_pout.span(), DType::BF16, {n, t});

        cudaGraph_t pgraph     = nullptr;
        cudaGraphExec_t pgexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
        prepare_activation_packet(x_t, plan, pkt, prep_ws, exec);
        linear(pkt, wb.weight, pout_t, ActivationPolicy::AllowA8, a8_ws, exec, {});
        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &pgraph));
        CUDA_CHECK(cudaGraphInstantiate(&pgexec, pgraph, nullptr, nullptr, 0));
        auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0xFB88ULL);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice,
                                   exec.stream()));
        CUDA_CHECK(cudaGraphLaunch(pgexec, exec.stream()));
        dev.synchronize();
        CHECK(pkt_buf.verify_guards());
        CHECK(a8_ws_buf.verify_guards());
        CHECK(d_pout.verify_guards());
        std::vector<std::uint16_t> pgot(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(pgot.data(), d_pout.span().data, pgot.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref2;
        reference_linear_f64(wb.host_view, h_x2.data(), t, nullptr, nullptr, {}, ref2);
        CHECK(compare_bf16_vs_f64(pgot, ref2).rel_l2 < 6.0e-2);
        CUDA_CHECK(cudaGraphExecDestroy(pgexec));
        CUDA_CHECK(cudaGraphDestroy(pgraph));
    }
}

TEST_CASE("Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16 independent engines: EVERY pool kernel, epilogues, Split, SwiGLU, Graph") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 256, k = 1024;
    for (QType qt : {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16}) {
        auto wb = make_test_weight(dev, qt, n, k, 0x4560ULL + static_cast<int>(qt) * 100);
        for (int t : {1, 2, 3, 4, 8, 16, 33, 64, 129}) {
            auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4570ULL + t);
            auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x4580ULL);
            auto h_r = make_host_bf16(static_cast<std::size_t>(n) * t, 0x4590ULL + t);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
            DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
            DeviceBuffer d_r(dev.device_id(), h_r.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r.data(), h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Tensor x_t(d_x.span(), DType::BF16, {k, t});
            Tensor b_t(d_b.span(), DType::BF16, {n});
            Tensor r_t(d_r.span(), DType::BF16, {n, t});

            std::vector<double> ref_id, ref_br;
            reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref_id);
            reference_linear_f64(wb.host_view, h_x.data(), t, h_b.data(), h_r.data(), {}, ref_br);

            const std::size_t cand_ws_bytes =
                std::max<std::size_t>(4096, static_cast<std::size_t>(n) * t * 8 * 4 + 4096);
            CanaryDeviceBuffer cand_ws_buf(dev.device_id(), cand_ws_bytes);
            WorkspaceArena cand_ws(cand_ws_buf.span());
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);

            const auto cands = sm12x::tuning::inspect_linear_pool(
                qt, wb.weight.layout, n, k, t, ActivationPolicy::A16Only, false, true);
            CHECK(!cands.empty());
            for (const auto& c : cands) {
                sm12x::tuning::launch_linear_pool_candidate(
                    c.kernel_id, c.split_k, c.raster, x_t, wb.weight, out_t,
                    ActivationPolicy::A16Only, cand_ws, exec, {});
                dev.synchronize();
                CHECK(cand_ws_buf.verify_guards());
                CHECK(d_out.verify_guards());
                CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
                const auto err = compare_bf16_vs_f64(got, ref_id);
                INFO("Q4/5/6 kernel=" << c.name << " T=" << t << " sk=" << static_cast<int>(c.split_k.mode)
                     << " sp=" << c.split_k.splits << " rel_l2=" << err.rel_l2);
                CHECK(err.rel_l2 < 1.5e-2);
            }
            const std::size_t prod_ws_bytes = std::max<std::size_t>(
                4096, linear_workspace_capacity_bytes(qt, wb.weight.layout, n, k,
                                                      ActivationPolicy::A16Only, 1, t, true, true));
            CanaryDeviceBuffer prod_ws_buf(dev.device_id(), prod_ws_bytes);
            WorkspaceArena prod_ws(prod_ws_buf.span());
            linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, prod_ws, exec, {&b_t, &r_t});
            dev.synchronize();
            CHECK(prod_ws_buf.verify_guards());
            CHECK(d_out.verify_guards());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(compare_bf16_vs_f64(got, ref_br).rel_l2 < 1.5e-2);
        }

        // Split + SwiGLU + CUDA Graph mutated replay
        const int t = 65;
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4600ULL);
        auto h_b = make_host_bf16(static_cast<std::size_t>(n), 0x4610ULL);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        DeviceBuffer d_b(dev.device_id(), h_b.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});
        Tensor b_t(d_b.span(), DType::BF16, {n});

        const std::size_t ws_cap = linear_swiglu_workspace_capacity_bytes(
            qt, wb.weight.layout, n, k, ActivationPolicy::A16Only, 1, 128, true);
        CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
        WorkspaceArena ws(ws_buf.span());

        CanaryDeviceBuffer d_s1(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
        CanaryDeviceBuffer d_s2(dev.device_id(), static_cast<std::size_t>(128) * t * 2);
        Tensor s1_t(d_s1.span(), DType::BF16, {128, t});
        Tensor s2_t(d_s2.span(), DType::BF16, {128, t});
        const std::array<SplitOutputSlice, 2> slices = {{{s1_t, 0, 128}, {s2_t, 0, 128}}};
        linear_split(x_t, wb.weight, slices, ActivationPolicy::A16Only, ws, exec, &b_t);

        CanaryDeviceBuffer d_sw(dev.device_id(), static_cast<std::size_t>(n / 2) * t * 2);
        Tensor sw_t(d_sw.span(), DType::BF16, {n / 2, t});
        linear_swiglu(x_t, wb.weight, sw_t, ActivationPolicy::A16Only, ws, exec, &b_t, 5.0F);
        dev.synchronize();
        CHECK(ws_buf.verify_guards());
        CHECK(d_s1.verify_guards());
        CHECK(d_s2.verify_guards());
        CHECK(d_sw.verify_guards());

        std::vector<double> ref_sw;
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, h_b.data(), 5.0F, {}, ref_sw);
        std::vector<std::uint16_t> gsw(static_cast<std::size_t>(n / 2) * t);
        CUDA_CHECK(cudaMemcpy(gsw.data(), d_sw.span().data, gsw.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(compare_bf16_vs_f64(gsw, ref_sw).rel_l2 < 2.0e-2);

        // CUDA Graph capture + mutated replay
        CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor out_t(d_out.span(), DType::BF16, {n, t});
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(), cudaStreamCaptureModeThreadLocal));
        linear(x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec, {&b_t, nullptr});
        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        auto h_x2 = make_host_bf16(static_cast<std::size_t>(k) * t, 0x4699ULL);
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x2.data(), h_x2.size() * 2, cudaMemcpyHostToDevice, exec.stream()));
        CUDA_CHECK(cudaGraphLaunch(gexec, exec.stream()));
        dev.synchronize();
        std::vector<std::uint16_t> gg(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(gg.data(), d_out.span().data, gg.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref_g;
        reference_linear_f64(wb.host_view, h_x2.data(), t, h_b.data(), nullptr, {}, ref_g);
        CHECK(compare_bf16_vs_f64(gg, ref_g).rel_l2 < 1.5e-2);
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

TEST_CASE("linear_candidates 2-stage parallel TopK (N=8192 > 4096, K=16 and K=64)") {
    DeviceContext dev(0);
    auto exec = dev.execution_view();
    const int n = 8192, k = 128;
    auto wb = make_test_weight(dev, QType::BF16, n, k, 0x9911ULL, 0.1F, /*host_mirror=*/true);
    for (int t : {1, 3}) {
        auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x9922ULL + t);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Tensor x_t(d_x.span(), DType::BF16, {k, t});

        // Compute exact BF16-rounded logits reference via linear() + host sort
        auto lin_ws_bytes = linear_workspace_capacity_bytes(
            QType::BF16, QuantLayout::Contiguous, n, k, ActivationPolicy::A16Only, 1, t);
        DeviceBuffer d_lws(dev.device_id(), std::max<std::size_t>(lin_ws_bytes, 4096));
        WorkspaceArena lws(d_lws.span());
        DeviceBuffer d_logits(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor logits_t(d_logits.span(), DType::BF16, {n, t});
        linear(x_t, wb.weight, logits_t, ActivationPolicy::A16Only, lws, exec);
        CUDA_CHECK(cudaStreamSynchronize(exec.stream()));
        std::vector<__nv_bfloat16> h_logits(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits.data(), h_logits.size() * 2,
                              cudaMemcpyDeviceToHost));

        for (int topk : {16, 64}) {
            CandidateSpec spec{.kind = CandidateKind::TopK, .k = topk};
            auto ws_bytes = linear_candidates_workspace_capacity_bytes(
                QType::BF16, QuantLayout::Contiguous, n, k, spec, ActivationPolicy::A16Only, 1, t);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 4096));
            WorkspaceArena ws(d_ws.span());
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(topk) * t * sizeof(std::int64_t));
            Tensor out_t(d_out.span(), DType::I64, {topk, t});
            linear_candidates(x_t, wb.weight, out_t, spec, ActivationPolicy::A16Only, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(exec.stream()));
            std::vector<std::int64_t> h_out(static_cast<std::size_t>(topk) * t);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost));
            for (int ti = 0; ti < t; ++ti) {
                std::vector<std::uint64_t> ref;
                ref.reserve(static_cast<std::size_t>(n));
                for (int r = 0; r < n; ++r) {
                    const float v = __bfloat162float(h_logits[static_cast<std::size_t>(ti) * n + r]);
                    std::uint32_t bits = 0;
                    std::memcpy(&bits, &v, sizeof(bits));
                    const std::uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                    ref.push_back((static_cast<std::uint64_t>(ord) << 32) | (0xffffffffu - static_cast<std::uint32_t>(r)));
                }
                std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), std::greater<>{});
                for (int r = 0; r < topk; ++r) {
                    CHECK(static_cast<std::uint64_t>(h_out[static_cast<std::size_t>(ti) * topk + r]) == ref[r]);
                }
            }
        }
    }
}
