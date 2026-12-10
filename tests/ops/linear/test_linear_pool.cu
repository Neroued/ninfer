#include "cuda_bridge.h"
#include "../common/test_support.h"
#include "shared/cuda/testing/linear_weight_factory.h"
#include "common/linear/pool_diagnostics.h"

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

TEST_CASE("BF16 EVERY generic pool kernel + Uniform Split-K + TailWave Split-K matches FP64 reference") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    // Test multiple shapes including tail-wave eligible shape (n=1024, k=1024, t=128) & non-aligned
    struct ShapeCase {
        std::int32_t n, k, t;
    };
    const ShapeCase cases[] = {
        {256, 512, 1},
        {128, 4097, 1},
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

        auto cands = tuning::inspect_linear_pool(
            QType::BF16, QuantLayout::Contiguous, sc.n, sc.k, sc.t, ActivationPolicy::A16Only);
        if (cands.empty()) { return; }

        for (const auto& c : cands) {
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(sc.n) * sc.t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {sc.n, sc.t});
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(c.workspace_bytes, 4096));
            WorkspaceArena ws(ws_buf.span());

            tuning::launch_linear_pool_candidate(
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
        const auto cands = tuning::inspect_linear_pool(
            QType::BF16, QuantLayout::Contiguous, n, k, t, ActivationPolicy::A16Only);
        const auto candidate = std::find_if(cands.begin(), cands.end(), [](const auto& c) {
            return c.archetype == KernelArchetype::TmaMma && c.bm == 64 && c.bn == 64 &&
                   c.split_k_cap == SplitKCapability::Both;
        });
        if (candidate == cands.end()) { return; }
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
            tuning::launch_linear_pool_candidate(
                candidate->kernel_id, sk, rast, x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec,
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
            tuning::launch_linear_pool_candidate(
                candidate->kernel_id, sk, rast, x_t, wb.weight, out_t, ActivationPolicy::A16Only, ws, exec,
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


namespace {

void verify_pool(DeviceContext& dev, QType qtype, int n, int k, int t, ActivationPolicy policy,
                 double a16_tol, double quantized_tol, int uniform_splits = 0) {
    const auto exec = dev.compute_view();
    auto wb = make_test_weight(dev, qtype, n, k, 0x555ULL ^ t);
    if (qtype == QType::NVFP4_MUL && policy == ActivationPolicy::AllowA4) {
        wb.weight.input_scale = 16.0F;
    }
    const auto candidates = tuning::inspect_linear_pool(qtype, wb.weight.layout, n, k, t, policy);
    if (candidates.empty()) { return; }

    const auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x666ULL ^ t);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * sizeof(h_x[0]));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    const Tensor x(d_x.span(), DType::BF16, {k, t});
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, h_x.data(), t, nullptr, nullptr, {}, ref);

    std::vector<std::uint16_t> got(ref.size());
    CanaryDeviceBuffer d_out(dev.device_id(), got.size() * sizeof(got[0]));
    Tensor out(d_out.span(), DType::BF16, {n, t});
    for (const auto& candidate : candidates) {
        auto split_k = candidate.split_k;
        auto workspace_bytes = candidate.workspace_bytes;
        if (uniform_splits > 1) {
            if (candidate.split_k_cap != SplitKCapability::Uniform &&
                candidate.split_k_cap != SplitKCapability::Both) {
                continue;
            }
            split_k = {.mode = SplitKMode::Uniform, .splits = uniform_splits};
            workspace_bytes = static_cast<std::size_t>(n) * t * uniform_splits * sizeof(float);
        }
        CanaryDeviceBuffer workspace(dev.device_id(), workspace_bytes);
        WorkspaceArena ws(workspace.span());
        tuning::launch_linear_pool_candidate(candidate.kernel_id, split_k, candidate.raster, x,
                                              wb.weight, out, policy, ws, exec);
        dev.synchronize();
        CHECK(workspace.verify_guards());
        CHECK(d_out.verify_guards());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.span().data, got.size() * sizeof(got[0]),
                              cudaMemcpyDeviceToHost));
        CAPTURE(candidate.name);
        CAPTURE(t);
        CAPTURE(split_k.splits);
        const auto tolerance = candidate.act_path == ActivationPath::A16 ? a16_tol : quantized_tol;
        CHECK(compare_bf16_vs_f64(got, ref).rel_l2 < tolerance);
    }
}

} // namespace

TEST_CASE("Quantized linear pool candidates match the FP64 reference") {
    DeviceContext dev(0);
    constexpr auto a16 = ActivationPolicy::A16Only;
    constexpr auto a8 = ActivationPolicy::AllowA8;
    constexpr auto a4 = ActivationPolicy::AllowA4;
    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        verify_pool(dev, QType::Q8_G32_FP16, 256, 1024, t, a16, 1.5e-2, 0.0);
        verify_pool(dev, QType::FP8_E4M3FN_ROW_BF16, 256, 1024, t, a8, 2.0e-2, 8.0e-2);
        verify_pool(dev, QType::MXFP8, 256, 1024, t, a8, 2.0e-2, 8.0e-2);
        verify_pool(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, 256, 1024, t, a8, 6.0e-2, 6.0e-2);
    }
    verify_pool(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, 192, 128, 129, a16, 2.0e-2, 0.0);
    verify_pool(dev, QType::MXFP8, 128, 128, 33, a16, 2.0e-2, 0.0);
    for (int t : {1, 3, 17, 65}) {
        verify_pool(dev, QType::Q8_G32_FP16, 96, 192, t, a16, 1.5e-2, 0.0);
    }
    for (auto qt : {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16}) {
        for (int t : {1, 2, 3, 4, 8, 16, 33, 64, 129}) {
            verify_pool(dev, qt, 256, 1024, t, a16, 1.5e-2, 0.0);
        }
    }
    for (int t : {1, 4, 33}) {
        verify_pool(dev, QType::NVFP4, 256, 1024, t, a16, 2.0e-2, 0.0);
    }
    for (int t : {17, 129, 260}) {
        verify_pool(dev, QType::NVFP4, 256, 1024, t, a4, 2.0e-2, 1.2e-1);
    }
    verify_pool(dev, QType::NVFP4, 256, 320, 32, a4, 2.0e-2, 1.2e-1);
    verify_pool(dev, QType::NVFP4_MUL, 256, 1024, 1, a16, 2.0e-2, 0.0);
    verify_pool(dev, QType::NVFP4_MUL, 256, 1024, 65, a4, 2.0e-2, 1.2e-1);
}

TEST_CASE("Q8 uniform Split-K handles odd prefetch tile counts") {
    DeviceContext dev(0);
    verify_pool(dev, QType::Q8_G32_FP16, 128, 2816, 1024, ActivationPolicy::A16Only, 1.5e-2, 0.0, 4);
}
