#include "cuda_bridge.h"
#include "../common/test_support.h"
#include "common/testing/linear/weight_factory.h"
#include "common/linear/pool_diagnostics.h"
#include "common/target_hardware.h"
#include <utility>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

TEST_CASE("Wide BF16 projections preserve token offsets across cache-sized strips and a partial tail") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int n = 16384, k = 4096, t = 3073;
    constexpr auto policy = ActivationPolicy::A16Only;
    auto wb = make_test_weight(dev, QType::BF16, n, k, 0x58F1ULL);
    auto hx = make_host_bf16(static_cast<std::size_t>(k) * t, 0x58F2ULL);
    DeviceBuffer dx(dev.device_id(), hx.size() * 2);
    dx.copy_from_host(hx.data(), dx.size());
    Tensor x(dx.span(), DType::BF16, {k, t});
    const int rows[] = {0, 127, 128, 255, 256, n / 2, n - 1};
    std::vector<double> ref;
    reference_linear_f64(wb.host_view, hx.data(), t, nullptr, nullptr, rows, ref);
    const auto candidates = tuning::inspect_linear_pool(
        QType::BF16, QuantLayout::Contiguous, n, k, t, policy);
    int checked = 0;
    for (const auto& c : candidates) {
        if (c.bm * c.bn < 128 * 256) { continue; }
        CAPTURE(c.name);
        CanaryDeviceBuffer dy(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor y(dy.span(), DType::BF16, {n, t});
        CanaryDeviceBuffer scratch(dev.device_id(), std::max<std::size_t>(256, c.workspace_bytes));
        WorkspaceArena ws(scratch.span());
        tuning::launch_linear_pool_candidate(c.kernel_id, c.split_k, c.raster, x, wb.weight, y,
                                             policy, ws, exec, {});
        dev.synchronize();
        REQUIRE(dy.verify_guards());
        REQUIRE(scratch.verify_guards());
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t);
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> sampled;
        sampled.reserve(ref.size());
        for (int token = 0; token < t; ++token) {
            for (int row : rows) { sampled.push_back(got[token * n + row]); }
        }
        CHECK(compare_bf16_vs_f64(sampled, ref).rel_l2 < 0.015);
        ++checked;
    }
    CHECK(checked > 0);
}

TEST_CASE("BF16 EVERY generic pool kernel + Uniform Split-K + TailWave Split-K matches FP64 reference") {
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    // Test multiple shapes including tail-wave eligible shape (n=1024, k=1024, t=128) & non-aligned
    struct ShapeCase {
        std::int32_t n, k, t;
    };
    const ShapeCase cases[] = {
        {256, 512, 1},
        {64, 512, 4},
        {2048, 64, 4},
        {2336, 512, 4},
        {6144, 512, 66},
        {1024, 1176, 128},
        {128, 4097, 1},
        {256, 128, 128},
        {192, 128, 129},
        {256, 512, 3},
        {256, 512, 16},
        {512, 1024, 64},
        {512, 1024, 65},
        {1024, 1024, 128},
        {333, 768, 70},
        {384, 256, 257},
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
        INFO("n=" << sc.n << " k=" << sc.k << " t=" << sc.t);
        CHECK_FALSE(cands.empty());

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

    // Explicitly force Uniform Split-K (splits=4) AND TailWave Split-K on any eligible BF16 kernel
    {
        const std::int32_t n = 512, k = 1024, t = 128;
        const auto cands = tuning::inspect_linear_pool(
            QType::BF16, QuantLayout::Contiguous, n, k, t, ActivationPolicy::A16Only);
        const auto candidate = std::find_if(cands.begin(), cands.end(), [&](const auto& c) {
            return c.split_k_cap == SplitKCapability::Both && c.bm > 0 && c.bn > 0 &&
                   (n % c.bm) == 0 && (t % c.bn) == 0 &&
                   ((n / c.bm) * (t / c.bn)) >= 4;
        });
        REQUIRE(candidate != cands.end());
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
        // TailWave Split-K (split trailing 1/4 of tiles into 4x CTAs)
        {
            const std::int32_t total_tiles = (n / candidate->bm) * (t / candidate->bn);
            const std::int32_t tail_tiles  = std::max<std::int32_t>(1, std::min<std::int32_t>(4, total_tiles / 4));
            CanaryDeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
            Tensor out_t(d_out.span(), DType::BF16, {n, t});
            DeviceBuffer ws_buf(dev.device_id(), 8ULL << 20);
            WorkspaceArena ws(ws_buf.span());
            common::SplitKPlan sk{.mode = common::SplitKMode::TailWave,
                                  .full_tiles = total_tiles - tail_tiles,
                                  .tail_tiles = tail_tiles,
                                  .split_ctas = tail_tiles * 4};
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

bool verify_pool(DeviceContext& dev, QType qtype, int n, int k, int t, ActivationPolicy policy,
                 double a16_tol, double quantized_tol, int uniform_splits = 0, bool with_bias = false,
                 ProjectionKind kind = ProjectionKind::Linear) {
    if (!common::target_capabilities().supports_linear_qtype(qtype)) { return false; }
    const auto exec = dev.compute_view();
    auto wb = make_test_weight(dev, qtype, n, k, 0x555ULL ^ t);
    if (qtype == QType::NVFP4_MUL && policy == ActivationPolicy::AllowA4) {
        wb.weight.input_scale = 16.0F;
    }
    prepare_test_weight(wb, exec);
    const auto candidates = tuning::inspect_linear_pool(qtype, wb.weight.layout, n, k, t, policy,
                                                         with_bias, false, false, kind);
    if (candidates.empty()) { return false; }

    const auto h_x = make_host_bf16(static_cast<std::size_t>(k) * t, 0x666ULL ^ t);
    DeviceBuffer d_x(dev.device_id(), h_x.size() * sizeof(h_x[0]));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice, cuda_stream_of(exec)));
    const Tensor x(d_x.span(), DType::BF16, {k, t});
    const auto bias = make_host_bf16(n, 0xBA5ULL);
    DeviceBuffer d_bias(dev.device_id(), bias.size() * sizeof(bias[0]));
    if (with_bias) { d_bias.copy_from_host(bias.data(), d_bias.size()); }
    const Tensor b(d_bias.span(), DType::BF16, {n});
    std::vector<double> ref;
    constexpr float clamp = 3.0F;
    const bool gate = kind == ProjectionKind::SwiGlu;
    if (gate) {
        reference_linear_swiglu_f64(wb.host_view, h_x.data(), t, with_bias ? bias.data() : nullptr,
                                    clamp, {}, ref);
    } else {
        reference_linear_f64(wb.host_view, h_x.data(), t, with_bias ? bias.data() : nullptr,
                             nullptr, {}, ref);
    }

    std::vector<std::uint16_t> got(ref.size());
    CanaryDeviceBuffer d_out(dev.device_id(), got.size() * sizeof(got[0]));
    Tensor out(d_out.span(), DType::BF16, {gate ? n / 2 : n, t});
    bool verified = false;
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
        if (gate) {
            tuning::launch_derived_pool_candidate(candidate, x, wb.weight, out, {}, policy, ws, exec,
                                                   with_bias ? &b : nullptr, clamp);
        } else {
            tuning::launch_linear_pool_candidate(candidate.kernel_id, split_k, candidate.raster, x,
                                                  wb.weight, out, policy, ws, exec,
                                                  {.bias = with_bias ? &b : nullptr});
        }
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
        verified = true;
    }
    return verified;
}

} // namespace

TEST_CASE("Quantized linear pool candidates match the FP64 reference") {
    DeviceContext dev(0);
    constexpr auto a16 = ActivationPolicy::A16Only;
    constexpr auto a8 = ActivationPolicy::AllowA8;
    constexpr auto a4 = ActivationPolicy::AllowA4;
    int covered = 0;
    for (int t : {1, 2, 4, 8, 16, 33, 64, 129}) {
        covered += verify_pool(dev, QType::Q8_G32_FP16, 256, 1024, t, a16, 1.5e-2, 0.0) ? 1 : 0;
        covered += verify_pool(dev, QType::FP8_E4M3FN_ROW_BF16, 256, 1024, t, a8, 2.0e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::MXFP8, 256, 1024, t, a8, 2.0e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, 256, 1024, t, a8, 6.0e-2, 6.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::FP8_E4M3FN_BLOCK128X128_BF16, 256, 1024, t, a8, 6.0e-2, 6.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::FP4_E2M1_G256_FP32, 256, 1024, t, a8, 2.5e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::INT8_ROW_FP32, 256, 1024, t, a8, 2.0e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::INT4_ROW_FP32, 256, 1024, t, a8, 3.0e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::INT4_G128_FP32, 256, 1024, t, a8, 3.0e-2, 8.0e-2) ? 1 : 0;
        covered += verify_pool(dev, QType::INT4_G256_FP32, 256, 1024, t, a8, 3.0e-2, 8.0e-2) ? 1 : 0;
    }
    // RowSplit K=320 has a padded stride of 384. Every advertised plan
    // must honor that stride even when all output tiles are complete.
    for (const auto& [n, k] : {std::pair{64, 16384}, std::pair{256, 320}}) {
        for (int t : {1, 8, 17, 128}) {
            REQUIRE(verify_pool(dev, QType::Q8_G32_FP16, n, k, t, a16, 1.5e-2, 0.0));
        }
    }
    for (int t : {48, 64}) {
        REQUIRE(verify_pool(dev, QType::MXFP8, 256, 4096, t, a8, 2.0e-2, 0.12, 0, false,
                            ProjectionKind::SwiGlu));
    }
    // Full fragments, a partial final row group and a partial token tile.
    for (auto q : {QType::FP8_E4M3FN_BLOCK128X128_FP32, QType::MXFP8, QType::Q8_G32_FP16}) {
        for (int t : {32, 33}) {
            REQUIRE(verify_pool(dev, q, 256, 4096, t, a16, 2.0e-2, 0.0, 0, t == 33,
                                ProjectionKind::SwiGlu));
        }
    }
    (void)verify_pool(dev, QType::FP8_E4M3FN_BLOCK128X128_FP32, 192, 128, 129, a16, 2.0e-2, 0.0);
    for (bool with_bias : {false, true}) {
        covered += verify_pool(dev, QType::MXFP8, 256, 1024, 128, a8, 2.0e-2, 8.0e-2,
                               0, with_bias) ? 1 : 0;
    }
    (void)verify_pool(dev, QType::MXFP8, 128, 128, 33, a16, 2.0e-2, 0.0);
    for (int t : {1, 3, 17, 65}) {
        (void)verify_pool(dev, QType::Q8_G32_FP16, 96, 192, t, a16, 1.5e-2, 0.0);
    }
    for (auto qt : {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16}) {
        for (int t : {1, 2, 3, 4, 8, 16, 33, 64, 129}) {
            covered += verify_pool(dev, qt, 256, 1024, t, a16, 1.5e-2, 0.0) ? 1 : 0;
        }
    }
    for (int t : {1, 2, 4}) {
        REQUIRE(verify_pool(dev, QType::Q4_G64_FP16, 128, 18944, t, a16, 1.5e-2, 0.0, 6));
    }
    for (int t : {1, 4, 33}) {
        covered += verify_pool(dev, QType::NVFP4, 256, 1024, t, a16, 2.0e-2, 0.0) ? 1 : 0;
    }
    for (int t : {17, 129, 260}) {
        covered += verify_pool(dev, QType::NVFP4, 256, 1024, t, a4, 2.0e-2, 1.2e-1) ? 1 : 0;
    }
    (void)verify_pool(dev, QType::NVFP4, 256, 320, 32, a4, 2.0e-2, 1.2e-1);
    (void)verify_pool(dev, QType::NVFP4_MUL, 256, 1024, 1, a16, 2.0e-2, 0.0);
    (void)verify_pool(dev, QType::NVFP4_MUL, 256, 1024, 65, a4, 2.0e-2, 1.2e-1);
    CHECK(covered >= 16);
}

TEST_CASE("Large SwiGLU tiles preserve paired rows and token tails") {
    DeviceContext dev(0);
    // Each half of a paired projection can start in a different scale tile.
    for (int t : {1, 2, 16}) {
        for (int n : {256, 384}) {
            REQUIRE(verify_pool(dev, QType::NVFP4_MUL, n, 1024, t, ActivationPolicy::AllowA4,
                                2.0e-2, 0.18, 0, false, ProjectionKind::SwiGlu));
            REQUIRE(verify_pool(dev, QType::Q4_G64_FP16, n, 1024, t, ActivationPolicy::A16Only,
                                2.0e-2, 0., 0, true, ProjectionKind::SwiGlu));
        }
    }
    for (auto q : {QType::FP8_E4M3FN_BLOCK128X128_FP32, QType::MXFP8}) {
        REQUIRE(verify_pool(dev, q, 256, 1024, 33, ActivationPolicy::AllowA8,
                            2.0e-2, 0.12, 0, false, ProjectionKind::SwiGlu));
    }
    // Match the public A4 SwiGLU contract for the product of two projections.
    for (int t : {64, 65}) {
        REQUIRE(verify_pool(dev, QType::NVFP4, 256, 1024, t, ActivationPolicy::AllowA4,
                            2.0e-2, 0.18, 0, t == 65, ProjectionKind::SwiGlu));
    }
    for (auto q : {QType::BF16, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_BLOCK128X128_FP32,
                   QType::MXFP8, QType::NVFP4, QType::NVFP4_MUL, QType::Q6_G64_FP16,
                   QType::Q8_G32_FP16}) {
        for (int t : {128, 129}) {
            REQUIRE(verify_pool(dev, q, 256, 512, t, ActivationPolicy::A16Only, 2.0e-2, 0.0, 0,
                                t == 129, ProjectionKind::SwiGlu));
        }
    }
}

TEST_CASE("Linear token strips preserve full and partial outputs against FP64") {
    DeviceContext dev(0);
    constexpr auto policy = ActivationPolicy::A16Only;
    for (int t : {256, 257}) {
        REQUIRE(verify_pool(dev, QType::Q4_G64_FP16, 256, 512, t, policy, 2.0e-2, 0.0));
    }
    // Force every legal reduction on a small weight bank, including partial
    // token strips. Then exercise production dispatch at realistic grid sizes.
    for (auto q : {QType::BF16, QType::NVFP4_MUL}) {
        REQUIRE(verify_pool(dev, q, 128, 4096, 65, policy, 2.0e-2, 0.0));
    }
    struct Shape {
        QType q;
        int n, k, t;
    };
    constexpr Shape cases[] = {
        {QType::BF16, 3072, 4096, 128},
        {QType::BF16, 4096, 2048, 512},
        {QType::NVFP4_MUL, 4096, 4096, 128},
        {QType::Q8_G32_FP16, 2560, 6144, 16},
    };
    const auto exec = dev.compute_view();
    for (const auto& [q, n, k, t] : cases) {
        CAPTURE(n);
        CAPTURE(k);
        CAPTURE(t);
        auto wb = make_test_weight(dev, q, n, k, 0x3251ULL ^ t);
        prepare_test_weight(wb, exec);
        const auto hx = make_host_bf16(static_cast<std::size_t>(k) * t, 0x1883ULL);
        DeviceBuffer dx(dev.device_id(), hx.size() * sizeof(hx[0]));
        dx.copy_from_host(hx.data(), dx.size());
        const Tensor x(dx.span(), DType::BF16, {k, t});
        CanaryDeviceBuffer dy(dev.device_id(), static_cast<std::size_t>(n) * t * 2);
        Tensor y(dy.span(), DType::BF16, {n, t});
        const auto size = linear_workspace_capacity_bytes(q, wb.weight.layout, n, k, policy, t, t);
        CanaryDeviceBuffer scratch(dev.device_id(), std::max<std::size_t>(size, 256));
        WorkspaceArena ws(scratch.span());
        linear(x, wb.weight, y, policy, ws, exec);
        dev.synchronize();
        REQUIRE(dy.verify_guards());
        REQUIRE(scratch.verify_guards());
        const int rows[] = {0, 15, 16, 31, 32, 63, 64, 127, 128, n / 2, n - 1};
        std::vector<double> ref;
        reference_linear_f64(wb.host_view, hx.data(), t, nullptr, nullptr, rows, ref);
        std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * t), sampled;
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, got.size() * 2, cudaMemcpyDeviceToHost));
        for (int token = 0; token < t; ++token) {
            for (int r : rows) { sampled.push_back(got[token * n + r]); }
        }
        CHECK(compare_bf16_vs_f64(sampled, ref).rel_l2 < 2.0e-2);
    }
}

TEST_CASE("Q8 uniform Split-K handles odd prefetch tile counts") {
    if (!common::target_capabilities().supports_linear_qtype(QType::Q8_G32_FP16)) { return; }
    DeviceContext dev(0);
    CHECK(verify_pool(dev, QType::Q8_G32_FP16, 128, 2816, 1024, ActivationPolicy::A16Only, 1.5e-2, 0.0, 4));
}

TEST_CASE("Quantized A16Only linear pools cover long prefill beyond 4096 tokens") {
    DeviceContext dev(0);
    const auto& caps = common::target_capabilities();
    constexpr QType formats[] = {
        QType::FP4_E2M1_G256_FP32, QType::INT8_ROW_FP32, QType::INT4_ROW_FP32,
        QType::INT4_G128_FP32, QType::INT4_G256_FP32, QType::FP8_E4M3FN_ROW_BF16,
        QType::FP8_E4M3FN_BLOCK128X128_BF16, QType::FP8_E4M3FN_BLOCK128X128_FP32,
    };
    for (auto qt : formats) {
        if (!caps.supports_linear_qtype(qt)) { continue; }
        CAPTURE(static_cast<int>(qt));
        for (int t : {5120, 8192}) {
            CAPTURE(t);
            // A supported format must retain an eligible A16 kernel at each length.
            REQUIRE(verify_pool(dev, qt, 128, 256, t, ActivationPolicy::A16Only, 1.5e-2, 0.0));
        }
    }
}

TEST_CASE("Pool inspection exposes Q4/Q8 Uniform Split-K under all epilogues and non-aligned bn=1 kernels") {
    const auto& caps = common::target_capabilities();
    DeviceContext dev(0);

    // P1-2: Q4 and Q8 Uniform Split-K must remain eligible under Bias, Residual, and SingleSegSplit.
    struct SplitKCheck {
        QType qtype;
        QuantLayout layout;
    };
    const SplitKCheck sk_checks[] = {
        {QType::Q4_G64_FP16, QuantLayout::RowSplit},
        {QType::Q8_G32_FP16, QuantLayout::RowSplit},
    };
    for (const auto& sc : sk_checks) {
        if (!caps.supports_linear_qtype(sc.qtype)) { continue; }
        CAPTURE(static_cast<int>(sc.qtype));
        auto has_uniform = [](const std::vector<tuning::PoolCandidateInfo>& cands) {
            return std::any_of(cands.begin(), cands.end(), [](const auto& c) {
                return c.split_k.mode == SplitKMode::Uniform && c.real_occ > 0;
            });
        };
        const auto bias_cands = tuning::inspect_linear_pool(
            sc.qtype, sc.layout, 256, 4096, 16, ActivationPolicy::A16Only,
            /*has_bias=*/true, /*has_residual=*/false, /*prequantized=*/false,
            ProjectionKind::Linear);
        const auto res_cands = tuning::inspect_linear_pool(
            sc.qtype, sc.layout, 256, 4096, 16, ActivationPolicy::A16Only,
            /*has_bias=*/false, /*has_residual=*/true, /*prequantized=*/false,
            ProjectionKind::Linear);
        const auto split_cands = tuning::inspect_linear_pool(
            sc.qtype, sc.layout, 256, 4096, 16, ActivationPolicy::A16Only,
            /*has_bias=*/false, /*has_residual=*/false, /*prequantized=*/false,
            ProjectionKind::Split, /*has_bf16_input=*/true, /*split_bm_gcd=*/128);
        CHECK(has_uniform(bias_cands));
        CHECK(has_uniform(res_cands));
        CHECK(has_uniform(split_cands));

        // Execute Uniform Split-K under Bias to verify end-to-end numerical correctness.
        CHECK(verify_pool(dev, sc.qtype, 256, 2048, 16, ActivationPolicy::A16Only, 2.0e-2, 0.0, 2,
                          /*with_bias=*/true));
    }

    // P1-3: Non-BF16 bn == 1 kernels with align_m < bm must register !full occupancy at T=1, m % bm != 0.
    struct NonAlignedBn1Check {
        QType qtype;
        QuantLayout layout;
        std::int32_t m;
        std::int32_t k;
        int min_bn1_multi_row_kernels;
    };
    const NonAlignedBn1Check bn1_checks[] = {
        {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128, 259, 1024, 1},
        {QType::MXFP8, QuantLayout::RowGroupScale, 259, 1024, 2},
        {QType::Q6_G64_FP16, QuantLayout::RowSplit, 259, 1024, 2},
    };
    for (const auto& bc : bn1_checks) {
        if (!caps.supports_linear_qtype(bc.qtype)) { continue; }
        CAPTURE(static_cast<int>(bc.qtype));
        const auto cands = tuning::inspect_linear_pool(
            bc.qtype, bc.layout, bc.m, bc.k, /*tokens=*/1, ActivationPolicy::A16Only);
        int found = 0;
        for (const auto& c : cands) {
            if (c.bn == 1 && c.bm > 1 && (bc.m % c.bm) != 0 && c.real_occ > 0) { ++found; }
        }
        CHECK(found >= bc.min_bn1_multi_row_kernels);
    }
}
