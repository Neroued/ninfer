#include "moe_test_helpers.cuh"
#include "ninfer/eplb/runtime.h"
#include "ninfer/core/log.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <unistd.h>

namespace {
using ninfer::DeviceBuffer;
using ninfer::DeviceContext;
using ninfer::MemoryKind;
using ninfer::QType;
using ninfer::QuantLayout;
namespace ops  = ninfer::ops;
namespace test = ninfer::test;
using namespace ninfer::eplb;
using Clock = std::chrono::steady_clock;

struct Measurement {
    CalibratedCurve curve;
    CalibratedCurve cached;
    double cache_us;
};

std::vector<Measurement> measure_banks() {
    std::vector<Measurement> measurements;
    DeviceContext ctx;
    constexpr int k  = 8;
    auto calibrator  = make_gpu_layer_curve_calibrator(ctx);
    const auto saved = ninfer::log::level();
    ninfer::log::set_level(ninfer::log::Level::Debug);

    struct Case {
        QType format;
        bool calibrated;
        unsigned experts, ep;
    };

    for (const auto& [format, calibrated, experts, ep] :
         {Case{QType::NVFP4, true, 128, 4}, Case{QType::NVFP4, false, 128, 4},
          Case{QType::BF16, false, 128, 4},
          Case{QType::FP8_E4M3FN_BLOCK128X128_FP32, false, 128, 4},
          Case{QType::FP8_E4M3FN_BLOCK128X128_FP32, false, 288, 8},
          Case{QType::FP8_E4M3FN_BLOCK128X128_FP32, false, 288, 16}}) {
        const int local   = static_cast<int>(experts / ep);
        const bool nvfp4  = format == QType::NVFP4;
        const bool fp8    = format == QType::FP8_E4M3FN_BLOCK128X128_FP32;
        const auto layout = nvfp4 ? QuantLayout::BatchedBlockScaleK16M128x4
                            : fp8 ? QuantLayout::BlockScaleM128K128
                                  : QuantLayout::Contiguous;
        const int h = nvfp4 ? 4096 : 2048, i = nvfp4 ? 1536 : 768;
        using test::moe_util::DeviceSyntheticBank;
        auto gu   = DeviceSyntheticBank::create(ctx, format, layout, local, 2 * i, h, 415);
        auto down = DeviceSyntheticBank::create(ctx, format, layout, local, h, i, 416);
        EplbLayerRegistration reg;
        auto& s          = reg.signature;
        s.gate_up_format = s.down_format = format;
        s.gate_up_layout = s.down_layout = layout;
        s.global_experts                 = experts;
        s.top_k                          = k;
        s.hidden_size                    = h;
        s.local_inter_size               = i;
        reg.bank_view = {gu.dev_matrix_view, down.dev_matrix_view, experts, MemoryKind::Device,
                         ctx.device_id()};
        reg.initial_logical_to_physical.resize(experts, kInvalidSlot);
        for (int e = 0; e < local; ++e) reg.initial_logical_to_physical[e] = e;
        DeviceBuffer indices(ctx.device_id(), experts * 4);
        indices.copy_from_host(reg.initial_logical_to_physical.data(), indices.size());
        reg.logical_to_physical_dev          = indices.span();
        reg.bank_view.gate_up.expert_indices = reg.bank_view.down.expert_indices =
            reinterpret_cast<const std::uint32_t*>(indices.data());
        if (fp8)
            reg.ffn_spec.gate_up_policy = reg.ffn_spec.down_policy = ops::ActivationPolicy::AllowA8;
        if (nvfp4) {
            reg.ffn_spec.gate_up_policy = reg.ffn_spec.down_policy = ops::ActivationPolicy::AllowA4;
            reg.calibration.gate_up_scalar = calibrated ? 719.7991333f : 0.f;
            reg.calibration.down_scalar    = 313.927002f;
        }
        auto& payload      = reg.slot_payload;
        payload.slot_count = local;
        payload.device_id  = ctx.device_id();
        for (const auto& matrix : {reg.bank_view.gate_up, reg.bank_view.down}) {
            auto plane = [&](const void* ptr, std::uint64_t stride) {
                if (!ptr || !stride) return;
                payload.planes[payload.plane_count++] = {
                    static_cast<std::byte*>(const_cast<void*>(ptr)), stride, stride,
                    MemoryKind::Device, ctx.device_id()};
                payload.slot_bytes += stride;
            };
            plane(matrix.codes, matrix.code_stride);
            plane(matrix.scales, matrix.scale_stride);
            plane(matrix.matrix_scales, matrix.matrix_scale_stride * sizeof(float));
        }
        s.slot_bytes = payload.slot_bytes;
        s.has_matrix_scales =
            reg.bank_view.gate_up.matrix_scales || reg.bank_view.down.matrix_scales;
        const auto begin   = Clock::now();
        const auto c       = calibrator->calibrate(reg, ep);
        const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
        const auto dir     = std::filesystem::temp_directory_path() /
                         ("ninfer-eplb-gpu-" + std::to_string(getpid()));
        CalibCacheKey key{ctx.properties().name, ep, 1, "routed", s, "test"};
        REQUIRE(save_calibrated_curve(dir, key, c));
        const auto start = Clock::now();
        const auto hit   = load_calibrated_curve(dir, key);
        const auto us    = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        EplbRuntimeConfig cfg;
        cfg.ep_size                     = ep;
        cfg.max_routed_tokens_per_call  = ep * 1024;
        cfg.gpu_sku_fingerprint         = key.gpu_sku_fingerprint;
        cfg.kernel_build_fingerprint    = key.kernel_build_fingerprint;
        cfg.moe_backend_name            = key.moe_backend_name;
        cfg.config.calib_cache_dir      = dir;
        cfg.config.extra_slots_per_rank = 0;
        cfg.config.mode                 = EplbMode::On;
        cfg.config.fast_window_steps    = 1;
        cfg.config.slow_window_steps    = 2;
        EplbRuntime rt(cfg, nullptr, nullptr, nullptr, &ctx);
        const auto layer = rt.register_layer(reg);
        rt.finalize_and_calibrate();
        CHECK(rt.stats().calib_cache_hits == 1);
        CHECK(rt.curve(layer).t_hat == c.t_hat);
        const auto* view = rt.layer_view(layer);
        REQUIRE(view != nullptr);
        const auto counter = rt.hit_counter(layer);
        for (unsigned step = 1; step <= 2; ++step) {
            rt.on_step_begin(step, step == 1 ? 32 : 262144, {});
            const auto ack = rt.on_step_end(step);
            CHECK(ack.active);
            unsigned active = 0, bank = 0;
            CUDA_CHECK(
                cudaMemcpy(&active, view->global_active_tokens_dev, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&bank, counter.bank_dev, 4, cudaMemcpyDeviceToHost));
            CHECK(active == (step == 1 ? 32U : ep * 1024));
            CHECK(bank == (step == 1 ? 0U : 1U));
        }
        rt.reset_observations_after_warmup();
        std::filesystem::remove_all(dir);
        std::printf("%s H%d I%d E%u K%d EP%u: %.3fs t1=%.5fus t512=%.5fus split=%.4f beta=%.5f "
                    "slope=%.6f cache=%.2fus\n",
                    calibrated ? "NVFP4-calibrated"
                    : nvfp4    ? "NVFP4"
                    : fp8      ? "FP8"
                               : "BF16",
                    h, i, experts, k, ep, elapsed, c.t_hat.front(), c.t_hat.back(), c.n_split,
                    c.beta_tail, c.tail_slope, us);
        REQUIRE(hit.has_value());
        measurements.push_back({c, *hit, us});
    }
    ninfer::log::set_level(saved);
    return measurements;
}

const std::vector<Measurement>& results() {
    static const auto samples = measure_banks();
    return samples;
}

TEST_CASE("EPLB cold routed MoE calibration and cache reload") {
    for (const auto& m : results()) {
        CHECK(m.cached.t_hat == m.curve.t_hat);
        CHECK(std::is_sorted(m.curve.t_hat.begin(), m.curve.t_hat.end()));
        CHECK(m.curve.valid());
    }
}

// Compute Sanitizer instruments the timed device instructions. Only apply physical
// latency and split checks to uninstrumented measurements of the same workload.
TEST_CASE("EPLB uninstrumented cold latency, split and cache hit time") {
    for (const auto& m : results()) {
        CHECK(m.cache_us < 1000);
        CHECK(m.curve.t_hat.front() > 1);
        CHECK(m.curve.t_hat.front() < 100);
        CHECK(m.curve.n_split > 1);
        CHECK(m.curve.n_split < 4096);
    }
}
} // namespace
