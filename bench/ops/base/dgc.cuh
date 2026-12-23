#pragma once

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"

namespace ninfer::ops::bench {

// TP2 measures the local contribution up to the collective and a separate
// post-reduction path. No communication is included in the chain cost.
inline void bench_dgc(const DeviceContext& dev, const MeasureConfig& cfg,
                      const L2FlushContext& flush, const HardwareRoofline& hw,
                      AuditSummary& audit) {
    validate_unindexed_measure_config(cfg);
    constexpr int h = 4096, g = h / 16, max_tokens = 16 * 8;
    const auto exec = dev.compute_view();
    const auto id   = dev.device_id();
    auto bf16       = [&](std::size_t n, unsigned seed) {
        DeviceBuffer buf(id, 2 * n);
        fill_bf16_uniform_kernel<<<256, 256, 0, cuda_stream_of(exec)>>>(
            reinterpret_cast<__nv_bfloat16*>(buf.data()), n, seed, -0.1F, 0.1F);
        return buf;
    };
    auto gamma = bf16(h, 103), base = bf16(4 * h, 105), res = bf16(h * max_tokens, 107);
    auto delta = bf16(4 * g * max_tokens, 109);
    DeviceBuffer tmp(id, 2 * h * max_tokens), out(id, 2 * h * max_tokens);
    Tensor norm(gamma.span(), DType::BF16, {h}), kernel(base.span(), DType::BF16, {h, 2, 2});
    constexpr auto policy = ActivationPolicy::A16Only;
    std::printf("# DGC protocol=%s%s%s timing=%s calls=%d flush=%zuMiB(%.1fx L2) live_read=%.1fGB/s\n",
                protocol_name(cfg.cache), cfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
                warm_marker(cfg.cache), timing_name(cfg.timing), cfg.calls_per_sample,
                flush.bytes() >> 20, flush.l2_multiplier(), hw.live_read_gbs);
    std::puts("op,K,W,B,median_us,min_us,p95_us,bytes,flops,check");
    for (int k : {0, 2048, 4096, 6144, 12288}) {
        const bool prepare = k == 0;
        const int cols = prepare ? h : k, rows = prepare ? 4 * g : h;
        auto x         = bf16(cols * max_tokens, 101);
        const auto cap = linear_workspace_capacity_bytes(QType::BF16, QuantLayout::Contiguous, rows,
                                                         cols, policy, 1, max_tokens);
        DeviceBuffer scratch(id, std::max<std::size_t>(cap, 256));
        WorkspaceArena ws(scratch.span());
        const std::size_t weight_bytes = 2ULL * cols * rows;
        auto wb = test_util::make_test_weight(dev, QType::BF16, rows, cols, 117, 0.05F, false);
        test_util::prepare_test_weight(wb, exec);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int w = 2; w <= 16; ++w) {
            for (int b = 1; b <= 8; ++b) {
                const int m = w * b;
                Tensor input(x.span(), DType::BF16, {cols, m});
                Tensor proj(tmp.span(), DType::BF16, {h, m});
                Tensor d(delta.span(), DType::BF16, {4 * g, m});
                Tensor r(res.span(), DType::BF16, {h, w, b});
                Tensor y(out.span(), DType::BF16, {h, w, b});
                for (int add = 0; add <= int(!prepare); ++add) {
                    auto launch = [&]() {
                        ws.reset();
                        if (prepare) {
                            rmsnorm(input, norm, proj, exec, {.epsilon = 1e-6F});
                            linear(proj, wb.weight, d, policy, ws, exec);
                        } else {
                            linear(input, wb.weight, proj, policy, ws, exec);
                        }
                        dynamic_grouped_conv(
                            proj.view({h, w, b}), kernel, d.view({4 * g, w, b}), y, exec,
                            {.side = prepare ? 0 : 1, .residual = add ? &r : nullptr});
                    };
                    const auto st    = measure_op(dev, cfg, flush, launch);
                    const auto bytes = weight_bytes + 2ULL * (cols + h + add * h) * m +
                                       (prepare ? 6ULL : 4ULL) * h + 4ULL * g * m -
                                       (prepare ? 0ULL : 2ULL * g * b);
                    const double flops = 2.0 * rows * cols * m;
                    const auto chk     = evaluate_roofline_check(
                        hw, st,
                        WorkloadModel::total_io(static_cast<double>(bytes), flops,
                                                hw.bf16_f32_tflops, /*intra_call_reuse=*/true),
                        cfg.cache);
                    audit.record(chk);
                    std::printf("%s,%d,%d,%d,%.4f,%.4f,%.4f,%zu,%llu,%s\n",
                                prepare ? "prepare"
                                : add   ? "finish"
                                        : "contribution",
                                cols, w, b, st.median_us, st.min_us, st.p95_us, std::size_t(bytes),
                                static_cast<unsigned long long>(flops),
                                chk.flag_over_live_bw ? "CHECK" : "OK");
                }
            }
        }
    }
}
} // namespace ninfer::ops::bench
