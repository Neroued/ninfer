#pragma once

// Logical traffic counts each external operand once, including the projection,
// tap and coefficient tensors. Cold runs evict L2 before every single call (calls=1).
void bench_mhc_suite(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                     const HardwareRoofline& hw, AuditSummary& audit) {
    if (cfg.inplace && cfg.suite == "mhc")
        throw std::invalid_argument("mHC sweep requires disjoint replay inputs");
    const auto mcfg = make_measure_cfg(cfg);
    validate_unindexed_measure_config(mcfg);
    const auto exec     = dev.compute_view();
    const auto& profile = common::target_chip_profile(dev.device_id());
    const bool spark    = std::strcmp(profile.name, "dgx_spark") == 0;
    const double read   = spark ? 251.4 : hw.sustained_read_gbs;
    const double copy   = spark ? 236.9 : hw.sustained_read_gbs;
    std::printf(
        "mHC S=4 alias=disjoint protocol=%s%s%s timing=%s calls=%d flush_MiB=%zu(%.1fx L2) "
        "warmup=%d repeat=%d live_read=%.1f read=%.1f copy=%.1f GB/s\n",
        protocol_name(mcfg.cache), mcfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
        warm_marker(mcfg.cache), timing_name(mcfg.timing), mcfg.calls_per_sample,
        flush.bytes() >> 20, flush.l2_multiplier(), mcfg.warmup, mcfg.repeat, hw.live_read_gbs,
        read, copy);
    constexpr int max_m = 4096;
    for (int h : {4096, 5120}) {
        const MhcGeometry g{h, 4};
        const auto projection = make_w(dev, QType::BF16, 24, 4 * h, 7100);
        auto x                = alloc_t(dev, DType::BF16, {h, 4, max_m}, 7101, -2, 2);
        auto y                = alloc_t(dev, DType::BF16, {h, max_m}, 7103, -1, 1);
        auto b                = alloc_t(dev, DType::BF16, {24}, 7107);
        auto scale            = alloc_t(dev, DType::BF16, {3}, 7109, 0.5F, 1.5F);
        auto gamma            = alloc_t(dev, DType::BF16, {h}, 7111, -1, 1);
        auto q                = alloc_t(dev, DType::FP32, {4, max_m}, 7113, 0, 2);
        auto c                = alloc_t(dev, DType::FP32, {4, 4, max_m}, 7117, 0.01F, 0.5F);
        auto updated          = alloc_t(dev, DType::BF16, {h, 4, max_m});
        auto u                = alloc_t(dev, DType::BF16, {h, max_m});
        auto nq               = alloc_t(dev, DType::FP32, {4, max_m});
        auto nc               = alloc_t(dev, DType::FP32, {4, 4, max_m});
        auto tap              = alloc_t(dev, DType::BF16, {h, max_m});
        MhcPreWeights w{projection.w, b.t, scale.t, gamma.t};
        MhcParams params{.coeff_epsilon = 1.e-5F};
        DeviceBuffer scratch(dev.device_id(),
                             std::max({mhc_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_expand_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_post_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_post_mean_norm_workspace_capacity_bytes(g, 1, max_m)}));
        WorkspaceArena arena(scratch.span());
        // Keep allocations identical on partial sweeps near the L2 transition.
        for (int m : cfg.mhc_columns) {
            Tensor tx(x.buf.span(), DType::BF16, {h, 4, m}), ty(y.buf.span(), DType::BF16, {h, m});
            Tensor tr(updated.buf.span(), DType::BF16, {h, 4, m}),
                tt(tap.buf.span(), DType::BF16, {h, m, 1});
            MhcCoefficients prev{Tensor(q.buf.span(), DType::FP32, {4, m}),
                                 Tensor(c.buf.span(), DType::FP32, {4, 4, m})};
            MhcPreOutputs out{Tensor(u.buf.span(), DType::BF16, {h, m}),
                              {Tensor(nq.buf.span(), DType::FP32, {4, m}),
                               Tensor(nc.buf.span(), DType::FP32, {4, 4, m})}};
            auto measure = [&](const char* name, std::size_t reads, std::size_t writes,
                               double ceiling, auto fn) {
                const auto bytes = reads + writes;
                // The cold read set must reach DRAM. A write-back L2 can retain
                // part of the output beyond the graph's stop event.
                const WorkloadModel work{.read_bytes  = static_cast<double>(reads),
                                         .write_bytes = static_cast<double>(writes)};
                auto st        = run_timing(dev, cfg, flush, fn);
                const auto chk = evaluate_roofline_check(hw, st, work, mcfg.cache);
                audit.record(chk);
                const char* flag = chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "";
                std::printf("%s H=%d M=%d %.3f us %.3f GB/s %.2f%% Roofline bytes=%zu min=%.3f "
                            "p95=%.3f%s\n",
                            name, h, m, st.median_us, chk.eff_bw_gbs,
                            chk.eff_bw_gbs * 100 / ceiling, bytes, st.min_us, st.p95_us, flag);
            };
            const std::size_t block = ty.bytes(), res = tx.bytes(),
                              coeff = prev.post.bytes() + prev.mix.bytes();
            const std::size_t weights =
                projection.w.payload_bytes + b.t.bytes() + scale.t.bytes() + gamma.t.bytes();
            measure("mhc_pre", weights + res, block + coeff, read,
                    [&] { mhc_pre(tx, w, params, out, arena, exec); });
            measure("mhc_post", res + block + coeff, res, copy,
                    [&] { mhc_post(tx, ty, prev, tr, exec); });
            measure("mhc_expand_pre", weights + block, res + block + coeff, copy,
                    [&] { mhc_expand_pre(ty, w, params, tr, out, arena, exec); });
            for (bool capture : {false, true}) {
                measure(capture ? "mhc_post_pre_tap" : "mhc_post_pre",
                        weights + res + block + coeff, res + (capture ? 2 : 1) * block + coeff,
                        copy, [&] {
                            mhc_post_pre(tx, ty, prev, w, params, tr, out, arena, exec,
                                         capture ? &tt : nullptr);
                        });
            }
            measure("mhc_post_mean_norm", res + block + coeff + gamma.t.bytes(), block, read, [&] {
                mhc_post_mean_norm(tx, ty, prev, gamma.t, 1.e-5F, out.block_input, arena, exec);
            });
        }
    }
}
