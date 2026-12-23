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
    const double mixed  = profile.mixed_bw_gbps > 0. ? profile.mixed_bw_gbps : profile.hbm_bw_gbps;
    std::printf("mHC S=4 alias=disjoint protocol=%s%s%s timing=%s calls=%d flush_MiB=%zu(%.1fx L2) "
                "warmup=%d repeat=%d live_read=%.1f read=%.1f mixed=%.1f GB/s\n",
                protocol_name(mcfg.cache), mcfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
                warm_marker(mcfg.cache), timing_name(mcfg.timing), mcfg.calls_per_sample,
                flush.bytes() >> 20, flush.l2_multiplier(), mcfg.warmup, mcfg.repeat,
                hw.live_read_gbs, profile.hbm_bw_gbps, mixed);
    constexpr int max_m = kMaxMhcColumns;
    for (auto [h, interleaved] : {std::pair{4096, false}, {5120, false}, {5120, true}}) {
        const DType bias_type = interleaved ? DType::FP32 : DType::BF16;
        const MhcGeometry g{h, 4};
        const auto projection = make_w(dev, QType::BF16, 24, 4 * h, 7100);
        auto x                = alloc_t(dev, DType::BF16, {h, 4, max_m}, 7101, -2, 2);
        auto y                = alloc_t(dev, DType::BF16, {h, max_m}, 7103, -1, 1);
        auto aux              = alloc_t(dev, DType::BF16, {h, max_m}, 7105, -1, 1);
        auto b                = alloc_t(dev, bias_type, {24}, 7107);
        auto scale            = alloc_t(dev, bias_type, {3}, 7109, 0.5F, 1.5F);
        auto gamma            = alloc_t(dev, DType::BF16, {h}, 7111, -1, 1);
        auto q                = alloc_t(dev, DType::FP32, {4, max_m}, 7113, 0, 2);
        auto c                = alloc_t(dev, DType::FP32, {4, 4, max_m}, 7117, 0.01F, 0.5F);
        auto updated          = alloc_t(dev, DType::BF16, {h, 4, max_m});
        auto u                = alloc_t(dev, DType::BF16, {h, max_m});
        auto nq               = alloc_t(dev, DType::FP32, {4, max_m});
        auto nc               = alloc_t(dev, DType::FP32, {4, 4, max_m});
        auto tap              = alloc_t(dev, DType::BF16, {h, max_m});
        auto prior            = alloc_t(dev, DType::FP32, {4, max_m}, 7121, 0.F, 1.F);
        auto np               = alloc_t(dev, DType::FP32, {4, max_m});
        MhcPreWeights w{projection.w, b.t, scale.t, gamma.t};
        MhcParams params{.coeff_epsilon = 1.e-5F};
        if (interleaved)
            params = {.coeff_epsilon              = 1.e-20F,
                      .branch_epsilon             = 1.e-20F,
                      .pre_epsilon                = 0.F,
                      .sinkhorn_epsilon           = 1.e-20F,
                      .sinkhorn_iters             = 20,
                      .round_pre_collapse_to_bf16 = true};
        DeviceBuffer scratch(dev.device_id(),
                             std::max({mhc_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_expand_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_post_pre_workspace_capacity_bytes(g, 1, max_m),
                                       mhc_post_mean_norm_workspace_capacity_bytes(g, 1, max_m)}));
        WorkspaceArena arena(scratch.span());
        // Keep allocations identical on partial sweeps near the L2 transition.
        for (int m : cfg.mhc_columns) {
            Tensor tx(x.buf.span(), DType::BF16, {h, 4, m}), ty(y.buf.span(), DType::BF16, {h, m});
            Tensor ta(aux.buf.span(), DType::BF16, {h, m});
            Tensor tr(updated.buf.span(), DType::BF16, {h, 4, m}),
                tt(tap.buf.span(), DType::BF16, {h, m, 1});
            MhcCoefficients prev{Tensor(q.buf.span(), DType::FP32, {4, m}),
                                 Tensor(c.buf.span(), DType::FP32, {4, 4, m})};
            MhcPreOutputs out{Tensor(u.buf.span(), DType::BF16, {h, m}),
                              {Tensor(nq.buf.span(), DType::FP32, {4, m}),
                               Tensor(nc.buf.span(), DType::FP32, {4, 4, m})}};
            Tensor ext(prior.buf.span(), DType::FP32, {4, m});
            if (interleaved) out.coefficients.pre = Tensor(np.buf.span(), DType::FP32, {4, m});
            const auto* gates = interleaved ? &ext : nullptr;
            auto measure      = [&](const char* name, std::size_t reads, std::size_t writes,
                               std::size_t flops, auto fn) {
                const auto bytes = reads + writes;
                // The cold read set must reach DRAM. A write-back L2 can retain
                // part of the output beyond the graph's stop event.
                const WorkloadModel work{.read_bytes  = static_cast<double>(reads),
                                              .write_bytes = static_cast<double>(writes),
                                              .flops       = static_cast<double>(flops),
                                              .peak_tflops = profile.bf16_tflops};
                auto st        = run_timing(dev, cfg, flush, fn);
                const auto chk = evaluate_roofline_check(hw, st, work, mcfg.cache);
                audit.record(chk);
                const char* flag = chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "";
                const auto mandatory = reads + (writes > hw.l2_bytes ? writes - hw.l2_bytes : 0);
                std::printf(
                    "%s H=%d M=%d %.3f us %.3f GB/s %.2f%% logical/mixed bytes=%zu min=%.3f "
                         "p95=%.3f mode=%s reads=%zu writes=%zu flops=%zu cold_min_bytes=%zu%s\n",
                    name, h, m, st.median_us, chk.eff_bw_gbs, chk.eff_bw_gbs * 100 / mixed, bytes,
                    st.min_us, st.p95_us, interleaved ? "interleaved" : "standard", reads, writes,
                    flops, mandatory, flag);
            };
            const std::size_t block = ty.bytes(), res = tx.bytes(),
                              coeff = prev.post.bytes() + prev.mix.bytes(),
                              pre   = gates ? ext.bytes() : 0;
            const std::size_t weights =
                projection.w.payload_bytes + b.t.bytes() + scale.t.bytes() + gamma.t.bytes();
            // Leading feature-wise work, FMA=2. Projection and coefficient RMS cost
            // 2*(24+1)*4H, collapse 8H, branch RMS and gain 4H. Exclude scalar
            // gates, Sinkhorn and conversions from the dense arithmetic model.
            const std::size_t features = std::size_t(h) * m;
            const auto pre_ops = 212 * features, post_ops = 40 * features;
            measure("mhc_pre", weights + res + pre, block + coeff + pre, pre_ops,
                    [&] { mhc_pre(tx, w, params, out, arena, exec, gates); });
            if (!interleaved)
                measure("mhc_post", res + block + coeff, res, post_ops,
                        [&] { mhc_post(tx, ty, prev, tr, exec); });
            measure("mhc_expand_pre", weights + block + pre, res + block + coeff + pre, pre_ops,
                    [&] { mhc_expand_pre(ty, w, params, tr, out, arena, exec, gates); });
            for (bool capture : {false, true}) {
                measure(capture ? "mhc_post_pre_tap" : "mhc_post_pre",
                        weights + res + block + coeff + pre,
                        res + (capture ? 2 : 1) * block + coeff + pre,
                        post_ops + pre_ops + (capture ? 4 * features : 0), [&] {
                            mhc_post_pre(tx, ty, prev, w, params, tr, out, arena, exec,
                                         {.mean_tap = capture ? &tt : nullptr, .external_pre_mix = gates});
                        });
            }
            measure("mhc_post_pre_aux", weights + res + 2 * block + coeff + pre,
                    res + block + coeff + pre, post_ops + pre_ops + features, [&] {
                        mhc_post_pre(tx, ty, prev, w, params, tr, out, arena, exec,
                                     {.aux_block_output = &ta, .external_pre_mix = gates});
                    });
            measure("mhc_post_mean_norm", res + block + coeff + gamma.t.bytes() + pre,
                    interleaved ? 2 * block : block, post_ops + (interleaved ? 12 : 8) * features,
                    [&] {
                        mhc_post_mean_norm(tx, ty, prev, gamma.t, params.branch_epsilon,
                                           out.block_input, arena, exec,
                                           {.collapse_pre_mix = gates,
                                            .round_collapse_to_bf16 = interleaved,
                                            .collapsed_pre_norm_out = interleaved ? &tt : nullptr});
                    });
        }
    }
}
