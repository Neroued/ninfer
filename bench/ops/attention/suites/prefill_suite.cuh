#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

inline void run_prefill_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                              const BenchConfig& cfg, std::uint64_t* flush_buf,
                              std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, false);
    const AttentionHeadGeometry g{256, 24, 4};

    const std::vector<std::string> fmts = {"bf16", "int8", "fp8", "nvfp4", "k8v4"};
    const std::vector<std::pair<std::int32_t, std::int32_t>> wp_list =
        (cfg.profile == "full")
            ? std::vector<std::pair<std::int32_t, std::int32_t>>{
                  {64, 0},   {128, 0},  {256, 0},  {512, 0},   {1024, 0}, {2048, 0}, {4096, 0},
                  {256, 4096}, {512, 16384}, {1024, 32768},
                  {2048, 65536}, {512, 131072}, {512, 262144}}
            : std::vector<std::pair<std::int32_t, std::int32_t>>{
                  {128, 0}, {512, 0}, {2048, 0}, {4096, 0},
                  {512, 16384}, {2048, 65536}, {512, 131072}, {512, 262144}};

    for (const auto& fname : fmts) {
        if (!want_format(cfg, fname.c_str())) { continue; }
        const auto fmt   = make_format_by_name(fname);
        const auto codec = common::classify_kv_codec(fmt, g, "bench_prefill");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);

        for (const auto& [W, P] : wp_list) {
            const std::size_t est_b = static_cast<std::size_t>(P + W + 64) * g.kv_heads *
                                      static_cast<std::size_t>(kvb) + (128ULL << 20);
            if (!fits_vram(est_b)) { continue; }
            const std::uint32_t pages = static_cast<std::uint32_t>((P + W + 63) / 64);
            auto kv                   = BenchPagedKv::create(dev, g, fmt, 1, pages);
            const std::size_t q_el    = static_cast<std::size_t>(W) * g.query_heads * g.head_dim;
            const std::size_t kv_el   = static_cast<std::size_t>(W) * g.kv_heads * g.head_dim;
            DeviceBuffer q_buf(dev.device_id(), q_el * 2);
            DeviceBuffer k_buf(dev.device_id(), kv_el * 2);
            DeviceBuffer v_buf(dev.device_id(), kv_el * 2);
            DeviceBuffer o_buf(dev.device_id(), q_el * 2);
            fill_bf16_fast(dev, q_buf.data(), q_el, 301);
            fill_bf16_fast(dev, k_buf.data(), kv_el, 302);
            fill_bf16_fast(dev, v_buf.data(), kv_el, 303);
            Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, W, 1});
            Tensor dk(k_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, W, 1});
            Tensor dv(v_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, W, 1});
            Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, W, 1});
            std::vector<std::int32_t> hpos(static_cast<std::size_t>(W));
            for (std::int32_t w = 0; w < W; ++w) { hpos[static_cast<std::size_t>(w)] = P + w; }
            auto dpos = DeviceI32::from_host(dev, {W, 1}, hpos);
            auto dtbl = DeviceI32::from_host(dev, {1}, {0});
            const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
                g, fmt, 1, W, W, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
            WorkspaceArena ws(ws_buf.span());
            AttentionMathOptions opts{};
            opts.hadamard_k = fmt.hadamard_k;
            opts.hadamard_v = fmt.hadamard_v;
            const Tensor empty_t{};

            auto ts = bench::measure_op(
                dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_buf,
                [&]() {
                    ws.reset();
                    causal_paged_attention(dq, dk, dv, dpos.tensor, empty_t, dtbl.tensor, g,
                                           kv.track, 0, ws, dout, exec, opts);
                });

            // Exact causal triangle + prefix FLOPs
            const double visits = static_cast<double>(W) * (P + 0.5 * (W + 1));
            const double flops  = 4.0 * g.query_heads * g.head_dim * visits;
            const double min_bytes = static_cast<double>(P + W) * g.kv_heads * kvb +
                                     static_cast<double>(pages) * 4.0 +
                                     static_cast<double>(q_el) * 4.0 +
                                     static_cast<double>(kv_el) * 4.0 +
                                     static_cast<double>(W) * g.kv_heads * kvb;

            // TiledMMA uses MXFP8 QK for fp8/k8v4 when W >= threshold (~128)
            const bool mxfp8_active = (W >= 128);
            const double peak_tf    = effective_peak_tflops(hw, codec, mxfp8_active);

            char cname[64], skey[48];
            std::snprintf(cname, sizeof(cname), "W=%d P=%d", W, P);
            std::snprintf(skey, sizeof(skey), "P=%d", P);
            auto rec = evaluate_roofline(hw, "prefill", skey, cname, fname, W, 1, W, P, use_graph,
                                         cfg.cold_cache, ts, flops, min_bytes, peak_tf);
            print_record(rec);
            out.push_back(std::move(rec));
        }
    }
}

} // namespace ninfer::ops::bench_attn
