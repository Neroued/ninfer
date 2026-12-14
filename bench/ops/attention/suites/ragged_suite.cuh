#pragma once

#include "decode_suite.cuh"

namespace ninfer::ops::bench_attn {

struct RaggedScenario {
    const char* name;
    std::vector<std::pair<std::int32_t, std::int32_t>> segs; // (W_s, Prefix_s)
};

inline void run_ragged_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                             const BenchConfig& cfg, std::uint64_t* flush_buf,
                             std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, false);
    const AttentionHeadGeometry g{256, 24, 4};

    std::vector<RaggedScenario> scenarios;
    // 1. Skewed decode (1 long 64K + 15 short 512)
    {
        RaggedScenario sc{"skew_1x64K_15x512", {}};
        sc.segs.push_back({1, 65536});
        for (int i = 0; i < 15; ++i) { sc.segs.push_back({1, 512}); }
        scenarios.push_back(std::move(sc));
    }
    // 2. Mixed Prefill + Decode (1x W=1024 P=4096 + 15x W=1 L=4096)
    {
        RaggedScenario sc{"mix_1xP1024_15xD4K", {}};
        sc.segs.push_back({1024, 4096});
        for (int i = 0; i < 15; ++i) { sc.segs.push_back({1, 4096}); }
        scenarios.push_back(std::move(sc));
    }
    // 3. Multi-Verify heterogenous lengths
    {
        RaggedScenario sc{"multi_verify_16seq", {}};
        for (int i = 0; i < 4; ++i) { sc.segs.push_back({8, 16384}); }
        for (int i = 0; i < 8; ++i) { sc.segs.push_back({4, 4096}); }
        for (int i = 0; i < 4; ++i) { sc.segs.push_back({1, 32768}); }
        scenarios.push_back(std::move(sc));
    }
    // 4. Chunked prefill batch (2x W=1024 P=16384 + 2x W=256 P=4096)
    {
        RaggedScenario sc{"chunked_prefill_4seq",
                          {{1024, 16384}, {1024, 16384}, {256, 4096}, {256, 4096}}};
        scenarios.push_back(std::move(sc));
    }

    scenarios.push_back({"hetero_1xP256_128K_4xP1024_512",
                         {{256, 131072}, {1024, 512}, {1024, 512}, {1024, 512}, {1024, 512}}});
    RaggedScenario skew{"skew_ragged_B256", {}};
    for (int i = 0; i < 256; ++i) { skew.segs.emplace_back(1, i < 2 ? 131072 : 512); }
    scenarios.push_back(std::move(skew));

    const std::vector<std::string> fmts{"bf16", "fp8", "k8v4"};

    for (const auto& fname : fmts) {
        if (!want_format(cfg, fname.c_str())) { continue; }
        const auto fmt   = make_format_by_name(fname);
        const auto codec = common::classify_kv_codec(fmt, g, "bench_ragged");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);

        for (const auto& sc : scenarios) {
            const std::int32_t S = static_cast<std::int32_t>(sc.segs.size());
            std::vector<std::int32_t> cu{0}, tbl(S), pos;
            std::int32_t max_w = 0, max_end = 0;
            double visits = 0.0, uniq_kv = 0.0, uniq_pages = 0.0;
            for (std::int32_t s = 0; s < S; ++s) {
                const std::int32_t ws = sc.segs[static_cast<std::size_t>(s)].first;
                const std::int32_t ps = sc.segs[static_cast<std::size_t>(s)].second;
                cu.push_back(cu.back() + ws);
                tbl[static_cast<std::size_t>(s)] = s;
                max_w                            = std::max(max_w, ws);
                max_end                          = std::max(max_end, ps + ws);
                for (std::int32_t w = 0; w < ws; ++w) { pos.push_back(ps + w); }
                visits += static_cast<double>(ws) * (ps + 0.5 * (ws + 1));
                uniq_kv += static_cast<double>(ps + ws);
                uniq_pages += static_cast<double>((ps + ws + 63) / 64);
            }
            const std::int32_t N     = cu.back();
            const std::uint32_t maxp = static_cast<std::uint32_t>((max_end + 63) / 64);
            std::vector<int> lengths;
            for (const auto& [w, prefix] : sc.segs) { lengths.push_back(w + prefix); }
            const auto pages = S > 128 ? static_cast<std::size_t>(uniq_pages)
                                       : static_cast<std::size_t>(S) * maxp;
            const std::size_t est = pages * 64 * g.kv_heads * static_cast<std::size_t>(kvb) +
                                    (64ULL << 20);
            if (!fits_vram(est)) { continue; }

            auto kv                 = S > 128 ? make_variable_paged_kv(dev, g, fmt, lengths)
                                              : BenchPagedKv::create(dev, g, fmt, S, maxp);
            const std::size_t q_el  = static_cast<std::size_t>(N) * g.query_heads * g.head_dim;
            const std::size_t kv_el = static_cast<std::size_t>(N) * g.kv_heads * g.head_dim;
            DeviceBuffer q_buf(dev.device_id(), q_el * 2);
            DeviceBuffer k_buf(dev.device_id(), kv_el * 2);
            DeviceBuffer v_buf(dev.device_id(), kv_el * 2);
            DeviceBuffer o_buf(dev.device_id(), q_el * 2);
            fill_bf16_fast(dev, q_buf.data(), q_el, 401);
            fill_bf16_fast(dev, k_buf.data(), kv_el, 402);
            fill_bf16_fast(dev, v_buf.data(), kv_el, 403);
            Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, N});
            Tensor dk(k_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, N});
            Tensor dv(v_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, N});
            Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, N});
            auto dcu  = DeviceI32::from_host(dev, {S + 1}, cu);
            auto dtbl = DeviceI32::from_host(dev, {S}, tbl);
            auto dpos = DeviceI32::from_host(dev, {N}, pos);
            RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, S, N, max_w};
            const std::size_t ws_bytes = causal_paged_attention_ragged_workspace_capacity_bytes(
                g, fmt, N, N, S, S, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
            WorkspaceArena ws(ws_buf.span());
            AttentionMathOptions opts{};
            opts.hadamard_k = fmt.hadamard_k;
            opts.hadamard_v = fmt.hadamard_v;

            auto ts = bench::measure_op(
                dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_buf,
                [&]() {
                    ws.reset();
                    causal_paged_attention(dq, dk, dv, rb, g, kv.track, 0, ws, dout, exec, opts);
                });

            const double flops     = 4.0 * g.query_heads * g.head_dim * visits;
            const double min_bytes = uniq_kv * g.kv_heads * kvb + uniq_pages * 4.0 +
                                     static_cast<double>(q_el) * 4.0 +
                                     static_cast<double>(kv_el) * 4.0 +
                                     static_cast<double>(N) * g.kv_heads * kvb;
            const double peak_tf = effective_peak_tflops(hw, codec, max_w > 16);
            auto rec = evaluate_roofline(hw, "ragged", "", sc.name, fname, N, S, max_w, max_end,
                                         use_graph, cfg.cold_cache, ts, flops, min_bytes, peak_tf);
            print_record(rec);
            out.push_back(std::move(rec));
        }
    }
}

} // namespace ninfer::ops::bench_attn
