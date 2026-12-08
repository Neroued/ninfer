#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

inline void run_verify_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                             const BenchConfig& cfg, std::uint64_t* flush_buf,
                             std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, true);
    const AttentionHeadGeometry g{256, 24, 4};

    const std::vector<std::int32_t> widths =
        (cfg.profile == "full") ? std::vector<std::int32_t>{1, 2, 3, 4, 6, 8, 12, 16}
                                : std::vector<std::int32_t>{1, 2, 4, 8, 16};
    const std::vector<std::pair<std::int32_t, std::int32_t>> bl_list =
        (cfg.profile == "full")
            ? std::vector<std::pair<std::int32_t, std::int32_t>>{{1, 4096}, {1, 32768}, {4, 16384}, {16, 4096}}
            : std::vector<std::pair<std::int32_t, std::int32_t>>{{1, 16384}, {8, 8192}};

    const std::vector<std::string> fmts =
        (cfg.profile == "full") ? std::vector<std::string>{"bf16", "fp8", "nvfp4", "k8v4"}
                                : std::vector<std::string>{"bf16", "fp8"};

    for (const auto& fname : fmts) {
        if (!want_format(cfg, fname.c_str())) { continue; }
        const auto fmt   = make_format_by_name(fname);
        const auto codec = common::classify_kv_codec(fmt, g, "bench_verify");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);

        for (const auto& [B, L] : bl_list) {
            const std::uint32_t pages = static_cast<std::uint32_t>((L + 32 + 63) / 64);
            auto kv                   = BenchPagedKv::create(dev, g, fmt, B, pages);
            for (const std::int32_t W : widths) {
                const std::size_t q_el  = static_cast<std::size_t>(B) * W * g.query_heads * g.head_dim;
                const std::size_t kv_el = static_cast<std::size_t>(B) * W * g.kv_heads * g.head_dim;
                DeviceBuffer q_buf(dev.device_id(), q_el * 2);
                DeviceBuffer k_buf(dev.device_id(), kv_el * 2);
                DeviceBuffer v_buf(dev.device_id(), kv_el * 2);
                DeviceBuffer o_buf(dev.device_id(), q_el * 2);
                fill_bf16_fast(dev, q_buf.data(), q_el, 201);
                fill_bf16_fast(dev, k_buf.data(), kv_el, 202);
                fill_bf16_fast(dev, v_buf.data(), kv_el, 203);
                Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, W, B});
                Tensor dk(k_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, W, B});
                Tensor dv(v_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, W, B});
                Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, W, B});
                std::vector<std::int32_t> hpos(static_cast<std::size_t>(B) * W);
                for (std::int32_t b = 0; b < B; ++b) {
                    for (std::int32_t w = 0; w < W; ++w) {
                        hpos[static_cast<std::size_t>(b) * W + w] = L + w;
                    }
                }
                std::vector<std::int32_t> htbl(static_cast<std::size_t>(B));
                std::iota(htbl.begin(), htbl.end(), 0);
                auto dpos = DeviceI32::from_host(dev, {W, B}, hpos);
                auto dtbl = DeviceI32::from_host(dev, {B}, htbl);
                const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
                    g, fmt, B, W, W, dev.multiprocessor_count());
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

                // Exact causal useful key visits summed over i=0..W-1: L+1 .. L+W
                const double visits = static_cast<double>(B) * W * (L + 0.5 * (W + 1));
                const double flops  = 4.0 * g.query_heads * g.head_dim * visits;
                const double min_bytes =
                    static_cast<double>(B) * (L + W) * g.kv_heads * kvb +
                    static_cast<double>(B) * pages * 4.0 + static_cast<double>(q_el) * 4.0 +
                    static_cast<double>(kv_el) * 4.0 +
                    static_cast<double>(B) * W * g.kv_heads * kvb;

                char cname[64], skey[48];
                std::snprintf(cname, sizeof(cname), "B=%d W=%d L=%d", B, W, L);
                std::snprintf(skey, sizeof(skey), "B=%d_L=%d", B, L);
                auto rec = evaluate_roofline(hw, "verify", skey, cname, fname, W, B, W, L,
                                             use_graph, cfg.cold_cache, ts, flops, min_bytes,
                                             hw.bf16_f32_tflops);
                print_record(rec);
                out.push_back(std::move(rec));
            }
        }
    }
}

} // namespace ninfer::ops::bench_attn
