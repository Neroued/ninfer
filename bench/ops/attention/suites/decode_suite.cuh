#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

inline void run_decode_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                             const BenchConfig& cfg, std::uint64_t* flush_buf,
                             std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec       = dev.compute_view();
    const bool use_graph  = resolve_graph(cfg, true);
    const std::vector<std::string> fmts = {"bf16", "int8", "fp8", "nvfp4", "k8v4"};
    const AttentionHeadGeometry g{256, 24, 4};

    const std::vector<std::pair<std::int32_t, std::int32_t>> points =
        (cfg.profile == "full")
            ? std::vector<std::pair<std::int32_t, std::int32_t>>{
                  {1, 1024},  {1, 4096},  {1, 16384},  {1, 65536},  {1, 131072},
                  {4, 4096},  {4, 16384}, {4, 65536},
                  {16, 1024}, {16, 4096}, {16, 16384}, {16, 65536},
                  {1, 262144}, {32, 4096}, {32, 16384},
                  {64, 4096}, {64, 16384}, {128, 4096}, {256, 4096}}
            : std::vector<std::pair<std::int32_t, std::int32_t>>{
                  {1, 1024},  {1, 8192},  {1, 65536},  {1, 131072}, {1, 262144},
                  {8, 4096},  {8, 16384}, {16, 4096},  {16, 16384},
                  {64, 4096}, {128, 4096}, {256, 4096}};

    for (const auto& fname : fmts) {
        if (!want_format(cfg, fname.c_str())) { continue; }
        const auto fmt   = make_format_by_name(fname);
        const auto codec = common::classify_kv_codec(fmt, g, "bench_decode");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);
        const double pt  = effective_peak_tflops(hw, codec, false);

        for (const bool fused : {true, false}) {
            if (cfg.profile == "quick" && !fused && fname != "bf16" && fname != "fp8") { continue; }
            for (const auto& [B, L] : points) {
                const std::uint32_t pages =
                    static_cast<std::uint32_t>((L + 1 + static_cast<std::int32_t>(fmt.block_tokens) - 1) /
                                               static_cast<std::int32_t>(fmt.block_tokens));
                const std::size_t est_bytes = static_cast<std::size_t>(B) * (L + 64) * g.kv_heads *
                                              static_cast<std::size_t>(kvb) + (64ULL << 20);
                if (!fits_vram(est_bytes)) { continue; }

                auto kv = BenchPagedKv::create(dev, g, fmt, B, pages);
                const std::size_t q_el  = static_cast<std::size_t>(B) * g.query_heads * g.head_dim;
                const std::size_t kv_el = static_cast<std::size_t>(B) * g.kv_heads * g.head_dim;
                DeviceBuffer q_buf(dev.device_id(), q_el * 2);
                DeviceBuffer k_buf(dev.device_id(), kv_el * 2);
                DeviceBuffer v_buf(dev.device_id(), kv_el * 2);
                DeviceBuffer o_buf(dev.device_id(), q_el * 2);
                fill_bf16_fast(dev, q_buf.data(), q_el, 101);
                fill_bf16_fast(dev, k_buf.data(), kv_el, 102);
                fill_bf16_fast(dev, v_buf.data(), kv_el, 103);
                Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, B});
                Tensor dk(k_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, 1, B});
                Tensor dv(v_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, 1, B});
                Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, B});
                std::vector<std::int32_t> hpos(static_cast<std::size_t>(B), L);
                std::vector<std::int32_t> htbl(static_cast<std::size_t>(B));
                std::iota(htbl.begin(), htbl.end(), 0);
                auto dpos = DeviceI32::from_host(dev, {1, B}, hpos);
                auto dtbl = DeviceI32::from_host(dev, {B}, htbl);

                const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
                    g, fmt, B, 1, 1, dev.multiprocessor_count());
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
                        causal_paged_attention(dq, fused ? dk : empty_t, fused ? dv : empty_t,
                                               dpos.tensor, empty_t, dtbl.tensor, g, kv.track, 0,
                                               ws, dout, exec, opts);
                    });

                const double flops = 4.0 * B * g.query_heads * g.head_dim * static_cast<double>(L + 1);
                const double kv_read = static_cast<double>(B) * (L + 1) * g.kv_heads * kvb;
                const double pt_read = static_cast<double>(B) * pages * 4.0;
                const double qo_rw   = static_cast<double>(q_el) * 4.0;
                const double app_rw  = fused ? (static_cast<double>(kv_el) * 4.0 +
                                                static_cast<double>(B) * g.kv_heads * kvb)
                                             : 0.0;
                const double min_bytes = kv_read + pt_read + qo_rw + app_rw;

                char cname[64], skey[48];
                std::snprintf(cname, sizeof(cname), "B=%d L=%d %s", B, L,
                              fused ? "append" : "cached");
                std::snprintf(skey, sizeof(skey), "B=%d_%s", B, fused ? "append" : "cached");
                auto rec = evaluate_roofline(hw, "decode", skey, cname, fname, L, B, 1, L,
                                             use_graph, cfg.cold_cache, ts, flops, min_bytes, pt);
                print_record(rec);
                out.push_back(std::move(rec));
            }
        }
    }

    // Single-Graph Context-Invariance Sweep (L = 1K -> 4K -> 16K -> 64K -> 128K on ONE graph!)
    if (want_format(cfg, "bf16")) {
        const auto fmt   = make_format_by_name("bf16");
        const auto codec = common::classify_kv_codec(fmt, g, "bench_decode_inv");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);
        const std::int32_t B = 1, max_L = 131072;
        const std::uint32_t max_pages = (max_L + 64) / 64;
        if (fits_vram(static_cast<std::size_t>(max_L + 64) * g.kv_heads * static_cast<std::size_t>(kvb) + (64ULL << 20))) {
            auto kv = BenchPagedKv::create(dev, g, fmt, B, max_pages);
            const std::size_t q_el = static_cast<std::size_t>(g.query_heads) * g.head_dim;
            DeviceBuffer q_buf(dev.device_id(), q_el * 2), o_buf(dev.device_id(), q_el * 2);
            fill_bf16_fast(dev, q_buf.data(), q_el, 199);
            Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, 1});
            Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, 1});
            auto dpos = DeviceI32::from_host(dev, {1, 1}, {1024});
            auto dtbl = DeviceI32::from_host(dev, {1}, {0});
            const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
                g, fmt, 1, 1, 1, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
            WorkspaceArena ws(ws_buf.span());
            const Tensor empty_t{};

            // Capture ONCE at L=1024
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            ws.reset();
            causal_paged_attention(dq, empty_t, empty_t, dpos.tensor, empty_t, dtbl.tensor, g,
                                   kv.track, 0, ws, dout, exec, {});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeThreadLocal));
            ws.reset();
            causal_paged_attention(dq, empty_t, empty_t, dpos.tensor, empty_t, dtbl.tensor, g,
                                   kv.track, 0, ws, dout, exec, {});
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            for (std::int32_t L : {1024, 4096, 16384, 65536, 131072}) {
                dpos.buf.copy_from_host(&L, sizeof(L));
                auto ts = bench::measure_op(dev, false, cfg.cold_cache, cfg.warmup, cfg.repeat,
                                            flush_bytes, flush_buf,
                                            [&]() { CUDA_CHECK(cudaGraphLaunch(gexec, cuda_stream_of(exec))); });
                const double flops = 4.0 * g.query_heads * g.head_dim * static_cast<double>(L + 1);
                const double min_bytes = static_cast<double>(L + 1) * g.kv_heads * kvb +
                                         static_cast<double>((L + 64) / 64) * 4.0 + q_el * 4.0;
                char cname[64];
                std::snprintf(cname, sizeof(cname), "1Graph-Inv B=1 L=%d", L);
                auto rec = evaluate_roofline(hw, "decode", "1graph_inv", cname, "bf16", L, 1, 1, L,
                                             true, cfg.cold_cache, ts, flops, min_bytes,
                                             hw.bf16_f32_tflops, "zero-patch");
                print_record(rec);
                out.push_back(std::move(rec));
            }
            CUDA_CHECK(cudaGraphExecDestroy(gexec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
}

} // namespace ninfer::ops::bench_attn
