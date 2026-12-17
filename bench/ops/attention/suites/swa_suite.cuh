#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

inline void run_swa_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                          const BenchConfig& cfg, std::uint64_t* flush_buf,
                          std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, true);

    // Part A: Paged Causal SWA (window=4096, circular 64 blocks = 4096 slots, L = 4K .. 128K -> O(W_win)!)
    if (want_format(cfg, "bf16")) {
        const AttentionHeadGeometry g{256, 24, 4};
        const auto fmt   = make_format_by_name("bf16");
        const auto codec = common::classify_kv_codec(fmt, g, "bench_paged_swa");
        const double kvb = kv_bytes_per_token_head(codec, g.head_dim);
        const std::uint32_t win = 4096, swa_blocks = 64;
        const std::int32_t B = 8;
        auto kv              = BenchPagedKv::create(dev, g, fmt, B, swa_blocks, swa_blocks);
        const std::size_t q_el = static_cast<std::size_t>(B) * g.query_heads * g.head_dim;
        DeviceBuffer q_buf(dev.device_id(), q_el * 2), o_buf(dev.device_id(), q_el * 2);
        fill_bf16_fast(dev, q_buf.data(), q_el, 501);
        Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, B});
        Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, 1, B});
        std::vector<std::int32_t> htbl(static_cast<std::size_t>(B));
        std::iota(htbl.begin(), htbl.end(), 0);
        auto dtbl = DeviceI32::from_host(dev, {B}, htbl);
        const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
            g, fmt, B, 1, 1, dev.multiprocessor_count());
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());
        AttentionMathOptions opts{};
        opts.sliding_window = win;
        const Tensor empty_t{};

        for (std::int32_t L : {4096, 16384, 65536, 131072}) {
            std::vector<std::int32_t> hpos(static_cast<std::size_t>(B), L);
            auto dpos = DeviceI32::from_host(dev, {1, B}, hpos);
            auto ts   = time_attn_op(
                dev, cfg, use_graph, flush_bytes, flush_buf,
                [&]() {
                    ws.reset();
                    causal_paged_attention(dq, empty_t, empty_t, dpos.tensor, empty_t, dtbl.tensor,
                                           g, kv.track, 0, ws, dout, exec, opts);
                });
            const double vis       = static_cast<double>(win);
            const double flops     = 4.0 * B * g.query_heads * g.head_dim * vis;
            const double min_bytes = static_cast<double>(B) * vis * g.kv_heads * kvb +
                                     static_cast<double>(B) * swa_blocks * 4.0 + q_el * 4.0;
            char cname[64];
            std::snprintf(cname, sizeof(cname), "PagedSWA B=8 W=4K L=%d", L);
            auto rec = evaluate_roofline(hw, "swa", "paged_swa_B8", cname, "bf16", L, B, 1, L,
                                         use_graph, cfg.cold_cache, ts, flops, min_bytes,
                                         hw.bf16_f32_tflops, "O(W_win)");
            print_record(rec);
            out.push_back(std::move(rec));
        }
    }

    // Part B: Cyclic-Ring SWA (D=128, Hq=24, Hkv=8 => G=3, DFlash2/DSpark style + Causal/BlockWide)
    {
        std::vector<std::tuple<std::string, AttentionHeadGeometry, CyclicWindowMode, std::int32_t, std::int32_t, std::int32_t, std::uint32_t>> cases = {
            {"CyclicBlk G3 B=1 Q=16 W=1024",  {128, 24, 8}, CyclicWindowMode::BlockWide, 1, 16, 4096, 1024},
            {"CyclicBlk G3 B=8 Q=16 W=1024",  {128, 24, 8}, CyclicWindowMode::BlockWide, 8, 16, 4096, 1024},
            {"CyclicSym G3 B=1 Q=16 W=1024",  {128, 24, 8}, CyclicWindowMode::Symmetric, 1, 16, 4096, 1024},
            {"CyclicSym G3 B=8 Q=16 W=1024",  {128, 24, 8}, CyclicWindowMode::Symmetric, 8, 16, 4096, 1024},
            {"CyclicCau G3 B=8 Q=16 W=1024",  {128, 24, 8}, CyclicWindowMode::Causal,    8, 16, 4096, 1024},
            {"CyclicCau G8 B=1 Q=16 W=2048",  {128, 16, 2}, CyclicWindowMode::Causal,    1, 16, 4096, 2048},
            {"CyclicCau G8 B=8 Q=16 W=2048",  {128, 16, 2}, CyclicWindowMode::Causal,    8, 16, 4096, 2048},
            {"CyclicBlk G3 B=8 Q=16 W=2048",  {128, 24, 8}, CyclicWindowMode::BlockWide, 8, 16, 4096, 2048},
        };
        for (int h : {16, 32}) {
            for (int b : {1, 4, 8, 16, 32, 64}) {
                const auto name = "CyclicSym H=" + std::to_string(h) + " B=" +
                                  std::to_string(b) + " Q=16 W=2048";
                cases.emplace_back(name, AttentionHeadGeometry{128, h, h / 4},
                                   CyclicWindowMode::Symmetric, b, 16, 4096, 2048);
            }
        }
        for (const auto& [name, g, mode, B, Q, L, win] : cases) {
            const std::uint32_t cap = std::max<std::uint32_t>(2048U, win);
            const std::size_t field_bytes =
                static_cast<std::size_t>(cap) * g.kv_heads * g.head_dim * 2U;
            const std::size_t rec_bytes = ((2 * field_bytes) + 255U) & ~std::size_t{255};
            DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(B) * rec_bytes);
            fill_u32_pattern_kernel<<<2048, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<std::uint32_t*>(arena.data()),
                (static_cast<std::size_t>(B) * rec_bytes) / 4U, 0x3c003c00U);
            std::vector<std::int64_t> offs(static_cast<std::size_t>(B));
            for (std::int32_t b = 0; b < B; ++b) { offs[static_cast<std::size_t>(b)] = b * rec_bytes; }
            auto doffs = DeviceI64::from_host(dev, {B}, offs);
            StateImageBatchView state{};
            state.arena_base  = arena.span();
            state.src_offsets = doffs.tensor;
            state.dst_offsets = doffs.tensor;
            state.image_bytes = rec_bytes;
            state.num_seqs    = B;
            StateFieldSlice k_field{0, field_bytes, field_bytes, DType::BF16, 1};
            StateFieldSlice v_field{field_bytes, field_bytes, field_bytes, DType::FP16, 1};
            CyclicKvRingView ring{state, k_field, v_field, 0U, cap, cap};

            const std::size_t q_el  = static_cast<std::size_t>(B) * Q * g.query_heads * g.head_dim;
            const std::size_t kv_el = static_cast<std::size_t>(B) * Q * g.kv_heads * g.head_dim;
            DeviceBuffer q_buf(dev.device_id(), q_el * 2), o_buf(dev.device_id(), q_el * 2);
            DeviceBuffer tk_buf(dev.device_id(), kv_el * 2), tv_buf(dev.device_id(), kv_el * 2);
            fill_bf16_fast(dev, q_buf.data(), q_el, 550);
            fill_bf16_fast(dev, tk_buf.data(), kv_el, 551);
            fill_bf16_fast(dev, tv_buf.data(), kv_el, 552);
            Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, Q, B});
            Tensor dtk(tk_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, Q, B});
            Tensor dtv(tv_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, Q, B});
            Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, Q, B});
            std::vector<std::int32_t> hval(static_cast<std::size_t>(B), Q);
            auto dval = DeviceI32::from_host(dev, {B}, hval);

            std::vector<std::int32_t> hctx(static_cast<std::size_t>(B), L);
            std::vector<std::int32_t> hpos(static_cast<std::size_t>(B) * Q);
            for (std::int32_t b = 0; b < B; ++b) {
                for (std::int32_t q = 0; q < Q; ++q) {
                    hpos[static_cast<std::size_t>(b) * Q + q] = L + q;
                }
            }
            auto dctx = DeviceI32::from_host(dev, {B}, hctx);
            auto dpos = DeviceI32::from_host(dev, {Q, B}, hpos);
            auto anchor = (mode == CyclicWindowMode::BlockWide)
                              ? CyclicWindowAnchor::from_context_lengths(dctx.tensor)
                              : CyclicWindowAnchor::from_positions(dpos.tensor);

            const std::size_t ws_bytes = cyclic_sliding_window_attention_workspace_capacity_bytes(
                g, win, mode, B, Q, Q, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
            WorkspaceArena ws(ws_buf.span());

            auto launch = [&] {
                ws.reset();
                cyclic_sliding_window_attention(dq, dtk, dtv, anchor, dval.tensor, g, win,
                                                mode, ring, ws, dout, exec, {});
            };
            const auto ts = cfg.profile == "glm5next" && cfg.body_timing
                                ? bench::measure_op_body(dev, use_graph, cfg.cold_cache, cfg.warmup,
                                                         cfg.repeat, flush_bytes, flush_buf, launch, 16)
                                : time_attn_op(dev, cfg, use_graph, flush_bytes, flush_buf, launch);

            // Count the union of visible history plus the live block once for traffic.
            // The mask is evaluated per query for the useful QK and PV work.
            const int w = static_cast<int>(win);
            const auto history = mode == CyclicWindowMode::BlockWide ? w : w - 1;
            const double union_kv = std::min(L, history) + Q;
            double pairs = 0;
            for (int q = 0; q < Q; ++q) {
                pairs += mode == CyclicWindowMode::BlockWide ? union_kv
                        : mode == CyclicWindowMode::Causal ? std::min(L + q + 1, w)
                        : std::min(L + q, w - 1) + std::min(Q - q, w);
            }
            const double flops = 4.0 * B * g.query_heads * g.head_dim * pairs;
            const double min_bytes = B * union_kv * g.kv_heads * 4.0 * g.head_dim + q_el * 4.0;
            auto rec = evaluate_roofline(hw, "swa", "", name.c_str(), "bf16", win, B, Q, L, use_graph,
                                         cfg.cold_cache, ts, flops, min_bytes, hw.bf16_f32_tflops);
            print_record(rec);
            out.push_back(std::move(rec));
        }
    }
}

} // namespace ninfer::ops::bench_attn
