#pragma once

#include "decode_suite.cuh"

namespace ninfer::ops::bench_attn {

inline void run_lse_merge_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                                const BenchConfig& cfg, std::uint64_t* flush_buf,
                                std::size_t flush_bytes, std::vector<BenchRecord>& out);

inline void run_context_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                              const BenchConfig& cfg, std::uint64_t* flush_buf,
                              std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, true);
    const AttentionHeadGeometry g{128, 32, 8};
    const auto fmt = make_format_by_name("bf16");

    const std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t>> cases =
        (cfg.profile == "full")
            ? std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t>>{
                  {1, 16, 1024}, {1, 16, 8192}, {1, 16, 32768},
                  {4, 16, 8192}, {8, 16, 8192}, {4, 64, 8192},
                  {16, 16, 8192}, {64, 16, 4096}, {1, 512, 32768}, {1, 2048, 65536}}
            : std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t>>{
                  {1, 16, 4096}, {1, 16, 32768}, {8, 16, 8192},
                  {64, 16, 4096}, {1, 512, 32768}, {1, 2048, 65536}};

    for (const auto& [B, Q, L] : cases) {
        const std::size_t est_b = static_cast<std::size_t>(B) * (L + 64) * g.kv_heads * 2U * g.head_dim * 2U + (128ULL << 20);
        if (!fits_vram(est_b)) { continue; }
        const std::uint32_t pages = static_cast<std::uint32_t>((L + 63) / 64);
        auto kv                   = BenchPagedKv::create(dev, g, fmt, B, pages);
        const std::size_t q_el    = static_cast<std::size_t>(B) * Q * g.query_heads * g.head_dim;
        const std::size_t kv_el   = static_cast<std::size_t>(B) * Q * g.kv_heads * g.head_dim;
        DeviceBuffer q_buf(dev.device_id(), q_el * 2), o_buf(dev.device_id(), q_el * 2);
        DeviceBuffer tk_buf(dev.device_id(), kv_el * 2), tv_buf(dev.device_id(), kv_el * 2);
        fill_bf16_fast(dev, q_buf.data(), q_el, 601);
        fill_bf16_fast(dev, tk_buf.data(), kv_el, 602);
        fill_bf16_fast(dev, tv_buf.data(), kv_el, 603);
        Tensor dq(q_buf.span(), DType::BF16, {g.head_dim, g.query_heads, Q, B});
        Tensor dout(o_buf.span(), DType::BF16, {g.head_dim, g.query_heads, Q, B});
        Tensor dtk(tk_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, Q, B});
        Tensor dtv(tv_buf.span(), DType::BF16, {g.head_dim, g.kv_heads, Q, B});
        std::vector<std::int32_t> hctx(static_cast<std::size_t>(B), L);
        std::vector<std::int32_t> hval(static_cast<std::size_t>(B), Q);
        std::vector<std::int32_t> htbl(static_cast<std::size_t>(B));
        std::iota(htbl.begin(), htbl.end(), 0);
        auto dctx = DeviceI32::from_host(dev, {B}, hctx);
        auto dval = DeviceI32::from_host(dev, {B}, hval);
        auto dtbl = DeviceI32::from_host(dev, {B}, htbl);
        const std::size_t ws_bytes = context_query_attention_workspace_capacity_bytes(
            g, B, Q, Q, dev.multiprocessor_count());
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        auto ts = bench::measure_op(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_buf,
            [&]() {
                ws.reset();
                context_query_attention(dq, dtk, dtv, dctx.tensor, dval.tensor, dtbl.tensor, g,
                                        kv.track, 0, ws, dout, exec, {});
            });

        const double flops = 4.0 * B * Q * g.query_heads * g.head_dim * static_cast<double>(L + Q);
        const double min_bytes = static_cast<double>(B) * L * g.kv_heads * (2.0 * g.head_dim * 2.0) +
                                 static_cast<double>(B) * pages * 4.0 +
                                 static_cast<double>(kv_el) * 4.0 + static_cast<double>(q_el) * 4.0;
        char cname[64], skey[48];
        std::snprintf(cname, sizeof(cname), "CtxQ B=%d Q=%d L=%d", B, Q, L);
        std::snprintf(skey, sizeof(skey), "B=%d_Q=%d", B, Q);
        auto rec = evaluate_roofline(hw, "context", skey, cname, "bf16", L, B, Q, L, use_graph,
                                     cfg.cold_cache, ts, flops, min_bytes, hw.bf16_f32_tflops);
        print_record(rec);
        out.push_back(std::move(rec));
    }

    for (int B : {192, 256}) {
        for (bool sparse : {false, true}) {
            for (bool cyclic : {false, true}) {
                constexpr int Q = 16, L = 65536;
                // A ring reserves the full window for every slot, even when empty.
                const AttentionHeadGeometry geom = cyclic ? AttentionHeadGeometry{128, 8, 2} : g;
                const int live                   = sparse ? 2 : B;
                std::vector<int> lengths(B, sparse ? 0 : 256), valid(B), table(B);
                lengths[0] = lengths[1] = L;
                std::fill_n(valid.begin(), live, Q);
                std::iota(table.begin(), table.end(), 0);
                auto ctx        = DeviceI32::from_host(dev, {B}, lengths);
                auto val        = DeviceI32::from_host(dev, {B}, valid);
                auto tbl        = DeviceI32::from_host(dev, {B}, table);
                const int q_el  = B * Q * geom.query_heads * geom.head_dim;
                const int kv_el = B * Q * geom.kv_heads * geom.head_dim;
                DeviceBuffer qb(dev.device_id(), q_el * 2), ob(dev.device_id(), q_el * 2);
                DeviceBuffer kb(dev.device_id(), kv_el * 2), vb(dev.device_id(), kv_el * 2);
                fill_bf16_fast(dev, qb.data(), q_el, 601);
                fill_bf16_fast(dev, kb.data(), kv_el, 602);
                fill_bf16_fast(dev, vb.data(), kv_el, 603);
                Tensor q(qb.span(), DType::BF16, {geom.head_dim, geom.query_heads, Q, B});
                Tensor k(kb.span(), DType::BF16, {geom.head_dim, geom.kv_heads, Q, B});
                Tensor v(vb.span(), DType::BF16, {geom.head_dim, geom.kv_heads, Q, B});
                Tensor o(ob.span(), DType::BF16, {geom.head_dim, geom.query_heads, Q, B});
                constexpr auto mode = CyclicWindowMode::BlockWide;
                const auto sms      = dev.multiprocessor_count();
                const auto size =
                    cyclic ? cyclic_sliding_window_attention_workspace_capacity_bytes(geom, L, mode,
                                                                                      B, Q, Q, sms)
                           : context_query_attention_workspace_capacity_bytes(geom, B, Q, Q, sms);
                DeviceBuffer tmp(dev.device_id(), std::max<std::size_t>(size, 256));
                WorkspaceArena ws(tmp.span());
                bench::TimingStats ts{};
                if (cyclic) {
                    const std::size_t field = L * geom.head_dim * geom.kv_heads * 2;
                    DeviceBuffer arena(dev.device_id(), B * 2 * field);
                    fill_u32_pattern_kernel<<<2048, 256, 0, cuda_stream_of(exec)>>>(
                        reinterpret_cast<std::uint32_t*>(arena.data()), B * field / 2, 0x3c003c00U);
                    std::vector<std::int64_t> offsets(B);
                    for (int i = 0; i < B; ++i) { offsets[i] = i * 2 * field; }
                    auto off = DeviceI64::from_host(dev, {B}, offsets);
                    StateImageBatchView state{};
                    state.arena_base  = arena.span();
                    state.src_offsets = state.dst_offsets = off.tensor;
                    state.image_bytes                     = 2 * field;
                    state.num_seqs                        = B;
                    CyclicKvRingView ring{state,
                                          {0, field, field, DType::BF16, 1},
                                          {field, field, field, DType::FP16, 1},
                                          0U,
                                          L,
                                          L};
                    auto anchor = CyclicWindowAnchor::from_context_lengths(ctx.tensor);
                    ts          = time_attn_op(dev, cfg, use_graph, flush_bytes, flush_buf, [&]() {
                        ws.reset();
                        cyclic_sliding_window_attention(q, k, v, anchor, val.tensor, geom, L, mode,
                                                                 ring, ws, o, exec, {});
                    });
                } else {
                    auto kv = make_variable_paged_kv(dev, geom, fmt, lengths);
                    ts      = time_attn_op(dev, cfg, use_graph, flush_bytes, flush_buf, [&]() {
                        ws.reset();
                        context_query_attention(q, k, v, ctx.tensor, val.tensor, tbl.tensor, geom,
                                                     kv.track, 0, ws, o, exec, {});
                    });
                }
                const double keys = std::accumulate(lengths.begin(), lengths.end(), 0.0) + live * Q;
                const double bytes = keys * geom.kv_heads * geom.head_dim * 4.0 +
                                     (B + live) * Q * geom.query_heads * geom.head_dim * 2.0;
                char name[64];
                std::snprintf(name, sizeof(name), "%s B=%d 2x64K %s", cyclic ? "CyclicBlk" : "CtxQ",
                              B, sparse ? "padded" : "skew");
                auto rec = evaluate_roofline(
                    hw, "context", "", name, "bf16", L, B, Q, L, use_graph, cfg.cold_cache, ts,
                    4.0 * Q * geom.query_heads * geom.head_dim * keys, bytes, hw.bf16_f32_tflops);
                print_record(rec);
                out.push_back(std::move(rec));
            }
        }
    }

    run_lse_merge_suite(dev, hw, cfg, flush_buf, flush_bytes, out);
}

inline void run_lse_merge_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                                const BenchConfig& cfg, std::uint64_t* flush_buf,
                                std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, true);
    // attention_lse_merge (Context Parallel partial-LSE merge, D=128/256, R=2/4/8, T=1..256)
    struct MergeCase { int D; int Hq; int T; int R; bool gated; };
    const MergeCase mcases[] = {
        {128, 32,   1, 4, false}, {128, 32,  16, 4, false}, {128, 32,  64, 4, false},
        {128, 32, 256, 4, false}, {256, 24,   1, 4,  true}, {256, 24,  16, 4,  true},
        {256, 24,  64, 8,  true}, {256, 24, 256, 8,  true},
    };
    for (const auto& mc : mcases) {
        const std::size_t out_el = static_cast<std::size_t>(mc.D) * mc.Hq * mc.T;
        const std::size_t po_el  = out_el * static_cast<std::size_t>(mc.R);
        const std::size_t pl_el  = static_cast<std::size_t>(mc.Hq) * mc.T * static_cast<std::size_t>(mc.R);
        DeviceBuffer po_b(dev.device_id(), po_el * 2U), pl_b(dev.device_id(), pl_el * 4U),
            o_b(dev.device_id(), out_el * 2U), g_b(dev.device_id(), out_el * 2U);
        fill_bf16_fast(dev, po_b.data(), po_el, 701);
        fill_bf16_fast(dev, g_b.data(), out_el, 702);
        CUDA_CHECK(cudaMemset(pl_b.data(), 0, pl_el * 4U));
        Tensor t_po(po_b.span(), DType::BF16, {mc.D, mc.Hq, mc.T, mc.R});
        Tensor t_pl(pl_b.span(), DType::FP32, {mc.Hq, mc.T, mc.R});
        Tensor t_o(o_b.span(), DType::BF16, {mc.D, mc.Hq, mc.T});
        Tensor t_g(g_b.span(), DType::BF16, {mc.D, mc.Hq, mc.T});
        auto ts = bench::measure_op(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_buf,
            [&]() { attention_lse_merge(t_po, t_pl, t_o, exec, mc.gated ? &t_g : nullptr); });
        const double min_bytes = static_cast<double>(po_el) * 2.0 + static_cast<double>(pl_el) * 4.0 +
                                 static_cast<double>(out_el) * (mc.gated ? 4.0 : 2.0);
        char cname[64];
        std::snprintf(cname, sizeof(cname), "LseMerge D=%d H=%d T=%d R=%d%s",
                      mc.D, mc.Hq, mc.T, mc.R, mc.gated ? "+G" : "");
        auto rec = evaluate_roofline(hw, "context", "lse_merge", cname, "bf16", mc.T, 1, mc.T, mc.R,
                                     use_graph, cfg.cold_cache, ts, 0.0, min_bytes, hw.bf16_f32_tflops);
        print_record(rec);
        out.push_back(std::move(rec));
    }
}

} // namespace ninfer::ops::bench_attn
