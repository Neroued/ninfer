#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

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
                  {4, 16, 8192}, {8, 16, 8192}, {4, 64, 8192}}
            : std::vector<std::tuple<std::int32_t, std::int32_t, std::int32_t>>{
                  {1, 16, 4096}, {1, 16, 32768}, {8, 16, 8192}};

    for (const auto& [B, Q, L] : cases) {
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
}

} // namespace ninfer::ops::bench_attn
