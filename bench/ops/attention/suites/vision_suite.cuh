#pragma once

#include "../workload_builder.cuh"

namespace ninfer::ops::bench_attn {

inline void run_vision_suite(const DeviceContext& dev, const bench::HardwareRoofline& hw,
                             const BenchConfig& cfg, std::uint64_t* flush_buf,
                             std::size_t flush_bytes, std::vector<BenchRecord>& out) {
    const auto exec      = dev.compute_view();
    const bool use_graph = resolve_graph(cfg, false);

    struct VisCase {
        const char* name;
        std::int32_t D, H, segs, seg_len;
        bool varlen;
    };
    const std::vector<VisCase> cases = {
        {"VisUni D=64 H=16 64x256",  64, 16, 64,  256,  false},
        {"VisUni D=64 H=16 16x1024", 64, 16, 16,  1024, false},
        {"VisUni D=64 H=16 4x4096",  64, 16, 4,   4096, false},
        {"VisUni D=72 H=16 16x1024", 72, 16, 16,  1024, false},
        {"VisVar D=72 H=16 mix16K",  72, 16, 16,  1024, true},
        {"VisUni D=64 H=16 4096x1",  64, 16, 4096, 1,   false},
    };

    for (const auto& vc : cases) {
        const AttentionHeadGeometry g{vc.D, vc.H, vc.H};
        std::vector<std::int32_t> cu{0};
        double flops = 0.0;
        if (!vc.varlen) {
            for (int s = 0; s < vc.segs; ++s) {
                cu.push_back(cu.back() + vc.seg_len);
                flops += 4.0 * vc.H * vc.D * vc.seg_len * vc.seg_len;
            }
        } else {
            const int lens[4] = {256, 768, 1536, 1536};
            for (int s = 0; s < vc.segs; ++s) {
                const int l = lens[s & 3];
                cu.push_back(cu.back() + l);
                flops += 4.0 * vc.H * vc.D * l * l;
            }
        }
        const std::int32_t N   = cu.back();
        const std::size_t q_el = static_cast<std::size_t>(N) * vc.H * vc.D;
        DeviceBuffer q_buf(dev.device_id(), q_el * 2), k_buf(dev.device_id(), q_el * 2),
            v_buf(dev.device_id(), q_el * 2), o_buf(dev.device_id(), q_el * 2);
        fill_bf16_fast(dev, q_buf.data(), q_el, 701);
        fill_bf16_fast(dev, k_buf.data(), q_el, 702);
        fill_bf16_fast(dev, v_buf.data(), q_el, 703);
        Tensor dq(q_buf.span(), DType::BF16, {vc.D, vc.H, N});
        Tensor dk(k_buf.span(), DType::BF16, {vc.D, vc.H, N});
        Tensor dv(v_buf.span(), DType::BF16, {vc.D, vc.H, N});
        Tensor dout(o_buf.span(), DType::BF16, {vc.D, vc.H, N});
        auto dcu = DeviceI32::from_host(dev, {vc.segs + 1}, cu);

        const std::size_t ws_bytes =
            vc.varlen ? packed_attention_workspace_capacity_bytes(g, N, N, vc.segs, vc.segs, false)
                      : 0U;
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        auto ts = bench::measure_op(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_buf,
            [&]() {
                ws.reset();
                if (vc.varlen) {
                    packed_attention(dq, dk, dv, dcu.tensor, g, ws, dout, exec, {}, false);
                } else {
                    packed_attention(dq, dk, dv, vc.seg_len, g, dout, exec, {}, false);
                }
            });

        const double min_bytes = static_cast<double>(q_el) * 8.0; // read Q,K,V + write O (BF16)
        auto rec = evaluate_roofline(hw, "vision", "", vc.name, "bf16", vc.seg_len, vc.segs,
                                     vc.seg_len, vc.seg_len, use_graph, cfg.cold_cache, ts, flops,
                                     min_bytes, hw.bf16_f32_tflops);
        print_record(rec);
        out.push_back(std::move(rec));
    }
}

} // namespace ninfer::ops::bench_attn
