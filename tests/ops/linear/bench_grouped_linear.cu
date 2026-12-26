#include "bench/ops/common/bench_harness.h"
#include "common/testing/linear/weight_factory.h"
#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/grouped_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;
using namespace ninfer::ops::test_util;

namespace {

struct ShapeSpec {
    std::int32_t g   = 8;
    std::int32_t n_g = 1024;
    std::int32_t k_g = 4096;
};

struct GroupedSlot {
    DeviceBuffer w_buf;
    Weight weight{};
    DeviceBuffer x_buf;
    Tensor x_tensor;
    DeviceBuffer out_buf;
    Tensor out_tensor;
    DeviceBuffer ws_buf;
    DeviceBuffer pkt_buf;
    DeviceBuffer pkt_scratch;
    ActivationPacket pkt{};
};

std::string format_name(QType qt) {
    switch (qt) {
    case QType::MXFP8: return "MXFP8";
    case QType::FP8_E4M3FN_ROW_BF16: return "FP8_ROW";
    case QType::BF16: return "BF16";
    default: return "UNKNOWN";
    }
}

QuantLayout layout_for(QType qt) {
    switch (qt) {
    case QType::BF16: return QuantLayout::Contiguous;
    case QType::FP8_E4M3FN_ROW_BF16: return QuantLayout::RowScale;
    case QType::MXFP8: return QuantLayout::RowGroupScale;
    default: return QuantLayout::Contiguous;
    }
}

double weight_bytes_exact(QType qt, std::int32_t g, std::int32_t n_g, std::int32_t k_g) {
    const double elems = static_cast<double>(g) * n_g * k_g;
    switch (qt) {
    case QType::BF16: return elems * 2.0;
    case QType::FP8_E4M3FN_ROW_BF16: return elems + static_cast<double>(g) * n_g * 2.0;
    case QType::MXFP8: return elems + elems / 32.0;
    default: return elems * 2.0;
    }
}

double activation_bytes_exact(QType qt, bool via_packet, std::int32_t g, std::int32_t k_g,
                              std::int32_t t) {
    const double elems = static_cast<double>(g) * t * k_g;
    if (!via_packet || qt == QType::BF16) { return elems * 2.0; }
    if (qt == QType::MXFP8) { return elems + elems / 32.0; }
    return elems + static_cast<double>(g) * t * 4.0; // FP8_ROW A8: codes + FP32 scales
}

GroupedSlot make_slot(const DeviceContext& dev, QType qt, ShapeSpec s, std::int32_t tokens,
                      bool via_packet, std::uint64_t seed) {
    const QuantLayout layout     = layout_for(qt);
    const ActivationPolicy pol   = (qt == QType::BF16) ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8;
    const std::int32_t total_n   = s.g * s.n_g;
    auto flat                    = make_test_weight(dev, qt, total_n, s.k_g, seed);
    const std::uint64_t shape3[3] = {static_cast<std::uint64_t>(s.g),
                                     static_cast<std::uint64_t>(s.n_g),
                                     static_cast<std::uint64_t>(s.k_g)};
    const auto geom              = weight_geometry(flat.weight.qtype, flat.weight.layout, shape3);
    WeightParent parent{geom, MemoryKind::Device, dev.device_id(), flat.dev_buf.span().data, {}, {}};
    WeightView view{};
    view.shape = {shape3[0], shape3[1], shape3[2]};
    view.parts.push_back(WeightRegion{&parent, 0U, geom.elements});

    GroupedSlot slot{};
    slot.weight = native_weight(view, flat.weight.input_scale);
    slot.w_buf  = std::move(flat.dev_buf);

    const std::size_t x_elems   = static_cast<std::size_t>(s.k_g) * s.g * tokens;
    const std::size_t out_elems = static_cast<std::size_t>(s.n_g) * s.g * tokens;
    slot.x_buf                  = DeviceBuffer(dev.device_id(), x_elems * 2);
    slot.out_buf                = DeviceBuffer(dev.device_id(), out_elems * 2);

    const auto stream = cuda_stream_of(dev.compute_view());
    fill_bf16_uniform_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(slot.x_buf.data()), x_elems, seed ^ 0x55AAULL, -1.0F, 1.0F);
    CUDA_CHECK(cudaGetLastError());

    slot.x_tensor   = Tensor(slot.x_buf.span(), DType::BF16, {s.k_g, s.g, tokens});
    slot.out_tensor = Tensor(slot.out_buf.span(), DType::BF16, {s.n_g, s.g, tokens});

    const std::size_t ws_cap = grouped_linear_workspace_capacity_bytes(
        qt, layout, s.g, s.n_g, s.k_g, pol, 1, std::max(tokens, 64));
    slot.ws_buf = DeviceBuffer(dev.device_id(), std::max<std::size_t>(ws_cap, 256));

    if (via_packet) {
        ActivationConsumerDesc desc{qt, layout, pol, s.k_g, 1.0F, s.n_g};
        const auto plan =
            plan_activation_packet(std::span(&desc, 1), s.g, s.g * std::max(tokens, 1));
        if (plan.packet_bytes > 0) { slot.pkt_buf = DeviceBuffer(dev.device_id(), plan.packet_bytes); }
        slot.pkt_scratch =
            DeviceBuffer(dev.device_id(), std::max<std::size_t>(plan.prepare_scratch_bytes, 256));
        slot.pkt.opaque_storage      = plan.packet_bytes > 0 ? slot.pkt_buf.span() : MemorySpan{};
        slot.pkt.opaque_encoding_tag = plan.opaque_encoding_tag;
        slot.pkt.k                   = s.k_g;
        slot.pkt.tokens              = s.g * tokens;
        Tensor x_flat(slot.x_buf.span(), DType::BF16, {s.k_g, s.g * tokens});
        if (plan.requires_bf16 || plan.aliases_bf16) { slot.pkt.bf16_view = x_flat; }
        WorkspaceArena pws(slot.pkt_scratch.span());
        prepare_activation_packet(x_flat, plan, slot.pkt, pws, dev.compute_view());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return slot;
}

struct BenchResultRow {
    std::string fmt;
    std::string entry;
    ShapeSpec shape;
    std::int32_t tokens = 0;
    double median_us    = 0.0;
    double min_us       = 0.0;
    double p95_us       = 0.0;
    double bw_gbs       = 0.0;
    double bw_rf_pct    = 0.0;
    double tflops       = 0.0;
    double comp_rf_pct  = 0.0;
    double roof_rf_pct  = 0.0;
    double floor_us     = 0.0;
    bool mem_bound      = true;
    bool gate_pass      = true;
    std::string note;
};

struct CliArgs {
    std::vector<ShapeSpec> shapes;
    std::vector<std::int32_t> tokens;
    std::vector<QType> formats;
    bool run_tensor = true;
    bool run_packet = true;
    int warmup      = 4;
    int repeat      = 15;
    bool ncu_single = false;
};

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    a.shapes = {
        {8, 1024, 4096},
        {4, 1024, 4096},
        {2, 512, 2048},
        {1, 1024, 4096},
    };
    a.tokens = {1,  2,  4,  6,  8,   12,  16,  24,  32,  48,
                64, 96, 128, 192, 256, 512, 1024, 2048, 4096};
    a.formats = {QType::MXFP8, QType::FP8_E4M3FN_ROW_BF16, QType::BF16};

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next       = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + arg); }
            return argv[++i];
        };
        if (arg == "--shapes") {
            a.shapes.clear();
            for (const auto& item : split_csv(next())) {
                ShapeSpec s{};
                if (std::sscanf(item.c_str(), "%dx%dx%d", &s.g, &s.n_g, &s.k_g) != 3) {
                    throw std::invalid_argument("invalid shape: " + item);
                }
                a.shapes.push_back(s);
            }
        } else if (arg == "--tokens") {
            a.tokens.clear();
            for (const auto& item : split_csv(next())) { a.tokens.push_back(std::stoi(item)); }
        } else if (arg == "--formats") {
            a.formats.clear();
            for (const auto& item : split_csv(next())) {
                if (item == "MXFP8" || item == "mxfp8") {
                    a.formats.push_back(QType::MXFP8);
                } else if (item == "FP8_ROW" || item == "fp8_row") {
                    a.formats.push_back(QType::FP8_E4M3FN_ROW_BF16);
                } else if (item == "BF16" || item == "bf16") {
                    a.formats.push_back(QType::BF16);
                } else {
                    throw std::invalid_argument("unknown format: " + item);
                }
            }
        } else if (arg == "--entries") {
            const auto e = next();
            a.run_tensor = (e.find("tensor") != std::string::npos || e == "both");
            a.run_packet = (e.find("packet") != std::string::npos || e == "both");
        } else if (arg == "--warmup") {
            a.warmup = std::stoi(next());
        } else if (arg == "--repeat") {
            a.repeat = std::stoi(next());
        } else if (arg == "--ncu-single") {
            a.ncu_single = true;
        }
    }
    return a;
}

} // namespace

int main(int argc, char** argv) {
    const CliArgs cli = parse_cli(argc, argv);
    DeviceContext dev(0);
    L2FlushContext flush(dev);
    const double live_read = cli.ncu_single ? 269.3 : flush.wake_clocks(dev, 350);
    const auto hw          = detect_roofline(dev, &flush);
    const auto stream      = cuda_stream_of(dev.compute_view());

    std::printf("# Grouped Linear Cold Benchmark (DGX Spark sm_121a)\n");
    std::printf("# Hardware: %s | L2=%zu MiB | Flush=%zu MiB (%.1fx L2) | LiveRead=%.1f GB/s | "
                "ProfileRead=%.1f GB/s | ProfileWrite=%.1f GB/s | MXFP8=%.1fT | BF16=%.1fT\n",
                hw.name, hw.l2_bytes >> 20, flush.bytes() >> 20, flush.l2_multiplier(), live_read,
                hw.sustained_read_gbs, hw.sustained_write_gbs, hw.mxfp8_f32_tflops,
                hw.bf16_f32_tflops);

    if (cli.ncu_single) {
        // Single cold launch for clean ncu capture (no graph capture, 1 flush + 1 eager launch)
        const ShapeSpec s   = cli.shapes.front();
        const std::int32_t t = cli.tokens.front();
        const QType qt       = cli.formats.front();
        const bool pkt       = !cli.run_tensor && cli.run_packet;
        const ActivationPolicy pol =
            (qt == QType::BF16) ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8;
        auto slot = make_slot(dev, qt, s, t, pkt, 0x1234ULL);
        // Warmup once so lazy cudaFuncSetAttribute finishes outside ncu capture if --launch-skip 1
        WorkspaceArena ws(slot.ws_buf.span());
        if (pkt) {
            grouped_linear(slot.pkt, slot.weight, slot.out_tensor, pol, ws, dev.compute_view());
        } else {
            grouped_linear(slot.x_tensor, slot.weight, slot.out_tensor, pol, ws, dev.compute_view());
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        flush.evict(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (pkt) {
            grouped_linear(slot.pkt, slot.weight, slot.out_tensor, pol, ws, dev.compute_view());
        } else {
            grouped_linear(slot.x_tensor, slot.weight, slot.out_tensor, pol, ws, dev.compute_view());
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::printf("ncu-single done: %s %s %dx%dx%d T=%d\n", format_name(qt).c_str(),
                    pkt ? "Packet" : "Tensor", s.g, s.n_g, s.k_g, t);
        return 0;
    }

    std::vector<BenchResultRow> all_rows;
    AuditSummary audit{};

    const MeasureConfig mcfg{
        .cache            = CacheProtocol::ColdPerCall,
        .timing           = TimingMode::GraphBody,
        .warmup           = cli.warmup,
        .repeat           = cli.repeat,
        .calls_per_sample = 1,
    };

    for (const QType qt : cli.formats) {
        const ActivationPolicy pol =
            (qt == QType::BF16) ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8;
        const double peak_tflops =
            (qt == QType::BF16) ? hw.bf16_f32_tflops : hw.mxfp8_f32_tflops;

        for (const ShapeSpec s : cli.shapes) {
            const double w_b = weight_bytes_exact(qt, s.g, s.n_g, s.k_g);
            // Rotate >= 4 instances AND >= 134 MiB total weights (cap at 32 slots for small shapes)
            const int min_rot = std::max(4, static_cast<int>(std::ceil((134.0 * 1024.0 * 1024.0) / w_b)));
            const int n_slots = std::min(min_rot, 32);

            for (const bool via_packet : {false, true}) {
                if (!via_packet && !cli.run_tensor) { continue; }
                if (via_packet && !cli.run_packet) { continue; }

                std::printf("\n## %s | %s | G=%d N_g=%d K_g=%d | rot_slots=%d (W=%.1f MiB x %d = %.1f MiB)\n",
                            format_name(qt).c_str(), via_packet ? "Packet" : "Tensor", s.g, s.n_g,
                            s.k_g, n_slots, w_b / (1024.0 * 1024.0), n_slots,
                            (w_b * n_slots) / (1024.0 * 1024.0));
                std::printf("|   T  | med_us | min_us | p95_us |   GB/s | BW_RF%% | TFLOPS | CmpRF%% | EffRF%% | Regime | Status |\n");
                std::printf("|-----:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|:------:|:------:|\n");

                for (const std::int32_t t : cli.tokens) {
                    // Allocate rotating cold instances (cap slots at very large T to keep RAM <= 4 GiB)
                    const double per_slot_est =
                        w_b + static_cast<double>(s.g) * t * (s.k_g * 3.5 + s.n_g * 2.0);
                    const int eff_slots = std::max(
                        4, std::min(n_slots, static_cast<int>((3.5 * 1024.0 * 1024.0 * 1024.0) /
                                                              std::max(per_slot_est, 1.0))));

                    std::vector<GroupedSlot> slots;
                    slots.reserve(static_cast<std::size_t>(eff_slots));
                    for (int r = 0; r < eff_slots; ++r) {
                        slots.push_back(make_slot(dev, qt, s, t, via_packet,
                                                  0x9000ULL + static_cast<std::uint64_t>(r) * 131 +
                                                      static_cast<std::uint64_t>(t) * 17));
                    }

                    // Capture one GraphBody runner per rotating slot
                    std::vector<CapturedGraphRunner> runners;
                    runners.reserve(static_cast<std::size_t>(eff_slots));
                    for (int r = 0; r < eff_slots; ++r) {
                        auto& sl = slots[static_cast<std::size_t>(r)];
                        runners.push_back(CapturedGraphRunner::capture(
                            dev, mcfg, [&]() {
                                WorkspaceArena ws(sl.ws_buf.span());
                                if (via_packet) {
                                    grouped_linear(sl.pkt, sl.weight, sl.out_tensor, pol, ws,
                                                   dev.compute_view());
                                } else {
                                    grouped_linear(sl.x_tensor, sl.weight, sl.out_tensor, pol, ws,
                                                   dev.compute_view());
                                }
                            },
                            r == 0));
                    }

                    flush.evict_host_cache_once();
                    for (int wi = 0; wi < cli.warmup; ++wi) {
                        (void)runners[static_cast<std::size_t>(wi % eff_slots)].sample_once(flush);
                    }
                    std::vector<double> samples;
                    samples.reserve(static_cast<std::size_t>(cli.repeat));
                    for (int ri = 0; ri < cli.repeat; ++ri) {
                        samples.push_back(
                            runners[static_cast<std::size_t>((cli.warmup + ri) % eff_slots)]
                                .sample_once(flush));
                    }
                    const TimingStats st = CapturedGraphRunner::summarize_samples(samples);

                    const double x_b   = activation_bytes_exact(qt, via_packet, s.g, s.k_g, t);
                    const double out_b = static_cast<double>(s.g) * t * s.n_g * 2.0;
                    const double flops = 2.0 * static_cast<double>(s.g) * s.n_g * s.k_g * t;
                    const WorkloadModel work{w_b + x_b, out_b, flops, peak_tflops, false};
                    const RooflineCheck chk =
                        evaluate_roofline_check(hw, st, work, CacheProtocol::ColdPerCall);
                    audit.record(chk);

                    const double t_mem_us = (work.read_bytes / (hw.sustained_read_gbs * 1e3)) +
                                            (work.write_bytes / (hw.effective_write_gbs() * 1e3));
                    const double t_cmp_us = flops / (peak_tflops * 1e6);
                    const bool mem_bound  = (t_mem_us >= t_cmp_us);
                    const double bw_rf    = 100.0 * chk.eff_bw_gbs / hw.sustained_read_gbs;
                    const double cmp_rf   = 100.0 * chk.eff_tflops / peak_tflops;

                    bool pass = true;
                    std::string note;
                    if (t <= 6) {
                        pass = (bw_rf >= 80.0);
                        if (!pass) { note = "DECODE<80%"; }
                    } else if (t <= 32) {
                        pass = (bw_rf >= 85.0);
                        if (!pass) { note = "DECODE<85%"; }
                    } else if (t >= 256) {
                        if (mem_bound) {
                            pass = (chk.profile_roof_pct >= 75.0);
                            if (!pass) { note = "MEM_ROOF<75%"; }
                        } else {
                            pass = (cmp_rf >= 75.0);
                            if (!pass) { note = "COMP<75%"; }
                        }
                    } else {
                        pass = (chk.profile_roof_pct >= 75.0);
                        if (!pass) { note = "TRANS<75%"; }
                    }

                    std::printf("| %4d | %6.1f | %6.1f | %6.1f | %6.1f | %5.1f%% | %6.1f | %5.1f%% | %5.1f%% | %-6s | %-6s |\n",
                                t, st.median_us, st.min_us, st.p95_us, chk.eff_bw_gbs, bw_rf,
                                chk.eff_tflops, cmp_rf, chk.profile_roof_pct,
                                mem_bound ? "MEM" : "CMP", pass ? "PASS" : note.c_str());
                    std::fflush(stdout);

                    all_rows.push_back(BenchResultRow{
                        format_name(qt), via_packet ? "Packet" : "Tensor", s, t, st.median_us,
                        st.min_us, st.p95_us, chk.eff_bw_gbs, bw_rf, chk.eff_tflops, cmp_rf,
                        chk.profile_roof_pct, chk.physical_floor_us, mem_bound, pass, note});
                }
            }
        }
    }

    // Defect-first summary!
    int fail_count = 0;
    for (const auto& r : all_rows) {
        if (!r.gate_pass) { ++fail_count; }
    }
    std::printf("\n# SUMMARY: total=%zu pass=%zu fail=%d\n", all_rows.size(),
                all_rows.size() - static_cast<std::size_t>(fail_count), fail_count);
    if (fail_count > 0) {
        std::printf("\n## LAGGING / NON-PASSING POINTS (DEFECTS FIRST)\n");
        std::printf("| Format | Entry | Shape | T | med_us | floor_us | GB/s | BW_RF%% | TFLOPS | CmpRF%% | EffRF%% | Regime | Reason |\n");
        for (const auto& r : all_rows) {
            if (!r.gate_pass) {
                std::printf("| %s | %s | %dx%dx%d | %d | %.1f | %.1f | %.1f | %.1f%% | %.1f | %.1f%% | %.1f%% | %s | %s |\n",
                            r.fmt.c_str(), r.entry.c_str(), r.shape.g, r.shape.n_g, r.shape.k_g,
                            r.tokens, r.median_us, r.floor_us, r.bw_gbs, r.bw_rf_pct, r.tflops,
                            r.comp_rf_pct, r.roof_rf_pct, r.mem_bound ? "MEM" : "CMP",
                            r.note.c_str());
            }
        }
    }
    print_audit_footer(flush, mcfg, hw, audit);
    return 0;
}
