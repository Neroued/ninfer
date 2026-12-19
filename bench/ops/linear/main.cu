#include "ninfer/artifact/materializer.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "../common/bench_harness.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/weight_preparer.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/pool_diagnostics.h"
#include "common/testing/linear/weight_factory.h"

#include "backend.h"
#include <numeric>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::test_util;
using namespace ninfer::ops::bench;

namespace {

QType parse_qtype(const std::string& s) {
    if (s == "bf16" || s == "BF16") return QType::BF16;
    if (s == "q4" || s == "Q4") return QType::Q4_G64_FP16;
    if (s == "q5" || s == "Q5") return QType::Q5_G64_FP16;
    if (s == "q6" || s == "Q6") return QType::Q6_G64_FP16;
    if (s == "q8" || s == "Q8") return QType::Q8_G32_FP16;
    if (s == "fp8" || s == "FP8" || s == "fp8_row" || s == "FP8_ROW") return QType::FP8_E4M3FN_ROW_BF16;
    if (s == "nvfp4" || s == "NVFP4") return QType::NVFP4;
    if (s == "nvfp4_mul" || s == "NVFP4_MUL") return QType::NVFP4_MUL;
    if (s == "mxfp8" || s == "MXFP8") return QType::MXFP8;
    if (s == "fp8_block" || s == "FP8_BLOCK_FP32") return QType::FP8_E4M3FN_BLOCK128X128_FP32;
    if (s == "fp8_block_bf16" || s == "FP8_BLOCK_BF16") return QType::FP8_E4M3FN_BLOCK128X128_BF16;
    if (s == "fp4_g256" || s == "FP4_G256") return QType::FP4_E2M1_G256_FP32;
    if (s == "int8_row" || s == "INT8_ROW") return QType::INT8_ROW_FP32;
    if (s == "int4_row" || s == "INT4_ROW") return QType::INT4_ROW_FP32;
    if (s == "int4_g128" || s == "INT4_G128") return QType::INT4_G128_FP32;
    if (s == "int4_g256" || s == "INT4_G256") return QType::INT4_G256_FP32;
    throw std::invalid_argument("unknown --qtype: " + s);
}

const char* qtype_name(QType q) {
    switch (q) {
    case QType::BF16: return "BF16";
    case QType::Q4_G64_FP16: return "Q4";
    case QType::Q5_G64_FP16: return "Q5";
    case QType::Q6_G64_FP16: return "Q6";
    case QType::Q8_G32_FP16: return "Q8";
    case QType::FP8_E4M3FN_ROW_BF16: return "FP8";
    case QType::NVFP4: return "NVFP4";
    case QType::NVFP4_MUL: return "NVFP4_MUL";
    case QType::MXFP8: return "MXFP8";
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: return "FP8_BLOCK_FP32";
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return "FP8_BLOCK_BF16";
    case QType::FP4_E2M1_G256_FP32: return "FP4_G256";
    case QType::INT8_ROW_FP32: return "INT8_ROW";
    case QType::INT4_ROW_FP32: return "INT4_ROW";
    case QType::INT4_G128_FP32: return "INT4_G128";
    case QType::INT4_G256_FP32: return "INT4_G256";
    default: return "UNKNOWN";
    }
}

ActivationPolicy parse_policy(const std::string& s) {
    if (s == "a16" || s == "A16") return ActivationPolicy::A16Only;
    if (s == "a8" || s == "A8") return ActivationPolicy::AllowA8;
    if (s == "a4" || s == "A4") return ActivationPolicy::AllowA4;
    throw std::invalid_argument("unknown --policy: " + s);
}

double roofline_tc_tflops(const HardwareRoofline& rf, QType qtype, ActivationPolicy policy) {
    if ((qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) && policy == ActivationPolicy::AllowA4) return rf.nvfp4_f32_tflops;
    if (qtype == QType::MXFP8 && policy != ActivationPolicy::A16Only) return rf.mxfp8_f32_tflops;
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 && policy != ActivationPolicy::A16Only) {
        return rf.fp8_f16_tflops;
    }
    if ((qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
         qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16 || qtype == QType::FP4_E2M1_G256_FP32) &&
        policy != ActivationPolicy::A16Only) {
        return rf.fp8_f32_tflops;
    }
    if ((qtype == QType::INT8_ROW_FP32 || qtype == QType::INT4_ROW_FP32 ||
         qtype == QType::INT4_G128_FP32 || qtype == QType::INT4_G256_FP32) &&
        policy != ActivationPolicy::A16Only && rf.int8_tflops > 0.0) {
        return rf.int8_tflops;
    }
    return rf.bf16_f32_tflops;
}

} // namespace

static int run_case(DeviceContext& dev, std::unique_ptr<L2FlushContext>& context,
                    int argc, char** argv) {
    QType qtype             = QType::BF16;
    ActivationPolicy policy = ActivationPolicy::A16Only;
    std::int32_t n = 4096, k = 4096;
    std::vector<std::int32_t> tokens = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    bool use_graph    = true;
    bool cold_cache   = true;
    bool body_timing  = true;
    int graph_batch   = 1;
    bool prequantized = false;
    bool opaque_only = false;
    bool probe_gap    = false;
    std::string cand_kind = "topk";
    bool sweep_pool   = false;
    bool run_cublaslt = false;
    bool has_bias     = false;
    bool has_residual = false;
    int warmup            = 3;
    int repeat            = 15;
    std::size_t flush_mib = 0; // 0 = auto max(3 * device_l2_bytes, 256 MiB)
    std::string csv_out;
    std::string cand_csv_out;
    std::string desc_csv_out;
    std::string op_mode = "linear"; // linear | split | swiglu | candidates | quant | swiglu_to_packet
    std::vector<std::int32_t> segments, workspace_range;
    std::int32_t topk         = 16;
    std::int32_t token_domain = 0;
    float clamp_limit         = 0.0F;
    int packet_fanout   = 0; // 0 = off; >=2 = compare raw N*linear vs 1 ActivationPacket + N*linear

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + arg); }
            return argv[++i];
        };
        if (arg == "--probe-hw") return probe_hardware(dev);
        else if (arg == "--qtype") qtype = parse_qtype(next());
        else if (arg == "--policy") policy = parse_policy(next());
        else if (arg == "--n") n = std::stoi(next());
        else if (arg == "--k") k = std::stoi(next());
        else if (arg == "--t" || arg == "--tokens") tokens = parse_tokens(next());
        else if (arg == "--graph") use_graph = (std::stoi(next()) != 0);
        else if (arg == "--cache") cold_cache = (next() != "warm");
        else if (arg == "--body-timing") body_timing = true;
        else if (arg == "--graph-batch") graph_batch = std::max(1, std::stoi(next()));
        else if (arg == "--prequantized") prequantized = true;
        else if (arg == "--opaque-only") opaque_only = prequantized = true;
        else if (arg == "--probe-gap") probe_gap = true;
        else if (arg == "--cand-kind") cand_kind = next();
        else if (arg == "--sweep-pool") sweep_pool = true;
        else if (arg == "--cublaslt") run_cublaslt = true;
        else if (arg == "--bias") has_bias = true;
        else if (arg == "--residual") has_residual = true;
        else if (arg == "--warmup") warmup = std::stoi(next());
        else if (arg == "--repeat" || arg == "--iters") repeat = std::stoi(next());
        else if (arg == "--flush-mib") flush_mib = std::stoull(next());
        else if (arg == "--csv-out") csv_out = next();
        else if (arg == "--dump-candidates") cand_csv_out = next();
        else if (arg == "--dump-descriptors") desc_csv_out = next();
        else if (arg == "--op") op_mode = next();
        else if (arg == "--segments") segments = parse_tokens(next());
        else if (arg == "--workspace-range") workspace_range = parse_tokens(next());
        else if (arg == "--topk") topk = std::stoi(next());
        else if (arg == "--token-domain") token_domain = std::stoi(next());
        else if (arg == "--clamp") clamp_limit = std::stof(next());
        else if (arg == "--packet-fanout") packet_fanout = std::stoi(next());
        else if (arg == "-h" || arg == "--help") {
            std::printf(
                "Usage: ninfer_bench_linear --probe-hw | --qtype BF16|Q4|Q5|Q6|Q8|FP8|NVFP4|NVFP4_MUL|MXFP8|FP8_BLOCK_FP32\n"
                "  --batch-file PATH runs whitespace-separated argument lists, one per line.\n"
                "  --policy a16|a8|a4 --n N --k K --tokens T1,T2,... [--workspace-range MIN,MAX]\n"
                "  [--op linear|pair|split|swiglu|candidates|quant|swiglu_to_packet]\n"
                "  [--prequantized|--opaque-only] [--body-timing] [--graph-batch N] [--graph 0|1] [--cache cold|warm] [--sweep-pool] [--cublaslt]\n"
                "  [--bias] [--residual] [--warmup N] [--repeat N] [--flush-mib M] [--csv-out PATH]\n");
            return 0;
        }
    }

    auto exec = dev.compute_view();
    if (!desc_csv_out.empty()) {
        const auto descs = common::tuning::dump_linear_pool_descriptors();
        std::ofstream df(desc_csv_out);
        df << "qtype,kernel_id,name,archetype,act_path,bm,bn,bk,k_warps,occ,warps,"
              "align_m,align_k,min_k,max_k,min_t,max_t,sk_cap,internal_tw,fixed_sk,"
              "fused_q,single_k,swiglu,swiglu_pkt,split_row_granularity,dynamic_smem_bytes,real_occ,scale_layout,epilogue_mask,uses_group_w_ratios\n";
        for (const auto& d : descs) {
            df << d.qtype_name << "," << d.kernel_id << "," << d.name << "," << d.archetype << ","
               << static_cast<int>(d.act_path) << "," << d.bm << "," << d.bn << "," << d.bk << ","
               << d.k_warps << "," << d.min_blocks << "," << d.warps_per_cta << ","
               << d.align_m << "," << d.align_k << "," << d.min_k << "," << d.max_k << ","
               << d.min_tokens << "," << d.max_tokens << "," << static_cast<int>(d.split_k_cap)
               << "," << (d.internal_tail_split_k ? 1 : 0) << "," << d.fixed_split_k << ","
               << (d.fused_quantize ? 1 : 0) << "," << (d.single_k_step ? 1 : 0) << ","
               << (d.supports_swiglu ? 1 : 0) << "," << (d.supports_swiglu_pkt ? 1 : 0) << "," << d.split_row_granularity
               << "," << d.dynamic_smem_bytes << "," << d.real_occ << "," << int(d.scale_layout)
               << "," << int(d.epilogue_mask) << "," << d.uses_group_w_ratios << "\n";
        }
        std::printf("Dumped %zu descriptors -> %s\n", descs.size(), desc_csv_out.c_str());
        return 0;
    }
    if (probe_gap) {
        L2FlushContext flush(dev, flush_mib << 20);
        const auto& chip = common::target_chip_profile(dev.device_id());
        const double gap = measure_graph_kernel_gap_us(dev, flush, 256);
        std::printf("# GPU=%s SM=%d.%d SMs=%d ref=%s l2_MiB=%zu graph_kernel_gap_us=%.4f\n",
                    dev.properties().name.c_str(), dev.properties().compute_capability_major,
                    dev.properties().compute_capability_minor, dev.multiprocessor_count(),
                    chip.name, chip.l2_bytes >> 20, gap);
        return 0;
    }
    const TimingMode timing_mode =
        !use_graph ? TimingMode::Eager
                   : (body_timing ? TimingMode::GraphBody : TimingMode::GraphLaunch);
    const MeasureConfig mcfg{
        .cache            = cold_cache ? CacheProtocol::ColdPerCall : CacheProtocol::WarmUpperBound,
        .timing           = timing_mode,
        .warmup           = warmup,
        .repeat           = repeat,
        .calls_per_sample = graph_batch,
    };
    validate_unindexed_measure_config(mcfg);
    std::int32_t max_t = *std::max_element(tokens.begin(), tokens.end());
    std::int32_t min_t = *std::min_element(tokens.begin(), tokens.end());

    // A long sweep can span multiple tickets. Plan each shard over the
    // original token range so its logical workspace and pool stay identical.
    if (!workspace_range.empty()) {
        if (workspace_range.size() != 2 || workspace_range[0] <= 0 ||
            workspace_range[0] > min_t || workspace_range[1] < max_t) {
            throw std::invalid_argument("--workspace-range must span the measured tokens");
        }
        min_t = workspace_range[0];
        max_t = workspace_range[1];
    }
    const auto prep_start = std::chrono::steady_clock::now();
    TestWeightBundle wb{};
    if (qtype == QType::BF16) {
        const std::size_t w_elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t w_bytes = w_elems * 2ULL;
        wb.dev_buf = DeviceBuffer(dev.device_id(), w_bytes);
        fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(wb.dev_buf.data()),
                                                w_elems, 0x51ULL, -0.05F, 0.05F);
        wb.weight.memory_kind     = MemoryKind::Device;
        wb.weight.device_id       = dev.device_id();
        wb.weight.payload         = wb.dev_buf.data();
        wb.weight.payload_bytes   = w_bytes;
        wb.weight.qtype           = QType::BF16;
        wb.weight.layout          = QuantLayout::Contiguous;
        wb.weight.qdata           = wb.dev_buf.data();
        wb.weight.n               = n;
        wb.weight.k               = k;
        wb.weight.shape[0]        = n;
        wb.weight.shape[1]        = k;
        wb.weight.padded_shape[0] = n;
        wb.weight.padded_shape[1] = k;
        wb.weight.ndim            = 2;
        wb.model_weight_bytes     = w_bytes;
    } else {
        wb = make_test_weight(dev, qtype, n, k, 0x51ULL, 0.05F, /*host_mirror=*/false);
    }
    const auto weight_preparer = make_weight_preparer();
    auto prepare_weight = [&](TestWeightBundle& bundle) {
        const std::uint64_t shape[]{static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)};
        const auto bytes = bundle.dev_buf.span();
        const WeightParent parent{weight_geometry(qtype, bundle.weight.layout, shape),
                                  bytes.kind, bytes.device_id, bytes.data, {}};
        weight_preparer->prepare_device_weight(parent, bytes, exec);
    };
    prepare_weight(wb);
    if (qtype == QType::NVFP4_MUL) wb.weight.input_scale = 16.0F;
    if (run_cublaslt && (op_mode != "linear" || has_bias || has_residual || packet_fanout))
        throw std::invalid_argument("--cublaslt requires a pure projection");

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(k) * max_t * 2ULL);
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * max_t * 2ULL);
    DeviceBuffer d_bias(dev.device_id(), static_cast<std::size_t>(n) * 2ULL);
    fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x.data()),
                                            static_cast<std::size_t>(k) * max_t, 101ULL, -0.5F,
                                            0.5F);
    CUDA_CHECK(cudaMemset(d_out.data(), 0, d_out.size()));
    fill_bf16_uniform_kernel<<<128,256>>>(reinterpret_cast<__nv_bfloat16*>(d_bias.data()),
                                           n, 257ULL, -0.1F, 0.1F);
    DeviceBuffer residual;
    if (has_residual) {
        residual=DeviceBuffer(dev.device_id(),d_out.size());
        fill_bf16_uniform_kernel<<<1024,256>>>(reinterpret_cast<__nv_bfloat16*>(residual.data()),
                                              d_out.size()/2,303ULL,-0.5F,0.5F);
    }
    CUDA_CHECK(cudaGetLastError());

    const auto requested = plan_l2_flush(context ? context->device_l2_bytes() : 0, flush_mib << 20);
    if (!context || context->bytes() != requested.flush_bytes) {
        context = std::make_unique<L2FlushContext>(dev, flush_mib << 20);
        (void)loaded_clock_mhz();
        context->wake_clocks(dev, 1300);
    } else {
        // Creating a large weight on the host can send the device back to idle
        // between cases, even though the batch shares the eviction buffer.
        // After extended host work, allow one telemetry interval to pass
        // under load as well, so NVML does not report a stale idle clock.
        const auto elapsed = std::chrono::steady_clock::now() - prep_start;
        context->wake_clocks(dev, elapsed > std::chrono::milliseconds(100) ? 1300 : 350);
    }
    auto& flush = *context;
    CUDA_CHECK(cudaDeviceSynchronize());

    using common::ProjectionKind;
    const auto kind = op_mode == "split" ? ProjectionKind::Split
                    : op_mode == "swiglu" ? ProjectionKind::SwiGlu : ProjectionKind::Linear;
    std::vector<DeviceBuffer> seg_bufs;
    std::size_t ws_cap = 0;
    if (kind != ProjectionKind::Linear && (prequantized || has_residual || packet_fanout || run_cublaslt)) {
        throw std::invalid_argument("split and swiglu require BF16 input and no residual or comparison flags");
    }
    if (kind == ProjectionKind::Split) {
        if (segments.empty()) { segments = {n / 2, n - n / 2}; }
        ws_cap = linear_split_workspace_capacity_bytes(qtype, wb.weight.layout, segments, k,
                                                       policy, min_t, max_t, has_bias);
        for (const auto rows : segments) {
            seg_bufs.emplace_back(dev.device_id(), static_cast<std::size_t>(rows) * max_t * 2ULL);
        }
    } else if (kind == ProjectionKind::SwiGlu) {
        ws_cap = linear_swiglu_workspace_capacity_bytes(qtype, wb.weight.layout, n, k, policy,
                                                        min_t, max_t, has_bias);
    } else if (op_mode == "pair") {
#ifdef NINFER_BENCH_PAIR
        if (qtype != QType::BF16 || has_bias || has_residual)
            throw std::invalid_argument("pair requires BF16 without epilogues");
        ws_cap=pair_capacity(wb.weight,policy,min_t,max_t);
#else
        throw std::invalid_argument("pair is not available on this target");
#endif
    } else {
        ws_cap=linear_workspace_capacity_bytes(qtype,wb.weight.layout,n,k,policy,min_t,max_t,
                                                has_bias,has_residual);
    }
    DeviceBuffer d_ws(dev.device_id(),std::max<std::size_t>(ws_cap,256));
    WorkspaceArena ws(d_ws.span().subspan(0,ws_cap));

    std::ofstream csv;
    const HardwareRoofline hw_rf = detect_roofline(dev, &flush);
    AuditSummary audit{};
    const double tc_peak         = roofline_tc_tflops(hw_rf, qtype, policy);
    const bool has_roofline      = hw_rf.sustained_read_gbs > 0.0 && tc_peak > 0.0;
    auto roofline_text = [&](double value, const char* format) -> std::string {
        if (!has_roofline) { return "N/A"; }
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), format, value);
        return buffer;
    };

    if (!csv_out.empty()) {
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv.open(csv_out);
        csv << "qtype,N,K,T,median_us,min_us,p95_us,eff_gbs,tflops,cublaslt_us,oracle_us,"
               "oracle_name,heur_name,heur_vs_oracle_pct,mem_floor_us,comp_floor_us,"
               "roofline_floor_us,roofline_pct,dram_read_pct,tc_peak_pct,regime,mono_ratio,clock_mhz,workspace_limit\n";
    }
    std::ofstream cand_csv;
    if (!cand_csv_out.empty()) {
        cand_csv.exceptions(std::ios::failbit | std::ios::badbit);
        cand_csv.open(cand_csv_out);
        cand_csv << "qtype,N,K,T,kernel_id,name,archetype,act_path,bm,bn,bk,occ,warps,sk_mode,sk_splits,raster,est_us,actual_us,selected,min_us,p95_us,full_tiles,tail_tiles,split_ctas,"
                    "policy,protocol,timing,calls,flush_mib,warmup,repeat,live_read_gbs,op,group_size,clock_mhz,workspace_bytes,workspace_limit,"
                    "has_bias,has_residual,has_bf16_input,split_bm_gcd,packet_scale_layout,prequantized,kind,"
                    "prototype,scale_layout,split_row_granularity,k_warps,align_m,align_k,min_k,max_k,min_tokens,max_tokens,"
                    "split_k_cap,epilogue_mask,supports_dynamic_raster,is_short_k_unpipelined,fused_quantize,"
                    "uses_group_w_ratios,dynamic_smem_bytes,static_smem_bytes,fixed_split_k,internal_partial_bytes,baseline_us\n";
    }

    std::printf("# GPU=%s SM=%d.%d SMs=%d ref=%s live_read=%.2f read_GBs=%s tc_TF=%s qtype=%s N=%d K=%d protocol=%s%s%s timing=%s calls=%d flush_MiB=%zu(%.1fx L2) preq=%d\n",
                dev.properties().name.c_str(), dev.properties().compute_capability_major,
                dev.properties().compute_capability_minor, dev.multiprocessor_count(),
                hw_rf.name, hw_rf.live_read_gbs, roofline_text(hw_rf.sustained_read_gbs, "%.2f").c_str(),
                roofline_text(tc_peak, "%.2f").c_str(), qtype_name(qtype), n, k,
                protocol_name(mcfg.cache), mcfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
                warm_marker(mcfg.cache), timing_name(mcfg.timing), mcfg.calls_per_sample,
                flush.bytes() >> 20, flush.l2_multiplier(), prequantized ? 1 : 0);
    if (run_cublaslt) {
        std::printf("%-5s %9s %9s %9s %8s %7s %8s %6s %-4s %6s %7s %9s %7s  %s\n",
                    "T", "med_us", "min_us", "p95_us", "eff_GBs", "TFLOPs", "rf_us", "RF%", "reg",
                    "mono", "H/Or%", "cuB_us", "vs_cuB", "heur_kernel / oracle_kernel");
    } else {
        std::printf("%-5s %9s %9s %9s %8s %7s %8s %6s %-4s %6s %7s  %s\n",
                    "T", "med_us", "min_us", "p95_us", "eff_GBs", "TFLOPs", "rf_us", "RF%", "reg",
                    "mono", "H/Or%", "heur_kernel / oracle_kernel");
    }

    Tensor bias_t(d_bias.span(), DType::BF16, {n});

    if (packet_fanout >= 2) {
        std::vector<decltype(wb)> weights;
        weights.reserve(static_cast<std::size_t>(packet_fanout));
        std::vector<DeviceBuffer> outs;
        outs.reserve(static_cast<std::size_t>(packet_fanout));
        std::vector<ActivationConsumerDesc> consumers;
        consumers.reserve(static_cast<std::size_t>(packet_fanout));
        for (int fi = 0; fi < packet_fanout; ++fi) {
            weights.push_back(make_test_weight(dev, qtype, n, k, 9000ULL + fi, 0.05F, false));
            prepare_weight(weights.back());
            outs.emplace_back(dev.device_id(), static_cast<std::size_t>(n) * max_t * 2ULL);
            consumers.push_back(ActivationConsumerDesc{
                .weight_qtype = qtype, .weight_layout = weights.back().weight.layout,
                .policy = policy, .k = k, .activation_scale = weights.back().weight.input_scale});
        }
        const auto pkt_plan = plan_activation_packet(consumers, min_t, max_t, ActivationPacketPlanOptions{.allow_alias_bf16 = true});
        DeviceBuffer d_pkt(dev.device_id(), std::max<std::size_t>(pkt_plan.packet_bytes, 4096));
        const std::size_t pws_cap=std::max(ws_cap,pkt_plan.prepare_scratch_bytes);
        DeviceBuffer d_pws(dev.device_id(),std::max<std::size_t>(pws_cap,256));
        WorkspaceArena pws(d_pws.span().subspan(0,pws_cap));

        std::printf("# PACKET_FANOUT=%d qtype=%s N=%d K=%d packet_bytes=%zu\n",
                    packet_fanout, qtype_name(qtype), n, k, pkt_plan.packet_bytes);
        std::printf("%-6s %11s %11s %9s\n", "T", "raw_us", "packet_us", "speedup");
        for (std::int32_t t : tokens) {
            Tensor x_t(d_x.span().subspan(0, static_cast<std::size_t>(k) * t * 2ULL), DType::BF16,
                       {k, t});
            std::vector<Tensor> out_ts;
            for (int fi = 0; fi < packet_fanout; ++fi) {
                out_ts.push_back(Tensor(
                    outs[fi].span().subspan(0, static_cast<std::size_t>(n) * t * 2ULL),
                    DType::BF16, {n, t}));
            }
            LinearEpilogue ep{};
            auto raw_st = measure_op(dev, mcfg, flush, [&]() {
                for (int fi = 0; fi < packet_fanout; ++fi) {
                    pws.reset();
                    linear(x_t, weights[fi].weight, out_ts[fi], policy, pws, exec, ep);
                }
            });
            auto pkt_st = measure_op(dev, mcfg, flush, [&]() {
                ActivationPacket pkt{};
                pkt.opaque_storage = d_pkt.span();
                pws.reset();
                prepare_activation_packet(x_t, pkt_plan, pkt, pws, exec);
                for (int fi = 0; fi < packet_fanout; ++fi) {
                    pws.reset();
                    linear(pkt, weights[fi].weight, out_ts[fi], policy, pws, exec, ep);
                }
            });
            std::printf("%-6d %11.3f %11.3f %8.3fx\n", t, raw_st.median_us, pkt_st.median_us,
                        raw_st.median_us / pkt_st.median_us);
        }
        print_audit_footer(flush, mcfg, hw_rf, audit);
        return 0;
    }

    auto projection_work = [&](int t, bool consumes_bf16 = false) {
        // Count logical encoded values and scales, excluding packet alignment.
        // When a packet also carries BF16, the public route can read either view.
        double activation = 2.0 * k * t;
        if (prequantized && !consumes_bf16 && policy != ActivationPolicy::A16Only) {
            if (policy == ActivationPolicy::AllowA4) activation = 9.0 / 16.0 * k * t;
            else if (qtype == QType::FP8_E4M3FN_ROW_BF16) activation = (k + 4.0) * t;
            else activation = 33.0 / 32.0 * k * t;
        }
        const double reads = wb.model_weight_bytes + activation + (has_bias ? 2.0 * n : 0.0) +
                             (has_residual ? 2.0 * n * t : 0.0);
        const double writes = op_mode == "candidates" ? 8.0 * (cand_kind == "top1_lse" ? 2 : topk) * t
                            : op_mode == "swiglu" ? 1.0 * n * t : 2.0 * n * t;
        const int count = op_mode == "pair" ? 2 : 1;
        return WorkloadModel{count * reads, count * writes, count * 2.0 * n * k * t, tc_peak};
    };
    auto print_derived = [&](int t, const TimingStats& st, unsigned clock_mhz, std::size_t budget) {
        std::printf("%-6d %10.3f %10.3f %10.3f\n", t, st.median_us, st.min_us, st.p95_us);
        if (csv.is_open()) {
            csv << qtype_name(qtype) << "," << n << "," << k << "," << t << "," << st.median_us
                << "," << st.min_us << "," << st.p95_us << ",,,,,," << op_mode << ",,,,,,,,,,"
                << clock_mhz << "," << budget << "\n";
        }
    };

#ifdef NINFER_BENCH_PAIR
    if (op_mode=="pair") {
        const auto samples=measure_pair(dev,wb.weight,d_x,d_out,tokens,policy,ws,mcfg,flush);
        for (std::size_t i=0;i<tokens.size();++i) {
            audit.record(evaluate_roofline_check(hw_rf,samples[i].stats,projection_work(tokens[i]),mcfg.cache));
            print_derived(tokens[i], samples[i].stats, samples[i].clock_mhz, ws_cap);
        }
        print_audit_footer(flush,mcfg,hw_rf,audit);
        return 0;
    }
#endif

    if (op_mode != "linear" && kind == ProjectionKind::Linear) {
        std::size_t derived_ws = ws_cap;
        ActivationPacketPlan packet_plan{};
        DeviceBuffer packet_storage;
        if (op_mode == "quant" || op_mode == "swiglu_to_packet") {
            const bool quant = op_mode == "quant";
            const ActivationConsumerDesc consumers[] = {
                {qtype, wb.weight.layout, policy, quant ? k : n / 2, wb.weight.input_scale, quant ? n : k}};
            packet_plan = plan_activation_packet(consumers, min_t, max_t, {.allow_alias_bf16 = false});
            packet_storage = DeviceBuffer(dev.device_id(), std::max<std::size_t>(packet_plan.packet_bytes, 4096));
            derived_ws = quant ? packet_plan.prepare_scratch_bytes
                               : linear_swiglu_to_packet_workspace_capacity_bytes(
                                     qtype, wb.weight.layout, n, k, packet_plan, policy, min_t,
                                     max_t, has_bias);
        } else if (op_mode == "candidates") {
            CandidateSpec spec{.kind         = (cand_kind == "top1" ? CandidateKind::Top1
                                                : cand_kind == "top1_lse" ? CandidateKind::Top1WithLse
                                                                          : CandidateKind::TopK),
                               .k            = topk,
                               .token_domain = token_domain > 0 ? token_domain : n};
            derived_ws = linear_candidates_workspace_capacity_bytes(
                qtype, wb.weight.layout, n, k, spec, policy, min_t, max_t, has_bias);
        } else {
            throw std::invalid_argument("unknown --op: " + op_mode);
        }
        DeviceBuffer d_dws(dev.device_id(), std::max<std::size_t>(derived_ws, 4096));
        WorkspaceArena dws(d_dws.span().subspan(0, derived_ws));
        DeviceBuffer d_keys(dev.device_id(),
                            static_cast<std::size_t>(std::max<std::int32_t>(topk, 2)) * max_t *
                                sizeof(std::int64_t));
        std::printf("# OP=%s qtype=%s N=%d K=%d bias=%d clamp=%.2f topk=%d\n", op_mode.c_str(),
                    qtype_name(qtype), n, k, has_bias ? 1 : 0, clamp_limit, topk);
        std::printf("%-6s %10s %10s %10s\n", "T", "median_us", "min_us", "p95_us");
        for (std::int32_t t : tokens) {
            Tensor x_t(d_x.span().subspan(0, static_cast<std::size_t>(k) * t * 2ULL), DType::BF16,
                       {k, t});
            const Tensor* bptr = has_bias ? &bias_t : nullptr;
            TimingStats st{};
            if (op_mode == "quant" || op_mode == "swiglu_to_packet") {
                st = measure_op(dev, mcfg, flush, [&]() {
                    ActivationPacket packet{};
                    packet.opaque_storage = packet_storage.span();
                    dws.reset();
                    if (op_mode == "quant") {
                        prepare_activation_packet(x_t, packet_plan, packet, dws, exec);
                    } else {
                        linear_swiglu_to_packet(x_t, wb.weight, packet_plan, packet, policy, dws,
                                                exec, bptr, clamp_limit);
                    }
                });
            } else {
                CandidateSpec spec{.kind         = (cand_kind == "top1" ? CandidateKind::Top1
                                                    : cand_kind == "top1_lse" ? CandidateKind::Top1WithLse
                                                                              : CandidateKind::TopK),
                                   .k            = topk,
                                   .token_domain = token_domain > 0 ? token_domain : n};
                const std::int32_t out_rows = (spec.kind == CandidateKind::Top1WithLse) ? 2 : topk;
                Tensor keys_t(d_keys.span().subspan(
                                  0, static_cast<std::size_t>(out_rows) * t * sizeof(std::int64_t)),
                              DType::I64, {out_rows, t});
                st = measure_op(dev, mcfg, flush, [&]() {
                    dws.reset();
                    linear_candidates(x_t, wb.weight, keys_t, spec, policy, dws, exec, bptr);
                });
            }
            auto work = projection_work(t);
            if (op_mode == "quant" || op_mode == "swiglu_to_packet") {
                const bool quant = op_mode == "quant";
                const ActivationConsumerDesc consumer{qtype, wb.weight.layout, policy, quant ? k : n / 2,
                                                       wb.weight.input_scale, quant ? n : k};
                work.write_bytes = plan_activation_packet(std::span(&consumer, 1), t, t,
                                                          {.allow_alias_bf16 = false}).packet_bytes;
                if (op_mode == "quant") {
                    work.read_bytes = 2.0 * k * t;
                    work.flops = 0.0;
                }
            }
            audit.record(evaluate_roofline_check(hw_rf, st, work, mcfg.cache));
            print_derived(t, st, loaded_clock_mhz(), derived_ws);
        }
        print_audit_footer(flush, mcfg, hw_rf, audit);
        return 0;
    }

    double prev_med_us  = -1.0;
    std::int32_t prev_t = -1;
    int mono_violations = 0;
    double worst_mono   = 1.0;
    double rf_pct_sum   = 0.0;
    int rf_pct_count    = 0;

    for (std::int32_t t : tokens) {
        Tensor x_t(d_x.span().subspan(0, static_cast<std::size_t>(k) * t * 2ULL), DType::BF16,
                   {k, t});
        const int out_rows = kind == ProjectionKind::SwiGlu ? n / 2 : n;
        Tensor out_t(d_out.span(), DType::BF16, {out_rows, t});
        std::vector<SplitOutputSlice> slices;
        for (std::size_t i = 0; i < seg_bufs.size(); ++i) {
            Tensor dst(seg_bufs[i].span(), DType::BF16, {segments[i], t});
            slices.push_back({dst, 0, segments[i]});
        }
        LinearEpilogue ep{};
        if (has_bias) { ep.bias = &bias_t; }
        if (has_residual) ep.residual=&out_t;
        auto restore = [&] {
            if (has_residual) CUDA_CHECK(cudaMemcpyAsync(out_t.data,residual.data(),
                std::size_t(n)*t*2,cudaMemcpyDeviceToDevice,cuda_stream_of(exec)));
        };
        restore();

        // Optional prequantized ActivationPacket for pure GEMM timing
        DeviceBuffer d_preq_pkt;
        ActivationPacket preq_pkt{};
        const ActivationPacket* preq_ptr = nullptr;
        if (prequantized) {
            ActivationConsumerDesc cons{
                .weight_qtype     = qtype,
                .weight_layout    = wb.weight.layout,
                .policy           = policy,
                .k                = k,
                .activation_scale = wb.weight.input_scale,
            };
            const auto pkt_plan = plan_activation_packet(
                std::span<const ActivationConsumerDesc>(&cons, 1), t, t,
                ActivationPacketPlanOptions{.allow_alias_bf16 = true});
            d_preq_pkt = DeviceBuffer(dev.device_id(), std::max<std::size_t>(pkt_plan.packet_bytes, 4096));
            preq_pkt.opaque_storage = d_preq_pkt.span();
            ws.reset();
            prepare_activation_packet(x_t, pkt_plan, preq_pkt, ws, exec);
            if (opaque_only) preq_pkt.bf16_view = {};
            CUDA_CHECK(cudaStreamSynchronize(ninfer::cuda_stream_of(exec)));
            preq_ptr = &preq_pkt;
        }

        auto run_timed = [&](int w_iters, int r_iters, auto&& fn) -> TimingStats {
            MeasureConfig sub_cfg = mcfg;
            sub_cfg.warmup        = w_iters;
            sub_cfg.repeat        = r_iters;
            return measure_op(dev, sub_cfg, flush, std::forward<decltype(fn)>(fn),restore);
        };

        ws.reset();
        auto stats = run_timed(warmup, repeat, [&]() {
            ws.reset();
            if (kind == ProjectionKind::Split) {
                linear_split(x_t, wb.weight, slices, policy, ws, exec, ep.bias);
            } else if (kind == ProjectionKind::SwiGlu) {
                linear_swiglu(x_t, wb.weight, out_t, policy, ws, exec, ep.bias, clamp_limit);
            } else if (preq_ptr) {
                linear(*preq_ptr, wb.weight, out_t, policy, ws, exec, ep);
            } else {
                linear(x_t, wb.weight, out_t, policy, ws, exec, ep);
            }
        });

        const auto clock_mhz=loaded_clock_mhz();
        double cublas_us = -1.0;
        if (run_cublaslt && !has_bias && !has_residual) {
            cublas_us = measure_external(dev,x_t,wb.weight,out_t,mcfg,flush,prequantized);
        }

        auto fmt_cand_name = [](const std::string& base, const common::SplitKPlan& sk) -> std::string {
            std::string nm(base);
            if (sk.mode == common::SplitKMode::Uniform && sk.splits > 1) {
                nm += "[sk" + std::to_string(sk.splits) + "]";
            } else if (sk.mode == common::SplitKMode::TailWave) {
                nm += "[tw]";
            }
            return nm;
        };

        double oracle_us = stats.median_us;
        std::string oracle_name = "-";
        std::string heur_name   = "-";
        if (sweep_pool || cand_csv.is_open()) {
            int gcd=0;
            for (auto rows:segments) gcd=std::gcd(gcd,rows);
            const auto layout=packet_layout(preq_ptr);
            const bool bf16=!preq_ptr || preq_ptr->bf16_view.data;
            const auto cands=common::tuning::inspect_linear_pool(qtype,wb.weight.layout,n,k,t,
                policy,has_bias,has_residual,prequantized,kind,bf16,gcd,layout,ws_cap);
            if (cands.empty()) throw std::runtime_error("empty candidate pool");
            if (sweep_pool) oracle_us=1e30;
            std::size_t legal=0;
            for (const auto& c:cands) {
                if (c.workspace_bytes>ws_cap) {
                    if (c.selected_by_heuristic) throw std::logic_error("selected plan exceeds workspace");
                    continue;
                }
                ++legal;
                const auto& sk=c.split_k;
                const auto label=fmt_cand_name(c.name,sk)+"[r"+std::to_string(int(c.raster.order))+
                    "g"+std::to_string(c.raster.group_size)+"]";
                if(c.selected_by_heuristic) heur_name=label;
                auto d=c.meta;
                std::string actual_us,min_us,p95_us;
                if(sweep_pool) {
                    const auto launch=[&] {
                        ws.reset();
                        if(kind==ProjectionKind::Linear)
                            common::tuning::launch_linear_pool_candidate(c.kernel_id,sk,c.raster,
                                x_t,wb.weight,out_t,policy,ws,exec,ep,preq_ptr);
                        else common::tuning::launch_derived_pool_candidate(c,x_t,wb.weight,out_t,
                                slices,policy,ws,exec,ep.bias,clamp_limit);
                    };
                    TimingStats cs;
                    if (mcfg.timing==TimingMode::Eager) {
                        cs=run_timed(warmup,repeat,launch);
                    } else {
                        auto runner=CapturedGraphRunner::capture(dev,mcfg,launch);
                        observe_kernel(runner,d,prequantized,layout);
                        cs=runner.run_samples(flush,restore);
                    }
                    actual_us=std::to_string(cs.median_us);
                    min_us=std::to_string(cs.min_us);
                    p95_us=std::to_string(cs.p95_us);
                    const bool reads_bf16 = c.act_path == common::ActivationPath::A16 ||
                                            layout != d.scale_layout;
                    audit.record(evaluate_roofline_check(hw_rf, cs, projection_work(t, reads_bf16),
                                                         mcfg.cache));
                    if(cs.median_us<oracle_us) {
                        oracle_us=cs.median_us;
                        oracle_name=label;
                    }
                }
                if(cand_csv.is_open()) {
                    cand_csv<<qtype_name(qtype)<<","<<n<<","<<k<<","<<t<<","<<c.kernel_id<<","
                        <<c.name<<","<<c.archetype<<","<<int(c.act_path)<<","<<c.bm<<","<<c.bn<<","
                        <<c.bk<<","<<d.real_occ<<","<<d.warps_per_cta<<","<<int(sk.mode)<<","
                        <<sk.splits<<","<<int(c.raster.order)<<","<<c.est_us<<","<<actual_us<<","
                        <<c.selected_by_heuristic<<","<<min_us<<","<<p95_us<<","<<sk.full_tiles<<","
                        <<sk.tail_tiles<<","<<sk.split_ctas<<","<<int(policy)<<","<<protocol_name(mcfg.cache)
                        <<","<<timing_name(mcfg.timing)<<","<<mcfg.calls_per_sample<<","<<(flush.bytes()>>20)
                        <<","<<warmup<<","<<repeat<<","<<hw_rf.live_read_gbs<<","<<op_mode<<","
                        <<c.raster.group_size<<","<<loaded_clock_mhz()<<","<<c.workspace_bytes<<","<<ws_cap<<","
                        <<has_bias<<","<<has_residual<<","<<bf16<<","<<gcd<<","<<int(layout)<<","
                        <<prequantized<<","<<int(kind)<<","<<int(d.prototype)<<","<<int(d.scale_layout)<<","
                        <<d.split_row_granularity<<","<<d.k_warps<<","<<d.align_m<<","<<d.align_k<<","
                        <<d.min_k<<","<<d.max_k<<","<<d.min_tokens<<","<<d.max_tokens<<","
                        <<int(d.split_k_cap)<<","<<int(d.epilogue_mask)<<","<<int(d.supports_dynamic_raster)
                        <<","<<int(d.is_short_k_unpipelined)<<","<<int(d.fused_quantize)<<","
                        <<int(d.uses_group_w_ratios)<<","<<d.dynamic_smem_bytes<<","<<d.static_smem_bytes
                        <<","<<d.fixed_split_k<<","<<d.internal_partial_bytes<<",";
                    if(cublas_us>0) cand_csv<<cublas_us;
                    cand_csv<<"\n";
                }
            }
            if (!legal) throw std::runtime_error("no candidate within production workspace");
        }

        const auto work         = projection_work(t);
        const double bytes      = work.total_bytes();
        const double flops      = work.flops;
        const auto chk          = evaluate_roofline_check(hw_rf, stats, work, mcfg.cache);
        audit.record(chk);
        const char* check_tag   = chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "";
        const double gbs        = bytes / (stats.median_us * 1e3);
        const double tflops     = flops / (stats.median_us * 1e6);
        const double mem_fl_us  = has_roofline ? bytes / (hw_rf.sustained_read_gbs * 1e3) : 0.0;
        const double comp_fl_us = has_roofline ? flops / (tc_peak * 1e6) : 0.0;
        const double rf_fl_us   = std::max(mem_fl_us, comp_fl_us);
        const double rf_pct     = 100.0 * rf_fl_us / std::max(stats.median_us, 1e-6);
        const double dram_pct   = has_roofline ? 100.0 * gbs / hw_rf.sustained_read_gbs : 0.0;
        const double tc_pct     = has_roofline ? 100.0 * tflops / tc_peak : 0.0;
        const char* regime      = has_roofline ? (mem_fl_us >= comp_fl_us ? "mem" : "comp") : "N/A";
        const double ratio      = sweep_pool ? (100.0 * oracle_us / stats.median_us) : 100.0;

        double mono_ratio = 1.0;
        char mono_buf[16] = "OK";
        if (prev_t > 0 && t > prev_t && prev_med_us > stats.median_us * 1.02 &&
            (prev_med_us - stats.median_us) >= 0.4) {
            mono_ratio = prev_med_us / stats.median_us;
            ++mono_violations;
            if (mono_ratio > worst_mono) { worst_mono = mono_ratio; }
            std::snprintf(mono_buf, sizeof(mono_buf), "%.2fx", mono_ratio);
        }
        prev_med_us = stats.median_us;
        prev_t      = t;
        rf_pct_sum += rf_pct;
        ++rf_pct_count;

        if (run_cublaslt) {
            char cub_buf[16] = "-";
            char vs_buf[16]  = "-";
            if (cublas_us > 0.0) {
                std::snprintf(cub_buf, sizeof(cub_buf), "%9.3f", cublas_us);
                std::snprintf(vs_buf, sizeof(vs_buf), "%6.1f%%", 100.0 * cublas_us / stats.median_us);
            }
            std::printf("%-5d %9.3f %9.3f %9.3f %8.1f %7.2f %8s %6s %-4s %6s %6.1f%% %9s %7s  %s / %s%s\n",
                        t, stats.median_us, stats.min_us, stats.p95_us, gbs, tflops,
                        roofline_text(rf_fl_us, "%.2f").c_str(), roofline_text(rf_pct, "%.1f%%").c_str(),
                        regime, mono_buf, ratio, cub_buf, vs_buf, heur_name.c_str(), oracle_name.c_str(),
                        check_tag);
        } else {
            std::printf("%-5d %9.3f %9.3f %9.3f %8.1f %7.2f %8s %6s %-4s %6s %6.1f%%  %s / %s%s\n",
                        t, stats.median_us, stats.min_us, stats.p95_us, gbs, tflops,
                        roofline_text(rf_fl_us, "%.2f").c_str(), roofline_text(rf_pct, "%.1f%%").c_str(),
                        regime, mono_buf, ratio, heur_name.c_str(), oracle_name.c_str(), check_tag);
        }
        if (csv.is_open()) {
            csv << qtype_name(qtype) << "," << n << "," << k << "," << t << "," << stats.median_us
                << "," << stats.min_us << "," << stats.p95_us << "," << gbs << "," << tflops << ","
                << cublas_us << "," << oracle_us << "," << oracle_name << "," << heur_name << ","
                << ratio << "," << roofline_text(mem_fl_us, "%g") << ","
                << roofline_text(comp_fl_us, "%g") << "," << roofline_text(rf_fl_us, "%g") << ","
                << roofline_text(rf_pct, "%g") << "," << roofline_text(dram_pct, "%g") << ","
                << roofline_text(tc_pct, "%g") << "," << regime << "," << mono_ratio << "," << clock_mhz << "," << ws_cap
                << "\n";
        }
    }
    if (rf_pct_count > 0) {
        std::printf("# SUMMARY avg_RF=%s mono_violations=%d worst_mono=%.3fx\n",
                    roofline_text(rf_pct_sum / rf_pct_count, "%.1f%%").c_str(), mono_violations, worst_mono);
    }
    print_audit_footer(flush, mcfg, hw_rf, audit);
    return 0;
}

int main(int argc, char** argv) try {
    DeviceContext dev(0);
    std::unique_ptr<L2FlushContext> flush;
    if (argc != 3 || std::string(argv[1]) != "--batch-file") {
        return run_case(dev, flush, argc, argv);
    }
    std::ifstream batch(argv[2]);
    if (!batch) { throw std::invalid_argument("cannot open --batch-file"); }
    std::size_t count = 0;
    bool failed = false;
    for (std::string line; std::getline(batch, line);) {
        std::istringstream input(line);
        std::vector<std::string> args;
        for (std::string word; input >> std::quoted(word);) {
            if (word.starts_with('#')) { break; }
            args.push_back(word);
        }
        if (args.empty()) { continue; }
        std::vector<char*> pointers{argv[0]};
        for (auto& arg : args) { pointers.push_back(arg.data()); }
        std::printf("# case %zu %s\n", ++count, line.c_str());
        std::fflush(stdout);
        int status = 1;
        try {
            status = run_case(dev, flush, static_cast<int>(pointers.size()), pointers.data());
        } catch (const std::invalid_argument& ex) {
            std::fprintf(stderr, "case %zu rejected: %s\n", count, ex.what());
        }
        failed |= status != 0;
        std::printf("# end case %zu exit=%d\n", count, status);
        std::fflush(stdout);
    }
    if (!count || batch.bad()) { throw std::invalid_argument("empty or unreadable --batch-file"); }
    return failed ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"linear bench: %s\n",e.what());
    return 1;
}
