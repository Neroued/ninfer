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

#if defined(NINFER_BENCH_HAS_CUBLASLT) && NINFER_BENCH_HAS_CUBLASLT
#include <cublasLt.h>
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::test_util;
using namespace ninfer::ops::bench;

namespace {

#if defined(NINFER_BENCH_HAS_CUBLASLT) && NINFER_BENCH_HAS_CUBLASLT
double measure_cublaslt_bf16(const DeviceContext& dev, const Tensor& x,
                             const std::vector<const Weight*>& w_ring,
                             Tensor& out, bool use_graph, bool cold_cache, bool body_timing,
                             int graph_batch, int warmup, int repeat,
                             std::size_t flush_bytes, std::uint64_t* flush_buf) {
    const Weight& w = *w_ring.front();
    cublasLtHandle_t handle = nullptr;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t trans_a = CUBLAS_OP_T;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    const int m = w.n, n = x.ne[1], k = w.k;
    // Column-major: W is [K, M] (transposed -> [M, K]), X is [K, N], Out is [M, N]
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, k, n, k);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, m, n, m);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    const std::size_t ws_size = 32ULL << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size,
                                         sizeof(ws_size));
    DeviceBuffer ws(dev.device_id(), ws_size);

    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    const auto st = cublasLtMatmulAlgoGetHeuristic(handle, desc, a_desc, b_desc, c_desc, c_desc,
                                                   pref, 1, &res, &returned);
    double med_us = -1.0;
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float alpha = 1.0F, beta = 0.0F;
        const auto stream = ninfer::cuda_stream_of(dev.compute_view());
        auto launch_idx = [&](int b) {
            const Weight& wb_i = *w_ring[static_cast<std::size_t>(b) % w_ring.size()];
            cublasLtMatmul(handle, desc, &alpha, wb_i.qdata, a_desc, x.data,
                           b_desc, &beta, out.data, c_desc, out.data,
                           c_desc, &res.algo, ws.data(), ws_size, stream);
        };
        auto stats = body_timing
                         ? measure_op_body_indexed(dev, use_graph, cold_cache, warmup, repeat,
                                                   flush_bytes, flush_buf, graph_batch, launch_idx)
                         : measure_op(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                      flush_buf, [&]() { launch_idx(0); });
        med_us = stats.median_us;
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(desc);
    cublasLtDestroy(handle);
    return med_us;
}
#else
double measure_cublaslt_bf16(const DeviceContext&, const Tensor&,
                             const std::vector<const Weight*>&, Tensor&, bool, bool, bool, int,
                             int, int, std::size_t, std::uint64_t*) {
    throw std::runtime_error("ninfer_bench_linear was built without cuBLASLt support");
}
#endif

QType parse_qtype(const std::string& s) {
    if (s == "bf16" || s == "BF16") return QType::BF16;
    if (s == "q4" || s == "Q4") return QType::Q4_G64_FP16;
    if (s == "q5" || s == "Q5") return QType::Q5_G64_FP16;
    if (s == "q6" || s == "Q6") return QType::Q6_G64_FP16;
    if (s == "q8" || s == "Q8") return QType::Q8_G32_FP16;
    if (s == "fp8" || s == "FP8") return QType::FP8_E4M3FN_ROW_BF16;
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

int main(int argc, char** argv) {
    QType qtype             = QType::BF16;
    ActivationPolicy policy = ActivationPolicy::A16Only;
    std::int32_t n = 4096, k = 4096;
    std::vector<std::int32_t> tokens = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    bool use_graph    = true;
    bool cold_cache   = true;
    bool body_timing  = false;
    int graph_batch   = 1;
    bool prequantized = false;
    bool probe_gap    = false;
    std::string cand_kind = "topk";
    bool sweep_pool   = false;
    bool run_cublaslt = false;
    bool has_bias     = false;
    bool has_residual = false;
    int warmup        = 3;
    int repeat        = 15;
    std::size_t flush_mib = 256;
    std::string csv_out;
    std::string cand_csv_out;
    std::string desc_csv_out;
    std::string op_mode = "linear"; // linear | split | swiglu | candidates | quant | swiglu_to_packet
    std::vector<std::int32_t> segments;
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
        if (arg == "--qtype") qtype = parse_qtype(next());
        else if (arg == "--policy") policy = parse_policy(next());
        else if (arg == "--n") n = std::stoi(next());
        else if (arg == "--k") k = std::stoi(next());
        else if (arg == "--t" || arg == "--tokens") tokens = parse_tokens(next());
        else if (arg == "--graph") use_graph = (std::stoi(next()) != 0);
        else if (arg == "--cache") cold_cache = (next() != "warm");
        else if (arg == "--body-timing") body_timing = true;
        else if (arg == "--graph-batch") graph_batch = std::max(1, std::stoi(next()));
        else if (arg == "--prequantized") prequantized = true;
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
        else if (arg == "--topk") topk = std::stoi(next());
        else if (arg == "--token-domain") token_domain = std::stoi(next());
        else if (arg == "--clamp") clamp_limit = std::stof(next());
        else if (arg == "--packet-fanout") packet_fanout = std::stoi(next());
        else if (arg == "-h" || arg == "--help") {
            std::printf(
                "Usage: ninfer_bench_linear --qtype BF16|Q4|Q5|Q6|Q8|FP8|NVFP4|NVFP4_MUL|MXFP8|FP8_BLOCK_FP32\n"
                "  --policy a16|a8|a4 --n N --k K --tokens T1,T2,...\n"
                "  [--op linear|pair|split|swiglu|candidates|quant|swiglu_to_packet]\n"
                "  [--body-timing] [--graph-batch N] [--graph 0|1] [--cache cold|warm] [--sweep-pool] [--cublaslt]\n"
                "  [--bias] [--residual] [--warmup N] [--repeat N] [--flush-mib M] [--csv-out PATH]\n");
            return 0;
        }
    }

    DeviceContext dev(0);
    auto exec = dev.compute_view();
    if (!desc_csv_out.empty()) {
        const auto descs = common::tuning::dump_linear_pool_descriptors();
        std::ofstream df(desc_csv_out);
        df << "qtype,kernel_id,name,archetype,act_path,bm,bn,bk,k_warps,occ,warps,"
              "align_m,align_k,min_k,max_k,min_t,max_t,sk_cap,internal_tw,fixed_sk,"
              "fused_q,single_k,swiglu,swiglu_pkt\n";
        for (const auto& d : descs) {
            df << d.qtype_name << "," << d.kernel_id << "," << d.name << "," << d.archetype << ","
               << static_cast<int>(d.act_path) << "," << d.bm << "," << d.bn << "," << d.bk << ","
               << d.k_warps << "," << d.min_blocks << "," << d.warps_per_cta << ","
               << d.align_m << "," << d.align_k << "," << d.min_k << "," << d.max_k << ","
               << d.min_tokens << "," << d.max_tokens << "," << static_cast<int>(d.split_k_cap)
               << "," << (d.internal_tail_split_k ? 1 : 0) << "," << d.fixed_split_k << ","
               << (d.fused_quantize ? 1 : 0) << "," << (d.single_k_step ? 1 : 0) << ","
               << (d.supports_swiglu ? 1 : 0) << "," << (d.supports_swiglu_pkt ? 1 : 0) << "\n";
        }
        std::printf("Dumped %zu descriptors -> %s\n", descs.size(), desc_csv_out.c_str());
        return 0;
    }
    if (probe_gap) {
        const auto& chip = common::target_chip_profile(dev.device_id());
        const double gap = measure_graph_kernel_gap_us(dev, 256);
        std::printf("# GPU=%s SM=%d.%d SMs=%d ref=%s l2_MiB=%zu graph_kernel_gap_us=%.4f\n",
                    dev.properties().name.c_str(), dev.properties().compute_capability_major,
                    dev.properties().compute_capability_minor, dev.multiprocessor_count(),
                    chip.name, chip.l2_bytes >> 20, gap);
        return 0;
    }
    std::int32_t max_t = *std::max_element(tokens.begin(), tokens.end());
    std::int32_t min_t = *std::min_element(tokens.begin(), tokens.end());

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

    const auto& chip_prof = common::target_chip_profile(dev.device_id());
    std::vector<TestWeightBundle> extra_weights;
    std::vector<const Weight*> w_ring;
    w_ring.push_back(&wb.weight);
    if (cold_cache && body_timing && graph_batch > 1 && wb.dev_buf.size() > 0) {
        const std::size_t wb_bytes = wb.dev_buf.size();
        const std::size_t target_ring_bytes =
            static_cast<std::size_t>(static_cast<double>(chip_prof.l2_bytes) * 2.2);
        const std::size_t max_ring_bytes = 512ULL << 20;
        if (wb_bytes < target_ring_bytes && wb_bytes * 2ULL <= max_ring_bytes) {
            const std::size_t need = (target_ring_bytes + wb_bytes - 1) / wb_bytes;
            const std::size_t cap  = max_ring_bytes / wb_bytes;
            const std::size_t ring_len =
                std::min<std::size_t>({static_cast<std::size_t>(graph_batch), need, cap});
            extra_weights.reserve(ring_len > 1 ? ring_len - 1 : 0);
            for (std::size_t ri = 1; ri < ring_len; ++ri) {
                TestWeightBundle clone{};
                clone.dev_buf = DeviceBuffer(dev.device_id(), wb_bytes);
                CUDA_CHECK(cudaMemcpy(clone.dev_buf.data(), wb.dev_buf.data(), wb_bytes,
                                      cudaMemcpyDeviceToDevice));
                clone.weight = wb.weight;
                const auto base_old = reinterpret_cast<std::uintptr_t>(wb.dev_buf.data());
                const auto base_new = reinterpret_cast<std::uintptr_t>(clone.dev_buf.data());
                auto rebase = [&](const void* ptr) -> const void* {
                    if (!ptr) { return nullptr; }
                    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
                    if (addr >= base_old && addr < base_old + wb_bytes) {
                        return reinterpret_cast<const void*>(base_new + (addr - base_old));
                    }
                    return ptr;
                };
                clone.weight.payload = rebase(wb.weight.payload);
                clone.weight.qdata   = rebase(wb.weight.qdata);
                clone.weight.qhigh   = rebase(wb.weight.qhigh);
                clone.weight.scales  = rebase(wb.weight.scales);
                clone.model_weight_bytes = wb.model_weight_bytes;
                extra_weights.push_back(std::move(clone));
            }
            for (const auto& ew : extra_weights) { w_ring.push_back(&ew.weight); }
        }
    }

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(k) * max_t * 2ULL);
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(n) * max_t * 2ULL);
    DeviceBuffer d_bias(dev.device_id(), static_cast<std::size_t>(n) * 2ULL);
    fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x.data()),
                                            static_cast<std::size_t>(k) * max_t, 101ULL, -0.5F,
                                            0.5F);
    CUDA_CHECK(cudaMemset(d_out.data(), 0, d_out.size()));
    CUDA_CHECK(cudaMemset(d_bias.data(), 0, d_bias.size()));

    const std::size_t flush_bytes = cold_cache ? (flush_mib << 20) : 0;
    DeviceBuffer d_flush(dev.device_id(), std::max<std::size_t>(flush_bytes, 4096));
    if (cold_cache) { CUDA_CHECK(cudaMemset(d_flush.data(), 0x5a, d_flush.size())); }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto* flush_ptr = cold_cache ? reinterpret_cast<std::uint64_t*>(d_flush.data()) : nullptr;

    std::size_t ws_cap = linear_workspace_capacity_bytes(
        qtype, wb.weight.layout, n, k, policy, min_t, max_t, has_bias, has_residual);
    if (sweep_pool) {
        const std::size_t max_sweep_ws =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(max_t) * 8ULL * sizeof(float) +
            static_cast<std::size_t>(max_t) * static_cast<std::size_t>(k) * 2ULL + (16ULL << 20);
        ws_cap = std::max<std::size_t>(ws_cap, std::max<std::size_t>(512ULL << 20, max_sweep_ws));
    }
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_cap, 4096));
    WorkspaceArena ws(d_ws.span());

    wake_gpu_clocks(dev, flush_ptr, flush_bytes);

    std::ofstream csv;
    const HardwareRoofline hw_rf = detect_roofline(dev);
    const double tc_peak         = roofline_tc_tflops(hw_rf, qtype, policy);
    const bool has_roofline      = hw_rf.sustained_read_gbs > 0.0 && tc_peak > 0.0;
    auto roofline_text = [&](double value, const char* format) -> std::string {
        if (!has_roofline) { return "N/A"; }
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), format, value);
        return buffer;
    };

    if (!csv_out.empty()) {
        csv.open(csv_out);
        csv << "qtype,N,K,T,median_us,min_us,p95_us,eff_gbs,tflops,cublaslt_us,oracle_us,"
               "oracle_name,heur_name,heur_vs_oracle_pct,mem_floor_us,comp_floor_us,"
               "roofline_floor_us,roofline_pct,dram_read_pct,tc_peak_pct,regime,mono_ratio\n";
    }
    std::ofstream cand_csv;
    if (!cand_csv_out.empty()) {
        cand_csv.open(cand_csv_out);
        cand_csv << "qtype,N,K,T,kernel_id,name,archetype,act_path,bm,bn,bk,occ,warps,sk_mode,sk_splits,raster,est_us,actual_us,selected\n";
    }

    std::printf("# GPU=%s SM=%d.%d SMs=%d ref=%s read_GBs=%s tc_TF=%s qtype=%s N=%d K=%d graph=%d cache=%s body=%d batch=%d ring=%zu preq=%d\n",
                dev.properties().name.c_str(), dev.properties().compute_capability_major,
                dev.properties().compute_capability_minor, dev.multiprocessor_count(),
                hw_rf.name, roofline_text(hw_rf.sustained_read_gbs, "%.2f").c_str(),
                roofline_text(tc_peak, "%.2f").c_str(), qtype_name(qtype), n, k,
                use_graph ? 1 : 0, cold_cache ? "cold" : "warm", body_timing ? 1 : 0,
                graph_batch, w_ring.size(), prequantized ? 1 : 0);
    if (run_cublaslt && qtype == QType::BF16) {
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
        const std::size_t pws_cap = std::max<std::size_t>(
            std::max(ws_cap, pkt_plan.prepare_scratch_bytes) + 4096ULL, 64ULL << 20);
        DeviceBuffer d_pws(dev.device_id(), pws_cap);
        WorkspaceArena pws(d_pws.span());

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
            auto raw_st = measure_op(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                     flush_ptr, [&]() {
                                         for (int fi = 0; fi < packet_fanout; ++fi) {
                                             pws.reset();
                                             linear(x_t, weights[fi].weight, out_ts[fi], policy,
                                                    pws, exec, ep);
                                         }
                                     });
            auto pkt_st = measure_op(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                     flush_ptr, [&]() {
                                         ActivationPacket pkt{};
                                         pkt.opaque_storage = d_pkt.span();
                                         pws.reset();
                                         prepare_activation_packet(x_t, pkt_plan, pkt, pws, exec);
                                         for (int fi = 0; fi < packet_fanout; ++fi) {
                                             pws.reset();
                                             linear(pkt, weights[fi].weight, out_ts[fi], policy,
                                                    pws, exec, ep);
                                         }
                                     });
            std::printf("%-6d %11.3f %11.3f %8.3fx\n", t, raw_st.median_us, pkt_st.median_us,
                        raw_st.median_us / pkt_st.median_us);
        }
        return 0;
    }

    auto wake_gpu_p0 = [&]() {
        if (flush_bytes > 1024 * sizeof(uint4) && flush_ptr != nullptr) {
            const auto* vec_base   = reinterpret_cast<const uint4*>(flush_ptr) + 1024;
            auto* sink             = reinterpret_cast<uint4*>(flush_ptr);
            const std::size_t vecs = (flush_bytes / sizeof(uint4)) - 1024;
            const auto t0          = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count() < 200.0) {
                bench::l2_flush_read_kernel<<<1024, 256, 0, cuda_stream_of(exec)>>>(vec_base, vecs,
                                                                                    sink);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            }
        }
    };
    wake_gpu_p0();

    auto print_derived = [&](int t, const TimingStats& st) {
        std::printf("%-6d %10.3f %10.3f %10.3f\n", t, st.median_us, st.min_us, st.p95_us);
        if (csv.is_open()) {
            csv << qtype_name(qtype) << "," << n << "," << k << "," << t << "," << st.median_us
                << "," << st.min_us << "," << st.p95_us << ",,,,,," << op_mode << ",,,,,,,,\n";
        }
    };
    auto time_weighted = [&](auto&& launch) {
        auto indexed = [&](int b) {
            const auto idx = static_cast<std::size_t>(b) % w_ring.size();
            launch(*w_ring[idx], idx);
        };
        return body_timing
                   ? measure_op_body_indexed(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                             flush_ptr, graph_batch, indexed)
                   : measure_op(dev, use_graph, cold_cache, warmup, repeat, flush_bytes, flush_ptr,
                                [&] { indexed(0); });
    };

    if (op_mode == "pair") {
        // Two independent KDA gates with distinct input, weight and output storage.
        if (qtype != QType::BF16 || has_bias || has_residual) {
            throw std::invalid_argument("pair requires BF16 without epilogues");
        }
        DeviceBuffer x2(dev.device_id(), d_x.size()), y2(dev.device_id(), d_out.size());
        fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(x2.data()),
                                                x2.size() / 2, 397ULL, -0.5F, 0.5F);
        std::vector<TestWeightBundle> second;
        for (std::size_t i = 0; i < w_ring.size(); ++i) {
            second.push_back(make_test_weight(dev, qtype, n, k, 723ULL, 0.05F, false));
            prepare_weight(second.back());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int t : tokens) {
            Tensor a(d_x.span(), DType::BF16, {k, t}), b(x2.span(), DType::BF16, {k, t});
            Tensor u(d_out.span(), DType::BF16, {n, t}), v(y2.span(), DType::BF16, {n, t});
            const auto st = time_weighted([&](const Weight& first, std::size_t i) {
                ws.reset();
                linear(a, first, u, policy, ws, exec);
                ws.reset();
                linear(b, second[i].weight, v, policy, ws, exec);
            });
            print_derived(t, st);
        }
        return 0;
    }

    if (op_mode != "linear") {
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
        } else if (op_mode == "split") {
            if (segments.empty()) { segments = {n / 2, n - n / 2}; }
            derived_ws = linear_split_workspace_capacity_bytes(
                qtype, wb.weight.layout, segments, k, policy, min_t, max_t, has_bias);
        } else if (op_mode == "swiglu") {
            derived_ws = linear_swiglu_workspace_capacity_bytes(
                qtype, wb.weight.layout, n, k, policy, min_t, max_t, has_bias);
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
        WorkspaceArena dws(d_dws.span());
        DeviceBuffer d_keys(dev.device_id(),
                            static_cast<std::size_t>(std::max<std::int32_t>(topk, 2)) * max_t *
                                sizeof(std::int64_t));
        std::vector<DeviceBuffer> seg_bufs;
        if (op_mode == "split") {
            for (std::int32_t sr : segments) {
                seg_bufs.emplace_back(dev.device_id(), static_cast<std::size_t>(sr) * max_t * 2ULL);
            }
        }
        std::printf("# OP=%s qtype=%s N=%d K=%d bias=%d clamp=%.2f topk=%d\n", op_mode.c_str(),
                    qtype_name(qtype), n, k, has_bias ? 1 : 0, clamp_limit, topk);
        std::printf("%-6s %10s %10s %10s\n", "T", "median_us", "min_us", "p95_us");
        for (std::int32_t t : tokens) {
            Tensor x_t(d_x.span().subspan(0, static_cast<std::size_t>(k) * t * 2ULL), DType::BF16,
                       {k, t});
            const Tensor* bptr = has_bias ? &bias_t : nullptr;
            TimingStats st{};
            if (op_mode == "quant" || op_mode == "swiglu_to_packet") {
                auto launch = [&] {
                    ActivationPacket packet{};
                    packet.opaque_storage = packet_storage.span();
                    dws.reset();
                    if (op_mode == "quant") {
                        prepare_activation_packet(x_t, packet_plan, packet, dws, exec);
                    } else {
                        linear_swiglu_to_packet(x_t, wb.weight, packet_plan, packet, policy, dws,
                                                exec, bptr, clamp_limit);
                    }
                };
                st = body_timing
                         ? measure_op_body(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                           flush_ptr, launch, cold_cache ? 1 : graph_batch)
                         : measure_op(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                      flush_ptr, launch);
            } else if (op_mode == "split") {
                std::vector<SplitOutputSlice> slices;
                for (std::size_t si = 0; si < segments.size(); ++si) {
                    Tensor st_t(seg_bufs[si].span().subspan(
                                    0, static_cast<std::size_t>(segments[si]) * t * 2ULL),
                                DType::BF16, {segments[si], t});
                    slices.push_back(SplitOutputSlice{st_t, 0, segments[si]});
                }
                st = time_weighted([&](const Weight& weight, std::size_t) {
                    dws.reset();
                    linear_split(x_t, weight, slices, policy, dws, exec, bptr);
                });
            } else if (op_mode == "swiglu") {
                Tensor out_t(d_out.span().subspan(0, static_cast<std::size_t>(n / 2) * t * 2ULL),
                             DType::BF16, {n / 2, t});
                st = time_weighted([&](const Weight& weight, std::size_t) {
                    dws.reset();
                    linear_swiglu(x_t, weight, out_t, policy, dws, exec, bptr, clamp_limit);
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
                st = time_weighted([&](const Weight& weight, std::size_t) {
                    dws.reset();
                    linear_candidates(x_t, weight, keys_t, spec, policy, dws, exec, bptr);
                });
            }
            print_derived(t, st);
        }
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
        Tensor out_t(d_out.span().subspan(0, static_cast<std::size_t>(n) * t * 2ULL), DType::BF16,
                     {n, t});
        LinearEpilogue ep{};
        if (has_bias) { ep.bias = &bias_t; }
        if (has_residual) { ep.residual = &out_t; }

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
            CUDA_CHECK(cudaStreamSynchronize(ninfer::cuda_stream_of(exec)));
            preq_ptr = &preq_pkt;
        }

        auto run_timed = [&](int w_iters, int r_iters, auto&& fn_idx) -> TimingStats {
            if (body_timing) {
                return measure_op_body_indexed(dev, use_graph, cold_cache, w_iters, r_iters,
                                               flush_bytes, flush_ptr, graph_batch, fn_idx);
            }
            return measure_op(dev, use_graph, cold_cache, w_iters, r_iters, flush_bytes, flush_ptr,
                              [&]() { fn_idx(0); });
        };

        ws.reset();
        auto stats = run_timed(warmup, repeat, [&](int b) {
            const Weight& wb_i = *w_ring[static_cast<std::size_t>(b) % w_ring.size()];
            ws.reset();
            if (preq_ptr) {
                linear(*preq_ptr, wb_i, out_t, policy, ws, exec, ep);
            } else {
                linear(x_t, wb_i, out_t, policy, ws, exec, ep);
            }
        });

        double cublas_us = -1.0;
        if (run_cublaslt && qtype == QType::BF16 && !has_bias && !has_residual) {
            cublas_us = measure_cublaslt_bf16(dev, x_t, w_ring, out_t, use_graph, cold_cache,
                                              body_timing, graph_batch, warmup, repeat, flush_bytes,
                                              flush_ptr);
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
            int sm_c = 1;
            cudaDeviceGetAttribute(&sm_c, cudaDevAttrMultiProcessorCount, dev.device_id());
            const auto cands = common::tuning::inspect_linear_pool(
                qtype, wb.weight.layout, n, k, t, policy, has_bias, has_residual, prequantized);
            if (sweep_pool && !cands.empty()) { oracle_us = 1e30; }
            std::unique_ptr<DeviceBuffer> extra_ws_buf;
            for (const auto& c : cands) {
                if (c.selected_by_heuristic) { heur_name = fmt_cand_name(c.name, c.split_k); }

                struct PlanItem {
                    common::SplitKPlan sk;
                    bool is_heur;
                };
                std::vector<PlanItem> plans;
                plans.push_back({c.split_k, c.selected_by_heuristic});
                if (c.split_k.mode != common::SplitKMode::None) {
                    plans.push_back({common::SplitKPlan{}, false});
                }
                if (sweep_pool && c.split_k_cap != common::SplitKCapability::None &&
                    c.bm > 0 && c.bn > 0 && c.bk > 0) {
                    const int tm = (n + c.bm - 1) / c.bm;
                    const int tn = (t + c.bn - 1) / c.bn;
                    const int active_tiles = tm * tn;
                    const int k_tiles = k / c.bk;
                    if (active_tiles < sm_c && k_tiles >= 4) {
                        for (int sp : {2, 4, 8, 16}) {
                            if (k_tiles < sp * 2) { continue; }
                            if (active_tiles * sp > sm_c * 4) { continue; }
                            if (c.split_k.mode == common::SplitKMode::Uniform &&
                                c.split_k.splits == sp) {
                                continue;
                            }
                            plans.push_back({common::SplitKPlan{.mode = common::SplitKMode::Uniform, .splits = sp}, false});
                        }
                    }
                    const int wave_slots = sm_c * std::max(1, c.min_blocks);
                    const int tail_tiles = active_tiles % wave_slots;
                    if ((c.split_k_cap == common::SplitKCapability::Both ||
                         c.split_k_cap == common::SplitKCapability::TailWave) &&
                        active_tiles > wave_slots && tail_tiles > 0 &&
                        tail_tiles <= wave_slots / 2 && k_tiles >= 4 &&
                        c.split_k.mode != common::SplitKMode::TailWave) {
                        const int avail = std::min(8, k_tiles / 2);
                        const int s_ctas = std::min(wave_slots, tail_tiles * avail);
                        if (s_ctas > tail_tiles) {
                            plans.push_back({common::SplitKPlan{
                                .mode = common::SplitKMode::TailWave,
                                .splits = 1,
                                .full_tiles = active_tiles - tail_tiles,
                                .tail_tiles = tail_tiles,
                                .split_ctas = s_ctas}, false});
                        }
                    }
                }

                for (const auto& pi : plans) {
                    std::size_t need_ws = std::max<std::size_t>(ws_cap, c.workspace_bytes);
                    if (pi.sk.mode == common::SplitKMode::Uniform && pi.sk.splits > 1) {
                        const std::size_t pb_sz =
                            static_cast<std::size_t>(pi.sk.splits) * static_cast<std::size_t>(n) *
                            static_cast<std::size_t>(t) * 4ULL + (16ULL << 20);
                        need_ws = std::max(need_ws, pb_sz);
                    } else if (pi.sk.mode == common::SplitKMode::TailWave) {
                        const std::size_t pb_sz =
                            static_cast<std::size_t>(sm_c) *
                            static_cast<std::size_t>(std::max(1, c.bm)) *
                            static_cast<std::size_t>(std::max(1, c.bn)) * 4ULL + (16ULL << 20);
                        need_ws = std::max(need_ws, pb_sz);
                    }
                    WorkspaceArena* use_ws = &ws;
                    std::unique_ptr<WorkspaceArena> tmp_arena;
                    if (need_ws > d_ws.size()) {
                        if (!extra_ws_buf || extra_ws_buf->size() < need_ws) {
                            extra_ws_buf = std::make_unique<DeviceBuffer>(dev.device_id(), need_ws);
                        }
                        tmp_arena = std::make_unique<WorkspaceArena>(extra_ws_buf->span());
                        use_ws = tmp_arena.get();
                    }

                    std::string actual_us;
                    if (sweep_pool) {
                        const auto cs = run_timed(std::min(warmup, 2), std::min(repeat, 8), [&](int b) {
                            const Weight& wb_i = *w_ring[static_cast<std::size_t>(b) % w_ring.size()];
                            use_ws->reset();
                            common::tuning::launch_linear_pool_candidate(
                                c.kernel_id, pi.sk, c.raster, x_t, wb_i, out_t, policy, *use_ws,
                                exec, ep, preq_ptr);
                        });
                        actual_us = std::to_string(cs.median_us);
                        if (cs.median_us < oracle_us) {
                            oracle_us   = cs.median_us;
                            oracle_name = fmt_cand_name(c.name, pi.sk);
                        }
                    }
                    if (cand_csv.is_open()) {
                        cand_csv << qtype_name(qtype) << "," << n << "," << k << "," << t << ","
                                 << c.kernel_id << "," << c.name << "," << c.archetype
                                 << "," << static_cast<int>(c.act_path) << "," << c.bm << "," << c.bn
                                 << "," << c.bk << "," << c.min_blocks << "," << c.warps_per_cta << ","
                                 << static_cast<int>(pi.sk.mode) << "," << pi.sk.splits << ","
                                 << static_cast<int>(c.raster.order) << "," << c.est_us << ","
                                 << actual_us << "," << (pi.is_heur ? 1 : 0) << "\n";
                    }
                }
            }
        }

        const double bytes      = static_cast<double>(wb.model_weight_bytes) +
                                  static_cast<double>(k) * t * 2.0 +
                                  static_cast<double>(n) * t * 2.0;
        const double flops      = 2.0 * static_cast<double>(n) * k * t;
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

        if (run_cublaslt && qtype == QType::BF16) {
            char cub_buf[16] = "-";
            char vs_buf[16]  = "-";
            if (cublas_us > 0.0) {
                std::snprintf(cub_buf, sizeof(cub_buf), "%9.3f", cublas_us);
                std::snprintf(vs_buf, sizeof(vs_buf), "%6.1f%%", 100.0 * cublas_us / stats.median_us);
            }
            std::printf("%-5d %9.3f %9.3f %9.3f %8.1f %7.2f %8s %6s %-4s %6s %6.1f%% %9s %7s  %s / %s\n",
                        t, stats.median_us, stats.min_us, stats.p95_us, gbs, tflops,
                        roofline_text(rf_fl_us, "%.2f").c_str(), roofline_text(rf_pct, "%.1f%%").c_str(),
                        regime, mono_buf, ratio, cub_buf, vs_buf, heur_name.c_str(), oracle_name.c_str());
        } else {
            std::printf("%-5d %9.3f %9.3f %9.3f %8.1f %7.2f %8s %6s %-4s %6s %6.1f%%  %s / %s\n",
                        t, stats.median_us, stats.min_us, stats.p95_us, gbs, tflops,
                        roofline_text(rf_fl_us, "%.2f").c_str(), roofline_text(rf_pct, "%.1f%%").c_str(),
                        regime, mono_buf, ratio, heur_name.c_str(), oracle_name.c_str());
        }
        if (csv.is_open()) {
            csv << qtype_name(qtype) << "," << n << "," << k << "," << t << "," << stats.median_us
                << "," << stats.min_us << "," << stats.p95_us << "," << gbs << "," << tflops << ","
                << cublas_us << "," << oracle_us << "," << oracle_name << "," << heur_name << ","
                << ratio << "," << roofline_text(mem_fl_us, "%g") << ","
                << roofline_text(comp_fl_us, "%g") << "," << roofline_text(rf_fl_us, "%g") << ","
                << roofline_text(rf_pct, "%g") << "," << roofline_text(dram_pct, "%g") << ","
                << roofline_text(tc_pct, "%g") << "," << regime << "," << mono_ratio
                << "\n";
        }
    }
    if (rf_pct_count > 0) {
        std::printf("# SUMMARY avg_RF=%s mono_violations=%d worst_mono=%.3fx\n",
                    roofline_text(rf_pct_sum / rf_pct_count, "%.1f%%").c_str(), mono_violations, worst_mono);
    }
    return 0;
}
