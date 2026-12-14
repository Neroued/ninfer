#pragma once

#include "../workload_builder.cuh"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace ninfer::ops::bench_attn {

inline void run_qsa_suite(DeviceContext& dev, const bench::HardwareRoofline& hw,
                          const BenchConfig& cfg, std::uint64_t* flush_ptr,
                          std::size_t flush_bytes, std::vector<BenchRecord>& /*records*/) {
    ExecutionView exec   = dev.execution_view();
    cudaStream_t stream  = cuda_stream_of(exec);
    const int sms        = dev.multiprocessor_count();
    const bool use_graph = (cfg.graph != "0");

    auto align256 = [](std::size_t x) { return ((x + 255U) / 256U) * 256U; };

    std::printf(
        "\n=== M5 Unified sparse_block_indexer Roofline (GPU=%s, BW=%.1f GB/s, TC=%.1f TF) ===\n",
        hw.name, hw.dram_spec_gbs, hw.bf16_f32_tflops);
    std::printf("%-36s | %8s %8s %7s %6s %6s %6s  %-6s\n", "Case", "med_us", "BW_GB/s", "TFLOPS",
                "%BW", "%COMP", "%ROOF", "BOUND");

    enum class Layout { Uniform, Skew, Padded, Ragged, Capacity };
    struct IdxCase {
        const char* name;
        int HI;
        bool weighted;
        bool is_fp8;
        int B;
        int T;
        int L;
        Layout layout = Layout::Uniform;
    };

    const IdxCase idx_cases[] = {
        {"QSA_Idx_H4_BF16  B=1  T=1    L=2K", 4, false, false, 1, 1, 2048},
        {"QSA_Idx_H4_BF16  B=1  T=1    L=16K", 4, false, false, 1, 1, 16384},
        {"QSA_Idx_H4_BF16  B=1  T=1    L=64K", 4, false, false, 1, 1, 65536},
        {"QSA_Idx_H4_BF16  B=1  T=1    L=256K", 4, false, false, 1, 1, 262144},
        {"QSA_Idx_H4_BF16  B=16 T=1    L=64K", 4, false, false, 16, 1, 65536},
        {"QSA_Idx_H4_BF16  B=1  T=8    L=64K", 4, false, false, 1, 8, 65536},
        {"QSA_Idx_H4_BF16  B=1  T=512  L=64K", 4, false, false, 1, 512, 65536},
        {"QSA_Idx_H4_BF16  B=1  T=512  L=256K", 4, false, false, 1, 512, 262144},
        {"QSA_Idx_H4_BF16  B=1  T=2048 L=256K", 4, false, false, 1, 2048, 262144},
        {"QSA_Idx_H4_BF16  B=1  T=1    L=1M", 4, false, false, 1, 1, 1048576},
        {"QSA_Idx_H4_BF16  B=1  T=512  L=1M", 4, false, false, 1, 512, 1048576},
        {"QSA_Idx_H4_BF16  B=1  T=2048 L=1M", 4, false, false, 1, 2048, 1048576},
        {"KPool_H32_BF16   B=1  T=1    L=16K", 32, true, false, 1, 1, 16384},
        {"KPool_H32_BF16   B=1  T=1    L=64K", 32, true, false, 1, 1, 65536},
        {"KPool_H32_FP8    B=1  T=1    L=16K", 32, true, true, 1, 1, 16384},
        {"KPool_H32_FP8    B=1  T=1    L=64K", 32, true, true, 1, 1, 65536},
        {"KPool_H32_FP8    B=8  T=1    L=64K", 32, true, true, 8, 1, 65536},
        {"QSA_Idx_H4_BF16  B=1  T=4096 L=256K", 4, false, false, 1, 4096, 262144},
        {"QSA_Idx_H4_BF16  B=1  T=4096 L=1M", 4, false, false, 1, 4096, 1048576},
        {"QSA_Idx_H4_BF16  B=64 T=1    L=64K", 4, false, false, 64, 1, 65536},
        {"QSA_Idx_H4_BF16  B=128 T=1   L=64K", 4, false, false, 128, 1, 65536},
        {"QSA_Idx_H4_BF16  B=256 T=1   L=64K", 4, false, false, 256, 1, 65536},
        {"QSA_Idx_H4_BF16  B=8  T=1    L=1M", 4, false, false, 8, 1, 1048576},
        {"KPool_H32_BF16   B=1  T=1    L=256K", 32, true, false, 1, 1, 262144},
        {"KPool_H32_BF16   B=1  T=1    L=1M", 32, true, false, 1, 1, 1048576},
        {"KPool_H32_BF16   B=1  T=512  L=256K", 32, true, false, 1, 512, 262144},
        {"KPool_H32_FP8    B=64 T=1    L=64K", 32, true, true, 64, 1, 65536},
        {"KPool_H32_FP8    B=1  T=1    L=256K", 32, true, true, 1, 1, 262144},
        {"KPool_H32_FP8    B=1  T=1    L=1M", 32, true, true, 1, 1, 1048576},
        {"KPool_H32_FP8    B=1  T=8    L=64K", 32, true, true, 1, 8, 65536},
        {"KPool_H32_FP8    B=1  T=512  L=256K", 32, true, true, 1, 512, 262144},
        {"KPool_H32_FP8    B=1  T=2048 L=256K", 32, true, true, 1, 2048, 262144},
        {"QSA   1x256K + 15x1K", 4, false, false, 16, 1, 262144, Layout::Skew},
        {"FP8   1x256K + 15x1K", 32, true, true, 16, 1, 262144, Layout::Skew},
        {"QSA   1x256K + 63x512", 4, false, false, 64, 1, 262144, Layout::Skew},
        {"FP8   1x256K + 63x512", 32, true, true, 64, 1, 262144, Layout::Skew},
        {"QSA   16x64K + 240 padded", 4, false, false, 256, 1, 65536, Layout::Padded},
        {"FP8   16x64K + 240 padded", 32, true, true, 256, 1, 65536, Layout::Padded},
        {"QSA   P32K+1024 + 15xD4K", 4, false, false, 16, 1024, 33792, Layout::Ragged},
        {"FP8   P32K+1024 + 15xD4K", 32, true, true, 16, 1024, 33792, Layout::Ragged},
        {"QSA", 4, false, false, 1, 1, 262144, Layout::Capacity},
        {"QSA", 4, false, false, 1, 512, 262144, Layout::Capacity},
        {"QSA", 4, false, false, 1, 4096, 262144, Layout::Capacity},
    };

    for (const auto& c : idx_cases) {
        SparseBlockIndexerGeometry g{128, c.HI, 4, 512, c.weighted};
        const std::uint32_t C_blks = static_cast<std::uint32_t>(c.L / 4);
        const std::uint32_t max_pg = c.layout==Layout::Capacity ? 16386 : (C_blks + 15U) / 16U;
        const std::size_t k_rb     = c.is_fp8 ? 128U : 256U;
        const std::size_t k_b      = align256(16U * k_rb);
        const std::size_t s_b      = c.is_fp8 ? align256(16U) : 0U;
        const std::size_t pb       = k_b + s_b;
        const std::uint32_t tot_pg = static_cast<std::uint32_t>(c.B) * max_pg;
        if (!fits_vram(static_cast<std::size_t>(tot_pg) * pb + (256ULL << 20))) { continue; }

        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot_pg) * pb);
        {
            const std::size_t n_u32 = std::min<std::size_t>(arena.span().bytes / 4U, 1024U * 1024U);
            std::vector<std::uint32_t> pat(n_u32);
            std::uint64_t s = 0x9e3779b97f4a7c15ULL;
            for (std::size_t i = 0; i < n_u32; ++i) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                pat[i] = c.is_fp8 ? static_cast<std::uint32_t>(0x30303030U | (s & 0x0f0f0f0fU))
                                  : static_cast<std::uint32_t>(0x3e003e00U | (s & 0x817f817fU));
            }
            for (std::size_t off = 0; off < arena.span().bytes; off += pat.size() * 4U) {
                const std::size_t chunk = std::min(pat.size() * 4U, arena.span().bytes - off);
                CUDA_CHECK(cudaMemcpy(reinterpret_cast<std::uint8_t*>(arena.data()) + off,
                                      pat.data(), chunk, cudaMemcpyHostToDevice));
            }
        }
        std::vector<std::int32_t> h_pt(tot_pg);
        for (std::uint32_t i = 0; i < tot_pg; ++i) {
            h_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * pb) >> 8);
        }
        DeviceBuffer pt_b(dev.device_id(), tot_pg * 4);
        CUDA_CHECK(cudaMemcpy(pt_b.data(), h_pt.data(), pt_b.span().bytes, cudaMemcpyHostToDevice));

        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_b.span(), DType::I32, {static_cast<std::int32_t>(max_pg), c.B});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = max_pg;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = c.is_fp8 ? 2 : 1;
        tr.planes[0]         = {0, 0, c.is_fp8 ? DType::FP8_E4M3FN : DType::BF16,
                                c.is_fp8 ? context::KvQuantFormat::Fp8Group128Ue8m0
                                         : context::KvQuantFormat::None,
                                128, 1, 1};
        if (c.is_fp8) {
            tr.planes[1] = {k_b, 0, DType::U8, context::KvQuantFormat::Fp8Group128Ue8m0, 1, 1, 1};
        }

        const bool ragged = c.layout == Layout::Ragged;
        const int Q       = ragged ? c.T + c.B - 1 : c.B * c.T;
        const int columns = ragged ? Q : c.T, batches = ragged ? 1 : c.B;
        DeviceBuffer q_b(dev.device_id(), static_cast<std::size_t>(Q) * c.HI * 128 * 2);
        CUDA_CHECK(cudaMemset(q_b.data(), 0x3c, q_b.span().bytes));
        DeviceBuffer w_b(dev.device_id(), c.weighted ? static_cast<std::size_t>(Q) * c.HI * 4 : 4);
        if (c.weighted) { CUDA_CHECK(cudaMemset(w_b.data(), 0x3f, w_b.span().bytes)); }
        std::vector<std::int32_t> h_pos(Q, c.L - 1), h_trow(c.B);
        for (int b = 0; b < c.B; ++b) { h_trow[b] = b; }
        std::vector<int> meta(c.B + 1);
        if (c.layout == Layout::Skew)
            std::fill(h_pos.begin() + 1, h_pos.end(), c.B == 16 ? 1023 : 511);
        if (c.layout == Layout::Padded) {
            for (int i = 0; i < c.B; ++i) meta[i] = i % 16 == 3;
        }
        if (ragged) {
            std::iota(h_pos.begin(), h_pos.begin() + c.T, 32768);
            std::fill(h_pos.begin() + c.T, h_pos.end(), 4095);
            std::iota(meta.begin() + 1, meta.end(), c.T);
        }
        DeviceBuffer extra(dev.device_id(), meta.size() * 4);
        CUDA_CHECK(
            cudaMemcpy(extra.data(), meta.data(), extra.span().bytes, cudaMemcpyHostToDevice));
        DeviceBuffer pos_b(dev.device_id(), Q * 4), tr_b(dev.device_id(), c.B * 4),
            ids_b(dev.device_id(), static_cast<std::size_t>(Q) * 512 * 4),
            cnt_b(dev.device_id(), Q * 4);
        CUDA_CHECK(
            cudaMemcpy(pos_b.data(), h_pos.data(), pos_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(tr_b.data(), h_trow.data(), tr_b.span().bytes, cudaMemcpyHostToDevice));

        const std::size_t ws_bytes =
            ragged ? sparse_block_indexer_ragged_workspace_capacity_bytes(g, 1, Q, 1, c.B, sms)
                   : sparse_block_indexer_workspace_capacity_bytes(g, c.B, 1, c.T, sms);
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, columns, batches}),
                                 Tensor(cnt_b.span(), DType::I32, {columns, batches})};
        Tensor q_t(q_b.span(), DType::BF16, {128, c.HI, columns, batches});
        Tensor w_t =
            c.weighted ? Tensor(w_b.span(), DType::FP32, {c.HI, columns, batches}) : Tensor{};
        Tensor pos_t(pos_b.span(), DType::I32, {columns, batches});
        Tensor tr_t(tr_b.span(), DType::I32, {c.B});
        auto run = [&]() {
            if (ragged) {
                RaggedBatchView batch{};
                batch.positions    = pos_t;
                batch.cu_seqlens   = Tensor(extra.span(), DType::I32, {c.B + 1});
                batch.table_rows   = tr_t;
                batch.total_tokens = Q;
                batch.num_seqs     = c.B;
                batch.max_seqlen   = c.T;
                sparse_block_indexer(q_t, w_t, tr, 0, batch, g, ws, sel, exec);
            } else {
                auto valid =
                    c.layout == Layout::Padded ? Tensor(extra.span(), DType::I32, {c.B}) : Tensor{};
                sparse_block_indexer(q_t, w_t, tr, 0, pos_t, valid, tr_t, g, ws, sel, exec);
            }
        };
        if (c.layout == Layout::Capacity) {
            // Reuse the same large graph at all lengths. Pair with fresh tight
            // captures on the same storage, alternating execution order.
            struct Capture {
                cudaGraphExec_t graph{};
                cudaEvent_t begin{}, end{};
                std::size_t nodes{};

                void destroy() {
                    CUDA_CHECK(cudaGraphExecDestroy(graph));
                    CUDA_CHECK(cudaEventDestroy(begin));
                    CUDA_CHECK(cudaEventDestroy(end));
                }
            };

            auto capture = [&](int pages) {
                tr.page_table        = Tensor(pt_b.span(), DType::I32, {pages, 1});
                tr.max_pages_per_seq = pages;
                Capture x;
                CUDA_CHECK(cudaEventCreate(&x.begin));
                CUDA_CHECK(cudaEventCreate(&x.end));
                cudaGraph_t graph{};
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                CUDA_CHECK(cudaEventRecordWithFlags(x.begin, stream, cudaEventRecordExternal));
                run();
                CUDA_CHECK(cudaEventRecordWithFlags(x.end, stream, cudaEventRecordExternal));
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &x.nodes));
                x.nodes -= 2;
                CUDA_CHECK(cudaGraphInstantiate(&x.graph, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                return x;
            };
            auto sample = [&](const Capture& x) {
                if (cfg.cold_cache) {
                    constexpr int sink_size = 1024;
                    auto* ptr               = reinterpret_cast<uint4*>(flush_ptr);
                    bench::l2_flush_read_kernel<<<1024, 256, 0, stream>>>(
                        ptr + sink_size, flush_bytes / sizeof(uint4) - sink_size, ptr);
                }
                CUDA_CHECK(cudaGraphLaunch(x.graph, stream));
                CUDA_CHECK(cudaEventSynchronize(x.end));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, x.begin, x.end));
                return ms * 1e3;
            };
            auto large = capture(16386);
            for (int length : {2048, 16384, 32768, 65536, 262144}) {
                std::fill(h_pos.begin(), h_pos.end(), length - 1);
                CUDA_CHECK(cudaMemcpy(pos_b.data(), h_pos.data(), pos_b.span().bytes,
                                      cudaMemcpyHostToDevice));
                auto tight = capture(length / 64);
                std::vector<double> times[2];
                for (int j = -std::max(3, cfg.warmup); j < cfg.repeat; ++j) {
                    for (int side : {j & 1, 1 - (j & 1)}) {
                        auto us = sample(side ? large : tight);
                        if (j >= 0) times[side].push_back(us);
                    }
                }
                for (auto& row : times) std::sort(row.begin(), row.end());
                double small = times[0][cfg.repeat / 2], big = times[1][cfg.repeat / 2];
                std::printf("capacity %s T=%4d L=%3dK  tight=%8.2f us  16386=%8.2f us  "
                            "delta=%+.2f%%  launches=%zu/%zu  workspace=%zu\n",
                            c.name, c.T, length / 1024, small, big, 100 * (big / small - 1),
                            tight.nodes, large.nodes, ws_bytes);
                tight.destroy();
            }
            large.destroy();
            continue;
        }
        const int gbatch = cfg.cold_cache ? 1 : 4;
        auto stats       = ops::bench::measure_op_body(dev, use_graph, cfg.cold_cache, cfg.warmup,
                                                       cfg.repeat, flush_bytes, flush_ptr, run, gbatch);
        if (c.layout != Layout::Uniform) {
            std::printf("%-36s | %8.2f us\n", c.name, stats.median_us);
            continue;
        }
        // True unique cold bytes touched (keys + queries + output ids)
        const double unique_bytes =
            (c.L <= 2048) ? static_cast<double>(Q) * 512.0 * 4.0
                          : static_cast<double>(c.B) * static_cast<double>(C_blks) *
                                    static_cast<double>(c.is_fp8 ? 129 : 256) +
                                static_cast<double>(Q) *
                                    (static_cast<double>(c.HI) * 128.0 * 2.0 + 512.0 * 4.0);
        const double flops = (c.L <= 2048)
                                 ? 0.0
                                 : static_cast<double>(Q) * static_cast<double>(c.HI) *
                                       static_cast<double>(C_blks) * 128.0 * 2.0;
        const double sec   = stats.median_us * 1e-6;
        const double bw    = (unique_bytes / sec) / 1e9;
        const double tf    = (flops / sec) / 1e12;
        const double pbw   = 100.0 * bw / hw.dram_spec_gbs;
        const double pcmp  = (hw.bf16_f32_tflops > 0.0) ? (100.0 * tf / hw.bf16_f32_tflops) : 0.0;
        const double roof  = std::max(pbw, pcmp);
        const char* bnd    = (unique_bytes / (hw.dram_spec_gbs * 1e9) < 3e-6 &&
                              flops / (hw.bf16_f32_tflops * 1e12) < 3e-6)
                                 ? "LAUNCH"
                                 : (pcmp > pbw ? "COMP" : "MEM");
        std::printf("%-36s | %8.2f %8.1f %7.2f %5.1f%% %5.1f%% %5.1f%%  %-6s\n", c.name,
                    stats.median_us, bw, tf, pbw, pcmp, roof, bnd);
    }

    // 2. qsa_sparse_gqa full sweep (decode, verify, prefill T=512/2048, L=64K/256K, shared/random)
    std::printf(
        "\n=== M5 qsa_sparse_gqa Roofline (K<=512 blks, GPU=%s, BW=%.1f GB/s, TC=%.1f TF) ===\n",
        hw.name, hw.dram_spec_gbs, hw.bf16_f32_tflops);
    std::printf("%-48s | %8s %8s %7s %6s %6s %6s  %-6s\n", "Case", "med_us", "BW_GB/s", "TFLOPS",
                "%BW", "%COMP", "%ROOF", "BOUND");

    struct GqaCase {
        std::string name;
        int Hq;
        int Hkv;
        int B;
        int T;
        int L;
        int codec_id; // 0=BF16F16, 1=FP8, 2=NVFP4, 3=K8V4, 4=BF16BF16, 5=INT8
        bool random_sel;
        int full_rows = 0; // Decode skew, zero means uniform.
        int short_blocks = 0;
        std::vector<int> lengths{};
    };
    std::vector<GqaCase> gqa_cases = {
        // Decode & Verify (Qwen4-35B G=8 & Qwen4-27B G=6, realistic L=64K shuffled pages)
        {"Q4-35B G=8  BF16F16 B=1  T=1    L=64K  shared", 16, 2,  1,    1,  65536, 0, false},
        {"Q4-35B G=8  FP8G128 B=1  T=1    L=64K  shared", 16, 2,  1,    1,  65536, 1, false},
        {"Q4-35B G=8  NVFP4   B=1  T=1    L=64K  shared", 16, 2,  1,    1,  65536, 2, false},
        {"Q4-35B G=8  K8V4    B=1  T=1    L=64K  shared", 16, 2,  1,    1,  65536, 3, false},
        {"Q4-35B G=8  FP8G128 B=16 T=1    L=64K  shared", 16, 2, 16,    1,  65536, 1, false},
        {"Q4-35B G=8  K8V4    B=16 T=1    L=64K  shared", 16, 2, 16,    1,  65536, 3, false},
        {"Q4-35B G=8  FP8G128 B=1  T=8    L=64K  shared", 16, 2,  1,    8,  65536, 1, false},
        // Prefill Q4-35B G=8 (L=64K & L=256K, T=512 & T=2048, shared & random)
        {"Q4-35B G=8  FP8G128 B=1  T=512  L=64K  shared", 16, 2,  1,  512,  65536, 1, false},
        {"Q4-35B G=8  K8V4    B=1  T=512  L=64K  shared", 16, 2,  1,  512,  65536, 3, false},
        {"Q4-35B G=8  FP8G128 B=1  T=512  L=256K shared", 16, 2,  1,  512, 262144, 1, false},
        {"Q4-35B G=8  FP8G128 B=1  T=512  L=256K random", 16, 2,  1,  512, 262144, 1,  true},
        {"Q4-35B G=8  FP8G128 B=1  T=2048 L=256K shared", 16, 2,  1, 2048, 262144, 1, false},
        {"Q4-35B G=8  FP8G128 B=1  T=2048 L=256K random", 16, 2,  1, 2048, 262144, 1,  true},
        {"Q4-35B G=8  K8V4    B=1  T=2048 L=256K shared", 16, 2,  1, 2048, 262144, 3, false},
        // Q4-27B G=6 (decode + long-context prefill)
        {"Q4-27B G=6  FP8G128 B=1  T=1    L=64K  shared", 24, 4,  1,    1,  65536, 1, false},
        {"Q4-27B G=6  K8V4    B=1  T=1    L=64K  shared", 24, 4,  1,    1,  65536, 3, false},
        {"Q4-27B G=6  FP8G128 B=1  T=512  L=64K  shared", 24, 4,  1,  512,  65536, 1, false},
        {"Q4-27B G=6  FP8G128 B=1  T=2048 L=256K shared", 24, 4,  1, 2048, 262144, 1, false},
        // V1-Ref G=12 (1:1 match with v1 ninfer_qsa_bench across L=64K/256K, T=1/8/512/2048, shared/random)
        {"V1-Ref G=12 FP8G128 B=16 T=1    L=64K  shared", 24, 2, 16,    1,  65536, 1, false},
        {"V1-Ref G=12 K8V4    B=16 T=1    L=64K  shared", 24, 2, 16,    1,  65536, 3, false},
        {"V1-Ref G=12 FP8G128 B=1  T=8    L=64K  shared", 24, 2,  1,    8,  65536, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=64K  shared", 24, 2,  1,  512,  65536, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=64K  random", 24, 2,  1,  512,  65536, 1,  true},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=64K  shared", 24, 2,  1,  512,  65536, 3, false},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=64K  random", 24, 2,  1,  512,  65536, 3,  true},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=256K shared", 24, 2,  1,  512, 262144, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=256K random", 24, 2,  1,  512, 262144, 1,  true},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=256K shared", 24, 2,  1,  512, 262144, 3, false},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=256K random", 24, 2,  1,  512, 262144, 3,  true},
        {"V1-Ref G=12 FP8G128 B=1  T=2048 L=256K shared", 24, 2,  1, 2048, 262144, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=2048 L=256K random", 24, 2,  1, 2048, 262144, 1,  true},
        {"V1-Ref G=12 K8V4    B=1  T=2048 L=256K shared", 24, 2,  1, 2048, 262144, 3, false},
        {"V1-Ref G=12 K8V4    B=1  T=2048 L=256K random", 24, 2,  1, 2048, 262144, 3,  true},
        {"V1-Ref G=12 FP8G128 B=1  T=1    L=1M   shared", 24, 2,  1,    1, 1048576, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=1M   shared", 24, 2,  1,  512, 1048576, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=512  L=1M   random", 24, 2,  1,  512, 1048576, 1,  true},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=1M   shared", 24, 2,  1,  512, 1048576, 3, false},
        {"V1-Ref G=12 K8V4    B=1  T=512  L=1M   random", 24, 2,  1,  512, 1048576, 3,  true},
        {"V1-Ref G=12 FP8G128 B=1  T=2048 L=1M   shared", 24, 2,  1, 2048, 1048576, 1, false},
        {"V1-Ref G=12 FP8G128 B=1  T=2048 L=1M   random", 24, 2,  1, 2048, 1048576, 1,  true},
        {"Q4-35B G=8  FP8G128 B=64 T=1    L=64K  shared", 16, 2, 64,    1,   65536, 1, false},
        {"Q4-35B G=8  FP8G128 B=128 T=1   L=64K  shared", 16, 2,128,    1,   65536, 1, false},
        {"Q4-35B G=8  FP8G128 B=256 T=1   L=64K  shared", 16, 2,256,    1,   65536, 1, false},
        {"Q4-35B G=8  K8V4    B=64 T=1    L=64K  shared", 16, 2, 64,    1,   65536, 3, false},
        {"Q4-35B G=8  BF16F16 B=1  T=512  L=64K  shared", 16, 2,  1,  512,   65536, 0, false},
        {"Q4-35B G=8  NVFP4   B=1  T=512  L=64K  shared", 16, 2,  1,  512,   65536, 2, false},
        {"Q4-35B G=8  FP8G128 B=1  T=4096 L=256K shared", 16, 2,  1, 4096,  262144, 1, false},
        {"Q4-35B G=8  FP8G128 B=1  T=4096 L=256K random", 16, 2,  1, 4096,  262144, 1,  true},
        {"Q4-35B G=8  FP8G128 B=1  T=1    L=1M   shared", 16, 2,  1,    1, 1048576, 1, false},
        {"Q4-35B G=8  FP8G128 B=1  T=2048 L=1M   shared", 16, 2,  1, 2048, 1048576, 1, false},
        {"Q4-27B G=6  FP8G128 B=64 T=1    L=64K  shared", 24, 4, 64,    1,   65536, 1, false},
        {"Q4-27B G=6  FP8G128 B=1  T=1    L=1M   shared", 24, 4,  1,    1, 1048576, 1, false},
        {"Q4-27B G=6  FP8G128 B=1  T=2048 L=1M   shared", 24, 4,  1, 2048, 1048576, 1, false},
        {"Q4-27B G=6  FP8G128 B=1  T=4096 L=256K shared", 24, 4,  1, 4096,  262144, 1, false},
        {"Q4-35B FP8 B=16  2 full + 14 short", 16, 2, 16, 1, 65536, 1, false, 2, 16},
        {"Q4-35B FP8 B=16  2 full + 14 padded", 16, 2, 16, 1, 65536, 1, false, 2},
        {"Q4-35B FP8 B=256 16 full + 240 short", 16, 2, 256, 1, 65536, 1, false, 16, 16},
        {"Q4-35B FP8 B=256 16 full + 240 padded", 16, 2, 256, 1, 65536, 1, false, 16},
        {"Q4-35B FP8 T=64 L=128 shared", 16, 2, 1, 64, 128, 1, false},
        {"Q4-35B FP8 ragged 1024 + 15 decode L=64K", 16, 2, 16, 1024, 65536, 1, false,
         0, 0, {1024, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
    };
    const char* codecs[] = {"BF16F16", "FP8", "NVFP4", "K8V4", "BF16BF16", "INT8"};
    for (int ratio : {2, 4, 6, 8, 12}) {
        for (int id = 0; id < 6; ++id) {
            gqa_cases.push_back({"Ragged mixed G=" + std::to_string(ratio) + " " + codecs[id] +
                                     " L=64K",
                                 ratio * 2, 2, 8, 261, 65536, id, false, 0, 0,
                                 {257, 5, 259, 1, 261, 3, 247, 1}});
        }
    }

    for (const auto& c : gqa_cases) {
        AttentionHeadGeometry g{256, c.Hq, c.Hkv};
        AttentionKvFormat fmt{};
        fmt.block_tokens        = 64;
        fmt.v_unquantized_dtype = DType::FP16;
        double kv_bytes_per_tok = 0.0;
        if (c.codec_id == 5) {
            fmt.k_quant = fmt.v_quant = context::KvQuantFormat::Int8Group64F16;
            kv_bytes_per_tok = 2.0 * c.Hkv * (256 + 8);
        } else if (c.codec_id == 0 || c.codec_id == 4) {
            if (c.codec_id == 4) { fmt.v_unquantized_dtype = DType::BF16; }
            fmt.k_quant = fmt.v_quant = context::KvQuantFormat::None;
            kv_bytes_per_tok          = 2.0 * c.Hkv * 256 * 2;
        } else if (c.codec_id == 1) {
            fmt.k_quant = fmt.v_quant = context::KvQuantFormat::Fp8Group128Ue8m0;
            kv_bytes_per_tok          = 2.0 * c.Hkv * (256 + 2);
        } else if (c.codec_id == 2) {
            fmt.k_quant = fmt.v_quant = context::KvQuantFormat::Nvfp4Group16Ue4m3;
            kv_bytes_per_tok          = 2.0 * c.Hkv * (128 + 16);
        } else {
            fmt.k_quant      = context::KvQuantFormat::Fp8Group128Ue8m0;
            fmt.v_quant      = context::KvQuantFormat::Nvfp4Group16Ue4m3;
            kv_bytes_per_tok = c.Hkv * (256 + 2 + 128 + 16);
        }

        const int L = c.L;
        auto drb    = [](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::None) return 512U;
            if (q == context::KvQuantFormat::Int8Group64F16) return 256U;
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) return 256U;
            return 128U;
        };
        auto srb = [](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) return 2U;
            if (q == context::KvQuantFormat::Int8Group64F16) return 8U;
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) return 16U;
            return 0U;
        };
        const std::size_t kb  = align256(static_cast<std::size_t>(c.Hkv) * 64U * drb(fmt.k_quant));
        const std::size_t vb  = align256(static_cast<std::size_t>(c.Hkv) * 64U * drb(fmt.v_quant));
        const std::size_t ksb = align256(static_cast<std::size_t>(c.Hkv) * 64U * srb(fmt.k_quant));
        const std::size_t vsb = align256(static_cast<std::size_t>(c.Hkv) * 64U * srb(fmt.v_quant));
        const bool has_sc     = (fmt.k_quant != context::KvQuantFormat::None);
        const std::size_t pb  = kb + vb + (has_sc ? (ksb + vsb) : 0U);
        const std::uint32_t max_pg = static_cast<std::uint32_t>((L + 63) / 64);
        const std::uint32_t tot_pg = static_cast<std::uint32_t>(c.B) * max_pg;
        if (!fits_vram(static_cast<std::size_t>(tot_pg) * pb + (256ULL << 20))) {
            throw std::runtime_error("Insufficient VRAM for " + c.name);
        }

        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot_pg) * pb);
        if (!has_sc) {
            CUDA_CHECK(cudaMemset(arena.data(), 0x3c, arena.span().bytes));
        } else {
            // Initialize one template page with realistic normal scales (0x7f=1.0 UE8M0, 0x38=1.0 E4M3)
            // and fill arena in 4 MiB chunks to avoid huge host allocations at B=16 L=64K / B=1 L=256K.
            const std::uint8_t k_sc_byte =
                (fmt.k_quant == context::KvQuantFormat::Fp8Group128Ue8m0) ? 0x7fU : 0x38U;
            const std::uint8_t v_sc_byte =
                (fmt.v_quant == context::KvQuantFormat::Fp8Group128Ue8m0) ? 0x7fU : 0x38U;
            std::vector<std::uint8_t> h_pg(pb, 0x3c);
            std::fill(h_pg.begin() + kb + vb, h_pg.begin() + kb + vb + ksb, k_sc_byte);
            std::fill(h_pg.begin() + kb + vb + ksb, h_pg.end(), v_sc_byte);
            const std::uint32_t chunk_pg =
                std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((4U * 1024U * 1024U) / pb));
            std::vector<std::uint8_t> h_chunk(static_cast<std::size_t>(std::min(tot_pg, chunk_pg)) * pb);
            for (std::uint32_t i = 0; i < std::min(tot_pg, chunk_pg); ++i) {
                std::copy(h_pg.begin(), h_pg.end(), h_chunk.begin() + static_cast<std::size_t>(i) * pb);
            }
            for (std::uint32_t p0 = 0; p0 < tot_pg; p0 += chunk_pg) {
                const std::uint32_t cnt = std::min(chunk_pg, tot_pg - p0);
                CUDA_CHECK(cudaMemcpy(reinterpret_cast<std::uint8_t*>(arena.data()) +
                                          static_cast<std::size_t>(p0) * pb,
                                      h_chunk.data(), static_cast<std::size_t>(cnt) * pb,
                                      cudaMemcpyHostToDevice));
            }
        }

        // Shuffled physical page table matching v1 sparse_gqa_fixture.cuh (seed=731)
        std::mt19937 rng(731);
        std::vector<std::uint32_t> phys(tot_pg);
        std::iota(phys.begin(), phys.end(), 0U);
        std::shuffle(phys.begin(), phys.end(), rng);
        std::vector<std::int32_t> h_pt(tot_pg);
        for (std::uint32_t i = 0; i < tot_pg; ++i) {
            h_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(phys[i]) * pb) >> 8);
        }
        DeviceBuffer pt_b(dev.device_id(), tot_pg * 4);
        CUDA_CHECK(cudaMemcpy(pt_b.data(), h_pt.data(), pt_b.span().bytes, cudaMemcpyHostToDevice));

        auto ddt = [](context::KvQuantFormat q, DType u) {
            if (q == context::KvQuantFormat::None) return u;
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) return DType::FP8_E4M3FN;
            if (q == context::KvQuantFormat::Int8Group64F16) return DType::I8;
            return DType::U8;
        };
        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_b.span(), DType::I32, {static_cast<std::int32_t>(max_pg), c.B});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = max_pg;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = has_sc ? 4 : 2;
        tr.planes[0] = {0, 0, ddt(fmt.k_quant, DType::BF16), fmt.k_quant, 256,
                        static_cast<std::uint32_t>(c.Hkv), 1};
        tr.planes[1] = {kb, 0, ddt(fmt.v_quant, fmt.v_unquantized_dtype), fmt.v_quant, 256,
                        static_cast<std::uint32_t>(c.Hkv), 1};
        if (has_sc) {
            const auto scale_dtype = c.codec_id == 5 ? DType::FP16 : DType::U8;
            tr.planes[2] = {kb + vb, 0, scale_dtype, fmt.k_quant,
                            static_cast<std::uint32_t>(srb(fmt.k_quant)),
                            static_cast<std::uint32_t>(c.Hkv), 1};
            tr.planes[3] = {kb + vb + ksb, 0, scale_dtype, fmt.v_quant,
                            static_cast<std::uint32_t>(srb(fmt.v_quant)),
                            static_cast<std::uint32_t>(c.Hkv), 1};
        }

        const bool ragged = !c.lengths.empty();
        std::vector<int> cu(c.B + 1), valid(c.B, c.T);
        for (int b = 0; b < c.B; ++b) {
            cu[b + 1] = cu[b] + (ragged ? c.lengths[b] : c.T);
            if (c.full_rows && b >= c.full_rows && !c.short_blocks) { valid[b] = 0; }
        }
        const int Q = cu.back();
        int live_queries = 0, blocks = 0, attended = 0;
        DeviceBuffer q_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2),
            g_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2),
            o_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2);
        CUDA_CHECK(cudaMemset(q_b.data(), 0x3c, q_b.span().bytes));
        CUDA_CHECK(cudaMemset(g_b.data(), 0x3c, g_b.span().bytes));

        std::vector<std::int32_t> h_pos(Q), h_trow(c.B), h_cnt(Q, 512),
            h_bids(static_cast<std::size_t>(Q) * 512);
        std::size_t unique_kv_blocks = 0;
        const int num_blks           = L / 4;
        std::vector<int> order(num_blks), rand_ord(num_blks);
        std::iota(order.begin(), order.end(), 0);
        std::iota(rand_ord.begin(), rand_ord.end(), 0);
        for (int b = 0; b < c.B; ++b) {
            h_trow[b] = b;
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<std::uint8_t> seen(num_blks, 0);
            for (int q = cu[b]; q < cu[b + 1]; ++q) {
                const int pos = L - cu[b + 1] + q;
                const int C   = (pos + 1) / 4;
                h_pos[q]      = pos;
                h_cnt[q]      = c.full_rows && b >= c.full_rows ? c.short_blocks : std::min(C, 512);
                if (!valid[b]) { continue; }
                ++live_queries;
                blocks += h_cnt[q];
                attended += 4 * h_cnt[q] + (pos + 1) % 4;
                if ((pos + 1) % 4) { seen[C] = 1; }
                int* dst      = h_bids.data() + static_cast<std::size_t>(q) * 512;
                if (!c.random_sel) {
                    int got = 0;
                    for (int g_id : order) {
                        if (g_id < C) {
                            dst[got++] = g_id;
                            seen[g_id] = 1;
                            if (got == h_cnt[q]) break;
                        }
                    }
                } else {
                    for (int i = 0; i < 512; ++i) {
                        const int j = std::uniform_int_distribution<int>(i, C - 1)(rng);
                        std::swap(rand_ord[i], rand_ord[j]);
                        dst[i]            = rand_ord[i];
                        seen[rand_ord[i]] = 1;
                    }
                }
            }
            for (std::uint8_t s : seen) { unique_kv_blocks += s; }
        }
        DeviceBuffer pos_b(dev.device_id(), Q * 4), tr_b(dev.device_id(), c.B * 4),
            ids_b(dev.device_id(), h_bids.size() * 4), cnt_b(dev.device_id(), Q * 4);
        CUDA_CHECK(cudaMemcpy(pos_b.data(), h_pos.data(), pos_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr_b.data(), h_trow.data(), tr_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ids_b.data(), h_bids.data(), ids_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes, cudaMemcpyHostToDevice));

        const std::size_t ws_bytes = ragged
            ? qsa_sparse_gqa_ragged_workspace_capacity_bytes(g, fmt, Q, Q, c.B, c.B, sms)
            : qsa_sparse_gqa_workspace_capacity_bytes(g, fmt, c.B, 1, c.T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());
        const int T = ragged ? Q : c.T, B = ragged ? 1 : c.B;
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, T, B}),
                                 Tensor(cnt_b.span(), DType::I32, {T, B})};
        Tensor q_t(q_b.span(), DType::BF16, {256, c.Hq, T, B});
        Tensor g_t(g_b.span(), DType::BF16, {256, c.Hq, T, B});
        Tensor o_t(o_b.span(), DType::BF16, {256, c.Hq, T, B});
        Tensor pos_t(pos_b.span(), DType::I32, {T, B});
        Tensor tr_t(tr_b.span(), DType::I32, {c.B});
        Tensor valid_t{};
        RaggedBatchView rb{};
        DeviceBuffer meta(dev.device_id(), 4 * (c.B + 1));
        if (ragged) {
            CUDA_CHECK(cudaMemcpy(meta.data(), cu.data(), meta.span().bytes, cudaMemcpyHostToDevice));
            rb.cu_seqlens = Tensor(meta.span(), DType::I32, {c.B + 1});
            rb.positions = pos_t;
            rb.table_rows = tr_t;
            rb.num_seqs = c.B;
            rb.total_tokens = Q;
            rb.max_seqlen = c.T;
        } else if (c.full_rows) {
            CUDA_CHECK(cudaMemcpy(meta.data(), valid.data(), 4 * c.B, cudaMemcpyHostToDevice));
            valid_t = Tensor(meta.span(), DType::I32, {c.B});
        }

        const int rep    = (c.T >= 2048) ? std::min(cfg.repeat, 10) : cfg.repeat;
        const int gbatch = cfg.cold_cache ? 1 : 4;
        auto stats       = ops::bench::measure_op_body(
            dev, use_graph, cfg.cold_cache, cfg.warmup, rep, flush_bytes, flush_ptr,
            [&]() {
                if (ragged) {
                    qsa_sparse_gqa(q_t, g_t, tr, 0, rb, sel, g, ws, o_t, exec);
                } else {
                    qsa_sparse_gqa(q_t, g_t, tr, 0, pos_t, valid_t, tr_t, sel, g, ws, o_t, exec);
                }
            },
            gbatch);

        // Count unique KV blocks (including tail blocks) and work for live rows only.
        const double unique_bytes =
            static_cast<double>(unique_kv_blocks) * 4.0 * kv_bytes_per_tok +
            live_queries * c.Hq * 256.0 * 6.0 + blocks * 4.0;
        const double flops = static_cast<double>(attended) * c.Hq * 256.0 * 4.0;
        const double sec  = stats.median_us * 1e-6;
        const double bw   = (unique_bytes / sec) / 1e9;
        const double tf   = (flops / sec) / 1e12;
        const double pbw  = 100.0 * bw / hw.dram_spec_gbs;
        const double pcmp = (hw.bf16_f32_tflops > 0.0) ? (100.0 * tf / hw.bf16_f32_tflops) : 0.0;
        const double roof = std::max(pbw, pcmp);
        const char* bnd   = (unique_bytes / (hw.dram_spec_gbs * 1e9) < 3e-6 &&
                             flops / (hw.bf16_f32_tflops * 1e12) < 3e-6)
                                ? "LAUNCH"
                                : (pcmp > pbw ? "COMP" : "MEM");
        std::printf("%-48s | %8.2f %8.1f %7.2f %5.1f%% %5.1f%% %5.1f%%  %-6s\n", c.name.c_str(),
                    stats.median_us, bw, tf, pbw, pcmp, roof, bnd);
    }
    // 3. qsa_prepare / qsa_prepare_kv / qsa_tail_extract Roofline
    std::printf(
        "\n=== M5 qsa_prepare / qsa_prepare_kv / qsa_tail_extract Roofline (GPU=%s, BW=%.1f GB/s) ===\n",
        hw.name, hw.dram_spec_gbs);
    std::printf("%-48s | %8s %8s %6s  %-6s\n", "Case", "med_us", "BW_GB/s", "%BW", "BOUND");
    struct PrepCase { const char* name; int Hq; int Hkv; int B; int T; int codec_id; };
    const PrepCase prep_cases[] = {
        {"qsa_prep Q4-35B FP8  B=1   T=1",    16, 2,   1,    1, 1},
        {"qsa_prep Q4-35B FP8  B=16  T=1",    16, 2,  16,    1, 1},
        {"qsa_prep Q4-35B FP8  B=64  T=1",    16, 2,  64,    1, 1},
        {"qsa_prep Q4-35B FP8  B=256 T=1",    16, 2, 256,    1, 1},
        {"qsa_prep Q4-35B FP8  B=1   T=8",    16, 2,   1,    8, 1},
        {"qsa_prep Q4-35B FP8  B=1   T=512",  16, 2,   1,  512, 1},
        {"qsa_prep Q4-35B FP8  B=1   T=2048", 16, 2,   1, 2048, 1},
        {"qsa_prep Q4-35B FP8  B=1   T=4096", 16, 2,   1, 4096, 1},
        {"qsa_prep Q4-35B K8V4 B=1   T=2048", 16, 2,   1, 2048, 3},
        {"qsa_prep FN     FP8  B=16  T=1",    24, 2,  16,    1, 1},
        {"qsa_prep FN     FP8  B=1   T=512",  24, 2,   1,  512, 1},
        {"qsa_prep FN     FP8  B=1   T=2048", 24, 2,   1, 2048, 1},
        {"qsa_prep Q4-27B FP8  B=64  T=1",    24, 4,  64,    1, 1},
        {"qsa_prep Q4-27B FP8  B=1   T=4096", 24, 4,   1, 4096, 1},
    };
    for (const auto& c : prep_cases) {
        const std::int32_t Q = c.B * c.T;
        const int base_pos = 1024;
        const int max_pos  = base_pos + c.T + 64;
        const std::uint32_t m_pg = static_cast<std::uint32_t>((max_pos + 63) / 64);
        const std::uint32_t i_pg = static_cast<std::uint32_t>(((max_pos / 4) + 63) / 64);
        AttentionKvFormat fmt{};
        fmt.block_tokens = 64;
        fmt.v_unquantized_dtype = DType::FP16;
        fmt.k_quant = context::KvQuantFormat::Fp8Group128Ue8m0;
        fmt.v_quant = (c.codec_id == 3) ? context::KvQuantFormat::Nvfp4Group16Ue4m3
                                        : context::KvQuantFormat::Fp8Group128Ue8m0;
        fmt.hadamard_k = true;
        fmt.hadamard_v = true;
        const std::size_t k_rb = 256U;
        const std::size_t v_rb = (c.codec_id == 3) ? 128U : 256U;
        const std::size_t ks_rb = 2U;
        const std::size_t vs_rb = (c.codec_id == 3) ? 16U : 2U;
        const std::size_t k_pb = align256(64U * c.Hkv * k_rb);
        const std::size_t v_pb = align256(64U * c.Hkv * v_rb);
        const std::size_t ks_pb = align256(64U * c.Hkv * ks_rb);
        const std::size_t vs_pb = align256(64U * c.Hkv * vs_rb);
        const std::size_t m_pb = k_pb + v_pb + ks_pb + vs_pb;
        const std::size_t i_pb = align256(64U * 256U);
        const std::uint32_t tot_mp = static_cast<std::uint32_t>(c.B) * m_pg;
        const std::uint32_t tot_ip = static_cast<std::uint32_t>(c.B) * i_pg;
        DeviceBuffer m_arena(dev.device_id(), static_cast<std::size_t>(tot_mp) * m_pb);
        DeviceBuffer i_arena(dev.device_id(), static_cast<std::size_t>(tot_ip) * i_pb);
        std::vector<std::int32_t> hmpt(tot_mp), hipt(tot_ip);
        for (std::uint32_t i = 0; i < tot_mp; ++i) hmpt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * m_pb) >> 8);
        for (std::uint32_t i = 0; i < tot_ip; ++i) hipt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * i_pb) >> 8);
        DeviceBuffer mpt_b(dev.device_id(), tot_mp * 4U), ipt_b(dev.device_id(), tot_ip * 4U);
        CUDA_CHECK(cudaMemcpy(mpt_b.data(), hmpt.data(), mpt_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ipt_b.data(), hipt.data(), ipt_b.span().bytes, cudaMemcpyHostToDevice));
        PagedKvTrackView mtr{};
        mtr.residency = context::TrackResidency::DeviceResident;
        mtr.block_tokens = 64; mtr.max_pages_per_seq = m_pg; mtr.record_bytes = m_pb;
        mtr.arena_base = m_arena.span();
        mtr.page_table = Tensor(mpt_b.span(), DType::I32, {static_cast<std::int32_t>(m_pg), c.B});
        mtr.num_planes = 4;
        mtr.planes[0] = {0, 0, DType::FP8_E4M3FN, fmt.k_quant, 256, static_cast<std::uint32_t>(c.Hkv), 64, 1};
        mtr.planes[1] = {k_pb, 0, (c.codec_id == 3) ? DType::U8 : DType::FP8_E4M3FN, fmt.v_quant, 256, static_cast<std::uint32_t>(c.Hkv), 64, 1};
        mtr.planes[2] = {k_pb + v_pb, 0, DType::U8, context::KvQuantFormat::None, 256, static_cast<std::uint32_t>(c.Hkv), 64, 1};
        mtr.planes[3] = {k_pb + v_pb + ks_pb, 0, DType::U8, context::KvQuantFormat::None, 256, static_cast<std::uint32_t>(c.Hkv), 64, 1};
        PagedKvTrackView itr{};
        itr.residency = context::TrackResidency::DeviceResident;
        itr.block_tokens = 64; itr.max_pages_per_seq = i_pg; itr.record_bytes = i_pb;
        itr.arena_base = i_arena.span();
        itr.page_table = Tensor(ipt_b.span(), DType::I32, {static_cast<std::int32_t>(i_pg), c.B});
        itr.num_planes = 1;
        itr.planes[0] = {0, 0, DType::BF16, context::KvQuantFormat::None, 128, 1, 64, 1};

        const std::size_t q_el  = static_cast<std::size_t>(Q) * c.Hq * 256U;
        const std::size_t kv_el = static_cast<std::size_t>(Q) * c.Hkv * 256U;
        const std::size_t iq_el = static_cast<std::size_t>(Q) * 4U * 128U;
        const std::size_t ik_el = static_cast<std::size_t>(Q) * 128U;
        DeviceBuffer pq_b(dev.device_id(), q_el * 2U), pk_b(dev.device_id(), kv_el * 2U),
            pv_b(dev.device_id(), kv_el * 2U), piq_b(dev.device_id(), iq_el * 2U),
            pik_b(dev.device_id(), ik_el * 2U), qn_b(dev.device_id(), 512), kn_b(dev.device_id(), 512),
            iqn_b(dev.device_id(), 256), ikn_b(dev.device_id(), 256);
        fill_bf16_fast(dev, pq_b.data(), q_el, 811);
        fill_bf16_fast(dev, pk_b.data(), kv_el, 812);
        fill_bf16_fast(dev, pv_b.data(), kv_el, 813);
        fill_bf16_fast(dev, piq_b.data(), iq_el, 814);
        fill_bf16_fast(dev, pik_b.data(), ik_el, 815);
        fill_bf16_fast(dev, qn_b.data(), 256, 816);
        fill_bf16_fast(dev, kn_b.data(), 256, 817);
        fill_bf16_fast(dev, iqn_b.data(), 128, 818);
        fill_bf16_fast(dev, ikn_b.data(), 128, 819);

        std::vector<std::int32_t> hpos(Q), hval(c.B, c.T), htr(c.B), hrope(static_cast<std::size_t>(Q) * 3U), hro(c.B, 0);
        for (int b = 0; b < c.B; ++b) {
            htr[b] = b;
            for (int t = 0; t < c.T; ++t) {
                const int p = base_pos + t;
                hpos[b * c.T + t] = p;
                hrope[(b * 3 + 0) * c.T + t] = p;
                hrope[(b * 3 + 1) * c.T + t] = p;
                hrope[(b * 3 + 2) * c.T + t] = p;
            }
        }
        DeviceBuffer pos_b(dev.device_id(), Q * 4U), val_b(dev.device_id(), c.B * 4U),
            tr_b(dev.device_id(), c.B * 4U), rope_b(dev.device_id(), static_cast<std::size_t>(Q) * 12U),
            ro_b(dev.device_id(), c.B * 4U), rk_b(dev.device_id(), ik_el * 2U), rr_b(dev.device_id(), static_cast<std::size_t>(Q) * 12U);
        CUDA_CHECK(cudaMemcpy(pos_b.data(), hpos.data(), pos_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(val_b.data(), hval.data(), val_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr_b.data(), htr.data(), tr_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rope_b.data(), hrope.data(), rope_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ro_b.data(), hro.data(), ro_b.span().bytes, cudaMemcpyHostToDevice));

        const std::size_t ts_img = 1024U;
        DeviceBuffer ts_arena(dev.device_id(), ts_img * static_cast<std::size_t>(c.B));
        CUDA_CHECK(cudaMemset(ts_arena.data(), 0, ts_arena.span().bytes));
        std::vector<std::int64_t> htso(c.B);
        for (int b = 0; b < c.B; ++b) htso[b] = static_cast<std::int64_t>(b * ts_img);
        DeviceBuffer tso_b(dev.device_id(), c.B * 8U);
        CUDA_CHECK(cudaMemcpy(tso_b.data(), htso.data(), tso_b.span().bytes, cudaMemcpyHostToDevice));
        QsaTailStateView tsv{};
        tsv.state.arena_base = ts_arena.span();
        tsv.state.src_offsets = Tensor(tso_b.span(), DType::I64, {c.B});
        tsv.state.dst_offsets = Tensor(tso_b.span(), DType::I64, {c.B});
        tsv.state.image_bytes = ts_img; tsv.state.num_seqs = c.B;
        tsv.raw_keys_field = {0, ts_img, 128U * 3U * 2U, DType::BF16, 1};
        tsv.first_rope_field = {768U, ts_img, 12U, DType::I32, 1};

        Tensor q_t(pq_b.span(), DType::BF16, {256, c.Hq, c.T, c.B});
        Tensor iq_t(piq_b.span(), DType::BF16, {128, 4, c.T, c.B});
        QsaProjectionView proj{q_t, Tensor(pk_b.span(), DType::BF16, {256, c.Hkv, c.T, c.B}),
                               Tensor(pv_b.span(), DType::BF16, {256, c.Hkv, c.T, c.B}),
                               iq_t, Tensor(pik_b.span(), DType::BF16, {128, c.T, c.B})};
        QsaPrepareParameters params{};
        params.kv.key_norm = Tensor(kn_b.span(), DType::BF16, {256});
        params.kv.index_key_norm = Tensor(ikn_b.span(), DType::BF16, {128});
        params.query_norm = Tensor(qn_b.span(), DType::BF16, {256});
        params.index_query_norm = Tensor(iqn_b.span(), DType::BF16, {128});
        QsaRawRecordWriteView rec_w{Tensor(rk_b.span(), DType::BF16, {128, c.T, c.B}),
                                    Tensor(rr_b.span(), DType::I32, {3, c.T, c.B}),
                                    Tensor(ro_b.span(), DType::I32, {c.B})};
        Tensor pos_t(pos_b.span(), DType::I32, {c.T, c.B});
        Tensor val_t(val_b.span(), DType::I32, {c.B});
        Tensor tr_t(tr_b.span(), DType::I32, {c.B});
        Tensor rope_t(rope_b.span(), DType::I32, {c.T, 3, c.B});

        const int gbatch = cfg.cold_cache ? 1 : 4;
        auto st_p = ops::bench::measure_op_body(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_ptr,
            [&]() { qsa_prepare(proj, params, pos_t, val_t, tr_t, rope_t, tsv, mtr, itr, 0, rec_w, q_t, iq_t, exec); },
            gbatch);
        const double kv_out_b = static_cast<double>(Q) * c.Hkv * (k_rb + v_rb + ks_rb + vs_rb);
        const double prep_bytes = static_cast<double>(q_el) * 4.0 + static_cast<double>(iq_el) * 4.0 +
                                  static_cast<double>(kv_el) * 4.0 + kv_out_b +
                                  static_cast<double>(ik_el) * 4.5;
        const double bw_p = (prep_bytes / (st_p.median_us * 1e-6)) / 1e9;
        const double pbw_p = 100.0 * bw_p / hw.dram_spec_gbs;
        std::printf("%-48s | %8.2f %8.1f %5.1f%%  %-6s\n", c.name, st_p.median_us, bw_p, pbw_p,
                    (prep_bytes / (hw.dram_spec_gbs * 1e9) < 3e-6) ? "LAUNCH" : "MEM");

        if (c.Hq == 16 && c.codec_id == 1 && (c.B == 1 || c.B == 64 || c.B == 256) && (c.T == 1 || c.T == 8 || c.T == 2048)) {
            QsaKvProjectionView kvp{proj.key, proj.value, proj.index_key};
            auto st_kv = ops::bench::measure_op_body(
                dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_ptr,
                [&]() { qsa_prepare_kv(kvp, params.kv, pos_t, val_t, tr_t, rope_t, tsv, mtr, itr, 0, rec_w, exec); },
                gbatch);
            const double kv_only_b = static_cast<double>(kv_el) * 4.0 + kv_out_b + static_cast<double>(ik_el) * 4.5;
            const double bw_kv = (kv_only_b / (st_kv.median_us * 1e-6)) / 1e9;
            char kvn[64];
            std::snprintf(kvn, sizeof(kvn), "qsa_prep_kv Q4-35B FP8 B=%d T=%d", c.B, c.T);
            std::printf("%-48s | %8.2f %8.1f %5.1f%%  %-6s\n", kvn, st_kv.median_us, bw_kv,
                        100.0 * bw_kv / hw.dram_spec_gbs,
                        (kv_only_b / (hw.dram_spec_gbs * 1e9) < 3e-6) ? "LAUNCH" : "MEM");
        }
        if (c.Hq == 16 && c.codec_id == 1 && (c.T == 8 || (c.T == 1 && (c.B == 16 || c.B == 256)))) {
            std::vector<std::int32_t> hbp(c.B, base_pos), hlv(c.B, 1), hacc(c.B, std::max(1, c.T / 2));
            DeviceBuffer bp_b(dev.device_id(), c.B * 4U), lv_b(dev.device_id(), c.B * 4U), acc_b(dev.device_id(), c.B * 4U);
            CUDA_CHECK(cudaMemcpy(bp_b.data(), hbp.data(), bp_b.span().bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lv_b.data(), hlv.data(), lv_b.span().bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(acc_b.data(), hacc.data(), acc_b.span().bytes, cudaMemcpyHostToDevice));
            QsaRawRecordReadView rec_r{rec_w.raw_keys, rec_w.rope_positions,
                                       Tensor(bp_b.span(), DType::I32, {c.B}), val_t};
            Tensor acc_t(acc_b.span(), DType::I32, {c.B});
            Tensor lv_t(lv_b.span(), DType::I32, {c.B});
            auto st_te = ops::bench::measure_op_body(
                dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_ptr,
                [&]() { qsa_tail_extract(tsv, rec_r, acc_t, tsv, lv_t, exec); }, gbatch);
            const double te_b = static_cast<double>(c.B) * (128.0 * 3.0 * 2.0 * 2.0 + 24.0);
            const double bw_te = (te_b / (st_te.median_us * 1e-6)) / 1e9;
            char ten[64];
            std::snprintf(ten, sizeof(ten), "qsa_tail_extract B=%d R=%d", c.B, c.T);
            std::printf("%-48s | %8.2f %8.1f %5.1f%%  %-6s\n", ten, st_te.median_us, bw_te,
                        100.0 * bw_te / hw.dram_spec_gbs,
                        (te_b / (hw.dram_spec_gbs * 1e9) < 3e-6) ? "LAUNCH" : "MEM");
        }
    }
    (void)stream;
}

} // namespace ninfer::ops::bench_attn
