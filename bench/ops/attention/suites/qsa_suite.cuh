#pragma once

#include "../workload_builder.cuh"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"

#include <cstdio>
#include <vector>

namespace ninfer::ops::bench_attn {

inline void run_qsa_suite(DeviceContext& dev, const bench::HardwareRoofline& hw,
                          const BenchConfig& cfg, std::uint64_t* flush_ptr,
                          std::size_t flush_bytes, std::vector<BenchRecord>& /*records*/) {
    ExecutionView exec  = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms       = dev.multiprocessor_count();
    const bool use_graph = (cfg.graph != "0");

    auto align256 = [](std::size_t x) { return ((x + 255U) / 256U) * 256U; };

    std::printf("\n=== M5 Unified sparse_block_indexer Benchmark (GPU=%s, BW=%.1f GB/s) ===\n",
                hw.name, hw.dram_spec_gbs);
    std::printf("%-34s | %8s %9s %8s\n", "Case", "med_us", "BW_GB/s", "RF%");

    // 1. Indexer cases: QSA H_I=4 BF16 & KPool H_I=32 weighted BF16/FP8
    struct IdxCase {
        const char* name;
        int HI;
        bool weighted;
        bool is_fp8;
        int B;
        int T;
        int L;
    };
    const IdxCase idx_cases[] = {
        {"QSA_Idx_H4_BF16  B=1  T=1   L=2K",   4, false, false,  1,   1,   2048},
        {"QSA_Idx_H4_BF16  B=1  T=1   L=16K",  4, false, false,  1,   1,  16384},
        {"QSA_Idx_H4_BF16  B=1  T=1   L=64K",  4, false, false,  1,   1,  65536},
        {"QSA_Idx_H4_BF16  B=1  T=1   L=256K", 4, false, false,  1,   1, 262144},
        {"QSA_Idx_H4_BF16  B=16 T=1   L=64K",  4, false, false, 16,   1,  65536},
        {"QSA_Idx_H4_BF16  B=1  T=8   L=64K",  4, false, false,  1,   8,  65536},
        {"QSA_Idx_H4_BF16  B=1  T=512 L=64K",  4, false, false,  1, 512,  65536},
        {"KPool_H32_BF16   B=1  T=1   L=16K", 32,  true, false,  1,   1,  16384},
        {"KPool_H32_BF16   B=1  T=1   L=64K", 32,  true, false,  1,   1,  65536},
        {"KPool_H32_FP8    B=1  T=1   L=16K", 32,  true,  true,  1,   1,  16384},
        {"KPool_H32_FP8    B=1  T=1   L=64K", 32,  true,  true,  1,   1,  65536},
        {"KPool_H32_FP8    B=8  T=1   L=64K", 32,  true,  true,  8,   1,  65536},
    };

    for (const auto& c : idx_cases) {
        SparseBlockIndexerGeometry g{128, c.HI, 4, 512, c.weighted};
        const std::uint32_t C_blks   = static_cast<std::uint32_t>(c.L / 4);
        const std::uint32_t max_pg   = (C_blks + 15U) / 16U;
        const std::size_t k_rb       = c.is_fp8 ? 128U : 256U;
        const std::size_t k_b        = align256(16U * k_rb);
        const std::size_t s_b        = c.is_fp8 ? align256(16U) : 0U;
        const std::size_t pb         = k_b + s_b;
        const std::uint32_t tot_pg   = static_cast<std::uint32_t>(c.B) * max_pg;

        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot_pg) * pb);
        {
            // Fill arena with realistic non-constant BF16/FP8 patterns (avoids degenerate all-equal-ties!)
            const std::size_t n_u32 = std::min<std::size_t>(arena.span().bytes / 4U, 1024U * 1024U);
            std::vector<std::uint32_t> pat(n_u32);
            std::uint64_t s = 0x9e3779b97f4a7c15ULL;
            for (std::size_t i = 0; i < n_u32; ++i) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                // Keep exponent in normal small range (~0.1..1.5) for BF16/FP8!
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

        const int Q = c.B * c.T;
        DeviceBuffer q_b(dev.device_id(), static_cast<std::size_t>(Q) * c.HI * 128 * 2);
        CUDA_CHECK(cudaMemset(q_b.data(), 0x3c, q_b.span().bytes));
        DeviceBuffer w_b(dev.device_id(), std::max<std::size_t>(256, static_cast<std::size_t>(Q) * c.HI * 4));
        CUDA_CHECK(cudaMemset(w_b.data(), 0x3f, w_b.span().bytes));
        std::vector<std::int32_t> h_pos(Q, c.L - 1), h_trow(c.B);
        for (int b = 0; b < c.B; ++b) { h_trow[b] = b; }
        DeviceBuffer pos_b(dev.device_id(), Q * 4), tr_b(dev.device_id(), c.B * 4),
            ids_b(dev.device_id(), static_cast<std::size_t>(Q) * 512 * 4),
            cnt_b(dev.device_id(), Q * 4);
        CUDA_CHECK(cudaMemcpy(pos_b.data(), h_pos.data(), pos_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr_b.data(), h_trow.data(), tr_b.span().bytes, cudaMemcpyHostToDevice));

        const std::size_t ws_bytes =
            sparse_block_indexer_workspace_capacity_bytes(g, c.B, 1, c.T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, c.T, c.B}),
                                 Tensor(cnt_b.span(), DType::I32, {c.T, c.B})};
        Tensor q_t(q_b.span(), DType::BF16, {128, c.HI, c.T, c.B});
        Tensor w_t = c.weighted ? Tensor(w_b.span(), DType::FP32, {c.HI, c.T, c.B}) : Tensor{};
        Tensor pos_t(pos_b.span(), DType::I32, {c.T, c.B});
        Tensor tr_t(tr_b.span(), DType::I32, {c.B});

        auto stats = ops::bench::measure_op_body(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_ptr,
            [&]() {
                sparse_block_indexer(q_t, w_t, tr, 0, pos_t, Tensor{}, tr_t, g, ws, sel, exec);
            },
            4);
        const double key_bytes =
            (c.L <= 2048) ? static_cast<double>(Q) * 512.0 * 4.0
                          : static_cast<double>(c.B) * static_cast<double>(C_blks) *
                                static_cast<double>(c.is_fp8 ? 129 : 256) *
                                static_cast<double>(std::max(1, (c.T + 7) / 8));
        const double bw  = (key_bytes / (stats.median_us * 1e-6)) / 1e9;
        const double rfp = 100.0 * bw / hw.dram_spec_gbs;
        std::printf("%-34s | %8.2f %9.1f %7.1f%%\n", c.name, stats.median_us, bw, rfp);
    }

    // 2. qsa_sparse_gqa cases (Qwen4-35B G=8 & Qwen4-27B G=6, K=512 selected blocks = 2048 tokens)
    std::printf("\n=== M5 qsa_sparse_gqa Benchmark (K=512 blocks = 2048 tok/q, GPU=%s) ===\n",
                hw.name);
    std::printf("%-38s | %8s %9s %8s\n", "Case", "med_us", "BW_GB/s", "RF%");

    struct GqaCase {
        const char* name;
        int Hq;
        int Hkv;
        int B;
        int T;
        int codec_id; // 0=BF16F16, 1=FP8, 2=NVFP4, 3=K8V4
    };
    const GqaCase gqa_cases[] = {
        {"Q4-35B G=8  BF16F16 B=1  T=1   K=512", 16, 2,  1,   1, 0},
        {"Q4-35B G=8  FP8G128 B=1  T=1   K=512", 16, 2,  1,   1, 1},
        {"Q4-35B G=8  NVFP4   B=1  T=1   K=512", 16, 2,  1,   1, 2},
        {"Q4-35B G=8  K8V4    B=1  T=1   K=512", 16, 2,  1,   1, 3},
        {"Q4-35B G=8  FP8G128 B=16 T=1   K=512", 16, 2, 16,   1, 1},
        {"Q4-35B G=8  K8V4    B=16 T=1   K=512", 16, 2, 16,   1, 3},
        {"Q4-35B G=8  FP8G128 B=1  T=8   K=512", 16, 2,  1,   8, 1},
        {"Q4-35B G=8  FP8G128 B=1  T=512 K=512", 16, 2,  1, 512, 1},
        {"Q4-35B G=8  K8V4    B=1  T=512 K=512", 16, 2,  1, 512, 3},
        {"Q4-27B G=6  FP8G128 B=1  T=1   K=512", 24, 4,  1,   1, 1},
        {"Q4-27B G=6  K8V4    B=1  T=1   K=512", 24, 4,  1,   1, 3},
        {"Q4-27B G=6  FP8G128 B=1  T=512 K=512", 24, 4,  1, 512, 1},
        {"V1-Ref G=12 FP8G128 B=16 T=1   K=512", 24, 2, 16,   1, 1},
        {"V1-Ref G=12 K8V4    B=16 T=1   K=512", 24, 2, 16,   1, 3},
        {"V1-Ref G=12 FP8G128 B=1  T=8   K=512", 24, 2,  1,   8, 1},
        {"V1-Ref G=12 FP8G128 B=1  T=512 K=512", 24, 2,  1, 512, 1},
        {"V1-Ref G=12 K8V4    B=1  T=512 K=512", 24, 2,  1, 512, 3},
    };

    for (const auto& c : gqa_cases) {
        AttentionHeadGeometry g{256, c.Hq, c.Hkv};
        AttentionKvFormat fmt{};
        fmt.block_tokens        = 64;
        fmt.v_unquantized_dtype = DType::FP16;
        double kv_bytes_per_tok = 0.0;
        if (c.codec_id == 0) {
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

        const int L                 = 4096;
        const std::uint32_t max_pg  = 64;
        const std::size_t rows_p    = static_cast<std::size_t>(c.Hkv) * 64U;
        auto drb = [](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::None) return 512;
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) return 128;
            return 256;
        };
        auto srb = [](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) return 2;
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) return 16;
            return 0;
        };
        const bool has_sc  = (c.codec_id != 0);
        const std::size_t kb  = align256(rows_p * drb(fmt.k_quant));
        const std::size_t vb  = align256(rows_p * drb(fmt.v_quant));
        const std::size_t ksb = has_sc ? align256(rows_p * srb(fmt.k_quant)) : 0U;
        const std::size_t vsb = has_sc ? align256(rows_p * srb(fmt.v_quant)) : 0U;
        const std::size_t pb  = kb + vb + ksb + vsb;
        const std::uint32_t tot_pg = static_cast<std::uint32_t>(c.B) * max_pg;

        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot_pg) * pb);
        CUDA_CHECK(cudaMemset(arena.data(), 0x3c, arena.span().bytes));
        if (has_sc) {
            // Fill UE8M0 FP8 scale planes with 0x7f (1.0) so FP8 uses realistic in-range exponents
            const int k_sc_byte = (fmt.k_quant == context::KvQuantFormat::Fp8Group128Ue8m0) ? 0x7f : 0x38;
            const int v_sc_byte = (fmt.v_quant == context::KvQuantFormat::Fp8Group128Ue8m0) ? 0x7f : 0x38;
            std::vector<std::uint8_t> h_pg(pb, 0x3c);
            std::fill(h_pg.begin() + kb + vb, h_pg.begin() + kb + vb + ksb, static_cast<std::uint8_t>(k_sc_byte));
            std::fill(h_pg.begin() + kb + vb + ksb, h_pg.end(), static_cast<std::uint8_t>(v_sc_byte));
            std::vector<std::uint8_t> h_all(static_cast<std::size_t>(tot_pg) * pb);
            for (std::uint32_t i = 0; i < tot_pg; ++i) {
                std::copy(h_pg.begin(), h_pg.end(), h_all.begin() + static_cast<std::size_t>(i) * pb);
            }
            CUDA_CHECK(cudaMemcpy(arena.data(), h_all.data(), h_all.size(), cudaMemcpyHostToDevice));
        }
        std::vector<std::int32_t> h_pt(tot_pg);
        for (std::uint32_t i = 0; i < tot_pg; ++i) {
            h_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * pb) >> 8);
        }
        DeviceBuffer pt_b(dev.device_id(), tot_pg * 4);
        CUDA_CHECK(cudaMemcpy(pt_b.data(), h_pt.data(), pt_b.span().bytes, cudaMemcpyHostToDevice));

        auto ddt = [](context::KvQuantFormat q, DType u) {
            if (q == context::KvQuantFormat::None) return u;
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) return DType::FP8_E4M3FN;
            return DType::U8;
        };
        PagedKvTrackView tr{};
        tr.arena_base        = arena.span();
        tr.page_table        = Tensor(pt_b.span(), DType::I32, {static_cast<std::int32_t>(max_pg), c.B});
        tr.block_tokens      = 64;
        tr.max_pages_per_seq = max_pg;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.num_planes        = has_sc ? 4 : 2;
        tr.planes[0] = {0, 0, ddt(fmt.k_quant, DType::BF16), fmt.k_quant, 256, static_cast<std::uint32_t>(c.Hkv), 1};
        tr.planes[1] = {kb, 0, ddt(fmt.v_quant, DType::FP16), fmt.v_quant, 256, static_cast<std::uint32_t>(c.Hkv), 1};
        if (has_sc) {
            tr.planes[2] = {kb + vb, 0, DType::U8, fmt.k_quant, static_cast<std::uint32_t>(srb(fmt.k_quant)),
                            static_cast<std::uint32_t>(c.Hkv), 1};
            tr.planes[3] = {kb + vb + ksb, 0, DType::U8, fmt.v_quant, static_cast<std::uint32_t>(srb(fmt.v_quant)),
                            static_cast<std::uint32_t>(c.Hkv), 1};
        }

        const int Q = c.B * c.T;
        DeviceBuffer q_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2),
            g_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2),
            o_b(dev.device_id(), static_cast<std::size_t>(Q) * c.Hq * 256 * 2);
        CUDA_CHECK(cudaMemset(q_b.data(), 0x3c, q_b.span().bytes));
        CUDA_CHECK(cudaMemset(g_b.data(), 0x3c, g_b.span().bytes));

        std::vector<std::int32_t> h_pos(Q, L - 1), h_trow(c.B), h_cnt(Q, 512),
            h_bids(static_cast<std::size_t>(Q) * 512);
        for (int b = 0; b < c.B; ++b) { h_trow[b] = b; }
        // Realistic high-overlap sparse prefill selection (consecutive queries shift by ~8 blocks -> union ~ 560 blocks!)
        for (int q = 0; q < Q; ++q) {
            const int base = (q % 8) * 8;
            for (int i = 0; i < 512; ++i) { h_bids[static_cast<std::size_t>(q) * 512 + i] = base + i; }
        }
        DeviceBuffer pos_b(dev.device_id(), Q * 4), tr_b(dev.device_id(), c.B * 4),
            ids_b(dev.device_id(), h_bids.size() * 4), cnt_b(dev.device_id(), Q * 4);
        CUDA_CHECK(cudaMemcpy(pos_b.data(), h_pos.data(), pos_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr_b.data(), h_trow.data(), tr_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ids_b.data(), h_bids.data(), ids_b.span().bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes, cudaMemcpyHostToDevice));

        const std::size_t ws_bytes =
            qsa_sparse_gqa_workspace_capacity_bytes(g, fmt, c.B, 1, c.T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, c.T, c.B}),
                                 Tensor(cnt_b.span(), DType::I32, {c.T, c.B})};
        Tensor q_t(q_b.span(), DType::BF16, {256, c.Hq, c.T, c.B});
        Tensor g_t(g_b.span(), DType::BF16, {256, c.Hq, c.T, c.B});
        Tensor o_t(o_b.span(), DType::BF16, {256, c.Hq, c.T, c.B});
        Tensor pos_t(pos_b.span(), DType::I32, {c.T, c.B});
        Tensor tr_t(tr_b.span(), DType::I32, {c.B});

        auto stats = ops::bench::measure_op_body(
            dev, use_graph, cfg.cold_cache, cfg.warmup, cfg.repeat, flush_bytes, flush_ptr,
            [&]() {
                qsa_sparse_gqa(q_t, g_t, tr, 0, pos_t, Tensor{}, tr_t, sel, g, ws, o_t, exec);
            },
            4);

        const double tiles = static_cast<double>(c.B) * static_cast<double>(std::max(1, (c.T + 7) / 8));
        const double bytes = tiles * (c.T >= 8 ? 568.0 * 4.0 : 2048.0) * kv_bytes_per_tok +
                             static_cast<double>(Q) * c.Hq * 256.0 * 6.0;
        const double bw  = (bytes / (stats.median_us * 1e-6)) / 1e9;
        const double rfp = 100.0 * bw / hw.dram_spec_gbs;
        std::printf("%-38s | %8.2f %9.1f %7.1f%%\n", c.name, stats.median_us, bw, rfp);
    }
    (void)stream;
}

} // namespace ninfer::ops::bench_attn
