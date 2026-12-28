#pragma once

#include "../workload_builder.cuh"
#include "ninfer/ops/attention/csa2.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::bench_attn::csa2_bench {

struct Case {
    std::string kind;   // swa_prep | swa_commit | attn_dec | attn_prefill
    std::string format; // nvfp4 | fp8 | bf16 | all
    int b       = 1;
    int t       = 1;
    int l       = 16384;
    int cp_size = 1;
    int mode    = 1; // attn: 1=joint, 0=swa_only; commit: 1=alias, 0=cow
};

inline Case parse(const char* text) {
    char kind[24]{}, fmt[16]{};
    int b = 1, t = 1, l = 16384, cp = 1, mode = 1;
    const int n = std::sscanf(text, "%23[^,],%15[^,],%d,%d,%d,%d,%d", kind, fmt, &b, &t, &l, &cp,
                              &mode);
    if (n < 4 || b < 1 || t < 1 || l < 0 || cp < 1) {
        throw std::invalid_argument(
            "Expected --csa2-case=kind,fmt,B,T[,L[,cp_size[,mode]]]");
    }
    return {kind, fmt, b, t, l, cp, mode};
}

inline Csa2KvFormat make_csa2_fmt(const std::string& name) {
    if (name == "nvfp4") { return Csa2KvFormat::native_fp4_fp8(32); }
    if (name == "fp8")   { return Csa2KvFormat::fp8_g128_unified(32); }
    if (name == "bf16")  { return Csa2KvFormat::unquantized_bf16(32); }
    throw std::invalid_argument("Unknown CSA2 format: " + name);
}

static __global__ void fill_pattern_u8_kernel(std::uint8_t* __restrict__ dst, std::size_t n,
                                              std::uint8_t pat) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = pat;
    }
}

struct Run {
    DeviceContext& dev;
    const bench::HardwareRoofline& hw;
    const BenchConfig& cfg;
    const bench::L2FlushContext& flush;
    std::vector<BenchRecord>& records;

    template <class LaunchFn, class RestoreFn = bench::NoopRestore>
    void record_timed(const std::string& series, const std::string& name, const std::string& fmt,
                      std::int64_t sweep_x, int b, int t, int l, bench::WorkloadModel work,
                      LaunchFn&& launch, RestoreFn&& restore = {}) {
        auto m = make_attn_measure_cfg(cfg, cfg.graph != "0", 1);
        auto runner =
            bench::CapturedGraphRunner::capture(dev, m, std::forward<LaunchFn>(launch));
        const auto ts    = runner.run_samples(flush, std::forward<RestoreFn>(restore));
        const auto check = bench::evaluate_roofline_check(hw, ts, work, m.cache);

        auto rec = evaluate_roofline(hw, "csa2", series, name, fmt, sweep_x, b, t, l,
                                     cfg.graph != "0", cfg.cold_cache, ts, work.flops,
                                     work.total_bytes(), work.peak_tflops);
        rec.flag_over_live_bw = check.flag_over_live_bw;
        char note_buf[256];
        std::snprintf(note_buf, sizeof(note_buf),
                      "rd=%.0f wr=%.0f p95=%.2f nodes=%zu roof=%.1f%%", work.read_bytes,
                      work.write_bytes, ts.p95_us, runner.kernel_node_count(),
                      check.profile_roof_pct);
        rec.note = note_buf;
        if (rec.flag_over_live_bw) { rec.note += " [CHECK:OVER_LIVE_BW]"; }
        print_record(rec);
        records.push_back(rec);
        std::printf("CSA2,%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.0f,%.0f,%.0f,%.2f,%.2f,%.1f,%.1f\n",
                    name.c_str(), fmt.c_str(), b, t, l, ts.median_us, ts.min_us, ts.p95_us,
                    work.read_bytes, work.write_bytes, work.flops, rec.eff_bw_gbs, rec.eff_tflops,
                    rec.pct_roof, check.profile_roof_pct);
        std::fflush(stdout);
    }

    void run_swa_prepare(const Case& c, const std::string& fmt_name) {
        const auto fmt       = make_csa2_fmt(fmt_name);
        const int D          = 512;
        const int N          = c.b * c.t;
        const std::size_t sb = fmt.swa_slot_bytes(D);

        DeviceBuffer kv_raw_b(dev.device_id(), static_cast<std::size_t>(N) * D * 2ULL);
        DeviceBuffer kv_norm_b(dev.device_id(), static_cast<std::size_t>(D) * 2ULL);
        DeviceBuffer temp_b(dev.device_id(), static_cast<std::size_t>(N) * sb);
        fill_bf16_fast(dev, kv_raw_b.data(), static_cast<std::size_t>(N) * D, 11);
        fill_bf16_fast(dev, kv_norm_b.data(), D, 22);

        std::vector<std::int32_t> h_pos(N);
        std::iota(h_pos.begin(), h_pos.end(), 1024);
        auto d_pos = DeviceI32::from_host(dev, {c.t, c.b}, h_pos);
        auto d_val = DeviceI32::from_host(dev, {c.b}, std::vector<std::int32_t>(c.b, c.t));

        RopeSpec rspec{};
        rspec.layout        = RopeLayout::Interleaved;
        rspec.rotary_dim    = 64;
        rspec.rotary_offset = 448;
        rspec.theta         = 160000.0F;

        Tensor kv_raw_t(kv_raw_b.span(), DType::BF16, {D, c.t, c.b});
        Tensor kv_norm_t(kv_norm_b.span(), DType::BF16, {D});
        Csa2TempSwaBuffer tb{
            Tensor(temp_b.span(), DType::U8, {static_cast<std::int32_t>(sb), c.t, c.b}), {}, D,
            fmt.swa_kv_quant};
        const auto exec = dev.compute_view();

        bench::WorkloadModel work{};
        work.read_bytes  = static_cast<double>(N) * (D * 2.0 + 4.0) + D * 2.0;
        work.write_bytes = static_cast<double>(N) * static_cast<double>(sb);
        work.flops       = static_cast<double>(N) * D * 6.0;
        work.peak_tflops = hw.bf16_f32_tflops;

        const std::string cname = "swa_prep-B" + std::to_string(c.b) + "-T" + std::to_string(c.t);
        record_timed("swa_prep", cname, fmt_name, N, c.b, c.t, 0, work, [&] {
            csa2_swa_prepare(kv_raw_t, kv_norm_t, 1e-20F, rspec, d_pos.tensor, d_val.tensor, tb,
                             exec);
        });
    }

    void run_swa_commit(const Case& c, const std::string& fmt_name) {
        const auto fmt   = make_csa2_fmt(fmt_name);
        const int D      = 512;
        const int B      = c.b;
        const int T      = c.t;
        const int cp     = c.cp_size;
        const bool alias = (c.mode != 0);
        Csa2Geometry g{};
        const int lslots         = g.local_swa_ring_slots(cp);
        const std::size_t sb     = fmt.swa_slot_bytes(D);
        const std::size_t stride = ((static_cast<std::size_t>(lslots) * sb) + 255ULL) & ~255ULL;

        DeviceBuffer ring_a(dev.device_id(), static_cast<std::size_t>(B) * stride);
        DeviceBuffer ring_b(dev.device_id(), alias ? 256ULL : static_cast<std::size_t>(B) * stride);
        DeviceBuffer temp_b(dev.device_id(), static_cast<std::size_t>(B) * T * sb);
        fill_pattern_u8_kernel<<<512, 256, 0, cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<std::uint8_t*>(ring_a.data()), ring_a.span().bytes, 0x38U);
        fill_pattern_u8_kernel<<<512, 256, 0, cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<std::uint8_t*>(temp_b.data()), temp_b.span().bytes, 0x3CU);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(dev.compute_view())));

        std::vector<std::int64_t> h_off(B);
        for (int s = 0; s < B; ++s) { h_off[s] = static_cast<std::int64_t>(s) * stride; }
        auto d_off = DeviceI64::from_host(dev, {B}, h_off);

        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(B) * T);
        for (int s = 0; s < B; ++s) {
            for (int t = 0; t < T; ++t) { h_pos[static_cast<std::size_t>(s) * T + t] = 500 + t; }
        }
        auto d_pos = DeviceI32::from_host(dev, {T, B}, h_pos);
        auto d_acc = DeviceI32::from_host(dev, {B}, std::vector<std::int32_t>(B, T));

        StateImageBatchView st_before{ring_a.span(), d_off.tensor, d_off.tensor, stride, B};
        StateImageBatchView st_after{alias ? ring_a.span() : ring_b.span(), d_off.tensor,
                                     d_off.tensor, stride, B};
        StateFieldSlice fld{0, stride, static_cast<std::size_t>(lslots) * sb, DType::U8, 1};
        Csa2SwaRingStateView before_v{st_before, fld, 0, 0, static_cast<std::uint32_t>(cp),
                                      134,       D,   fmt.swa_kv_quant};
        Csa2SwaRingStateView after_v{st_after, fld, 0, 0, static_cast<std::uint32_t>(cp),
                                     134,      D,   fmt.swa_kv_quant};
        Csa2TempSwaBuffer tb{
            Tensor(temp_b.span(), DType::U8, {static_cast<std::int32_t>(sb), T, B}), {}, D,
            fmt.swa_kv_quant};
        const auto exec = dev.compute_view();

        const int updated = std::min(lslots, (T + cp - 1) / cp);
        const int moved   = alias ? updated : lslots;
        bench::WorkloadModel work{};
        work.read_bytes  = static_cast<double>(B) * (moved * static_cast<double>(sb) +
                                                    std::min(T, 134) * 4.0);
        work.write_bytes = static_cast<double>(B) * moved * static_cast<double>(sb);
        work.peak_tflops = hw.bf16_f32_tflops;

        const std::string cname = std::string("swa_commit-") + (alias ? "alias" : "cow") + "-B" +
                                  std::to_string(B) + "-T" + std::to_string(T) + "-cp" +
                                  std::to_string(cp);
        record_timed("swa_commit-" + std::string(alias ? "alias" : "cow"), cname, fmt_name,
                     static_cast<std::int64_t>(B) * T, B, T, 0, work, [&] {
                         csa2_swa_commit(before_v, tb, d_pos.tensor, d_acc.tensor, Tensor{},
                                         after_v, exec);
                     });
    }

    void run_attention(const Case& c, const std::string& fmt_name, bool is_prefill) {
        const auto fmt        = make_csa2_fmt(fmt_name);
        const bool joint      = (c.mode != 0);
        Csa2Geometry geom{};
        geom.compress_ratio   = joint ? 2 : 0;
        const int Hq          = geom.query_heads; // 64
        const int D           = geom.head_dim;    // 512
        const int B           = c.b;
        const int T           = c.t;
        const int L           = std::max(c.l, T);
        const int cp          = c.cp_size;
        const int total_q     = B * T;
        const std::size_t sb  = fmt.swa_slot_bytes(D);
        const int lslots      = geom.local_swa_ring_slots(cp);
        const std::size_t rstride =
            ((static_cast<std::size_t>(lslots) * sb) + 255ULL) & ~255ULL;

        // SWA ring + temp_swa
        DeviceBuffer swa_arena(dev.device_id(), static_cast<std::size_t>(B) * rstride);
        DeviceBuffer temp_buf(dev.device_id(), static_cast<std::size_t>(total_q) * sb);
        fill_pattern_u8_kernel<<<512, 256, 0, cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<std::uint8_t*>(swa_arena.data()), swa_arena.span().bytes, 0x38U);
        fill_pattern_u8_kernel<<<512, 256, 0, cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<std::uint8_t*>(temp_buf.data()), temp_buf.span().bytes, 0x38U);
        // Set UE8M0 scales in SWA slots to 0x7c (normal exponent, non-subnormal!)
        if (fmt.swa_kv_quant != context::KvQuantFormat::None) {
            const std::size_t sc_len = sb - D;
            CUDA_CHECK(cudaMemset2DAsync(reinterpret_cast<std::uint8_t*>(temp_buf.data()) + D, sb,
                                         0x7C, sc_len, total_q,
                                         cuda_stream_of(dev.compute_view())));
        }

        std::vector<std::int64_t> h_off(B);
        for (int s = 0; s < B; ++s) { h_off[s] = static_cast<std::int64_t>(s) * rstride; }
        auto d_off = DeviceI64::from_host(dev, {B}, h_off);

        std::vector<std::int32_t> h_pos(total_q), h_cu(B + 1, 0), h_trows(B);
        for (int s = 0; s < B; ++s) {
            h_trows[s]  = s;
            h_cu[s + 1] = h_cu[s] + T;
            const int F = L - T;
            for (int t = 0; t < T; ++t) { h_pos[s * T + t] = F + t; }
        }
        auto d_pos   = DeviceI32::from_host(dev, is_prefill ? std::initializer_list<int>{total_q}
                                                            : std::initializer_list<int>{T, B},
                                            h_pos);
        auto d_val   = DeviceI32::from_host(dev, {B}, std::vector<std::int32_t>(B, T));
        auto d_cu    = DeviceI32::from_host(dev, {B + 1}, h_cu);
        auto d_trows = DeviceI32::from_host(dev, {B}, h_trows);

        // Compressed KV track (only allocate physical pages touched by selected slots + small pool
        // so 128K x B=8 stays fast to allocate while having 100% realistic fragmented page table!)
        const std::uint32_t spp = fmt.page_tokens / 2U; // 16 compressed slots/page
        const int cq_max        = L / 2;
        const std::uint32_t max_gp =
            std::max<std::uint32_t>(1U, (static_cast<std::uint32_t>(cq_max) + spp - 1U) / spp);
        const std::uint32_t max_lp = std::max<std::uint32_t>(1U, (max_gp + cp - 1U) / cp);
        const std::size_t c_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? 256ULL
                : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ? 512ULL
                                                                                      : 1024ULL);
        const std::size_t s_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? 32ULL
                : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ? 4ULL
                                                                                      : 0ULL);
        const std::size_t c_off    = 0;
        const std::size_t s_off    = ((spp * c_rb) + 255ULL) & ~255ULL;
        const std::size_t ik_off   = s_off + (s_rb > 0 ? (((spp * s_rb) + 255ULL) & ~255ULL) : 0ULL);
        const std::size_t iks_off  = ik_off + (((spp * 128ULL) + 255ULL) & ~255ULL);
        const std::size_t p_stride = iks_off + 256ULL;

        std::vector<std::int32_t> h_sel_ids(static_cast<std::size_t>(total_q) * 512, -1);
        std::vector<std::int32_t> h_sel_cnt(total_q, 0);
        std::uint64_t total_comp_visits = 0;
        std::uint64_t unique_comp_slots = 0;
        std::uint64_t total_swa_visits  = 0;
        std::uint64_t unique_swa_slots  = 0;

        // Track unique physical pages needed across all sequences
        std::vector<std::int32_t> h_pt(static_cast<std::size_t>(B) * max_lp, 0);
        std::uint32_t phys_pages = 1;
        if (joint) {
            std::vector<std::uint8_t> page_used(static_cast<std::size_t>(B) * max_lp, 0);
            std::vector<std::uint8_t> slot_seen(static_cast<std::size_t>(B) * std::max(1, cq_max), 0);
            for (int s = 0; s < B; ++s) {
                for (int t = 0; t < T; ++t) {
                    const int q_idx = s * T + t;
                    const int qpos  = h_pos[q_idx];
                    const int cq    = (qpos + 1) / 2;
                    // Realistic local top-k count under CP: ~512 / cp_size
                    const int target_k = std::min(512 / cp, cq / cp);
                    int cnt            = 0;
                    if (target_k > 0) {
                        const int total_owned_pages = std::max(1, (cq / static_cast<int>(spp)) / cp);
                        int stride_s                = std::max(1, (cq - 1) / std::max(1, target_k * cp));
                        int cur_slot                = (t * 7 + s * 13) % std::max(1, cq);
                        std::vector<int> picked;
                        picked.reserve(target_k);
                        for (int attempt = 0; attempt < target_k * 4 && static_cast<int>(picked.size()) < target_k;
                             ++attempt) {
                            const int cand = (cur_slot + attempt * stride_s) % cq;
                            const std::uint32_t gp = static_cast<std::uint32_t>(cand) / spp;
                            if ((gp % static_cast<std::uint32_t>(cp)) != 0U) { continue; }
                            const std::uint32_t lp = gp / static_cast<std::uint32_t>(cp);
                            if (lp < max_lp) {
                                picked.push_back(cand);
                                page_used[static_cast<std::size_t>(s) * max_lp + lp] = 1U;
                                if (!slot_seen[static_cast<std::size_t>(s) * cq_max + cand]) {
                                    slot_seen[static_cast<std::size_t>(s) * cq_max + cand] = 1U;
                                    ++unique_comp_slots;
                                }
                            }
                            (void)total_owned_pages;
                        }
                        std::sort(picked.begin(), picked.end());
                        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
                        cnt = static_cast<int>(picked.size());
                        for (int i = 0; i < cnt; ++i) {
                            h_sel_ids[static_cast<std::size_t>(q_idx) * 512 + i] = picked[i];
                        }
                    }
                    h_sel_cnt[q_idx] = cnt;
                    total_comp_visits += cnt;
                }
            }
            phys_pages = 0;
            for (auto u : page_used) { phys_pages += (u != 0); }
            phys_pages = std::max(1U, phys_pages);
            // Scrambled bijective physical page mapping
            std::uint32_t mul = 17;
            while (phys_pages > 1 && std::gcd(mul, phys_pages) != 1U) { mul += 2; }
            std::uint32_t ord = 0;
            for (std::size_t i = 0; i < page_used.size(); ++i) {
                if (page_used[i]) {
                    const std::uint32_t phys = (ord++ * mul + phys_pages / 2) % phys_pages;
                    h_pt[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(phys) * p_stride) >> 8);
                }
            }
        }

        // Exact SWA visits & unique slots per sequence
        for (int s = 0; s < B; ++s) {
            const int F = L - T;
            std::set<int> seq_swa_pos;
            for (int t = 0; t < T; ++t) {
                const int qpos = F + t;
                const int lo   = std::max(0, qpos - 127);
                for (int p = lo; p <= qpos; ++p) {
                    if ((p % cp) == 0) {
                        ++total_swa_visits;
                        seq_swa_pos.insert(p);
                    }
                }
            }
            unique_swa_slots += seq_swa_pos.size();
        }

        DeviceBuffer comp_arena(dev.device_id(),
                                std::max<std::size_t>(256, static_cast<std::size_t>(phys_pages) * p_stride));
        if (joint) {
            fill_pattern_u8_kernel<<<1024, 256, 0, cuda_stream_of(dev.compute_view())>>>(
                reinterpret_cast<std::uint8_t*>(comp_arena.data()), comp_arena.span().bytes, 0x38U);
            if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
                CUDA_CHECK(cudaMemset2DAsync(reinterpret_cast<std::uint8_t*>(comp_arena.data()) + s_off,
                                             p_stride, 0x7C, spp * s_rb, phys_pages,
                                             cuda_stream_of(dev.compute_view())));
            }
        }
        auto d_pt      = DeviceI32::from_host(dev, {static_cast<int>(max_lp), B}, h_pt);
        auto d_sel_ids = DeviceI32::from_host(
            dev, is_prefill ? std::initializer_list<int>{512, total_q}
                            : std::initializer_list<int>{512, T, B},
            h_sel_ids);
        auto d_sel_cnt = DeviceI32::from_host(
            dev, is_prefill ? std::initializer_list<int>{total_q} : std::initializer_list<int>{T, B},
            h_sel_cnt);

        PagedKvTrackView tr{};
        tr.arena_base        = comp_arena.span();
        tr.page_table        = d_pt.tensor;
        tr.residency         = context::TrackResidency::DeviceResident;
        tr.block_tokens      = 32;
        tr.max_pages_per_seq = max_lp;
        tr.cp_rank           = 0;
        tr.cp_size           = static_cast<std::uint32_t>(cp);
        tr.record_bytes      = p_stride;
        tr.num_planes        = 4;
        tr.planes[0] = {c_off, spp * c_rb,
                        fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                            ? DType::FP4_E2M1
                            : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0
                                   ? DType::FP8_E4M3FN
                                   : DType::BF16),
                        fmt.compressed_kv_quant, 512, 1, 2, 1};
        tr.planes[1] = {s_off, spp * s_rb,
                        fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                            ? DType::FP8_E4M3FN
                            : DType::UE8M0,
                        fmt.compressed_kv_quant, s_rb > 0 ? static_cast<std::uint32_t>(s_rb) : 1U,
                        1, 2, 1};
        tr.planes[2] = {ik_off, spp * 128ULL,
                        fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                            ? DType::FP4_E2M1
                            : DType::FP8_E4M3FN,
                        fmt.index_k_quant, 128, 1, 2, 1};
        tr.planes[3] = {iks_off, 256, DType::UE8M0, fmt.index_k_quant,
                        fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0 ? 4U : 1U, 1,
                        2, 1};

        DeviceBuffer q_buf(dev.device_id(), static_cast<std::size_t>(total_q) * Hq * D * 2ULL);
        DeviceBuffer o_buf(dev.device_id(), static_cast<std::size_t>(total_q) * Hq * D * 2ULL);
        DeviceBuffer lse_buf(dev.device_id(), static_cast<std::size_t>(total_q) * Hq * 4ULL);
        DeviceBuffer sink_buf(dev.device_id(), static_cast<std::size_t>(Hq) * 4ULL);
        fill_bf16_fast(dev, q_buf.data(), static_cast<std::size_t>(total_q) * Hq * D, 77);
        bench::fill_f32_uniform_kernel<<<1, 64, 0, cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<float*>(sink_buf.data()), Hq, 88, -1.0F, 1.0F);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(dev.compute_view())));

        const std::size_t ws_cap =
            is_prefill ? csa2_attention_ragged_workspace_capacity_bytes(geom, fmt, total_q, total_q,
                                                                        B, B)
                       : csa2_attention_workspace_capacity_bytes(geom, fmt, B, T, T);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(256, ws_cap));
        WorkspaceArena ws(ws_buf.span());

        StateImageBatchView st{swa_arena.span(), d_off.tensor, d_off.tensor, rstride, B};
        StateFieldSlice fld{0, rstride, static_cast<std::size_t>(lslots) * sb, DType::U8, 1};
        Csa2SwaRingStateView before_v{st, fld, 0, 0, static_cast<std::uint32_t>(cp),
                                      134, D, fmt.swa_kv_quant};
        Csa2TempSwaBuffer tb{
            Tensor(temp_buf.span(), DType::U8,
                   is_prefill ? std::initializer_list<int>{static_cast<int>(sb), total_q}
                              : std::initializer_list<int>{static_cast<int>(sb), T, B}),
            {}, D, fmt.swa_kv_quant};
        Csa2CompressedTrackBinding cbind{tr, 0, 0};
        Csa2IndexerSelection sel{d_sel_ids.tensor, d_sel_cnt.tensor, {}, nullptr, nullptr};

        Tensor sink_t(sink_buf.span(), DType::FP32, {Hq});
        Tensor lse_t(lse_buf.span(), DType::FP32,
                     is_prefill ? std::initializer_list<int>{Hq, total_q}
                                : std::initializer_list<int>{Hq, T, B});
        Csa2AttentionOptions opts{};
        opts.attn_sink = &sink_t;
        opts.lse_out   = (cp > 1) ? &lse_t : nullptr;

        Tensor q_t(q_buf.span(), DType::BF16,
                   is_prefill ? std::initializer_list<int>{D, Hq, total_q}
                              : std::initializer_list<int>{D, Hq, T, B});
        Tensor o_t(o_buf.span(), DType::BF16,
                   is_prefill ? std::initializer_list<int>{D, Hq, total_q}
                              : std::initializer_list<int>{D, Hq, T, B});
        RaggedBatchView rb{d_cu.tensor, d_trows.tensor, d_pos.tensor, B, total_q, T};
        const auto exec = dev.compute_view();

        const double comp_slot_b = static_cast<double>(c_rb + s_rb);
        bench::WorkloadModel work{};
        work.read_bytes = static_cast<double>(total_q) * Hq * D * 2.0 +
                          static_cast<double>(unique_swa_slots) * static_cast<double>(sb) +
                          static_cast<double>(unique_comp_slots) * comp_slot_b +
                          (joint ? static_cast<double>(total_comp_visits) * 4.0 : 0.0);
        work.write_bytes = static_cast<double>(total_q) * Hq * D * 2.0 +
                           (cp > 1 ? static_cast<double>(total_q) * Hq * 4.0 : 0.0);
        work.flops = 4.0 * Hq * D * static_cast<double>(total_swa_visits + total_comp_visits);
        const bool uses_fp8_qk =
            (fmt_name == "fp8" && joint && total_q >= dev.multiprocessor_count());
        work.peak_tflops =
            uses_fp8_qk ? effective_peak_tflops(hw, common::KvCodecKind::Fp8G128, true)
                        : hw.bf16_f32_tflops;

        const std::string tag = is_prefill ? (joint ? "prefill_joint" : "prefill_swa")
                                           : (joint ? "dec_joint" : "dec_swa");
        const std::string cname = tag + "-B" + std::to_string(B) + "-T" + std::to_string(T) +
                                  "-L" + std::to_string(L) + "-cp" + std::to_string(cp);
        const std::string series =
            tag + "-B" + std::to_string(B) + "-T" + std::to_string(T) + "-cp" + std::to_string(cp);

        record_timed(series, cname, fmt_name, is_prefill ? T : L, B, T, L, work, [&] {
            if (is_prefill) {
                csa2_attention(q_t, before_v, tb, joint ? &cbind : nullptr, joint ? &sel : nullptr,
                               rb, geom, fmt, ws, o_t, exec, opts);
            } else {
                csa2_attention(q_t, before_v, tb, joint ? &cbind : nullptr, joint ? &sel : nullptr,
                               d_pos.tensor, d_val.tensor, d_trows.tensor, geom, fmt, ws, o_t, exec,
                               opts);
            }
        });
    }

    void run_case(const Case& c) {
        std::vector<std::string> fmts;
        if (c.format == "all") {
            fmts = {"nvfp4", "fp8"};
        } else {
            fmts = {c.format};
        }
        for (const auto& f : fmts) {
            if (cfg.format != "all" && cfg.format != f) { continue; }
            if (c.kind == "swa_prep") {
                run_swa_prepare(c, f);
            } else if (c.kind == "swa_commit") {
                run_swa_commit(c, f);
            } else if (c.kind == "attn_dec") {
                run_attention(c, f, false);
            } else if (c.kind == "attn_prefill") {
                run_attention(c, f, true);
            } else {
                throw std::invalid_argument("Unknown CSA2 bench kind: " + c.kind);
            }
        }
    }
};

inline void suite(Run run, const std::vector<Case>& cases) {
    if (!cases.empty()) {
        for (const auto& c : cases) { run.run_case(c); }
        return;
    }
    const bool full = (run.cfg.profile == "full");

    // 1. csa2_swa_prepare: T in {1, 6, 48, 2048, 4096}
    for (int t : {1, 6, 48, 2048, 4096}) { run.run_case({"swa_prep", "all", 1, t, 0, 1, 1}); }

    // 2. csa2_swa_commit: T in {1, 6, 48, 2048, 4096} (alias + CoW, CP=1 & CP=2)
    for (int t : {1, 6, 48, 2048, 4096}) {
        run.run_case({"swa_commit", "all", 1, t, 0, 1, 1}); // alias cp=1
        if (full || t == 6 || t == 2048) {
            run.run_case({"swa_commit", "all", 8, t, 0, 2, 0}); // CoW B=8 cp=2
        }
    }
    if (full) {
        run.run_case({"swa_commit", "all", 32, 2048, 0, 1, 0}); // Steady-state CoW B=32 cp=1 (~4.5 MiB)
    }

    // 3. Decode (T=1) & DSpark Verify (T=6): B in {1,2,4,8}, L in {1K,16K,128K}, cp in {1,2}
    for (int cp : {1, 2}) {
        for (int t : {1, 6}) {
            for (int b : {1, 2, 4, 8}) {
                for (int l : {1024, 16384, 131072}) {
                    if (!full && l == 1024 && (b == 2 || b == 4)) { continue; }
                    run.run_case({"attn_dec", "all", b, t, l, cp, 1});
                }
            }
        }
    }

    // 4. Prefill Ragged: T in {512, 2048, 4096}, L in {4K, 32K, 128K}, SWA-only & Joint SWA+512
    for (int mode : {0, 1}) {
        for (int t : {512, 2048, 4096}) {
            for (int l : {4096, 32768, 131072}) {
                if (mode == 0 && l != 4096) { continue; } // SWA-only depends only on T & W=128
                if (!full && mode == 1 && l == 4096 && t != 2048) { continue; }
                run.run_case({"attn_prefill", "all", 1, t, l, 1, mode});
            }
        }
    }
}

} // namespace ninfer::ops::bench_attn::csa2_bench
