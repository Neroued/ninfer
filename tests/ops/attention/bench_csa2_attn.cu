// Standalone cold-cache Roofline & Fused-Epilogue A/B benchmark for csa2_attention on DGX Spark (sm_121a).
// Uses >= 96 MiB (4x L2) rotating operand buffers + 96 MiB L2FlushContext + scrambled physical page tables.

#include "cuda_bridge.h"
#include "common/activation_packet_encoding.h"
#include "common/target_hardware.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/rope.h"

#include "../../../bench/ops/common/bench_harness.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;

namespace {

constexpr std::size_t kMinRotateBytes = 96ULL << 20; // >= 4x 24 MiB GB10 L2!

__global__ void fill_u8_pattern_kernel(std::uint8_t* __restrict__ dst, std::size_t n,
                                       std::uint8_t pat) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = pat;
    }
}

__global__ void fill_fp8_prng_kernel(std::uint8_t* __restrict__ dst, std::size_t n,
                                     std::uint64_t seed) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        const std::uint8_t b = static_cast<std::uint8_t>(x >> 32);
        // Signed finite E4M3 in ±[0.125, 1.875] (never NaN/Inf, realistic variance!)
        dst[i] = static_cast<std::uint8_t>((b & 0x80U) | (0x20U + (b & 0x1FU)));
    }
}

__global__ void fill_nvfp4_prng_kernel(std::uint8_t* __restrict__ dst, std::size_t n,
                                       std::uint64_t seed) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t x = (i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        // Every 8-bit byte encodes 2 valid finite E2M1 nibbles (no NaN/Inf in E2M1).
        dst[i] = static_cast<std::uint8_t>(x >> 32);
    }
}

struct BenchOpts {
    std::string mode   = "all"; // all|quick|decode|verify|prefill|swa_only|dspark|floor|dcp2|ab_fused
    std::string format = "all"; // all|nvfp4|fp8
    std::string single = "";    // kind,fmt,B,W,L,cp,mode (e.g. dec,nvfp4,8,1,131072,1,1)
    int warmup         = 5;
    int repeat         = 15;
    std::size_t flush_mib = 96;
    bool flat_kv       = false; // true = constant 0x38 KV (worst-case uniform flat softmax)
};

struct ResultRow {
    std::string group;
    std::string name;
    std::string fmt;
    int b = 0, w = 0, l = 0, cp = 1;
    double med_us = 0.0, min_us = 0.0, p95_us = 0.0;
    double rd_mb = 0.0, wr_mb = 0.0, flops_g = 0.0;
    double bw_gbs = 0.0, tflops = 0.0;
    double rf_bw_pct = 0.0, rf_comp_pct = 0.0, rf_pct = 0.0;
    double gate_pct = 0.0;
    const char* bound = "MEM";
    bool pass         = true;
    std::string note;
};

Csa2KvFormat parse_fmt(const std::string& s) {
    if (s == "nvfp4")    { return Csa2KvFormat::native_fp4_fp8(64); }
    if (s == "fp8")      { return Csa2KvFormat::fp8_pertoken_static_idx(64); }
    if (s == "fp8_g128") { return Csa2KvFormat::fp8_g128_unified(64); }
    if (s == "bf16")     { return Csa2KvFormat::unquantized_bf16(64); }
    throw std::invalid_argument("Unknown format: " + s);
}

__global__ void fill_f32_const_kernel(float* __restrict__ dst, std::size_t n, float val) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = val;
    }
}

struct OperandSlot {
    DeviceBuffer swa_arena;
    DeviceBuffer temp_buf;
    DeviceBuffer temp_scales;
    DeviceBuffer comp_arena;
    DeviceBuffer d_off;
    DeviceBuffer d_pos;
    DeviceBuffer d_val;
    DeviceBuffer d_cu;
    DeviceBuffer d_trows;
    DeviceBuffer d_pt;
    DeviceBuffer d_sel_ids;
    DeviceBuffer d_sel_cnt;
    DeviceBuffer d_floor;
    DeviceBuffer q_buf;
    DeviceBuffer o_buf;
    DeviceBuffer lse_buf;
    DeviceBuffer sink_buf;
    DeviceBuffer ws_buf;
    DeviceBuffer pkt_buf;
    DeviceBuffer pkt_scratch;

    std::size_t rstride    = 0;
    std::size_t ring_bytes = 0;
    std::size_t sb         = 0;
    std::size_t temp_rb    = 0;
    int lslots             = 0;
    PagedKvTrackView tr{};
};

struct WorkloadSpec {
    std::string group;
    std::string name;
    std::string fmt_name;
    int B               = 1;
    int W               = 1;
    int L               = 32768;
    int cp_size         = 1;
    int cp_rank         = 0;
    bool is_ragged      = false;
    bool joint          = true;
    bool bidir_temp     = false;
    bool use_floor      = false;
    bool empty_tail_seg = false;
    bool use_inv_rope   = false;
    std::uint32_t pkt_tag = 0; // 0 = disabled, kPktTagFp8RowA8, kPktTagMxfp8A8
    bool empty_out      = false;
    bool flat_kv        = false;
    double gate_pct     = 80.0;
    double comp_peak_tf = 245.4;
};

struct BuiltWorkload {
    WorkloadSpec sp{};
    Csa2Geometry geom{};
    Csa2KvFormat fmt{};
    int num_seqs   = 1;
    int total_q    = 1;
    double rd_bytes = 0.0;
    double wr_bytes = 0.0;
    double flops    = 0.0;
    int num_slots   = 1;
    std::vector<OperandSlot> slots;
    ActivationPacketPlan pkt_plan{};
    RopeSpec inv_rope{};

    // Host templates for cloning into rotating slots
    void build(DeviceContext& dev, const WorkloadSpec& spec) {
        sp                  = spec;
        fmt                 = parse_fmt(spec.fmt_name);
        geom                = Csa2Geometry{};
        geom.compress_ratio = spec.joint ? 2 : 0;
        const int Hq        = geom.query_heads;
        const int D         = geom.head_dim;
        const int B         = spec.B;
        const int W         = spec.W;
        const int L         = std::max(spec.L, W);
        const int cp        = spec.cp_size;
        const int rank      = spec.cp_rank;
        total_q             = B * W;
        num_seqs            = spec.is_ragged && spec.empty_tail_seg ? (B + 1) : B;
        const bool swa_planar     = Csa2KvFormat::swa_is_planar(fmt.swa_kv_quant);
        const std::size_t sb      = fmt.swa_slot_bytes(D);
        const std::size_t temp_rb = swa_planar ? fmt.swa_code_row_bytes(D) : sb;
        const int lslots          = geom.local_swa_ring_slots(cp);
        const std::size_t rbytes  = fmt.swa_layer_bytes(D, lslots);
        const std::size_t rstride = (rbytes + 255ULL) & ~255ULL;

        std::vector<std::int64_t> h_off(num_seqs);
        for (int s = 0; s < num_seqs; ++s) { h_off[s] = static_cast<std::int64_t>(s) * rstride; }

        std::vector<std::int32_t> h_pos(total_q), h_cu(num_seqs + 1, 0), h_trows(num_seqs, 0);
        std::vector<std::int32_t> h_floor(num_seqs, 0);
        for (int s = 0; s < B; ++s) {
            h_trows[s]  = s;
            h_cu[s + 1] = h_cu[s] + W;
            const int F = L - W;
            for (int t = 0; t < W; ++t) { h_pos[s * W + t] = F + t; }
            if (spec.use_floor) { h_floor[s] = std::max(0, F - 64); }
        }
        if (num_seqs > B) {
            h_cu[B + 1] = h_cu[B]; // Empty trailing segment!
            h_trows[B]  = 0;
        }
        std::vector<std::int32_t> h_val(B, W);

        // Compressed KV track with exact L page table & scrambled bijective physical pages
        const std::uint32_t spp = fmt.page_tokens / 2U;
        const int cq_max        = L / 2;
        const std::uint32_t max_gp =
            std::max<std::uint32_t>(1U, (static_cast<std::uint32_t>(cq_max) + spp - 1U) / spp);
        const std::uint32_t max_lp = std::max<std::uint32_t>(1U, (max_gp + cp - 1U) / cp);
        const bool comp_fp8 =
            fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ||
            fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32;
        const std::size_t c_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? 256ULL
                : (comp_fp8 ? 512ULL : 1024ULL);
        const std::size_t s_rb =
            fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                ? 32ULL
                : (comp_fp8 ? 4ULL : 0ULL);
        const std::size_t ik_rb =
            fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0 ? 64ULL : 128ULL;
        const std::size_t iks_rb =
            fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                ? 4ULL
                : (fmt.index_k_quant == context::KvQuantFormat::Fp8Group128Ue8m0 ? 1ULL : 0ULL);
        const std::size_t c_off   = 0;
        const std::size_t s_off   = ((spp * c_rb) + 255ULL) & ~255ULL;
        const std::size_t ik_off  = s_off + (s_rb > 0 ? (((spp * s_rb) + 255ULL) & ~255ULL) : 0ULL);
        const std::size_t iks_off = ik_off + (((spp * ik_rb) + 255ULL) & ~255ULL);
        const std::size_t p_stride =
            iks_off + (iks_rb > 0 ? (((spp * iks_rb) + 255ULL) & ~255ULL) : 0ULL);

        std::vector<std::int32_t> h_sel_ids(static_cast<std::size_t>(total_q) * 512, -1);
        std::vector<std::int32_t> h_sel_cnt(total_q, 0);
        std::vector<std::int32_t> h_pt(static_cast<std::size_t>(B) * max_lp, 0);

        std::uint64_t total_comp_visits = 0;
        std::uint64_t unique_comp_slots = 0;
        std::uint64_t total_swa_visits  = 0;
        std::uint64_t unique_swa_slots  = 0;
        std::uint32_t phys_pages        = 1;

        if (spec.joint) {
            std::vector<std::uint8_t> page_used(static_cast<std::size_t>(B) * max_lp, 0);
            for (int s = 0; s < B; ++s) {
                std::unordered_set<int> seq_comp_seen;
                seq_comp_seen.reserve(4096);
                for (int t = 0; t < W; ++t) {
                    const int q_idx    = s * W + t;
                    const int qpos     = h_pos[q_idx];
                    const int cq       = (qpos + 1) / 2;
                    const int target_k = std::min(512 / cp, cq / cp);
                    int cnt            = 0;
                    if (target_k > 0) {
                        const int stride_s = std::max(1, (cq - 1) / std::max(1, target_k * cp));
                        const int cur_slot = (t * 7 + s * 13) % std::max(1, cq);
                        std::vector<int> picked;
                        picked.reserve(target_k);
                        for (int attempt = 0;
                             attempt < target_k * 4 && static_cast<int>(picked.size()) < target_k;
                             ++attempt) {
                            const int cand         = (cur_slot + attempt * stride_s) % cq;
                            const std::uint32_t gp = static_cast<std::uint32_t>(cand) / spp;
                            if ((gp % static_cast<std::uint32_t>(cp)) !=
                                static_cast<std::uint32_t>(rank)) {
                                continue;
                            }
                            const std::uint32_t lp = gp / static_cast<std::uint32_t>(cp);
                            if (lp < max_lp) {
                                picked.push_back(cand);
                                page_used[static_cast<std::size_t>(s) * max_lp + lp] = 1U;
                                seq_comp_seen.insert(cand);
                            }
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
                unique_comp_slots += seq_comp_seen.size();
            }
            phys_pages = 0;
            for (auto u : page_used) { phys_pages += (u != 0); }
            phys_pages = std::max(1U, phys_pages);
            std::uint32_t mul = 17;
            while (phys_pages > 1 && std::gcd(mul, phys_pages) != 1U) { mul += 2; }
            std::uint32_t ord = 0;
            for (std::size_t i = 0; i < page_used.size(); ++i) {
                if (page_used[i]) {
                    const std::uint32_t phys = (ord++ * mul + phys_pages / 2) % phys_pages;
                    h_pt[i] = static_cast<std::int32_t>(
                        (static_cast<std::uint64_t>(phys) * p_stride) >> 8);
                }
            }
        }

        // Exact SWA visits & unique slots
        for (int s = 0; s < B; ++s) {
            const int F  = L - W;
            const int fl = h_floor[s];
            std::unordered_set<int> seq_swa;
            seq_swa.reserve(W + 140);
            for (int t = 0; t < W; ++t) {
                const int qpos = F + t;
                const int lo =
                    spec.bidir_temp ? std::max(fl, std::max(0, F - 128))
                                    : std::max(fl, std::max(0, qpos - 127));
                const int hi = spec.bidir_temp ? (F + W - 1) : qpos;
                for (int p = lo; p <= hi; ++p) {
                    if ((p % cp) == rank) {
                        ++total_swa_visits;
                        seq_swa.insert(p);
                    }
                }
            }
            unique_swa_slots += seq_swa.size();
        }

        // Exact minimal algorithmic byte & FLOP accounting (ZERO padding inflation!)
        const double comp_slot_b = static_cast<double>(c_rb + s_rb);
        rd_bytes = static_cast<double>(total_q) * Hq * D * 2.0 +
                   static_cast<double>(unique_swa_slots) * static_cast<double>(sb) +
                   static_cast<double>(unique_comp_slots) * comp_slot_b +
                   (spec.joint ? (static_cast<double>(total_comp_visits) * 4.0 +
                                  static_cast<double>(total_q) * 4.0)
                               : 0.0);
        if (spec.pkt_tag != 0 && spec.empty_out) {
            const int ptoks = 8 * total_q;
            const auto sub = common::compute_standard_packet_subbuffers(spec.pkt_tag, ptoks, 4096);
            wr_bytes       = static_cast<double>(sub.code_bytes + sub.scale_bytes);
        } else {
            wr_bytes = static_cast<double>(total_q) * Hq * D * 2.0 +
                       (cp > 1 ? static_cast<double>(total_q) * Hq * 4.0 : 0.0);
        }
        flops = 4.0 * Hq * D * static_cast<double>(total_swa_visits + total_comp_visits);

        // Build inverse_rope & out_packet plan if enabled
        inv_rope               = RopeSpec{};
        inv_rope.layout        = RopeLayout::Interleaved;
        inv_rope.rotary_dim    = 64;
        inv_rope.rotary_offset = 448;
        inv_rope.theta         = 160000.0F;
        inv_rope.inverse       = true;

        std::size_t pkt_bytes = 256ULL;
        if (spec.pkt_tag != 0) {
            const int ptoks = 8 * total_q;
            const auto sub  = common::compute_standard_packet_subbuffers(spec.pkt_tag, ptoks, 4096);
            pkt_plan.packet_bytes        = sub.quant_bytes;
            pkt_plan.opaque_encoding_tag = common::encode_packet_tag(spec.pkt_tag);
            pkt_plan.aliases_bf16        = !spec.empty_out;
            pkt_plan.requires_bf16       = !spec.empty_out;
            pkt_bytes                    = std::max<std::size_t>(256ULL, sub.quant_bytes);
        }

        const std::size_t comp_arena_b =
            std::max<std::size_t>(256ULL, static_cast<std::size_t>(phys_pages) * p_stride);
        const std::size_t swa_arena_b = static_cast<std::size_t>(num_seqs) * rstride;
        const std::size_t temp_b      = static_cast<std::size_t>(total_q) * temp_rb;
        const std::size_t temp_sc_b   = swa_planar ? static_cast<std::size_t>(total_q) * 4ULL : 256ULL;
        const std::size_t q_bytes     = static_cast<std::size_t>(total_q) * Hq * D * 2ULL;
        const std::size_t ws_cap =
            spec.is_ragged ? csa2_attention_ragged_workspace_capacity_bytes(geom, fmt, total_q,
                                                                            total_q, num_seqs,
                                                                            num_seqs)
                           : csa2_attention_workspace_capacity_bytes(geom, fmt, B, W, W);

        const std::size_t slot_footprint = swa_arena_b + temp_b + comp_arena_b + q_bytes * 2ULL;
        // Rotate across >= 96 MiB (4x L2) capped reasonably at 16 slots so memory stays modest.
        num_slots = static_cast<int>(std::clamp<std::size_t>(
            (kMinRotateBytes + slot_footprint - 1ULL) / std::max<std::size_t>(1ULL, slot_footprint),
            1ULL, 16ULL));
        // If single slot is small (e.g., B=1 W=1 ~1 MB), still cap at 16 slots + 96 MiB L2Flush every sample!
        //Wait: to guarantee rotating buffers alone >= 96 MiB even for small shapes, allow up to 128 slots!
        num_slots = static_cast<int>(std::clamp<std::size_t>(
            (kMinRotateBytes + slot_footprint - 1ULL) / std::max<std::size_t>(1ULL, slot_footprint),
            2ULL, 128ULL));
        // Cap total allocation to <= 2.5 GiB
        while (num_slots > 1 && static_cast<std::size_t>(num_slots) * (slot_footprint + ws_cap) >
                                    (2560ULL << 20)) {
            --num_slots;
        }

        auto stream = cuda_stream_of(dev.compute_view());
        slots.clear();
        slots.reserve(static_cast<std::size_t>(num_slots));
        for (int si = 0; si < num_slots; ++si) {
            OperandSlot st{};
            st.rstride     = rstride;
            st.ring_bytes  = rbytes;
            st.sb          = sb;
            st.temp_rb     = temp_rb;
            st.lslots      = lslots;
            st.swa_arena   = DeviceBuffer(dev.device_id(), swa_arena_b);
            st.temp_buf    = DeviceBuffer(dev.device_id(), temp_b);
            st.temp_scales = DeviceBuffer(dev.device_id(), temp_sc_b);
            st.comp_arena  = DeviceBuffer(dev.device_id(), comp_arena_b);
            st.d_off      = DeviceBuffer(dev.device_id(), h_off.size() * sizeof(std::int64_t));
            st.d_pos      = DeviceBuffer(dev.device_id(), h_pos.size() * sizeof(std::int32_t));
            st.d_val      = DeviceBuffer(dev.device_id(), h_val.size() * sizeof(std::int32_t));
            st.d_cu       = DeviceBuffer(dev.device_id(), h_cu.size() * sizeof(std::int32_t));
            st.d_trows    = DeviceBuffer(dev.device_id(), h_trows.size() * sizeof(std::int32_t));
            st.d_pt       = DeviceBuffer(dev.device_id(), h_pt.size() * sizeof(std::int32_t));
            st.d_sel_ids  = DeviceBuffer(dev.device_id(), h_sel_ids.size() * sizeof(std::int32_t));
            st.d_sel_cnt  = DeviceBuffer(dev.device_id(), h_sel_cnt.size() * sizeof(std::int32_t));
            st.d_floor    = DeviceBuffer(dev.device_id(), h_floor.size() * sizeof(std::int32_t));
            st.q_buf      = DeviceBuffer(dev.device_id(), q_bytes);
            st.o_buf      = DeviceBuffer(dev.device_id(), q_bytes);
            st.lse_buf    = DeviceBuffer(dev.device_id(), static_cast<std::size_t>(total_q) * Hq * 4ULL);
            st.sink_buf   = DeviceBuffer(dev.device_id(), static_cast<std::size_t>(Hq) * 4ULL);
            st.ws_buf     = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256ULL, ws_cap));
            st.pkt_buf    = DeviceBuffer(dev.device_id(), pkt_bytes);
            st.pkt_scratch = DeviceBuffer(dev.device_id(), 256ULL);

            if (spec.flat_kv) {
                fill_u8_pattern_kernel<<<256, 256, 0, stream>>>(
                    reinterpret_cast<std::uint8_t*>(st.swa_arena.data()), swa_arena_b, 0x38U);
                fill_u8_pattern_kernel<<<256, 256, 0, stream>>>(
                    reinterpret_cast<std::uint8_t*>(st.temp_buf.data()), temp_b, 0x38U);
            } else {
                fill_fp8_prng_kernel<<<256, 256, 0, stream>>>(
                    reinterpret_cast<std::uint8_t*>(st.swa_arena.data()), swa_arena_b,
                    101ULL + si);
                fill_fp8_prng_kernel<<<256, 256, 0, stream>>>(
                    reinterpret_cast<std::uint8_t*>(st.temp_buf.data()), temp_b, 202ULL + si);
            }
            if (swa_planar) {
                const float sc_val = spec.flat_kv ? 0.125F : 1.0F;
                fill_f32_const_kernel<<<std::min(256, (total_q + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<float*>(st.temp_scales.data()), static_cast<std::size_t>(total_q),
                    sc_val);
                const std::size_t ring_sc_off = fmt.swa_ring_scale_offset_bytes(D, lslots);
                for (int s_i = 0; s_i < num_seqs; ++s_i) {
                    fill_f32_const_kernel<<<1, 256, 0, stream>>>(
                        reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(st.swa_arena.data()) +
                                                 static_cast<std::size_t>(s_i) * rstride + ring_sc_off),
                        static_cast<std::size_t>(lslots), sc_val);
                }
            } else if (fmt.swa_kv_quant != context::KvQuantFormat::None) {
                // Realistic unit-scale UE8M0 (0x7F = 1.0) in prng mode; 0x7C in flat-kv mode.
                const int swa_sc = spec.flat_kv ? 0x7C : 0x7F;
                CUDA_CHECK(cudaMemset2DAsync(reinterpret_cast<std::uint8_t*>(st.temp_buf.data()) + D,
                                             sb, swa_sc, sb - D, total_q, stream));
                for (int s_i = 0; s_i < num_seqs; ++s_i) {
                    CUDA_CHECK(cudaMemset2DAsync(
                        reinterpret_cast<std::uint8_t*>(st.swa_arena.data()) +
                            static_cast<std::size_t>(s_i) * rstride + D,
                        sb, swa_sc, sb - D, lslots, stream));
                }
            }
            if (spec.joint) {
                if (spec.flat_kv) {
                    fill_u8_pattern_kernel<<<512, 256, 0, stream>>>(
                        reinterpret_cast<std::uint8_t*>(st.comp_arena.data()), comp_arena_b, 0x38U);
                } else if (fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
                    fill_nvfp4_prng_kernel<<<512, 256, 0, stream>>>(
                        reinterpret_cast<std::uint8_t*>(st.comp_arena.data()), comp_arena_b,
                        303ULL + si);
                    // Positive finite E4M3 scales (0x38 = 1.0) in scale plane!
                    CUDA_CHECK(cudaMemset2DAsync(
                        reinterpret_cast<std::uint8_t*>(st.comp_arena.data()) + s_off, p_stride,
                        0x38, spp * s_rb, phys_pages, stream));
                } else {
                    fill_fp8_prng_kernel<<<512, 256, 0, stream>>>(
                        reinterpret_cast<std::uint8_t*>(st.comp_arena.data()), comp_arena_b,
                        303ULL + si);
                }
                if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
                    const int comp_sc = spec.flat_kv ? 0x7C : 0x7F;
                    CUDA_CHECK(cudaMemset2DAsync(
                        reinterpret_cast<std::uint8_t*>(st.comp_arena.data()) + s_off, p_stride,
                        comp_sc, spp * s_rb, phys_pages, stream));
                } else if (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
                    const float comp_sc = spec.flat_kv ? 0.125F : 1.0F;
                    for (std::uint32_t pg = 0; pg < phys_pages; ++pg) {
                        fill_f32_const_kernel<<<1, 64, 0, stream>>>(
                            reinterpret_cast<float*>(
                                reinterpret_cast<std::uint8_t*>(st.comp_arena.data()) +
                                static_cast<std::size_t>(pg) * p_stride + s_off),
                            spp, comp_sc);
                    }
                }
            }
            const float q_lo = spec.flat_kv ? -0.5F : -1.73F;
            const float q_hi = spec.flat_kv ? 0.5F : 1.73F;
            fill_bf16_uniform_kernel<<<256, 256, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(st.q_buf.data()),
                static_cast<std::size_t>(total_q) * Hq * D, 77ULL + si, q_lo, q_hi);
            fill_f32_uniform_kernel<<<1, 64, 0, stream>>>(
                reinterpret_cast<float*>(st.sink_buf.data()), Hq, 88ULL + si, -1.0F, 1.0F);

            CUDA_CHECK(cudaMemcpyAsync(st.d_off.data(), h_off.data(), h_off.size() * 8,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_pos.data(), h_pos.data(), h_pos.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_val.data(), h_val.data(), h_val.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_cu.data(), h_cu.data(), h_cu.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_trows.data(), h_trows.data(), h_trows.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_pt.data(), h_pt.data(), h_pt.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_sel_ids.data(), h_sel_ids.data(), h_sel_ids.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_sel_cnt.data(), h_sel_cnt.data(), h_sel_cnt.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.d_floor.data(), h_floor.data(), h_floor.size() * 4,
                                       cudaMemcpyHostToDevice, stream));

            st.tr.arena_base        = st.comp_arena.span();
            st.tr.page_table        = Tensor(st.d_pt.span(), DType::I32,
                                             {static_cast<int>(max_lp), B});
            st.tr.residency         = context::TrackResidency::DeviceResident;
            st.tr.block_tokens      = fmt.page_tokens;
            st.tr.max_pages_per_seq = max_lp;
            st.tr.cp_rank           = static_cast<std::uint32_t>(rank);
            st.tr.cp_size           = static_cast<std::uint32_t>(cp);
            st.tr.record_bytes      = p_stride;
            st.tr.num_planes        = fmt.planes_per_group();
            st.tr.planes[0] = {c_off, spp * c_rb,
                               fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                   ? DType::FP4_E2M1
                                   : (comp_fp8 ? DType::FP8_E4M3FN : DType::BF16),
                               fmt.compressed_kv_quant, 512, 1, 2, 1};
            st.tr.planes[1] = {s_off, spp * s_rb,
                               fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                   ? DType::FP8_E4M3FN
                                   : (fmt.compressed_kv_quant ==
                                              context::KvQuantFormat::Fp8PerTokenFp32
                                          ? DType::FP32
                                          : DType::UE8M0),
                               fmt.compressed_kv_quant,
                               fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32
                                   ? 1U
                                   : (s_rb > 0 ? static_cast<std::uint32_t>(s_rb) : 1U),
                               1, 2, 1};
            st.tr.planes[2] = {ik_off, spp * ik_rb,
                               fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                                   ? DType::FP4_E2M1
                                   : DType::FP8_E4M3FN,
                               fmt.index_k_quant, 128, 1, 2, 1};
            if (st.tr.num_planes > 3U) {
                st.tr.planes[3] = {iks_off, spp * iks_rb, DType::UE8M0, fmt.index_k_quant,
                                   fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                                       ? 4U
                                       : 1U,
                                   1, 2, 1};
            }

            slots.push_back(std::move(st));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void launch_slot(int si, const ExecutionView& exec, bool force_unfused_epilogue = false) {
        auto& st      = slots[static_cast<std::size_t>(si)];
        const int Hq  = geom.query_heads;
        const int D   = geom.head_dim;
        const int B   = sp.B;
        const int W   = sp.W;
        const int cp  = sp.cp_size;
        const int rnk = sp.cp_rank;

        Tensor off_t(st.d_off.span(), DType::I64, {num_seqs});
        StateImageBatchView state{st.swa_arena.span(), off_t, off_t, st.rstride, num_seqs};
        StateFieldSlice fld{0, st.rstride, st.ring_bytes, DType::U8, 1};
        Csa2SwaRingStateView before_v{state, fld, 0, static_cast<std::uint32_t>(rnk),
                                      static_cast<std::uint32_t>(cp), 134, D, fmt.swa_kv_quant};
        const bool swa_planar = Csa2KvFormat::swa_is_planar(fmt.swa_kv_quant);
        Tensor temp_sc_t =
            swa_planar
                ? Tensor(st.temp_scales.span(), DType::FP32,
                         sp.is_ragged ? std::initializer_list<int>{total_q}
                                      : std::initializer_list<int>{W, B})
                : Tensor{};
        Csa2TempSwaBuffer tb{
            Tensor(st.temp_buf.span(), DType::U8,
                   sp.is_ragged ? std::initializer_list<int>{static_cast<int>(st.temp_rb), total_q}
                                : std::initializer_list<int>{static_cast<int>(st.temp_rb), W, B}),
            temp_sc_t, D, fmt.swa_kv_quant};
        Csa2CompressedTrackBinding cbind{st.tr, 0, 0};
        Tensor sel_ids_t(st.d_sel_ids.span(), DType::I32,
                         sp.is_ragged ? std::initializer_list<int>{512, total_q}
                                      : std::initializer_list<int>{512, W, B});
        Tensor sel_cnt_t(st.d_sel_cnt.span(), DType::I32,
                         sp.is_ragged ? std::initializer_list<int>{total_q}
                                      : std::initializer_list<int>{W, B});
        Csa2IndexerSelection sel{sel_ids_t, sel_cnt_t, {}, nullptr, nullptr};

        Tensor sink_t(st.sink_buf.span(), DType::FP32, {Hq});
        Tensor floor_t(st.d_floor.span(), DType::I32, {num_seqs});
        Tensor lse_t(st.lse_buf.span(), DType::FP32,
                     sp.is_ragged ? std::initializer_list<int>{Hq, total_q}
                                  : std::initializer_list<int>{Hq, W, B});

        Tensor q_t(st.q_buf.span(), DType::BF16,
                   sp.is_ragged ? std::initializer_list<int>{D, Hq, total_q}
                                : std::initializer_list<int>{D, Hq, W, B});
        Tensor o_full_t(st.o_buf.span(), DType::BF16,
                        sp.is_ragged ? std::initializer_list<int>{D, Hq, total_q}
                                     : std::initializer_list<int>{D, Hq, W, B});
        Tensor o_arg_t = (!force_unfused_epilogue && sp.pkt_tag != 0 && sp.empty_out)
                             ? Tensor{}
                             : o_full_t;

        ActivationPacket pkt{};
        if (sp.pkt_tag != 0) {
            pkt.opaque_storage      = st.pkt_buf.span();
            pkt.opaque_encoding_tag = pkt_plan.opaque_encoding_tag;
            pkt.k                   = 4096;
            pkt.tokens              = 8 * total_q;
        }

        Csa2AttentionOptions opts{};
        opts.attn_sink             = (rnk == 0) ? &sink_t : nullptr;
        opts.swa_valid_floor       = sp.use_floor ? &floor_t : nullptr;
        opts.bidirectional_temp_kv = sp.bidir_temp;
        opts.lse_out               = (cp > 1) ? &lse_t : nullptr;
        if (!force_unfused_epilogue) {
            opts.inverse_rope = sp.use_inv_rope ? &inv_rope : nullptr;
            opts.out_plan     = (sp.pkt_tag != 0) ? &pkt_plan : nullptr;
            opts.out_packet   = (sp.pkt_tag != 0) ? &pkt : nullptr;
        }

        WorkspaceArena ws(st.ws_buf.span());
        if (sp.is_ragged) {
            Tensor cu_t(st.d_cu.span(), DType::I32, {num_seqs + 1});
            Tensor tr_t(st.d_trows.span(), DType::I32, {num_seqs});
            Tensor pos_t(st.d_pos.span(), DType::I32, {total_q});
            RaggedBatchView rb{cu_t, tr_t, pos_t, num_seqs, total_q, W};
            csa2_attention(q_t, before_v, tb, sp.joint ? &cbind : nullptr,
                           sp.joint ? &sel : nullptr, rb, geom, fmt, ws, o_arg_t, exec, opts);
        } else {
            Tensor pos_t(st.d_pos.span(), DType::I32, {W, B});
            Tensor val_t(st.d_val.span(), DType::I32, {B});
            Tensor tr_t(st.d_trows.span(), DType::I32, {B});
            csa2_attention(q_t, before_v, tb, sp.joint ? &cbind : nullptr,
                           sp.joint ? &sel : nullptr, pos_t, val_t, tr_t, geom, fmt, ws, o_arg_t,
                           exec, opts);
        }

        if (force_unfused_epilogue) {
            if (sp.use_inv_rope) {
                Tensor pos_1d(st.d_pos.span(), DType::I32, {total_q});
                Tensor o_3d = o_full_t.view({D, Hq, total_q});
                rope(pos_1d, inv_rope, o_3d, exec);
            }
            if (sp.pkt_tag != 0) {
                Tensor o_flat = o_full_t.view({4096, 8 * total_q});
                WorkspaceArena pws(st.pkt_scratch.span());
                prepare_activation_packet(o_flat, pkt_plan, pkt, pws, exec);
            }
        }
    }
};

TimingStats measure_rotating_cold(DeviceContext& dev, L2FlushContext& flush, BuiltWorkload& wl,
                                  int warmup, int repeat, bool force_unfused = false) {
    const auto exec = dev.compute_view();
    MeasureConfig mcfg{};
    mcfg.cache            = CacheProtocol::ColdPerCall;
    mcfg.timing           = TimingMode::GraphBody;
    mcfg.warmup           = warmup;
    mcfg.repeat           = repeat;
    mcfg.calls_per_sample = 1;

    std::vector<CapturedGraphRunner> runners;
    runners.reserve(static_cast<std::size_t>(wl.num_slots));
    for (int si = 0; si < wl.num_slots; ++si) {
        runners.push_back(CapturedGraphRunner::capture(
            dev, mcfg, [&] { wl.launch_slot(si, exec, force_unfused); }, si == 0));
    }

    flush.evict_host_cache_once();
    int cursor = 0;
    const int w = std::max(warmup, 3);
    for (int i = 0; i < w; ++i) {
        (void)runners[static_cast<std::size_t>(cursor % wl.num_slots)].sample_once(flush);
        ++cursor;
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeat));
    for (int i = 0; i < repeat; ++i) {
        samples.push_back(
            runners[static_cast<std::size_t>(cursor % wl.num_slots)].sample_once(flush));
        ++cursor;
    }
    return CapturedGraphRunner::summarize_samples(samples);
}

ResultRow run_one(DeviceContext& dev, L2FlushContext& flush, const common::ChipHardwareProfile& hw,
                  const BenchOpts& opts, WorkloadSpec sp) {
    sp.flat_kv = opts.flat_kv;
    BuiltWorkload wl;
    wl.build(dev, sp);
    const auto ts = measure_rotating_cold(dev, flush, wl, opts.warmup, opts.repeat, false);

    const double total_b = wl.rd_bytes + wl.wr_bytes;
    const double t_rd_us = (wl.rd_bytes / 1e9) / hw.hbm_bw_gbps * 1e6;
    const double t_wr_us = (wl.wr_bytes / 1e9) / hw.hbm_write_bw_gbps * 1e6;
    const double t_mem_us = t_rd_us + t_wr_us;
    const double t_cmp_us = (wl.flops / 1e12) / sp.comp_peak_tf * 1e6;
    const double t_roof_us = std::max({t_mem_us, t_cmp_us, hw.launch_overhead_us});

    ResultRow r{};
    r.group       = sp.group;
    r.name        = sp.name;
    r.fmt         = sp.fmt_name;
    r.b           = sp.B;
    r.w           = sp.W;
    r.l           = sp.L;
    r.cp          = sp.cp_size;
    r.med_us      = ts.median_us;
    r.min_us      = ts.min_us;
    r.p95_us      = ts.p95_us;
    r.rd_mb       = wl.rd_bytes / 1e6;
    r.wr_mb       = wl.wr_bytes / 1e6;
    r.flops_g     = wl.flops / 1e9;
    r.bw_gbs      = (total_b / 1e9) / (ts.median_us * 1e-6);
    r.tflops      = (wl.flops / 1e12) / (ts.median_us * 1e-6);
    // Cold UMA read/write weighted RF%: t_mem_us / med_us (equivalent to total_b / effective_hw_bw)
    r.rf_bw_pct   = 100.0 * t_mem_us / ts.median_us;
    r.rf_comp_pct = 100.0 * t_cmp_us / ts.median_us;
    r.rf_pct      = 100.0 * t_roof_us / ts.median_us;
    r.gate_pct    = sp.gate_pct;
    r.bound       = (t_cmp_us > t_mem_us) ? "COMP" : "MEM";
    r.pass        = (r.rf_pct >= sp.gate_pct);

    char nbuf[128];
    std::snprintf(nbuf, sizeof(nbuf), "rot=%d rd=%.2fMB wr=%.2fMB GFLOP=%.2f p95=%.1f",
                  wl.num_slots, r.rd_mb, r.wr_mb, r.flops_g, r.p95_us);
    r.note = nbuf;

    std::printf("%-10s %-34s %-5s %8.2f %7.1f %7.2f %6.1f%% %6.1f%% %6.1f%% %-4s %4s  %s\n",
                r.group.c_str(), r.name.c_str(), r.fmt.c_str(), r.med_us, r.bw_gbs, r.tflops,
                r.rf_bw_pct, r.rf_comp_pct, r.rf_pct, r.bound, r.pass ? "PASS" : "LAG",
                r.note.c_str());
    std::fflush(stdout);
    return r;
}

void run_ab_fused(DeviceContext& dev, L2FlushContext& flush, const BenchOpts& opts,
                  const std::string& fmt_name, std::uint32_t pkt_tag, const char* tag_name, int B,
                  int W, int L, bool is_ragged) {
    WorkloadSpec sp{};
    sp.group        = "ab_fused";
    sp.name         = std::string(is_ragged ? "prefill" : "dec") + "-B" + std::to_string(B) +
                      "-W" + std::to_string(W) + "-L" + std::to_string(L) + "-" + tag_name;
    sp.fmt_name     = fmt_name;
    sp.B            = B;
    sp.W            = W;
    sp.L            = L;
    sp.is_ragged    = is_ragged;
    sp.joint        = true;
    sp.use_inv_rope = true;
    sp.pkt_tag      = pkt_tag;
    sp.empty_out    = true;
    sp.flat_kv      = opts.flat_kv;

    BuiltWorkload wl;
    wl.build(dev, sp);
    const auto exec = dev.compute_view();
    MeasureConfig mcfg{};
    mcfg.cache            = CacheProtocol::ColdPerCall;
    mcfg.timing           = TimingMode::GraphBody;
    mcfg.warmup           = opts.warmup;
    mcfg.repeat           = opts.repeat;
    mcfg.calls_per_sample = 1;

    // Interleaved A/B/B/A across rotating slots to cancel clock drift
    std::vector<CapturedGraphRunner> run_unfused, run_fused;
    run_unfused.reserve(static_cast<std::size_t>(wl.num_slots));
    run_fused.reserve(static_cast<std::size_t>(wl.num_slots));
    for (int si = 0; si < wl.num_slots; ++si) {
        run_unfused.push_back(CapturedGraphRunner::capture(
            dev, mcfg, [&] { wl.launch_slot(si, exec, true); }, si == 0));
        run_fused.push_back(CapturedGraphRunner::capture(
            dev, mcfg, [&] { wl.launch_slot(si, exec, false); }, si == 0));
    }

    flush.evict_host_cache_once();
    std::vector<double> sa, sb;
    sa.reserve(static_cast<std::size_t>(opts.repeat));
    sb.reserve(static_cast<std::size_t>(opts.repeat));
    const int w = std::max(opts.warmup, 3);
    int cur     = 0;
    for (int j = -w; j < opts.repeat; ++j) {
        const int s0 = (cur++) % wl.num_slots;
        const int s1 = (cur++) % wl.num_slots;
        if ((j & 1) == 0) {
            const double ta = run_unfused[s0].sample_once(flush);
            const double tb = run_fused[s1].sample_once(flush);
            if (j >= 0) { sa.push_back(ta); sb.push_back(tb); }
        } else {
            const double tb = run_fused[s0].sample_once(flush);
            const double ta = run_unfused[s1].sample_once(flush);
            if (j >= 0) { sa.push_back(ta); sb.push_back(tb); }
        }
    }
    const auto ts_unfused = CapturedGraphRunner::summarize_samples(sa);
    const auto ts_fused   = CapturedGraphRunner::summarize_samples(sb);
    const double speedup  = ts_unfused.median_us / ts_fused.median_us;
    const double saved_us = ts_unfused.median_us - ts_fused.median_us;
    std::printf("AB_FUSED   %-34s %-5s unfused=%8.2fus  fused=%8.2fus  saved=%+7.2fus (%5.2fx) %s\n",
                sp.name.c_str(), fmt_name.c_str(), ts_unfused.median_us, ts_fused.median_us,
                saved_us, speedup, (ts_fused.median_us < ts_unfused.median_us) ? "PASS" : "LAG");
    std::fflush(stdout);
}

bool starts_with(const char* s, const char* p) { return std::strncmp(s, p, std::strlen(p)) == 0; }

} // namespace

int main(int argc, char** argv) {
    BenchOpts opts{};
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (starts_with(a, "--mode="))          { opts.mode = a + 7; }
        else if (starts_with(a, "--format="))   { opts.format = a + 9; }
        else if (starts_with(a, "--case="))     { opts.single = a + 7; }
        else if (starts_with(a, "--warmup="))   { opts.warmup = std::atoi(a + 9); }
        else if (starts_with(a, "--repeat="))   { opts.repeat = std::atoi(a + 9); }
        else if (starts_with(a, "--flush-mib=")){ opts.flush_mib = std::stoull(a + 12); }
        else if (std::strcmp(a, "--flat-kv") == 0) { opts.flat_kv = true; }
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a);
            return 2;
        }
    }

    DeviceContext dev(0);
    L2FlushContext flush(dev, opts.flush_mib << 20);
    flush.wake_clocks(dev);
    const auto& hw = common::target_chip_profile(dev.device_id());

    std::printf("CSA2 Attention Cold Roofline Benchmark | %s (%d SMs, L2=%.1f MiB)\n",
                hw.name, hw.sm_count, static_cast<double>(hw.l2_bytes) / (1024.0 * 1024.0));
    std::printf("Hardware Roofs: Read=%.1f GB/s | Write=%.1f GB/s | Mixed=%.1f GB/s | LiveRead=%.1f GB/s | BF16=%.1fT | MXFP8=%.1fT | FP4=%.1fT\n",
                hw.hbm_bw_gbps, hw.hbm_write_bw_gbps, hw.mixed_bw_gbps, flush.live_read_gbs(),
                hw.bf16_tflops, hw.mxfp8_tflops, hw.fp4_tflops);
    std::printf("Protocol: Rotating >=96 MiB (4x L2) + %zu MiB L2Flush + GraphBody(calls=1) | mode=%s format=%s kv=%s warmup=%d repeat=%d\n\n",
                opts.flush_mib, opts.mode.c_str(), opts.format.c_str(),
                opts.flat_kv ? "flat-0x38" : "prng", opts.warmup, opts.repeat);

    std::printf("%-10s %-34s %-5s %8s %7s %7s %7s %7s %7s %-4s %4s  %s\n",
                "GROUP", "CASE", "FMT", "MED_US", "BW_GBS", "TFLOPS", "RF_BW%", "RF_CP%", "RF%",
                "BND", "STAT", "NOTE");
    std::printf("%s\n", std::string(134, '-').c_str());

    std::vector<std::string> fmts =
        (opts.format == "all") ? std::vector<std::string>{"nvfp4", "fp8"}
                               : std::vector<std::string>{opts.format};
    std::vector<ResultRow> rows;

    if (!opts.single.empty()) {
        char kind[24]{}, fm[16]{};
        int B = 1, W = 1, L = 32768, cp = 1, jnt = 1;
        std::sscanf(opts.single.c_str(), "%23[^,],%15[^,],%d,%d,%d,%d,%d", kind, fm, &B, &W, &L,
                    &cp, &jnt);
        WorkloadSpec sp{};
        sp.group     = kind;
        sp.name      = opts.single;
        sp.fmt_name  = fm;
        sp.B         = B;
        sp.W         = W;
        sp.L         = L;
        sp.cp_size   = cp;
        sp.is_ragged = (std::strcmp(kind, "prefill") == 0);
        sp.joint     = (jnt != 0);
        sp.comp_peak_tf = hw.mxfp8_tflops;
        sp.gate_pct     = sp.is_ragged ? 75.0 : (B * W >= 8 ? 80.0 : 72.0);
        rows.push_back(run_one(dev, flush, hw, opts, sp));
        return 0;
    }

    auto want = [&](const char* g) { return opts.mode == "all" || opts.mode == g; };

    if (opts.mode == "quick") {
        // Representative fast sweep covering every regime for inner-loop iteration
        for (const auto& f : fmts) {
            for (auto [B, W, L] : {std::tuple{1, 1, 131072}, std::tuple{1, 1, 1048576},
                                   std::tuple{1, 6, 131072}, std::tuple{4, 1, 131072},
                                   std::tuple{8, 1, 131072}, std::tuple{8, 6, 131072},
                                   std::tuple{16, 1, 131072}, std::tuple{32, 1, 131072},
                                   std::tuple{32, 6, 131072}}) {
                WorkloadSpec sp{};
                sp.group        = (W == 1) ? "decode" : "verify";
                sp.name         = "dec-B" + std::to_string(B) + "-W" + std::to_string(W) + "-L" +
                                  std::to_string(L);
                sp.fmt_name     = f;
                sp.B            = B;
                sp.W            = W;
                sp.L            = L;
                sp.joint        = true;
                sp.comp_peak_tf = hw.mxfp8_tflops;
                sp.gate_pct     = (B * W >= 8) ? 80.0 : 72.0;
                rows.push_back(run_one(dev, flush, hw, opts, sp));
            }
            for (auto [T, L] : {std::pair{2048, 32768}, std::pair{2048, 131072},
                                std::pair{4096, 32768}, std::pair{4096, 1048576}}) {
                WorkloadSpec sp{};
                sp.group          = "prefill";
                sp.name           = "prefill-T" + std::to_string(T) + "-L" + std::to_string(L);
                sp.fmt_name       = f;
                sp.B              = 1;
                sp.W              = T;
                sp.L              = L;
                sp.is_ragged      = true;
                sp.empty_tail_seg = true;
                sp.joint          = true;
                sp.comp_peak_tf   = hw.mxfp8_tflops;
                sp.gate_pct       = 75.0;
                rows.push_back(run_one(dev, flush, hw, opts, sp));
            }
        }
    }

    if (want("decode") || want("verify")) {
        for (const auto& f : fmts) {
            for (int W : {1, 3, 6}) {
                if (opts.mode == "decode" && W != 1) { continue; }
                if (opts.mode == "verify" && W == 1) { continue; }
                for (int B : {1, 2, 4, 8, 16, 32}) {
                    for (int L : {128, 2048, 32768, 131072, 524288, 1048576}) {
                        WorkloadSpec sp{};
                        sp.group        = (W == 1) ? "decode" : "verify";
                        sp.name         = "dec-B" + std::to_string(B) + "-W" + std::to_string(W) +
                                          "-L" + std::to_string(L);
                        sp.fmt_name     = f;
                        sp.B            = B;
                        sp.W            = W;
                        sp.L            = L;
                        sp.joint        = true;
                        sp.comp_peak_tf = hw.mxfp8_tflops;
                        sp.gate_pct     = (B * W >= 8) ? 80.0 : 72.0;
                        rows.push_back(run_one(dev, flush, hw, opts, sp));
                    }
                }
            }
        }
    }

    if (want("swa_only")) {
        for (const auto& f : fmts) {
            for (auto [B, W] : {std::pair{1, 1}, std::pair{4, 1}, std::pair{8, 1}, std::pair{32, 1},
                                std::pair{8, 6}, std::pair{32, 6}}) {
                WorkloadSpec sp{};
                sp.group        = "swa_only";
                sp.name         = "swa-B" + std::to_string(B) + "-W" + std::to_string(W);
                sp.fmt_name     = f;
                sp.B            = B;
                sp.W            = W;
                sp.L            = 4096;
                sp.joint        = false;
                sp.comp_peak_tf = hw.mxfp8_tflops;
                sp.gate_pct     = (B * W >= 8) ? 80.0 : 72.0;
                rows.push_back(run_one(dev, flush, hw, opts, sp));
            }
        }
    }

    if (want("dspark")) {
        for (const auto& f : fmts) {
            for (int cp : {1, 2}) {
                for (int B : {1, 4, 8, 32}) {
                    WorkloadSpec sp{};
                    sp.group        = "dspark";
                    sp.name         = "dspark-B" + std::to_string(B) + "-W5-cp" + std::to_string(cp);
                    sp.fmt_name     = f;
                    sp.B            = B;
                    sp.W            = 5;
                    sp.L            = 4096;
                    sp.cp_size      = cp;
                    sp.joint        = false;
                    sp.bidir_temp   = true;
                    sp.comp_peak_tf = hw.mxfp8_tflops;
                    sp.gate_pct     = (B * 5 >= 8) ? 80.0 : 72.0;
                    rows.push_back(run_one(dev, flush, hw, opts, sp));
                }
            }
        }
    }

    if (want("floor")) {
        for (const auto& f : fmts) {
            for (auto [B, W] : {std::pair{1, 6}, std::pair{8, 6}, std::pair{32, 1}}) {
                WorkloadSpec sp{};
                sp.group        = "floor";
                sp.name         = "floor-B" + std::to_string(B) + "-W" + std::to_string(W);
                sp.fmt_name     = f;
                sp.B            = B;
                sp.W            = W;
                sp.L            = 32768;
                sp.joint        = true;
                sp.use_floor    = true;
                sp.comp_peak_tf = hw.mxfp8_tflops;
                sp.gate_pct     = (B * W >= 8) ? 80.0 : 72.0;
                rows.push_back(run_one(dev, flush, hw, opts, sp));
            }
        }
    }

    if (want("dcp2")) {
        for (const auto& f : fmts) {
            for (int rank : {0, 1}) {
                for (auto [B, W, L] : {std::tuple{1, 1, 131072}, std::tuple{8, 1, 131072},
                                       std::tuple{8, 6, 131072}, std::tuple{32, 1, 1048576}}) {
                    WorkloadSpec sp{};
                    sp.group        = "dcp2";
                    sp.name         = "dcp2-r" + std::to_string(rank) + "-B" + std::to_string(B) +
                                      "-W" + std::to_string(W) + "-L" + std::to_string(L);
                    sp.fmt_name     = f;
                    sp.B            = B;
                    sp.W            = W;
                    sp.L            = L;
                    sp.cp_size      = 2;
                    sp.cp_rank      = rank;
                    sp.joint        = true;
                    sp.comp_peak_tf = hw.mxfp8_tflops;
                    sp.gate_pct     = (B * W >= 8) ? 80.0 : 72.0;
                    rows.push_back(run_one(dev, flush, hw, opts, sp));
                }
            }
        }
    }

    if (want("prefill")) {
        for (const auto& f : fmts) {
            for (auto [T, L, jnt] : {
                     std::tuple{128, 128, 1}, std::tuple{512, 512, 1},
                     std::tuple{2048, 2048, 1}, std::tuple{8192, 8192, 1},
                     std::tuple{2048, 32768, 1}, std::tuple{4096, 32768, 1},
                     std::tuple{2048, 131072, 1}, std::tuple{4096, 131072, 1},
                     std::tuple{4096, 1048576, 1}, std::tuple{8192, 1048576, 1},
                     std::tuple{2048, 4096, 0}, std::tuple{4096, 4096, 0}}) {
                WorkloadSpec sp{};
                sp.group          = jnt ? "prefill" : "prefill_swa";
                sp.name           = std::string(jnt ? "prefill-T" : "prefill_swa-T") +
                                    std::to_string(T) + "-L" + std::to_string(L);
                sp.fmt_name       = f;
                sp.B              = 1;
                sp.W              = T;
                sp.L              = L;
                sp.is_ragged      = true;
                sp.empty_tail_seg = true;
                sp.joint          = (jnt != 0);
                sp.comp_peak_tf   = hw.mxfp8_tflops;
                sp.gate_pct       = (T >= 2048) ? 75.0 : 70.0;
                rows.push_back(run_one(dev, flush, hw, opts, sp));
            }
        }
    }

    if (want("ab_fused")) {
        std::printf("\n=== FUSED (inverse_rope + out_packet) vs UNFUSED (attn + rope + quant) A/B ===\n");
        for (const auto& f : fmts) {
            for (auto [tag, tname] : {std::pair{common::kPktTagFp8RowA8, "fp8_row"},
                                      std::pair{common::kPktTagMxfp8A8, "mxfp8"}}) {
                run_ab_fused(dev, flush, opts, f, tag, tname, 1, 1, 131072, false);
                run_ab_fused(dev, flush, opts, f, tag, tname, 8, 1, 131072, false);
                run_ab_fused(dev, flush, opts, f, tag, tname, 8, 6, 131072, false);
                run_ab_fused(dev, flush, opts, f, tag, tname, 32, 1, 131072, false);
                run_ab_fused(dev, flush, opts, f, tag, tname, 1, 2048, 32768, true);
            }
        }
    }

    // Anti-whitewashing summary: list ALL lagging / non-passing shapes FIRST!
    std::vector<const ResultRow*> lagging;
    for (const auto& r : rows) {
        if (!r.pass) { lagging.push_back(&r); }
    }
    std::sort(lagging.begin(), lagging.end(),
              [](const ResultRow* a, const ResultRow* b) { return a->rf_pct < b->rf_pct; });

    std::printf("\n=== LAGGING / NON-PASSING SHAPES (%zu / %zu) ===\n", lagging.size(),
                rows.size());
    for (const auto* r : lagging) {
        std::printf("  [LAG] %-10s %-34s %-5s med=%8.2fus  BW=%6.1fGB/s  TF=%6.2f  RF=%5.1f%% (gate>=%.0f%%, %s)\n",
                    r->group.c_str(), r->name.c_str(), r->fmt.c_str(), r->med_us, r->bw_gbs,
                    r->tflops, r->rf_pct, r->gate_pct, r->bound);
    }
    return 0;
}
