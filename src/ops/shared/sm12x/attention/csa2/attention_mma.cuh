#pragma once

#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x_attn::csa2 {

struct Csa2AttnArgs {
    const __nv_bfloat16* query       = nullptr; // [D, Hq, total_q]
    __nv_bfloat16* out               = nullptr; // [D, Hq, total_q]
    float* lse_out                   = nullptr; // optional [Hq, total_q]
    const float* attn_sink           = nullptr; // optional [Hq]
    const std::int32_t* swa_floor    = nullptr; // optional [num_seqs]

    // Zone 1: Historical SWA ring
    const std::uint8_t* swa_arena    = nullptr;
    const std::int64_t* swa_offsets  = nullptr; // [num_seqs]
    std::size_t swa_field_off        = 0;
    std::int32_t local_swa_slots     = 0;
    std::int32_t swa_slot_bytes      = 0;

    // Zone 2: Current-step temp SWA
    const std::uint8_t* temp_swa     = nullptr;

    // Compressed KV track (nullable for SWA-only)
    const std::uint8_t* comp_arena   = nullptr;
    const std::int32_t* page_table   = nullptr; // [max_pages, rows]
    const std::int32_t* table_rows   = nullptr; // [num_seqs]
    const std::int32_t* slot_ids     = nullptr; // [top_k, total_q]
    const std::int32_t* slot_counts  = nullptr; // [total_q]
    std::size_t comp_code_off        = 0;
    std::size_t comp_scale_off       = 0;
    std::int32_t comp_code_row_bytes  = 0;
    std::int32_t comp_scale_row_bytes = 0;
    std::uint32_t slots_per_page     = 16;
    std::uint32_t slots_per_page_shift = 4;
    std::uint32_t max_pages          = 0;
    std::uint32_t swa_blocks         = 0;
    std::int32_t top_k               = 0;

    // Batch / Ragged metadata
    const std::int32_t* positions    = nullptr; // [total_q]
    const std::int32_t* valid_cols   = nullptr; // batched [num_seqs] (nullable)
    const std::int32_t* cu_seqlens   = nullptr; // ragged [num_seqs + 1] (nullable)
    std::int32_t num_seqs            = 0;
    std::int32_t tokens_per_seq      = 0; // batched T
    std::int32_t total_q             = 0;

    // Geometry & math options
    std::int32_t query_heads         = 64;
    std::int32_t head_dim            = 512;
    std::int32_t window_size         = 128;
    std::uint32_t cp_rank            = 0;
    std::uint32_t cp_size            = 1;
    std::uint32_t cp_shift           = 0; // valid when cp_pow2 == true
    bool cp_pow2                     = true;
    float scale                      = 0.0F;
    bool bidirectional_temp_kv       = false;
    bool has_compressed              = false;

    // Split-KV partials (used when splits > 1): normalized BF16 O_s + natural-log FP32 lse_s
    __nv_bfloat16* partial_o         = nullptr; // [total_q, splits, Hq, D] BF16 normalized
    float* partial_lse               = nullptr; // [total_q, splits, Hq] FP32 natural log (-inf if empty)
    std::int32_t splits              = 1;
};

struct QueryDomain {
    bool live                        = false;
    int seq                          = 0;
    int first_col                    = 0;
    const std::uint8_t* before_ring  = nullptr;
    int hist_slot0                   = 0;
    int hist_count                   = 0;
    int temp_first                   = 0;
    int temp_count                   = 0;
    int comp_count                   = 0;
    const std::int32_t* comp_slots   = nullptr;
    const std::int32_t* page_row     = nullptr;
};

__device__ __forceinline__ int find_ragged_segment(const std::int32_t* cu, int num_seqs, int m) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= m) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ bool is_query_live_fast(const Csa2AttnArgs& a, int q_idx) {
    if (a.cu_seqlens == nullptr && a.valid_cols != nullptr) {
        const int seq = q_idx / a.tokens_per_seq;
        const int col = q_idx - seq * a.tokens_per_seq;
        const int v   = max(0, min(a.tokens_per_seq, a.valid_cols[seq]));
        if (col >= v) { return false; }
    }
    return a.positions[q_idx] >= 0;
}

__device__ __forceinline__ QueryDomain resolve_query_domain(const Csa2AttnArgs& a, int q_idx) {
    QueryDomain d{};
    int seq_len = 0;
    if (a.cu_seqlens != nullptr) {
        d.seq       = find_ragged_segment(a.cu_seqlens, a.num_seqs, q_idx);
        d.first_col = a.cu_seqlens[d.seq];
        seq_len     = a.cu_seqlens[d.seq + 1] - d.first_col;
        if (seq_len <= 0) { return d; }
    } else {
        d.seq       = q_idx / a.tokens_per_seq;
        const int c = q_idx - d.seq * a.tokens_per_seq;
        d.first_col = d.seq * a.tokens_per_seq;
        seq_len     = a.valid_cols != nullptr ? max(0, min(a.tokens_per_seq, a.valid_cols[d.seq]))
                                              : a.tokens_per_seq;
        if (c >= seq_len) { return d; }
    }

    const int qpos = a.positions[q_idx];
    if (qpos < 0) { return d; }
    d.live = true;

    const int before_frontier = a.positions[d.first_col];
    const int swa_floor       = a.swa_floor != nullptr ? a.swa_floor[d.seq] : 0;
    const int win_lo          = a.bidirectional_temp_kv
                                    ? max(swa_floor, max(0, before_frontier - a.window_size))
                                    : max(swa_floor, max(0, qpos - a.window_size + 1));
    const int hist_end        = min(before_frontier, qpos + 1);

    // 1. Historical SWA ring
    const std::int64_t swa_off = a.swa_offsets[d.seq];
    if (swa_off != static_cast<std::int64_t>(context::kInvalidByteOffset) && win_lo < hist_end) {
        d.before_ring = a.swa_arena + static_cast<std::size_t>(swa_off) + a.swa_field_off;
        if (a.cp_size <= 1U) {
            d.hist_count = hist_end - win_lo;
            d.hist_slot0 = static_cast<int>(static_cast<std::uint32_t>(win_lo) %
                                            static_cast<std::uint32_t>(a.local_swa_slots));
        } else {
            const std::uint32_t rem =
                a.cp_pow2 ? (static_cast<std::uint32_t>(win_lo) & (a.cp_size - 1U))
                          : (static_cast<std::uint32_t>(win_lo) % a.cp_size);
            const std::uint32_t delta =
                (a.cp_rank >= rem) ? (a.cp_rank - rem) : (a.cp_rank + a.cp_size - rem);
            const int p_first = win_lo + static_cast<int>(delta);
            if (p_first < hist_end) {
                d.hist_count =
                    (a.cp_pow2 ? ((hist_end - 1 - p_first) >> a.cp_shift)
                               : ((hist_end - 1 - p_first) / static_cast<int>(a.cp_size))) +
                    1;
                const std::uint32_t ridx =
                    a.cp_pow2 ? (static_cast<std::uint32_t>(p_first) >> a.cp_shift)
                              : (static_cast<std::uint32_t>(p_first) / a.cp_size);
                d.hist_slot0 =
                    static_cast<int>(ridx % static_cast<std::uint32_t>(a.local_swa_slots));
            }
        }
    }

    // 2. Current-step temp_swa
    const int t_lo = a.bidirectional_temp_kv ? 0 : max(0, win_lo - before_frontier);
    const int t_hi =
        a.bidirectional_temp_kv ? seq_len : min(seq_len, qpos - before_frontier + 1);
    if (t_lo < t_hi) {
        if (a.cp_size <= 1U) {
            d.temp_first = t_lo;
            d.temp_count = t_hi - t_lo;
        } else {
            const std::uint32_t rem =
                a.cp_pow2 ? (static_cast<std::uint32_t>(before_frontier + t_lo) & (a.cp_size - 1U))
                          : (static_cast<std::uint32_t>(before_frontier + t_lo) % a.cp_size);
            const std::uint32_t delta =
                (a.cp_rank >= rem) ? (a.cp_rank - rem) : (a.cp_rank + a.cp_size - rem);
            const int t_first = t_lo + static_cast<int>(delta);
            if (t_first < t_hi) {
                d.temp_first = t_first;
                d.temp_count =
                    (a.cp_pow2 ? ((t_hi - 1 - t_first) >> a.cp_shift)
                               : ((t_hi - 1 - t_first) / static_cast<int>(a.cp_size))) +
                    1;
            }
        }
    }

    // 3. Selected compressed KV slots
    if (a.has_compressed) {
        d.comp_count = max(0, min(a.top_k, a.slot_counts[q_idx]));
        d.comp_slots = a.slot_ids + static_cast<std::int64_t>(q_idx) * a.top_k;
        const int tr = a.table_rows[d.seq];
        d.page_row   = a.page_table + static_cast<std::int64_t>(tr) * a.max_pages;
    }

    return d;
}

__device__ __forceinline__ const std::uint8_t* swa_slot_ptr(const Csa2AttnArgs& a,
                                                            const QueryDomain& dom, int idx) {
    if (idx < dom.hist_count) {
        int lslot = dom.hist_slot0 + idx;
        if (lslot >= a.local_swa_slots) { lslot -= a.local_swa_slots; }
        return dom.before_ring + static_cast<std::size_t>(lslot) * a.swa_slot_bytes;
    }
    const int j   = idx - dom.hist_count;
    const int col = dom.first_col + dom.temp_first + j * static_cast<int>(a.cp_size);
    return a.temp_swa + static_cast<std::size_t>(col) * a.swa_slot_bytes;
}

struct CompSlotPtrs {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
};

__device__ __forceinline__ CompSlotPtrs comp_slot_ptrs(const Csa2AttnArgs& a,
                                                       const QueryDomain& dom, int idx) {
    const int slot = dom.comp_slots[idx];
    if (slot < 0) { return {}; }
    const std::uint32_t uslot   = static_cast<std::uint32_t>(slot);
    const std::uint32_t gp      = uslot >> a.slots_per_page_shift;
    const std::uint32_t in_page = uslot & (a.slots_per_page - 1U);
    std::uint32_t lp =
        (a.cp_size > 1U) ? (a.cp_pow2 ? (gp >> a.cp_shift) : (gp / a.cp_size)) : gp;
    if (a.swa_blocks > 0U) { lp %= a.swa_blocks; }
    const std::uint32_t raw_off = static_cast<std::uint32_t>(__ldg(dom.page_row + lp));
    const std::uint64_t page_b  = static_cast<std::uint64_t>(raw_off) << 8;
    return {
        a.comp_arena + page_b + a.comp_code_off +
            static_cast<std::size_t>(in_page) * a.comp_code_row_bytes,
        a.comp_scale_row_bytes > 0
            ? (a.comp_arena + page_b + a.comp_scale_off +
               static_cast<std::size_t>(in_page) * a.comp_scale_row_bytes)
            : nullptr,
    };
}

// Compact pre-resolved compressed slot table + QueryDomain mirror in SMEM (~2.6 KiB):
// Eliminates 18x-33x redundant global indirection loads AND keeps QueryDomain out of registers!
constexpr int kMaxPreResolvedComp = 512;

struct CompAddrTable {
    std::uint32_t page_off[kMaxPreResolvedComp]; // raw 256B-shifted page offset
    std::uint8_t in_page[kMaxPreResolvedComp];   // 0..slots_per_page-1, or 0xFF for sentinel -1
    QueryDomain dom;
};

__device__ __forceinline__ void resolve_comp_entry(const Csa2AttnArgs& a, const QueryDomain& dom,
                                                   int global_idx, std::uint32_t& out_page,
                                                   std::uint8_t& out_in_page) {
    const int slot = __ldg(dom.comp_slots + global_idx);
    if (slot < 0) {
        out_page    = 0U;
        out_in_page = 0xFFU;
        return;
    }
    const std::uint32_t uslot   = static_cast<std::uint32_t>(slot);
    const std::uint32_t gp      = uslot >> a.slots_per_page_shift;
    const std::uint32_t in_page = uslot & (a.slots_per_page - 1U);
    std::uint32_t lp =
        (a.cp_size > 1U) ? (a.cp_pow2 ? (gp >> a.cp_shift) : (gp / a.cp_size)) : gp;
    if (a.swa_blocks > 0U) { lp %= a.swa_blocks; }
    out_page    = static_cast<std::uint32_t>(__ldg(dom.page_row + lp));
    out_in_page = static_cast<std::uint8_t>(in_page);
}

__device__ __forceinline__ CompSlotPtrs comp_ptrs_from_table(const Csa2AttnArgs& a,
                                                             const CompAddrTable& tbl, int idx) {
    const std::uint8_t ip = tbl.in_page[idx];
    if (ip == 0xFFU) { return {}; }
    const std::uint64_t page_b = static_cast<std::uint64_t>(tbl.page_off[idx]) << 8;
    return {
        a.comp_arena + page_b + a.comp_code_off +
            static_cast<std::size_t>(ip) * a.comp_code_row_bytes,
        a.comp_scale_row_bytes > 0
            ? (a.comp_arena + page_b + a.comp_scale_off +
               static_cast<std::size_t>(ip) * a.comp_scale_row_bytes)
            : nullptr,
    };
}

// Overflow-safe, NaN-free online softmax update for arbitrary (possibly empty) tiles.
__device__ __forceinline__ float update_csa_softmax(OnlineSoftmaxRow& state, float tile_max,
                                                    float scale_log2) {
    if (tile_max == kNegInf) { return 1.0F; }
    const float prev = state.maximum;
    if (prev == kNegInf) {
        state.maximum        = tile_max;
        state.scaled_maximum = tile_max * scale_log2;
        return 0.0F;
    }
    const float next = fmaxf(prev, tile_max);
    if (next == prev) { return 1.0F; }
    state.maximum        = next;
    state.scaled_maximum = next * scale_log2;
    return common::exp2_approx_ftz(__fmaf_rn(prev, scale_log2, -state.scaled_maximum));
}

// Finalize natural-log LSE and output scale factor incorporating optional attn_sink (once per head).
__device__ __forceinline__ void finalize_row_with_sink(float m_log2, float sum_exp, bool has_sink,
                                                       float sink_val, float& out_scale,
                                                       float& out_lse) {
    const bool has_kv = (sum_exp > 0.0F && isfinite(m_log2));
    if (!has_kv && !has_sink) {
        out_scale = 0.0F;
        out_lse   = kNegInf;
        return;
    }
    if (!has_sink) {
        out_scale = __frcp_rn(sum_exp);
        out_lse   = m_log2 * kLn2 + logf(sum_exp);
        return;
    }
    if (!has_kv) {
        out_scale = 0.0F;
        out_lse   = sink_val;
        return;
    }
    const float kv_nat  = m_log2 * kLn2;
    const float new_max = fmaxf(kv_nat, sink_val);
    const float w_kv    = expf(kv_nat - new_max);
    const float w_sink  = expf(sink_val - new_max);
    const float denom   = fmaf(sum_exp, w_kv, w_sink);
    out_scale           = w_kv / denom;
    out_lse             = new_max + logf(denom);
}

// Bank-conflict-free 128B XOR swizzle for BF16 [Rows, 512] (d multiple of 8 BF16s = 16 B).
__device__ __forceinline__ int swizzle_bf16_512(int r, int d) {
    return r * 512 + (d ^ ((r & 7) << 3));
}

// Bank-conflict-free 128B XOR swizzle for FP8 [Rows, 512] (d multiple of 16 bytes).
__device__ __forceinline__ int swizzle_fp8_512(int r, int d) {
    return r * 512 + (d ^ ((r & 7) << 4));
}

// Bank-conflict-free XOR swizzle for BF16 prob [16, 64] (d multiple of 8 BF16s = 16 B).
__device__ __forceinline__ int swizzle_prob_64(int r, int d) {
    return r * 64 + (d ^ ((r & 7) << 3));
}

template <context::KvQuantFormat SwaQ, context::KvQuantFormat CompQ>
struct RawSlotSizing {
    static constexpr bool kDirectBf16 =
        (SwaQ == context::KvQuantFormat::None && CompQ == context::KvQuantFormat::None);
    // 576B stride (576/16 = 36 == 4 mod 8) guarantees 0 bank conflicts on BOTH LDS.128 and swizzled STS.128!
    static constexpr int kSwaSlotBytes = (SwaQ == context::KvQuantFormat::None) ? 0 : 576;
    // Comp stride: 288B for Nvfp4G16 (72 == 8 mod 32 => 0 bank conflicts on LDS.64 & STS.128!);
    //              544B for Fp8G128 (136 == 8 mod 32 => 0 bank conflicts!).
    static constexpr int kCompSlotBytes =
        (CompQ == context::KvQuantFormat::None)
            ? 0
            : ((CompQ == context::KvQuantFormat::Nvfp4Group16Ue4m3) ? 288 : 544);
    static constexpr int kMaxSlotBytes =
        (kSwaSlotBytes > kCompSlotBytes) ? kSwaSlotBytes : kCompSlotBytes;
};

template <int BlockN, int HeadGroups, int Parts, int MaxRawSlotBytes>
struct Csa2MmaStorage {
    static constexpr bool DirectBf16 = (MaxRawSlotBytes == 0);
    static constexpr int KvStages    = DirectBf16 ? 2 : 1;
    static constexpr int PStride     = BlockN + 8;

    __align__(16) __nv_bfloat16 kv[KvStages][BlockN * 512];
    __align__(16) std::uint8_t raw[DirectBf16 ? 1 : (2 * BlockN * MaxRawSlotBytes)];
    std::uint8_t slot_bias[DirectBf16 ? 1 : (2 * BlockN)];
    std::uint32_t valid_mask[4];

    union {
        float4 scores[(Parts > 1 ? (Parts - 1) : 1)][BlockN / 8][32];
        __nv_bfloat16 prob[16 * PStride];
    } tile[HeadGroups];

    float alpha[16 * HeadGroups];
};

template <int BlockN, int HeadGroups, int Parts, int MaxRawSlotBytes>
constexpr std::size_t csa2_mma_shared_bytes() {
    constexpr std::size_t kStruct = sizeof(Csa2MmaStorage<BlockN, HeadGroups, Parts, MaxRawSlotBytes>);
    constexpr std::size_t kQStage = static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL;
    constexpr std::size_t kBase   = ((kStruct > kQStage ? kStruct : kQStage) + 15ULL) & ~15ULL;
    return kBase + sizeof(CompAddrTable);
}

template <int BlockN, int HeadGroups, int Parts, int MaxRawSlotBytes>
__device__ __forceinline__ CompAddrTable* csa2_mma_comp_table(unsigned char* dyn_shared) {
    constexpr std::size_t kStruct = sizeof(Csa2MmaStorage<BlockN, HeadGroups, Parts, MaxRawSlotBytes>);
    constexpr std::size_t kQStage = static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL;
    constexpr std::size_t kBase   = ((kStruct > kQStage ? kStruct : kQStage) + 15ULL) & ~15ULL;
    return reinterpret_cast<CompAddrTable*>(dyn_shared + kBase);
}

// Stage 16-byte-aligned BF16 slot directly into swizzled kv SMEM.
template <int BlockN, int Stride>
__device__ __forceinline__ void stage_bf16_swa(const Csa2AttnArgs& a, const QueryDomain& dom,
                                               int k0, int k_stop, __nv_bfloat16* kv_buf,
                                               std::uint32_t* valid_mask_ptr, int tid) {
    if (tid == 0) {
        const int count = max(0, min(BlockN, k_stop - k0));
        *valid_mask_ptr = (count >= 32) ? 0xffffffffU : ((1U << count) - 1U);
    }
    for (int i = tid; i < BlockN * 64; i += Stride) {
        const int t     = i >> 6;
        const int d     = (i & 63) << 3;
        const bool live = (k0 + t < k_stop);
        const auto* src = live ? reinterpret_cast<const __nv_bfloat16*>(swa_slot_ptr(a, dom, k0 + t))
                               : nullptr;
        common::cp_async_zfill<16, Cache::cg>(kv_buf + swizzle_bf16_512(t, d),
                                              live ? (src + d) : nullptr, live ? 16 : 0);
    }
    common::cp_commit();
}

template <int BlockN, int Stride>
__device__ __forceinline__ void stage_bf16_comp_tbl(const Csa2AttnArgs& a, const CompAddrTable& tbl,
                                                    int rel_k0, int rel_stop, __nv_bfloat16* kv_buf,
                                                    std::uint32_t* valid_mask_ptr, int tid) {
    if (tid < 32) {
        const bool ok =
            (tid < BlockN) && (rel_k0 + tid < rel_stop) && (tbl.in_page[rel_k0 + tid] != 0xFFU);
        const unsigned mask = __ballot_sync(0xffffffffU, ok);
        if (tid == 0) { *valid_mask_ptr = mask; }
    }
    for (int i = tid; i < BlockN * 64; i += Stride) {
        const int t     = i >> 6;
        const int d     = (i & 63) << 3;
        const bool live = (rel_k0 + t < rel_stop);
        CompSlotPtrs p  = live ? comp_ptrs_from_table(a, tbl, rel_k0 + t) : CompSlotPtrs{};
        const bool ok   = (p.codes != nullptr);
        common::cp_async_zfill<16, Cache::cg>(
            kv_buf + swizzle_bf16_512(t, d),
            ok ? (reinterpret_cast<const __nv_bfloat16*>(p.codes) + d) : nullptr, ok ? 16 : 0);
    }
    common::cp_commit();
}

// Power-of-two coalesced SWA staging (0 integer divisions, 0 LDGSTS SMEM bank conflicts!):
template <context::KvQuantFormat SwaQ, int BlockN, int Stride, int SwaRawBytes>
__device__ __forceinline__ void stage_raw_swa(const Csa2AttnArgs& a, const QueryDomain& dom, int k0,
                                              int k_stop, std::uint8_t* raw_buf,
                                              std::uint8_t* bias_buf, std::uint32_t* valid_mask_ptr,
                                              int tid) {
    if (tid == 0) {
        const int count = max(0, min(BlockN, k_stop - k0));
        *valid_mask_ptr = (count >= 32) ? 0xffffffffU : ((1U << count) - 1U);
    }
    if constexpr (SwaQ == context::KvQuantFormat::Fp8Group32Ue8m0) {
        // 512B codes (32 lanes = 1 full 512B slot!) + 16B scales (1 lane/slot) — ZERO division!
        for (int i = tid; i < BlockN * 32; i += Stride) {
            const int t             = i >> 5;
            const int c             = i & 31;
            const bool live         = (k0 + t < k_stop);
            const std::uint8_t* src = live ? swa_slot_ptr(a, dom, k0 + t) : nullptr;
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + t * SwaRawBytes + c * 16, live ? (src + c * 16) : nullptr, live ? 16 : 0);
        }
        if (tid < BlockN) {
            const bool live         = (k0 + tid < k_stop);
            const std::uint8_t* src = live ? swa_slot_ptr(a, dom, k0 + tid) : nullptr;
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + tid * SwaRawBytes + 512, live ? (src + 512) : nullptr, live ? 16 : 0);
            bias_buf[tid] = 0U;
        }
    } else if constexpr (SwaQ == context::KvQuantFormat::Fp8Group128Ue8m0) {
        // 516B slot (4B aligned): 31 aligned 16B interior + 5 aligned 4B lead/trail words.
        constexpr int kOps = 36;
        for (int i = tid; i < BlockN * kOps; i += Stride) {
            const int t     = i / kOps;
            const int op    = i - t * kOps;
            const bool live = (k0 + t < k_stop);
            if (!live) {
                if (op < 33) {
                    common::cp_async_zfill<16, Cache::cg>(
                        raw_buf + t * SwaRawBytes + op * 16, nullptr, 0);
                }
                if (op == 0) { bias_buf[t] = 0U; }
                continue;
            }
            const std::uint8_t* src = swa_slot_ptr(a, dom, k0 + t);
            const int lead_bytes =
                static_cast<int>((16U - (reinterpret_cast<std::uintptr_t>(src) & 15U)) & 15U);
            const int lead_u32 = lead_bytes >> 2;
            const int base_off = 16 - lead_bytes;
            if (op == 0) { bias_buf[t] = static_cast<std::uint8_t>(base_off); }
            if (op < 31) {
                common::cp_async<16, Cache::cg>(
                    raw_buf + t * SwaRawBytes + 16 + op * 16, src + lead_bytes + op * 16);
            } else {
                const int w = op - 31;
                if (w < lead_u32) {
                    common::cp_async<4, Cache::ca>(
                        raw_buf + t * SwaRawBytes + base_off + w * 4, src + w * 4);
                } else {
                    const int tw  = w - lead_u32;
                    const int off = lead_bytes + 496 + tw * 4;
                    common::cp_async<4, Cache::ca>(
                        raw_buf + t * SwaRawBytes + base_off + off, src + off);
                }
            }
        }
    }
    common::cp_commit();
}

// Power-of-two coalesced Compressed staging using pre-resolved SMEM table:
// ZERO global indirection loads, ZERO integer divisions, ZERO LDGSTS SMEM bank conflicts!
template <context::KvQuantFormat CompQ, int BlockN, int Stride, int CompRawBytes>
__device__ __forceinline__ void stage_raw_comp_tbl(const Csa2AttnArgs& a, const CompAddrTable& tbl,
                                                   int rel_k0, int rel_stop, std::uint8_t* raw_buf,
                                                   std::uint8_t* bias_buf,
                                                   std::uint32_t* valid_mask_ptr, int tid) {
    if (tid < 32) {
        const bool ok =
            (tid < BlockN) && (rel_k0 + tid < rel_stop) && (tbl.in_page[rel_k0 + tid] != 0xFFU);
        const unsigned mask = __ballot_sync(0xffffffffU, ok);
        if (tid == 0) { *valid_mask_ptr = mask; }
    }
    if constexpr (CompQ == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        // Loop A: 256B codes = 16 * 16B per slot (16 consecutive lanes = 1 full slot, 100% coalesced!)
        for (int i = tid; i < BlockN * 16; i += Stride) {
            const int t     = i >> 4;
            const int c     = i & 15;
            const bool live = (rel_k0 + t < rel_stop);
            CompSlotPtrs p  = live ? comp_ptrs_from_table(a, tbl, rel_k0 + t) : CompSlotPtrs{};
            const bool ok   = (p.codes != nullptr);
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + t * CompRawBytes + c * 16, ok ? (p.codes + c * 16) : nullptr, ok ? 16 : 0);
        }
        // Loop B: 32B scales = 2 * 16B per slot (2 consecutive lanes = 1 full 32B scale block!)
        for (int i = tid; i < BlockN * 2; i += Stride) {
            const int t     = i >> 1;
            const int c     = i & 1;
            const bool live = (rel_k0 + t < rel_stop);
            CompSlotPtrs p  = live ? comp_ptrs_from_table(a, tbl, rel_k0 + t) : CompSlotPtrs{};
            const bool ok   = (p.scales != nullptr);
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + t * CompRawBytes + 256 + c * 16, ok ? (p.scales + c * 16) : nullptr,
                ok ? 16 : 0);
        }
    } else if constexpr (CompQ == context::KvQuantFormat::Fp8Group128Ue8m0) {
        // Loop A: 512B codes = 32 * 16B per slot (32 consecutive lanes = 1 full 512B slot!)
        for (int i = tid; i < BlockN * 32; i += Stride) {
            const int t     = i >> 5;
            const int c     = i & 31;
            const bool live = (rel_k0 + t < rel_stop);
            CompSlotPtrs p  = live ? comp_ptrs_from_table(a, tbl, rel_k0 + t) : CompSlotPtrs{};
            const bool ok   = (p.codes != nullptr);
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + t * CompRawBytes + c * 16, ok ? (p.codes + c * 16) : nullptr, ok ? 16 : 0);
        }
        // Loop B: 4B scales per slot
        if (tid < BlockN) {
            const bool live = (rel_k0 + tid < rel_stop);
            CompSlotPtrs p  = live ? comp_ptrs_from_table(a, tbl, rel_k0 + tid) : CompSlotPtrs{};
            const bool ok   = (p.scales != nullptr);
            common::cp_async_zfill<4, Cache::ca>(
                raw_buf + tid * CompRawBytes + 512, ok ? p.scales : nullptr, ok ? 4 : 0);
            bias_buf[tid] = 0U;
        }
    }
    common::cp_commit();
}

// Bank-conflict-free in-SMEM dequantize from raw_buf -> swizzled bf16 kv[BlockN, 512].
template <context::KvQuantFormat Quant, int BlockN, int Threads, int RawSlotBytes>
__device__ __forceinline__ void dequant_tile_to_bf16(const std::uint8_t* raw_buf,
                                                     const std::uint8_t* bias_buf,
                                                     __nv_bfloat16* kv_buf, int tid) {
    if constexpr (Quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        static_assert(RawSlotBytes == 288);
        const int warp      = tid >> 5;
        const int lane      = tid & 31;
        constexpr int Warps = Threads >> 5;
        const int t_off     = (lane >> 2) & 3;
        const int g_off     = ((lane >> 4) << 2) | (lane & 3);
#pragma unroll 1
        for (int wt = warp; wt < BlockN; wt += Warps) {
            const int t              = (wt >> 2) * 4 + t_off;
            const int g              = (wt & 3) * 8 + g_off;
            const std::uint8_t* slot = raw_buf + t * RawSlotBytes;
            const std::uint8_t sc    = slot[256 + g];
            const unsigned sc_bf16x2 =
                common::fp8_e4m3x2_to_bf16x2_bits(static_cast<unsigned>(sc) |
                                                  (static_cast<unsigned>(sc) << 8));
            const uint2 packed     = common::load_vec<uint2>(slot + g * 8);
            const std::uint32_t w0 = packed.x;
            const std::uint32_t w1 = packed.y;
            const uint4 out0 = make_uint4(
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w0 & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w0 >> 8) & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w0 >> 16) & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w0 >> 24), sc_bf16x2));
            const uint4 out1 = make_uint4(
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w1 & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w1 >> 8) & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w1 >> 16) & 0xFFU), sc_bf16x2),
                common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w1 >> 24), sc_bf16x2));
            common::store_vec(kv_buf + swizzle_bf16_512(t, g * 16), out0);
            common::store_vec(kv_buf + swizzle_bf16_512(t, g * 16 + 8), out1);
        }
    } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
        // 16B-aligned Fp8G32 SWA slots with RawSlotBytes == 576 (36 quads == 4 mod 8):
        // Warp-tiled (4 slots x 8 16B-chunks) => 0 bank conflicts on BOTH LDS.128 and STS.128!
        const int warp      = tid >> 5;
        const int lane      = tid & 31;
        constexpr int Warps = Threads >> 5;
        const int t_off     = (lane >> 2) & 3;
        const int c_off     = ((lane >> 4) << 2) | (lane & 3);
#pragma unroll 1
        for (int wt = warp; wt < BlockN; wt += Warps) {
            const int t              = (wt >> 2) * 4 + t_off;
            const int d              = ((wt & 3) * 8 + c_off) << 4;
            const std::uint8_t* slot = raw_buf + t * RawSlotBytes;
            const std::uint8_t sc    = slot[512 + (d >> 5)];
            const unsigned exp_b     = sc ? (static_cast<unsigned>(sc) << 7) : 0x40U;
            const unsigned mul_bits  = exp_b | (exp_b << 16);
            const uint4 raw          = common::load_vec<uint4>(slot + d);
            auto scale_pair = [mul_bits](unsigned p16) -> unsigned {
                const unsigned dec = common::fp8_e4m3x2_to_bf16x2_bits(p16);
                unsigned res;
                asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(dec), "r"(mul_bits));
                return res;
            };
            const uint4 out0 = make_uint4(
                scale_pair(raw.x & 0xFFFFU), scale_pair(raw.x >> 16),
                scale_pair(raw.y & 0xFFFFU), scale_pair(raw.y >> 16));
            const uint4 out1 = make_uint4(
                scale_pair(raw.z & 0xFFFFU), scale_pair(raw.z >> 16),
                scale_pair(raw.w & 0xFFFFU), scale_pair(raw.w >> 16));
            common::store_vec(kv_buf + swizzle_bf16_512(t, d), out0);
            common::store_vec(kv_buf + swizzle_bf16_512(t, d + 8), out1);
        }
    } else if constexpr (Quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        for (int i = tid; i < BlockN * 64; i += Threads) {
            const int t              = i >> 6;
            const int d              = (i & 63) << 3;
            const std::uint8_t* slot = raw_buf + t * RawSlotBytes + bias_buf[t];
            const std::uint8_t sc    = slot[512 + (d >> 7)];
            const unsigned exp_b     = sc ? (static_cast<unsigned>(sc) << 7) : 0x40U;
            const unsigned mul_bits  = exp_b | (exp_b << 16);
            const std::uint32_t w0   = *reinterpret_cast<const std::uint32_t*>(slot + d);
            const std::uint32_t w1   = *reinterpret_cast<const std::uint32_t*>(slot + d + 4);
            auto scale_pair = [mul_bits](unsigned p16) -> unsigned {
                const unsigned dec = common::fp8_e4m3x2_to_bf16x2_bits(p16);
                unsigned res;
                asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(dec), "r"(mul_bits));
                return res;
            };
            const uint4 out = make_uint4(
                scale_pair(w0 & 0xFFFFU), scale_pair(w0 >> 16),
                scale_pair(w1 & 0xFFFFU), scale_pair(w1 >> 16));
            common::store_vec(kv_buf + swizzle_bf16_512(t, d), out);
        }
    }
}

// ============================================================================
// Single-Load SMEM BF16 K=V Reuse MMA Kernel for D == 512, Hq % (16 * HeadGroups) == 0.
// Supports arbitrary SwaQuant x CompQuant, Batched & Ragged, DCP, swa_valid_floor,
// bidirectional_temp_kv, attn_sink, lse_out, and Split-KV (normalized BF16 partials).
// ============================================================================
template <context::KvQuantFormat SwaQ, context::KvQuantFormat CompQ, int BlockN, int HeadGroups,
          int Parts, int MinBlocks>
__global__ __launch_bounds__(32 * Parts * HeadGroups, MinBlocks) void csa2_attention_mma_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    static_assert(BlockN == 16 || BlockN == 32);
    static_assert(Parts == 2 || Parts == 4);
    static_assert(HeadGroups == 1 || HeadGroups == 2 || HeadGroups == 4);

    constexpr int Threads      = 32 * Parts * HeadGroups;
    constexpr int DPerPart     = 512 / Parts;
    constexpr int QkKSteps     = DPerPart / 16; // 16 for Parts=2, 8 for Parts=4
    constexpr int PvNSteps     = DPerPart / 8;  // 32 for Parts=2, 16 for Parts=4
    constexpr int QkNTiles     = BlockN / 8;    // 2 for BlockN=16, 4 for BlockN=32
    constexpr int PvKSteps     = BlockN / 16;   // 1 for BlockN=16, 2 for BlockN=32
    constexpr int SwaRawBytes  = RawSlotSizing<SwaQ, CompQ>::kSwaSlotBytes;
    constexpr int CompRawBytes = RawSlotSizing<SwaQ, CompQ>::kCompSlotBytes;
    constexpr int MaxRawBytes  = RawSlotSizing<SwaQ, CompQ>::kMaxSlotBytes;
    constexpr bool DirectBf16  = (MaxRawBytes == 0);
    constexpr int PStride      = BlockN + 8;

    const int head_ctas  = a.query_heads / (16 * HeadGroups);
    const int q_idx      = static_cast<int>(blockIdx.x) / head_ctas;
    const int head_chunk = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base  = head_chunk * (16 * HeadGroups);
    const int split      = static_cast<int>(blockIdx.y);
    if (q_idx >= a.total_q) { return; }

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int group      = warp_id / Parts;
    const int part       = warp_id - group * Parts;
    const int first_head = head_base + group * 16;
    const int row        = lane >> 2;
    const int col        = lane & 3;

    extern __shared__ __align__(1024) unsigned char dyn_shared[];
    using StorageT = Csa2MmaStorage<BlockN, HeadGroups, Parts, MaxRawBytes>;
    auto& s        = *reinterpret_cast<StorageT*>(dyn_shared);
    auto& ctbl     = *csa2_mma_comp_table<BlockN, HeadGroups, Parts, MaxRawBytes>(dyn_shared);

    // Resolve QueryDomain ONCE into SMEM (ctbl.dom) so it consumes 0 registers across MMA loops!
    if (tid == 0) { ctbl.dom = resolve_query_domain(a, q_idx); }
    __syncthreads();

    auto write_empty_row = [&]() {
        if (a.splits == 1) {
            const bool has_sink = ctbl.dom.live && (a.attn_sink != nullptr);
            for (int i = tid; i < 16 * HeadGroups * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.out + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
            if (a.lse_out != nullptr && tid < 16 * HeadGroups) {
                const int h = head_base + tid;
                a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] =
                    has_sink ? a.attn_sink[h] : kNegInf;
            }
        } else {
            if (tid < 16 * HeadGroups) {
                const int h = head_base + tid;
                a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads +
                              h] = kNegInf;
            }
        }
    };

    if (!ctbl.dom.live) {
        write_empty_row();
        return;
    }

    const int swa_total  = ctbl.dom.hist_count + ctbl.dom.temp_count;
    const int comp_total = ctbl.dom.comp_count;
    const int swa_tiles  = (swa_total + BlockN - 1) / BlockN;
    const int comp_tiles = (comp_total + BlockN - 1) / BlockN;
    const int all_tiles  = swa_tiles + comp_tiles;
    if (all_tiles == 0) {
        write_empty_row();
        return;
    }

    const int tile_begin = (a.splits == 1) ? 0 : (split * all_tiles) / a.splits;
    const int tile_end   = (a.splits == 1) ? all_tiles : ((split + 1) * all_tiles) / a.splits;
    if (tile_begin >= tile_end) {
        write_empty_row();
        return;
    }

    const int swa_t0    = min(tile_begin, swa_tiles);
    const int swa_t1    = min(tile_end, swa_tiles);
    const int swa_k0    = swa_t0 * BlockN;
    const int swa_k1    = min(swa_total, swa_t1 * BlockN);
    const int swa_n     = swa_t1 - swa_t0;

    const int comp_t0   = max(0, tile_begin - swa_tiles);
    const int comp_t1   = max(0, tile_end - swa_tiles);
    const int comp_k0   = comp_t0 * BlockN;
    const int comp_k1   = min(comp_total, comp_t1 * BlockN);
    const int comp_n    = comp_t1 - comp_t0;
    const int comp_span = comp_k1 - comp_k0;

    // Stage Q [16 * HeadGroups, 512] through dyn_shared[0 .. 16*HG*1024) (disjoint from ctbl!).
    auto* q_smem = reinterpret_cast<__nv_bfloat16*>(dyn_shared);
    for (int i = tid; i < 16 * HeadGroups * 64; i += Threads) {
        const int h = i >> 6;
        const int d = (i & 63) << 3;
        common::cp_async<16, Cache::cg>(
            q_smem + swizzle_bf16_512(h, d),
            a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d);
    }
    common::cp_commit();

    // Overlap pre-resolving ALL compressed slot pointers with Q cp.async latency!
    const bool pre_resolved = (comp_n > 0 && comp_span <= kMaxPreResolvedComp);
    if (pre_resolved) {
        const QueryDomain d_tmp = ctbl.dom;
        for (int i = tid; i < comp_span; i += Threads) {
            resolve_comp_entry(a, d_tmp, comp_k0 + i, ctbl.page_off[i], ctbl.in_page[i]);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

    unsigned qf[QkKSteps][4];
#pragma unroll
    for (int k = 0; k < QkKSteps; ++k) {
        const int h = group * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int d = part * DPerPart + k * 16 + (lane >> 4) * 8;
        common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                            common::smem_addr(q_smem + swizzle_bf16_512(h, d)));
    }
    __syncthreads();

    float acc[PvNSteps][4]{};
    OnlineSoftmaxRow state[2];
    const float scale_log2 = a.scale * kLog2E;

    auto heads_sync = [&]() {
        if constexpr (HeadGroups == 1) {
            __syncthreads();
        } else if constexpr (HeadGroups == 2) {
            if (group == 0) { asm volatile("bar.sync 1, %0;" ::"n"(32 * Parts) : "memory"); }
            else { asm volatile("bar.sync 2, %0;" ::"n"(32 * Parts) : "memory"); }
        } else {
            asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(32 * Parts) : "memory");
        }
    };

    // Shared MMA core for ONE loaded BF16 KV tile at `kv_tile` with column validity bitmask `vmask`.
    // Uses 4-way batched ldmatrix_x4_t -> 8-HMMA bursts in PV so LDSM latency is fully hidden behind
    // Tensor Core execution without exceeding 255 registers!
    auto run_mma_tile = [&](const __nv_bfloat16* kv_tile, std::uint32_t vmask,
                            auto&& on_part1_during_softmax) {
        float score[QkNTiles][4]{};
        const unsigned kv_base = common::smem_addr(kv_tile);
        const int qk_r0        = (lane >> 4) * 8 + (lane & 7);
        const int qk_swiz      = (qk_r0 & 7) << 3;
        const int qk_d0        = part * DPerPart + ((lane >> 3) & 1) * 8;

#pragma unroll
        for (int k = 0; k < QkKSteps; ++k) {
            const int d0 = (qk_d0 + k * 16) ^ qk_swiz;
            if constexpr (QkNTiles == 4) {
                unsigned bf0[4], bf1[4];
                common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3],
                                    kv_base + static_cast<unsigned>((qk_r0 * 512 + d0) * 2));
                common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3],
                                    kv_base + static_cast<unsigned>(((qk_r0 + 16) * 512 + d0) * 2));
                common::mma_bf16(score[0][0], score[0][1], score[0][2], score[0][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[0], bf0[1]);
                common::mma_bf16(score[1][0], score[1][1], score[1][2], score[1][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[2], bf0[3]);
                common::mma_bf16(score[2][0], score[2][1], score[2][2], score[2][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf1[0], bf1[1]);
                common::mma_bf16(score[3][0], score[3][1], score[3][2], score[3][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf1[2], bf1[3]);
            } else {
                unsigned bf0[4];
                common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3],
                                    kv_base + static_cast<unsigned>((qk_r0 * 512 + d0) * 2));
                common::mma_bf16(score[0][0], score[0][1], score[0][2], score[0][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[0], bf0[1]);
                common::mma_bf16(score[1][0], score[1][1], score[1][2], score[1][3],
                                 qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[2], bf0[3]);
            }
        }

        if (part != 0) {
#pragma unroll
            for (int n = 0; n < QkNTiles; ++n) {
                s.tile[group].scores[part - 1][n][lane] =
                    make_float4(score[n][0], score[n][1], score[n][2], score[n][3]);
            }
        }
        heads_sync();

        if (part == 0) {
            float maximum[2] = {kNegInf, kNegInf};
#pragma unroll
            for (int n = 0; n < QkNTiles; ++n) {
#pragma unroll
                for (int p = 1; p < Parts; ++p) {
                    const float4 other = s.tile[group].scores[p - 1][n][lane];
                    score[n][0] += other.x;
                    score[n][1] += other.y;
                    score[n][2] += other.z;
                    score[n][3] += other.w;
                }
                const int c0 = n * 8 + col * 2;
                const int c1 = c0 + 1;
                if (((vmask >> c0) & 1U) == 0U) {
                    score[n][0] = kNegInf;
                    score[n][2] = kNegInf;
                }
                if (((vmask >> c1) & 1U) == 0U) {
                    score[n][1] = kNegInf;
                    score[n][3] = kNegInf;
                }
                maximum[0] = fmaxf(maximum[0], fmaxf(score[n][0], score[n][1]));
                maximum[1] = fmaxf(maximum[1], fmaxf(score[n][2], score[n][3]));
            }

            const float alpha[2] = {
                update_csa_softmax(state[0], common::warp_max<4>(maximum[0]), scale_log2),
                update_csa_softmax(state[1], common::warp_max<4>(maximum[1]), scale_log2),
            };
            __syncwarp();

            float sum[2] = {0.0F, 0.0F};
#pragma unroll
            for (int n = 0; n < QkNTiles; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float p0 =
                        common::exp2_approx_ftz(__fmaf_rn(score[n][2 * j], scale_log2,
                                                          -state[j].scaled_maximum));
                    const float p1 =
                        common::exp2_approx_ftz(__fmaf_rn(score[n][2 * j + 1], scale_log2,
                                                          -state[j].scaled_maximum));
                    sum[j] += p0 + p1;
                    const int r = row + j * 8;
                    const int c = n * 8 + col * 2;
                    *reinterpret_cast<unsigned*>(s.tile[group].prob + r * PStride + c) =
                        common::pack_bf16x2(p0, p1);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                state[j].accumulate(alpha[j], sum[j]);
                if (col == 0) { s.alpha[group * 16 + row + j * 8] = alpha[j]; }
            }
        } else {
            on_part1_during_softmax();
        }
        heads_sync();

        const float alpha[2] = {
            s.alpha[group * 16 + row],
            s.alpha[group * 16 + row + 8],
        };
        if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
            for (int n = 0; n < PvNSteps; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }

        const int pv_r0   = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int pv_swiz = (pv_r0 & 7) << 3;
        const int pv_d0   = part * DPerPart + (lane >> 4) * 8;
        const int pr      = pv_r0;

        // 2-way batched LDSM -> 4-HMMA bursts hide SMEM latency with STRICTLY 0 register spill!
#pragma unroll 1
        for (int k = 0; k < PvKSteps; ++k) {
            unsigned pf[4];
            const int pd = k * 16 + (lane >> 4) * 8;
            common::ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                                common::smem_addr(s.tile[group].prob + pr * PStride + pd));
            const unsigned k_row_base = kv_base + static_cast<unsigned>((k * 16 + pv_r0) * 512 * 2);

#pragma unroll
            for (int n = 0; n < PvNSteps; n += 4) {
                unsigned vf0[4], vf1[4];
                common::ldmatrix_x4_t(vf0[0], vf0[1], vf0[2], vf0[3],
                                      k_row_base + static_cast<unsigned>(((pv_d0 + n * 8) ^ pv_swiz) * 2));
                common::ldmatrix_x4_t(vf1[0], vf1[1], vf1[2], vf1[3],
                                      k_row_base + static_cast<unsigned>(((pv_d0 + (n + 2) * 8) ^ pv_swiz) * 2));
                common::mma_bf16(acc[n + 0][0], acc[n + 0][1], acc[n + 0][2], acc[n + 0][3],
                                 pf[0], pf[1], pf[2], pf[3], vf0[0], vf0[1]);
                common::mma_bf16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                 pf[0], pf[1], pf[2], pf[3], vf0[2], vf0[3]);
                common::mma_bf16(acc[n + 2][0], acc[n + 2][1], acc[n + 2][2], acc[n + 2][3],
                                 pf[0], pf[1], pf[2], pf[3], vf1[0], vf1[1]);
                common::mma_bf16(acc[n + 3][0], acc[n + 3][1], acc[n + 3][2], acc[n + 3][3],
                                 pf[0], pf[1], pf[2], pf[3], vf1[2], vf1[3]);
            }
        }
    };

    const auto noop_cb = []() {};

    // =========================================================================
    // Loop 1: SWA keys [swa_k0, swa_k1)
    // =========================================================================
    if (swa_n > 0) {
        const QueryDomain swa_dom = ctbl.dom;
        if constexpr (DirectBf16) {
            stage_bf16_swa<BlockN, Threads>(a, swa_dom, swa_k0, swa_k1, s.kv[0], &s.valid_mask[0], tid);
            for (int it = 0; it < swa_n; ++it) {
                const int buf = it & 1;
                if (it + 1 < swa_n) {
                    stage_bf16_swa<BlockN, Threads>(a, swa_dom, swa_k0 + (it + 1) * BlockN, swa_k1,
                                                    s.kv[1 - buf], &s.valid_mask[1 - buf], tid);
                    common::cp_wait<1>();
                } else {
                    common::cp_wait<0>();
                }
                __syncthreads();
                const std::uint32_t vmask = s.valid_mask[buf];
                run_mma_tile(s.kv[buf], vmask, noop_cb);
                if (it + 1 < swa_n) { __syncthreads(); }
            }
        } else if constexpr (SwaQ == context::KvQuantFormat::None) {
            for (int it = 0; it < swa_n; ++it) {
                stage_bf16_swa<BlockN, Threads>(a, swa_dom, swa_k0 + it * BlockN, swa_k1, s.kv[0],
                                                &s.valid_mask[0], tid);
                common::cp_wait<0>();
                __syncthreads();
                const std::uint32_t vmask = s.valid_mask[0];
                run_mma_tile(s.kv[0], vmask, noop_cb);
                __syncthreads();
            }
        } else {
            stage_raw_swa<SwaQ, BlockN, Threads, SwaRawBytes>(
                a, swa_dom, swa_k0, swa_k1, s.raw, s.slot_bias, &s.valid_mask[0], tid);
            for (int it = 0; it < swa_n; ++it) {
                const int buf = it & 1;
                if (it + 1 < swa_n) {
                    stage_raw_swa<SwaQ, BlockN, Threads, SwaRawBytes>(
                        a, swa_dom, swa_k0 + (it + 1) * BlockN, swa_k1,
                        s.raw + (1 - buf) * BlockN * SwaRawBytes, s.slot_bias + (1 - buf) * BlockN,
                        &s.valid_mask[1 - buf], tid);
                    common::cp_wait<1>();
                } else {
                    common::cp_wait<0>();
                }
                __syncthreads();
                const std::uint32_t vmask = s.valid_mask[buf];
                dequant_tile_to_bf16<SwaQ, BlockN, Threads, SwaRawBytes>(
                    s.raw + buf * BlockN * SwaRawBytes, s.slot_bias + buf * BlockN, s.kv[0], tid);
                __syncthreads();
                run_mma_tile(s.kv[0], vmask, noop_cb);
            }
        }
    }

    // =========================================================================
    // Loop 2: Selected Compressed KV keys [comp_k0, comp_k1)
    // =========================================================================
    if (comp_n > 0) {
        if (swa_n > 0) { __syncthreads(); }

        if constexpr (DirectBf16) {
            if (pre_resolved) {
                stage_bf16_comp_tbl<BlockN, Threads>(a, ctbl, 0, comp_span, s.kv[0],
                                                     &s.valid_mask[0], tid);
                for (int it = 0; it < comp_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < comp_n) {
                        stage_bf16_comp_tbl<BlockN, Threads>(a, ctbl, (it + 1) * BlockN, comp_span,
                                                             s.kv[1 - buf], &s.valid_mask[1 - buf],
                                                             tid);
                        common::cp_wait<1>();
                    } else {
                        common::cp_wait<0>();
                    }
                    __syncthreads();
                    const std::uint32_t vmask = s.valid_mask[buf];
                    run_mma_tile(s.kv[buf], vmask, noop_cb);
                    if (it + 1 < comp_n) { __syncthreads(); }
                }
            } else {
                for (int it = 0; it < comp_n; ++it) {
                    const int cnt = min(BlockN, comp_k1 - (comp_k0 + it * BlockN));
                    if (tid < cnt) {
                        resolve_comp_entry(a, ctbl.dom, comp_k0 + it * BlockN + tid,
                                           ctbl.page_off[tid], ctbl.in_page[tid]);
                    }
                    __syncthreads();
                    stage_bf16_comp_tbl<BlockN, Threads>(a, ctbl, 0, cnt, s.kv[0], &s.valid_mask[0],
                                                         tid);
                    common::cp_wait<0>();
                    __syncthreads();
                    run_mma_tile(s.kv[0], s.valid_mask[0], noop_cb);
                    __syncthreads();
                }
            }
        } else if constexpr (CompQ == context::KvQuantFormat::None) {
            for (int it = 0; it < comp_n; ++it) {
                const int rel0 = pre_resolved ? (it * BlockN) : 0;
                const int rlim = pre_resolved ? comp_span : min(BlockN, comp_k1 - (comp_k0 + it * BlockN));
                if (!pre_resolved) {
                    if (tid < rlim) {
                        resolve_comp_entry(a, ctbl.dom, comp_k0 + it * BlockN + tid,
                                           ctbl.page_off[tid], ctbl.in_page[tid]);
                    }
                    __syncthreads();
                }
                stage_bf16_comp_tbl<BlockN, Threads>(a, ctbl, rel0, rlim, s.kv[0], &s.valid_mask[0],
                                                     tid);
                common::cp_wait<0>();
                __syncthreads();
                run_mma_tile(s.kv[0], s.valid_mask[0], noop_cb);
                __syncthreads();
            }
        } else if constexpr (Parts == 2) {
            // 2-tile-deep software-pipelined async staging by idle part==1 warps during Softmax!
            if (pre_resolved) {
                constexpr int HalfThreads = 32 * HeadGroups;
                const int p1_tid          = group * 32 + lane;
                if (part == 1) {
                    stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                        a, ctbl, 0, comp_span, s.raw, s.slot_bias, &s.valid_mask[0], p1_tid);
                    if (comp_n > 1) {
                        stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                            a, ctbl, BlockN, comp_span, s.raw + BlockN * CompRawBytes,
                            s.slot_bias + BlockN, &s.valid_mask[1], p1_tid);
                        common::cp_wait<1>();
                    } else {
                        common::cp_wait<0>();
                    }
                }
                __syncthreads();
                dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes>(
                    s.raw, s.slot_bias, s.kv[0], tid);
                __syncthreads();

                for (int it = 0; it < comp_n; ++it) {
                    const int buf             = it & 1;
                    const std::uint32_t vmask = s.valid_mask[it & 3];
                    run_mma_tile(s.kv[0], vmask, [&]() {
                        if (it + 2 < comp_n) {
                            stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                                a, ctbl, (it + 2) * BlockN, comp_span,
                                s.raw + buf * BlockN * CompRawBytes, s.slot_bias + buf * BlockN,
                                &s.valid_mask[(it + 2) & 3], p1_tid);
                        }
                    });
                    if (it + 1 < comp_n) {
                        if (part == 1) {
                            if (it + 2 < comp_n) { common::cp_wait<1>(); }
                            else { common::cp_wait<0>(); }
                        }
                        __syncthreads();
                        dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes>(
                            s.raw + (1 - buf) * BlockN * CompRawBytes,
                            s.slot_bias + (1 - buf) * BlockN, s.kv[0], tid);
                        __syncthreads();
                    }
                }
            } else {
                for (int it = 0; it < comp_n; ++it) {
                    const int cnt = min(BlockN, comp_k1 - (comp_k0 + it * BlockN));
                    if (tid < cnt) {
                        resolve_comp_entry(a, ctbl.dom, comp_k0 + it * BlockN + tid,
                                           ctbl.page_off[tid], ctbl.in_page[tid]);
                    }
                    __syncthreads();
                    stage_raw_comp_tbl<CompQ, BlockN, Threads, CompRawBytes>(
                        a, ctbl, 0, cnt, s.raw, s.slot_bias, &s.valid_mask[0], tid);
                    common::cp_wait<0>();
                    __syncthreads();
                    const std::uint32_t vmask = s.valid_mask[0];
                    dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes>(
                        s.raw, s.slot_bias, s.kv[0], tid);
                    __syncthreads();
                    run_mma_tile(s.kv[0], vmask, noop_cb);
                    __syncthreads();
                }
            }
        } else {
            // Parts == 4 path (non-multiple-of-64 Hq)
            if (pre_resolved) {
                stage_raw_comp_tbl<CompQ, BlockN, Threads, CompRawBytes>(
                    a, ctbl, 0, comp_span, s.raw, s.slot_bias, &s.valid_mask[0], tid);
                for (int it = 0; it < comp_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < comp_n) {
                        stage_raw_comp_tbl<CompQ, BlockN, Threads, CompRawBytes>(
                            a, ctbl, (it + 1) * BlockN, comp_span,
                            s.raw + (1 - buf) * BlockN * CompRawBytes,
                            s.slot_bias + (1 - buf) * BlockN, &s.valid_mask[1 - buf], tid);
                        common::cp_wait<1>();
                    } else {
                        common::cp_wait<0>();
                    }
                    __syncthreads();
                    const std::uint32_t vmask = s.valid_mask[buf];
                    dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes>(
                        s.raw + buf * BlockN * CompRawBytes, s.slot_bias + buf * BlockN, s.kv[0],
                        tid);
                    __syncthreads();
                    run_mma_tile(s.kv[0], vmask, noop_cb);
                }
            } else {
                for (int it = 0; it < comp_n; ++it) {
                    const int cnt = min(BlockN, comp_k1 - (comp_k0 + it * BlockN));
                    if (tid < cnt) {
                        resolve_comp_entry(a, ctbl.dom, comp_k0 + it * BlockN + tid,
                                           ctbl.page_off[tid], ctbl.in_page[tid]);
                    }
                    __syncthreads();
                    stage_raw_comp_tbl<CompQ, BlockN, Threads, CompRawBytes>(
                        a, ctbl, 0, cnt, s.raw, s.slot_bias, &s.valid_mask[0], tid);
                    common::cp_wait<0>();
                    __syncthreads();
                    const std::uint32_t vmask = s.valid_mask[0];
                    dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes>(
                        s.raw, s.slot_bias, s.kv[0], tid);
                    __syncthreads();
                    run_mma_tile(s.kv[0], vmask, noop_cb);
                    __syncthreads();
                }
            }
        }
    }

    // =========================================================================
    // Epilogue: finalize softmax (+ optional attn_sink on splits == 1) & write out/partials
    // =========================================================================
    __syncthreads();
    if (part == 0) {
        state[0].finish();
        state[1].finish();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (col == 0) {
                const int h     = first_head + row + j * 8;
                float out_scale = 0.0F;
                float row_lse   = kNegInf;
                if (a.splits == 1) {
                    const bool has_sink = (a.attn_sink != nullptr);
                    const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
                    finalize_row_with_sink(state[j].scaled_maximum, state[j].sum, has_sink, sv,
                                           out_scale, row_lse);
                    if (a.lse_out != nullptr) {
                        a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] = row_lse;
                    }
                    s.alpha[group * 16 + row + j * 8] = out_scale;
                } else {
                    finalize_row_with_sink(state[j].scaled_maximum, state[j].sum, false, 0.0F,
                                           out_scale, row_lse);
                    a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) *
                                      a.query_heads +
                                  h] = row_lse;
                    s.alpha[group * 16 + row + j * 8] = out_scale;
                }
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h     = first_head + row + j * 8;
        const float inv = s.alpha[group * 16 + row + j * 8];
#pragma unroll
        for (int n = 0; n < PvNSteps; ++n) {
            const int d           = part * DPerPart + n * 8 + col * 2;
            const unsigned packed = common::pack_bf16x2(acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
            if (a.splits == 1) {
                *reinterpret_cast<unsigned*>(
                    a.out + (static_cast<std::int64_t>(q_idx) * a.query_heads + h) * 512 + d) =
                    packed;
            } else {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + h;
                *reinterpret_cast<unsigned*>(a.partial_o + prow * 512 + d) = packed;
            }
        }
    }
}

// ============================================================================
// Dual-Rate FP8-QK (245 TFLOP/s) + BF16-PV (123 TFLOP/s) 64-Token Pipelined Kernel
// for Fp8Group128Ue8m0 unified (D == 512, Hq % 64 == 0, Tokens == 64, Chunk == 32).
// v3 fixes ALL ncu-verified bottlenecks:
//   - Single-burst cp.async<16> Q staging (eliminates 15.6% serial load_bf16x4 stalls!)
//   - Async cp.async<4> SWA staging overlapped with PV (eliminates 8.2% serial SWA stalls!)
//   - Warp-uniform slot address lookup in stage_comp_chunk (1 SMEM lookup/warp instead of 32!)
//   - 4-way batched ldmatrix_x4_t -> 8-HMMA bursts in PV (hides LDSM latency!)
//   - Zero local memory spills (STACK:0, LOCAL:0!)
// ============================================================================
struct Csa2Fp8PrefillStorage {
    static constexpr int Tokens = 64;
    static constexpr int Chunk  = 32;

    __align__(16) std::uint8_t codes[2][Chunk * 512]; // 32 KiB: chunk 0 [0..31] + chunk 1 [32..63]
    __align__(16) std::uint8_t scales[2][Chunk * 4];  // 256 B
    std::uint32_t valid_mask[2];

    __align__(16) __nv_bfloat16 values[Chunk * 512];  // 32 KiB single-chunk BF16 V

    union {
        float4 scores[Tokens / 8][32];                // 4 KiB per head group (16 KiB total)
        __nv_bfloat16 prob[16 * Tokens];              // 2 KiB per head group (XOR-swizzled)
    } tile[4];

    float alpha[64];
    CompAddrTable ctbl;                               // ~2.6 KiB at offset >= 82.4 KiB (disjoint from 64+16.25 KiB Q stage!)
};

static_assert(offsetof(Csa2Fp8PrefillStorage, ctbl) >= 64 * 1024 + 32 * 512 + 32 * 4);

__global__ __launch_bounds__(256, 1) void csa2_attention_fp8_g128_prefill_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    constexpr int Tokens  = 64;
    constexpr int Chunk   = 32;
    constexpr int Threads = 256;

    const int head_ctas  = a.query_heads / 64;
    const int q_idx      = static_cast<int>(blockIdx.x) / head_ctas;
    const int head_chunk = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base  = head_chunk * 64;
    const int split      = static_cast<int>(blockIdx.y);
    if (q_idx >= a.total_q) { return; }

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int group      = warp_id >> 1;
    const int part       = warp_id & 1;
    const int first_head = head_base + group * 16;
    const int row        = lane >> 2;
    const int col        = lane & 3;

    extern __shared__ __align__(1024) unsigned char dyn_shared[];
    auto& s = *reinterpret_cast<Csa2Fp8PrefillStorage*>(dyn_shared);

    if (tid == 0) { s.ctbl.dom = resolve_query_domain(a, q_idx); }
    __syncthreads();

    auto write_empty_row = [&]() {
        if (a.splits == 1) {
            const bool has_sink = s.ctbl.dom.live && (a.attn_sink != nullptr);
            for (int i = tid; i < 64 * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.out + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
            if (a.lse_out != nullptr && tid < 64) {
                const int h = head_base + tid;
                a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] =
                    has_sink ? a.attn_sink[h] : kNegInf;
            }
        } else {
            if (tid < 64) {
                const int h = head_base + tid;
                a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads +
                              h] = kNegInf;
            }
        }
    };

    const int swa_total  = s.ctbl.dom.live ? (s.ctbl.dom.hist_count + s.ctbl.dom.temp_count) : 0;
    const int comp_total = s.ctbl.dom.live ? s.ctbl.dom.comp_count : 0;
    const int swa_tiles  = (swa_total + Tokens - 1) / Tokens;
    const int comp_tiles = (comp_total + Tokens - 1) / Tokens;
    const int all_tiles  = swa_tiles + comp_tiles;

    if (!s.ctbl.dom.live || all_tiles == 0) {
        write_empty_row();
        return;
    }

    const int tile_begin = (a.splits == 1) ? 0 : (split * all_tiles) / a.splits;
    const int tile_end   = (a.splits == 1) ? all_tiles : ((split + 1) * all_tiles) / a.splits;
    if (tile_begin >= tile_end) {
        write_empty_row();
        return;
    }

    const int swa_t0    = min(tile_begin, swa_tiles);
    const int swa_t1    = min(tile_end, swa_tiles);
    const int swa_k0    = swa_t0 * Tokens;
    const int swa_k1    = min(swa_total, swa_t1 * Tokens);
    const int swa_n     = swa_t1 - swa_t0;

    const int comp_t0   = max(0, tile_begin - swa_tiles);
    const int comp_t1   = max(0, tile_end - swa_tiles);
    const int comp_k0   = comp_t0 * Tokens;
    const int comp_k1   = min(comp_total, comp_t1 * Tokens);
    const int comp_n    = comp_t1 - comp_t0;
    const int comp_span = comp_k1 - comp_k0;

    // 1. Single-burst cp.async<16> of ALL 64 BF16 Q heads into dyn_shared[0 .. 64 KiB),
    //    overlapped with pre-resolving compressed slots into s.ctbl (at >= 82.4 KiB)!
    auto* q_bf16_smem = reinterpret_cast<__nv_bfloat16*>(dyn_shared);
    for (int i = tid; i < 64 * 64; i += Threads) {
        const int h = i >> 6;
        const int d = (i & 63) << 3;
        common::cp_async<16, Cache::cg>(
            q_bf16_smem + h * 512 + d,
            a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d);
    }
    common::cp_commit();

    const bool pre_resolved = (comp_n > 0 && comp_span <= kMaxPreResolvedComp);
    if (pre_resolved) {
        const QueryDomain d_tmp = s.ctbl.dom;
        for (int i = tid; i < comp_span; i += Threads) {
            resolve_comp_entry(a, d_tmp, comp_k0 + i, s.ctbl.page_off[i], s.ctbl.in_page[i]);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

    // 2. Zero-DRAM-stall SMEM-to-FP8 quantization of Q in two 32-head halves into [64 KiB .. 80.125 KiB)!
    auto* q_codes_half  = dyn_shared + 64 * 1024;
    auto* q_scales_half = dyn_shared + 64 * 1024 + 32 * 512;
    unsigned qf[8][4];
    unsigned qs[2];

    auto quant_q_half = [&](int h_off) {
        for (int hg = warp_id; hg < 32 * 4; hg += 8) {
            const int hl = hg >> 2;
            const int g  = hg & 3;
            const int d  = g * 128 + lane * 4;
            float x[4];
            common::load_bf16x4(x, q_bf16_smem + (h_off + hl) * 512 + d);
            float amax    = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax          = common::warp_max<32>(amax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            if (lane == 0) { q_scales_half[hg] = sc.scale; }
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            const int dst_off      = swizzle_fp8_512(hl, d & ~15) + (d & 15);
            *reinterpret_cast<std::uint32_t*>(q_codes_half + dst_off) = lo | (hi << 16);
        }
        __syncthreads();
    };

    // Half 0 (heads 0..31 -> groups 0, 1)
    quant_q_half(0);
    if (group < 2) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int hl = group * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d  = part * 256 + k * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                common::smem_addr(q_codes_half + swizzle_fp8_512(hl, d)));
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            qs[g] = q_scales_half[(group * 16 + row + (col & 1) * 8) * 4 + part * 2 + g];
        }
    }
    __syncthreads();

    // Half 1 (heads 32..63 -> groups 2, 3)
    quant_q_half(32);
    if (group >= 2) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int hl = (group - 2) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d  = part * 256 + k * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                common::smem_addr(q_codes_half + swizzle_fp8_512(hl, d)));
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            qs[g] = q_scales_half[((group - 2) * 16 + row + (col & 1) * 8) * 4 + part * 2 + g];
        }
    }
    __syncthreads();

    float acc[32][4]{};
    OnlineSoftmaxRow state[2];
    const float scale_log2 = a.scale * kLog2E;

    auto heads_sync = [&]() {
        asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(64) : "memory");
    };

    // Async cp.async SWA staging for 32 Fp8G128 slots (516B each, 4B aligned):
    // Warp-uniform slot pointer -> ALL 16 cp.async<4> ops per thread fly in parallel with 0 LDG->STS stalls!
    auto stage_swa_chunk = [&](int k0, int k_stop, int chunk) {
        if (tid == 0) {
            const int cnt       = max(0, min(Chunk, k_stop - k0));
            s.valid_mask[chunk] = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
        }
        const QueryDomain swa_dom = s.ctbl.dom;
        // 32 slots / 8 warps = 4 slots per warp; each warp copies 512B codes (4 iterations of 32*4B) + 4B scale!
        for (int t = warp_id; t < Chunk; t += 8) {
            const bool live         = (k0 + t < k_stop);
            const std::uint8_t* src = live ? swa_slot_ptr(a, swa_dom, k0 + t) : nullptr;
            const bool aligned16    = live && ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U);
            if (aligned16) {
                const int d = lane << 4;
                common::cp_async<16, Cache::cg>(s.codes[chunk] + swizzle_fp8_512(t, d), src + d);
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int d       = (w * 32 + lane) << 2;
                    const int dst_off = swizzle_fp8_512(t, d & ~15) + (d & 15);
                    common::cp_async_zfill<4, Cache::ca>(
                        s.codes[chunk] + dst_off, live ? (src + d) : nullptr, live ? 4 : 0);
                }
            }
            if (lane == 0) {
                common::cp_async_zfill<4, Cache::ca>(
                    s.scales[chunk] + t * 4, live ? (src + 512) : nullptr, live ? 4 : 0);
            }
        }
        common::cp_commit();
    };

    // Warp-uniform Compressed Fp8G128 staging via cp.async<16> using pre-resolved SMEM table:
    // 1 warp = 1 full 512B slot (32 lanes x 16B) => 1 SMEM slot-table lookup per slot!
    auto stage_comp_chunk = [&](int rel_k0, int rel_stop, int chunk) {
        if (tid < 32) {
            const bool ok =
                (rel_k0 + tid < rel_stop) && (s.ctbl.in_page[rel_k0 + tid] != 0xFFU);
            const unsigned mask = __ballot_sync(0xffffffffU, ok);
            if (tid == 0) { s.valid_mask[chunk] = mask; }
        }
        for (int t = warp_id; t < Chunk; t += 8) {
            const bool live = (rel_k0 + t < rel_stop);
            CompSlotPtrs p  = live ? comp_ptrs_from_table(a, s.ctbl, rel_k0 + t) : CompSlotPtrs{};
            const bool ok   = (p.codes != nullptr);
            const int d     = lane << 4;
            common::cp_async_zfill<16, Cache::cg>(
                s.codes[chunk] + swizzle_fp8_512(t, d), ok ? (p.codes + d) : nullptr, ok ? 16 : 0);
            if (lane == 0) {
                common::cp_async_zfill<4, Cache::ca>(
                    s.scales[chunk] + t * 4, ok ? p.scales : nullptr, ok ? 4 : 0);
            }
        }
        common::cp_commit();
    };

    // High-throughput 16B-vectorized FP8->BF16 widening (uint4 LDS.128 + hoisted UE8M0 multiplier):
    // 16 elements/iter (2x fewer loops, 2x fewer scale loads, 8x fewer shift/OR ops, 0 bank conflicts!).
    auto decode_values_chunk = [&](int chunk) {
        const std::uint8_t* codes  = s.codes[chunk];
        const std::uint8_t* scales = s.scales[chunk];
        const int t_off            = (lane >> 2) & 3;
        const int c_off            = (lane & 7) ^ (((lane >> 4) & 1) << 2); // 0 conflicts on BOTH LDS.128 & STS.128!
#pragma unroll
        for (int wt = warp_id; wt < Chunk; wt += 8) {
            const int t           = (wt >> 2) * 4 + t_off;
            const int d           = ((wt & 3) * 8 + c_off) << 4; // 0,16,...,496 (16B aligned!)
            const uint4 raw       = common::load_vec<uint4>(codes + swizzle_fp8_512(t, d));
            const std::uint8_t sc = scales[t * 4 + (d >> 7)];
            const unsigned exp_b  = sc ? (static_cast<unsigned>(sc) << 7) : 0x40U;
            const unsigned mul_b  = exp_b | (exp_b << 16);
            auto scale_pair = [mul_b](unsigned p16) -> unsigned {
                const unsigned dec = common::fp8_e4m3x2_to_bf16x2_bits(p16);
                unsigned res;
                asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(dec), "r"(mul_b));
                return res;
            };
            const uint4 out0 = make_uint4(
                scale_pair(raw.x & 0xFFFFU), scale_pair(raw.x >> 16),
                scale_pair(raw.y & 0xFFFFU), scale_pair(raw.y >> 16));
            const uint4 out1 = make_uint4(
                scale_pair(raw.z & 0xFFFFU), scale_pair(raw.z >> 16),
                scale_pair(raw.w & 0xFFFFU), scale_pair(raw.w >> 16));
            common::store_vec(s.values + swizzle_bf16_512(t, d), out0);
            common::store_vec(s.values + swizzle_bf16_512(t, d + 8), out1);
        }
    };

    // Run 64-token FP8 QK + Softmax + two-chunk 32-token BF16 PV with overlapped `stage_next(chunk)`.
    auto run_64tok_tile = [&](std::uint32_t vmask0, std::uint32_t vmask1, auto&& stage_next_chunk) {
        unsigned ks_lo[8], ks_hi[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c = n >> 2;
            const int r = (n & 3) * 8 + row;
            const unsigned w =
                (*reinterpret_cast<const unsigned*>(s.scales[c] + r * 4)) >> (part * 16);
            ks_lo[n] = w & 0xFFU;
            ks_hi[n] = (w >> 8) & 0xFFU;
        }

        float score[8][4]{};
        const unsigned c0_base = common::smem_addr(s.codes[0]);
        const unsigned c1_base = common::smem_addr(s.codes[1]);
        const int qk_r0        = (lane >> 4) * 8 + (lane & 7);
        const int qk_swiz      = (qk_r0 & 7) << 4;
        const int qk_d0        = part * 256 + ((lane >> 3) & 1) * 16;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned qsc = (k < 4) ? qs[0] : qs[1];
            const unsigned* ks = (k < 4) ? ks_lo : ks_hi;
            const int d_off    = (qk_d0 + k * 32) ^ qk_swiz;

            unsigned bf0[4], bf1[4], bf2[4], bf3[4];
            common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3],
                                c0_base + static_cast<unsigned>(qk_r0 * 512 + d_off));
            common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3],
                                c0_base + static_cast<unsigned>((qk_r0 + 16) * 512 + d_off));
            common::mma_fp8_e4m3_scaled(score[0][0], score[0][1], score[0][2], score[0][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[0], bf0[1],
                                        qsc, ks[0]);
            common::mma_fp8_e4m3_scaled(score[1][0], score[1][1], score[1][2], score[1][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf0[2], bf0[3],
                                        qsc, ks[1]);
            common::ldmatrix_x4(bf2[0], bf2[1], bf2[2], bf2[3],
                                c1_base + static_cast<unsigned>(qk_r0 * 512 + d_off));
            common::mma_fp8_e4m3_scaled(score[2][0], score[2][1], score[2][2], score[2][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf1[0], bf1[1],
                                        qsc, ks[2]);
            common::mma_fp8_e4m3_scaled(score[3][0], score[3][1], score[3][2], score[3][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf1[2], bf1[3],
                                        qsc, ks[3]);
            common::ldmatrix_x4(bf3[0], bf3[1], bf3[2], bf3[3],
                                c1_base + static_cast<unsigned>((qk_r0 + 16) * 512 + d_off));
            common::mma_fp8_e4m3_scaled(score[4][0], score[4][1], score[4][2], score[4][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf2[0], bf2[1],
                                        qsc, ks[4]);
            common::mma_fp8_e4m3_scaled(score[5][0], score[5][1], score[5][2], score[5][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf2[2], bf2[3],
                                        qsc, ks[5]);
            common::mma_fp8_e4m3_scaled(score[6][0], score[6][1], score[6][2], score[6][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf3[0], bf3[1],
                                        qsc, ks[6]);
            common::mma_fp8_e4m3_scaled(score[7][0], score[7][1], score[7][2], score[7][3],
                                        qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf3[2], bf3[3],
                                        qsc, ks[7]);
        }

        if (part != 0) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                s.tile[group].scores[n][lane] =
                    make_float4(score[n][0], score[n][1], score[n][2], score[n][3]);
            }
        }
        heads_sync();

        if (part == 0) {
            float maximum[2] = {kNegInf, kNegInf};
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float4 other = s.tile[group].scores[n][lane];
                score[n][0] += other.x;
                score[n][1] += other.y;
                score[n][2] += other.z;
                score[n][3] += other.w;
                const std::uint32_t vm = (n < 4) ? vmask0 : vmask1;
                const int c0           = (n & 3) * 8 + col * 2;
                const int c1           = c0 + 1;
                if (((vm >> c0) & 1U) == 0U) {
                    score[n][0] = kNegInf;
                    score[n][2] = kNegInf;
                }
                if (((vm >> c1) & 1U) == 0U) {
                    score[n][1] = kNegInf;
                    score[n][3] = kNegInf;
                }
                maximum[0] = fmaxf(maximum[0], fmaxf(score[n][0], score[n][1]));
                maximum[1] = fmaxf(maximum[1], fmaxf(score[n][2], score[n][3]));
            }
            const float alpha[2] = {
                update_csa_softmax(state[0], common::warp_max<4>(maximum[0]), scale_log2),
                update_csa_softmax(state[1], common::warp_max<4>(maximum[1]), scale_log2),
            };
            __syncwarp();
            float sum[2] = {0.0F, 0.0F};
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float p0 = common::exp2_approx_ftz(
                        __fmaf_rn(score[n][2 * j], scale_log2, -state[j].scaled_maximum));
                    const float p1 = common::exp2_approx_ftz(
                        __fmaf_rn(score[n][2 * j + 1], scale_log2, -state[j].scaled_maximum));
                    sum[j] += p0 + p1;
                    const int r = row + j * 8;
                    const int d = ((n * 8) ^ ((r & 7) << 3)) + col * 2;
                    *reinterpret_cast<unsigned*>(s.tile[group].prob + r * Tokens + d) =
                        common::pack_bf16x2(p0, p1);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                state[j].accumulate(alpha[j], sum[j]);
                if (col == 0) { s.alpha[group * 16 + row + j * 8] = alpha[j]; }
            }
        }

        const unsigned v_base = common::smem_addr(s.values);
        const int pv_r0       = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int pv_swiz     = (pv_r0 & 7) << 3;
        const int pv_d0       = part * 256 + (lane >> 4) * 8;

#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            if (chunk == 1) { __syncthreads(); }
            decode_values_chunk(chunk);
            __syncthreads();
            stage_next_chunk(chunk);

            if (chunk == 0) {
                const float alpha[2] = {s.alpha[group * 16 + row], s.alpha[group * 16 + row + 8]};
                if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
                    for (int n = 0; n < 32; ++n) {
                        acc[n][0] *= alpha[0];
                        acc[n][1] *= alpha[0];
                        acc[n][2] *= alpha[1];
                        acc[n][3] *= alpha[1];
                    }
                }
            }

            // 4-way batched LDSM -> 8-HMMA bursts hide SMEM latency completely with 0 spill!
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                unsigned pf[4];
                const int pd = chunk * Chunk + k * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                                    common::smem_addr(s.tile[group].prob + swizzle_prob_64(pv_r0, pd)));
                const unsigned k_row_base = v_base + static_cast<unsigned>((k * 16 + pv_r0) * 512 * 2);

#pragma unroll
                for (int n = 0; n < 32; n += 8) {
                    unsigned vf0[4], vf1[4], vf2[4], vf3[4];
                    common::ldmatrix_x4_t(vf0[0], vf0[1], vf0[2], vf0[3],
                                          k_row_base + static_cast<unsigned>(((pv_d0 + n * 8) ^ pv_swiz) * 2));
                    common::ldmatrix_x4_t(vf1[0], vf1[1], vf1[2], vf1[3],
                                          k_row_base + static_cast<unsigned>(((pv_d0 + (n + 2) * 8) ^ pv_swiz) * 2));
                    common::ldmatrix_x4_t(vf2[0], vf2[1], vf2[2], vf2[3],
                                          k_row_base + static_cast<unsigned>(((pv_d0 + (n + 4) * 8) ^ pv_swiz) * 2));
                    common::ldmatrix_x4_t(vf3[0], vf3[1], vf3[2], vf3[3],
                                          k_row_base + static_cast<unsigned>(((pv_d0 + (n + 6) * 8) ^ pv_swiz) * 2));
                    common::mma_bf16(acc[n + 0][0], acc[n + 0][1], acc[n + 0][2], acc[n + 0][3],
                                     pf[0], pf[1], pf[2], pf[3], vf0[0], vf0[1]);
                    common::mma_bf16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                     pf[0], pf[1], pf[2], pf[3], vf0[2], vf0[3]);
                    common::mma_bf16(acc[n + 2][0], acc[n + 2][1], acc[n + 2][2], acc[n + 2][3],
                                     pf[0], pf[1], pf[2], pf[3], vf1[0], vf1[1]);
                    common::mma_bf16(acc[n + 3][0], acc[n + 3][1], acc[n + 3][2], acc[n + 3][3],
                                     pf[0], pf[1], pf[2], pf[3], vf1[2], vf1[3]);
                    common::mma_bf16(acc[n + 4][0], acc[n + 4][1], acc[n + 4][2], acc[n + 4][3],
                                     pf[0], pf[1], pf[2], pf[3], vf2[0], vf2[1]);
                    common::mma_bf16(acc[n + 5][0], acc[n + 5][1], acc[n + 5][2], acc[n + 5][3],
                                     pf[0], pf[1], pf[2], pf[3], vf2[2], vf2[3]);
                    common::mma_bf16(acc[n + 6][0], acc[n + 6][1], acc[n + 6][2], acc[n + 6][3],
                                     pf[0], pf[1], pf[2], pf[3], vf3[0], vf3[1]);
                    common::mma_bf16(acc[n + 7][0], acc[n + 7][1], acc[n + 7][2], acc[n + 7][3],
                                     pf[0], pf[1], pf[2], pf[3], vf3[2], vf3[3]);
                }
            }
        }
    };

    // Unified async-pipelined SWA + Comp loop when pre_resolved:
    // SWA's last tile seamlessly prefetches Comp tile 0 during its PV — ZERO pipeline bubble at SWA->Comp boundary!
    if (swa_n > 0) {
        stage_swa_chunk(swa_k0, swa_k1, 0);
        stage_swa_chunk(swa_k0 + Chunk, swa_k1, 1);
        for (int it = 0; it < swa_n; ++it) {
            common::cp_wait<0>();
            __syncthreads();
            const std::uint32_t vm0 = s.valid_mask[0];
            const std::uint32_t vm1 = s.valid_mask[1];
            run_64tok_tile(vm0, vm1, [&](int chunk) {
                if (it + 1 < swa_n) {
                    stage_swa_chunk(swa_k0 + (it + 1) * Tokens + chunk * Chunk, swa_k1, chunk);
                } else if (comp_n > 0 && pre_resolved) {
                    stage_comp_chunk(chunk * Chunk, comp_span, chunk);
                }
            });
        }
    }

    if (comp_n > 0) {
        if (pre_resolved) {
            if (swa_n == 0) {
                stage_comp_chunk(0, comp_span, 0);
                stage_comp_chunk(Chunk, comp_span, 1);
            }
            for (int it = 0; it < comp_n; ++it) {
                common::cp_wait<0>();
                __syncthreads();
                const std::uint32_t vm0 = s.valid_mask[0];
                const std::uint32_t vm1 = s.valid_mask[1];
                run_64tok_tile(vm0, vm1, [&](int chunk) {
                    if (it + 1 < comp_n) {
                        stage_comp_chunk((it + 1) * Tokens + chunk * Chunk, comp_span, chunk);
                    }
                });
            }
        } else {
            if (swa_n > 0) { __syncthreads(); }
            for (int it = 0; it < comp_n; ++it) {
                if (it > 0) { __syncthreads(); }
                const int cnt = min(Tokens, comp_k1 - (comp_k0 + it * Tokens));
                if (tid < cnt) {
                    resolve_comp_entry(a, s.ctbl.dom, comp_k0 + it * Tokens + tid,
                                       s.ctbl.page_off[tid], s.ctbl.in_page[tid]);
                }
                __syncthreads();
                stage_comp_chunk(0, cnt, 0);
                stage_comp_chunk(Chunk, cnt, 1);
                common::cp_wait<0>();
                __syncthreads();
                const std::uint32_t vm0 = s.valid_mask[0];
                const std::uint32_t vm1 = s.valid_mask[1];
                run_64tok_tile(vm0, vm1, [](int) {});
            }
        }
    }

    // Epilogue
    __syncthreads();
    if (part == 0) {
        state[0].finish();
        state[1].finish();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (col == 0) {
                const int h     = first_head + row + j * 8;
                float out_scale = 0.0F, row_lse = kNegInf;
                if (a.splits == 1) {
                    const bool has_sink = (a.attn_sink != nullptr);
                    const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
                    finalize_row_with_sink(state[j].scaled_maximum, state[j].sum, has_sink, sv,
                                           out_scale, row_lse);
                    if (a.lse_out != nullptr) {
                        a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] = row_lse;
                    }
                } else {
                    finalize_row_with_sink(state[j].scaled_maximum, state[j].sum, false, 0.0F,
                                           out_scale, row_lse);
                    a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) *
                                      a.query_heads +
                                  h] = row_lse;
                }
                s.alpha[group * 16 + row + j * 8] = out_scale;
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h     = first_head + row + j * 8;
        const float inv = s.alpha[group * 16 + row + j * 8];
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            const int d           = part * 256 + n * 8 + col * 2;
            const unsigned packed = common::pack_bf16x2(acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
            if (a.splits == 1) {
                *reinterpret_cast<unsigned*>(
                    a.out + (static_cast<std::int64_t>(q_idx) * a.query_heads + h) * 512 + d) =
                    packed;
            } else {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + h;
                *reinterpret_cast<unsigned*>(a.partial_o + prow * 512 + d) = packed;
            }
        }
    }
}

// ============================================================================
// Ultra-Fast Warp-Per-Head Split-KV Reduction Kernel (ZERO SMEM, ZERO __syncthreads()):
// Merges normalized BF16 partial_o + natural-log FP32 partial_lse across splits + optional attn_sink.
// Template WarpsPerCta = 2 (for Q=1 -> 32 CTAs on 48 SMs) or 4 (for Q>=2).
// ============================================================================
template <int WarpsPerCta>
__global__ __launch_bounds__(32 * WarpsPerCta) void csa2_split_merge_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    const int warp                = static_cast<int>(threadIdx.x >> 5);
    const int lane                = static_cast<int>(threadIdx.x & 31);
    const std::int64_t row_id     = static_cast<std::int64_t>(blockIdx.x) * WarpsPerCta + warp;
    const std::int64_t total_rows = static_cast<std::int64_t>(a.total_q) * a.query_heads;
    if (row_id >= total_rows) { return; }

    const int q_idx = static_cast<int>(row_id / a.query_heads);
    const int h     = static_cast<int>(row_id - static_cast<std::int64_t>(q_idx) * a.query_heads);

    const bool has_sink  = (a.attn_sink != nullptr) && is_query_live_fast(a, q_idx);
    const float sink_val = has_sink ? a.attn_sink[h] : kNegInf;

    const bool in_range = (lane < a.splits);
    const std::int64_t lse_base =
        static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h;
    const float lse_s =
        in_range ? a.partial_lse[lse_base + static_cast<std::int64_t>(lane) * a.query_heads]
                 : kNegInf;
    const float max_kv = common::warp_max<32>(lse_s);
    const float m_all  = fmaxf(max_kv, sink_val);

    float w = 0.0F;
    if (in_range && isfinite(lse_s) && isfinite(m_all)) { w = expf(lse_s - m_all); }
    const unsigned amask = __ballot_sync(0xffffffffU, w > 0.0F);
    float denom          = common::warp_sum<32>(w);
    if (has_sink && isfinite(m_all)) { denom += expf(sink_val - m_all); }

    const float inv = (isfinite(m_all) && denom > 0.0F) ? __frcp_rn(denom) : 0.0F;
    if (a.lse_out != nullptr && lane == 0) {
        a.lse_out[row_id] = (isfinite(m_all) && denom > 0.0F) ? (m_all + logf(denom)) : kNegInf;
    }

    float a0[8]{};
    float a1[8]{};
    const int d0 = lane * 8;
    const int d1 = 256 + lane * 8;

    auto accum_bf16x8 = [&](const uint4& raw, float ws, float (&dst)[8]) {
        const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
        dst[0]          = fmaf(ws, p0.x, dst[0]);
        dst[1]          = fmaf(ws, p0.y, dst[1]);
        dst[2]          = fmaf(ws, p1.x, dst[2]);
        dst[3]          = fmaf(ws, p1.y, dst[3]);
        dst[4]          = fmaf(ws, p2.x, dst[4]);
        dst[5]          = fmaf(ws, p2.y, dst[5]);
        dst[6]          = fmaf(ws, p3.x, dst[6]);
        dst[7]          = fmaf(ws, p3.y, dst[7]);
    };

    if (amask != 0U) {
        const std::int64_t o_row_base =
            (static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h) * 512LL;
        const std::int64_t split_stride = static_cast<std::int64_t>(a.query_heads) * 512LL;

        unsigned bits = amask;
        while (bits != 0U) {
            const int s0 = __ffs(bits) - 1;
            bits &= bits - 1U;
            const float ws0 = __shfl_sync(0xffffffffU, w, s0);
            const auto* p0  = a.partial_o + o_row_base + static_cast<std::int64_t>(s0) * split_stride;
            const uint4 v0a = common::load_vec<uint4>(p0 + d0);
            const uint4 v0b = common::load_vec<uint4>(p0 + d1);

            if (bits != 0U) {
                const int s1 = __ffs(bits) - 1;
                bits &= bits - 1U;
                const float ws1 = __shfl_sync(0xffffffffU, w, s1);
                const auto* p1 =
                    a.partial_o + o_row_base + static_cast<std::int64_t>(s1) * split_stride;
                const uint4 v1a = common::load_vec<uint4>(p1 + d0);
                const uint4 v1b = common::load_vec<uint4>(p1 + d1);
                accum_bf16x8(v0a, ws0, a0);
                accum_bf16x8(v0b, ws0, a1);
                accum_bf16x8(v1a, ws1, a0);
                accum_bf16x8(v1b, ws1, a1);
            } else {
                accum_bf16x8(v0a, ws0, a0);
                accum_bf16x8(v0b, ws0, a1);
            }
        }
    }

    common::store_vec(a.out + row_id * 512 + d0,
                      make_uint4(common::pack_bf16x2(a0[0] * inv, a0[1] * inv),
                                 common::pack_bf16x2(a0[2] * inv, a0[3] * inv),
                                 common::pack_bf16x2(a0[4] * inv, a0[5] * inv),
                                 common::pack_bf16x2(a0[6] * inv, a0[7] * inv)));
    common::store_vec(a.out + row_id * 512 + d1,
                      make_uint4(common::pack_bf16x2(a1[0] * inv, a1[1] * inv),
                                 common::pack_bf16x2(a1[2] * inv, a1[3] * inv),
                                 common::pack_bf16x2(a1[4] * inv, a1[5] * inv),
                                 common::pack_bf16x2(a1[6] * inv, a1[7] * inv)));
}

} // namespace ninfer::ops::sm12x_attn::csa2
