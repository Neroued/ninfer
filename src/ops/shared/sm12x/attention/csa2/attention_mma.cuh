#pragma once

#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/attention/csa2/attention_epilogue.cuh"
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
    std::size_t swa_ring_scale_off   = 0; // Planar Fp8PerTokenFp32 scale offset inside layer ring
    std::int32_t local_swa_slots     = 0;
    std::int32_t swa_slot_bytes      = 0;

    // Zone 2: Current-step temp SWA
    const std::uint8_t* temp_swa     = nullptr;
    const float* temp_swa_scales     = nullptr; // Planar Fp8PerTokenFp32 [total_q]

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
    std::uint32_t comp_cp_size       = 1;
    std::uint32_t comp_cp_shift      = 0; // valid when comp_cp_pow2 == true
    bool comp_cp_pow2                = true;
    float scale                      = 0.0F;
    bool bidirectional_temp_kv       = false;
    bool has_compressed              = false;

    // Split-KV partials (used when splits > 1): normalized BF16 O_s + natural-log FP32 lse_s
    __nv_bfloat16* partial_o         = nullptr; // [total_q, splits, Hq, D] BF16 normalized
    float* partial_lse               = nullptr; // [total_q, splits, Hq] FP32 natural log (-inf if empty)
    std::int32_t splits              = 1;

    // Optional epilogue inverse_rope (tail rope_dim Interleaved, inverse == true)
    const float* rope_inv_freq       = nullptr; // optional Device FP32 [rope_dim / 2]
    float rope_log_theta             = 0.0F;
    float rope_attn_scale            = 1.0F;
    std::int32_t rope_dim            = 0;       // 0 => disabled
    std::int32_t rope_offset         = 0;       // head_dim - rope_dim
    bool rope_use_host_freq          = false;
    float rope_freq_2pi_hi[kMaxHostInvRopePairs]{};
    float rope_freq_2pi_lo[kMaxHostInvRopePairs]{};

    // Optional DCP=1 fused output ActivationPacket (guaranteed lse_out == nullptr)
    std::uint8_t* pkt_codes          = nullptr; // [pkt_k, pkt_tokens] U8 E4M3FN
    void* pkt_scales                 = nullptr; // float* for Fp8Row/Fp8Block; uint8_t* for Mxfp8
    __nv_bfloat16* pkt_bf16          = nullptr; // optional distinct BF16 packet view (e.g. Bf16Copy)
    std::int32_t pkt_k               = 0;
    std::int32_t pkt_tokens          = 0;
    std::int32_t pkt_heads_per_tok   = 0;
    std::int32_t pkt_groups          = 0;
    std::uint8_t pkt_kind            = kCsa2PktNone;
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
        if (a.num_seqs == 1) {
            d.seq       = 0;
            d.first_col = 0;
            seq_len     = a.total_q;
        } else {
            d.seq       = find_ragged_segment(a.cu_seqlens, a.num_seqs, q_idx);
            d.first_col = a.cu_seqlens[d.seq];
            seq_len     = a.cu_seqlens[d.seq + 1] - d.first_col;
        }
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

__device__ __forceinline__ const float* swa_slot_scale_ptr(const Csa2AttnArgs& a,
                                                           const QueryDomain& dom, int idx) {
    if (idx < dom.hist_count) {
        int lslot = dom.hist_slot0 + idx;
        if (lslot >= a.local_swa_slots) { lslot -= a.local_swa_slots; }
        return reinterpret_cast<const float*>(dom.before_ring + a.swa_ring_scale_off) + lslot;
    }
    const int j   = idx - dom.hist_count;
    const int col = dom.first_col + dom.temp_first + j * static_cast<int>(a.cp_size);
    return a.temp_swa_scales + col;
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
    std::uint32_t lp = (a.comp_cp_size > 1U)
                           ? (a.comp_cp_pow2 ? (gp >> a.comp_cp_shift) : (gp / a.comp_cp_size))
                           : gp;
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
    std::uint32_t valid_mask[kMaxPreResolvedComp / 32]; // precomputed 32-token validity bitmasks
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
    std::uint32_t lp = (a.comp_cp_size > 1U)
                           ? (a.comp_cp_pow2 ? (gp >> a.comp_cp_shift) : (gp / a.comp_cp_size))
                           : gp;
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
__device__ __forceinline__ float update_csa2_softmax(OnlineSoftmaxRow& state, float tile_max,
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

// Dual bank-conflict-free 128B XOR swizzle for FP8 [32, 512]:
// s(t) = {t[2], t[1]^t[3], t[0]} guarantees 0 bank conflicts on:
//   - cp.async<16> staging (fixed t, d = lane*16)
//   - QK ldmatrix_x4 (t = 0..7, 8..15)
//   - PV ldmatrix_x4_t byte-transpose (t = {0,1,4,5,8,9,12,13} and {2,3,6,7,10,11,14,15})
__device__ __forceinline__ int swizzle_fp8_512_dual(int r, int d) {
    const int s = (r & 7) ^ ((r & 8) >> 2);
    return r * 512 + (d ^ (s << 4));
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
    } else if constexpr (SwaQ == context::KvQuantFormat::Fp8PerTokenFp32) {
        // Planar 512B 16B-aligned codes + separate 4B FP32 scale per token!
        for (int i = tid; i < BlockN * 32; i += Stride) {
            const int t             = i >> 5;
            const int c             = i & 31;
            const bool live         = (k0 + t < k_stop);
            const std::uint8_t* src = live ? swa_slot_ptr(a, dom, k0 + t) : nullptr;
            common::cp_async_zfill<16, Cache::cg>(
                raw_buf + t * SwaRawBytes + c * 16, live ? (src + c * 16) : nullptr, live ? 16 : 0);
        }
        if (tid < BlockN) {
            const bool live   = (k0 + tid < k_stop);
            const float* ssrc = live ? swa_slot_scale_ptr(a, dom, k0 + tid) : nullptr;
            common::cp_async_zfill<4, Cache::ca>(raw_buf + tid * SwaRawBytes + 512, ssrc,
                                                 live ? 4 : 0);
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
        const std::uint8_t* const cbase = a.comp_arena + a.comp_code_off;
        const std::uint8_t* const sbase = a.comp_arena + a.comp_scale_off;
        // Loop A: 256B codes = 16 * 16B per slot (16 consecutive lanes = 1 full slot, 100% coalesced!)
        for (int i = tid; i < BlockN * 16; i += Stride) {
            const int t           = i >> 4;
            const int c           = i & 15;
            const int idx         = rel_k0 + t;
            const std::uint8_t ip = (idx < rel_stop) ? tbl.in_page[idx] : 0xFFU;
            const bool ok         = (ip != 0xFFU);
            const std::uint64_t pb =
                ok ? (static_cast<std::uint64_t>(tbl.page_off[idx]) << 8) : 0ULL;
            const std::uint8_t* src =
                ok ? (cbase + pb + (static_cast<std::uint32_t>(ip) << 8) + (c << 4)) : nullptr;
            common::cp_async_zfill<16, Cache::cg>(raw_buf + t * CompRawBytes + (c << 4), src,
                                                  ok ? 16 : 0);
        }
        // Loop B: 32B scales = 2 * 16B per slot (2 consecutive lanes = 1 full 32B scale block!)
        for (int i = tid; i < BlockN * 2; i += Stride) {
            const int t           = i >> 1;
            const int c           = i & 1;
            const int idx         = rel_k0 + t;
            const std::uint8_t ip = (idx < rel_stop) ? tbl.in_page[idx] : 0xFFU;
            const bool ok         = (ip != 0xFFU);
            const std::uint64_t pb =
                ok ? (static_cast<std::uint64_t>(tbl.page_off[idx]) << 8) : 0ULL;
            const std::uint8_t* src =
                ok ? (sbase + pb + (static_cast<std::uint32_t>(ip) << 5) + (c << 4)) : nullptr;
            common::cp_async_zfill<16, Cache::ca>(raw_buf + t * CompRawBytes + 256 + (c << 4), src,
                                                  ok ? 16 : 0);
        }
    } else if constexpr (CompQ == context::KvQuantFormat::Fp8Group128Ue8m0 ||
                         CompQ == context::KvQuantFormat::Fp8PerTokenFp32) {
        const std::uint8_t* const cbase = a.comp_arena + a.comp_code_off;
        const std::uint8_t* const sbase = a.comp_arena + a.comp_scale_off;
        // Loop A: 512B codes = 32 * 16B per slot (32 consecutive lanes = 1 full 512B slot!)
        for (int i = tid; i < BlockN * 32; i += Stride) {
            const int t           = i >> 5;
            const int c           = i & 31;
            const int idx         = rel_k0 + t;
            const std::uint8_t ip = (idx < rel_stop) ? tbl.in_page[idx] : 0xFFU;
            const bool ok         = (ip != 0xFFU);
            const std::uint64_t pb =
                ok ? (static_cast<std::uint64_t>(tbl.page_off[idx]) << 8) : 0ULL;
            const std::uint8_t* src =
                ok ? (cbase + pb + (static_cast<std::uint32_t>(ip) << 9) + (c << 4)) : nullptr;
            common::cp_async_zfill<16, Cache::cg>(raw_buf + t * CompRawBytes + (c << 4), src,
                                                  ok ? 16 : 0);
        }
        // Loop B: 4B scales per slot
        if (tid < BlockN) {
            const int idx         = rel_k0 + tid;
            const std::uint8_t ip = (idx < rel_stop) ? tbl.in_page[idx] : 0xFFU;
            const bool ok         = (ip != 0xFFU);
            const std::uint64_t pb =
                ok ? (static_cast<std::uint64_t>(tbl.page_off[idx]) << 8) : 0ULL;
            const std::uint8_t* src =
                ok ? (sbase + pb + (static_cast<std::uint32_t>(ip) << 2)) : nullptr;
            common::cp_async_zfill<4, Cache::ca>(raw_buf + tid * CompRawBytes + 512, src,
                                                 ok ? 4 : 0);
            bias_buf[tid] = 0U;
        }
    }
    common::cp_commit();
}

// Bank-conflict-free in-SMEM dequantize from raw_buf -> swizzled bf16 kv[BlockN, 512].
template <context::KvQuantFormat Quant, int BlockN, int Threads, int RawSlotBytes,
          bool FastFp8G128 = false>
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
    } else if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        // 16B-aligned 512B FP8 codes + 4B FP32 scale at byte 512: warp-tiled 16-elem dequant (0 bank conflicts!)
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
            const float sc           = *reinterpret_cast<const float*>(slot + 512);
            const uint4 raw          = common::load_vec<uint4>(slot + d);
            auto scale_pair = [sc](unsigned p16) -> unsigned {
                const float v0 = common::decode_e4m3(static_cast<std::uint8_t>(p16 & 0xFFU)) * sc;
                const float v1 = common::decode_e4m3(static_cast<std::uint8_t>(p16 >> 8)) * sc;
                return common::pack_bf16x2(v0, v1);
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
        if constexpr (FastFp8G128 && RawSlotBytes == 544) {
            // 16B-aligned Comp Fp8G128: warp-tiled 16-elem dequant (0 LDS/STS bank conflicts, 2x fewer iters!)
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
                const std::uint8_t sc    = slot[512 + (d >> 7)];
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
        } else {
            // 4B-aligned SWA Fp8G128 (minimal register footprint -> STACK:0 on Parts=2 HG=4 prefill_swa!)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (a.splits > 1) { cudaTriggerProgrammaticLaunchCompletion(); }
#endif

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
        write_empty_row_d512<HeadGroups, Threads>(a, q_idx, head_base, split, ctbl.dom.live, tid);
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
                update_csa2_softmax(state[0], common::warp_max<4>(maximum[0]), scale_log2),
                update_csa2_softmax(state[1], common::warp_max<4>(maximum[1]), scale_log2),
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
            // Parts == 4 path: 2-tile-deep software-pipelined async staging by idle part>=2 warps during Softmax!
            if (pre_resolved) {
                constexpr int HalfThreads = 64 * HeadGroups;
                const int p23_tid         = (group * 2 + (part - 2)) * 32 + lane;
                if (part >= 2) {
                    stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                        a, ctbl, 0, comp_span, s.raw, s.slot_bias, &s.valid_mask[0], p23_tid);
                    if (comp_n > 1) {
                        stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                            a, ctbl, BlockN, comp_span, s.raw + BlockN * CompRawBytes,
                            s.slot_bias + BlockN, &s.valid_mask[1], p23_tid);
                        common::cp_wait<1>();
                    } else {
                        common::cp_wait<0>();
                    }
                }
                __syncthreads();
                dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes, true>(
                    s.raw, s.slot_bias, s.kv[0], tid);
                __syncthreads();

                for (int it = 0; it < comp_n; ++it) {
                    const int buf             = it & 1;
                    const std::uint32_t vmask = s.valid_mask[it & 3];
                    run_mma_tile(s.kv[0], vmask, [&]() {
                        if (part >= 2 && it + 2 < comp_n) {
                            stage_raw_comp_tbl<CompQ, BlockN, HalfThreads, CompRawBytes>(
                                a, ctbl, (it + 2) * BlockN, comp_span,
                                s.raw + buf * BlockN * CompRawBytes, s.slot_bias + buf * BlockN,
                                &s.valid_mask[(it + 2) & 3], p23_tid);
                        }
                    });
                    if (it + 1 < comp_n) {
                        if (part >= 2) {
                            if (it + 2 < comp_n) { common::cp_wait<1>(); }
                            else { common::cp_wait<0>(); }
                        }
                        __syncthreads();
                        dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes, true>(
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
                    dequant_tile_to_bf16<CompQ, BlockN, Threads, CompRawBytes, true>(
                        s.raw, s.slot_bias, s.kv[0], tid);
                    __syncthreads();
                    run_mma_tile(s.kv[0], vmask, noop_cb);
                    __syncthreads();
                }
            }
        }
    }

    // =========================================================================
    // Epilogue: finalize softmax (+ optional attn_sink, inverse_rope, out_packet on splits == 1)
    // =========================================================================
    __syncthreads();
    if (a.splits == 1 && a.rope_dim > 0) {
        populate_inv_rope_smem(a, q_idx, reinterpret_cast<float2*>(dyn_shared), tid, Threads);
    }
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

    emit_mma_epilogue_layout_a<HeadGroups, Parts, PvNSteps>(
        a, acc, s.alpha, dyn_shared, q_idx, first_head, split, group, part, row, col, heads_sync);
}

// ============================================================================
// Full-Rate Dual-FP8 (245.4 TFLOP/s QK AND 245.4 TFLOP/s PV) Parts=4 Kernel
// for Fp8Group128Ue8m0 unified (D == 512, DPerPart == 128, Tokens == 32):
//   - Each warp owns exactly ONE G128 scale group (part in {0,1,2,3}) ->
//     16 Q regs + 64 acc regs => <= 128 regs/thread, STACK:0, 33% occupancy!
//   - 2-way parallel Softmax (part 0 -> rows 0..7, part 1 -> rows 8..15) with
//     disjoint half[2] union (ZERO extra barrier, ZERO SMEM overhead!) while
//     parts 2 & 3 transpose s_V into BF16 sv_bf16[group][4][32] in parallel!
//   - Native sm_121a BF16x2 P_scaled -> FP8 quantization (HMUL2 + HMNMX2 +
//     F2FP.E4M3.BF16) cuts P quant instructions by ~3.4x vs FP32!
//   - Stages=3 (HG=4, 1 CTA/SM, 1x KV load): 2-tile-deep prefetch with ZERO
//     extra CTA-wide __syncthreads() per tile!
//   - Stages=2 (HG=2, 2 CTAs/SM): fits 48 KiB SMEM for 2 CTAs/SM residency!
// ============================================================================
__device__ __forceinline__ void mma_fp8_e4m3_scaled_ab(
    float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned scale_a, unsigned short byte_a, unsigned scale_b,
    unsigned short byte_b) {
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "h"(byte_a),
                   "h"(kScaleThreadId), "r"(scale_b), "h"(byte_b), "h"(kScaleThreadId));
}

__device__ __forceinline__ unsigned mul_bf16x2_rn(unsigned a, unsigned b) {
    unsigned res;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
    return res;
}

__device__ __forceinline__ unsigned max_bf16x2(unsigned a, unsigned b) {
    unsigned res;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
    return res;
}

__device__ __forceinline__ std::uint16_t bf16x2_to_e4m3x2_sat(unsigned a) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    std::uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(res) : "r"(a));
    return res;
#else
    const float2 f = common::bf16x2_bits_to_float2(a);
    return __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
#endif
}

__device__ __forceinline__ void store_uint2_streaming(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

template <int HeadGroups, int Stages>
struct Csa2Fp8P4Storage {
    static constexpr int Tokens  = 32;
    static constexpr int PStride = 48; // 96B = 24 banks -> 0 bank conflicts on half-warp LDS.64!

    __align__(16) std::uint8_t codes[Stages][Tokens * 512]; // 32 KiB (Stages=2) or 48 KiB (Stages=3)
    __align__(16) std::uint8_t scales[Stages][Tokens * 4];  // 256 B or 384 B
    std::uint32_t valid_mask[Stages];

    struct {
        // Disjoint halves eliminate any WAR race between part 0 and part 1 during 2-way Softmax:
        //   half[0] is read/written ONLY by part 0 (rows 0..7)
        //   half[1] is read/written ONLY by part 1 (rows 8..15)
        union {
            float2 scores2[3][Tokens / 8][32]; // 3,072 B
            __nv_bfloat16 prob[8 * PStride];   //   768 B
        } half[2];
    } tile[HeadGroups];

    __align__(16) std::uint16_t sv_bf16[HeadGroups][4][Tokens]; // 256 B per group
    float alpha[16 * HeadGroups];
};

// Zero-spill, 100%-in-bounds 16B-coalesced staging for 516B (4B-aligned) Fp8G128 SWA slots.
__device__ __forceinline__ void stage_fp8g128_swa_slot_aligned(
    std::uint8_t* dst_codes, std::uint8_t* dst_scales, const std::uint8_t* src, bool live, int t,
    int lane) {
    if (!live) {
        common::store_vec(dst_codes + swizzle_fp8_512_dual(t, lane << 4), make_uint4(0, 0, 0, 0));
        if (lane == 0) { *reinterpret_cast<std::uint32_t*>(dst_scales + t * 4) = 0U; }
        return;
    }
    const unsigned misalign = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src) & 15U);
    if (misalign == 0U) {
        const uint4 v = common::load_vec<uint4>(src + (lane << 4));
        common::store_vec(dst_codes + swizzle_fp8_512_dual(t, lane << 4), v);
        if (lane == 0) {
            *reinterpret_cast<std::uint32_t*>(dst_scales + t * 4) =
                *reinterpret_cast<const std::uint32_t*>(src + 512);
        }
        return;
    }
    const unsigned lead_b = 16U - misalign; // 4, 8, or 12
    const unsigned lead_w = lead_b >> 2;    // 1, 2, or 3
    uint4 my_v{};
    if (lane < 31) {
        my_v = common::load_vec<uint4>(src + lead_b + (lane << 4));
    } else {
        const unsigned tail_off = lead_b + 496U;
        const unsigned t0       = *reinterpret_cast<const unsigned*>(src + tail_off);
        const unsigned t1       = (lead_w <= 2U)
                                      ? *reinterpret_cast<const unsigned*>(src + tail_off + 4U)
                                      : 0U;
        const unsigned t2       = (lead_w == 1U)
                                      ? *reinterpret_cast<const unsigned*>(src + tail_off + 8U)
                                      : 0U;
        my_v                    = make_uint4(t0, t1, t2, 0U);
        *reinterpret_cast<std::uint32_t*>(dst_scales + t * 4) =
            *reinterpret_cast<const std::uint32_t*>(src + 512);
    }
    unsigned head0 = 0U, head1 = 0U, head2 = 0U;
    if (lane == 0) {
        head0 = *reinterpret_cast<const unsigned*>(src + 0);
        if (lead_w >= 2U) { head1 = *reinterpret_cast<const unsigned*>(src + 4); }
        if (lead_w >= 3U) { head2 = *reinterpret_cast<const unsigned*>(src + 8); }
    }
    const unsigned p_y = __shfl_up_sync(0xffffffffU, my_v.y, 1);
    const unsigned p_z = __shfl_up_sync(0xffffffffU, my_v.z, 1);
    const unsigned p_w = __shfl_up_sync(0xffffffffU, my_v.w, 1);
    uint4 out_v;
    if (lead_w == 1U) {
        out_v = make_uint4((lane == 0) ? head0 : p_w, my_v.x, my_v.y, my_v.z);
    } else if (lead_w == 2U) {
        out_v = make_uint4((lane == 0) ? head0 : p_z, (lane == 0) ? head1 : p_w, my_v.x, my_v.y);
    } else {
        out_v = make_uint4((lane == 0) ? head0 : p_y, (lane == 0) ? head1 : p_z,
                           (lane == 0) ? head2 : p_w, my_v.x);
    }
    common::store_vec(dst_codes + swizzle_fp8_512_dual(t, lane << 4), out_v);
}

template <int HeadGroups, int Stages>
constexpr std::size_t csa2_fp8_p4_shared_bytes() {
    constexpr std::size_t kStruct = sizeof(Csa2Fp8P4Storage<HeadGroups, Stages>);
    // In-place BF16 Q burst uses dyn_shared[0 .. 16*HG*1024), quantized in-place to [0 .. 16*HG*528)
    constexpr std::size_t kQStage = static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL;
    constexpr std::size_t kBase   = ((kStruct > kQStage ? kStruct : kQStage) + 15ULL) & ~15ULL;
    return kBase + sizeof(CompAddrTable);
}

template <int HeadGroups, int Stages>
__device__ __forceinline__ CompAddrTable* csa2_fp8_p4_comp_table(unsigned char* dyn_shared) {
    constexpr std::size_t kStruct = sizeof(Csa2Fp8P4Storage<HeadGroups, Stages>);
    constexpr std::size_t kQStage = static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL;
    constexpr std::size_t kBase   = ((kStruct > kQStage ? kStruct : kQStage) + 15ULL) & ~15ULL;
    return reinterpret_cast<CompAddrTable*>(dyn_shared + kBase);
}

template <int HeadGroups, int Stages, int MinBlocks>
__global__ __launch_bounds__(128 * HeadGroups, MinBlocks) void csa2_attention_fp8_g128_p4_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    static_assert(HeadGroups == 1 || HeadGroups == 2 || HeadGroups == 4);
    static_assert(Stages == 2 || Stages == 3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (a.splits > 1) { cudaTriggerProgrammaticLaunchCompletion(); }
#endif
    constexpr int Parts   = 4;
    constexpr int Tokens  = 32;
    constexpr int Threads = 32 * Parts * HeadGroups;
    constexpr int Warps   = Parts * HeadGroups;
    constexpr int PStride = Csa2Fp8P4Storage<HeadGroups, Stages>::PStride;

    const int head_ctas  = a.query_heads / (16 * HeadGroups);
    const int q_idx      = static_cast<int>(blockIdx.x) / head_ctas;
    const int head_chunk = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base  = head_chunk * (16 * HeadGroups);
    const int split      = static_cast<int>(blockIdx.y);
    if (q_idx >= a.total_q) { return; }

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int group      = warp_id >> 2;
    const int part       = warp_id & 3;
    const int row        = lane >> 2;
    const int col        = lane & 3;

    extern __shared__ __align__(1024) unsigned char dyn_shared[];
    auto& s    = *reinterpret_cast<Csa2Fp8P4Storage<HeadGroups, Stages>*>(dyn_shared);
    auto& ctbl = *csa2_fp8_p4_comp_table<HeadGroups, Stages>(dyn_shared);

    if (tid == 0) { ctbl.dom = resolve_query_domain(a, q_idx); }
    __syncthreads();

    auto write_empty_row = [&]() {
        write_empty_row_d512<HeadGroups, Threads>(a, q_idx, head_base, split, ctbl.dom.live, tid);
    };

    const int swa_total  = ctbl.dom.live ? (ctbl.dom.hist_count + ctbl.dom.temp_count) : 0;
    const int comp_total = ctbl.dom.live ? ctbl.dom.comp_count : 0;
    const int swa_tiles  = (swa_total + Tokens - 1) / Tokens;
    const int comp_tiles = (comp_total + Tokens - 1) / Tokens;
    const int all_tiles  = swa_tiles + comp_tiles;
    if (!ctbl.dom.live || all_tiles == 0) {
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

    // 1. Single-burst cp.async<16> of BF16 Q overlapped 100% with resolve_comp_entry,
    //    then 1-pass in-place register quantization into q_fp8_tmp (2 barriers vs 5-9!)
    auto* q_bf16_smem = reinterpret_cast<__nv_bfloat16*>(dyn_shared);
    for (int i = tid; i < 16 * HeadGroups * 64; i += Threads) {
        const int h = i >> 6;
        const int d = (i & 63) << 3;
        common::cp_async<16, Cache::cg>(
            q_bf16_smem + h * 512 + d,
            a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d);
    }
    common::cp_commit();

    const bool pre_resolved = (comp_n > 0 && comp_span <= kMaxPreResolvedComp);
    if (pre_resolved) {
        const QueryDomain d_tmp = ctbl.dom;
        for (int i = tid; i < comp_span; i += Threads) {
            resolve_comp_entry(a, d_tmp, comp_k0 + i, ctbl.page_off[i], ctbl.in_page[i]);
        }
    }
    common::cp_wait<0>();
    __syncthreads();

    if (pre_resolved) {
        for (int ti = warp_id; ti < comp_n; ti += Warps) {
            const int idx       = ti * Tokens + lane;
            const bool ok       = (idx < comp_span) && (ctbl.in_page[idx] != 0xFFU);
            const unsigned mask = __ballot_sync(0xffffffffU, ok);
            if (lane == 0) { ctbl.valid_mask[ti] = mask; }
        }
    }

    constexpr int kHeadsPerWarp = (16 * HeadGroups) / Warps; // ALWAYS 4!
    uint2 q_tmp[kHeadsPerWarp][2];
    std::uint8_t qs_tmp[kHeadsPerWarp][2];
#pragma unroll
    for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const int h_local            = warp_id * kHeadsPerWarp + hi;
        const __nv_bfloat16* src_row = q_bf16_smem + h_local * 512;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d     = half * 256 + lane * 8;
            const uint4 raw = common::load_vec<uint4>(src_row + d);
            unsigned am     = max_bf16x2(max_bf16x2(raw.x & 0x7FFF7FFFU, raw.y & 0x7FFF7FFFU),
                                         max_bf16x2(raw.z & 0x7FFF7FFFU, raw.w & 0x7FFF7FFFU));
            am              = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
            am              = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
            const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
            const int exp =
                (amax_u16 == 0U) ? 127 : max(0, static_cast<int>((amax_u16 + 0x1FU) >> 7) - 8);
            qs_tmp[hi][half]          = static_cast<std::uint8_t>(exp);
            const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
            const unsigned inv_bf16x2 = inv16 | (inv16 << 16);
            const std::uint32_t w0 =
                static_cast<std::uint32_t>(
                    bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.x, inv_bf16x2))) |
                (static_cast<std::uint32_t>(
                     bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.y, inv_bf16x2)))
                 << 16);
            const std::uint32_t w1 =
                static_cast<std::uint32_t>(
                    bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.z, inv_bf16x2))) |
                (static_cast<std::uint32_t>(
                     bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.w, inv_bf16x2)))
                 << 16);
            q_tmp[hi][half] = make_uint2(w0, w1);
        }
    }
    __syncthreads();

    auto* q_fp8_tmp    = dyn_shared;
    auto* q_scales_tmp = dyn_shared + static_cast<std::size_t>(16 * HeadGroups) * 512ULL;
#pragma unroll
    for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const int h_local = warp_id * kHeadsPerWarp + hi;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d       = half * 256 + lane * 8;
            const int dst_off = swizzle_fp8_512_dual(h_local, d & ~15) + (d & 15);
            common::store_vec(q_fp8_tmp + dst_off, q_tmp[hi][half]);
            if ((lane & 3) == 0) {
                q_scales_tmp[h_local * 16 + half * 8 + (lane >> 2)] = qs_tmp[hi][half];
            }
        }
    }
    __syncthreads();

    unsigned qf[4][4];
    {
        const int hl = group * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int d0 = part * 128 + (lane >> 4) * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = d0 + k * 32;
            common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                common::smem_addr(q_fp8_tmp + swizzle_fp8_512_dual(hl, d)));
        }
    }
    const unsigned qs = *reinterpret_cast<const unsigned*>(
        q_scales_tmp + (group * 16 + row + (col & 1) * 8) * 16 + part * 4);
    __syncthreads();

    float acc[16][4]{};
    // Online softmax state: part 0 maintains rows 0..7 (j=0), part 1 maintains rows 8..15 (j=1)!
    OnlineSoftmaxRow my_state;
    const float scale_log2 = a.scale * kLog2E;

    auto heads_sync = [&]() {
        if constexpr (HeadGroups == 1) {
            __syncthreads();
        } else if constexpr (HeadGroups == 2) {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 2, 128;" ::: "memory"); }
        } else {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else if (group == 1) { asm volatile("bar.sync 2, 128;" ::: "memory"); }
            else if (group == 2) { asm volatile("bar.sync 3, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 4, 128;" ::: "memory"); }
        }
    };

    // Loop-invariant base pointers & swizzle column offsets for fast zero-multiply staging!
    const std::uint8_t* const comp_code_base  = a.comp_arena + a.comp_code_off;
    const std::uint8_t* const comp_scale_base = a.comp_arena + a.comp_scale_off;
    const int stage_lane_d                    = lane << 4;
    const int stage_swiz_d0 = stage_lane_d ^ (((warp_id & 7) ^ ((warp_id & 8) >> 2)) << 4);
    const int stage_swiz_d1 = stage_swiz_d0 ^ 32; // flips bit 5 when (t & 8) flips for Warps==8

    auto stage_swa_chunk = [&](int k0, int k_stop, int buf) {
        if (tid == 0) {
            const int cnt     = max(0, min(Tokens, k_stop - k0));
            s.valid_mask[buf] = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
        }
        for (int t = warp_id; t < Tokens; t += Warps) {
            const bool live         = (k0 + t < k_stop);
            const std::uint8_t* src = live ? swa_slot_ptr(a, ctbl.dom, k0 + t) : nullptr;
            const unsigned align =
                live ? static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src) & 15U) : 1U;
            if (align == 0U) {
                common::cp_async<16, Cache::cg>(
                    s.codes[buf] + swizzle_fp8_512_dual(t, stage_lane_d), src + stage_lane_d);
            } else if (align == 8U) {
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const int d       = (w * 32 + lane) << 3;
                    const int dst_off = swizzle_fp8_512_dual(t, d & ~15) + (d & 15);
                    common::cp_async<8, Cache::ca>(s.codes[buf] + dst_off, src + d);
                }
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int d       = (w * 32 + lane) << 2;
                    const int dst_off = swizzle_fp8_512_dual(t, d & ~15) + (d & 15);
                    common::cp_async_zfill<4, Cache::ca>(
                        s.codes[buf] + dst_off, live ? (src + d) : nullptr, live ? 4 : 0);
                }
            }
            if (lane == 0) {
                common::cp_async_zfill<4, Cache::ca>(
                    s.scales[buf] + t * 4, live ? (src + 512) : nullptr, live ? 4 : 0);
            }
        }
        common::cp_commit();
    };

    auto stage_comp_chunk = [&](int rel_k0, int rel_stop, int buf, bool write_vmask) {
        if (write_vmask && tid < 32) {
            const bool ok       = (rel_k0 + tid < rel_stop) && (ctbl.in_page[rel_k0 + tid] != 0xFFU);
            const unsigned mask = __ballot_sync(0xffffffffU, ok);
            if (tid == 0) { s.valid_mask[buf] = mask; }
        }
#pragma unroll
        for (int m = 0; m < Tokens / Warps; ++m) {
            const int t           = warp_id + m * Warps;
            const int idx         = rel_k0 + t;
            const std::uint8_t ip = (idx < rel_stop) ? ctbl.in_page[idx] : 0xFFU;
            const bool ok         = (ip != 0xFFU);
            const std::uint64_t page_b =
                ok ? (static_cast<std::uint64_t>(ctbl.page_off[idx]) << 8) : 0ULL;
            const std::uint8_t* c_src =
                ok ? (comp_code_base + page_b + (static_cast<std::uint32_t>(ip) << 9) + stage_lane_d)
                   : nullptr;
            int dst_off;
            if constexpr (Warps == 16) {
                dst_off = t * 512 + stage_swiz_d0;
            } else if constexpr (Warps == 8) {
                dst_off = t * 512 + ((m & 1) ? stage_swiz_d1 : stage_swiz_d0);
            } else {
                dst_off = swizzle_fp8_512_dual(t, stage_lane_d);
            }
            common::cp_async_zfill<16, Cache::cg>(s.codes[buf] + dst_off, c_src, ok ? 16 : 0);
            if (lane == 0) {
                const std::uint8_t* s_src =
                    ok ? (comp_scale_base + page_b + (static_cast<std::uint32_t>(ip) << 2)) : nullptr;
                common::cp_async_zfill<4, Cache::ca>(s.scales[buf] + t * 4, s_src, ok ? 4 : 0);
            }
        }
        common::cp_commit();
    };

    // Precompute warp-invariant QK & PV SMEM lane offsets
    const int qk_r0     = (lane >> 4) * 8 + (lane & 7);
    const int qk_swiz   = ((qk_r0 & 7) ^ ((qk_r0 & 8) >> 2)) << 4;
    const int qk_d0     = part * 128 + ((lane >> 3) & 1) * 16;

    const int pv_mat    = lane >> 3;
    const int pv_in8    = lane & 7;
    const int pv_t      = ((pv_mat >> 1) << 4) + ((pv_in8 >> 1) << 2) + ((pv_mat & 1) << 1) + (pv_in8 & 1);
    const int pv_swiz   = ((pv_t & 7) ^ ((pv_t & 8) >> 2)) << 4;
    const int pv_d_base = part * 128;

    auto run_32tok_tile = [&](int buf, std::uint32_t vmask) {
        // 1. FP8 QK MMA (245.4 TFLOP/s): pack 4 token scales into ONE u32!
        const unsigned ks_pack =
            static_cast<unsigned>(s.scales[buf][(0 * 8 + row) * 4 + part]) |
            (static_cast<unsigned>(s.scales[buf][(1 * 8 + row) * 4 + part]) << 8) |
            (static_cast<unsigned>(s.scales[buf][(2 * 8 + row) * 4 + part]) << 16) |
            (static_cast<unsigned>(s.scales[buf][(3 * 8 + row) * 4 + part]) << 24);

        float score[4][4]{};
        const unsigned c_base = common::smem_addr(s.codes[buf]);

        unsigned bf[2][4];
        common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3],
                            c_base + static_cast<unsigned>(qk_r0 * 512 + (qk_d0 ^ qk_swiz)));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d_off = (qk_d0 + k * 32) ^ qk_swiz;
            common::ldmatrix_x4(bf[1][0], bf[1][1], bf[1][2], bf[1][3],
                                c_base + static_cast<unsigned>((qk_r0 + 16) * 512 + d_off));
            mma_fp8_e4m3_scaled_ab(score[0][0], score[0][1], score[0][2], score[0][3],
                                   qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                   bf[0][0], bf[0][1], qs, static_cast<unsigned short>(k), ks_pack, 0);
            mma_fp8_e4m3_scaled_ab(score[1][0], score[1][1], score[1][2], score[1][3],
                                   qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                   bf[0][2], bf[0][3], qs, static_cast<unsigned short>(k), ks_pack, 1);
            if (k + 1 < 4) {
                const int d_nxt = (qk_d0 + (k + 1) * 32) ^ qk_swiz;
                common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3],
                                    c_base + static_cast<unsigned>(qk_r0 * 512 + d_nxt));
            }
            mma_fp8_e4m3_scaled_ab(score[2][0], score[2][1], score[2][2], score[2][3],
                                   qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                   bf[1][0], bf[1][1], qs, static_cast<unsigned short>(k), ks_pack, 2);
            mma_fp8_e4m3_scaled_ab(score[3][0], score[3][1], score[3][2], score[3][3],
                                   qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                   bf[1][2], bf[1][3], qs, static_cast<unsigned short>(k), ks_pack, 3);
        }

        // 2. Cross-part score scatter into disjoint half[0] (j=0) and half[1] (j=1)!
        if (part == 0) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s.tile[group].half[1].scores2[0][n][lane] = make_float2(score[n][2], score[n][3]);
            }
        } else if (part == 1) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s.tile[group].half[0].scores2[0][n][lane] = make_float2(score[n][0], score[n][1]);
            }
        } else {
            const int slot = part - 1; // 1 for part 2, 2 for part 3
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s.tile[group].half[0].scores2[slot][n][lane] = make_float2(score[n][0], score[n][1]);
                s.tile[group].half[1].scores2[slot][n][lane] = make_float2(score[n][2], score[n][3]);
            }
        }
        heads_sync();

        // 3. 2-way parallel Softmax (part 0 -> half[0], part 1 -> half[1]) in-place on score[n][0..1]
        //    overlapped with parts 2 & 3 transposing s_V into BF16 sv_bf16[group][4][32]!
        if (part < 2) {
            float maximum = kNegInf;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float v0 = (part == 0) ? score[n][0] : score[n][2];
                float v1 = (part == 0) ? score[n][1] : score[n][3];
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const float2 o = s.tile[group].half[part].scores2[p][n][lane];
                    v0 += o.x;
                    v1 += o.y;
                }
                const int c0 = n * 8 + col * 2;
                if (((vmask >> c0) & 1U) == 0U) { v0 = kNegInf; }
                if (((vmask >> (c0 + 1)) & 1U) == 0U) { v1 = kNegInf; }
                score[n][0] = v0;
                score[n][1] = v1;
                maximum     = fmaxf(maximum, fmaxf(v0, v1));
            }
            const float alpha =
                update_csa2_softmax(my_state, common::warp_max<4>(maximum), scale_log2);
            unsigned pk[4];
            float sum = 0.0F;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float p0 = common::exp2_approx_ftz(
                    __fmaf_rn(score[n][0], scale_log2, -my_state.scaled_maximum));
                const float p1 = common::exp2_approx_ftz(
                    __fmaf_rn(score[n][1], scale_log2, -my_state.scaled_maximum));
                sum += p0 + p1;
                pk[n] = common::pack_bf16x2(p0, p1);
            }
            my_state.accumulate(alpha, sum);
            if (col == 0) { s.alpha[group * 16 + row + part * 8] = alpha; }
            // Conflict-free 2-shuffle STS.64 prob write (0 STS & 0 LDS bank conflicts on PStride=48!)
            auto write_prob_half = [&](unsigned a0, unsigned a1, int t_off) {
                const unsigned v_swap = __shfl_xor_sync(0xffffffffU, (col < 2) ? a1 : a0, 2);
                const unsigned va     = (col < 2) ? a0 : v_swap;
                const unsigned vb     = (col < 2) ? v_swap : a1;
                const unsigned keep   = (col & 1) ? vb : va;
                const unsigned send   = (col & 1) ? va : vb;
                const unsigned recv   = __shfl_xor_sync(0xffffffffU, send, 1);
                const uint2 out = (col & 1) ? make_uint2(recv, keep) : make_uint2(keep, recv);
                common::store_vec(s.tile[group].half[part].prob + row * PStride + t_off + col * 4,
                                  out);
            };
            write_prob_half(pk[0], pk[1], 0);
            write_prob_half(pk[2], pk[3], 16);
        } else {
            // part 2 converts p=0,1; part 3 converts p=2,3 into exact BF16 UE8M0 bits!
            const std::uint32_t w = reinterpret_cast<const std::uint32_t*>(s.scales[buf])[lane];
            const int p0          = (part - 2) * 2;
            const unsigned sc0    = (w >> (p0 * 8)) & 0xFFU;
            const unsigned sc1    = (w >> ((p0 + 1) * 8)) & 0xFFU;
            s.sv_bf16[group][p0][lane] =
                static_cast<std::uint16_t>(sc0 ? (sc0 << 7) : 0x40U);
            s.sv_bf16[group][p0 + 1][lane] =
                static_cast<std::uint16_t>(sc1 ? (sc1 << 7) : 0x40U);
        }
        heads_sync();

        // 4. Rescale accumulator
        const float alpha[2] = {s.alpha[group * 16 + row], s.alpha[group * 16 + row + 8]};
        if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }

        // 5. Ultra-fast native BF16x2 P_scaled -> FP8 E4M3 quantization (absorbs s_V[t, part]!)
        const int t0    = col * 4;
        const int t1    = 16 + col * 4;
        const uint2 sv0 = common::load_vec<uint2>(&s.sv_bf16[group][part][t0]);
        const uint2 sv1 = common::load_vec<uint2>(&s.sv_bf16[group][part][t1]);

        unsigned pf[4];
        unsigned p_sc0 = 127U, p_sc1 = 127U;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint2 pb0 = common::load_vec<uint2>(s.tile[group].half[j].prob + row * PStride + t0);
            const uint2 pb1 = common::load_vec<uint2>(s.tile[group].half[j].prob + row * PStride + t1);
            const unsigned q0x = mul_bf16x2_rn(pb0.x, sv0.x);
            const unsigned q0y = mul_bf16x2_rn(pb0.y, sv0.y);
            const unsigned q1x = mul_bf16x2_rn(pb1.x, sv1.x);
            const unsigned q1y = mul_bf16x2_rn(pb1.y, sv1.y);
            unsigned am = max_bf16x2(max_bf16x2(q0x, q0y), max_bf16x2(q1x, q1y));
            am          = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
            am          = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
            const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
            const int exp =
                (amax_u16 == 0U) ? 127 : max(0, static_cast<int>((amax_u16 + 0x1FU) >> 7) - 8);
            if (j == 0) { p_sc0 = static_cast<unsigned>(exp); }
            else { p_sc1 = static_cast<unsigned>(exp); }
            const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
            const unsigned inv_bf16x2 = inv16 | (inv16 << 16);
            const unsigned w0 =
                static_cast<unsigned>(bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(q0x, inv_bf16x2))) |
                (static_cast<unsigned>(bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(q0y, inv_bf16x2))) << 16);
            const unsigned w1 =
                static_cast<unsigned>(bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(q1x, inv_bf16x2))) |
                (static_cast<unsigned>(bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(q1y, inv_bf16x2))) << 16);
            if (j == 0) {
                pf[0] = w0;
                pf[2] = w1;
            } else {
                pf[1] = w0;
                pf[3] = w1;
            }
        }
        const unsigned p_scale = (col & 1) ? p_sc1 : p_sc0;

        // 6. Full-rate FP8 PV MMA (245.4 TFLOP/s): 8 double-buffered ldmatrix_x4_t + PRMT -> 16 FP8 MMAs!
        const unsigned pv_row_base = c_base + static_cast<unsigned>(pv_t * 512);
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              pv_row_base + static_cast<unsigned>(pv_d_base ^ pv_swiz));
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int cur = n & 1;
            const int nxt = cur ^ 1;
            if (n + 1 < 8) {
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    pv_row_base + static_cast<unsigned>((pv_d_base + (n + 1) * 16) ^ pv_swiz));
            }
            const unsigned b_ev0 = __byte_perm(vf[cur][0], vf[cur][1], 0x6420U);
            const unsigned b_ev1 = __byte_perm(vf[cur][2], vf[cur][3], 0x6420U);
            const unsigned b_od0 = __byte_perm(vf[cur][0], vf[cur][1], 0x7531U);
            const unsigned b_od1 = __byte_perm(vf[cur][2], vf[cur][3], 0x7531U);
            common::mma_fp8_e4m3_scaled(acc[2 * n][0], acc[2 * n][1], acc[2 * n][2], acc[2 * n][3],
                                        pf[0], pf[1], pf[2], pf[3], b_ev0, b_ev1, p_scale, 0x7FU);
            common::mma_fp8_e4m3_scaled(acc[2 * n + 1][0], acc[2 * n + 1][1], acc[2 * n + 1][2],
                                        acc[2 * n + 1][3], pf[0], pf[1], pf[2], pf[3],
                                        b_od0, b_od1, p_scale, 0x7FU);
        }
    };

    // Cleanly separated SWA (fast 16B aligned load, kills 321us of LDGSTS.32!) +
    // Hot Comp (pure 16B cp.async 3-stage/2-stage ring, ZERO SWA branches inside Comp!)
    if (pre_resolved || comp_n == 0) {
        if (swa_n > 0) {
            const QueryDomain d_swa = ctbl.dom;
            for (int it = 0; it < swa_n; ++it) {
                const int buf = it & 1;
                const int k0  = swa_k0 + it * Tokens;
                if (it > 0) { __syncthreads(); }
#pragma unroll 1
                for (int m = 0; m < Tokens / Warps; ++m) {
                    const int t             = warp_id + m * Warps;
                    const bool live         = (k0 + t < swa_k1);
                    const std::uint8_t* src = live ? swa_slot_ptr(a, d_swa, k0 + t) : nullptr;
                    stage_fp8g128_swa_slot_aligned(s.codes[buf], s.scales[buf], src, live, t, lane);
                }
                __syncthreads();
                const int cnt             = max(0, min(Tokens, swa_k1 - k0));
                const std::uint32_t vmask = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
                run_32tok_tile(buf, vmask);
            }
            if (comp_n > 0) { __syncthreads(); }
        }
        if (comp_n > 0) {
            if constexpr (Stages == 3) {
                stage_comp_chunk(0, comp_span, 0, false);
                if (comp_n > 1) { stage_comp_chunk(Tokens, comp_span, 1, false); }
                int buf = 0;
                for (int it = 0; it < comp_n; ++it) {
                    if (it + 1 < comp_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    if (it + 2 < comp_n) {
                        const int nxt2 = (buf == 0) ? 2 : (buf == 1 ? 0 : 1);
                        stage_comp_chunk((it + 2) * Tokens, comp_span, nxt2, false);
                    }
                    run_32tok_tile(buf, ctbl.valid_mask[it]);
                    buf = (buf == 2) ? 0 : (buf + 1);
                }
            } else {
                stage_comp_chunk(0, comp_span, 0, false);
                if (comp_n > 1) { stage_comp_chunk(Tokens, comp_span, 1, false); }
                for (int it = 0; it < comp_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < comp_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    run_32tok_tile(buf, ctbl.valid_mask[it]);
                    if (it + 2 < comp_n) {
                        __syncthreads();
                        stage_comp_chunk((it + 2) * Tokens, comp_span, buf, false);
                    }
                }
            }
        }
    } else {
        // SWA double-buffered, then Comp streaming resolution (top_k > 512 fallback)
        if (swa_n > 0) {
            stage_swa_chunk(swa_k0, swa_k1, 0);
            if (swa_n > 1) { stage_swa_chunk(swa_k0 + Tokens, swa_k1, 1); }
            for (int it = 0; it < swa_n; ++it) {
                const int buf = it & 1;
                if (it + 1 < swa_n) { common::cp_wait<1>(); }
                else { common::cp_wait<0>(); }
                __syncthreads();
                const std::uint32_t vmask = s.valid_mask[buf];
                run_32tok_tile(buf, vmask);
                if (it + 2 < swa_n) {
                    __syncthreads();
                    stage_swa_chunk(swa_k0 + (it + 2) * Tokens, swa_k1, buf);
                }
            }
            __syncthreads();
        }
        for (int it = 0; it < comp_n; ++it) {
            if (it > 0) { __syncthreads(); }
            const int cnt = min(Tokens, comp_k1 - (comp_k0 + it * Tokens));
            if (tid < cnt) {
                resolve_comp_entry(a, ctbl.dom, comp_k0 + it * Tokens + tid,
                                   ctbl.page_off[tid], ctbl.in_page[tid]);
            }
            __syncthreads();
            stage_comp_chunk(0, cnt, 0, true);
            common::cp_wait<0>();
            __syncthreads();
            run_32tok_tile(0, s.valid_mask[0]);
        }
    }

    // Epilogue: recompute block/head indices so prologue variables don't stay live across the MMA loop (STACK:0!)
    __syncthreads();
    const int ep_head_ctas  = a.query_heads / (16 * HeadGroups);
    const int ep_q_idx      = static_cast<int>(blockIdx.x) / ep_head_ctas;
    const int ep_head_base  = (static_cast<int>(blockIdx.x) - ep_q_idx * ep_head_ctas) * (16 * HeadGroups);
    const int ep_first_head = ep_head_base + group * 16;
    const int ep_split      = static_cast<int>(blockIdx.y);
    if (a.splits == 1 && a.rope_dim > 0) {
        populate_inv_rope_smem(a, ep_q_idx, reinterpret_cast<float2*>(dyn_shared), tid, Threads);
    }
    if (part < 2) {
        my_state.finish();
        if (col == 0) {
            const int r     = row + part * 8;
            const int h     = ep_first_head + r;
            float out_scale = 0.0F, row_lse = kNegInf;
            if (a.splits == 1) {
                const bool has_sink = (a.attn_sink != nullptr);
                const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, has_sink, sv,
                                       out_scale, row_lse);
                if (a.lse_out != nullptr) {
                    a.lse_out[static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h] = row_lse;
                }
            } else {
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, false, 0.0F,
                                       out_scale, row_lse);
                a.partial_lse[(static_cast<std::int64_t>(ep_q_idx) * a.splits + ep_split) *
                                  a.query_heads +
                              h] = row_lse;
            }
            s.alpha[group * 16 + r] = out_scale;
        }
    }
    __syncthreads();

    emit_mma_epilogue_layout_b<HeadGroups>(a, acc, s.alpha, dyn_shared, ep_q_idx, ep_first_head,
                                           ep_split, group, part, row, col, heads_sync);
}

// ============================================================================
// High-Occupancy 2-CTA/SM Parts=4, HG=2 Hybrid FP8-QK (245.4T) + Exact-P BF16-PV (122.9T)
// Kernel for Native NVFP4+FP8G32 (Swa=Fp8Group32Ue8m0 + Comp=Nvfp4Group16Ue4m3, D == 512):
//   - SWA Fp8G32: zero-loss 2-stage cp.async directly into swizzled FP8 SMEM (33 KiB).
//   - Comp Nvfp4G16: 2-stage cp.async raw NVFP4 (18 KiB) overlapped with MMA, unpacked once
//     into 16 KiB swizzled FP8 G32 SMEM (<= 0.004 rel_l2 vs FP64!).
//   - Q quantized once to MXFP8 G32 (qf[4][4] = 16 regs!) -> REG <= 128, STACK:0!
//   - PV keeps P in exact BF16, scales P by s_V[t, g32] (1 HMUL2/MMA), converts FP8 V -> BF16
//     on-the-fly in registers via single-instruction cvt.rn.bf16x2.e4m3x2 (only 8 ldmatrix_x4_t!).
//   - Total SMEM ~48.4 KiB <= 49.5 KiB -> 2 CTAs/SM (16 warps/SM = 33.3% occ), 163.6T Roof!
// ============================================================================
__device__ __forceinline__ uint2 nvfp4_u32_to_e4m3x8_scaled(std::uint32_t w, unsigned sc_rel_bf16x2) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    unsigned v0, v1, v2, v3;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
        : "r"(w));
    const unsigned m0 = mul_bf16x2_rn(v0, sc_rel_bf16x2);
    const unsigned m1 = mul_bf16x2_rn(v1, sc_rel_bf16x2);
    const unsigned m2 = mul_bf16x2_rn(v2, sc_rel_bf16x2);
    const unsigned m3 = mul_bf16x2_rn(v3, sc_rel_bf16x2);
    unsigned r0, r1;
    asm("{\n"
        ".reg .b16 h0, h1, h2, h3;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, %2;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h1, %3;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h2, %4;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h3, %5;\n"
        "mov.b32 %0, {h0, h1};\n"
        "mov.b32 %1, {h2, h3};\n"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3));
    return make_uint2(r0, r1);
#else
    const unsigned q0 = static_cast<unsigned>(bf16x2_to_e4m3x2_sat(
        common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w & 0xFFU), sc_rel_bf16x2)));
    const unsigned q1 = static_cast<unsigned>(bf16x2_to_e4m3x2_sat(
        common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w >> 8) & 0xFFU), sc_rel_bf16x2)));
    const unsigned q2 = static_cast<unsigned>(bf16x2_to_e4m3x2_sat(
        common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w >> 16) & 0xFFU), sc_rel_bf16x2)));
    const unsigned q3 = static_cast<unsigned>(bf16x2_to_e4m3x2_sat(
        common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w >> 24), sc_rel_bf16x2)));
    return make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
#endif
}

__device__ __forceinline__ void fp8x4_to_bf16x2_pair(unsigned w, unsigned& lo_bf16x2,
                                                     unsigned& hi_bf16x2) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("{\n"
        ".reg .b16 h0, h1;\n"
        "mov.b32 {h0, h1}, %2;\n"
        "cvt.rn.bf16x2.e4m3x2 %0, h0;\n"
        "cvt.rn.bf16x2.e4m3x2 %1, h1;\n"
        "}\n"
        : "=r"(lo_bf16x2), "=r"(hi_bf16x2)
        : "r"(w));
#else
    lo_bf16x2 = common::fp8_e4m3x2_to_bf16x2_bits(w & 0xFFFFU);
    hi_bf16x2 = common::fp8_e4m3x2_to_bf16x2_bits(w >> 16);
#endif
}

template <bool IsFp8G128, int HeadGroups>
struct Csa2HybridP4Storage {
    static constexpr int Tokens       = 32;
    static constexpr int PStride      = 40; // 80B = 20 banks -> 0 bank conflicts on ldmatrix_x4!
    static constexpr int SvStride     = 36; // 72B = 18 banks -> 0 bank conflicts on STS.32 & broadcast LDS!
    static constexpr int NumScales    = IsFp8G128 ? 4 : 16;
    static constexpr int SwaStages    = (HeadGroups == 4) ? 3 : 2;
    static constexpr int CompUnpBufs  = (HeadGroups == 4) ? 2 : 1;

    union {
        struct {
            __align__(16) std::uint8_t codes[SwaStages][Tokens * 512];
            __align__(16) std::uint8_t scales[SwaStages][Tokens * NumScales];
        } swa;
        struct {
            __align__(16) std::uint8_t codes[CompUnpBufs][Tokens * 512];
            __align__(16) std::uint8_t scales[CompUnpBufs][Tokens * 16];
            __align__(16) std::uint8_t raw_codes[2][Tokens * 256];
            __align__(16) std::uint8_t raw_scales[2][Tokens * 32];
        } comp;
    } u;

    struct {
        union {
            float4 scores4[2][Tokens / 8][32];                            // 4,096 B
            struct {
                union {
                    float2 scores2[Tokens / 8][32];                       // 1,024 B
                    __nv_bfloat16 prob[8 * PStride];                      //   640 B
                } half[2];
            } p01;
        };
    } tile[HeadGroups];                                                   // 4,096 B * HeadGroups

    __align__(16) std::uint16_t sv_bf16[HeadGroups][NumScales][SvStride];
    float alpha[16 * HeadGroups];                                         // 64 B * HeadGroups
    std::uint32_t swa_vmask[SwaStages];
    int loop_meta[4];                                                     // [comp_k0, comp_n, comp_span, 0]
    CompAddrTable ctbl;                                                   // ~2,700 B
};

template <bool IsFp8G128, int HeadGroups>
constexpr std::size_t csa2_hybrid_p4_shared_bytes() {
    using StorageT = Csa2HybridP4Storage<IsFp8G128, HeadGroups>;
    constexpr std::size_t kMinQStage =
        static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL + 16ULL * 512ULL + 256ULL;
    constexpr std::size_t kBaseOff =
        (offsetof(StorageT, ctbl) >= kMinQStage) ? offsetof(StorageT, ctbl)
                                                 : ((kMinQStage + 255ULL) & ~255ULL);
    return kBaseOff + sizeof(CompAddrTable);
}

template <bool IsFp8G128, int HeadGroups>
__device__ __forceinline__ CompAddrTable* csa2_hybrid_p4_ctbl(unsigned char* dyn_shared) {
    using StorageT = Csa2HybridP4Storage<IsFp8G128, HeadGroups>;
    constexpr std::size_t kMinQStage =
        static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL + 16ULL * 512ULL + 256ULL;
    constexpr std::size_t kBaseOff =
        (offsetof(StorageT, ctbl) >= kMinQStage) ? offsetof(StorageT, ctbl)
                                                 : ((kMinQStage + 255ULL) & ~255ULL);
    return reinterpret_cast<CompAddrTable*>(dyn_shared + kBaseOff);
}

static_assert(csa2_hybrid_p4_shared_bytes<false, 1>() <= 49 * 1024);
static_assert(csa2_hybrid_p4_shared_bytes<false, 2>() <= 49 * 1024);
static_assert(csa2_hybrid_p4_shared_bytes<false, 4>() <= 99 * 1024);
static_assert(csa2_hybrid_p4_shared_bytes<true, 1>() <= 49 * 1024);
static_assert(csa2_hybrid_p4_shared_bytes<true, 2>() <= 49 * 1024);
static_assert(csa2_hybrid_p4_shared_bytes<true, 4>() <= 99 * 1024);

template <bool IsFp8G128, int HeadGroups, int MinBlocks>
__global__ __launch_bounds__(128 * HeadGroups, MinBlocks) void csa2_attention_hybrid_p4_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    static_assert(HeadGroups == 1 || HeadGroups == 2 || HeadGroups == 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (a.splits > 1) { cudaTriggerProgrammaticLaunchCompletion(); }
#endif
    constexpr int Tokens  = 32;
    constexpr int Threads = 128 * HeadGroups;
    constexpr int Warps   = 4 * HeadGroups;
    constexpr int PStride = Csa2HybridP4Storage<IsFp8G128, HeadGroups>::PStride;

    const int head_ctas  = a.query_heads / (16 * HeadGroups);
    const int q_idx      = static_cast<int>(blockIdx.x) / head_ctas;
    const int head_chunk = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base  = head_chunk * (16 * HeadGroups);
    const int split      = static_cast<int>(blockIdx.y);
    if (q_idx >= a.total_q) { return; }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = warp_id >> 2;
    const int part    = warp_id & 3;
    const int row     = lane >> 2;
    const int col     = lane & 3;

    extern __shared__ __align__(1024) unsigned char dyn_shared[];
    auto& s    = *reinterpret_cast<Csa2HybridP4Storage<IsFp8G128, HeadGroups>*>(dyn_shared);
    auto& ctbl = *csa2_hybrid_p4_ctbl<IsFp8G128, HeadGroups>(dyn_shared);

    if (tid == 0) { ctbl.dom = resolve_query_domain(a, q_idx); }
    __syncthreads();

    auto write_empty_row = [&]() {
        write_empty_row_d512<HeadGroups, Threads>(a, q_idx, head_base, split, ctbl.dom.live, tid);
    };

    const int swa_total  = ctbl.dom.live ? (ctbl.dom.hist_count + ctbl.dom.temp_count) : 0;
    const int comp_total = ctbl.dom.live ? ctbl.dom.comp_count : 0;
    const int swa_tiles  = (swa_total + Tokens - 1) / Tokens;
    const int comp_tiles = (comp_total + Tokens - 1) / Tokens;
    const int all_tiles  = swa_tiles + comp_tiles;
    if (!ctbl.dom.live || all_tiles == 0) {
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

    // 1. Burst cp.async<16> of BF16 Q [16*HG, 512], overlapped with comp addr table!
    auto* q_bf16_smem = reinterpret_cast<__nv_bfloat16*>(dyn_shared);
    for (int i = tid; i < 16 * HeadGroups * 64; i += Threads) {
        const int h = i >> 6;
        const int d = (i & 63) << 3;
        common::cp_async<16, Cache::cg>(
            q_bf16_smem + h * 512 + d,
            a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d);
    }
    common::cp_commit();

    if (comp_n > 0) {
        const QueryDomain d_tmp = ctbl.dom;
        for (int i = tid; i < comp_span; i += Threads) {
            resolve_comp_entry(a, d_tmp, comp_k0 + i, ctbl.page_off[i], ctbl.in_page[i]);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

    if (comp_n > 0) {
        for (int ti = warp_id; ti < comp_n; ti += Warps) {
            const int idx       = ti * Tokens + lane;
            const bool ok       = (idx < comp_span) && (ctbl.in_page[idx] != 0xFFU);
            const unsigned mask = __ballot_sync(0xffffffffU, ok);
            if (lane == 0) { ctbl.valid_mask[ti] = mask; }
        }
    }

    // 2. Quantize Q to MXFP8 G32 (qf[4][4] = 16 regs + qs = 1 reg -> REG <= 128, STACK:0!)
    auto* q_codes_g  = dyn_shared + static_cast<std::size_t>(16 * HeadGroups) * 512ULL * 2ULL;
    auto* q_scales_g = q_codes_g + 16 * 512;
    unsigned qf[4][4];
    unsigned qs = 0x7F7F7F7FU;

#pragma unroll
    for (int hg_i = 0; hg_i < HeadGroups; ++hg_i) {
        const int h_off = hg_i * 16;
        for (int g = warp_id * 4 + (lane >> 3); g < 16 * 16; g += Warps * 4) {
            const int hl      = g >> 4;
            const int g32     = g & 15;
            const int d       = g32 * 32 + (lane & 7) * 4;
            const uint2 raw   = common::load_vec<uint2>(q_bf16_smem + (h_off + hl) * 512 + d);
            const unsigned a0 = raw.x & 0x7FFF7FFFU;
            const unsigned a1 = raw.y & 0x7FFF7FFFU;
            unsigned am       = max_bf16x2(a0, a1);
            am                = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 4));
            am                = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
            am                = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
            const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
            const int exp =
                (amax_u16 == 0U)
                    ? 127
                    : max(0, static_cast<int>(amax_u16 >> 7) - 8 +
                                 static_cast<int>((amax_u16 & 0x7FU) > 0x60U));
            if ((lane & 7) == 0) { q_scales_g[g] = static_cast<std::uint8_t>(exp); }
            const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
            const unsigned inv_bf16x2 = inv16 | (inv16 << 16);
            const std::uint32_t lo    = bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.x, inv_bf16x2));
            const std::uint32_t hi    = bf16x2_to_e4m3x2_sat(mul_bf16x2_rn(raw.y, inv_bf16x2));
            const int dst_off         = swizzle_fp8_512_dual(hl, d & ~15) + (d & 15);
            *reinterpret_cast<std::uint32_t*>(q_codes_g + dst_off) = lo | (hi << 16);
        }
        __syncthreads();
        if (group == hg_i) {
            const int hl = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = part * 128 + k * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                    common::smem_addr(q_codes_g + swizzle_fp8_512_dual(hl, d)));
            }
            qs = *reinterpret_cast<const unsigned*>(q_scales_g + (row + (col & 1) * 8) * 16 +
                                                    part * 4);
        }
        __syncthreads();
    }

    float acc[16][4]{};
    OnlineSoftmaxRow my_state;
    const float scale_log2 = a.scale * kLog2E;

    auto heads_sync = [&]() {
        if constexpr (HeadGroups == 1) {
            __syncthreads();
        } else if constexpr (HeadGroups == 2) {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 2, 128;" ::: "memory"); }
        } else {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else if (group == 1) { asm volatile("bar.sync 2, 128;" ::: "memory"); }
            else if (group == 2) { asm volatile("bar.sync 3, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 4, 128;" ::: "memory"); }
        }
    };
    auto p01_sync = [&]() {
        if constexpr (HeadGroups == 1) {
            asm volatile("bar.sync 3, 64;" ::: "memory");
        } else if constexpr (HeadGroups == 2) {
            if (group == 0) { asm volatile("bar.sync 3, 64;" ::: "memory"); }
            else { asm volatile("bar.sync 4, 64;" ::: "memory"); }
        } else {
            asm volatile("bar.sync %0, 64;" ::"r"(group + 5) : "memory");
        }
    };

    // Core Hybrid tile: 245.4T MXFP8 QK + 2-way Parallel Softmax + 122.9T Exact-P BF16 PV!
    auto run_hybrid_tile = [&](const std::uint8_t* codes_ptr, const std::uint8_t* scales_ptr,
                               std::uint32_t vmask) {
        // 1. Full-rate MXFP8 QK (16 MMAs, 245.4 TFLOP/s)
        float score[4][4]{};
        const unsigned c_base = common::smem_addr(codes_ptr);
        const int qk_r0       = (lane >> 4) * 8 + (lane & 7);
        const int qk_swiz     = ((qk_r0 & 7) ^ ((qk_r0 & 8) >> 2)) << 4;
        const int qk_d0       = part * 128 + ((lane >> 3) & 1) * 16;

        if constexpr (IsFp8G128) {
            const unsigned ks_pack =
                static_cast<unsigned>(scales_ptr[(0 * 8 + row) * 4 + part]) |
                (static_cast<unsigned>(scales_ptr[(1 * 8 + row) * 4 + part]) << 8) |
                (static_cast<unsigned>(scales_ptr[(2 * 8 + row) * 4 + part]) << 16) |
                (static_cast<unsigned>(scales_ptr[(3 * 8 + row) * 4 + part]) << 24);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d_off = (qk_d0 + k * 32) ^ qk_swiz;
                unsigned bf0[4], bf1[4];
                common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3],
                                    c_base + static_cast<unsigned>(qk_r0 * 512 + d_off));
                common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3],
                                    c_base + static_cast<unsigned>((qk_r0 + 16) * 512 + d_off));
                mma_fp8_e4m3_scaled_ab(score[0][0], score[0][1], score[0][2], score[0][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf0[0], bf0[1], qs, static_cast<unsigned short>(k), ks_pack, 0);
                mma_fp8_e4m3_scaled_ab(score[1][0], score[1][1], score[1][2], score[1][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf0[2], bf0[3], qs, static_cast<unsigned short>(k), ks_pack, 1);
                mma_fp8_e4m3_scaled_ab(score[2][0], score[2][1], score[2][2], score[2][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf1[0], bf1[1], qs, static_cast<unsigned short>(k), ks_pack, 2);
                mma_fp8_e4m3_scaled_ab(score[3][0], score[3][1], score[3][2], score[3][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf1[2], bf1[3], qs, static_cast<unsigned short>(k), ks_pack, 3);
            }
        } else {
            const unsigned ks0 = *reinterpret_cast<const unsigned*>(scales_ptr + (0 * 8 + row) * 16 + part * 4);
            const unsigned ks1 = *reinterpret_cast<const unsigned*>(scales_ptr + (1 * 8 + row) * 16 + part * 4);
            const unsigned ks2 = *reinterpret_cast<const unsigned*>(scales_ptr + (2 * 8 + row) * 16 + part * 4);
            const unsigned ks3 = *reinterpret_cast<const unsigned*>(scales_ptr + (3 * 8 + row) * 16 + part * 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d_off = (qk_d0 + k * 32) ^ qk_swiz;
                unsigned bf0[4], bf1[4];
                common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3],
                                    c_base + static_cast<unsigned>(qk_r0 * 512 + d_off));
                common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3],
                                    c_base + static_cast<unsigned>((qk_r0 + 16) * 512 + d_off));
                mma_fp8_e4m3_scaled_ab(score[0][0], score[0][1], score[0][2], score[0][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf0[0], bf0[1], qs, static_cast<unsigned short>(k), ks0,
                                       static_cast<unsigned short>(k));
                mma_fp8_e4m3_scaled_ab(score[1][0], score[1][1], score[1][2], score[1][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf0[2], bf0[3], qs, static_cast<unsigned short>(k), ks1,
                                       static_cast<unsigned short>(k));
                mma_fp8_e4m3_scaled_ab(score[2][0], score[2][1], score[2][2], score[2][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf1[0], bf1[1], qs, static_cast<unsigned short>(k), ks2,
                                       static_cast<unsigned short>(k));
                mma_fp8_e4m3_scaled_ab(score[3][0], score[3][1], score[3][2], score[3][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                       bf1[2], bf1[3], qs, static_cast<unsigned short>(k), ks3,
                                       static_cast<unsigned short>(k));
            }
        }

        // 2. Cross-part score reduction + 2-way parallel Softmax overlapped with sv_bf16 transpose!
        if (part >= 2) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s.tile[group].scores4[part - 2][n][lane] =
                    make_float4(score[n][0], score[n][1], score[n][2], score[n][3]);
            }
        }
        heads_sync();

        if (part < 2) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float4 other = s.tile[group].scores4[part][n][lane];
                score[n][0] += other.x;
                score[n][1] += other.y;
                score[n][2] += other.z;
                score[n][3] += other.w;
            }
            p01_sync();
            if (part == 0) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].p01.half[1].scores2[n][lane] =
                        make_float2(score[n][2], score[n][3]);
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].p01.half[0].scores2[n][lane] =
                        make_float2(score[n][0], score[n][1]);
                }
            }
            p01_sync();

            float maximum = kNegInf;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float2 other = s.tile[group].p01.half[part].scores2[n][lane];
                float v0           = (part == 0 ? score[n][0] : score[n][2]) + other.x;
                float v1           = (part == 0 ? score[n][1] : score[n][3]) + other.y;
                const int c0       = n * 8 + col * 2;
                if (((vmask >> c0) & 1U) == 0U) { v0 = kNegInf; }
                if (((vmask >> (c0 + 1)) & 1U) == 0U) { v1 = kNegInf; }
                score[n][0] = v0;
                score[n][1] = v1;
                maximum     = fmaxf(maximum, fmaxf(v0, v1));
            }
            const float alpha =
                update_csa2_softmax(my_state, common::warp_max<4>(maximum), scale_log2);
            __syncwarp();
            float sum = 0.0F;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float p0 = common::exp2_approx_ftz(
                    __fmaf_rn(score[n][0], scale_log2, -my_state.scaled_maximum));
                const float p1 = common::exp2_approx_ftz(
                    __fmaf_rn(score[n][1], scale_log2, -my_state.scaled_maximum));
                sum += p0 + p1;
                const int c = n * 8 + col * 2;
                *reinterpret_cast<unsigned*>(s.tile[group].p01.half[part].prob + row * PStride + c) =
                    common::pack_bf16x2(p0, p1);
            }
            my_state.accumulate(alpha, sum);
            if (col == 0) { s.alpha[group * 16 + row + part * 8] = alpha; }
        } else {
            // Parts 2 & 3 transpose UE8M0 scales -> exact BF16 s.sv_bf16[group][...][32]!
            if constexpr (IsFp8G128) {
                const std::uint32_t w = reinterpret_cast<const std::uint32_t*>(scales_ptr)[lane];
                const int p0          = (part - 2) * 2;
                const unsigned sc0    = (w >> (p0 * 8)) & 0xFFU;
                const unsigned sc1    = (w >> ((p0 + 1) * 8)) & 0xFFU;
                s.sv_bf16[group][p0][lane] =
                    static_cast<std::uint16_t>(sc0 ? (sc0 << 7) : 0x40U);
                s.sv_bf16[group][p0 + 1][lane] =
                    static_cast<std::uint16_t>(sc1 ? (sc1 << 7) : 0x40U);
            } else {
                // Coalesced 64x LDS.32 per part (parts 2 & 3) -> 2-token packed STS.32 (0 bank conflicts!)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int idx         = (part - 2) * 64 + k * 32 + lane;
                    const std::uint32_t w = reinterpret_cast<const std::uint32_t*>(scales_ptr)[idx];
                    const int t_idx       = idx >> 2;
                    const int g_base      = (idx & 3) * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned sc   = (w >> (i * 8)) & 0xFFU;
                        const unsigned bf16 = sc ? (sc << 7) : 0x40U;
                        const unsigned oth  = __shfl_xor_sync(0xffffffffU, bf16, 4);
                        if ((lane & 4) == 0) {
                            *reinterpret_cast<std::uint32_t*>(
                                &s.sv_bf16[group][g_base + i][t_idx]) = bf16 | (oth << 16);
                        }
                    }
                }
            }
        }
        heads_sync();

        // 3. Rescale accumulator
        const float alpha[2] = {s.alpha[group * 16 + row], s.alpha[group * 16 + row + 8]};
        if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }

        // 4. Exact-P BF16 PV (32 BF16 MMAs, ONLY 8 ldmatrix_x4_t + register FP8->BF16, STACK:0!)
        const int pv_swiz          = ((lane & 7) ^ ((lane & 8) >> 2)) << 4;
        const unsigned pv_row_base = c_base + static_cast<unsigned>(lane * 512);
        const int pv_d_base        = part * 128;
        const int p_half           = (lane >> 3) & 1;
        const int p_r              = lane & 7;
        const int p_d0             = (lane >> 4) * 8;
        const unsigned p_addr0 =
            common::smem_addr(s.tile[group].p01.half[p_half].prob + p_r * PStride + p_d0);

        unsigned pf0[4], pf1[4];
        common::ldmatrix_x4(pf0[0], pf0[1], pf0[2], pf0[3], p_addr0);
        common::ldmatrix_x4(pf1[0], pf1[1], pf1[2], pf1[3], p_addr0 + 32U);

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint16_t* sv_g =
                s.sv_bf16[group][IsFp8G128 ? part : (part * 4 + g)];
            const unsigned sv0_lo = *reinterpret_cast<const unsigned*>(sv_g + col * 2);
            const unsigned sv0_hi = *reinterpret_cast<const unsigned*>(sv_g + 8 + col * 2);
            const unsigned ps0_0  = mul_bf16x2_rn(pf0[0], sv0_lo);
            const unsigned ps0_1  = mul_bf16x2_rn(pf0[1], sv0_lo);
            const unsigned ps0_2  = mul_bf16x2_rn(pf0[2], sv0_hi);
            const unsigned ps0_3  = mul_bf16x2_rn(pf0[3], sv0_hi);

            unsigned vf0[4], vf1[4];
            common::ldmatrix_x4_t(
                vf0[0], vf0[1], vf0[2], vf0[3],
                pv_row_base + static_cast<unsigned>((pv_d_base + g * 32) ^ pv_swiz));
            common::ldmatrix_x4_t(
                vf1[0], vf1[1], vf1[2], vf1[3],
                pv_row_base + static_cast<unsigned>((pv_d_base + g * 32 + 16) ^ pv_swiz));

            {
                unsigned b0, b1;
                fp8x4_to_bf16x2_pair(__byte_perm(vf0[0], vf0[1], 0x6420U), b0, b1);
                common::mma_bf16(acc[4 * g + 0][0], acc[4 * g + 0][1], acc[4 * g + 0][2],
                                 acc[4 * g + 0][3], ps0_0, ps0_1, ps0_2, ps0_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf0[0], vf0[1], 0x7531U), b0, b1);
                common::mma_bf16(acc[4 * g + 1][0], acc[4 * g + 1][1], acc[4 * g + 1][2],
                                 acc[4 * g + 1][3], ps0_0, ps0_1, ps0_2, ps0_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf1[0], vf1[1], 0x6420U), b0, b1);
                common::mma_bf16(acc[4 * g + 2][0], acc[4 * g + 2][1], acc[4 * g + 2][2],
                                 acc[4 * g + 2][3], ps0_0, ps0_1, ps0_2, ps0_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf1[0], vf1[1], 0x7531U), b0, b1);
                common::mma_bf16(acc[4 * g + 3][0], acc[4 * g + 3][1], acc[4 * g + 3][2],
                                 acc[4 * g + 3][3], ps0_0, ps0_1, ps0_2, ps0_3, b0, b1);
            }
            {
                const unsigned sv1_lo = *reinterpret_cast<const unsigned*>(sv_g + 16 + col * 2);
                const unsigned sv1_hi = *reinterpret_cast<const unsigned*>(sv_g + 24 + col * 2);
                const unsigned ps1_0  = mul_bf16x2_rn(pf1[0], sv1_lo);
                const unsigned ps1_1  = mul_bf16x2_rn(pf1[1], sv1_lo);
                const unsigned ps1_2  = mul_bf16x2_rn(pf1[2], sv1_hi);
                const unsigned ps1_3  = mul_bf16x2_rn(pf1[3], sv1_hi);
                unsigned b0, b1;
                fp8x4_to_bf16x2_pair(__byte_perm(vf0[2], vf0[3], 0x6420U), b0, b1);
                common::mma_bf16(acc[4 * g + 0][0], acc[4 * g + 0][1], acc[4 * g + 0][2],
                                 acc[4 * g + 0][3], ps1_0, ps1_1, ps1_2, ps1_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf0[2], vf0[3], 0x7531U), b0, b1);
                common::mma_bf16(acc[4 * g + 1][0], acc[4 * g + 1][1], acc[4 * g + 1][2],
                                 acc[4 * g + 1][3], ps1_0, ps1_1, ps1_2, ps1_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf1[2], vf1[3], 0x6420U), b0, b1);
                common::mma_bf16(acc[4 * g + 2][0], acc[4 * g + 2][1], acc[4 * g + 2][2],
                                 acc[4 * g + 2][3], ps1_0, ps1_1, ps1_2, ps1_3, b0, b1);
                fp8x4_to_bf16x2_pair(__byte_perm(vf1[2], vf1[3], 0x7531U), b0, b1);
                common::mma_bf16(acc[4 * g + 3][0], acc[4 * g + 3][1], acc[4 * g + 3][2],
                                 acc[4 * g + 3][3], ps1_0, ps1_1, ps1_2, ps1_3, b0, b1);
            }
        }
    };

    if (tid == 0) {
        s.loop_meta[0] = comp_k0;
        s.loop_meta[1] = comp_n;
        s.loop_meta[2] = comp_span;
    }
    __syncthreads();

    if constexpr (IsFp8G128) {
        // Unified zero-bubble 3-stage (HG=4) / 2-stage (HG=1,2) cp.async across SWA + Comp!
        constexpr int SwaStages         = Csa2HybridP4Storage<IsFp8G128, HeadGroups>::SwaStages;
        const QueryDomain swa_dom       = ctbl.dom;
        const std::uint8_t* const cbase = a.comp_arena + a.comp_code_off;
        const std::uint8_t* const sbase = a.comp_arena + a.comp_scale_off;
        const int total_tiles           = swa_n + s.loop_meta[1];
        const int c_span                = s.loop_meta[2];
        auto stage_unified              = [&](int u_it, int buf) {
            const int d_lane = lane * 16;
            const int sw0    = d_lane ^ (((warp_id & 7) ^ ((warp_id & 8) >> 2)) << 4);
            const int sw1    = d_lane ^ ((((warp_id + 8) & 7) ^ (((warp_id + 8) & 8) >> 2)) << 4);
            if (u_it < swa_n) {
                const int k0 = swa_k0 + u_it * Tokens;
                if (tid < 32) {
                    const unsigned mask = __ballot_sync(0xffffffffU, k0 + tid < swa_k1);
                    if (tid == 0) { s.swa_vmask[buf] = mask; }
                }
                for (int t = warp_id; t < Tokens; t += Warps) {
                    const bool live         = (k0 + t < swa_k1);
                    const std::uint8_t* src = live ? swa_slot_ptr(a, swa_dom, k0 + t) : nullptr;
                    const unsigned align =
                        live ? static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src) & 15U)
                             : 1U;
                    if (align == 0U) {
                        common::cp_async<16, Cache::cg>(
                            s.u.swa.codes[buf] + swizzle_fp8_512_dual(t, d_lane), src + d_lane);
                    } else if (align == 8U) {
#pragma unroll
                        for (int w = 0; w < 2; ++w) {
                            const int d       = (w * 32 + lane) << 3;
                            const int dst_off = swizzle_fp8_512_dual(t, d & ~15) + (d & 15);
                            common::cp_async<8, Cache::ca>(s.u.swa.codes[buf] + dst_off, src + d);
                        }
                    } else {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const int d       = (w * 32 + lane) << 2;
                            const int dst_off = swizzle_fp8_512_dual(t, d & ~15) + (d & 15);
                            common::cp_async_zfill<4, Cache::ca>(
                                s.u.swa.codes[buf] + dst_off, live ? (src + d) : nullptr,
                                live ? 4 : 0);
                        }
                    }
                    if (lane == 0) {
                        common::cp_async_zfill<4, Cache::ca>(
                            s.u.swa.scales[buf] + t * 4, live ? (src + 512) : nullptr,
                            live ? 4 : 0);
                    }
                }
            } else {
                const int rel_k0 = (u_it - swa_n) * Tokens;
#pragma unroll
                for (int m = 0; m < Tokens / Warps; ++m) {
                    const int t           = warp_id + m * Warps;
                    const int idx         = rel_k0 + t;
                    const std::uint8_t ip = (idx < c_span) ? ctbl.in_page[idx] : 0xFFU;
                    const bool ok         = (ip != 0xFFU);
                    const std::uint64_t pb =
                        ok ? (static_cast<std::uint64_t>(ctbl.page_off[idx]) << 8) : 0ULL;
                    int dst_off;
                    if constexpr (Warps == 16) { dst_off = t * 512 + sw0; }
                    else if constexpr (Warps == 8) { dst_off = t * 512 + ((m & 1) ? sw1 : sw0); }
                    else { dst_off = swizzle_fp8_512_dual(t, d_lane); }
                    const std::uint8_t* csrc =
                        ok ? (cbase + pb + (static_cast<std::uint32_t>(ip) << 9) + d_lane)
                           : nullptr;
                    common::cp_async_zfill<16, Cache::cg>(s.u.swa.codes[buf] + dst_off, csrc,
                                                          ok ? 16 : 0);
                    if (lane == 0) {
                        const std::uint8_t* ssrc =
                            ok ? (sbase + pb + (static_cast<std::uint32_t>(ip) << 2)) : nullptr;
                        common::cp_async_zfill<4, Cache::ca>(s.u.swa.scales[buf] + t * 4, ssrc,
                                                             ok ? 4 : 0);
                    }
                }
            }
            common::cp_commit();
        };

        if constexpr (SwaStages == 3) {
            stage_unified(0, 0);
            if (total_tiles > 1) { stage_unified(1, 1); }
            for (int u_it = 0; u_it < total_tiles; ++u_it) {
                const int buf = u_it % 3;
                if (u_it + 1 < total_tiles) { common::cp_wait<1>(); }
                else { common::cp_wait<0>(); }
                __syncthreads();
                if (u_it + 2 < total_tiles) { stage_unified(u_it + 2, (u_it + 2) % 3); }
                const std::uint32_t vmask =
                    (u_it < swa_n) ? s.swa_vmask[buf] : ctbl.valid_mask[u_it - swa_n];
                run_hybrid_tile(s.u.swa.codes[buf], s.u.swa.scales[buf], vmask);
            }
        } else {
            stage_unified(0, 0);
            if (total_tiles > 1) { stage_unified(1, 1); }
            for (int u_it = 0; u_it < total_tiles; ++u_it) {
                const int buf = u_it & 1;
                if (u_it + 1 < total_tiles) { common::cp_wait<1>(); }
                else { common::cp_wait<0>(); }
                __syncthreads();
                const std::uint32_t vmask =
                    (u_it < swa_n) ? s.swa_vmask[buf] : ctbl.valid_mask[u_it - swa_n];
                run_hybrid_tile(s.u.swa.codes[buf], s.u.swa.scales[buf], vmask);
                if (u_it + 2 < total_tiles) {
                    __syncthreads();
                    stage_unified(u_it + 2, buf);
                }
            }
        }
    } else {
        constexpr int SwaStages   = Csa2HybridP4Storage<IsFp8G128, HeadGroups>::SwaStages;
        constexpr int CompUnpBufs = Csa2HybridP4Storage<IsFp8G128, HeadGroups>::CompUnpBufs;

        // Loop 1: Zero-loss 3-stage (HG=4) / 2-stage (HG=1,2) cp.async SWA Fp8G32!
        if (swa_n > 0) {
            const QueryDomain swa_dom = ctbl.dom;
            auto stage_swa = [&](int k0, int buf) {
                if (tid < 32) {
                    const unsigned mask = __ballot_sync(0xffffffffU, k0 + tid < swa_k1);
                    if (tid == 0) { s.swa_vmask[buf] = mask; }
                }
                const int d_lane = lane * 16;
                const int sw0    = d_lane ^ (((warp_id & 7) ^ ((warp_id & 8) >> 2)) << 4);
                const int sw1    = d_lane ^ ((((warp_id + 8) & 7) ^ (((warp_id + 8) & 8) >> 2)) << 4);
#pragma unroll
                for (int m = 0; m < Tokens / Warps; ++m) {
                    const int t             = warp_id + m * Warps;
                    const bool live         = (k0 + t < swa_k1);
                    const std::uint8_t* src = live ? swa_slot_ptr(a, swa_dom, k0 + t) : nullptr;
                    int dst_off;
                    if constexpr (Warps == 16) { dst_off = t * 512 + sw0; }
                    else if constexpr (Warps == 8) { dst_off = t * 512 + ((m & 1) ? sw1 : sw0); }
                    else { dst_off = swizzle_fp8_512_dual(t, d_lane); }
                    common::cp_async_zfill<16, Cache::cg>(
                        s.u.swa.codes[buf] + dst_off, live ? (src + d_lane) : nullptr,
                        live ? 16 : 0);
                    if (lane == 0) {
                        common::cp_async_zfill<16, Cache::ca>(
                            s.u.swa.scales[buf] + t * 16, live ? (src + 512) : nullptr,
                            live ? 16 : 0);
                    }
                }
                common::cp_commit();
            };

            if constexpr (SwaStages == 3) {
                stage_swa(swa_k0, 0);
                if (swa_n > 1) { stage_swa(swa_k0 + Tokens, 1); }
                for (int it = 0; it < swa_n; ++it) {
                    const int buf = it % 3;
                    if (it + 1 < swa_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    if (it + 2 < swa_n) { stage_swa(swa_k0 + (it + 2) * Tokens, (it + 2) % 3); }
                    run_hybrid_tile(s.u.swa.codes[buf], s.u.swa.scales[buf], s.swa_vmask[buf]);
                }
            } else {
                stage_swa(swa_k0, 0);
                if (swa_n > 1) { stage_swa(swa_k0 + Tokens, 1); }
                for (int it = 0; it < swa_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < swa_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    run_hybrid_tile(s.u.swa.codes[buf], s.u.swa.scales[buf], s.swa_vmask[buf]);
                    if (it + 2 < swa_n) {
                        __syncthreads();
                        stage_swa(swa_k0 + (it + 2) * Tokens, buf);
                    }
                }
            }
        }

        // Loop 2: 2-stage cp.async raw NVFP4 -> 1-sync double-unpacked (HG=4) or 1-buf (HG=1,2)!
        const int c_n    = s.loop_meta[1];
        const int c_span = s.loop_meta[2];
        if (c_n > 0) {
            if (swa_n > 0) { __syncthreads(); }
            auto stage_comp_raw = [&](int rel_k0, int buf) {
                const std::uint8_t* const c_base = a.comp_arena + a.comp_code_off;
                const std::uint8_t* const s_base = a.comp_arena + a.comp_scale_off;
#pragma unroll
                for (int m = 0; m < Tokens / Warps; ++m) {
                    const int t           = warp_id + m * Warps;
                    const int idx         = rel_k0 + t;
                    const std::uint8_t ip = (idx < c_span) ? ctbl.in_page[idx] : 0xFFU;
                    const bool ok         = (ip != 0xFFU);
                    const std::uint64_t pb =
                        ok ? (static_cast<std::uint64_t>(ctbl.page_off[idx]) << 8) : 0ULL;
                    if (lane < 16) {
                        const std::uint8_t* src =
                            ok ? (c_base + pb + (static_cast<std::uint32_t>(ip) << 8) + lane * 16)
                               : nullptr;
                        common::cp_async_zfill<16, Cache::cg>(
                            s.u.comp.raw_codes[buf] + t * 256 + lane * 16, src, ok ? 16 : 0);
                    } else if (lane < 18) {
                        const int s_off = (lane - 16) * 16;
                        const std::uint8_t* src =
                            ok ? (s_base + pb + (static_cast<std::uint32_t>(ip) << 5) + s_off)
                               : nullptr;
                        common::cp_async_zfill<16, Cache::ca>(
                            s.u.comp.raw_scales[buf] + t * 32 + s_off, src, ok ? 16 : 0);
                    }
                }
                common::cp_commit();
            };

            auto unpack_comp_to_fp8 = [&](int raw_buf, int dst_buf) {
                const int d_lane = lane * 16;
                const int sw0    = d_lane ^ (((warp_id & 7) ^ ((warp_id & 8) >> 2)) << 4);
                const int sw1    = d_lane ^ ((((warp_id + 8) & 7) ^ (((warp_id + 8) & 8) >> 2)) << 4);
#pragma unroll
                for (int m = 0; m < Tokens / Warps; ++m) {
                    const int t           = warp_id + m * Warps;
                    const uint2 pk        = common::load_vec<uint2>(
                        s.u.comp.raw_codes[raw_buf] + t * 256 + lane * 8);
                    const unsigned sc_my  = s.u.comp.raw_scales[raw_buf][t * 32 + lane];
                    const unsigned sc_oth = __shfl_xor_sync(0xffffffffU, sc_my, 1);
                    const unsigned max_e  = max(sc_my, sc_oth) >> 3;
                    const unsigned ue8m0  = 115U + max_e;
                    if ((lane & 1) == 0) {
                        s.u.comp.scales[dst_buf][t * 16 + (lane >> 1)] =
                            static_cast<std::uint8_t>(ue8m0);
                    }
                    const unsigned inv16  = (139U - max_e) << 7;
                    const unsigned inv_b  = inv16 | (inv16 << 16);
                    const unsigned sc_rel = mul_bf16x2_rn(
                        common::fp8_e4m3x2_to_bf16x2_bits(sc_my * 0x101U), inv_b);
                    const uint2 lo8 = nvfp4_u32_to_e4m3x8_scaled(pk.x, sc_rel);
                    const uint2 hi8 = nvfp4_u32_to_e4m3x8_scaled(pk.y, sc_rel);
                    int dst_off;
                    if constexpr (Warps == 16) { dst_off = t * 512 + sw0; }
                    else if constexpr (Warps == 8) { dst_off = t * 512 + ((m & 1) ? sw1 : sw0); }
                    else { dst_off = swizzle_fp8_512_dual(t, d_lane); }
                    common::store_vec(s.u.comp.codes[dst_buf] + dst_off,
                                      make_uint4(lo8.x, lo8.y, hi8.x, hi8.y));
                }
            };

            if constexpr (CompUnpBufs == 2) {
                // 1 CTA-wide __syncthreads() per tile! Each warp unpacks the exact rows it staged.
                stage_comp_raw(0, 0);
                if (c_n > 1) {
                    stage_comp_raw(Tokens, 1);
                    common::cp_wait<1>();
                } else {
                    common::cp_wait<0>();
                }
                unpack_comp_to_fp8(0, 0);
                if (c_n > 2) { stage_comp_raw(2 * Tokens, 0); }
                __syncthreads();
                for (int it = 0; it < c_n; ++it) {
                    const int buf = it & 1;
                    run_hybrid_tile(s.u.comp.codes[buf], s.u.comp.scales[buf], ctbl.valid_mask[it]);
                    if (it + 1 < c_n) {
                        const int nxt = buf ^ 1;
                        if (it + 2 < c_n) { common::cp_wait<1>(); }
                        else { common::cp_wait<0>(); }
                        unpack_comp_to_fp8(nxt, nxt);
                        if (it + 3 < c_n) { stage_comp_raw((it + 3) * Tokens, nxt); }
                        __syncthreads();
                    }
                }
            } else {
                stage_comp_raw(0, 0);
                if (c_n > 1) { stage_comp_raw(Tokens, 1); }
                for (int it = 0; it < c_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < c_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    unpack_comp_to_fp8(buf, 0);
                    __syncthreads();
                    if (it + 2 < c_n) { stage_comp_raw((it + 2) * Tokens, buf); }
                    run_hybrid_tile(s.u.comp.codes[0], s.u.comp.scales[0], ctbl.valid_mask[it]);
                }
            }
        }
    }

    // Epilogue (recomputed block/head indices -> STACK:0, contiguous uint2 streaming stores!)
    __syncthreads();
    const int ep_head_ctas  = a.query_heads / (16 * HeadGroups);
    const int ep_q_idx      = static_cast<int>(blockIdx.x) / ep_head_ctas;
    const int ep_head_base  = (static_cast<int>(blockIdx.x) - ep_q_idx * ep_head_ctas) * (16 * HeadGroups);
    const int ep_first_head = ep_head_base + group * 16;
    const int ep_split      = static_cast<int>(blockIdx.y);
    if (a.splits == 1 && a.rope_dim > 0) {
        populate_inv_rope_smem(a, ep_q_idx, reinterpret_cast<float2*>(dyn_shared), tid, Threads);
    }
    if (part < 2) {
        my_state.finish();
        if (col == 0) {
            const int r     = row + part * 8;
            const int h     = ep_first_head + r;
            float out_scale = 0.0F, row_lse = kNegInf;
            if (a.splits == 1) {
                const bool has_sink = (a.attn_sink != nullptr);
                const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, has_sink, sv,
                                       out_scale, row_lse);
                if (a.lse_out != nullptr) {
                    a.lse_out[static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h] = row_lse;
                }
            } else {
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, false, 0.0F,
                                       out_scale, row_lse);
                a.partial_lse[(static_cast<std::int64_t>(ep_q_idx) * a.splits + ep_split) *
                                  a.query_heads +
                              h] = row_lse;
            }
            s.alpha[group * 16 + r] = out_scale;
        }
    }
    __syncthreads();

    emit_mma_epilogue_layout_b<HeadGroups>(a, acc, s.alpha, dyn_shared, ep_q_idx, ep_first_head,
                                           ep_split, group, part, row, col, heads_sync);
}

} // namespace ninfer::ops::sm12x_attn::csa2

#include "shared/sm12x/attention/csa2/attention_fast_p4.cuh"

namespace ninfer::ops::sm12x_attn::csa2 {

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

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

    // Apply inv scale and optional tail inverse_rope ONCE in registers!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a0[i] *= inv;
        a1[i] *= inv;
    }
    if (a.rope_dim > 0 && inv != 0.0F) {
        const int qpos = a.positions[q_idx];
        if (d0 >= a.rope_offset) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 cs = compute_inv_rope_cs(a, qpos, (d0 + 2 * p - a.rope_offset) >> 1);
                apply_inv_rope_pair(a0[2 * p], a0[2 * p + 1], cs);
            }
        }
        if (d1 >= a.rope_offset) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 cs = compute_inv_rope_cs(a, qpos, (d1 + 2 * p - a.rope_offset) >> 1);
                apply_inv_rope_pair(a1[2 * p], a1[2 * p + 1], cs);
            }
        }
    }

    if (a.out != nullptr || a.pkt_bf16 != nullptr) {
        const uint4 p0 = make_uint4(common::pack_bf16x2(a0[0], a0[1]),
                                    common::pack_bf16x2(a0[2], a0[3]),
                                    common::pack_bf16x2(a0[4], a0[5]),
                                    common::pack_bf16x2(a0[6], a0[7]));
        const uint4 p1 = make_uint4(common::pack_bf16x2(a1[0], a1[1]),
                                    common::pack_bf16x2(a1[2], a1[3]),
                                    common::pack_bf16x2(a1[4], a1[5]),
                                    common::pack_bf16x2(a1[6], a1[7]));
        if (a.out != nullptr) {
            store_u128_streaming(a.out + row_id * 512 + d0, p0);
            store_u128_streaming(a.out + row_id * 512 + d1, p1);
        }
        if (a.pkt_bf16 != nullptr) {
            store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
            store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
        }
    }

    if (a.pkt_kind == kCsa2PktNone) { return; }

    if (a.pkt_kind == kCsa2PktMxfp8) {
        auto* sc_out = static_cast<std::uint8_t*>(a.pkt_scales);
        auto emit_half = [&](const float (&v)[8], int d_off) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            amax          = common::warp_max<4>(amax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            if ((lane & 3) == 0) { sc_out[row_id * 16 + (d_off >> 5)] = sc.scale; }
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], sc.inverse_scale);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], sc.inverse_scale);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], sc.inverse_scale);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], sc.inverse_scale);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_half(a0, d0);
        emit_half(a1, d1);
    } else if (a.pkt_kind == kCsa2PktFp8Block) {
        auto* sc_out      = static_cast<float*>(a.pkt_scales);
        const int pkt_tok = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
        const int h_in    = h % a.pkt_heads_per_tok;
        auto emit_half    = [&](const float (&v)[8], int d_off) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            amax              = common::warp_max<16>(amax);
            const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
            if ((lane & 15) == 0) {
                const int kb = h_in * 4 + (d_off >> 7);
                sc_out[static_cast<std::int64_t>(kb) * a.pkt_tokens + pkt_tok] = scale;
            }
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_half(a0, d0);
        emit_half(a1, d1);
    } else if (a.pkt_kind == kCsa2PktFp8Row) {
        // Single-head packet token (pkt_heads_per_tok == 1): 1 warp == 1 packet token!
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fmaxf(fabsf(a0[i]), fabsf(a1[i]))); }
        amax              = common::warp_max<32>(amax);
        const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
        const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
        if (lane == 0) { static_cast<float*>(a.pkt_scales)[row_id] = scale; }
        auto emit_row = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_row(a0, d0);
        emit_row(a1, d1);
    }
}

// Multi-head Fp8Row Split-KV merge kernel: 1 CTA per packet token (e.g. K_g = 4096 => 8 warps = 8 heads!).
// Zero intermediate BF16 round-trip, fused inverse_rope + Fp8RowA8 quantization + PDL overlap!
template <int WarpsPerCta>
__global__ __launch_bounds__(32 * WarpsPerCta, 2) void csa2_split_merge_fp8_row_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    __shared__ float s_warp_max[WarpsPerCta];
    __shared__ float s_row_scale;
    __shared__ float2 s_rope_cs[64];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int pkt_tok = static_cast<int>(blockIdx.x);
    if (pkt_tok >= a.pkt_tokens) { return; }

    const int q_idx     = pkt_tok / a.pkt_groups;
    const int g         = pkt_tok - q_idx * a.pkt_groups;
    const int h_base    = g * a.pkt_heads_per_tok;
    const int d0        = lane * 8;
    const int d1        = 256 + lane * 8;
    const bool q_live   = is_query_live_fast(a, q_idx);
    const bool has_sink = (a.attn_sink != nullptr) && q_live;

    if (a.rope_dim > 0 && q_live && (a.rope_dim >> 1) <= 64) {
        populate_inv_rope_smem(a, q_idx, s_rope_cs, tid, 32 * WarpsPerCta);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (a.rope_dim > 0 && q_live && (a.rope_dim >> 1) <= 64) { __syncthreads(); }

    auto merge_one_head = [&](int h, float (&o0)[8], float (&o1)[8]) {
        const float sink_val = has_sink ? a.attn_sink[h] : kNegInf;
        const bool in_range  = (lane < a.splits);
        const std::int64_t lse_base =
            static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h;
        const float lse_s =
            in_range ? a.partial_lse[lse_base + static_cast<std::int64_t>(lane) * a.query_heads]
                     : kNegInf;
        const float max_kv = common::warp_max<32>(lse_s);
        const float m_all  = fmaxf(max_kv, sink_val);
        float w            = 0.0F;
        if (in_range && isfinite(lse_s) && isfinite(m_all)) { w = expf(lse_s - m_all); }
        const unsigned amask = __ballot_sync(0xffffffffU, w > 0.0F);
        float denom          = common::warp_sum<32>(w);
        if (has_sink && isfinite(m_all)) { denom += expf(sink_val - m_all); }
        const float inv = (isfinite(m_all) && denom > 0.0F) ? __frcp_rn(denom) : 0.0F;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] = 0.0F;
            o1[i] = 0.0F;
        }
        if (amask != 0U) {
            const std::int64_t o_row_base =
                (static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h) * 512LL;
            const std::int64_t split_stride = static_cast<std::int64_t>(a.query_heads) * 512LL;
            auto acc8 = [&](const uint4& raw, float ws, float (&dst)[8]) {
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                dst[0] = fmaf(ws, f0.x, dst[0]); dst[1] = fmaf(ws, f0.y, dst[1]);
                dst[2] = fmaf(ws, f1.x, dst[2]); dst[3] = fmaf(ws, f1.y, dst[3]);
                dst[4] = fmaf(ws, f2.x, dst[4]); dst[5] = fmaf(ws, f2.y, dst[5]);
                dst[6] = fmaf(ws, f3.x, dst[6]); dst[7] = fmaf(ws, f3.y, dst[7]);
            };
            unsigned bits = amask;
            while (bits != 0U) {
                const int s0 = __ffs(bits) - 1;
                bits &= bits - 1U;
                const float ws0 = __shfl_sync(0xffffffffU, w, s0);
                const auto* p0 =
                    a.partial_o + o_row_base + static_cast<std::int64_t>(s0) * split_stride;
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
                    acc8(v0a, ws0, o0);
                    acc8(v0b, ws0, o1);
                    acc8(v1a, ws1, o0);
                    acc8(v1b, ws1, o1);
                } else {
                    acc8(v0a, ws0, o0);
                    acc8(v0b, ws0, o1);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] *= inv;
            o1[i] *= inv;
        }
        if (a.rope_dim > 0 && inv != 0.0F) {
            const bool cached = ((a.rope_dim >> 1) <= 64);
            const int qpos    = cached ? 0 : a.positions[q_idx];
            if (d0 >= a.rope_offset) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pair  = (d0 + 2 * p - a.rope_offset) >> 1;
                    const float2 cs = cached ? s_rope_cs[pair] : compute_inv_rope_cs(a, qpos, pair);
                    apply_inv_rope_pair(o0[2 * p], o0[2 * p + 1], cs);
                }
            }
            if (d1 >= a.rope_offset) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pair  = (d1 + 2 * p - a.rope_offset) >> 1;
                    const float2 cs = cached ? s_rope_cs[pair] : compute_inv_rope_cs(a, qpos, pair);
                    apply_inv_rope_pair(o1[2 * p], o1[2 * p + 1], cs);
                }
            }
        }
    };

    if (a.pkt_heads_per_tok == WarpsPerCta) {
        // Fast single-pass register-cached path (e.g. K_g = 4096 => 8 heads = 8 warps!)
        const int h = h_base + warp;
        float o0[8], o1[8];
        merge_one_head(h, o0, o1);

        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h;
        if (a.out != nullptr || a.pkt_bf16 != nullptr) {
            const uint4 p0 = make_uint4(common::pack_bf16x2(o0[0], o0[1]),
                                        common::pack_bf16x2(o0[2], o0[3]),
                                        common::pack_bf16x2(o0[4], o0[5]),
                                        common::pack_bf16x2(o0[6], o0[7]));
            const uint4 p1 = make_uint4(common::pack_bf16x2(o1[0], o1[1]),
                                        common::pack_bf16x2(o1[2], o1[3]),
                                        common::pack_bf16x2(o1[4], o1[5]),
                                        common::pack_bf16x2(o1[6], o1[7]));
            if (a.out != nullptr) {
                store_u128_streaming(a.out + row_id * 512 + d0, p0);
                store_u128_streaming(a.out + row_id * 512 + d1, p1);
            }
            if (a.pkt_bf16 != nullptr) {
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
            }
        }

        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fmaxf(fabsf(o0[i]), fabsf(o1[i]))); }
        amax = common::warp_max<32>(amax);
        if (lane == 0) { s_warp_max[warp] = amax; }
        __syncthreads();
        if (tid == 0) {
            float m = s_warp_max[0];
#pragma unroll
            for (int w = 1; w < WarpsPerCta; ++w) { m = fmaxf(m, s_warp_max[w]); }
            const float scale                        = (m > 0.0F) ? fmaxf(m / 448.0F, 1.0e-30F) : 0.0F;
            s_row_scale                              = scale;
            static_cast<float*>(a.pkt_scales)[pkt_tok] = scale;
        }
        __syncthreads();
        const float inv_s = (s_row_scale > 0.0F) ? (1.0F / s_row_scale) : 0.0F;
        auto emit8 = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit8(o0, d0);
        emit8(o1, d1);
        return;
    }

    // General path when pkt_heads_per_tok != WarpsPerCta (e.g. 2, 4, 16, 32, 64)
    float wmax = 0.0F;
    for (int hh = warp; hh < a.pkt_heads_per_tok; hh += WarpsPerCta) {
        float o0[8], o1[8];
        merge_one_head(h_base + hh, o0, o1);
        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h_base + hh;
        if (a.out != nullptr || a.pkt_bf16 != nullptr) {
            const uint4 p0 = make_uint4(common::pack_bf16x2(o0[0], o0[1]),
                                        common::pack_bf16x2(o0[2], o0[3]),
                                        common::pack_bf16x2(o0[4], o0[5]),
                                        common::pack_bf16x2(o0[6], o0[7]));
            const uint4 p1 = make_uint4(common::pack_bf16x2(o1[0], o1[1]),
                                        common::pack_bf16x2(o1[2], o1[3]),
                                        common::pack_bf16x2(o1[4], o1[5]),
                                        common::pack_bf16x2(o1[6], o1[7]));
            if (a.out != nullptr) {
                store_u128_streaming(a.out + row_id * 512 + d0, p0);
                store_u128_streaming(a.out + row_id * 512 + d1, p1);
            }
            if (a.pkt_bf16 != nullptr) {
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { wmax = fmaxf(wmax, fmaxf(fabsf(o0[i]), fabsf(o1[i]))); }
    }
    wmax = common::warp_max<32>(wmax);
    if (lane == 0) { s_warp_max[warp] = wmax; }
    __syncthreads();
    if (tid == 0) {
        float m = s_warp_max[0];
#pragma unroll
        for (int w = 1; w < WarpsPerCta; ++w) { m = fmaxf(m, s_warp_max[w]); }
        const float scale                        = (m > 0.0F) ? fmaxf(m / 448.0F, 1.0e-30F) : 0.0F;
        s_row_scale                              = scale;
        static_cast<float*>(a.pkt_scales)[pkt_tok] = scale;
    }
    __syncthreads();
    const float inv_s = (s_row_scale > 0.0F) ? (1.0F / s_row_scale) : 0.0F;
    for (int hh = warp; hh < a.pkt_heads_per_tok; hh += WarpsPerCta) {
        float o0[8], o1[8];
        merge_one_head(h_base + hh, o0, o1);
        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h_base + hh;
        auto emit8 = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit8(o0, d0);
        emit8(o1, d1);
    }
}

} // namespace ninfer::ops::sm12x_attn::csa2
