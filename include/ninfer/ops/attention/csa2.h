#pragma once

#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// CSA2 — Compressed Sparse Attention v2 (DeepSeek-V4.1-Flash)
//   Pure CPU-includable L1 contract (zero cuda_runtime.h, zero supports_*()).
//
//   Architectural invariants locked at L1:
//     1. Zero ContextBucket, zero OpGraphProfile, zero host-side L branching,
//        O(1) workspace strictly independent of sequence length L.
//     2. Pure domain decoupling: csa2_compress_prepare / csa2_index_key_prepare /
//        csa2_swa_prepare consume upstream linear outputs without linking ninfer_ops_linear.
//     3. Multi-format KV support:
//        - Per-token FP8 + static-scale FP8 Indexer (Fp8PerTokenFp32 main/Planar SWA + Fp8Static index K).
//        - Unified Fp8Group128Ue8m0 across all three tracks.
//        - Native 3-track FP4/FP8 (Nvfp4Group16Ue4m3 + Mxfp4Group32Ue8m0 + Fp8Group32Ue8m0).
//        - Unquantized BF16 (KvQuantFormat::None) for diagnostics/tests.
//     4. Three-zone SWA isolation:
//        - Zone 1: Read-only historical SWA ring in L3 StateImage (S_ring = 134,
//          token-interleaved under DCP: owner = pos % C, local_slot = (pos / C) % ceil(S_ring / C)).
//        - Zone 2: Current-step contiguous workspace buffer (Csa2TempSwaBuffer).
//        - Zone 3: Tail commit (csa2_swa_commit) writing only the last surviving slot per
//          ring position into after_swa (supports exact in-place alias & CoW).
//     5. Dual-level Sparse Indexer with L20 candidate block pin (when Cq > 0, pin
//        floor((Cq - 1) / B_c) to +inf in block scores ONLY; never short-circuit C <= K
//        on sharded cp_size > 1).
//     6. Single attn_sink injection (pass non-null attn_sink ONLY on kv_cp_rank == 0),
//        natural-log LSE compatible with attention_lse_merge, and Ragged readiness for
//        short segments (max_seqlen <= 6) and empty trailing segments (len == 0).
// ============================================================================

struct Csa2Geometry {
    std::int32_t query_heads           = 64;
    std::int32_t head_dim              = 512;
    std::int32_t rope_dim              = 64;   // Tail rotary dims [head_dim - rope_dim, head_dim)
    std::int32_t window_size           = 128;  // Active sliding window width
    std::int32_t swa_ring_slots        = 134;  // Ring capacity in global tokens (128 + 6 verify headroom)
    std::int32_t compress_ratio        = 2;    // 0 = SWA-only, 1 = 1:1 compressed, 2 = 2:1 compressed
    std::int32_t index_heads           = 32;
    std::int32_t index_dim             = 128;
    std::int32_t index_topk            = 512;
    std::int32_t candidate_topk_blocks = 2048; // 0 disables two-level candidate block filtering
    std::int32_t candidate_block_size  = 8;    // 0 when disabled; 8 for L20 candidate source

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (query_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0) { return false; }
        if (rope_dim <= 0 || (rope_dim % 2) != 0 || rope_dim > head_dim) { return false; }
        if (window_size <= 0 || swa_ring_slots < window_size) { return false; }
        if (compress_ratio < 0 || compress_ratio > 4) { return false; }
        if (compress_ratio > 0) {
            if (index_heads <= 0 || index_dim <= 0 || (index_dim % 32) != 0 ||
                rope_dim > index_dim || index_topk <= 0 || index_topk > 2048) {
                return false;
            }
            if ((candidate_topk_blocks == 0) != (candidate_block_size == 0)) { return false; }
            if (candidate_topk_blocks < 0 || candidate_block_size < 0) { return false; }
        }
        return true;
    }

    [[nodiscard]] constexpr std::int32_t local_swa_ring_slots(std::uint32_t cp_size) const noexcept {
        return cp_size == 0 ? 0
                            : static_cast<std::int32_t>(
                                  (static_cast<std::uint64_t>(swa_ring_slots) + cp_size - 1U) /
                                  cp_size);
    }

    [[nodiscard]] static constexpr std::uint32_t swa_owner_rank(std::int32_t pos,
                                                                std::uint32_t cp_size) noexcept {
        return cp_size <= 1U ? 0U : static_cast<std::uint32_t>(pos) % cp_size;
    }

    [[nodiscard]] constexpr std::int32_t swa_local_slot(std::int32_t pos,
                                                        std::uint32_t cp_size) const noexcept {
        const std::int32_t local_slots = local_swa_ring_slots(cp_size);
        if (local_slots <= 0 || pos < 0) { return -1; }
        const std::uint32_t rank_idx =
            cp_size <= 1U ? static_cast<std::uint32_t>(pos)
                          : static_cast<std::uint32_t>(pos) / cp_size;
        return static_cast<std::int32_t>(rank_idx % static_cast<std::uint32_t>(local_slots));
    }

    // Exact L20 candidate block pin index for a query with Cq = floor((pos + 1) / compress_ratio)
    // visible compressed positions. Returns -1 when Cq <= 0 or candidate_block_size <= 0.
    [[nodiscard]] static constexpr std::int32_t
    pinned_candidate_block(std::int32_t compressed_len, std::int32_t candidate_block_size) noexcept {
        return (compressed_len > 0 && candidate_block_size > 0)
                   ? ((compressed_len - 1) / candidate_block_size)
                   : -1;
    }

    friend constexpr bool operator==(Csa2Geometry, Csa2Geometry) noexcept = default;
};

struct Csa2KvFormat {
    context::KvQuantFormat compressed_kv_quant = context::KvQuantFormat::Fp8PerTokenFp32;
    context::KvQuantFormat index_k_quant       = context::KvQuantFormat::Fp8Static;
    context::KvQuantFormat swa_kv_quant        = context::KvQuantFormat::Fp8PerTokenFp32;
    std::uint32_t page_tokens                  = 64; // L3 main_compressed page span in original tokens

    [[nodiscard]] static constexpr Csa2KvFormat
    fp8_pertoken_static_idx(std::uint32_t page_tokens = 64) noexcept {
        return {context::KvQuantFormat::Fp8PerTokenFp32,
                context::KvQuantFormat::Fp8Static,
                context::KvQuantFormat::Fp8PerTokenFp32, page_tokens};
    }

    [[nodiscard]] static constexpr Csa2KvFormat
    fp8_g128_unified(std::uint32_t page_tokens = 64) noexcept {
        return {context::KvQuantFormat::Fp8Group128Ue8m0,
                context::KvQuantFormat::Fp8Group128Ue8m0,
                context::KvQuantFormat::Fp8Group128Ue8m0, page_tokens};
    }

    [[nodiscard]] static constexpr Csa2KvFormat
    native_fp4_fp8(std::uint32_t page_tokens = 64) noexcept {
        return {context::KvQuantFormat::Nvfp4Group16Ue4m3,
                context::KvQuantFormat::Mxfp4Group32Ue8m0,
                context::KvQuantFormat::Fp8Group32Ue8m0, page_tokens};
    }

    [[nodiscard]] static constexpr Csa2KvFormat
    unquantized_bf16(std::uint32_t page_tokens = 64) noexcept {
        return {context::KvQuantFormat::None, context::KvQuantFormat::None,
                context::KvQuantFormat::None, page_tokens};
    }

    [[nodiscard]] static constexpr bool swa_is_planar(context::KvQuantFormat q) noexcept {
        return q == context::KvQuantFormat::Fp8PerTokenFp32;
    }

    [[nodiscard]] constexpr bool has_index_k_scale_plane() const noexcept {
        return index_k_quant != context::KvQuantFormat::None &&
               index_k_quant != context::KvQuantFormat::Fp8Static;
    }

    [[nodiscard]] constexpr std::uint32_t planes_per_group() const noexcept {
        return has_index_k_scale_plane() ? 4U : 3U;
    }

    // Logical byte footprint of one SWA slot (codes + scale). For AoS formats this is also
    // the physical row stride; for Planar Fp8PerTokenFp32 use swa_code_row_bytes() / swa_layer_bytes().
    [[nodiscard]] constexpr std::size_t swa_slot_bytes(std::int32_t head_dim) const noexcept {
        if (head_dim <= 0) { return 0; }
        switch (swa_kv_quant) {
        case context::KvQuantFormat::None:
            return static_cast<std::size_t>(head_dim) * 2ULL;
        case context::KvQuantFormat::Fp8Group128Ue8m0:
            return (head_dim % 128) == 0 ? static_cast<std::size_t>(head_dim) +
                                               static_cast<std::size_t>(head_dim / 128)
                                         : 0;
        case context::KvQuantFormat::Fp8Group32Ue8m0:
            return (head_dim % 32) == 0 ? static_cast<std::size_t>(head_dim) +
                                              static_cast<std::size_t>(head_dim / 32)
                                        : 0;
        case context::KvQuantFormat::Fp8PerTokenFp32:
            return (head_dim % 32) == 0 ? static_cast<std::size_t>(head_dim) + sizeof(float) : 0;
        default:
            return 0;
        }
    }

    // Physical row stride in bytes for SWA code storage (equals swa_slot_bytes for AoS formats,
    // equals head_dim for Planar Fp8PerTokenFp32).
    [[nodiscard]] constexpr std::size_t swa_code_row_bytes(std::int32_t head_dim) const noexcept {
        if (head_dim <= 0) { return 0; }
        if (swa_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
            return (head_dim % 32) == 0 ? static_cast<std::size_t>(head_dim) : 0;
        }
        return swa_slot_bytes(head_dim);
    }

    // Byte offset of the contiguous FP32 scale array [local_slots] inside a Planar SWA layer field
    // (256-byte aligned after [local_slots, head_dim] FP8 codes). Returns 0 for AoS formats.
    [[nodiscard]] constexpr std::size_t
    swa_ring_scale_offset_bytes(std::int32_t head_dim, std::int32_t local_slots) const noexcept {
        if (!swa_is_planar(swa_kv_quant) || head_dim <= 0 || local_slots <= 0) { return 0; }
        const std::size_t code_row = swa_code_row_bytes(head_dim);
        if (code_row == 0) { return 0; }
        const std::size_t code_bytes = static_cast<std::size_t>(local_slots) * code_row;
        return (code_bytes + 255ULL) & ~255ULL;
    }

    // Total per-layer byte size inside an L3 StateImage SWA field for `local_slots` ring slots.
    [[nodiscard]] constexpr std::size_t
    swa_layer_bytes(std::int32_t head_dim, std::int32_t local_slots) const noexcept {
        if (head_dim <= 0 || local_slots <= 0) { return 0; }
        if (swa_is_planar(swa_kv_quant)) {
            const std::size_t scale_off = swa_ring_scale_offset_bytes(head_dim, local_slots);
            return scale_off > 0 ? scale_off + static_cast<std::size_t>(local_slots) * sizeof(float)
                                 : 0;
        }
        const std::size_t slot_b = swa_slot_bytes(head_dim);
        return slot_b > 0 ? static_cast<std::size_t>(local_slots) * slot_b : 0;
    }

    [[nodiscard]] constexpr std::size_t
    compressed_kv_code_row_bytes(std::int32_t head_dim) const noexcept {
        if (head_dim <= 0) { return 0; }
        switch (compressed_kv_quant) {
        case context::KvQuantFormat::None:
            return (head_dim % 32) == 0 ? static_cast<std::size_t>(head_dim) * 2ULL : 0;
        case context::KvQuantFormat::Fp8PerTokenFp32:
            return (head_dim % 32) == 0 ? static_cast<std::size_t>(head_dim) : 0;
        case context::KvQuantFormat::Fp8Group128Ue8m0:
            return (head_dim % 128) == 0 ? static_cast<std::size_t>(head_dim) : 0;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3:
            return (head_dim % 16) == 0 ? static_cast<std::size_t>(head_dim) / 2ULL : 0;
        default:
            return 0;
        }
    }

    [[nodiscard]] constexpr std::size_t
    compressed_kv_scale_row_bytes(std::int32_t head_dim) const noexcept {
        if (head_dim <= 0) { return 0; }
        switch (compressed_kv_quant) {
        case context::KvQuantFormat::None:
            return 0;
        case context::KvQuantFormat::Fp8PerTokenFp32:
            return (head_dim % 32) == 0 ? sizeof(float) : 0;
        case context::KvQuantFormat::Fp8Group128Ue8m0:
            return (head_dim % 128) == 0 ? static_cast<std::size_t>(head_dim) / 128ULL : 0;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3:
            return (head_dim % 16) == 0 ? static_cast<std::size_t>(head_dim) / 16ULL : 0;
        default:
            return 0;
        }
    }

    // 256B-aligned scale offset and total page stride for a single-layer compressed-KV-only
    // temporary workspace page (used by DCP > 1 KV-gather; excludes index K planes).
    [[nodiscard]] constexpr std::size_t
    compressed_kv_only_scale_offset(std::int32_t head_dim,
                                    std::int32_t compress_ratio) const noexcept {
        if (compress_ratio <= 0 || page_tokens == 0 ||
            (page_tokens % static_cast<std::uint32_t>(compress_ratio)) != 0) {
            return 0;
        }
        const std::size_t spp = page_tokens / static_cast<std::uint32_t>(compress_ratio);
        const std::size_t crb = compressed_kv_code_row_bytes(head_dim);
        if (crb == 0) { return 0; }
        return ((spp * crb) + 255ULL) & ~255ULL;
    }

    [[nodiscard]] constexpr std::size_t
    compressed_kv_only_page_stride(std::int32_t head_dim,
                                   std::int32_t compress_ratio) const noexcept {
        const std::size_t scale_off = compressed_kv_only_scale_offset(head_dim, compress_ratio);
        if (scale_off == 0) { return 0; }
        const std::size_t spp = page_tokens / static_cast<std::uint32_t>(compress_ratio);
        const std::size_t srb = compressed_kv_scale_row_bytes(head_dim);
        return ((scale_off + spp * srb) + 255ULL) & ~255ULL;
    }

    friend constexpr bool operator==(Csa2KvFormat, Csa2KvFormat) noexcept = default;
};

// Binding to one compressed KV/Index group inside the L3 `main_compressed` PagedKvTrackView.
// Plane layout starting at `plane_base` (0 for c2 layers L2/8/14; 3 or 4 for c1 layer L20):
//   plane_base + 0: compressed KV codes  (FP4_E2M1 | FP8_E4M3FN | BF16)
//   plane_base + 1: compressed KV scales (FP32 per-token | FP8_E4M3FN g16 | UE8M0 g128; unused for None)
//   plane_base + 2: index K codes        (FP4_E2M1 | FP8_E4M3FN | BF16)
//   plane_base + 3: index K scales       (UE8M0 g32 | UE8M0 g128; omitted for Fp8Static, unused for None)
struct Csa2CompressedTrackBinding {
    PagedKvTrackView track{};
    std::uint32_t plane_base = 0; // 0 for c2; 3 (Fp8Static) or 4 (scaled/None) for c1
    std::uint32_t layer_idx  = 0; // Local layer index within the plane group
};

// Zone 1: L3 StateImage binding for one layer's token-interleaved SWA ring.
// Layout per layer inside `swa_field`:
//   - AoS formats (None, Fp8Group128Ue8m0, Fp8Group32Ue8m0):
//       contiguous [local_swa_ring_slots * swa_slot_bytes]
//   - Planar (Fp8PerTokenFp32):
//       [0 .. align_up(local_swa_ring_slots * head_dim, 256)): FP8 codes [head_dim, local_swa_ring_slots]
//       [scale_off .. scale_off + local_swa_ring_slots * 4):   FP32 scales [local_swa_ring_slots]
struct Csa2SwaRingStateView {
    StateImageBatchView state{};
    StateFieldSlice swa_field{};
    std::uint32_t layer_idx       = 0;
    std::uint32_t cp_rank         = 0;
    std::uint32_t cp_size         = 1;
    std::int32_t swa_ring_slots   = 134;
    std::int32_t head_dim         = 512;
    context::KvQuantFormat quant  = context::KvQuantFormat::Fp8PerTokenFp32;
};

// Zone 2: Current-step contiguous workspace buffer holding quantized SWA KV for all query tokens.
// Shape:
//   - AoS formats (None, Fp8Group128Ue8m0, Fp8Group32Ue8m0):
//       data: Device U8 [swa_slot_bytes, T, B] (batched) or [swa_slot_bytes, N] (ragged)
//       scales: empty
//   - Planar (Fp8PerTokenFp32):
//       data:   Device U8   [head_dim, T, B] (batched) or [head_dim, N] (ragged)
//       scales: Device FP32 [T, B] (batched) or [N] (ragged)
struct Csa2TempSwaBuffer {
    Tensor data{};
    Tensor scales{};
    std::int32_t head_dim        = 512;
    context::KvQuantFormat quant = context::KvQuantFormat::Fp8PerTokenFp32;
};

// CP-replicated compressor partial-group ring state inside L3 StateImage (only for compress_ratio > 1).
// Ring slot invariant (ca_slots = 4, power of two >= compress_ratio):
//   - Even token at position pos writes slot = (pos >> 1) & (ca_slots - 1).
//   - Ragged (Prefill): ONLY the trailing unpaired even token (q == start + len - 1 && (pos & 1) == 0)
//     writes after_ca[slot], eliminating cross-CTA write-write races on long segments.
//   - Batched (Decode/Verify): T <= 2 * (ca_slots - 1) (T <= 6 for ca_slots = 4) is enforced; every
//     in-step even token writes after_ca[slot] without colliding with the pre-step carried slot
//     ((F - 1) >> 1) & (ca_slots - 1), guaranteeing lossless in-place alias & speculative rollback.
//   - CoW (before_ca != after_ca): untouched slots are preserved from before_ca.
//   - is_kv_readonly_replay == true: skips ALL writes to compressed_track and after_ca (and
//     short-circuits with zero launch when all four Csa2CompressPrepareOutput tensors are empty).
struct Csa2CaStateView {
    StateImageBatchView state{};
    StateFieldSlice ca_kv_field{};    // Per-layer FP32 [head_dim, ca_slots]
    StateFieldSlice ca_score_field{}; // Per-layer FP32 [head_dim, ca_slots]
    std::uint32_t layer_idx = 0;      // 0..2 for L2/L8/L14
    std::int32_t ca_slots   = 4;      // Power of two >= compress_ratio (4 supports T <= 6 lossless verify)
};

// ============================================================================
// 1. csa2_swa_prepare (Zero workspace, Graph-safe):
//    Per live token: RMSNorm(kv_raw, kv_norm, eps) -> tail RoPE(pos) -> quantize into temp_swa.
//    Inert columns write zero bytes to temp_swa without reading kv_raw.
// ============================================================================
void csa2_swa_prepare(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                      const RopeSpec& rope_spec, const Tensor& positions,
                      const Tensor& valid_columns, Csa2TempSwaBuffer& temp_swa,
                      const ExecutionView& exec);

void csa2_swa_prepare(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                      const RopeSpec& rope_spec, const RaggedBatchView& batch,
                      Csa2TempSwaBuffer& temp_swa, const ExecutionView& exec);

// ============================================================================
// 2. csa2_swa_commit (Zero workspace, Graph-safe):
//    Commits only surviving tail entries from temp_swa into after_swa (token-interleaved
//    owner = pos % cp_size, local_slot = (pos / cp_size) % ceil(S_ring / cp_size)).
//    When before_swa and after_swa are disjoint (CoW), copies surviving untouched slots from
//    before_swa; exact in-place alias updates only modified slots.
//    Empty segments (cu_seqlens[s] == cu_seqlens[s+1]) or accepted_columns[b] == 0 are safe no-ops.
// ============================================================================
void csa2_swa_commit(const Csa2SwaRingStateView& before_swa, const Csa2TempSwaBuffer& temp_swa,
                     const Tensor& positions, const Tensor& accepted_columns,
                     const Tensor& live_rows, const Csa2SwaRingStateView& after_swa,
                     const ExecutionView& exec);

void csa2_swa_commit(const Csa2SwaRingStateView& before_swa, const Csa2TempSwaBuffer& temp_swa,
                     const RaggedBatchView& batch, const Csa2SwaRingStateView& after_swa,
                     const ExecutionView& exec);

// ============================================================================
// 2b. csa2_swa_ring_pack / csa2_swa_ring_unpack_interleave (Zero workspace, Graph-safe):
//     Packs each active sequence's local DCP-sharded SWA ring slice into contiguous U8
//     [local_layer_bytes, B] for group_all_gather(dcp_group), then interleaves the gathered
//     U8 [local_layer_bytes, B, cp_size] into a temporary unsharded (cp_size = 1) ring with
//     full_slots = cp_size * local_slots (exact slot bijection for all pos >= 0 and cp_size >= 1:
//     pos % full_slots == ((pos / cp_size) % local_slots) * cp_size + (pos % cp_size)).
//     Supports both AoS (None, Fp8Group128Ue8m0, Fp8Group32Ue8m0) and Planar (Fp8PerTokenFp32).
//     Inert rows (src_offsets[b] == kInvalidByteOffset) zero-fill packed bytes and preserve
//     kInvalidByteOffset in unpacked_offsets_out.
// ============================================================================
void csa2_swa_ring_pack(const Csa2SwaRingStateView& before_swa, Tensor& packed_out,
                        const ExecutionView& exec, std::uint32_t num_layers = 1U);

void csa2_swa_ring_unpack_interleave(const Tensor& gathered_packed,
                                     const Csa2SwaRingStateView& before_swa,
                                     std::size_t unpacked_seq_stride_bytes,
                                     Tensor& unpacked_rings_out,
                                     Tensor& unpacked_offsets_out,
                                     const ExecutionView& exec,
                                     std::uint32_t num_layers = 1U);

// ============================================================================
// 2c. csa2_comp_kv_pack / csa2_comp_kv_build_page_table (Zero workspace, Graph-safe):
//     Packs local DCP-sharded compressed KV pages (codes + scales ONLY for one KV source layer)
//     from Zone-3 main_compressed into contiguous U8 [page_kv_stride, total_local_pages] for a
//     single group_all_gather(dcp_group). The gathered U8 [page_kv_stride, total_local_pages, cp]
//     buffer is then addressed ZERO-COPY as an unsharded (cp_size = 1) PagedKvTrackView via the
//     temporary I32 [max_full_pages, B] page table built by csa2_comp_kv_build_page_table.
// ============================================================================
void csa2_comp_kv_pack(const Csa2CompressedTrackBinding& src_track, const Csa2KvFormat& kv_format,
                       std::int32_t head_dim, std::int32_t compress_ratio,
                       const Tensor& table_rows, const Tensor& seq_end_positions,
                       Tensor& packed_out, const ExecutionView& exec);

void csa2_comp_kv_build_page_table(const Tensor& seq_end_positions, std::int32_t compress_ratio,
                                   std::uint32_t page_tokens, std::size_t page_kv_stride,
                                   std::int32_t total_local_pages, std::uint32_t cp_size,
                                   Tensor& gathered_page_table_out,
                                   Tensor& gathered_table_rows_out, const ExecutionView& exec);

// ============================================================================
// 2d. csa2_comp_kv_pack_sparse (Zero workspace, Graph-safe, O(top_k) in context length L):
//     Given global Top-K selected slot IDs (slot_ids [K, W, B], slot_counts [W, B]) produced by
//     csa2_index_topk_merge(..., filter_local_rank=false), packs locally owned compressed KV
//     slots (codes + scales ONLY) from Zone-3 main_compressed into contiguous page-aligned U8
//     [page_kv_stride, W * B * (K / spp)] while zero-filling remote and padding slots so a single
//     group_all_reduce_sum(dcp_group, I32) reconstructs every selected slot bit-exactly across all
//     DCP ranks. Also emits remapped_slot_ids_out [K, W, B], gathered_page_table_out
//     [W * (K / spp), B], and gathered_table_rows_out [B] = {0..B-1} for zero-copy cp_size=1
//     consumption by csa2_attention.
// ============================================================================
void csa2_comp_kv_pack_sparse(const Csa2CompressedTrackBinding& src_track,
                              const Csa2KvFormat& kv_format, std::int32_t head_dim,
                              std::int32_t compress_ratio, const Tensor& table_rows,
                              const Tensor& slot_ids, const Tensor& slot_counts,
                              std::int32_t batch_size, std::int32_t width, Tensor& packed_out,
                              Tensor& remapped_slot_ids_out, Tensor& gathered_page_table_out,
                              Tensor& gathered_table_rows_out, const ExecutionView& exec);

// ============================================================================
// 3. csa2_compress_prepare (Zero workspace, Graph-safe):
//    Completes every full compressed group j in [floor(F / r), floor((F + n) / r)):
//      - r > 1: softmax-pools FP32 wkv_raw weighted by FP32 wgate_raw across the r tokens,
//               casts to BF16, applies RMSNorm(latent_norm, eps).
//      - r == 1: applies RMSNorm(wkv_raw, latent_norm, eps) directly (no ca_state, no wgate_raw).
//    Publishes unrotated BF16 latent into unrotated_latent_out (for upstream linear(indexer.wk))
//    and group origin positions j*r into group_origin_positions (and group_table_rows / group_count).
//    Applies tail RoPE at j * r, quantizes (compressed_kv_quant), and writes into compressed_track
//    planes [plane_base + 0..1] for pages owned by cp_rank (skipped when is_kv_readonly_replay).
// ============================================================================
struct Csa2CompressPrepareInput {
    Tensor wkv_raw{};   // FP32 [head_dim, T, B]/[head_dim, N] when ratio > 1; BF16 when ratio == 1
    Tensor wgate_raw{}; // FP32 [head_dim, T, B]/[head_dim, N] when ratio > 1; empty when ratio == 1
    Tensor latent_norm{}; // BF16 or FP32 [head_dim]
    float norm_epsilon       = 1e-20F;
    std::int32_t compress_ratio = 2; // 1 or 2
    bool is_kv_readonly_replay  = false;
};

struct Csa2CompressPrepareOutput {
    Tensor unrotated_latent{}; // Optional Device BF16 [head_dim, max_groups] (for indexer.wk linear)
    Tensor group_positions{};  // Optional Device I32 [max_groups]: origin position j * ratio (-1 unused)
    Tensor group_table_rows{}; // Optional Device I32 [max_groups]: L3 table_row for each group (-1 unused)
    Tensor group_count{};      // Optional Device I32 [1]: number of completed groups emitted
};

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& rope_spec,
                           const Tensor& positions, const Tensor& valid_columns,
                           const Tensor& table_rows, const Csa2CaStateView& before_ca,
                           const Csa2CaStateView& after_ca,
                           const Csa2CompressedTrackBinding& compressed_track,
                           const Csa2KvFormat& kv_format, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec);

void csa2_compress_prepare(const Csa2CompressPrepareInput& in, const RopeSpec& rope_spec,
                           const RaggedBatchView& batch, const Csa2CaStateView& before_ca,
                           const Csa2CaStateView& after_ca,
                           const Csa2CompressedTrackBinding& compressed_track,
                           const Csa2KvFormat& kv_format, Csa2CompressPrepareOutput& out,
                           const ExecutionView& exec);

// ============================================================================
// 4. csa2_index_key_prepare (Zero workspace, Graph-safe):
//    Consumes upstream linear(indexer.wk, unrotated_latent) -> RMSNorm(k_norm, eps)
//    -> tail RoPE(group_positions) -> quantize (index_k_quant) -> compressed_track planes +2..+3.
//    When index_k_quant == Fp8Static, divides by positive finite `index_k_static_scale` and writes
//    only plane +2 (zero scale bytes). Respects cp_rank page ownership and is_kv_readonly_replay.
// ============================================================================
void csa2_index_key_prepare(const Tensor& index_k_raw, const Tensor& k_norm, float norm_epsilon,
                            const RopeSpec& rope_spec, const Tensor& group_positions,
                            const Tensor& group_table_rows, const Tensor& group_count,
                            std::int32_t compress_ratio, bool is_kv_readonly_replay,
                            const Csa2CompressedTrackBinding& compressed_track,
                            const Csa2KvFormat& kv_format, const ExecutionView& exec,
                            float index_k_static_scale = 1.0F);

// ============================================================================
// 5. csa2_sparse_indexer + CP merge ops (O(1) workspace independent of L):
//    Scores compressed slots j in [0, Cq), Cq = floor((pos + 1) / compress_ratio):
//      S[q, j] = sum_{h=0..H_I-1} (head_weights[h, q] * score_scale) * max(0, dot(q[:, h], k[:, j]))
//    - Level-1 candidate source (candidates_out != nullptr):
//        block score B[b] = max_{j in [b*B_c, min(Cq, (b+1)*B_c))} S[q, j]
//        When Cq > 0, pin B[(Cq - 1) / B_c] = +inf (block score ONLY; S[q, j] is unchanged).
//        Select top min(candidate_topk_blocks, num_blocks) blocks with B[b] > -inf.
//    - Level-2 consumer (candidates_in != nullptr):
//        Score ONLY slots j whose block floor(j / B_c) appears in candidates_in and j < Cq.
//    - Final top-K: select top min(top_k, Cq) slots by S[q, j] (ties prefer lower j),
//      sorted ascending in slot_ids with trailing -1 sentinel.
//    - CRITICAL cp_size > 1 rule: NEVER locally short-circuit C_local <= top_k; emit exact
//      packed keys into slot_keys (and candidates_out->block_keys) for cross-rank merge!
// ============================================================================
struct Csa2IndexerGeometry {
    std::int32_t head_dim              = 128;
    std::int32_t index_heads           = 32;
    std::int32_t compress_ratio        = 2;
    std::int32_t top_k                 = 512;
    std::int32_t candidate_topk_blocks = 2048;
    std::int32_t candidate_block_size  = 8;
    float score_scale                  = 0.0F; // 0.0F => 1 / sqrt(head_dim * index_heads)

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (head_dim <= 0 || (head_dim % 32) != 0 || index_heads <= 0 || compress_ratio <= 0 ||
            top_k <= 0 || top_k > 2048) {
            return false;
        }
        if ((candidate_topk_blocks == 0) != (candidate_block_size == 0)) { return false; }
        if (candidate_topk_blocks < 0 || candidate_block_size < 0) { return false; }
        return true;
    }

    friend constexpr bool operator==(Csa2IndexerGeometry, Csa2IndexerGeometry) noexcept = default;
};

struct Csa2CandidateBlockSelection {
    Tensor block_ids{};    // Device I32 [candidate_topk_blocks, T, B] or [candidate_topk_blocks, N] (-1 unused)
    Tensor block_counts{}; // Device I32 [T, B] or [N]
    Tensor block_keys{};   // Optional Device U64 [candidate_topk_blocks, T, B] or [..., N] (required when cp_size > 1)
};

struct Csa2IndexerSelection {
    Tensor slot_ids{};                                         // Device I32 [top_k, T, B] or [top_k, N] (sorted asc, -1 unused)
    Tensor slot_counts{};                                      // Device I32 [T, B] or [N]
    Tensor slot_keys{};                                        // Optional Device U64 [top_k, T, B] or [..., N] (required when cp_size > 1)
    Csa2CandidateBlockSelection* candidates_out       = nullptr; // Non-null on candidate source (L20)
    const Csa2CandidateBlockSelection* candidates_in  = nullptr; // Non-null on level-2 layers (L24/28/32/36)
};

[[nodiscard]] std::size_t csa2_sparse_indexer_workspace_capacity_bytes(
    Csa2IndexerGeometry geometry, context::KvQuantFormat index_k_quant, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t sm_count = 0);

[[nodiscard]] std::size_t csa2_sparse_indexer_ragged_workspace_capacity_bytes(
    Csa2IndexerGeometry geometry, context::KvQuantFormat index_k_quant, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count = 0);

void csa2_sparse_indexer(const Tensor& index_query, const Tensor& head_weights,
                         const Csa2CompressedTrackBinding& compressed_track,
                         const Tensor& positions, const Tensor& valid_columns,
                         const Tensor& table_rows, Csa2IndexerGeometry geometry,
                         WorkspaceArena& workspace, Csa2IndexerSelection& out,
                         const ExecutionView& exec);

void csa2_sparse_indexer(const Tensor& index_query, const Tensor& head_weights,
                         const Csa2CompressedTrackBinding& compressed_track,
                         const RaggedBatchView& batch, Csa2IndexerGeometry geometry,
                         WorkspaceArena& workspace, Csa2IndexerSelection& out,
                         const ExecutionView& exec);

// Zero-workspace global Top-K merge across cp_size gathered candidate block / slot keys.
// Output IDs are filtered to local cp_rank ownership (for slot merge) or kept global (for candidate blocks),
// sorted ascending with trailing -1 sentinels.
void csa2_candidate_block_merge(const Tensor& gathered_block_keys,
                                Csa2CandidateBlockSelection& out, const ExecutionView& exec);

void csa2_index_topk_merge(const Tensor& gathered_slot_keys, std::uint32_t slots_per_page,
                           std::uint32_t cp_rank, std::uint32_t cp_size,
                           Csa2IndexerSelection& out, const ExecutionView& exec,
                           bool filter_local_rank = true);

// ============================================================================
// 6. csa2_attention (O(1) workspace independent of L, Batched & Ragged):
//    Jointly normalizes SWA keys (from before_swa + temp_swa) and selected compressed KV slots
//    (overlapping positions are NOT deduplicated, matching DeepSeek-V4.1 training semantics),
//    plus optional attn_sink virtual zero-value logit.
//    - swa_valid_floor: optional Device I32 [B] / [num_seqs]; lowest visible SWA global position.
//    - bidirectional_temp_kv: true for DSpark 5-token bidirectional draft attention over temp_swa.
//    - lse_out: optional Device FP32 [Hq, T, B] / [Hq, N] in natural-log units (empty domain =>
//               zero output + -inf LSE for attention_lse_merge).
// ============================================================================
struct Csa2AttentionOptions {
    float scale                          = 0.0F;    // 0.0F => 1 / sqrt(head_dim)
    const Tensor* attn_sink              = nullptr; // Optional Device FP32 [query_heads]; non-null ONLY on kv_cp_rank == 0
    const Tensor* swa_valid_floor        = nullptr; // Optional Device I32 [B] or [num_seqs]; null => 0
    bool bidirectional_temp_kv           = false;   // true => DSpark bidirectional temp_swa + full history SWA
    Tensor* lse_out                      = nullptr; // Optional Device FP32 [query_heads, T, B] or [query_heads, N] (ln units)
    const RopeSpec* inverse_rope         = nullptr; // Optional epilogue tail inverse RoPE (inverse == true, tail-64 Interleaved; splits > 1 rotates once in split_merge)
    const ActivationPacketPlan* out_plan = nullptr; // Optional DCP=1 fused output packet plan (paired with out_packet; forbidden when lse_out != nullptr)
    ActivationPacket* out_packet         = nullptr; // Optional DCP=1 fused output ActivationPacket (k multiple of head_dim dividing Hq*D, tokens == G * total_q; !requires_bf16 allows empty out)
};

[[nodiscard]] std::size_t csa2_attention_workspace_capacity_bytes(
    Csa2Geometry geometry, const Csa2KvFormat& kv_format, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t sm_count = 0);

[[nodiscard]] std::size_t csa2_attention_ragged_workspace_capacity_bytes(
    Csa2Geometry geometry, const Csa2KvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count = 0);

void csa2_attention(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                    const Csa2TempSwaBuffer& temp_swa,
                    const Csa2CompressedTrackBinding* compressed_track,
                    const Csa2IndexerSelection* selected, const Tensor& positions,
                    const Tensor& valid_columns, const Tensor& table_rows, Csa2Geometry geometry,
                    const Csa2KvFormat& kv_format, WorkspaceArena& workspace, Tensor& out,
                    const ExecutionView& exec, Csa2AttentionOptions opts = {});

void csa2_attention(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                    const Csa2TempSwaBuffer& temp_swa,
                    const Csa2CompressedTrackBinding* compressed_track,
                    const Csa2IndexerSelection* selected, const RaggedBatchView& batch,
                    Csa2Geometry geometry, const Csa2KvFormat& kv_format, WorkspaceArena& workspace,
                    Tensor& out, const ExecutionView& exec, Csa2AttentionOptions opts = {});

} // namespace ninfer::ops
