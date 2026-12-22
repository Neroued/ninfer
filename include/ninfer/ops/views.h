#pragma once

#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::size_t kMaxPagedTrackPlanes = 8;

// Compact Ragged multi-sequence batch descriptor (Device-resident index vectors).
// L1 Compact Ragged Invariant:
//   - cu_seqlens is contiguous Device I32 [num_seqs + 1]
//   - cu_seqlens[0] == 0, cu_seqlens[s] <= cu_seqlens[s + 1], cu_seqlens[num_seqs] == total_tokens
//   - All columns in [0, total_tokens) are live (zero inert tail columns); max_seqlen > 0 is exact.
struct RaggedBatchView {
    Tensor cu_seqlens;             // Device I32 [num_seqs + 1], cumulative token counts
    Tensor table_rows;             // Device I32 [num_seqs], L3 context::TableRow per sequence
    Tensor positions;              // Device I32 [total_tokens], per-token logical position
    std::int32_t num_seqs     = 0;
    std::int32_t total_tokens = 0;
    std::int32_t max_seqlen   = 0;
};

// Unified L1 token validity descriptor for masked batches, dynamic device-side active prefixes
// (e.g. Graph-captured EP VarlenA2A recv buffers), and zero-copy chunk/rank slices.
// Effective liveness for local token t in [0, T):
//   - live_tokens(T) = (active_limit == null) ? T
//                    : (*active_limit <= 0 || uint32(*active_limit) <= active_offset) ? 0
//                    : min(T, uint32(*active_limit) - active_offset)
//   - is_valid(t, T) = (t < live_tokens(T)) &&
//                      (valid_columns == null || (t % stride_per_row) < valid_columns[t / stride_per_row])
struct TokenValidity {
    Tensor valid_columns{};          // Optional contiguous Device I32 [P], per-row valid counts in [0, stride_per_row]
    std::int32_t stride_per_row = 1; // Flattened row stride W (T must be a multiple of stride_per_row)
    Tensor active_limit{};           // Optional contiguous 1-element Device I32 scalar upper bound
    std::uint32_t active_offset = 0; // Zero-copy slice offset into active_limit domain

    [[nodiscard]] bool empty() const noexcept {
        return valid_columns.data == nullptr && active_limit.data == nullptr;
    }
};

// One inline plane packed inside a compound L3 PagedTrack physical page.
struct PagedPlaneView {
    std::size_t offset_bytes       = 0;
    std::size_t layer_stride_bytes = 0;
    DType dtype                    = DType::BF16;
    context::KvQuantFormat quant   = context::KvQuantFormat::None;
    std::uint32_t leading_extent   = 0;
    std::uint32_t head_extent      = 1;
    std::uint32_t tokens_per_row   = 1;
    std::uint32_t layers           = 1;
};

// Zero-copy view of one L3 compound paged KV track (main KV, SWA, HostDirect, MLA/Index, etc.).
// DeviceResident page_table stores bit-exact context::PageOffset256::raw as I32 [max_pages_per_seq, num_rows];
// HostDirect page_table stores 64-bit host byte offsets as I64 [max_pages_per_seq, num_rows].
struct PagedKvTrackView {
    MemorySpan arena_base{};
    Tensor page_table;
    context::TrackResidency residency   = context::TrackResidency::DeviceResident;
    std::uint32_t block_tokens          = 64;
    std::uint32_t max_pages_per_seq     = 0;
    std::uint32_t sliding_window_blocks = 0; // 0 = full history; > 0 = circular window in blocks
    std::uint32_t cp_rank               = 0;
    std::uint32_t cp_size               = 1;
    std::size_t record_bytes            = 0;
    std::uint32_t num_planes            = 0;
    std::array<PagedPlaneView, kMaxPagedTrackPlanes> planes{};

    [[nodiscard]] constexpr std::uint32_t
    logical_to_slot_page(std::uint32_t logical_page) const noexcept {
        return sliding_window_blocks > 0U ? (logical_page % sliding_window_blocks) : logical_page;
    }
};

// One field packed inside the single contiguous per-sequence L3 StateImage.
struct StateFieldSlice {
    std::size_t offset_bytes       = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t per_layer_bytes    = 0;
    DType dtype                    = DType::FP32;
    std::uint32_t layers           = 1;
};

// Zero-copy batch binding into L3 contiguous StateImage slots.
// src_offsets and dst_offsets live at stable Device addresses (CUDA Graph capture-safe):
//   - src_offsets[s] == dst_offsets[s]: in-place state update
//   - src_offsets[s] != dst_offsets[s]: zero-copy CoW / Overlap=1 step redirect
//   - src_offsets[s] == context::kInvalidByteOffset: zero-initialized source state
struct StateImageBatchView {
    MemorySpan arena_base{};
    Tensor src_offsets; // Device I64 [num_seqs]
    Tensor dst_offsets; // Device I64 [num_seqs]
    std::size_t image_bytes = 0;
    std::int32_t num_seqs   = 0;
};

// Single source of truth for lossless descending-score, ascending-ID 64-bit candidate order keys
// (larger uint64 = better candidate; 0 = sentinel/empty). Shared by linear_candidates & sampling.
[[nodiscard]] inline std::uint64_t pack_candidate_order_key(float score,
                                                            std::int32_t global_id) noexcept {
    if (global_id == INT_MAX) { return 0; }
    if (std::isnan(score)) { return 0; }
    if (score == 0.0F) { score = 0.0F; }
    const std::uint32_t bits    = std::bit_cast<std::uint32_t>(score);
    const std::uint32_t ordered = (bits & 0x80000000U) != 0U ? ~bits : (bits ^ 0x80000000U);
    return (static_cast<std::uint64_t>(ordered) << 32) |
           static_cast<std::uint32_t>(0xffffffffU - static_cast<std::uint32_t>(global_id));
}

[[nodiscard]] inline float unpack_candidate_score(std::uint64_t key) noexcept {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits =
        (ordered & 0x80000000U) != 0U ? (ordered ^ 0x80000000U) : ~ordered;
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline std::int32_t unpack_candidate_id(std::uint64_t key) noexcept {
    if (key == 0) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffU - static_cast<std::uint32_t>(key));
}

} // namespace ninfer::ops
