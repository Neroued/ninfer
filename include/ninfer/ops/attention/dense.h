#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// 1. Stateless Single-Segment & Packed Dense Attention (Vision / Encoder / No-Cache)
// ============================================================================
// q: BF16 [D, Hq, T], k/v: BF16 [D, Hkv, T] (contiguous feature & head dims, optional padded token
// stride); out: contiguous BF16 [D, Hq, T]. Every input is unchanged; out is completely overwritten.
void dense_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                     AttentionHeadGeometry geometry, Tensor& out, const ExecutionView& exec,
                     AttentionMathOptions opts = {}, bool causal = false);

// Variable-length packed attention over cu_seqlens (Device I32 [S + 1], strictly increasing,
// cu_seqlens[0] == 0, cu_seqlens[S] == T). Single segment consumes zero workspace.
[[nodiscard]] std::size_t
packed_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                          std::int32_t min_tokens, std::int32_t max_tokens,
                                          std::int32_t min_segments, std::int32_t max_segments,
                                          bool causal = false);

void packed_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& cu_seqlens,
                      AttentionHeadGeometry geometry, WorkspaceArena& workspace, Tensor& out,
                      const ExecutionView& exec, AttentionMathOptions opts = {},
                      bool causal = false);

// Equal-length zero-workspace fast path: T % segment_length == 0.
void packed_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                      std::int32_t segment_length, AttentionHeadGeometry geometry, Tensor& out,
                      const ExecutionView& exec, AttentionMathOptions opts = {},
                      bool causal = false);

// ============================================================================
// 2. Causal Paged-KV GQA (Full Causal + Paged Causal SWA + CP/DCP + Fused/Read-Only)
//    L1 Graph-Invariant Persistent Contract: kernel topology, grid/block, and workspace layout are
//    100% independent of live context length L (1 .. 1M+).
// ============================================================================
// sm_count == 0 defaults to the active target's ChipHardwareProfile::sm_count.
[[nodiscard]] std::size_t
causal_paged_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                const AttentionKvFormat& kv_format,
                                                std::int32_t batch_size, std::int32_t min_tokens,
                                                std::int32_t max_tokens,
                                                std::int32_t sm_count = 0);

[[nodiscard]] std::size_t
causal_paged_attention_ragged_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                       const AttentionKvFormat& kv_format,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens,
                                                       std::int32_t min_segments,
                                                       std::int32_t max_segments,
                                                       std::int32_t sm_count = 0);

// Batched form (Decode / Speculative Verify / Single-Sequence Prefill):
// - q, out: contiguous BF16 [D, Hq, W, B]
// - k, v:   contiguous BF16 [D, Hkv, W, B] for fused append+attend, OR both empty for read-only
// - positions: Device I32 [W, B]; table_rows: Device I32 [B]; valid_columns: optional Device I32 [B]
// - track: L3 PagedKvTrackView (single source of truth for quant, 4B PageOffset256 / HostDirect,
//          block_tokens, sliding_window_blocks, cp_rank, cp_size)
// - opts.sliding_window > 0 enables Paged Causal SWA (0 <= p_i - p_j < W)
// - Inert tail columns i >= valid_columns[b] produce exact BF16 zero (and -inf in lse_out if set).
void causal_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, AttentionHeadGeometry geometry,
                            const PagedKvTrackView& track, std::uint32_t layer_idx,
                            WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                            AttentionMathOptions opts = {});

// Compact Ragged continuous-batching form (mixed chunked prefill + verify + decode):
// - q, out: contiguous BF16 [D, Hq, N]; k, v: BF16 [D, Hkv, N] or both empty for read-only
// - batch: compact L3 RaggedBatchView (cu_seqlens[num_seqs] == N, zero inert tail columns, exact max_seqlen > 0)
// - Partial/boundary KV pages and scales are masked/zero-filled so unwritten KV slots never contaminate outputs.
void causal_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            const RaggedBatchView& batch, AttentionHeadGeometry geometry,
                            const PagedKvTrackView& track, std::uint32_t layer_idx,
                            WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                            AttentionMathOptions opts = {});

// ============================================================================
// 3. Read-Only Paged Context + Temporary Query Block Attention (DFlash2 / DSpark Draft)
//    L1 Graph-Invariant Persistent Contract: 100% invariant to live context_lengths[b].
// ============================================================================
[[nodiscard]] std::size_t
context_query_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                 std::int32_t batch_size, std::int32_t min_tokens,
                                                 std::int32_t max_tokens,
                                                 std::int32_t sm_count = 0);

// Every live query i < V = valid_columns[b] attends read-only context [0, L = context_lengths[b])
// plus temporary query_k/query_v [0, V) (or [0, i] if causal=true). Context is never mutated.
// q, out: BF16 [D, Hq, T, B]; query_k, query_v: BF16 [D, Hkv, T, B];
// context_lengths, valid_columns, table_rows: Device I32 [B].
void context_query_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                             const Tensor& context_lengths, const Tensor& valid_columns,
                             const Tensor& table_rows, AttentionHeadGeometry geometry,
                             const PagedKvTrackView& context, std::uint32_t layer_idx,
                             WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                             AttentionMathOptions opts = {}, bool causal = false);


// ============================================================================
// 4. Online Log-Sum-Exp Merge across kv_cp = pcp * dcp Attention Ranks
// ============================================================================
// Merges rank-major gathered partial attention outputs and natural-log LSE values:
// - partial_outs: contiguous Device BF16 [D, Hq, T, R]
// - partial_lses: contiguous Device FP32 [Hq, T, R] (-inf for ranks with zero attended keys)
// - out:          contiguous Device BF16 [D, Hq, T] (or [D, Hq, W, B] with W*B == T)
// - output_gate:  optional Device BF16 [D, Hq, T] fused in-register as out *= sigmoid(output_gate)
// - lse_out:      optional Device FP32 [Hq, T] merged natural-log LSE (-inf if all ranks empty)
void attention_lse_merge(const Tensor& partial_outs, const Tensor& partial_lses, Tensor& out,
                         const ExecutionView& exec, const Tensor* output_gate = nullptr,
                         Tensor* lse_out = nullptr);

enum class AttentionCpSplitAxis : std::uint8_t {
    Heads  = 0, // DCP: split Hq_in = local_heads * peers along head dim (peer r gets heads [r*Hq, (r+1)*Hq))
    Tokens = 1, // PCP: split T_in  = local_tokens * peers along token dim (peer r gets tokens [r*T, (r+1)*T))
};

struct AttentionCpPackedLayout {
    std::size_t o_bytes_per_peer   = 0; // head_dim * local_heads * local_tokens * sizeof(BF16)
    std::size_t lse_offset_bytes   = 0; // align_up<16>(o_bytes_per_peer)
    std::size_t lse_bytes_per_peer = 0; // local_heads * local_tokens * sizeof(FP32)
    std::size_t peer_stride_bytes  = 0; // align_up<16>(lse_offset_bytes + lse_bytes_per_peer)
    std::size_t total_bytes        = 0; // peer_stride_bytes * peers
};

[[nodiscard]] constexpr AttentionCpPackedLayout
plan_attention_cp_packed_layout(std::int32_t head_dim, std::int32_t local_heads,
                                std::int32_t local_tokens, std::int32_t peers) noexcept {
    if (head_dim <= 0 || local_heads <= 0 || local_tokens < 0 || peers <= 0) {
        return {};
    }
    constexpr auto align16 = [](std::size_t n) constexpr noexcept -> std::size_t {
        return (n + 15U) & ~std::size_t{15U};
    };
    const std::size_t o_bytes = static_cast<std::size_t>(head_dim) *
                                static_cast<std::size_t>(local_heads) *
                                static_cast<std::size_t>(local_tokens) * 2U;
    const std::size_t lse_off = align16(o_bytes);
    const std::size_t lse_bytes =
        static_cast<std::size_t>(local_heads) * static_cast<std::size_t>(local_tokens) * 4U;
    const std::size_t stride = align16(lse_off + lse_bytes);
    return AttentionCpPackedLayout{
        .o_bytes_per_peer   = o_bytes,
        .lse_offset_bytes   = lse_off,
        .lse_bytes_per_peer = lse_bytes,
        .peer_stride_bytes  = stride,
        .total_bytes        = stride * static_cast<std::size_t>(peers),
    };
}

// Zero-workspace pack of partial_out (BF16) and partial_lse (FP32) into contiguous Device U8
// packed_send [total_bytes] arranged as `peers` contiguous 16B-aligned peer slots for a SINGLE
// AllToAll (or peers == 1 for a SINGLE AllGather across R peers into R * peer_stride_bytes).
// - Heads:  partial_out [D, local_heads*peers, T] (or [D, local_heads*peers, W, B] with W*B==T),
//           partial_lse [local_heads*peers, T]    (or [local_heads*peers, W, B]).
// - Tokens: partial_out [D, local_heads, local_tokens*peers],
//           partial_lse [local_heads, local_tokens*peers].
// All 16B alignment padding bytes are explicitly zero-filled.
void attention_cp_pack_o_lse(const Tensor& partial_out, const Tensor& partial_lse,
                             AttentionCpSplitAxis split_axis, std::int32_t peers,
                             Tensor& packed_send, const ExecutionView& exec);

// Zero-workspace, zero-copy direct LSE merge reading packed_recv (Device U8 [total_bytes])
// produced by AllToAll or AllGather of packed slots.
// - out:         contiguous Device BF16 [D, local_heads, local_tokens] or [D, local_heads, W, B]
// - output_gate: optional Device BF16 [D, local_heads, local_tokens] (or [D, local_heads, W, B])
// - lse_out:     optional Device FP32 [local_heads, local_tokens] (or [local_heads, W, B])
void attention_lse_merge_packed(const Tensor& packed_recv, std::int32_t peers, Tensor& out,
                                const ExecutionView& exec, const Tensor* output_gate = nullptr,
                                Tensor* lse_out = nullptr);

} // namespace ninfer::ops
