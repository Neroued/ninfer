#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// Three orthogonal visibility modes for read-only cyclic StateImage sliding-window attention.
enum class CyclicWindowMode : std::uint8_t {
    Symmetric, // |p_j - p_i| < window (non-causal over ring + all V temporary query columns)
    Causal,    // 0 <= p_i - p_j < window (causal over ring + temporary query columns [0..i])
    BlockWide, // committed [max(0, L - window), L) + all V temporary query columns [0..V)
};

// Zero-copy binding to one layer's cyclic K/V ring packed inside L3 StateImageBatchView.
// Storage dtypes come strictly from k_field.dtype (BF16) and v_field.dtype (FP16 or BF16).
struct CyclicKvRingView {
    StateImageBatchView state{};
    StateFieldSlice k_field{};          // [D, padded_capacity, Hkv] BF16
    StateFieldSlice v_field{};          // [D, padded_capacity, Hkv] FP16 or BF16
    std::uint32_t layer_idx       = 0;
    std::uint32_t capacity        = 0;  // Effective logical ring capacity (typically == window)
    std::uint32_t padded_capacity = 0;  // Physical stride inside StateImage (>= capacity)
};

// Type-safe query position anchor:
//   - CyclicWindowMode::Symmetric / Causal require from_positions(Device I32 [T, B])
//   - CyclicWindowMode::BlockWide requires from_context_lengths(Device I32 [B])
struct CyclicWindowAnchor {
    enum class Kind : std::uint8_t { Positions, ContextLengths };
    Kind kind = Kind::Positions;
    Tensor data;

    [[nodiscard]] static CyclicWindowAnchor from_positions(Tensor positions) noexcept {
        return {Kind::Positions, std::move(positions)};
    }

    [[nodiscard]] static CyclicWindowAnchor from_context_lengths(Tensor context_lengths) noexcept {
        return {Kind::ContextLengths, std::move(context_lengths)};
    }
};

// L1 Graph-Invariant Persistent Contract: workspace & launch topology depend only on static shape.
[[nodiscard]] std::size_t
cyclic_sliding_window_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                         std::uint32_t window,
                                                         CyclicWindowMode mode,
                                                         std::int32_t batch_size,
                                                         std::int32_t min_tokens,
                                                         std::int32_t max_tokens,
                                                         std::int32_t sm_count = 0);

// q, out: contiguous BF16 [D, Hq, T, B]; query_k, query_v: contiguous BF16 [D, Hkv, T, B];
// valid_columns: contiguous Device I32 [B].
// Tail columns i >= valid_columns[b] output exact BF16 0.0; empty rows (V == 0) skip reading
// anchor, Q/K/V, and StateImage offsets. Context is strictly read-only.
void cyclic_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const CyclicWindowAnchor& anchor, const Tensor& valid_columns,
                                     AttentionHeadGeometry geometry, std::uint32_t window,
                                     CyclicWindowMode mode, const CyclicKvRingView& context,
                                     WorkspaceArena& workspace, Tensor& out,
                                     const ExecutionView& exec, AttentionMathOptions opts = {});

} // namespace ninfer::ops
