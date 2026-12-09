#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

namespace common {
struct LinearReplayRecordAccess;
} // namespace common

// Logical linear-attention head geometry.
// Physical recurrent state layout is contiguous [key_dim, value_dim, value_heads]:
//   element(h, dv, dk) = ((h * value_dim) + dv) * key_dim + dk.
// For each value head h in [0, value_heads), its shared Q/K head is h / (value_heads / qk_heads).
struct LinearAttentionGeometry {
    std::int32_t key_dim     = 128;
    std::int32_t value_dim   = 128;
    std::int32_t qk_heads    = 0;
    std::int32_t value_heads = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return key_dim > 0 && value_dim > 0 && qk_heads > 0 && value_heads >= qk_heads &&
               (value_heads % qk_heads) == 0;
    }

    [[nodiscard]] constexpr std::int32_t group_size() const noexcept {
        return qk_heads > 0 ? (value_heads / qk_heads) : 0;
    }

    friend constexpr bool operator==(LinearAttentionGeometry,
                                     LinearAttentionGeometry) noexcept = default;
};

// Zero-copy binding to one layer's linear-attention state field inside L3 StateImageBatchView.
// Storage dtype is taken strictly from field.dtype (BF16 for conv; FP32 or BF16 for recurrent).
// Supports:
//   - src_offsets[s] == dst_offsets[s]: in-place state update
//   - src_offsets[s] != dst_offsets[s]: zero-copy CoW / Overlap=1 step redirect
//   - src_offsets[s] == context::kInvalidByteOffset: zero-initialized source state (no read)
struct LinearStateView {
    StateImageBatchView state{};
    StateFieldSlice field{};
    std::uint32_t layer_idx = 0;
};

// Zero-copy binding to all layers of conv + recurrent state inside L3 StateImageBatchView
// for single-launch ReplaySSM all-layer folding.
// When conv_channels == 0 in the replay spec, conv_field may be left default-empty.
struct LinearStateAllLayersView {
    StateImageBatchView state{};
    StateFieldSlice conv_field{};
    StateFieldSlice recurrent_field{};
};

// Discriminates ReplaySSM transition record plane geometry (scalar alpha vs per-key-dim alpha).
enum class LinearReplayKind : std::uint8_t {
    Gdn = 0, // alpha plane: FP32 [value_heads, width, layers * capacity]
    Kda = 1, // alpha plane: FP32 [key_dim, value_heads, width, layers * capacity]
};

struct LinearReplayRecordSpec {
    LinearReplayKind kind        = LinearReplayKind::Gdn;
    std::int32_t layers          = 0;
    std::int32_t record_capacity = 0;
    std::int32_t width           = 0;
    std::int32_t conv_channels   = 0; // 0 => recurrent-only replay records (no conv plane)
    LinearAttentionGeometry geometry{};
    bool normalize_qk            = true;
};

// Startup-planned non-owning byte layout for ReplaySSM transition records.
// Callers allocate `total_bytes` (256-byte aligned) in ExecutionArena / FixedAuxPool and bind
// with bind_linear_replay_records(). `with_width(w)` compacts w in [1, spec.width] onto the
// same backing without reallocation.
class LinearReplayRecordLayout {
public:
    LinearReplayRecordSpec spec{};
    TensorRegion conv{}; // BF16 [conv_channels, width, layers * record_capacity] (empty if 0)
    std::size_t total_bytes = 0;

    [[nodiscard]] LinearReplayRecordLayout with_width(std::int32_t new_width) const;

private:
    TensorRegion key_{};
    TensorRegion delta_{};
    TensorRegion alpha_{};

    friend struct common::LinearReplayRecordAccess;
    friend LinearReplayRecordLayout plan_linear_replay_records(const LinearReplayRecordSpec& spec);
};

// Opaque non-owning view of one layer's ReplaySSM recurrence transition planes.
class LinearRecurrenceRecordView {
public:
    LinearRecurrenceRecordView() noexcept = default;

    [[nodiscard]] LinearReplayKind kind() const noexcept { return kind_; }
    [[nodiscard]] bool normalize_qk() const noexcept { return normalize_qk_; }
    [[nodiscard]] bool empty() const noexcept { return key_.data == nullptr; }

private:
    LinearReplayKind kind_ = LinearReplayKind::Gdn;
    bool normalize_qk_     = true;
    Tensor key_{};
    Tensor delta_{};
    Tensor alpha_{};

    LinearRecurrenceRecordView(LinearReplayKind kind, bool normalize_qk, Tensor key, Tensor delta,
                               Tensor alpha)
        : kind_(kind), normalize_qk_(normalize_qk), key_(key), delta_(delta), alpha_(alpha) {}

    friend class LinearReplayRecordView;
    friend struct common::LinearReplayRecordAccess;
};

struct LinearReplayLayerView {
    Tensor conv{}; // BF16 [conv_channels, width, active_rows] (empty if conv_channels == 0)
    LinearRecurrenceRecordView recurrence{};
};

// Bound non-owning all-layer ReplaySSM transition records.
// Outer index across every plane is `layer * record_capacity + row`.
class LinearReplayRecordView {
public:
    LinearReplayRecordSpec spec{};
    Tensor conv{}; // BF16 [conv_channels, width, layers * record_capacity] (empty if 0)

    LinearReplayRecordView() noexcept = default;

    [[nodiscard]] LinearReplayLayerView layer(std::int32_t layer_idx,
                                              std::int32_t active_rows) const;

private:
    LinearRecurrenceRecordView recurrence_{};

    friend struct common::LinearReplayRecordAccess;
    friend LinearReplayRecordView bind_linear_replay_records(MemorySpan backing,
                                                             const LinearReplayRecordLayout& layout);
};

// Host row descriptor for ReplaySSM fold convenience overload.
struct LinearReplayFoldRow {
    std::int64_t source_offset      = -1; // context::kInvalidByteOffset => zero initial state
    std::int64_t destination_offset = -1;
    std::int32_t commit_columns     = 0;  // 0 => strict no-op
};

[[nodiscard]] LinearReplayRecordLayout
plan_linear_replay_records(const LinearReplayRecordSpec& spec);

[[nodiscard]] LinearReplayRecordView
bind_linear_replay_records(MemorySpan backing, const LinearReplayRecordLayout& layout);

} // namespace ninfer::ops
