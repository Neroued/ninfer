#pragma once

#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::model {

enum class ShardingKind : std::uint8_t {
    Replicated,
    RowSharded,
    ColSharded,
    FusedRowSharded,
    GqaHeadReplicated,
    MixedSegmentSharded,
    ExpertSharded,
    StageOwned,
    CustomAssembly,
};

enum class StageRole : std::uint8_t {
    Layer,
    Embedding,
    LmHead,
    TiedEmbeddingLmHead,
    Draft,
    Vision,
};

enum class WeightOwnership : std::uint8_t {
    Whole,
    Sliced,
    Expert,
    Omitted,
};

struct SliceRange {
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;

    [[nodiscard]] constexpr std::uint64_t size() const noexcept {
        return end >= begin ? end - begin : 0;
    }

    friend constexpr bool operator==(SliceRange, SliceRange) noexcept = default;
};

struct SegmentSpec {
    std::uint64_t extent          = 0;
    ShardingKind kind             = ShardingKind::RowSharded;
    ParallelAxis parallel_axis    = ParallelAxis::Tp;
    std::uint32_t global_kv_heads = 0; // Required when kind == GqaHeadReplicated
    std::uint64_t align_multiple  = 1;
};

struct RankWeightAssignment {
    std::uint32_t param_id = 0;
    std::string name;
    WeightOwnership ownership = WeightOwnership::Whole;
    std::vector<std::uint64_t> local_shape;
    std::uint32_t slice_axis = 0;
    std::vector<SliceRange> axis_slices;
    // Secondary axis slices for 2D sharding (e.g., EP x TP experts).
    std::optional<std::uint32_t> inner_slice_axis{};
    std::vector<SliceRange> inner_axis_slices;
    std::vector<std::uint32_t> expert_ids;
    std::optional<QType> qtype{};
    std::uint32_t quant_group_size = 0;
    std::vector<SliceRange> scale_slices;
    WeightUsage usage                 = WeightUsage::DirectTensor;
    std::uint32_t row_slice_alignment = 0;

    friend bool operator==(const RankWeightAssignment&, const RankWeightAssignment&) = default;
};

struct WeightParamSpec;

using CustomShardingFn =
    std::function<RankWeightAssignment(const WeightParamSpec&, const ExecutionTopology&, RankId)>;

struct ShardingRule {
    ShardingKind kind = ShardingKind::Replicated;
    ParallelAxis axis = ParallelAxis::Tp;
    // For StageOwned: inner rule applied when this rank owns the stage.
    ShardingKind inner_kind = ShardingKind::Replicated;
    StageRole stage_role    = StageRole::Layer;
    std::uint32_t layer_idx = 0;
    // For FusedRowSharded: sizes along axis 0 of each concatenated projection (e.g. Q, K, V).
    std::vector<std::uint64_t> fused_segments{};
    // For GqaHeadReplicated: total global KV heads along slice_dim (default axis 0).
    std::uint32_t global_kv_heads = 0;
    std::uint32_t slice_dim       = 0;
    // For MixedSegmentSharded: per-segment rules concatenated along slice_dim (0 or 1).
    std::vector<SegmentSpec> mixed_segments{};
    // For ExpertSharded: total experts and optional EPLB placement (expert -> 1..N ep_ranks).
    std::uint32_t num_experts = 0;
    std::vector<std::vector<std::uint32_t>> expert_replicas{};
    // For 2D EP x TP expert sharding (applied to expert tensor dims [1..], e.g. Row/Col/FusedRow).
    ShardingKind expert_inner_kind = ShardingKind::Replicated;
    ParallelAxis expert_inner_axis = ParallelAxis::Tp;
    // Alignment requirement for per-rank slices (1 = none); allow_uneven_tail permits remainder.
    std::uint64_t align_multiple = 1;
    bool allow_uneven_tail       = false;
    // Quantization lockstep alignment (if > 0, enforces lcm(align_multiple, quant_group_size)).
    std::optional<QType> qtype{};
    std::uint32_t quant_group_size = 0;
    // For CustomAssembly.
    CustomShardingFn custom{};
};

struct WeightParamSpec {
    std::uint32_t param_id = 0;
    std::string name;
    std::vector<std::uint64_t> global_shape;
    ShardingRule rule;
    WeightUsage usage                 = WeightUsage::DirectTensor;
    std::uint32_t row_slice_alignment = 0;
};

struct RankWeightPlan {
    RankId rank = 0;
    std::vector<RankWeightAssignment> assignments;
    std::uint32_t whole_count   = 0;
    std::uint32_t sliced_count  = 0;
    std::uint32_t expert_count  = 0;
    std::uint32_t omitted_count = 0;
};

// Plans weight ownership for one rank with strict exact-once parameter coverage.
[[nodiscard]] RankWeightPlan plan_rank_weights(std::span<const WeightParamSpec> params,
                                               const ExecutionTopology& topology, RankId rank);

} // namespace ninfer::model
