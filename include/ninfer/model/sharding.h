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
    ExpertSharded,
    StageOwned,
    CustomAssembly,
};

enum class StageRole : std::uint8_t {
    Layer,
    Embedding,
    LmHead,
    Draft,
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

struct RankWeightAssignment {
    std::uint32_t param_id = 0;
    std::string name;
    WeightOwnership ownership = WeightOwnership::Whole;
    std::vector<std::uint64_t> local_shape;
    std::uint32_t slice_axis = 0;
    std::vector<SliceRange> axis_slices;
    std::vector<std::uint32_t> expert_ids;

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
    // For ExpertSharded: total experts and optional explicit expert -> ep_rank placement (EPLB).
    std::uint32_t num_experts = 0;
    std::vector<std::uint32_t> expert_placement{};
    // Alignment requirement for per-rank slices (1 = none); allow_uneven_tail permits remainder.
    std::uint64_t align_multiple = 1;
    bool allow_uneven_tail       = false;
    // For CustomAssembly.
    CustomShardingFn custom{};
};

struct WeightParamSpec {
    std::uint32_t param_id = 0;
    std::string name;
    std::vector<std::uint64_t> global_shape;
    ShardingRule rule;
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
