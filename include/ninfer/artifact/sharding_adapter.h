#pragma once

#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/encoded_slice.h"
#include "ninfer/artifact/placement.h"
#include "ninfer/model/sharding.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::artifact {

// Compiles one Stage I RankWeightAssignment into an EncodedTensor selection.
// Returns std::nullopt when assignment.ownership == WeightOwnership::Omitted (zero I/O, zero memory).
[[nodiscard]] std::optional<EncodedTensor>
compile_rank_assignment(const Reader& reader, const ParameterReference& parameter,
                        const model::RankWeightAssignment& assignment);

struct RankTensorPlan {
    std::vector<TensorRequest> requests;
    // Indexed by assignment index in RankWeightPlan::assignments; nullopt for Omitted.
    std::vector<std::optional<std::size_t>> assignment_request_index;
    std::size_t omitted_count = 0;
};

// Compiles a complete RankWeightPlan into deduplicable TensorRequests ready for plan_materialization().
// Omitted parameters are skipped cleanly with zero disk reads and zero backing allocation.
// Concatenates sibling bindings in order, coalescing adjacent ranges on the same physical object.
[[nodiscard]] Binding concat_bindings(const Reader& reader,
                                      std::span<const std::string_view> names);

using CompositeBindingMap = std::unordered_map<std::string, Binding>;

[[nodiscard]] RankTensorPlan
build_rank_tensor_requests(const Reader& reader, const model::RankWeightPlan& rank_plan,
                           MemoryKind target_memory_kind, std::int32_t device_id = -1,
                           HostAccess host_access                        = HostAccess::CpuOnly,
                           const CompositeBindingMap* composite_bindings = nullptr,
                           const std::unordered_map<std::string, Shape>* logical_shapes = nullptr,
                           std::uint32_t extra_expert_slots                             = 0);

} // namespace ninfer::artifact
