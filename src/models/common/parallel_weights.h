#pragma once

#include "models/common/moe/weights.h"
#include "models/common/parallel.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models {

// Strict classification for every WeightId on a rank. Every parameter in a model's definition
// must appear in exactly one ownership class; silent default loading of unclaimed parameters is
// forbidden so PP stages and non-owning ranks never accidentally materialize remote weights.
enum class WeightOwnership : std::uint8_t { Whole = 0, Sliced = 1, Expert = 2, Omitted = 3 };

struct LocalWeightBinding {
    artifact::Shape shape;

    struct Part {
        std::size_t request;
        std::uint64_t begin, end;
    };

    std::vector<Part> parts;
};

struct ExpertSelection {
    struct Packed {
        std::size_t gate_up, down;
        std::vector<std::uint32_t> logical_ids;
    };

    struct Entry {
        std::uint32_t expert;
        std::size_t gate_up, down;
    };

    std::vector<Entry> entries;
    std::optional<Packed> packed;
};

struct CalibrationSelection {
    std::size_t parameter, use, request;
};

struct SelectedWeights {
    std::vector<artifact::TensorRequest> requests;
    std::vector<LocalWeightBinding> bindings;
    std::vector<WeightOwnership> ownership;
    std::vector<ExpertSelection> experts;
    std::vector<moe::ExpertDescription> expert_descriptions;
    std::vector<CalibrationSelection> calibrations;
};

struct ExpertWeightPartition {
    moe::BankDescription bank;
    std::array<WeightId, 3> parameters;
    ExpertPartition partition;
};

// Complete, explicit partition of all parameter WeightIds in [0, parameter_count):
//  - `whole`:      loaded intact (replicated on this rank)
//  - `assemblies`: sliced/packed onto this rank (claimed via ParameterAssembly::bindings)
//  - `experts`:    expert-partitioned onto this rank (claimed via ExpertWeightPartition::parameters)
//  - `omitted`:    explicitly NOT materialized on this rank (zero disk read, zero VRAM, zero calib)
struct WeightSelectionPlan {
    std::vector<WeightId> whole;
    std::vector<ParameterAssembly> assemblies;
    std::vector<ExpertWeightPartition> experts;
    std::vector<WeightId> omitted;
};

// Helper for stage/rank plans that explicitly declare `assemblies`, `experts`, and `omitted`,
// classifying every remaining WeightId in [0, parameter_count) as `whole`. Still rejects duplicates
// and out-of-range WeightIds immediately.
[[nodiscard]] WeightSelectionPlan
make_default_whole_plan(std::size_t parameter_count, std::vector<ParameterAssembly> assemblies,
                        std::vector<ExpertWeightPartition> experts,
                        std::vector<WeightId> omitted = {});

// Parameters and Uses retain their WeightId order. Every parameter in `references` must be
// classified exactly once by `plan`; omitted parameters generate zero storage or calibration
// requests.
[[nodiscard]] SelectedWeights select_weights(const artifact::Reader&,
                                             std::span<const artifact::ParameterReference>,
                                             std::span<const BoundWeight>,
                                             const WeightSelectionPlan&, Device);

[[nodiscard]] std::vector<BoundWeight> bind_selected_weights(std::span<const BoundWeight>,
                                                             const SelectedWeights&,
                                                             std::span<const artifact::StorageId>,
                                                             std::span<const WeightParent>);

[[nodiscard]] std::vector<moe::ResidentExpertBank>
bind_selected_experts(const SelectedWeights&, std::span<const artifact::StorageId>,
                      std::span<const WeightParent>, Device);

} // namespace ninfer::models
