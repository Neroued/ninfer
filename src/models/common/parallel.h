#pragma once

#include "models/common/weights.h"
#include "artifact/binder.h"
#include "artifact/encoded_slice.h"

#include <span>

namespace ninfer::models {

struct IndexRange {
    std::uint32_t begin = 0, size = 0;
    friend bool operator==(IndexRange, IndexRange) = default;
};

// Global expert IDs; intermediate selects matching gate/up rows and down columns.
struct ExpertPartition {
    std::vector<std::uint32_t> ids;
    IndexRange intermediate;
    friend bool operator==(const ExpertPartition&, const ExpertPartition&) = default;
};

// Decoupled expert placement entry: maps one logical expert (and its intermediate slice) to one
// or more physical EP ranks. Enables uniform partitioning today and hot-expert replication /
// asymmetric EPLB placement without altering model math or weight selection contracts.
struct ExpertPlacementEntry {
    std::uint32_t logical_expert = 0;
    IndexRange intermediate;
    std::vector<std::uint32_t> ep_ranks;
    friend bool operator==(const ExpertPlacementEntry&, const ExpertPlacementEntry&) = default;
};

struct ExpertPlacementTable {
    std::uint32_t expert_count      = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t ep_size           = 0;
    std::vector<ExpertPlacementEntry> entries;
    friend bool operator==(const ExpertPlacementTable&, const ExpertPlacementTable&) = default;
};

[[nodiscard]] IndexRange partition_range(std::uint32_t total, std::uint32_t parts,
                                         std::uint32_t rank);

// Partitions [0, total) across `parts` ranks such that every rank's `begin` is aligned to
// `alignment`, rank sizes differ by at most one alignment block, and all ranges are non-empty,
// contiguous, and cover [0, total) exactly.
[[nodiscard]] IndexRange partition_aligned_range(std::uint32_t total, std::uint32_t parts,
                                                 std::uint32_t rank,
                                                 std::uint32_t alignment = 128);

[[nodiscard]] IndexRange partition_vocabulary_range(std::uint32_t vocabulary,
                                                    std::uint32_t tp_size, std::uint32_t tp_rank,
                                                    std::uint32_t alignment = 128);

void validate_vocabulary_partition(std::uint32_t vocabulary, std::span<const IndexRange> ranges,
                                   std::uint32_t alignment = 128);

// Partitions [0, total_layers) across `pp_size` pipeline stages. When `explicit_counts` is
// non-empty, it must have `pp_size` positive entries summing to `total_layers`.
[[nodiscard]] IndexRange
partition_pipeline_layers(std::uint32_t total_layers, std::uint32_t pp_size, std::uint32_t pp_stage,
                          std::span<const std::uint32_t> explicit_counts = {});

[[nodiscard]] ExpertPlacementTable
make_uniform_expert_placement(std::uint32_t expert_count, std::uint32_t intermediate_size,
                              std::uint32_t ep_size, std::uint32_t tp_expert_parts = 1,
                              std::uint32_t tp_expert_rank = 0);

void validate_expert_placement(const ExpertPlacementTable&);

[[nodiscard]] ExpertPartition expert_partition_for_rank(const ExpertPlacementTable&,
                                                        std::uint32_t ep_rank);

// Matrix coordinates use the parameter's logical Binding, independent of its source parents.
struct ParameterSlice {
    WeightId parameter;
    std::uint64_t row = 0, column = 0, rows = 0, columns = 0;
    std::uint64_t destination_row = 0, destination_column = 0;
};

struct ParameterAssembly {
    std::vector<std::uint64_t> shape;
    std::vector<ParameterSlice> slices;

    struct Binding {
        WeightId parameter;
        std::vector<std::uint64_t> shape;
        std::uint64_t begin = 0, end = 0;
    };

    std::vector<Binding> bindings;
};

void append_parameter_slice(std::vector<artifact::MatrixSlice>&, const artifact::Reader&,
                            const artifact::ParameterReference&, const ParameterSlice&);

} // namespace ninfer::models
