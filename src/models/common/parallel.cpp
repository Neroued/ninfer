#include "models/common/parallel.h"
#include "artifact/reader.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models {
IndexRange partition_range(std::uint32_t total, std::uint32_t parts, std::uint32_t rank) {
    if (!total || !parts || rank >= parts || total % parts)
        throw std::invalid_argument("parallel partition requires equal, nonempty ranges");
    return {rank * (total / parts), total / parts};
}

IndexRange partition_aligned_range(std::uint32_t total, std::uint32_t parts, std::uint32_t rank,
                                   std::uint32_t alignment) {
    if (!total || !parts || rank >= parts || !alignment)
        throw std::invalid_argument("aligned partition requires positive total, parts, alignment");
    if (parts == 1) return {0, total};
    const std::uint64_t blocks = (std::uint64_t(total) + alignment - 1) / alignment;
    if (blocks < parts)
        throw std::invalid_argument("aligned partition has fewer alignment blocks than parts");
    const std::uint64_t base        = blocks / parts;
    const std::uint64_t extra       = blocks % parts;
    const std::uint64_t begin_block = rank * base + std::min<std::uint64_t>(rank, extra);
    const std::uint64_t end_block =
        (std::uint64_t(rank) + 1) * base + std::min<std::uint64_t>(std::uint64_t(rank) + 1, extra);
    const std::uint64_t begin = begin_block * alignment;
    const std::uint64_t end   = std::min<std::uint64_t>(end_block * alignment, total);
    if (begin >= end)
        throw std::invalid_argument("aligned partition produced an empty rank slice");
    return {static_cast<std::uint32_t>(begin), static_cast<std::uint32_t>(end - begin)};
}

IndexRange partition_vocabulary_range(std::uint32_t vocabulary, std::uint32_t tp_size,
                                      std::uint32_t tp_rank, std::uint32_t alignment) {
    return partition_aligned_range(vocabulary, tp_size, tp_rank, alignment);
}

void validate_vocabulary_partition(std::uint32_t vocabulary, std::span<const IndexRange> ranges,
                                   std::uint32_t alignment) {
    if (!vocabulary || ranges.empty() || !alignment)
        throw std::invalid_argument("vocabulary partition requires nonempty vocabulary and ranges");
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& r = ranges[i];
        if (!r.size) throw std::invalid_argument("vocabulary partition has an empty rank shard");
        if (r.begin != cursor)
            throw std::invalid_argument("vocabulary partition is non-contiguous");
        if (ranges.size() > 1 && r.begin % alignment != 0)
            throw std::invalid_argument("vocabulary partition shard begin is not aligned");
        if (ranges.size() > 1 && i + 1 < ranges.size() && r.size % alignment != 0)
            throw std::invalid_argument("non-final vocabulary shard size is not aligned");
        cursor += r.size;
    }
    if (cursor != vocabulary)
        throw std::invalid_argument("vocabulary partition does not cover full vocabulary");
}

IndexRange partition_pipeline_layers(std::uint32_t total_layers, std::uint32_t pp_size,
                                     std::uint32_t pp_stage,
                                     std::span<const std::uint32_t> explicit_counts) {
    if (!total_layers || !pp_size || pp_stage >= pp_size)
        throw std::invalid_argument("invalid pipeline layer partition arguments");
    if (!explicit_counts.empty()) {
        if (explicit_counts.size() != pp_size)
            throw std::invalid_argument("explicit pipeline stage counts differ from pp_size");
        std::uint64_t begin = 0, total = 0;
        for (std::uint32_t s = 0; s < pp_size; ++s) {
            if (!explicit_counts[s])
                throw std::invalid_argument("explicit pipeline stage count must be positive");
            if (s < pp_stage) begin += explicit_counts[s];
            total += explicit_counts[s];
        }
        if (total != total_layers)
            throw std::invalid_argument("explicit pipeline stage counts do not sum to total layers");
        return {static_cast<std::uint32_t>(begin), explicit_counts[pp_stage]};
    }
    if (total_layers < pp_size)
        throw std::invalid_argument("pipeline stages exceed total layer count");
    const std::uint32_t base  = total_layers / pp_size;
    const std::uint32_t extra = total_layers % pp_size;
    const std::uint32_t begin = pp_stage * base + std::min(pp_stage, extra);
    const std::uint32_t count = base + (pp_stage < extra ? 1U : 0U);
    return {begin, count};
}

ExpertPlacementTable make_uniform_expert_placement(std::uint32_t expert_count,
                                                   std::uint32_t intermediate_size,
                                                   std::uint32_t ep_size,
                                                   std::uint32_t tp_expert_parts,
                                                   std::uint32_t tp_expert_rank) {
    if (!expert_count || !intermediate_size || !ep_size || expert_count % ep_size != 0)
        throw std::invalid_argument("uniform expert placement requires ep_size dividing experts");
    const auto intermediate = partition_range(intermediate_size, tp_expert_parts, tp_expert_rank);
    ExpertPlacementTable table{expert_count, intermediate_size, ep_size, {}};
    table.entries.reserve(expert_count);
    const std::uint32_t per_rank = expert_count / ep_size;
    for (std::uint32_t expert = 0; expert < expert_count; ++expert) {
        const std::uint32_t owner = expert / per_rank;
        table.entries.push_back({expert, intermediate, {owner}});
    }
    return table;
}

void validate_expert_placement(const ExpertPlacementTable& table) {
    if (!table.expert_count || !table.intermediate_size || !table.ep_size)
        throw std::invalid_argument("expert placement table requires positive dimensions");
    if (table.entries.size() != table.expert_count)
        throw std::invalid_argument("expert placement table must describe every logical expert");
    std::vector<bool> covered(table.expert_count, false);
    for (const auto& entry : table.entries) {
        if (entry.logical_expert >= table.expert_count)
            throw std::invalid_argument("expert placement logical expert ID out of range");
        if (covered[entry.logical_expert])
            throw std::invalid_argument("duplicate logical expert in placement table");
        covered[entry.logical_expert] = true;
        if (!entry.intermediate.size || entry.intermediate.begin > table.intermediate_size ||
            entry.intermediate.size > table.intermediate_size - entry.intermediate.begin)
            throw std::invalid_argument("expert placement intermediate slice out of bounds");
        if (entry.ep_ranks.empty())
            throw std::invalid_argument("expert placement entry has no owning EP rank");
        std::vector<bool> seen_rank(table.ep_size, false);
        for (const auto rank : entry.ep_ranks) {
            if (rank >= table.ep_size || seen_rank[rank])
                throw std::invalid_argument("expert placement has invalid or duplicate EP rank");
            seen_rank[rank] = true;
        }
    }
}

ExpertPartition expert_partition_for_rank(const ExpertPlacementTable& table,
                                          std::uint32_t ep_rank) {
    validate_expert_placement(table);
    if (ep_rank >= table.ep_size)
        throw std::invalid_argument("EP rank exceeds expert placement table ep_size");
    ExpertPartition out;
    bool has_intermediate = false;
    for (const auto& entry : table.entries) {
        if (std::find(entry.ep_ranks.begin(), entry.ep_ranks.end(), ep_rank) ==
            entry.ep_ranks.end())
            continue;
        if (!has_intermediate) {
            out.intermediate = entry.intermediate;
            has_intermediate = true;
        } else if (out.intermediate != entry.intermediate) {
            throw std::invalid_argument(
                "rank expert partition requires uniform intermediate slice across local experts");
        }
        out.ids.push_back(entry.logical_expert);
    }
    std::sort(out.ids.begin(), out.ids.end());
    if (out.ids.empty())
        throw std::invalid_argument("EP rank owns zero experts in placement table");
    return out;
}

void append_parameter_slice(std::vector<artifact::MatrixSlice>& out, const artifact::Reader& reader,
                            const artifact::ParameterReference& reference,
                            const ParameterSlice& s) {
    const auto k = reference.shape.back();
    const auto n = weight_element_count(reference.shape) / k;
    if (!s.rows || !s.columns || s.row > n || s.rows > n - s.row || s.column > k ||
        s.columns > k - s.column)
        throw artifact::ArtifactError("parameter selection exceeds logical shape");
    std::uint64_t origin = 0, covered = 0;
    for (const auto& p : reference.binding.parts) {
        const auto end = origin + p.end - p.begin;
        const auto sk  = reader.geometry(p.object).shape.back();
        if (origin % k == 0 && end % k == 0 && p.begin % sk == 0 && sk == k) {
            const auto first = std::max(s.row, origin / k);
            const auto last  = std::min(s.row + s.rows, end / k);
            if (first < last) {
                out.push_back({p.object, p.begin / k + first - origin / k, s.column, last - first,
                               s.columns, s.destination_row + first - s.row, s.destination_column});
                covered += (last - first) * s.columns;
            }
        } else {
            const auto first_row = std::max(s.row, origin / k);
            const auto last_row  = std::min(s.row + s.rows, (end + k - 1) / k);
            for (auto row = first_row; row < last_row; ++row) {
                auto first      = std::max(row * k + s.column, origin);
                const auto last = std::min(row * k + s.column + s.columns, end);
                while (first < last) {
                    const auto source = p.begin + first - origin;
                    const auto take   = std::min(last - first, sk - source % sk);
                    out.push_back({p.object, source / sk, source % sk, 1, take,
                                   s.destination_row + row - s.row,
                                   s.destination_column + first - row * k - s.column});
                    covered += take;
                    first += take;
                }
            }
        }
        origin = end;
    }
    if (covered != s.rows * s.columns)
        throw artifact::ArtifactError("parameter selection is not covered by Binding");
}
} // namespace ninfer::models
