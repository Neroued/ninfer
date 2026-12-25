#include "ninfer/artifact/sharding_adapter.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::artifact {
namespace {

std::vector<MatrixSlice> slices_for_whole_binding(const Reader& reader,
                                                  const ParameterReference& parameter) {
    const auto& shape = parameter.shape;
    const auto dk     = shape.empty() ? std::uint64_t{1} : shape.back();
    std::vector<MatrixSlice> slices;
    std::uint64_t dst_row = 0;
    for (const auto& part : parameter.binding.parts) {
        const auto& g = reader.geometry(part.object);
        const auto sk = g.shape.empty() ? std::uint64_t{1} : g.shape.back();
        if (sk != dk || (part.begin % sk) != 0 || (part.end % sk) != 0) {
            throw ArtifactError(parameter.name +
                                ": multi-part binding must align to matrix rows");
        }
        const auto row_begin = part.begin / sk;
        const auto rows      = (part.end - part.begin) / sk;
        slices.push_back({part.object, row_begin, 0, rows, sk, dst_row, 0});
        dst_row += rows;
    }
    return slices;
}

void append_row_range_from_binding(const Reader& reader, const ParameterReference& parameter,
                                   std::uint64_t logical_row_begin, std::uint64_t row_count,
                                   std::uint64_t col_begin, std::uint64_t col_count,
                                   std::uint64_t dst_row_begin, std::uint64_t dst_col_begin,
                                   std::vector<MatrixSlice>& out) {
    const auto& shape = parameter.shape;
    const auto dk     = shape.empty() ? std::uint64_t{1} : shape.back();
    if (parameter.binding.whole_object) {
        out.push_back({parameter.binding.parts[0].object, logical_row_begin, col_begin, row_count,
                       col_count, dst_row_begin, dst_col_begin});
        return;
    }
    std::uint64_t part_row_cursor = 0;
    std::uint64_t remaining_rows  = row_count;
    std::uint64_t cur_logical     = logical_row_begin;
    std::uint64_t cur_dst         = dst_row_begin;
    for (const auto& part : parameter.binding.parts) {
        const auto& g = reader.geometry(part.object);
        const auto sk = g.shape.empty() ? std::uint64_t{1} : g.shape.back();
        if (sk != dk || (part.begin % sk) != 0 || (part.end % sk) != 0) {
            throw ArtifactError(parameter.name + ": sharded multi-part binding is unaligned");
        }
        const auto part_rows      = (part.end - part.begin) / sk;
        const auto part_row_end   = part_row_cursor + part_rows;
        const auto part_src_start = part.begin / sk;
        if (cur_logical >= part_row_cursor && cur_logical < part_row_end && remaining_rows > 0) {
            const auto take = std::min(remaining_rows, part_row_end - cur_logical);
            out.push_back({part.object, part_src_start + (cur_logical - part_row_cursor), col_begin,
                           take, col_count, cur_dst, dst_col_begin});
            cur_logical += take;
            cur_dst += take;
            remaining_rows -= take;
        }
        part_row_cursor = part_row_end;
    }
    if (remaining_rows != 0) {
        throw ArtifactError(parameter.name + ": sharded slice exceeds binding rows");
    }
}

bool layout_supports_3d_bank_shape(const WeightGeometry& src, const Shape& local_shape) noexcept {
    if (local_shape.size() != 3U) { return false; }
    switch (src.layout) {
    case QuantLayout::Contiguous:
    case QuantLayout::RowSplit:
    case QuantLayout::RowScale:
    case QuantLayout::RowGroupScale:
        return true;
    case QuantLayout::BlockScaleM128K128:
        return src.format == QType::FP8_E4M3FN_BLOCK128X128_FP32 || (local_shape[1] % 128U) == 0U;
    case QuantLayout::BlockScaleM64K64:
        return (local_shape[1] % 64U) == 0U;
    case QuantLayout::BlockScaleK16M128x4:
    case QuantLayout::BatchedBlockScaleK16M128x4:
    case QuantLayout::Exl3TileNMajor:
    case QuantLayout::Exl3TileKMajor:
        return (local_shape[1] % 128U) == 0U;
    case QuantLayout::Csf32:
        return (local_shape[1] % 32U) == 0U;
    default:
        return false;
    }
}

Shape effective_slice_shape(const Reader& reader, const Shape& local_shape,
                            std::span<const MatrixSlice> slices) {
    Shape slice_shape = local_shape;
    if (!slices.empty() && slice_shape.size() == 3U) {
        const auto& src = reader.geometry(slices[0].object);
        if (src.shape.size() == 2U && !layout_supports_3d_bank_shape(src, slice_shape)) {
            slice_shape = {slice_shape[0] * slice_shape[1], slice_shape[2]};
        }
    }
    return slice_shape;
}

} // namespace

std::optional<EncodedTensor> compile_rank_assignment(const Reader& reader,
                                                     const ParameterReference& parameter,
                                                     const model::RankWeightAssignment& assignment) {
    if (assignment.ownership == model::WeightOwnership::Omitted) { return std::nullopt; }

    if (assignment.ownership == model::WeightOwnership::Whole) {
        if (parameter.binding.whole_object) {
            auto out = whole_tensor(reader, parameter.binding.parts.at(0).object);
            if (assignment.local_shape.size() == 3U && out.geometry.shape.size() == 2U &&
                layout_supports_3d_bank_shape(out.geometry, assignment.local_shape)) {
                auto reshaped = weight_geometry(out.geometry.format, out.geometry.layout,
                                                assignment.local_shape);
                if (reshaped.bytes == out.geometry.bytes &&
                    reshaped.code_bytes == out.geometry.code_bytes &&
                    reshaped.scale_offset == out.geometry.scale_offset &&
                    reshaped.scale_bytes == out.geometry.scale_bytes) {
                    out.geometry = std::move(reshaped);
                }
            }
            return out;
        }
        auto whole_slices = slices_for_whole_binding(reader, parameter);
        const auto shape  = effective_slice_shape(reader, assignment.local_shape, whole_slices);
        return slice_tensor(reader, shape, whole_slices);
    }

    const auto& global_shape = parameter.shape;
    const auto rank          = global_shape.size();
    if (rank == 0) {
        throw ArtifactError(parameter.name + ": cannot shard a 0D scalar parameter");
    }

    std::vector<MatrixSlice> slices;

    if (assignment.ownership == model::WeightOwnership::Sliced) {
        if (assignment.slice_axis >= rank) {
            throw ArtifactError(parameter.name + ": slice_axis out of range");
        }
        if (assignment.axis_slices.empty()) {
            throw ArtifactError(parameter.name + ": sliced assignment has no axis_slices");
        }
        const auto last_axis = rank - 1;
        const auto global_k  = global_shape[last_axis];
        const auto total_rows = weight_element_count(global_shape) / global_k;

        if (assignment.slice_axis == last_axis) {
            // Slicing along last axis (1D vector or 2D/3D column axis).
            std::uint64_t dst_col = 0;
            for (const auto& range : assignment.axis_slices) {
                const auto width = range.size();
                if (width == 0) { continue; }
                append_row_range_from_binding(reader, parameter, 0, total_rows, range.begin, width,
                                              0, dst_col, slices);
                dst_col += width;
            }
        } else if (assignment.slice_axis == 0) {
            // Slicing along outer row axis (2D [M, K] or 3D [E, M, K] along axis 0).
            const std::uint64_t rows_per_unit = total_rows / global_shape[0];
            std::uint64_t dst_row             = 0;
            for (const auto& range : assignment.axis_slices) {
                const auto units = range.size();
                if (units == 0) { continue; }
                const auto r_count = checked_mul(units, rows_per_unit, "slice rows");
                append_row_range_from_binding(reader, parameter,
                                              checked_mul(range.begin, rows_per_unit, "slice row"),
                                              r_count, 0, global_k, dst_row, 0, slices);
                dst_row += r_count;
            }
        } else if (rank == 3 && assignment.slice_axis == 1) {
            // 3D [E, M, K] sliced along inner row axis 1 across all experts.
            const auto experts  = global_shape[0];
            const auto global_m = global_shape[1];
            const auto local_m  = assignment.local_shape.at(1);
            for (std::uint64_t e = 0; e < experts; ++e) {
                std::uint64_t dst_m = 0;
                for (const auto& range : assignment.axis_slices) {
                    const auto rows = range.size();
                    if (rows == 0) { continue; }
                    append_row_range_from_binding(reader, parameter, e * global_m + range.begin,
                                                  rows, 0, global_k, e * local_m + dst_m, 0,
                                                  slices);
                    dst_m += rows;
                }
            }
        } else {
            throw ArtifactError(parameter.name + ": unsupported slice_axis for tensor rank");
        }
        const auto slice_shape = effective_slice_shape(reader, assignment.local_shape, slices);
        return slice_tensor(reader, slice_shape, slices);
    }

    if (assignment.ownership == model::WeightOwnership::Expert) {
        if (rank < 2) {
            throw ArtifactError(parameter.name + ": Expert ownership requires rank >= 2");
        }
        if (assignment.expert_ids.empty()) {
            throw ArtifactError(parameter.name + ": Expert ownership has empty expert_ids");
        }
        const auto global_k  = global_shape[rank - 1];
        const auto global_m  = rank >= 3 ? global_shape[rank - 2] : std::uint64_t{1};
        const auto local_m   = rank >= 3 ? assignment.local_shape.at(rank - 2) : std::uint64_t{1};

        for (std::size_t local_e = 0; local_e < assignment.expert_ids.size(); ++local_e) {
            const std::uint64_t global_e = assignment.expert_ids[local_e];
            if (!assignment.inner_slice_axis.has_value()) {
                append_row_range_from_binding(reader, parameter, global_e * global_m, global_m, 0,
                                              global_k, local_e * local_m, 0, slices);
            } else {
                const auto inner_axis = *assignment.inner_slice_axis;
                if (inner_axis == rank - 1) {
                    // 2D EP x ColSharded ETP (e.g. down_proj).
                    std::uint64_t dst_col = 0;
                    for (const auto& range : assignment.inner_axis_slices) {
                        const auto w = range.size();
                        if (w == 0) { continue; }
                        append_row_range_from_binding(reader, parameter, global_e * global_m,
                                                      global_m, range.begin, w, local_e * local_m,
                                                      dst_col, slices);
                        dst_col += w;
                    }
                } else if (rank == 3 && inner_axis == 1) {
                    // 2D EP x RowSharded / FusedRowSharded ETP (e.g. gate_up_proj).
                    std::uint64_t dst_m = 0;
                    for (const auto& range : assignment.inner_axis_slices) {
                        const auto rows = range.size();
                        if (rows == 0) { continue; }
                        append_row_range_from_binding(reader, parameter,
                                                      global_e * global_m + range.begin, rows, 0,
                                                      global_k, local_e * local_m + dst_m, 0,
                                                      slices);
                        dst_m += rows;
                    }
                } else {
                    throw ArtifactError(parameter.name +
                                        ": unsupported inner_slice_axis for Expert ownership");
                }
            }
        }
        const auto slice_shape = effective_slice_shape(reader, assignment.local_shape, slices);
        return slice_tensor(reader, slice_shape, slices);
    }

    throw ArtifactError(parameter.name + ": unknown WeightOwnership");
}

Binding concat_bindings(const Reader& reader, std::span<const std::string_view> names) {
    if (names.empty()) { throw ArtifactError("concat_bindings: empty binding list"); }
    Binding merged{};
    for (std::string_view name : names) {
        const auto it = reader.directory().bindings.find(name);
        if (it == reader.directory().bindings.end()) {
            throw ArtifactError("concat_bindings: missing binding " + std::string(name));
        }
        for (const Part& p : it->second.parts) {
            if (!merged.parts.empty() && merged.parts.back().object == p.object &&
                merged.parts.back().end == p.begin) {
                merged.parts.back().end = p.end;
            } else {
                merged.parts.push_back(p);
            }
            merged.elements += (p.end - p.begin);
        }
    }
    if (merged.parts.size() == 1U) {
        const auto& g          = reader.geometry(merged.parts[0].object);
        const auto total_elems = weight_element_count(g.shape);
        if (merged.parts[0].begin == 0U && merged.parts[0].end == total_elems) {
            merged.whole_object = true;
        }
    }
    return merged;
}

RankTensorPlan
build_rank_tensor_requests(const Reader& reader, const model::RankWeightPlan& rank_plan,
                           MemoryKind target_memory_kind, std::int32_t device_id,
                           HostAccess host_access, const CompositeBindingMap* composite_bindings,
                           const std::unordered_map<std::string, Shape>* logical_shapes,
                           std::uint32_t extra_expert_slots) {
    RankTensorPlan out;
    out.assignment_request_index.resize(rank_plan.assignments.size());
    for (std::size_t i = 0; i < rank_plan.assignments.size(); ++i) {
        const auto& assignment = rank_plan.assignments[i];
        if (assignment.ownership == model::WeightOwnership::Omitted) {
            ++out.omitted_count;
            continue;
        }
        const Binding* binding_ptr = nullptr;
        if (composite_bindings != nullptr) {
            if (auto cit = composite_bindings->find(assignment.name);
                cit != composite_bindings->end()) {
                binding_ptr = &cit->second;
            }
        }
        if (binding_ptr == nullptr) {
            const auto found = reader.directory().bindings.find(assignment.name);
            if (found == reader.directory().bindings.end()) {
                throw ArtifactError("missing binding for planned parameter " + assignment.name);
            }
            binding_ptr = &found->second;
        }
        const auto& binding = *binding_ptr;
        Shape global_shape;
        if (logical_shapes != nullptr) {
            if (auto sit = logical_shapes->find(assignment.name);
                sit != logical_shapes->end() && !sit->second.empty()) {
                global_shape = sit->second;
            }
        }
        if (global_shape.empty()) {
            if (binding.whole_object) {
                global_shape = reader.directory().tensor(binding.parts.at(0).object).shape;
            } else {
                const auto& first_g = reader.geometry(binding.parts.at(0).object);
                const auto cols = first_g.shape.empty() ? std::uint64_t{1} : first_g.shape.back();
                global_shape    = {binding.elements / cols, cols};
            }
        }
        ParameterReference param{assignment.name, std::move(global_shape), binding};
        auto encoded = compile_rank_assignment(reader, param, assignment);
        if (!encoded) {
            ++out.omitted_count;
            continue;
        }
        out.assignment_request_index[i] = out.requests.size();
        const bool expert_bank          = assignment.ownership == model::WeightOwnership::Expert &&
                                 assignment.local_shape.size() == 3U;
        out.requests.push_back({std::move(*encoded), target_memory_kind, device_id, host_access, 0,
                                assignment.usage, expert_bank ? extra_expert_slots : 0U,
                                assignment.row_slice_alignment});
    }
    return out;
}

} // namespace ninfer::artifact
