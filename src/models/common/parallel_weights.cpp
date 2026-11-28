#include "models/common/parallel_weights.h"

#include "artifact/reader.h"

#include <algorithm>
#include <string>

namespace ninfer::models {

WeightSelectionPlan make_default_whole_plan(std::size_t parameter_count,
                                            std::vector<ParameterAssembly> assemblies,
                                            std::vector<ExpertWeightPartition> experts,
                                            std::vector<WeightId> omitted) {
    std::vector<bool> claimed(parameter_count, false);
    const auto claim = [&](WeightId id) {
        if (id.index >= parameter_count)
            throw std::logic_error("parallel weight plan references out-of-range WeightId " +
                                   std::to_string(id.index));
        if (claimed[id.index])
            throw std::logic_error("parallel weight plan classifies WeightId " +
                                   std::to_string(id.index) + " more than once");
        claimed[id.index] = true;
    };
    for (const auto& assembly : assemblies)
        for (const auto& binding : assembly.bindings) claim(binding.parameter);
    for (const auto& bank : experts)
        for (const auto parameter : bank.parameters) claim(parameter);
    for (const auto id : omitted) claim(id);

    WeightSelectionPlan plan;
    plan.assemblies = std::move(assemblies);
    plan.experts    = std::move(experts);
    plan.omitted    = std::move(omitted);
    for (std::size_t i = 0; i < parameter_count; ++i)
        if (!claimed[i]) plan.whole.push_back({i});
    return plan;
}

SelectedWeights select_weights(const artifact::Reader& reader,
                               std::span<const artifact::ParameterReference> references,
                               std::span<const BoundWeight> descriptions,
                               const WeightSelectionPlan& plan, Device device) {
    if (descriptions.size() != references.size())
        throw std::logic_error("weight calibration descriptions differ from parameters");
    SelectedWeights out;
    out.bindings.resize(references.size());
    out.ownership.resize(references.size(), WeightOwnership::Omitted);

    std::vector<bool> assigned(references.size(), false);
    const auto add = [&](artifact::EncodedTensor tensor, std::uint64_t domain = 0) {
        const auto index = out.requests.size();
        out.requests.push_back({std::move(tensor), device, artifact::HostAccess::CpuOnly, domain});
        return index;
    };
    const auto claim = [&](WeightId parameter, WeightOwnership role) {
        if (parameter.index >= references.size())
            throw std::logic_error("parallel weight plan references unknown WeightId " +
                                   std::to_string(parameter.index));
        if (assigned[parameter.index])
            throw std::logic_error("parallel weight plan classifies parameter '" +
                                   references[parameter.index].name + "' (WeightId " +
                                   std::to_string(parameter.index) + ") more than once");
        assigned[parameter.index]      = true;
        out.ownership[parameter.index] = role;
    };

    for (const auto& assembly : plan.assemblies) {
        std::vector<artifact::MatrixSlice> slices;
        for (const auto& slice : assembly.slices) {
            if (slice.parameter.index >= references.size())
                throw std::logic_error("parallel slice references an unknown parameter");
            append_parameter_slice(slices, reader, references[slice.parameter.index], slice);
        }
        const auto request = add(artifact::slice_tensor(reader, assembly.shape, slices));
        for (const auto& binding : assembly.bindings) {
            claim(binding.parameter, WeightOwnership::Sliced);
            out.bindings[binding.parameter.index] = {binding.shape,
                                                     {{request, binding.begin, binding.end}}};
        }
    }

    out.experts.resize(plan.experts.size());
    for (std::size_t bank = 0; bank < plan.experts.size(); ++bank) {
        const auto& source    = plan.experts[bank].bank;
        const auto& partition = plan.experts[bank].partition;
        for (const auto parameter : plan.experts[bank].parameters)
            claim(parameter, WeightOwnership::Expert);
        const auto count        = source.gate_up.layout.region.count;
        const auto hidden       = source.gate_up.layout.columns;
        const auto intermediate = source.down.layout.columns;
        const auto range        = partition.intermediate;
        if (partition.ids.empty() || !range.size || range.begin > intermediate ||
            range.size > intermediate - range.begin ||
            source.gate_up.layout.region.rows != 2 * intermediate ||
            source.down.layout.region.rows != hidden || source.down.layout.region.count != count)
            throw artifact::ArtifactError("expert partition differs from its source bank");
        std::vector<bool> selected_ids(count);
        for (const auto id : partition.ids) {
            if (id >= count || selected_ids[id])
                throw artifact::ArtifactError("expert partition has invalid or duplicate IDs");
            selected_ids[id] = true;
        }
        auto& selection       = out.experts[bank];
        const bool complete   = partition.ids.size() == count;
        const bool compressed = source.gate_up.layout.layout == QuantLayout::Csf32 ||
                                source.down.layout.layout == QuantLayout::Csf32;
        if (complete || compressed) {
            if (complete && !std::is_sorted(partition.ids.begin(), partition.ids.end()))
                throw artifact::ArtifactError("affine expert partition requires global ID order");
            std::vector<artifact::MatrixSlice> gu, down;
            for (std::size_t slot = 0; slot < partition.ids.size(); ++slot) {
                const auto id  = partition.ids[slot];
                const auto& g  = source.gate_up;
                const auto& d  = source.down;
                const auto row = g.layout.region.row_begin + id * g.layout.region.row_stride;
                gu.push_back(
                    {g.object, row + range.begin, 0, range.size, hidden, slot * 2 * range.size, 0});
                gu.push_back({g.object, row + intermediate + range.begin, 0, range.size, hidden,
                              (slot * 2 + 1) * range.size, 0});
                down.push_back({d.object,
                                d.layout.region.row_begin + id * d.layout.region.row_stride,
                                range.begin, hidden, range.size, slot * hidden, 0});
            }
            const artifact::Shape gu_shape{partition.ids.size(), 2ULL * range.size, hidden};
            const artifact::Shape down_shape{partition.ids.size(), hidden, range.size};
            selection.packed = {add(artifact::slice_tensor(reader, gu_shape, gu), bank + 1),
                                add(artifact::slice_tensor(reader, down_shape, down), bank + 1),
                                complete ? std::vector<std::uint32_t>{} : partition.ids};
        } else {
            if (range.begin != 0 || range.size != intermediate)
                throw artifact::ArtifactError("indexed expert partition requires whole experts");
            const auto matrix = [&](const moe::MatrixSource& source, std::uint32_t expert) {
                const artifact::MatrixSlice slice{
                    source.object,
                    source.layout.region.row_begin + expert * source.layout.region.row_stride, 0,
                    source.layout.region.rows, source.layout.columns};
                const artifact::Shape shape{source.layout.region.rows, source.layout.columns};
                return add(artifact::slice_tensor(reader, shape, std::span(&slice, 1)), bank + 1);
            };
            for (const auto expert : partition.ids) {
                const auto gate_up = matrix(source.gate_up, expert);
                const auto down    = matrix(source.down, expert);
                selection.entries.push_back({expert, gate_up, down});
            }
        }
        const auto gu =
            selection.packed ? selection.packed->gate_up : selection.entries.front().gate_up;
        const auto dn = selection.packed ? selection.packed->down : selection.entries.front().down;
        out.expert_descriptions.push_back(
            {out.requests[gu].tensor.geometry, out.requests[dn].tensor.geometry, count,
             complete ? ops::ExpertSubsetKind::All : ops::ExpertSubsetKind::MaskOnes});
    }

    for (const auto parameter : plan.whole) {
        claim(parameter, WeightOwnership::Whole);
        const auto& reference = references[parameter.index];
        auto& binding         = out.bindings[parameter.index];
        binding.shape         = reference.shape;
        for (const auto& part : reference.binding.parts)
            binding.parts.push_back(
                {add(artifact::whole_tensor(reader, part.object)), part.begin, part.end});
    }

    for (const auto parameter : plan.omitted) claim(parameter, WeightOwnership::Omitted);

    for (std::size_t i = 0; i < references.size(); ++i) {
        if (!assigned[i])
            throw std::logic_error("parallel weight plan left parameter '" + references[i].name +
                                   "' (WeightId " + std::to_string(i) + ") unclassified");
    }

    // Materialize activation calibrations ONLY for parameters owned on this rank.
    for (std::size_t parameter = 0; parameter < descriptions.size(); ++parameter) {
        if (out.ownership[parameter] == WeightOwnership::Omitted) continue;
        const auto& weight = descriptions[parameter];
        for (std::size_t use = 0; use < weight.uses.size(); ++use) {
            const auto& calibration = weight.uses[use];
            if (!calibration.calibration_source || !calibration.calibration ||
                calibration.calibration->values.size() <= 1)
                continue;
            const auto& binding = *calibration.calibration_source;
            const artifact::ParameterReference source{
                weight.name + "/activation_calibration", {binding.elements}, binding};
            std::vector<artifact::MatrixSlice> slices;
            append_parameter_slice(slices, reader, source, {{}, 0, 0, 1, binding.elements, 0, 0});
            out.calibrations.push_back(
                {parameter, use, add(artifact::slice_tensor(reader, source.shape, slices))});
        }
    }
    return out;
}

std::vector<BoundWeight> bind_selected_weights(std::span<const BoundWeight> descriptions,
                                               const SelectedWeights& selection,
                                               std::span<const artifact::StorageId> requests,
                                               std::span<const WeightParent> parents) {
    if (descriptions.size() != selection.bindings.size() ||
        descriptions.size() != selection.ownership.size())
        throw std::logic_error("selected weight count differs from bound descriptions");
    std::vector<BoundWeight> out;
    out.reserve(descriptions.size());
    for (std::size_t i = 0; i < descriptions.size(); ++i) {
        auto weight       = descriptions[i];
        const auto& local = selection.bindings[i];
        if (selection.ownership[i] == WeightOwnership::Omitted) {
            weight.view = {};
        } else if (!local.parts.empty()) {
            weight.view = {local.shape, {}};
            for (const auto& part : local.parts)
                weight.view.parts.push_back(
                    {&parents[requests[part.request].index], part.begin, part.end});
        }
        out.push_back(std::move(weight));
    }
    for (const auto& calibration : selection.calibrations) {
        const auto& parent = parents[requests[calibration.request].index];
        const auto count =
            out[calibration.parameter].uses[calibration.use].calibration->values.size();
        if (parent.geometry.format != QType::FP32 ||
            parent.geometry.layout != QuantLayout::Contiguous || parent.geometry.elements != count)
            throw artifact::ArtifactError("activation calibration materialization differs");
        if (parent.data)
            out[calibration.parameter].uses[calibration.use].calibration_device = {
                parent.data, count * sizeof(float), parent.device};
    }
    return out;
}

std::vector<moe::ResidentExpertBank>
bind_selected_experts(const SelectedWeights& selection,
                      std::span<const artifact::StorageId> requests,
                      std::span<const WeightParent> parents, Device device) {
    const auto parent = [&](std::size_t request) -> const WeightParent& {
        return parents[requests[request].index];
    };
    std::vector<moe::ResidentExpertBank> out;
    out.reserve(selection.experts.size());
    for (std::size_t i = 0; i < selection.experts.size(); ++i) {
        const auto& bank = selection.experts[i];
        if (bank.packed) {
            if (bank.packed->logical_ids.empty())
                out.emplace_back(parent(bank.packed->gate_up), parent(bank.packed->down));
            else
                out.emplace_back(parent(bank.packed->gate_up), parent(bank.packed->down),
                                 bank.packed->logical_ids, selection.expert_descriptions[i].count,
                                 device);
        } else {
            std::vector<moe::ResidentExpertEntry> entries;
            for (const auto& e : bank.entries)
                entries.push_back({e.expert, &parent(e.gate_up), &parent(e.down)});
            out.emplace_back(entries, selection.expert_descriptions[i].count, device);
        }
    }
    return out;
}

} // namespace ninfer::models
