#include "common/parallel_weights.h"

#include "ninfer/ops/weight_preparer.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace ninfer::models::common {
namespace {

std::uint64_t geometry_total_rows(const WeightGeometry& geom) noexcept {
    if (geom.shape.empty()) { return 0U; }
    if (geom.shape.size() == 1U) { return geom.shape[0]; }
    std::uint64_t rows = 1U;
    for (std::size_t i = 0; i + 1U < geom.shape.size(); ++i) { rows *= geom.shape[i]; }
    return rows;
}

} // namespace

void ParallelWeightLoader::load(const artifact::Reader& reader,
                                const model::ExecutionTopology& topology, model::RankId rank_id,
                                std::span<const model::WeightParamSpec> params,
                                MemoryKind target_memory, std::int32_t device_id,
                                const ExecutionView* upload_exec, artifact::HostAccess host_access,
                                const artifact::MaterializeOptions& options,
                                const artifact::CompositeBindingMap* composite_bindings,
                                std::uint32_t extra_expert_slots) {
    entries_.clear();
    physical_groups_.clear();
    expert_index_buffers_.clear();
    omitted_count_ = 0;

    rank_plan_ = model::plan_rank_weights(params, topology, rank_id);

    std::unordered_map<std::string, artifact::Shape> logical_shapes;
    logical_shapes.reserve(params.size());
    for (const auto& p : params) { logical_shapes.emplace(p.name, p.global_shape); }

    auto tensor_plan = artifact::build_rank_tensor_requests(
        reader, rank_plan_, target_memory, device_id, host_access, composite_bindings,
        &logical_shapes, extra_expert_slots);
    if (is_device_memory(target_memory))
        reserve_empty_expert_banks(reader, rank_plan_, tensor_plan, extra_expert_slots, device_id,
                                   composite_bindings);
    omitted_count_ = tensor_plan.omitted_count;

    std::unique_ptr<artifact::WeightStoragePreparer> default_preparer;
    artifact::MaterializeOptions resolved = options;
    if (resolved.storage_preparer == nullptr && is_device_memory(target_memory)) {
        default_preparer          = ops::make_weight_preparer();
        resolved.storage_preparer = default_preparer.get();
    }

    auto mat_plan = artifact::plan_materialization(reader, tensor_plan.requests, {},
                                                   resolved.storage_preparer);

    // Record physical object_id grouping from artifact directory bindings.
    const auto& dir = reader.directory();
    std::unordered_map<std::string, std::string> param_to_obj;
    param_to_obj.reserve(dir.bindings.size());
    for (const auto& [bname, binding] : dir.bindings) {
        if (!binding.parts.empty()) {
            const auto& obj = dir.object(binding.parts[0].object);
            param_to_obj.emplace(bname, std::visit([](const auto& o) { return o.id; }, obj));
        }
    }
    if (composite_bindings != nullptr) {
        for (const auto& [bname, binding] : *composite_bindings) {
            if (!binding.parts.empty()) {
                const auto& obj = dir.object(binding.parts[0].object);
                param_to_obj[bname] = std::visit([](const auto& o) { return o.id; }, obj);
            }
        }
    }

    std::unordered_map<std::string, std::vector<std::uint64_t>> param_global_shapes;
    param_global_shapes.reserve(params.size());
    for (const auto& p : params) { param_global_shapes.emplace(p.name, p.global_shape); }

    std::vector<artifact::StorageId> req_storage = mat_plan.requests;
    materialized_ = artifact::materialize(reader, std::move(mat_plan), upload_exec, resolved);

    for (std::size_t i = 0; i < rank_plan_.assignments.size(); ++i) {
        const auto& a = rank_plan_.assignments[i];
        ParamEntry e{};
        e.assignment_index = i;
        e.memory_kind      = target_memory;
        e.device_id        = device_id;
        if (auto sit = param_global_shapes.find(a.name); sit != param_global_shapes.end()) {
            e.global_shape = sit->second;
        }
        if (const auto req_idx = tensor_plan.assignment_request_index[i]; req_idx.has_value()) {
            e.storage_id = req_storage[*req_idx];
        }
        if (auto it = param_to_obj.find(a.name); it != param_to_obj.end()) {
            e.physical_object_id = it->second;
            physical_groups_[e.physical_object_id].push_back(a.name);
        }
        entries_.emplace(a.name, std::move(e));
    }
}

const ParallelWeightLoader::ParamEntry& ParallelWeightLoader::lookup(std::string_view name) const {
    auto it = entries_.find(std::string(name));
    if (it == entries_.end()) {
        throw std::out_of_range("ParallelWeightLoader: unknown parameter " + std::string(name));
    }
    return it->second;
}

bool ParallelWeightLoader::owns(std::string_view name) const noexcept {
    auto it = entries_.find(std::string(name));
    if (it == entries_.end()) { return false; }
    return it->second.storage_id.has_value();
}

const model::RankWeightAssignment& ParallelWeightLoader::assignment(std::string_view name) const {
    return rank_plan_.assignments[lookup(name).assignment_index];
}

const WeightParent& ParallelWeightLoader::parent(std::string_view name) const {
    const auto& e = lookup(name);
    if (!e.storage_id.has_value()) {
        throw std::logic_error("ParallelWeightLoader: parameter is Omitted on this rank: " +
                               std::string(name));
    }
    return materialized_.parent(*e.storage_id, e.memory_kind, e.device_id);
}

bool ParallelWeightLoader::has_device(std::string_view name) const noexcept {
    auto it = entries_.find(std::string(name));
    if (it == entries_.end() || !it->second.storage_id.has_value()) { return false; }
    return is_device_memory(it->second.memory_kind);
}

Weight ParallelWeightLoader::bind_weight(std::string_view name, float input_scale) const {
    const auto& p = parent(name);
    WeightView view{};
    view.shape = p.geometry.shape;
    view.parts.push_back(WeightRegion{&p, 0U, p.geometry.elements});
    return native_weight(view, input_scale);
}

Weight ParallelWeightLoader::bind_weight_row_slice(std::string_view name, std::uint64_t row_begin,
                                                   std::uint64_t rows, float input_scale) const {
    const auto& p            = parent(name);
    const std::uint64_t tot  = geometry_total_rows(p.geometry);
    if (row_begin + rows > tot) {
        throw std::out_of_range("ParallelWeightLoader::bind_weight_row_slice out of bounds: " +
                                std::string(name));
    }
    const std::uint64_t cols =
        p.geometry.shape.size() >= 2U ? p.geometry.shape.back() : std::uint64_t{1};
    WeightView view{};
    view.shape = p.geometry.shape;
    if (!view.shape.empty()) { view.shape[0] = rows; }
    view.parts.push_back(WeightRegion{&p, row_begin * cols, (row_begin + rows) * cols});
    return native_weight(view, input_scale);
}

Tensor ParallelWeightLoader::bind_tensor(std::string_view name) const {
    const auto& p = parent(name);
    WeightView view{};
    view.shape = p.geometry.shape;
    view.parts.push_back(WeightRegion{&p, 0U, p.geometry.elements});
    const auto& sh = p.geometry.shape;
    auto i32       = [](std::uint64_t v) { return static_cast<std::int32_t>(v); };
    if (sh.size() == 1U) { return weight_tensor(view, {i32(sh[0])}); }
    if (sh.size() == 2U) { return weight_tensor(view, {i32(sh[1]), i32(sh[0])}); }
    if (sh.size() == 3U) { return weight_tensor(view, {i32(sh[2]), i32(sh[1]), i32(sh[0])}); }
    if (sh.size() == 4U) {
        return weight_tensor(view, {i32(sh[3]), i32(sh[2]), i32(sh[1]), i32(sh[0])});
    }
    throw std::invalid_argument("ParallelWeightLoader::bind_tensor: unsupported rank for " +
                                std::string(name));
}

ExpertBankDeviceView ParallelWeightLoader::bind_expert_bank(std::string_view gate_up,
                                                            std::string_view down) {
    return bind_bank(gate_up, {}, down, std::nullopt).bank;
}

ExpertBankDeviceView ParallelWeightLoader::bind_expert_bank(std::string_view gate,
                                                            std::string_view up,
                                                            std::string_view down) {
    return bind_bank(gate, up, down, std::nullopt).bank;
}

EplbBoundBank ParallelWeightLoader::bind_expert_bank_for_eplb(std::string_view gate_up,
                                                              std::string_view down,
                                                              std::uint32_t top_k) {
    return bind_bank(gate_up, {}, down, top_k);
}

EplbBoundBank ParallelWeightLoader::bind_expert_bank_for_eplb(std::string_view gate,
                                                              std::string_view up,
                                                              std::string_view down,
                                                              std::uint32_t top_k) {
    return bind_bank(gate, up, down, top_k);
}

EplbBoundBank ParallelWeightLoader::bind_bank(std::string_view gate, std::string_view up,
                                              std::string_view down,
                                              std::optional<std::uint32_t> top_k) {
    const auto& a        = assignment(gate);
    const auto& ids      = a.expert_ids;
    const auto& shape    = a.local_shape;
    const auto primaries = static_cast<std::uint32_t>(shape.at(0));
    const auto logical =
        ids.empty() && primaries ? primaries : static_cast<std::uint32_t>(lookup(gate).global_shape.at(0));
    const auto matrix = [&](std::string_view name) {
        const auto& m = assignment(name);
        if (m.expert_ids != ids || m.local_shape.at(0) != primaries) {
            throw std::invalid_argument("expert bank assignments differ in physical placement");
        }
        const auto& p    = parent(name);
        const auto& g    = p.geometry;
        const auto count = g.shape.size() == 3 ? static_cast<std::uint32_t>(g.shape[0]) : primaries;
        const auto rows  = m.local_shape.size() >= 3
                               ? m.local_shape[1]
                               : (g.shape.size() >= 3 ? g.shape[1] : geometry_total_rows(g));
        return bind_weight_bank(p, describe_weight_bank(g, {0, count, rows, rows}));
    };
    const auto gu = matrix(gate);
    const auto dn = matrix(down);
    auto bank  = up.empty() ? device_expert_bank(gu, dn) : device_expert_bank(gu, matrix(up), dn);
    bank.count = logical;
    EplbBoundBank result;
    result.bank = bank;
    if (top_k) {
        const auto& ds = assignment(down).local_shape;
        if (!*top_k || *top_k > logical || shape.size() != 3 || ds.size() != 3 ||
            shape[2] != ds[1] || shape[1] != (up.empty() ? 2 : 1) * ds[2] ||
            (!up.empty() && assignment(up).local_shape != shape)) {
            throw std::invalid_argument("invalid EPLB gate/up/down dimensions or top_k");
        }
        const auto storage = [&](std::string_view name) {
            return materialized_.mutable_device_span(lookup(name).storage_id.value());
        };
        result = describe_eplb_bank(bank, static_cast<std::uint32_t>(ds[1]),
                                    static_cast<std::uint32_t>(ds[2]), *top_k, storage(gate),
                                    up.empty() ? MemorySpan{} : storage(up), storage(down));
    }
    // EPLB always needs an address-stable mapping, including identity placement at startup.
    bool identity = logical == primaries;
    for (std::size_t i = 0; identity && i < ids.size(); ++i) { identity = ids[i] == i; }
    if (top_k || !identity) {
        auto& idx = result.initial_logical_to_physical;
        idx.assign(logical, eplb::kInvalidSlot);
        for (std::uint32_t i = 0; i < primaries; ++i) { idx.at(ids.empty() ? i : ids.at(i)) = i; }
        DeviceBuffer indices(bank.device_id, idx.size() * sizeof(std::uint32_t));
        indices.copy_from_host(idx.data(), indices.size());
        result.logical_to_physical_dev     = indices.span();
        const auto* ptr                    = reinterpret_cast<const std::uint32_t*>(indices.data());
        result.bank.gate_up.expert_indices = ptr;
        result.bank.down.expert_indices    = ptr;
        if (!up.empty()) result.bank.up.expert_indices = ptr;
        expert_index_buffers_.push_back(std::move(indices));
    }
    return result;
}

std::vector<std::string>
ParallelWeightLoader::physical_group_members(std::string_view name) const {
    const auto& e = lookup(name);
    if (e.physical_object_id.empty()) { return {std::string(name)}; }
    auto it = physical_groups_.find(e.physical_object_id);
    if (it == physical_groups_.end()) { return {std::string(name)}; }
    return it->second;
}


MappedHostView ParallelWeightLoader::host_transfer_view(std::string_view param_name) const {
    const auto& e = lookup(param_name);
    if (!e.storage_id.has_value()) {
        throw std::logic_error("ParallelWeightLoader: parameter is omitted on this rank: " +
                               std::string(param_name));
    }
    return materialized_.host_transfer_view(*e.storage_id);
}

} // namespace ninfer::models::common
