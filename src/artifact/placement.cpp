#include "ninfer/artifact/placement.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/reader.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::artifact {

LayoutRegion plan_host_tensor_region(LayoutBuilder& layout, const Reader& reader,
                                     ObjectHandle handle) {
    const auto& geometry = reader.geometry(handle);
    const auto& tensor   = reader.directory().tensor(handle);
    if (geometry.bytes >= 2 * kPayloadAlignment) {
        const auto source    = reader.segments(tensor.offset, 1).front().file_offset;
        const auto bias      = source % kPayloadAlignment;
        const auto alignment = std::min<std::size_t>(geometry.alignment, kPayloadAlignment);
        if (bias % alignment == 0) {
            const auto cursor = layout.finish();
            auto offset       = layout.finish(geometry.alignment);
            offset += (bias + kPayloadAlignment - offset % kPayloadAlignment) % kPayloadAlignment;
            if (offset > cursor) { (void)layout.add(offset - cursor, 1, "Host I/O alignment"); }
        }
    }
    return layout.add(geometry.bytes, geometry.alignment, tensor.id);
}

namespace {

std::size_t tensor_hash(const EncodedTensor& t) {
    std::size_t value = static_cast<std::size_t>(t.geometry.format);
    const auto mix    = [&](std::uint64_t n) {
        value ^= static_cast<std::size_t>(n) + 0x9e3779b97f4a7c15ULL + (value << 6) + (value >> 2);
    };
    mix(static_cast<std::uint64_t>(t.geometry.layout));
    for (const auto n : t.geometry.shape) { mix(n); }
    for (const auto& c : t.copies) {
        mix(c.object.index);
        mix(c.source);
        mix(c.destination);
        mix(c.bytes);
        mix(c.count);
        mix(c.source_stride);
        mix(c.destination_stride);
    }
    mix(t.geometry.csf.exception_count);
    for (const auto& s : t.csf_slices) {
        mix(s.object.index);
        mix(s.row);
        mix(s.column);
        mix(s.rows);
        mix(s.columns);
        mix(s.destination_row);
        mix(s.destination_column);
    }
    return value;
}

bool same_tensor(const EncodedTensor& a, const EncodedTensor& b) {
    return a.geometry.format == b.geometry.format && a.geometry.layout == b.geometry.layout &&
           a.geometry.shape == b.geometry.shape && a.copies == b.copies &&
           a.geometry.csf == b.geometry.csf && a.csf_slices == b.csf_slices;
}

} // namespace

MaterializationPlan plan_materialization(const Reader& reader,
                                         std::span<const PlacementRequest> requests,
                                         PreparedResources resources,
                                         const WeightStoragePreparer* storage_preparer) {
    std::vector<TensorRequest> tensors;
    tensors.reserve(requests.size());
    for (const auto& r : requests) {
        tensors.push_back({whole_tensor(reader, r.object), r.memory_kind, r.device_id,
                           r.host_access, 0, WeightUsage::DirectTensor});
    }
    return plan_materialization(reader, tensors, std::move(resources), storage_preparer);
}

MaterializationPlan plan_materialization(const Reader& reader,
                                         std::span<const TensorRequest> requests,
                                         PreparedResources resources,
                                         const WeightStoragePreparer* storage_preparer) {
    if (resources.source && resources.source != &reader) {
        throw ArtifactError("prepared resources belong to another load session");
    }
    MaterializationPlan out;
    out.source       = &reader;
    out.object_count = reader.directory().objects.size();
    out.objects.resize(out.object_count);
    out.resources = std::move(resources);
    std::unordered_multimap<std::size_t, StorageId> catalog;
    std::unordered_set<const EncodedPreparationStats*> preparations;
    std::vector<bool> host;
    std::vector<bool> registered;
    std::vector<bool> device;
    std::vector<std::uint64_t> domains;
    std::vector<WeightUsage> device_usages;
    std::vector<std::uint32_t> device_slice_alignments;
    std::vector<WeightPrepPlan> device_preps;
    std::vector<std::optional<WeightGeometry>> reservations;
    bool has_device = false;
    for (const auto& request : requests) {
        const auto& preparation = request.tensor.preparation;
        if (preparation && preparations.insert(preparation.get()).second) {
            out.preparation_read_bytes = checked_add(
                out.preparation_read_bytes, preparation->read_bytes, "encoded preparation reads");
        }
        const auto& primary = request.tensor.geometry;
        std::optional<WeightGeometry> expanded;
        if (request.extra_leading_slices) {
            if (primary.layout == QuantLayout::Csf32) {
                throw std::invalid_argument(
                    "EPLB extra slots require fixed-stride experts, got Csf32");
            }
            if (request.memory_kind != MemoryKind::Device || primary.shape.size() != 3 ||
                primary.shape[0] > UINT32_MAX - request.extra_leading_slices) {
                throw std::invalid_argument("extra slots require a fixed-stride 3D device bank");
            }
            auto shape = primary.shape;
            shape[0] += request.extra_leading_slices;
            expanded = weight_geometry(primary.format, primary.layout, shape);
        }
        const auto& allocated = expanded ? *expanded : primary;
        WeightPrepPlan req_prep{};
        if (request.memory_kind == MemoryKind::Device && storage_preparer != nullptr) {
            req_prep = storage_preparer->plan_device_weight(
                {allocated, request.usage, request.row_slice_alignment});
        } else {
            req_prep.total_bytes = allocated.bytes;
            req_prep.alignment   = allocated.alignment;
        }
        const auto key =
            tensor_hash(request.tensor) ^ std::hash<std::uint64_t>{}(request.storage_domain);
        const auto [begin, end] = catalog.equal_range(key);
        auto found              = end;
        for (auto it = begin; it != end; ++it) {
            const auto idx = it->second.index;
            if (domains[idx] != request.storage_domain ||
                reservations[idx].has_value() != expanded.has_value() ||
                (expanded && reservations[idx]->shape != expanded->shape) ||
                !same_tensor(out.tensors[idx], request.tensor)) {
                continue;
            }
            if (request.memory_kind == MemoryKind::Device && device[idx]) {
                const auto& existing = device_preps[idx].meta;
                const auto& wanted   = req_prep.meta;
                if (existing.storage_tag != wanted.storage_tag ||
                    existing.slice_kind != wanted.slice_kind ||
                    existing.slice_rows != wanted.slice_rows ||
                    existing.padded_rows != wanted.padded_rows ||
                    existing.padded_cols != wanted.padded_cols ||
                    existing.leading_rows != wanted.leading_rows) {
                    continue;
                }
            }
            found = it;
            break;
        }
        StorageId id;
        if (found == end) {
            id = {out.tensors.size()};
            catalog.emplace(key, id);
            out.tensors.push_back(request.tensor);
            domains.push_back(request.storage_domain);
            reservations.push_back(std::move(expanded));
            host.push_back(false);
            registered.push_back(false);
            device.push_back(false);
            device_usages.push_back(request.usage);
            device_slice_alignments.push_back(request.row_slice_alignment);
            device_preps.push_back(req_prep);
            if (request.tensor.whole_object && !request.storage_domain) {
                auto& slot = out.objects.at(request.tensor.whole_object->index);
                if (!slot.has_value() || req_prep.meta.storage_tag == 0U) { slot = id; }
            }
        } else {
            id = found->second;
            if (request.memory_kind == MemoryKind::Device && !device[id.index]) {
                device_usages[id.index]           = request.usage;
                device_slice_alignments[id.index] = request.row_slice_alignment;
                device_preps[id.index]            = req_prep;
            }
        }
        out.requests.push_back(id);
        if (request.memory_kind == MemoryKind::Cpu) {
            host[id.index] = true;
            registered[id.index] =
                registered[id.index] || request.host_access == HostAccess::DeviceTransfer;
        } else if (request.memory_kind == MemoryKind::Device) {
            if (request.device_id < 0 || (has_device && request.device_id != out.device_id) ||
                request.host_access != HostAccess::CpuOnly) {
                throw ArtifactError("materialization requires one valid GPU device");
            }
            out.device_id    = request.device_id;
            has_device       = true;
            device[id.index] = true;
        } else {
            throw ArtifactError("materialization supports Cpu or Device placements");
        }
    }
    LayoutBuilder host_layout;
    LayoutBuilder registered_layout;
    LayoutBuilder device_layout;
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
        const auto& tensor = out.tensors[i];
        const auto& g      = tensor.geometry;
        if (host[i]) {
            auto& layout = registered[i] ? registered_layout : host_layout;
            auto& placements =
                registered[i] ? out.registered_host_objects : out.ordinary_host_objects;
            const auto region = tensor.whole_object
                                    ? plan_host_tensor_region(layout, reader, *tensor.whole_object)
                                    : layout.add(g.bytes, g.alignment, "selected Host tensor");
            placements.push_back({{i}, region});
            out.host_alignment =
                std::max({out.host_alignment, static_cast<std::size_t>(g.alignment),
                          static_cast<std::size_t>(kPayloadAlignment)});
        }
        if (device[i]) {
            auto prep = device_preps[i];
            auto& reserved   = reservations[i];
            prep.total_bytes = std::max(reserved ? reserved->bytes : g.bytes, prep.total_bytes);
            prep.alignment   = std::max<std::uint64_t>(g.alignment, prep.alignment);
            out.device_objects.push_back(
                {{i},
                 device_layout.add(prep.total_bytes, prep.alignment, "device tensor"),
                 device_usages[i],
                 device_slice_alignments[i],
                 prep,
                 std::move(reserved)});
            out.device_alignment =
                std::max(out.device_alignment, static_cast<std::size_t>(prep.alignment));
            out.max_prep_scratch_bytes =
                std::max(out.max_prep_scratch_bytes, static_cast<std::size_t>(prep.scratch_bytes));
        }
    }
    if (!out.registered_host_objects.empty()) {
        out.registered_host_bytes = registered_layout.finish(out.host_alignment);
    }
    LayoutBuilder host_storage;
    if (out.registered_host_bytes) {
        (void)host_storage.add(out.registered_host_bytes, out.host_alignment,
                               "registered Host weights");
    }
    if (host_layout.finish()) {
        (void)host_storage.add(host_layout.finish(), out.host_alignment, "ordinary Host weights");
    }
    out.host_capacity_bytes = host_storage.finish();
    const auto device_bytes = device_layout.finish();
    out.device_capacity_bytes =
        device_bytes && out.device_alignment > 256
            ? checked_add(device_bytes, out.device_alignment - 1, "aligned device weights")
            : device_bytes;
    return out;
}

} // namespace ninfer::artifact
