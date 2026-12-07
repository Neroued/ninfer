#include "ninfer/artifact/views.h"

namespace ninfer::artifact {

WeightView bind_view(const ParameterReference& reference, const MaterializedArtifact& materialized,
                     MemoryKind memory_kind, std::int32_t device_id) {
    WeightView out;
    out.shape             = reference.shape;
    std::uint64_t covered = 0;
    for (const auto& part : reference.binding.parts) {
        const auto& parent = (memory_kind == MemoryKind::Device)
                                 ? materialized.device_parent(part.object)
                                 : materialized.host_parent(part.object);
        if (parent.memory_kind != memory_kind || parent.device_id != device_id) {
            throw ArtifactError("weight backing memory location differs");
        }
        if (part.begin >= part.end || part.end > parent.geometry.elements) {
            throw ArtifactError(reference.name + ": invalid materialized region");
        }
        covered = checked_add(covered, part.end - part.begin, reference.name);
        out.parts.push_back({&parent, part.begin, part.end});
    }
    if (covered != weight_element_count(out.shape)) {
        throw ArtifactError(reference.name + ": materialized coverage differs from logical shape");
    }
    return out;
}

} // namespace ninfer::artifact
