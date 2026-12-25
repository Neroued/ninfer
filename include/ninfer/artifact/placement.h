#pragma once

#include "ninfer/artifact/encoded_slice.h"
#include "ninfer/core/layout.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::artifact {

class Reader;

struct PreparedResource {
    ObjectHandle object;
    std::vector<std::byte> data;
};

struct PreparedResources {
    PreparedResources()                                        = default;
    PreparedResources(PreparedResources&&) noexcept            = default;
    PreparedResources& operator=(PreparedResources&&) noexcept = default;
    PreparedResources(const PreparedResources&)                = delete;
    PreparedResources& operator=(const PreparedResources&)     = delete;

    const Reader* source = nullptr;
    std::vector<PreparedResource> objects;
    std::uint64_t read_bytes        = 0;
    std::uint64_t owned_value_bytes = 0;
};

enum class HostAccess : std::uint8_t { CpuOnly, DeviceTransfer };

struct PlacementRequest {
    ObjectHandle object;
    MemoryKind memory_kind = MemoryKind::Cpu;
    std::int32_t device_id = -1;
    HostAccess host_access = HostAccess::CpuOnly;
};

struct WeightPrepPlan {
    std::uint64_t total_bytes   = 0;
    std::uint64_t alignment     = 256;
    std::uint64_t scratch_bytes = 0;
    PreparedWeightMeta meta{};

    friend bool operator==(const WeightPrepPlan&, const WeightPrepPlan&) = default;
};

struct WeightPrepRequest {
    const WeightGeometry& geometry;
    WeightUsage usage                 = WeightUsage::DirectTensor;
    // 0 = bound only as whole matrix; >0 = callers may row-slice at multiples of this alignment.
    std::uint32_t row_slice_alignment = 0;
};

// Platform-independent hook invoked during placement planning and once per materialized
// device tensor after H2D upload and before upload stream synchronization.
struct WeightStoragePreparer {
    virtual ~WeightStoragePreparer() = default;

    [[nodiscard]] virtual WeightPrepPlan plan_device_weight(const WeightPrepRequest& req) const {
        return {req.geometry.bytes, req.geometry.alignment, 0, {}};
    }

    virtual void prepare_device_weight(const WeightParent& parent, const WeightPrepRequest& req,
                                       MemorySpan mutable_device_bytes, MemorySpan scratch,
                                       const ExecutionView& upload_stream) const = 0;
};

struct TensorPlacement {
    StorageId storage;
    LayoutRegion region;
    WeightUsage usage                 = WeightUsage::DirectTensor;
    std::uint32_t row_slice_alignment = 0;
    WeightPrepPlan prep{};
    // The encoded tensor and its copies retain the primary-only disk geometry.
    std::optional<WeightGeometry> reserved_geometry{};
};

struct TensorRequest {
    EncodedTensor tensor;
    MemoryKind memory_kind            = MemoryKind::Cpu;
    std::int32_t device_id            = -1;
    HostAccess host_access            = HostAccess::CpuOnly;
    std::uint64_t storage_domain      = 0;
    WeightUsage usage                 = WeightUsage::DirectTensor;
    std::uint32_t extra_leading_slices = 0;
    std::uint32_t row_slice_alignment = 0;
};

struct MaterializationPlan {
    const Reader* source                 = nullptr;
    std::size_t object_count             = 0;
    std::int32_t device_id               = -1;
    std::size_t device_capacity_bytes    = 0;
    std::size_t device_alignment         = 256;
    std::size_t max_prep_scratch_bytes   = 0;
    std::size_t host_capacity_bytes      = 0;
    std::size_t host_alignment           = 256;
    std::size_t registered_host_bytes    = 0;
    std::uint64_t preparation_read_bytes = 0;
    std::vector<EncodedTensor> tensors;
    std::vector<StorageId> requests;
    std::vector<std::optional<StorageId>> objects;
    std::vector<TensorPlacement> device_objects;
    std::vector<TensorPlacement> ordinary_host_objects;
    std::vector<TensorPlacement> registered_host_objects;
    PreparedResources resources;
};

[[nodiscard]] LayoutRegion plan_host_tensor_region(LayoutBuilder& layout, const Reader& reader,
                                                   ObjectHandle handle);

[[nodiscard]] MaterializationPlan
plan_materialization(const Reader& reader, std::span<const PlacementRequest> requests,
                     PreparedResources resources                   = {},
                     const WeightStoragePreparer* storage_preparer = nullptr);

[[nodiscard]] MaterializationPlan
plan_materialization(const Reader& reader, std::span<const TensorRequest> requests,
                     PreparedResources resources                   = {},
                     const WeightStoragePreparer* storage_preparer = nullptr);

} // namespace ninfer::artifact
