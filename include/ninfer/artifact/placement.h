#pragma once

#include "ninfer/artifact/encoded_slice.h"
#include "ninfer/core/layout.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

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

struct TensorPlacement {
    StorageId storage;
    LayoutRegion region;
};

struct TensorRequest {
    EncodedTensor tensor;
    MemoryKind memory_kind       = MemoryKind::Cpu;
    std::int32_t device_id       = -1;
    HostAccess host_access       = HostAccess::CpuOnly;
    std::uint64_t storage_domain = 0;
};

struct MaterializationPlan {
    const Reader* source                 = nullptr;
    std::size_t object_count             = 0;
    std::int32_t device_id               = -1;
    std::size_t device_capacity_bytes    = 0;
    std::size_t device_alignment         = 256;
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

[[nodiscard]] MaterializationPlan plan_materialization(const Reader& reader,
                                                       std::span<const PlacementRequest> requests,
                                                       PreparedResources resources = {});

[[nodiscard]] MaterializationPlan plan_materialization(const Reader& reader,
                                                       std::span<const TensorRequest> requests,
                                                       PreparedResources resources = {});

} // namespace ninfer::artifact
