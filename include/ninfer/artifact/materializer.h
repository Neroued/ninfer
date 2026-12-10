#pragma once

#include "ninfer/artifact/placement.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/file.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/types.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::artifact {

class Reader;

// Platform-independent hook invoked once per materialized device tensor after H2D upload
// and before upload stream synchronization. Target plugins (e.g. ivcore30) register an
// implementation for target-specific in-place repacking without polluting src/artifact/.
struct WeightStoragePreparer {
    virtual ~WeightStoragePreparer() = default;
    virtual void prepare_device_weight(const WeightParent& parent, MemorySpan mutable_device_bytes,
                                       const ExecutionView& upload_stream) const = 0;
};

struct MaterializeOptions {
    // When unset, resolves NINFER_WEIGHT_IO=auto|buffered|direct using page_cache_can_fit().
    std::optional<io::ReadMode> read_mode_override;
    const WeightStoragePreparer* storage_preparer = nullptr;
    std::function<void(std::uint64_t completed_bytes, std::uint64_t total_bytes)> progress_callback;
};

struct MaterializationStats {
    std::uint64_t file_bytes            = 0;
    std::uint64_t read_bytes            = 0;
    std::uint64_t h2d_bytes             = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t host_capacity_bytes   = 0;
    std::uint64_t retained_host_bytes   = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::uint64_t peak_staging_bytes    = 0;
    std::uint64_t registered_host_bytes = 0;
    std::size_t device_object_count     = 0;
    std::size_t host_object_count       = 0;
    io::ReadMode read_mode              = io::ReadMode::Buffered;
    double upload_seconds               = 0.0;
    double host_registration_seconds    = 0.0;
};

class MaterializedArtifact {
public:
    MaterializedArtifact();
    ~MaterializedArtifact();
    MaterializedArtifact(MaterializedArtifact&&) noexcept;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept;
    MaterializedArtifact(const MaterializedArtifact&)            = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&) = delete;

    [[nodiscard]] const WeightParent& device_parent(ObjectHandle handle) const;
    [[nodiscard]] const WeightParent& host_parent(ObjectHandle handle) const;
    [[nodiscard]] std::span<const std::byte> host_bytes(ObjectHandle handle) const;
    [[nodiscard]] bool has_device(ObjectHandle handle) const noexcept;
    [[nodiscard]] MappedHostView host_transfer_view(ObjectHandle handle) const;
    [[nodiscard]] MappedHostView host_transfer_view(StorageId id) const;
    [[nodiscard]] const WeightParent& parent(StorageId id, MemoryKind memory_kind,
                                             std::int32_t device_id = -1) const;

    [[nodiscard]] const MaterializationStats& stats() const noexcept { return stats_; }

private:
    friend MaterializedArtifact materialize(const Reader&, MaterializationPlan&&,
                                            const ExecutionView*, const MaterializeOptions&);

    struct TensorStorage {
        std::vector<float> matrix_scales;
        std::optional<WeightParent> device;
        std::optional<WeightParent> host;
    };

    struct DeviceState;

    HostBuffer host_storage_;
    std::unique_ptr<DeviceState> device_state_;
    std::vector<std::vector<std::byte>> resources_;
    std::vector<TensorStorage> tensors_;
    std::vector<std::optional<StorageId>> object_storage_;
    MaterializationStats stats_;
};

[[nodiscard]] io::ReadMode resolve_weight_read_mode(std::uint64_t file_bytes,
                                                    std::optional<io::ReadMode> override_mode = {});

[[nodiscard]] MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                               const ExecutionView* execution    = nullptr,
                                               const MaterializeOptions& options = {});

} // namespace ninfer::artifact
