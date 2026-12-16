#include "models/qwen4/model.h"

#include <algorithm>

namespace ninfer::models::qwen4 {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> bound,
                       std::vector<ExpertBankSource> banks, PleTable ple)
    : definition_(std::move(definition)), backing_(std::move(backing)), ple_(std::move(ple)),
      storage_stats_(backing_.stats()), bound_(std::move(bound)), banks_(std::move(banks)) {
    if (const auto* table = std::get_if<DevicePleTable>(&ple_); table && table->backing) {
        const auto& ext = table->backing->stats();
        storage_stats_.device_capacity_bytes += ext.device_capacity_bytes;
        storage_stats_.host_capacity_bytes += ext.host_capacity_bytes;
        storage_stats_.registered_host_bytes += ext.registered_host_bytes;
        storage_stats_.file_bytes += ext.file_bytes;
        storage_stats_.read_bytes += ext.read_bytes;
        storage_stats_.h2d_bytes += ext.h2d_bytes;
        storage_stats_.upload_seconds += ext.upload_seconds;
        storage_stats_.device_object_count += ext.device_object_count;
        storage_stats_.host_object_count += ext.host_object_count;
        storage_stats_.peak_staging_bytes =
            std::max(storage_stats_.peak_staging_bytes, ext.peak_staging_bytes);
    }
}

ModelShard::~ModelShard() = default;

ple::disk::TableGeometry ModelShard::ple_disk_geometry() const noexcept {
    const auto* table = std::get_if<std::shared_ptr<const ple::disk::Table>>(&ple_);
    return table ? (*table)->geometry() : ple::disk::TableGeometry{};
}

std::size_t ModelShard::metadata_bytes() const {
    const auto* table = std::get_if<DevicePleTable>(&ple_);
    auto bytes        = table ? table->decode.size() : 0;
    for (const auto& bank : local_banks_) bytes += bank.bytes();
    return bytes;
}

} // namespace ninfer::models::qwen4
