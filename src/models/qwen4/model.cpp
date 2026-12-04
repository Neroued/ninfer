#include "models/qwen4/model.h"

namespace ninfer::models::qwen4 {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> bound,
                       std::vector<ExpertBankSource> banks, PleTable ple)
    : definition_(std::move(definition)), backing_(std::move(backing)), ple_(std::move(ple)),
      bound_(std::move(bound)), banks_(std::move(banks)) {}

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
