#pragma once

#include "models/common/moe/distributed_moe.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::models::moe::detail {

void validate_config(const DistributedMoeConfig& cfg);

[[nodiscard]] std::size_t a2a_max_peer_bytes(const DistributedMoeConfig& cfg,
                                             std::uint32_t chunk_cap,
                                             ops::EpWireFormat wire_fmt) noexcept;

[[nodiscard]] ops::MoeTokenValidity slice_chunk_validity(ops::MoeTokenValidity validity,
                                                         std::uint32_t offset,
                                                         std::uint32_t take);

[[nodiscard]] DistributedMoeMemory plan_a2a_memory_bytes(const DistributedMoeConfig& cfg);
[[nodiscard]] DistributedMoeMemory plan_agrs_memory_bytes(const DistributedMoeConfig& cfg);

#if NINFER_ENABLE_DISTRIBUTED
[[nodiscard]] bool compute_tbo_allowed(const distributed::Group& group,
                                       const DeviceContext& device) noexcept;

// Uploads primary owner tables (if owner_tables.data != nullptr) and per-layer local expert masks
// onto device memory using `device.stream()` without synchronizing.
void upload_expert_tables(const DistributedMoeConfig& cfg, MemorySpan owner_tables,
                          MemorySpan local_masks, DeviceContext& device);

void run_shared_expert(const DistributedMoeConfig& cfg, const Tensor& hidden,
                       const DistributedMoeLayerInputs& inputs, float* shared_coeff_p,
                       std::byte* shared_out_p, MemoryArena& ws, CudaExecutionView exec);

[[nodiscard]] std::unique_ptr<DistributedMoeBackend>
make_device_varlen_a2a_backend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                               DeviceContext& device);

[[nodiscard]] std::unique_ptr<DistributedMoeBackend>
make_dense_agrs_backend(const DistributedMoeConfig& cfg, const distributed::Group& group,
                        DeviceContext& device);
#endif

} // namespace ninfer::models::moe::detail
