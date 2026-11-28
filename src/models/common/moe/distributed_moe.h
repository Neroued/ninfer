#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/common/moe/dispatch_policy.h"
#include "models/common/moe/execution.h"
#include "ninfer/ops/moe_ep.h"

#if NINFER_ENABLE_DISTRIBUTED
#    include "distributed/communication.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::moe {

struct DistributedMoeConfig {
    std::uint32_t hidden            = 0;
    std::uint32_t experts           = 0;
    std::uint32_t top_k             = 0;
    std::uint32_t max_local_tokens  = 0;
    std::uint32_t chunk_routes      = 8192;
    MoeDispatchPolicy::RankGeometry geometry;
    // Per-local-layer expert placement tables (size == local_layers, or size 1 if identical).
    std::vector<ExpertPlacementTable> layer_placements;
    ops::EpWireCompression compression = ops::EpWireCompression::Bf16;
};

struct DistributedMoeMemory {
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
};

[[nodiscard]] std::size_t distributed_moe_max_peer_bytes(const DistributedMoeConfig&);
[[nodiscard]] DistributedMoeMemory
distributed_moe_memory_bytes(const DistributedMoeConfig&, const ops::RoutedSwiGLUProfile&);
[[nodiscard]] std::size_t
distributed_moe_shared_workspace_bytes(const ops::RoutedSwiGLUProfile&, const ops::SwiGLUProfile&,
                                       std::int32_t min_tokens, std::int32_t max_tokens);

#if NINFER_ENABLE_DISTRIBUTED
[[nodiscard]] distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig&);
#endif

// Hardware-agnostic distributed EP MoE backend interface (L1 EagerVarlen / L2 SymmetricHeap hook).
class DistributedMoeBackend {
public:
    virtual ~DistributedMoeBackend() = default;

    [[nodiscard]] virtual bool supports_cuda_graph() const noexcept = 0;
    [[nodiscard]] virtual DistributedMoeMemory memory() const noexcept = 0;

    // Executes one MoE layer for local_tokens > 0 (routing -> deduplicated varlen dispatch ->
    // Blackwell Tensor Core grouped_expert_swiglu -> local FP32 partial reduce -> varlen combine
    // -> scaled/unscaled shared expert + epilogue).
    virtual void execute(std::uint32_t local_layer, const Tensor& hidden,
                         const Parameters& parameters, ops::MoeEpilogue epilogue, Tensor& output,
                         ops::MoeTokenValidity validity, MemoryArena& workspace,
                         CudaExecutionView execution) = 0;

    // Participates in the exact same EP collective protocol with T_local == 0 without touching
    // any sequence KV/State/hidden/output tensors (safe under ZeroSource and 0-token cached prefill).
    virtual void execute_zero_source(std::uint32_t local_layer, const Parameters& parameters,
                                     MemoryArena& workspace, CudaExecutionView execution) = 0;
};

#if NINFER_ENABLE_DISTRIBUTED
[[nodiscard]] std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig&, const ops::RoutedSwiGLUProfile&,
                               const distributed::Group& expert_group, DeviceContext&);
#endif

} // namespace ninfer::models::moe
