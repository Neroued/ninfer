#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/common/moe/dispatch_policy.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/moe_ep.h"

#if NINFER_ENABLE_DISTRIBUTED
#    include "distributed/communication.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::moe {

enum class DistributedMoeRouterKind : std::uint8_t { SoftmaxGated, SigmoidBiased };
enum class DistributedMoeSharedKind : std::uint8_t { None, GatedShared, UnscaledShared };

struct DistributedMoeConfig {
    std::uint32_t hidden            = 0;
    std::uint32_t experts           = 0;
    std::uint32_t top_k             = 0;
    std::uint32_t max_local_tokens  = 0;
    DistributedMoeRouterKind router = DistributedMoeRouterKind::SoftmaxGated;
    DistributedMoeSharedKind shared = DistributedMoeSharedKind::GatedShared;
    MoeDispatchPolicy::RankGeometry geometry;
    // Per-local-layer expert placement tables (size == local_layers, or size 1 if identical).
    std::vector<ExpertPlacementTable> layer_placements;
};

struct DistributedMoeMemory {
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
};

struct DistributedMoeWorkspaceSpec {
    DistributedMoeRouterKind router = DistributedMoeRouterKind::SoftmaxGated;
    DistributedMoeSharedKind shared = DistributedMoeSharedKind::GatedShared;
    ops::RoutedSwiGLUProfile routed;
    ops::SwiGLUProfile shared_profile{};
    ops::SigmoidRouteProfile sigmoid_route{};
};

// Model-agnostic per-layer inputs for distributed EP execution across both SoftmaxGated
// (Qwen4Exp) and SigmoidBiased (GLM5Next) MoE families.
struct DistributedMoeLayerInputs {
    ops::RoutedSwiGLUProfile routed_profile;
    ops::CudaSwiGLUExperts experts;
    Weight control;
    ops::SigmoidRouteProfile sigmoid_route{}; // used when router == SigmoidBiased
    Tensor correction_bias;                   // used when router == SigmoidBiased
    ops::SwiGLUProfile shared_profile{};      // used when shared == UnscaledShared
    ops::SwiGLUWeights shared_weights;        // used when shared != None
};

[[nodiscard]] std::size_t distributed_moe_max_peer_bytes(const DistributedMoeConfig&);
[[nodiscard]] DistributedMoeMemory distributed_moe_memory_bytes(const DistributedMoeConfig&);
// Peak transient MemoryArena bytes required by execute() / execute_zero_source() across
// local routing, routed_swiglu(MaskOnes) over up to max_recv_tokens, and optional shared expert.
[[nodiscard]] std::size_t
distributed_moe_workspace_bytes(const DistributedMoeWorkspaceSpec& spec,
                                std::int32_t min_local_tokens, std::int32_t max_local_tokens,
                                std::int32_t max_recv_tokens);

#if NINFER_ENABLE_DISTRIBUTED
[[nodiscard]] distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig&);
#endif

// Hardware-agnostic distributed EP MoE backend interface (L2 device-driven baseline,
// zero Host sync, 100% CUDA Graph capturable). Transient routed_swiglu/router/shared scratch
// is borrowed from the caller's main MemoryArena so EP scaling does not retain private workspaces.
class DistributedMoeBackend {
public:
    virtual ~DistributedMoeBackend() = default;

    [[nodiscard]] virtual DistributedMoeMemory memory() const noexcept = 0;

    // Executes one MoE layer for local_tokens > 0 (routing -> device-driven deduplicated pack
    // -> L2 device-driven variable A2A dispatch -> native tuned routed_swiglu -> zero-copy L2
    // combine A2A -> optional shared expert + epilogue).
    // `max_peer_tokens` bounds tokens contributed by any single remote peer (0 = cfg.max_local_tokens).
    virtual void execute(std::uint32_t local_layer, const Tensor& hidden,
                         const DistributedMoeLayerInputs& inputs, ops::MoeEpilogue epilogue,
                         Tensor& output, ops::MoeTokenValidity validity, MemoryArena& workspace,
                         CudaExecutionView execution, std::uint32_t max_peer_tokens = 0) = 0;

    // Participates in the exact same EP collective protocol with T_local == 0 without touching
    // any sequence KV/State/hidden/output tensors (safe under ZeroSource and 0-token cached prefill).
    virtual void execute_zero_source(std::uint32_t local_layer,
                                     const DistributedMoeLayerInputs& inputs,
                                     MemoryArena& workspace, CudaExecutionView execution,
                                     std::uint32_t max_peer_tokens = 0) = 0;
};

#if NINFER_ENABLE_DISTRIBUTED
[[nodiscard]] std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig&, const distributed::Group& expert_group,
                               DeviceContext&);
#endif

} // namespace ninfer::models::moe
