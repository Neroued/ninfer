#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "distributed/topology.h"
#include "models/common/moe/dispatch_policy.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/moe_ep.h"

#if NINFER_ENABLE_DISTRIBUTED
#    include "distributed/communication.h"
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::moe {

enum class DistributedMoeRouterKind : std::uint8_t { SoftmaxGated, SigmoidBiased };
enum class DistributedMoeSharedKind : std::uint8_t { None, GatedShared, UnscaledShared };

enum class MoeBackendKind : std::uint8_t {
    DeviceVarlenA2A = 0,
    DenseAgRs       = 1,
    Custom          = 2,
};

enum class MoeBackendPolicy : std::uint8_t {
    Auto            = 0,
    DeviceVarlenA2A = 1,
    DenseAgRs       = 2,
    Custom          = 3,
};

enum class EpWirePolicy : std::uint8_t {
    Auto    = 0,
    Bf16    = 1,
    Fp8E4m3 = 2,
};

inline constexpr std::uint32_t kDefaultDistributedMoeMaxChunkTokens = 512;

struct DistributedMoeConfig {
    std::uint32_t hidden            = 0;
    std::uint32_t experts           = 0;
    std::uint32_t top_k             = 0;
    std::uint32_t max_local_tokens  = 0;
    // Bounded internal chunk width to prevent O(EP * prefill_chunk * H) persistent VRAM explosion.
    // Decode batches (<= max_chunk_tokens) execute in a single Graph-capturable chunk.
    std::uint32_t max_chunk_tokens  = kDefaultDistributedMoeMaxChunkTokens;
    DistributedMoeRouterKind router = DistributedMoeRouterKind::SoftmaxGated;
    DistributedMoeSharedKind shared = DistributedMoeSharedKind::GatedShared;
    MoeBackendPolicy backend_policy = MoeBackendPolicy::Auto;
    // Optional explicit backend name ("auto", "varlen_a2a", "dense_ag_rs", or any custom
    // registered backend name such as "packed_fp8_ag_rs"). Takes precedence when non-empty
    // and not "auto".
    std::string backend_name        = "auto";
    EpWirePolicy wire_policy        = EpWirePolicy::Auto;
    // Set true when routed expert weights are quantized (FP8/NVFP4) so EpWirePolicy::Auto
    // enables per-128-group FP8 E4M3 Dispatch wire compression (~48% bandwidth savings).
    bool routed_weights_quantized   = false;
    // Optional private scratch budget for concurrent Shared-Expert || Comm stream overlap.
    // 0 runs Shared Expert serially on the caller workspace with zero extra VRAM.
    std::size_t shared_workspace_bytes = 0;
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

// Resolves bounded chunk capacity for a token budget (<= max_local_tokens).
[[nodiscard]] constexpr std::uint32_t distributed_moe_chunk_capacity(
    std::uint32_t max_local_tokens,
    std::uint32_t max_chunk_tokens = kDefaultDistributedMoeMaxChunkTokens) noexcept {
    if (!max_local_tokens) return 0U;
    if (!max_chunk_tokens) return max_local_tokens;
    return max_local_tokens < max_chunk_tokens ? max_local_tokens : max_chunk_tokens;
}

[[nodiscard]] inline std::uint32_t
distributed_moe_chunk_capacity(const DistributedMoeConfig& cfg) noexcept {
    return distributed_moe_chunk_capacity(cfg.max_local_tokens, cfg.max_chunk_tokens);
}

// Resolves effective wire format (BF16 vs per-128-group FP8 E4M3) for DeviceVarlenA2A.
[[nodiscard]] ops::EpWireFormat
resolve_distributed_moe_wire_format(const DistributedMoeConfig& cfg) noexcept;

// Minimum CU/SM count required before Two-Batch Overlap (TBO) is permitted (prevents CU
// thrashing on low-CU hardware such as 20-CU Spark / target chips).
inline constexpr std::uint32_t kMoeTboMinComputeUnits = 48;

[[nodiscard]] constexpr bool should_enable_moe_tbo(std::uint32_t compute_units,
                                                   std::uint32_t chunk_tokens) noexcept {
    return compute_units >= kMoeTboMinComputeUnits && chunk_tokens >= 256U;
}

class DistributedMoeBackend;

#if NINFER_ENABLE_DISTRIBUTED
// Pluggable distributed MoE backend factory descriptor (allows Track B platform backends such as
// PackedFp8AgRsMoeBackend to register without modifying models/ or runtime/).
struct DistributedMoeBackendDescriptor {
    std::string name;
    // If true, Auto selection prefers this backend over the built-in DenseAgRsReferenceBackend
    // whenever the bandwidth-ratio model selects the AgRs family and `supports(cfg, fabric)` holds.
    bool auto_prefer_for_agrs = false;
    // Optional effective AG+RS wire bytes per element for bandwidth-ratio auto-selection
    // (default 4.0 = BF16 AG + BF16 RS; e.g. 3.03 for FP8 AG + BF16 RS).
    double agrs_wire_bytes_per_elem = 4.0;
    std::function<bool(const DistributedMoeConfig&, const distributed::GroupFabricProfile&)>
        supports;
    std::function<DistributedMoeMemory(const DistributedMoeConfig&)> memory_bytes;
    std::function<distributed::GroupRequirements(distributed::GroupId, const DistributedMoeConfig&)>
        group_requirements;
    std::function<std::unique_ptr<DistributedMoeBackend>(const DistributedMoeConfig&,
                                                         const distributed::Group&, DeviceContext&)>
        create;
};

void register_distributed_moe_backend(DistributedMoeBackendDescriptor descriptor);
void unregister_distributed_moe_backend(std::string_view name);
[[nodiscard]] bool has_registered_distributed_moe_backend(std::string_view name);

// Resolves canonical backend name ("varlen_a2a", "dense_ag_rs", or registered custom name).
// Throws std::invalid_argument on unknown explicit backend names.
[[nodiscard]] std::string
select_distributed_moe_backend_name(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric = {});

// Factory selection policy driven purely by hardware GroupFabricProfile + config policy.
[[nodiscard]] MoeBackendKind
select_distributed_moe_backend_kind(const DistributedMoeConfig& cfg,
                                    const distributed::GroupFabricProfile& fabric = {}) noexcept;

[[nodiscard]] distributed::GroupRequirements
distributed_moe_group_requirements(distributed::GroupId group_id, const DistributedMoeConfig& cfg,
                                   const distributed::GroupFabricProfile& fabric = {});
#endif

[[nodiscard]] DistributedMoeMemory
distributed_moe_memory_bytes(const DistributedMoeConfig& cfg,
                             const distributed::GroupFabricProfile& fabric = {});

// Peak transient MemoryArena bytes required by execute() / execute_zero_source() across
// local routing, routed_swiglu(MaskOnes) over up to max_recv_tokens, and optional shared expert.
[[nodiscard]] std::size_t
distributed_moe_workspace_bytes(const DistributedMoeWorkspaceSpec& spec,
                                std::int32_t min_local_tokens, std::int32_t max_local_tokens,
                                std::int32_t max_recv_tokens);

// Protocol-agnostic black-box distributed EP MoE backend interface (zero Host sync,
// 100% CUDA Graph capturable). Model layers supply only semantic hidden/weights/output
// and NEVER know whether execution uses DeviceVarlenA2A, DenseAgRs, or future Track-B IPC.
class DistributedMoeBackend {
public:
    virtual ~DistributedMoeBackend() = default;

    [[nodiscard]] virtual MoeBackendKind backend_kind() const noexcept      = 0;
    [[nodiscard]] virtual ops::EpWireFormat wire_format() const noexcept    = 0;
    [[nodiscard]] virtual std::uint32_t chunk_capacity() const noexcept     = 0;
    [[nodiscard]] virtual bool tbo_allowed() const noexcept                 = 0;
    [[nodiscard]] virtual DistributedMoeMemory memory() const noexcept      = 0;

    // Executes one MoE layer for local_tokens > 0 and writes semantically complete FFN output
    // (Routed + Shared, honoring epilogue and token validity).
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
// Factory creating the optimal DistributedMoeBackend from group.fabric_profile() + config.
[[nodiscard]] std::unique_ptr<DistributedMoeBackend>
create_distributed_moe_backend(const DistributedMoeConfig&, const distributed::Group& expert_group,
                               DeviceContext&);
#endif

} // namespace ninfer::models::moe
