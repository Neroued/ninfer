#pragma once

#include "ninfer/core/device.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer {

enum class MemoryAllocCategory : std::uint8_t {
    Zone1Weights = 0,
    Zone1ExpertCache,
    Zone2Workspace,
    Zone2AuxAndMeta,
    Zone2VisionOutput,
    Zone2BackendStaging,
    Zone3ContextArena,
};

// Orthogonal user-facing memory policy (maps 1:1 to CLI flags and TOML [memory] table).
struct MemoryPolicyConfig {
    // Total process GPU memory ceiling (mutually exclusive; both 0 = auto).
    double gpu_memory_utilization    = 0.0; // 0 = auto; otherwise in (0.0, 1.0]
    std::size_t gpu_memory_budget    = 0;   // 0 = auto/unbounded; explicit total process GPU cap

    // L3 Unified Context Arena (Zone 3 Device) explicit cap (0 = auto fill remaining budget).
    std::size_t kv_cache_budget      = 0;

    // Startup fail-fast SLA guardrail: minimum KV token capacity required in Zone 3 (0 = disabled).
    std::uint32_t min_kv_tokens      = 0;

    // L3 Host Tier-2 Context Arena per-rank (default 0 = off).
    bool host_cache_auto             = false;
    std::size_t host_cache_budget    = 0;

    // Minimum free /proc/meminfo MemAvailable preserved on host (0 = auto: clamp(3% * MemTotal, 2GiB, 6GiB)).
    // Strictly protects Host RAM on discrete GPUs (0 bytes deducted from VRAM), and OS headroom on unified SoCs.
    std::size_t host_memory_reserve  = 0;

    // Local MoE host-offload GPU ExpertCache (default 0 = off).
    bool expert_cache_auto           = false;
    std::size_t expert_cache_budget  = 0;

    // Stage-0 Vision GPU budget (0 = physical auto-sizing within remaining GPU budget).
    std::size_t vision_memory_budget = 0;

    // Rank-0 CPU media preprocess LRU cache (default 512 MiB; 0 = off).
    std::size_t media_cache_bytes    = std::size_t{512} << 20;

    // Validates orthogonality & range invariants; throws std::invalid_argument on conflict.
    void validate() const;

    [[nodiscard]] bool offload_moe_requested() const noexcept {
        return expert_cache_auto || expert_cache_budget > 0U;
    }
};

// Physics-derived specification of CUDA/CoreX graphs to be pre-captured during startup warmup.
struct GraphCaptureMemorySpec {
    bool enabled                           = false;
    std::uint32_t local_layers             = 0;
    std::uint32_t full_trunk_graphs        = 0;
    std::uint32_t zero_source_trunk_graphs = 0;
    std::uint32_t segmented_layer_graphs   = 0;
    std::uint32_t lightweight_head_graphs  = 0;
};

// Smooth, cliff-free physical reserve derivations.
[[nodiscard]] std::size_t estimate_graph_driver_reserve(const GraphCaptureMemorySpec& spec) noexcept;
[[nodiscard]] std::size_t auto_device_safety_margin(std::size_t physical_device_bytes,
                                                    bool shared_physical_memory = false) noexcept;
[[nodiscard]] std::size_t auto_host_os_reserve(std::size_t system_total_bytes) noexcept;

struct Zone3PlanRequest {
    std::size_t pending_backend_staging_device = 0;
    std::size_t pending_backend_staging_host   = 0;
    GraphCaptureMemorySpec graph_spec{};
    std::size_t min_zone3_device_bytes         = 0;
    bool requires_host_direct                  = false;
};

struct Zone3PlanResult {
    std::size_t device_bytes               = 0; // Always a multiple of context::kChunkBytes (2 MiB)
    std::size_t host_bytes                 = 0; // Always a multiple of context::kChunkBytes (2 MiB)
    std::size_t graph_driver_reserve_bytes = 0;
    std::size_t safety_margin_bytes        = 0;
    std::size_t pre_zone3_consumed_device  = 0;
    std::size_t comm_and_retained_device   = 0;
    std::size_t unallocated_tail_device    = 0;
};

struct MemoryBudgetReport {
    bool shared_physical_memory            = false;
    std::uint32_t local_ranks_on_node      = 1;
    std::size_t physical_device_total      = 0;
    std::size_t physical_host_total        = 0;
    std::size_t initial_device_available   = 0;
    std::size_t initial_host_available     = 0;
    std::size_t host_os_reserve_bytes      = 0;
    std::size_t node_media_cache_bytes     = 0;
    std::size_t requested_device_ceiling   = 0;
    std::size_t device_ceiling_bytes       = 0;
    bool ceiling_clamped_by_available      = false;
    std::size_t per_rank_host_budget_bytes = 0;

    // Tracked owned Device allocations
    std::size_t zone1_weights_device       = 0;
    std::size_t zone1_expert_cache_device  = 0;
    std::size_t zone2_workspace_device     = 0;
    std::size_t zone2_aux_and_meta_device  = 0;
    std::size_t zone2_vision_output_device = 0;
    std::size_t zone2_backend_staging_dev  = 0;
    std::size_t zone3_device_bytes         = 0;

    // Tracked owned Host allocations (pinned + rank-0 media cache tracked separately above)
    std::size_t zone1_weights_host         = 0;
    std::size_t zone1_expert_cache_host    = 0;
    std::size_t zone2_aux_and_meta_host    = 0;
    std::size_t zone2_backend_staging_host = 0;
    std::size_t zone3_host_bytes           = 0;

    // Measured driver / comm / warmup accounting
    std::size_t pre_zone3_consumed_device  = 0;
    std::size_t comm_and_retained_device   = 0;
    std::size_t graph_driver_reserve_bytes = 0;
    std::size_t safety_margin_bytes        = 0;

    // Post-warmup reconciliation
    bool post_warmup_reconciled            = false;
    std::int64_t warmup_driver_growth_dev  = 0;
    std::int64_t total_consumed_device     = 0;
    std::size_t final_device_available     = 0;
    std::size_t final_host_available       = 0;
    std::size_t device_budget_overage      = 0;
    std::size_t host_os_reserve_shortfall  = 0;

    [[nodiscard]] std::size_t tracked_device_total() const noexcept;
    [[nodiscard]] std::size_t tracked_host_total() const noexcept;
    [[nodiscard]] std::string format_summary() const;
};

// Single-anchor, model-agnostic startup memory ledger covering Device VRAM, Host RAM,
// and Unified Memory (UMA) SoCs with multi-rank same-host fairness and post-warmup auditing.
class StartupMemoryPlanner {
public:
    StartupMemoryPlanner(DeviceMemorySnapshot initial_snapshot, const MemoryPolicyConfig& policy,
                         std::uint32_t local_ranks_on_node = 1,
                         bool owns_node_media_cache        = true);

    void record_device_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept;
    void record_host_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept;

    // Validates that tracked host allocations + additional_bytes stay within this rank's
    // fair share of node Host RAM (protecting host_os_reserve across concurrent local ranks).
    void validate_host_alloc(std::string_view label, std::size_t additional_bytes) const;

    // Remaining Device budget inside device_ceiling available for optional pools (e.g. VisionOutputPool),
    // strictly preserving pending_fixed_device + graph_reserve + safety_margin + min_zone3_device_bytes.
    [[nodiscard]] std::size_t
    available_device_for_optional(DeviceMemorySnapshot current, std::size_t pending_fixed_device,
                                  const GraphCaptureMemorySpec& graph_spec,
                                  std::size_t min_zone3_device_bytes) const noexcept;

    // Auto-sizes MoE offload GPU ExpertCache inside device_ceiling while keeping Zone 3 viable
    // (preserving max(min_zone3_device_bytes, kv_cache_budget) + 25% headroom when kv_cache_budget==0).
    [[nodiscard]] std::size_t plan_auto_expert_cache(DeviceMemorySnapshot current,
                                                     std::size_t total_expert_payload_bytes,
                                                     std::size_t pending_fixed_device,
                                                     const GraphCaptureMemorySpec& graph_spec,
                                                     std::size_t min_zone3_device_bytes) const;

    // Phase 2: Computes Zone 3 Device and Host arena sizes from real pre-Zone-3 snapshot.
    [[nodiscard]] Zone3PlanResult plan_zone3(DeviceMemorySnapshot pre_zone3,
                                             const Zone3PlanRequest& req);

    // Records final multi-rank-synced Zone 3 allocations and verifies min_zone3_device_bytes.
    void finalize_zone3(std::size_t synced_device_bytes, std::size_t synced_host_bytes,
                        std::size_t min_zone3_device_bytes);

    // Measure driver growth and OS headroom. A graph capture that exceeds the device
    // ceiling fails startup with the measured deficit, preserving the agreed Zone 3 size.
    void reconcile_post_warmup(DeviceMemorySnapshot post_zone3, DeviceMemorySnapshot post_warmup);

    [[nodiscard]] const MemoryBudgetReport& report() const noexcept { return report_; }
    [[nodiscard]] const MemoryPolicyConfig& policy() const noexcept { return policy_; }

private:
    [[nodiscard]] std::size_t remaining_device_budget(DeviceMemorySnapshot current) const noexcept;

    DeviceMemorySnapshot initial_{};
    MemoryPolicyConfig policy_{};
    MemoryBudgetReport report_{};
};

} // namespace ninfer
