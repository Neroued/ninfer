#pragma once

#include "ninfer/core/device.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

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
    // Absent uses the device profile. An explicit zero disables the target.
    std::optional<std::size_t> device_headroom{};
    std::optional<std::size_t> host_headroom{};
    std::size_t device_memory_budget = 0; // 0 = auto/unbounded; explicit total process GPU cap

    // L3 Unified Context Arena (Zone 3 Device) explicit cap (0 = auto fill remaining budget).
    std::size_t kv_cache_budget = 0;

    // Startup fail-fast SLA guardrail: minimum KV token capacity required in Zone 3 (0 = disabled).
    std::uint32_t min_kv_tokens = 0;

    // L3 Host Tier-2 Context Arena per-rank (default 0 = off).
    bool host_cache_auto          = false;
    std::size_t host_cache_budget = 0;

    // Local MoE host-offload GPU ExpertCache (default 0 = off).
    bool expert_cache_auto          = false;
    std::size_t expert_cache_budget = 0;

    // Stage-0 Vision GPU budget (0 = physical auto-sizing within remaining GPU budget).
    std::size_t vision_memory_budget = 0;

    // Per-producer CPU media preprocess LRU cache (auto 512 MiB discrete, 0 unified or text-only).
    std::optional<std::size_t> media_cache_bytes{};

    // Validates orthogonality & range invariants; throws std::invalid_argument on conflict.
    void validate() const;

    [[nodiscard]] bool offload_moe_requested() const noexcept {
        return expert_cache_auto || expert_cache_budget > 0U;
    }
};

// Specification of execution graphs to be pre-captured during startup warmup.
struct GraphCaptureMemorySpec {
    bool enabled                           = false;
    std::uint32_t local_layers             = 0;
    std::uint32_t full_trunk_graphs        = 0;
    std::uint32_t zero_source_trunk_graphs = 0;
    std::uint32_t segmented_layer_graphs   = 0;
    std::uint32_t lightweight_head_graphs  = 0;
    std::size_t min_graph_executable_bytes = 0;
};

[[nodiscard]] std::size_t
estimate_graph_driver_reserve(const GraphCaptureMemorySpec& spec,
                              const GraphMemoryModel& model = {}) noexcept;

struct Zone3PlanRequest {
    std::size_t pending_backend_staging_device = 0;
    std::size_t pending_backend_staging_host   = 0;
    GraphCaptureMemorySpec graph_spec{};
    std::size_t min_zone3_device_bytes = 0;
    bool requires_host_direct          = false;
};

// Snapshot availability already reflects tracked allocations. Pending bytes still need backing.
struct NodeRankMemoryProposal {
    std::uint64_t device_pool_id          = 0;
    bool shared_physical_memory           = false;
    std::uint32_t page_table_overhead_ppm = 0;
    std::size_t device_available          = 0;
    std::size_t host_available            = 0;
    std::size_t device_headroom           = 0;
    std::size_t host_headroom             = 0;
    std::size_t runtime_init_reserve      = 0;
    std::size_t node_media_cache          = 0;
    std::size_t pending_device            = 0;
    std::size_t pending_host              = 0;
    std::size_t graph_reserve             = 0;
    std::size_t measured_growth           = 0;
    std::size_t tracked_device            = 0;
    std::size_t tracked_host              = 0;
    std::size_t shared_node_host          = 0;
    std::size_t device_memory_budget         = 0;
    std::size_t kv_cache_budget           = 0;
    std::size_t min_zone3_device_bytes    = 0;
    std::size_t host_cache_budget         = 0;
    bool host_cache_auto                  = false;
    bool requires_host_direct             = false;

    bool operator==(const NodeRankMemoryProposal&) const = default;
};

struct Zone3PlanResult {
    std::size_t device_bytes               = 0;
    std::size_t host_bytes                 = 0;
    std::size_t graph_driver_reserve_bytes = 0;
    std::size_t comm_and_retained_device   = 0;
    std::uint32_t device_pool_ranks        = 1;
};

// Results follow the node-local rank order of the proposals.
[[nodiscard]] std::vector<Zone3PlanResult>
solve_node_pool_budgets(std::span<const NodeRankMemoryProposal> ranks);

struct MemoryBudgetReport {
    bool shared_physical_memory            = false;
    std::uint32_t local_ranks_on_node      = 1;
    std::size_t physical_device_total      = 0;
    std::size_t physical_host_total        = 0;
    std::size_t initial_device_available   = 0;
    std::size_t initial_host_available     = 0;
    std::size_t device_headroom_bytes      = 0;
    std::size_t host_headroom_bytes        = 0;
    std::size_t runtime_init_reserve_bytes = 0;
    std::size_t page_table_overhead_bytes  = 0;
    std::size_t shared_node_host_bytes     = 0;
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

    // Tracked owned Host allocations (pinned allocations, with each producer media cache tracked separately above)
    std::size_t zone1_weights_host         = 0;
    std::size_t zone1_expert_cache_host    = 0;
    std::size_t zone2_aux_and_meta_host    = 0;
    std::size_t zone2_backend_staging_host = 0;
    std::size_t zone3_host_bytes           = 0;

    // Measured driver / comm / warmup accounting
    std::size_t pre_zone3_consumed_device  = 0;
    std::size_t comm_and_retained_device   = 0;
    std::size_t graph_driver_reserve_bytes = 0;

    // Post-initialization or post-warmup audit
    bool post_warmup_reconciled           = false;
    std::int64_t warmup_driver_growth_dev = 0;
    std::int64_t physical_device_growth   = 0;
    std::size_t process_device_usage      = 0;
    std::size_t final_device_available    = 0;
    std::size_t final_host_available      = 0;
    std::size_t device_budget_overage     = 0;
    std::size_t device_headroom_shortfall = 0;
    std::size_t host_headroom_shortfall   = 0;

    [[nodiscard]] std::size_t tracked_device_total() const noexcept;
    [[nodiscard]] std::size_t tracked_host_total() const noexcept;
    [[nodiscard]] std::string format_summary() const;
};

// Single-anchor, model-agnostic startup memory ledger covering Device VRAM, Host RAM,
// and Unified Memory (UMA) SoCs with multi-rank same-host fairness and post-warmup auditing.
class StartupMemoryPlanner {
public:
    StartupMemoryPlanner(
        DeviceMemorySnapshot initial_snapshot, const MemoryPolicyConfig& policy,
        const DeviceMemoryProfile& profile = DeviceMemoryProfile::dedicated_discrete(),
        std::uint32_t local_ranks_on_node = 1, bool owns_node_media_cache = true);

    void record_device_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept;
    void record_host_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept;

    void validate_host_alloc(std::string_view label, std::size_t additional_bytes) const;
    [[nodiscard]] std::size_t available_node_host(std::size_t available) const noexcept;
    void validate_shared_node_host_alloc(std::string_view label, std::size_t bytes) const;
    void record_shared_node_host_alloc(std::size_t bytes) noexcept;

    [[nodiscard]] std::size_t
    available_device_for_optional(DeviceMemorySnapshot current, std::size_t pending_fixed_device,
                                  const GraphCaptureMemorySpec& graph_spec,
                                  std::size_t min_zone3_device_bytes) const noexcept;

    // Preserve the explicit Zone 3 budget, or at least a quarter of the available pool.
    [[nodiscard]] std::size_t plan_auto_expert_cache(DeviceMemorySnapshot current,
                                                     std::size_t total_expert_payload_bytes,
                                                     std::size_t pending_fixed_device,
                                                     const GraphCaptureMemorySpec& graph_spec,
                                                     std::size_t min_zone3_device_bytes) const;

    [[nodiscard]] NodeRankMemoryProposal propose_zone3(DeviceMemorySnapshot snapshot,
                                                       const Zone3PlanRequest& req) const noexcept;
    [[nodiscard]] Zone3PlanResult plan_zone3(std::span<const NodeRankMemoryProposal> ranks,
                                             std::uint32_t local_rank_index);
    [[nodiscard]] Zone3PlanResult plan_zone3(DeviceMemorySnapshot pre_zone3,
                                             const Zone3PlanRequest& req);

    // Records final multi-rank-synced Zone 3 allocations and verifies min_zone3_device_bytes.
    void finalize_zone3(std::size_t synced_device_bytes, std::size_t synced_host_bytes,
                        std::size_t min_zone3_device_bytes);

    void audit_post_init(DeviceMemorySnapshot post_zone3);
    void reconcile_post_warmup(DeviceMemorySnapshot post_zone3, DeviceMemorySnapshot post_warmup,
                               std::size_t released_per_rank = 0);

    [[nodiscard]] const MemoryBudgetReport& report() const noexcept { return report_; }

    [[nodiscard]] const MemoryPolicyConfig& policy() const noexcept { return policy_; }

private:
    void audit(DeviceMemorySnapshot snapshot);
    [[nodiscard]] std::size_t host_share(std::size_t shared) const noexcept;

    DeviceMemoryProfile profile_;
    std::uint32_t device_pool_ranks_ = 1;
    DeviceMemorySnapshot initial_{};
    MemoryPolicyConfig policy_{};
    MemoryBudgetReport report_{};
};

} // namespace ninfer
