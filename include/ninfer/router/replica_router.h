#pragma once

#include "ninfer/context/types.h"
#include "ninfer/model/remap.h"
#include "ninfer/hash.h"
#include "ninfer/obs/types.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::router {

inline constexpr std::size_t kPrefixIndexShards      = 1024;
inline constexpr std::uint32_t kDefaultMaxRouterSlots = 4096;

// 1,024-shard concurrent prefix/media bitmap index with dynamic 64-bit word slicing
// (supports 1,024+ / 4,096+ cluster slots), sampled LRU eviction, and strict contiguous
// prefix scoring (early-exits once all active slots miss).
class ShardedPrefixIndex {
public:
    explicit ShardedPrefixIndex(std::size_t max_entries_per_shard = 16384);
    ~ShardedPrefixIndex();

    ShardedPrefixIndex(const ShardedPrefixIndex&)            = delete;
    ShardedPrefixIndex& operator=(const ShardedPrefixIndex&) = delete;

    void apply_delta(std::uint32_t slot_id, const context::PrefixDelta& delta);
    void set_present(std::uint32_t slot_id, Hash128 key, context::StorageTier tier,
                     context::KvProvenance provenance = context::KvProvenance::Exact);
    void clear_present(std::uint32_t slot_id, Hash128 key, context::StorageTier tier);

    // Synchronously clears all bits belonging to slot_id across all shards.
    void clear_slot(std::uint32_t slot_id);
    // Clears a contiguous shard range [begin_shard, end_shard) for incremental/batched cleanup.
    void clear_slot_range(std::uint32_t slot_id, std::size_t begin_shard, std::size_t end_shard);

    // Unordered key hit scoring (e.g., multimodal hashes or independent block presence queries).
    void score_keys(std::span<const Hash128> keys, std::span<std::uint32_t> device_hits,
                    std::span<std::uint32_t> host_hits) const;

    // Strict contiguous prefix hit scoring: once a slot misses block k (neither Device nor Host),
    // subsequent blocks k+1.. are not counted for that slot. Early-exits when no slot remains.
    void score_prefix_keys(std::span<const Hash128> keys, std::span<std::uint32_t> device_hits,
                           std::span<std::uint32_t> host_hits,
                           bool require_exact_swa = false) const;
    [[nodiscard]] std::size_t approx_only_entries() const noexcept;

    [[nodiscard]] std::size_t total_entries() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct DiscoveredEndpoint {
    std::string instance_id;
    std::uint64_t incarnation_epoch = 1;
    std::string host                = "127.0.0.1";
    std::uint16_t port              = 0;
    ServingRole role                = ServingRole::Unified;
    std::string model_id;
    Hash128 kv_abi_fingerprint{};
    Locality locality{};
    std::uint32_t coupled_ep_domain_id = 0;
    std::string length_pool_tag;
    Hash128 logical_abi_fingerprint{};
    std::size_t kv_bytes_per_block = 0;
    std::size_t state_bytes        = 0;
    bool supports_exact_swa                = true;
    model::PdHandoffMode pd_handoff_mode   = model::PdHandoffMode::FullState;
    std::uint32_t extra_decode_tail_tokens = 0;
};

// Thin pluggable discovery seam (default StaticDiscoveryProvider; zero mandatory external daemon).
class DiscoveryProvider {
public:
    using ChangeCallback         = std::function<void(std::vector<DiscoveredEndpoint>)>;
    virtual ~DiscoveryProvider() = default;

    [[nodiscard]] virtual std::vector<DiscoveredEndpoint> list_endpoints() const = 0;
    virtual void set_on_change(ChangeCallback cb)                                = 0;
};

class StaticDiscoveryProvider final : public DiscoveryProvider {
public:
    explicit StaticDiscoveryProvider(std::vector<DiscoveredEndpoint> initial = {});
    ~StaticDiscoveryProvider() override;

    void upsert(DiscoveredEndpoint ep);
    bool remove(std::string_view instance_id);

    [[nodiscard]] std::vector<DiscoveredEndpoint> list_endpoints() const override;
    void set_on_change(ChangeCallback cb) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Each ordered mux connection has its own source. Acknowledgements must never
// cover work still in transit on another socket or from another router.
struct PrefillDispatch {
    std::uint64_t source = 0;
    std::uint64_t seq    = 0;
    bool operator==(const PrefillDispatch&) const noexcept = default;
};

struct ReplicaTelemetry {
    bool healthy                          = true;
    bool draining                         = false;
    std::uint32_t active_requests         = 0;
    std::uint32_t max_prefill_concurrency = 32;
    std::uint64_t queued_prefill_tokens   = 0;
    std::uint32_t importing_count         = 0;
    std::uint32_t max_concurrent_imports  = 8;
    std::size_t importing_bytes           = 0;
    std::uint32_t active_export_leases    = 0;
    std::uint32_t max_export_leases       = 64;
    std::size_t device_avail_bytes        = 0;
    // Available HostDirect KV capacity (0 when the model has no HostDirect tracks).
    std::size_t host_avail_bytes          = 0;
    std::size_t device_evictable_bytes    = 0;
    double peak_kv_utilization            = 0.0;
    double decode_step_ms                 = 0.0;
    // Worker service time per computed token. Zero inherits the cluster median or configured prior.
    double prefill_ms_per_token           = 0.0;
    std::uint64_t sample_seq              = 0;
    std::uint64_t acked_export_seq        = 0;
};

struct ReplicaSnapshotEntry {
    std::uint32_t slot_id = 0;
    DiscoveredEndpoint endpoint{};
    ReplicaTelemetry telemetry{};
    // Router-local optimistic reservations (populated on snapshot() view; hot path reads atomics).
    std::uint32_t router_prefill_active      = 0;
    std::uint64_t router_prefill_tokens      = 0;
    std::uint32_t router_decode_active       = 0;
    std::size_t router_decode_reserved_bytes = 0;
    std::size_t router_importing_bytes       = 0;
    std::uint32_t router_leases              = 0;
};

struct ClusterSnapshot {
    std::uint64_t revision  = 0;
    std::uint32_t max_slot  = 0;
    std::vector<ReplicaSnapshotEntry> replicas{};
};

struct ReplicaRouterConfig {
    // Physical cost model defaults (all in ms / bytes-per-ms for apples-to-apples comparison).
    double prefill_ms_per_token              = 0.015;
    double host_promote_ms_per_block         = 0.15;
    double default_intra_clique_bw_bpms      = 40.0 * 1024.0 * 1024.0;
    double default_inter_node_bw_bpms        = 4.0 * 1024.0 * 1024.0;
    double pd_handoff_overhead_ms            = 1.5;
    double cross_clique_penalty_ms           = 2.0;
    double decode_active_load_weight_ms      = 4.0;
    double ep_skew_penalty_ms                = 3.0;
    double mm_hash_affinity_bonus_ms         = 4.0;
    double decode_itl_slo_ms                 = 40.0;
    double unified_bypass_bonus_ms           = 2.5;
    double optimistic_budget_scale           = 0.90;
    double ewma_bw_alpha                     = 0.25;
    std::size_t min_bw_sample_bytes          = 4ULL * 1024 * 1024;
    double min_bw_prior_ratio                = 0.25;
    bool top2_random_tiebreak                = false;
    std::size_t max_prefix_entries_per_shard = 16384;
    std::uint32_t max_slots                  = kDefaultMaxRouterSlots;
    std::uint32_t top_k_prefill              = 16;
    std::uint32_t top_k_decode               = 16;
    std::uint64_t warming_ttl_ms             = 30000;
};

struct RouteRequest {
    std::string model_id;
    std::optional<Hash128> required_kv_abi{};
    std::uint32_t prompt_tokens    = 0;
    std::uint32_t block_tokens     = 64;
    std::size_t bytes_per_kv_block = 0;
    std::size_t estimated_kv_bytes = 0;
    std::span<const Hash128> prefix_keys{};
    std::span<const Hash128> alt_prefix_keys{};
    std::span<const Hash128> media_hashes{};
    std::string required_length_pool;
    // Stage 5 Late-Bind & failover controls:
    // When fixed_prefill_slot is set, evaluates only that P slot against all feasible D slots.
    std::optional<std::uint32_t> fixed_prefill_slot{};
    std::span<const std::uint32_t> excluded_prefill_slots{};
    std::span<const std::uint32_t> excluded_decode_slots{};
    bool require_exact_swa                 = false;
    bool supports_exact_swa                = true;
    model::PdHandoffMode pd_handoff_mode   = model::PdHandoffMode::FullState;
    std::uint32_t extra_decode_tail_tokens = 0;
};

enum class RouteMode : std::uint8_t {
    Rejected,
    DirectUnified,
    DisaggregatedPd,
};

enum class RouteRejectKind : std::uint8_t { None, UnsupportedCapability };

struct RouteDecision {
    RouteMode mode             = RouteMode::Rejected;
    std::uint32_t prefill_slot = 0;
    std::uint32_t decode_slot  = 0;
    std::string prefill_instance_id;
    std::string decode_instance_id;
    std::uint32_t prefill_cached_blocks = 0;
    std::uint32_t decode_cached_blocks  = 0;
    double estimated_cost_ms            = 0.0;
    std::string reject_reason;
    bool transient_overload             = false;
    RouteRejectKind reject_kind         = RouteRejectKind::None;
};

// Unique shared joint-cost router used by both single-node coupled multi-DP and ninfer-router.
// Read path is lock-free RCU + per-slot cache-line-aligned atomic reservations (zero per-request
// snapshot clones) + 1,024-shard dynamic atomic prefix bitmap.
class ReplicaRouter {
public:
    explicit ReplicaRouter(ReplicaRouterConfig config = {});
    ~ReplicaRouter();

    ReplicaRouter(const ReplicaRouter&)            = delete;
    ReplicaRouter& operator=(const ReplicaRouter&) = delete;

    // Instance membership & telemetry updates (publishes atomic RCU snapshot).
    [[nodiscard]] std::uint32_t register_instance(DiscoveredEndpoint ep,
                                                  ReplicaTelemetry initial = {});
    void update_telemetry(std::string_view instance_id, const ReplicaTelemetry& telemetry,
                          std::span<const PrefillDispatch> acked_prefill_dispatches = {});
    void update_endpoint_abi(std::string_view instance_id, Hash128 kv_abi_fingerprint);
    void update_endpoint_metadata(std::string_view instance_id, Hash128 kv_abi_fingerprint,
                                  Locality locality, std::uint32_t coupled_ep_domain_id);
    void reset_prefix_cursor(std::string_view instance_id);
    void apply_prefix_deltas(std::string_view instance_id,
                             std::span<const context::PrefixDelta> deltas);
    void mark_media_present(std::string_view instance_id, std::span<const Hash128> media_hashes);
    bool set_draining(std::string_view instance_id, bool draining);
    bool remove_instance(std::string_view instance_id);

    // Tagged mux reservations count only until worker acknowledgement. Untagged
    // local reservations are balanced directly by the caller.
    void reserve_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                         std::optional<Hash128> warming_key = std::nullopt,
                         PrefillDispatch dispatch = {});
    void release_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                         std::optional<Hash128> warming_key = std::nullopt,
                         PrefillDispatch dispatch = {});
    void reserve_decode(std::uint32_t slot_id, std::size_t kv_bytes, std::size_t importing_bytes);
    void finish_decode_import(std::uint32_t slot_id, std::size_t importing_bytes);
    void release_decode(std::uint32_t slot_id, std::size_t kv_bytes);
    void reserve_export_lease(std::uint32_t prefill_slot, std::uint64_t export_seq = 0);
    void release_export_lease(std::uint32_t prefill_slot, std::uint64_t export_seq = 0);

    // Lock-free EWMA transfer bandwidth learning between source and destination slots.
    void observe_transfer(std::uint32_t src_slot, std::uint32_t dst_slot, std::size_t bytes,
                          double elapsed_ms);

    // Joint-cost routing decision (lock-free RCU + atomic reservations + Top-K pruning).
    [[nodiscard]] RouteDecision route(const RouteRequest& req) const;

    // Decision counters include admission probes, late binding and retries.
    [[nodiscard]] obs::RouterRoutingStats routing_stats() const noexcept;
    [[nodiscard]] std::vector<obs::PdBandwidthEntry> bandwidth_matrix_snapshot() const;
    [[nodiscard]] std::shared_ptr<const ClusterSnapshot> snapshot() const;
    [[nodiscard]] std::optional<std::uint32_t> slot_of(std::string_view instance_id) const;
    [[nodiscard]] ShardedPrefixIndex& prefix_index() noexcept;
    [[nodiscard]] const ShardedPrefixIndex& prefix_index() const noexcept;

private:
    [[nodiscard]] RouteDecision choose_route(const RouteRequest& req) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::router
