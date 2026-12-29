#pragma once

#include "ninfer/core/small_vector.h"
#include "ninfer/types.h"
#include "ninfer/version.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::obs {

inline constexpr std::size_t kMaxSpecPositions         = 16;
inline constexpr std::size_t kStepTimingWindowCapacity = 256;

[[nodiscard]] constexpr double ratio(std::uint64_t numerator, std::uint64_t denominator) noexcept {
    return denominator ? static_cast<double>(numerator) / static_cast<double>(denominator) : 0.0;
}

struct TopologyInventory {
    std::uint32_t world_size                        = 1;
    std::uint32_t dp                                = 1;
    std::uint32_t pp                                = 1;
    std::uint32_t pcp                               = 1;
    std::uint32_t tp                                = 1;
    std::uint32_t dcp                               = 1;
    std::uint32_t kv_cp                             = 1;
    std::uint32_t sp                                = 1;
    std::uint32_t ep                                = 1;
    std::uint32_t etp                               = 1;
    std::uint32_t vocab_tp                          = 1;
    std::uint32_t coupled_ep_domain_id              = 0;
    bool operator==(const TopologyInventory&) const = default;
};

struct RankCoordinates {
    std::uint32_t dp                              = 0;
    std::uint32_t pp                              = 0;
    std::uint32_t pcp                             = 0;
    std::uint32_t tp                              = 0;
    std::uint32_t dcp                             = 0;
    std::uint32_t kv_cp                           = 0;
    std::uint32_t sp                              = 0;
    std::uint32_t ep                              = 0;
    std::uint32_t etp                             = 0;
    std::uint32_t vocab_tp                        = 0;
    bool operator==(const RankCoordinates&) const = default;
};

struct RankMemorySummary {
    std::uint64_t device_total_bytes         = 0;
    std::uint64_t device_ceiling_bytes       = 0;
    std::uint64_t device_weights_bytes       = 0;
    std::uint64_t device_expert_cache_bytes  = 0;
    std::uint64_t device_workspace_bytes     = 0;
    std::uint64_t device_aux_bytes           = 0;
    std::uint64_t device_vision_pool_bytes   = 0;
    std::uint64_t device_comm_retained_bytes = 0;
    std::uint64_t device_arena_bytes         = 0;
    std::int64_t device_warmup_growth_bytes{};
    std::uint64_t device_free_post_boot_bytes       = 0;
    std::uint64_t host_total_bytes                  = 0;
    std::uint64_t host_arena_bytes                  = 0;
    std::uint64_t host_pinned_bytes                 = 0;
    std::uint64_t host_free_post_boot_bytes         = 0;
    bool operator==(const RankMemorySummary&) const = default;
};

struct RankInventory {
    std::uint32_t rank       = 0;
    std::uint32_t local_rank = 0;
    std::uint32_t node_id    = 0;
    std::string hostname{};
    std::int32_t device_id = 0;
    std::string device_name{};
    std::string compute_capability{};
    std::string pci_bus_id{};
    std::int32_t numa_node       = -1;
    bool unified_memory          = false;
    std::uint32_t rdma_hca_count = 0;
    std::string comm_backend{};
    RankCoordinates coords{};
    RankMemorySummary memory{};
    std::uint32_t warmup_graphs_captured        = 0;
    double model_load_ms                        = 0.0;
    double warmup_total_ms                      = 0.0;
    bool operator==(const RankInventory&) const = default;
};

[[nodiscard]] std::vector<std::byte> encode_rank_inventory(const RankInventory& inventory);
[[nodiscard]] RankInventory decode_rank_inventory(std::span<const std::byte> data);

struct NgramInfo {
    std::string placement = "none";
    std::string format    = "none";
    std::string artifact_path{};
    std::uint64_t table_bytes = 0;
};

struct SpeculativeInfo {
    std::string mode           = "none";
    std::uint32_t draft_tokens = 0;
    std::string proposal_head  = "none";
    bool adaptive              = false;
};

struct GraphInfo {
    bool enabled = false;
    std::vector<std::uint32_t> buckets{};
};

struct ModelFeatures {
    bool overlap                   = false;
    bool prefix_cache              = false;
    bool vision                    = false;
    bool offload_moe               = false;
    bool eplb                      = false;
    std::uint32_t eplb_extra_slots = 0;
};

struct ModelLimits {
    std::uint32_t max_batch_size_per_replica = 0;
    std::uint32_t max_batch_size_total       = 0;
    std::uint32_t max_context_tokens         = 0;
    std::uint32_t prefill_chunk_tokens       = 0;
};

struct ModelInfo {
    std::string model_id{};
    std::string architecture{};
    std::string frontend_family{};
    std::string artifact_path{};
    std::uint64_t artifact_bytes = 0;
    std::string kv_quant{};
    std::string index_cache_quant{};
    std::string linear_state_dtype{};
    NgramInfo ngram{};
    SpeculativeInfo speculative{};
    GraphInfo graph{};
    ModelFeatures features{};
    ModelLimits limits{};
};

struct PdInfo {
    bool enabled = false;
    std::string pool_role{};
    std::string handoff_mode = "full_state";
    std::vector<std::string> transfer_backends{};
    std::string data_bind_host{};
    std::string advertised_host{};
    std::uint32_t staging_ring_mb = 0;
};

struct CapacityInfo {
    std::uint64_t kv_tokens_per_replica_peak         = 0;
    std::uint64_t kv_tokens_per_replica_at_max_batch = 0;
    std::uint64_t kv_tokens_total_peak               = 0;
    std::uint64_t kv_tokens_total_at_max_batch       = 0;
    std::uint32_t max_state_slots_per_replica_peak   = 0;
    std::uint32_t block_tokens                       = 0;
    std::uint64_t kv_bytes_per_block                 = 0;
    std::uint64_t state_slot_bytes                   = 0;
};

struct StartupTimingsMs {
    double fabric_probe         = 0.0;
    double model_load_rank0     = 0.0;
    double warmup_total_rank0   = 0.0;
    double warmup_prefill_rank0 = 0.0;
    double warmup_graphs_rank0  = 0.0;
    double warmup_vision_rank0  = 0.0;
    double total_boot           = 0.0;
};

struct InstanceInfo {
    std::string version               = std::string(version_string());
    std::string binary                = "ninfer-serve";
    std::string instance_id           = "serve-0";
    std::uint64_t numeric_instance_id = 0;
    std::uint64_t incarnation_epoch   = 0;
    std::string role                  = "unified";
    std::string listen_host           = "0.0.0.0";
    std::uint16_t listen_port         = 0;
    std::uint64_t started_unix_ms     = 0;
    Locality locality{};
    TopologyInventory topology{};
    ModelInfo model{};
    PdInfo pd{};
    CapacityInfo capacity{};
    StartupTimingsMs startup_timings_ms{};
    std::vector<RankInventory> ranks{};
};

struct WorkerHardware {
    std::string device_name{};
    std::uint64_t device_total_bytes             = 0;
    bool unified_memory                          = false;
    bool operator==(const WorkerHardware&) const = default;
};

struct WorkerMemory {
    std::uint64_t device_arena_bytes           = 0;
    std::uint64_t host_arena_bytes             = 0;
    std::uint64_t kv_tokens_total_peak         = 0;
    std::uint64_t kv_tokens_total_at_max_batch = 0;
    bool operator==(const WorkerMemory&) const = default;
};

struct WorkerFeatures {
    std::string kv_quant{};
    std::string speculative_mode                 = "none";
    std::uint32_t draft_tokens                   = 0;
    bool graph_enabled                           = false;
    bool prefix_cache                            = false;
    bool vision                                  = false;
    bool eplb                                    = false;
    bool pd_enabled                              = false;
    bool operator==(const WorkerFeatures&) const = default;
};

// Sent in Hello alongside the existing worker identity, role and locality.
struct WorkerStaticInfo {
    std::string version{};
    std::string architecture{};
    TopologyInventory topology{};
    WorkerHardware hardware{};
    WorkerMemory memory{};
    WorkerFeatures features{};
    bool operator==(const WorkerStaticInfo&) const = default;
};

struct WorkerInfo {
    std::string instance_id{};
    std::uint64_t numeric_instance_id = 0;
    std::uint64_t incarnation_epoch   = 0;
    std::string host{};
    std::uint16_t port = 0;
    std::string role{};
    std::string model_id{};
    bool connected      = false;
    bool hello_received = false;
    Locality locality{};
    WorkerStaticInfo static_info{};
};

struct RouterModelInfo {
    std::string id{};
    std::uint32_t max_context_tokens = 0;
    std::string frontend_family{};
};

struct RouterConfigInfo {
    std::uint32_t frontend_threads           = 0;
    std::uint32_t mux_connections_per_peer   = 0;
    std::uint32_t max_pending_admissions     = 0;
    std::uint32_t admission_queue_timeout_ms = 0;
    std::uint32_t prefill_timeout_ms         = 0;
    std::uint32_t import_timeout_ms          = 0;
    std::uint32_t inter_token_timeout_ms     = 0;
};

struct RouterInfo {
    std::string version           = std::string(version_string());
    std::string binary            = "ninfer-router";
    std::string listen_host       = "0.0.0.0";
    std::uint16_t listen_port     = 0;
    std::uint64_t started_unix_ms = 0;
    std::string ha_role           = "active";
    std::string configured_model_id{};
    std::vector<RouterModelInfo> models{};
    RouterConfigInfo config{};
    std::vector<WorkerInfo> workers{};
};

struct SpeculativePositionStat {
    std::uint64_t attempted = 0;
    std::uint64_t accepted  = 0;

    [[nodiscard]] double acceptance_rate() const noexcept { return ratio(accepted, attempted); }
};

enum class StepKind : std::uint8_t {
    Prefill           = 0,
    Decode            = 1,
    SpeculativeVerify = 2,
    Mixed             = 3,
};

// Zero-allocation per-step host/GPU timing breakdown (all nanoseconds; 0 when unmeasured).
struct StepTimingBreakdown {
    std::uint64_t poll_commit_ns   = 0;
    std::uint64_t schedule_prep_ns = 0;
    std::uint64_t control_wire_ns  = 0;
    std::uint64_t stage_launch_ns  = 0;
    std::uint64_t gpu_active_ns    = 0;
    bool present                   = false;

    // Zero means the source did not report a minimum (e.g. a raw rank outcome).
    std::uint64_t min_gpu_active_ns = 0;

    void merge_gpu_activity(const StepTimingBreakdown& other) noexcept;
    friend constexpr bool operator==(StepTimingBreakdown, StepTimingBreakdown) noexcept = default;
};

struct TimingMetricStats {
    double mean_ms = 0.0;
    double p50_ms  = 0.0;
    double p95_ms  = 0.0;

    [[nodiscard]] double mean_us() const noexcept { return mean_ms * 1000.0; }

    [[nodiscard]] double p50_us() const noexcept { return p50_ms * 1000.0; }

    [[nodiscard]] double p95_us() const noexcept { return p95_ms * 1000.0; }
};

struct StepTimingSummary {
    std::uint64_t samples = 0;
    TimingMetricStats cadence{};
    TimingMetricStats gpu_active{};
    TimingMetricStats gpu_skew{};
    TimingMetricStats host_bubble{};
    TimingMetricStats poll_commit{};
    TimingMetricStats schedule_prep{};
    TimingMetricStats control_wire{};
    TimingMetricStats stage_launch{};
    double gpu_utilization_pct        = 0.0;
    std::uint64_t total_cadence_ns    = 0;
    std::uint64_t total_gpu_active_ns = 0;
};

struct StepCommitRecord {
    StepKind kind                         = StepKind::Decode;
    std::uint32_t active_rows             = 0;
    std::uint32_t prefill_rows            = 0;
    std::uint32_t decode_rows             = 0; // Includes speculative rows
    std::uint32_t spec_rows               = 0;
    std::uint32_t input_tokens            = 0;
    std::uint32_t committed_decode_tokens = 0;
    std::uint32_t drafted_tokens          = 0;
    std::uint32_t accepted_tokens         = 0;
    std::uint64_t submitted_ns            = 0;
    std::uint64_t committed_ns            = 0;
    bool pure_decode                      = false; // True when zero prefill work mixed in this step
    bool preemption_occurred = false; // True if preemption occurred since previous step
    StepTimingBreakdown timing{};
    std::array<std::uint32_t, kMaxSpecPositions> spec_attempted_per_pos{};
    std::array<std::uint32_t, kMaxSpecPositions> spec_accepted_per_pos{};
};

// Aggregates StepTimingBreakdown samples across StepCommitRecords with timing.present == true.
// When required_batch > 0, restricts to pure_decode steps whose active_rows == required_batch.
[[nodiscard]] StepTimingSummary summarize_step_timings(std::span<const StepCommitRecord> records,
                                                       std::uint32_t required_batch = 0);

struct StepBucketSnapshot {
    std::uint64_t steps            = 0;
    std::uint64_t rows             = 0;
    std::uint64_t prefill_rows     = 0;
    std::uint64_t decode_rows      = 0;
    std::uint64_t spec_rows        = 0;
    std::uint64_t input_tokens     = 0;
    std::uint64_t committed_tokens = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t total_latency_ns = 0;
    std::uint64_t busy_cadence_ns  = 0;
    std::uint64_t min_latency_ns   = 0;
    std::uint64_t max_latency_ns   = 0;
    std::uint64_t steady_steps     = 0;
    std::uint64_t steady_tokens    = 0;
    std::uint64_t steady_ns        = 0;

    [[nodiscard]] double cadence_ms() const noexcept {
        return steps > 0U
                   ? (static_cast<double>(busy_cadence_ns) / 1.0e6 / static_cast<double>(steps))
                   : 0.0;
    }

    [[nodiscard]] double latency_mean_ms() const noexcept {
        return steps > 0U
                   ? (static_cast<double>(total_latency_ns) / 1.0e6 / static_cast<double>(steps))
                   : 0.0;
    }

    [[nodiscard]] double min_latency_ms() const noexcept {
        return steps > 0U ? (static_cast<double>(min_latency_ns) / 1.0e6) : 0.0;
    }

    [[nodiscard]] double max_latency_ms() const noexcept {
        return steps > 0U ? (static_cast<double>(max_latency_ns) / 1.0e6) : 0.0;
    }

    [[nodiscard]] double steady_decode_tokens_per_second() const noexcept {
        return steady_ns > 0U
                   ? (static_cast<double>(steady_tokens) * 1.0e9 / static_cast<double>(steady_ns))
                   : 0.0;
    }

    [[nodiscard]] double steady_cadence_ms() const noexcept {
        return steady_steps > 0U
                   ? (static_cast<double>(steady_ns) / 1.0e6 / static_cast<double>(steady_steps))
                   : 0.0;
    }

    [[nodiscard]] double acceptance_rate() const noexcept {
        return drafted_tokens > 0U
                   ? (static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens))
                   : 0.0;
    }
};

struct BatchStepBucketSnapshot {
    std::uint32_t batch = 0;
    StepBucketSnapshot bucket{};
};

struct StepMetricsSnapshot {
    StepBucketSnapshot prefill{};
    StepBucketSnapshot decode{};
    StepBucketSnapshot speculative_verify{};
    StepBucketSnapshot mixed{};
    std::array<SpeculativePositionStat, kMaxSpecPositions> per_position{};
    std::optional<StepTimingSummary> timing{};
    std::vector<BatchStepBucketSnapshot> decode_by_batch{};
};

struct ContextTrackSnapshot {
    std::uint32_t track_id             = 0;
    bool host_direct                   = false;
    std::uint64_t live_pages           = 0;
    std::uint64_t free_pages           = 0;
    std::uint64_t evictable_pages      = 0;
    std::uint64_t retiring_pages       = 0;
    std::uint64_t quarantined_pages    = 0;
    std::uint64_t allocated_slab_bytes = 0;
};

struct ContextStatePoolSnapshot {
    std::uint64_t live_slots        = 0;
    std::uint64_t free_slots        = 0;
    std::uint64_t evictable_slots   = 0;
    std::uint64_t retiring_slots    = 0;
    std::uint64_t quarantined_slots = 0;
    std::uint64_t allocated_bytes   = 0;
};

[[nodiscard]] constexpr double context_pressure_ratio(std::uint64_t usable_bytes,
                                                      std::uint64_t avail_bytes) noexcept {
    return avail_bytes < usable_bytes ? ratio(usable_bytes - avail_bytes, usable_bytes) : 0.0;
}

// Live includes pinned, evictable and quarantined allocations. Retiring bytes are separate.
struct ContextTierSnapshot {
    std::uint64_t total_bytes             = 0;
    std::uint64_t usable_bytes            = 0;
    std::uint64_t shared_free_chunk_bytes = 0;
    std::uint64_t allocated_slab_bytes    = 0;
    std::uint64_t slab_free_bytes         = 0;
    std::uint64_t live_bytes              = 0;
    std::uint64_t pinned_bytes            = 0;
    std::uint64_t evictable_bytes         = 0;
    std::uint64_t retiring_bytes          = 0;
    std::uint64_t quarantined_bytes       = 0;
    std::uint64_t avail_bytes             = 0;
    std::uint64_t avail_tokens            = 0;
    std::uint64_t waterline_gap_bytes     = 0;
    std::uint64_t host_direct_avail_bytes = 0;
    double lifetime_max_pressure_ratio    = 0.0;
    std::uint32_t bottleneck_replica_id   = 0;
    std::uint64_t min_avail_tokens        = 0;
    SmallVector<ContextTrackSnapshot, 8> tracks{};
    ContextStatePoolSnapshot state{};

    [[nodiscard]] double pressure_ratio() const noexcept {
        return context_pressure_ratio(usable_bytes, avail_bytes);
    }

    [[nodiscard]] double occupancy_ratio() const noexcept {
        return ratio(live_bytes, usable_bytes);
    }
};

struct ContextShardSnapshot {
    std::uint32_t replica_id    = 0;
    std::uint32_t cp_rank       = 0;
    bool shared_physical_memory = false;
    ContextTierSnapshot device{};
    ContextTierSnapshot host{};
};

struct ContextSnapshot {
    ContextTierSnapshot device{};
    ContextTierSnapshot host{};
    std::vector<ContextShardSnapshot> shards{};
};

// Aggregates bytes before deriving ratios, retaining bottleneck and low-water metadata separately.
// Pass the runtime's aggregate peaks for each tier. Individual shard peaks can occur
// at different instants, so they cannot be summed or averaged to recover these values.
[[nodiscard]] ContextSnapshot summarize_context(std::vector<ContextShardSnapshot> shards,
                                                double lifetime_max_pressure_ratio      = 0.0,
                                                double lifetime_max_host_pressure_ratio = 0.0);

enum class IngressKind : std::uint8_t { Direct, MuxPrefill, MuxDecode, MuxUnified, Router };
inline constexpr std::array kServeIngresses{IngressKind::Direct, IngressKind::MuxPrefill,
                                            IngressKind::MuxDecode, IngressKind::MuxUnified};
[[nodiscard]] std::string_view ingress_name(IngressKind kind) noexcept;

struct IngressCounters {
    std::uint64_t active    = 0;
    std::uint64_t total     = 0;
    std::uint64_t completed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t failed    = 0;
    std::uint64_t rejected  = 0;
};

struct RequestCountsSnapshot {
    std::uint64_t active                = 0;
    std::uint64_t queued                = 0;
    std::uint64_t prefilling            = 0;
    std::uint64_t decoding              = 0;
    std::uint64_t promoting             = 0;
    std::uint64_t queued_prefill_tokens = 0;
    std::uint64_t total                 = 0;
    std::uint64_t completed             = 0;
    std::uint64_t cancelled             = 0;
    std::uint64_t failed                = 0;
    std::uint64_t rejected              = 0;
    std::uint64_t waiting_prefill       = 0;
    std::uint64_t waiting_import        = 0;
    std::uint64_t streaming_decode      = 0;
    std::uint64_t mux_errors            = 0;
    std::array<IngressCounters, kServeIngresses.size()> by_ingress{};
};

struct TokenSummary {
    std::uint64_t computed_prefill = 0;
    std::uint64_t reused_prompt    = 0;
    std::uint64_t committed_decode = 0;
    std::uint64_t generated_total  = 0;

    [[nodiscard]] double prefix_cache_hit_ratio() const noexcept {
        return ratio(reused_prompt, computed_prefill + reused_prompt);
    }
};

struct SchedulingSummary {
    std::uint64_t decode_steps         = 0;
    std::uint64_t decode_row_rounds    = 0;
    std::uint64_t preemptions          = 0;
    std::uint64_t optimistic_rollbacks = 0;
    std::uint64_t hybrid_domain_steps  = 0;
    std::uint64_t zero_source_commands = 0;

    [[nodiscard]] double average_decode_batch() const noexcept {
        return ratio(decode_row_rounds, decode_steps);
    }
};

struct SpeculativeSummary {
    std::uint64_t drafts_proposed = 0;
    std::uint64_t drafts_accepted = 0;
    std::uint64_t spec_row_rounds = 0;
    std::uint64_t fallback_steps  = 0;
    std::array<SpeculativePositionStat, kMaxSpecPositions> per_position{};

    [[nodiscard]] double acceptance_rate() const noexcept {
        return ratio(drafts_accepted, drafts_proposed);
    }

    [[nodiscard]] double tokens_per_round() const noexcept {
        return spec_row_rounds ? 1.0 + ratio(drafts_accepted, spec_row_rounds) : 0.0;
    }
};

struct GraphSummary {
    bool enabled              = false;
    std::uint64_t captured    = 0;
    std::uint64_t body_hits   = 0;
    std::uint64_t body_misses = 0;

    [[nodiscard]] double hit_rate() const noexcept {
        return ratio(body_hits, body_hits + body_misses);
    }
};

struct PacerStats {
    bool enabled                  = false;
    std::uint64_t in_flight_bytes = 0;
    std::uint64_t yielded         = 0;
    std::uint64_t throttled       = 0;
};

struct HostCacheSummary {
    std::uint64_t demotions_started       = 0;
    std::uint64_t demotions_completed     = 0;
    std::uint64_t promotions_started      = 0;
    std::uint64_t promotions_completed    = 0;
    std::uint64_t promotions_coalesced    = 0;
    std::uint64_t promotions_skipped_cost = 0;
    PacerStats pacer{};
};

struct PdSummary {
    std::uint64_t active_export_leases    = 0;
    std::uint64_t expired_export_leases   = 0;
    std::uint64_t export_leases_released  = 0;
    std::uint64_t quarantined_peers       = 0;
    std::uint64_t active_imports          = 0;
    std::uint64_t imports_started         = 0;
    std::uint64_t imports_completed       = 0;
    std::uint64_t imports_failed          = 0;
    std::uint64_t release_retry_attempts  = 0;
    std::uint64_t release_retry_exhausted = 0;
    std::uint64_t bytes_imported          = 0;
    double pull_duration_ms_total         = 0.0;
};

struct EplbSummary {
    bool enabled                     = false;
    std::uint64_t steps_observed     = 0;
    std::uint64_t slow_windows       = 0;
    std::uint64_t fast_drifts        = 0;
    std::uint64_t plans_proposed     = 0;
    std::uint64_t plans_committed    = 0;
    std::uint64_t plans_aborted      = 0;
    std::uint64_t slots_transferred  = 0;
    std::uint64_t primary_swaps      = 0;
    std::uint64_t replicas_created   = 0;
    std::uint64_t replicas_evicted   = 0;
    std::uint64_t calib_cache_hits   = 0;
    std::uint64_t calib_cache_misses = 0;
    double last_drift_cosine         = 1.0;
    double calibrated_slot_tax_us    = 0.0;
};

struct BackendRuntimeStats {
    std::uint64_t graph_body_hits   = 0;
    std::uint64_t graph_body_misses = 0;
    bool eplb_enabled               = false;
    EplbSummary eplb{};
};

using BackendStatsProvider = std::function<BackendRuntimeStats()>;

struct WindowSample {
    std::uint64_t monotonic_ns            = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;
    std::uint64_t decode_row_rounds       = 0;
    std::uint64_t decode_busy_ns          = 0;
    std::uint64_t spec_drafts_proposed    = 0;
    std::uint64_t spec_drafts_accepted    = 0;
    std::uint64_t spec_row_rounds         = 0;
};

struct WindowRates {
    double window_seconds              = 0.0;
    double prefill_tokens_per_second   = 0.0;
    double decode_tokens_per_second    = 0.0;
    double average_decode_batch        = 0.0;
    double step_cadence_ms             = 0.0;
    double speculative_acceptance_rate = 0.0;
    double tokens_per_round            = 0.0;
    double prefix_cache_hit_ratio      = 0.0;
};

struct ServeInstanceStatus {
    std::string id{};
    std::string model{};
    std::string role = "unified";
    std::optional<std::string> pending_role{};
    bool healthy = true;
    std::string fatal_error{};
    bool draining              = false;
    bool paused                = false;
    std::uint64_t weight_epoch = 0;
    bool step_timing_enabled   = false;
};

struct ServeSnapshot {
    std::string version             = std::string(version_string());
    std::uint64_t monotonic_ns      = 0;
    std::uint64_t timestamp_unix_ms = 0;
    double uptime_seconds           = 0.0;
    std::uint64_t latest_event_seq  = 0;
    ServeInstanceStatus instance{};
    RequestCountsSnapshot requests{};
    TokenSummary tokens{};
    SchedulingSummary scheduling{};
    SpeculativeSummary speculative{};
    WindowRates window_10s{};
    StepMetricsSnapshot steps{};
    ContextSnapshot context{};
    GraphSummary graph{};
    HostCacheSummary host_cache{};
    PdSummary pd{};
    EplbSummary eplb{};
};

struct RouterInstanceStatus {
    std::string ha_role = "active";
    bool ready          = false;
    bool draining       = false;
    std::vector<std::string> models{};
};

struct RouterRoutingStats {
    std::uint64_t direct_unified_total           = 0;
    std::uint64_t disaggregated_pd_total         = 0;
    std::uint64_t rejected_overload_total        = 0;
    std::uint64_t rejected_capability_total      = 0;
    std::uint64_t prefill_retries_total          = 0;
    std::uint64_t decode_retries_total           = 0;
    std::uint64_t failovers_total                = 0;
    std::uint64_t admission_queue_timeouts_total = 0;
    std::uint64_t prefix_index_entries           = 0;
    std::uint64_t prefix_index_approx_entries    = 0;
    std::uint64_t prefix_route_hits_total        = 0;
    std::uint64_t prefix_route_misses_total      = 0;
};

struct ClusterTotalsSnapshot {
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;
    std::uint64_t decode_row_rounds       = 0;
    std::uint64_t decode_busy_ns          = 0;
    std::uint64_t spec_drafts_proposed    = 0;
    std::uint64_t spec_drafts_accepted    = 0;
    std::uint64_t spec_row_rounds         = 0;
    std::uint64_t preemptions             = 0;
    std::uint64_t device_usable_bytes     = 0;
    std::uint64_t device_live_bytes       = 0;
    std::uint64_t device_avail_bytes      = 0;
    double peak_pressure_ratio            = 0.0;
};

struct PdBandwidthEntry {
    std::string src_instance_id{};
    std::string dst_instance_id{};
    double ewma_gbps = 0.0;
};

struct WorkerLiveSummary {
    std::string instance_id{};
    std::string host{};
    std::uint16_t port = 0;
    std::string role{};
    std::string model_id{};
    bool healthy                         = false;
    bool draining                        = false;
    std::uint32_t mux_sessions_alive     = 0;
    double mux_rtt_us                    = 0.0;
    std::uint64_t active_requests        = 0;
    std::uint64_t prefilling_requests    = 0;
    std::uint64_t decoding_requests      = 0;
    std::uint64_t queued_requests        = 0;
    std::uint64_t queued_prefill_tokens  = 0;
    std::uint64_t importing_count        = 0;
    std::uint64_t active_export_leases   = 0;
    double pressure_ratio                = 0.0;
    double occupancy_ratio               = 0.0;
    std::uint64_t device_avail_bytes     = 0;
    std::uint64_t device_evictable_bytes = 0;
    std::uint64_t host_avail_bytes       = 0;
    double decode_step_ms                = 0.0;
    double prefill_ms_per_token          = 0.0;
    double graph_hit_rate                = 0.0;
    std::uint64_t eplb_plans_committed   = 0;
    double eplb_last_drift_cosine        = 1.0;
    std::uint64_t router_prefill_active  = 0;
    std::uint64_t router_decode_active   = 0;
    std::uint64_t router_leases          = 0;
};

struct RouterSnapshot {
    std::string version             = std::string(version_string());
    std::uint64_t monotonic_ns      = 0;
    std::uint64_t timestamp_unix_ms = 0;
    double uptime_seconds           = 0.0;
    std::uint64_t latest_event_seq  = 0;
    RouterInstanceStatus instance{};
    RequestCountsSnapshot requests{};
    RouterRoutingStats routing{};
    ClusterTotalsSnapshot cluster_totals{};
    WindowRates window_10s{};
    std::vector<PdBandwidthEntry> pd_bandwidth_matrix{};
    std::vector<WorkerLiveSummary> workers{};
};

// Cumulative counters, plus gauges missing from routing telemetry. Available bytes here include
// evictable bytes.
struct WorkerTelemetryRollup {
    std::uint64_t computed_prefill_tokens               = 0;
    std::uint64_t reused_prompt_tokens                  = 0;
    std::uint64_t committed_decode_tokens               = 0;
    std::uint64_t decode_steps                          = 0;
    std::uint64_t decode_row_rounds                     = 0;
    std::uint64_t decode_busy_ns                        = 0;
    std::uint64_t spec_drafts_proposed                  = 0;
    std::uint64_t spec_drafts_accepted                  = 0;
    std::uint64_t spec_row_rounds                       = 0;
    std::uint64_t preemptions                           = 0;
    std::uint64_t device_usable_bytes                   = 0;
    std::uint64_t device_live_bytes                     = 0;
    std::uint64_t device_avail_bytes                    = 0;
    std::uint64_t device_pinned_bytes                   = 0;
    std::uint64_t device_evictable_bytes                = 0;
    std::uint64_t device_retiring_bytes                 = 0;
    std::uint64_t device_quarantined_bytes              = 0;
    std::uint64_t host_usable_bytes                     = 0;
    std::uint64_t host_live_bytes                       = 0;
    std::uint64_t host_avail_bytes                      = 0;
    std::uint64_t host_pinned_bytes                     = 0;
    std::uint64_t host_evictable_bytes                  = 0;
    std::uint64_t host_retiring_bytes                   = 0;
    std::uint64_t host_quarantined_bytes                = 0;
    std::uint64_t graph_body_hits                       = 0;
    std::uint64_t graph_body_misses                     = 0;
    std::uint32_t prefilling_requests                   = 0;
    std::uint32_t decoding_requests                     = 0;
    std::uint32_t queued_requests                       = 0;
    std::uint32_t promoting_requests                    = 0;
    std::uint64_t pd_imports_completed                  = 0;
    std::uint64_t pd_imports_failed                     = 0;
    std::uint64_t pd_bytes_imported                     = 0;
    std::uint64_t eplb_plans_committed                  = 0;
    double eplb_last_drift_cosine                       = 1.0;
    bool operator==(const WorkerTelemetryRollup&) const = default;
};

struct MuxRequestExecStats {
    std::uint32_t replica_id                          = 0;
    std::uint32_t computed_prefill_tokens             = 0;
    std::uint64_t queue_ns                            = 0;
    std::uint64_t prefill_ns                          = 0;
    std::uint64_t decode_ns                           = 0;
    std::uint32_t decode_rounds                       = 0;
    std::uint32_t spec_rounds                         = 0;
    std::uint32_t drafted                             = 0;
    std::uint32_t accepted                            = 0;
    std::uint32_t fallback_steps                      = 0;
    std::uint32_t preemptions                         = 0;
    std::uint32_t host_restores                       = 0;
    bool operator==(const MuxRequestExecStats&) const = default;
};

inline constexpr std::size_t kMaxErrorMessageBytes = 256;
[[nodiscard]] std::string_view bounded_error_message(std::string_view message) noexcept;

// Metadata only. Raw durations remain in nanoseconds through aggregation and transfer.
struct RequestRecord {
    std::uint64_t request_id = 0;
    std::string client_request_id{};
    std::string trace_id{};
    std::string api{};
    IngressKind ingress = IngressKind::Direct;
    std::string model{};
    bool stream            = false;
    std::string route_mode = "local";
    std::string prefill_instance_id{};
    std::string decode_instance_id{};
    std::uint32_t replica_id  = 0;
    std::string phase         = "queued";
    std::uint16_t http_status = 0;
    std::string finish_reason{};
    std::string error_code{};
    std::string error_message{};
    std::uint64_t started_unix_ms         = 0;
    double elapsed_ms                     = 0.0;
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t cached_prompt_tokens    = 0;
    std::uint32_t computed_prefill_tokens = 0;
    std::uint32_t completion_tokens       = 0;
    std::uint32_t reasoning_tokens        = 0;
    std::uint32_t committed_decode_tokens = 0;
    std::uint64_t preprocess_ns           = 0;
    std::uint64_t queue_ns                = 0;
    std::uint64_t prefill_ns              = 0;
    std::uint64_t pd_transfer_ns          = 0;
    std::uint64_t ttft_ns                 = 0;
    std::uint64_t decode_ns               = 0;
    std::uint64_t e2e_ns                  = 0;
    std::uint32_t decode_rounds           = 0;
    std::uint32_t speculative_rounds      = 0;
    std::uint32_t drafted_tokens          = 0;
    std::uint32_t accepted_tokens         = 0;
    std::uint32_t fallback_steps          = 0;
    std::uint32_t preemptions             = 0;
    std::uint32_t host_restores           = 0;
    std::uint32_t prefill_retries         = 0;
    std::uint32_t decode_retries          = 0;

    [[nodiscard]] double tpot_ms() const noexcept {
        return ratio(decode_ns, committed_decode_tokens) / 1.e6;
    }

    [[nodiscard]] double acceptance_rate() const noexcept {
        return ratio(accepted_tokens, drafted_tokens);
    }

    [[nodiscard]] double tokens_per_round() const noexcept {
        return speculative_rounds ? 1.0 + ratio(accepted_tokens, speculative_rounds)
                                  : ratio(committed_decode_tokens, decode_rounds);
    }
};

struct RequestLedgerQueryResult {
    std::vector<RequestRecord> active{};
    std::vector<RequestRecord> recent{};
    std::string service = "serve";
};

struct ObsEvent {
    std::uint64_t seq               = 0;
    std::uint64_t timestamp_unix_ms = 0;
    std::uint64_t monotonic_ns      = 0;
    std::string level               = "info";
    std::string component{};
    std::string event{};
    std::string message{};
    std::string fields_json = "{}";
    std::string trace_id{};
    std::uint64_t request_id = 0;
};

struct HeartbeatSnapshot {
    std::string service               = "serve";
    std::uint64_t running_requests    = 0;
    std::uint64_t prefilling_requests = 0;
    std::uint64_t decoding_requests   = 0;
    std::uint64_t queued_requests     = 0;
    std::uint64_t workers_up          = 0;
    std::uint64_t workers_total       = 0;
    WindowRates window{};
    std::uint64_t arena_live_bytes   = 0;
    std::uint64_t arena_usable_bytes = 0;
    double pressure_ratio            = 0.0;
    bool speculative_enabled         = false;
};

struct ShutdownSummary {
    std::string service                   = "serve";
    double uptime_seconds                 = 0.0;
    std::uint64_t completed_requests      = 0;
    std::uint64_t cancelled_requests      = 0;
    std::uint64_t failed_requests         = 0;
    std::uint64_t rejected_requests       = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t spec_drafts_proposed    = 0;
    std::uint64_t spec_drafts_accepted    = 0;
    double lifetime_max_pressure_ratio    = 0.0;
    std::uint64_t preemptions             = 0;
};


} // namespace ninfer::obs
