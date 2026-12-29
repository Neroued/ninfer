#pragma once

#include "ninfer/version.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::json {
class Writer;
}

namespace ninfer::obs {

// ---------- Stage 1: Immutable Startup & Configuration Snapshot ----------

struct BootReport {
    std::string version        = std::string(ninfer::version_string());
    std::string binary         = "ninfer-serve";
    std::string instance_id    = "serve-0";
    std::string role           = "unified";
    std::string listen_host    = "0.0.0.0";
    std::uint16_t listen_port  = 0;

    // Hardware & fabric
    std::int32_t device_id           = 0;
    std::string device_name          = "unknown";
    std::string compute_capability{};
    bool unified_memory              = false;
    std::int32_t numa_node           = -1;
    std::uint32_t rdma_hca_count     = 0;
    std::string comm_backend         = "auto";

    // Parallel topology
    std::uint32_t world_size = 1;
    std::uint32_t tp_size    = 1;
    std::uint32_t pp_size    = 1;
    std::uint32_t dp_size    = 1;
    std::uint32_t cp_size    = 1;
    std::uint32_t ep_size    = 1;
    std::uint32_t etp_size   = 1;

    // Model & execution contract
    std::string model_id             = "default-model";
    std::string architecture         = "unknown";
    std::string artifact_path{};
    std::size_t artifact_bytes       = 0;
    std::string kv_quant             = "fp8";
    std::string index_cache_quant    = "none";
    std::string linear_state_dtype   = "fp32";
    std::string ngram_placement      = "none";
    std::string ngram_format         = "none";
    std::string ngram_artifact_path{};
    std::size_t ngram_table_bytes    = 0;
    std::string speculative_mode     = "none";
    std::uint32_t draft_tokens       = 0;
    std::string proposal_head        = "none";
    bool speculative_adaptive        = false;
    bool graph_enabled               = false;
    std::vector<std::uint32_t> graph_buckets{};
    bool overlap_enabled             = false;
    bool prefix_cache                = false;
    bool vision_enabled              = false;
    bool offload_moe_enabled         = false;
    std::uint32_t max_batch_size     = 0;
    std::uint32_t max_context_tokens = 0;
    std::uint32_t prefill_chunk_tokens = 0;

    // Memory ledger (post-warmup authoritative snapshot)
    std::size_t device_total_bytes        = 0;
    std::size_t device_ceiling_bytes      = 0;
    std::size_t device_weights_bytes      = 0;
    std::size_t device_expert_cache_bytes = 0;
    std::size_t device_workspace_bytes    = 0;
    std::size_t device_aux_bytes          = 0;
    std::size_t device_vision_pool_bytes  = 0;
    std::size_t device_comm_retained_bytes = 0;
    std::size_t device_arena_bytes        = 0;
    std::int64_t device_warmup_growth_bytes = 0;
    std::size_t device_free_post_boot_bytes = 0;
    std::size_t host_total_bytes          = 0;
    std::size_t host_arena_bytes          = 0;
    std::size_t host_pinned_bytes         = 0;
    std::size_t host_free_post_boot_bytes = 0;

    // Unified Context Arena capacities
    std::uint32_t kv_capacity_tokens_peak         = 0;
    std::uint32_t kv_capacity_tokens_at_max_batch = 0;
    std::uint32_t max_state_slots_peak            = 0;

    // PD disaggregation summary
    bool pd_enabled = false;
    std::string pd_pool_role{};
    std::vector<std::string> pd_transfer_backends{};
    std::string pd_data_bind_host{};
    std::string pd_advertised_host{};
    std::uint32_t pd_staging_ring_mb = 0;

    // Model load and warmup describe rank 0. Total boot includes distributed coordination.
    std::uint32_t warmup_graphs_captured = 0;
    // Startup phase timings (milliseconds)
    double fabric_probe_ms        = 0.0;
    double model_load_ms          = 0.0;
    double warmup_total_ms        = 0.0;
    double warmup_prefill_ms      = 0.0;
    double warmup_graph_ms        = 0.0;
    double warmup_vision_ms       = 0.0;
    double total_boot_ms          = 0.0;
};

[[nodiscard]] std::string format_boot_summary_pretty(const BootReport& report);
void write_boot_report_json(json::Writer& writer, const BootReport& report);
[[nodiscard]] std::string encode_boot_report_json(const BootReport& report);

// ---------- Stage 2: Per-Request Lifecycle Telemetry ----------

struct RequestTelemetry {
    std::uint64_t request_id    = 0;
    std::string trace_id{};
    std::string model{};
    std::uint32_t replica_id    = 0;
    bool stream                 = false;
    std::uint16_t http_status   = 200;
    std::string finish_reason   = "stop";

    // Phase durations (nanoseconds, monotonic clock)
    std::uint64_t preprocess_ns  = 0;
    std::uint64_t queue_ns       = 0;
    std::uint64_t pd_transfer_ns = 0;
    std::uint64_t prefill_ns     = 0;
    std::uint64_t ttft_ns        = 0;
    std::uint64_t decode_ns      = 0;
    std::uint64_t e2e_ns         = 0;

    // Token accounting
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t cached_prompt_tokens    = 0;
    std::uint32_t computed_prefill_tokens = 0;
    std::uint32_t completion_tokens       = 0;
    std::uint32_t reasoning_tokens        = 0;
    std::uint32_t committed_decode_tokens = 0;

    // Speculative & scheduling accounting
    std::uint32_t decode_rounds      = 0;
    std::uint32_t speculative_rounds = 0;
    std::uint32_t drafted_tokens     = 0;
    std::uint32_t accepted_tokens    = 0;
    std::uint32_t fallback_steps     = 0;
    std::uint32_t preemptions        = 0;
    std::uint32_t host_restores      = 0;

    [[nodiscard]] double prefill_tokens_per_second() const noexcept {
        return prefill_ns > 0U
                   ? (static_cast<double>(computed_prefill_tokens) * 1.0e9 /
                      static_cast<double>(prefill_ns))
                   : 0.0;
    }
    [[nodiscard]] double decode_tokens_per_second() const noexcept {
        return decode_ns > 0U
                   ? (static_cast<double>(committed_decode_tokens) * 1.0e9 /
                      static_cast<double>(decode_ns))
                   : 0.0;
    }
    [[nodiscard]] double tpot_ms() const noexcept {
        return committed_decode_tokens > 0U
                   ? (static_cast<double>(decode_ns) / 1.0e6 /
                      static_cast<double>(committed_decode_tokens))
                   : 0.0;
    }
    [[nodiscard]] double acceptance_rate() const noexcept {
        return drafted_tokens > 0U
                   ? (static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens))
                   : 0.0;
    }
    [[nodiscard]] double tokens_per_round() const noexcept {
        return speculative_rounds > 0U
                   ? (1.0 + static_cast<double>(accepted_tokens) /
                                static_cast<double>(speculative_rounds))
                   : (decode_rounds > 0U
                          ? (static_cast<double>(committed_decode_tokens) /
                             static_cast<double>(decode_rounds))
                          : 0.0);
    }
};

void write_request_telemetry_json(json::Writer& writer, const RequestTelemetry& metrics);
[[nodiscard]] std::string format_request_log_pretty(const RequestTelemetry& metrics);

// ---------- Stage 3: Zero-Allocation Engine Step Metrics & Steady Decode ----------

enum class StepKind : std::uint8_t {
    Prefill           = 0,
    Decode            = 1,
    SpeculativeVerify = 2,
};

// Zero-allocation per-step host/GPU timing breakdown (all nanoseconds; 0 when unmeasured).
struct StepTimingBreakdown {
    std::uint64_t poll_commit_ns   = 0;
    std::uint64_t schedule_prep_ns = 0;
    std::uint64_t control_wire_ns  = 0;
    std::uint64_t stage_launch_ns  = 0;
    std::uint64_t gpu_active_ns    = 0;
    bool present                   = false;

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
    std::uint32_t input_tokens            = 0;
    std::uint32_t committed_decode_tokens = 0;
    std::uint32_t drafted_tokens          = 0;
    std::uint32_t accepted_tokens         = 0;
    std::uint64_t submitted_ns            = 0;
    std::uint64_t committed_ns            = 0;
    bool pure_decode                      = false; // True when zero prefill work mixed in this step
    bool preemption_occurred              = false; // True if preemption occurred since previous step
    StepTimingBreakdown timing{};
};

// Aggregates StepTimingBreakdown samples across StepCommitRecords with timing.present == true.
// When required_batch > 0, restricts to pure_decode steps whose active_rows == required_batch.
[[nodiscard]] StepTimingSummary
summarize_step_timings(std::span<const StepCommitRecord> records,
                       std::uint32_t required_batch = 0);

void write_step_timing_summary_json(json::Writer& writer, const StepTimingSummary& summary);

struct StepBucketSnapshot {
    std::uint64_t steps            = 0;
    std::uint64_t rows             = 0;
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
    std::vector<BatchStepBucketSnapshot> decode_by_batch{};
};

// Single-writer (engine thread), lock-free SeqLock multi-reader step telemetry table.
// Preallocates all batch buckets once on construction -> zero heap allocation and zero mutex on hot path.
class StepMetricsTable {
public:
    explicit StepMetricsTable(std::uint32_t max_batch_capacity = 256);
    ~StepMetricsTable() = default;

    StepMetricsTable(const StepMetricsTable&)            = delete;
    StepMetricsTable& operator=(const StepMetricsTable&) = delete;

    // Called exclusively by the single engine commit thread.
    void record_commit(const StepCommitRecord& rec) noexcept;

    // Called exclusively by the single engine thread when preemption occurs outside a commit.
    void notify_preemption() noexcept;

    // Wait-free/lock-free consistent snapshot safe for concurrent HTTP / status readers.
    [[nodiscard]] StepMetricsSnapshot snapshot() const;

private:
    struct AtomicBucket {
        std::atomic<std::uint64_t> steps{0};
        std::atomic<std::uint64_t> rows{0};
        std::atomic<std::uint64_t> input_tokens{0};
        std::atomic<std::uint64_t> committed_tokens{0};
        std::atomic<std::uint64_t> drafted_tokens{0};
        std::atomic<std::uint64_t> accepted_tokens{0};
        std::atomic<std::uint64_t> total_latency_ns{0};
        std::atomic<std::uint64_t> busy_cadence_ns{0};
        std::atomic<std::uint64_t> last_done_ns{0};
        std::atomic<std::uint64_t> min_latency_ns{UINT64_MAX};
        std::atomic<std::uint64_t> max_latency_ns{0};
        std::atomic<std::uint64_t> steady_steps{0};
        std::atomic<std::uint64_t> steady_tokens{0};
        std::atomic<std::uint64_t> steady_ns{0};
    };

    static void update_bucket(AtomicBucket& b, const StepCommitRecord& rec, bool record_steady,
                              std::uint64_t steady_delta_ns) noexcept;
    [[nodiscard]] static StepBucketSnapshot read_bucket(const AtomicBucket& b) noexcept;

    std::uint32_t max_batch_capacity_ = 0;
    std::atomic<std::uint64_t> seq_{0};
    AtomicBucket prefill_{};
    AtomicBucket decode_{};
    AtomicBucket speculative_verify_{};
    std::unique_ptr<AtomicBucket[]> decode_by_batch_;

    // Writer-only tracking for continuous step-exact steady-state decode detection.
    std::uint32_t last_pure_decode_batch_ = 0;
    std::uint64_t last_pure_decode_ns_    = 0;
    bool preemption_latched_              = false;
};

void write_step_metrics_json(json::Writer& writer, const StepMetricsSnapshot& snap);

// ---------- Stage 4: Rolling Time-Window Rates & Heartbeat ----------

struct WindowSample {
    std::uint64_t monotonic_ns            = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;
    std::uint64_t decode_rows             = 0;
    std::uint64_t decode_busy_ns          = 0;
    std::uint64_t spec_drafts_proposed    = 0;
    std::uint64_t spec_drafts_accepted    = 0;
    std::uint64_t spec_rounds             = 0;
};

struct WindowRates {
    double window_seconds            = 0.0;
    double prefill_tokens_per_second = 0.0;
    double decode_tokens_per_second  = 0.0;
    double average_batch             = 0.0;
    double step_cadence_ms           = 0.0;
    double speculative_acceptance_rate = 0.0;
    double tokens_per_round          = 0.0;
    double prefix_cache_hit_rate     = 0.0;
};

class RollingWindow {
public:
    explicit RollingWindow(std::size_t capacity = 64);

    void record(const WindowSample& sample);
    [[nodiscard]] WindowRates rates(std::uint32_t horizon_seconds = 10) const noexcept;
    [[nodiscard]] std::size_t size() const noexcept { return count_; }

private:
    std::vector<WindowSample> ring_;
    std::size_t head_  = 0;
    std::size_t count_ = 0;
};

struct HeartbeatSnapshot {
    std::uint64_t running_requests    = 0;
    std::uint64_t prefilling_requests = 0;
    std::uint64_t decoding_requests   = 0;
    std::uint64_t queued_requests     = 0;
    WindowRates window{};
    std::size_t arena_live_bytes   = 0;
    std::size_t arena_usable_bytes = 0;
    double kv_utilization          = 0.0;
    bool speculative_enabled       = false;
};

[[nodiscard]] std::string format_heartbeat_pretty(const HeartbeatSnapshot& hb);

// ---------- Stage 5: Shutdown Summary ----------

struct ShutdownSummary {
    double uptime_seconds                 = 0.0;
    std::uint64_t completed_requests      = 0;
    std::uint64_t cancelled_requests      = 0;
    std::uint64_t failed_requests         = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t spec_drafts_proposed    = 0;
    std::uint64_t spec_drafts_accepted    = 0;
    double peak_kv_utilization            = 0.0;
    std::uint64_t preemptions             = 0;
};

[[nodiscard]] std::string format_shutdown_summary_pretty(const ShutdownSummary& summary);
[[nodiscard]] std::string encode_shutdown_summary_json(const ShutdownSummary& summary);

} // namespace ninfer::obs
