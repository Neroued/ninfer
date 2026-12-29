#pragma once

#include "ninfer/obs/types.h"
#include "ninfer/obs/collectors.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/obs/format_pretty.h"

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

} // namespace ninfer::obs
