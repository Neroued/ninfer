#include "serve/metrics.h"

#include "product/speculative_options.h"
#include "product/statistics.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

constexpr std::array<const char*, 6> kExecutionKindNames = {
    "prefill", "decode", "replay", "control", "score", "context"};

std::string escape_label(std::string_view value) {
    std::string out;
    for (char c : value) {
        switch (c) {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        default:
            out += c;
            break;
        }
    }
    return out;
}

struct PrometheusWriter {
    std::ostringstream out;

    PrometheusWriter() {
        out.imbue(std::locale::classic());
        out << std::setprecision(17);
    }

    void header(std::string_view name, std::string_view type, std::string_view help) {
        out << "# HELP ninfer_" << name << ' ' << help << '\n'
            << "# TYPE ninfer_" << name << ' ' << type << '\n';
    }

    template <class T>
    void gauge(std::string_view name, T value, std::string_view help) {
        header(name, "gauge", help);
        out << "ninfer_" << name << ' ' << value << '\n';
    }

    template <class T>
    void counter(std::string_view name, T current, std::string_view help) {
        header(name, "counter", help);
        out << "ninfer_" << name << ' ' << current << '\n';
    }

    void request_histogram(std::string_view name, const RequestHistogram& value,
                           std::string_view help) {
        header(name, "histogram", help);
        std::uint64_t count = 0;
        for (std::size_t i = 0; i < value.bins.size(); ++i) {
            count += value.bins[i];
            out << "ninfer_" << name << "_bucket{le=\"";
            if (i == kRequestDurationBounds.size())
                out << "+Inf";
            else
                out << kRequestDurationBounds[i];
            out << "\"} " << count << '\n';
        }
        out << "ninfer_" << name << "_sum " << value.sum << '\n'
            << "ninfer_" << name << "_count " << count << '\n';
    }

    void execution_stages(const ExecutionCounters& value, const std::string& labels,
                          const char* prefix) {
        for (const auto& [name, field] :
             std::array{std::pair{"result", &ExecutionExposure::result},
                        std::pair{"resolution", &ExecutionExposure::resolution},
                        std::pair{"retirement", &ExecutionExposure::retirement},
                        std::pair{"total", &ExecutionExposure::total}}) {
            const auto& duration = value.exposure.*field;
            out << "ninfer_" << prefix << "_stage_seconds_total{" << labels << ",stage=\"" << name
                << "\"} " << duration.total_ns * 1e-9 << '\n';
            out << "ninfer_" << prefix << "_stage_samples_total{" << labels << ",stage=\"" << name
                << "\"} " << duration.count << '\n';
        }
    }

    void execution_histogram(const ExecutionCounters& value, const std::string& labels,
                             const char* name) {
        std::uint64_t count = 0;
        for (std::size_t bin = 0; bin < value.latency.bins.size(); ++bin) {
            count += value.latency.bins[bin];
            out << "ninfer_" << name << "_bucket{" << labels << ",le=\"";
            if (bin == kExecutionLatencyBoundsNs.size())
                out << "+Inf";
            else
                out << kExecutionLatencyBoundsNs[bin] * 1e-9;
            out << "\"} " << count << '\n';
        }
        out << "ninfer_" << name << "_sum{" << labels << "} "
            << value.exposure.total.total_ns * 1e-9 << '\n';
        out << "ninfer_" << name << "_count{" << labels << "} " << count << '\n';
    }
};

void render_constraints_and_server_info(PrometheusWriter& w, const EngineSnapshot& snapshot,
                                        const ServiceSnapshot& service, bool ready,
                                        const std::string& model, const EngineOptions& options,
                                        double start_seconds) {
    const auto& stats    = snapshot.runtime;
    const auto& requests = service.counters;
    w.header("constraint_requests_total", "counter",
             "Settled constrained requests by language completion.");
    const char* outcomes[]    = {"terminated", "complete_interrupted", "incomplete_interrupted"};
    const char* cache_names[] = {"hit", "built", "waited"};
    for (std::size_t i = 0; i < 3; ++i)
        w.out << "ninfer_constraint_requests_total{outcome=\"" << outcomes[i] << "\"} "
              << requests.constraint_outcomes[i] << '\n';
    w.header("constraint_cache_total", "counter",
             "Compilation cache access for settled constrained requests.");
    for (std::size_t i = 0; i < 3; ++i)
        w.out << "ninfer_constraint_cache_total{result=\"" << cache_names[i] << "\"} "
              << requests.constraint_cache[i] << '\n';
    w.counter("constraint_prepare_seconds_total", requests.constraint_prepare_seconds,
              "Observed constraint preparation work.");
    w.counter("constraint_mask_seconds_total", requests.constraint_mask_seconds,
              "Observed CPU mask work, including lookahead rollback.");
    w.counter("constraint_matcher_seconds_total", requests.constraint_matcher_seconds,
              "Observed matcher acceptance and discard work.");
    w.counter("constraint_mask_positions_total", requests.constraint_positions,
              "Evaluated constrained prediction positions.");
    w.counter("constraint_mask_upload_bytes_total", requests.constraint_upload_bytes,
              "Submitted mask payload bytes.");
    w.counter("executor_flush_seconds_total", stats.host_work.executor_flush_ns * 1e-9,
              "Executor flush wall time, counted once per worker flush.");
    w.gauge("engine_ready", ready ? 1 : 0, "Whether Engine can accept work.");
    w.gauge("server_start_time_seconds", start_seconds,
            "Unix time at service attachment after warmup.");
    w.header("model_info", "gauge", "Resident model, speculative backend and length policy.");
    w.out << "ninfer_model_info{model_name=\"" << escape_label(model) << "\",speculative_backend=\""
          << product::speculative_backend_name(options.speculative.backend)
          << "\",speculative_length_policy=\""
          << product::speculative_length_policy_name(options.speculative.length_policy)
          << "\"} 1\n";
    w.gauge("max_concurrency", options.max_concurrency, "Maximum resident execution lanes.");
    w.gauge("max_context_tokens", options.max_context, "Per-request logical context limit.");
    w.gauge("spec_decode_draft_window", options.speculative.draft_tokens,
            "Configured speculative draft window.");
}

void render_runtime_and_context_pools(PrometheusWriter& w, const EngineSnapshot& snapshot) {
    const auto& stats = snapshot.runtime;
    w.gauge("requests_running", stats.running_requests,
            "Resident requests, including prefill and decode.");
    w.gauge("requests_waiting", stats.waiting_requests, "Requests waiting for initial admission.");
    w.gauge("requests_paused", stats.paused_requests, "Paused requests waiting for recovery.");
    w.gauge("requests_prefilling", stats.prefilling_requests,
            "Resident requests in initial prefill.");
    w.gauge("requests_decode_ready", stats.decode_ready_requests,
            "Resident requests ready for decode.");
    w.gauge("requests_replaying", stats.replaying_requests,
            "Resident requests rebuilding committed history.");
    w.gauge("requests_materializing", stats.materializing_requests,
            "Requests with a binding transaction in progress.");
    w.counter("prompt_tokens_total", stats.prompt_tokens,
              "Full input tokens counted once on initial binding.");
    w.counter("prompt_tokens_cached_total", stats.reused_prompt_tokens,
              "Input tokens supplied by exact checkpoints.");
    w.counter("prefill_tokens_total", stats.computed_prefill_tokens,
              "Initial input tokens actually computed, excluding Replay.");
    w.counter("generation_tokens_total", stats.generated_tokens,
              "Committed output tokens, including first and control tokens.");
    w.counter("decode_tokens_total", stats.committed_decode_tokens,
              "Committed decode/control tokens, excluding the first token.");
    w.counter("replayed_tokens_total", stats.replayed_tokens,
              "History tokens recomputed during recovery.");
    w.counter("decode_rounds_total", stats.decode_rounds, "Decode batch executions.");
    w.counter("decode_row_rounds_total", stats.decode_row_rounds, "Sum of decode batch sizes.");
    w.counter("preemptions_total", stats.preemptions, "Resource-pressure pauses.");
    w.counter("snapshot_restores_total", stats.snapshot_restores,
              "Restores from complete paused snapshots.");
    w.counter("direct_restores_total", stats.direct_restores,
              "Restorations needing neither a snapshot nor replay.");
    w.counter("replay_restores_total", stats.replay_restores,
              "Recovery operations that rebuild history.");
    w.counter("root_selections_total", stats.root_selections,
              "Initial bindings without checkpoint reuse.");
    w.counter("checkpoint_selections_total", stats.checkpoint_selections,
              "Initial bindings with checkpoint reuse.");
    w.counter("spec_decode_rounds_total", stats.speculative_rounds,
              "Native speculative verification rounds.");
    w.counter("spec_decode_proposed_tokens_total", stats.speculative_proposed_tokens,
              "Draft candidates generated before target verification narrowing.");
    w.counter("spec_decode_draft_tokens_total", stats.speculative_draft_tokens,
              "Draft tokens evaluated by native verification.");
    w.counter("spec_decode_accepted_tokens_total", stats.speculative_accepted_tokens,
              "Draft tokens accepted by native verification.");
    w.counter("spec_decode_bypass_steps_total", stats.speculative_bypass_steps,
              "Speculative decode row-steps with a draft grant and no verified drafts.");
    w.counter("spec_decode_fallback_steps_total", stats.speculative_fallback_steps,
              "Speculative decode row-steps without a draft grant.");
    w.gauge("context_state_objects", stats.state_objects, "Live logical State objects.");
    w.gauge("context_history_objects", stats.history_objects, "Live logical histories.");
    w.header("context_pool_bytes", "gauge",
             "Context backing accounting by rank and domain; "
             "live/reserved/retirement/padding/free/tail are disjoint.");
    w.header("context_pool_reserved_detail_bytes", "gauge",
             "Relocation is part of reserved occupancy; future reservations have no physical "
             "target yet.");
    w.header("context_pool_live_bytes", "gauge",
             "Live Context storage by purpose; request use and cache are disjoint.");
    w.header("context_pool_peak_bytes", "gauge",
             "Lifetime peak physical Context occupancy by rank and domain.");
    for (const auto& pool : stats.context_pools) {
        const auto emit = [&](const char* metric, const char* kind, std::uint64_t bytes) {
            w.out << "ninfer_" << metric << "{rank=\"" << pool.rank << "\",domain=\""
                  << product::context_domain_name(pool.domain) << "\",kind=\"" << kind << "\"} "
                  << bytes << '\n';
        };
        emit("context_pool_bytes", "capacity", pool.capacity_bytes);
        emit("context_pool_bytes", "live", pool.live_bytes);
        emit("context_pool_live_bytes", "in_use", pool.in_use_bytes);
        emit("context_pool_live_bytes", "cached", pool.cached_bytes);
        emit("context_pool_bytes", "reserved", pool.reserved_bytes);
        emit("context_pool_bytes", "pending_retirement", pool.pending_retirement_bytes);
        emit("context_pool_bytes", "padding", pool.padding_bytes);
        emit("context_pool_bytes", "assigned_free", pool.assigned_free_bytes);
        emit("context_pool_bytes", "unassigned_free", pool.unassigned_free_bytes);
        emit("context_pool_bytes", "tail", pool.tail_bytes);
        emit("context_pool_reserved_detail_bytes", "relocation", pool.relocation_bytes);
        emit("context_pool_reserved_detail_bytes", "future", pool.future_reserved_bytes);
        w.out << "ninfer_context_pool_peak_bytes{rank=\"" << pool.rank << "\",domain=\""
              << product::context_domain_name(pool.domain) << "\"} " << pool.peak_occupied_bytes
              << '\n';
    }
    w.gauge("context_metadata_budget_bytes", stats.context_metadata.budget_bytes,
            "Coordinator budget for Context metadata.");
    w.gauge("context_metadata_allocated_bytes", stats.context_metadata.allocated_bytes,
            "Allocated Context metadata.");
    w.gauge("context_metadata_reserved_bytes", stats.context_metadata.reserved_bytes,
            "Reserved Context metadata.");
    w.header("context_kv_page_groups", "gauge", "Live logical KV page groups by history kind.");
    for (const auto& pool : stats.kv_pools)
        w.out << "ninfer_context_kv_page_groups{pool_id=\"" << pool.id << "\"} "
              << pool.occupied_page_groups << '\n';
}

void render_transfers_host_and_requests(PrometheusWriter& w, const EngineSnapshot& snapshot,
                                        const ServiceSnapshot& service) {
    const auto& stats    = snapshot.runtime;
    const auto& requests = service.counters;
    w.header("context_transfer_bytes_total", "counter", "Completed context payload transfers.");
    constexpr std::array directions{"d2h", "h2d", "d2d", "h2h", "peer_d2d"};
    for (std::size_t i = 0; i < directions.size(); ++i) {
        w.out << "ninfer_context_transfer_bytes_total{resource=\"state\",direction=\""
              << directions[i] << "\"} " << stats.context_transfers.state[i].bytes << '\n';
        for (const auto& pool : stats.kv_pools) {
            w.out << "ninfer_context_transfer_bytes_total{resource=\"kv\",pool_id=\"" << pool.id
                  << "\",direction=\"" << directions[i] << "\"} "
                  << stats.context_transfers.kv.at(pool.id)[i].bytes << '\n';
        }
    }
    w.counter("context_transfer_seconds_total", stats.actual_context_transfer_seconds,
              "Accumulated context transfer operation time.");
    w.header("host_work_seconds_total", "counter",
             "Coordinator call wall time, excluding scheduler yield/relock.");
    for (const auto& [phase, ns] : std::array{
             std::pair{"engine_boundary", stats.host_work.engine_boundary_ns},
             std::pair{"session_call", stats.host_work.session_call_ns},
             std::pair{"executor_poll", stats.host_work.executor_poll_ns},
             std::pair{"executor_flush", stats.host_work.executor_flush_ns},
             std::pair{"engine_commit_output", stats.host_work.engine_commit_output_ns},
             std::pair{"engine_maintenance", stats.host_work.engine_maintenance_ns}}) {
        w.out << "ninfer_host_work_seconds_total{phase=\"" << phase << "\"} "
              << static_cast<double>(ns) * 1e-9 << '\n';
    }
    w.counter("scheduler_yield_seconds_total", stats.host_work.scheduler_yield_ns * 1e-9,
              "Scheduler yield/relock wall time; not a GPU interval.");
    w.header("requests_total", "counter",
             "Generation attempts entering preparation, by terminal outcome.");
    for (const auto& [outcome, count] : std::array{
             std::pair{"completed", requests.completed}, std::pair{"cancelled", requests.cancelled},
             std::pair{"failed", requests.failed}, std::pair{"rejected", requests.rejected}}) {
        w.out << "ninfer_requests_total{outcome=\"" << outcome << "\"} " << count << '\n';
    }
    w.counter("response_failures_total", requests.response_failures,
              "Response rendering, storage or transport failures after generation settlement.");
    w.request_histogram(
        "time_to_first_token_seconds", requests.ttft,
        "Preparation through first committed token; observed once, before completion.");
    w.request_histogram(
        "request_duration_seconds", requests.duration,
        "Generation request duration through settlement, including cancellation.");
    w.request_histogram("request_queue_seconds", requests.queue,
                        "Initial Engine queue wait of settled generation requests.");
}

void render_executions_and_scoring(PrometheusWriter& w, const EngineSnapshot& snapshot) {
    w.header("memory_allocation_bytes", "gauge",
             "Owned backing bytes by rank, location and resource.");
    w.header("workspace_required_peak_bytes", "gauge",
             "Lifetime peak extent required by executed paths.");
    w.header("workspace_measurement_peak_bytes", "gauge",
             "Peak extent in the explicit measurement window.");
    w.header("memory_budget_bytes", "gauge", "Startup memory budget by rank.");
    w.header("memory_headroom_bytes", "gauge", "Planning headroom available to startup allocations.");
    w.header("memory_host_reservation_bytes", "gauge", "Required Host capacity after startup.");
    w.header("cuda_memory_free_bytes", "gauge",
             "Sampled CUDA free memory, not process-owned bytes.");
    w.header("system_memory_available_bytes", "gauge", "Linux MemAvailable, once per node.");
    w.header("resource_sample_age_seconds", "gauge",
             "Time since the coordinator received this resource sample.");
    w.header("ple_read_bytes_total", "counter", "Completed PLE reads, including alignment overhead.");
    w.header("ple_upload_bytes_total", "counter", "Submitted PLE uploads.");
    w.header("expert_upload_bytes_total", "counter", "Submitted expert cache uploads.");
    w.header("execution_units_total", "counter",
             "Accepted execution units retired by all owning ranks.");
    w.header("execution_rows_total", "counter", "Rows participating in completed execution units.");
    w.header("execution_positions_total", "counter",
             "Scheduled model positions including draft verification.");
    w.header("execution_elapsed_seconds_total", "counter",
             "Coordinator accepted-to-all-rank-retired exposure.");
    for (std::size_t i = 0; i < snapshot.executions.size(); ++i) {
        const auto& value = snapshot.executions[i];
        const auto emit   = [&](const char* name, auto metric_value) {
            w.out << "ninfer_" << name << "{kind=\"" << kExecutionKindNames[i] << "\"} "
                  << metric_value << '\n';
        };
        emit("execution_units_total", value.units);
        emit("execution_rows_total", value.rows);
        emit("execution_positions_total", value.scheduled_positions);
        emit("execution_elapsed_seconds_total", value.exposure.total.total_ns * 1e-9);
    }
    w.header("rank_gpu_interval_seconds_total", "counter",
             "Observed stream intervals; overlapping, not kernel-active time.");
    w.header("rank_gpu_interval_samples_total", "counter",
             "Measured executions; zero means no observation, not zero latency.");
    w.header("rank_host_call_seconds_total", "counter",
             "Rank execution-thread call wall time; overlaps coordinator calls.");
    w.header("rank_communication_calls_total", "counter",
             "Submitted communication operations across all rank groups.");
    w.header("rank_communication_payload_bytes_total", "counter",
             "Submitted collective API payload across all rank groups.");
    w.header("rank_compute_units_total", "counter",
             "Completed compute units by actual forward execution path.");
    w.header("communication_calls_total", "counter",
             "Successful eager enqueues or recorded graph replays, by rank and group.");
    w.header("communication_payload_bytes_total", "counter",
             "Collective API payload, not NIC wire traffic.");
    w.counter("score_jobs_total", snapshot.scoring.completed_jobs, "Completed causal scoring jobs.");
    w.counter("scored_tokens_total", snapshot.scoring.scored_tokens,
              "Scored targets, separate from generation.");
    w.counter("score_failed_jobs_total", snapshot.scoring.failed_jobs,
              "Failed causal scoring jobs.");
    w.counter("score_wall_seconds_total", snapshot.scoring.wall.total_ns * 1e-9,
              "Completed scoring-job wall time.");
    w.gauge("score_active_jobs", snapshot.scoring.active_jobs, "Active causal scoring jobs.");
}

void render_ranks_core(PrometheusWriter& w, const EngineSnapshot& snapshot,
                       const StartupReport& startup, std::uint64_t now) {
    constexpr std::array<const char*, 6> operations = {
        "all_reduce", "broadcast", "all_gather", "reduce_scatter", "send", "receive"};
    constexpr std::array<const char*, 3> paths = {"eager", "graph", "mixed"};
    std::vector<std::uint32_t> sampled_nodes;
    for (const auto& rank : snapshot.ranks) {
        const auto labels =
            "rank=\"" + std::to_string(rank.rank) + "\",node=\"" + std::to_string(rank.node) + "\"";
        const auto emit = [&](std::string_view name, auto value) {
            w.out << "ninfer_" << name << '{' << labels << "} " << value << '\n';
        };
        const auto allocation = [&](std::string_view resource, std::string_view location,
                                    auto bytes) {
            w.out << "ninfer_memory_allocation_bytes{" << labels << ",resource=\"" << resource
                  << "\",location=\"" << location << "\"} " << bytes << '\n';
        };
        for (std::size_t i = 0; i < rank.gpu_intervals.size(); ++i) {
            w.out << "ninfer_rank_gpu_interval_seconds_total{" << labels << ",interval=\""
                  << kGpuIntervalNames[i] << "\"} " << rank.gpu_intervals[i].total_ns * 1e-9 << '\n';
            w.out << "ninfer_rank_gpu_interval_samples_total{" << labels << ",interval=\""
                  << kGpuIntervalNames[i] << "\"} " << rank.gpu_intervals[i].count << '\n';
        }
        for (const auto& [name, field] : std::array{
                 std::pair{"submit", &RankHostStatistics::submit_ns},
                 std::pair{"progress", &RankHostStatistics::progress_ns},
                 std::pair{"supply", &RankHostStatistics::supply_ns},
                 std::pair{"commit", &RankHostStatistics::commit_ns},
                 std::pair{"discard", &RankHostStatistics::discard_ns}}) {
            w.out << "ninfer_rank_host_call_seconds_total{" << labels << ",call=\"" << name
                  << "\"} " << (rank.host.*field) * 1e-9 << '\n';
        }
        for (bool graph : {false, true}) {
            const auto& value = graph ? rank.communication_graph : rank.communication_eager;
            for (std::size_t i = 0; i < value.calls.size(); ++i) {
                const auto tags = labels + ",path=\"" + (graph ? "graph" : "eager") +
                                  "\",operation=\"" + operations[i] + "\"";
                w.out << "ninfer_rank_communication_calls_total{" << tags << "} " << value.calls[i]
                      << '\n';
                w.out << "ninfer_rank_communication_payload_bytes_total{" << tags << "} "
                      << value.payload_bytes[i] << '\n';
            }
        }
        for (std::size_t i = 0; i < rank.compute_paths.size(); ++i)
            w.out << "ninfer_rank_compute_units_total{" << labels << ",path=\"" << paths[i]
                  << "\"} " << rank.compute_paths[i] << '\n';
        for (const auto& group : rank.communication) {
            for (const auto& backend : group.backends) {
                for (bool path : {false, true}) {
                    const auto& value = path ? backend.graph : backend.eager;
                    for (std::size_t i = 0; i < value.calls.size(); ++i) {
                        const auto tags =
                            labels + ",group=\"" + std::to_string(group.group) + "\",size=\"" +
                            std::to_string(group.size) + "\",backend=\"" +
                            product::communication_backend_name(backend.backend) + "\",path=\"" +
                            (path ? "graph" : "eager") + "\",operation=\"" + operations[i] + "\"";
                        w.out << "ninfer_communication_calls_total{" << tags << "} "
                              << value.calls[i] << '\n';
                        w.out << "ninfer_communication_payload_bytes_total{" << tags << "} "
                              << value.payload_bytes[i] << '\n';
                    }
                }
            }
        }
        if (rank.rank < startup.ranks.size()) {
            emit("memory_budget_bytes", startup.ranks[rank.rank].limit_bytes);
            emit("memory_headroom_bytes", startup.ranks[rank.rank].headroom_bytes);
            emit("memory_host_reservation_bytes", startup.ranks[rank.rank].host_reservation_bytes);
        }
        const auto& a = rank.memory.allocations;
        allocation("weights", "device", a.device_weights_bytes);
        allocation("weights", "host", a.host_weights_bytes);
        allocation("persistent", "device", a.persistent_device_bytes);
        allocation("context", "device", a.context_device_bytes);
        allocation("workspace", "device", a.workspace_device_bytes);
        allocation("io", "host_pinned", a.io_pinned_bytes);
        allocation("context", "host_pinned", a.host_context_bytes);
        allocation("ple", "device", a.ple_device_bytes);
        allocation("ple", "host_pinned", a.ple_pinned_bytes);
        allocation("ple", "host", a.ple_host_bytes);
        allocation("experts", "device", a.expert_device_bytes);
        allocation("experts", "host_pinned", a.expert_pinned_bytes);
        allocation("experts", "host", a.expert_host_bytes);
        emit("workspace_required_peak_bytes", rank.memory.workspace.required_peak_bytes);
        emit("workspace_measurement_peak_bytes", rank.memory.workspace.measurement_peak_bytes);
        if (rank.received_ns && now >= rank.received_ns)
            emit("resource_sample_age_seconds", (now - rank.received_ns) * 1e-9);
        if (rank.physical_memory) {
            const auto& p = *rank.physical_memory;
            emit("cuda_memory_free_bytes", p.cuda_free_bytes);
            if (std::find(sampled_nodes.begin(), sampled_nodes.end(), rank.node) ==
                sampled_nodes.end()) {
                sampled_nodes.push_back(rank.node);
                w.out << "ninfer_system_memory_available_bytes{node=\"" << rank.node << "\"} "
                      << p.system_available_bytes << '\n';
            }
        }
        if (rank.memory.ple) {
            emit("ple_read_bytes_total", rank.memory.ple->read_bytes);
            emit("ple_upload_bytes_total", rank.memory.ple->uploaded_bytes);
        }
        if (rank.memory.experts) {
            emit("expert_upload_bytes_total", rank.memory.experts->uploaded_bytes);
        }
    }
}

void render_service_prefix_and_placements(PrometheusWriter& w, const EngineSnapshot& snapshot,
                                          const ServiceSnapshot& service) {
    const auto& stats = snapshot.runtime;
    w.gauge("requests_preparing", service.preparing,
            "Serve requests acquiring and preparing inputs.");
    w.counter("requests_submitted_total", service.counters.submitted,
              "Parsed generation requests entering preparation.");
    w.counter("injected_control_tokens_total", stats.injected_control_tokens,
              "Committed Engine-injected control tokens, a subset of generated tokens.");
    w.counter("spec_decode_committed_draft_tokens_total", stats.speculative_committed_draft_tokens,
              "Accepted draft tokens retained after output limits, stops and cancellation.");
    w.header("engine_requests_total", "counter", "Engine submissions and terminal outcomes.");
    for (const auto& [name, count] : std::array{std::pair{"submitted", stats.requests.submitted},
                                                std::pair{"completed", stats.requests.completed},
                                                std::pair{"cancelled", stats.requests.cancelled},
                                                std::pair{"failed", stats.requests.failed}})
        w.out << "ninfer_engine_requests_total{outcome=\"" << name << "\"} " << count << '\n';
    w.header("spec_decode_position_tokens_total", "counter",
             "Draft and accepted tokens by zero-based position.");
    for (std::size_t i = 0; i < stats.speculative_attempted_per_position.size(); ++i) {
        w.out << "ninfer_spec_decode_position_tokens_total{position=\"" << i
              << "\",kind=\"attempted\"} " << stats.speculative_attempted_per_position[i] << '\n';
        w.out << "ninfer_spec_decode_position_tokens_total{position=\"" << i
              << "\",kind=\"accepted\"} " << stats.speculative_accepted_per_position.at(i) << '\n';
    }
    w.header("prefix_checkpoints", "gauge", "Advertised checkpoints by retention role.");
    w.header("prefix_checkpoints_total", "counter",
             "Published/released checkpoints; reclaimed is a subset of released.");
    w.header("prefix_adoptions_total", "counter", "Checkpoint sources adopted by new requests.");
    w.header("prefix_reused_tokens_total", "counter",
             "Prompt tokens reused by adopted checkpoint role.");
    for (const auto& [name, field] :
         std::array{std::pair{"input_replay", &PrefixCacheStatistics::input_replay},
                    std::pair{"long_anchor", &PrefixCacheStatistics::long_anchor},
                    std::pair{"shared_prefix", &PrefixCacheStatistics::shared_prefix},
                    std::pair{"continuation", &PrefixCacheStatistics::continuation}}) {
        const auto& value = stats.prefix_cache.*field;
        w.out << "ninfer_prefix_checkpoints{role=\"" << name << "\"} " << value.retained << '\n';
        w.out << "ninfer_prefix_adoptions_total{role=\"" << name << "\"} " << value.adopted << '\n';
        w.out << "ninfer_prefix_reused_tokens_total{role=\"" << name << "\"} "
              << value.reused_tokens << '\n';
        for (const auto& [action, count] : std::array{std::pair{"published", value.published},
                                                      std::pair{"released", value.released},
                                                      std::pair{"reclaimed", value.reclaimed}})
            w.out << "ninfer_prefix_checkpoints_total{role=\"" << name << "\",action=\"" << action
                  << "\"} " << count << '\n';
    }
    w.header("context_resource_bytes", "gauge",
             "Physical KV/State replicas, independent of shared references.");
    w.header("context_resource_live_bytes", "gauge",
             "Live KV/State storage by purpose; request use and cache are disjoint.");
    for (const auto& value : stats.context_resources) {
        const auto labels =
            "rank=\"" + std::to_string(value.rank) + "\",domain=\"" +
            product::context_domain_name(value.domain) + "\",resource=\"" +
            (value.history_pool ? "kv" : "state") + "\"" +
            (value.history_pool ? ",pool_id=\"" + std::to_string(*value.history_pool) + "\"" : "");
        w.out << "ninfer_context_resource_bytes{" << labels << ",kind=\"live\"} "
              << value.live_bytes << '\n';
        w.out << "ninfer_context_resource_bytes{" << labels << ",kind=\"pending_retirement\"} "
              << value.pending_retirement_bytes << '\n';
        w.out << "ninfer_context_resource_live_bytes{" << labels << ",kind=\"in_use\"} "
              << value.in_use_bytes << '\n';
        w.out << "ninfer_context_resource_live_bytes{" << labels << ",kind=\"cached\"} "
              << value.cached_bytes << '\n';
    }
    w.header("placement_requests", "gauge", "Current scheduling state by attention placement.");
    w.header("placement_context_tokens", "gauge",
             "Logical request context lengths by placement, including paused requests.");
    for (const auto& p : stats.placements) {
        for (const auto& [name, count] :
             std::array{std::pair{"resident", p.resident}, std::pair{"prefilling", p.prefilling},
                        std::pair{"decoding", p.decoding}, std::pair{"replaying", p.replaying},
                        std::pair{"paused", p.paused}})
            w.out << "ninfer_placement_requests{placement=\"" << p.id << "\",kind=\"" << name
                  << "\"} " << count << '\n';
        w.out << "ninfer_placement_context_tokens{placement=\"" << p.id << "\"} "
              << p.context_tokens << '\n';
    }
}

void render_execution_histograms(PrometheusWriter& w, const EngineSnapshot& snapshot) {
    w.header("execution_stage_seconds_total", "counter",
             "Coordinator execution intervals by boundary.");
    w.header("execution_stage_samples_total", "counter",
             "Observed coordinator boundary intervals.");
    w.header("decode_step_seconds", "histogram",
             "All-rank decode retirement latency by actual batch size; one sample per batch.");
    w.header("decode_stage_seconds_total", "counter",
             "Decode boundary exposure by actual batch size.");
    w.header("decode_stage_samples_total", "counter",
             "Decode boundary samples by actual batch size.");
    w.header("execution_unit_seconds", "histogram", "All-rank retirement latency by execution kind.");
    for (std::size_t i = 0; i < snapshot.executions.size(); ++i) {
        const auto labels = "kind=\"" + std::string(kExecutionKindNames[i]) + "\"";
        w.execution_stages(snapshot.executions[i], labels, "execution");
        w.execution_histogram(snapshot.executions[i], labels, "execution_unit_seconds");
    }
    for (std::size_t i = 0; i < snapshot.decode_by_batch.size(); ++i) {
        const auto labels = "batch=\"" + std::to_string(i + 1) + "\"";
        w.execution_stages(snapshot.decode_by_batch[i], labels, "decode");
        w.execution_histogram(snapshot.decode_by_batch[i], labels, "decode_step_seconds");
    }
}

void render_ranks_detail_and_media(PrometheusWriter& w, const EngineSnapshot& snapshot,
                                   std::uint64_t now) {
    w.header("rank_attention_work_total", "counter",
             "Target attention invocations, valid rows and valid/padded positions.");
    w.header("physical_memory_sample_age_seconds", "gauge",
             "Age of physical memory sample, including time retained at its producer.");
    w.header("vision_bytes", "gauge",
             "Vision budget and live output window by rank; subsets of owned backing.");
    w.header("ple_rows_total", "counter", "PLE requested, cached and shared rows.");
    w.header("ple_reads_total", "counter", "Completed PLE storage reads.");
    w.header("expert_cache_bytes", "gauge", "Expert cache capacity, used and ready bytes.");
    for (const auto& rank : snapshot.ranks) {
        for (std::size_t i = 0; i < rank.attention.size(); ++i) {
            const auto& a = rank.attention[i];
            for (const auto& [name, value] :
                 std::array{std::pair{"forwards", a.forwards}, std::pair{"rows", a.rows},
                            std::pair{"valid_positions", a.valid_positions},
                            std::pair{"scheduled_positions", a.scheduled_positions}})
                w.out << "ninfer_rank_attention_work_total{rank=\"" << rank.rank << "\",kind=\""
                      << kExecutionKindNames[i] << "\",work=\"" << name << "\"} " << value << '\n';
        }
        if (const auto age = product::physical_sample_age_ns(rank, now))
            w.out << "ninfer_physical_memory_sample_age_seconds{rank=\"" << rank.rank << "\"} "
                  << *age * 1e-9 << '\n';
        if (rank.memory.vision) {
            const auto& v = *rank.memory.vision;
            for (const auto& [name, value] :
                 std::array{std::pair{"budget", v.budget_bytes},
                            std::pair{"output_capacity", v.output_capacity_bytes},
                            std::pair{"output_active", v.output_active_bytes}})
                w.out << "ninfer_vision_bytes{rank=\"" << rank.rank << "\",kind=\"" << name
                      << "\"} " << value << '\n';
        }
        if (rank.memory.ple) {
            const auto& p = *rank.memory.ple;
            for (const auto& [name, value] :
                 std::array{std::pair{"requested", p.rows}, std::pair{"cached", p.cache_hits},
                            std::pair{"shared", p.shared_rows}})
                w.out << "ninfer_ple_rows_total{rank=\"" << rank.rank << "\",kind=\"" << name
                      << "\"} " << value << '\n';
            w.out << "ninfer_ple_reads_total{rank=\"" << rank.rank << "\"} " << p.reads << '\n';
        }
        if (rank.memory.experts) {
            const auto& e = *rank.memory.experts;
            for (const auto& [name, value] :
                 std::array{std::pair{"capacity", e.cache_bytes}, std::pair{"used", e.used_bytes},
                            std::pair{"ready", e.ready_bytes}})
                w.out << "ninfer_expert_cache_bytes{rank=\"" << rank.rank << "\",kind=\"" << name
                      << "\"} " << value << '\n';
        }
    }
    w.gauge("media_live_bytes", snapshot.media.live_bytes,
            "Prepared media pinned by current consumers.");
    w.gauge("media_retained_bytes", snapshot.media.retained_bytes, "Retained reusable media.");
    w.gauge("media_queued_tasks", snapshot.media.queued_tasks, "Queued preprocessing tasks.");
    w.gauge("media_active_tasks", snapshot.media.active_tasks, "Active preprocessing tasks.");
    w.counter("media_hits_total", snapshot.media.hits, "Media cache hits.");
    w.counter("media_misses_total", snapshot.media.misses, "Media cache misses.");
    w.counter("media_singleflight_waits_total", snapshot.media.singleflight_waits,
              "Shared in-flight media preparations.");
    w.counter("media_evictions_total", snapshot.media.evictions, "Media cache evictions.");
}

} // namespace

void Metrics::configure(std::string model, const EngineOptions& options,
                        const StartupReport& startup, double start_seconds) {
    model_         = std::move(model);
    options_       = options;
    startup_       = startup;
    start_seconds_ = start_seconds;
}

std::string Metrics::render(const EngineSnapshot& snapshot, const ServiceSnapshot& service,
                            bool ready) const {
    PrometheusWriter w;
    const auto now =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count());
    render_constraints_and_server_info(w, snapshot, service, ready, model_, options_,
                                       start_seconds_);
    render_runtime_and_context_pools(w, snapshot);
    render_transfers_host_and_requests(w, snapshot, service);
    render_executions_and_scoring(w, snapshot);
    render_ranks_core(w, snapshot, startup_, now);
    render_service_prefix_and_placements(w, snapshot, service);
    render_execution_histograms(w, snapshot);
    render_ranks_detail_and_media(w, snapshot, now);
    return w.out.str();
}

} // namespace ninfer::serve
