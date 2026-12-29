#include "ninfer/obs/format_pretty.h"

#include <iomanip>
#include <sstream>

namespace ninfer::obs {
namespace {

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

double ms(std::uint64_t ns) { return static_cast<double>(ns) / 1.e6; }

} // namespace

std::string format_boot_summary_pretty(const InstanceInfo& info) {
    const auto& t      = info.topology;
    const auto& model  = info.model;
    const auto& limits = model.limits;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << "┌─ NInfer Serving Summary ────────────────────────────────────\n"
        << "│ " << info.binary << " " << info.version << "   " << info.instance_id << " ("
        << info.role << ")  " << info.listen_host << ":" << info.listen_port << "\n"
        << "│ Model     " << model.model_id << "  " << model.architecture
        << "  KV=" << model.kv_quant << "  speculative=" << model.speculative.mode
        << "  graph=" << (model.graph.enabled ? "on" : "off") << "\n"
        << "│ Topology  world=" << t.world_size << "  DP=" << t.dp << "  PP=" << t.pp
        << "  PCP=" << t.pcp << "  TP=" << t.tp << "  DCP=" << t.dcp << "  KV_CP=" << t.kv_cp
        << "  SP=" << t.sp << "  EP=" << t.ep << "  ETP=" << t.etp << "  vocab_TP=" << t.vocab_tp
        << "\n"
        << "│ Limits    batch=" << limits.max_batch_size_total << " ("
        << limits.max_batch_size_per_replica << "/replica)  context=" << limits.max_context_tokens
        << "  prefill chunk=" << limits.prefill_chunk_tokens << "\n"
        << "│ KV        " << info.capacity.kv_tokens_total_peak << " tokens peak  "
        << info.capacity.kv_tokens_total_at_max_batch << " at max batch\n";
    if (info.pd.enabled)
        out << "│ P/D       " << info.pd.pool_role << "  " << info.pd.handoff_mode
            << "  staging=" << info.pd.staging_ring_mb << " MiB\n";
    for (const auto& rank : info.ranks) {
        const auto& mem = rank.memory;
        out << "│ Rank " << rank.rank << "    " << rank.hostname << "  " << rank.device_name << " #"
            << rank.device_id << "  " << gib(mem.device_total_bytes) << " GiB  "
            << rank.comm_backend << "\n"
            << "│           weights=" << gib(mem.device_weights_bytes)
            << " GiB  workspace=" << gib(mem.device_workspace_bytes)
            << " GiB  arena=" << gib(mem.device_arena_bytes)
            << " GiB  host arena=" << gib(mem.host_arena_bytes)
            << " GiB  graphs=" << rank.warmup_graphs_captured << "\n";
    }
    out << "│ Startup   load=" << info.startup_timings_ms.model_load_rank0
        << " ms  warmup=" << info.startup_timings_ms.warmup_total_rank0
        << " ms (rank 0)  total=" << info.startup_timings_ms.total_boot << " ms\n"
        << "└─────────────────────────────────────────────────────────────";
    return out.str();
}

std::string format_heartbeat_pretty(const HeartbeatSnapshot& hb) {
    const auto& w = hb.window;
    std::ostringstream out;
    out << std::fixed << std::setprecision(1);
    if (hb.service == "router")
        out << "workers " << hb.workers_up << "/" << hb.workers_total << " up | ";
    out << "requests " << hb.running_requests << " running (" << hb.prefilling_requests
        << " prefilling, " << hb.decoding_requests << " decoding) " << hb.queued_requests
        << " queued" << " | prefill: " << w.prefill_tokens_per_second
        << " tok/s | decode: " << w.decode_tokens_per_second << " tok/s";
    if (w.average_decode_batch > 0.0)
        out << " (batch=" << w.average_decode_batch << ", " << std::setprecision(2)
            << w.step_cadence_ms << " ms/step)";
    if (hb.speculative_enabled && w.tokens_per_round > 0.0)
        out << " | accepted=" << std::setprecision(1) << w.speculative_acceptance_rate * 100.0
            << "% (" << std::setprecision(2) << w.tokens_per_round << " tok/round)";
    if (hb.arena_usable_bytes)
        out << " | pressure=" << std::setprecision(1) << hb.pressure_ratio * 100.0
            << "%  live=" << gib(hb.arena_live_bytes) << "/" << gib(hb.arena_usable_bytes)
            << " GiB";
    if (w.prefix_cache_hit_ratio > 0.0)
        out << " | prefix hit=" << std::setprecision(1) << w.prefix_cache_hit_ratio * 100.0 << "%";
    return out.str();
}

std::string format_request_log_pretty(const RequestRecord& r) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << "request=" << r.request_id << " "
        << ingress_name(r.ingress) << " " << r.api << " " << r.model << " " << r.phase
        << " status=" << r.http_status;
    if (!r.finish_reason.empty()) out << " finish=" << r.finish_reason;
    if (!r.error_code.empty()) out << " error=" << r.error_code;
    if (!r.prefill_instance_id.empty()) out << " prefill=" << r.prefill_instance_id;
    if (!r.decode_instance_id.empty()) out << " decode=" << r.decode_instance_id;
    out << " | input=" << r.prompt_tokens << " cached=" << r.cached_prompt_tokens
        << " output=" << r.completion_tokens << " reasoning=" << r.reasoning_tokens
        << " | queue=" << ms(r.queue_ns) << "ms ttft=" << ms(r.ttft_ns) << "ms tpot=" << r.tpot_ms()
        << "ms";
    if (r.pd_transfer_ns) out << " transfer=" << ms(r.pd_transfer_ns) << "ms";
    if (r.drafted_tokens)
        out << " | accepted=" << r.acceptance_rate() * 100.0 << "% (" << r.tokens_per_round()
            << " tok/round)";
    out << " | e2e=" << ms(r.e2e_ns) << "ms";
    return out.str();
}

std::string format_shutdown_summary_pretty(const ShutdownSummary& s) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << s.service << " shutdown after " << s.uptime_seconds
        << "s | requests " << s.completed_requests << " completed, " << s.cancelled_requests
        << " cancelled, " << s.failed_requests << " failed, " << s.rejected_requests
        << " rejected | prefill=" << s.computed_prefill_tokens
        << " reused=" << s.reused_prompt_tokens << " decode=" << s.committed_decode_tokens
        << " tokens";
    if (s.spec_drafts_proposed)
        out << " | accepted=" << ratio(s.spec_drafts_accepted, s.spec_drafts_proposed) * 100.0
            << "%";
    out << " | peak pressure=" << s.lifetime_max_pressure_ratio * 100.0
        << "% | preemptions=" << s.preemptions;
    return out.str();
}

} // namespace ninfer::obs
