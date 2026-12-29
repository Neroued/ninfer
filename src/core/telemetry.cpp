#include "ninfer/core/telemetry.h"

#include "ninfer/json/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace ninfer::obs {
namespace {

std::string format_commas_u64(std::uint64_t v) {
    const std::string raw = std::to_string(v);
    std::string out;
    out.reserve(raw.size() + raw.size() / 3);
    const std::size_t n = raw.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (i > 0 && ((n - i) % 3) == 0) out.push_back(',');
        out.push_back(raw[i]);
    }
    return out;
}

std::string format_gib(std::size_t bytes) {
    char buf[32];
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
    return buf;
}

std::string format_signed_gib(std::int64_t bytes) {
    char buf[32];
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::snprintf(buf, sizeof(buf), "%+.2f GiB", gib);
    return buf;
}

std::string format_fixed(double value, int decimals) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, value);
    return buf;
}

std::string format_rate_commas(double value, int decimals = 1) {
    if (!std::isfinite(value) || value < 0.0) value = 0.0;
    const auto whole = static_cast<std::uint64_t>(value);
    std::string s    = format_commas_u64(whole);
    if (decimals > 0) {
        const double frac = value - static_cast<double>(whole);
        char fbuf[32];
        std::snprintf(fbuf, sizeof(fbuf), "%.*f", decimals, frac);
        // fbuf is "0.xxx" or "1.0" on rounding carry
        if (fbuf[0] == '1') {
            s = format_commas_u64(whole + 1ULL);
            s.push_back('.');
            s.append(static_cast<std::size_t>(decimals), '0');
        } else {
            s.append(fbuf + 1);
        }
    }
    return s;
}

std::string format_topology(const BootReport& r) {
    std::string out = "TP=" + std::to_string(r.tp_size) + " PP=" + std::to_string(r.pp_size) +
                      " DP=" + std::to_string(r.dp_size) + " EP=" + std::to_string(r.ep_size);
    if (r.cp_size > 1U) out += " CP=" + std::to_string(r.cp_size);
    if (r.etp_size > 1U) out += " ETP=" + std::to_string(r.etp_size);
    if (r.world_size > 1U) out += " (world=" + std::to_string(r.world_size) + ")";
    return out;
}

std::string format_speculative(const BootReport& r) {
    if (r.speculative_mode.empty() || r.speculative_mode == "none" || r.draft_tokens == 0U) {
        return "none";
    }
    std::string out = r.speculative_mode + " (draft_tokens=" + std::to_string(r.draft_tokens);
    if (!r.proposal_head.empty() && r.proposal_head != "none") {
        out += ", proposal_head=" + r.proposal_head;
    }
    out += std::string(", adaptive=") + (r.speculative_adaptive ? "on" : "off") + ")";
    return out;
}

} // namespace

// ---------- BootReport ----------

std::string format_boot_summary_pretty(const BootReport& r) {
    std::vector<std::string> rows;
    rows.reserve(10);

    rows.push_back("Model       " + r.model_id + "  |  Architecture: " + r.architecture +
                   "  |  Topology: " + format_topology(r));

    std::string device_line =
        "Hardware    GPU " + std::to_string(r.device_id) + ": " + r.device_name;
    if (!r.compute_capability.empty()) device_line += " (SM " + r.compute_capability + ")";
    device_line += std::string("  |  Memory: ") + (r.unified_memory ? "unified" : "discrete");
    if (r.numa_node >= 0) device_line += "  |  NUMA: " + std::to_string(r.numa_node);
    if (r.rdma_hca_count > 0U) {
        device_line += "  |  RDMA: " + std::to_string(r.rdma_hca_count) + " HCAs";
    }
    rows.push_back(std::move(device_line));

    std::string ngram_label = r.ngram_placement;
    if (r.ngram_placement != "none" && !r.ngram_format.empty() && r.ngram_format != "none") {
        ngram_label += " (" + r.ngram_format;
        if (!r.ngram_artifact_path.empty()) { ngram_label += ", override"; }
        ngram_label += ")";
    }
    std::string rt1 = "Runtime     KV: " + r.kv_quant;
    if (!r.index_cache_quant.empty() && r.index_cache_quant != "none") {
        rt1 += "  |  IndexCache: " + r.index_cache_quant;
    }
    rt1 += "  |  LinearState: " + r.linear_state_dtype +
           "  |  Ngram: " + ngram_label + "  |  Graph: " + (r.graph_enabled ? "on" : "off") +
           "  |  Overlap: " + (r.overlap_enabled ? "on" : "off");
    rows.push_back(std::move(rt1));

    std::string rt2 = "            Speculative: " + format_speculative(r) +
                      "  |  PrefixCache: " + (r.prefix_cache ? "on" : "off") +
                      "  |  Vision: " + (r.vision_enabled ? "on" : "off");
    if (r.offload_moe_enabled) rt2 += "  |  OffloadMoE: on";
    rows.push_back(std::move(rt2));

    std::string lim = "Limits      MaxBatch: ";
    if (r.dp_size > 1U) {
        lim += format_commas_u64(static_cast<std::uint64_t>(r.max_batch_size) * r.dp_size) +
               " (" + format_commas_u64(r.max_batch_size) + "/rep)";
    } else {
        lim += format_commas_u64(r.max_batch_size);
    }
    lim += "  |  MaxContext: " + format_commas_u64(r.max_context_tokens) +
           "  |  PrefillChunk: " + format_commas_u64(r.prefill_chunk_tokens);
    rows.push_back(std::move(lim));

    const std::size_t ws_aux_bytes =
        r.device_workspace_bytes + r.device_aux_bytes + r.device_vision_pool_bytes;
    std::string mem1 = "Memory      VRAM: " + format_gib(r.device_total_bytes) +
                       "  |  Weights: " + format_gib(r.device_weights_bytes);
    if (r.device_expert_cache_bytes > 0U) {
        mem1 += "  |  ExpertCache: " + format_gib(r.device_expert_cache_bytes);
    }
    mem1 += "  |  Workspace: " + format_gib(ws_aux_bytes) +
            "  |  Arena: " + format_gib(r.device_arena_bytes);
    rows.push_back(std::move(mem1));

    std::string mem2 = "            Free: " + format_gib(r.device_free_post_boot_bytes) +
                       "  |  WarmupGrowth: " + format_signed_gib(r.device_warmup_growth_bytes) +
                       "  |  HostPinned: " + format_gib(r.host_pinned_bytes);
    if (r.host_arena_bytes > 0U) mem2 += "  |  HostArena: " + format_gib(r.host_arena_bytes);
    rows.push_back(std::move(mem2));

    if (r.dp_size > 1U) {
        const std::uint64_t dp = r.dp_size;
        rows.push_back(
            "Capacity    KV Pool: " +
            format_commas_u64(static_cast<std::uint64_t>(r.kv_capacity_tokens_peak) * dp) +
            " tokens (peak) / " +
            format_commas_u64(static_cast<std::uint64_t>(r.kv_capacity_tokens_at_max_batch) * dp) +
            " tokens (at MaxBatch)  [total across " + std::to_string(dp) + " DP replicas]");
        std::string cap_rep =
            "            Per-Replica: " + format_commas_u64(r.kv_capacity_tokens_peak) +
            " tokens (peak) / " + format_commas_u64(r.kv_capacity_tokens_at_max_batch) +
            " tokens (at MaxBatch)";
        if (r.max_state_slots_peak > 0U) {
            cap_rep += "  |  StateSlots: " + format_commas_u64(r.max_state_slots_peak) + " (" +
                       format_commas_u64(static_cast<std::uint64_t>(r.max_state_slots_peak) * dp) +
                       " total)";
        }
        rows.push_back(std::move(cap_rep));
    } else {
        std::string cap =
            "Capacity    KV Pool: " + format_commas_u64(r.kv_capacity_tokens_peak) +
            " tokens (peak) / " + format_commas_u64(r.kv_capacity_tokens_at_max_batch) +
            " tokens (at MaxBatch)";
        if (r.max_state_slots_peak > 0U) {
            cap += "  |  StateSlots: " + format_commas_u64(r.max_state_slots_peak);
        }
        rows.push_back(std::move(cap));
    }

    if (r.pd_enabled) {
        std::string pd_line = "PD          Role: " +
                              (r.pd_pool_role.empty() ? r.role : r.pd_pool_role);
        if (!r.pd_transfer_backends.empty()) {
            pd_line += "  |  Backends: ";
            for (std::size_t i = 0; i < r.pd_transfer_backends.size(); ++i) {
                if (i) pd_line.push_back(',');
                pd_line += r.pd_transfer_backends[i];
            }
        }
        if (!r.pd_data_bind_host.empty()) { pd_line += "  |  Bind: " + r.pd_data_bind_host; }
        if (!r.pd_advertised_host.empty()) {
            pd_line += "  |  Advertise: " + r.pd_advertised_host;
        }
        pd_line += "  |  Staging: " +
                   (r.pd_staging_ring_mb > 0U
                        ? (std::to_string(r.pd_staging_ring_mb) + " MiB")
                        : std::string("auto"));
        rows.push_back(std::move(pd_line));
    }

    rows.push_back("Endpoint    http://" + r.listen_host + ":" + std::to_string(r.listen_port) +
                   "  |  Instance: " + r.instance_id + "  |  Role: " + r.role +
                   "  |  Boot: " + format_fixed(r.total_boot_ms / 1000.0, 2) + "s");

    std::size_t inner_width = 76;
    for (const auto& line : rows) { inner_width = std::max(inner_width, line.size()); }

    const std::string title = " NInfer Serving Summary ";
    std::string out;
    out.reserve((inner_width + 8) * (rows.size() + 2));

    // Top border
    out.append("┌─");
    out.append(title);
    const std::size_t top_used = 1 + title.size();
    const std::size_t top_dash = (inner_width + 2 > top_used) ? (inner_width + 2 - top_used) : 2;
    for (std::size_t i = 0; i < top_dash; ++i) out.append("─");
    out.append("┐\n");

    for (const auto& line : rows) {
        out.append("│ ");
        out.append(line);
        if (line.size() < inner_width) out.append(inner_width - line.size(), ' ');
        out.append(" │\n");
    }

    // Bottom border
    out.append("└");
    for (std::size_t i = 0; i < inner_width + 2; ++i) out.append("─");
    out.append("┘");
    return out;
}

void write_boot_report_json(json::Writer& w, const BootReport& r) {
    w.begin_obj();
    w.key("schema_version");
    w.val_u64(3);
    w.key("version");
    w.val_str(r.version);
    w.key("binary");
    w.val_str(r.binary);
    w.key("instance_id");
    w.val_str(r.instance_id);
    w.key("role");
    w.val_str(r.role);
    w.key("listen_host");
    w.val_str(r.listen_host);
    w.key("listen_port");
    w.val_u64(r.listen_port);

    w.key("hardware");
    w.begin_obj();
    w.key("device_id");
    w.val_i64(r.device_id);
    w.key("device_name");
    w.val_str(r.device_name);
    w.key("compute_capability");
    w.val_str(r.compute_capability);
    w.key("unified_memory");
    w.val_bool(r.unified_memory);
    w.key("numa_node");
    w.val_i64(r.numa_node);
    w.key("rdma_hca_count");
    w.val_u64(r.rdma_hca_count);
    w.key("comm_backend");
    w.val_str(r.comm_backend);
    w.end_obj();

    w.key("topology");
    w.begin_obj();
    w.key("world_size");
    w.val_u64(r.world_size);
    w.key("tp_size");
    w.val_u64(r.tp_size);
    w.key("pp_size");
    w.val_u64(r.pp_size);
    w.key("dp_size");
    w.val_u64(r.dp_size);
    w.key("cp_size");
    w.val_u64(r.cp_size);
    w.key("ep_size");
    w.val_u64(r.ep_size);
    w.key("etp_size");
    w.val_u64(r.etp_size);
    w.end_obj();

    w.key("model");
    w.begin_obj();
    w.key("model_id");
    w.val_str(r.model_id);
    w.key("architecture");
    w.val_str(r.architecture);
    w.key("artifact_path");
    w.val_str(r.artifact_path);
    w.key("artifact_bytes");
    w.val_u64(r.artifact_bytes);
    w.key("kv_quant");
    w.val_str(r.kv_quant);
    w.key("index_cache_quant");
    w.val_str(r.index_cache_quant);
    w.key("linear_state_dtype");
    w.val_str(r.linear_state_dtype);
    w.key("ngram_placement");
    w.val_str(r.ngram_placement);
    w.key("ngram_format");
    w.val_str(r.ngram_format);
    w.key("ngram_artifact_path");
    w.val_str(r.ngram_artifact_path);
    w.key("ngram_table_bytes");
    w.val_u64(r.ngram_table_bytes);
    w.key("speculative_mode");
    w.val_str(r.speculative_mode);
    w.key("draft_tokens");
    w.val_u64(r.draft_tokens);
    w.key("proposal_head");
    w.val_str(r.proposal_head);
    w.key("speculative_adaptive");
    w.val_bool(r.speculative_adaptive);
    w.key("graph_enabled");
    w.val_bool(r.graph_enabled);
    w.key("graph_buckets");
    w.begin_arr();
    for (std::uint32_t b : r.graph_buckets) w.val_u64(b);
    w.end_arr();
    w.key("overlap_enabled");
    w.val_bool(r.overlap_enabled);
    w.key("prefix_cache");
    w.val_bool(r.prefix_cache);
    w.key("vision_enabled");
    w.val_bool(r.vision_enabled);
    w.key("offload_moe_enabled");
    w.val_bool(r.offload_moe_enabled);
    w.key("max_batch_size");
    w.val_u64(r.max_batch_size);
    w.key("max_context_tokens");
    w.val_u64(r.max_context_tokens);
    w.key("prefill_chunk_tokens");
    w.val_u64(r.prefill_chunk_tokens);
    w.end_obj();

    w.key("memory");
    w.begin_obj();
    w.key("device_total_bytes");
    w.val_u64(r.device_total_bytes);
    w.key("device_ceiling_bytes");
    w.val_u64(r.device_ceiling_bytes);
    w.key("device_weights_bytes");
    w.val_u64(r.device_weights_bytes);
    w.key("device_expert_cache_bytes");
    w.val_u64(r.device_expert_cache_bytes);
    w.key("device_workspace_bytes");
    w.val_u64(r.device_workspace_bytes);
    w.key("device_aux_bytes");
    w.val_u64(r.device_aux_bytes);
    w.key("device_vision_pool_bytes");
    w.val_u64(r.device_vision_pool_bytes);
    w.key("device_comm_retained_bytes");
    w.val_u64(r.device_comm_retained_bytes);
    w.key("device_arena_bytes");
    w.val_u64(r.device_arena_bytes);
    w.key("device_warmup_growth_bytes");
    w.val_i64(r.device_warmup_growth_bytes);
    w.key("device_free_post_boot_bytes");
    w.val_u64(r.device_free_post_boot_bytes);
    w.key("host_total_bytes");
    w.val_u64(r.host_total_bytes);
    w.key("host_arena_bytes");
    w.val_u64(r.host_arena_bytes);
    w.key("host_pinned_bytes");
    w.val_u64(r.host_pinned_bytes);
    w.key("host_free_post_boot_bytes");
    w.val_u64(r.host_free_post_boot_bytes);
    const std::uint64_t dp_mult = std::max<std::uint64_t>(1U, r.dp_size);
    w.key("kv_capacity_tokens_peak");
    w.val_u64(r.kv_capacity_tokens_peak);
    w.key("kv_capacity_tokens_at_max_batch");
    w.val_u64(r.kv_capacity_tokens_at_max_batch);
    w.key("kv_capacity_tokens_total_peak");
    w.val_u64(static_cast<std::uint64_t>(r.kv_capacity_tokens_peak) * dp_mult);
    w.key("kv_capacity_tokens_total_at_max_batch");
    w.val_u64(static_cast<std::uint64_t>(r.kv_capacity_tokens_at_max_batch) * dp_mult);
    w.key("max_state_slots_peak");
    w.val_u64(r.max_state_slots_peak);
    w.end_obj();

    if (r.pd_enabled) {
        w.key("pd");
        w.begin_obj();
        w.key("enabled");
        w.val_bool(true);
        w.key("pool_role");
        w.val_str(r.pd_pool_role.empty() ? r.role : r.pd_pool_role);
        w.key("transfer_backends");
        w.begin_arr();
        for (const auto& b : r.pd_transfer_backends) w.val_str(b);
        w.end_arr();
        w.key("data_bind_host");
        w.val_str(r.pd_data_bind_host);
        w.key("advertised_host");
        w.val_str(r.pd_advertised_host);
        w.key("staging_ring_mb");
        w.val_u64(r.pd_staging_ring_mb);
        w.end_obj();
    }

    w.key("model_startup_scope");
    w.val_str("rank0");
    w.key("warmup_graphs_captured");
    w.val_u64(r.warmup_graphs_captured);
    w.key("startup_timings_ms");
    w.begin_obj();
    w.key("fabric_probe");
    w.val_f64(r.fabric_probe_ms);
    w.key("model_load");
    w.val_f64(r.model_load_ms);
    w.key("warmup_total");
    w.val_f64(r.warmup_total_ms);
    w.key("warmup_prefill");
    w.val_f64(r.warmup_prefill_ms);
    w.key("warmup_graphs");
    w.val_f64(r.warmup_graph_ms);
    w.key("warmup_vision");
    w.val_f64(r.warmup_vision_ms);
    w.key("total_boot");
    w.val_f64(r.total_boot_ms);
    w.end_obj();

    w.end_obj();
}

std::string encode_boot_report_json(const BootReport& report) {
    std::string out;
    out.reserve(1536);
    json::Writer w(out);
    write_boot_report_json(w, report);
    return out;
}

// ---------- RequestTelemetry ----------

void write_request_telemetry_json(json::Writer& w, const RequestTelemetry& m) {
    auto ns_to_ms = [](std::uint64_t ns) -> double { return static_cast<double>(ns) / 1.0e6; };

    w.begin_obj();
    w.key("request_id");
    w.val_u64(m.request_id);
    if (!m.trace_id.empty()) {
        w.key("trace_id");
        w.val_str(m.trace_id);
    }
    w.key("replica_id");
    w.val_u64(m.replica_id);
    w.key("stream");
    w.val_bool(m.stream);
    w.key("finish_reason");
    w.val_str(m.finish_reason);

    w.key("timings_ms");
    w.begin_obj();
    w.key("preprocess");
    w.val_f64(ns_to_ms(m.preprocess_ns));
    w.key("queue");
    w.val_f64(ns_to_ms(m.queue_ns));
    w.key("pd_transfer");
    w.val_f64(ns_to_ms(m.pd_transfer_ns));
    w.key("prefill");
    w.val_f64(ns_to_ms(m.prefill_ns));
    w.key("ttft");
    w.val_f64(ns_to_ms(m.ttft_ns));
    w.key("decode");
    w.val_f64(ns_to_ms(m.decode_ns));
    w.key("e2e");
    w.val_f64(ns_to_ms(m.e2e_ns));
    w.key("tpot");
    w.val_f64(m.tpot_ms());
    w.end_obj();

    w.key("tokens");
    w.begin_obj();
    w.key("prompt");
    w.val_u64(m.prompt_tokens);
    w.key("cached_prompt");
    w.val_u64(m.cached_prompt_tokens);
    w.key("computed_prefill");
    w.val_u64(m.computed_prefill_tokens);
    w.key("completion");
    w.val_u64(m.completion_tokens);
    w.key("reasoning");
    w.val_u64(m.reasoning_tokens);
    w.key("committed_decode");
    w.val_u64(m.committed_decode_tokens);
    w.end_obj();

    w.key("rates");
    w.begin_obj();
    w.key("prefill_tokens_per_second");
    w.val_f64(m.prefill_tokens_per_second());
    w.key("decode_tokens_per_second");
    w.val_f64(m.decode_tokens_per_second());
    w.end_obj();

    w.key("speculative");
    w.begin_obj();
    w.key("decode_rounds");
    w.val_u64(m.decode_rounds);
    w.key("speculative_rounds");
    w.val_u64(m.speculative_rounds);
    w.key("drafted_tokens");
    w.val_u64(m.drafted_tokens);
    w.key("accepted_tokens");
    w.val_u64(m.accepted_tokens);
    w.key("fallback_steps");
    w.val_u64(m.fallback_steps);
    w.key("acceptance_rate");
    w.val_f64(m.acceptance_rate());
    w.key("tokens_per_round");
    w.val_f64(m.tokens_per_round());
    w.end_obj();

    w.key("scheduling");
    w.begin_obj();
    w.key("preemptions");
    w.val_u64(m.preemptions);
    w.key("host_restores");
    w.val_u64(m.host_restores);
    w.end_obj();

    w.end_obj();
}

std::string format_request_log_pretty(const RequestTelemetry& m) {
    std::string out;
    out.reserve(256);
    out += "status=" + std::to_string(m.http_status) +
           " finish=" + m.finish_reason + " | input=" + std::to_string(m.prompt_tokens) +
           " cached=" + std::to_string(m.cached_prompt_tokens) +
           " output=" + std::to_string(m.completion_tokens) +
           " reasoning=" + std::to_string(m.reasoning_tokens) +
           " | ttft=" + format_fixed(static_cast<double>(m.ttft_ns) / 1.0e6, 1) + "ms" +
           " prefill=" + format_rate_commas(m.prefill_tokens_per_second(), 1) + " tok/s" +
           " decode=" + format_rate_commas(m.decode_tokens_per_second(), 1) + " tok/s";
    if (m.drafted_tokens > 0U) {
        out += " | acceptance=" + format_fixed(m.acceptance_rate() * 100.0, 1) + "% (" +
               format_fixed(m.tokens_per_round(), 2) + " tok/round)";
    }
    out += " | e2e=" + format_fixed(static_cast<double>(m.e2e_ns) / 1.0e9, 2) + "s";
    return out;
}

} // namespace ninfer::obs
