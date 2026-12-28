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

double timing_percentile(std::span<const double> sorted_vals, double pct) noexcept {
    if (sorted_vals.empty()) { return 0.0; }
    if (sorted_vals.size() == 1U) { return sorted_vals[0]; }
    const double pos  = static_cast<double>(sorted_vals.size() - 1U) * (pct / 100.0);
    const auto lo     = static_cast<std::size_t>(std::floor(pos));
    const auto hi     = std::min(sorted_vals.size() - 1U, lo + 1U);
    const double frac = pos - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

TimingMetricStats compute_timing_stats(std::vector<double>& vals_ms) {
    TimingMetricStats out{};
    if (vals_ms.empty()) { return out; }
    double sum = 0.0;
    for (double v : vals_ms) { sum += v; }
    std::sort(vals_ms.begin(), vals_ms.end());
    out.mean_ms = sum / static_cast<double>(vals_ms.size());
    out.p50_ms  = timing_percentile(vals_ms, 50.0);
    out.p95_ms  = timing_percentile(vals_ms, 95.0);
    return out;
}

void write_timing_metric_json(json::Writer& w, std::string_view key, const TimingMetricStats& m) {
    w.key(key);
    w.begin_obj();
    w.key("mean_ms");
    w.val_f64(m.mean_ms);
    w.key("p50_ms");
    w.val_f64(m.p50_ms);
    w.key("p95_ms");
    w.val_f64(m.p95_ms);
    w.end_obj();
}

void write_bucket_json(json::Writer& w, const StepBucketSnapshot& b, bool include_steady) {
    w.begin_obj();
    w.key("steps");
    w.val_u64(b.steps);
    w.key("rows");
    w.val_u64(b.rows);
    w.key("input_tokens");
    w.val_u64(b.input_tokens);
    w.key("committed_tokens");
    w.val_u64(b.committed_tokens);
    w.key("drafted_tokens");
    w.val_u64(b.drafted_tokens);
    w.key("accepted_tokens");
    w.val_u64(b.accepted_tokens);
    w.key("cadence_ms");
    w.val_f64(b.cadence_ms());
    w.key("latency_mean_ms");
    w.val_f64(b.latency_mean_ms());
    w.key("latency_min_ms");
    w.val_f64(b.min_latency_ms());
    w.key("latency_max_ms");
    w.val_f64(b.max_latency_ms());
    w.key("busy_cadence_ns");
    w.val_u64(b.busy_cadence_ns);
    w.key("total_latency_ns");
    w.val_u64(b.total_latency_ns);
    if (include_steady) {
        w.key("steady_steps");
        w.val_u64(b.steady_steps);
        w.key("steady_tokens");
        w.val_u64(b.steady_tokens);
        w.key("steady_ns");
        w.val_u64(b.steady_ns);
        w.key("steady_cadence_ms");
        w.val_f64(b.steady_cadence_ms());
        w.key("steady_decode_tokens_per_second");
        w.val_f64(b.steady_decode_tokens_per_second());
    }
    w.end_obj();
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

// ---------- StepMetricsTable ----------

StepMetricsTable::StepMetricsTable(std::uint32_t max_batch_capacity)
    : max_batch_capacity_(max_batch_capacity),
      decode_by_batch_(std::make_unique<AtomicBucket[]>(static_cast<std::size_t>(max_batch_capacity) + 1U)) {}

void StepMetricsTable::update_bucket(AtomicBucket& b, const StepCommitRecord& rec,
                                     bool record_steady, std::uint64_t steady_delta_ns) noexcept {
    const std::uint64_t elapsed =
        (rec.committed_ns >= rec.submitted_ns) ? (rec.committed_ns - rec.submitted_ns) : 0ULL;
    const std::uint64_t prev_done = b.last_done_ns.load(std::memory_order_relaxed);
    const std::uint64_t eff_start = std::max(rec.submitted_ns, prev_done);
    const std::uint64_t cadence_delta =
        (rec.committed_ns >= eff_start) ? (rec.committed_ns - eff_start) : 0ULL;
    const std::uint64_t new_done = std::max(prev_done, rec.committed_ns);

    b.steps.store(b.steps.load(std::memory_order_relaxed) + 1ULL, std::memory_order_relaxed);
    b.rows.store(b.rows.load(std::memory_order_relaxed) + rec.active_rows,
                 std::memory_order_relaxed);
    b.input_tokens.store(b.input_tokens.load(std::memory_order_relaxed) + rec.input_tokens,
                         std::memory_order_relaxed);
    b.committed_tokens.store(
        b.committed_tokens.load(std::memory_order_relaxed) + rec.committed_decode_tokens,
        std::memory_order_relaxed);
    b.drafted_tokens.store(b.drafted_tokens.load(std::memory_order_relaxed) + rec.drafted_tokens,
                           std::memory_order_relaxed);
    b.accepted_tokens.store(
        b.accepted_tokens.load(std::memory_order_relaxed) + rec.accepted_tokens,
        std::memory_order_relaxed);
    b.total_latency_ns.store(b.total_latency_ns.load(std::memory_order_relaxed) + elapsed,
                             std::memory_order_relaxed);
    b.busy_cadence_ns.store(b.busy_cadence_ns.load(std::memory_order_relaxed) + cadence_delta,
                            std::memory_order_relaxed);
    b.last_done_ns.store(new_done, std::memory_order_relaxed);

    const std::uint64_t cur_min = b.min_latency_ns.load(std::memory_order_relaxed);
    if (elapsed < cur_min) b.min_latency_ns.store(elapsed, std::memory_order_relaxed);
    const std::uint64_t cur_max = b.max_latency_ns.load(std::memory_order_relaxed);
    if (elapsed > cur_max) b.max_latency_ns.store(elapsed, std::memory_order_relaxed);

    if (record_steady && steady_delta_ns > 0ULL) {
        b.steady_steps.store(b.steady_steps.load(std::memory_order_relaxed) + 1ULL,
                             std::memory_order_relaxed);
        b.steady_tokens.store(
            b.steady_tokens.load(std::memory_order_relaxed) + rec.committed_decode_tokens,
            std::memory_order_relaxed);
        b.steady_ns.store(b.steady_ns.load(std::memory_order_relaxed) + steady_delta_ns,
                          std::memory_order_relaxed);
    }
}

StepBucketSnapshot StepMetricsTable::read_bucket(const AtomicBucket& b) noexcept {
    StepBucketSnapshot out{};
    out.steps            = b.steps.load(std::memory_order_relaxed);
    out.rows             = b.rows.load(std::memory_order_relaxed);
    out.input_tokens     = b.input_tokens.load(std::memory_order_relaxed);
    out.committed_tokens = b.committed_tokens.load(std::memory_order_relaxed);
    out.drafted_tokens   = b.drafted_tokens.load(std::memory_order_relaxed);
    out.accepted_tokens  = b.accepted_tokens.load(std::memory_order_relaxed);
    out.total_latency_ns = b.total_latency_ns.load(std::memory_order_relaxed);
    out.busy_cadence_ns  = b.busy_cadence_ns.load(std::memory_order_relaxed);
    out.min_latency_ns =
        out.steps > 0U ? b.min_latency_ns.load(std::memory_order_relaxed) : 0ULL;
    out.max_latency_ns = b.max_latency_ns.load(std::memory_order_relaxed);
    out.steady_steps   = b.steady_steps.load(std::memory_order_relaxed);
    out.steady_tokens  = b.steady_tokens.load(std::memory_order_relaxed);
    out.steady_ns      = b.steady_ns.load(std::memory_order_relaxed);
    return out;
}

void StepMetricsTable::notify_preemption() noexcept { preemption_latched_ = true; }

void StepMetricsTable::record_commit(const StepCommitRecord& rec) noexcept {
    const bool had_preemption = rec.preemption_occurred || preemption_latched_;
    preemption_latched_       = false;

    bool record_steady            = false;
    std::uint64_t steady_delta_ns = 0ULL;
    if (rec.kind != StepKind::Prefill && rec.pure_decode && !had_preemption &&
        rec.active_rows > 0U) {
        if (rec.active_rows == last_pure_decode_batch_ &&
            rec.committed_ns > last_pure_decode_ns_) {
            record_steady   = true;
            steady_delta_ns = rec.committed_ns - last_pure_decode_ns_;
        }
        last_pure_decode_batch_ = rec.active_rows;
        last_pure_decode_ns_    = rec.committed_ns;
    } else {
        last_pure_decode_batch_ = 0U;
        last_pure_decode_ns_    = 0ULL;
    }

    const std::uint64_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1ULL, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_acq_rel);

    if (rec.kind == StepKind::Prefill) {
        update_bucket(prefill_, rec, false, 0ULL);
    } else if (rec.kind == StepKind::SpeculativeVerify) {
        update_bucket(speculative_verify_, rec, record_steady, steady_delta_ns);
        if (rec.active_rows > 0U && rec.active_rows <= max_batch_capacity_) {
            update_bucket(decode_by_batch_[rec.active_rows], rec, record_steady, steady_delta_ns);
        }
    } else {
        update_bucket(decode_, rec, record_steady, steady_delta_ns);
        if (rec.active_rows > 0U && rec.active_rows <= max_batch_capacity_) {
            update_bucket(decode_by_batch_[rec.active_rows], rec, record_steady, steady_delta_ns);
        }
    }

    seq_.store(s + 2ULL, std::memory_order_release);
}

StepMetricsSnapshot StepMetricsTable::snapshot() const {
    StepMetricsSnapshot snap{};
    for (;;) {
        const std::uint64_t s1 = seq_.load(std::memory_order_acquire);
        if ((s1 & 1ULL) != 0ULL) continue;

        snap.prefill            = read_bucket(prefill_);
        snap.decode             = read_bucket(decode_);
        snap.speculative_verify = read_bucket(speculative_verify_);
        snap.decode_by_batch.clear();
        for (std::uint32_t b = 1U; b <= max_batch_capacity_; ++b) {
            if (decode_by_batch_[b].steps.load(std::memory_order_relaxed) > 0U) {
                snap.decode_by_batch.push_back(
                    BatchStepBucketSnapshot{b, read_bucket(decode_by_batch_[b])});
            }
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t s2 = seq_.load(std::memory_order_acquire);
        if (s1 == s2) break;
    }
    return snap;
}

void write_step_metrics_json(json::Writer& w, const StepMetricsSnapshot& snap) {
    w.begin_obj();
    w.key("prefill");
    write_bucket_json(w, snap.prefill, /*include_steady=*/false);
    w.key("decode");
    write_bucket_json(w, snap.decode, /*include_steady=*/true);
    w.key("speculative_verify");
    write_bucket_json(w, snap.speculative_verify, /*include_steady=*/true);
    w.key("decode_by_batch");
    w.begin_arr();
    for (const auto& entry : snap.decode_by_batch) {
        w.begin_obj();
        w.key("batch");
        w.val_u64(entry.batch);
        w.key("steps");
        w.val_u64(entry.bucket.steps);
        w.key("rows");
        w.val_u64(entry.bucket.rows);
        w.key("committed_tokens");
        w.val_u64(entry.bucket.committed_tokens);
        w.key("drafted_tokens");
        w.val_u64(entry.bucket.drafted_tokens);
        w.key("accepted_tokens");
        w.val_u64(entry.bucket.accepted_tokens);
        w.key("cadence_ms");
        w.val_f64(entry.bucket.cadence_ms());
        w.key("latency_mean_ms");
        w.val_f64(entry.bucket.latency_mean_ms());
        w.key("latency_min_ms");
        w.val_f64(entry.bucket.min_latency_ms());
        w.key("latency_max_ms");
        w.val_f64(entry.bucket.max_latency_ms());
        w.key("busy_cadence_ns");
        w.val_u64(entry.bucket.busy_cadence_ns);
        w.key("total_latency_ns");
        w.val_u64(entry.bucket.total_latency_ns);
        w.key("steady_steps");
        w.val_u64(entry.bucket.steady_steps);
        w.key("steady_tokens");
        w.val_u64(entry.bucket.steady_tokens);
        w.key("steady_ns");
        w.val_u64(entry.bucket.steady_ns);
        w.key("steady_cadence_ms");
        w.val_f64(entry.bucket.steady_cadence_ms());
        w.key("steady_decode_tokens_per_second");
        w.val_f64(entry.bucket.steady_decode_tokens_per_second());
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
}

// ---------- StepTimingSummary ----------

StepTimingSummary summarize_step_timings(std::span<const StepCommitRecord> records,
                                         std::uint32_t required_batch) {
    StepTimingSummary out{};
    if (records.empty()) { return out; }

    const std::size_t cap = records.size();
    std::vector<double> cadence_ms;
    std::vector<double> gpu_active_ms;
    std::vector<double> host_bubble_ms;
    std::vector<double> poll_commit_ms;
    std::vector<double> schedule_prep_ms;
    std::vector<double> control_wire_ms;
    std::vector<double> stage_launch_ms;
    cadence_ms.reserve(cap);
    gpu_active_ms.reserve(cap);
    host_bubble_ms.reserve(cap);
    poll_commit_ms.reserve(cap);
    schedule_prep_ms.reserve(cap);
    control_wire_ms.reserve(cap);
    stage_launch_ms.reserve(cap);

    bool has_prev                   = false;
    std::uint64_t prev_committed_ns = 0;

    for (const auto& rec : records) {
        if (required_batch > 0U) {
            if (rec.kind == StepKind::Prefill || !rec.pure_decode || rec.preemption_occurred ||
                rec.active_rows != required_batch) {
                has_prev = false;
                continue;
            }
        }
        if (!rec.timing.present) {
            has_prev = false;
            continue;
        }

        const std::uint64_t cadence_ns =
            (has_prev && !rec.preemption_occurred && rec.committed_ns >= prev_committed_ns)
                ? (rec.committed_ns - prev_committed_ns)
                : ((rec.committed_ns >= rec.submitted_ns) ? (rec.committed_ns - rec.submitted_ns)
                                                          : 0ULL);
        has_prev          = true;
        prev_committed_ns = rec.committed_ns;

        const std::uint64_t gpu_ns = rec.timing.gpu_active_ns;
        const std::uint64_t bubble_ns =
            (cadence_ns > gpu_ns) ? (cadence_ns - gpu_ns) : 0ULL;

        out.total_cadence_ns += cadence_ns;
        out.total_gpu_active_ns += gpu_ns;

        cadence_ms.push_back(static_cast<double>(cadence_ns) / 1.0e6);
        gpu_active_ms.push_back(static_cast<double>(gpu_ns) / 1.0e6);
        host_bubble_ms.push_back(static_cast<double>(bubble_ns) / 1.0e6);
        poll_commit_ms.push_back(static_cast<double>(rec.timing.poll_commit_ns) / 1.0e6);
        schedule_prep_ms.push_back(static_cast<double>(rec.timing.schedule_prep_ns) / 1.0e6);
        control_wire_ms.push_back(static_cast<double>(rec.timing.control_wire_ns) / 1.0e6);
        stage_launch_ms.push_back(static_cast<double>(rec.timing.stage_launch_ns) / 1.0e6);
    }

    if (cadence_ms.empty()) { return out; }

    out.samples       = static_cast<std::uint64_t>(cadence_ms.size());
    out.cadence       = compute_timing_stats(cadence_ms);
    out.gpu_active    = compute_timing_stats(gpu_active_ms);
    out.host_bubble   = compute_timing_stats(host_bubble_ms);
    out.poll_commit   = compute_timing_stats(poll_commit_ms);
    out.schedule_prep = compute_timing_stats(schedule_prep_ms);
    out.control_wire  = compute_timing_stats(control_wire_ms);
    out.stage_launch  = compute_timing_stats(stage_launch_ms);
    if (out.total_cadence_ns > 0ULL) {
        out.gpu_utilization_pct = 100.0 * static_cast<double>(out.total_gpu_active_ns) /
                                  static_cast<double>(out.total_cadence_ns);
    }
    return out;
}

void write_step_timing_summary_json(json::Writer& w, const StepTimingSummary& s) {
    w.begin_obj();
    w.key("samples");
    w.val_u64(s.samples);
    w.key("gpu_utilization_pct");
    w.val_f64(s.gpu_utilization_pct);
    write_timing_metric_json(w, "cadence", s.cadence);
    write_timing_metric_json(w, "gpu_active", s.gpu_active);
    write_timing_metric_json(w, "host_bubble", s.host_bubble);
    write_timing_metric_json(w, "poll_commit", s.poll_commit);
    write_timing_metric_json(w, "schedule_prep", s.schedule_prep);
    write_timing_metric_json(w, "control_wire", s.control_wire);
    write_timing_metric_json(w, "stage_launch", s.stage_launch);
    w.end_obj();
}

// ---------- RollingWindow ----------

RollingWindow::RollingWindow(std::size_t capacity)
    : ring_(std::max<std::size_t>(2U, capacity)) {}

void RollingWindow::record(const WindowSample& sample) {
    ring_[head_] = sample;
    head_        = (head_ + 1U) % ring_.size();
    if (count_ < ring_.size()) ++count_;
}

WindowRates RollingWindow::rates(std::uint32_t horizon_seconds) const noexcept {
    WindowRates out{};
    if (count_ < 2U) return out;

    const std::size_t latest_idx = (head_ + ring_.size() - 1U) % ring_.size();
    const WindowSample& latest   = ring_[latest_idx];
    const std::uint64_t target_ns =
        static_cast<std::uint64_t>(std::max<std::uint32_t>(1U, horizon_seconds)) *
        1'000'000'000ULL;

    // Walk backward to find the sample closest to (but at most) horizon_seconds old.
    std::size_t base_idx = (head_ + ring_.size() - count_) % ring_.size();
    for (std::size_t back = 1U; back < count_; ++back) {
        const std::size_t idx = (head_ + ring_.size() - 1U - back) % ring_.size();
        base_idx              = idx;
        if (latest.monotonic_ns >= ring_[idx].monotonic_ns &&
            (latest.monotonic_ns - ring_[idx].monotonic_ns) >= target_ns) {
            break;
        }
    }

    const WindowSample& base = ring_[base_idx];
    if (latest.monotonic_ns <= base.monotonic_ns) return out;

    const double dt_s =
        static_cast<double>(latest.monotonic_ns - base.monotonic_ns) / 1.0e9;
    out.window_seconds = dt_s;

    auto delta = [](std::uint64_t a, std::uint64_t b) -> std::uint64_t {
        return a >= b ? (a - b) : 0ULL;
    };

    const std::uint64_t d_prefill = delta(latest.computed_prefill_tokens, base.computed_prefill_tokens);
    const std::uint64_t d_reused  = delta(latest.reused_prompt_tokens, base.reused_prompt_tokens);
    const std::uint64_t d_decode  = delta(latest.committed_decode_tokens, base.committed_decode_tokens);
    const std::uint64_t d_steps   = delta(latest.decode_steps, base.decode_steps);
    const std::uint64_t d_rows    = delta(latest.decode_rows, base.decode_rows);
    const std::uint64_t d_busy_ns = delta(latest.decode_busy_ns, base.decode_busy_ns);
    const std::uint64_t d_prop    = delta(latest.spec_drafts_proposed, base.spec_drafts_proposed);
    const std::uint64_t d_acc     = delta(latest.spec_drafts_accepted, base.spec_drafts_accepted);
    const std::uint64_t d_srounds = delta(latest.spec_rounds, base.spec_rounds);

    out.prefill_tokens_per_second = static_cast<double>(d_prefill) / dt_s;
    out.decode_tokens_per_second  = static_cast<double>(d_decode) / dt_s;
    if (d_steps > 0U) {
        out.average_batch   = static_cast<double>(d_rows) / static_cast<double>(d_steps);
        out.step_cadence_ms = (static_cast<double>(d_busy_ns) / 1.0e6) / static_cast<double>(d_steps);
    }
    if (d_prop > 0U) {
        out.speculative_acceptance_rate = static_cast<double>(d_acc) / static_cast<double>(d_prop);
    }
    if (d_srounds > 0U) {
        out.tokens_per_round = 1.0 + static_cast<double>(d_acc) / static_cast<double>(d_srounds);
    } else if (d_rows > 0U) {
        out.tokens_per_round = static_cast<double>(d_decode) / static_cast<double>(d_rows);
    }
    if (d_prefill + d_reused > 0U) {
        out.prefix_cache_hit_rate =
            static_cast<double>(d_reused) / static_cast<double>(d_prefill + d_reused);
    }
    return out;
}

// ---------- Heartbeat & Shutdown Formatting ----------

std::string format_heartbeat_pretty(const HeartbeatSnapshot& hb) {
    std::string out;
    out.reserve(256);
    out += "requests: " + std::to_string(hb.running_requests) + " running (" +
           std::to_string(hb.prefilling_requests) + " prefilling, " +
           std::to_string(hb.decoding_requests) + " decoding) " +
           std::to_string(hb.queued_requests) + " queued" +
           " | prefill: " + format_rate_commas(hb.window.prefill_tokens_per_second, 1) + " tok/s" +
           " | decode: " + format_rate_commas(hb.window.decode_tokens_per_second, 1) + " tok/s";
    if (hb.window.average_batch > 0.0) {
        out += " (batch=" + format_fixed(hb.window.average_batch, 1) + ", " +
               format_fixed(hb.window.step_cadence_ms, 2) + "ms/step)";
    }
    if (hb.speculative_enabled && hb.window.tokens_per_round > 0.0) {
        out += " | speculative: " + format_fixed(hb.window.speculative_acceptance_rate * 100.0, 1) +
               "% (" + format_fixed(hb.window.tokens_per_round, 2) + " tok/round)";
    }
    out += " | kv: " + format_fixed(hb.kv_utilization * 100.0, 1) + "% (" +
           format_gib(hb.arena_live_bytes) + "/" + format_gib(hb.arena_usable_bytes) + ")";
    if (hb.window.prefix_cache_hit_rate > 0.0) {
        out += " | prefix_hit: " + format_fixed(hb.window.prefix_cache_hit_rate * 100.0, 1) + "%";
    }
    return out;
}

std::string format_shutdown_summary_pretty(const ShutdownSummary& s) {
    std::string out;
    out.reserve(256);
    out += "Shutdown summary: uptime=" + format_fixed(s.uptime_seconds, 1) + "s" +
           " | requests: " + format_commas_u64(s.completed_requests) + " completed, " +
           format_commas_u64(s.cancelled_requests) + " cancelled, " +
           format_commas_u64(s.failed_requests) + " failed" +
           " | prefill=" + format_commas_u64(s.computed_prefill_tokens) + " tokens" +
           " | decode=" + format_commas_u64(s.committed_decode_tokens) + " tokens";
    if (s.spec_drafts_proposed > 0U) {
        const double acc = static_cast<double>(s.spec_drafts_accepted) /
                           static_cast<double>(s.spec_drafts_proposed);
        out += " | acceptance=" + format_fixed(acc * 100.0, 1) + "%";
    }
    out += " | peak_kv=" + format_fixed(s.peak_kv_utilization * 100.0, 1) + "%" +
           " | preemptions=" + format_commas_u64(s.preemptions);
    return out;
}

std::string encode_shutdown_summary_json(const ShutdownSummary& s) {
    std::string out;
    out.reserve(384);
    json::Writer w(out);
    w.begin_obj();
    w.key("uptime_seconds");
    w.val_f64(s.uptime_seconds);
    w.key("completed_requests");
    w.val_u64(s.completed_requests);
    w.key("cancelled_requests");
    w.val_u64(s.cancelled_requests);
    w.key("failed_requests");
    w.val_u64(s.failed_requests);
    w.key("computed_prefill_tokens");
    w.val_u64(s.computed_prefill_tokens);
    w.key("committed_decode_tokens");
    w.val_u64(s.committed_decode_tokens);
    w.key("spec_drafts_proposed");
    w.val_u64(s.spec_drafts_proposed);
    w.key("spec_drafts_accepted");
    w.val_u64(s.spec_drafts_accepted);
    w.key("acceptance_rate");
    w.val_f64(s.spec_drafts_proposed > 0U ? static_cast<double>(s.spec_drafts_accepted) /
                                                static_cast<double>(s.spec_drafts_proposed)
                                          : 0.0);
    w.key("peak_kv_utilization");
    w.val_f64(s.peak_kv_utilization);
    w.key("preemptions");
    w.val_u64(s.preemptions);
    w.end_obj();
    return out;
}

} // namespace ninfer::obs
