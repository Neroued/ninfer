#include "ninfer/obs/json_codec.h"
#include "ninfer/json/json.h"

#include <chrono>
#include <concepts>

namespace ninfer::obs {
namespace {
using json::Writer;

void field(Writer& w, std::string_view key, std::string_view value) {
    w.key(key);
    w.val_str(value);
}

void field(Writer& w, std::string_view key, bool value) {
    w.key(key);
    w.val_bool(value);
}

void field(Writer& w, std::string_view key, double value) {
    w.key(key);
    w.val_f64(value);
}

void field(Writer& w, std::string_view key, std::integral auto value) {
    w.key(key);
    if constexpr (std::signed_integral<decltype(value)>)
        w.val_i64(value);
    else
        w.val_u64(value);
}

template <class Write>
void object(Writer& w, std::string_view key, Write write) {
    w.key(key);
    w.begin_obj();
    write();
    w.end_obj();
}

template <class Range, class Write>
void array(Writer& w, std::string_view key, const Range& values, Write write) {
    w.key(key);
    w.begin_arr();
    for (const auto& v : values) write(v);
    w.end_arr();
}

template <class Write>
std::string encode(std::string_view service, std::string_view version, Write write,
                   std::uint64_t monotonic_ns = 0, std::uint64_t timestamp_unix_ms = 0) {
    using namespace std::chrono;
    if (!monotonic_ns)
        monotonic_ns = static_cast<std::uint64_t>(
            duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
    if (!timestamp_unix_ms)
        timestamp_unix_ms = static_cast<std::uint64_t>(
            duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
    std::string out;
    Writer w(out);
    w.begin_obj();
    field(w, "service", service);
    field(w, "version", version);
    field(w, "monotonic_ns", monotonic_ns);
    field(w, "timestamp_unix_ms", timestamp_unix_ms);
    write(w);
    w.end_obj();
    return out;
}

void write_rank(Writer& w, const RankInventory& v) {
    field(w, "rank", v.rank);
    field(w, "local_rank", v.local_rank);
    field(w, "node_id", v.node_id);
    field(w, "hostname", v.hostname);
    field(w, "device_id", v.device_id);
    field(w, "device_name", v.device_name);
    field(w, "compute_capability", v.compute_capability);
    field(w, "pci_bus_id", v.pci_bus_id);
    field(w, "numa_node", v.numa_node);
    field(w, "unified_memory", v.unified_memory);
    field(w, "rdma_hca_count", v.rdma_hca_count);
    field(w, "comm_backend", v.comm_backend);
    object(w, "coords", [&] {
        field(w, "dp", v.coords.dp);
        field(w, "pp", v.coords.pp);
        field(w, "pcp", v.coords.pcp);
        field(w, "tp", v.coords.tp);
        field(w, "dcp", v.coords.dcp);
        field(w, "kv_cp", v.coords.kv_cp);
        field(w, "sp", v.coords.sp);
        field(w, "ep", v.coords.ep);
        field(w, "etp", v.coords.etp);
        field(w, "vocab_tp", v.coords.vocab_tp);
    });
    object(w, "memory", [&] {
        field(w, "device_total_bytes", v.memory.device_total_bytes);
        field(w, "device_ceiling_bytes", v.memory.device_ceiling_bytes);
        field(w, "device_weights_bytes", v.memory.device_weights_bytes);
        field(w, "device_expert_cache_bytes", v.memory.device_expert_cache_bytes);
        field(w, "device_workspace_bytes", v.memory.device_workspace_bytes);
        field(w, "device_aux_bytes", v.memory.device_aux_bytes);
        field(w, "device_vision_pool_bytes", v.memory.device_vision_pool_bytes);
        field(w, "device_comm_retained_bytes", v.memory.device_comm_retained_bytes);
        field(w, "device_arena_bytes", v.memory.device_arena_bytes);
        field(w, "device_warmup_growth_bytes", v.memory.device_warmup_growth_bytes);
        field(w, "device_free_post_boot_bytes", v.memory.device_free_post_boot_bytes);
        field(w, "host_total_bytes", v.memory.host_total_bytes);
        field(w, "host_arena_bytes", v.memory.host_arena_bytes);
        field(w, "host_pinned_bytes", v.memory.host_pinned_bytes);
        field(w, "host_free_post_boot_bytes", v.memory.host_free_post_boot_bytes);
    });
    field(w, "warmup_graphs_captured", v.warmup_graphs_captured);
    field(w, "model_load_ms", v.model_load_ms);
    field(w, "warmup_total_ms", v.warmup_total_ms);
}

void write_locality(Writer& w, const Locality& v) {
    field(w, "node_id", v.node_id);
    field(w, "domain_id", v.domain_id);
    field(w, "clique_id", v.clique_id);
    field(w, "numa_node", v.numa_node);
}

void write_topology(Writer& w, const TopologyInventory& v) {
    field(w, "world_size", v.world_size);
    field(w, "dp", v.dp);
    field(w, "pp", v.pp);
    field(w, "pcp", v.pcp);
    field(w, "tp", v.tp);
    field(w, "dcp", v.dcp);
    field(w, "kv_cp", v.kv_cp);
    field(w, "sp", v.sp);
    field(w, "ep", v.ep);
    field(w, "etp", v.etp);
    field(w, "vocab_tp", v.vocab_tp);
    field(w, "coupled_ep_domain_id", v.coupled_ep_domain_id);
}

void write_tier(Writer& w, const ContextTierSnapshot& v) {
    field(w, "total_bytes", v.total_bytes);
    field(w, "usable_bytes", v.usable_bytes);
    field(w, "shared_free_chunk_bytes", v.shared_free_chunk_bytes);
    field(w, "allocated_slab_bytes", v.allocated_slab_bytes);
    field(w, "slab_free_bytes", v.slab_free_bytes);
    field(w, "live_bytes", v.live_bytes);
    field(w, "pinned_bytes", v.pinned_bytes);
    field(w, "evictable_bytes", v.evictable_bytes);
    field(w, "retiring_bytes", v.retiring_bytes);
    field(w, "quarantined_bytes", v.quarantined_bytes);
    field(w, "avail_bytes", v.avail_bytes);
    field(w, "avail_tokens", v.avail_tokens);
    field(w, "waterline_gap_bytes", v.waterline_gap_bytes);
    field(w, "host_direct_avail_bytes", v.host_direct_avail_bytes);
    field(w, "lifetime_max_pressure_ratio", v.lifetime_max_pressure_ratio);
    field(w, "bottleneck_replica_id", v.bottleneck_replica_id);
    field(w, "min_avail_tokens", v.min_avail_tokens);
    field(w, "pressure_ratio", v.pressure_ratio());
    field(w, "occupancy_ratio", v.occupancy_ratio());
}

void write_window(Writer& w, const WindowRates& v) {
    field(w, "window_seconds", v.window_seconds);
    field(w, "prefill_tokens_per_second", v.prefill_tokens_per_second);
    field(w, "decode_tokens_per_second", v.decode_tokens_per_second);
    field(w, "average_decode_batch", v.average_decode_batch);
    field(w, "step_cadence_ms", v.step_cadence_ms);
    field(w, "speculative_acceptance_rate", v.speculative_acceptance_rate);
    field(w, "tokens_per_round", v.tokens_per_round);
    field(w, "prefix_cache_hit_ratio", v.prefix_cache_hit_ratio);
}

void write_worker(Writer& w, const WorkerLiveSummary& v) {
    field(w, "instance_id", v.instance_id);
    field(w, "host", v.host);
    field(w, "port", v.port);
    field(w, "role", v.role);
    field(w, "model_id", v.model_id);
    field(w, "healthy", v.healthy);
    field(w, "draining", v.draining);
    field(w, "mux_sessions_alive", v.mux_sessions_alive);
    field(w, "mux_rtt_us", v.mux_rtt_us);
    field(w, "active_requests", v.active_requests);
    field(w, "prefilling_requests", v.prefilling_requests);
    field(w, "decoding_requests", v.decoding_requests);
    field(w, "queued_requests", v.queued_requests);
    field(w, "queued_prefill_tokens", v.queued_prefill_tokens);
    field(w, "importing_count", v.importing_count);
    field(w, "active_export_leases", v.active_export_leases);
    field(w, "pressure_ratio", v.pressure_ratio);
    field(w, "occupancy_ratio", v.occupancy_ratio);
    field(w, "device_avail_bytes", v.device_avail_bytes);
    field(w, "device_evictable_bytes", v.device_evictable_bytes);
    field(w, "host_avail_bytes", v.host_avail_bytes);
    field(w, "decode_step_ms", v.decode_step_ms);
    field(w, "prefill_ms_per_token", v.prefill_ms_per_token);
    field(w, "graph_hit_rate", v.graph_hit_rate);
    field(w, "eplb_plans_committed", v.eplb_plans_committed);
    field(w, "eplb_last_drift_cosine", v.eplb_last_drift_cosine);
    field(w, "router_prefill_active", v.router_prefill_active);
    field(w, "router_decode_active", v.router_decode_active);
    field(w, "router_leases", v.router_leases);
}

void write_worker_info(Writer& w, const WorkerInfo& v) {
    field(w, "instance_id", v.instance_id);
    field(w, "numeric_instance_id", v.numeric_instance_id);
    field(w, "incarnation_epoch", v.incarnation_epoch);
    field(w, "host", v.host);
    field(w, "port", v.port);
    field(w, "role", v.role);
    field(w, "model_id", v.model_id);
    field(w, "connected", v.connected);
    field(w, "hello_received", v.hello_received);
    object(w, "locality", [&] { write_locality(w, v.locality); });
    field(w, "version", v.static_info.version);
    field(w, "architecture", v.static_info.architecture);
    object(w, "topology", [&] { write_topology(w, v.static_info.topology); });
    object(w, "hardware", [&] {
        field(w, "device_name", v.static_info.hardware.device_name);
        field(w, "device_total_bytes", v.static_info.hardware.device_total_bytes);
        field(w, "unified_memory", v.static_info.hardware.unified_memory);
    });
    object(w, "memory", [&] {
        field(w, "device_arena_bytes", v.static_info.memory.device_arena_bytes);
        field(w, "host_arena_bytes", v.static_info.memory.host_arena_bytes);
        field(w, "kv_tokens_total_peak", v.static_info.memory.kv_tokens_total_peak);
        field(w, "kv_tokens_total_at_max_batch", v.static_info.memory.kv_tokens_total_at_max_batch);
    });
    object(w, "features", [&] {
        field(w, "kv_quant", v.static_info.features.kv_quant);
        field(w, "speculative_mode", v.static_info.features.speculative_mode);
        field(w, "draft_tokens", v.static_info.features.draft_tokens);
        field(w, "graph_enabled", v.static_info.features.graph_enabled);
        field(w, "prefix_cache", v.static_info.features.prefix_cache);
        field(w, "vision", v.static_info.features.vision);
        field(w, "eplb", v.static_info.features.eplb);
        field(w, "pd_enabled", v.static_info.features.pd_enabled);
    });
}

void write_event(Writer& w, const ObsEvent& v) {
    field(w, "seq", v.seq);
    field(w, "timestamp_unix_ms", v.timestamp_unix_ms);
    field(w, "monotonic_ns", v.monotonic_ns);
    field(w, "level", v.level);
    field(w, "component", v.component);
    field(w, "event", v.event);
    field(w, "message", v.message);
    w.key("fields");
    w.val_raw_json(v.fields_json.empty() ? "{}" : v.fields_json);
    field(w, "trace_id", v.trace_id);
    field(w, "request_id", v.request_id);
}

void write_context(Writer& w, const ContextSnapshot& v, bool compact) {
    object(w, "device", [&] { write_tier(w, v.device); });
    object(w, "host", [&] { write_tier(w, v.host); });
    if (compact) return;
    auto detail = [&](const ContextTierSnapshot& tier) {
        write_tier(w, tier);
        array(w, "tracks", tier.tracks, [&](const auto& item) {
            w.begin_obj();
            field(w, "track_id", item.track_id);
            field(w, "residency",
                  std::string_view(item.host_direct ? "host_direct" : "device_resident"));
            field(w, "live_pages", item.live_pages);
            field(w, "free_pages", item.free_pages);
            field(w, "evictable_pages", item.evictable_pages);
            field(w, "retiring_pages", item.retiring_pages);
            field(w, "quarantined_pages", item.quarantined_pages);
            field(w, "allocated_slab_bytes", item.allocated_slab_bytes);
            w.end_obj();
        });
        object(w, "state", [&] {
            field(w, "live_slots", tier.state.live_slots);
            field(w, "free_slots", tier.state.free_slots);
            field(w, "evictable_slots", tier.state.evictable_slots);
            field(w, "retiring_slots", tier.state.retiring_slots);
            field(w, "quarantined_slots", tier.state.quarantined_slots);
            field(w, "allocated_bytes", tier.state.allocated_bytes);
        });
    };
    array(w, "shards", v.shards, [&](const auto& shard) {
        w.begin_obj();
        field(w, "replica_id", shard.replica_id);
        field(w, "cp_rank", shard.cp_rank);
        field(w, "shared_physical_memory", shard.shared_physical_memory);
        object(w, "device", [&] { detail(shard.device); });
        object(w, "host", [&] { detail(shard.host); });
        w.end_obj();
    });
}

void write_counts(Writer& w, const RequestCountsSnapshot& v, bool router) {
    field(w, "active", v.active);
    field(w, "queued", v.queued);
    field(w, "total", v.total);
    field(w, "completed", v.completed);
    field(w, "cancelled", v.cancelled);
    field(w, "failed", v.failed);
    field(w, "rejected", v.rejected);
    field(w, "promoting", v.promoting);
    field(w, "queued_prefill_tokens", v.queued_prefill_tokens);
    if (router) {
        field(w, "waiting_prefill", v.waiting_prefill);
        field(w, "waiting_import", v.waiting_import);
        field(w, "streaming_decode", v.streaming_decode);
        field(w, "mux_errors", v.mux_errors);
        return;
    }
    field(w, "prefilling", v.prefilling);
    field(w, "decoding", v.decoding);
    object(w, "by_ingress", [&] {
        for (const auto kind : kServeIngresses) {
            const auto& counts = v.by_ingress[static_cast<std::size_t>(kind)];
            object(w, ingress_name(kind), [&] {
                field(w, "active", counts.active);
                field(w, "total", counts.total);
                field(w, "completed", counts.completed);
                field(w, "cancelled", counts.cancelled);
                field(w, "failed", counts.failed);
                field(w, "rejected", counts.rejected);
            });
        }
    });
}

void write_bucket(Writer& w, const StepBucketSnapshot& b, bool steady) {
    field(w, "steps", b.steps);
    field(w, "rows", b.rows);
    field(w, "prefill_rows", b.prefill_rows);
    field(w, "decode_rows", b.decode_rows);
    field(w, "spec_rows", b.spec_rows);
    field(w, "input_tokens", b.input_tokens);
    field(w, "committed_tokens", b.committed_tokens);
    field(w, "drafted_tokens", b.drafted_tokens);
    field(w, "accepted_tokens", b.accepted_tokens);
    field(w, "busy_cadence_ns", b.busy_cadence_ns);
    field(w, "total_latency_ns", b.total_latency_ns);
    field(w, "cadence_ms", b.cadence_ms());
    field(w, "latency_mean_ms", b.latency_mean_ms());
    field(w, "latency_min_ms", b.min_latency_ms());
    field(w, "latency_max_ms", b.max_latency_ms());
    if (steady) {
        field(w, "steady_steps", b.steady_steps);
        field(w, "steady_tokens", b.steady_tokens);
        field(w, "steady_ns", b.steady_ns);
        field(w, "steady_cadence_ms", b.steady_cadence_ms());
        field(w, "steady_decode_tokens_per_second", b.steady_decode_tokens_per_second());
    }
}

void write_timing(Writer& w, const StepTimingSummary& s) {
    field(w, "samples", s.samples);
    field(w, "gpu_utilization_pct", s.gpu_utilization_pct);
    auto metric = [&](std::string_view key, const TimingMetricStats& m) {
        object(w, key, [&] {
            field(w, "mean_ms", m.mean_ms);
            field(w, "p50_ms", m.p50_ms);
            field(w, "p95_ms", m.p95_ms);
        });
    };
    metric("cadence", s.cadence);
    metric("gpu_active", s.gpu_active);
    metric("gpu_skew", s.gpu_skew);
    metric("host_bubble", s.host_bubble);
    metric("poll_commit", s.poll_commit);
    metric("schedule_prep", s.schedule_prep);
    metric("control_wire", s.control_wire);
    metric("stage_launch", s.stage_launch);
}

} // namespace

void write_step_timing_summary_json(Writer& w, const StepTimingSummary& s) {
    w.begin_obj();
    write_timing(w, s);
    w.end_obj();
}

void write_step_metrics_json(Writer& w, const StepMetricsSnapshot& s, bool compact) {
    w.begin_obj();
    object(w, "prefill", [&] { write_bucket(w, s.prefill, false); });
    object(w, "decode", [&] { write_bucket(w, s.decode, true); });
    object(w, "speculative_verify", [&] { write_bucket(w, s.speculative_verify, true); });
    object(w, "mixed", [&] { write_bucket(w, s.mixed, false); });
    if (!compact)
        array(w, "decode_by_batch", s.decode_by_batch, [&](const auto& entry) {
            w.begin_obj();
            field(w, "batch", entry.batch);
            write_bucket(w, entry.bucket, true);
            w.end_obj();
        });
    w.end_obj();
}

std::string encode_instance_info_json(const InstanceInfo& v) {
    return encode("serve", v.version, [&](Writer& w) {
        field(w, "binary", v.binary);
        field(w, "instance_id", v.instance_id);
        field(w, "numeric_instance_id", v.numeric_instance_id);
        field(w, "incarnation_epoch", v.incarnation_epoch);
        field(w, "role", v.role);
        field(w, "listen_host", v.listen_host);
        field(w, "listen_port", v.listen_port);
        field(w, "started_unix_ms", v.started_unix_ms);
        object(w, "locality", [&] { write_locality(w, v.locality); });
        object(w, "topology", [&] { write_topology(w, v.topology); });
        object(w, "model", [&] {
            field(w, "model_id", v.model.model_id);
            field(w, "architecture", v.model.architecture);
            field(w, "frontend_family", v.model.frontend_family);
            field(w, "artifact_path", v.model.artifact_path);
            field(w, "artifact_bytes", v.model.artifact_bytes);
            field(w, "kv_quant", v.model.kv_quant);
            field(w, "index_cache_quant", v.model.index_cache_quant);
            field(w, "linear_state_dtype", v.model.linear_state_dtype);
            object(w, "ngram", [&] {
                field(w, "placement", v.model.ngram.placement);
                field(w, "format", v.model.ngram.format);
                field(w, "artifact_path", v.model.ngram.artifact_path);
                field(w, "table_bytes", v.model.ngram.table_bytes);
            });
            object(w, "speculative", [&] {
                field(w, "mode", v.model.speculative.mode);
                field(w, "draft_tokens", v.model.speculative.draft_tokens);
                field(w, "proposal_head", v.model.speculative.proposal_head);
                field(w, "adaptive", v.model.speculative.adaptive);
            });
            object(w, "graph", [&] {
                field(w, "enabled", v.model.graph.enabled);
                array(w, "buckets", v.model.graph.buckets,
                      [&](const auto& item) { w.val_u64(item); });
            });
            object(w, "features", [&] {
                field(w, "overlap", v.model.features.overlap);
                field(w, "prefix_cache", v.model.features.prefix_cache);
                field(w, "vision", v.model.features.vision);
                field(w, "offload_moe", v.model.features.offload_moe);
                field(w, "eplb", v.model.features.eplb);
                field(w, "eplb_extra_slots", v.model.features.eplb_extra_slots);
            });
            object(w, "limits", [&] {
                field(w, "max_batch_size_per_replica", v.model.limits.max_batch_size_per_replica);
                field(w, "max_batch_size_total", v.model.limits.max_batch_size_total);
                field(w, "max_context_tokens", v.model.limits.max_context_tokens);
                field(w, "prefill_chunk_tokens", v.model.limits.prefill_chunk_tokens);
            });
        });
        object(w, "pd", [&] {
            field(w, "enabled", v.pd.enabled);
            field(w, "pool_role", v.pd.pool_role);
            field(w, "handoff_mode", v.pd.handoff_mode);
            array(w, "transfer_backends", v.pd.transfer_backends,
                  [&](const auto& item) { w.val_str(item); });
            field(w, "data_bind_host", v.pd.data_bind_host);
            field(w, "advertised_host", v.pd.advertised_host);
            field(w, "staging_ring_mb", v.pd.staging_ring_mb);
        });
        object(w, "capacity", [&] {
            field(w, "kv_tokens_per_replica_peak", v.capacity.kv_tokens_per_replica_peak);
            field(w, "kv_tokens_per_replica_at_max_batch",
                  v.capacity.kv_tokens_per_replica_at_max_batch);
            field(w, "kv_tokens_total_peak", v.capacity.kv_tokens_total_peak);
            field(w, "kv_tokens_total_at_max_batch", v.capacity.kv_tokens_total_at_max_batch);
            field(w, "max_state_slots_per_replica_peak",
                  v.capacity.max_state_slots_per_replica_peak);
            field(w, "block_tokens", v.capacity.block_tokens);
            field(w, "kv_bytes_per_block", v.capacity.kv_bytes_per_block);
            field(w, "state_slot_bytes", v.capacity.state_slot_bytes);
        });
        object(w, "startup_timings_ms", [&] {
            field(w, "fabric_probe", v.startup_timings_ms.fabric_probe);
            field(w, "model_load_rank0", v.startup_timings_ms.model_load_rank0);
            field(w, "warmup_total_rank0", v.startup_timings_ms.warmup_total_rank0);
            field(w, "warmup_prefill_rank0", v.startup_timings_ms.warmup_prefill_rank0);
            field(w, "warmup_graphs_rank0", v.startup_timings_ms.warmup_graphs_rank0);
            field(w, "warmup_vision_rank0", v.startup_timings_ms.warmup_vision_rank0);
            field(w, "total_boot", v.startup_timings_ms.total_boot);
        });
        array(w, "ranks", v.ranks, [&](const auto& item) {
            w.begin_obj();
            write_rank(w, item);
            w.end_obj();
        });
    });
}

std::string encode_router_info_json(const RouterInfo& v) {
    return encode("router", v.version, [&](Writer& w) {
        field(w, "binary", v.binary);
        field(w, "listen_host", v.listen_host);
        field(w, "listen_port", v.listen_port);
        field(w, "started_unix_ms", v.started_unix_ms);
        field(w, "ha_role", v.ha_role);
        field(w, "configured_model_id", v.configured_model_id);
        array(w, "models", v.models, [&](const auto& item) {
            w.begin_obj();
            field(w, "id", item.id);
            field(w, "max_context_tokens", item.max_context_tokens);
            field(w, "frontend_family", item.frontend_family);
            w.end_obj();
        });
        object(w, "config", [&] {
            field(w, "frontend_threads", v.config.frontend_threads);
            field(w, "mux_connections_per_peer", v.config.mux_connections_per_peer);
            field(w, "max_pending_admissions", v.config.max_pending_admissions);
            field(w, "admission_queue_timeout_ms", v.config.admission_queue_timeout_ms);
            field(w, "prefill_timeout_ms", v.config.prefill_timeout_ms);
            field(w, "import_timeout_ms", v.config.import_timeout_ms);
            field(w, "inter_token_timeout_ms", v.config.inter_token_timeout_ms);
        });
        array(w, "workers", v.workers, [&](const auto& item) {
            w.begin_obj();
            write_worker_info(w, item);
            w.end_obj();
        });
    });
}

std::string encode_serve_snapshot_json(const ServeSnapshot& v, bool compact) {
    return encode(
        "serve", v.version,
        [&](Writer& w) {
            field(w, "uptime_seconds", v.uptime_seconds);
            field(w, "latest_event_seq", v.latest_event_seq);
            object(w, "instance", [&] {
                field(w, "id", v.instance.id);
                field(w, "model", v.instance.model);
                field(w, "role", v.instance.role);
                w.key("pending_role");
                if (v.instance.pending_role)
                    w.val_str(*v.instance.pending_role);
                else
                    w.val_null();
                field(w, "healthy", v.instance.healthy);
                field(w, "fatal_error", v.instance.fatal_error);
                field(w, "draining", v.instance.draining);
                field(w, "paused", v.instance.paused);
                field(w, "weight_epoch", v.instance.weight_epoch);
                field(w, "step_timing_enabled", v.instance.step_timing_enabled);
            });
            object(w, "tokens", [&] {
                field(w, "computed_prefill", v.tokens.computed_prefill);
                field(w, "reused_prompt", v.tokens.reused_prompt);
                field(w, "committed_decode", v.tokens.committed_decode);
                field(w, "generated_total", v.tokens.generated_total);
                field(w, "prefix_cache_hit_ratio", v.tokens.prefix_cache_hit_ratio());
            });
            object(w, "scheduling", [&] {
                field(w, "decode_steps", v.scheduling.decode_steps);
                field(w, "decode_row_rounds", v.scheduling.decode_row_rounds);
                field(w, "preemptions", v.scheduling.preemptions);
                field(w, "optimistic_rollbacks", v.scheduling.optimistic_rollbacks);
                field(w, "hybrid_domain_steps", v.scheduling.hybrid_domain_steps);
                field(w, "zero_source_commands", v.scheduling.zero_source_commands);
                field(w, "average_decode_batch", v.scheduling.average_decode_batch());
            });
            object(w, "speculative", [&] {
                field(w, "drafts_proposed", v.speculative.drafts_proposed);
                field(w, "drafts_accepted", v.speculative.drafts_accepted);
                field(w, "spec_row_rounds", v.speculative.spec_row_rounds);
                field(w, "fallback_steps", v.speculative.fallback_steps);
                w.key("per_position");
                w.begin_arr();
                for (std::size_t i = 0; i < v.speculative.per_position.size(); ++i) {
                    const auto& pos = v.speculative.per_position[i];
                    if (!pos.attempted) continue;
                    w.begin_obj();
                    field(w, "position", i);
                    field(w, "attempted", pos.attempted);
                    field(w, "accepted", pos.accepted);
                    field(w, "acceptance_rate", pos.acceptance_rate());
                    w.end_obj();
                }
                w.end_arr();
                field(w, "acceptance_rate", v.speculative.acceptance_rate());
                field(w, "tokens_per_round", v.speculative.tokens_per_round());
            });
            object(w, "window_10s", [&] { write_window(w, v.window_10s); });
            object(w, "graph", [&] {
                field(w, "enabled", v.graph.enabled);
                field(w, "captured", v.graph.captured);
                field(w, "body_hits", v.graph.body_hits);
                field(w, "body_misses", v.graph.body_misses);
                field(w, "hit_rate", v.graph.hit_rate());
            });
            object(w, "host_cache", [&] {
                field(w, "demotions_started", v.host_cache.demotions_started);
                field(w, "demotions_completed", v.host_cache.demotions_completed);
                field(w, "promotions_started", v.host_cache.promotions_started);
                field(w, "promotions_completed", v.host_cache.promotions_completed);
                field(w, "promotions_coalesced", v.host_cache.promotions_coalesced);
                field(w, "promotions_skipped_cost", v.host_cache.promotions_skipped_cost);
                object(w, "pacer", [&] {
                    field(w, "enabled", v.host_cache.pacer.enabled);
                    field(w, "in_flight_bytes", v.host_cache.pacer.in_flight_bytes);
                    field(w, "yielded", v.host_cache.pacer.yielded);
                    field(w, "throttled", v.host_cache.pacer.throttled);
                });
            });
            object(w, "pd", [&] {
                field(w, "active_export_leases", v.pd.active_export_leases);
                field(w, "expired_export_leases", v.pd.expired_export_leases);
                field(w, "export_leases_released", v.pd.export_leases_released);
                field(w, "quarantined_peers", v.pd.quarantined_peers);
                field(w, "active_imports", v.pd.active_imports);
                field(w, "imports_started", v.pd.imports_started);
                field(w, "imports_completed", v.pd.imports_completed);
                field(w, "imports_failed", v.pd.imports_failed);
                field(w, "release_retry_attempts", v.pd.release_retry_attempts);
                field(w, "release_retry_exhausted", v.pd.release_retry_exhausted);
                field(w, "bytes_imported", v.pd.bytes_imported);
                field(w, "pull_duration_ms_total", v.pd.pull_duration_ms_total);
            });
            object(w, "eplb", [&] {
                field(w, "enabled", v.eplb.enabled);
                field(w, "steps_observed", v.eplb.steps_observed);
                field(w, "slow_windows", v.eplb.slow_windows);
                field(w, "fast_drifts", v.eplb.fast_drifts);
                field(w, "plans_proposed", v.eplb.plans_proposed);
                field(w, "plans_committed", v.eplb.plans_committed);
                field(w, "plans_aborted", v.eplb.plans_aborted);
                field(w, "slots_transferred", v.eplb.slots_transferred);
                field(w, "primary_swaps", v.eplb.primary_swaps);
                field(w, "replicas_created", v.eplb.replicas_created);
                field(w, "replicas_evicted", v.eplb.replicas_evicted);
                field(w, "calib_cache_hits", v.eplb.calib_cache_hits);
                field(w, "calib_cache_misses", v.eplb.calib_cache_misses);
                field(w, "last_drift_cosine", v.eplb.last_drift_cosine);
                field(w, "calibrated_slot_tax_us", v.eplb.calibrated_slot_tax_us);
            });
            object(w, "requests", [&] { write_counts(w, v.requests, false); });
            w.key("steps");
            write_step_metrics_json(w, v.steps, compact);
            object(w, "step_timing", [&] {
                field(w, "enabled", v.instance.step_timing_enabled);
                field(w, "window_capacity", kStepTimingWindowCapacity);
                write_timing(w, v.steps.timing.value_or(StepTimingSummary{}));
            });
            object(w, "context", [&] { write_context(w, v.context, compact); });
        },
        v.monotonic_ns, v.timestamp_unix_ms);
}

std::string encode_router_snapshot_json(const RouterSnapshot& v, bool compact) {
    return encode(
        "router", v.version,
        [&](Writer& w) {
            field(w, "uptime_seconds", v.uptime_seconds);
            field(w, "latest_event_seq", v.latest_event_seq);
            object(w, "instance", [&] {
                field(w, "ha_role", v.instance.ha_role);
                field(w, "ready", v.instance.ready);
                field(w, "draining", v.instance.draining);
                array(w, "models", v.instance.models, [&](const auto& item) { w.val_str(item); });
            });
            object(w, "routing", [&] {
                field(w, "direct_unified_total", v.routing.direct_unified_total);
                field(w, "disaggregated_pd_total", v.routing.disaggregated_pd_total);
                field(w, "rejected_overload_total", v.routing.rejected_overload_total);
                field(w, "rejected_capability_total", v.routing.rejected_capability_total);
                field(w, "prefill_retries_total", v.routing.prefill_retries_total);
                field(w, "decode_retries_total", v.routing.decode_retries_total);
                field(w, "failovers_total", v.routing.failovers_total);
                field(w, "admission_queue_timeouts_total",
                      v.routing.admission_queue_timeouts_total);
                field(w, "prefix_index_entries", v.routing.prefix_index_entries);
                field(w, "prefix_index_approx_entries", v.routing.prefix_index_approx_entries);
                field(w, "prefix_route_hits_total", v.routing.prefix_route_hits_total);
                field(w, "prefix_route_misses_total", v.routing.prefix_route_misses_total);
            });
            object(w, "cluster_totals", [&] {
                field(w, "computed_prefill_tokens", v.cluster_totals.computed_prefill_tokens);
                field(w, "reused_prompt_tokens", v.cluster_totals.reused_prompt_tokens);
                field(w, "committed_decode_tokens", v.cluster_totals.committed_decode_tokens);
                field(w, "decode_steps", v.cluster_totals.decode_steps);
                field(w, "decode_row_rounds", v.cluster_totals.decode_row_rounds);
                field(w, "decode_busy_ns", v.cluster_totals.decode_busy_ns);
                field(w, "spec_drafts_proposed", v.cluster_totals.spec_drafts_proposed);
                field(w, "spec_drafts_accepted", v.cluster_totals.spec_drafts_accepted);
                field(w, "spec_row_rounds", v.cluster_totals.spec_row_rounds);
                field(w, "preemptions", v.cluster_totals.preemptions);
                field(w, "device_usable_bytes", v.cluster_totals.device_usable_bytes);
                field(w, "device_live_bytes", v.cluster_totals.device_live_bytes);
                field(w, "device_avail_bytes", v.cluster_totals.device_avail_bytes);
                field(w, "peak_pressure_ratio", v.cluster_totals.peak_pressure_ratio);
            });
            object(w, "window_10s", [&] { write_window(w, v.window_10s); });
            array(w, "workers", v.workers, [&](const auto& item) {
                w.begin_obj();
                write_worker(w, item);
                w.end_obj();
            });
            object(w, "requests", [&] { write_counts(w, v.requests, true); });
            if (!compact) {
                array(w, "pd_bandwidth_matrix", v.pd_bandwidth_matrix, [&](const auto& item) {
                    w.begin_obj();
                    field(w, "src_instance_id", item.src_instance_id);
                    field(w, "dst_instance_id", item.dst_instance_id);
                    field(w, "ewma_gbps", item.ewma_gbps);
                    w.end_obj();
                });
            }
        },
        v.monotonic_ns, v.timestamp_unix_ms);
}

void write_request_record_json(Writer& w, const RequestRecord& v) {
    w.begin_obj();
    field(w, "request_id", v.request_id);
    field(w, "client_request_id", v.client_request_id);
    field(w, "trace_id", v.trace_id);
    field(w, "api", v.api);
    field(w, "ingress", ingress_name(v.ingress));
    field(w, "model", v.model);
    field(w, "stream", v.stream);
    field(w, "route_mode", v.route_mode);
    field(w, "prefill_instance_id", v.prefill_instance_id);
    field(w, "decode_instance_id", v.decode_instance_id);
    field(w, "replica_id", v.replica_id);
    field(w, "phase", v.phase);
    field(w, "http_status", v.http_status);
    field(w, "finish_reason", v.finish_reason);
    field(w, "error_code", v.error_code);
    field(w, "error_message", bounded_error_message(v.error_message));
    field(w, "started_unix_ms", v.started_unix_ms);
    field(w, "elapsed_ms", v.elapsed_ms);
    field(w, "prompt_tokens", v.prompt_tokens);
    field(w, "cached_prompt_tokens", v.cached_prompt_tokens);
    field(w, "computed_prefill_tokens", v.computed_prefill_tokens);
    field(w, "completion_tokens", v.completion_tokens);
    field(w, "reasoning_tokens", v.reasoning_tokens);
    field(w, "committed_decode_tokens", v.committed_decode_tokens);
    field(w, "decode_rounds", v.decode_rounds);
    field(w, "speculative_rounds", v.speculative_rounds);
    field(w, "drafted_tokens", v.drafted_tokens);
    field(w, "accepted_tokens", v.accepted_tokens);
    field(w, "fallback_steps", v.fallback_steps);
    field(w, "preemptions", v.preemptions);
    field(w, "host_restores", v.host_restores);
    field(w, "prefill_retries", v.prefill_retries);
    field(w, "decode_retries", v.decode_retries);

    field(w, "acceptance_rate", v.acceptance_rate());
    field(w, "tokens_per_round", v.tokens_per_round());
    object(w, "timings_ms", [&] {
        field(w, "preprocess", static_cast<double>(v.preprocess_ns) / 1.e6);
        field(w, "queue", static_cast<double>(v.queue_ns) / 1.e6);
        field(w, "prefill", static_cast<double>(v.prefill_ns) / 1.e6);
        field(w, "pd_transfer", static_cast<double>(v.pd_transfer_ns) / 1.e6);
        field(w, "ttft", static_cast<double>(v.ttft_ns) / 1.e6);
        field(w, "decode", static_cast<double>(v.decode_ns) / 1.e6);
        field(w, "e2e", static_cast<double>(v.e2e_ns) / 1.e6);
        field(w, "tpot", v.tpot_ms());
    });
    w.end_obj();
}

std::string encode_requests_ledger_json(const RequestLedgerQueryResult& v) {
    return encode(v.service, version_string(), [&](Writer& w) {
        auto record = [&](const auto& r) { write_request_record_json(w, r); };
        array(w, "active", v.active, record);
        array(w, "recent", v.recent, record);
    });
}

std::string encode_events_recent_json(std::span<const ObsEvent> events, std::uint64_t latest_seq,
                                      std::string_view service) {
    return encode(service, version_string(), [&](Writer& w) {
        field(w, "latest_seq", latest_seq);
        array(w, "events", events, [&](const auto& e) {
            w.begin_obj();
            write_event(w, e);
            w.end_obj();
        });
    });
}

std::string encode_event_sse(const ObsEvent& event) {
    std::string data = "id: " + std::to_string(event.seq) + "\nevent: " + event.event + "\ndata: ";
    Writer w(data);
    w.begin_obj();
    write_event(w, event);
    w.end_obj();
    data += "\n\n";
    return data;
}

std::string encode_shutdown_summary_json(const ShutdownSummary& v) {
    return encode(v.service, version_string(), [&](Writer& w) {
        field(w, "uptime_seconds", v.uptime_seconds);
        field(w, "completed_requests", v.completed_requests);
        field(w, "cancelled_requests", v.cancelled_requests);
        field(w, "failed_requests", v.failed_requests);
        field(w, "rejected_requests", v.rejected_requests);
        field(w, "computed_prefill_tokens", v.computed_prefill_tokens);
        field(w, "reused_prompt_tokens", v.reused_prompt_tokens);
        field(w, "committed_decode_tokens", v.committed_decode_tokens);
        field(w, "spec_drafts_proposed", v.spec_drafts_proposed);
        field(w, "spec_drafts_accepted", v.spec_drafts_accepted);
        field(w, "lifetime_max_pressure_ratio", v.lifetime_max_pressure_ratio);
        field(w, "preemptions", v.preemptions);

        field(w, "acceptance_rate", ratio(v.spec_drafts_accepted, v.spec_drafts_proposed));
    });
}

} // namespace ninfer::obs
