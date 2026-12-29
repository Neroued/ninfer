#include "ninfer/obs/prometheus.h"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ninfer::obs {
namespace {

using Label  = std::pair<std::string_view, std::string_view>;
using Labels = std::initializer_list<Label>;

std::string number(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value < 0 ? "-Inf" : "+Inf";
    char buffer[64];
    const auto parsed =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general);
    return {buffer, parsed.ptr};
}

struct Exposition {
    std::string text;

    void type(std::string_view name, std::string_view kind) {
        text.append("# TYPE ninfer_").append(name).append(" ").append(kind).push_back('\n');
    }

    void sample(std::string_view name, auto value, Labels labels = {}) {
        text.append("ninfer_").append(name);
        if (labels.size()) {
            char sep = '{';
            for (const auto& [key, v] : labels) {
                text.push_back(sep);
                text.append(key).append("=\"");
                for (const char c : v) {
                    switch (c) {
                    case '"':
                        text.append("\\\"");
                        break;
                    case '\\':
                        text.append("\\\\");
                        break;
                    case '\n':
                        text.append("\\n");
                        break;
                    default:
                        text.push_back(c);
                        break;
                    }
                }
                text.push_back('"');
                sep = ',';
            }
            text.push_back('}');
        }
        text.push_back(' ');
        if constexpr (std::is_floating_point_v<decltype(value)>)
            text += number(value);
        else
            text += std::to_string(value);
        text.push_back('\n');
    }

    void gauge(std::string_view name, auto value, Labels labels = {}) {
        type(name, "gauge");
        sample(name, value, labels);
    }

    void counter(std::string_view name, auto value) {
        type(name, "counter");
        sample(name, value);
    }

    void histogram(const std::string& name, const HistogramSnapshot& h) {
        if (h.bucket_counts.size() != h.bounds_sec.size() + 1)
            throw std::invalid_argument("Invalid histogram bucket count");
        type(name, "histogram");
        const auto bucket = name + "_bucket";
        for (std::size_t i = 0; i < h.bounds_sec.size(); ++i)
            sample(bucket, h.bucket_counts[i], {{"le", number(h.bounds_sec[i])}});
        sample(bucket, h.count, {{"le", "+Inf"}});
        sample(name + "_sum", h.sum_seconds);
        sample(name + "_count", h.count);
    }

    void common(const auto& view, std::string_view binary, std::string_view role,
                std::string_view model, bool up, bool draining) {
        text.reserve(12288);
        gauge("build_info", 1,
              {{"version", view.snapshot.version},
               {"binary", binary},
               {"role", role},
               {"model", model}});
        gauge("up", up);
        gauge("draining", draining);
        histogram("request_ttft_seconds", view.ttft);
        histogram("request_tpot_seconds", view.tpot);
        histogram("request_e2e_seconds", view.e2e);
        histogram("request_queue_seconds", view.queue);
        histogram("pd_transfer_seconds", view.pd_transfer);
    }

    void requests(const RequestCountsSnapshot& r, bool router) {
        type("requests_total", "counter");
        auto totals = [&](const auto& c, std::string_view ingress) {
            auto outcome = [&](std::string_view kind, std::uint64_t count) {
                if (router)
                    sample("requests_total", count, {{"outcome", kind}});
                else
                    sample("requests_total", count, {{"ingress", ingress}, {"outcome", kind}});
            };
            outcome("completed", c.completed);
            outcome("cancelled", c.cancelled);
            outcome("failed", c.failed);
            outcome("rejected", c.rejected);
        };
        auto by_ingress = [&](IngressKind kind) -> const IngressCounters& {
            return r.by_ingress[static_cast<std::size_t>(kind)];
        };
        if (router) {
            totals(r, {});
            gauge("requests_active", r.active);
        } else {
            for (auto kind : kServeIngresses) totals(by_ingress(kind), ingress_name(kind));
            type("requests_active", "gauge");
            for (auto kind : kServeIngresses)
                sample("requests_active", by_ingress(kind).active,
                       {{"ingress", ingress_name(kind)}});
        }
        gauge("requests_queued", r.queued);
        gauge("requests_prefilling", router ? r.waiting_prefill : r.prefilling);
        gauge("requests_decoding", router ? r.streaming_decode : r.decoding);
        gauge("requests_promoting", r.promoting);
        gauge("queued_prefill_tokens", r.queued_prefill_tokens);
    }
};

} // namespace

std::string render_prometheus_metrics(const ServePrometheusView& view) {
    Exposition p;
    const auto& s = view.snapshot;
    p.common(view, "ninfer-serve", s.instance.role, s.instance.model, s.instance.healthy,
             s.instance.draining);
    p.requests(s.requests, false);

    p.counter("prompt_tokens_computed_total", s.tokens.computed_prefill);
    p.counter("prompt_tokens_reused_total", s.tokens.reused_prompt);
    p.counter("decode_tokens_committed_total", s.tokens.committed_decode);
    p.counter("tokens_generated_total", s.tokens.generated_total);
    p.counter("decode_steps_total", s.scheduling.decode_steps);
    p.counter("decode_row_rounds_total", s.scheduling.decode_row_rounds);
    p.counter("preemptions_total", s.scheduling.preemptions);
    p.counter("optimistic_rollbacks_total", s.scheduling.optimistic_rollbacks);

    const auto& device = s.context.device;
    p.gauge("context_device_usable_bytes", device.usable_bytes);
    p.gauge("context_device_live_bytes", device.live_bytes);
    p.gauge("context_device_pinned_bytes", device.pinned_bytes);
    p.gauge("context_device_evictable_bytes", device.evictable_bytes);
    p.gauge("context_device_retiring_bytes", device.retiring_bytes);
    p.gauge("context_device_quarantined_bytes", device.quarantined_bytes);
    p.gauge("context_device_available_bytes", device.avail_bytes);
    p.gauge("context_device_pressure_ratio", device.pressure_ratio());
    p.gauge("context_device_occupancy_ratio", device.occupancy_ratio());
    p.gauge("context_host_usable_bytes", s.context.host.usable_bytes);
    p.gauge("context_host_live_bytes", s.context.host.live_bytes);
    p.gauge("context_host_available_bytes", s.context.host.avail_bytes);

    p.counter("speculative_drafts_proposed_total", s.speculative.drafts_proposed);
    p.counter("speculative_drafts_accepted_total", s.speculative.drafts_accepted);
    p.counter("speculative_fallback_steps_total", s.speculative.fallback_steps);
    p.counter("graph_body_hits_total", s.graph.body_hits);
    p.counter("graph_body_misses_total", s.graph.body_misses);
    p.counter("host_demotions_completed_total", s.host_cache.demotions_completed);
    p.counter("host_promotions_completed_total", s.host_cache.promotions_completed);
    p.counter("host_promotions_coalesced_total", s.host_cache.promotions_coalesced);
    p.counter("host_promotions_skipped_cost_total", s.host_cache.promotions_skipped_cost);
    p.counter("host_pacer_yielded_total", s.host_cache.pacer.yielded);
    p.counter("host_pacer_throttled_total", s.host_cache.pacer.throttled);

    p.gauge("pd_active_export_leases", s.pd.active_export_leases);
    p.gauge("pd_active_imports", s.pd.active_imports);
    p.counter("pd_expired_export_leases_total", s.pd.expired_export_leases);
    p.counter("pd_quarantined_peers_total", s.pd.quarantined_peers);
    p.counter("pd_pulls_completed_total", s.pd.imports_completed);
    p.counter("pd_pulls_failed_total", s.pd.imports_failed);
    p.counter("pd_bytes_imported_total", s.pd.bytes_imported);
    p.counter("pd_pull_duration_seconds_total", s.pd.pull_duration_ms_total / 1000.0);
    p.counter("eplb_plans_proposed_total", s.eplb.plans_proposed);
    p.counter("eplb_plans_committed_total", s.eplb.plans_committed);
    p.counter("eplb_plans_aborted_total", s.eplb.plans_aborted);
    p.counter("eplb_slots_transferred_total", s.eplb.slots_transferred);
    p.gauge("eplb_last_drift_cosine", s.eplb.last_drift_cosine);
    return std::move(p.text);
}

std::string render_prometheus_metrics(const RouterPrometheusView& view) {
    Exposition p;
    const auto& s        = view.snapshot;
    const auto& instance = s.instance;
    const std::string_view model =
        instance.models.size() == 1 ? std::string_view(instance.models[0]) : std::string_view{};
    p.common(view, "ninfer-router", instance.ha_role, model, instance.ready, instance.draining);
    p.requests(s.requests, true);
    const auto& r = s.routing;
    p.type("router_routes_total", "counter");
    p.sample("router_routes_total", r.direct_unified_total, {{"mode", "direct"}});
    p.sample("router_routes_total", r.disaggregated_pd_total, {{"mode", "pd"}});
    p.type("router_rejections_total", "counter");
    p.sample("router_rejections_total", r.rejected_overload_total, {{"reason", "overload"}});
    p.sample("router_rejections_total", r.rejected_capability_total, {{"reason", "capability"}});
    p.type("router_retries_total", "counter");
    p.sample("router_retries_total", r.prefill_retries_total, {{"stage", "prefill"}});
    p.sample("router_retries_total", r.decode_retries_total, {{"stage", "decode"}});
    p.counter("router_failovers_total", r.failovers_total);
    p.counter("router_mux_errors_total", s.requests.mux_errors);
    p.gauge("router_prefix_index_entries", r.prefix_index_entries);
    p.counter("router_prefix_route_hits_total", r.prefix_route_hits_total);
    p.counter("router_prefix_route_misses_total", r.prefix_route_misses_total);

    // Each family must be contiguous, with just one TYPE declaration.
    auto workers = [&](std::string_view name, auto get) {
        p.type(name, "gauge");
        for (const auto& worker : s.workers)
            p.sample(name, get(worker),
                     {{"instance", worker.instance_id},
                      {"role", worker.role},
                      {"model", worker.model_id}});
    };
    workers("worker_up", [](const auto& w) { return w.healthy; });
    workers("worker_draining", [](const auto& w) { return w.draining; });
    workers("worker_active_requests", [](const auto& w) { return w.active_requests; });
    workers("worker_export_leases", [](const auto& w) { return w.active_export_leases; });
    workers("worker_kv_pressure_ratio", [](const auto& w) { return w.pressure_ratio; });
    workers("worker_decode_step_seconds", [](const auto& w) { return w.decode_step_ms / 1.e3; });
    workers("worker_mux_rtt_seconds", [](const auto& w) { return w.mux_rtt_us / 1.e6; });
    return std::move(p.text);
}

} // namespace ninfer::obs
