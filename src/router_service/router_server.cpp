#include "ninfer/serve/router_server.h"

#include "ninfer/core/task_pool.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/serve/mux_wire.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::router_service {
namespace {

struct ScopeGuard {
    std::function<void()> fn;
    ~ScopeGuard() {
        if (fn) fn();
    }
    void dismiss() noexcept { fn = nullptr; }
};

std::vector<net::HttpHeader> trace_headers(const net::HttpRequest& req) {
    (void)req;
    return {};
}

} // namespace

struct RouterRuntime::Impl {
    struct StreamWaiter {
        std::mutex mu;
        std::condition_variable cv;
        bool manifest_ready = false;
        bool imported       = false;
        bool done           = false;
        bool failed         = false;
        int error_status    = 502;
        std::string error_type;
        std::string error_msg;
        serve::MuxPrefillManifest manifest{};
        serve::MuxStreamEnd end_info{};
        std::function<void(const std::vector<TokenId>&)> on_tokens;
    };

    struct WorkerPeer {
        router::DiscoveredEndpoint ep;
        std::uint32_t slot_id = 0;
        std::unique_ptr<net::MuxPool> pool;
        std::mutex waiters_mu;
        std::unordered_map<std::uint32_t, std::shared_ptr<StreamWaiter>> waiters;
    };

    RouterServerConfig config;
    std::unique_ptr<frontend::TextFrontend> frontend;
    router::ReplicaRouter replica_router;
    protocol::InMemoryResponseStore response_store;
    std::unique_ptr<net::MuxClient> mux_client;
    TaskPool frontend_pool;
    std::unique_ptr<net::HttpServer> http;

    std::atomic<RouterHaRole> ha_role;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> draining{false};
    std::atomic<std::uint64_t> next_resp_id{1};
    std::atomic<std::uint64_t> requests_total{0};
    std::atomic<std::uint64_t> requests_active{0};
    std::atomic<std::uint64_t> mux_errors{0};

    mutable std::mutex peers_mu;
    std::unordered_map<std::string, std::shared_ptr<WorkerPeer>> peers;

    Impl(RouterServerConfig cfg, std::unique_ptr<frontend::TextFrontend> fe)
        : config(std::move(cfg)),
          frontend(std::move(fe)),
          replica_router(config.routing),
          mux_client(std::make_unique<net::MuxClient>(2)),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {}}),
          ha_role(config.initial_ha_role) {
        http = std::make_unique<net::HttpServer>(
            config.http,
            [this](net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
                handle_http(std::move(req), std::move(stream));
            });
    }

    void fail_peer_waiters(const std::shared_ptr<WorkerPeer>& peer, int status,
                           std::string error_type, std::string msg) {
        std::vector<std::shared_ptr<StreamWaiter>> failed_waiters;
        {
            std::lock_guard lk(peer->waiters_mu);
            for (auto& [sid, w] : peer->waiters) {
                (void)sid;
                failed_waiters.push_back(std::move(w));
            }
            peer->waiters.clear();
        }
        for (auto& w : failed_waiters) {
            {
                std::lock_guard lk(w->mu);
                w->failed       = true;
                w->error_status = status;
                w->error_type   = error_type;
                w->error_msg    = msg;
                w->done         = true;
            }
            w->cv.notify_all();
        }
    }

    void on_worker_frame(const std::shared_ptr<WorkerPeer>& peer, net::MuxFrame frame) {
        const std::uint32_t sid = frame.header.stream_id;
        std::shared_ptr<StreamWaiter> w;
        {
            std::lock_guard lk(peer->waiters_mu);
            const auto it = peer->waiters.find(sid);
            if (it == peer->waiters.end()) return;
            w = it->second;
            if ((frame.header.flags & net::kMuxFlagEndStream) != 0) {
                peer->waiters.erase(it);
            }
        }

        if (frame.header.tag == net::MuxTag::PrefillManifest) {
            try {
                const auto mf = serve::decode_mux_prefill_manifest(frame.payload);
                std::lock_guard lk(w->mu);
                w->manifest       = mf;
                w->manifest_ready = true;
                w->done           = true;
            } catch (const std::exception& e) {
                std::lock_guard lk(w->mu);
                w->failed       = true;
                w->error_status = 502;
                w->error_msg    = e.what();
                w->done         = true;
            }
            w->cv.notify_all();
            return;
        }

        if (frame.header.tag == net::MuxTag::Imported) {
            {
                std::lock_guard lk(w->mu);
                w->imported = true;
            }
            w->cv.notify_all();
            return;
        }

        if (frame.header.tag == net::MuxTag::TokenChunk) {
            try {
                const auto tc = serve::decode_mux_token_chunk(frame.payload);
                std::function<void(const std::vector<TokenId>&)> cb;
                {
                    std::lock_guard lk(w->mu);
                    cb = w->on_tokens;
                }
                if (cb && !tc.tokens.empty()) cb(tc.tokens);
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::StreamEnd) {
            try {
                const auto end = serve::decode_mux_stream_end(frame.payload);
                std::lock_guard lk(w->mu);
                w->end_info = end;
                w->done     = true;
            } catch (...) {
                std::lock_guard lk(w->mu);
                w->done = true;
            }
            w->cv.notify_all();
            return;
        }

        if (frame.header.tag == net::MuxTag::Error) {
            try {
                const auto err = serve::decode_mux_error(frame.payload);
                std::lock_guard lk(w->mu);
                w->failed       = true;
                w->error_status = err.http_status;
                w->error_type   = err.error_type;
                w->error_msg    = err.message;
                w->done         = true;
            } catch (...) {
                std::lock_guard lk(w->mu);
                w->failed       = true;
                w->error_status = 502;
                w->done         = true;
            }
            w->cv.notify_all();
        }
    }

    void on_worker_dead(const std::shared_ptr<WorkerPeer>& dead_peer, std::string reason) {
        if (stop_flag.load(std::memory_order_acquire)) {
            fail_peer_waiters(dead_peer, 503, "unavailable", "router shutting down");
            return;
        }
        mux_errors.fetch_add(1, std::memory_order_relaxed);
        (void)replica_router.remove_instance(dead_peer->ep.instance_id);
        fail_peer_waiters(dead_peer, 502, "bad_gateway",
                          "upstream worker disconnected: " + reason);

        // Remove dead peer once and broadcast DisconnectPeer to all surviving workers.
        std::vector<std::shared_ptr<WorkerPeer>> survivors;
        bool was_present = false;
        {
            std::lock_guard lk(peers_mu);
            const auto it = peers.find(dead_peer->ep.instance_id);
            if (it != peers.end() && it->second == dead_peer) {
                peers.erase(it);
                was_present = true;
            }
            if (was_present) {
                for (const auto& [id, p] : peers) {
                    (void)id;
                    survivors.push_back(p);
                }
            }
        }
        if (!was_present) return;

        const auto disc_wire = serve::encode_mux_disconnect(
            serve::MuxDisconnectPeer{dead_peer->slot_id + 1, dead_peer->ep.incarnation_epoch});
        for (auto& p : survivors) {
            if (auto s = p->pool->pick_session()) {
                (void)s->send_frame(0, net::MuxTag::DisconnectPeer, disc_wire);
            }
        }
    }

    void register_worker(router::DiscoveredEndpoint ep, router::ReplicaTelemetry initial) {
        const std::uint32_t slot = replica_router.register_instance(ep, initial);

        net::MuxSessionConfig mcfg;
        mcfg.heartbeat_interval_ms = config.mux_heartbeat_interval_ms;
        mcfg.heartbeat_timeout_ms  = config.mux_heartbeat_timeout_ms;

        auto peer     = std::make_shared<WorkerPeer>();
        peer->ep      = ep;
        peer->slot_id = slot;
        peer->pool    = std::make_unique<net::MuxPool>(
            *mux_client, ep.host, ep.port, config.mux_connections_per_peer, mcfg, "/internal/mux");

        std::weak_ptr<WorkerPeer> weak_peer = peer;
        peer->pool->start(
            [this, weak_peer](net::MuxFrame frame) {
                if (auto p = weak_peer.lock()) on_worker_frame(p, std::move(frame));
            },
            [this, weak_peer](std::string reason) {
                if (auto p = weak_peer.lock()) on_worker_dead(p, std::move(reason));
            });

        std::lock_guard lk(peers_mu);
        peers[ep.instance_id] = std::move(peer);
    }

    bool remove_worker(std::string_view instance_id) {
        std::shared_ptr<WorkerPeer> peer;
        {
            std::lock_guard lk(peers_mu);
            const auto it = peers.find(std::string(instance_id));
            if (it == peers.end()) return false;
            peer = std::move(it->second);
            peers.erase(it);
        }
        if (peer) {
            fail_peer_waiters(peer, 502, "bad_gateway", "worker removed");
            if (peer->pool) peer->pool->close_all();
        }
        return replica_router.remove_instance(instance_id);
    }

    bool is_ready() const noexcept {
        if (draining.load(std::memory_order_acquire)) return false;
        if (ha_role.load(std::memory_order_acquire) != RouterHaRole::Active) return false;
        const auto snap = replica_router.snapshot();
        bool has_p = false, has_d = false, has_u = false;
        for (const auto& r : snap->replicas) {
            if (!r.telemetry.healthy || r.telemetry.draining) continue;
            if (r.endpoint.role == engine::ServingRole::PrefillOnly) has_p = true;
            if (r.endpoint.role == engine::ServingRole::DecodeOnly) has_d = true;
            if (r.endpoint.role == engine::ServingRole::Unified) has_u = true;
        }
        return has_u || (has_p && has_d);
    }

    void handle_http(net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
        if (req.method == "GET" && req.path == "/health") {
            stream->send_response(
                net::HttpResponse{200, "application/json", trace_headers(req), R"({"status":"ok"})"});
            return;
        }
        if (req.method == "GET" && req.path == "/ready") {
            const bool ok = is_ready();
            stream->send_response(net::HttpResponse{
                ok ? 200 : 503, "application/json", trace_headers(req),
                ok ? R"({"ready":true})" : R"({"ready":false})"});
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            const std::vector<std::string> models{config.model_id};
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), protocol::encode_models_list_json(models)});
            return;
        }
        if (req.method == "GET" && req.path == "/metrics") {
            protocol::PrometheusMetricsSnapshot snap;
            snap.requests_total   = requests_total.load(std::memory_order_relaxed);
            snap.requests_active  = requests_active.load(std::memory_order_relaxed);
            snap.mux_errors_total = mux_errors.load(std::memory_order_relaxed);
            const auto rsnap      = replica_router.snapshot();
            for (const auto& r : rsnap->replicas) {
                snap.peak_kv_utilization =
                    std::max(snap.peak_kv_utilization, r.telemetry.peak_kv_utilization);
                snap.instances.push_back(protocol::InstanceMetricRow{
                    r.endpoint.instance_id,
                    r.endpoint.role == engine::ServingRole::PrefillOnly
                        ? "prefill"
                        : (r.endpoint.role == engine::ServingRole::DecodeOnly ? "decode" : "unified"),
                    r.telemetry.healthy, r.telemetry.draining, r.telemetry.active_requests,
                    r.telemetry.active_export_leases, r.telemetry.peak_kv_utilization});
            }
            stream->send_response(net::HttpResponse{
                200, "text/plain; version=0.0.4", trace_headers(req),
                protocol::render_prometheus_metrics(snap)});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/promote") {
            ha_role.store(RouterHaRole::Active, std::memory_order_release);
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), R"({"role":"active"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/demote") {
            ha_role.store(RouterHaRole::Standby, std::memory_order_release);
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), R"({"role":"standby"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            draining.store(true, std::memory_order_release);
            http->begin_drain();
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), R"({"draining":true})"});
            return;
        }
        if (req.path.starts_with("/v1/responses/")) {
            const std::string id = req.path.substr(std::strlen("/v1/responses/"));
            if (req.method == "GET") {
                if (const auto rec = response_store.get(id)) {
                    stream->send_response(net::HttpResponse{
                        200, "application/json", trace_headers(req), rec->compact_json_utf8});
                } else {
                    stream->send_response(net::HttpResponse{
                        404, "application/json", trace_headers(req),
                        protocol::encode_error_json(404, "not_found", "response not found")});
                }
                return;
            }
            if (req.method == "DELETE") {
                const bool erased = response_store.erase(id);
                stream->send_response(net::HttpResponse{
                    erased ? 200 : 404, "application/json", trace_headers(req),
                    erased ? R"({"deleted":true})"
                           : protocol::encode_error_json(404, "not_found", "response not found")});
                return;
            }
        }
        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
             req.path == "/v1/responses" || req.path == "/v1/messages")) {
            if (!is_ready()) {
                stream->send_response(net::HttpResponse{
                    503, "application/json", trace_headers(req),
                    protocol::encode_error_json(503, "unavailable", "router not ready")});
                return;
            }
            auto req_ptr       = std::make_shared<net::HttpRequest>(std::move(req));
            TaskPool::Task tsk = [this, req_ptr, stream]() {
                orchestrate_request(std::move(*req_ptr), stream);
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                stream->send_response(net::HttpResponse{
                    503, "application/json", {},
                    protocol::encode_error_json(503, "overloaded", "router frontend queue full")});
            }
            return;
        }
        stream->send_response(net::HttpResponse{
            404, "application/json", trace_headers(req),
            protocol::encode_error_json(404, "not_found", "unknown endpoint")});
    }

    std::shared_ptr<WorkerPeer> find_peer(const std::string& id) const {
        std::lock_guard lk(peers_mu);
        const auto it = peers.find(id);
        return it == peers.end() ? nullptr : it->second;
    }

    void orchestrate_request(net::HttpRequest http_req,
                             std::shared_ptr<net::ResponseStream> stream) {
        const auto thdrs = trace_headers(http_req);
        protocol::CanonicalRequest creq;
        try {
            if (http_req.path == "/v1/chat/completions") {
                creq = protocol::parse_openai_chat_request(http_req.body);
            } else if (http_req.path == "/v1/completions") {
                creq = protocol::parse_openai_completions_request(http_req.body);
            } else if (http_req.path == "/v1/responses") {
                creq = protocol::parse_openai_responses_request(http_req.body, &response_store);
            } else {
                creq = protocol::parse_anthropic_messages_request(http_req.body);
            }
        } catch (const std::exception& e) {
            stream->send_response(net::HttpResponse{
                400, "application/json", thdrs,
                protocol::encode_error_json(400, "invalid_request_error", e.what())});
            return;
        }
        if (creq.model.empty()) creq.model = config.model_id;

        const auto prepared = frontend->prepare_prompt(creq);
        auto decoder        = frontend->create_output_decoder(creq);

        std::vector<Hash128> mm_hashes;
        mm_hashes.reserve(prepared.mm_tags.size());
        for (const auto& t : prepared.mm_tags) mm_hashes.push_back(t.mm_hash);

        const std::uint32_t prompt_tok_n = static_cast<std::uint32_t>(prepared.token_ids.size());
        const std::size_t est_kv_bytes   = std::max<std::size_t>(4096, prepared.token_ids.size() * 1024);

        router::RouteRequest rreq;
        rreq.model_id           = creq.model;
        rreq.prompt_tokens      = prompt_tok_n;
        rreq.estimated_kv_bytes = est_kv_bytes;
        rreq.media_hashes       = mm_hashes;

        const auto decision = replica_router.route(rreq);
        if (decision.mode == router::RouteMode::Rejected) {
            stream->send_response(net::HttpResponse{
                503, "application/json", thdrs,
                protocol::encode_error_json(503, "overloaded", decision.reject_reason)});
            return;
        }

        requests_total.fetch_add(1, std::memory_order_relaxed);
        requests_active.fetch_add(1, std::memory_order_relaxed);
        ScopeGuard active_guard{
            [this]() { requests_active.fetch_sub(1, std::memory_order_relaxed); }};

        const auto timeout = std::chrono::milliseconds(config.upstream_timeout_ms);
        serve::MuxPrefillManifest manifest{};
        std::shared_ptr<WorkerPeer> prefill_peer;
        bool lease_reserved = false;
        ScopeGuard lease_guard{[this, &lease_reserved, pslot = decision.prefill_slot]() {
            if (lease_reserved) replica_router.release_export_lease(pslot);
        }};

        // Phase 1 (Disaggregated PD only): Prefill -> PrefillManifest
        if (decision.mode == router::RouteMode::DisaggregatedPd) {
            prefill_peer = find_peer(decision.prefill_instance_id);
            auto psess   = prefill_peer ? prefill_peer->pool->pick_session() : nullptr;
            if (!psess) {
                stream->send_response(net::HttpResponse{
                    502, "application/json", thdrs,
                    protocol::encode_error_json(502, "bad_gateway", "prefill worker unavailable")});
                return;
            }

            replica_router.reserve_prefill(decision.prefill_slot, prompt_tok_n);
            ScopeGuard prefill_res_guard{[this, pslot = decision.prefill_slot, prompt_tok_n]() {
                replica_router.release_prefill(pslot, prompt_tok_n);
            }};

            const std::uint32_t psid = psess->allocate_stream_id();
            auto pwait               = std::make_shared<StreamWaiter>();
            {
                std::lock_guard lk(prefill_peer->waiters_mu);
                prefill_peer->waiters[psid] = pwait;
            }

            serve::MuxPrefillRequest preq;
            preq.tokens            = prepared.token_ids;
            preq.namespace_id      = prepared.namespace_id;
            preq.max_output_tokens = 1;
            preq.traceparent       = http_req.trace.traceparent;

            if (!psess->send_frame(psid, net::MuxTag::PrefillRequest,
                                   serve::encode_mux_prefill_req(preq))) {
                {
                    std::lock_guard lk(prefill_peer->waiters_mu);
                    prefill_peer->waiters.erase(psid);
                }
                stream->send_response(net::HttpResponse{
                    502, "application/json", thdrs,
                    protocol::encode_error_json(502, "bad_gateway", "prefill send failed")});
                return;
            }

            bool woke = false;
            {
                std::unique_lock lk(pwait->mu);
                woke = pwait->cv.wait_for(lk, timeout, [&]() { return pwait->done; });
            }
            if (!woke) {
                (void)psess->send_cancel(psid);
                {
                    std::lock_guard lk(prefill_peer->waiters_mu);
                    prefill_peer->waiters.erase(psid);
                }
                stream->send_response(net::HttpResponse{
                    504, "application/json", thdrs,
                    protocol::encode_error_json(504, "gateway_timeout", "prefill timed out")});
                return;
            }
            if (pwait->failed) {
                stream->send_response(net::HttpResponse{
                    pwait->error_status, "application/json", thdrs,
                    protocol::encode_error_json(pwait->error_status,
                                                pwait->error_type.empty() ? "bad_gateway"
                                                                          : pwait->error_type,
                                                pwait->error_msg)});
                return;
            }
            manifest = pwait->manifest;
            if (manifest.export_lease_id != 0) {
                replica_router.reserve_export_lease(decision.prefill_slot);
                lease_reserved = true;
            }
        }

        // Phase 2: Decode (AfterImport) or DirectUnified
        auto decode_peer = find_peer(decision.decode_instance_id);
        auto dsess       = decode_peer ? decode_peer->pool->pick_session() : nullptr;
        if (!dsess) {
            stream->send_response(net::HttpResponse{
                502, "application/json", thdrs,
                protocol::encode_error_json(502, "bad_gateway", "decode worker unavailable")});
            return;
        }

        const std::size_t import_bytes =
            (decision.mode == router::RouteMode::DisaggregatedPd) ? est_kv_bytes : 0;
        replica_router.reserve_decode(decision.decode_slot, est_kv_bytes, import_bytes);
        bool import_outstanding = (import_bytes > 0);
        ScopeGuard decode_res_guard{
            [this, dslot = decision.decode_slot, est_kv_bytes, import_bytes, &import_outstanding]() {
                if (import_outstanding) {
                    replica_router.finish_decode_import(dslot, import_bytes);
                }
                replica_router.release_decode(dslot, est_kv_bytes);
            }};

        const std::uint32_t dsid  = dsess->allocate_stream_id();
        auto dwait                = std::make_shared<StreamWaiter>();
        const std::string resp_id = (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" : "chatcmpl-") +
                                    std::to_string(next_resp_id.fetch_add(1));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));

        auto dec_shared = std::shared_ptr<frontend::StreamingOutputDecoder>(std::move(decoder));
        auto scratch    = std::make_shared<std::string>();
        auto hdrs_sent  = std::make_shared<bool>(false);
        auto tok_mu     = std::make_shared<std::mutex>();

        dwait->on_tokens = [creq, resp_id, now_ts, stream, dec_shared, scratch, hdrs_sent, tok_mu,
                            dsess, dsid, thdrs, prompt_tok_n](const std::vector<TokenId>& toks) {
            std::lock_guard lk(*tok_mu);
            const auto deltas = dec_shared->feed_tokens(toks);
            if (creq.stream && !stream->is_cancelled()) {
                if (!*hdrs_sent) {
                    *hdrs_sent = true;
                    stream->write_headers(200, "text/event-stream", thdrs);
                    if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                        scratch->clear();
                        protocol::append_openai_responses_sse_created(*scratch, resp_id, creq.model,
                                                                      now_ts);
                        (void)stream->write_chunk_blocking(*scratch, std::chrono::seconds(5));
                    } else if (creq.api == protocol::ApiFormat::AnthropicMessages) {
                        scratch->clear();
                        protocol::append_anthropic_sse_start(*scratch, resp_id, creq.model,
                                                             prompt_tok_n);
                        (void)stream->write_chunk_blocking(*scratch, std::chrono::seconds(5));
                    }
                }
                for (const auto& d : deltas) {
                    scratch->clear();
                    if (creq.api == protocol::ApiFormat::OpenAiChat) {
                        protocol::append_openai_chat_sse_chunk(*scratch, resp_id, creq.model,
                                                               now_ts, d);
                    } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                        protocol::append_openai_completions_sse_chunk(*scratch, resp_id, creq.model,
                                                                      now_ts, d);
                    } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                        protocol::append_openai_responses_sse_delta(*scratch, resp_id, d);
                    } else {
                        if (!d.reasoning_delta.empty()) {
                            protocol::append_anthropic_sse_thinking_delta(*scratch, 0,
                                                                          d.reasoning_delta);
                        }
                        if (!d.content_delta.empty()) {
                            protocol::append_anthropic_sse_text_delta(*scratch, 0, d.content_delta);
                        }
                    }
                    if (!scratch->empty()) {
                        (void)stream->write_chunk_blocking(*scratch, std::chrono::seconds(5));
                    }
                }
            }
            if (dec_shared->stopped_by_stop_string()) {
                (void)dsess->send_cancel(dsid);
            }
        };

        {
            std::lock_guard lk(decode_peer->waiters_mu);
            decode_peer->waiters[dsid] = dwait;
        }

        // Propagate HTTP client disconnect/cancel as in-band TAG_CANCEL (never tearing down TCP!).
        stream->set_on_cancel([dsess, dsid]() { (void)dsess->send_cancel(dsid); });

        serve::MuxDecodeRequest dreq;
        dreq.prefill_instance_id = manifest.prefill_instance_id;
        dreq.prefill_epoch       = manifest.prefill_epoch;
        dreq.export_lease_id     = manifest.export_lease_id;
        dreq.prompt_tokens       = prepared.token_ids;
        dreq.max_output_tokens   = creq.sampling.max_tokens;
        dreq.traceparent         = http_req.trace.traceparent;
        dreq.is_unified_direct   = (decision.mode == router::RouteMode::DirectUnified);

        const auto tag = dreq.is_unified_direct ? net::MuxTag::UnifiedRequest
                                                : net::MuxTag::DecodeImportRequest;
        if (!dsess->send_frame(dsid, tag, serve::encode_mux_decode_req(dreq))) {
            {
                std::lock_guard lk(decode_peer->waiters_mu);
                decode_peer->waiters.erase(dsid);
            }
            stream->send_response(net::HttpResponse{
                502, "application/json", thdrs,
                protocol::encode_error_json(502, "bad_gateway", "decode send failed")});
            return;
        }

        // Strict AfterImport: wait for TAG_IMPORTED before releasing Prefill export lease!
        if (decision.mode == router::RouteMode::DisaggregatedPd) {
            bool imp_ok = false;
            {
                std::unique_lock lk(dwait->mu);
                imp_ok = dwait->cv.wait_for(lk, timeout,
                                            [&]() { return dwait->imported || dwait->done; });
            }
            if (!imp_ok) {
                (void)dsess->send_cancel(dsid);
                {
                    std::lock_guard lk(decode_peer->waiters_mu);
                    decode_peer->waiters.erase(dsid);
                }
                stream->send_response(net::HttpResponse{
                    504, "application/json", thdrs,
                    protocol::encode_error_json(504, "gateway_timeout", "decode import timed out")});
                return;
            }
            if (dwait->imported) {
                if (import_outstanding) {
                    replica_router.finish_decode_import(decision.decode_slot, import_bytes);
                    import_outstanding = false;
                }
                if (manifest.export_lease_id != 0 && prefill_peer) {
                    if (auto psess = prefill_peer->pool->pick_session()) {
                        (void)psess->send_frame(
                            0, net::MuxTag::ReleaseLease,
                            serve::encode_mux_release_lease(
                                serve::MuxReleaseLease{manifest.export_lease_id}));
                    }
                    if (lease_reserved) {
                        replica_router.release_export_lease(decision.prefill_slot);
                        lease_reserved = false;
                    }
                }
            }
        }

        bool done_ok = false;
        {
            std::unique_lock lk(dwait->mu);
            done_ok = dwait->cv.wait_for(lk, timeout, [&]() { return dwait->done; });
        }

        if (!done_ok) {
            (void)dsess->send_cancel(dsid);
            {
                std::lock_guard lk(decode_peer->waiters_mu);
                decode_peer->waiters.erase(dsid);
            }
            if (!*hdrs_sent) {
                stream->send_response(net::HttpResponse{
                    504, "application/json", thdrs,
                    protocol::encode_error_json(504, "gateway_timeout", "decode timed out")});
            } else {
                stream->abort();
            }
            return;
        }

        if (dwait->failed) {
            if (!*hdrs_sent) {
                stream->send_response(net::HttpResponse{
                    dwait->error_status, "application/json", thdrs,
                    protocol::encode_error_json(dwait->error_status,
                                                dwait->error_type.empty() ? "bad_gateway"
                                                                          : dwait->error_type,
                                                dwait->error_msg)});
            } else {
                stream->abort();
            }
            return;
        }

        {
            std::lock_guard lk(*tok_mu);
            const auto tail = dec_shared->finish();
            if (creq.stream && !stream->is_cancelled() && !tail.empty()) {
                if (!*hdrs_sent) {
                    *hdrs_sent = true;
                    stream->write_headers(200, "text/event-stream", thdrs);
                }
                for (const auto& d : tail) {
                    scratch->clear();
                    if (creq.api == protocol::ApiFormat::OpenAiChat) {
                        protocol::append_openai_chat_sse_chunk(*scratch, resp_id, creq.model,
                                                               now_ts, d);
                    } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                        protocol::append_openai_completions_sse_chunk(*scratch, resp_id, creq.model,
                                                                      now_ts, d);
                    } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                        protocol::append_openai_responses_sse_delta(*scratch, resp_id, d);
                    } else if (!d.content_delta.empty()) {
                        protocol::append_anthropic_sse_text_delta(*scratch, 0, d.content_delta);
                    }
                    if (!scratch->empty()) {
                        (void)stream->write_chunk_blocking(*scratch, std::chrono::seconds(5));
                    }
                }
            }
        }

        protocol::CanonicalCompletion comp;
        comp.response_id   = resp_id;
        comp.model         = creq.model;
        comp.created_ts    = now_ts;
        comp.content       = dec_shared->accumulated_content();
        comp.reasoning     = dec_shared->accumulated_reasoning();
        comp.tool_calls    = dec_shared->completed_tool_calls();
        comp.finish_reason = dec_shared->stopped_by_stop_string()
                                 ? "stop"
                                 : (dwait->end_info.finish_reason.empty()
                                        ? "stop"
                                        : dwait->end_info.finish_reason);
        comp.usage = {dwait->end_info.prompt_tokens, dwait->end_info.completion_tokens, 0, 0};

        if (creq.api == protocol::ApiFormat::OpenAiResponses && creq.store_response) {
            protocol::StoredResponseRecord rec;
            rec.response_id          = resp_id;
            rec.model                = creq.model;
            rec.compact_json_utf8    = protocol::encode_openai_responses_response(comp);
            rec.conversation_history = creq.messages;
            rec.conversation_history.push_back(
                protocol::ChatMessage{"assistant", comp.content, {}, {}, {}, comp.tool_calls});
            response_store.put(std::move(rec));
        }

        if (creq.stream) {
            if (!stream->is_cancelled()) {
                if (!*hdrs_sent) stream->write_headers(200, "text/event-stream", thdrs);
                scratch->clear();
                if (creq.api == protocol::ApiFormat::OpenAiChat) {
                    protocol::CanonicalStreamDelta fin;
                    fin.finish_reason = comp.finish_reason;
                    if (creq.include_usage) fin.usage = comp.usage;
                    protocol::append_openai_chat_sse_chunk(*scratch, resp_id, creq.model, now_ts,
                                                           fin);
                    protocol::append_openai_sse_done(*scratch);
                } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                    protocol::CanonicalStreamDelta fin;
                    fin.finish_reason = comp.finish_reason;
                    if (creq.include_usage) fin.usage = comp.usage;
                    protocol::append_openai_completions_sse_chunk(*scratch, resp_id, creq.model,
                                                                  now_ts, fin);
                    protocol::append_openai_sse_done(*scratch);
                } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                    protocol::append_openai_responses_sse_completed(*scratch, comp);
                } else {
                    protocol::append_anthropic_sse_stop(*scratch, "end_turn",
                                                        comp.usage.completion_tokens);
                }
                (void)stream->write_chunk_blocking(*scratch, std::chrono::seconds(5));
                stream->finish();
            }
            return;
        }

        std::string body;
        if (creq.api == protocol::ApiFormat::OpenAiChat) {
            body = protocol::encode_openai_chat_response(comp);
        } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
            body = protocol::encode_openai_completions_response(comp);
        } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
            body = protocol::encode_openai_responses_response(comp);
        } else {
            body = protocol::encode_anthropic_messages_response(comp);
        }
        stream->send_response(net::HttpResponse{200, "application/json", thdrs, std::move(body)});
    }
};

RouterRuntime::RouterRuntime(RouterServerConfig config,
                             std::unique_ptr<frontend::TextFrontend> frontend)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(frontend))) {}

RouterRuntime::~RouterRuntime() { stop(); }

void RouterRuntime::start() { impl_->http->start(); }

void RouterRuntime::begin_drain() {
    impl_->draining.store(true, std::memory_order_release);
    impl_->http->begin_drain();
}

bool RouterRuntime::wait_drained(std::chrono::milliseconds timeout) {
    return impl_->http->wait_drained(timeout);
}

void RouterRuntime::stop() {
    if (!impl_) return;
    impl_->draining.store(true, std::memory_order_release);
    impl_->stop_flag.store(true, std::memory_order_release);
    if (impl_->http) impl_->http->stop();
    std::vector<std::shared_ptr<Impl::WorkerPeer>> all;
    {
        std::lock_guard lk(impl_->peers_mu);
        for (auto& [id, p] : impl_->peers) {
            (void)id;
            all.push_back(std::move(p));
        }
        impl_->peers.clear();
    }
    for (auto& p : all) {
        if (p) {
            impl_->fail_peer_waiters(p, 503, "unavailable", "router stopped");
            if (p->pool) p->pool->close_all();
        }
    }
    impl_->frontend_pool.shutdown();
    all.clear();
    impl_->mux_client.reset();
}

void RouterRuntime::register_worker(router::DiscoveredEndpoint ep,
                                    router::ReplicaTelemetry initial) {
    impl_->register_worker(std::move(ep), initial);
}

bool RouterRuntime::remove_worker(std::string_view instance_id) {
    return impl_->remove_worker(instance_id);
}

void RouterRuntime::set_ha_role(RouterHaRole role) noexcept {
    impl_->ha_role.store(role, std::memory_order_release);
}

RouterHaRole RouterRuntime::ha_role() const noexcept {
    return impl_->ha_role.load(std::memory_order_acquire);
}

std::uint16_t RouterRuntime::port() const noexcept { return impl_->http->port(); }
bool RouterRuntime::ready() const noexcept { return impl_->is_ready(); }
router::ReplicaRouter& RouterRuntime::replica_router() noexcept { return impl_->replica_router; }

} // namespace ninfer::router_service
