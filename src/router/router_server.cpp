#include "ninfer/serve/router_server.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/sse_emitter.h"
#include "ninfer/serve/mux_wire.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::router_service {
namespace {

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

model::SamplingConfig to_sampling_config(const protocol::SamplingParams& p) {
    model::SamplingConfig s;
    s.temperature        = p.temperature;
    s.top_k              = p.top_k;
    s.top_p              = p.top_p;
    s.min_p              = p.min_p;
    s.presence_penalty   = p.presence_penalty;
    s.frequency_penalty  = p.frequency_penalty;
    s.repetition_penalty = p.repetition_penalty;
    s.seed               = p.seed.has_value() ? static_cast<std::uint64_t>(*p.seed)
                                              : protocol::next_sampling_seed();
    s.ignore_eos         = p.ignore_eos;
    s.min_tokens         = p.min_tokens;
    s.return_logprobs    = p.return_logprobs;
    s.top_logprobs       = p.top_logprobs;
    return s;
}

// Pure stateless prefix key hash matching ContextStore::compute_prefix_keys bit-for-bit.


struct SessionStreamKey {
    std::uint64_t session_id = 0;
    std::uint32_t stream_id  = 0;
    bool operator==(const SessionStreamKey&) const noexcept = default;
};

struct SessionStreamKeyHash {
    using is_avalanching = void;
    std::size_t operator()(const SessionStreamKey& k) const noexcept {
        return static_cast<std::size_t>((k.session_id * 0x9E3779B97F4A7C15ULL) ^ k.stream_id);
    }
};

std::vector<net::HttpHeader> trace_headers(const net::HttpRequest&) { return {}; }

} // namespace

struct RouterRuntime::Impl {
    struct WorkerPeer {
        router::DiscoveredEndpoint ep;
        std::uint32_t slot_id = 0;
        std::atomic<std::uint64_t> numeric_instance_id{0};
        std::atomic<std::uint64_t> incarnation_epoch{1};
        std::atomic<std::uint32_t> block_tokens{16};
        std::atomic<std::uint32_t> max_context_tokens{0};
        std::atomic<bool> hello_received{false};
        Hash128 kv_abi_fingerprint{};
        std::unique_ptr<net::MuxPool> pool;
    };

    // Async state machine for one external HTTP request (confined strictly to delivery_thread!).
    struct RoutedRequestSession {
        enum class Phase : std::uint8_t {
            WaitingPrefill,
            WaitingImport,
            StreamingDecode,
            FlushingEnd,
            Done,
        };

        std::uint64_t req_seq = 0;
        Phase phase           = Phase::WaitingPrefill;

        protocol::CanonicalRequest creq;
        frontend::PreparedPrompt prepared;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        std::shared_ptr<net::ResponseStream> stream;
        std::vector<net::HttpHeader> thdrs;
        std::string traceparent;

        std::string resp_id;
        std::int64_t created_ts = 0;
        protocol::SseStreamEmitter emitter;

        router::RouteDecision decision;
        std::uint32_t prompt_tok_n = 0;
        std::size_t est_kv_bytes   = 0;
        std::size_t import_bytes   = 0;
        std::optional<Hash128> warming_key{};

        // Reservation tracking (guarantees exact balanced release on every exit path).
        bool prefill_reserved  = false;
        bool lease_reserved    = false;
        bool lease_released    = false;
        bool decode_reserved   = false;
        bool import_outstanding = false;

        std::shared_ptr<WorkerPeer> prefill_peer;
        std::shared_ptr<WorkerPeer> decode_peer;
        std::shared_ptr<net::MuxSession> active_mux_sess;
        std::uint64_t active_mux_sess_id = 0;
        std::uint32_t active_stream_id   = 0;

        serve::MuxPrefillManifest manifest{};
        std::uint64_t started_ns           = 0;
        std::uint64_t import_start_ns      = 0;
        std::uint64_t last_activity_ns     = 0;
        bool saw_first_token               = false;
        bool headers_written               = false;
        bool finish_pending                = false;
        std::uint32_t completion_toks      = 0;
        std::uint32_t cached_prompt_tokens = 0;
        std::deque<std::string> pending_writes;
        std::size_t pending_bytes          = 0;
        std::uint64_t backpressure_since_ns = 0;

        RoutedRequestSession(std::uint64_t seq, protocol::CanonicalRequest req,
                             frontend::PreparedPrompt pp,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             std::shared_ptr<net::ResponseStream> st,
                             std::vector<net::HttpHeader> hdrs, std::string tp, std::string rid,
                             std::int64_t ts, router::RouteDecision rdec, std::size_t kv_b,
                             std::optional<Hash128> wk)
            : req_seq(seq),
              creq(std::move(req)),
              prepared(std::move(pp)),
              decoder(std::move(dec)),
              stream(std::move(st)),
              thdrs(std::move(hdrs)),
              traceparent(std::move(tp)),
              resp_id(std::move(rid)),
              created_ts(ts),
              emitter(creq.api, resp_id, creq.model, created_ts, creq.include_usage),
              decision(std::move(rdec)),
              prompt_tok_n(static_cast<std::uint32_t>(prepared.token_ids.size())),
              est_kv_bytes(kv_b),
              warming_key(wk) {}
    };

    struct DeliveryEvent {
        enum class Kind : std::uint8_t {
            StartSession,
            WorkerFrame,
            WorkerSessionClosed,
            WorkerDead,
            ClientWritable,
            ClientCancel,
        };
        Kind kind                 = Kind::ClientWritable;
        std::uint64_t req_seq     = 0;
        std::uint64_t session_id  = 0;
        std::shared_ptr<RoutedRequestSession> sess;
        std::shared_ptr<WorkerPeer> peer;
        net::MuxFrame frame{};
        std::string reason;
    };

    RouterServerConfig config;
    std::shared_ptr<frontend::TextFrontend> frontend;
    std::string frontend_family;
    bool frontend_bootstrapped = false;
    router::ReplicaRouter replica_router;
    protocol::InMemoryResponseStore response_store;
    std::unique_ptr<net::MuxClient> mux_client;
    TaskPool frontend_pool;
    std::unique_ptr<net::HttpServer> http;

    std::atomic<RouterHaRole> ha_role;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> draining{false};
    std::atomic<std::uint64_t> next_req_seq{1};
    std::atomic<std::uint64_t> next_resp_id{1};
    std::string id_boot_salt;
    std::atomic<std::uint64_t> requests_total{0};
    std::atomic<std::uint64_t> requests_active{0};
    std::atomic<std::uint64_t> mux_errors{0};
    protocol::AtomicLatencyHistogram ttft_hist;
    protocol::AtomicLatencyHistogram e2e_hist;

    // Learned prefix-hash metadata from workers' MuxHello (protected by meta_mu).
    mutable std::mutex meta_mu;
    Hash128 learned_kv_abi{};
    std::uint32_t learned_block_tokens = 16;

    mutable std::mutex peers_mu;
    FlatMap<std::string, std::shared_ptr<WorkerPeer>> peers;
    std::shared_ptr<router::DiscoveryProvider> discovery;

    // Single-owner async orchestration & delivery thread!
    std::mutex delivery_mu;
    std::condition_variable delivery_cv;
    std::vector<DeliveryEvent> delivery_queue;
    std::vector<DeliveryEvent> delivery_drain_buf;
    std::thread delivery_thread;

    struct PendingLeaseRelease {
        std::shared_ptr<WorkerPeer> prefill_peer;
        std::uint64_t lease_id    = 0;
        std::uint32_t attempts    = 0;
        std::uint64_t next_try_ns = 0;
    };

    // Confined strictly to delivery_thread (ZERO locks needed!).
    FlatMap<std::uint64_t, std::shared_ptr<RoutedRequestSession>> active_sessions;
    FlatMap<SessionStreamKey, std::uint64_t, SessionStreamKeyHash> stream_to_req;
    std::vector<PendingLeaseRelease> pending_lease_releases;

    void send_or_enqueue_lease_release(const std::shared_ptr<WorkerPeer>& peer,
                                       std::uint64_t lease_id) {
        if (lease_id == 0 || !peer || !peer->pool) return;
        const auto payload = serve::encode_mux_release_lease(serve::MuxReleaseLease{lease_id});
        if (auto psess = peer->pool->pick_session()) {
            if (psess->send_frame(0, net::MuxTag::ReleaseLease, payload)) { return; }
        }
        pending_lease_releases.push_back(
            PendingLeaseRelease{peer, lease_id, 1U, steady_now_ns() + 50'000'000ULL});
    }

    void pump_pending_lease_releases(std::uint64_t now_ns) {
        if (pending_lease_releases.empty()) return;
        static constexpr std::uint64_t kBackoffMs[] = {50, 100, 200, 500, 1000, 2000};
        std::size_t w = 0;
        for (std::size_t i = 0; i < pending_lease_releases.size(); ++i) {
            auto& item = pending_lease_releases[i];
            if (!item.prefill_peer || !item.prefill_peer->pool) continue;
            if (now_ns < item.next_try_ns) {
                if (w != i) pending_lease_releases[w] = std::move(item);
                ++w;
                continue;
            }
            bool sent = false;
            if (auto psess = item.prefill_peer->pool->pick_session()) {
                sent = psess->send_frame(
                    0, net::MuxTag::ReleaseLease,
                    serve::encode_mux_release_lease(serve::MuxReleaseLease{item.lease_id}));
            }
            if (sent) continue;
            if (item.attempts >= 6U) {
                log::warn("router", "ReleaseLease retry exhausted for lease_id=" +
                                        std::to_string(item.lease_id) + " on peer=" +
                                        item.prefill_peer->ep.instance_id +
                                        " (falling back to Prefill TTL)");
                continue;
            }
            const std::uint64_t delay_ms = kBackoffMs[std::min<std::uint32_t>(item.attempts, 5U)];
            ++item.attempts;
            item.next_try_ns = now_ns + delay_ms * 1'000'000ULL;
            if (w != i) pending_lease_releases[w] = std::move(item);
            ++w;
        }
        pending_lease_releases.resize(w);
    }

    Impl(RouterServerConfig cfg, std::unique_ptr<frontend::TextFrontend> fe)
        : config(std::move(cfg)),
          frontend(std::move(fe)),
          frontend_family(frontend ? std::string(frontend->family_name()) : std::string("qwen")),
          replica_router(config.routing),
          mux_client(std::make_unique<net::MuxClient>(2)),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {},
                                        {}}),
          ha_role(config.initial_ha_role),
          learned_block_tokens(std::max(1U, config.default_block_tokens)) {
        {
            std::random_device rd;
            const std::uint64_t salt =
                (static_cast<std::uint64_t>(rd()) << 32U) ^ static_cast<std::uint64_t>(rd());
            static constexpr char kHex[] = "0123456789abcdef";
            id_boot_salt.resize(8);
            for (int i = 0; i < 8; ++i) {
                id_boot_salt[static_cast<std::size_t>(i)] = kHex[(salt >> ((7 - i) * 4)) & 0xFU];
            }
        }
        http = std::make_unique<net::HttpServer>(
            config.http,
            [this](net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
                handle_http(std::move(req), std::move(stream));
            });
    }

    void push_event(DeliveryEvent ev) {
        {
            std::lock_guard lk(delivery_mu);
            delivery_queue.push_back(std::move(ev));
        }
        delivery_cv.notify_one();
    }

    std::shared_ptr<WorkerPeer> find_peer(const std::string& id) const {
        std::lock_guard lk(peers_mu);
        const auto it = peers.find(id);
        return it == peers.end() ? nullptr : it->second;
    }

    // ---------- Worker Control-Plane (MuxClient I/O thread -> lock-free / delivery_queue) ----------

    void on_worker_frame_io(const std::shared_ptr<WorkerPeer>& peer, std::uint64_t session_id,
                            net::MuxFrame frame) {
        // Control-plane metadata frames handled immediately without touching HTTP sockets!
        if (frame.header.tag == net::MuxTag::Hello) {
            try {
                const auto h = serve::decode_mux_hello(frame.payload);
                peer->numeric_instance_id.store(h.numeric_instance_id, std::memory_order_release);
                peer->incarnation_epoch.store(h.incarnation_epoch, std::memory_order_release);
                if (h.block_tokens > 0) {
                    peer->block_tokens.store(h.block_tokens, std::memory_order_release);
                }
                if (h.max_context_tokens > 0) {
                    peer->max_context_tokens.store(h.max_context_tokens, std::memory_order_release);
                }
                peer->hello_received.store(true, std::memory_order_release);
                if (h.kv_abi_fingerprint != Hash128{}) {
                    replica_router.update_endpoint_abi(peer->ep.instance_id, h.kv_abi_fingerprint);
                }
                bool need_tok_boot = false;
                {
                    std::lock_guard lk(meta_mu);
                    if (h.kv_abi_fingerprint != Hash128{}) {
                        peer->kv_abi_fingerprint = h.kv_abi_fingerprint;
                        learned_kv_abi           = h.kv_abi_fingerprint;
                    }
                    if (h.block_tokens > 0) learned_block_tokens = h.block_tokens;
                    if (!frontend_bootstrapped && !h.tokenizer_json.empty()) {
                        need_tok_boot = true;
                    }
                }
                if (need_tok_boot) {
                    try {
                        text::TokenizerResources tres{};
                        tres.tokenizer_json        = h.tokenizer_json;
                        tres.tokenizer_config_json = h.tokenizer_config_json;
                        auto tok = std::make_shared<text::Tokenizer>(tres);
                        frontend::TextFrontendConfig fcfg{};
                        fcfg.model_id             = !h.model_id.empty() ? h.model_id : config.model_id;
                        fcfg.tokenizer            = std::move(tok);
                        fcfg.chat_template_source = h.chat_template_jinja;
                        fcfg.block_tokens         = h.block_tokens > 0 ? h.block_tokens : 64U;
                        fcfg.eos_token_ids        = h.eos_token_ids;
                        std::shared_ptr<frontend::TextFrontend> new_fe =
                            (frontend_family == "qwen")
                                ? std::shared_ptr<frontend::TextFrontend>(
                                      frontend::make_qwen_text_frontend(std::move(fcfg)))
                                : std::shared_ptr<frontend::TextFrontend>(
                                      frontend::make_generic_text_frontend(std::move(fcfg)));
                        std::lock_guard lk(meta_mu);
                        if (!frontend_bootstrapped) {
                            frontend              = std::move(new_fe);
                            frontend_bootstrapped = true;
                            ninfer::log::info("router",
                                              "bootstrapped pure-CPU BPE frontend from worker " +
                                                  peer->ep.instance_id + " (model=" + h.model_id + ")");
                        }
                    } catch (const std::exception& ex) {
                        ninfer::log::warn("router",
                                          std::string("failed to bootstrap BPE frontend from MuxHello: ") +
                                              ex.what());
                    }
                }
            } catch (...) {}
            return;
        }
        if (frame.header.tag == net::MuxTag::TelemetryDelta) {
            try {
                const auto td = serve::decode_mux_telemetry(frame.payload);
                replica_router.update_telemetry(peer->ep.instance_id, td.telemetry);
            } catch (...) {}
            return;
        }
        if (frame.header.tag == net::MuxTag::PrefixDelta) {
            try {
                const auto pd = serve::decode_mux_prefix_deltas(frame.payload);
                if (pd.overflowed) {
                    replica_router.prefix_index().clear_slot(peer->slot_id);
                    replica_router.reset_prefix_cursor(peer->ep.instance_id);
                }
                if (!pd.deltas.empty()) {
                    replica_router.apply_prefix_deltas(peer->ep.instance_id, pd.deltas);
                }
            } catch (...) {}
            return;
        }
        if (frame.header.tag == net::MuxTag::DrainNotice) {
            try {
                const auto dn = serve::decode_mux_drain_notice(frame.payload);
                (void)replica_router.set_draining(peer->ep.instance_id, dn.draining);
            } catch (...) {}
            return;
        }

        // Data-plane stream frames: hand off immediately to delivery_thread (never block I/O!).
        DeliveryEvent ev;
        ev.kind       = DeliveryEvent::Kind::WorkerFrame;
        ev.session_id = session_id;
        ev.peer       = peer;
        ev.frame      = std::move(frame);
        push_event(std::move(ev));
    }

    void on_worker_session_closed_io(const std::shared_ptr<WorkerPeer>& peer,
                                     std::uint64_t session_id, std::string reason) {
        DeliveryEvent ev;
        ev.kind       = DeliveryEvent::Kind::WorkerSessionClosed;
        ev.session_id = session_id;
        ev.peer       = peer;
        ev.reason     = std::move(reason);
        push_event(std::move(ev));
    }

    void on_worker_dead_io(const std::shared_ptr<WorkerPeer>& dead_peer, std::string reason) {
        if (!stop_flag.load(std::memory_order_acquire)) {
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
            if (was_present) {
                mux_errors.fetch_add(1, std::memory_order_relaxed);
                (void)replica_router.remove_instance(dead_peer->ep.instance_id);
                const std::uint64_t real_id =
                    dead_peer->hello_received.load(std::memory_order_acquire)
                        ? dead_peer->numeric_instance_id.load(std::memory_order_acquire)
                        : static_cast<std::uint64_t>(dead_peer->slot_id + 1);
                const std::uint64_t real_ep =
                    dead_peer->hello_received.load(std::memory_order_acquire)
                        ? dead_peer->incarnation_epoch.load(std::memory_order_acquire)
                        : dead_peer->ep.incarnation_epoch;
                const auto disc_wire =
                    serve::encode_mux_disconnect(serve::MuxDisconnectPeer{real_id, real_ep});
                for (auto& p : survivors) {
                    if (auto s = p->pool->pick_session()) {
                        (void)s->send_frame(0, net::MuxTag::DisconnectPeer, disc_wire);
                    }
                }
            }
        }

        DeliveryEvent ev;
        ev.kind   = DeliveryEvent::Kind::WorkerDead;
        ev.peer   = dead_peer;
        ev.reason = std::move(reason);
        push_event(std::move(ev));
    }

    void register_worker(router::DiscoveredEndpoint ep, router::ReplicaTelemetry initial) {
        const std::uint32_t slot = replica_router.register_instance(ep, initial);

        net::MuxSessionConfig mcfg;
        mcfg.heartbeat_interval_ms = config.mux_heartbeat_interval_ms;
        mcfg.heartbeat_timeout_ms  = config.mux_heartbeat_timeout_ms;

        auto peer     = std::make_shared<WorkerPeer>();
        peer->ep      = ep;
        peer->slot_id = slot;
        peer->incarnation_epoch.store(ep.incarnation_epoch, std::memory_order_relaxed);
        peer->pool = std::make_unique<net::MuxPool>(
            *mux_client, ep.host, ep.port, config.mux_connections_per_peer, mcfg, "/internal/mux");

        std::weak_ptr<WorkerPeer> weak_peer = peer;
        try {
            peer->pool->start_with_session(
                [this, weak_peer](std::uint64_t sid, net::MuxFrame frame) {
                    if (auto p = weak_peer.lock()) on_worker_frame_io(p, sid, std::move(frame));
                },
                [this, weak_peer](std::string reason) {
                    if (auto p = weak_peer.lock()) on_worker_dead_io(p, std::move(reason));
                },
                [this, weak_peer](std::uint64_t sid, std::string reason) {
                    if (auto p = weak_peer.lock())
                        on_worker_session_closed_io(p, sid, std::move(reason));
                });
        } catch (...) {
            (void)replica_router.remove_instance(ep.instance_id);
            throw;
        }

        std::shared_ptr<WorkerPeer> old_peer;
        {
            std::lock_guard lk(peers_mu);
            auto it = peers.find(ep.instance_id);
            if (it != peers.end()) old_peer = std::move(it->second);
            peers[ep.instance_id] = std::move(peer);
        }
        if (old_peer && old_peer->pool) old_peer->pool->close_all();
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
            if (peer->pool) peer->pool->close_all();
            DeliveryEvent ev;
            ev.kind   = DeliveryEvent::Kind::WorkerDead;
            ev.peer   = peer;
            ev.reason = "worker removed";
            push_event(std::move(ev));
        }
        return replica_router.remove_instance(instance_id);
    }

    void reconcile_discovery(const std::vector<router::DiscoveredEndpoint>& eps) {
        std::unordered_set<std::string> target_ids;
        target_ids.reserve(eps.size());
        for (const auto& ep : eps) target_ids.insert(ep.instance_id);

        std::vector<std::string> to_remove;
        std::vector<router::DiscoveredEndpoint> to_add;
        {
            std::lock_guard lk(peers_mu);
            for (const auto& [id, p] : peers) {
                (void)p;
                if (target_ids.find(id) == target_ids.end()) to_remove.push_back(id);
            }
            for (const auto& ep : eps) {
                const auto it = peers.find(ep.instance_id);
                if (it == peers.end() || it->second->ep.host != ep.host ||
                    it->second->ep.port != ep.port ||
                    it->second->ep.incarnation_epoch != ep.incarnation_epoch) {
                    to_add.push_back(ep);
                }
            }
        }
        for (const auto& id : to_remove) (void)remove_worker(id);
        for (const auto& ep : to_add) {
            router::ReplicaTelemetry init;
            init.healthy            = true;
            init.device_avail_bytes = 256ULL * 1024 * 1024;
            init.decode_step_ms     = 10.0;
            try {
                register_worker(ep, init);
            } catch (const std::exception& ex) {
                ninfer::log::warn("router",
                                  "discovery failed to connect worker " + ep.instance_id + ": " +
                                      ex.what());
            }
        }
    }

    // ---------- Delivery Thread: Async RoutedRequestSession State Machine ----------

    void release_session_resources(RoutedRequestSession& s, bool allow_normal_lease_release) {
        if (s.active_mux_sess_id != 0 && s.active_stream_id != 0) {
            stream_to_req.erase(SessionStreamKey{s.active_mux_sess_id, s.active_stream_id});
            s.active_mux_sess_id = 0;
            s.active_stream_id   = 0;
        }
        s.active_mux_sess.reset();

        if (s.prefill_reserved) {
            replica_router.release_prefill(s.decision.prefill_slot, s.prompt_tok_n, s.warming_key);
            s.prefill_reserved = false;
        }
        if (s.import_outstanding) {
            replica_router.finish_decode_import(s.decision.decode_slot, s.import_bytes);
            s.import_outstanding = false;
        }
        if (s.decode_reserved) {
            replica_router.release_decode(s.decision.decode_slot, s.est_kv_bytes);
            s.decode_reserved = false;
        }
        // Only send normal ReleaseLease when Decode cleanly refused/never started transfer;
        // if Decode crashed/disconnected/timed-out mid-import, leave lease to DisconnectPeer
        // quarantine or TTL so Prefill HBM is never freed under an in-flight RDMA read!
        if (s.lease_reserved && !s.lease_released) {
            s.lease_released = true;
            if (allow_normal_lease_release && s.manifest.export_lease_id != 0) {
                send_or_enqueue_lease_release(s.prefill_peer, s.manifest.export_lease_id);
            }
            replica_router.release_export_lease(s.decision.prefill_slot);
            s.lease_reserved = false;
        }
    }

    void complete_and_erase_session(const std::shared_ptr<RoutedRequestSession>& s,
                                    bool allow_normal_lease_release = false) {
        if (s->phase == RoutedRequestSession::Phase::Done) return;
        s->phase = RoutedRequestSession::Phase::Done;
        release_session_resources(*s, allow_normal_lease_release);
        if (active_sessions.erase(s->req_seq) > 0) {
            requests_active.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void fail_session(const std::shared_ptr<RoutedRequestSession>& s, int http_status,
                      std::string_view err_type, std::string_view err_msg, bool cancel_upstream,
                      bool allow_normal_lease_release = false) {
        if (s->phase == RoutedRequestSession::Phase::Done) return;
        if (cancel_upstream && s->active_mux_sess && s->active_stream_id != 0) {
            (void)s->active_mux_sess->send_cancel(s->active_stream_id);
        }
        if (!s->headers_written && !s->stream->is_cancelled()) {
            s->stream->send_response(net::HttpResponse{
                http_status, "application/json", s->thdrs,
                protocol::encode_error_json(http_status, err_type.empty() ? "bad_gateway" : err_type,
                                            err_msg)});
        } else {
            s->stream->abort();
        }
        complete_and_erase_session(s, allow_normal_lease_release);
    }

    void enqueue_sse(const std::shared_ptr<RoutedRequestSession>& s, std::string data) {
        if (data.empty()) return;
        s->pending_bytes += data.size();
        s->pending_writes.push_back(std::move(data));
    }

    void flush_client_writes(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (s->stream->is_cancelled()) {
            if (s->active_mux_sess && s->active_stream_id != 0) {
                (void)s->active_mux_sess->send_cancel(s->active_stream_id);
            }
            complete_and_erase_session(s);
            return;
        }
        while (!s->pending_writes.empty()) {
            std::string chunk = s->pending_writes.front();
            const auto st     = s->stream->try_write_chunk(std::move(chunk));
            if (st == net::WriteStatus::Ok) {
                s->pending_bytes -= s->pending_writes.front().size();
                s->pending_writes.pop_front();
                s->backpressure_since_ns = 0;
            } else if (st == net::WriteStatus::Backpressured) {
                if (s->backpressure_since_ns == 0) s->backpressure_since_ns = now_ns;
                return;
            } else {
                if (s->active_mux_sess && s->active_stream_id != 0) {
                    (void)s->active_mux_sess->send_cancel(s->active_stream_id);
                }
                complete_and_erase_session(s);
                return;
            }
        }
        if (s->finish_pending && s->pending_writes.empty()) {
            s->stream->finish();
            complete_and_erase_session(s);
        }
    }

    static constexpr std::size_t kMaxRouterPendingSseBytes = 4ULL * 1024 * 1024;

    void feed_decoded_tokens(const std::shared_ptr<RoutedRequestSession>& s,
                             std::span<const TokenId> toks, std::uint64_t now_ns) {
        if (toks.empty()) return;
        if (!s->saw_first_token) {
            s->saw_first_token = true;
            if (s->started_ns > 0 && now_ns >= s->started_ns) {
                ttft_hist.observe_ns(now_ns - s->started_ns);
            }
        }
        s->completion_toks += static_cast<std::uint32_t>(toks.size());
        std::vector<protocol::CanonicalStreamDelta> deltas;
        try {
            deltas = s->decoder->feed_tokens(toks);
        } catch (const std::exception& ex) {
            fail_session(s, 500, "decode_error", ex.what(), true);
            return;
        }
        if (s->creq.stream && !s->stream->is_cancelled()) {
            if (!s->headers_written) {
                s->headers_written = true;
                s->stream->write_headers(200, "text/event-stream", s->thdrs);
                std::string start_buf;
                s->emitter.emit_start(start_buf, s->prompt_tok_n);
                enqueue_sse(s, std::move(start_buf));
            }
            for (const auto& d : deltas) {
                std::string chunk;
                s->emitter.emit_delta(chunk, d);
                enqueue_sse(s, std::move(chunk));
            }
            if (s->pending_bytes > kMaxRouterPendingSseBytes) {
                fail_session(s, 504, "slow_consumer", "client SSE backlog exceeded limit", true);
                return;
            }
            flush_client_writes(s, now_ns);
            if (s->phase == RoutedRequestSession::Phase::Done) return;
        }
        if (s->decoder->stopped_by_stop_string() && s->active_mux_sess && s->active_stream_id != 0) {
            (void)s->active_mux_sess->send_cancel(s->active_stream_id);
        }
    }

    void begin_decode_phase(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        s->decode_peer = find_peer(s->decision.decode_instance_id);
        auto dsess     = (s->decode_peer && s->decode_peer->pool)
                             ? s->decode_peer->pool->pick_session()
                             : nullptr;
        if (!dsess) {
            router::RouteRequest fallback_req;
            fallback_req.model_id           = s->creq.model;
            fallback_req.prompt_tokens      = s->prompt_tok_n;
            fallback_req.estimated_kv_bytes = s->est_kv_bytes;
            const auto alt                  = replica_router.route(fallback_req);
            if (alt.mode != router::RouteMode::Rejected) {
                auto alt_peer = find_peer(alt.decode_instance_id);
                if (alt_peer && alt_peer->pool) {
                    if (auto alt_sess = alt_peer->pool->pick_session()) {
                        s->decision.decode_slot        = alt.decode_slot;
                        s->decision.decode_instance_id = alt.decode_instance_id;
                        s->decode_peer                 = std::move(alt_peer);
                        dsess                          = std::move(alt_sess);
                    }
                }
            }
        }
        if (!dsess) {
            fail_session(s, 502, "bad_gateway", "decode worker unavailable", false, true);
            return;
        }

        const bool is_pd = (s->decision.mode == router::RouteMode::DisaggregatedPd);
        s->import_bytes  = is_pd ? s->est_kv_bytes : 0;
        replica_router.reserve_decode(s->decision.decode_slot, s->est_kv_bytes, s->import_bytes);
        s->decode_reserved    = true;
        s->import_outstanding = (s->import_bytes > 0);
        s->import_start_ns    = now_ns;

        const std::uint64_t mux_sid = dsess->session_id();
        const std::uint32_t dsid    = dsess->allocate_stream_id();
        s->active_mux_sess          = dsess;
        s->active_mux_sess_id       = mux_sid;
        s->active_stream_id         = dsid;
        s->phase = is_pd ? RoutedRequestSession::Phase::WaitingImport
                         : RoutedRequestSession::Phase::StreamingDecode;
        s->last_activity_ns = now_ns;
        stream_to_req[SessionStreamKey{mux_sid, dsid}] = s->req_seq;

        serve::MuxDecodeRequest dreq;
        dreq.prefill_instance_id = s->manifest.prefill_instance_id;
        dreq.prefill_epoch       = s->manifest.prefill_epoch;
        dreq.export_lease_id     = s->manifest.export_lease_id;
        dreq.namespace_id        = s->prepared.namespace_id;
        dreq.prompt_tokens       = s->prepared.token_ids;
        dreq.max_output_tokens   = s->creq.sampling.max_tokens.value_or(0U);
        dreq.first_token         = s->manifest.first_token;
        dreq.traceparent       = s->traceparent;
        dreq.is_unified_direct = !is_pd;
        dreq.sampling          = to_sampling_config(s->creq.sampling);
        dreq.constraint        = s->prepared.constraint;
        dreq.mm_tags           = s->prepared.mm_tags;
        if (!s->prepared.media_refs.empty()) {
            dreq.media_refs      = s->prepared.media_refs;
            dreq.rendered_prompt = s->prepared.rendered_prompt;
            dreq.literal_spans   = s->prepared.literal_spans;
            dreq.media_placeholders.reserve(s->prepared.media_placeholders.size());
            for (const auto& mp : s->prepared.media_placeholders) {
                dreq.media_placeholders.push_back(serve::MuxMediaPlaceholder{
                    mp.byte_begin, mp.byte_end, mp.media_index, mp.is_video});
            }
        }
        dreq.reasoning_close   = s->prepared.reasoning_close;
        dreq.continuation      = s->prepared.continuation;
        if (s->prepared.media_refs.empty()) {
            dreq.semantic_boundaries.reserve(s->prepared.semantic_boundaries.size());
            for (const auto& sb : s->prepared.semantic_boundaries) {
                dreq.semantic_boundaries.push_back(serve::MuxSemanticBoundary{
                    sb.token_offset, sb.is_system_or_tools_end});
            }
            dreq.rewrite_recovery_frontier = s->prepared.rewrite_recovery_frontier;
        }
        dreq.exported_node_ids = s->manifest.exported_node_ids;

        const auto tag = is_pd ? net::MuxTag::DecodeImportRequest : net::MuxTag::UnifiedRequest;
        if (!dsess->send_frame(dsid, tag, serve::encode_mux_decode_req(dreq))) {
            fail_session(s, 502, "bad_gateway", "decode send failed", false, true);
        }
    }

    void start_routed_session(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        s->started_ns = now_ns;
        if (s->stream->is_cancelled()) {
            requests_active.fetch_sub(1, std::memory_order_relaxed);
            return;
        }
        active_sessions.emplace(s->req_seq, s);
        s->last_activity_ns = now_ns;

        const std::uint64_t rseq = s->req_seq;
        s->stream->set_on_cancel([this, rseq]() {
            DeliveryEvent ev;
            ev.kind    = DeliveryEvent::Kind::ClientCancel;
            ev.req_seq = rseq;
            push_event(std::move(ev));
        });
        s->stream->set_on_writable([this, rseq]() {
            DeliveryEvent ev;
            ev.kind    = DeliveryEvent::Kind::ClientWritable;
            ev.req_seq = rseq;
            push_event(std::move(ev));
        });

        if (s->decision.mode == router::RouteMode::DirectUnified) {
            begin_decode_phase(s, now_ns);
            return;
        }

        // Disaggregated PD Phase 1: send PrefillRequest (with real Decode PeerId for quarantine!).
        s->prefill_peer = find_peer(s->decision.prefill_instance_id);
        s->decode_peer  = find_peer(s->decision.decode_instance_id);
        auto psess      = (s->prefill_peer && s->prefill_peer->pool)
                              ? s->prefill_peer->pool->pick_session()
                              : nullptr;
        if (!psess) {
            fail_session(s, 502, "bad_gateway", "prefill worker unavailable", false);
            return;
        }

        replica_router.reserve_prefill(s->decision.prefill_slot, s->prompt_tok_n, s->warming_key);
        s->prefill_reserved = true;

        const std::uint64_t mux_sid = psess->session_id();
        const std::uint32_t psid    = psess->allocate_stream_id();
        s->active_mux_sess          = psess;
        s->active_mux_sess_id       = mux_sid;
        s->active_stream_id         = psid;
        s->phase                    = RoutedRequestSession::Phase::WaitingPrefill;
        stream_to_req[SessionStreamKey{mux_sid, psid}] = s->req_seq;

        serve::MuxPrefillRequest preq;
        preq.tokens            = s->prepared.token_ids;
        preq.namespace_id      = s->prepared.namespace_id;
        preq.max_output_tokens = 1;
        preq.traceparent       = s->traceparent;
        preq.sampling          = to_sampling_config(s->creq.sampling);
        preq.constraint        = s->prepared.constraint;
        preq.mm_tags           = s->prepared.mm_tags;
        preq.reasoning_close   = s->prepared.reasoning_close;
        preq.continuation      = s->prepared.continuation;
        if (s->prepared.media_refs.empty()) {
            preq.semantic_boundaries.reserve(s->prepared.semantic_boundaries.size());
            for (const auto& sb : s->prepared.semantic_boundaries) {
                preq.semantic_boundaries.push_back(serve::MuxSemanticBoundary{
                    sb.token_offset, sb.is_system_or_tools_end});
            }
            preq.rewrite_recovery_frontier = s->prepared.rewrite_recovery_frontier;
        }
        if (!s->prepared.media_refs.empty()) {
            preq.media_refs      = s->prepared.media_refs;
            preq.rendered_prompt = s->prepared.rendered_prompt;
            preq.literal_spans   = s->prepared.literal_spans;
            preq.media_placeholders.reserve(s->prepared.media_placeholders.size());
            for (const auto& mp : s->prepared.media_placeholders) {
                preq.media_placeholders.push_back(serve::MuxMediaPlaceholder{
                    mp.byte_begin, mp.byte_end, mp.media_index, mp.is_video});
            }
        }
        if (s->decode_peer) {
            preq.decode_instance_id =
                s->decode_peer->hello_received.load(std::memory_order_acquire)
                    ? s->decode_peer->numeric_instance_id.load(std::memory_order_acquire)
                    : static_cast<std::uint64_t>(s->decode_peer->slot_id + 1);
            preq.decode_epoch =
                s->decode_peer->hello_received.load(std::memory_order_acquire)
                    ? s->decode_peer->incarnation_epoch.load(std::memory_order_acquire)
                    : s->decode_peer->ep.incarnation_epoch;
        }

        if (!psess->send_frame(psid, net::MuxTag::PrefillRequest,
                               serve::encode_mux_prefill_req(preq))) {
            fail_session(s, 502, "bad_gateway", "prefill send failed", false);
        }
    }

    void handle_worker_frame_delivery(std::uint64_t session_id, net::MuxFrame& frame,
                                      std::uint64_t now_ns) {
        const SessionStreamKey key{session_id, frame.header.stream_id};
        const auto sit = stream_to_req.find(key);
        if (sit == stream_to_req.end()) return;
        const std::uint64_t rseq = sit->second;
        if ((frame.header.flags & net::kMuxFlagEndStream) != 0) {
            stream_to_req.erase(sit);
        }
        const auto ait = active_sessions.find(rseq);
        if (ait == active_sessions.end()) return;
        auto s              = ait->second;
        s->last_activity_ns = now_ns;

        if (frame.header.tag == net::MuxTag::Error) {
            try {
                const auto err = serve::decode_mux_error(frame.payload);
                fail_session(s, err.http_status, err.error_type, err.message, false, true);
            } catch (...) {
                fail_session(s, 502, "bad_gateway", "malformed upstream error", false);
            }
            return;
        }

        if (frame.header.tag == net::MuxTag::PrefillManifest) {
            if (s->phase != RoutedRequestSession::Phase::WaitingPrefill) return;
            s->active_mux_sess.reset();
            s->active_mux_sess_id = 0;
            s->active_stream_id   = 0;
            if (s->prefill_reserved) {
                replica_router.release_prefill(s->decision.prefill_slot, s->prompt_tok_n,
                                               s->warming_key);
                s->prefill_reserved = false;
            }
            try {
                s->manifest = serve::decode_mux_prefill_manifest(frame.payload);
                if (s->manifest.cached_prompt_tokens > 0U) {
                    s->cached_prompt_tokens = s->manifest.cached_prompt_tokens;
                }
            } catch (const std::exception& e) {
                fail_session(s, 502, "bad_gateway", e.what(), false);
                return;
            }
            const bool done_on_prefill =
                s->manifest.hit_eos ||
                (s->manifest.first_token.has_value() && s->creq.sampling.max_tokens.has_value() &&
                 *s->creq.sampling.max_tokens <= 1U);
            if (done_on_prefill) {
                if (s->manifest.export_lease_id != 0) {
                    send_or_enqueue_lease_release(s->prefill_peer, s->manifest.export_lease_id);
                    s->lease_released = true;
                }
                if (s->manifest.first_token.has_value() && !s->manifest.hit_eos) {
                    const TokenId ft = *s->manifest.first_token;
                    feed_decoded_tokens(s, std::span(&ft, 1), now_ns);
                    if (s->phase == RoutedRequestSession::Phase::Done) return;
                }
                const std::string fr = s->manifest.hit_eos ? "stop" : "length";
                release_session_resources(*s, false);
                std::vector<protocol::CanonicalStreamDelta> tail;
                try {
                    tail = s->decoder->finish();
                } catch (const std::exception& ex) {
                    fail_session(s, 500, "decode_error", ex.what(), false);
                    return;
                }
                if (s->creq.stream && !s->stream->is_cancelled()) {
                    if (!s->headers_written) {
                        s->headers_written = true;
                        s->stream->write_headers(200, "text/event-stream", s->thdrs);
                        std::string start_buf;
                        s->emitter.emit_start(start_buf, s->prompt_tok_n);
                        enqueue_sse(s, std::move(start_buf));
                    }
                    for (const auto& d : tail) {
                        std::string chunk;
                        s->emitter.emit_delta(chunk, d);
                        enqueue_sse(s, std::move(chunk));
                    }
                }
                protocol::CanonicalCompletion comp;
                comp.response_id   = s->resp_id;
                comp.model         = s->creq.model;
                comp.created_ts    = s->created_ts;
                comp.content       = s->decoder->accumulated_content();
                comp.reasoning     = s->decoder->accumulated_reasoning();
                comp.tool_calls    = s->decoder->completed_tool_calls();
                comp.finish_reason = fr;
                comp.usage         = {s->prompt_tok_n, s->completion_toks, 0, s->cached_prompt_tokens};
                if (s->started_ns > 0 && now_ns >= s->started_ns) {
                    e2e_hist.observe_ns(now_ns - s->started_ns);
                }
                if (s->creq.stream) {
                    if (!s->stream->is_cancelled()) {
                        std::string end_buf;
                        s->emitter.emit_finish(end_buf, comp);
                        enqueue_sse(s, std::move(end_buf));
                        s->finish_pending = true;
                        s->phase          = RoutedRequestSession::Phase::FlushingEnd;
                        flush_client_writes(s, now_ns);
                    } else {
                        complete_and_erase_session(s);
                    }
                } else {
                    if (!s->stream->is_cancelled()) {
                        s->stream->send_response(net::HttpResponse{
                            200, "application/json", s->thdrs,
                            protocol::encode_completion_response(s->creq.api, comp)});
                    }
                    complete_and_erase_session(s);
                }
                return;
            }
            if (s->manifest.export_lease_id != 0) {
                replica_router.reserve_export_lease(s->decision.prefill_slot);
                s->lease_reserved = true;
            }
            begin_decode_phase(s, now_ns);
            return;
        }

        if (frame.header.tag == net::MuxTag::Imported) {
            if (s->phase != RoutedRequestSession::Phase::WaitingImport) return;
            s->phase = RoutedRequestSession::Phase::StreamingDecode;
            if (s->import_outstanding) {
                const double elapsed_ms =
                    now_ns > s->import_start_ns
                        ? static_cast<double>(now_ns - s->import_start_ns) / 1'000'000.0
                        : 0.1;
                replica_router.observe_transfer(s->decision.prefill_slot, s->decision.decode_slot,
                                                s->import_bytes, std::max(0.05, elapsed_ms));
                replica_router.finish_decode_import(s->decision.decode_slot, s->import_bytes);
                s->import_outstanding = false;
            }
            if (s->manifest.export_lease_id != 0) {
                send_or_enqueue_lease_release(s->prefill_peer, s->manifest.export_lease_id);
                s->lease_released = true;
                if (s->lease_reserved) {
                    replica_router.release_export_lease(s->decision.prefill_slot);
                    s->lease_reserved = false;
                }
            }
            // If Prefill sampled a first token, emit it immediately into the decoder stream!
            if (s->manifest.first_token.has_value()) {
                const TokenId ft = *s->manifest.first_token;
                feed_decoded_tokens(s, std::span(&ft, 1), now_ns);
            }
            return;
        }

        if (frame.header.tag == net::MuxTag::TokenChunk) {
            if (s->phase != RoutedRequestSession::Phase::StreamingDecode) {
                fail_session(s, 502, "protocol_error",
                             "received TokenChunk before decode import completed", true);
                return;
            }
            try {
                const auto tc = serve::decode_mux_token_chunk(frame.payload);
                feed_decoded_tokens(s, tc.tokens, now_ns);
            } catch (const std::exception& ex) {
                fail_session(s, 502, "bad_gateway", ex.what(), true);
            }
            return;
        }

        if (frame.header.tag == net::MuxTag::StreamEnd) {
            serve::MuxStreamEnd end_info{};
            try {
                end_info = serve::decode_mux_stream_end(frame.payload);
            } catch (const std::exception& ex) {
                fail_session(s, 502, "bad_gateway", ex.what(), false);
                return;
            }

            release_session_resources(*s, false);

            std::vector<protocol::CanonicalStreamDelta> tail;
            try {
                tail = s->decoder->finish();
            } catch (const std::exception& ex) {
                fail_session(s, 500, "decode_error", ex.what(), false);
                return;
            }
            if (s->creq.stream && !s->stream->is_cancelled()) {
                if (!s->headers_written) {
                    s->headers_written = true;
                    s->stream->write_headers(200, "text/event-stream", s->thdrs);
                    std::string start_buf;
                    s->emitter.emit_start(start_buf, s->prompt_tok_n);
                    enqueue_sse(s, std::move(start_buf));
                }
                for (const auto& d : tail) {
                    std::string chunk;
                    s->emitter.emit_delta(chunk, d);
                    enqueue_sse(s, std::move(chunk));
                }
            }

            protocol::CanonicalCompletion comp;
            comp.response_id   = s->resp_id;
            comp.model         = s->creq.model;
            comp.created_ts    = s->created_ts;
            comp.content       = s->decoder->accumulated_content();
            comp.reasoning     = s->decoder->accumulated_reasoning();
            comp.tool_calls    = s->decoder->completed_tool_calls();
            comp.finish_reason = s->decoder->stopped_by_stop_string()
                                     ? "stop"
                                     : (end_info.finish_reason.empty() ? "stop"
                                                                       : end_info.finish_reason);
            if (s->decoder->stopped_by_stop_string()) {
                comp.stop_sequence = s->decoder->matched_stop_string();
            }
            const std::uint32_t eff_cached =
                end_info.cached_prompt_tokens > 0 ? end_info.cached_prompt_tokens
                                                  : s->cached_prompt_tokens;
            comp.usage = {end_info.prompt_tokens > 0 ? end_info.prompt_tokens : s->prompt_tok_n,
                          end_info.completion_tokens > 0 ? end_info.completion_tokens
                                                         : s->completion_toks,
                          0, eff_cached};

            if (s->creq.api == protocol::ApiFormat::OpenAiResponses && s->creq.store_response) {
                protocol::StoredResponseRecord rec;
                rec.response_id          = s->resp_id;
                rec.model                = s->creq.model;
                rec.compact_json_utf8    = protocol::encode_openai_responses_response(comp);
                rec.conversation_history = s->creq.messages;
                rec.conversation_history.push_back(
                    protocol::ChatMessage{.role = "assistant", .content = comp.content, .reasoning_content = comp.reasoning, .tool_calls = comp.tool_calls});
                response_store.put(std::move(rec));
            }

            if (s->started_ns > 0 && now_ns >= s->started_ns) {
                e2e_hist.observe_ns(now_ns - s->started_ns);
            }
            if (s->creq.stream) {
                if (!s->stream->is_cancelled()) {
                    std::string fin_buf;
                    s->emitter.emit_finish(fin_buf, comp);
                    enqueue_sse(s, std::move(fin_buf));
                    s->phase          = RoutedRequestSession::Phase::FlushingEnd;
                    s->finish_pending = true;
                    flush_client_writes(s, now_ns);
                } else {
                    complete_and_erase_session(s);
                }
                return;
            }

            if (!s->stream->is_cancelled()) {
                s->stream->send_response(net::HttpResponse{
                    200, "application/json", s->thdrs,
                    protocol::encode_completion_response(s->creq.api, comp)});
            }
            complete_and_erase_session(s);
        }
    }

    void delivery_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            delivery_drain_buf.clear();
            {
                std::unique_lock lk(delivery_mu);
                delivery_cv.wait_for(lk, std::chrono::milliseconds(15), [this]() {
                    return stop_flag.load(std::memory_order_acquire) || !delivery_queue.empty();
                });
                delivery_drain_buf.swap(delivery_queue);
            }
            if (stop_flag.load(std::memory_order_acquire)) break;

            const std::uint64_t now_ns = steady_now_ns();
            for (auto& ev : delivery_drain_buf) {
                switch (ev.kind) {
                case DeliveryEvent::Kind::StartSession:
                    if (ev.sess) start_routed_session(ev.sess, now_ns);
                    break;
                case DeliveryEvent::Kind::WorkerFrame:
                    handle_worker_frame_delivery(ev.session_id, ev.frame, now_ns);
                    break;
                case DeliveryEvent::Kind::WorkerSessionClosed: {
                    std::vector<std::shared_ptr<RoutedRequestSession>> affected;
                    for (const auto& [rseq, s] : active_sessions) {
                        (void)rseq;
                        if (s->active_mux_sess_id == ev.session_id) affected.push_back(s);
                    }
                    for (auto& s : affected) {
                        fail_session(s, 502, "bad_gateway",
                                     "upstream mux session closed: " + ev.reason, false);
                    }
                    break;
                }
                case DeliveryEvent::Kind::WorkerDead: {
                    std::erase_if(pending_lease_releases, [&](const PendingLeaseRelease& item) {
                        return !item.prefill_peer || item.prefill_peer == ev.peer;
                    });
                    std::vector<std::shared_ptr<RoutedRequestSession>> affected;
                    for (const auto& [rseq, s] : active_sessions) {
                        (void)rseq;
                        if ((s->phase == RoutedRequestSession::Phase::WaitingPrefill &&
                             s->prefill_peer == ev.peer) ||
                            ((s->phase == RoutedRequestSession::Phase::WaitingImport ||
                              s->phase == RoutedRequestSession::Phase::StreamingDecode) &&
                             s->decode_peer == ev.peer)) {
                            affected.push_back(s);
                        }
                    }
                    for (auto& s : affected) {
                        // Dead Decode peer was already quarantined via DisconnectPeer; release
                        // router-local lease reservation without issuing normal ReleaseLease!
                        if (s->decode_peer == ev.peer && s->lease_reserved && !s->lease_released) {
                            s->lease_released = true;
                            replica_router.release_export_lease(s->decision.prefill_slot);
                            s->lease_reserved = false;
                        }
                        fail_session(s, 502, "bad_gateway",
                                     "upstream worker disconnected: " + ev.reason, false);
                    }
                    break;
                }
                case DeliveryEvent::Kind::ClientWritable:
                    if (auto it = active_sessions.find(ev.req_seq); it != active_sessions.end()) {
                        flush_client_writes(it->second, now_ns);
                    }
                    break;
                case DeliveryEvent::Kind::ClientCancel:
                    if (auto it = active_sessions.find(ev.req_seq); it != active_sessions.end()) {
                        auto s = it->second;
                        if (s->active_mux_sess && s->active_stream_id != 0) {
                            (void)s->active_mux_sess->send_cancel(s->active_stream_id);
                        }
                        complete_and_erase_session(s);
                    }
                    break;
                }
            }

            pump_pending_lease_releases(now_ns);

            // Sweep upstream TTFT timeout, inter-token idle timeout, and slow-client write timeout.
            const std::uint64_t ttft_to_ns =
                static_cast<std::uint64_t>(config.upstream_timeout_ms) * 1'000'000ULL;
            const std::uint64_t idle_ms =
                config.inter_token_timeout_ms > 0 ? config.inter_token_timeout_ms
                                                  : config.upstream_timeout_ms;
            const std::uint64_t idle_to_ns = idle_ms * 1'000'000ULL;
            const std::uint64_t write_to_ns =
                static_cast<std::uint64_t>(config.stream_write_timeout_ms) * 1'000'000ULL;

            std::vector<std::shared_ptr<RoutedRequestSession>> upstream_expired;
            std::vector<std::shared_ptr<RoutedRequestSession>> write_expired;
            for (const auto& [rseq, s] : active_sessions) {
                (void)rseq;
                if (s->backpressure_since_ns != 0 && write_to_ns > 0 &&
                    now_ns > s->backpressure_since_ns &&
                    (now_ns - s->backpressure_since_ns) >= write_to_ns) {
                    write_expired.push_back(s);
                    continue;
                }
                if (s->phase == RoutedRequestSession::Phase::FlushingEnd) continue;
                const std::uint64_t limit_ns =
                    (s->phase == RoutedRequestSession::Phase::StreamingDecode && s->saw_first_token)
                        ? idle_to_ns
                        : ttft_to_ns;
                if (limit_ns > 0 && now_ns > s->last_activity_ns &&
                    (now_ns - s->last_activity_ns) >= limit_ns) {
                    upstream_expired.push_back(s);
                }
            }
            for (auto& s : write_expired) {
                fail_session(s, 408, "client_timeout", "slow client write backpressure timeout",
                             true);
            }
            for (auto& s : upstream_expired) {
                fail_session(s, 504, "gateway_timeout", "upstream worker timed out", true);
            }
        }

        // Clean shutdown: abort any remaining sessions cleanly.
        std::vector<std::shared_ptr<RoutedRequestSession>> rem;
        for (const auto& [rseq, s] : active_sessions) {
            (void)rseq;
            rem.push_back(s);
        }
        for (auto& s : rem) {
            fail_session(s, 503, "unavailable", "router stopped", false);
        }
        stream_to_req.clear();
    }

    // ---------- External HTTP/1.1 handling ----------

    bool is_ready() const noexcept {
        if (draining.load(std::memory_order_acquire)) return false;
        if (ha_role.load(std::memory_order_acquire) != RouterHaRole::Active) return false;
        const auto snap = replica_router.snapshot();
        bool has_p = false, has_d = false, has_u = false;
        for (const auto& r : snap->replicas) {
            if (!r.telemetry.healthy || r.telemetry.draining) continue;
            if (r.endpoint.role == ServingRole::PrefillOnly) has_p = true;
            if (r.endpoint.role == ServingRole::DecodeOnly) has_d = true;
            if (r.endpoint.role == ServingRole::Unified) has_u = true;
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
            std::uint32_t min_ctx = 0U;
            {
                std::lock_guard lk(peers_mu);
                for (const auto& [id, p] : peers) {
                    (void)id;
                    const std::uint32_t c = p->max_context_tokens.load(std::memory_order_acquire);
                    if (c > 0U && (min_ctx == 0U || c < min_ctx)) { min_ctx = c; }
                }
            }
            const std::array<protocol::ModelCardInfo, 1> models{
                protocol::ModelCardInfo{config.model_id, min_ctx, "ninfer"}};
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), protocol::encode_models_list_json(models)});
            return;
        }
        if (req.method == "GET" && req.path == "/metrics") {
            protocol::PrometheusMetricsSnapshot snap;
            snap.healthy             = is_ready();
            snap.requests_total      = requests_total.load(std::memory_order_relaxed);
            snap.requests_active     = requests_active.load(std::memory_order_relaxed);
            snap.mux_errors_total    = mux_errors.load(std::memory_order_relaxed);
            snap.ttft_seconds        = ttft_hist.snapshot();
            snap.e2e_latency_seconds = e2e_hist.snapshot();
            const auto rsnap      = replica_router.snapshot();
            for (const auto& r : rsnap->replicas) {
                snap.peak_kv_utilization =
                    std::max(snap.peak_kv_utilization, r.telemetry.peak_kv_utilization);
                snap.instances.push_back(protocol::InstanceMetricRow{
                    r.endpoint.instance_id,
                    r.endpoint.role == ServingRole::PrefillOnly
                        ? "prefill"
                        : (r.endpoint.role == ServingRole::DecodeOnly ? "decode" : "unified"),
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
            // Frontend pool ONLY parses, runs Jinja/tokenize, computes PrefixKeys, routes,
            // hands off async RoutedRequestSession to delivery_thread, and RETURNS IMMEDIATELY!
            auto stream_fallback = stream;
            TaskPool::Task tsk   = [this, r = std::move(req), st = std::move(stream)]() mutable {
                prepare_and_dispatch(std::move(r), std::move(st));
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                stream_fallback->send_response(net::HttpResponse{
                    503, "application/json", {},
                    protocol::encode_error_json(503, "overloaded", "router frontend queue full")});
            }
            return;
        }
        stream->send_response(net::HttpResponse{
            404, "application/json", trace_headers(req),
            protocol::encode_error_json(404, "not_found", "unknown endpoint")});
    }

    void prepare_and_dispatch(net::HttpRequest http_req,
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

        std::shared_ptr<frontend::TextFrontend> fe_local;
        {
            std::lock_guard lk(meta_mu);
            fe_local = frontend;
        }
        frontend::PreparedPrompt prepared;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        try {
            prepared = fe_local->prepare_prompt(creq);
            decoder  = fe_local->create_output_decoder(creq, &prepared);
        } catch (const std::exception& e) {
            stream->send_response(net::HttpResponse{
                400, "application/json", thdrs,
                protocol::encode_error_json(400, "invalid_request_error", e.what())});
            return;
        }

        if (stream->is_cancelled()) return;

        // Stateless prefix key computation for true prefix-cache affinity routing!
        Hash128 kv_abi{};
        std::uint32_t block_toks = 16;
        {
            std::lock_guard lk(meta_mu);
            kv_abi     = learned_kv_abi;
            block_toks = learned_block_tokens;
        }
        const auto prefix_keys = ninfer::context::compute_prefix_keys(
            prepared.namespace_id, kv_abi, block_toks, prepared.token_ids, prepared.mm_tags);

        std::vector<Hash128> mm_hashes;
        mm_hashes.reserve(prepared.mm_tags.size());
        for (const auto& t : prepared.mm_tags) mm_hashes.push_back(t.mm_hash);

        const std::uint32_t prompt_tok_n = static_cast<std::uint32_t>(prepared.token_ids.size());
        const std::size_t est_kv_bytes   = std::max<std::size_t>(4096, prepared.token_ids.size() * 1024);

        router::RouteRequest rreq;
        rreq.model_id           = creq.model;
        rreq.prompt_tokens      = prompt_tok_n;
        rreq.block_tokens       = block_toks;
        rreq.estimated_kv_bytes = est_kv_bytes;
        rreq.prefix_keys        = prefix_keys;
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

        const std::uint64_t rseq = next_req_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string resp_id =
            (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" : "chatcmpl-") +
            id_boot_salt + "_" +
            std::to_string(next_resp_id.fetch_add(1, std::memory_order_relaxed));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));
        const std::optional<Hash128> warming_key =
            prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(prefix_keys.back());

        auto sess = std::make_shared<RoutedRequestSession>(
            rseq, std::move(creq), std::move(prepared), std::move(decoder), std::move(stream),
            thdrs, http_req.trace.traceparent, resp_id, now_ts, decision, est_kv_bytes,
            warming_key);

        DeliveryEvent ev;
        ev.kind    = DeliveryEvent::Kind::StartSession;
        ev.req_seq = rseq;
        ev.sess    = std::move(sess);
        push_event(std::move(ev));
    }
};

RouterRuntime::RouterRuntime(RouterServerConfig config,
                             std::unique_ptr<frontend::TextFrontend> frontend)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(frontend))) {}

RouterRuntime::~RouterRuntime() { stop(); }

void RouterRuntime::start() {
    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->delivery_thread = std::thread([this]() { impl_->delivery_loop(); });
    impl_->http->start();
}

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
    if (impl_->discovery) {
        impl_->discovery->set_on_change(nullptr);
        impl_->discovery.reset();
    }
    if (impl_->http) impl_->http->stop();
    impl_->frontend_pool.shutdown();

    impl_->stop_flag.store(true, std::memory_order_release);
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
        if (p && p->pool) p->pool->close_all();
    }
    impl_->delivery_cv.notify_all();
    if (impl_->delivery_thread.joinable()) impl_->delivery_thread.join();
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

void RouterRuntime::attach_discovery(std::shared_ptr<router::DiscoveryProvider> provider) {
    if (!provider) return;
    impl_->discovery = provider;
    impl_->reconcile_discovery(provider->list_endpoints());
    provider->set_on_change([this](std::vector<router::DiscoveredEndpoint> eps) {
        if (!impl_->stop_flag.load(std::memory_order_acquire)) {
            impl_->reconcile_discovery(eps);
        }
    });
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
