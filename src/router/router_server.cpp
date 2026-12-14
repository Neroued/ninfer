#include "ninfer/serve/router_server.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/error.h"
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

protocol::TokenLogprobEntry materialize_token_logprob(const frontend::TextFrontend& fe,
                                                      const model::TokenLogprob& src) {
    protocol::TokenLogprobEntry e{};
    const std::string raw = fe.decode_token_bytes(src.token_id);
    e.token               = protocol::sanitize_utf8_lossy(raw);
    e.logprob             = src.logprob;
    e.bytes.assign(raw.begin(), raw.end());
    e.top_logprobs.reserve(src.top_logprobs.size());
    for (const auto& [tid, lp] : src.top_logprobs) {
        protocol::TopLogprobEntry top{};
        const std::string traw = fe.decode_token_bytes(tid);
        top.token              = protocol::sanitize_utf8_lossy(traw);
        top.logprob            = lp;
        top.bytes.assign(traw.begin(), traw.end());
        e.top_logprobs.push_back(std::move(top));
    }
    return e;
}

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

struct PeerEpochKey {
    std::uint64_t instance_id = 0;
    std::uint64_t epoch       = 0;
    bool operator==(const PeerEpochKey&) const noexcept = default;
};

struct PeerEpochKeyHash {
    using is_avalanching = void;
    std::size_t operator()(const PeerEpochKey& k) const noexcept {
        return static_cast<std::size_t>((k.instance_id * 0x9E3779B97F4A7C15ULL) ^
                                        (k.epoch * 0xBF58476D1CE4E5B9ULL));
    }
};

struct LayoutPairKey {
    std::uint64_t decode_id    = 0;
    std::uint64_t decode_epoch = 0;
    std::uint64_t prefill_id   = 0;
    std::uint64_t prefill_epoch = 0;
    bool operator==(const LayoutPairKey&) const noexcept = default;
};

struct LayoutPairKeyHash {
    using is_avalanching = void;
    std::size_t operator()(const LayoutPairKey& k) const noexcept {
        std::uint64_t h = k.decode_id * 0x9E3779B97F4A7C15ULL;
        h ^= k.decode_epoch * 0xBF58476D1CE4E5B9ULL;
        h ^= k.prefill_id * 0x94D049BB133111EBULL;
        h ^= k.prefill_epoch * 0x517CC1B727220A95ULL;
        return static_cast<std::size_t>(h);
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
        std::atomic<std::uint32_t> replica_count{1};
        std::atomic<std::uint32_t> next_replica_rr{0};
        std::atomic<bool> hello_received{false};
        router::ReplicaTelemetry initial_telemetry;
        Hash128 kv_abi_fingerprint{};
        mutable std::mutex layout_mu;
        Hash128 draft_abi_hash{};
        std::vector<std::byte> pd_layout_blob{};
        std::unique_ptr<net::MuxPool> pool;
    };

    static std::uint64_t peer_numeric_id(const WorkerPeer& p) noexcept {
        return p.hello_received.load(std::memory_order_acquire)
                   ? p.numeric_instance_id.load(std::memory_order_acquire)
                   : static_cast<std::uint64_t>(p.slot_id + 1);
    }

    static std::uint64_t peer_epoch(const WorkerPeer& p) noexcept {
        return p.hello_received.load(std::memory_order_acquire)
                   ? p.incarnation_epoch.load(std::memory_order_acquire)
                   : p.ep.incarnation_epoch;
    }

    struct ConfiguredWorker {
        router::DiscoveredEndpoint ep;
        router::ReplicaTelemetry initial{};
        bool connected            = false;
        std::uint32_t backoff_ms  = 500;
        std::uint64_t next_try_ns = 0;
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
        model::SamplingConfig sampling;
        bool count_only = false;
        std::uint32_t vocab_size = 0;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        std::shared_ptr<net::ResponseStream> stream;
        std::vector<net::HttpHeader> thdrs;
        std::string traceparent;

        std::string resp_id;
        std::int64_t created_ts = 0;
        protocol::SseStreamEmitter emitter;

        router::RouteDecision decision;
        std::uint32_t prompt_tok_n = 0;
        std::uint32_t block_tokens = 64;
        std::size_t est_kv_bytes   = 0;
        std::size_t import_bytes   = 0;
        std::optional<Hash128> warming_key{};
        std::vector<Hash128> prefix_keys{};
        std::vector<Hash128> mm_hashes{};
        std::vector<std::uint32_t> excluded_prefill_slots{};
        std::vector<std::uint32_t> excluded_decode_slots{};
        std::uint32_t prefill_retries        = 0;
        std::uint32_t decode_retries         = 0;
        PeerEpochKey bound_decode_peer{};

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
        std::shared_ptr<frontend::TextFrontend> fe;
        std::vector<protocol::TokenLogprobEntry> token_logprobs;
        std::vector<protocol::TokenLogprobEntry> pending_stream_logprobs;

        RoutedRequestSession(std::uint64_t seq, protocol::CanonicalRequest req,
                             frontend::PreparedPrompt pp,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             std::shared_ptr<frontend::TextFrontend> frontend_ref,
                             std::shared_ptr<net::ResponseStream> st,
                             std::vector<net::HttpHeader> hdrs, std::string tp, std::string rid,
                             std::int64_t ts, router::RouteDecision rdec, std::uint32_t btoks,
                             std::size_t kv_b, std::optional<Hash128> wk,
                             std::vector<Hash128> pkeys, std::vector<Hash128> mmh)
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
              block_tokens(btoks),
              est_kv_bytes(kv_b),
              warming_key(wk),
              prefix_keys(std::move(pkeys)),
              mm_hashes(std::move(mmh)),
              fe(std::move(frontend_ref)) {}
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
        bool was_present = false;
    };

    RouterServerConfig config;
    std::shared_ptr<frontend::TextFrontend> frontend;
    std::string frontend_family;
    bool frontend_bootstrapped = false;
    std::atomic<bool> frontend_ready{true};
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

    struct ModelDefaults {
        ModelSamplingDefaults sampling;
        std::uint32_t vocab_size;
    };

    FlatMap<std::string, ModelDefaults> learned_defaults;

    mutable std::mutex peers_mu;
    FlatMap<std::string, std::shared_ptr<WorkerPeer>> peers;
    FlatMap<std::string, ConfiguredWorker> configured_workers;
    std::shared_ptr<router::DiscoveryProvider> discovery;
    std::mutex reconnect_mu;
    std::condition_variable reconnect_cv;
    std::thread reconnect_thread;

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
    FlatMap<PeerEpochKey, std::vector<std::uint64_t>, PeerEpochKeyHash> peer_active_leases;
    std::unordered_set<LayoutPairKey, LayoutPairKeyHash> confirmed_layout_pairs;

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
          frontend_ready(!config.require_frontend_bootstrap),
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
        if (it == peers.end() || !it->second->hello_received.load(std::memory_order_acquire))
            return nullptr;
        return it->second;
    }

    std::shared_ptr<WorkerPeer> find_peer_by_numeric(std::uint64_t num_id,
                                                     std::uint64_t epoch) const {
        std::lock_guard lk(peers_mu);
        std::shared_ptr<WorkerPeer> fallback;
        for (const auto& [id, p] : peers) {
            (void)id;
            if (!p) continue;
            if (peer_numeric_id(*p) == num_id) {
                if (epoch == 0 || peer_epoch(*p) == epoch) return p;
                fallback = p;
            }
        }
        return fallback;
    }

    void track_peer_lease(PeerEpochKey dkey, std::uint64_t lease_id) {
        if (dkey.instance_id == 0 || lease_id == 0) return;
        auto& vec = peer_active_leases[dkey];
        if (std::find(vec.begin(), vec.end(), lease_id) == vec.end()) {
            vec.push_back(lease_id);
        }
    }

    void untrack_peer_lease(PeerEpochKey dkey, std::uint64_t lease_id) {
        if (dkey.instance_id == 0 || lease_id == 0) return;
        auto it = peer_active_leases.find(dkey);
        if (it == peer_active_leases.end()) return;
        std::erase(it->second, lease_id);
        if (it->second.empty()) peer_active_leases.erase(it);
    }

    // ---------- Worker Control-Plane (MuxClient I/O thread -> lock-free / delivery_queue) ----------

    void on_worker_frame_io(const std::shared_ptr<WorkerPeer>& peer, std::uint64_t session_id,
                            net::MuxFrame frame) {
        // Control-plane metadata frames handled immediately without touching HTTP sockets!
        if (frame.header.tag == net::MuxTag::Hello) {
            try {
                const auto h = serve::decode_mux_hello(frame.payload);
                {
                    std::lock_guard lk(meta_mu);
                    const auto& model_id = h.model_id.empty() ? peer->ep.model_id : h.model_id;
                    auto [it, inserted]  = learned_defaults.try_emplace(
                        model_id, ModelDefaults{h.sampling_defaults, h.vocab_size});
                    if (!inserted && (it->second.sampling != h.sampling_defaults ||
                                      it->second.vocab_size != h.vocab_size)) {
                        peer->hello_received.store(false, std::memory_order_release);
                        auto rejected    = peer->initial_telemetry;
                        rejected.healthy = false;
                        replica_router.update_telemetry(peer->ep.instance_id, rejected);
                        mux_errors.fetch_add(1, std::memory_order_relaxed);
                        ninfer::log::warn("router",
                                          "inconsistent sampling defaults or vocabulary for " +
                                              model_id + " from " + peer->ep.instance_id);
                        return;
                    }
                }
                peer->numeric_instance_id.store(h.numeric_instance_id, std::memory_order_release);
                peer->incarnation_epoch.store(h.incarnation_epoch, std::memory_order_release);
                if (h.block_tokens > 0) {
                    peer->block_tokens.store(h.block_tokens, std::memory_order_release);
                }
                if (h.max_context_tokens > 0) {
                    peer->max_context_tokens.store(h.max_context_tokens, std::memory_order_release);
                }
                peer->replica_count.store(std::max<std::uint32_t>(1U, h.replica_count),
                                          std::memory_order_release);
                {
                    std::lock_guard lk(peer->layout_mu);
                    peer->draft_abi_hash = h.draft_abi_hash;
                    peer->pd_layout_blob = h.pd_layout_blob;
                }
                replica_router.update_endpoint_metadata(peer->ep.instance_id, h.kv_abi_fingerprint,
                                                        h.locality, h.coupled_ep_domain_id);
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
                if (!peer->hello_received.exchange(true, std::memory_order_acq_rel)) {
                    replica_router.update_telemetry(peer->ep.instance_id, peer->initial_telemetry);
                }
                if (need_tok_boot) {
                    try {
                        const auto proto =
                            frontend_family == "qwen"
                                ? frontend::detect_qwen_chat_protocol(h.tokenizer_config_json)
                                : frontend::QwenChatProtocol::Legacy;
                        text::TokenizerResources tres{};
                        tres.tokenizer_json        = h.tokenizer_json;
                        tres.tokenizer_config_json = h.tokenizer_config_json;
                        tres.visible_added_tokens  = frontend::qwen_visible_added_tokens(proto);
                        auto tok = std::make_shared<text::Tokenizer>(tres);
                        frontend::TextFrontendConfig fcfg{};
                        fcfg.model_id             = !h.model_id.empty() ? h.model_id : config.model_id;
                        fcfg.tokenizer            = std::move(tok);
                        fcfg.tokenizer_config_json = h.tokenizer_config_json;
                        fcfg.chat_template_source  = h.chat_template_jinja;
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
                            frontend_ready.store(true, std::memory_order_release);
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
        if (!peer->hello_received.load(std::memory_order_acquire)) return;
        if (frame.header.tag == net::MuxTag::TelemetryDelta) {
            try {
                const auto td = serve::decode_mux_telemetry(frame.payload);
                replica_router.update_telemetry(peer->ep.instance_id, td.telemetry);
            } catch (...) {}
            return;
        }
        if (frame.header.tag == net::MuxTag::PrefixDelta ||
            frame.header.tag == net::MuxTag::PrefixSnapshot) {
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
        if (frame.header.tag == net::MuxTag::PdConnectReq) {
            try {
                const auto creq = serve::decode_mux_pd_connect_req(frame.payload);
                auto ppeer = find_peer_by_numeric(creq.prefill_instance_id, creq.prefill_epoch);
                bool forwarded = false;
                if (ppeer && ppeer->pool) {
                    if (auto psess = ppeer->pool->pick_session()) {
                        forwarded = psess->send_frame(0U, net::MuxTag::PdConnectReq, frame.payload);
                    }
                }
                if (!forwarded && peer && peer->pool) {
                    serve::MuxPdConnectResp err_resp{};
                    err_resp.connect_req_id      = creq.connect_req_id;
                    err_resp.prefill_instance_id = creq.prefill_instance_id;
                    err_resp.prefill_epoch       = creq.prefill_epoch;
                    err_resp.decode_instance_id  = creq.decode_instance_id;
                    err_resp.decode_epoch        = creq.decode_epoch;
                    err_resp.ok                  = false;
                    err_resp.error               = "prefill peer unavailable for PD connect";
                    if (auto dsess = peer->pool->pick_session()) {
                        (void)dsess->send_frame(0U, net::MuxTag::PdConnectResp,
                                                serve::encode_mux_pd_connect_resp(err_resp));
                    }
                }
            } catch (...) {}
            return;
        }
        if (frame.header.tag == net::MuxTag::PdConnectResp) {
            try {
                const auto cresp = serve::decode_mux_pd_connect_resp(frame.payload);
                auto dpeer = find_peer_by_numeric(cresp.decode_instance_id, cresp.decode_epoch);
                if (dpeer && dpeer->pool) {
                    if (auto dsess = dpeer->pool->pick_session()) {
                        (void)dsess->send_frame(0U, net::MuxTag::PdConnectResp, frame.payload);
                    }
                }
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
        bool was_present = false;
        if (!stop_flag.load(std::memory_order_acquire)) {
            {
                std::lock_guard lk(peers_mu);
                const auto it = peers.find(dead_peer->ep.instance_id);
                if (it != peers.end() && it->second == dead_peer) {
                    peers.erase(it);
                    was_present = true;
                }
                if (was_present) {
                    if (auto cit = configured_workers.find(dead_peer->ep.instance_id);
                        cit != configured_workers.end()) {
                        cit->second.connected  = false;
                        cit->second.backoff_ms = std::max<std::uint32_t>(100U, config.reconnect_base_ms);
                        cit->second.next_try_ns =
                            steady_now_ns() +
                            static_cast<std::uint64_t>(cit->second.backoff_ms) * 1'000'000ULL;
                    }
                }
            }
            if (was_present) {
                mux_errors.fetch_add(1, std::memory_order_relaxed);
                (void)replica_router.remove_instance(dead_peer->ep.instance_id);
                reconnect_cv.notify_one();
            }
        }

        DeliveryEvent ev;
        ev.kind        = DeliveryEvent::Kind::WorkerDead;
        ev.peer        = dead_peer;
        ev.reason      = std::move(reason);
        ev.was_present = was_present;
        push_event(std::move(ev));
    }

    void connect_worker_now(const router::DiscoveredEndpoint& ep,
                            const router::ReplicaTelemetry& initial) {
        // A new endpoint cannot be selected, even by in-flight retries, before
        // its model contract has been checked.
        auto pending             = initial;
        pending.healthy          = false;
        const std::uint32_t slot = replica_router.register_instance(ep, pending);

        net::MuxSessionConfig mcfg;
        mcfg.heartbeat_interval_ms = config.mux_heartbeat_interval_ms;
        mcfg.heartbeat_timeout_ms  = config.mux_heartbeat_timeout_ms;

        auto peer     = std::make_shared<WorkerPeer>();
        peer->ep      = ep;
        peer->slot_id = slot;
        peer->initial_telemetry = initial;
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
            if (auto cit = configured_workers.find(ep.instance_id);
                cit != configured_workers.end()) {
                cit->second.connected  = true;
                cit->second.backoff_ms = std::max<std::uint32_t>(100U, config.reconnect_base_ms);
            }
        }
        if (old_peer && old_peer->pool) old_peer->pool->close_all();
    }

    void register_worker(router::DiscoveredEndpoint ep, router::ReplicaTelemetry initial) {
        {
            std::lock_guard lk(peers_mu);
            configured_workers[ep.instance_id] = ConfiguredWorker{
                ep, initial, false, std::max<std::uint32_t>(100U, config.reconnect_base_ms), 0ULL};
        }
        connect_worker_now(ep, initial);
    }

    bool remove_worker(std::string_view instance_id) {
        std::shared_ptr<WorkerPeer> peer;
        bool removed_cfg = false;
        {
            std::lock_guard lk(peers_mu);
            const std::string key(instance_id);
            removed_cfg = (configured_workers.erase(key) > 0);
            const auto it = peers.find(key);
            if (it != peers.end()) {
                peer = std::move(it->second);
                peers.erase(it);
            }
        }
        if (peer) {
            if (peer->pool) peer->pool->close_all();
            DeliveryEvent ev;
            ev.kind        = DeliveryEvent::Kind::WorkerDead;
            ev.peer        = peer;
            ev.reason      = "worker removed";
            ev.was_present = true;
            push_event(std::move(ev));
        }
        const bool removed_rr = replica_router.remove_instance(instance_id);
        return peer != nullptr || removed_cfg || removed_rr;
    }

    void reconcile_discovery(const std::vector<router::DiscoveredEndpoint>& eps) {
        std::unordered_set<std::string> target_ids;
        target_ids.reserve(eps.size());
        for (const auto& ep : eps) target_ids.insert(ep.instance_id);

        std::vector<std::string> to_remove;
        std::vector<router::DiscoveredEndpoint> to_add;
        {
            std::lock_guard lk(peers_mu);
            for (const auto& [id, cw] : configured_workers) {
                (void)cw;
                if (target_ids.find(id) == target_ids.end()) to_remove.push_back(id);
            }
            for (const auto& [id, p] : peers) {
                (void)p;
                if (target_ids.find(id) == target_ids.end() &&
                    std::find(to_remove.begin(), to_remove.end(), id) == to_remove.end()) {
                    to_remove.push_back(id);
                }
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
                {
                    std::lock_guard lk(peers_mu);
                    if (auto cit = configured_workers.find(ep.instance_id);
                        cit != configured_workers.end()) {
                        cit->second.connected  = false;
                        cit->second.backoff_ms = std::max<std::uint32_t>(100U, config.reconnect_base_ms);
                        cit->second.next_try_ns =
                            steady_now_ns() +
                            static_cast<std::uint64_t>(cit->second.backoff_ms) * 1'000'000ULL;
                    }
                }
                reconnect_cv.notify_one();
                ninfer::log::warn("router",
                                  "discovery failed to connect worker " + ep.instance_id +
                                      " (will auto-retry): " + ex.what());
            }
        }
    }

    void reconnect_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            {
                std::unique_lock lk(reconnect_mu);
                reconnect_cv.wait_for(lk, std::chrono::milliseconds(200), [this]() {
                    return stop_flag.load(std::memory_order_acquire);
                });
            }
            if (stop_flag.load(std::memory_order_acquire)) break;

            const std::uint64_t now_ns = steady_now_ns();
            std::vector<ConfiguredWorker> due;
            {
                std::lock_guard lk(peers_mu);
                for (auto& [id, cw] : configured_workers) {
                    (void)id;
                    if (!cw.connected && now_ns >= cw.next_try_ns) {
                        due.push_back(cw);
                    }
                }
            }
            for (const auto& cw : due) {
                if (stop_flag.load(std::memory_order_acquire)) break;
                // Re-check still configured and disconnected before connecting.
                {
                    std::lock_guard lk(peers_mu);
                    const auto it = configured_workers.find(cw.ep.instance_id);
                    if (it == configured_workers.end() || it->second.connected) continue;
                }
                try {
                    connect_worker_now(cw.ep, cw.initial);
                    ninfer::log::info("router",
                                      "auto-reconnected worker " + cw.ep.instance_id + " (" +
                                          cw.ep.host + ":" + std::to_string(cw.ep.port) + ")");
                } catch (...) {
                    std::lock_guard lk(peers_mu);
                    if (auto it = configured_workers.find(cw.ep.instance_id);
                        it != configured_workers.end() && !it->second.connected) {
                        const std::uint32_t max_b =
                            std::max<std::uint32_t>(config.reconnect_base_ms, config.reconnect_max_ms);
                        const std::uint32_t next_b =
                            std::min<std::uint32_t>(max_b, std::max<std::uint32_t>(100U, it->second.backoff_ms * 2U));
                        it->second.backoff_ms = next_b;
                        it->second.next_try_ns =
                            steady_now_ns() + static_cast<std::uint64_t>(next_b) * 1'000'000ULL;
                    }
                }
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
                untrack_peer_lease(s.bound_decode_peer, s.manifest.export_lease_id);
                s.bound_decode_peer = {};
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
                             std::span<const TokenId> toks,
                             std::span<const model::TokenLogprob> logprobs,
                             std::uint64_t now_ns) {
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
        if (s->creq.sampling.return_logprobs && !logprobs.empty() && s->fe) {
            for (const auto& tlp : logprobs) {
                auto entry = materialize_token_logprob(*s->fe, tlp);
                if (s->creq.stream) {
                    s->pending_stream_logprobs.push_back(std::move(entry));
                } else {
                    s->token_logprobs.push_back(std::move(entry));
                }
            }
        }
        if (s->creq.stream && !s->stream->is_cancelled()) {
            if (!s->headers_written) {
                s->headers_written = true;
                s->stream->write_headers(200, "text/event-stream", s->thdrs);
                std::string start_buf;
                s->emitter.emit_start(start_buf, s->prompt_tok_n);
                enqueue_sse(s, std::move(start_buf));
            }
            if (!s->pending_stream_logprobs.empty() && !deltas.empty()) {
                deltas.back().logprobs = std::move(s->pending_stream_logprobs);
                s->pending_stream_logprobs.clear();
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

    router::RouteRequest make_route_request(const RoutedRequestSession& s,
                                            std::optional<std::uint32_t> fixed_prefill) const {
        router::RouteRequest rreq;
        rreq.model_id               = s.creq.model;
        rreq.prompt_tokens          = s.prompt_tok_n;
        rreq.block_tokens           = s.block_tokens;
        rreq.estimated_kv_bytes     = s.est_kv_bytes;
        rreq.prefix_keys            = s.prefix_keys;
        rreq.media_hashes           = s.mm_hashes;
        rreq.fixed_prefill_slot     = fixed_prefill;
        rreq.excluded_prefill_slots = s.excluded_prefill_slots;
        rreq.excluded_decode_slots  = s.excluded_decode_slots;
        return rreq;
    }

    // Only the worker doing prefill receives raw media and unexpanded byte positions.
    template <class Request>
    static void copy_prompt_metadata(Request& req, const frontend::PreparedPrompt& prompt) {
        if (!prompt.has_multimodal()) {
            req.semantic_boundaries.reserve(prompt.semantic_boundaries.size());
            for (const auto& sb : prompt.semantic_boundaries) {
                req.semantic_boundaries.push_back({sb.token_offset, sb.is_system_or_tools_end});
            }
            req.rewrite_recovery_frontier = prompt.rewrite_recovery_frontier;
            return;
        }
        req.media_refs      = prompt.media_refs;
        req.rendered_prompt = prompt.rendered_prompt;
        req.literal_spans   = prompt.literal_spans;
        req.segment_boundaries.assign(prompt.segment_boundaries.begin(),
                                      prompt.segment_boundaries.end());
        req.semantic_byte_boundaries.assign(prompt.semantic_byte_boundaries.begin(),
                                            prompt.semantic_byte_boundaries.end());
        req.semantic_boundary_roles         = prompt.semantic_boundary_roles;
        req.rewrite_recovery_boundary_index = prompt.rewrite_recovery_boundary_index;
        req.media_placeholders.reserve(prompt.media_placeholders.size());
        for (const auto& mp : prompt.media_placeholders) {
            req.media_placeholders.push_back(
                {mp.byte_begin, mp.byte_end, mp.media_index, mp.is_video});
        }
    }

    void begin_decode_phase(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns,
                            bool late_bind = false) {
        const bool is_pd = (s->decision.mode == router::RouteMode::DisaggregatedPd);

        // Stage 5 Phase-2 Late-Bind: re-evaluate freshest RCU snapshot for D after Prefill completes!
        if (is_pd && late_bind) {
            const auto lb = replica_router.route(make_route_request(*s, s->decision.prefill_slot));
            if (lb.mode == router::RouteMode::DisaggregatedPd) {
                s->decision.decode_slot        = lb.decode_slot;
                s->decision.decode_instance_id = lb.decode_instance_id;
            } else {
                // Keep previous candidate only if not excluded.
                if (std::find(s->excluded_decode_slots.begin(), s->excluded_decode_slots.end(),
                              s->decision.decode_slot) != s->excluded_decode_slots.end()) {
                    fail_session(s, 503, "overloaded",
                                 lb.reject_reason.empty() ? "no healthy decode worker available"
                                                          : lb.reject_reason,
                                 false, true);
                    return;
                }
            }
        }

        s->decode_peer = find_peer(s->decision.decode_instance_id);
        auto dsess     = (s->decode_peer && s->decode_peer->pool)
                             ? s->decode_peer->pool->pick_session()
                             : nullptr;
        if (!dsess) {
            const auto alt = replica_router.route(
                make_route_request(*s, is_pd ? std::optional<std::uint32_t>(s->decision.prefill_slot)
                                             : std::nullopt));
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

        const PeerEpochKey dkey{peer_numeric_id(*s->decode_peer), peer_epoch(*s->decode_peer)};
        if (is_pd && s->manifest.export_lease_id != 0) {
            // 0-RTT async 24B BindLeasePeer so Prefill knows exact reader PeerId for quarantine!
            if (s->prefill_peer && s->prefill_peer->pool) {
                if (auto psess = s->prefill_peer->pool->pick_session()) {
                    (void)psess->send_frame(
                        0U, net::MuxTag::BindLeasePeer,
                        serve::encode_mux_bind_lease_peer(serve::MuxBindLeasePeer{
                            s->manifest.export_lease_id, dkey.instance_id, dkey.epoch}));
                }
            }
            s->bound_decode_peer = dkey;
            track_peer_lease(dkey, s->manifest.export_lease_id);
        }

        s->import_bytes = is_pd ? s->est_kv_bytes : 0;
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
        const bool expanded      = is_pd && !s->manifest.expanded_prompt_tokens.empty();
        dreq.prompt_tokens = expanded ? s->manifest.expanded_prompt_tokens : s->prepared.token_ids;
        dreq.max_output_tokens   = s->creq.sampling.max_tokens.value_or(0U);
        dreq.first_token         = s->manifest.first_token;
        dreq.traceparent         = s->traceparent;
        dreq.is_unified_direct   = !is_pd;
        dreq.sampling            = s->sampling;
        dreq.count_only          = s->count_only;
        dreq.constraint          = s->prepared.constraint;
        dreq.mm_tags             = expanded ? s->manifest.mm_tags : s->prepared.mm_tags;
        dreq.reasoning_close = s->prepared.reasoning_close;
        dreq.continuation    = s->prepared.continuation;
        dreq.chat_protocol   = s->prepared.chat_protocol;
        dreq.tool_contract   = s->prepared.tool_contract;
        if (is_pd) {
            dreq.semantic_boundaries = s->manifest.semantic_boundaries;
            dreq.rewrite_recovery_frontier = s->manifest.rewrite_recovery_frontier;
        } else {
            copy_prompt_metadata(dreq, s->prepared);
        }
        dreq.exported_node_ids = s->manifest.exported_node_ids;
        if (is_pd) {
            dreq.context_manifest_blob = s->manifest.context_manifest_blob;
            dreq.mrope                 = s->manifest.mrope;
            dreq.first_token_logprob   = s->manifest.first_token_logprob;
            dreq.has_draft_context     = s->manifest.has_draft_context;
            // Push opaque PdInstanceLayout until (D, P) pair is confirmed by Imported!
            const LayoutPairKey lpkey{dkey.instance_id, dkey.epoch,
                                      s->manifest.prefill_instance_id, s->manifest.prefill_epoch};
            if (s->prefill_peer && confirmed_layout_pairs.find(lpkey) == confirmed_layout_pairs.end()) {
                std::lock_guard lk(s->prefill_peer->layout_mu);
                dreq.prefill_layout_blob = s->prefill_peer->pd_layout_blob;
            }
        }
        if (const std::uint32_t rcnt = s->decode_peer->replica_count.load(std::memory_order_acquire);
            rcnt > 1U) {
            dreq.target_replica_id =
                s->decode_peer->next_replica_rr.fetch_add(1U, std::memory_order_relaxed) % rcnt;
        }

        const auto tag = is_pd ? net::MuxTag::DecodeImportRequest : net::MuxTag::UnifiedRequest;
        if (!dsess->send_frame(dsid, tag, serve::encode_mux_decode_req(dreq))) {
            stream_to_req.erase(SessionStreamKey{mux_sid, dsid});
            s->active_mux_sess.reset();
            s->active_mux_sess_id = 0;
            s->active_stream_id   = 0;
            if (s->import_outstanding) {
                replica_router.finish_decode_import(s->decision.decode_slot, s->import_bytes);
                s->import_outstanding = false;
            }
            if (s->decode_reserved) {
                replica_router.release_decode(s->decision.decode_slot, s->est_kv_bytes);
                s->decode_reserved = false;
            }
            if (is_pd && s->manifest.export_lease_id != 0) {
                untrack_peer_lease(s->bound_decode_peer, s->manifest.export_lease_id);
                s->bound_decode_peer = {};
            }
            if (is_pd && s->decode_retries < 2U) {
                s->excluded_decode_slots.push_back(s->decision.decode_slot);
                ++s->decode_retries;
                begin_decode_phase(s, now_ns, /*late_bind=*/true);
                return;
            }
            fail_session(s, 502, "bad_gateway", "decode send failed", false, true);
        }
    }

    void dispatch_phase1(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (s->decision.mode == router::RouteMode::DirectUnified) {
            begin_decode_phase(s, now_ns, /*late_bind=*/false);
            return;
        }

        // Stage 5 Disaggregated PD Phase 1: send PrefillRequest (late-bind D in Phase 2!).
        s->prefill_peer = find_peer(s->decision.prefill_instance_id);
        s->decode_peer  = find_peer(s->decision.decode_instance_id);
        auto psess      = (s->prefill_peer && s->prefill_peer->pool)
                              ? s->prefill_peer->pool->pick_session()
                              : nullptr;
        if (!psess) {
            if (try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt)) return;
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
        s->last_activity_ns         = now_ns;
        stream_to_req[SessionStreamKey{mux_sid, psid}] = s->req_seq;

        serve::MuxPrefillRequest preq;
        preq.tokens            = s->prepared.token_ids;
        preq.namespace_id      = s->prepared.namespace_id;
        preq.max_output_tokens = 1;
        preq.traceparent       = s->traceparent;
        preq.sampling          = s->sampling;
        preq.count_only        = s->count_only;
        preq.constraint        = s->prepared.constraint;
        preq.mm_tags           = s->prepared.mm_tags;
        preq.reasoning_close   = s->prepared.reasoning_close;
        preq.continuation      = s->prepared.continuation;
        preq.chat_protocol     = s->prepared.chat_protocol;
        preq.tool_contract     = s->prepared.tool_contract;
        copy_prompt_metadata(preq, s->prepared);
        // Leave decode_instance_id = 0 for true Phase-2 Late-Bind (bound via BindLeasePeer).
        preq.decode_instance_id = 0;
        preq.decode_epoch       = 0;
        if (const std::uint32_t rcnt = s->prefill_peer->replica_count.load(std::memory_order_acquire);
            rcnt > 1U) {
            preq.target_replica_id =
                s->prefill_peer->next_replica_rr.fetch_add(1U, std::memory_order_relaxed) % rcnt;
        }

        if (!psess->send_frame(psid, net::MuxTag::PrefillRequest,
                               serve::encode_mux_prefill_req(preq))) {
            stream_to_req.erase(SessionStreamKey{mux_sid, psid});
            s->active_mux_sess.reset();
            s->active_mux_sess_id = 0;
            s->active_stream_id   = 0;
            if (s->prefill_reserved) {
                replica_router.release_prefill(s->decision.prefill_slot, s->prompt_tok_n,
                                               s->warming_key);
                s->prefill_reserved = false;
            }
            if (try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt)) return;
            fail_session(s, 502, "bad_gateway", "prefill send failed", false);
        }
    }

    bool try_retry_phase1(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns,
                          std::optional<std::uint32_t> exclude_p,
                          std::optional<std::uint32_t> exclude_d) {
        if (s->saw_first_token || s->headers_written || s->stream->is_cancelled() ||
            s->prefill_retries >= 2U) {
            return false;
        }
        if (exclude_p.has_value()) s->excluded_prefill_slots.push_back(*exclude_p);
        if (exclude_d.has_value()) s->excluded_decode_slots.push_back(*exclude_d);
        const auto next_dec = replica_router.route(make_route_request(*s, std::nullopt));
        if (next_dec.mode == router::RouteMode::Rejected) return false;
        ++s->prefill_retries;
        s->decision           = next_dec;
        s->manifest           = {};
        s->lease_reserved     = false;
        s->lease_released     = false;
        s->bound_decode_peer  = {};
        dispatch_phase1(s, now_ns);
        return true;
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

        dispatch_phase1(s, now_ns);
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
                s->active_mux_sess.reset();
                s->active_mux_sess_id = 0;
                s->active_stream_id   = 0;
                // Pre-output Decode 503 / import-busy failover: reuse SAME ExportLease with 0 P recompute!
                const bool retryable_d_reject =
                    (s->phase == RoutedRequestSession::Phase::WaitingImport) &&
                    !s->saw_first_token && !s->headers_written && s->decode_retries < 2U &&
                    (err.http_status == 503 || err.error_type == "decode_import_busy" ||
                     err.error_type == "overloaded");
                if (retryable_d_reject) {
                    if (s->import_outstanding) {
                        replica_router.finish_decode_import(s->decision.decode_slot, s->import_bytes);
                        s->import_outstanding = false;
                    }
                    if (s->decode_reserved) {
                        replica_router.release_decode(s->decision.decode_slot, s->est_kv_bytes);
                        s->decode_reserved = false;
                    }
                    untrack_peer_lease(s->bound_decode_peer, s->manifest.export_lease_id);
                    s->bound_decode_peer = {};
                    s->excluded_decode_slots.push_back(s->decision.decode_slot);
                    ++s->decode_retries;
                    begin_decode_phase(s, now_ns, /*late_bind=*/true);
                    return;
                }
                // Pre-output Prefill 5xx failover: retry on another healthy P worker!
                if (s->phase == RoutedRequestSession::Phase::WaitingPrefill &&
                    err.http_status >= 500 && !s->saw_first_token && !s->headers_written) {
                    if (s->prefill_reserved) {
                        replica_router.release_prefill(s->decision.prefill_slot, s->prompt_tok_n,
                                                       s->warming_key);
                        s->prefill_reserved = false;
                    }
                    if (try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt)) {
                        return;
                    }
                }
                fail_session(s, err.http_status, err.error_type, err.message, false, true);
            } catch (...) {
                fail_session(s, 502, "bad_gateway", "malformed upstream error", false);
            }
            return;
        }

        if (s->count_only && frame.header.tag != net::MuxTag::StreamEnd) {
            fail_session(s, 502, "protocol_error", "unexpected token count response", true);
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
            } catch (const std::exception& e) {
                fail_session(s, 502, "bad_gateway", e.what(), false);
                return;
            }
            // Until decode starts, the router can immediately release an invalid export.
            if (s->manifest.export_lease_id != 0) {
                replica_router.reserve_export_lease(s->decision.prefill_slot);
                s->lease_reserved = true;
            }
            if (!s->manifest.hit_eos && s->prepared.has_multimodal() &&
                s->manifest.expanded_prompt_tokens.empty()) {
                fail_session(s, 502, "protocol_error", "prefill omitted expanded media prompt",
                             false, true);
                return;
            }
            try {
                protocol::validate_prompt_tokens({}, s->vocab_size, s->manifest.first_token);
                if (s->manifest.cached_prompt_tokens > 0U) {
                    s->cached_prompt_tokens = s->manifest.cached_prompt_tokens;
                }
                if (!s->manifest.expanded_prompt_tokens.empty()) {
                    s->prompt_tok_n =
                        static_cast<std::uint32_t>(s->manifest.expanded_prompt_tokens.size());
                    s->est_kv_bytes =
                        std::max<std::size_t>(4096, static_cast<std::size_t>(s->prompt_tok_n) * 1024);
                }
            } catch (const RequestError& e) {
                fail_session(s, 400, "invalid_request_error", e.what(), false, true);
                return;
            }
            const bool done_on_prefill =
                s->manifest.hit_eos ||
                (s->manifest.first_token.has_value() && s->creq.sampling.max_tokens.has_value() &&
                 *s->creq.sampling.max_tokens <= 1U);
            if (done_on_prefill) {
                if (s->manifest.export_lease_id != 0) {
                    send_or_enqueue_lease_release(s->prefill_peer, s->manifest.export_lease_id);
                    replica_router.release_export_lease(s->decision.prefill_slot);
                    s->lease_reserved = false;
                    s->lease_released = true;
                }
                if (s->manifest.first_token.has_value() && !s->manifest.hit_eos) {
                    const TokenId ft = *s->manifest.first_token;
                    const std::span<const model::TokenLogprob> lp_span =
                        s->manifest.first_token_logprob.has_value()
                            ? std::span<const model::TokenLogprob>(&*s->manifest.first_token_logprob, 1)
                            : std::span<const model::TokenLogprob>{};
                    feed_decoded_tokens(s, std::span(&ft, 1), lp_span, now_ns);
                    if (s->phase == RoutedRequestSession::Phase::Done) return;
                }
                const std::string fr = s->manifest.hit_eos ? "stop" : "length";
                release_session_resources(*s, false);
                std::vector<protocol::CanonicalStreamDelta> tail;
                try {
                    tail = s->decoder->finish_for_response(!s->manifest.hit_eos);
                } catch (const std::exception& ex) {
                    fail_session(s, 500, "decode_error", ex.what(), false);
                    return;
                }
                if (s->decoder->tool_output_status() == frontend::ToolOutputStatus::Malformed) {
                    fail_session(s, 422, "model_output_error",
                                 "model emitted malformed tool call arguments", false);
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
                    if (!s->pending_stream_logprobs.empty()) {
                        if (!tail.empty()) {
                            tail.back().logprobs = std::move(s->pending_stream_logprobs);
                        } else {
                            protocol::CanonicalStreamDelta lp_tail{};
                            lp_tail.logprobs = std::move(s->pending_stream_logprobs);
                            tail.push_back(std::move(lp_tail));
                        }
                        s->pending_stream_logprobs.clear();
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
                comp.logprobs      = std::move(s->token_logprobs);
                comp.finish_reason = fr;
                comp.usage         = {s->prompt_tok_n, s->completion_toks,
                                      s->decoder->reasoning_tokens(), s->cached_prompt_tokens};
                protocol::store_response(response_store, s->creq, comp,
                                         s->emitter.response_output());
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
            begin_decode_phase(s, now_ns, /*late_bind=*/true);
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
            if (s->decode_peer && s->manifest.prefill_instance_id != 0) {
                confirmed_layout_pairs.insert(LayoutPairKey{
                    peer_numeric_id(*s->decode_peer), peer_epoch(*s->decode_peer),
                    s->manifest.prefill_instance_id, s->manifest.prefill_epoch});
            }
            if (s->manifest.export_lease_id != 0) {
                untrack_peer_lease(s->bound_decode_peer, s->manifest.export_lease_id);
                s->bound_decode_peer = {};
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
                const std::span<const model::TokenLogprob> lp_span =
                    s->manifest.first_token_logprob.has_value()
                        ? std::span<const model::TokenLogprob>(&*s->manifest.first_token_logprob, 1)
                        : std::span<const model::TokenLogprob>{};
                feed_decoded_tokens(s, std::span(&ft, 1), lp_span, now_ns);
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
                feed_decoded_tokens(s, tc.tokens, tc.token_logprobs, now_ns);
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
            if (s->count_only) {
                s->stream->send_response(net::HttpResponse{
                    200, "application/json", s->thdrs,
                    protocol::encode_input_count(s->creq.api, end_info.prompt_tokens)});
                complete_and_erase_session(s);
                return;
            }

            std::vector<protocol::CanonicalStreamDelta> tail;
            try {
                tail = s->decoder->finish_for_response(end_info.finish_reason == "length" ||
                                                       end_info.finish_reason == "cancelled");
            } catch (const std::exception& ex) {
                fail_session(s, 500, "decode_error", ex.what(), false);
                return;
            }
            if (s->decoder->tool_output_status() == frontend::ToolOutputStatus::Malformed) {
                fail_session(s, 422, "model_output_error",
                             "model emitted malformed tool call arguments", false);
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
                if (!s->pending_stream_logprobs.empty()) {
                    if (!tail.empty()) {
                        tail.back().logprobs = std::move(s->pending_stream_logprobs);
                    } else {
                        protocol::CanonicalStreamDelta lp_tail{};
                        lp_tail.logprobs = std::move(s->pending_stream_logprobs);
                        tail.push_back(std::move(lp_tail));
                    }
                    s->pending_stream_logprobs.clear();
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
            comp.logprobs      = std::move(s->token_logprobs);
            comp.finish_reason = s->decoder->stopped_by_stop_string()
                                     ? "stop"
                                     : (end_info.finish_reason.empty() ? "stop"
                                                                       : end_info.finish_reason);
            if (s->decoder->stopped_by_stop_string()) {
                comp.stop_sequence = s->decoder->matched_stop_string();
            }
            const std::uint32_t eff_cached =
                (s->decision.mode == router::RouteMode::DisaggregatedPd)
                    ? s->cached_prompt_tokens
                    : (end_info.cached_prompt_tokens > 0 ? end_info.cached_prompt_tokens
                                                         : s->cached_prompt_tokens);
            comp.usage = {end_info.prompt_tokens > 0 ? end_info.prompt_tokens : s->prompt_tok_n,
                          end_info.completion_tokens > 0 ? end_info.completion_tokens
                                                         : s->completion_toks,
                          s->decoder->reasoning_tokens(), eff_cached};

            protocol::store_response(response_store, s->creq, comp, s->emitter.response_output());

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
                        if (s->active_mux_sess_id != 0 && s->active_stream_id != 0) {
                            stream_to_req.erase(
                                SessionStreamKey{s->active_mux_sess_id, s->active_stream_id});
                            s->active_mux_sess_id = 0;
                            s->active_stream_id   = 0;
                        }
                        s->active_mux_sess.reset();
                        // Pre-output failover when a worker session drops mid-Prefill or mid-Import!
                        if (!s->saw_first_token && !s->headers_written) {
                            if (s->phase == RoutedRequestSession::Phase::WaitingPrefill) {
                                if (s->prefill_reserved) {
                                    replica_router.release_prefill(s->decision.prefill_slot,
                                                                   s->prompt_tok_n, s->warming_key);
                                    s->prefill_reserved = false;
                                }
                                if (try_retry_phase1(s, now_ns, s->decision.prefill_slot,
                                                     std::nullopt)) {
                                    continue;
                                }
                            } else if (s->phase == RoutedRequestSession::Phase::WaitingImport) {
                                // Keep lease_id in peer_active_leases so WorkerDead broadcasts
                                // DisconnectPeer quarantine; do NOT send normal ReleaseLease!
                                if (s->import_outstanding) {
                                    replica_router.finish_decode_import(s->decision.decode_slot,
                                                                        s->import_bytes);
                                    s->import_outstanding = false;
                                }
                                if (s->decode_reserved) {
                                    replica_router.release_decode(s->decision.decode_slot,
                                                                  s->est_kv_bytes);
                                    s->decode_reserved = false;
                                }
                                if (s->lease_reserved && !s->lease_released) {
                                    s->lease_released = true;
                                    replica_router.release_export_lease(s->decision.prefill_slot);
                                    s->lease_reserved = false;
                                }
                                if (try_retry_phase1(s, now_ns, std::nullopt,
                                                     s->decision.decode_slot)) {
                                    continue;
                                }
                            }
                        }
                        fail_session(s, 502, "bad_gateway",
                                     "upstream mux session closed: " + ev.reason, false);
                    }
                    break;
                }
                case DeliveryEvent::Kind::WorkerDead: {
                    std::erase_if(pending_lease_releases, [&](const PendingLeaseRelease& item) {
                        return !item.prefill_peer || item.prefill_peer == ev.peer;
                    });
                    const PeerEpochKey dead_key =
                        ev.peer ? PeerEpochKey{peer_numeric_id(*ev.peer), peer_epoch(*ev.peer)}
                                : PeerEpochKey{};
                    // Collect all active leases bound to dead_peer (even if WorkerSessionClosed ran first!).
                    std::vector<std::uint64_t> active_lease_ids;
                    if (const auto pit = peer_active_leases.find(dead_key);
                        pit != peer_active_leases.end()) {
                        active_lease_ids = std::move(pit->second);
                        peer_active_leases.erase(pit);
                    }
                    std::vector<std::shared_ptr<RoutedRequestSession>> affected;
                    for (const auto& [rseq, s] : active_sessions) {
                        (void)rseq;
                        if ((s->phase == RoutedRequestSession::Phase::WaitingPrefill &&
                             s->prefill_peer == ev.peer) ||
                            ((s->phase == RoutedRequestSession::Phase::WaitingImport ||
                              s->phase == RoutedRequestSession::Phase::StreamingDecode) &&
                             s->decode_peer == ev.peer)) {
                            if (s->decode_peer == ev.peer && s->manifest.export_lease_id != 0 &&
                                !s->lease_released &&
                                std::find(active_lease_ids.begin(), active_lease_ids.end(),
                                          s->manifest.export_lease_id) == active_lease_ids.end()) {
                                active_lease_ids.push_back(s->manifest.export_lease_id);
                            }
                            affected.push_back(s);
                        }
                    }
                    // Evict stale confirmed layout entries for dead_key.
                    if (dead_key.instance_id != 0) {
                        std::erase_if(confirmed_layout_pairs, [&](const LayoutPairKey& lk) {
                            return (lk.decode_id == dead_key.instance_id &&
                                    lk.decode_epoch == dead_key.epoch) ||
                                   (lk.prefill_id == dead_key.instance_id &&
                                    lk.prefill_epoch == dead_key.epoch);
                        });
                    }
                    // Broadcast DisconnectPeer(dead_key, active_lease_ids[]) to all surviving workers!
                    if (ev.was_present && ev.peer && !stop_flag.load(std::memory_order_acquire)) {
                        std::vector<std::shared_ptr<WorkerPeer>> survivors;
                        {
                            std::lock_guard lk(peers_mu);
                            for (const auto& [id, p] : peers) {
                                (void)id;
                                if (p) survivors.push_back(p);
                            }
                        }
                        const auto disc_wire = serve::encode_mux_disconnect(
                            serve::MuxDisconnectPeer{dead_key.instance_id, dead_key.epoch,
                                                     active_lease_ids});
                        for (auto& p : survivors) {
                            if (p->pool) {
                                if (auto ps = p->pool->pick_session()) {
                                    (void)ps->send_frame(0U, net::MuxTag::DisconnectPeer, disc_wire);
                                }
                            }
                        }
                    }
                    for (auto& s : affected) {
                        if (s->active_mux_sess_id != 0 && s->active_stream_id != 0) {
                            stream_to_req.erase(
                                SessionStreamKey{s->active_mux_sess_id, s->active_stream_id});
                            s->active_mux_sess_id = 0;
                            s->active_stream_id   = 0;
                        }
                        s->active_mux_sess.reset();
                        // Dead Decode peer was quarantined via DisconnectPeer; NEVER send normal ReleaseLease!
                        if (s->decode_peer == ev.peer && s->lease_reserved && !s->lease_released) {
                            s->lease_released = true;
                            replica_router.release_export_lease(s->decision.prefill_slot);
                            s->lease_reserved = false;
                        }
                        if (!s->saw_first_token && !s->headers_written) {
                            if (s->phase == RoutedRequestSession::Phase::WaitingPrefill) {
                                if (s->prefill_reserved) {
                                    replica_router.release_prefill(s->decision.prefill_slot,
                                                                   s->prompt_tok_n, s->warming_key);
                                    s->prefill_reserved = false;
                                }
                                if (try_retry_phase1(s, now_ns, s->decision.prefill_slot,
                                                     std::nullopt)) {
                                    continue;
                                }
                            } else if (s->phase == RoutedRequestSession::Phase::WaitingImport) {
                                if (s->import_outstanding) {
                                    replica_router.finish_decode_import(s->decision.decode_slot,
                                                                        s->import_bytes);
                                    s->import_outstanding = false;
                                }
                                if (s->decode_reserved) {
                                    replica_router.release_decode(s->decision.decode_slot,
                                                                  s->est_kv_bytes);
                                    s->decode_reserved = false;
                                }
                                if (try_retry_phase1(s, now_ns, std::nullopt,
                                                     s->decision.decode_slot)) {
                                    continue;
                                }
                            }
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

            // Sweep phase-specific timeouts (Prefill / Import / Inter-Token) and slow-client write timeout.
            const std::uint64_t prefill_to_ns =
                static_cast<std::uint64_t>(config.upstream_timeout_ms > 0
                                               ? config.upstream_timeout_ms
                                               : config.prefill_timeout_ms) *
                1'000'000ULL;
            const std::uint64_t import_to_ns =
                static_cast<std::uint64_t>(config.upstream_timeout_ms > 0
                                               ? config.upstream_timeout_ms
                                               : config.import_timeout_ms) *
                1'000'000ULL;
            const std::uint64_t idle_ms =
                config.inter_token_timeout_ms > 0
                    ? config.inter_token_timeout_ms
                    : (config.upstream_timeout_ms > 0 ? config.upstream_timeout_ms : 30000U);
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
                std::uint64_t limit_ns = prefill_to_ns;
                if (s->phase == RoutedRequestSession::Phase::WaitingImport) {
                    limit_ns = import_to_ns;
                } else if (s->phase == RoutedRequestSession::Phase::StreamingDecode &&
                           s->saw_first_token) {
                    limit_ns = idle_to_ns;
                }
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
        if (!frontend_ready.load(std::memory_order_acquire)) return false;
        // A conflicting handshake keeps the configured pool unready until removed.
        {
            std::lock_guard lk(peers_mu);
            for (const auto& [_, peer] : peers) {
                if (!peer->hello_received.load(std::memory_order_acquire)) return false;
            }
        }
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
        if (req.method == "GET" && req.path == "/stats") {
            const auto rsnap = replica_router.snapshot();
            const std::uint64_t req_tot = requests_total.load(std::memory_order_relaxed);
            const std::uint64_t req_act = requests_active.load(std::memory_order_relaxed);
            const std::uint64_t req_cmp = req_tot >= req_act ? (req_tot - req_act) : 0ULL;
            std::string out;
            out.reserve(512 + rsnap->replicas.size() * 192);
            json::Writer w(out);
            w.begin_obj();
            w.key("schema_version");
            w.val_u64(2);
            w.key("instance");
            w.begin_obj();
            w.key("model");
            w.val_str(config.model_id);
            w.key("ha_role");
            w.val_str(ha_role.load(std::memory_order_acquire) == RouterHaRole::Active ? "active"
                                                                                      : "standby");
            w.key("ready");
            w.val_bool(is_ready());
            w.key("draining");
            w.val_bool(draining.load(std::memory_order_acquire));
            w.end_obj();
            w.key("requests");
            w.begin_obj();
            w.key("total");
            w.val_u64(req_tot);
            w.key("active");
            w.val_u64(req_act);
            w.key("completed");
            w.val_u64(req_cmp);
            w.key("mux_errors");
            w.val_u64(mux_errors.load(std::memory_order_relaxed));
            w.end_obj();
            w.key("workers");
            w.begin_arr();
            for (const auto& r : rsnap->replicas) {
                w.begin_obj();
                w.key("instance_id");
                w.val_str(r.endpoint.instance_id);
                w.key("role");
                w.val_str(r.endpoint.role == ServingRole::PrefillOnly
                              ? "prefill"
                              : (r.endpoint.role == ServingRole::DecodeOnly ? "decode"
                                                                            : "unified"));
                w.key("healthy");
                w.val_bool(r.telemetry.healthy);
                w.key("draining");
                w.val_bool(r.telemetry.draining);
                w.key("active_requests");
                w.val_u64(r.telemetry.active_requests);
                w.key("queued_prefill_tokens");
                w.val_u64(r.telemetry.queued_prefill_tokens);
                w.key("active_export_leases");
                w.val_u64(r.telemetry.active_export_leases);
                w.key("decode_step_ms");
                w.val_f64(r.telemetry.decode_step_ms);
                w.key("peak_kv_utilization");
                w.val_f64(r.telemetry.peak_kv_utilization);
                w.end_obj();
            }
            w.end_arr();
            w.end_obj();
            stream->send_response(
                net::HttpResponse{200, "application/json", trace_headers(req), std::move(out)});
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
        if (auto reply =
                protocol::response_resource(response_store, req.method, req.path, req.query)) {
            stream->send_response(net::HttpResponse{reply->status, "application/json",
                                                    trace_headers(req), std::move(reply->body)});
            return;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
             req.path == "/v1/responses" || req.path == "/v1/messages" ||
             protocol::is_input_count_path(req.path))) {
            if (!frontend_ready.load(std::memory_order_acquire)) {
                stream->send_response(net::HttpResponse{
                    503, "application/json", trace_headers(req),
                    protocol::encode_error_json(503, "service_unavailable",
                                                "router frontend bootstrapping from worker")});
                return;
            }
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
        const bool count_only = protocol::is_input_count_path(http_req.path);
        protocol::CanonicalRequest creq;
        try {
            if (http_req.path == "/v1/chat/completions") {
                creq = protocol::parse_openai_chat_request(http_req.body);
            } else if (http_req.path == "/v1/completions") {
                creq = protocol::parse_openai_completions_request(http_req.body);
            } else if (http_req.path == "/v1/responses" ||
                       http_req.path == "/v1/responses/input_tokens") {
                creq = protocol::parse_openai_responses_request(http_req.body, &response_store);
            } else {
                creq = protocol::parse_anthropic_messages_request(http_req.body, count_only);
            }
        } catch (const std::exception& e) {
            stream->send_response(net::HttpResponse{400, "application/json", thdrs,
                                                    protocol::encode_request_error(e)});
            return;
        }
        if (creq.model.empty()) creq.model = config.model_id;

        ModelDefaults defaults{};
        std::shared_ptr<frontend::TextFrontend> fe_local;
        {
            std::lock_guard lk(meta_mu);
            fe_local          = frontend;
            if (auto it = learned_defaults.find(creq.model); it != learned_defaults.end()) {
                defaults = it->second;
            }
        }
        frontend::PreparedPrompt prepared;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        try {
            prepared = fe_local->prepare_prompt(creq, {.sampling_defaults = defaults.sampling});
            protocol::validate_prompt_tokens(prepared.token_ids, defaults.vocab_size);
            if (count_only && !prepared.has_multimodal()) {
                stream->send_response(net::HttpResponse{
                    200, "application/json", thdrs,
                    protocol::encode_input_count(creq.api, prepared.token_ids.size())});
                return;
            }
            if (!count_only) decoder = fe_local->create_output_decoder(creq, &prepared);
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
            rseq, std::move(creq), std::move(prepared), std::move(decoder), std::move(fe_local),
            std::move(stream), thdrs, http_req.trace.traceparent, resp_id, now_ts, decision,
            block_toks, est_kv_bytes, warming_key, std::move(prefix_keys), std::move(mm_hashes));

        sess->count_only = count_only;
        sess->vocab_size = defaults.vocab_size;
        sess->sampling =
            serve::resolve_sampling(sess->creq.sampling, sess->prepared.sampling_defaults);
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
    impl_->delivery_thread  = std::thread([this]() { impl_->delivery_loop(); });
    impl_->reconnect_thread = std::thread([this]() { impl_->reconnect_loop(); });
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
    impl_->reconnect_cv.notify_all();
    if (impl_->reconnect_thread.joinable()) impl_->reconnect_thread.join();
    std::vector<std::shared_ptr<Impl::WorkerPeer>> all;
    {
        std::lock_guard lk(impl_->peers_mu);
        for (auto& [id, p] : impl_->peers) {
            (void)id;
            all.push_back(std::move(p));
        }
        impl_->peers.clear();
        impl_->configured_workers.clear();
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
