#include "ninfer/router/router_server.h"
#include "ninfer/version.h"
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
#include <limits>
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

namespace ninfer::router {
namespace {

struct HttpApi {
    protocol::ApiFormat api;
    std::string id = "req_" + std::to_string(protocol::next_sampling_seed());

    explicit HttpApi(std::string_view path)
        : api(path.starts_with("/v1/messages")    ? protocol::ApiFormat::AnthropicMessages
              : path.starts_with("/v1/responses") ? protocol::ApiFormat::OpenAiResponses
              : path == "/v1/completions"         ? protocol::ApiFormat::OpenAiCompletions
                                                  : protocol::ApiFormat::OpenAiChat) {}

    std::vector<net::HttpHeader> headers() const {
        return {
            {api == protocol::ApiFormat::AnthropicMessages ? "request-id" : "x-request-id", id}};
    }

    net::HttpResponse error(const protocol::ApiErrorResponse& err) const {
        return {err.http_status, "application/json", headers(),
                protocol::encode_api_error_json(api, err, id)};
    }
};

void check_prompt_limit(const frontend::PreparedPrompt& prompt, std::size_t limit) {
    if (limit && (prompt.truncated_prompt_budget || prompt.token_ids.size() > limit))
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            "prompt length (" +
                (prompt.truncated_prompt_budget ? ">= " + std::to_string(limit + 1)
                                                : std::to_string(prompt.token_ids.size())) +
                " tokens) exceeds max_context_tokens (" + std::to_string(limit) + ")");
}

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

std::uint32_t output_capacity(const protocol::CanonicalRequest& req,
                              const frontend::PreparedPrompt& prepared, std::uint32_t context,
                              std::uint32_t prompt) {
    auto output = req.sampling.max_tokens.value_or(0);
    if (context && prompt) {
        if (prompt > context)
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "expanded prompt exceeds max_context_tokens");
        const auto cap = context - prompt + 1;
        if (!output || output > cap) output = cap;
    }
    if (prepared.thinking_budget && output &&
        output < *prepared.thinking_budget +
                     std::max<std::size_t>(1, prepared.reasoning_close_tokens.size()))
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                           "insufficient output capacity to close reasoning", "/thinking_budget");
    return output;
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

struct LeaseKey {
    PeerEpochKey exporter;
    std::uint64_t id;
    bool operator==(const LeaseKey&) const noexcept = default;
};

struct LeaseKeyHash {
    std::size_t operator()(const LeaseKey& k) const noexcept {
        return static_cast<std::size_t>((k.exporter.instance_id * 0x9E3779B97F4A7C15ULL) ^
                                        (k.exporter.epoch * 0xBF58476D1CE4E5B9ULL) ^ k.id);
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


} // namespace

struct RouterRuntime::Impl {
    struct ModelBinding {
        std::string model_id;
        Hash128 fingerprint;
        ModelSamplingDefaults sampling;
        std::uint32_t vocab_size;
        Hash128 kv_abi;
        std::uint32_t block_tokens;
        std::shared_ptr<const frontend::TextFrontend> fe;
    };

    using Binding = std::shared_ptr<const ModelBinding>;

    struct WorkerPeer {
        router::DiscoveredEndpoint ep;
        std::uint32_t slot_id = 0;
        // Set once at Hello, before publishing the peer as usable.
        PeerEpochKey identity{};
        Binding binding;
        std::uint32_t max_context_tokens = 0;
        std::uint32_t replica_count      = 1;
        Hash128 kv_abi_fingerprint{};
        std::size_t kv_bytes_per_block   = 0;
        std::size_t state_bytes          = 0;
        bool rejected                    = false;
        std::atomic<bool> hello_received{false};
        router::ReplicaTelemetry initial_telemetry;
        std::vector<std::byte> pd_layout_blob{};
        std::vector<std::byte> pd_transport_caps_blob{};
        std::unique_ptr<net::MuxPool> pool;
    };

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
        std::uint32_t max_context       = 0;
        std::uint32_t effective_output  = 0;
        std::uint64_t last_heartbeat_ns = 0;
        std::vector<protocol::CanonicalStreamDelta> first_deltas;
        std::uint32_t block_tokens        = 64;
        std::size_t bytes_per_kv_block    = 0;
        std::size_t state_bytes           = 0;
        std::size_t est_kv_bytes          = 0;
        std::size_t decode_reserved_bytes = 0;
        std::size_t import_bytes          = 0;
        std::optional<Hash128> warming_key{};
        std::vector<Hash128> prefix_keys{};
        std::vector<Hash128> alt_prefix_keys{};
        std::vector<Hash128> mm_hashes{};
        HttpApi api{""};
        std::vector<std::uint32_t> excluded_prefill_slots{};
        std::vector<std::uint32_t> excluded_decode_slots{};
        std::uint32_t prefill_retries        = 0;
        std::uint32_t decode_retries         = 0;
        router::PrefillDispatch dispatch{};
        std::uint64_t lease_deadline_ns = 0;

        LeaseKey lease_key() const noexcept {
            return {{manifest.prefill_instance_id, manifest.prefill_epoch},
                    manifest.export_lease_id};
        }

        // Reservation tracking (guarantees exact balanced release on every exit path).
        bool prefill_reserved                = false;
        std::uint32_t prefill_reserved_tokens = 0;
        bool lease_reserved                  = false;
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
        Binding binding;
        std::vector<protocol::TokenLogprobEntry> token_logprobs;
        std::vector<protocol::TokenLogprobEntry> pending_stream_logprobs;

        RoutedRequestSession(std::uint64_t seq, protocol::CanonicalRequest req,
                             frontend::PreparedPrompt pp,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             Binding model_binding, std::shared_ptr<net::ResponseStream> st,
                             HttpApi http_api, std::vector<net::HttpHeader> hdrs, std::string tp,
                             std::string rid, std::int64_t ts, router::RouteDecision rdec,
                             std::uint32_t btoks, std::size_t bpb, std::size_t st_b,
                             std::size_t kv_b, std::optional<Hash128> wk,
                             std::vector<Hash128> pkeys, std::vector<Hash128> alt_pkeys,
                             std::vector<Hash128> mmh)
            : req_seq(seq), creq(std::move(req)), prepared(std::move(pp)), decoder(std::move(dec)),
              stream(std::move(st)), thdrs(std::move(hdrs)), traceparent(std::move(tp)),
              resp_id(std::move(rid)), created_ts(ts),
              emitter(creq.api, resp_id, creq.model, created_ts, creq.include_usage),
              decision(std::move(rdec)),
              prompt_tok_n(static_cast<std::uint32_t>(prepared.token_ids.size())),
              block_tokens(btoks), bytes_per_kv_block(bpb), state_bytes(st_b), est_kv_bytes(kv_b),
              warming_key(wk),
              prefix_keys(std::move(pkeys)), alt_prefix_keys(std::move(alt_pkeys)),
              mm_hashes(std::move(mmh)), api(std::move(http_api)),
              binding(std::move(model_binding)) {
            emitter.set_response_context(creq);
        }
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
        std::uint64_t received_ns = 0;
    };

    RouterServerConfig config;
    const std::shared_ptr<const frontend::TextFrontend> fallback_frontend;
    router::ReplicaRouter replica_router;
    protocol::InMemoryResponseStore response_store;
    std::unique_ptr<net::MuxClient> mux_client;
    TaskPool frontend_pool;
    std::unique_ptr<net::HttpServer> http;

    std::atomic<RouterHaRole> ha_role;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> draining{false};
    std::atomic<bool> last_logged_ready{false};
    std::atomic<std::uint64_t> next_req_seq{1};
    std::atomic<std::uint64_t> next_resp_id{1};
    std::string id_boot_salt;
    std::uint64_t dispatch_salt     = 0;
    std::uint64_t next_dispatch_seq = 1;
    std::atomic<std::uint64_t> requests_total{0};
    std::atomic<std::uint64_t> requests_active{0};
    std::atomic<std::uint64_t> mux_errors{0};
    protocol::AtomicLatencyHistogram ttft_hist;
    protocol::AtomicLatencyHistogram e2e_hist;

    // Serialize expensive tokenizer construction without holding the membership
    // lock. Publication and retirement share peers_mu with worker selection.
    std::mutex handshake_mu;
    mutable std::mutex peers_mu;
    FlatMap<std::string, Binding> models;
    FlatMap<std::string, SmallVector<Hash128, 2>> model_prefix_abis;
    FlatMap<std::string, std::shared_ptr<WorkerPeer>> peers;
    FlatMap<std::string, ConfiguredWorker> configured_workers;
    std::shared_ptr<router::DiscoveryProvider> discovery;
    std::mutex reconnect_mu;
    std::condition_variable reconnect_cv;
    std::thread reconnect_thread;

    // Single-owner async orchestration & delivery thread!
    std::mutex delivery_mu;
    std::condition_variable delivery_cv;
    bool admission_wakeup = false;
    std::vector<DeliveryEvent> delivery_queue;
    std::vector<DeliveryEvent> delivery_drain_buf;
    std::thread delivery_thread;

    struct PendingAdmission {
        std::shared_ptr<RoutedRequestSession> sess;
        std::uint64_t enqueued_ns = 0;
    };

    struct PendingLeaseRelease {
        std::shared_ptr<WorkerPeer> prefill_peer;
        std::uint64_t lease_id    = 0;
        std::uint32_t attempts    = 0;
        std::uint64_t next_try_ns = 0;
    };

    // Confined strictly to delivery_thread (ZERO locks needed!).
    FlatMap<std::uint64_t, std::shared_ptr<RoutedRequestSession>> active_sessions;
    FlatMap<SessionStreamKey, std::uint64_t, SessionStreamKeyHash> stream_to_req;
    std::deque<PendingAdmission> pending_admissions;
    std::atomic<std::size_t> pending_admissions_count{0};
    std::vector<PendingLeaseRelease> pending_lease_releases;

    void wake_delivery_for_admission() {
        if (pending_admissions_count.load(std::memory_order_relaxed) == 0) return;
        {
            std::lock_guard lk(delivery_mu);
            admission_wakeup = true;
        }
        delivery_cv.notify_one();
    }

    struct Import {
        std::shared_ptr<WorkerPeer> exporter;
        PeerEpochKey reader;
        SessionStreamKey stream;
        std::uint64_t deadline_ns;
        std::uint64_t export_seq;
        bool detached = false;
    };

    FlatMap<LeaseKey, Import, LeaseKeyHash> imports;
    FlatMap<SessionStreamKey, LeaseKey, SessionStreamKeyHash> detached_streams;
    std::uint64_t next_detached_expiry = std::numeric_limits<std::uint64_t>::max();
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
        : config(std::move(cfg)), fallback_frontend(std::move(fe)),
          replica_router(config.routing), mux_client(std::make_unique<net::MuxClient>(2)),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {},
                                        {}}),
          ha_role(config.initial_ha_role) {
        {
            std::random_device rd;
            const std::uint64_t salt =
                (static_cast<std::uint64_t>(rd()) << 32U) ^ static_cast<std::uint64_t>(rd());
            dispatch_salt                = salt;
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

    std::shared_ptr<WorkerPeer> find_peer(const std::string& id, const Binding& binding) const {
        std::lock_guard lk(peers_mu);
        const auto it = peers.find(id);
        if (it == peers.end() || it->second->binding != binding ||
            !it->second->hello_received.load(std::memory_order_acquire))
            return nullptr;
        return it->second;
    }

    std::shared_ptr<WorkerPeer> find_peer_by_numeric(std::uint64_t num_id,
                                                     std::uint64_t epoch) const {
        std::lock_guard lk(peers_mu);
        for (const auto& [id, p] : peers) {
            (void)id;
            if (p->hello_received && p->identity == PeerEpochKey{num_id, epoch}) return p;
        }
        return nullptr;
    }

    // Once the client is gone only a lease and its original mux stream remain.
    // A cancellation request is not proof that the reader has stopped.
    void finish_export(RoutedRequestSession& s, bool safe_to_release) {
        if (!s.lease_reserved) return;
        s.lease_reserved = false;
        const auto key   = s.lease_key();
        if (auto it = imports.find(key); it != imports.end()) {
            if (!safe_to_release) {
                auto& record    = it->second;
                record.detached = true;
                detached_streams.emplace(record.stream, key);
                next_detached_expiry = std::min(next_detached_expiry, record.deadline_ns);
                return;
            }
            imports.erase(it);
        }
        if (safe_to_release) send_or_enqueue_lease_release(s.prefill_peer, key.id);
        replica_router.release_export_lease(s.decision.prefill_slot, s.manifest.export_seq);
    }

    void retire_detached(const Import& record) {
        detached_streams.erase(record.stream);
        replica_router.release_export_lease(record.exporter->slot_id, record.export_seq);
    }

    void finish_detached(SessionStreamKey stream, net::MuxTag tag) {
        if (tag != net::MuxTag::Imported && tag != net::MuxTag::StreamEnd &&
            tag != net::MuxTag::Error && tag != net::MuxTag::Cancel)
            return;
        const auto sit = detached_streams.find(stream);
        if (sit == detached_streams.end()) return;
        const auto it = imports.find(sit->second);
        send_or_enqueue_lease_release(it->second.exporter, it->first.id);
        retire_detached(it->second);
        imports.erase(it);
    }

    void expire_detached(std::uint64_t now_ns) {
        if (now_ns < next_detached_expiry) return;
        next_detached_expiry = std::numeric_limits<std::uint64_t>::max();
        for (auto it = imports.begin(); it != imports.end();) {
            const auto& record = it->second;
            if (record.detached) {
                if (record.deadline_ns <= now_ns) {
                    retire_detached(record);
                    it = imports.erase(it);
                    continue;
                }
                next_detached_expiry = std::min(next_detached_expiry, record.deadline_ns);
            }
            ++it;
        }
    }

    void notify_disconnect(const std::shared_ptr<WorkerPeer>& dead, PeerEpochKey key) {
        std::unordered_map<std::shared_ptr<WorkerPeer>, std::vector<std::uint64_t>> targets;
        for (auto it = imports.begin(); it != imports.end();) {
            const auto& record = it->second;
            if (record.reader == key || record.exporter == dead) {
                if (record.reader == key) targets[record.exporter].push_back(it->first.id);
                if (record.detached) retire_detached(record);
                it = imports.erase(it);
            } else {
                ++it;
            }
        }
        // A lost P also invalidates cached transfer links on its model's D workers.
        // This notification carries no export IDs.
        if (dead->ep.role == ServingRole::PrefillOnly) {
            std::lock_guard lk(peers_mu);
            for (const auto& [_, peer] : peers) {
                if (peer->ep.role == ServingRole::DecodeOnly && peer->binding == dead->binding)
                    targets.try_emplace(peer);
            }
        }
        for (auto& [peer, ids] : targets) {
            if (auto session = peer->pool->pick_session()) {
                serve::MuxDisconnectPeer msg{key.instance_id, key.epoch, std::move(ids)};
                if (!msg.active_lease_ids.empty()) {
                    msg.prefill_instance_id = peer->identity.instance_id;
                    msg.prefill_epoch       = peer->identity.epoch;
                }
                (void)session->send_frame(0U, net::MuxTag::DisconnectPeer,
                                          serve::encode_mux_disconnect(msg));
            }
        }
    }

    static Hash128 frontend_fingerprint(const serve::MuxHello& h) {
        Hasher128 hash;
        for (const auto* field : {&h.frontend_family, &h.tokenizer_json, &h.tokenizer_config_json,
                                  &h.chat_template_jinja, &h.default_chat_template_kwargs_json}) {
            hash.update_value(field->size());
            hash.update(*field);
        }
        hash.update_value(h.tool_strict_level);
        hash.update(std::as_bytes(std::span(h.eos_token_ids)));
        return hash.finish();
    }

    std::shared_ptr<const frontend::TextFrontend> make_frontend(const serve::MuxHello& h,
                                                                const std::string& model_id,
                                                                std::uint32_t block_tokens) const {
        const auto& factory = frontend::FrontendRegistry::instance().get(h.frontend_family);
        frontend::TextFrontendConfig cfg;
        if (!h.tokenizer_json.empty()) {
            cfg.tokenizer    = std::make_shared<text::Tokenizer>(
                text::TokenizerResources{h.tokenizer_json, h.tokenizer_config_json,
                                         factory.visible_added_tokens(h.tokenizer_config_json)});
        } else if (config.require_frontend_bootstrap) {
            throw std::invalid_argument("missing tokenizer for " + model_id);
        } else if (fallback_frontend && fallback_frontend->family_name() == h.frontend_family &&
                   fallback_frontend->model_id() == model_id &&
                   h.chat_template_jinja.empty() && h.tokenizer_config_json.empty() &&
                   h.eos_token_ids.empty() && h.default_chat_template_kwargs_json.empty() &&
                   h.tool_strict_level == protocol::ToolStrictLevel::Auto) {
            return fallback_frontend;
        }
        cfg.model_id                          = model_id;
        cfg.tokenizer_config_json             = h.tokenizer_config_json;
        cfg.chat_template_source              = h.chat_template_jinja;
        cfg.default_chat_template_kwargs_json = h.default_chat_template_kwargs_json;
        cfg.tool_strict_level                 = h.tool_strict_level;
        cfg.block_tokens                      = block_tokens;
        cfg.eos_token_ids                     = h.eos_token_ids;
        return factory.create(std::move(cfg));
    }

    bool current_peer_locked(const std::shared_ptr<WorkerPeer>& peer) const {
        const auto it = peers.find(peer->ep.instance_id);
        return it != peers.end() && it->second == peer;
    }

    void rebuild_model_prefix_abis_locked(const std::string& model_id) {
        SmallVector<Hash128, 2> active;
        for (const auto& [_, p] : peers) {
            if (!p->binding || p->binding->model_id != model_id) continue;
            if (p->kv_abi_fingerprint == Hash128{}) continue;
            if (std::find(active.begin(), active.end(), p->kv_abi_fingerprint) == active.end()) {
                active.push_back(p->kv_abi_fingerprint);
            }
        }
        if (active.empty()) {
            model_prefix_abis.erase(model_id);
        } else {
            model_prefix_abis[model_id] = std::move(active);
        }
    }

    void retire_peer_locked(const std::shared_ptr<WorkerPeer>& peer) {
        peers.erase(peer->ep.instance_id);
        (void)replica_router.remove_instance(peer->ep.instance_id);
        if (peer->binding) {
            const std::string mid = peer->binding->model_id;
            rebuild_model_prefix_abis_locked(mid);
            if (std::ranges::none_of(peers, [&](const auto& entry) {
                    return entry.second->binding == peer->binding;
                })) {
                models.erase(mid);
            }
        }
    }

    void maybe_log_readiness_transition(std::string_view trigger) {
        if (stop_flag.load(std::memory_order_acquire)) return;
        const bool now_ready = is_ready();
        bool prev            = last_logged_ready.load(std::memory_order_relaxed);
        while (prev != now_ready) {
            if (last_logged_ready.compare_exchange_weak(prev, now_ready,
                                                        std::memory_order_acq_rel)) {
                if (now_ready) {
                    log::info("router", "Router is READY (" + std::string(trigger) + ")");
                } else {
                    log::warn("router", "Router is NOT READY (" + std::string(trigger) + ")");
                }
                break;
            }
        }
    }

    void accept_hello(const std::shared_ptr<WorkerPeer>& peer, const serve::MuxHello& h) {
        const auto& id       = peer->ep.instance_id;
        const auto& model_id = !peer->ep.model_id.empty() ? peer->ep.model_id
                               : !h.model_id.empty()      ? h.model_id
                                                          : config.model_id;
        if (model_id.empty()) {
            throw std::invalid_argument("worker Hello missing model_id and router has no default model_id");
        }
        if (!h.model_id.empty() && model_id != h.model_id)
            throw std::invalid_argument("worker model differs from registered model " + model_id);
        if (!config.required_frontend_family.empty() &&
            config.required_frontend_family != h.frontend_family)
            throw std::invalid_argument("unexpected frontend family for " + model_id);
        const auto fingerprint = frontend_fingerprint(h);
        const auto blocks =
            h.block_tokens ? h.block_tokens : std::max(1U, config.default_block_tokens);
        Binding binding;
        {
            std::lock_guard lk(peers_mu);
            if (!current_peer_locked(peer)) return;
            if (auto it = models.find(model_id); it != models.end()) binding = it->second;
        }
        if (binding) {
            if (binding->fingerprint != fingerprint || binding->sampling != h.sampling_defaults ||
                binding->vocab_size != h.vocab_size || binding->block_tokens != blocks)
                throw std::invalid_argument("inconsistent replica contract for " + model_id);
        } else {
            binding = std::make_shared<const ModelBinding>(
                ModelBinding{model_id, fingerprint, h.sampling_defaults, h.vocab_size,
                             h.kv_abi_fingerprint, blocks, make_frontend(h, model_id, blocks)});
        }

        bool first_hello = false;
        {
            std::lock_guard lk(peers_mu);
            if (!current_peer_locked(peer)) return;
            const PeerEpochKey identity{h.numeric_instance_id, h.incarnation_epoch};
            if (peer->hello_received) {
                if (peer->binding != binding || peer->identity != identity)
                    throw std::invalid_argument("inconsistent mux pool identity for " + id);
                return;
            }
            first_hello                  = true;
            peer->identity               = identity;
            peer->max_context_tokens     = h.max_context_tokens;
            peer->replica_count          = std::max(1U, h.replica_count);
            peer->kv_abi_fingerprint     = h.kv_abi_fingerprint;
            peer->kv_bytes_per_block     = static_cast<std::size_t>(h.kv_bytes_per_block);
            peer->state_bytes            = static_cast<std::size_t>(h.state_bytes);
            peer->pd_layout_blob         = h.pd_layout_blob;
            peer->pd_transport_caps_blob = h.pd_transport_caps_blob;
            peer->ep.supports_exact_swa       = h.supports_exact_swa;
            peer->ep.pd_handoff_mode          = h.pd_handoff_mode;
            peer->ep.extra_decode_tail_tokens = h.extra_decode_tail_tokens;
            auto endpoint                = peer->ep;
            endpoint.model_id            = model_id;
            if (h.kv_abi_fingerprint != Hash128{}) {
                endpoint.kv_abi_fingerprint = h.kv_abi_fingerprint;
            }
            if (h.logical_abi_fingerprint != Hash128{}) {
                endpoint.logical_abi_fingerprint = h.logical_abi_fingerprint;
            }
            endpoint.kv_bytes_per_block   = peer->kv_bytes_per_block;
            endpoint.state_bytes          = peer->state_bytes;
            endpoint.locality             = h.locality;
            endpoint.coupled_ep_domain_id = h.coupled_ep_domain_id;
            models[model_id]              = binding;
            peer->binding                 = std::move(binding);
            rebuild_model_prefix_abis_locked(model_id);
            (void)replica_router.register_instance(std::move(endpoint), peer->initial_telemetry);
            peer->hello_received.store(true, std::memory_order_release);
        }
        if (first_hello) {
            const char* role_str = (peer->ep.role == ServingRole::PrefillOnly)
                                       ? "prefill"
                                       : (peer->ep.role == ServingRole::DecodeOnly ? "decode"
                                                                                   : "unified");
            log::info("router",
                      "worker ready: id=" + id + " (" + peer->ep.host + ":" +
                          std::to_string(peer->ep.port) + ") role=" + role_str + " model=" +
                          model_id + " family=" + h.frontend_family + " max_context=" +
                          std::to_string(h.max_context_tokens) + " replicas=" +
                          std::to_string(std::max(1U, h.replica_count)));
            maybe_log_readiness_transition("worker " + id + " joined");
        }
    }

    // ---------- Worker Control-Plane (MuxClient I/O thread -> lock-free / delivery_queue) ----------

    void on_worker_frame_io(const std::shared_ptr<WorkerPeer>& peer, std::uint64_t session_id,
                            net::MuxFrame frame) {
        // Control-plane metadata frames handled immediately without touching HTTP sockets!
        if (frame.header.tag == net::MuxTag::Hello) {
            std::lock_guard handshake(handshake_mu);
            if (peer->rejected) return;
            try {
                accept_hello(peer, serve::decode_mux_hello(frame.payload));
                wake_delivery_for_admission();
            } catch (const std::exception& ex) {
                std::lock_guard lk(peers_mu);
                if (!current_peer_locked(peer)) return;
                peer->rejected       = true;
                peer->hello_received = false;
                (void)replica_router.set_draining(peer->ep.instance_id, true);
                mux_errors.fetch_add(1, std::memory_order_relaxed);
                log::warn("router",
                          "rejected Hello from " + peer->ep.instance_id + ": " + ex.what());
            }
            return;
        }
        if (!peer->hello_received.load(std::memory_order_acquire)) return;
        if (frame.header.tag == net::MuxTag::TelemetryDelta) {
            try {
                const auto td = serve::decode_mux_telemetry(frame.payload);
                bool updated = false;
                {
                    std::lock_guard lk(peers_mu);
                    if (current_peer_locked(peer) && peer->hello_received) {
                        replica_router.update_telemetry(peer->ep.instance_id, td.telemetry,
                                                        td.acked_prefill_dispatches);
                        updated = true;
                    }
                }
                if (updated) {
                    wake_delivery_for_admission();
                    maybe_log_readiness_transition("telemetry update from " +
                                                   peer->ep.instance_id);
                }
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
        ev.received_ns = steady_now_ns();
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
                    retire_peer_locked(dead_peer);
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
                log::warn("router", "worker disconnected: id=" + dead_peer->ep.instance_id + " (" +
                                        dead_peer->ep.host + ":" +
                                        std::to_string(dead_peer->ep.port) + "): " + reason +
                                        " (will auto-retry)");
                maybe_log_readiness_transition("worker " + dead_peer->ep.instance_id +
                                               " disconnected");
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

        net::MuxSessionConfig mcfg;
        mcfg.heartbeat_interval_ms = config.mux_heartbeat_interval_ms;
        mcfg.heartbeat_timeout_ms  = config.mux_heartbeat_timeout_ms;

        auto peer     = std::make_shared<WorkerPeer>();
        peer->ep                = ep;
        peer->initial_telemetry = initial;
        peer->pool = std::make_unique<net::MuxPool>(
            *mux_client, ep.host, ep.port, config.mux_connections_per_peer, mcfg, "/internal/mux");

        {
            std::lock_guard lk(peers_mu);
            const auto it = configured_workers.find(ep.instance_id);
            if (it == configured_workers.end() || peers.contains(ep.instance_id)) return;
            const auto& current = it->second.ep;
            if (current.host != ep.host || current.port != ep.port ||
                current.incarnation_epoch != ep.incarnation_epoch ||
                current.model_id != ep.model_id)
                return;
            peer->slot_id = replica_router.register_instance(ep, pending);
            peers.emplace(ep.instance_id, peer);
        }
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
            std::lock_guard lk(peers_mu);
            if (current_peer_locked(peer)) retire_peer_locked(peer);
            throw;
        }

        {
            std::lock_guard lk(peers_mu);
            if (!current_peer_locked(peer)) return;
            if (auto cit = configured_workers.find(ep.instance_id);
                cit != configured_workers.end()) {
                cit->second.connected  = true;
                cit->second.backoff_ms = std::max<std::uint32_t>(100U, config.reconnect_base_ms);
            }
        }
    }

    void register_worker(router::DiscoveredEndpoint ep, router::ReplicaTelemetry initial) {
        (void)remove_worker(ep.instance_id);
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
                peer = it->second;
                retire_peer_locked(peer);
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
            maybe_log_readiness_transition("worker " + std::string(instance_id) + " removed");
        }
        return peer != nullptr || removed_cfg;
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
                    it->second->ep.port != ep.port || it->second->ep.model_id != ep.model_id ||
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

    void finish_prefill(RoutedRequestSession& s) {
        if (!s.prefill_reserved) return;
        const std::optional<Hash128> wkey =
            (s.decision.mode == router::RouteMode::DirectUnified) ? std::nullopt : s.warming_key;
        replica_router.release_prefill(s.decision.prefill_slot, s.prefill_reserved_tokens,
                                       wkey, s.dispatch);
        s.prefill_reserved        = false;
        s.prefill_reserved_tokens = 0;
    }

    void release_session_resources(RoutedRequestSession& s, bool allow_normal_lease_release) {
        if (s.active_mux_sess_id != 0 && s.active_stream_id != 0) {
            stream_to_req.erase(SessionStreamKey{s.active_mux_sess_id, s.active_stream_id});
            s.active_mux_sess_id = 0;
            s.active_stream_id   = 0;
        }
        s.active_mux_sess.reset();

        finish_prefill(s);
        if (s.import_outstanding) {
            replica_router.finish_decode_import(s.decision.decode_slot, s.import_bytes);
            s.import_outstanding = false;
        }
        if (s.decode_reserved) {
            replica_router.release_decode(s.decision.decode_slot, s.decode_reserved_bytes);
            s.decode_reserved       = false;
            s.decode_reserved_bytes = 0;
        }
        finish_export(s, allow_normal_lease_release);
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
                      bool allow_normal_lease_release = false, std::string code = {},
                      std::string param = {}) {
        if (s->phase == RoutedRequestSession::Phase::Done) return;
        if (cancel_upstream && s->active_mux_sess && s->active_stream_id != 0) {
            (void)s->active_mux_sess->send_cancel(s->active_stream_id);
        }
        protocol::ApiErrorResponse err{http_status, std::string(err_type), std::move(code),
                                       std::string(err_msg), std::move(param)};
        if (!s->stream->is_cancelled()) {
            if (!s->headers_written) {
                s->stream->send_response(net::HttpResponse{
                    http_status, "application/json", s->thdrs,
                    protocol::encode_api_error_json(s->creq.api, err, s->creq.request_id)});
            } else if (err_type == "client_timeout") {
                s->stream->abort();
            } else {
                std::string buf;
                s->emitter.emit_error(buf, err, s->creq.request_id);
                s->pending_writes.push_back(std::move(buf));
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(config.stream_write_timeout_ms);
                for (auto& chunk : s->pending_writes) {
                    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now());
                    if (!s->stream->write_chunk_blocking(std::move(chunk), remaining)) {
                        s->stream->abort();
                        break;
                    }
                }
                if (!s->stream->is_cancelled()) s->stream->finish();
            }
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

    bool start_stream(const std::shared_ptr<RoutedRequestSession>& s) {
        if (s->headers_written) return true;
        if (!s->stream->write_headers(200, "text/event-stream", s->thdrs)) {
            if (s->active_mux_sess) (void)s->active_mux_sess->send_cancel(s->active_stream_id);
            complete_and_erase_session(s);
            return false;
        }
        s->headers_written = true;
        std::string buf;
        s->emitter.emit_start(buf, s->prompt_tok_n, s->cached_prompt_tokens);
        enqueue_sse(s, std::move(buf));
        return true;
    }

    void deliver_tokens(const std::shared_ptr<RoutedRequestSession>& s,
                        std::vector<protocol::CanonicalStreamDelta> deltas, std::size_t count,
                        std::span<const model::TokenLogprob> logprobs, std::uint64_t now_ns) {
        if (!count) return;
        if (!s->saw_first_token) {
            s->saw_first_token = true;
            if (s->started_ns > 0 && now_ns >= s->started_ns) {
                ttft_hist.observe_ns(now_ns - s->started_ns);
            }
        }
        s->completion_toks += static_cast<std::uint32_t>(count);
        if (s->creq.sampling.return_logprobs && !logprobs.empty()) {
            for (const auto& tlp : logprobs) {
                auto entry = materialize_token_logprob(*s->binding->fe, tlp);
                if (s->creq.stream) {
                    s->pending_stream_logprobs.push_back(std::move(entry));
                } else {
                    s->token_logprobs.push_back(std::move(entry));
                }
            }
        }
        if (s->creq.stream && !s->stream->is_cancelled()) {
            if (!start_stream(s)) return;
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
        rreq.require_exact_swa      = s.creq.require_exact_swa;
        rreq.prompt_tokens          = s.prompt_tok_n;
        rreq.block_tokens           = s.block_tokens;
        rreq.bytes_per_kv_block     = s.bytes_per_kv_block;
        rreq.estimated_kv_bytes     = s.est_kv_bytes;
        rreq.prefix_keys            = s.prefix_keys;
        rreq.alt_prefix_keys        = s.alt_prefix_keys;
        rreq.media_hashes           = s.mm_hashes;
        rreq.fixed_prefill_slot     = fixed_prefill;
        if (fixed_prefill && s.prefill_peer) {
            const auto& ep                = s.prefill_peer->ep;
            rreq.supports_exact_swa       = ep.supports_exact_swa;
            rreq.pd_handoff_mode          = ep.pd_handoff_mode;
            rreq.extra_decode_tail_tokens = ep.extra_decode_tail_tokens;
        }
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
        req.media_placeholders              = prompt.media_placeholders;
    }

    void begin_decode_phase(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns,
                            bool late_bind = false) {
        const bool is_pd = (s->decision.mode == router::RouteMode::DisaggregatedPd);

        if (is_pd && steady_now_ns() >= s->lease_deadline_ns) {
            fail_session(s, 504, "lease_expired", "prefill export expired before decode", false,
                         true);
            return;
        }

        // Stage 5 Phase-2 Late-Bind: re-evaluate freshest RCU snapshot for D after Prefill completes!
        if (is_pd && late_bind) {
            const auto lb = replica_router.route(make_route_request(*s, s->decision.prefill_slot));
            if (lb.reject_kind == RouteRejectKind::UnsupportedCapability) {
                fail_session(s, 422, "invalid_request_error", lb.reject_reason, false, true,
                             "unsupported_capability");
                return;
            }
            if (lb.mode == router::RouteMode::DisaggregatedPd) {
                s->decision.decode_slot          = lb.decode_slot;
                s->decision.decode_instance_id   = lb.decode_instance_id;
                s->decision.decode_cached_blocks = lb.decode_cached_blocks;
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

        s->decode_peer = find_peer(s->decision.decode_instance_id, s->binding);
        auto dsess     = (s->decode_peer && s->decode_peer->pool)
                             ? s->decode_peer->pool->pick_session()
                             : nullptr;
        if (!dsess) {
            const auto alt = replica_router.route(
                make_route_request(*s, is_pd ? std::optional<std::uint32_t>(s->decision.prefill_slot)
                                             : std::nullopt));
            if (alt.mode != router::RouteMode::Rejected) {
                auto alt_peer = find_peer(alt.decode_instance_id, s->binding);
                if (alt_peer && alt_peer->pool) {
                    if (auto alt_sess = alt_peer->pool->pick_session()) {
                        s->decision.decode_slot          = alt.decode_slot;
                        s->decision.decode_instance_id   = alt.decode_instance_id;
                        s->decision.decode_cached_blocks = alt.decode_cached_blocks;
                        s->decode_peer                   = std::move(alt_peer);
                        dsess                            = std::move(alt_sess);
                    }
                }
            }
        }
        if (!dsess) {
            fail_session(s, 502, "bad_gateway", "decode worker unavailable", false, true);
            return;
        }

        const auto dkey = s->decode_peer->identity;
        if (is_pd && s->manifest.export_lease_id != 0) {
            if (imports.size() >= config.max_tracked_imports) {
                fail_session(s, 503, "overloaded", "import tracking capacity reached", false, true);
                return;
            }
            auto psess = s->prefill_peer->pool->pick_session();
            if (!psess || !psess->send_frame(
                              0U, net::MuxTag::BindLeasePeer,
                              serve::encode_mux_bind_lease_peer(
                                  {s->manifest.export_lease_id, dkey.instance_id, dkey.epoch}))) {
                fail_session(s, 502, "bad_gateway", "cannot bind prefill lease", false, true);
                return;
            }
        }

        if (!is_pd && !s->count_only) {
            const std::uint32_t bt = std::max<std::uint32_t>(1U, s->block_tokens);
            const std::uint32_t cached_est = std::min<std::uint32_t>(
                s->prompt_tok_n, s->decision.prefill_cached_blocks * bt);
            const std::uint32_t uncached_est =
                s->prompt_tok_n > cached_est ? (s->prompt_tok_n - cached_est) : 0U;
            s->dispatch                = {};
            s->prefill_reserved_tokens = uncached_est;
            replica_router.reserve_prefill(s->decision.prefill_slot, uncached_est,
                                           std::nullopt, s->dispatch);
            s->prefill_reserved = true;
        }
        const std::uint32_t bt = std::max<std::uint32_t>(1U, s->block_tokens);
        const std::uint32_t total_blocks = (s->prompt_tok_n + bt - 1U) / bt;
        const std::uint32_t uncached_dec_blocks =
            total_blocks > s->decision.decode_cached_blocks
                ? (total_blocks - s->decision.decode_cached_blocks)
                : 0U;
        const std::size_t dec_bpb =
            s->decode_peer->kv_bytes_per_block > 0 ? s->decode_peer->kv_bytes_per_block
                                                   : s->bytes_per_kv_block;
        const std::size_t dec_state =
            s->decode_peer->state_bytes > 0 ? s->decode_peer->state_bytes : s->state_bytes;
        const std::size_t xfer_bpb =
            std::max(s->prefill_peer ? s->prefill_peer->kv_bytes_per_block : std::size_t{0},
                     dec_bpb);
        const std::size_t xfer_state =
            std::max(s->prefill_peer ? s->prefill_peer->state_bytes : std::size_t{0}, dec_state);
        s->decode_reserved_bytes =
            static_cast<std::size_t>(uncached_dec_blocks) * dec_bpb + dec_state;
        s->import_bytes =
            is_pd ? (static_cast<std::size_t>(uncached_dec_blocks) * xfer_bpb + xfer_state) : 0;
        replica_router.reserve_decode(s->decision.decode_slot, s->decode_reserved_bytes,
                                      s->import_bytes);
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
        dreq.require_exact_swa   = s->creq.require_exact_swa;
        dreq.prefill_instance_id = s->manifest.prefill_instance_id;
        dreq.prefill_epoch       = s->manifest.prefill_epoch;
        dreq.export_lease_id     = s->manifest.export_lease_id;
        dreq.namespace_id        = s->prepared.namespace_id;
        const bool expanded      = is_pd && !s->manifest.expanded_prompt_tokens.empty();
        dreq.prompt_tokens = expanded ? s->manifest.expanded_prompt_tokens : s->prepared.token_ids;
        dreq.max_output_tokens   = s->effective_output;
        if (is_pd && s->manifest.first_token && dreq.max_output_tokens) --dreq.max_output_tokens;
        dreq.thinking_budget        = s->prepared.thinking_budget;
        dreq.reasoning_close_tokens = s->prepared.reasoning_close_tokens;
        dreq.first_token         = s->manifest.first_token;
        dreq.traceparent         = s->traceparent;
        dreq.is_unified_direct   = !is_pd;
        dreq.sampling            = s->sampling;
        dreq.count_only          = s->count_only;
        dreq.constraint          = s->prepared.constraint;
        dreq.mm_tags             = expanded ? s->manifest.mm_tags : s->prepared.mm_tags;
        dreq.reasoning_close = s->prepared.reasoning_close;
        dreq.continuation    = s->prepared.continuation;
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
            if (s->prefill_peer &&
                confirmed_layout_pairs.find(lpkey) == confirmed_layout_pairs.end()) {
                dreq.prefill_layout_blob = s->prefill_peer->pd_layout_blob;
                dreq.prefill_transport_caps_blob = s->prefill_peer->pd_transport_caps_blob;
            }
        }
        // Leave target_replica_id unset so multi-replica workers select the optimal internal
        // replica using exact per-replica Radix prefix hits and non-evictable KV pressure.

        if (is_pd) {
            const auto send_ns = steady_now_ns();
            if (send_ns < s->lease_deadline_ns)
                dreq.lease_expires_in_ms = (s->lease_deadline_ns - send_ns) / 1'000'000ULL;
            if (!dreq.lease_expires_in_ms) {
                fail_session(s, 504, "lease_expired", "prefill export expired before decode", false,
                             true);
                return;
            }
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
                replica_router.release_decode(s->decision.decode_slot, s->decode_reserved_bytes);
                s->decode_reserved       = false;
                s->decode_reserved_bytes = 0;
            }
            if (is_pd && s->decode_retries < 2U) {
                s->excluded_decode_slots.push_back(s->decision.decode_slot);
                ++s->decode_retries;
                begin_decode_phase(s, now_ns, /*late_bind=*/true);
                return;
            }
            fail_session(s, 502, "bad_gateway", "decode send failed", false, true);
        } else if (is_pd && s->lease_reserved) {
            imports.emplace(s->lease_key(), Import{s->prefill_peer,
                                                   dkey,
                                                   {mux_sid, dsid},
                                                   s->lease_deadline_ns,
                                                   s->manifest.export_seq});
        }
    }

    void dispatch_phase1(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (s->decision.mode == router::RouteMode::DirectUnified) {
            begin_decode_phase(s, now_ns, /*late_bind=*/false);
            return;
        }

        // Stage 5 Disaggregated PD Phase 1: send PrefillRequest (late-bind D in Phase 2!).
        s->prefill_peer = find_peer(s->decision.prefill_instance_id, s->binding);
        s->decode_peer  = find_peer(s->decision.decode_instance_id, s->binding);
        auto psess      = (s->prefill_peer && s->prefill_peer->pool)
                              ? s->prefill_peer->pool->pick_session()
                              : nullptr;
        if (!psess) {
            if (try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt)) return;
            fail_session(s, 502, "bad_gateway", "prefill worker unavailable", false);
            return;
        }

        const std::uint64_t mux_sid = psess->session_id();
        s->dispatch                 = {hash64(std::as_bytes(std::span(&mux_sid, 1)), dispatch_salt),
                                       next_dispatch_seq++};
        s->prefill_reserved_tokens = s->prompt_tok_n;
        replica_router.reserve_prefill(s->decision.prefill_slot, s->prefill_reserved_tokens,
                                       s->warming_key, s->dispatch);
        s->prefill_reserved = true;

        const std::uint32_t psid    = psess->allocate_stream_id();
        s->active_mux_sess          = psess;
        s->active_mux_sess_id       = mux_sid;
        s->active_stream_id         = psid;
        s->phase                    = RoutedRequestSession::Phase::WaitingPrefill;
        s->last_activity_ns         = now_ns;
        stream_to_req[SessionStreamKey{mux_sid, psid}] = s->req_seq;

        serve::MuxPrefillRequest preq;
        preq.require_exact_swa      = s->creq.require_exact_swa;
        preq.dispatch          = s->dispatch;
        preq.tokens            = s->prepared.token_ids;
        preq.namespace_id      = s->prepared.namespace_id;
        preq.max_output_tokens      = s->effective_output;
        preq.thinking_budget        = s->prepared.thinking_budget;
        preq.reasoning_close_tokens = s->prepared.reasoning_close_tokens;
        preq.traceparent       = s->traceparent;
        preq.sampling          = s->sampling;
        preq.count_only        = s->count_only;
        preq.constraint        = s->prepared.constraint;
        preq.mm_tags           = s->prepared.mm_tags;
        preq.reasoning_close   = s->prepared.reasoning_close;
        preq.continuation      = s->prepared.continuation;
        preq.tool_contract     = s->prepared.tool_contract;
        copy_prompt_metadata(preq, s->prepared);
        // Leave decode_instance_id = 0 for true Phase-2 Late-Bind (bound via BindLeasePeer).
        preq.decode_instance_id = 0;
        preq.decode_epoch       = 0;
        // Leave target_replica_id unset so multi-replica Prefill workers place via EngineCore.

        if (!psess->send_frame(psid, net::MuxTag::PrefillRequest,
                               serve::encode_mux_prefill_req(preq))) {
            stream_to_req.erase(SessionStreamKey{mux_sid, psid});
            s->active_mux_sess.reset();
            s->active_mux_sess_id = 0;
            s->active_stream_id   = 0;
            finish_prefill(*s);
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
        s->last_heartbeat_ns    = 0;
        s->prompt_tok_n         = static_cast<std::uint32_t>(s->prepared.token_ids.size());
        s->cached_prompt_tokens = 0;
        s->lease_reserved     = false;
        s->lease_deadline_ns  = 0;
        dispatch_phase1(s, now_ns);
        return true;
    }

    std::uint64_t effective_admission_timeout_ns() const noexcept {
        std::uint32_t ms = config.admission_queue_timeout_ms;
        if (config.upstream_timeout_ms > 0) {
            ms = (ms > 0) ? std::min(ms, config.upstream_timeout_ms) : config.upstream_timeout_ms;
        }
        return static_cast<std::uint64_t>(ms) * 1'000'000ULL;
    }

    void admit_routed_session(const std::shared_ptr<RoutedRequestSession>& s,
                              router::RouteDecision dec, std::uint64_t now_ns) {
        s->decision = std::move(dec);
        requests_total.fetch_add(1, std::memory_order_relaxed);
        requests_active.fetch_add(1, std::memory_order_relaxed);
        start_routed_session(s, now_ns);
    }

    void handle_start_session(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (!s || s->stream->is_cancelled()) return;
        if (pending_admissions.empty() || s->creq.require_exact_swa) {
            const auto dec = replica_router.route(make_route_request(*s, std::nullopt));
            if (dec.reject_kind == RouteRejectKind::UnsupportedCapability) {
                s->stream->send_response(s->api.error(
                    {422, "invalid_request_error", "unsupported_capability", dec.reject_reason}));
                return;
            }
            if (pending_admissions.empty() && dec.mode != router::RouteMode::Rejected) {
                admit_routed_session(s, dec, now_ns);
                return;
            }
            if (dec.mode == RouteMode::Rejected &&
                (!dec.transient_overload || config.max_pending_admissions == 0)) {
                s->stream->send_response(
                    s->api.error({503, "overloaded", "overloaded", dec.reject_reason}));
                return;
            }
        }
        if (pending_admissions.size() >= config.max_pending_admissions) {
            s->stream->send_response(s->api.error(
                {503, "overloaded", "overloaded", "router admission queue full"}));
            return;
        }
        s->stream->set_on_cancel([this]() { wake_delivery_for_admission(); });
        pending_admissions.push_back(PendingAdmission{s, now_ns});
        pending_admissions_count.store(pending_admissions.size(), std::memory_order_relaxed);
    }

    void pump_pending_admissions(std::uint64_t now_ns) {
        if (pending_admissions.empty()) return;
        const std::uint64_t to_ns = effective_admission_timeout_ns();
        for (auto it = pending_admissions.begin(); it != pending_admissions.end();) {
            if (!it->sess || it->sess->stream->is_cancelled()) {
                it = pending_admissions.erase(it);
                continue;
            }
            if (to_ns > 0 && now_ns > it->enqueued_ns && (now_ns - it->enqueued_ns) >= to_ns) {
                it->sess->stream->send_response(it->sess->api.error(
                    {504, "queue_timeout", "queue_timeout", "router admission queue timeout"}));
                it = pending_admissions.erase(it);
                continue;
            }
            ++it;
        }
        while (!pending_admissions.empty()) {
            auto& front = pending_admissions.front();
            if (!front.sess || front.sess->stream->is_cancelled()) {
                pending_admissions.pop_front();
                continue;
            }
            const auto dec = replica_router.route(make_route_request(*front.sess, std::nullopt));
            if (dec.mode != router::RouteMode::Rejected) {
                auto s = std::move(front.sess);
                pending_admissions.pop_front();
                admit_routed_session(s, dec, now_ns);
                continue;
            }
            if (!dec.transient_overload) {
                auto s = std::move(front.sess);
                pending_admissions.pop_front();
                if (dec.reject_kind == RouteRejectKind::UnsupportedCapability)
                    s->stream->send_response(
                        s->api.error({422, "invalid_request_error", "unsupported_capability",
                                      dec.reject_reason}));
                else
                    s->stream->send_response(
                        s->api.error({503, "overloaded", "overloaded", dec.reject_reason}));
                continue;
            }
            break;
        }
        pending_admissions_count.store(pending_admissions.size(), std::memory_order_relaxed);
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
                                      std::uint64_t now_ns, std::uint64_t received_ns) {
        const SessionStreamKey key{session_id, frame.header.stream_id};
        const auto sit = stream_to_req.find(key);
        if (sit == stream_to_req.end()) {
            finish_detached(key, frame.header.tag);
            return;
        }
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
                        replica_router.release_decode(s->decision.decode_slot,
                                                      s->decode_reserved_bytes);
                        s->decode_reserved       = false;
                        s->decode_reserved_bytes = 0;
                    }
                    imports.erase(s->lease_key());
                    s->excluded_decode_slots.push_back(s->decision.decode_slot);
                    ++s->decode_retries;
                    begin_decode_phase(s, now_ns, /*late_bind=*/true);
                    return;
                }
                // Pre-output Prefill 5xx failover: retry on another healthy P worker!
                if (s->phase == RoutedRequestSession::Phase::WaitingPrefill &&
                    err.http_status >= 500 && !s->saw_first_token && !s->headers_written) {
                    finish_prefill(*s);
                    if (try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt)) {
                        return;
                    }
                }
                fail_session(s, err.http_status, err.error_type, err.message, false, true,
                             err.error_code, err.param);
            } catch (...) {
                fail_session(s, 502, "bad_gateway", "malformed upstream error", false);
            }
            return;
        }

        if (s->count_only && frame.header.tag != net::MuxTag::StreamEnd) {
            fail_session(s, 502, "protocol_error", "unexpected token count response", true);
            return;
        }
        if (frame.header.tag == net::MuxTag::Admitted) {
            // Imported D context is not a prompt cache hit. Only P or Unified owns usage.
            if (s->phase != RoutedRequestSession::Phase::WaitingPrefill &&
                s->decision.mode != router::RouteMode::DirectUnified)
                return;
            try {
                const auto admitted     = serve::decode_mux_admitted(frame.payload);
                s->prompt_tok_n         = admitted.prompt_tokens;
                s->cached_prompt_tokens = admitted.cached_prompt_tokens;
                if (s->creq.stream && config.sse_heartbeat_interval_ms)
                    s->last_heartbeat_ns = now_ns;
            } catch (const std::exception& ex) {
                fail_session(s, 502, "bad_gateway", ex.what(), true);
            }
            return;
        }
        if (frame.header.tag == net::MuxTag::PrefillManifest) {
            if (s->phase != RoutedRequestSession::Phase::WaitingPrefill) return;
            s->active_mux_sess.reset();
            s->active_mux_sess_id = 0;
            s->active_stream_id   = 0;
            finish_prefill(*s);
            try {
                s->manifest = serve::decode_mux_prefill_manifest(frame.payload);
                s->lease_deadline_ns = received_ns + s->manifest.expires_in_ms * 1'000'000ULL;
            } catch (const std::exception& e) {
                fail_session(s, 502, "bad_gateway", e.what(), false);
                return;
            }
            // Until decode starts, the router can immediately release an invalid export.
            if (s->manifest.export_lease_id != 0) {
                if (s->lease_key().exporter != s->prefill_peer->identity) {
                    fail_session(s, 502, "protocol_error", "manifest exporter differs from Hello",
                                 false);
                    return;
                }
                replica_router.reserve_export_lease(s->decision.prefill_slot,
                                                    s->manifest.export_seq);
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
                s->cached_prompt_tokens = s->manifest.cached_prompt_tokens;
                if (s->manifest.expanded_prompt_token_count)
                    s->prompt_tok_n = s->manifest.expanded_prompt_token_count;
                else if (!s->manifest.expanded_prompt_tokens.empty())
                    s->prompt_tok_n =
                        static_cast<std::uint32_t>(s->manifest.expanded_prompt_tokens.size());
                const std::uint32_t bt = std::max<std::uint32_t>(1U, s->block_tokens);
                const std::uint32_t tb = (s->prompt_tok_n + bt - 1U) / bt;
                s->est_kv_bytes = std::max<std::size_t>(
                    4096, static_cast<std::size_t>(tb) * s->bytes_per_kv_block + s->state_bytes);
                s->effective_output =
                    output_capacity(s->creq, s->prepared, s->max_context, s->prompt_tok_n);
            } catch (const RequestError& e) {
                const auto err = protocol::classify_request_error(e);
                fail_session(s, err.http_status, err.error_type, err.message, false, true, err.code,
                             err.param);
                return;
            }
            // Inspect P once for a stop sequence. Hold its deltas until Imported when D is needed.
            if (s->manifest.first_token) {
                try {
                    s->first_deltas =
                        s->decoder->feed_tokens(std::span(&*s->manifest.first_token, 1));
                } catch (const std::exception& ex) {
                    fail_session(s, 500, "decode_error", ex.what(), false, true);
                    return;
                }
            }
            if (s->manifest.hit_eos || (s->manifest.first_token && s->effective_output == 1) ||
                s->decoder->stopped_by_stop_string()) {
                release_session_resources(*s, true);
                deliver_prefill_token(s, now_ns);
                if (s->phase != RoutedRequestSession::Phase::Done)
                    finish_response(s, s->manifest.hit_eos ? "stop" : "length", now_ns);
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
                    s->decode_peer->identity.instance_id, s->decode_peer->identity.epoch,
                    s->manifest.prefill_instance_id, s->manifest.prefill_epoch});
            }
            finish_export(*s, true);
            deliver_prefill_token(s, now_ns);
            return;
        }

        if (frame.header.tag == net::MuxTag::TokenChunk) {
            if (s->phase != RoutedRequestSession::Phase::StreamingDecode) {
                fail_session(s, 502, "protocol_error",
                             "received TokenChunk before decode import completed", true);
                return;
            }
            if (s->prefill_reserved) { finish_prefill(*s); }
            try {
                const auto tc = serve::decode_mux_token_chunk(frame.payload);
                if (s->decoder->stopped_by_stop_string()) return;
                try {
                    deliver_tokens(s, s->decoder->feed_tokens(tc.tokens), tc.tokens.size(),
                                   tc.token_logprobs, now_ns);
                } catch (const std::exception& ex) {
                    fail_session(s, 500, "decode_error", ex.what(), true);
                }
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

            release_session_resources(*s, true);
            if (s->count_only) {
                s->stream->send_response(net::HttpResponse{
                    200, "application/json", s->thdrs,
                    protocol::encode_input_count(s->creq.api, end_info.prompt_tokens)});
                complete_and_erase_session(s);
                return;
            }

            if (s->decision.mode == router::RouteMode::DirectUnified) {
                if (end_info.prompt_tokens) s->prompt_tok_n = end_info.prompt_tokens;
                s->cached_prompt_tokens = end_info.cached_prompt_tokens;
            }
            finish_response(s, end_info.finish_reason, now_ns);
        }
    }

    void deliver_prefill_token(const std::shared_ptr<RoutedRequestSession>& s,
                               std::uint64_t now_ns) {
        if (!s->manifest.first_token) return;
        std::span<const model::TokenLogprob> lp;
        if (s->manifest.first_token_logprob) lp = std::span(&*s->manifest.first_token_logprob, 1);
        deliver_tokens(s, std::move(s->first_deltas), 1, lp, now_ns);
    }

    void finish_response(const std::shared_ptr<RoutedRequestSession>& s, const std::string& reason,
                         std::uint64_t now_ns) {
        std::vector<protocol::CanonicalStreamDelta> tail;
        try {
            tail = s->decoder->finish_for_response(reason == "length" || reason == "cancelled");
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
            if (!start_stream(s)) return;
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
        comp.response_id = s->resp_id;
        comp.model       = s->creq.model;
        comp.created_ts  = s->created_ts;
        comp.content     = s->decoder->accumulated_content();
        comp.reasoning   = s->decoder->accumulated_reasoning();
        comp.tool_calls  = s->decoder->completed_tool_calls();
        comp.logprobs    = std::move(s->token_logprobs);
        comp.finish_reason =
            s->decoder->stopped_by_stop_string() || reason.empty() ? "stop" : reason;
        if (s->decoder->stopped_by_stop_string()) {
            comp.stop_sequence = s->decoder->matched_stop_string();
        }
        comp.usage = {s->prompt_tok_n, s->completion_toks, s->decoder->reasoning_tokens(),
                      s->cached_prompt_tokens};
        if (s->creq.api == protocol::ApiFormat::OpenAiResponses) {
            const auto& request       = s->creq;
            comp.instructions         = request.instructions;
            comp.previous_response_id = request.previous_response_id;
            comp.store_response       = request.store_response;
            comp.metadata_json        = request.metadata_json;
            comp.reasoning_effort     = request.reasoning_effort;
            comp.tools                = request.tools;
            comp.tool_choice          = request.tool_choice;
            comp.max_output_tokens    = request.sampling.max_tokens;
        }
        try {
            protocol::store_response(response_store, s->creq, comp, s->emitter.response_output());
        } catch (const RequestError& ex) {
            const auto err = protocol::classify_request_error(ex);
            fail_session(s, err.http_status, err.error_type, err.message, false, true, err.code,
                         err.param);
            return;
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
            s->stream->send_response(
                net::HttpResponse{200, "application/json", s->thdrs,
                                  protocol::encode_completion_response(s->creq.api, comp)});
        }
        complete_and_erase_session(s);
    }

    void delivery_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            delivery_drain_buf.clear();
            {
                std::unique_lock lk(delivery_mu);
                delivery_cv.wait_for(lk, std::chrono::milliseconds(15), [this]() {
                    return stop_flag.load(std::memory_order_acquire) || !delivery_queue.empty() ||
                           admission_wakeup;
                });
                admission_wakeup = false;
                delivery_drain_buf.swap(delivery_queue);
            }
            if (stop_flag.load(std::memory_order_acquire)) break;

            const std::uint64_t now_ns = steady_now_ns();
            expire_detached(now_ns);
            for (auto& ev : delivery_drain_buf) {
                switch (ev.kind) {
                case DeliveryEvent::Kind::StartSession:
                    if (ev.sess) handle_start_session(ev.sess, now_ns);
                    break;
                case DeliveryEvent::Kind::WorkerFrame:
                    handle_worker_frame_delivery(ev.session_id, ev.frame, now_ns, ev.received_ns);
                    break;
                case DeliveryEvent::Kind::WorkerDead: {
                    if (!ev.was_present || !ev.peer->binding) break;
                    std::erase_if(pending_lease_releases, [&](const PendingLeaseRelease& item) {
                        return item.prefill_peer == ev.peer;
                    });
                    const auto dead = ev.peer->identity;
                    notify_disconnect(ev.peer, dead);
                    std::erase_if(confirmed_layout_pairs, [&](const LayoutPairKey& pair) {
                        return (pair.decode_id == dead.instance_id &&
                                pair.decode_epoch == dead.epoch) ||
                               (pair.prefill_id == dead.instance_id &&
                                pair.prefill_epoch == dead.epoch);
                    });
                    [[fallthrough]];
                }
                case DeliveryEvent::Kind::WorkerSessionClosed: {
                    using Phase = RoutedRequestSession::Phase;
                    std::vector<std::shared_ptr<RoutedRequestSession>> affected;
                    for (const auto& [_, s] : active_sessions) {
                        if (ev.kind == DeliveryEvent::Kind::WorkerSessionClosed) {
                            if (s->active_mux_sess_id == ev.session_id) affected.push_back(s);
                        } else if ((s->phase == Phase::WaitingPrefill &&
                                    s->prefill_peer == ev.peer) ||
                                   ((s->phase == Phase::WaitingImport ||
                                     s->phase == Phase::StreamingDecode) &&
                                    s->decode_peer == ev.peer)) {
                            affected.push_back(s);
                        }
                    }
                    for (auto& s : affected) {
                        // A single closed socket cannot prove reader retirement.
                        // WorkerDead may follow and will also see detached imports.
                        release_session_resources(*s, false);
                        if (s->phase == Phase::WaitingPrefill &&
                            try_retry_phase1(s, now_ns, s->decision.prefill_slot, std::nullopt))
                            continue;
                        if (s->phase == Phase::WaitingImport &&
                            try_retry_phase1(s, now_ns, std::nullopt, s->decision.decode_slot))
                            continue;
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
            pump_pending_admissions(now_ns);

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

            std::vector<std::shared_ptr<RoutedRequestSession>> heartbeats;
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
                } else if (s->last_heartbeat_ns && !s->saw_first_token &&
                           !s->backpressure_since_ns &&
                           now_ns - s->last_heartbeat_ns >=
                               config.sse_heartbeat_interval_ms * 1'000'000ULL) {
                    heartbeats.push_back(s);
                }
            }
            for (const auto& s : heartbeats) {
                s->last_heartbeat_ns = now_ns;
                if (!start_stream(s)) continue;
                enqueue_sse(s, ": keep-alive\n\n");
                flush_client_writes(s, now_ns);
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
        for (auto& item : pending_admissions) {
            if (item.sess && !item.sess->stream->is_cancelled()) {
                item.sess->stream->send_response(
                    item.sess->api.error({503, "unavailable", "unavailable", "router stopped"}));
            }
        }
        pending_admissions.clear();
        pending_admissions_count.store(0, std::memory_order_relaxed);
        stream_to_req.clear();
    }

    // ---------- External HTTP/1.1 handling ----------

    bool is_ready() const noexcept {
        if (draining.load(std::memory_order_acquire)) return false;
        if (ha_role.load(std::memory_order_acquire) != RouterHaRole::Active) return false;
        // A conflicting handshake keeps the configured pool unready until removed.
        {
            std::lock_guard lk(peers_mu);
            for (const auto& [_, peer] : peers) {
                if (!peer->hello_received.load(std::memory_order_acquire)) return false;
            }
        }
        const auto snap = replica_router.snapshot();
        for (const auto& r : snap->replicas) {
            if (!r.telemetry.healthy || r.telemetry.draining) continue;
            if (r.endpoint.role == ServingRole::Unified) return true;
            if (r.endpoint.role != ServingRole::PrefillOnly) continue;
            if (std::ranges::any_of(snap->replicas, [&](const auto& d) {
                    return d.endpoint.role == ServingRole::DecodeOnly && d.telemetry.healthy &&
                           !d.telemetry.draining && d.endpoint.model_id == r.endpoint.model_id;
                }))
                return true;
        }
        return false;
    }

    std::uint32_t context_limit_locked(const Binding& binding) const {
        std::uint32_t limit = 0;
        for (const auto& [_, peer] : peers) {
            if (peer->binding != binding) continue;
            const auto n = peer->max_context_tokens;
            if (n && (!limit || n < limit)) limit = n;
        }
        return limit;
    }

    std::pair<std::size_t, std::size_t> kv_geometry_locked(const Binding& binding) const {
        std::size_t max_bpb   = 0;
        std::size_t max_state = 0;
        for (const auto& [_, peer] : peers) {
            if (peer->binding != binding) continue;
            max_bpb   = std::max(max_bpb, peer->kv_bytes_per_block);
            max_state = std::max(max_state, peer->state_bytes);
        }
        return {max_bpb, max_state};
    }

    void handle_http(net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
        const HttpApi api(req.path);
        if (req.method == "GET" && req.path == "/health") {
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"status":"ok"})"});
            return;
        }
        if (req.method == "GET" && req.path == "/ready") {
            const bool ok = is_ready();
            stream->send_response(
                net::HttpResponse{ok ? 200 : 503, "application/json", api.headers(),
                                  ok ? R"({"ready":true})" : R"({"ready":false})"});
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            std::vector<protocol::ModelCardInfo> cards;
            {
                std::lock_guard lk(peers_mu);
                for (const auto& [id, binding] : models) {
                    cards.push_back({id, context_limit_locked(binding)});
                }
            }
            std::ranges::sort(cards, {}, &protocol::ModelCardInfo::id);
            stream->send_response(net::HttpResponse{200, "application/json", api.headers(),
                                                    protocol::encode_models_list_json(cards)});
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
            stream->send_response(net::HttpResponse{200, "text/plain; version=0.0.4", api.headers(),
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
            w.key("version");
            w.val_str(ninfer::version_string());
            std::string stats_model = config.model_id;
            if (stats_model.empty()) {
                std::vector<std::string> live_models;
                {
                    std::lock_guard lk(peers_mu);
                    live_models.reserve(models.size());
                    for (const auto& [mid, _] : models) live_models.push_back(mid);
                }
                std::ranges::sort(live_models);
                for (std::size_t i = 0; i < live_models.size(); ++i) {
                    if (i) stats_model.push_back(',');
                    stats_model += live_models[i];
                }
            }
            w.key("instance");
            w.begin_obj();
            w.key("model");
            w.val_str(stats_model);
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
                net::HttpResponse{200, "application/json", api.headers(), std::move(out)});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/promote") {
            ha_role.store(RouterHaRole::Active, std::memory_order_release);
            maybe_log_readiness_transition("promoted to active");
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"role":"active"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/demote") {
            ha_role.store(RouterHaRole::Standby, std::memory_order_release);
            maybe_log_readiness_transition("demoted to standby");
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"role":"standby"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            draining.store(true, std::memory_order_release);
            http->begin_drain();
            maybe_log_readiness_transition("draining");
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"draining":true})"});
            return;
        }
        if (auto reply =
                protocol::response_resource(response_store, req.method, req.path, req.query)) {
            stream->send_response(net::HttpResponse{reply->status, "application/json",
                                                    api.headers(), std::move(reply->body)});
            return;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
             req.path == "/v1/responses" || req.path == "/v1/messages" ||
             protocol::is_input_count_path(req.path))) {
            // Frontend pool ONLY parses, runs Jinja/tokenize, computes PrefixKeys, routes,
            // hands off async RoutedRequestSession to delivery_thread, and RETURNS IMMEDIATELY!
            auto stream_fallback = stream;
            TaskPool::Task tsk = [this, api, r = std::move(req), st = std::move(stream)]() mutable {
                prepare_and_dispatch(std::move(r), std::move(st), api);
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                stream_fallback->send_response(
                    api.error({503, "overloaded", "overloaded", "router frontend queue full"}));
            }
            return;
        }
        stream->send_response(api.error({404, "not_found", "not_found", "unknown endpoint"}));
    }

    void prepare_and_dispatch(net::HttpRequest http_req,
                              std::shared_ptr<net::ResponseStream> stream, const HttpApi& api) {
        const auto thdrs      = api.headers();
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
            creq.request_id = api.id;
        } catch (const std::exception& e) {
            stream->send_response(api.error(protocol::classify_request_error(e)));
            return;
        }
        Binding binding;
        std::uint32_t context          = 0;
        std::uint32_t effective_output = 0;
        std::size_t kv_bpb             = 0;
        std::size_t kv_state_bytes     = 0;
        SmallVector<Hash128, 2> prefix_abis;
        bool known                     = creq.model.empty();
        {
            std::lock_guard lk(peers_mu);
            const bool alias =
                creq.model.empty() || creq.api == protocol::ApiFormat::AnthropicMessages;
            if (creq.model.empty()) creq.model = config.model_id;
            if (alias && models.size() == 1 && !models.contains(creq.model))
                creq.model = models.begin()->first;
            if (auto it = models.find(creq.model); it != models.end()) {
                binding = it->second;
                context = context_limit_locked(binding);
                std::tie(kv_bpb, kv_state_bytes) = kv_geometry_locked(binding);
                if (auto ait = model_prefix_abis.find(creq.model); ait != model_prefix_abis.end()) {
                    prefix_abis = ait->second;
                }
            } else {
                known = known || std::ranges::any_of(configured_workers, [&](const auto& entry) {
                            return entry.second.ep.model_id == creq.model ||
                                   (entry.second.ep.model_id.empty() && !entry.second.connected);
                        });
            }
        }
        if (!binding && !known) {
            stream->send_response(api.error(protocol::classify_request_error(
                RequestError(RequestErrorKind::ModelNotFound, "unknown model: " + creq.model))));
            return;
        }
        if (!binding || !is_ready()) {
            stream->send_response(
                api.error({503, "unavailable", "unavailable", "router not ready"}));
            return;
        }
        frontend::PreparedPrompt prepared;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        try {
            const std::size_t limit = count_only ? 0 : context;
            prepared =
                binding->fe->prepare_prompt(creq, {.sampling_defaults = binding->sampling,
                                                   .max_prompt_tokens = limit ? limit + 1 : 0});
            check_prompt_limit(prepared, limit);
            if (!count_only)
                effective_output = output_capacity(
                    creq, prepared, context, static_cast<std::uint32_t>(prepared.token_ids.size()));
            protocol::validate_prompt_tokens(prepared.token_ids, binding->vocab_size);
            if (count_only && !prepared.has_multimodal()) {
                stream->send_response(net::HttpResponse{
                    200, "application/json", thdrs,
                    protocol::encode_input_count(creq.api, prepared.token_ids.size())});
                return;
            }
            if (!count_only) decoder = binding->fe->create_output_decoder(creq, &prepared);
        } catch (const std::exception& e) {
            stream->send_response(api.error(protocol::classify_request_error(e)));
            return;
        }

        if (stream->is_cancelled()) return;

        // Stateless prefix key computation for true prefix-cache affinity routing!
        const auto block_toks     = binding->block_tokens;
        const Hash128 primary_abi = !prefix_abis.empty() ? prefix_abis[0] : binding->kv_abi;
        const auto prefix_keys =
            ninfer::context::compute_prefix_keys(prepared.namespace_id, primary_abi, block_toks,
                                                 prepared.token_ids, prepared.mm_tags);
        std::vector<Hash128> alt_prefix_keys;
        if (prefix_abis.size() > 1U) {
            alt_prefix_keys = ninfer::context::compute_prefix_keys(
                prepared.namespace_id, prefix_abis[1], block_toks, prepared.token_ids,
                prepared.mm_tags);
        }

        std::vector<Hash128> mm_hashes;
        mm_hashes.reserve(prepared.mm_tags.size());
        for (const auto& t : prepared.mm_tags) mm_hashes.push_back(t.mm_hash);

        const std::size_t eff_bpb =
            kv_bpb > 0 ? kv_bpb : std::max<std::size_t>(4096, static_cast<std::size_t>(block_toks) * 1024);
        const std::size_t total_blocks =
            block_toks > 0 ? (prepared.token_ids.size() + block_toks - 1U) / block_toks : 0;
        const std::size_t est_kv_bytes =
            std::max<std::size_t>(4096, total_blocks * eff_bpb + kv_state_bytes);

        const std::uint64_t rseq = next_req_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string resp_id =
            (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" : "chatcmpl-") +
            id_boot_salt + "_" +
            std::to_string(next_resp_id.fetch_add(1, std::memory_order_relaxed));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));
        const std::optional<Hash128> warming_key =
            prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(prefix_keys.back());

        auto sess = std::make_shared<RoutedRequestSession>(
            rseq, std::move(creq), std::move(prepared), std::move(decoder), binding,
            std::move(stream), api, thdrs, http_req.trace.traceparent, resp_id, now_ts,
            router::RouteDecision{}, block_toks, eff_bpb, kv_state_bytes, est_kv_bytes, warming_key,
            std::move(prefix_keys), std::move(alt_prefix_keys), std::move(mm_hashes));

        sess->max_context      = context;
        sess->effective_output = effective_output;
        sess->count_only = count_only;
        sess->vocab_size = binding->vocab_size;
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
        impl_->models.clear();
        impl_->model_prefix_abis.clear();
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

} // namespace ninfer::router
