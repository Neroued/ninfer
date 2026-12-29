#include "ninfer/router/router_server.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/obs/format_pretty.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/obs/prometheus.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/protocol/sse_emitter.h"
#include "ninfer/serve/mux_wire.h"

#include <algorithm>
#include <atomic>
#include <charconv>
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

template <class Int = std::uint64_t>
Int query_number(std::string_view value) {
    Int number{};
    const auto end    = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("expected an unsigned integer");
    return number;
}

void query_params(std::string_view query, auto accept) {
    while (!query.empty()) {
        const auto split = query.find('&');
        const auto field = query.substr(0, split);
        const auto equal = field.find('=');
        if (!equal || equal == field.npos || equal + 1 == field.size())
            throw std::invalid_argument("expected a query parameter with a value");
        accept(field.substr(0, equal), field.substr(equal + 1));
        if (split == query.npos) break;
        query.remove_prefix(split + 1);
    }
}

bool compact_detail(std::string_view query) {
    bool compact = false;
    query_params(query, [&](auto key, auto value) {
        if (key != "detail" || (value != "compact" && value != "full"))
            throw std::invalid_argument("expected detail=compact or detail=full");
        compact = value == "compact";
    });
    return compact;
}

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

std::uint64_t unix_now_ms() noexcept {
    using namespace std::chrono;
    return static_cast<std::uint64_t>(
        duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

std::string_view worker_role(ServingRole role) noexcept {
    if (role == ServingRole::PrefillOnly) return "prefill";
    if (role == ServingRole::DecodeOnly) return "decode";
    return "unified";
}

std::string_view role_name(RouterHaRole role) noexcept {
    return role == RouterHaRole::Active ? "active" : "standby";
}

std::string_view api_name(protocol::ApiFormat api) noexcept {
    switch (api) {
    case protocol::ApiFormat::OpenAiChat:
        return "chat";
    case protocol::ApiFormat::OpenAiCompletions:
        return "completions";
    case protocol::ApiFormat::OpenAiResponses:
        return "responses";
    case protocol::ApiFormat::AnthropicMessages:
        return "messages";
    }
    return {};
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
        // Protected by peers_mu. Pool connections can deliver the same sample out of order.
        router::ReplicaTelemetry last_telemetry;
        obs::WorkerStaticInfo static_info;
        obs::WorkerTelemetryRollup last_rollup;
        bool sampled = false;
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
        // Preserve the cumulative cursor over a mux reconnect to the same incarnation.
        PeerEpochKey last_identity{};
        obs::WorkerTelemetryRollup last_rollup{};
        std::string last_model{};
    };

    struct RequestTrace {
        obs::RequestRecord record;
        std::uint64_t received_ns = 0;
        bool return_metrics       = false;
    };

    enum class Outcome { Completed, Cancelled, Failed, Rejected };

    // Async state machine for one external HTTP request (confined strictly to delivery_thread!).
    struct RoutedRequestSession {
        enum class Phase : std::uint8_t {
            Frontend,
            Queued,
            WaitingPrefill,
            WaitingImport,
            StreamingDecode,
            FlushingEnd,
            Done,
        };

        RequestTrace trace;
        Phase phase = Phase::Frontend;

        protocol::CanonicalRequest creq;
        frontend::PreparedPrompt prepared;
        model::SamplingConfig sampling;
        bool count_only = false;
        std::uint32_t vocab_size = 0;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        std::shared_ptr<net::ResponseStream> stream;
        std::vector<net::HttpHeader> thdrs;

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
        std::vector<std::uint32_t> excluded_prefill_slots{};
        std::vector<std::uint32_t> excluded_decode_slots{};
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
        std::optional<obs::MuxRequestExecStats> end_stats;
        std::uint64_t dispatched_ns        = 0;
        std::uint64_t import_start_ns      = 0;
        std::uint64_t last_activity_ns     = 0;
        bool saw_first_token               = false;
        bool headers_written               = false;
        std::optional<Outcome> finish_pending;
        std::uint32_t completion_toks      = 0;
        std::uint32_t cached_prompt_tokens = 0;
        std::deque<std::string> pending_writes;
        std::size_t pending_bytes          = 0;
        std::uint64_t backpressure_since_ns = 0;
        Binding binding;
        std::vector<protocol::TokenLogprobEntry> token_logprobs;
        std::vector<protocol::TokenLogprobEntry> pending_stream_logprobs;

        RoutedRequestSession(RequestTrace ingress, protocol::CanonicalRequest req,
                             frontend::PreparedPrompt pp,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             Binding model_binding, std::shared_ptr<net::ResponseStream> st,
                             std::vector<net::HttpHeader> hdrs, std::string rid, std::int64_t ts,
                             router::RouteDecision rdec, std::uint32_t btoks, std::size_t bpb,
                             std::size_t st_b, std::size_t kv_b, std::optional<Hash128> wk,
                             std::vector<Hash128> pkeys, std::vector<Hash128> alt_pkeys,
                             std::vector<Hash128> mmh)
            : trace(std::move(ingress)), creq(std::move(req)), prepared(std::move(pp)),
              decoder(std::move(dec)), stream(std::move(st)), thdrs(std::move(hdrs)),
              resp_id(std::move(rid)), created_ts(ts),
              emitter(creq.api, resp_id, creq.model, created_ts, creq.include_usage),
              decision(std::move(rdec)),
              prompt_tok_n(static_cast<std::uint32_t>(prepared.token_ids.size())),
              block_tokens(btoks), bytes_per_kv_block(bpb), state_bytes(st_b), est_kv_bytes(kv_b),
              warming_key(wk), prefix_keys(std::move(pkeys)), alt_prefix_keys(std::move(alt_pkeys)),
              mm_hashes(std::move(mmh)), binding(std::move(model_binding)) {
            emitter.set_response_context(creq);
        }
    };

    struct EventStream {
        std::shared_ptr<net::ResponseStream> stream;
        std::shared_ptr<obs::EventHub::Subscription> subscription;
        std::uint64_t interval_ns       = 0;
        std::uint64_t next_heartbeat_ns = 0;
        bool snapshots                  = false;
    };

    struct DeliveryEvent {
        enum class Kind : std::uint8_t {
            StartSession,
            Subscribe,
            WorkerFrame,
            WorkerSessionClosed,
            WorkerDead,
            ClientWritable,
            ClientCancel,
        };
        Kind kind                 = Kind::ClientWritable;
        std::uint64_t req_seq     = 0;
        std::uint64_t session_id  = 0;
        std::unique_ptr<EventStream> subscriber;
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
    std::atomic<std::uint64_t> requests_completed{0};
    std::atomic<std::uint64_t> requests_cancelled{0};
    std::atomic<std::uint64_t> requests_failed{0};
    std::atomic<std::uint64_t> requests_rejected{0};
    std::atomic<std::uint64_t> pending_admissions_count{0};
    std::atomic<std::uint64_t> waiting_prefill{0};
    std::atomic<std::uint64_t> waiting_import{0};
    std::atomic<std::uint64_t> streaming_decode{0};
    std::atomic<std::uint64_t> prefill_retries_total{0};
    std::atomic<std::uint64_t> decode_retries_total{0};
    std::atomic<std::uint64_t> failovers_total{0};
    std::atomic<std::uint64_t> admission_queue_timeouts_total{0};
    obs::TtftHistogram ttft_hist;
    obs::TpotHistogram tpot_hist;
    obs::E2eHistogram e2e_hist;
    obs::QueueHistogram queue_hist;
    obs::PdTransferHistogram pd_transfer_hist;
    obs::RequestLedger ledger{config.request_ledger_capacity};
    obs::EventHub events;
    std::vector<EventStream> subscribers;
    std::uint64_t started_ns      = steady_now_ns();
    std::uint64_t started_unix_ms = unix_now_ms();
    obs::RollingWindow window;
    std::uint64_t last_heartbeat_ns       = 0;
    std::uint64_t last_heartbeat_requests = 0;
    std::uint64_t last_heartbeat_tokens   = 0;

    struct PendingQuery {
        std::uint64_t session_id;
        std::uint64_t deadline_ns;
        std::shared_ptr<WorkerPeer> peer;
        std::shared_ptr<net::ResponseStream> stream;
        HttpApi api;
    };

    std::mutex queries_mu;
    std::uint64_t next_query_id = 1;
    std::unordered_map<std::uint64_t, PendingQuery> pending_queries;


    // Serialize expensive tokenizer construction without holding the membership
    // lock. Publication and retirement share peers_mu with worker selection.
    std::mutex handshake_mu;
    mutable std::mutex peers_mu;
    obs::ClusterTotalsSnapshot cluster_counters;
    obs::WindowSample window_counters;
    double lifetime_max_pressure = 0.0;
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

    // Prefill can publish an unbound export while Cancel is in flight. No reader
    // was dispatched for this manifest, so its sender can retire it immediately.
    void release_unmatched_manifest(const std::shared_ptr<WorkerPeer>& peer,
                                    const net::MuxFrame& frame) {
        if (frame.header.tag != net::MuxTag::PrefillManifest || !peer) return;
        try {
            const auto mf = serve::decode_mux_prefill_manifest(frame.payload);
            if (mf.export_lease_id != 0U) send_or_enqueue_lease_release(peer, mf.export_lease_id);
        } catch (...) {}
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

    static double pressure(const WorkerPeer& peer) {
        const auto& r = peer.last_rollup;
        return r.device_usable_bytes
                   ? obs::context_pressure_ratio(r.device_usable_bytes, r.device_avail_bytes)
                   : peer.last_telemetry.peak_kv_utilization;
    }

    // Counters survive departures. A worker's first sample contributes its lifetime totals
    // but establishes a baseline for throughput, so joining a busy pool cannot cause a spike.
    void record_rollup_locked(WorkerPeer& peer, obs::WorkerTelemetryRollup r) {
        const auto& prev = peer.last_rollup;
        auto& c          = cluster_counters;
        auto& w          = window_counters;
        // An unsequenced bootstrap sample after reconnect can precede fresh telemetry.
        // Only a different incarnation can reset a cumulative counter.
        const auto delta = [](std::uint64_t& value, std::uint64_t prior) {
            value = std::max(value, prior);
            return value - prior;
        };
        const auto add = [&](std::uint64_t& value, std::uint64_t prior, std::uint64_t& total,
                             std::uint64_t& rolling) {
            const auto increment = delta(value, prior);
            total += increment;
            if (peer.sampled) rolling += increment;
        };
        add(r.computed_prefill_tokens, prev.computed_prefill_tokens, c.computed_prefill_tokens,
            w.computed_prefill_tokens);
        add(r.reused_prompt_tokens, prev.reused_prompt_tokens, c.reused_prompt_tokens,
            w.reused_prompt_tokens);
        add(r.committed_decode_tokens, prev.committed_decode_tokens, c.committed_decode_tokens,
            w.committed_decode_tokens);
        add(r.decode_steps, prev.decode_steps, c.decode_steps, w.decode_steps);
        add(r.decode_row_rounds, prev.decode_row_rounds, c.decode_row_rounds, w.decode_row_rounds);
        add(r.decode_busy_ns, prev.decode_busy_ns, c.decode_busy_ns, w.decode_busy_ns);
        add(r.spec_drafts_proposed, prev.spec_drafts_proposed, c.spec_drafts_proposed,
            w.spec_drafts_proposed);
        add(r.spec_drafts_accepted, prev.spec_drafts_accepted, c.spec_drafts_accepted,
            w.spec_drafts_accepted);
        add(r.spec_row_rounds, prev.spec_row_rounds, c.spec_row_rounds, w.spec_row_rounds);
        c.preemptions += delta(r.preemptions, prev.preemptions);
        peer.last_rollup      = r;
        peer.sampled          = true;
        lifetime_max_pressure = std::max(lifetime_max_pressure, pressure(peer));
    }

    void health_event(const WorkerPeer& peer, bool healthy, bool draining_now) {
        const log::Field fields[] = {
            {"instance_id", peer.ep.instance_id}, {"healthy", healthy}, {"draining", draining_now}};
        events.publish_and_log(log::Level::Info, "router", "worker_health_changed",
                               "worker " + peer.ep.instance_id +
                                   (healthy ? " healthy" : " unhealthy") +
                                   (draining_now ? " draining" : ""),
                               fields);
    }

    void disconnected(const std::shared_ptr<WorkerPeer>& peer, std::string_view reason) {
        fail_queries([&](const PendingQuery& q) { return q.peer == peer; }, 503);
        const log::Field fields[] = {{"instance_id", peer->ep.instance_id}, {"reason", reason}};
        events.publish_and_log(log::Level::Warn, "router", "worker_disconnected",
                               "worker disconnected: " + peer->ep.instance_id + " (" +
                                   std::string(reason) + ")",
                               fields);
    }

    void change_role(RouterHaRole role) {
        const auto previous = ha_role.exchange(role, std::memory_order_acq_rel);
        if (previous == role) return;
        const log::Field fields[] = {{"previous_role", role_name(previous)},
                                     {"ha_role", role_name(role)}};
        events.publish_and_log(log::Level::Info, "router", "ha_role_changed",
                               "HA role changed to " + std::string(role_name(role)), fields);
        maybe_log_readiness_transition("HA role changed");
    }

    void begin_drain() {
        if (draining.exchange(true, std::memory_order_acq_rel)) return;
        events.publish_and_log(log::Level::Info, "router", "drain_started", "draining requests");
        http->begin_drain();
        maybe_log_readiness_transition("draining");
    }

    void retire_peer_locked(const std::shared_ptr<WorkerPeer>& peer) {
        if (auto it = configured_workers.find(peer->ep.instance_id);
            it != configured_workers.end() && peer->sampled) {
            it->second.last_identity = peer->identity;
            it->second.last_rollup   = peer->last_rollup;
        }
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
            peer->static_info            = h.static_info;
            auto& configured             = configured_workers.at(id);
            configured.last_model        = model_id;
            if (configured.last_identity == identity && identity.epoch) {
                peer->last_rollup = configured.last_rollup;
                peer->sampled     = true;
            }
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
            peer->ep.locality             = h.locality;
            endpoint.locality             = h.locality;
            endpoint.coupled_ep_domain_id = h.coupled_ep_domain_id;
            models[model_id]              = binding;
            peer->binding                 = std::move(binding);
            rebuild_model_prefix_abis_locked(model_id);
            (void)replica_router.register_instance(std::move(endpoint), peer->last_telemetry);
            peer->hello_received.store(true, std::memory_order_release);
        }
        if (first_hello) {
            const log::Field fields[] = {{"instance_id", id},
                                         {"role", worker_role(peer->ep.role)},
                                         {"model_id", model_id},
                                         {"host", peer->ep.host},
                                         {"port", peer->ep.port},
                                         {"frontend_family", h.frontend_family},
                                         {"max_context_tokens", h.max_context_tokens},
                                         {"replica_count", peer->replica_count}};
            events.publish_and_log(log::Level::Info, "router", "worker_connected",
                                   "worker ready: id=" + id + " (" + peer->ep.host + ":" +
                                       std::to_string(peer->ep.port) +
                                       ") role=" + std::string(worker_role(peer->ep.role)) +
                                       " model=" + model_id,
                                   fields);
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
        if (frame.header.tag == net::MuxTag::ObsQueryResp && frame.header.stream_id == 0) {
            resolve_query(session_id, frame.payload);
            return;
        }
        if (!peer->hello_received.load(std::memory_order_acquire)) return;
        if (frame.header.tag == net::MuxTag::TelemetryDelta) {
            try {
                const auto td = serve::decode_mux_telemetry(frame.payload);
                bool changed  = false;
                {
                    std::lock_guard lk(peers_mu);
                    if (!current_peer_locked(peer) || !peer->hello_received) return;
                    auto& previous = peer->last_telemetry;
                    if (previous.sample_seq && td.telemetry.sample_seq <= previous.sample_seq)
                        return;
                    changed = previous.healthy != td.telemetry.healthy ||
                              previous.draining != td.telemetry.draining;
                    replica_router.update_telemetry(peer->ep.instance_id, td.telemetry,
                                                    td.acked_prefill_dispatches);
                    previous = td.telemetry;
                    record_rollup_locked(*peer, td.rollup);
                }
                if (changed) health_event(*peer, td.telemetry.healthy, td.telemetry.draining);
                wake_delivery_for_admission();
                maybe_log_readiness_transition("telemetry update from " + peer->ep.instance_id);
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
                bool healthy;
                {
                    std::lock_guard lk(peers_mu);
                    if (!current_peer_locked(peer) || peer->last_telemetry.draining == dn.draining)
                        return;
                    peer->last_telemetry.draining = dn.draining;
                    healthy                       = peer->last_telemetry.healthy;
                    (void)replica_router.set_draining(peer->ep.instance_id, dn.draining);
                }
                health_event(*peer, healthy, dn.draining);
                maybe_log_readiness_transition("worker drain notice");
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
        fail_queries([&](const PendingQuery& q) { return q.session_id == session_id; }, 503);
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
                disconnected(dead_peer, reason);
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

    static bool same_endpoint(const router::DiscoveredEndpoint& a,
                              const router::DiscoveredEndpoint& b) {
        return a.host == b.host && a.port == b.port && a.model_id == b.model_id &&
               a.incarnation_epoch == b.incarnation_epoch;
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
        peer->last_telemetry    = initial;
        peer->pool = std::make_unique<net::MuxPool>(
            *mux_client, ep.host, ep.port, config.mux_connections_per_peer, mcfg, "/internal/mux");

        {
            std::lock_guard lk(peers_mu);
            const auto it = configured_workers.find(ep.instance_id);
            if (it == configured_workers.end() || peers.contains(ep.instance_id)) return;
            if (!same_endpoint(it->second.ep, ep)) return;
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
        ConfiguredWorker replacement{ep, initial, false,
                                     std::max<std::uint32_t>(100U, config.reconnect_base_ms), 0ULL};
        (void)remove_worker(ep.instance_id, &replacement);
        connect_worker_now(ep, initial);
    }

    bool remove_worker(std::string_view instance_id, ConfiguredWorker* replacement = nullptr) {
        std::shared_ptr<WorkerPeer> peer;
        bool removed_cfg = false;
        {
            std::lock_guard lk(peers_mu);
            const std::string key(instance_id);
            const auto it = peers.find(key);
            if (it != peers.end()) {
                peer = it->second;
                retire_peer_locked(peer);
            }
            if (replacement) {
                // Retirement saves the last live sample. Hello validates its incarnation.
                auto& current              = configured_workers[key];
                replacement->last_identity = current.last_identity;
                replacement->last_rollup   = current.last_rollup;
                current                    = std::move(*replacement);
            } else {
                removed_cfg = configured_workers.erase(key) > 0;
            }
        }
        if (peer) {
            disconnected(peer, "worker removed");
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
                if (it != peers.end() && same_endpoint(it->second->ep, ep)) continue;
                // A disconnected worker still owns its reconnect deadline and counter cursor.
                const auto configured = configured_workers.find(ep.instance_id);
                if (configured != configured_workers.end() &&
                    same_endpoint(configured->second.ep, ep))
                    continue;
                to_add.push_back(ep);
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

    RequestTrace begin_request(const net::HttpRequest& req, const HttpApi& api) {
        RequestTrace trace;
        trace.received_ns = steady_now_ns();
        trace.return_metrics =
            config.always_return_metrics || req.header("x-ninfer-metrics") == "1";
        auto& r             = trace.record;
        r.request_id        = next_req_seq.fetch_add(1, std::memory_order_relaxed);
        r.client_request_id = req.header("x-request-id").value_or("");
        r.trace_id          = req.trace.traceparent;
        r.started_unix_ms   = unix_now_ms();
        r.api               = api_name(api.api);
        r.ingress           = obs::IngressKind::Router;
        requests_total.fetch_add(1, std::memory_order_relaxed);
        requests_active.fetch_add(1, std::memory_order_relaxed);
        ledger.upsert_active(r);
        return trace;
    }

    void log_request(const obs::RequestRecord& r) const {
        if (!config.log_requests && log::level() > log::Level::Debug) return;
        const auto level = config.log_requests ? log::Level::Info : log::Level::Debug;
        if (log::format() == log::Format::Pretty) {
            log::emit_event(level, "router", "request", obs::format_request_log_pretty(r));
            return;
        }
        const log::Field fields[] = {
            {"client_request_id", r.client_request_id},
            {"ingress", obs::ingress_name(r.ingress)},
            {"api", r.api},
            {"model", r.model},
            {"stream", r.stream},
            {"phase", r.phase},
            {"route_mode", r.route_mode},
            {"prefill_instance_id", r.prefill_instance_id},
            {"decode_instance_id", r.decode_instance_id},
            {"replica_id", r.replica_id},
            {"http_status", r.http_status},
            {"finish_reason", r.finish_reason},
            {"error_code", r.error_code},
            {"error_message", r.error_message},
            {"prompt_tokens", r.prompt_tokens},
            {"cached_prompt_tokens", r.cached_prompt_tokens},
            {"computed_prefill_tokens", r.computed_prefill_tokens},
            {"completion_tokens", r.completion_tokens},
            {"reasoning_tokens", r.reasoning_tokens},
            {"committed_decode_tokens", r.committed_decode_tokens},
            {"preprocess_ms", static_cast<double>(r.preprocess_ns) / 1.e6},
            {"queue_ms", static_cast<double>(r.queue_ns) / 1.e6},
            {"prefill_ms", static_cast<double>(r.prefill_ns) / 1.e6},
            {"pd_transfer_ms", static_cast<double>(r.pd_transfer_ns) / 1.e6},
            {"ttft_ms", static_cast<double>(r.ttft_ns) / 1.e6},
            {"decode_ms", static_cast<double>(r.decode_ns) / 1.e6},
            {"tpot_ms", r.tpot_ms()},
            {"e2e_ms", r.elapsed_ms},
            {"decode_rounds", r.decode_rounds},
            {"speculative_rounds", r.speculative_rounds},
            {"drafted_tokens", r.drafted_tokens},
            {"accepted_tokens", r.accepted_tokens},
            {"acceptance_rate", r.acceptance_rate()},
            {"tokens_per_round", r.tokens_per_round()},
            {"fallback_steps", r.fallback_steps},
            {"preemptions", r.preemptions},
            {"host_restores", r.host_restores},
            {"prefill_retries", r.prefill_retries},
            {"decode_retries", r.decode_retries}};
        log::emit_event(level, "router", "request", {}, fields, {r.trace_id, r.request_id});
    }

    static void stamp_result(RequestTrace& trace, Outcome outcome, int status,
                             std::string_view error_code = {}, std::string_view error = {}) {
        auto& r = trace.record;
        switch (outcome) {
        case Outcome::Completed:
            r.phase = "completed";
            break;
        case Outcome::Cancelled:
            r.phase = "cancelled";
            break;
        case Outcome::Failed:
            r.phase = "failed";
            break;
        case Outcome::Rejected:
            r.phase = "rejected";
            break;
        }
        r.http_status   = static_cast<std::uint16_t>(status);
        r.error_code    = error_code;
        r.error_message = obs::bounded_error_message(error);
        r.e2e_ns        = steady_now_ns() - trace.received_ns;
        r.elapsed_ms    = static_cast<double>(r.e2e_ns) / 1.e6;
    }

    // Every inference ingress, including failures before a route exists, retires here once.
    void finish_request(RequestTrace& trace, Outcome outcome) {
        auto& r = trace.record;
        if (outcome == Outcome::Completed) {
            e2e_hist.observe_ns(r.e2e_ns);
            if (r.committed_decode_tokens && r.decode_ns) tpot_hist.observe(r.tpot_ms() / 1.e3);
        }
        if (r.queue_ns) queue_hist.observe_ns(r.queue_ns);
        log_request(r);
        ledger.complete_request(std::move(r));
        switch (outcome) {
        case Outcome::Completed:
            requests_completed.fetch_add(1, std::memory_order_relaxed);
            break;
        case Outcome::Cancelled:
            requests_cancelled.fetch_add(1, std::memory_order_relaxed);
            break;
        case Outcome::Failed:
            requests_failed.fetch_add(1, std::memory_order_relaxed);
            break;
        case Outcome::Rejected:
            requests_rejected.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        requests_active.fetch_sub(1, std::memory_order_relaxed);
    }

    static Outcome error_outcome(int status, std::string_view type) {
        if (status == 499) return Outcome::Cancelled;
        if ((status < 500 && type != "model_output_error" && type != "client_timeout") ||
            status == 503)
            return Outcome::Rejected;
        return Outcome::Failed;
    }

    void frontend_error(RequestTrace& trace, const std::shared_ptr<net::ResponseStream>& stream,
                        const HttpApi& api, const protocol::ApiErrorResponse& error) {
        auto outcome = error_outcome(error.http_status, error.error_type);
        if (stream->is_cancelled()) outcome = Outcome::Cancelled;
        stamp_result(trace, outcome, outcome == Outcome::Cancelled ? 499 : error.http_status,
                     error.code.empty() ? error.error_type : error.code, error.message);
        auto& r         = trace.record;
        r.preprocess_ns = r.e2e_ns - r.queue_ns;
        finish_request(trace, outcome);
        if (!stream->is_cancelled()) stream->send_response(api.error(error));
    }

    // Only the delivery thread moves a routed request through the live phase gauges.
    using Phase = RoutedRequestSession::Phase;

    void change_phase(RoutedRequestSession& s, Phase next) {
        const auto gauge = [this](Phase phase) -> std::atomic<std::uint64_t>* {
            switch (phase) {
            case Phase::Queued:
                return &pending_admissions_count;
            case Phase::WaitingPrefill:
                return &waiting_prefill;
            case Phase::WaitingImport:
                return &waiting_import;
            case Phase::StreamingDecode:
                return &streaming_decode;
            default:
                return nullptr;
            }
        };
        if (s.phase != next) {
            if (auto* prev = gauge(s.phase)) prev->fetch_sub(1, std::memory_order_relaxed);
            if (auto* curr = gauge(next)) curr->fetch_add(1, std::memory_order_relaxed);
            s.phase = next;
        }
        if (next == Phase::Done || next == Phase::FlushingEnd) return;
        auto& r = s.trace.record;
        if (next == Phase::WaitingPrefill) r.phase = "prefilling";
        if (next == Phase::WaitingImport) r.phase = "waiting_import";
        if (next == Phase::StreamingDecode) r.phase = "decoding";
        update_execution(s);
        ledger.upsert_active(r);
    }

    static void update_token_progress(obs::RequestRecord& r, const RoutedRequestSession& s) {
        r.completion_tokens       = s.completion_toks;
        r.reasoning_tokens        = s.decoder ? s.decoder->reasoning_tokens() : 0;
        r.committed_decode_tokens = s.completion_toks ? s.completion_toks - 1U : 0;
    }

    // Rebuild from the current attempt. A retried manifest replaces the old prefill sample.
    static void update_execution(RoutedRequestSession& s) {
        auto& r = s.trace.record;
        if (s.decision.mode != RouteMode::Rejected) {
            r.route_mode          = s.decision.mode == RouteMode::DirectUnified ? "direct" : "pd";
            r.prefill_instance_id = s.decision.prefill_instance_id;
            r.decode_instance_id  = s.decision.decode_instance_id;
        }
        const auto until          = s.dispatched_ns ? s.dispatched_ns : steady_now_ns();
        const auto& p             = s.manifest.exec_stats;
        const auto& d             = s.end_stats;
        r.prompt_tokens           = s.prompt_tok_n;
        r.cached_prompt_tokens    = s.cached_prompt_tokens;
        update_token_progress(r, s);
        r.queue_ns                = until - s.trace.received_ns - r.preprocess_ns;
        r.replica_id              = s.manifest.src_replica_id;
        r.computed_prefill_tokens = 0;
        r.prefill_ns              = 0;
        r.decode_ns               = 0;
        r.decode_rounds = r.speculative_rounds = r.drafted_tokens = r.accepted_tokens = 0;
        r.fallback_steps = r.preemptions = r.host_restores = 0;
        auto add = [&](const obs::MuxRequestExecStats& stats) {
            r.replica_id = stats.replica_id;
            r.computed_prefill_tokens += stats.computed_prefill_tokens;
            r.queue_ns += stats.queue_ns;
            r.prefill_ns += stats.prefill_ns;
            r.decode_ns += stats.decode_ns;
            r.decode_rounds += stats.decode_rounds;
            r.speculative_rounds += stats.spec_rounds;
            r.drafted_tokens += stats.drafted;
            r.accepted_tokens += stats.accepted;
            r.fallback_steps += stats.fallback_steps;
            r.preemptions += stats.preemptions;
            r.host_restores += stats.host_restores;
        };
        if (p)
            add(*p);
        else if (s.manifest.prefill_ms > 0)
            r.prefill_ns = static_cast<std::uint64_t>(s.manifest.prefill_ms * 1.e6);
        if (d) add(*d);
    }

    static Outcome completion_outcome(const RoutedRequestSession& s) {
        return s.trace.record.finish_reason == "cancelled" ? Outcome::Cancelled
                                                           : Outcome::Completed;
    }

    static void prepare_completion(RoutedRequestSession& s, std::string_view reason) {
        update_execution(s);
        auto& r         = s.trace.record;
        r.finish_reason = reason;
        stamp_result(s.trace, completion_outcome(s), 200);
        if (!s.count_only) {
            const bool direct = s.decision.mode == RouteMode::DirectUnified;
            if (!(direct ? s.end_stats : s.manifest.exec_stats) &&
                r.prompt_tokens >= r.cached_prompt_tokens)
                r.computed_prefill_tokens = r.prompt_tokens - r.cached_prompt_tokens;
            if (!r.ttft_ns) r.ttft_ns = r.e2e_ns;
            if (!r.decode_ns && r.committed_decode_tokens) r.decode_ns = r.e2e_ns - r.ttft_ns;
        }
    }

    void complete_and_erase_session(std::shared_ptr<RoutedRequestSession> s,
                                    Outcome outcome                 = Outcome::Cancelled,
                                    bool allow_normal_lease_release = false) {
        if (s->phase == Phase::Done) return;
        if (outcome == Outcome::Cancelled && s->trace.record.phase != "cancelled") {
            update_execution(*s);
            stamp_result(s->trace, outcome, 499, "cancelled", "client disconnected");
        }
        change_phase(*s, Phase::Done);
        release_session_resources(*s, allow_normal_lease_release);
        active_sessions.erase(s->trace.record.request_id);
        finish_request(s->trace, outcome);
    }

    void fail_session(const std::shared_ptr<RoutedRequestSession>& s, int http_status,
                      std::string_view err_type, std::string_view err_msg, bool cancel_upstream,
                      bool allow_normal_lease_release = false, std::string code = {},
                      std::string param = {}) {
        if (s->phase == RoutedRequestSession::Phase::Done) return;
        if (cancel_upstream && s->active_mux_sess && s->active_stream_id != 0) {
            (void)s->active_mux_sess->send_cancel(s->active_stream_id);
        }
        const auto outcome =
            s->stream->is_cancelled() ? Outcome::Cancelled : error_outcome(http_status, err_type);
        update_execution(*s);
        stamp_result(s->trace, outcome, outcome == Outcome::Cancelled ? 499 : http_status,
                     code.empty() ? err_type : std::string_view(code), err_msg);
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
                enqueue_sse(s, std::move(buf));
                release_session_resources(*s, allow_normal_lease_release);
                change_phase(*s, Phase::FlushingEnd);
                s->finish_pending = outcome;
                flush_client_writes(s, steady_now_ns());
                return;
            }
        }
        complete_and_erase_session(s, outcome, allow_normal_lease_release);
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
            complete_and_erase_session(s, *s->finish_pending);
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
            s->trace.record.ttft_ns = steady_now_ns() - s->trace.received_ns;
            ttft_hist.observe_ns(s->trace.record.ttft_ns);
        }
        s->completion_toks += static_cast<std::uint32_t>(count);
        ledger.update_active(s->trace.record.request_id, [&](auto& r) {
            r.ttft_ns = s->trace.record.ttft_ns;
            update_token_progress(r, *s);
        });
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

    void retry_decode(RoutedRequestSession& s) {
        ++s.trace.record.decode_retries;
        decode_retries_total.fetch_add(1, std::memory_order_relaxed);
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
                if (s->trace.record.decode_retries && lb.decode_slot != s->decision.decode_slot)
                    failovers_total.fetch_add(1, std::memory_order_relaxed);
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
                        if (alt.decode_slot != s->decision.decode_slot)
                            failovers_total.fetch_add(1, std::memory_order_relaxed);
                        s->decision = alt;
                        if (!is_pd && alt.mode == RouteMode::DisaggregatedPd) {
                            dispatch_phase1(s, now_ns);
                            return;
                        }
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


        const std::uint64_t mux_sid = dsess->session_id();
        const std::uint32_t dsid    = dsess->allocate_stream_id();
        s->active_mux_sess          = dsess;
        s->active_mux_sess_id       = mux_sid;
        s->active_stream_id         = dsid;
        change_phase(*s, is_pd ? Phase::WaitingImport : Phase::StreamingDecode);
        s->last_activity_ns = now_ns;
        stream_to_req[SessionStreamKey{mux_sid, dsid}] = s->trace.record.request_id;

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
        dreq.traceparent            = s->trace.record.trace_id;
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
        const auto payload = serve::encode_mux_decode_req(dreq);
        if (is_pd) s->import_start_ns = steady_now_ns();
        if (!dsess->send_frame(dsid, tag, payload)) {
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
            if (is_pd && s->trace.record.decode_retries < 2U) {
                s->excluded_decode_slots.push_back(s->decision.decode_slot);
                retry_decode(*s);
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
        change_phase(*s, Phase::WaitingPrefill);
        s->last_activity_ns         = now_ns;
        stream_to_req[SessionStreamKey{mux_sid, psid}] = s->trace.record.request_id;

        serve::MuxPrefillRequest preq;
        preq.require_exact_swa      = s->creq.require_exact_swa;
        preq.dispatch          = s->dispatch;
        preq.tokens            = s->prepared.token_ids;
        preq.namespace_id      = s->prepared.namespace_id;
        preq.max_output_tokens      = s->effective_output;
        preq.thinking_budget        = s->prepared.thinking_budget;
        preq.reasoning_close_tokens = s->prepared.reasoning_close_tokens;
        preq.traceparent            = s->trace.record.trace_id;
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
            s->trace.record.prefill_retries >= 2U) {
            return false;
        }
        if (exclude_p.has_value()) s->excluded_prefill_slots.push_back(*exclude_p);
        if (exclude_d.has_value()) s->excluded_decode_slots.push_back(*exclude_d);
        const auto next_dec = replica_router.route(make_route_request(*s, std::nullopt));
        if (next_dec.mode == router::RouteMode::Rejected) return false;
        ++s->trace.record.prefill_retries;
        prefill_retries_total.fetch_add(1, std::memory_order_relaxed);
        failovers_total.fetch_add(1, std::memory_order_relaxed);
        s->decision                    = next_dec;
        s->manifest                    = {};
        s->last_heartbeat_ns           = 0;
        s->prompt_tok_n                = static_cast<std::uint32_t>(s->prepared.token_ids.size());
        s->cached_prompt_tokens        = 0;
        s->lease_reserved              = false;
        s->lease_deadline_ns           = 0;
        s->import_start_ns             = 0;
        s->trace.record.pd_transfer_ns = 0;
        s->end_stats.reset();
        // The abandoned first token has already advanced the decoder before Imported.
        s->first_deltas.clear();
        s->pending_stream_logprobs.clear();
        s->token_logprobs.clear();
        if (!s->count_only) {
            if (s->binding && s->binding->fe)
                s->decoder = s->binding->fe->create_output_decoder(s->creq, &s->prepared);
            s->effective_output =
                output_capacity(s->creq, s->prepared, s->max_context, s->prompt_tok_n);
        }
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
        s->dispatched_ns = steady_now_ns();
        start_routed_session(s, now_ns);
    }

    void handle_start_session(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (s->stream->is_cancelled()) {
            complete_and_erase_session(s);
            return;
        }
        if (pending_admissions.empty() || s->creq.require_exact_swa) {
            const auto dec = replica_router.route(make_route_request(*s, std::nullopt));
            if (dec.reject_kind == RouteRejectKind::UnsupportedCapability) {
                fail_session(s, 422, "invalid_request_error", dec.reject_reason, false, false,
                             "unsupported_capability");
                return;
            }
            if (pending_admissions.empty() && dec.mode != router::RouteMode::Rejected) {
                admit_routed_session(s, dec, now_ns);
                return;
            }
            if (dec.mode == RouteMode::Rejected &&
                (!dec.transient_overload || config.max_pending_admissions == 0)) {
                fail_session(s, 503, "overloaded", dec.reject_reason, false, false, "overloaded");
                return;
            }
        }
        if (pending_admissions.size() >= config.max_pending_admissions) {
            fail_session(s, 503, "overloaded", "router admission queue full", false, false,
                         "overloaded");
            return;
        }
        s->stream->set_on_cancel([this]() { wake_delivery_for_admission(); });
        change_phase(*s, Phase::Queued);
        pending_admissions.push_back(PendingAdmission{s, now_ns});
    }

    void pump_pending_admissions(std::uint64_t now_ns) {
        if (pending_admissions.empty()) return;
        const std::uint64_t to_ns = effective_admission_timeout_ns();
        for (auto it = pending_admissions.begin(); it != pending_admissions.end();) {
            if (it->sess->stream->is_cancelled()) {
                complete_and_erase_session(it->sess);
                it = pending_admissions.erase(it);
                continue;
            }
            if (to_ns > 0 && now_ns > it->enqueued_ns && (now_ns - it->enqueued_ns) >= to_ns) {
                admission_queue_timeouts_total.fetch_add(1, std::memory_order_relaxed);
                fail_session(it->sess, 504, "queue_timeout", "router admission queue timeout",
                             false, false, "queue_timeout");
                it = pending_admissions.erase(it);
                continue;
            }
            ++it;
        }
        while (!pending_admissions.empty()) {
            auto& front = pending_admissions.front();
            if (front.sess->stream->is_cancelled()) {
                complete_and_erase_session(front.sess);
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
                    fail_session(s, 422, "invalid_request_error", dec.reject_reason, false, false,
                                 "unsupported_capability");
                else
                    fail_session(s, 503, "overloaded", dec.reject_reason, false, false,
                                 "overloaded");
                continue;
            }
            break;
        }
    }

    void start_routed_session(const std::shared_ptr<RoutedRequestSession>& s, std::uint64_t now_ns) {
        if (s->stream->is_cancelled()) {
            complete_and_erase_session(s);
            return;
        }
        active_sessions.emplace(s->trace.record.request_id, s);
        s->last_activity_ns = now_ns;

        const std::uint64_t rseq = s->trace.record.request_id;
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

    void handle_worker_frame_delivery(const std::shared_ptr<WorkerPeer>& peer,
                                      std::uint64_t session_id, net::MuxFrame& frame,
                                      std::uint64_t now_ns, std::uint64_t received_ns) {
        const SessionStreamKey key{session_id, frame.header.stream_id};
        const auto sit = stream_to_req.find(key);
        if (sit == stream_to_req.end()) {
            finish_detached(key, frame.header.tag);
            release_unmatched_manifest(peer, frame);
            return;
        }
        const std::uint64_t rseq = sit->second;
        if ((frame.header.flags & net::kMuxFlagEndStream) != 0) {
            stream_to_req.erase(sit);
        }
        const auto ait = active_sessions.find(rseq);
        if (ait == active_sessions.end()) {
            release_unmatched_manifest(peer, frame);
            return;
        }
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
                    !s->saw_first_token && !s->headers_written &&
                    s->trace.record.decode_retries < 2U &&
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
                    retry_decode(*s);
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
            release_unmatched_manifest(peer, frame);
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
                ledger.update_active(rseq, [&](auto& r) {
                    r.prompt_tokens        = s->prompt_tok_n;
                    r.cached_prompt_tokens = s->cached_prompt_tokens;
                });
                if (s->creq.stream && config.sse_heartbeat_interval_ms)
                    s->last_heartbeat_ns = now_ns;
            } catch (const std::exception& ex) {
                fail_session(s, 502, "bad_gateway", ex.what(), true);
            }
            return;
        }
        if (frame.header.tag == net::MuxTag::PrefillManifest) {
            if (s->phase != RoutedRequestSession::Phase::WaitingPrefill) {
                release_unmatched_manifest(peer, frame);
                return;
            }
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
            if (s->stream->is_cancelled()) {
                complete_and_erase_session(s, Outcome::Cancelled,
                                           /*allow_normal_lease_release=*/true);
                return;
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
            // Use the Imported frame arrival time, excluding delivery queue latency.
            const auto transfer_ns         = received_ns - s->import_start_ns;
            s->trace.record.pd_transfer_ns = transfer_ns;
            pd_transfer_hist.observe_ns(transfer_ns);
            change_phase(*s, Phase::StreamingDecode);
            if (s->import_outstanding) {
                const double elapsed_ms = static_cast<double>(transfer_ns) / 1.e6;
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
            s->end_stats = end_info.exec_stats;
            if (s->count_only) {
                s->prompt_tok_n = end_info.prompt_tokens;
                prepare_completion(*s, end_info.finish_reason);
                const bool sent = s->stream->send_response(net::HttpResponse{
                    200, "application/json", s->thdrs,
                    protocol::encode_input_count(s->creq.api, end_info.prompt_tokens)});
                complete_and_erase_session(s, sent ? completion_outcome(*s) : Outcome::Cancelled);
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
        prepare_completion(*s, comp.finish_reason);
        if (s->trace.return_metrics) comp.metrics = s->trace.record;
        try {
            protocol::store_response(response_store, s->creq, comp, s->emitter.response_output());
        } catch (const RequestError& ex) {
            const auto err = protocol::classify_request_error(ex);
            fail_session(s, err.http_status, err.error_type, err.message, false, true, err.code,
                         err.param);
            return;
        }

        if (s->creq.stream) {
            if (!s->stream->is_cancelled()) {
                std::string fin_buf;
                s->emitter.emit_finish(fin_buf, comp);
                enqueue_sse(s, std::move(fin_buf));
                change_phase(*s, Phase::FlushingEnd);
                s->finish_pending = completion_outcome(*s);
                flush_client_writes(s, now_ns);
            } else {
                complete_and_erase_session(s);
            }
            return;
        }

        const bool sent = !s->stream->is_cancelled() &&
                          s->stream->send_response(net::HttpResponse{
                              200, "application/json", s->thdrs,
                              protocol::encode_completion_response(s->creq.api, comp)});
        complete_and_erase_session(s, sent ? completion_outcome(*s) : Outcome::Cancelled);
    }

    void delivery_loop() {
        auto last_sample_ns      = started_ns;
        auto next_query_sweep_ns = started_ns;
        last_heartbeat_ns        = started_ns;
        sample_traffic(started_ns);
        while (!stop_flag.load(std::memory_order_acquire)) {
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
                case DeliveryEvent::Kind::Subscribe:
                    subscribers.push_back(std::move(*ev.subscriber));
                    break;
                case DeliveryEvent::Kind::StartSession:
                    if (ev.sess) handle_start_session(ev.sess, now_ns);
                    break;
                case DeliveryEvent::Kind::WorkerFrame:
                    handle_worker_frame_delivery(ev.peer, ev.session_id, ev.frame, now_ns,
                                                 ev.received_ns);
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

            delivery_drain_buf.clear();
            pump_pending_lease_releases(now_ns);
            pump_pending_admissions(now_ns);
            if (now_ns >= next_query_sweep_ns) {
                fail_queries(
                    [now_ns](const PendingQuery& q) {
                        return now_ns >= q.deadline_ns || q.stream->is_cancelled();
                    },
                    504);
                next_query_sweep_ns = now_ns + 15'000'000ULL;
            }
            if (now_ns - last_sample_ns >= 1'000'000'000ULL) {
                sample_traffic(now_ns);
                last_sample_ns = now_ns;
            }
            if (!subscribers.empty()) pump_subscribers(now_ns);

            // Sweep phase-specific timeouts (Prefill / Import / Inter-Token) and slow-client write timeout.
            const auto timeouts      = config_info();
            const auto prefill_to_ns = timeouts.prefill_timeout_ms * 1'000'000ULL;
            const auto import_to_ns  = timeouts.import_timeout_ms * 1'000'000ULL;
            const auto idle_to_ns    = timeouts.inter_token_timeout_ms * 1'000'000ULL;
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
        for (auto& item : pending_admissions)
            fail_session(item.sess, 503, "unavailable", "router stopped", false);
        // stop() drains all frontend producers before signalling delivery shutdown.
        std::vector<DeliveryEvent> pending;
        {
            std::lock_guard lk(delivery_mu);
            pending.swap(delivery_queue);
        }
        subscribers.clear();
        for (auto* queue : {&delivery_drain_buf, &pending}) {
            for (auto& ev : *queue)
                if (ev.kind == DeliveryEvent::Kind::StartSession && ev.sess)
                    complete_and_erase_session(ev.sess);
        }
        pending_admissions.clear();
        stream_to_req.clear();
    }

    // ---------- External HTTP/1.1 handling ----------

    bool is_ready() const noexcept {
        std::lock_guard lk(peers_mu);
        return ready_locked(*replica_router.snapshot());
    }

    bool ready_locked(const ClusterSnapshot& cluster) const noexcept {
        if (draining.load(std::memory_order_acquire)) return false;
        if (ha_role.load(std::memory_order_acquire) != RouterHaRole::Active) return false;
        // A conflicting handshake keeps the configured pool unready until removed.
        for (const auto& [_, peer] : peers)
            if (!peer->hello_received.load(std::memory_order_acquire)) return false;
        for (const auto& r : cluster.replicas) {
            if (!r.telemetry.healthy || r.telemetry.draining) continue;
            if (r.endpoint.role == ServingRole::Unified) return true;
            if (r.endpoint.role != ServingRole::PrefillOnly) continue;
            if (std::ranges::any_of(cluster.replicas, [&](const auto& d) {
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

    obs::RouterConfigInfo config_info() const {
        const auto fallback = config.upstream_timeout_ms;
        obs::RouterConfigInfo c;
        c.frontend_threads         = std::max(1U, config.frontend_threads);
        c.mux_connections_per_peer = std::max(1U, config.mux_connections_per_peer);
        c.max_pending_admissions   = static_cast<std::uint32_t>(config.max_pending_admissions);
        c.admission_queue_timeout_ms =
            static_cast<std::uint32_t>(effective_admission_timeout_ns() / 1'000'000);
        c.prefill_timeout_ms     = fallback ? fallback : config.prefill_timeout_ms;
        c.import_timeout_ms      = fallback ? fallback : config.import_timeout_ms;
        c.inter_token_timeout_ms = config.inter_token_timeout_ms ? config.inter_token_timeout_ms
                                                                 : (fallback ? fallback : 30000U);
        return c;
    }

    obs::RouterInfo router_info() const {
        obs::RouterInfo info;
        info.listen_host         = config.http.bind_host;
        info.listen_port         = http->port();
        info.started_unix_ms     = started_unix_ms;
        info.ha_role             = role_name(ha_role.load());
        info.configured_model_id = config.model_id;
        info.config              = config_info();
        {
            std::lock_guard lk(peers_mu);
            for (const auto& [id, binding] : models)
                info.models.push_back(
                    {id, context_limit_locked(binding), std::string(binding->fe->family_name())});
            for (const auto& [id, cw] : configured_workers) {
                auto& worker             = info.workers.emplace_back();
                worker.instance_id       = id;
                worker.host              = cw.ep.host;
                worker.port              = cw.ep.port;
                worker.role              = worker_role(cw.ep.role);
                worker.model_id          = cw.last_model.empty() ? cw.ep.model_id : cw.last_model;
                worker.locality          = cw.ep.locality;
                worker.incarnation_epoch = cw.ep.incarnation_epoch;
                if (const auto it = peers.find(id); it != peers.end()) {
                    const auto& peer      = *it->second;
                    worker.connected      = peer.pool->alive_sessions() != 0;
                    worker.hello_received = peer.hello_received.load();
                    if (worker.hello_received) {
                        worker.numeric_instance_id = peer.identity.instance_id;
                        worker.incarnation_epoch   = peer.identity.epoch;
                        worker.locality            = peer.ep.locality;
                        worker.static_info         = peer.static_info;
                    }
                }
            }
        }
        std::ranges::sort(info.models, {}, &obs::RouterModelInfo::id);
        std::ranges::sort(info.workers, {}, &obs::WorkerInfo::instance_id);
        return info;
    }

    obs::RequestCountsSnapshot request_counts() const {
        obs::RequestCountsSnapshot r;
        // Ingress and terminal accounting each change two atomics. Retry a concurrent
        // scrape caught between those operations without serializing request producers.
        do {
            r.total            = requests_total.load(std::memory_order_relaxed);
            r.active           = requests_active.load(std::memory_order_relaxed);
            r.completed        = requests_completed.load(std::memory_order_relaxed);
            r.cancelled        = requests_cancelled.load(std::memory_order_relaxed);
            r.failed           = requests_failed.load(std::memory_order_relaxed);
            r.rejected         = requests_rejected.load(std::memory_order_relaxed);
            r.queued           = pending_admissions_count.load(std::memory_order_relaxed);
            r.waiting_prefill  = waiting_prefill.load(std::memory_order_relaxed);
            r.waiting_import   = waiting_import.load(std::memory_order_relaxed);
            r.streaming_decode = streaming_decode.load(std::memory_order_relaxed);
        } while (r.total != r.active + r.completed + r.cancelled + r.failed + r.rejected ||
                 r.queued + r.waiting_prefill + r.waiting_import + r.streaming_decode > r.active);
        r.mux_errors = mux_errors.load(std::memory_order_relaxed);
        return r;
    }

    void populate_workers_locked(obs::RouterSnapshot& snap, const ClusterSnapshot& cluster) const {
        auto& totals = snap.cluster_totals;
        totals       = cluster_counters;
        snap.workers.reserve(configured_workers.size());
        for (const auto& replica : cluster.replicas) {
            const auto& ep = replica.endpoint;
            const auto it  = peers.find(ep.instance_id);
            if (it == peers.end()) continue;
            const auto& peer   = *it->second;
            auto& worker       = snap.workers.emplace_back();
            worker.instance_id = ep.instance_id;
            worker.host        = ep.host;
            worker.port        = ep.port;
            worker.role        = worker_role(ep.role);
            worker.model_id = ep.model_id.empty() ? configured_workers.at(ep.instance_id).last_model
                                                  : ep.model_id;
            worker.mux_sessions_alive = static_cast<std::uint32_t>(peer.pool->alive_sessions());
            if (auto session = peer.pool->pick_session())
                worker.mux_rtt_us = static_cast<double>(session->last_rtt_us());
            if (!worker.mux_sessions_alive || !peer.hello_received) continue;
            const auto& t                = replica.telemetry;
            const auto& r                = peer.last_rollup;
            worker.healthy               = t.healthy;
            worker.draining              = t.draining;
            worker.active_requests       = t.active_requests;
            worker.prefilling_requests   = r.prefilling_requests;
            worker.decoding_requests     = r.decoding_requests;
            worker.queued_requests       = r.queued_requests;
            worker.queued_prefill_tokens = t.queued_prefill_tokens;
            worker.importing_count       = t.importing_count;
            worker.active_export_leases  = t.active_export_leases;
            worker.pressure_ratio        = pressure(peer);
            worker.occupancy_ratio       = obs::ratio(r.device_live_bytes, r.device_usable_bytes);
            worker.device_avail_bytes =
                r.device_usable_bytes ? r.device_avail_bytes : t.device_avail_bytes;
            worker.device_evictable_bytes =
                r.device_usable_bytes ? r.device_evictable_bytes : t.device_evictable_bytes;
            worker.host_avail_bytes = r.host_usable_bytes ? r.host_avail_bytes : t.host_avail_bytes;
            worker.decode_step_ms   = t.decode_step_ms;
            worker.prefill_ms_per_token = t.prefill_ms_per_token;
            worker.graph_hit_rate =
                obs::ratio(r.graph_body_hits, r.graph_body_hits + r.graph_body_misses);
            worker.eplb_plans_committed   = r.eplb_plans_committed;
            worker.eplb_last_drift_cosine = r.eplb_last_drift_cosine;
            worker.router_prefill_active  = replica.router_prefill_active;
            worker.router_decode_active   = replica.router_decode_active;
            worker.router_leases          = replica.router_leases;
            snap.requests.promoting += r.promoting_requests;
            snap.requests.queued_prefill_tokens += t.queued_prefill_tokens;
            totals.device_usable_bytes += r.device_usable_bytes;
            totals.device_live_bytes += r.device_live_bytes;
            totals.device_avail_bytes += r.device_avail_bytes;
            totals.peak_pressure_ratio =
                std::max(totals.peak_pressure_ratio, worker.pressure_ratio);
        }
        // Keep offline targets visible to dashboards and worker_up until removed from discovery.
        for (const auto& [id, cw] : configured_workers) {
            if (peers.contains(id)) continue;
            auto& worker       = snap.workers.emplace_back();
            worker.instance_id = id;
            worker.host        = cw.ep.host;
            worker.port        = cw.ep.port;
            worker.role        = worker_role(cw.ep.role);
            worker.model_id    = cw.last_model.empty() ? cw.ep.model_id : cw.last_model;
        }
    }

    obs::RouterSnapshot router_snapshot(bool compact) const {
        obs::RouterSnapshot snap;
        snap.monotonic_ns      = steady_now_ns();
        snap.timestamp_unix_ms = unix_now_ms();
        snap.uptime_seconds    = static_cast<double>(snap.monotonic_ns - started_ns) / 1.e9;
        snap.latest_event_seq  = events.latest_seq();
        snap.requests          = request_counts();
        snap.routing           = replica_router.routing_stats();
        snap.routing.prefill_retries_total = prefill_retries_total.load(std::memory_order_relaxed);
        snap.routing.decode_retries_total  = decode_retries_total.load(std::memory_order_relaxed);
        snap.routing.failovers_total       = failovers_total.load(std::memory_order_relaxed);
        snap.routing.admission_queue_timeouts_total =
            admission_queue_timeouts_total.load(std::memory_order_relaxed);
        {
            std::lock_guard lk(peers_mu);
            const auto cluster     = replica_router.snapshot();
            snap.instance.ha_role  = role_name(ha_role.load());
            snap.instance.draining = draining.load();
            snap.instance.ready    = ready_locked(*cluster);
            for (const auto& [id, _] : models) snap.instance.models.push_back(id);
            snap.window_10s = window.rates();
            populate_workers_locked(snap, *cluster);
        }
        if (!compact) snap.pd_bandwidth_matrix = replica_router.bandwidth_matrix_snapshot();
        std::ranges::sort(snap.instance.models);
        std::ranges::sort(snap.workers, {}, &obs::WorkerLiveSummary::instance_id);
        return snap;
    }

    obs::ShutdownSummary shutdown_summary() const {
        obs::ShutdownSummary summary;
        const auto counts          = request_counts();
        summary.service            = "router";
        summary.uptime_seconds     = static_cast<double>(steady_now_ns() - started_ns) / 1.e9;
        summary.completed_requests = counts.completed;
        summary.cancelled_requests = counts.cancelled;
        summary.failed_requests    = counts.failed;
        summary.rejected_requests  = counts.rejected;
        std::lock_guard lk(peers_mu);
        summary.computed_prefill_tokens     = cluster_counters.computed_prefill_tokens;
        summary.reused_prompt_tokens        = cluster_counters.reused_prompt_tokens;
        summary.committed_decode_tokens     = cluster_counters.committed_decode_tokens;
        summary.spec_drafts_proposed        = cluster_counters.spec_drafts_proposed;
        summary.spec_drafts_accepted        = cluster_counters.spec_drafts_accepted;
        summary.lifetime_max_pressure_ratio = lifetime_max_pressure;
        summary.preemptions                 = cluster_counters.preemptions;
        return summary;
    }

    void sample_traffic(std::uint64_t now_ns) {
        std::uint64_t tokens;
        {
            std::lock_guard lk(peers_mu);
            window_counters.monotonic_ns = now_ns;
            window.record(window_counters);
            tokens =
                window_counters.computed_prefill_tokens + window_counters.committed_decode_tokens;
        }
        const auto period = config.status_log_interval_sec * 1'000'000'000ULL;
        if (!period || now_ns - last_heartbeat_ns < period) return;
        last_heartbeat_ns = now_ns;
        const auto total  = requests_total.load(std::memory_order_relaxed);
        if (total == last_heartbeat_requests && tokens == last_heartbeat_tokens &&
            !requests_active.load(std::memory_order_relaxed))
            return;
        last_heartbeat_requests = total;
        last_heartbeat_tokens   = tokens;
        const auto snap         = router_snapshot(true);
        obs::HeartbeatSnapshot hb;
        hb.service             = "router";
        hb.running_requests    = snap.requests.active;
        hb.prefilling_requests = snap.requests.waiting_prefill;
        hb.decoding_requests   = snap.requests.streaming_decode;
        hb.queued_requests     = snap.requests.queued;
        hb.workers_total       = snap.workers.size();
        for (const auto& worker : snap.workers)
            if (worker.healthy) ++hb.workers_up;
        hb.window                 = snap.window_10s;
        hb.arena_live_bytes       = snap.cluster_totals.device_live_bytes;
        hb.arena_usable_bytes     = snap.cluster_totals.device_usable_bytes;
        hb.pressure_ratio         = snap.cluster_totals.peak_pressure_ratio;
        hb.speculative_enabled    = snap.cluster_totals.spec_drafts_proposed != 0;
        const log::Field fields[] = {
            {"workers_up", hb.workers_up},
            {"workers_total", hb.workers_total},
            {"running_requests", hb.running_requests},
            {"queued_requests", hb.queued_requests},
            {"prefilling_requests", hb.prefilling_requests},
            {"decoding_requests", hb.decoding_requests},
            {"waiting_import", snap.requests.waiting_import},
            {"requests_total", snap.requests.total},
            {"prefill_tokens_per_second", hb.window.prefill_tokens_per_second},
            {"decode_tokens_per_second", hb.window.decode_tokens_per_second},
            {"average_decode_batch", hb.window.average_decode_batch},
            {"step_cadence_ms", hb.window.step_cadence_ms},
            {"prefix_cache_hit_ratio", hb.window.prefix_cache_hit_ratio},
            {"speculative_acceptance_rate", hb.window.speculative_acceptance_rate},
            {"pressure_ratio", hb.pressure_ratio}};
        events.publish_and_log(log::Level::Info, "router", "heartbeat",
                               obs::format_heartbeat_pretty(hb), fields);
    }

    // A drilldown never occupies a frontend thread while waiting for another process.
    // The response, timeout and disconnect paths each take ownership by erasing the query.
    void fail_queries(auto matches, int status) {
        std::vector<PendingQuery> failures;
        {
            std::lock_guard lk(queries_mu);
            for (auto it = pending_queries.begin(); it != pending_queries.end();) {
                if (!matches(it->second)) {
                    ++it;
                    continue;
                }
                failures.push_back(std::move(it->second));
                it = pending_queries.erase(it);
            }
        }
        for (auto& query : failures) {
            const auto message = status == 504 ? "worker query timed out" : "worker disconnected";
            query.stream->send_response(
                query.api.error({status, "upstream_error", "upstream_error", message}));
        }
    }

    void resolve_query(std::uint64_t session_id, std::span<const std::byte> payload) {
        serve::MuxObsQueryResp response;
        try {
            response = serve::decode_mux_obs_query_resp(payload);
        } catch (const std::exception&) {
            mux_errors.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        std::unique_lock lk(queries_mu);
        const auto it = pending_queries.find(response.query_id);
        if (it == pending_queries.end() || it->second.session_id != session_id) return;
        auto query = std::move(it->second);
        pending_queries.erase(it);
        lk.unlock();
        query.stream->send_response({response.http_status, "application/json", query.api.headers(),
                                     std::move(response.body)});
    }

    void query_worker(const net::HttpRequest& req, const HttpApi& api,
                      const std::shared_ptr<net::ResponseStream>& stream) {
        using Kind       = serve::MuxObsQueryKind;
        const bool admin = req.method == "POST";
        const auto tail =
            std::string_view(req.path).substr(admin ? std::string_view("/admin/workers/").size()
                                                    : std::string_view("/obs/workers/").size());
        const auto slash    = tail.find('/');
        const auto endpoint = slash == tail.npos ? std::string_view{} : tail.substr(slash);
        const std::string id(tail.substr(0, slash));
        Kind kind    = Kind::Info;
        bool enabled = false;
        if (admin && endpoint == "/step-timing") {
            const auto doc  = json::Doc::parse(req.body);
            const auto flag = doc.root().find("enabled").try_bool();
            if (!flag || doc.root().size() != 1)
                throw std::invalid_argument("expected a boolean enabled field");
            enabled = *flag;
        } else if (!admin && endpoint == "/info") {
            kind = Kind::Info;
        } else if (!admin && endpoint == "/snapshot") {
            kind = compact_detail(req.query) ? Kind::SnapshotCompact : Kind::Snapshot;
        } else if (!admin && endpoint == "/requests") {
            kind = Kind::Requests;
        } else if (!admin && endpoint == "/events/recent") {
            kind = Kind::EventsRecent;
        } else {
            stream->send_response(api.error({404, "not_found", "not_found", "unknown endpoint"}));
            return;
        }

        std::shared_ptr<net::MuxSession> session;
        std::uint64_t query_id = 0;
        bool known             = false;
        {
            std::lock_guard peers_lock(peers_mu);
            known         = configured_workers.contains(id);
            const auto it = peers.find(id);
            if (it != peers.end() && it->second->hello_received)
                session = it->second->pool->pick_session();
            if (session) {
                std::lock_guard queries_lock(queries_mu);
                if (session->alive()) {
                    query_id = next_query_id++;
                    pending_queries.emplace(query_id,
                                            PendingQuery{session->session_id(),
                                                         steady_now_ns() + 5'000'000'000ULL,
                                                         it->second, stream, api});
                }
            }
        }
        if (!known) {
            stream->send_response(api.error({404, "not_found", "not_found", "unknown worker"}));
            return;
        }
        if (!query_id) {
            stream->send_response(api.error({503, "unavailable", "unavailable", "worker offline"}));
            return;
        }
        const auto tag     = admin ? net::MuxTag::SetStepTiming : net::MuxTag::ObsQueryReq;
        const auto payload = admin ? serve::encode_mux_set_step_timing({query_id, enabled})
                                   : serve::encode_mux_obs_query_req({query_id, kind, req.query});
        if (!session->send_frame(0, tag, payload)) {
            {
                std::lock_guard lk(queries_mu);
                if (!pending_queries.erase(query_id)) return;
            }
            stream->send_response(
                api.error({503, "unavailable", "unavailable", "worker send failed"}));
        }
    }

    void subscribe(const net::HttpRequest& req, const HttpApi& api,
                   const std::shared_ptr<net::ResponseStream>& stream) {
        const auto last        = req.header("last-event-id");
        const auto since       = last ? query_number(*last) : 0;
        std::size_t replay     = last ? obs::EventHub::kQueueFrames : 0;
        std::uint64_t interval = 0;
        query_params(req.query, [&](auto key, auto value) {
            if (key == "replay")
                replay = query_number(value);
            else if (key == "heartbeat_ms") {
                const auto ms = query_number<std::uint32_t>(value);
                interval      = ms ? std::max(500U, ms) * 1'000'000ULL : 0;
            } else
                throw std::invalid_argument("unknown event stream option");
        });
        auto sub = events.subscribe(since, replay);
        if (!sub) {
            stream->send_response(
                api.error({503, "overloaded", "overloaded", "event stream limit reached"}));
            return;
        }
        if (!stream->write_headers(200, "text/event-stream", api.headers())) return;
        stream->set_on_cancel([sub] { sub->close(); });
        DeliveryEvent ev;
        ev.kind       = DeliveryEvent::Kind::Subscribe;
        const auto period = interval ? interval : 15'000'000'000ULL;
        ev.subscriber     = std::make_unique<EventStream>(
            EventStream{stream, std::move(sub), period, steady_now_ns() + period, interval != 0});
        push_event(std::move(ev));
    }

    void pump_subscribers(std::uint64_t now_ns) {
        // begin_drain publishes its event before notifying HTTP. Sample this once so an
        // overlapping drain can always be read from the journal before the stream ends.
        const bool finishing = http->is_draining();
        std::string heartbeat;
        std::erase_if(subscribers, [&](EventStream& sub) {
            auto drop = [&]() {
                sub.subscription->close();
                sub.stream->abort();
                return true;
            };
            if (sub.stream->is_cancelled() || sub.subscription->closed()) return drop();
            std::string frame;
            while (sub.subscription->try_pop(frame))
                if (sub.stream->try_write_chunk(std::move(frame)) != net::WriteStatus::Ok)
                    return drop();
            if (sub.subscription->closed()) return drop();
            if (finishing) {
                sub.subscription->close();
                sub.stream->finish();
                return true;
            }
            if (now_ns >= sub.next_heartbeat_ns) {
                if (sub.snapshots && heartbeat.empty())
                    heartbeat = "event: snapshot\ndata: " +
                                obs::encode_router_snapshot_json(router_snapshot(true), true) +
                                "\n\n";
                if (sub.stream->try_write_chunk(sub.snapshots ? heartbeat : ": keepalive\n\n") !=
                    net::WriteStatus::Ok)
                    return drop();
                sub.next_heartbeat_ns = now_ns + sub.interval_ns;
            }
            return false;
        });
    }

    std::string requests_json(std::string_view query) const {
        std::string_view state = "all";
        std::string_view ingress;
        std::size_t limit = 512;
        query_params(query, [&](auto key, auto value) {
            if (key == "state")
                state = value;
            else if (key == "limit")
                limit = query_number(value);
            else if (key == "ingress") {
                if (value != obs::ingress_name(obs::IngressKind::Router) &&
                    std::ranges::none_of(obs::kServeIngresses, [&](auto kind) {
                        return obs::ingress_name(kind) == value;
                    }))
                    throw std::invalid_argument("unknown ingress filter");
                ingress = value;
            } else
                throw std::invalid_argument("unknown request ledger option");
        });
        auto records    = ledger.query(state, limit, ingress);
        records.service = "router";
        const auto now  = unix_now_ms();
        for (auto& r : records.active)
            if (now >= r.started_unix_ms)
                r.elapsed_ms = static_cast<double>(now - r.started_unix_ms);
        return obs::encode_requests_ledger_json(records);
    }

    std::string recent_events_json(std::string_view query) const {
        std::size_t limit   = 64;
        std::uint64_t since = 0;
        query_params(query, [&](auto key, auto value) {
            if (key == "limit")
                limit = query_number(value);
            else if (key == "since_seq")
                since = query_number(value);
            else
                throw std::invalid_argument("unknown event history option");
        });
        const auto snap = events.recent_snapshot(limit, since);
        return obs::encode_events_recent_json(snap.events, snap.latest_seq, "router");
    }

    void handle_observability(net::HttpRequest req, const HttpApi& api,
                              const std::shared_ptr<net::ResponseStream>& stream) {
        try {
            if (req.path.starts_with("/obs/workers/") || req.path.starts_with("/admin/workers/")) {
                TaskPool::Task task = [this, req = std::move(req), api, stream] {
                    if (stream->is_cancelled()) return;
                    try {
                        query_worker(req, api, stream);
                    } catch (const std::exception& ex) {
                        stream->send_response(
                            api.error({400, "invalid_request_error", "invalid_query", ex.what()}));
                    }
                };
                if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted)
                    stream->send_response(
                        api.error({503, "overloaded", "overloaded", "router frontend queue full"}));
                return;
            }
            std::string body;
            if (req.path == "/obs/info") {
                body = obs::encode_router_info_json(router_info());
            } else if (req.path == "/obs/snapshot") {
                const bool compact = compact_detail(req.query);
                body = obs::encode_router_snapshot_json(router_snapshot(compact), compact);
            } else if (req.path == "/obs/requests") {
                body = requests_json(req.query);
            } else if (req.path == "/obs/events/recent") {
                body = recent_events_json(req.query);
            } else if (req.path == "/obs/events") {
                subscribe(req, api, stream);
                return;
            } else if (req.path == "/metrics") {
                const auto snap = router_snapshot(true);
                const obs::RouterPrometheusView view{snap,
                                                     ttft_hist.snapshot(),
                                                     tpot_hist.snapshot(),
                                                     e2e_hist.snapshot(),
                                                     queue_hist.snapshot(),
                                                     pd_transfer_hist.snapshot()};
                stream->send_response({200, "text/plain; version=0.0.4", api.headers(),
                                       obs::render_prometheus_metrics(view)});
                return;
            } else {
                stream->send_response(
                    api.error({404, "not_found", "not_found", "unknown endpoint"}));
                return;
            }
            stream->send_response({200, "application/json", api.headers(), std::move(body)});
        } catch (const std::invalid_argument& ex) {
            stream->send_response(
                api.error({400, "invalid_request_error", "invalid_query", ex.what()}));
        }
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
            std::string body;
            json::Writer w(body);
            w.begin_obj();
            w.key("ready");
            w.val_bool(ok);
            w.key("ha_role");
            w.val_str(role_name(ha_role.load()));
            w.key("draining");
            w.val_bool(draining.load());
            w.end_obj();
            stream->send_response(
                {ok ? 200 : 503, "application/json", api.headers(), std::move(body)});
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
        if ((req.method == "GET" && (req.path.starts_with("/obs/") || req.path == "/metrics")) ||
            (req.method == "POST" && req.path.starts_with("/admin/workers/"))) {
            handle_observability(std::move(req), api, stream);
            return;
        }
        if (req.method == "POST" && req.path == "/admin/promote") {
            change_role(RouterHaRole::Active);
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"role":"active"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/demote") {
            change_role(RouterHaRole::Standby);
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"role":"standby"})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            begin_drain();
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
            auto trace         = begin_request(req, api);
            TaskPool::Task tsk = [this, api, r = std::move(req), stream, trace]() mutable {
                prepare_and_dispatch(std::move(r), std::move(stream), api, std::move(trace));
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                frontend_error(trace, stream, api,
                               {503, "overloaded", "overloaded", "router frontend queue full"});
            }
            return;
        }
        stream->send_response(api.error({404, "not_found", "not_found", "unknown endpoint"}));
    }

    void prepare_and_dispatch(net::HttpRequest http_req,
                              std::shared_ptr<net::ResponseStream> stream, const HttpApi& api,
                              RequestTrace trace) {
        const auto frontend_start = steady_now_ns();
        trace.record.queue_ns     = frontend_start - trace.received_ns;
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
            frontend_error(trace, stream, api, protocol::classify_request_error(e));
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
        trace.record.model  = creq.model;
        trace.record.stream = creq.stream;
        if (!binding && !known) {
            frontend_error(trace, stream, api,
                           protocol::classify_request_error(RequestError(
                               RequestErrorKind::ModelNotFound, "unknown model: " + creq.model)));
            return;
        }
        if (!binding || !is_ready()) {
            frontend_error(trace, stream, api,
                           {503, "unavailable", "unavailable", "router not ready"});
            return;
        }
        ledger.update_active(trace.record.request_id, [&](auto& r) {
            r.model    = trace.record.model;
            r.stream   = trace.record.stream;
            r.queue_ns = trace.record.queue_ns;
        });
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
            trace.record.prompt_tokens = static_cast<std::uint32_t>(prepared.token_ids.size());
            if (count_only && !prepared.has_multimodal()) {
                trace.record.preprocess_ns = steady_now_ns() - frontend_start;
                const bool sent            = stream->send_response(net::HttpResponse{
                    200, "application/json", thdrs,
                    protocol::encode_input_count(creq.api, prepared.token_ids.size())});
                const auto outcome         = sent ? Outcome::Completed : Outcome::Cancelled;
                stamp_result(trace, outcome, sent ? 200 : 499);
                finish_request(trace, outcome);
                return;
            }
            if (!count_only) decoder = binding->fe->create_output_decoder(creq, &prepared);
        } catch (const std::exception& e) {
            frontend_error(trace, stream, api, protocol::classify_request_error(e));
            return;
        }

        if (stream->is_cancelled()) {
            frontend_error(trace, stream, api,
                           {499, "cancelled", "cancelled", "client disconnected"});
            return;
        }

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

        const auto rseq = trace.record.request_id;
        const std::string resp_id =
            (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" : "chatcmpl-") +
            id_boot_salt + "_" +
            std::to_string(next_resp_id.fetch_add(1, std::memory_order_relaxed));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));
        const std::optional<Hash128> warming_key =
            prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(prefix_keys.back());

        trace.record.preprocess_ns = steady_now_ns() - frontend_start;
        auto sess                  = std::make_shared<RoutedRequestSession>(
            std::move(trace), std::move(creq), std::move(prepared), std::move(decoder), binding,
            std::move(stream), thdrs, resp_id, now_ts, router::RouteDecision{}, block_toks, eff_bpb,
            kv_state_bytes, est_kv_bytes, warming_key, std::move(prefix_keys),
            std::move(alt_prefix_keys), std::move(mm_hashes));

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
    impl_->started_ns      = steady_now_ns();
    impl_->started_unix_ms = unix_now_ms();
    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->delivery_thread  = std::thread([this]() { impl_->delivery_loop(); });
    impl_->reconnect_thread = std::thread([this]() { impl_->reconnect_loop(); });
    impl_->http->start();
    impl_->events.publish({.component = "router", .event = "boot_completed"});
}

void RouterRuntime::begin_drain() { impl_->begin_drain(); }

bool RouterRuntime::wait_drained(std::chrono::milliseconds timeout) {
    return impl_->http->wait_drained(timeout);
}

void RouterRuntime::stop() {
    if (!impl_ || !impl_->mux_client) return;
    impl_->draining.store(true, std::memory_order_release);
    if (impl_->discovery) {
        impl_->discovery->set_on_change(nullptr);
        impl_->discovery.reset();
    }
    if (impl_->http) impl_->http->stop();
    impl_->frontend_pool.shutdown();
    impl_->fail_queries([](const auto&) { return true; }, 503);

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
    impl_->events.publish({.component   = "router",
                           .event       = "shutdown_summary",
                           .fields_json = obs::encode_shutdown_summary_json(shutdown_summary())});
}

obs::ShutdownSummary RouterRuntime::shutdown_summary() const { return impl_->shutdown_summary(); }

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

void RouterRuntime::set_ha_role(RouterHaRole role) noexcept { impl_->change_role(role); }

RouterHaRole RouterRuntime::ha_role() const noexcept {
    return impl_->ha_role.load(std::memory_order_acquire);
}

std::uint16_t RouterRuntime::port() const noexcept { return impl_->http->port(); }
bool RouterRuntime::ready() const noexcept { return impl_->is_ready(); }
router::ReplicaRouter& RouterRuntime::replica_router() noexcept { return impl_->replica_router; }

} // namespace ninfer::router
