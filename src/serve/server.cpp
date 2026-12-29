#include "ninfer/serve/server.h"
#include "ninfer/version.h"
#include "ninfer/frontend/grammar.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/engine/runtime.h"
#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/media/acquire.h"
#include "ninfer/model/pd_transfer.h"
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
#include <future>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::serve {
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

std::string finish_reason_str(engine::FinishReason r) {
    switch (r) {
    case engine::FinishReason::Eos: return "stop";
    case engine::FinishReason::Length: return "length";
    case engine::FinishReason::Cancelled: return "cancelled";
    case engine::FinishReason::PrefillExported: return "stop";
    case engine::FinishReason::Error: return "error";
    case engine::FinishReason::None: return "stop";
    }
    return "stop";
}

protocol::ApiErrorResponse engine_error(const engine::RequestDeltaEvent& ev,
                                        std::string_view type) {
    if (ev.error_kind)
        return protocol::classify_request_error(RequestError(*ev.error_kind, ev.error));
    if (ev.error.starts_with("decode_import_busy"))
        return {503, "decode_import_busy", "overloaded", ev.error};
    return {500, std::string(type), {}, ev.error.empty() ? "engine execution error" : ev.error};
}

MuxErrorPayload mux_error(const protocol::ApiErrorResponse& e) {
    return {e.http_status, e.error_type, e.message, e.code, e.param};
}

struct MuxStreamKey {
    std::uint64_t session_id = 0;
    std::uint32_t stream_id  = 0;
    bool operator==(const MuxStreamKey&) const noexcept = default;
};

struct MuxStreamKeyHash {
    using is_avalanching = void;
    std::size_t operator()(const MuxStreamKey& k) const noexcept {
        return static_cast<std::size_t>((k.session_id * 0x9E3779B97F4A7C15ULL) ^ k.stream_id);
    }
};

// Routes local/symmetric Device<->HostPinned arena DMA to ExecutionBackend::submit_arena_transfer,
// while preserving deterministic loopback completion for CPU-mock PD disaggregation tests.
class BackendTransferAdapter final : public engine::TransferSubmitter {
public:
    explicit BackendTransferAdapter(model::ExecutionBackend& backend) noexcept : backend_(backend) {}

    bool submit_copies(std::uint64_t transfer_id,
                       std::span<const context::TransferCopy> copies) override {
        return submit_copies_for_replica(transfer_id, 0U, copies);
    }

    bool submit_copies_for_replica(std::uint64_t transfer_id, std::uint32_t replica_idx,
                                   std::span<const context::TransferCopy> copies) override {
        if ((transfer_id & engine::PdCoordinator::kPdTransferIdBit) != 0ULL) {
            // Only pure-CPU mock unit tests (without PdInstanceLayout) use legacy loopback;
            // real GPU/distributed backends run genuine PD pulls via ExecutionBackend::submit_pd_transfer.
            if (backend_.pd_instance_layout().has_value()) { return false; }
            std::lock_guard lk(mu_);
            loopback_done_.push_back(transfer_id);
            return true;
        }
        return backend_.submit_arena_transfer(transfer_id, copies, replica_idx);
    }

    std::vector<std::uint64_t> poll_completed() override {
        auto done = backend_.poll_arena_transfers();
        std::lock_guard lk(mu_);
        if (!loopback_done_.empty()) {
            done.insert(done.end(), loopback_done_.begin(), loopback_done_.end());
            loopback_done_.clear();
        }
        return done;
    }

    bool request_release_export_lease(context::PeerId, std::uint64_t) override { return true; }

private:
    model::ExecutionBackend& backend_;
    std::mutex mu_;
    std::vector<std::uint64_t> loopback_done_;
};

bool header_requests_metrics(const net::HttpRequest& req) noexcept {
    if (const auto v = req.header("x-ninfer-metrics"); v.has_value()) {
        return *v == "1" || *v == "true" || *v == "TRUE" || *v == "yes";
    }
    return false;
}

std::string role_name(ServingRole r) {
    switch (r) {
    case ServingRole::PrefillOnly: return "prefill";
    case ServingRole::DecodeOnly: return "decode";
    case ServingRole::Unified: return "unified";
    }
    return "unified";
}

} // namespace

struct ServeStepObserver final : public engine::StepObserver {
    explicit ServeStepObserver(std::uint32_t max_batch_capacity) : table(max_batch_capacity) {}

    obs::StepMetricsTable table;

    void on_step_committed(const obs::StepCommitRecord& record) override {
        table.record_commit(record);
    }

    void on_preempt(model::RequestId, std::uint32_t) override { table.notify_preemption(); }
};

struct ServingRuntime::Impl {
    // Direct HTTP session driven strictly on delivery_thread (zero blocking of frontend/RT threads).
    struct DirectRequestSession {
        model::RequestId req_id = 0;
        protocol::CanonicalRequest creq;
        std::string resp_id;
        std::int64_t created_ts            = 0;
        std::uint32_t prompt_tokens        = 0;
        std::uint32_t completion_toks      = 0;
        std::uint32_t cached_prompt_tokens = 0;
        std::shared_ptr<net::ResponseStream> stream;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        protocol::SseStreamEmitter emitter;
        std::vector<net::HttpHeader> thdrs;
        std::vector<protocol::TokenLogprobEntry> token_logprobs;
        std::vector<protocol::TokenLogprobEntry> pending_stream_logprobs;
        std::deque<std::string> pending_writes;
        std::size_t pending_bytes          = 0;
        std::uint64_t backpressure_since_ns = 0;
        std::uint64_t received_ns           = 0;
        std::uint64_t started_ns            = 0;
        std::uint64_t first_token_ns        = 0;
        std::string trace_id{};
        bool return_metrics                 = false;
        std::uint64_t last_heartbeat_ns     = 0;
        bool recorded_ttft                  = false;
        bool headers_written                = false;
        bool finish_pending                 = false;
        bool engine_done                    = false;

        DirectRequestSession(model::RequestId id, protocol::CanonicalRequest req, std::string rid,
                             std::int64_t ts, std::uint32_t pt, std::uint64_t recv_ns,
                             std::uint64_t submit_ns, std::string tid, bool want_metrics,
                             std::shared_ptr<net::ResponseStream> st,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             std::vector<net::HttpHeader> hdrs)
            : req_id(id), creq(std::move(req)), resp_id(std::move(rid)), created_ts(ts),
              prompt_tokens(pt), stream(std::move(st)), decoder(std::move(dec)),
              emitter(creq.api, resp_id, creq.model, created_ts, creq.include_usage),
              thdrs(std::move(hdrs)), received_ns(recv_ns), started_ns(submit_ns),
              trace_id(std::move(tid)), return_metrics(want_metrics) {
            emitter.set_response_context(creq);
        }
    };

    // Mux worker request session driven strictly on delivery_thread.
    struct MuxRequestSession {
        enum class Mode : std::uint8_t { Prefill, Decode, Unified };
        enum class State { Pending, Submitted, Cancelled };
        std::atomic<State> state{State::Pending};

        bool cancelled() const { return state.load() == State::Cancelled; }
        Mode mode               = Mode::Unified;
        model::RequestId req_id = 0;
        std::uint64_t sess_id   = 0;
        std::uint32_t stream_id = 0;
        std::shared_ptr<net::MuxSession> sess;
        std::uint64_t namespace_id = 0;
        std::uint64_t lora_id      = 0;
        std::vector<TokenId> prompt_tokens;
        std::vector<context::MultimodalTag> mm_tags;
        context::PeerId decode_peer{};
        router::PrefillDispatch dispatch{};
        std::chrono::steady_clock::time_point started_at;
        std::optional<TokenId> first_token{};
        std::optional<model::TokenLogprob> first_token_logprob{};
        std::uint32_t completion_toks      = 0;
        std::uint32_t cached_prompt_tokens = 0;
    };

    struct DeliveryItem {
        enum class Kind : std::uint8_t {
            RegisterDirect,
            RegisterMux,
            UpdateMuxPrompt,
            UnregisterMux,
            EngineDeltas,
            PdImported,
            Writable,
            ClientCancel,
            MuxSessionClosed,
            PrefixDeltas,
            BroadcastDrain,
        };
        Kind kind               = Kind::Writable;
        model::RequestId req_id = 0;
        std::uint64_t sess_id   = 0;
        std::shared_ptr<DirectRequestSession> direct_sess;
        std::shared_ptr<MuxRequestSession> mux_sess;
        std::vector<TokenId> prompt_tokens;
        std::vector<context::MultimodalTag> mm_tags;
        std::vector<engine::RequestDeltaEvent> deltas;
        std::vector<context::PrefixDelta> prefix_deltas;
        bool prefix_overflowed = false;
    };

    ServingConfig config;
    media::VisionHostBudget vision_budget{config.max_vision_host_bytes};
    model::ExecutionBackend& backend_ref;
    std::unique_ptr<BackendTransferAdapter> default_transfer;
    ServeStepObserver step_observer;
    engine::EngineRuntime engine_rt;
    std::unique_ptr<frontend::TextFrontend> frontend;
    std::unique_ptr<frontend::FrontendGrammarCompiler> grammar_compiler;
    protocol::InMemoryResponseStore response_store;
    TaskPool frontend_pool;
    std::unique_ptr<net::HttpServer> http;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> draining{false};
    std::atomic<std::uint64_t> next_req_id{1};
    const std::string response_salt =
        std::to_string(steady_now_ns() ^ (std::uint64_t{std::random_device{}()} << 32U)) + "_";
    std::atomic<std::uint64_t> next_resp_id{1};
    std::atomic<std::uint64_t> requests_total{0};
    std::atomic<std::uint64_t> requests_active{0};
    std::atomic<std::uint64_t> requests_completed{0};
    std::atomic<std::uint64_t> requests_cancelled{0};
    std::atomic<std::uint64_t> requests_failed{0};
    std::atomic<std::uint64_t> mux_requests_active{0};
    std::atomic<double> lifetime_peak_kv_utilization{0.0};
    std::uint64_t started_monotonic_ns{0};
    mutable std::mutex boot_mu;
    std::optional<obs::BootReport> boot_report;
    mutable std::mutex window_mu;
    obs::RollingWindow rolling_window{64};
    std::uint64_t last_window_sample_ns    = 0;
    std::uint64_t last_status_log_ns       = 0;
    std::uint64_t last_status_completed    = 0;
    mutable std::mutex mux_drain_mu;
    std::condition_variable mux_drain_cv;
    mutable std::mutex step_ewma_mu;
    mutable std::uint64_t last_step_count_sample = 0;
    mutable std::uint64_t last_step_sample_ns    = 0;
    mutable double observed_step_ms              = 5.0;
    std::uint64_t last_prefill_tokens            = 0;
    std::uint64_t last_prefill_busy_ns           = 0;
    double ewma_prefill_tokens_per_ms            = 0.0;
    std::atomic<std::uint64_t> tokens_generated{0};
    protocol::AtomicLatencyHistogram ttft_hist;
    protocol::AtomicLatencyHistogram tpot_hist;
    protocol::AtomicLatencyHistogram e2e_hist;
    std::atomic<std::uint64_t> disconnect_rx{0};

    mutable std::mutex trace_mu;
    std::string last_traceparent;

    // Connected router Mux sessions (guarded by mux_mu).
    mutable std::mutex mux_mu;
    FlatMap<std::uint64_t, std::shared_ptr<net::MuxSession>> mux_sessions;
    FlatMap<MuxStreamKey, std::shared_ptr<MuxRequestSession>, MuxStreamKeyHash> mux_stream_to_req;

    // Delivery queue & dedicated delivery thread (strict single-owner of Direct & Mux sessions!).
    std::mutex delivery_mu;
    std::condition_variable delivery_cv;
    std::vector<DeliveryItem> delivery_queue;
    std::vector<DeliveryItem> delivery_drain_buf;
    std::thread delivery_thread;

    // Owned exclusively by delivery_thread!
    FlatMap<model::RequestId, std::shared_ptr<DirectRequestSession>> direct_sessions;
    FlatMap<model::RequestId, std::shared_ptr<MuxRequestSession>> mux_requests;
    std::uint64_t last_telemetry_push_ns = 0;
    FlatMap<std::uint64_t, router::PrefillDispatch> prefill_acks;

    static engine::EngineRuntimeConfig make_rt_config(const ServingConfig& cfg) {
        engine::EngineRuntimeConfig rc;
        rc.engine    = cfg.engine;
        rc.pacer     = cfg.pacer;
        rc.idle_wait = std::chrono::microseconds{200};
        return rc;
    }

    struct PendingPdConnect {
        std::promise<MuxPdConnectResp> resp_promise;
    };
    struct SingleFlightConnect {
        std::shared_future<std::string> done;
    };
    std::mutex pd_conn_mu;
    std::atomic<std::uint64_t> next_pd_conn_req_id{1};
    std::unordered_map<std::uint64_t, std::shared_ptr<PendingPdConnect>> pending_pd_connects;
    std::map<context::PeerId, std::shared_ptr<SingleFlightConnect>> inflight_pd_handshakes;
    std::map<context::PeerId, std::vector<std::byte>> prefill_caps;

    // Ensures all required (dst_rank, src_rank, tier) PD links between local D and remote P
    // are connected in 1 single RTT via Router Mux (Single-Flight deduped across concurrent requests).
    std::string ensure_pd_connected(const std::shared_ptr<net::MuxSession>& sess,
                                    context::PeerId prefill_peer,
                                    const model::PdInstanceLayout& src_layout,
                                    const model::PdContextManifest& mf,
                                    std::span<const std::byte> caps) {
        const auto dst_opt = backend_ref.pd_instance_layout();
        if (!dst_opt.has_value()) { return "local backend lacks PdInstanceLayout"; }
        const auto& dst_layout = *dst_opt;

        // Collect all unique (dst_rank, src_rank, tier) pairs needed across all local replicas.
        std::set<std::tuple<std::uint32_t, std::uint32_t, context::StorageTier>> needed;
        const std::uint32_t dst_dp = std::max(1U, dst_layout.topology.config.dp_size);
        const bool inc_draft =
            mf.has_draft_context && (dst_layout.draft_abi_hash != Hash128{}) &&
            (mf.draft_abi_hash == dst_layout.draft_abi_hash);
        for (std::uint32_t dr = 0; dr < dst_dp; ++dr) {
            model::PdRemapCompileOptions copts{};
            copts.src_replica_id = mf.src_replica_id;
            copts.dst_replica_id = dr;
            copts.include_draft  = inc_draft;
            if (mf.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
                copts.state_transfer_mode = model::PdStateTransferMode::EncoderRegion1Only;
                copts.bridge_row_bytes    = config.engine.model_spec.bridge_row_bytes;
            }
            const auto plan      = model::compile_pd_remap(src_layout, dst_layout, copts);
            for (std::size_t i = 0; i < plan.bridge_sources.size(); ++i)
                needed.emplace(plan.dst_ranks[i], plan.bridge_sources[i],
                               context::StorageTier::Device);
            for (const auto& ops : plan.paged_ops) {
                for (const auto& rop : ops) {
                    needed.emplace(rop.dst_rank, rop.src_rank, rop.dst_tier);
                }
            }
            for (const auto& ops : plan.state_ops) {
                for (const auto& rop : ops) {
                    needed.emplace(rop.dst_rank, rop.src_rank, rop.dst_tier);
                }
            }
        }

        auto find_unconnected = [&]() {
            std::vector<std::tuple<std::uint32_t, std::uint32_t, context::StorageTier>> miss;
            for (const auto& tup : needed) {
                const auto [dr, sr, tier] = tup;
                const model::PdPeerHandle rp{prefill_peer.instance_id,
                                             prefill_peer.incarnation_epoch, sr};
                if (!backend_ref.pd_is_peer_connected(dr, rp, tier)) { miss.push_back(tup); }
            }
            return miss;
        };

        for (;;) {
            if (find_unconnected().empty()) { return {}; }

            std::shared_future<std::string> wait_fut;
            std::shared_ptr<std::promise<std::string>> leader_prom;
            {
                std::lock_guard lk(pd_conn_mu);
                if (auto it = inflight_pd_handshakes.find(prefill_peer);
                    it != inflight_pd_handshakes.end()) {
                    wait_fut = it->second->done;
                } else {
                    leader_prom = std::make_shared<std::promise<std::string>>();
                    auto sf     = std::make_shared<SingleFlightConnect>();
                    sf->done    = leader_prom->get_future().share();
                    wait_fut    = sf->done;
                    inflight_pd_handshakes[prefill_peer] = std::move(sf);
                }
            }

            if (!leader_prom) {
                if (auto wait_err = wait_fut.get(); !wait_err.empty()) { return wait_err; }
                continue;
            }

            std::string err;
            try {
                const auto missing = find_unconnected();
                std::map<context::StorageTier, std::vector<std::string>> excluded;
                for (unsigned attempt = 0; !missing.empty() && attempt < 2; ++attempt) {
                    MuxPdConnectReq creq{};
                    creq.connect_req_id      = next_pd_conn_req_id.fetch_add(1U, std::memory_order_relaxed);
                    creq.prefill_instance_id = prefill_peer.instance_id;
                    creq.prefill_epoch       = prefill_peer.incarnation_epoch;
                    creq.decode_instance_id  = config.numeric_instance_id;
                    creq.decode_epoch        = config.incarnation_epoch;
                    std::vector<model::PdHandshake> batch;
                    std::map<context::StorageTier, std::string> filters;
                    for (const auto& [dr, sr, tier] : missing) {
                        if (!caps.empty() && !filters.contains(tier)) {
                            filters[tier] = backend_ref.pd_select_preferred_backend(tier, caps, excluded[tier]);
                        }
                        batch.push_back({dr, {config.numeric_instance_id, config.incarnation_epoch, dr},
                                         {prefill_peer.instance_id, prefill_peer.incarnation_epoch, sr},
                                         tier, filters[tier]});
                    }
                    struct Offers {
                        model::ExecutionBackend& backend;
                        std::span<model::PdHandshake> pending;
                        ~Offers() {
                            for (const auto& h : pending) {
                                try { backend.pd_abort_pending_offer(h.local_rank, h.remote, h.tier); }
                                catch (const std::exception& ex) {
                                    log::warn("serve_pd", std::string("offer cleanup failed: ") + ex.what());
                                }
                            }
                        }
                    } offers{backend_ref, batch};
                    backend_ref.pd_prepare_connect_offers(batch);
                    for (auto& h : batch) {
                        creq.entries.push_back({h.local_rank, h.remote.global_rank, h.tier, std::move(h.blob)});
                    }

                    auto frame = encode_mux_pd_connect_req(creq);
                    auto pending = std::make_shared<PendingPdConnect>();
                    auto rfut    = pending->resp_promise.get_future();
                    {
                        std::lock_guard lk(pd_conn_mu);
                        pending_pd_connects[creq.connect_req_id] = pending;
                    }
                    if (!sess->send_frame(0U, net::MuxTag::PdConnectReq, frame)) {
                        std::lock_guard lk(pd_conn_mu);
                        pending_pd_connects.erase(creq.connect_req_id);
                        throw std::runtime_error("failed to send PdConnectReq over Mux");
                    }
                    if (rfut.wait_for(std::chrono::seconds(15)) != std::future_status::ready) {
                        std::lock_guard lk(pd_conn_mu);
                        pending_pd_connects.erase(creq.connect_req_id);
                        throw std::runtime_error("PdConnectResp timed out after 15s");
                    }
                    auto resp = rfut.get();
                    if (!resp.ok) {
                        if (attempt == 0 && !caps.empty()) {
                            for (auto& [tier, name] : filters) excluded[tier].push_back(name);
                            log::warn("serve_pd", "peer rejected first PD offer: " + resp.error);
                            continue;
                        }
                        throw std::runtime_error("remote P rejected PdConnectReq: " + resp.error);
                    }
                    if (resp.entries.size() != batch.size())
                        throw std::runtime_error("incomplete PD connect response");
                    for (std::size_t i = 0; i < batch.size(); ++i) {
                        auto& e = resp.entries[i];
                        auto& h = batch[i];
                        if (e.dst_rank != h.local_rank || e.src_rank != h.remote.global_rank || e.tier != h.tier)
                            throw std::runtime_error("mismatched PD connect response");
                        h.blob = std::move(e.blob);
                    }
                    backend_ref.pd_connect_peers(batch);
                    offers.pending = {};
                    for (const auto& h : batch)
                        log::info("serve_pd", "PD link established dst_rank=" + std::to_string(h.local_rank) +
                                  " <- P(" + std::to_string(prefill_peer.instance_id) +
                                  ":r" + std::to_string(h.remote.global_rank) + ") backend=" + h.backend_filter);
                    break;
                }
            } catch (const std::exception& ex) {
                err = ex.what();
            }
            {
                std::lock_guard lk(pd_conn_mu);
                inflight_pd_handshakes.erase(prefill_peer);
            }
            leader_prom->set_value(err);
            return err;
        }
    }

    void observe_peak_kv(double util) noexcept {
        double prev = lifetime_peak_kv_utilization.load(std::memory_order_relaxed);
        while (util > prev && !lifetime_peak_kv_utilization.compare_exchange_weak(
                                  prev, util, std::memory_order_relaxed)) {}
    }

    static std::uint32_t step_table_capacity(const ServingConfig& cfg) noexcept {
        const std::uint32_t per_rep =
            std::max<std::uint32_t>(1U, std::max(cfg.engine.scheduler.max_batch_size,
                                                 cfg.engine.model_spec.max_batch_size));
        const std::uint32_t reps = std::max<std::uint32_t>(
            1U, static_cast<std::uint32_t>(cfg.engine.topology.config.dp_size));
        return std::min<std::uint32_t>(4096U, std::max<std::uint32_t>(256U, per_rep * reps));
    }

    Impl(ServingConfig cfg, model::ExecutionBackend& backend,
         std::unique_ptr<frontend::TextFrontend> fe, text::GrammarCompiler* gc,
         engine::TransferSubmitter* transfer)
        : config(std::move(cfg)),
          backend_ref(backend),
          default_transfer(transfer ? nullptr : std::make_unique<BackendTransferAdapter>(backend)),
          step_observer(step_table_capacity(config)),
          engine_rt(make_rt_config(config), backend, gc,
                    transfer ? transfer : default_transfer.get(), &step_observer),
          frontend(std::move(fe)),
          grammar_compiler(gc ? frontend::FrontendGrammarRegistry::instance().create(
                                    frontend->family_name(), *gc, config.frontend_bootstrap.tokenizer_config_json)
                              : nullptr),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {},
                                        {}}),
          boot_report(config.boot_report) {
        engine_rt.set_event_callback([this](std::vector<engine::RequestDeltaEvent> evs) {
            if (evs.empty()) return;
            DeliveryItem item;
            item.kind   = DeliveryItem::Kind::EngineDeltas;
            item.deltas = std::move(evs);
            push_delivery(std::move(item));
        });
        engine_rt.set_pd_imported_callback([this](model::RequestId rid) {
            DeliveryItem item;
            item.kind   = DeliveryItem::Kind::PdImported;
            item.req_id = rid;
            push_delivery(std::move(item));
        });
        engine_rt.set_prefix_delta_callback(
            [this](std::vector<context::PrefixDelta> deltas, bool overflowed) {
                if (deltas.empty() && !overflowed) return;
                DeliveryItem item;
                item.kind              = DeliveryItem::Kind::PrefixDeltas;
                item.prefix_deltas     = std::move(deltas);
                item.prefix_overflowed = overflowed;
                push_delivery(std::move(item));
            });

        http = std::make_unique<net::HttpServer>(
            config.http,
            [this](net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
                handle_http(std::move(req), std::move(stream));
            },
            [this](std::shared_ptr<net::MuxSession> sess) { handle_mux_upgrade(std::move(sess)); });
    }

    void push_delivery(DeliveryItem item) {
        {
            std::lock_guard lk(delivery_mu);
            delivery_queue.push_back(std::move(item));
        }
        delivery_cv.notify_one();
    }

    router::ReplicaTelemetry build_telemetry_from_snapshot(const engine::EngineRuntimeSnapshot& snap) {
        router::ReplicaTelemetry tel;
        tel.healthy  = snap.healthy && !draining.load(std::memory_order_acquire);
        tel.draining = draining.load(std::memory_order_acquire);
        tel.active_requests = static_cast<std::uint32_t>(
            requests_active.load(std::memory_order_relaxed) +
            mux_requests_active.load(std::memory_order_relaxed));
        tel.max_prefill_concurrency =
            std::max<std::uint32_t>(1U, config.engine.scheduler.max_batch_size);
        tel.queued_prefill_tokens  = snap.engine_stats.queued_prefill_tokens;
        tel.importing_count        = static_cast<std::uint32_t>(snap.pd_stats.active_imports);
        tel.max_concurrent_imports =
            std::max<std::uint32_t>(8U, config.engine.scheduler.max_batch_size);
        tel.active_export_leases = static_cast<std::uint32_t>(snap.pd_stats.active_export_leases);
        tel.max_export_leases =
            std::max<std::uint32_t>(64U, config.engine.scheduler.max_batch_size * 2U);
        if (config.engine.model_spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
            const auto slots = config.engine.bridge_pool_slots * engine_rt.replica_count();
            tel.max_concurrent_imports = std::min(tel.max_concurrent_imports, slots);
            tel.max_export_leases      = std::min(tel.max_export_leases, slots);
        }
        const std::size_t evictable = snap.kv_pressure.total_evictable_bytes;
        tel.device_avail_bytes =
            snap.kv_pressure.total_avail_bytes >= evictable
                ? (snap.kv_pressure.total_avail_bytes - evictable)
                : 0;
        tel.device_evictable_bytes = evictable;
        tel.host_avail_bytes       = snap.kv_pressure.total_host_direct_avail_bytes > 0
                                         ? snap.kv_pressure.total_host_direct_avail_bytes
                                         : snap.kv_pressure.total_host_avail_bytes;
        tel.peak_kv_utilization    = snap.kv_pressure.peak_utilization;
        {
            // Initial mux handshakes and periodic heartbeats share the same sample cursors.
            std::lock_guard lk(step_ewma_mu);
            const auto ssnap       = step_observer.table.snapshot();
            constexpr double alpha = 0.3;
            // Pure prefill steps count computed input tokens and exclude idle gaps and overlap.
            const auto& pf = ssnap.prefill;
            if (pf.input_tokens > last_prefill_tokens &&
                pf.busy_cadence_ns > last_prefill_busy_ns) {
                const double tokens = static_cast<double>(pf.input_tokens - last_prefill_tokens);
                const double busy_ms =
                    static_cast<double>(pf.busy_cadence_ns - last_prefill_busy_ns) / 1'000'000.0;
                const double sample = tokens / busy_ms;
                ewma_prefill_tokens_per_ms =
                    ewma_prefill_tokens_per_ms > 0.0
                        ? alpha * sample + (1.0 - alpha) * ewma_prefill_tokens_per_ms
                        : sample;
                last_prefill_tokens  = pf.input_tokens;
                last_prefill_busy_ns = pf.busy_cadence_ns;
            }
            tel.prefill_ms_per_token =
                ewma_prefill_tokens_per_ms > 0.0 ? 1.0 / ewma_prefill_tokens_per_ms : 0.0;

            const std::uint64_t dec_units =
                ssnap.decode.steps + ssnap.speculative_verify.steps;
            const std::uint64_t dec_busy_ns =
                ssnap.decode.busy_cadence_ns + ssnap.speculative_verify.busy_cadence_ns;
            if (dec_units > last_step_count_sample && dec_busy_ns >= last_step_sample_ns) {
                const std::uint64_t du   = dec_units - last_step_count_sample;
                const double busy_dt_ms  = static_cast<double>(dec_busy_ns - last_step_sample_ns) / 1'000'000.0;
                const double sample_ms   = std::clamp(busy_dt_ms / static_cast<double>(du), 0.1, 200.0);
                observed_step_ms         = alpha * sample_ms + (1.0 - alpha) * observed_step_ms;
            }
            last_step_count_sample = dec_units;
            last_step_sample_ns    = dec_busy_ns;
            tel.decode_step_ms     = observed_step_ms;
        }
        return tel;
    }

    MuxHello build_hello() const {
        MuxHello h;
        h.instance_id          = config.instance_id;
        h.numeric_instance_id  = config.numeric_instance_id;
        h.incarnation_epoch    = config.incarnation_epoch;
        h.role                 = engine_rt.snapshot().role;
        h.model_id             = config.model_id;
        h.frontend_family      = frontend->family_name();
        h.sampling_defaults    = config.engine.model_spec.sampling_defaults;
        h.vocab_size            = config.engine.model_spec.vocab_size;
        const auto& sc            = engine_rt.context_schema();
        h.kv_abi_fingerprint      = sc.kv_abi_fingerprint;
        h.logical_abi_fingerprint = sc.logical_abi_fingerprint;
        h.locality             = config.locality;
        h.coupled_ep_domain_id  = config.coupled_ep_domain_id;
        h.block_tokens          = sc.block_tokens;
        h.kv_bytes_per_block    = sc.device_paged_bytes_per_block + sc.host_direct_bytes_per_block;
        h.state_bytes           = sc.device_state_bytes;
        const auto& spec          = config.engine.model_spec;
        h.pd_handoff_mode         = spec.pd_handoff_mode;
        h.supports_exact_swa =
            spec.supports_exact_swa && spec.pd_handoff_mode != model::PdHandoffMode::EncoderBridge;
        if (spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
            h.extra_decode_tail_tokens = spec.tail_tokens();
            if (h.role == ServingRole::PrefillOnly)
                h.state_bytes += spec.bridge_row_bytes * spec.tail_tokens();
        }
        h.tokenizer_json        = config.frontend_bootstrap.tokenizer_json;
        h.tokenizer_config_json = config.frontend_bootstrap.tokenizer_config_json;
        h.chat_template_jinja   = config.frontend_bootstrap.chat_template_jinja;
        h.eos_token_ids         = config.frontend_bootstrap.eos_token_ids;
        h.default_chat_template_kwargs_json =
            config.frontend_bootstrap.default_chat_template_kwargs_json;
        h.tool_strict_level     = config.frontend_bootstrap.tool_strict_level;
        h.max_context_tokens    = config.engine.model_spec.max_context_tokens;
        h.draft_abi_hash        = engine_rt.context_schema().draft_abi_fingerprint;
        h.replica_count         = engine_rt.replica_count();
        if (const auto pdl = backend_ref.pd_instance_layout(); pdl.has_value()) {
            h.pd_layout_blob = model::encode_pd_instance_layout(*pdl);
            h.pd_transport_caps_blob = backend_ref.pd_transport_caps();
        }
        return h;
    }

    void broadcast_mux_control(net::MuxTag tag, std::span<const std::byte> payload,
                               bool primary_only = false) {
        std::vector<std::shared_ptr<net::MuxSession>> targets;
        {
            std::lock_guard lk(mux_mu);
            if (primary_only) {
                std::uint64_t min_id = std::numeric_limits<std::uint64_t>::max();
                std::shared_ptr<net::MuxSession> best;
                for (const auto& [id, sess] : mux_sessions) {
                    if (sess && sess->alive() && id < min_id) {
                        min_id = id;
                        best   = sess;
                    }
                }
                if (best) targets.push_back(std::move(best));
            } else {
                targets.reserve(mux_sessions.size());
                for (const auto& [id, sess] : mux_sessions) {
                    (void)id;
                    if (sess && sess->alive()) targets.push_back(sess);
                }
            }
        }
        for (auto& sess : targets) {
            (void)sess->send_frame(0, tag, payload);
        }
    }

    // ---------- Delivery Thread (non-blocking HTTP SSE + Mux egress) ----------

    void finish_direct_session(model::RequestId rid) {
        if (direct_sessions.erase(rid) > 0) {
            requests_active.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void flush_direct_session(const std::shared_ptr<DirectRequestSession>& sess,
                              std::uint64_t now_ns) {
        if (sess->stream->is_cancelled()) {
            sess->pending_writes.clear();
            sess->pending_bytes = 0;
            if (!sess->engine_done) engine_rt.cancel(sess->req_id);
            finish_direct_session(sess->req_id);
            return;
        }
        while (!sess->pending_writes.empty()) {
            std::string chunk = sess->pending_writes.front();
            const auto st     = sess->stream->try_write_chunk(std::move(chunk));
            if (st == net::WriteStatus::Ok) {
                sess->pending_bytes -= sess->pending_writes.front().size();
                sess->pending_writes.pop_front();
                sess->backpressure_since_ns = 0;
            } else if (st == net::WriteStatus::Backpressured) {
                if (sess->backpressure_since_ns == 0) sess->backpressure_since_ns = now_ns;
                return;
            } else {
                // Closed
                sess->pending_writes.clear();
                sess->pending_bytes = 0;
                if (!sess->engine_done) engine_rt.cancel(sess->req_id);
                finish_direct_session(sess->req_id);
                return;
            }
        }
        if (sess->finish_pending && sess->pending_writes.empty()) {
            sess->stream->finish();
            finish_direct_session(sess->req_id);
        }
    }

    static constexpr std::size_t kMaxPendingSseBytes = 4ULL * 1024 * 1024;

    bool enqueue_sse_bytes(const std::shared_ptr<DirectRequestSession>& sess, std::string data) {
        if (data.empty()) return true;
        if (sess->pending_bytes + data.size() > kMaxPendingSseBytes) {
            if (!sess->engine_done) engine_rt.cancel(sess->req_id);
            fail_direct(
                sess, {504, "timeout_error", "slow_consumer", "client SSE backlog exceeded limit"});
            return false;
        }
        sess->pending_bytes += data.size();
        sess->pending_writes.push_back(std::move(data));
        return true;
    }

    void fail_direct(const std::shared_ptr<DirectRequestSession>& sess,
                     const protocol::ApiErrorResponse& error) {
        if (!sess->stream->is_cancelled()) {
            if (!sess->headers_written) {
                sess->stream->send_response(net::HttpResponse{
                    error.http_status, "application/json", sess->thdrs,
                    protocol::encode_api_error_json(sess->creq.api, error, sess->creq.request_id)});
            } else {
                std::string buf;
                sess->emitter.emit_error(buf, error, sess->creq.request_id);
                sess->pending_writes.push_back(std::move(buf));
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(config.stream_write_timeout_ms);
                for (auto& chunk : sess->pending_writes) {
                    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now());
                    if (!sess->stream->write_chunk_blocking(std::move(chunk), remaining)) {
                        sess->stream->abort();
                        break;
                    }
                }
                if (!sess->stream->is_cancelled()) sess->stream->finish();
            }
        }
        finish_direct_session(sess->req_id);
    }

    bool start_direct_stream(const std::shared_ptr<DirectRequestSession>& sess) {
        if (sess->headers_written) return true;
        if (!sess->stream->write_headers(200, "text/event-stream", sess->thdrs)) {
            if (!sess->engine_done) engine_rt.cancel(sess->req_id);
            finish_direct_session(sess->req_id);
            return false;
        }
        sess->headers_written = true;
        std::string buf;
        sess->emitter.emit_start(buf, sess->prompt_tokens, sess->cached_prompt_tokens);
        return enqueue_sse_bytes(sess, std::move(buf));
    }

    void handle_direct_delta(const std::shared_ptr<DirectRequestSession>& sess,
                             const engine::RequestDeltaEvent& ev, std::uint64_t now_ns) {
        if (ev.prompt_tokens) {
            sess->prompt_tokens        = ev.prompt_tokens;
            sess->cached_prompt_tokens = ev.cached_prompt_tokens;
        }
        if (ev.admitted) {
            if (sess->creq.stream && config.sse_heartbeat_interval_ms)
                sess->last_heartbeat_ns = now_ns;
            return;
        }
        if (sess->stream->is_cancelled()) {
            if (!ev.finished) engine_rt.cancel(sess->req_id);
            requests_cancelled.fetch_add(1, std::memory_order_relaxed);
            finish_direct_session(sess->req_id);
            return;
        }

        if (!ev.new_tokens.empty()) {
            if (!sess->recorded_ttft) {
                sess->recorded_ttft  = true;
                sess->first_token_ns = now_ns;
                if (now_ns >= sess->received_ns) { ttft_hist.observe_ns(now_ns - sess->received_ns); }
            }
            sess->completion_toks += static_cast<std::uint32_t>(ev.new_tokens.size());
            std::vector<protocol::CanonicalStreamDelta> deltas;
            try {
                deltas = sess->decoder->feed_tokens(ev.new_tokens);
            } catch (const std::exception& ex) {
                if (!ev.finished) engine_rt.cancel(sess->req_id);
                requests_failed.fetch_add(1, std::memory_order_relaxed);
                log::warn("serve", std::string("decode_error during stream: ") + ex.what(),
                          log::Context{{}, sess->req_id, -1});
                fail_direct(sess, {500, "decode_error", {}, ex.what()});
                return;
            }
            if (sess->creq.sampling.return_logprobs && !ev.token_logprobs.empty()) {
                for (const auto& tlp : ev.token_logprobs) {
                    auto entry = materialize_token_logprob(*frontend, tlp);
                    if (sess->creq.stream) {
                        sess->pending_stream_logprobs.push_back(std::move(entry));
                    } else {
                        sess->token_logprobs.push_back(std::move(entry));
                    }
                }
            }
            if (sess->creq.stream) {
                if (!start_direct_stream(sess)) return;
                if (!sess->pending_stream_logprobs.empty() && !deltas.empty()) {
                    deltas.back().logprobs = std::move(sess->pending_stream_logprobs);
                    sess->pending_stream_logprobs.clear();
                }
                for (const auto& d : deltas) {
                    std::string chunk;
                    sess->emitter.emit_delta(chunk, d);
                    if (!enqueue_sse_bytes(sess, std::move(chunk))) return;
                }
                flush_direct_session(sess, now_ns);
                if (direct_sessions.find(sess->req_id) == direct_sessions.end()) return;
            }
            if (sess->decoder->stopped_by_stop_string() && !ev.finished) {
                engine_rt.cancel(sess->req_id);
            }
        }

        if (!ev.finished) return;
        sess->engine_done = true;

        if (ev.finish_reason == engine::FinishReason::Error) {
            requests_failed.fetch_add(1, std::memory_order_relaxed);
            log::warn("serve",
                      "engine_error: " + (ev.error.empty() ? std::string("unknown") : ev.error) +
                          " (completion_tokens=" + std::to_string(sess->completion_toks) + ")",
                      log::Context{{}, sess->req_id, -1});
            fail_direct(sess, engine_error(ev, "engine_error"));
            return;
        }

        std::vector<protocol::CanonicalStreamDelta> tail;
        try {
            tail = sess->decoder->finish_for_response(
                ev.finish_reason == engine::FinishReason::Length ||
                ev.finish_reason == engine::FinishReason::Cancelled);
        } catch (const std::exception& ex) {
            requests_failed.fetch_add(1, std::memory_order_relaxed);
            log::warn("serve", std::string("decode_error during finish: ") + ex.what(),
                      log::Context{{}, sess->req_id, -1});
            fail_direct(sess, {500, "decode_error", {}, ex.what()});
            return;
        }
        if (sess->decoder->tool_output_status() == frontend::ToolOutputStatus::Malformed) {
            requests_failed.fetch_add(1, std::memory_order_relaxed);
            log::warn("serve", "model emitted malformed tool call output",
                      log::Context{{}, sess->req_id, -1});
            fail_direct(
                sess,
                {422, "model_output_error", {}, "model emitted malformed tool call arguments"});
            return;
        }
        if (sess->creq.stream && !sess->stream->is_cancelled()) {
            if (!start_direct_stream(sess)) return;
            if (!sess->pending_stream_logprobs.empty()) {
                if (!tail.empty()) {
                    tail.back().logprobs = std::move(sess->pending_stream_logprobs);
                } else {
                    protocol::CanonicalStreamDelta lp_tail{};
                    lp_tail.logprobs = std::move(sess->pending_stream_logprobs);
                    tail.push_back(std::move(lp_tail));
                }
                sess->pending_stream_logprobs.clear();
            }
            for (const auto& d : tail) {
                std::string chunk;
                sess->emitter.emit_delta(chunk, d);
                if (!enqueue_sse_bytes(sess, std::move(chunk))) return;
            }
        }

        protocol::CanonicalCompletion comp;
        comp.response_id   = sess->resp_id;
        comp.model         = sess->creq.model;
        comp.created_ts    = sess->created_ts;
        comp.content       = sess->decoder->accumulated_content();
        comp.reasoning     = sess->decoder->accumulated_reasoning();
        comp.tool_calls    = sess->decoder->completed_tool_calls();
        comp.logprobs      = std::move(sess->token_logprobs);
        comp.finish_reason = sess->decoder->stopped_by_stop_string()
                                 ? "stop"
                                 : finish_reason_str(ev.finish_reason);
        if (sess->decoder->stopped_by_stop_string()) {
            comp.stop_sequence = sess->decoder->matched_stop_string();
        }
        const std::uint32_t reasoning_toks = sess->decoder->reasoning_tokens();
        comp.usage = {sess->prompt_tokens, sess->completion_toks, reasoning_toks,
                      sess->cached_prompt_tokens};

        if (sess->creq.api == protocol::ApiFormat::OpenAiResponses) {
            const auto& request       = sess->creq;
            comp.instructions         = request.instructions;
            comp.previous_response_id = request.previous_response_id;
            comp.store_response       = request.store_response;
            comp.metadata_json        = request.metadata_json;
            comp.reasoning_effort     = request.reasoning_effort;
            comp.tools                = request.tools;
            comp.tool_choice          = request.tool_choice;
            comp.max_output_tokens    = request.sampling.max_tokens;
        }

        obs::RequestTelemetry req_metrics{};
        req_metrics.request_id              = sess->req_id;
        req_metrics.trace_id                = sess->trace_id;
        req_metrics.model                   = sess->creq.model;
        req_metrics.stream                  = sess->creq.stream;
        req_metrics.http_status             = 200;
        req_metrics.finish_reason           = comp.finish_reason;
        req_metrics.prompt_tokens           = sess->prompt_tokens;
        req_metrics.cached_prompt_tokens    = sess->cached_prompt_tokens;
        req_metrics.completion_tokens       = sess->completion_toks;
        req_metrics.reasoning_tokens        = reasoning_toks;
        req_metrics.committed_decode_tokens =
            sess->completion_toks > 1U ? (sess->completion_toks - 1U) : 0U;
        req_metrics.preprocess_ns =
            sess->started_ns >= sess->received_ns ? (sess->started_ns - sess->received_ns) : 0ULL;
        req_metrics.e2e_ns =
            now_ns >= sess->received_ns ? (now_ns - sess->received_ns) : 0ULL;

        if (ev.metrics.has_value()) {
            const auto& em                      = *ev.metrics;
            req_metrics.replica_id              = em.replica_id;
            req_metrics.computed_prefill_tokens = em.computed_prefill_tokens;
            req_metrics.decode_rounds           = em.decode_rounds;
            req_metrics.speculative_rounds      = em.speculative_rounds;
            req_metrics.drafted_tokens          = em.drafted_tokens;
            req_metrics.accepted_tokens         = em.accepted_tokens;
            req_metrics.fallback_steps          = em.fallback_steps;
            req_metrics.preemptions             = em.preemptions;
            req_metrics.host_restores           = em.host_restores;
            if (em.first_scheduled_ns >= em.arrival_ns && em.arrival_ns > 0U) {
                req_metrics.queue_ns = em.first_scheduled_ns - em.arrival_ns;
            }
            if (em.prefill_done_ns >= em.first_scheduled_ns && em.first_scheduled_ns > 0U) {
                req_metrics.prefill_ns = em.prefill_done_ns - em.first_scheduled_ns;
            } else if (em.first_token_ns >= em.first_scheduled_ns && em.first_scheduled_ns > 0U) {
                req_metrics.prefill_ns = em.first_token_ns - em.first_scheduled_ns;
            }
            const std::uint64_t ft_ns =
                sess->first_token_ns > 0U ? sess->first_token_ns : em.first_token_ns;
            if (ft_ns >= sess->received_ns && ft_ns > 0U) {
                req_metrics.ttft_ns = ft_ns - sess->received_ns;
            } else {
                req_metrics.ttft_ns = req_metrics.e2e_ns;
            }
            if (req_metrics.committed_decode_tokens > 0U) {
                const std::uint64_t end_ns = em.finished_ns > 0U ? em.finished_ns : now_ns;
                const std::uint64_t base_ns =
                    em.first_token_ns > 0U ? em.first_token_ns : sess->first_token_ns;
                if (end_ns >= base_ns && base_ns > 0U) {
                    req_metrics.decode_ns = end_ns - base_ns;
                }
            }
        } else {
            req_metrics.computed_prefill_tokens =
                sess->prompt_tokens >= sess->cached_prompt_tokens
                    ? (sess->prompt_tokens - sess->cached_prompt_tokens)
                    : 0U;
            req_metrics.ttft_ns =
                (sess->first_token_ns >= sess->received_ns && sess->first_token_ns > 0U)
                    ? (sess->first_token_ns - sess->received_ns)
                    : req_metrics.e2e_ns;
            if (req_metrics.committed_decode_tokens > 0U && sess->first_token_ns > 0U &&
                now_ns >= sess->first_token_ns) {
                req_metrics.decode_ns = now_ns - sess->first_token_ns;
            }
        }

        if (ev.finish_reason != engine::FinishReason::Cancelled) {
            e2e_hist.observe_ns(req_metrics.e2e_ns);
            if (req_metrics.committed_decode_tokens > 0U && req_metrics.decode_ns > 0U) {
                tpot_hist.observe_ns(req_metrics.decode_ns / req_metrics.committed_decode_tokens);
            }
        }

        if (sess->return_metrics || config.always_return_metrics) {
            comp.metrics = req_metrics;
        }

        try {
            protocol::store_response(response_store, sess->creq, comp,
                                     sess->emitter.response_output());
        } catch (const RequestError& ex) {
            requests_failed.fetch_add(1, std::memory_order_relaxed);
            fail_direct(sess, protocol::classify_request_error(ex));
            return;
        }

        if (config.log_requests || log::level() <= log::Level::Debug) {
            const log::Level lvl = config.log_requests ? log::Level::Info : log::Level::Debug;
            const std::string_view log_trace =
                (log::format() == log::Format::Json || log::level() <= log::Level::Debug)
                    ? std::string_view(req_metrics.trace_id)
                    : std::string_view{};
            log::emit(lvl, "serve", obs::format_request_log_pretty(req_metrics),
                      log::Context{log_trace, req_metrics.request_id, -1});
        }

        if (ev.finish_reason == engine::FinishReason::Cancelled) {
            requests_cancelled.fetch_add(1, std::memory_order_relaxed);
        } else {
            requests_completed.fetch_add(1, std::memory_order_relaxed);
        }

        if (sess->creq.stream) {
            std::string fin_buf;
            sess->emitter.emit_finish(fin_buf, comp);
            if (!enqueue_sse_bytes(sess, std::move(fin_buf))) return;
            sess->finish_pending = true;
            flush_direct_session(sess, now_ns);
            return;
        }

        sess->stream->send_response(net::HttpResponse{
            200, "application/json", sess->thdrs,
            protocol::encode_completion_response(sess->creq.api, comp)});
        finish_direct_session(sess->req_id);
    }

    void erase_mux_tracking(const MuxRequestSession& ms) {
        std::lock_guard lk(mux_mu);
        mux_stream_to_req.erase(MuxStreamKey{ms.sess_id, ms.stream_id});
    }

    void handle_mux_delta(const std::shared_ptr<MuxRequestSession>& ms,
                          const engine::RequestDeltaEvent& ev) {
        if (ev.prompt_tokens) ms->cached_prompt_tokens = ev.cached_prompt_tokens;
        if (ev.admitted) {
            if (!ms->sess->send_frame(
                    ms->stream_id, net::MuxTag::Admitted,
                    encode_mux_admitted({ev.prompt_tokens, ev.cached_prompt_tokens})))
                engine_rt.cancel(ms->req_id);
            return;
        }
        if (ms->mode == MuxRequestSession::Mode::Prefill) {
            if (!ev.new_tokens.empty() && !ms->first_token.has_value()) {
                ms->first_token = ev.new_tokens.front();
            }
            if (!ev.token_logprobs.empty() && !ms->first_token_logprob.has_value()) {
                ms->first_token_logprob = ev.token_logprobs.front();
            }
            if (!ev.finished) return;
            erase_mux_tracking(*ms);
            if (mux_requests.erase(ms->req_id) > 0) {
                if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard lk(mux_drain_mu);
                    mux_drain_cv.notify_all();
                }
            }

            if (ev.finish_reason == engine::FinishReason::Error) {
                (void)ms->sess->send_frame(
                    ms->stream_id, net::MuxTag::Error,
                    encode_mux_error(mux_error(engine_error(ev, "prefill_error"))),
                    net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            if (ev.finish_reason == engine::FinishReason::Cancelled) {
                return;
            }

            const bool hit_eos = (ev.finish_reason == engine::FinishReason::Eos);
            if (ev.exported_prefill.has_value()) {
                const auto& ep = *ev.exported_prefill;
                if (ms->decode_peer.instance_id != 0U && ep.export_lease_id != 0U) {
                    engine_rt.bind_export_lease_peer(ep.export_lease_id, ms->decode_peer);
                }
                MuxPrefillManifest mf;
                mf.expanded_prompt_token_count = ev.prompt_tokens;
                mf.export_lease_id       = ep.export_lease_id;
                // Export and telemetry refer to the same engine publication cycle.
                mf.export_seq            = ev.metrics->finished_ns;
                const auto age_ms        = (steady_now_ns() - mf.export_seq + 999'999) / 1'000'000;
                mf.expires_in_ms         = ep.ttl_ms > age_ms ? ep.ttl_ms - age_ms : 0;
                mf.prefill_instance_id   = config.numeric_instance_id;
                mf.prefill_epoch         = config.incarnation_epoch;
                mf.first_token           = ep.first_token.has_value() ? ep.first_token : ms->first_token;
                mf.first_token_logprob =
                    ep.first_token_logprob.has_value() ? ep.first_token_logprob : ms->first_token_logprob;
                mf.hit_eos               = hit_eos;
                mf.cached_prompt_tokens  = ms->cached_prompt_tokens;
                mf.prefill_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              ms->started_at)
                        .count();
                if (backend_ref.pd_instance_layout().has_value()) {
                    mf.context_manifest_blob = model::encode_pd_context_manifest(ep.manifest);
                }
                mf.mrope                 = ep.mrope;
                mf.expanded_prompt_tokens = ep.expanded_prompt_tokens;
                mf.mm_tags               = ep.mm_tags;
                mf.rewrite_recovery_frontier = ep.rewrite_recovery_frontier;
                mf.semantic_boundaries.reserve(ep.semantic_boundaries.size());
                for (const auto& sb : ep.semantic_boundaries) {
                    mf.semantic_boundaries.push_back(
                        MuxSemanticBoundary{sb.token_offset, sb.is_system_or_tools_end});
                }
                mf.has_draft_context = ep.manifest.has_draft_context;
                mf.src_replica_id    = ep.manifest.src_replica_id;
                if (!ms->sess->send_frame(ms->stream_id, net::MuxTag::PrefillManifest,
                                          encode_mux_prefill_manifest(mf),
                                          net::kMuxFlagEndStream)) {
                    if (mf.export_lease_id != 0) engine_rt.release_export_lease(mf.export_lease_id);
                }
                return;
            }
            if (hit_eos) {
                MuxPrefillManifest mf;
                mf.expanded_prompt_token_count = ev.prompt_tokens;
                mf.prefill_instance_id  = config.numeric_instance_id;
                mf.prefill_epoch        = config.incarnation_epoch;
                mf.first_token          = ms->first_token;
                mf.first_token_logprob  = ms->first_token_logprob;
                mf.hit_eos              = true;
                mf.cached_prompt_tokens = ms->cached_prompt_tokens;
                mf.prefill_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              ms->started_at)
                        .count();
                (void)ms->sess->send_frame(ms->stream_id, net::MuxTag::PrefillManifest,
                                           encode_mux_prefill_manifest(mf),
                                           net::kMuxFlagEndStream);
                return;
            }
            const context::PeerId target_decode_peer =
                ms->decode_peer.instance_id != 0
                    ? ms->decode_peer
                    : context::PeerId{config.numeric_instance_id + 1000, 1};
            engine_rt.export_prefix_lease_async(
                ms->namespace_id, ms->prompt_tokens, ms->mm_tags, target_decode_peer,
                30'000'000'000ULL,
                [this, sess = ms->sess, sid = ms->stream_id, t0 = ms->started_at,
                 ft = ms->first_token, ft_lp = ms->first_token_logprob, hit_eos,
                 prompt_count = ev.prompt_tokens,
                 cached_toks  = ms->cached_prompt_tokens](engine::ExportedPrefixLease lease) {
                    MuxPrefillManifest mf;
                    mf.expanded_prompt_token_count = prompt_count;
                    mf.export_lease_id      = lease.lease_id;
                    mf.export_seq           = steady_now_ns();
                    mf.expires_in_ms        = 30000;
                    mf.prefill_instance_id  = config.numeric_instance_id;
                    mf.prefill_epoch        = config.incarnation_epoch;
                    mf.exported_node_ids    = std::move(lease.node_ids);
                    mf.first_token          = ft;
                    mf.first_token_logprob  = ft_lp;
                    mf.hit_eos              = hit_eos;
                    mf.cached_prompt_tokens = cached_toks;
                    mf.prefill_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
                    if (!sess->send_frame(sid, net::MuxTag::PrefillManifest,
                                          encode_mux_prefill_manifest(mf),
                                          net::kMuxFlagEndStream)) {
                        if (lease.lease_id != 0) engine_rt.release_export_lease(lease.lease_id);
                    }
                },
                ms->lora_id);
            return;
        }

        if (!ev.new_tokens.empty()) {
            ms->completion_toks += static_cast<std::uint32_t>(ev.new_tokens.size());
            MuxTokenChunk chunk;
            chunk.tokens = SmallVector<TokenId, 16>(std::span<const TokenId>(ev.new_tokens));
            if (!ev.token_logprobs.empty()) {
                chunk.token_logprobs.assign(ev.token_logprobs.begin(), ev.token_logprobs.end());
            }
            if (!ms->sess->send_frame(ms->stream_id, net::MuxTag::TokenChunk,
                                      encode_mux_token_chunk(chunk))) {
                if (!ev.finished) engine_rt.cancel(ms->req_id);
                erase_mux_tracking(*ms);
                if (mux_requests.erase(ms->req_id) > 0) {
                    if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard lk(mux_drain_mu);
                        mux_drain_cv.notify_all();
                    }
                }
                return;
            }
        }
        if (!ev.finished) return;
        erase_mux_tracking(*ms);
        if (mux_requests.erase(ms->req_id) > 0) {
            if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard lk(mux_drain_mu);
                mux_drain_cv.notify_all();
            }
        }

        if (ev.finish_reason == engine::FinishReason::Error) {
            (void)ms->sess->send_frame(
                ms->stream_id, net::MuxTag::Error,
                encode_mux_error(mux_error(engine_error(ev, "decode_error"))),
                net::kMuxFlagEndStream | net::kMuxFlagError);
        } else {
            (void)ms->sess->send_frame(
                ms->stream_id, net::MuxTag::StreamEnd,
                encode_mux_stream_end(MuxStreamEnd{
                    finish_reason_str(ev.finish_reason),
                    static_cast<std::uint32_t>(ms->prompt_tokens.size()), ms->completion_toks,
                    ms->cached_prompt_tokens}),
                net::kMuxFlagEndStream);
        }
    }

    void delivery_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            delivery_drain_buf.clear();
            {
                std::unique_lock lk(delivery_mu);
                delivery_cv.wait_for(lk, std::chrono::milliseconds(20), [this]() {
                    return stop_flag.load(std::memory_order_acquire) || !delivery_queue.empty();
                });
                delivery_drain_buf.swap(delivery_queue);
            }
            if (stop_flag.load(std::memory_order_acquire)) break;

            const std::uint64_t now_ns = steady_now_ns();
            for (auto& item : delivery_drain_buf) {
                switch (item.kind) {
                case DeliveryItem::Kind::RegisterDirect:
                    if (item.direct_sess) {
                        direct_sessions.emplace(item.req_id, std::move(item.direct_sess));
                    }
                    break;
                case DeliveryItem::Kind::RegisterMux:
                    if (item.mux_sess) {
                        const auto& ms = *item.mux_sess;
                        if (ms.dispatch.seq != 0) prefill_acks[ms.sess_id] = ms.dispatch;
                        if (mux_requests.emplace(item.req_id, std::move(item.mux_sess)).second) {
                            mux_requests_active.fetch_add(1, std::memory_order_acq_rel);
                        }
                    }
                    break;
                case DeliveryItem::Kind::UpdateMuxPrompt:
                    if (auto mit = mux_requests.find(item.req_id); mit != mux_requests.end()) {
                        mit->second->prompt_tokens = std::move(item.prompt_tokens);
                        mit->second->mm_tags       = std::move(item.mm_tags);
                    }
                    break;
                case DeliveryItem::Kind::UnregisterMux:
                    if (mux_requests.erase(item.req_id) > 0) {
                        if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard lk(mux_drain_mu);
                            mux_drain_cv.notify_all();
                        }
                    }
                    break;
                case DeliveryItem::Kind::EngineDeltas:
                    for (const auto& ev : item.deltas) {
                        tokens_generated.fetch_add(ev.new_tokens.size(), std::memory_order_relaxed);
                        if (auto dit = direct_sessions.find(ev.request_id);
                            dit != direct_sessions.end()) {
                            auto sess = dit->second;
                            handle_direct_delta(sess, ev, now_ns);
                        } else if (auto mit = mux_requests.find(ev.request_id);
                                   mit != mux_requests.end()) {
                            auto ms = mit->second;
                            handle_mux_delta(ms, ev);
                        }
                    }
                    break;
                case DeliveryItem::Kind::PdImported:
                    if (auto mit = mux_requests.find(item.req_id); mit != mux_requests.end()) {
                        if (!mit->second->sess->send_frame(mit->second->stream_id,
                                                           net::MuxTag::Imported, {})) {
                            engine_rt.cancel(item.req_id);
                            erase_mux_tracking(*mit->second);
                            mux_requests.erase(mit);
                            if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                std::lock_guard lk(mux_drain_mu);
                                mux_drain_cv.notify_all();
                            }
                        }
                    }
                    break;
                case DeliveryItem::Kind::Writable:
                    if (auto dit = direct_sessions.find(item.req_id);
                        dit != direct_sessions.end()) {
                        auto sess = dit->second;
                        flush_direct_session(sess, now_ns);
                    }
                    break;
                case DeliveryItem::Kind::ClientCancel:
                    if (auto dit = direct_sessions.find(item.req_id);
                        dit != direct_sessions.end()) {
                        finish_direct_session(item.req_id);
                    }
                    break;
                case DeliveryItem::Kind::MuxSessionClosed: {
                    prefill_acks.erase(item.sess_id);
                    std::vector<model::RequestId> orphan_ids;
                    for (const auto& [rid, ms] : mux_requests) {
                        if (ms->sess_id == item.sess_id) orphan_ids.push_back(rid);
                    }
                    for (model::RequestId rid : orphan_ids) {
                        if (mux_requests.erase(rid) > 0) {
                            if (mux_requests_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                std::lock_guard lk(mux_drain_mu);
                                mux_drain_cv.notify_all();
                            }
                        }
                    }
                    break;
                }
                case DeliveryItem::Kind::PrefixDeltas: {
                    const auto wire = encode_mux_prefix_deltas(
                        MuxPrefixDeltaBatch{std::move(item.prefix_deltas), item.prefix_overflowed});
                    broadcast_mux_control(net::MuxTag::PrefixDelta, wire, /*primary_only=*/true);
                    break;
                }
                case DeliveryItem::Kind::BroadcastDrain: {
                    const auto wire = encode_mux_drain_notice(MuxDrainNotice{true, "draining"});
                    broadcast_mux_control(net::MuxTag::DrainNotice, wire);
                    break;
                }
                }
            }

            // Sweep backpressured direct streaming sessions for slow-client write timeouts.
            const std::uint64_t write_to_ns =
                static_cast<std::uint64_t>(config.stream_write_timeout_ms) * 1'000'000ULL;
            std::vector<std::shared_ptr<DirectRequestSession>> heartbeats;
            std::vector<model::RequestId> timed_out;
            for (const auto& [rid, sess] : direct_sessions) {
                if (sess->backpressure_since_ns != 0 && write_to_ns > 0 &&
                    now_ns > sess->backpressure_since_ns &&
                    (now_ns - sess->backpressure_since_ns) >= write_to_ns) {
                    timed_out.push_back(rid);
                } else if (sess->last_heartbeat_ns && !sess->recorded_ttft && !sess->engine_done &&
                           !sess->backpressure_since_ns &&
                           now_ns - sess->last_heartbeat_ns >=
                               config.sse_heartbeat_interval_ms * 1'000'000ULL) {
                    heartbeats.push_back(sess);
                }
            }
            for (const auto& sess : heartbeats) {
                sess->last_heartbeat_ns = now_ns;
                if (start_direct_stream(sess) && enqueue_sse_bytes(sess, ": keep-alive\n\n"))
                    flush_direct_session(sess, now_ns);
            }
            for (model::RequestId rid : timed_out) {
                if (auto it = direct_sessions.find(rid); it != direct_sessions.end()) {
                    auto sess = it->second;
                    if (!sess->engine_done) engine_rt.cancel(rid);
                    sess->stream->abort();
                    finish_direct_session(rid);
                }
            }

            // Periodic TelemetryDelta push to connected routers.
            const std::uint64_t tel_iv_ns =
                static_cast<std::uint64_t>(std::max(50U, config.telemetry_interval_ms)) *
                1'000'000ULL;
            if (now_ns - last_telemetry_push_ns >= tel_iv_ns) {
                last_telemetry_push_ns = now_ns;
                bool has_mux = false;
                {
                    std::lock_guard lk(mux_mu);
                    has_mux = !mux_sessions.empty();
                }
                if (has_mux) {
                    const auto snap = engine_rt.snapshot();
                    MuxTelemetryDelta delta{build_telemetry_from_snapshot(snap)};
                    delta.telemetry.sample_seq       = now_ns;
                    delta.telemetry.acked_export_seq = snap.snapshot_ns;
                    delta.acked_prefill_dispatches.reserve(prefill_acks.size());
                    for (const auto& [_, ack] : prefill_acks)
                        delta.acked_prefill_dispatches.push_back(ack);
                    const auto wire = encode_mux_telemetry(delta);
                    broadcast_mux_control(net::MuxTag::TelemetryDelta, wire);
                }
            }

            // 1-second rolling window sampling + active-traffic periodic status heartbeat.
            constexpr std::uint64_t kWindowSampleNs = 1'000'000'000ULL;
            if (now_ns - last_window_sample_ns >= kWindowSampleNs) {
                last_window_sample_ns = now_ns;
                const auto esnap      = engine_rt.snapshot();
                const auto ssnap      = step_observer.table.snapshot();
                const auto& es        = esnap.engine_stats;
                obs::WindowSample ws{};
                ws.monotonic_ns            = now_ns;
                ws.computed_prefill_tokens = es.computed_prefill_tokens;
                ws.reused_prompt_tokens    = es.reused_prompt_tokens;
                ws.committed_decode_tokens = es.committed_decode_tokens;
                ws.decode_steps            = ssnap.decode.steps + ssnap.speculative_verify.steps;
                ws.decode_rows             = ssnap.decode.rows + ssnap.speculative_verify.rows;
                ws.decode_busy_ns =
                    ssnap.decode.busy_cadence_ns + ssnap.speculative_verify.busy_cadence_ns;
                ws.spec_drafts_proposed = es.speculative_drafts_proposed;
                ws.spec_drafts_accepted = es.speculative_drafts_accepted;
                ws.spec_rounds          = ssnap.speculative_verify.rows;
                obs::WindowRates rates{};
                {
                    std::lock_guard wlk(window_mu);
                    rolling_window.record(ws);
                    rates = rolling_window.rates(
                        std::max<std::uint32_t>(1U, config.status_log_interval_sec));
                }

                const double sample_kv_util =
                    esnap.kv_pressure.total_usable_bytes > 0U
                        ? (static_cast<double>(esnap.kv_pressure.total_live_bytes) /
                           static_cast<double>(esnap.kv_pressure.total_usable_bytes))
                        : 0.0;
                observe_peak_kv(std::max(sample_kv_util, esnap.kv_pressure.peak_utilization));

                if (config.status_log_interval_sec > 0U) {
                    const std::uint64_t hb_iv_ns =
                        static_cast<std::uint64_t>(config.status_log_interval_sec) *
                        1'000'000'000ULL;
                    if (now_ns - last_status_log_ns >= hb_iv_ns) {
                        last_status_log_ns = now_ns;
                        const std::uint64_t cmp =
                            requests_completed.load(std::memory_order_relaxed);
                        const bool has_activity =
                            es.active_requests > 0U || es.queued_requests > 0U ||
                            cmp != last_status_completed;
                        last_status_completed = cmp;
                        if (has_activity) {
                            obs::HeartbeatSnapshot hb{};
                            hb.running_requests    = es.active_requests;
                            hb.prefilling_requests = es.prefilling_requests;
                            hb.decoding_requests   = es.decoding_requests;
                            hb.queued_requests     = es.queued_requests;
                            hb.window              = rates;
                            hb.arena_live_bytes    = esnap.kv_pressure.total_live_bytes;
                            hb.arena_usable_bytes  = esnap.kv_pressure.total_usable_bytes;
                            hb.kv_utilization      = esnap.kv_pressure.total_usable_bytes > 0U
                                                         ? (static_cast<double>(esnap.kv_pressure.total_live_bytes) /
                                                            static_cast<double>(esnap.kv_pressure.total_usable_bytes))
                                                         : 0.0;
                            hb.speculative_enabled = config.engine.scheduler.speculative.enabled &&
                                                     config.engine.model_spec.max_draft_tokens > 0U;
                            log::info("engine", obs::format_heartbeat_pretty(hb));
                        }
                    }
                }
            }
        }
    }

    // ---------- External HTTP/1.1 handling ----------

    void handle_http(net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
        const HttpApi api(req.path);
        if (req.method == "GET" && req.path == "/health") {
            const auto snap = engine_rt.snapshot();
            if (snap.healthy) {
                stream->send_response(net::HttpResponse{200, "application/json", api.headers(),
                                                        R"({"status":"ok"})"});
            } else {
                stream->send_response(
                    api.error({503, "unhealthy", "unhealthy",
                               snap.fatal_error.empty() ? "engine unhealthy" : snap.fatal_error}));
            }
            return;
        }
        if (req.method == "GET" && req.path == "/ready") {
            const auto snap     = engine_rt.snapshot();
            const bool is_ready = snap.healthy && !draining.load(std::memory_order_acquire);
            std::string body;
            json::Writer w(body);
            w.begin_obj();
            w.key("ready");
            w.val_bool(is_ready);
            w.key("role");
            w.val_str(role_name(snap.role));
            w.key("draining");
            w.val_bool(draining.load(std::memory_order_acquire));
            w.end_obj();
            stream->send_response(net::HttpResponse{is_ready ? 200 : 503, "application/json",
                                                    api.headers(), std::move(body)});
            return;
        }
        if (req.method == "GET" && req.path == "/v1/system/info") {
            std::optional<obs::BootReport> br;
            {
                std::lock_guard lk(boot_mu);
                br = boot_report;
            }
            if (!br.has_value()) {
                obs::BootReport fallback{};
                fallback.instance_id        = config.instance_id;
                fallback.model_id           = config.model_id;
                fallback.role               = role_name(engine_rt.snapshot().role);
                fallback.listen_host        = config.http.bind_host;
                fallback.listen_port        = http ? http->port() : config.http.port;
                fallback.max_batch_size     = config.engine.scheduler.max_batch_size;
                fallback.max_context_tokens = config.engine.model_spec.max_context_tokens;
                br                          = std::move(fallback);
            }
            stream->send_response(net::HttpResponse{200, "application/json", api.headers(),
                                                    obs::encode_boot_report_json(*br)});
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            const std::array<protocol::ModelCardInfo, 1> models{protocol::ModelCardInfo{
                config.model_id, config.engine.model_spec.max_context_tokens, "ninfer"}};
            stream->send_response(net::HttpResponse{200, "application/json", api.headers(),
                                                    protocol::encode_models_list_json(models)});
            return;
        }
        if (req.method == "GET" && req.path == "/metrics") {
            const auto esnap = engine_rt.snapshot();
            protocol::PrometheusMetricsSnapshot snap;
            snap.healthy                    = esnap.healthy;
            snap.has_engine_metrics         = true;
            snap.requests_total             = requests_total.load(std::memory_order_relaxed);
            snap.requests_active            = requests_active.load(std::memory_order_relaxed);
            snap.requests_queued            = esnap.engine_stats.queued_requests;
            snap.requests_prefilling        = esnap.engine_stats.prefilling_requests;
            snap.requests_decoding          = esnap.engine_stats.decoding_requests;
            snap.requests_promoting         = esnap.engine_stats.promoting_requests;
            snap.queued_prefill_tokens      = esnap.engine_stats.queued_prefill_tokens;
            snap.tokens_generated_total     = tokens_generated.load(std::memory_order_relaxed);
            snap.committed_decode_tokens    = esnap.engine_stats.committed_decode_tokens;
            snap.decode_rounds              = esnap.engine_stats.decode_rounds;
            snap.prompt_tokens_computed     = esnap.engine_stats.computed_prefill_tokens;
            snap.prompt_tokens_reused       = esnap.engine_stats.reused_prompt_tokens;
            snap.preemptions_total          = esnap.engine_stats.preemptions;
            snap.kv_device_used_bytes       = esnap.kv_pressure.total_live_bytes;
            snap.kv_device_usable_bytes     = esnap.kv_pressure.total_usable_bytes;
            snap.peak_kv_utilization        = esnap.kv_pressure.peak_utilization;
            snap.spec_drafts_proposed_total = esnap.engine_stats.speculative_drafts_proposed;
            snap.spec_drafts_accepted_total = esnap.engine_stats.speculative_drafts_accepted;
            snap.host_demotions_completed   = esnap.engine_stats.host_demotions_completed;
            snap.host_promotions_completed  = esnap.engine_stats.host_promotions_completed;
            snap.pd_active_export_leases    = esnap.pd_stats.active_export_leases;
            snap.pd_active_imports          = esnap.pd_stats.active_imports;
            snap.pd_expired_export_leases       = esnap.pd_stats.expired_export_leases;
            snap.pd_quarantined_peers           = esnap.pd_stats.quarantined_peers;
            snap.pd_pulls_completed             = esnap.pd_stats.imports_completed;
            snap.pd_pulls_failed                = esnap.pd_stats.transfer_timeouts;
            snap.pd_bytes_imported              = esnap.pd_stats.bytes_imported;
            snap.pd_pull_duration_seconds_total = esnap.pd_stats.pull_duration_ms_total * 1e-3;
            snap.ttft_seconds               = ttft_hist.snapshot();
            snap.tpot_seconds               = tpot_hist.snapshot();
            snap.e2e_latency_seconds        = e2e_hist.snapshot();
            stream->send_response(net::HttpResponse{200, "text/plain; version=0.0.4", api.headers(),
                                                    protocol::render_prometheus_metrics(snap)});
            return;
        }
        if (req.method == "GET" && req.path == "/stats") {
            const std::uint64_t now_ns = steady_now_ns();
            const auto esnap           = engine_rt.snapshot();
            const auto ssnap           = step_observer.table.snapshot();
            const auto& es             = esnap.engine_stats;
            const auto& kvp            = esnap.kv_pressure;
            const auto& pds            = esnap.pd_stats;
            obs::WindowRates w10{};
            {
                std::lock_guard wlk(window_mu);
                w10 = rolling_window.rates(10U);
            }
            std::optional<obs::BootReport> br;
            {
                std::lock_guard blk(boot_mu);
                br = boot_report;
            }
            const double uptime_s =
                (started_monotonic_ns > 0U && now_ns >= started_monotonic_ns)
                    ? (static_cast<double>(now_ns - started_monotonic_ns) / 1.0e9)
                    : 0.0;
            const double kv_util =
                kvp.total_usable_bytes > 0U
                    ? (static_cast<double>(kvp.total_live_bytes) /
                       static_cast<double>(kvp.total_usable_bytes))
                    : 0.0;
            observe_peak_kv(std::max(kv_util, kvp.peak_utilization));
            const double lifetime_peak_kv =
                lifetime_peak_kv_utilization.load(std::memory_order_relaxed);
            const double spec_acc =
                es.speculative_drafts_proposed > 0U
                    ? (static_cast<double>(es.speculative_drafts_accepted) /
                       static_cast<double>(es.speculative_drafts_proposed))
                    : 0.0;

            std::string out;
            out.reserve(2048);
            json::Writer w(out);
            w.begin_obj();
            w.key("schema_version");
            w.val_u64(3);
            w.key("version");
            w.val_str(ninfer::version_string());
            w.key("monotonic_ns");
            w.val_u64(now_ns);
            w.key("uptime_seconds");
            w.val_f64(uptime_s);

            w.key("instance");
            w.begin_obj();
            w.key("id");
            w.val_str(config.instance_id);
            w.key("model");
            w.val_str(config.model_id);
            w.key("role");
            w.val_str(role_name(esnap.role));
            w.key("healthy");
            w.val_bool(esnap.healthy);
            w.key("draining");
            w.val_bool(draining.load(std::memory_order_acquire));
            w.end_obj();

            w.key("memory");
            w.begin_obj();
            if (br.has_value()) {
                w.key("device_total_bytes");
                w.val_u64(br->device_total_bytes);
                w.key("device_free_post_boot_bytes");
                w.val_u64(br->device_free_post_boot_bytes);
                const std::uint64_t dp_mult = std::max<std::uint64_t>(1U, br->dp_size);
                w.key("kv_capacity_tokens_peak");
                w.val_u64(br->kv_capacity_tokens_peak);
                w.key("kv_capacity_tokens_at_max_batch");
                w.val_u64(br->kv_capacity_tokens_at_max_batch);
                w.key("kv_capacity_tokens_total_peak");
                w.val_u64(static_cast<std::uint64_t>(br->kv_capacity_tokens_peak) * dp_mult);
                w.key("kv_capacity_tokens_total_at_max_batch");
                w.val_u64(static_cast<std::uint64_t>(br->kv_capacity_tokens_at_max_batch) * dp_mult);
            }
            w.key("arena_usable_bytes");
            w.val_u64(kvp.total_usable_bytes);
            w.key("arena_live_bytes");
            w.val_u64(kvp.total_live_bytes);
            w.key("arena_available_bytes");
            w.val_u64(kvp.total_avail_bytes);
            w.key("arena_evictable_bytes");
            w.val_u64(kvp.total_evictable_bytes);
            w.key("host_available_bytes");
            w.val_u64(kvp.total_host_avail_bytes);
            w.key("kv_utilization");
            w.val_f64(kv_util);
            w.key("peak_kv_utilization");
            w.val_f64(lifetime_peak_kv);
            w.key("bottleneck_replica_id");
            w.val_u64(kvp.bottleneck_replica_id);
            w.end_obj();

            w.key("requests");
            w.begin_obj();
            w.key("active");
            w.val_u64(es.active_requests);
            w.key("queued");
            w.val_u64(es.queued_requests);
            w.key("prefilling");
            w.val_u64(es.prefilling_requests);
            w.key("decoding");
            w.val_u64(es.decoding_requests);
            w.key("promoting");
            w.val_u64(es.promoting_requests);
            w.key("queued_prefill_tokens");
            w.val_u64(es.queued_prefill_tokens);
            w.key("total");
            w.val_u64(requests_total.load(std::memory_order_relaxed));
            w.key("completed");
            w.val_u64(requests_completed.load(std::memory_order_relaxed));
            w.key("cancelled");
            w.val_u64(requests_cancelled.load(std::memory_order_relaxed));
            w.key("failed");
            w.val_u64(requests_failed.load(std::memory_order_relaxed));
            w.end_obj();

            w.key("totals");
            w.begin_obj();
            w.key("computed_prefill_tokens");
            w.val_u64(es.computed_prefill_tokens);
            w.key("reused_prompt_tokens");
            w.val_u64(es.reused_prompt_tokens);
            w.key("committed_decode_tokens");
            w.val_u64(es.committed_decode_tokens);
            w.key("decode_rounds");
            w.val_u64(es.decode_rounds);
            w.key("decode_row_rounds");
            w.val_u64(ssnap.decode.rows + ssnap.speculative_verify.rows);
            w.key("speculative_drafts_proposed");
            w.val_u64(es.speculative_drafts_proposed);
            w.key("speculative_drafts_accepted");
            w.val_u64(es.speculative_drafts_accepted);
            w.key("speculative_acceptance_rate");
            w.val_f64(spec_acc);
            w.key("preemptions");
            w.val_u64(es.preemptions);
            w.key("optimistic_rollbacks");
            w.val_u64(es.optimistic_rollbacks);
            w.key("hybrid_domain_steps");
            w.val_u64(es.hybrid_domain_steps);
            w.key("zero_source_commands");
            w.val_u64(es.zero_source_commands);
            w.end_obj();

            w.key("window_10s");
            w.begin_obj();
            w.key("window_seconds");
            w.val_f64(w10.window_seconds);
            w.key("prefill_tokens_per_second");
            w.val_f64(w10.prefill_tokens_per_second);
            w.key("decode_tokens_per_second");
            w.val_f64(w10.decode_tokens_per_second);
            w.key("average_batch");
            w.val_f64(w10.average_batch);
            w.key("step_cadence_ms");
            w.val_f64(w10.step_cadence_ms);
            w.key("speculative_acceptance_rate");
            w.val_f64(w10.speculative_acceptance_rate);
            w.key("tokens_per_round");
            w.val_f64(w10.tokens_per_round);
            w.key("prefix_cache_hit_rate");
            w.val_f64(w10.prefix_cache_hit_rate);
            w.end_obj();

            w.key("steps");
            obs::write_step_metrics_json(w, ssnap);

            w.key("host_cache");
            w.begin_obj();
            w.key("demotions_started");
            w.val_u64(es.host_demotions_started);
            w.key("demotions_completed");
            w.val_u64(es.host_demotions_completed);
            w.key("promotions_started");
            w.val_u64(es.host_promotions_started);
            w.key("promotions_completed");
            w.val_u64(es.host_promotions_completed);
            w.key("promotions_coalesced");
            w.val_u64(es.host_promotions_coalesced);
            w.key("promotions_skipped_cost");
            w.val_u64(es.host_promotions_skipped_cost);
            w.end_obj();

            w.key("pd");
            w.begin_obj();
            w.key("active_export_leases");
            w.val_u64(pds.active_export_leases);
            w.key("active_imports");
            w.val_u64(pds.active_imports);
            w.key("expired_export_leases");
            w.val_u64(pds.expired_export_leases);
            w.key("quarantined_peers");
            w.val_u64(pds.quarantined_peers);
            w.key("imports_completed");
            w.val_u64(pds.imports_completed);
            w.key("transfer_timeouts");
            w.val_u64(pds.transfer_timeouts);
            w.key("bytes_imported");
            w.val_u64(pds.bytes_imported);
            w.end_obj();

            if (config.eplb_stats_provider) {
                const auto est = config.eplb_stats_provider();
                w.key("eplb");
                w.begin_obj();
                w.key("steps_observed");
                w.val_u64(est.steps_observed);
                w.key("slow_windows");
                w.val_u64(est.slow_windows);
                w.key("fast_drifts");
                w.val_u64(est.fast_drifts);
                w.key("plans_proposed");
                w.val_u64(est.plans_proposed);
                w.key("plans_committed");
                w.val_u64(est.plans_committed);
                w.key("plans_aborted");
                w.val_u64(est.plans_aborted);
                w.key("slots_transferred");
                w.val_u64(est.slots_transferred);
                w.key("primary_swaps");
                w.val_u64(est.primary_swaps);
                w.key("replicas_created");
                w.val_u64(est.replicas_created);
                w.key("replicas_evicted");
                w.val_u64(est.replicas_evicted);
                w.key("calib_cache_hits");
                w.val_u64(est.calib_cache_hits);
                w.key("calib_cache_misses");
                w.val_u64(est.calib_cache_misses);
                w.key("last_drift_cosine");
                w.val_f64(est.last_drift_cosine);
                w.key("calibrated_slot_tax_us");
                w.val_f64(est.calibrated_slot_tax_us);
                w.end_obj();
            }

            w.end_obj();
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), std::move(out)});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            draining.store(true, std::memory_order_release);
            http->begin_drain();
            DeliveryItem item;
            item.kind = DeliveryItem::Kind::BroadcastDrain;
            push_delivery(std::move(item));
            stream->send_response(
                net::HttpResponse{200, "application/json", api.headers(), R"({"draining":true})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/refit") {
            std::uint64_t new_epoch = engine_rt.snapshot().engine_stats.weight_epoch + 1;
            try {
                if (!req.body.empty()) {
                    const auto doc = json::Doc::parse(req.body);
                    if (const auto ep = doc.root().find("epoch").try_u64()) new_epoch = *ep;
                }
            } catch (...) {}
            (void)engine_rt.request_refit(new_epoch);
            stream->send_response(net::HttpResponse{200, "application/json", api.headers(),
                                                    R"({"refit_queued":true})"});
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
            auto stream_fallback = stream;
            TaskPool::Task tsk = [this, api, r = std::move(req), st = std::move(stream)]() mutable {
                prepare_and_submit_direct(std::move(r), std::move(st), api);
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                stream_fallback->send_response(
                    api.error({503, "overloaded", "overloaded", "frontend queue saturated"}));
            }
            return;
        }

        stream->send_response(api.error({404, "not_found", "not_found", "unknown endpoint"}));
    }

    template <class Prompt>
    static void copy_boundaries(engine::RequestSpec& spec, const Prompt& prompt) {
        spec.semantic_boundaries.reserve(prompt.semantic_boundaries.size());
        for (const auto& sb : prompt.semantic_boundaries) {
            if (sb.token_offset <= spec.prompt_tokens.size()) {
                spec.semantic_boundaries.push_back({sb.token_offset, sb.is_system_or_tools_end});
            }
        }
        if (prompt.rewrite_recovery_frontier &&
            *prompt.rewrite_recovery_frontier <= spec.prompt_tokens.size()) {
            spec.rewrite_recovery_frontier = prompt.rewrite_recovery_frontier;
        }
    }

    void expand_media(const protocol::CanonicalRequest& request, frontend::PreparedPrompt& prompt,
                      engine::RequestSpec& spec, bool count_only, std::function<bool()> cancelled) {
        media::VisionPreparation prep(
            vision_budget, config.engine.model_spec.max_context_tokens,
            {.allow_local_files = false, .is_cancelled = std::move(cancelled)}, count_only);
        config.multimodal_hook(request, prompt, spec);
        // The template identifies the last intact turn by ordinal. Its token offset
        // is meaningful only after the preprocessor has inserted all visual units.
        prompt.rewrite_recovery_frontier.reset();
        if (const auto idx = prompt.rewrite_recovery_boundary_index) {
            prompt.rewrite_recovery_frontier = prompt.semantic_boundaries.at(*idx).token_offset;
        }
    }

    void prepare_output(engine::RequestSpec& spec) {
        const auto context = config.engine.model_spec.max_context_tokens;
        const auto prompt  = spec.prompt_tokens.size();
        if (!prompt && !spec.imported_from_pd)
            throw std::invalid_argument("prompt_tokens cannot be empty");
        if (context && prompt) {
            if (prompt > context)
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "expanded prompt length (" + std::to_string(prompt) +
                                       ") exceeds max_context_tokens (" + std::to_string(context) +
                                       ")");
            const auto cap = context - static_cast<std::uint32_t>(prompt) + 1U;
            if (!spec.max_output_tokens || spec.max_output_tokens > cap)
                spec.max_output_tokens = cap;
        }
        if (spec.thinking_budget && spec.max_output_tokens &&
            spec.max_output_tokens <
                *spec.thinking_budget +
                    std::max<std::size_t>(1, spec.reasoning_close_tokens.size()))
            throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                               "insufficient output capacity to close reasoning",
                               "/thinking_budget");
    }

    void bind_thinking_budget(engine::RequestSpec& spec) {
        if (!spec.thinking_budget) return;
        if (spec.grammar_session) {
            spec.grammar_session->attach_thinking_budget(
                *spec.thinking_budget, spec.reasoning_close, spec.reasoning_close_tokens);
        } else if (grammar_compiler) {
            spec.grammar_session = grammar_compiler->compile_thinking_budget(
                *spec.thinking_budget, spec.reasoning_close, spec.reasoning_close_tokens);
        } else {
            throw RequestError(
                RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                "thinking_budget enforcement requires a grammar compiler on this route",
                "/thinking_budget");
        }
        // The precompiled session owns enforcement. Core binds only uncompiled requests.
        spec.thinking_budget.reset();
    }

    void prepare_and_submit_direct(net::HttpRequest http_req,
                                   std::shared_ptr<net::ResponseStream> stream,
                                   const HttpApi& api) {
        const std::uint64_t received_ns = steady_now_ns();
        const bool want_metrics         = header_requests_metrics(http_req);
        const std::string trace_id      = http_req.trace.traceparent;
        const auto thdrs                = api.headers();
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
            if (creq.api != protocol::ApiFormat::AnthropicMessages && !creq.model.empty() &&
                creq.model != config.model_id)
                throw RequestError(RequestErrorKind::ModelNotFound, "unknown model: " + creq.model);
        } catch (const std::exception& e) {
            stream->send_response(api.error(protocol::classify_request_error(e)));
            return;
        }

        if (draining.load(std::memory_order_acquire)) {
            stream->send_response(api.error({503, "draining", "draining", "server is draining"}));
            return;
        }
        const auto esnap = engine_rt.snapshot();
        if (!esnap.healthy) {
            stream->send_response(
                api.error({503, "service_unavailable", "service_unavailable",
                           esnap.fatal_error.empty() ? "engine is unhealthy" : esnap.fatal_error}));
            return;
        }
        if (esnap.role == ServingRole::PrefillOnly || esnap.role == ServingRole::DecodeOnly) {
            const char* role_name =
                (esnap.role == ServingRole::PrefillOnly) ? "prefill-only" : "decode-only";
            stream->send_response(
                api.error({503, "role_mismatch", "role_mismatch",
                           std::string("this instance runs in ") + role_name +
                               " mode and only accepts internal PD mux requests"}));
            return;
        }
        if (creq.model.empty()) creq.model = config.model_id;
        frontend::PreparedPrompt prepared;
        std::unique_ptr<frontend::StreamingOutputDecoder> decoder;
        engine::RequestSpec rspec;
        try {
            const std::size_t limit = count_only ? 0 : config.engine.model_spec.max_context_tokens;
            const frontend::PrepareOptions prep_opts{
                .defer_multimodal_tokenization = static_cast<bool>(config.multimodal_hook),
                .sampling_defaults             = config.engine.model_spec.sampling_defaults,
                .max_prompt_tokens             = limit ? limit + 1 : 0,
            };
            prepared = frontend->prepare_prompt(creq, prep_opts);
            check_prompt_limit(prepared, limit);
            if (prepared.has_multimodal() && !config.multimodal_hook) {
                throw std::invalid_argument("model cannot process media inputs");
            }
            if (prepared.has_multimodal()) {
                if (stream->is_cancelled()) return;
                expand_media(creq, prepared, rspec, count_only,
                             [stream] { return stream->is_cancelled(); });
                check_prompt_limit(prepared, limit);
            }
            protocol::validate_prompt_tokens(prepared.token_ids,
                                             config.engine.model_spec.vocab_size);
            if (count_only) {
                stream->send_response(net::HttpResponse{
                    200, "application/json", thdrs,
                    protocol::encode_input_count(creq.api, prepared.token_ids.size())});
                return;
            }
            decoder  = frontend->create_output_decoder(creq, &prepared);
            rspec.prompt_tokens          = std::move(prepared.token_ids);
            rspec.max_output_tokens      = creq.sampling.max_tokens.value_or(0U);
            rspec.thinking_budget        = prepared.thinking_budget;
            rspec.reasoning_close_tokens = std::move(prepared.reasoning_close_tokens);
            prepare_output(rspec);
            if (grammar_compiler)
                rspec.grammar_session = grammar_compiler->compile_async(prepared);
            rspec.reasoning_close = std::move(prepared.reasoning_close);
            bind_thinking_budget(rspec);
        } catch (const std::exception& e) {
            stream->send_response(api.error(protocol::classify_request_error(e)));
            return;
        }

        if (stream->is_cancelled()) return;

        requests_total.fetch_add(1, std::memory_order_relaxed);
        requests_active.fetch_add(1, std::memory_order_relaxed);

        const model::RequestId eng_id = next_req_id.fetch_add(1, std::memory_order_relaxed);
        const std::string resp_id =
            (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" + response_salt : "chatcmpl-") +
            std::to_string(next_resp_id.fetch_add(1, std::memory_order_relaxed));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));

        const auto prompt_n     = static_cast<std::uint32_t>(rspec.prompt_tokens.size());
        rspec.request_id        = eng_id;
        rspec.namespace_id      = prepared.namespace_id;
        rspec.mm_tags           = std::move(prepared.mm_tags);
        rspec.require_exact_swa = creq.require_exact_swa;
        rspec.sampling          = resolve_sampling(creq.sampling, prepared.sampling_defaults);
        rspec.constraint        = std::move(prepared.constraint);
        rspec.continuation      = std::move(prepared.continuation);
        copy_boundaries(rspec, prepared);
        const std::uint64_t arrival_ns = steady_now_ns();
        rspec.arrival_ns               = arrival_ns;

        auto sess = std::make_shared<DirectRequestSession>(
            eng_id, std::move(creq), resp_id, now_ts, prompt_n, received_ns, arrival_ns, trace_id,
            want_metrics, stream, std::move(decoder), thdrs);

        // Register session on delivery_thread BEFORE submitting to EngineRuntime!
        DeliveryItem reg;
        reg.kind        = DeliveryItem::Kind::RegisterDirect;
        reg.req_id      = eng_id;
        reg.direct_sess = std::move(sess);
        push_delivery(std::move(reg));

        stream->set_on_cancel([this, eng_id]() {
            engine_rt.cancel(eng_id);
            DeliveryItem c;
            c.kind   = DeliveryItem::Kind::ClientCancel;
            c.req_id = eng_id;
            push_delivery(std::move(c));
        });
        stream->set_on_writable([this, eng_id]() {
            DeliveryItem w;
            w.kind   = DeliveryItem::Kind::Writable;
            w.req_id = eng_id;
            push_delivery(std::move(w));
        });

        (void)engine_rt.submit(std::move(rspec));
        if (stream->is_cancelled()) { engine_rt.cancel(eng_id); }
    }

    // ---------- Internal Same-Port Mux Worker handling ----------

    void handle_mux_upgrade(std::shared_ptr<net::MuxSession> sess) {
        const std::uint64_t sid = sess->session_id();
        {
            std::lock_guard lk(mux_mu);
            mux_sessions[sid] = sess;
        }

        std::weak_ptr<net::MuxSession> weak_sess = sess;
        sess->set_callbacks(
            [this, weak_sess, sid](net::MuxFrame frame) {
                auto s = weak_sess.lock();
                if (!s) return;
                handle_mux_frame(std::move(s), sid, std::move(frame));
            },
            [this, sid](std::string) {
                std::vector<model::RequestId> to_cancel;
                {
                    std::lock_guard lk(mux_mu);
                    mux_sessions.erase(sid);
                    for (auto it = mux_stream_to_req.begin(); it != mux_stream_to_req.end();) {
                        if (it->first.session_id == sid) {
                            auto& ms = *it->second;
                            if (ms.state.exchange(MuxRequestSession::State::Cancelled) ==
                                MuxRequestSession::State::Submitted)
                                to_cancel.push_back(ms.req_id);
                            it = mux_stream_to_req.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                for (model::RequestId rid : to_cancel) engine_rt.cancel(rid);
                DeliveryItem item;
                item.kind    = DeliveryItem::Kind::MuxSessionClosed;
                item.sess_id = sid;
                push_delivery(std::move(item));
            });

        sess->start();

        // Immediately advertise worker identity & initial telemetry over Mux!
        (void)sess->send_frame(0, net::MuxTag::Hello, encode_mux_hello(build_hello()));
        const auto snap = engine_rt.snapshot();
        (void)sess->send_frame(
            0, net::MuxTag::TelemetryDelta,
            encode_mux_telemetry(MuxTelemetryDelta{build_telemetry_from_snapshot(snap)}));
    }

    // Both token counting and generation expand exactly the same segmented prompt.
    template <class Request>
    static frontend::PreparedPrompt take_mux_prompt(Request& req, std::vector<TokenId> tokens,
                                                    std::vector<context::MultimodalTag> tags) {
        frontend::PreparedPrompt prompt;
        prompt.rendered_prompt = std::move(req.rendered_prompt);
        prompt.token_ids       = std::move(tokens);
        prompt.mm_tags         = std::move(tags);
        prompt.media_refs      = std::move(req.media_refs);
        prompt.literal_spans   = std::move(req.literal_spans);
        prompt.semantic_byte_boundaries.assign(req.semantic_byte_boundaries.begin(),
                                               req.semantic_byte_boundaries.end());
        prompt.semantic_boundary_roles         = std::move(req.semantic_boundary_roles);
        prompt.rewrite_recovery_boundary_index = req.rewrite_recovery_boundary_index;
        prompt.segment_boundaries.assign(req.segment_boundaries.begin(),
                                         req.segment_boundaries.end());
        prompt.media_placeholders = std::move(req.media_placeholders);
        return prompt;
    }

    void compile_mux_grammar(engine::RequestSpec& spec,
                             std::shared_ptr<const frontend::ToolCallOutputContract> tools) {
        prepare_output(spec);
        if (grammar_compiler && (tools || spec.constraint)) {
            frontend::PreparedPrompt prompt;
            prompt.constraint      = spec.constraint;
            prompt.reasoning_close = spec.reasoning_close;
            prompt.starts_in_reasoning = !prompt.reasoning_close.empty();
            prompt.continuation    = spec.continuation;
            prompt.tool_contract   = std::move(tools);
            spec.grammar_session   = grammar_compiler->compile_async(prompt);
        }
        bind_thinking_budget(spec);
    }

    static MuxErrorPayload expired_lease() {
        return {504, "lease_expired", "prefill export expired before import"};
    }

    auto mux_rejection(const std::shared_ptr<net::MuxSession>& sess, std::uint32_t sid,
                       model::RequestId id) {
        return [this, sess, sid, id](MuxErrorPayload error) {
            {
                std::lock_guard lk(mux_mu);
                const auto it = mux_stream_to_req.find(MuxStreamKey{sess->session_id(), sid});
                if (it == mux_stream_to_req.end() || it->second->req_id != id) return;
                mux_stream_to_req.erase(it);
            }
            DeliveryItem unreg;
            unreg.kind   = DeliveryItem::Kind::UnregisterMux;
            unreg.req_id = id;
            push_delivery(std::move(unreg));
            (void)sess->send_frame(sid, net::MuxTag::Error, encode_mux_error(error),
                                   net::kMuxFlagEndStream | net::kMuxFlagError);
        };
    }

    void count_media_tokens(const std::shared_ptr<net::MuxSession>& sess, std::uint32_t sid,
                            frontend::PreparedPrompt prompt) {
        auto ms       = std::make_shared<MuxRequestSession>();
        ms->req_id    = next_req_id.fetch_add(1, std::memory_order_relaxed);
        ms->sess_id   = sess->session_id();
        ms->stream_id = sid;
        ms->sess      = sess;
        {
            std::lock_guard lk(mux_mu);
            mux_stream_to_req[MuxStreamKey{ms->sess_id, sid}] = ms;
        }
        auto reject         = mux_rejection(sess, sid, ms->req_id);
        TaskPool::Task task = [this, ms, reject, prompt = std::move(prompt)]() mutable {
            if (ms->cancelled()) return;
            try {
                if (!config.multimodal_hook || !prompt.has_multimodal())
                    throw std::invalid_argument("model cannot count media tokens");
                engine::RequestSpec scratch;
                expand_media({}, prompt, scratch, true, [ms] { return ms->cancelled(); });
                erase_mux_tracking(*ms);
                if (ms->cancelled()) return;
                const auto count = static_cast<std::uint32_t>(prompt.token_ids.size());
                (void)ms->sess->send_frame(ms->stream_id, net::MuxTag::StreamEnd,
                                           encode_mux_stream_end({"stop", count}),
                                           net::kMuxFlagEndStream);
            } catch (const std::exception& ex) {
                reject(mux_error(protocol::classify_request_error(ex)));
            }
        };
        if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted)
            reject({503, "overloaded", "multimodal queue full"});
    }

    template <class Submit>
    void handoff(const std::shared_ptr<MuxRequestSession>& ms, Submit submit) {
        // Serialize the CAS and enqueue with Cancel, so cancel never overtakes submit.
        std::lock_guard lk(mux_mu);
        auto pending = MuxRequestSession::State::Pending;
        if (ms->state.compare_exchange_strong(pending, MuxRequestSession::State::Submitted))
            submit();
    }

    template <class Request>
    void submit_mux_request(const std::shared_ptr<MuxRequestSession>& ms, Request& request,
                            engine::RequestSpec&& spec, context::PeerId peer = {},
                            std::uint64_t lease_id = 0, std::uint64_t lease_deadline_ns = 0) {
        auto reject = mux_rejection(ms->sess, ms->stream_id, spec.request_id);
        // Validate constraints on the frontend pool before submitting to EngineRuntime.
        const bool compile =
            grammar_compiler && (request.tool_contract || spec.constraint || spec.thinking_budget);
        auto submit =
            [this, ms, peer, lease_id, lease_deadline_ns, reject,
             tools = std::move(request.tool_contract)](engine::RequestSpec& target) mutable {
                if (ms->cancelled()) return;
                compile_mux_grammar(target, std::move(tools));
                if (target.imported_from_pd && steady_now_ns() >= lease_deadline_ns) {
                    reject(expired_lease());
                    return;
                }
                handoff(ms, [&] {
                    target.arrival_ns = steady_now_ns();
                    if (target.imported_from_pd)
                        (void)engine_rt.start_pd_import(std::move(target), peer, lease_id, {});
                    else
                        (void)engine_rt.submit(std::move(target));
                });
            };
        if (request.media_refs.empty() && !compile) {
            try {
                submit(spec);
            } catch (const std::exception& ex) {
                reject(mux_error(protocol::classify_request_error(ex)));
            }
            return;
        }

        std::unique_ptr<frontend::PreparedPrompt> prep;
        if (!request.media_refs.empty()) {
            prep = std::make_unique<frontend::PreparedPrompt>(take_mux_prompt(
                request, std::move(spec.prompt_tokens), std::move(spec.mm_tags)));
        }
        TaskPool::Task task = [this, ms, submit = std::move(submit), reject, prep = std::move(prep),
                               spec = std::move(spec)]() mutable {
            try {
                if (prep) {
                    if (ms->cancelled()) return;
                    expand_media({}, *prep, spec, false, [ms] { return ms->cancelled(); });
                    if (ms->cancelled()) return;
                    DeliveryItem upd;
                    upd.kind          = DeliveryItem::Kind::UpdateMuxPrompt;
                    upd.req_id        = spec.request_id;
                    upd.prompt_tokens = prep->token_ids;
                    upd.mm_tags       = prep->mm_tags;
                    push_delivery(std::move(upd));
                    spec.prompt_tokens = std::move(prep->token_ids);
                    spec.mm_tags       = std::move(prep->mm_tags);
                    copy_boundaries(spec, *prep);
                }
                submit(spec);
            } catch (const std::exception& ex) {
                reject(mux_error(protocol::classify_request_error(ex)));
            }
        };
        if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted) {
            reject({503, "overloaded", "frontend queue full"});
        }
    }

    void handle_mux_frame(std::shared_ptr<net::MuxSession> sess, std::uint64_t sess_id,
                          net::MuxFrame frame) {
        const std::uint32_t sid = frame.header.stream_id;

        if (frame.header.tag == net::MuxTag::DisconnectPeer) {
            try {
                const auto dp = decode_mux_disconnect(frame.payload);
                if (!dp.active_lease_ids.empty() &&
                    (dp.prefill_instance_id != config.numeric_instance_id ||
                     dp.prefill_epoch != config.incarnation_epoch))
                    return;
                disconnect_rx.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard lock(pd_conn_mu);
                    prefill_caps.erase(context::PeerId{dp.instance_id, dp.incarnation_epoch});
                }
                engine_rt.on_peer_disconnected(
                    context::PeerId{dp.instance_id, dp.incarnation_epoch}, dp.active_lease_ids);
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::BindLeasePeer) {
            try {
                const auto bl = decode_mux_bind_lease_peer(frame.payload);
                engine_rt.bind_export_lease_peer(
                    bl.export_lease_id, context::PeerId{bl.decode_instance_id, bl.decode_epoch});
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::PdConnectReq) {
            try {
                auto creq = std::make_shared<MuxPdConnectReq>(
                    decode_mux_pd_connect_req(frame.payload));
                TaskPool::Task task = [this, sess, creq]() {
                    MuxPdConnectResp resp{};
                    resp.connect_req_id      = creq->connect_req_id;
                    resp.prefill_instance_id = creq->prefill_instance_id;
                    resp.prefill_epoch       = creq->prefill_epoch;
                    resp.decode_instance_id  = creq->decode_instance_id;
                    resp.decode_epoch        = creq->decode_epoch;
                    try {
                        std::vector<model::PdHandshake> batch;
                        for (auto& e : creq->entries) {
                            batch.push_back({e.src_rank,
                                {config.numeric_instance_id, config.incarnation_epoch, e.src_rank},
                                {creq->decode_instance_id, creq->decode_epoch, e.dst_rank},
                                e.tier, {}, std::move(e.blob)});
                        }
                        backend_ref.pd_accept_peers(batch);
                        for (auto& h : batch)
                            resp.entries.push_back({h.remote.global_rank, h.local_rank, h.tier, std::move(h.blob)});
                        resp.ok = true;
                    } catch (const std::exception& ex) {
                        resp.ok    = false;
                        resp.error = ex.what();
                    }
                    (void)sess->send_frame(0U, net::MuxTag::PdConnectResp,
                                           encode_mux_pd_connect_resp(resp));
                };
                (void)frontend_pool.try_enqueue(task);
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::PdConnectResp) {
            try {
                auto resp = decode_mux_pd_connect_resp(frame.payload);
                std::shared_ptr<PendingPdConnect> pending;
                {
                    std::lock_guard lk(pd_conn_mu);
                    if (auto it = pending_pd_connects.find(resp.connect_req_id);
                        it != pending_pd_connects.end()) {
                        pending = std::move(it->second);
                        pending_pd_connects.erase(it);
                    }
                }
                if (pending) { pending->resp_promise.set_value(std::move(resp)); }
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::ReleaseLease) {
            try {
                const auto rl = decode_mux_release_lease(frame.payload);
                engine_rt.release_export_lease(rl.export_lease_id);
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::Cancel) {
            std::shared_ptr<MuxRequestSession> ms;
            using State = MuxRequestSession::State;
            State prior;
            {
                std::lock_guard lk(mux_mu);
                const auto it = mux_stream_to_req.find(MuxStreamKey{sess_id, sid});
                if (it == mux_stream_to_req.end()) return;
                ms    = it->second;
                prior = ms->state.exchange(State::Cancelled);
            }
            if (prior == State::Submitted) engine_rt.cancel(ms->req_id);
            if (prior == State::Pending)
                mux_rejection(sess, sid, ms->req_id)({499, "request_cancelled", "cancelled"});
            return;
        }

        if (draining.load(std::memory_order_acquire) &&
            (frame.header.tag == net::MuxTag::PrefillRequest ||
             frame.header.tag == net::MuxTag::DecodeImportRequest ||
             frame.header.tag == net::MuxTag::UnifiedRequest)) {
            (void)sess->send_frame(
                sid, net::MuxTag::Error,
                encode_mux_error(MuxErrorPayload{503, "server_draining", "worker is draining"}),
                net::kMuxFlagEndStream | net::kMuxFlagError);
            return;
        }

        if (frame.header.tag == net::MuxTag::PrefillRequest) {
            MuxPrefillRequest preq;
            try {
                preq = decode_mux_prefill_req(frame.payload);
                if (!preq.media_refs.empty() && !config.multimodal_hook) {
                    throw std::invalid_argument("model cannot process media inputs");
                }
            } catch (const std::exception& e) {
                (void)sess->send_frame(
                    sid, net::MuxTag::Error,
                    encode_mux_error(mux_error(protocol::classify_request_error(e))),
                    net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            if (preq.count_only) {
                count_media_tokens(
                    sess, sid,
                    take_mux_prompt(preq, std::move(preq.tokens), std::move(preq.mm_tags)));
                return;
            }
            if (!preq.traceparent.empty()) {
                std::lock_guard lk(trace_mu);
                last_traceparent = preq.traceparent;
            }

            const model::RequestId req_id = next_req_id.fetch_add(1, std::memory_order_relaxed);
            auto ms                       = std::make_shared<MuxRequestSession>();
            ms->mode                      = MuxRequestSession::Mode::Prefill;
            ms->req_id                    = req_id;
            ms->sess_id                   = sess_id;
            ms->stream_id                 = sid;
            ms->sess                      = sess;
            ms->dispatch                  = preq.dispatch;
            ms->namespace_id              = preq.namespace_id;
            ms->lora_id                   = preq.lora_id;
            ms->prompt_tokens             = preq.tokens;
            ms->mm_tags                   = preq.mm_tags;
            ms->decode_peer               = context::PeerId{preq.decode_instance_id, preq.decode_epoch};
            ms->started_at                = std::chrono::steady_clock::now();

            {
                std::lock_guard lk(mux_mu);
                mux_stream_to_req[MuxStreamKey{sess_id, sid}] = ms;
            }

            DeliveryItem reg;
            reg.kind     = DeliveryItem::Kind::RegisterMux;
            reg.req_id   = req_id;
            reg.mux_sess = ms;
            push_delivery(std::move(reg));

            engine::RequestSpec rspec;
            rspec.request_id        = req_id;
            rspec.namespace_id      = preq.namespace_id;
            rspec.prompt_tokens     = std::move(preq.tokens);
            rspec.mm_tags           = std::move(preq.mm_tags);
            rspec.max_output_tokens = preq.max_output_tokens;
            rspec.sampling          = std::move(preq.sampling);
            rspec.constraint        = std::move(preq.constraint);
            rspec.thinking_budget        = preq.thinking_budget;
            rspec.reasoning_close_tokens = std::move(preq.reasoning_close_tokens);
            rspec.reasoning_close   = std::move(preq.reasoning_close);
            rspec.continuation      = std::move(preq.continuation);
            rspec.lora_id           = preq.lora_id;
            rspec.require_exact_swa      = preq.require_exact_swa;
            rspec.target_replica_id = preq.target_replica_id;
            if (preq.media_refs.empty()) copy_boundaries(rspec, preq);
            rspec.arrival_ns        = steady_now_ns();
            submit_mux_request(ms, preq, std::move(rspec));
            return;
        }

        if (frame.header.tag == net::MuxTag::DecodeImportRequest ||
            frame.header.tag == net::MuxTag::UnifiedRequest) {
            const auto received_ns = steady_now_ns();
            MuxDecodeRequest dreq;
            try {
                dreq = decode_mux_decode_req(frame.payload);
                if (!dreq.media_refs.empty() &&
                    (!config.multimodal_hook || !dreq.is_unified_direct)) {
                    throw std::invalid_argument("model cannot process media inputs");
                }
            } catch (const std::exception& e) {
                (void)sess->send_frame(
                    sid, net::MuxTag::Error,
                    encode_mux_error(mux_error(protocol::classify_request_error(e))),
                    net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            const auto deadline_ns = received_ns + dreq.lease_expires_in_ms * 1'000'000ULL;
            if (!dreq.is_unified_direct && steady_now_ns() >= deadline_ns) {
                (void)sess->send_frame(sid, net::MuxTag::Error, encode_mux_error(expired_lease()),
                                       net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            if (dreq.count_only) {
                count_media_tokens(
                    sess, sid,
                    take_mux_prompt(dreq, std::move(dreq.prompt_tokens), std::move(dreq.mm_tags)));
                return;
            }
            if (!dreq.traceparent.empty()) {
                std::lock_guard lk(trace_mu);
                last_traceparent = dreq.traceparent;
            }

            const model::RequestId req_id = next_req_id.fetch_add(1, std::memory_order_relaxed);
            auto ms                       = std::make_shared<MuxRequestSession>();
            ms->mode = dreq.is_unified_direct ? MuxRequestSession::Mode::Unified
                                              : MuxRequestSession::Mode::Decode;
            ms->req_id        = req_id;
            ms->sess_id       = sess_id;
            ms->stream_id     = sid;
            ms->sess          = sess;
            ms->namespace_id  = dreq.namespace_id;
            ms->lora_id       = dreq.lora_id;
            ms->prompt_tokens = dreq.prompt_tokens;
            ms->mm_tags       = dreq.mm_tags;
            ms->started_at    = std::chrono::steady_clock::now();

            {
                std::lock_guard lk(mux_mu);
                mux_stream_to_req[MuxStreamKey{sess_id, sid}] = ms;
            }

            DeliveryItem reg;
            reg.kind     = DeliveryItem::Kind::RegisterMux;
            reg.req_id   = req_id;
            reg.mux_sess = ms;
            push_delivery(std::move(reg));

            engine::RequestSpec rspec;
            rspec.request_id        = req_id;
            rspec.namespace_id      = dreq.namespace_id;
            rspec.prompt_tokens     = std::move(dreq.prompt_tokens);
            rspec.mm_tags           = std::move(dreq.mm_tags);
            rspec.max_output_tokens = dreq.max_output_tokens;
            rspec.sampling          = std::move(dreq.sampling);
            rspec.constraint        = std::move(dreq.constraint);
            rspec.thinking_budget        = dreq.thinking_budget;
            rspec.reasoning_close_tokens = std::move(dreq.reasoning_close_tokens);
            rspec.reasoning_close   = std::move(dreq.reasoning_close);
            rspec.continuation      = std::move(dreq.continuation);
            rspec.lora_id           = dreq.lora_id;
            rspec.imported_from_pd  = !dreq.is_unified_direct;
            rspec.pd_imported_nodes = std::move(dreq.exported_node_ids);
            rspec.pd_first_token    = dreq.first_token;
            // D receives a remaining budget. The engine counts the imported P token too.
            if (rspec.imported_from_pd && rspec.pd_first_token && rspec.max_output_tokens)
                ++rspec.max_output_tokens;
            if (dreq.media_refs.empty()) copy_boundaries(rspec, dreq);
            rspec.arrival_ns        = steady_now_ns();

            rspec.mrope             = dreq.mrope;
            rspec.require_exact_swa = dreq.require_exact_swa;
            rspec.target_replica_id = dreq.target_replica_id;
            if (!dreq.is_unified_direct) {
                rspec.pd_lease_deadline_ns = deadline_ns;
                const context::PeerId ppeer{dreq.prefill_instance_id, dreq.prefill_epoch};
                if (!dreq.context_manifest_blob.empty()) {
                    auto reject = mux_rejection(sess, sid, req_id);
                    try {
                        if (!dreq.prefill_layout_blob.empty()) {
                            engine_rt.register_remote_pd_layout(
                                ppeer, model::decode_pd_instance_layout(dreq.prefill_layout_blob));
                        }
                        {
                            // The router omits confirmed layouts on subsequent imports.
                            std::lock_guard lock(pd_conn_mu);
                            if (!dreq.prefill_transport_caps_blob.empty())
                                prefill_caps[ppeer] = dreq.prefill_transport_caps_blob;
                            else if (auto it = prefill_caps.find(ppeer); it != prefill_caps.end())
                                dreq.prefill_transport_caps_blob = it->second;
                        }
                        auto src_mf = model::decode_pd_context_manifest(dreq.context_manifest_blob);
                        const auto src_layout_opt = engine_rt.remote_pd_layout(ppeer);
                        if (!src_layout_opt.has_value()) {
                            throw std::runtime_error("missing remote prefill PdInstanceLayout");
                        }
                        // Dispatch 1-RTT PD link check/handshake off the Mux I/O thread!
                        struct PdImportStartCtx {
                            std::shared_ptr<net::MuxSession> sess;
                            context::PeerId ppeer{};
                            std::uint64_t lease_id = 0;
                            engine::RequestSpec rspec;
                            model::PdContextManifest mf;
                            model::PdInstanceLayout sl;
                            std::vector<std::byte> caps;
                            std::shared_ptr<const frontend::ToolCallOutputContract> tool_contract;
                        };

                        auto ictx           = std::make_shared<PdImportStartCtx>(PdImportStartCtx{
                            sess, ppeer, dreq.export_lease_id, std::move(rspec), std::move(src_mf),
                            *src_layout_opt, std::move(dreq.prefill_transport_caps_blob),
                            std::move(dreq.tool_contract)});
                        TaskPool::Task task = [this, ms, ictx, deadline_ns, reject]() {
                            const auto expired = [&] {
                                if (ms->cancelled()) return true;
                                if (steady_now_ns() < deadline_ns) return false;
                                reject(expired_lease());
                                return true;
                            };
                            if (expired()) return;
                            const auto err =
                                ensure_pd_connected(ictx->sess, ictx->ppeer, ictx->sl, ictx->mf, ictx->caps);
                            if (expired()) return;
                            if (!err.empty()) {
                                reject({503, "decode_import_busy", "PD connect failed: " + err});
                                return;
                            }
                            try {
                                compile_mux_grammar(ictx->rspec,
                                                    std::move(ictx->tool_contract));
                                if (expired()) return;
                                handoff(ms, [&] {
                                    (void)engine_rt.start_pd_manifest_import(
                                        std::move(ictx->rspec), ictx->ppeer, ictx->lease_id,
                                        std::move(ictx->mf));
                                });
                            } catch (const std::exception& ex) {
                                reject(mux_error(protocol::classify_request_error(ex)));
                            }
                        };
                        if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted)
                            reject({503, "decode_import_busy", "frontend handshake queue full"});
                    } catch (const std::exception& ex) {
                        reject({500, "decode_import_error", ex.what()});
                    }
                } else {
                    submit_mux_request(ms, dreq, std::move(rspec), ppeer, dreq.export_lease_id,
                                       deadline_ns);
                }
            } else {
                submit_mux_request(ms, dreq, std::move(rspec));
            }
        }
    }
};

ServingRuntime::ServingRuntime(ServingConfig config, model::ExecutionBackend& backend,
                               std::unique_ptr<frontend::TextFrontend> frontend,
                               text::GrammarCompiler* grammar_compiler,
                               engine::TransferSubmitter* transfer)
    : impl_(std::make_unique<Impl>(std::move(config), backend, std::move(frontend),
                                   grammar_compiler, transfer)) {}

ServingRuntime::~ServingRuntime() { stop(); }

void ServingRuntime::start() {
    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->started_monotonic_ns  = steady_now_ns();
    impl_->last_window_sample_ns = impl_->started_monotonic_ns;
    impl_->last_status_log_ns    = impl_->started_monotonic_ns;
    impl_->delivery_thread       = std::thread([this]() { impl_->delivery_loop(); });
    impl_->engine_rt.start();
    impl_->http->start();
}

void ServingRuntime::begin_drain() {
    impl_->draining.store(true, std::memory_order_release);
    impl_->http->begin_drain();
    Impl::DeliveryItem item;
    item.kind = Impl::DeliveryItem::Kind::BroadcastDrain;
    impl_->push_delivery(std::move(item));
}

bool ServingRuntime::wait_drained(std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    if (!impl_->http->wait_drained(timeout)) return false;
    std::unique_lock lk(impl_->mux_drain_mu);
    return impl_->mux_drain_cv.wait_until(lk, deadline, [&]() {
        return impl_->mux_requests_active.load(std::memory_order_acquire) == 0;
    });
}

void ServingRuntime::stop() {
    if (!impl_) return;
    impl_->draining.store(true, std::memory_order_release);
    if (impl_->http) impl_->http->stop();
    impl_->frontend_pool.shutdown();
    {
        std::vector<std::shared_ptr<net::MuxSession>> to_close;
        {
            std::lock_guard lk(impl_->mux_mu);
            for (auto& [id, s] : impl_->mux_sessions) {
                (void)id;
                if (s) to_close.push_back(std::move(s));
            }
            impl_->mux_sessions.clear();
            impl_->mux_stream_to_req.clear();
        }
        for (auto& s : to_close) s->close();
    }
    impl_->engine_rt.stop();
    impl_->stop_flag.store(true, std::memory_order_release);
    impl_->delivery_cv.notify_all();
    if (impl_->delivery_thread.joinable()) impl_->delivery_thread.join();
    impl_->direct_sessions.clear();
    impl_->mux_requests.clear();
}

std::uint16_t ServingRuntime::port() const noexcept { return impl_->http->port(); }

bool ServingRuntime::ready() const noexcept {
    return impl_->engine_rt.snapshot().healthy &&
           !impl_->draining.load(std::memory_order_acquire);
}

std::uint64_t ServingRuntime::disconnect_notifications_received() const noexcept {
    return impl_->disconnect_rx.load(std::memory_order_acquire);
}

std::uint64_t ServingRuntime::export_leases_released() const noexcept {
    return impl_->engine_rt.snapshot().export_leases_released;
}

std::string ServingRuntime::last_mux_traceparent() const {
    std::lock_guard lk(impl_->trace_mu);
    return impl_->last_traceparent;
}

engine::PdStats ServingRuntime::pd_stats() const noexcept {
    return impl_->engine_rt.snapshot().pd_stats;
}

engine::EngineStats ServingRuntime::engine_stats() const noexcept {
    return impl_->engine_rt.snapshot().engine_stats;
}

obs::ShutdownSummary ServingRuntime::shutdown_summary() const {
    const std::uint64_t now_ns = steady_now_ns();
    const auto esnap           = impl_->engine_rt.snapshot();
    obs::ShutdownSummary out{};
    if (impl_->started_monotonic_ns > 0U && now_ns >= impl_->started_monotonic_ns) {
        out.uptime_seconds =
            static_cast<double>(now_ns - impl_->started_monotonic_ns) / 1.0e9;
    }
    out.completed_requests      = impl_->requests_completed.load(std::memory_order_relaxed);
    out.cancelled_requests      = impl_->requests_cancelled.load(std::memory_order_relaxed);
    out.failed_requests         = impl_->requests_failed.load(std::memory_order_relaxed);
    out.computed_prefill_tokens = esnap.engine_stats.computed_prefill_tokens;
    out.committed_decode_tokens = esnap.engine_stats.committed_decode_tokens;
    out.spec_drafts_proposed    = esnap.engine_stats.speculative_drafts_proposed;
    out.spec_drafts_accepted    = esnap.engine_stats.speculative_drafts_accepted;
    out.peak_kv_utilization =
        std::max(impl_->lifetime_peak_kv_utilization.load(std::memory_order_relaxed),
                 esnap.kv_pressure.peak_utilization);
    out.preemptions             = esnap.engine_stats.preemptions;
    return out;
}

void ServingRuntime::set_boot_report(obs::BootReport report) {
    std::lock_guard lk(impl_->boot_mu);
    impl_->boot_report = std::move(report);
}

} // namespace ninfer::serve
