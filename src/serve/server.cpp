#include "ninfer/serve/server.h"
#include "ninfer/version.h"
#include "ninfer/obs/format_pretty.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/obs/prometheus.h"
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
#include <charconv>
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

std::uint64_t unix_ms() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::system_clock::now().time_since_epoch())
                                          .count());
}

std::string_view api_name(protocol::ApiFormat api) {
    switch (api) {
    case protocol::ApiFormat::AnthropicMessages:
        return "messages";
    case protocol::ApiFormat::OpenAiResponses:
        return "responses";
    case protocol::ApiFormat::OpenAiCompletions:
        return "completions";
    case protocol::ApiFormat::OpenAiChat:
        return "chat";
    }
    return {};
}

std::uint64_t elapsed(std::uint64_t start, std::uint64_t end) {
    return start && end > start ? end - start : 0;
}

std::uint64_t decode_busy_ns(const obs::StepMetricsSnapshot& steps) {
    return steps.decode.busy_cadence_ns + steps.speculative_verify.busy_cadence_ns +
           steps.mixed.busy_cadence_ns;
}

std::optional<std::string_view> query_arg(std::string_view query, std::string_view key) {
    if (query.starts_with('?')) query.remove_prefix(1);
    while (!query.empty()) {
        const auto end   = query.find('&');
        const auto field = query.substr(0, end);
        const auto eq    = field.find('=');
        if (field.substr(0, eq) == key)
            return eq == field.npos ? std::string_view{} : field.substr(eq + 1);
        if (end == query.npos) break;
        query.remove_prefix(end + 1);
    }
    return {};
}

std::uint64_t unsigned_arg(std::optional<std::string_view> value, std::uint64_t fallback) {
    if (!value) return fallback;
    std::uint64_t n = 0;
    if (!value->empty()) {
        const auto end        = value->data() + value->size();
        const auto [ptr, err] = std::from_chars(value->data(), end, n);
        if (err == std::errc{} && ptr == end) return n;
    }
    throw std::invalid_argument("expected a non-negative integer");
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

std::string encode_base64(std::span<const std::uint8_t> data) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= data.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1U]) << 8U) |
                                static_cast<std::uint32_t>(data[i + 2U]);
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back(kTable[(v >> 6U) & 0x3FU]);
        out.push_back(kTable[v & 0x3FU]);
        i += 3U;
    }
    const std::size_t rem = data.size() - i;
    if (rem == 1U) {
        const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16U;
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2U) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16U) |
                                (static_cast<std::uint32_t>(data[i + 1U]) << 8U);
        out.push_back(kTable[(v >> 18U) & 0x3FU]);
        out.push_back(kTable[(v >> 12U) & 0x3FU]);
        out.push_back(kTable[(v >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

bool has_non_ascii(std::string_view s) noexcept {
    for (const unsigned char ch : s) {
        if (ch >= 0x80U) { return true; }
    }
    return false;
}

std::string resolve_audio_voice(const model::AudioSynthesizer& synth, std::string_view requested,
                                std::string_view transcript) {
    const auto voices = synth.available_voices();
    if (voices.empty()) { return synth.default_voice(); }
    if (!requested.empty() && requested != "auto") {
        if (std::ranges::find(voices, requested) != voices.end()) {
            return std::string(requested);
        }
        static constexpr std::array<std::string_view, 10> kOpenAiAliases{
            "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"};
        if (std::ranges::find(kOpenAiAliases, requested) == kOpenAiAliases.end()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "unknown audio.voice: " + std::string(requested), "/audio/voice");
        }
    }
    const std::string_view preferred = has_non_ascii(transcript) ? "zh" : "en";
    if (std::ranges::find(voices, preferred) != voices.end()) { return std::string(preferred); }
    return synth.default_voice();
}

} // namespace

struct ServeStepObserver final : public engine::StepObserver {
    explicit ServeStepObserver(std::uint32_t max_batch_capacity) : table(max_batch_capacity) {}

    obs::StepMetricsTable table;
    std::function<void(ServingRole, ServingRole)> role_changed;
    std::function<void(model::StepId, std::uint64_t)> stalled;
    model::StepId last_stall = 0;

    void on_role_switched(ServingRole old_role, ServingRole new_role) override {
        role_changed(old_role, new_role);
    }

    void on_stall(model::StepId step, std::uint64_t ns) override {
        if (step == last_stall) return;
        last_stall = step;
        stalled(step, ns);
    }


    void on_step_committed(const obs::StepCommitRecord& record) override {
        table.record_commit(record);
    }

    void on_engine_idle() noexcept override { table.notify_idle(); }

    void on_step_timing_changed(bool) override { table.clear_timing_window(); }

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
        std::string finish_reason;
        bool return_metrics                 = false;
        std::uint64_t last_heartbeat_ns     = 0;
        bool recorded_ttft                  = false;
        bool headers_written                = false;
        bool finish_pending                 = false;
        bool engine_done                    = false;
        // Native TTS hidden-state capture aligned with generated spoken tokens.
        bool capture_tts                    = false;
        bool in_tts_region                  = false;
        bool tts_region_done                = false;
        TokenId pending_tts_token           = -1;
        std::vector<TokenId> tts_tokens;
        std::vector<std::uint16_t> tts_hidden_bf16;

        DirectRequestSession(model::RequestId id, protocol::CanonicalRequest req, std::string rid,
                             std::int64_t ts, std::uint32_t pt, std::uint64_t recv_ns,
                             bool want_metrics, std::shared_ptr<net::ResponseStream> st,
                             std::unique_ptr<frontend::StreamingOutputDecoder> dec,
                             std::vector<net::HttpHeader> hdrs, bool cap_tts, bool start_in_tts)
            : req_id(id), creq(std::move(req)), resp_id(std::move(rid)), created_ts(ts),
              prompt_tokens(pt), stream(std::move(st)), decoder(std::move(dec)),
              emitter(creq.api, resp_id, creq.model, created_ts, creq.include_usage),
              thdrs(std::move(hdrs)), received_ns(recv_ns), return_metrics(want_metrics),
              capture_tts(cap_tts), in_tts_region(start_in_tts) {
            emitter.set_response_context(creq);
        }
    };

    // Mux worker request session driven strictly on delivery_thread.
    struct MuxRequestSession {
        enum class State { Pending, Submitted, Cancelled };
        std::atomic<State> state{State::Pending};

        bool cancelled() const { return state.load(std::memory_order_acquire) == State::Cancelled; }

        obs::IngressKind ingress = obs::IngressKind::MuxUnified;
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
        std::uint64_t received_ns       = 0;
        std::uint64_t import_started_ns = 0;
        bool imported_first_token       = false;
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
            Control,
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
        std::uint64_t observed_ns = 0;
        std::function<void()> control;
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
    obs::RequestLedger ledger{config.request_ledger_capacity};
    obs::EventHub event_hub;
    // Only admission and terminal transitions mutate counters. Readers copy all
    // four rows together, so total == active + outcomes even during churn.
    mutable std::mutex counts_mu;
    std::array<obs::IngressCounters, obs::kServeIngresses.size()> counts{};
    std::condition_variable drained_cv;
    std::uint64_t started_monotonic_ns{0};
    std::uint64_t started_unix_ms{0};
    mutable std::mutex boot_mu;
    std::mutex timing_mu;

    struct EventStream {
        std::shared_ptr<obs::EventHub::Subscription> sub;
        std::shared_ptr<net::ResponseStream> stream;
        std::uint64_t heartbeat_ns;
        std::uint64_t last_ns;
    };

    std::vector<EventStream> event_streams; // delivery thread only
    bool drain_announced               = false;
    std::uint64_t last_quarantines     = 0;
    std::uint64_t last_plans_committed = 0;
    std::uint64_t last_plans_aborted   = 0;
    std::vector<std::pair<std::uint64_t, std::shared_future<void>>> pending_refits;
    mutable std::mutex window_mu;
    obs::RollingWindow rolling_window{64};
    std::uint64_t last_window_sample_ns    = 0;
    std::uint64_t last_status_log_ns       = 0;
    std::uint64_t last_status_completed    = 0;
    std::uint64_t last_status_steps        = 0;
    std::uint64_t last_preemptions         = 0;
    mutable std::mutex step_ewma_mu;
    mutable std::uint64_t last_step_count_sample = 0;
    mutable std::uint64_t last_step_sample_ns    = 0;
    mutable double observed_step_ms              = 5.0;
    std::uint64_t last_prefill_tokens            = 0;
    std::uint64_t last_prefill_busy_ns           = 0;
    double ewma_prefill_tokens_per_ms            = 0.0;
    std::atomic<std::uint64_t> tokens_generated{0};
    obs::TtftHistogram ttft_hist;
    obs::TpotHistogram tpot_hist;
    obs::E2eHistogram e2e_hist;
    obs::QueueHistogram queue_hist;
    obs::PdTransferHistogram pd_transfer_hist;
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
    bool events_pending = false;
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
        : config(std::move(cfg)), backend_ref(backend),
          default_transfer(transfer ? nullptr : std::make_unique<BackendTransferAdapter>(backend)),
          step_observer(step_table_capacity(config)),
          engine_rt(make_rt_config(config), backend, gc,
                    transfer ? transfer : default_transfer.get(), &step_observer),
          frontend(std::move(fe)),
          grammar_compiler(gc ? frontend::FrontendGrammarRegistry::instance().create(
                                    frontend->family_name(), *gc,
                                    config.frontend_bootstrap.tokenizer_config_json)
                              : nullptr),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {},
                                        {}}) {
        step_observer.role_changed = [this](ServingRole from, ServingRole to) {
            post_control([this, from, to] {
                const log::Field fields[] = {{"old_role", role_name(from)},
                                             {"role", role_name(to)}};
                event_hub.publish_and_log(log::Level::Info, "engine", "role_switched",
                                          "Serving role changed to " + role_name(to), fields);
            });
        };
        step_observer.stalled = [this](model::StepId step, std::uint64_t ns) {
            post_control([this, step, ns] {
                const log::Field fields[] = {{"oldest_step_id", step}, {"elapsed_ns", ns}};
                event_hub.publish_and_log(log::Level::Error, "engine", "engine_stall",
                                          "Execution stalled at step " + std::to_string(step),
                                          fields);
            });
        };
        engine_rt.set_event_callback([this](std::vector<engine::RequestDeltaEvent> evs) {
            if (evs.empty()) return;
            DeliveryItem item;
            item.kind   = DeliveryItem::Kind::EngineDeltas;
            item.observed_ns = steady_now_ns();
            item.deltas = std::move(evs);
            push_delivery(std::move(item));
        });
        engine_rt.set_pd_imported_callback([this](model::RequestId rid) {
            DeliveryItem item;
            item.kind   = DeliveryItem::Kind::PdImported;
            item.observed_ns = steady_now_ns();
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

    void post_control(std::function<void()> control) {
        DeliveryItem item;
        item.kind    = DeliveryItem::Kind::Control;
        item.control = std::move(control);
        push_delivery(std::move(item));
    }

    model::RequestId begin_request(obs::IngressKind ingress, std::string_view api,
                                   std::string_view trace = {}, std::string_view client = {}) {
        obs::RequestRecord rec;
        const auto rid        = next_req_id.fetch_add(1, std::memory_order_relaxed);
        rec.request_id        = rid;
        rec.started_unix_ms   = unix_ms();
        rec.api               = api;
        rec.trace_id          = trace;
        rec.client_request_id = client;
        rec.ingress           = ingress;
        rec.model             = config.model_id;
        if (ingress == obs::IngressKind::MuxPrefill || ingress == obs::IngressKind::MuxDecode)
            rec.route_mode = "pd";
        if (ingress != obs::IngressKind::MuxDecode) rec.prefill_instance_id = config.instance_id;
        if (ingress != obs::IngressKind::MuxPrefill) rec.decode_instance_id = config.instance_id;
        ledger.upsert_active(std::move(rec));
        std::lock_guard lock(counts_mu);
        auto& row = counts[static_cast<std::size_t>(ingress)];
        ++row.active;
        ++row.total;
        return rid;
    }

    obs::RequestCountsSnapshot request_counts() const {
        obs::RequestCountsSnapshot result;
        {
            std::lock_guard lock(counts_mu);
            result.by_ingress = counts;
        }
        for (const auto& row : result.by_ingress) {
            result.active += row.active;
            result.total += row.total;
            result.completed += row.completed;
            result.cancelled += row.cancelled;
            result.failed += row.failed;
            result.rejected += row.rejected;
        }
        return result;
    }

    void log_request(const obs::RequestRecord& r) const {
        const bool failed = r.phase == "failed";
        if (!failed && !config.log_requests && log::level() > log::Level::Debug) return;
        const auto level = failed                ? log::Level::Warn
                           : config.log_requests ? log::Level::Info
                                                 : log::Level::Debug;
        const auto event = "request_" + r.phase;
        if (log::format() == log::Format::Pretty) {
            auto line = obs::format_request_log_pretty(r);
            if (failed && !r.error_message.empty()) line += " | " + r.error_message;
            log::emit_event(level, "serve", event, line);
            return;
        }
        const log::Field fields[] = {
            {"status", r.http_status},
            {"finish", r.finish_reason},
            {"ingress", obs::ingress_name(r.ingress)},
            {"phase", r.phase},
            {"model", r.model},
            {"api", r.api},
            {"error_code", r.error_code},
            {"error_message", r.error_message},
            {"prompt_tokens", r.prompt_tokens},
            {"cached_prompt_tokens", r.cached_prompt_tokens},
            {"completion_tokens", r.completion_tokens},
            {"reasoning_tokens", r.reasoning_tokens},
            {"ttft_ms", static_cast<double>(r.ttft_ns) / 1.e6},
            {"prefill_tok_s", obs::ratio(r.computed_prefill_tokens, r.prefill_ns) * 1.e9},
            {"decode_tok_s", obs::ratio(r.committed_decode_tokens, r.decode_ns) * 1.e9},
            {"e2e_ms", r.elapsed_ms},
            {"acceptance_rate", r.acceptance_rate()},
            {"tokens_per_round", r.tokens_per_round()}};
        log::emit_event(level, "serve", event, {}, fields, {r.trace_id, r.request_id});
    }

    static void set_outcome(obs::RequestRecord& r, std::uint64_t duration, std::string_view phase,
                            int status, std::string_view finish) {
        r.phase         = phase;
        r.http_status   = static_cast<std::uint16_t>(status);
        r.finish_reason = finish;
        r.e2e_ns        = duration;
        r.elapsed_ms    = static_cast<double>(duration) / 1.e6;
    }

    // The ledger owns the terminal transition. A disconnect racing a rejection
    // or a late engine delta cannot count (or log) the same request twice.
    void finish_request(model::RequestId id, std::uint64_t received_ns, std::string_view phase,
                        int status, std::string_view finish, std::string_view code = {},
                        std::string_view message = {}) {
        obs::RequestRecord rec;
        if (!ledger.complete_request(id, [&](obs::RequestRecord& r) {
                const auto duration =
                    status == 200 && r.e2e_ns ? r.e2e_ns : elapsed(received_ns, steady_now_ns());
                set_outcome(r, duration, phase, status, finish);
                if (!r.preprocess_ns) r.preprocess_ns = r.e2e_ns;
                r.error_code    = code;
                r.error_message = obs::bounded_error_message(message);
                rec             = r;
            }))
            return;
        {
            std::lock_guard lock(counts_mu);
            auto& row = counts[static_cast<std::size_t>(rec.ingress)];
            --row.active;
            if (phase == "completed")
                ++row.completed;
            else if (phase == "cancelled")
                ++row.cancelled;
            else if (phase == "rejected")
                ++row.rejected;
            else
                ++row.failed;
        }
        if (draining.load(std::memory_order_acquire)) drained_cv.notify_all();
        if (phase == "completed") {
            e2e_hist.observe_ns(rec.e2e_ns);
            if (rec.committed_decode_tokens && rec.decode_ns)
                tpot_hist.observe(rec.tpot_ms() / 1000.0);
        }
        log_request(rec);
    }

    void cancel_request(model::RequestId id, std::uint64_t received_ns) {
        finish_request(id, received_ns, "cancelled", 499, "cancelled", "request_cancelled");
    }

    void finish_error(model::RequestId id, std::uint64_t received_ns,
                      const protocol::ApiErrorResponse& error, bool rejected) {
        finish_request(id, received_ns, rejected ? "rejected" : "failed", error.http_status,
                       "error", error.code.empty() ? error.error_type : error.code, error.message);
    }

    // A sampled prefill token is the only generated token that isn't a decode
    // commit. Imported tokens aren't re-emitted by the decode worker.
    std::optional<obs::MuxRequestExecStats> record_delta(const engine::RequestDeltaEvent& ev,
                                                         std::uint64_t received_ns,
                                                         std::uint64_t now_ns,
                                                         bool imported_first_token = false) {
        std::optional<obs::MuxRequestExecStats> stats;
        ledger.update_active(ev.request_id, [&](obs::RequestRecord& r) {
            if (ev.prompt_tokens) {
                r.prompt_tokens        = ev.prompt_tokens;
                r.cached_prompt_tokens = ev.cached_prompt_tokens;
            }
            if (ev.admitted) r.phase = "prefilling";
            if (!ev.new_tokens.empty()) {
                if (!r.completion_tokens) {
                    r.ttft_ns = elapsed(received_ns, now_ns);
                    ttft_hist.observe_ns(r.ttft_ns);
                }
                r.phase = "decoding";
                r.completion_tokens += static_cast<std::uint32_t>(ev.new_tokens.size());
                r.committed_decode_tokens = r.completion_tokens - (imported_first_token ? 0U : 1U);
            }
            if (!ev.metrics) return;
            const auto& m             = *ev.metrics;
            r.replica_id              = m.replica_id;
            r.computed_prefill_tokens = m.computed_prefill_tokens;
            r.decode_rounds           = m.decode_rounds;
            r.speculative_rounds      = m.speculative_rounds;
            r.drafted_tokens          = m.drafted_tokens;
            r.accepted_tokens         = m.accepted_tokens;
            r.fallback_steps          = m.fallback_steps;
            r.preemptions             = m.preemptions;
            r.host_restores           = m.host_restores;
            // An import precedes scheduling and is measured separately.
            r.queue_ns = elapsed(m.arrival_ns + r.pd_transfer_ns, m.first_scheduled_ns);
            if (m.first_scheduled_ns) queue_hist.observe_ns(r.queue_ns);
            r.prefill_ns = elapsed(m.first_scheduled_ns, m.prefill_done_ns);
            if (!r.ttft_ns && m.first_token_ns) {
                r.ttft_ns = elapsed(received_ns, m.first_token_ns);
                ttft_hist.observe_ns(r.ttft_ns);
            }
            const bool prefill_sample =
                !imported_first_token && m.prefill_done_ns && m.first_token_ns == m.prefill_done_ns;
            r.committed_decode_tokens =
                r.completion_tokens - (prefill_sample && r.completion_tokens ? 1U : 0U);
            if (r.committed_decode_tokens)
                r.decode_ns = elapsed(m.prefill_done_ns ? m.prefill_done_ns : m.first_scheduled_ns,
                                      m.finished_ns);
            stats = obs::MuxRequestExecStats{m.replica_id,         m.computed_prefill_tokens,
                                             r.queue_ns,           r.prefill_ns,
                                             r.decode_ns,          m.decode_rounds,
                                             m.speculative_rounds, m.drafted_tokens,
                                             m.accepted_tokens,    m.fallback_steps,
                                             m.preemptions,        m.host_restores};
        });
        return stats;
    }

    obs::InstanceInfo instance_info() const {
        {
            std::lock_guard lock(boot_mu);
            if (config.instance_info) return *config.instance_info;
        }
        obs::InstanceInfo info;
        info.instance_id           = config.instance_id;
        info.numeric_instance_id   = config.numeric_instance_id;
        info.incarnation_epoch     = config.incarnation_epoch;
        info.locality              = config.locality;
        info.role                  = role_name(config.engine.initial_role);
        info.listen_host           = config.http.bind_host;
        info.listen_port           = http->port();
        info.started_unix_ms       = started_unix_ms;
        const auto& t              = config.engine.topology;
        const auto& p              = t.config;
        info.topology              = {std::max(1U, t.world_size()),
                                      p.dp_size,
                                      p.pp_size,
                                      p.pcp_size,
                                      p.tp_size,
                                      p.dcp_size,
                                      p.resolved_kv_cp(),
                                      p.sp_size,
                                      p.ep_size,
                                      p.resolved_etp(),
                                      p.resolved_vocab_tp(),
                                      config.coupled_ep_domain_id};
        auto& m                    = info.model;
        const auto& spec           = config.engine.model_spec;
        m.model_id                 = config.model_id;
        m.frontend_family          = frontend->family_name();
        m.features.prefix_cache    = config.engine.enable_prefix_cache;
        m.features.overlap         = config.engine.enable_decode_overlap;
        m.features.vision          = static_cast<bool>(config.multimodal_hook);
        m.graph                    = {!spec.graph_buckets.empty(), spec.graph_buckets};
        m.speculative.draft_tokens = spec.max_draft_tokens;
        const auto& scheduler      = config.engine.scheduler;
        m.limits       = {scheduler.max_batch_size, scheduler.max_batch_size * p.dp_size,
                          spec.max_context_tokens, scheduler.max_prefill_tokens_per_step};
        const auto& sc = engine_rt.context_schema();
        info.capacity.block_tokens = sc.block_tokens;
        info.capacity.kv_bytes_per_block =
            sc.device_paged_bytes_per_block + sc.host_direct_bytes_per_block;
        info.capacity.state_slot_bytes = sc.device_state_bytes;
        info.pd.enabled                = config.engine.initial_role != ServingRole::Unified;
        if (spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge)
            info.pd.handoff_mode = "encoder_bridge";
        return info;
    }

    obs::ServeSnapshot snapshot(engine::EngineRuntimeSnapshot rt) const {
        obs::ServeSnapshot s;
        s.monotonic_ns      = steady_now_ns();
        s.timestamp_unix_ms = unix_ms();
        s.uptime_seconds =
            static_cast<double>(elapsed(started_monotonic_ns, s.monotonic_ns)) / 1.e9;
        s.latest_event_seq = event_hub.latest_seq();
        const auto& e      = rt.engine_stats;
        s.instance         = {config.instance_id,
                              config.model_id,
                              role_name(rt.role),
                              {},
                              rt.healthy,
                              rt.fatal_error,
                              draining.load(std::memory_order_acquire),
                              rt.paused,
                              e.weight_epoch,
                              rt.step_timing_enabled};
        if (rt.pending_role) s.instance.pending_role = role_name(*rt.pending_role);
        s.requests                       = request_counts();
        s.requests.queued                = e.queued_requests;
        s.requests.prefilling            = e.prefilling_requests;
        s.requests.decoding              = e.decoding_requests;
        s.requests.promoting             = e.promoting_requests;
        s.requests.queued_prefill_tokens = e.queued_prefill_tokens;
        s.tokens = {e.computed_prefill_tokens, e.reused_prompt_tokens, e.committed_decode_tokens,
                    tokens_generated.load(std::memory_order_relaxed)};
        s.scheduling  = {e.decode_steps,         e.decode_row_rounds,   e.preemptions,
                         e.optimistic_rollbacks, e.hybrid_domain_steps, e.zero_source_commands};
        s.speculative = {e.speculative_drafts_proposed, e.speculative_drafts_accepted,
                         e.spec_row_rounds, e.spec_fallback_steps};
        for (std::size_t i = 0; i < obs::kMaxSpecPositions; ++i)
            s.speculative.per_position[i] = {e.spec_attempted_per_pos[i],
                                             e.spec_accepted_per_pos[i]};
        {
            std::lock_guard lock(window_mu);
            s.window_10s = rolling_window.rates(10);
        }
        s.steps = step_observer.table.snapshot();
        if (!rt.step_timing_enabled) s.steps.timing.reset();
        s.context =
            obs::summarize_context(std::move(rt.context_shards), rt.lifetime_max_pressure_ratio,
                                   rt.lifetime_max_host_pressure_ratio);
        s.host_cache   = {e.host_demotions_started,
                          e.host_demotions_completed,
                          e.host_promotions_started,
                          e.host_promotions_completed,
                          e.host_promotions_coalesced,
                          e.host_promotions_skipped_cost,
                          rt.pacer_stats};
        const auto& pd = rt.pd_stats;
        s.pd = {pd.active_export_leases,    pd.expired_export_leases, rt.export_leases_released,
                pd.quarantined_peers,       pd.active_imports,        pd.imports_started,
                pd.imports_completed,       pd.transfer_timeouts,     pd.release_retry_attempts,
                pd.release_retry_exhausted, pd.bytes_imported,        pd.pull_duration_ms_total};
        {
            std::lock_guard lock(boot_mu);
            if (config.instance_info) {
                s.graph.enabled = config.instance_info->model.graph.enabled;
                if (!config.instance_info->ranks.empty())
                    s.graph.captured = config.instance_info->ranks.front().warmup_graphs_captured;
                s.eplb.enabled = config.instance_info->model.features.eplb;
            } else {
                s.graph.enabled = !config.engine.model_spec.graph_buckets.empty();
            }
        }
        if (config.backend_stats_provider) {
            const auto backend  = config.backend_stats_provider();
            s.graph.body_hits   = backend.graph_body_hits;
            s.graph.body_misses = backend.graph_body_misses;
            s.eplb              = backend.eplb;
            s.eplb.enabled      = backend.eplb_enabled;
        }
        return s;
    }

    using QueryKind = MuxObsQueryKind;

    static MuxObsQueryResp query_error(std::uint64_t id, int status, std::string_view message) {
        std::string body;
        json::Writer w(body);
        w.begin_obj();
        w.key("error");
        w.val_str(message);
        w.end_obj();
        return {id, status, std::move(body)};
    }

    // Active replica assignment and promotion/vision phases are not carried by
    // token deltas. Resolve them only for rows requested on the frontend pool.
    void refresh_active(obs::RequestRecord& r) const {
        const auto now = unix_ms();
        r.elapsed_ms   = static_cast<double>(elapsed(r.started_unix_ms, now));
        if (!r.preprocess_ns || r.phase == "waiting_import") return;
        const auto status = engine_rt.request_status(r.request_id);
        if (!status) return;
        using enum engine::RequestPhase;
        switch (status->phase) {
        case Queued:
            r.phase = "queued";
            break;
        case Promoting:
            r.phase = "promoting";
            break;
        case PreparingVision:
            r.phase = "preparing_vision";
            break;
        case PreemptedRecovery:
        case Prefilling:
            r.phase = "prefilling";
            break;
        case Decoding:
            r.phase = "decoding";
            break;
        default:
            return; // Terminal delivery owns the transition to history.
        }
        r.replica_id           = status->replica_id;
        r.prompt_tokens        = status->prompt_tokens;
        r.cached_prompt_tokens = status->cached_prompt_tokens;
        r.preemptions          = status->preemption_count;
        if (r.ingress != obs::IngressKind::MuxDecode) {
            const auto done           = std::min(status->computed_tokens, r.prompt_tokens);
            r.computed_prefill_tokens = done - std::min(done, r.cached_prompt_tokens);
        }
    }

    MuxObsQueryResp query(const MuxObsQueryReq& q) const {
        const auto arg = [&](std::string_view key) { return query_arg(q.query_string, key); };
        try {
            switch (q.kind) {
            case QueryKind::Info:
                return {q.query_id, 200, obs::encode_instance_info_json(instance_info())};
            case QueryKind::Snapshot:
            case QueryKind::SnapshotCompact:
                return {q.query_id, 200,
                        obs::encode_serve_snapshot_json(snapshot(engine_rt.snapshot()),
                                                        q.kind == QueryKind::SnapshotCompact ||
                                                            arg("detail") == "compact")};
            case QueryKind::Requests: {
                const auto state = arg("state").value_or("all");
                if (state.empty()) throw std::invalid_argument("empty request state");
                auto rows = ledger.query(state, unsigned_arg(arg("limit"), 512),
                                         arg("ingress").value_or(""));
                for (auto& row : rows.active) refresh_active(row);
                return {q.query_id, 200, obs::encode_requests_ledger_json(rows)};
            }
            case QueryKind::EventsRecent: {
                const auto snap = event_hub.recent_snapshot(unsigned_arg(arg("limit"), 64),
                                                            unsigned_arg(arg("since_seq"), 0));
                return {q.query_id, 200,
                        obs::encode_events_recent_json(snap.events, snap.latest_seq, "serve")};
            }
            }
            return query_error(q.query_id, 400, "unknown query");
        } catch (const std::invalid_argument& e) { return query_error(q.query_id, 400, e.what()); }
    }

    template <class Reply>
    void dispatch_query(MuxObsQueryReq q, std::optional<bool> timing, Reply reply) {
        if (!timing && q.kind != QueryKind::Requests) {
            reply(query(q));
            return;
        }
        const auto id       = q.query_id;
        TaskPool::Task task = [this, q = std::move(q), timing, reply]() {
            try {
                if (!timing) {
                    reply(query(q));
                    return;
                }
                // The RT command invokes on_step_timing_changed on the sole
                // StepMetricsTable writer before publishing the new snapshot.
                std::lock_guard lock(timing_mu);
                engine_rt.set_step_timing_enabled(*timing);
                const log::Field fields[] = {{"enabled", *timing}};
                event_hub.publish_and_log(log::Level::Info, "engine", "step_timing_toggled",
                                          "Step timing", fields);
                {
                    std::lock_guard queue_lock(delivery_mu);
                    events_pending = true;
                }
                delivery_cv.notify_one();
                reply(MuxObsQueryResp{q.query_id, 200,
                                      *timing ? R"({"step_timing_enabled":true})"
                                              : R"({"step_timing_enabled":false})"});
            } catch (const std::exception& e) { reply(query_error(q.query_id, 503, e.what())); }
        };
        if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted)
            reply(query_error(id, 503, "frontend queue saturated"));
    }

    void subscribe_events(const net::HttpRequest& req, const HttpApi& api,
                          const std::shared_ptr<net::ResponseStream>& stream) {
        try {
            const auto last     = unsigned_arg(req.header("last-event-id"), 0);
            const auto replay   = unsigned_arg(query_arg(req.query, "replay"), 0);
            const auto interval = unsigned_arg(query_arg(req.query, "heartbeat_ms"), 0);
            if (interval > std::numeric_limits<std::uint64_t>::max() / 1'000'000)
                throw std::invalid_argument("heartbeat interval too large");
            const auto ns = interval ? std::max<std::uint64_t>(500, interval) * 1'000'000 : 0;
            auto sub      = event_hub.subscribe(last, replay);
            if (!sub) {
                stream->send_response(
                    api.error({503, "overloaded", "overloaded", "event subscriber limit reached"}));
                return;
            }
            post_control([this, stream, sub, ns] {
                // ResponseStream supplies no-cache and the connection header.
                if (!stream->write_headers(200, "text/event-stream") ||
                    stream->try_write_chunk(": connected\n\n") != net::WriteStatus::Ok) {
                    sub->close();
                    stream->abort();
                    return;
                }
                event_streams.push_back({sub, stream, ns, steady_now_ns()});
            });
        } catch (const std::invalid_argument& e) {
            stream->send_response(
                api.error({400, "invalid_request_error", "invalid_query", e.what()}));
        }
    }

    void drain_events(std::uint64_t now) {
        std::string heartbeat;
        const auto keepalive_ms =
            config.sse_heartbeat_interval_ms ? config.sse_heartbeat_interval_ms : 15'000U;
        std::erase_if(event_streams, [&](EventStream& writer) {
            auto& [sub, stream, interval, last] = writer;
            bool ok                             = !stream->is_cancelled();
            std::string frame;
            while (ok && sub->try_pop(frame))
                ok = stream->try_write_chunk(std::move(frame)) == net::WriteStatus::Ok;
            const auto period = interval ? interval : keepalive_ms * 1'000'000ULL;
            if (ok && !sub->closed() && elapsed(last, now) >= period) {
                if (interval && heartbeat.empty())
                    heartbeat =
                        "event: snapshot\ndata: " +
                        obs::encode_serve_snapshot_json(snapshot(engine_rt.snapshot()), true) +
                        "\n\n";
                ok = stream->try_write_chunk(interval ? heartbeat : ": keepalive\n\n") ==
                     net::WriteStatus::Ok;
                last = now;
            }
            if (!ok || sub->closed()) {
                sub->close();
                stream->abort();
                return true;
            }
            if (!drain_announced) return false;
            sub->close();
            stream->finish();
            return true;
        });
    }

    void start_drain() {
        if (draining.exchange(true, std::memory_order_acq_rel)) return;
        http->begin_drain();
        post_control([this] {
            drain_announced = true;
            event_hub.publish_and_log(log::Level::Info, "serve", "drain_started",
                                      "Draining requests");
            broadcast_mux_control(net::MuxTag::DrainNotice,
                                  encode_mux_drain_notice(MuxDrainNotice{true, "draining"}));
        });
    }

    void check_refits() {
        std::erase_if(pending_refits, [&](auto& entry) {
            auto& [epoch, done] = entry;
            if (done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            const log::Field fields[] = {{"weight_epoch", epoch}};
            try {
                done.get();
                event_hub.publish_and_log(log::Level::Info, "engine", "refit_completed",
                                          "Weights refitted at epoch " + std::to_string(epoch),
                                          fields);
            } catch (const std::exception& e) {
                event_hub.publish_and_log(log::Level::Error, "engine", "refit_failed", e.what(),
                                          fields);
            }
            return true;
        });
    }

    MuxTelemetryDelta build_telemetry_from_snapshot(engine::EngineRuntimeSnapshot rt) {
        const auto pressure = rt.kv_pressure;
        const auto seq      = rt.snapshot_ns;
        const auto s        = snapshot(std::move(rt));
        MuxTelemetryDelta delta;
        auto& tel            = delta.telemetry;
        tel.healthy          = s.instance.healthy && !s.instance.draining;
        tel.draining         = s.instance.draining;
        tel.sample_seq       = s.monotonic_ns;
        tel.acked_export_seq = seq;
        tel.active_requests  = static_cast<std::uint32_t>(s.requests.active);
        tel.max_prefill_concurrency =
            std::max<std::uint32_t>(1U, config.engine.scheduler.max_batch_size);
        tel.queued_prefill_tokens = s.requests.queued_prefill_tokens;
        tel.importing_count       = static_cast<std::uint32_t>(s.pd.active_imports);
        tel.max_concurrent_imports =
            std::max<std::uint32_t>(8U, config.engine.scheduler.max_batch_size);
        tel.active_export_leases = static_cast<std::uint32_t>(s.pd.active_export_leases);
        tel.max_export_leases =
            std::max<std::uint32_t>(64U, config.engine.scheduler.max_batch_size * 2U);
        if (config.engine.model_spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
            const auto slots = config.engine.bridge_pool_slots * engine_rt.replica_count();
            tel.max_concurrent_imports = std::min(tel.max_concurrent_imports, slots);
            tel.max_export_leases      = std::min(tel.max_export_leases, slots);
        }
        const std::size_t evictable = pressure.total_evictable_bytes;
        tel.device_avail_bytes =
            pressure.total_avail_bytes >= evictable ? (pressure.total_avail_bytes - evictable) : 0;
        tel.device_evictable_bytes = evictable;
        tel.host_avail_bytes       = pressure.total_host_direct_avail_bytes > 0
                                         ? pressure.total_host_direct_avail_bytes
                                         : pressure.total_host_avail_bytes;
        tel.peak_kv_utilization    = pressure.peak_utilization;
        {
            // Initial mux handshakes and periodic heartbeats share the same sample cursors.
            std::lock_guard lk(step_ewma_mu);
            const auto& ssnap      = s.steps;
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
                ssnap.decode.steps + ssnap.speculative_verify.steps + ssnap.mixed.steps;
            const std::uint64_t dec_busy_ns = decode_busy_ns(ssnap);
            if (dec_units > last_step_count_sample && dec_busy_ns >= last_step_sample_ns) {
                const std::uint64_t du   = dec_units - last_step_count_sample;
                const double busy_dt_ms  = static_cast<double>(dec_busy_ns - last_step_sample_ns) / 1'000'000.0;
                const double sample_ms   = std::clamp(busy_dt_ms / static_cast<double>(du), 0.1, 200.0);
                observed_step_ms         = alpha * sample_ms + (1.0 - alpha) * observed_step_ms;
            }
            last_step_count_sample = std::max(last_step_count_sample, dec_units);
            last_step_sample_ns    = std::max(last_step_sample_ns, dec_busy_ns);
            tel.decode_step_ms     = observed_step_ms;
        }
        const auto& device         = s.context.device;
        const auto& host           = s.context.host;
        auto& r                    = delta.rollup;
        r.computed_prefill_tokens  = s.tokens.computed_prefill;
        r.reused_prompt_tokens     = s.tokens.reused_prompt;
        r.committed_decode_tokens  = s.tokens.committed_decode;
        r.decode_steps             = s.scheduling.decode_steps;
        r.decode_row_rounds        = s.scheduling.decode_row_rounds;
        r.decode_busy_ns           = decode_busy_ns(s.steps);
        r.spec_drafts_proposed     = s.speculative.drafts_proposed;
        r.spec_drafts_accepted     = s.speculative.drafts_accepted;
        r.spec_row_rounds          = s.speculative.spec_row_rounds;
        r.preemptions              = s.scheduling.preemptions;
        r.device_usable_bytes      = device.usable_bytes;
        r.device_live_bytes        = device.live_bytes;
        r.device_avail_bytes       = device.avail_bytes;
        r.device_pinned_bytes      = device.pinned_bytes;
        r.device_evictable_bytes   = device.evictable_bytes;
        r.device_retiring_bytes    = device.retiring_bytes;
        r.device_quarantined_bytes = device.quarantined_bytes;
        r.host_usable_bytes        = host.usable_bytes;
        r.host_live_bytes          = host.live_bytes;
        r.host_avail_bytes         = host.avail_bytes;
        r.host_pinned_bytes        = host.pinned_bytes;
        r.host_evictable_bytes     = host.evictable_bytes;
        r.host_retiring_bytes      = host.retiring_bytes;
        r.host_quarantined_bytes   = host.quarantined_bytes;
        r.graph_body_hits          = s.graph.body_hits;
        r.graph_body_misses        = s.graph.body_misses;
        r.prefilling_requests      = static_cast<std::uint32_t>(s.requests.prefilling);
        r.decoding_requests        = static_cast<std::uint32_t>(s.requests.decoding);
        r.queued_requests          = static_cast<std::uint32_t>(s.requests.queued);
        r.promoting_requests       = static_cast<std::uint32_t>(s.requests.promoting);
        r.pd_imports_completed     = s.pd.imports_completed;
        r.pd_imports_failed        = s.pd.imports_failed;
        r.pd_bytes_imported        = s.pd.bytes_imported;
        r.eplb_plans_committed     = s.eplb.plans_committed;
        r.eplb_last_drift_cosine   = s.eplb.last_drift_cosine;
        return delta;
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
        const auto info = instance_info();
        const auto& m   = info.model;
        auto& si        = h.static_info;
        si.version      = info.version;
        si.architecture = m.architecture;
        si.topology     = info.topology;
        if (!info.ranks.empty()) {
            const auto& rank = info.ranks.front();
            si.hardware = {rank.device_name, rank.memory.device_total_bytes, rank.unified_memory};
            si.memory.device_arena_bytes = rank.memory.device_arena_bytes;
            si.memory.host_arena_bytes   = rank.memory.host_arena_bytes;
        } else {
            si.memory.device_arena_bytes = config.engine.context_config.device_arena_bytes;
            si.memory.host_arena_bytes   = config.engine.context_config.host_arena_bytes;
        }
        si.memory.kv_tokens_total_peak         = info.capacity.kv_tokens_total_peak;
        si.memory.kv_tokens_total_at_max_batch = info.capacity.kv_tokens_total_at_max_batch;
        si.features = {m.kv_quant,      m.speculative.mode,      m.speculative.draft_tokens,
                       m.graph.enabled, m.features.prefix_cache, m.features.vision,
                       m.features.eplb, info.pd.enabled};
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

    void finish_direct_session(model::RequestId rid, bool delivered = false) {
        const auto it = direct_sessions.find(rid);
        if (it == direct_sessions.end()) return;
        const auto sess = it->second;
        direct_sessions.erase(it);
        if (!delivered) {
            cancel_request(rid, sess->received_ns);
            return;
        }
        finish_request(rid, sess->received_ns,
                       sess->finish_reason == "cancelled" ? "cancelled" : "completed", 200,
                       sess->finish_reason);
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
            finish_direct_session(sess->req_id, true);
            sess->stream->finish();
        }
    }

    static constexpr std::size_t kMaxPendingSseBytes = 8ULL * 1024 * 1024;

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
                     const protocol::ApiErrorResponse& error, bool rejected = false) {
        finish_error(sess->req_id, sess->received_ns, error, rejected);
        if (!sess->stream->is_cancelled()) {
            if (!sess->headers_written) {
                sess->stream->send_response(net::HttpResponse{
                    error.http_status, "application/json", sess->thdrs,
                    protocol::encode_api_error_json(sess->creq.api, error, sess->creq.request_id)});
            } else {
                std::string buf;
                sess->emitter.emit_error(buf, error, sess->creq.request_id);
                sess->pending_writes.push_back(std::move(buf));
                for (auto& chunk : sess->pending_writes) {
                    if (sess->stream->try_write_chunk(std::move(chunk)) != net::WriteStatus::Ok) {
                        sess->stream->abort();
                        break;
                    }
                }
                if (!sess->stream->is_cancelled()) sess->stream->finish();
            }
        }
        direct_sessions.erase(sess->req_id);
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

    void finalize_direct_completion(const std::shared_ptr<DirectRequestSession>& sess,
                                    protocol::CanonicalCompletion comp, std::uint64_t now_ns) {
        if (direct_sessions.find(sess->req_id) == direct_sessions.end()) return;
        if (sess->stream->is_cancelled()) {
            finish_direct_session(sess->req_id);
            return;
        }

        const std::uint32_t reasoning_toks = comp.usage.reasoning_tokens;
        sess->finish_reason                = comp.finish_reason;
        ledger.update_active(sess->req_id, [&](auto& r) {
            r.reasoning_tokens = reasoning_toks;
            r.e2e_ns           = elapsed(sess->received_ns, steady_now_ns());
            if (sess->return_metrics || config.always_return_metrics) {
                comp.metrics = r;
                set_outcome(*comp.metrics, r.e2e_ns,
                            comp.finish_reason == "cancelled" ? "cancelled" : "completed", 200,
                            comp.finish_reason);
            }
        });

        try {
            protocol::store_response(response_store, sess->creq, comp,
                                     sess->emitter.response_output());
        } catch (const RequestError& ex) {
            fail_direct(sess, protocol::classify_request_error(ex));
            return;
        }

        if (sess->creq.stream) {
            if (comp.audio.has_value()) {
                protocol::CanonicalStreamDelta ad{};
                ad.audio_delta = comp.audio;
                std::string audio_buf;
                sess->emitter.emit_delta(audio_buf, ad);
                if (!enqueue_sse_bytes(sess, std::move(audio_buf))) return;
            }
            std::string fin_buf;
            sess->emitter.emit_finish(fin_buf, comp);
            if (!enqueue_sse_bytes(sess, std::move(fin_buf))) return;
            sess->finish_pending = true;
            flush_direct_session(sess, now_ns);
            return;
        }

        auto body = protocol::encode_completion_response(sess->creq.api, comp);
        const bool sent =
            sess->stream->send_response({200, "application/json", sess->thdrs, std::move(body)});
        finish_direct_session(sess->req_id, sent);
    }

    void handle_direct_delta(const std::shared_ptr<DirectRequestSession>& sess,
                             const engine::RequestDeltaEvent& ev, std::uint64_t now_ns) {
        record_delta(ev, sess->received_ns, now_ns);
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
            finish_direct_session(sess->req_id);
            return;
        }

        // Pair the decode step's input hidden state with the previously sampled token BEFORE
        // advancing pending_tts_token with ev.new_tokens.
        if (sess->capture_tts && !ev.input_hidden_bf16.empty()) {
            if (sess->in_tts_region && !sess->tts_region_done && sess->pending_tts_token >= 0 &&
                sess->pending_tts_token != config.tts_bos_token_id &&
                sess->pending_tts_token != config.tts_eos_token_id) {
                sess->tts_tokens.push_back(sess->pending_tts_token);
                sess->tts_hidden_bf16.insert(sess->tts_hidden_bf16.end(),
                                             ev.input_hidden_bf16.begin(),
                                             ev.input_hidden_bf16.end());
            }
            sess->pending_tts_token = -1;
        }

        if (!ev.new_tokens.empty()) {
            sess->recorded_ttft = true;
            sess->completion_toks += static_cast<std::uint32_t>(ev.new_tokens.size());
            std::vector<protocol::CanonicalStreamDelta> deltas;
            try {
                deltas = sess->decoder->feed_tokens(ev.new_tokens);
            } catch (const std::exception& ex) {
                if (!ev.finished) engine_rt.cancel(sess->req_id);
                fail_direct(sess, {500, "decode_error", {}, ex.what()});
                return;
            }
            if (sess->capture_tts && !sess->tts_region_done) {
                const TokenId tok = ev.new_tokens.back();
                if (config.tts_eos_token_id >= 0 && tok == config.tts_eos_token_id) {
                    sess->tts_region_done   = true;
                    sess->in_tts_region     = false;
                    sess->pending_tts_token = -1;
                } else if (config.tts_bos_token_id >= 0 && tok == config.tts_bos_token_id) {
                    sess->in_tts_region     = true;
                    sess->pending_tts_token = -1;
                } else {
                    if (!sess->in_tts_region) {
                        const bool emitted_content = std::ranges::any_of(
                            deltas, [](const auto& d) { return !d.content_delta.empty(); });
                        if (emitted_content) { sess->in_tts_region = true; }
                    }
                    if (sess->in_tts_region) { sess->pending_tts_token = tok; }
                }
            }
            const auto reasoning = sess->decoder->reasoning_tokens();
            if (reasoning)
                ledger.update_active(sess->req_id,
                                     [&](auto& r) { r.reasoning_tokens = reasoning; });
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
            const auto error = engine_error(ev, "engine_error");
            fail_direct(sess, error,
                        !ev.metrics && (error.http_status < 500 || error.http_status == 503));
            return;
        }

        std::vector<protocol::CanonicalStreamDelta> tail;
        try {
            tail = sess->decoder->finish_for_response(
                ev.finish_reason == engine::FinishReason::Length ||
                ev.finish_reason == engine::FinishReason::Cancelled);
        } catch (const std::exception& ex) {
            fail_direct(sess, {500, "decode_error", {}, ex.what()});
            return;
        }
        if (sess->decoder->tool_output_status() == frontend::ToolOutputStatus::Malformed) {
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
            if (sess->capture_tts && !sess->tts_tokens.empty()) {
                flush_direct_session(sess, now_ns);
                if (direct_sessions.find(sess->req_id) == direct_sessions.end()) return;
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

        if (sess->capture_tts && config.audio_synthesizer != nullptr &&
            !sess->tts_tokens.empty() && ev.finish_reason != engine::FinishReason::Cancelled) {
            auto tokens    = std::move(sess->tts_tokens);
            auto hidden    = std::move(sess->tts_hidden_bf16);
            auto voice_req = sess->creq.audio_output.voice;
            auto format    = sess->creq.audio_output.format;
            const auto seed =
                static_cast<std::uint64_t>(sess->creq.sampling.seed.value_or(0));
            auto comp_ptr = std::make_shared<protocol::CanonicalCompletion>(std::move(comp));
            TaskPool::Task synth_task = [this, sess, comp_ptr, tokens = std::move(tokens),
                                         hidden = std::move(hidden),
                                         voice_req = std::move(voice_req),
                                         format = std::move(format), seed]() mutable {
                if (sess->stream->is_cancelled() || stop_flag.load(std::memory_order_acquire)) {
                    post_control([this, rid = sess->req_id]() { finish_direct_session(rid); });
                    return;
                }
                try {
                    model::SpeechSynthesisRequest sreq{};
                    sreq.text_tokens      = tokens;
                    sreq.text_hidden_bf16 = hidden;
                    sreq.voice            = resolve_audio_voice(*config.audio_synthesizer,
                                                                voice_req, comp_ptr->content);
                    sreq.format           = format;
                    sreq.seed             = seed;
                    auto sres             = config.audio_synthesizer->synthesize(sreq);
                    if (!sres.audio_bytes.empty()) {
                        protocol::AudioOutputPayload ap{};
                        ap.id           = "audio_" + comp_ptr->response_id;
                        ap.data_base64  = encode_base64(sres.audio_bytes);
                        ap.transcript   = comp_ptr->content;
                        ap.expires_at   = comp_ptr->created_ts + 3600;
                        comp_ptr->audio = std::move(ap);
                    }
                    post_control([this, sess, comp_ptr]() {
                        finalize_direct_completion(sess, std::move(*comp_ptr), steady_now_ns());
                    });
                } catch (const std::exception& ex) {
                    std::string msg = ex.what();
                    post_control([this, sess, msg = std::move(msg)]() {
                        if (direct_sessions.find(sess->req_id) == direct_sessions.end()) return;
                        fail_direct(sess, {500, "audio_synthesis_error", {}, msg});
                    });
                }
            };
            if (frontend_pool.try_enqueue(synth_task) != EnqueueResult::Accepted) {
                fail_direct(sess,
                            {503, "overloaded", "overloaded", "audio synthesis queue saturated"});
            }
            return;
        }

        finalize_direct_completion(sess, std::move(comp), now_ns);
    }

    void erase_mux_tracking(const MuxRequestSession& ms) {
        std::lock_guard lk(mux_mu);
        mux_stream_to_req.erase(MuxStreamKey{ms.sess_id, ms.stream_id});
    }

    bool finish_mux(const MuxRequestSession& ms, const engine::RequestDeltaEvent& ev,
                    bool pending_prefix_export = false) {
        // Serialize the last cancellation check with Cancel. For an asynchronous
        // prefix export the callback takes ownership of the stream instead.
        bool cancelled;
        {
            std::lock_guard lk(mux_mu);
            cancelled = ev.finish_reason == engine::FinishReason::Cancelled || ms.cancelled();
            if (cancelled || !pending_prefix_export)
                mux_stream_to_req.erase(MuxStreamKey{ms.sess_id, ms.stream_id});
        }
        mux_requests.erase(ms.req_id);
        if (cancelled) {
            cancel_request(ms.req_id, ms.received_ns);
        } else if (ev.finish_reason == engine::FinishReason::Error) {
            const auto error = engine_error(
                ev, ms.ingress == obs::IngressKind::MuxPrefill ? "prefill_error" : "decode_error");
            finish_error(ms.req_id, ms.received_ns, error,
                         !ev.metrics && (error.http_status < 500 || error.http_status == 503));
        } else {
            finish_request(ms.req_id, ms.received_ns, "completed", 200,
                           finish_reason_str(ev.finish_reason));
        }
        return cancelled;
    }

    void release_unsent_prefill(const engine::RequestDeltaEvent& ev) {
        if (ev.exported_prefill && ev.exported_prefill->export_lease_id != 0U)
            engine_rt.release_export_lease(ev.exported_prefill->export_lease_id);
    }

    void handle_mux_delta(const std::shared_ptr<MuxRequestSession>& ms,
                          const engine::RequestDeltaEvent& ev, std::uint64_t now_ns) {
        const auto stats = record_delta(ev, ms->received_ns, now_ns, ms->imported_first_token);
        if (ev.prompt_tokens) ms->cached_prompt_tokens = ev.cached_prompt_tokens;
        if (ev.admitted) {
            if (!ms->sess->send_frame(
                    ms->stream_id, net::MuxTag::Admitted,
                    encode_mux_admitted({ev.prompt_tokens, ev.cached_prompt_tokens})))
                engine_rt.cancel(ms->req_id);
            return;
        }
        if (ms->ingress == obs::IngressKind::MuxPrefill) {
            if (!ev.new_tokens.empty() && !ms->first_token.has_value()) {
                ms->first_token = ev.new_tokens.front();
            }
            if (!ev.token_logprobs.empty() && !ms->first_token_logprob.has_value()) {
                ms->first_token_logprob = ev.token_logprobs.front();
            }
            if (!ev.finished) return;

            const bool hit_eos             = ev.finish_reason == engine::FinishReason::Eos;
            const bool failed              = ev.finish_reason == engine::FinishReason::Error;
            const bool needs_prefix_export = !ev.exported_prefill && !hit_eos && !failed;
            const bool cancelled           = finish_mux(*ms, ev, needs_prefix_export);
            if (failed || cancelled) {
                release_unsent_prefill(ev);
                if (failed) {
                    (void)ms->sess->send_frame(
                        ms->stream_id, net::MuxTag::Error,
                        encode_mux_error(mux_error(engine_error(ev, "prefill_error"))),
                        net::kMuxFlagEndStream | net::kMuxFlagError);
                }
                return;
            }

            if (ev.exported_prefill.has_value()) {
                const auto& ep = *ev.exported_prefill;
                if (ms->decode_peer.instance_id != 0U && ep.export_lease_id != 0U) {
                    engine_rt.bind_export_lease_peer(ep.export_lease_id, ms->decode_peer);
                }
                MuxPrefillManifest mf;
                mf.exec_stats                  = stats;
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
                    static_cast<double>(elapsed(ms->received_ns, steady_now_ns())) / 1.e6;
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
                    release_unsent_prefill(ev);
                }
                return;
            }
            if (hit_eos) {
                MuxPrefillManifest mf;
                mf.exec_stats                  = stats;
                mf.expanded_prompt_token_count = ev.prompt_tokens;
                mf.prefill_instance_id  = config.numeric_instance_id;
                mf.prefill_epoch        = config.incarnation_epoch;
                mf.first_token          = ms->first_token;
                mf.first_token_logprob  = ms->first_token_logprob;
                mf.hit_eos              = true;
                mf.cached_prompt_tokens = ms->cached_prompt_tokens;
                mf.prefill_ms =
                    static_cast<double>(elapsed(ms->received_ns, steady_now_ns())) / 1.e6;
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
                [this, ms, stats,
                 prompt_count = ev.prompt_tokens](engine::ExportedPrefixLease lease) {
                    MuxPrefillManifest mf;
                    mf.exec_stats                  = stats;
                    mf.expanded_prompt_token_count = prompt_count;
                    mf.export_lease_id             = lease.lease_id;
                    mf.export_seq                  = steady_now_ns();
                    mf.expires_in_ms               = 30000;
                    mf.prefill_instance_id         = config.numeric_instance_id;
                    mf.prefill_epoch               = config.incarnation_epoch;
                    mf.exported_node_ids           = std::move(lease.node_ids);
                    mf.first_token                 = ms->first_token;
                    mf.first_token_logprob         = ms->first_token_logprob;
                    mf.cached_prompt_tokens        = ms->cached_prompt_tokens;
                    mf.prefill_ms =
                        static_cast<double>(elapsed(ms->received_ns, steady_now_ns())) / 1.e6;
                    erase_mux_tracking(*ms);
                    if (ms->cancelled() ||
                        !ms->sess->send_frame(ms->stream_id, net::MuxTag::PrefillManifest,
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
                mux_requests.erase(ms->req_id);
                cancel_request(ms->req_id, ms->received_ns);
                return;
            }
        }
        if (!ev.finished) return;
        finish_mux(*ms, ev);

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
                    ev.prompt_tokens ? ev.prompt_tokens
                                     : static_cast<std::uint32_t>(ms->prompt_tokens.size()),
                    ms->completion_toks, ms->cached_prompt_tokens, stats}),
                net::kMuxFlagEndStream);
        }
    }

    void publish_counter_events(const engine::EngineRuntimeSnapshot& rt) {
        auto publish_delta = [this](std::uint64_t& previous, std::uint64_t current,
                                    log::Level level, std::string_view component,
                                    std::string_view event, std::string_view message) {
            if (current > previous) {
                const log::Field fields[] = {{"count", current - previous}, {"total", current}};
                event_hub.publish_and_log(level, component, event, message, fields);
            }
            previous = current;
        };
        publish_delta(last_preemptions, rt.engine_stats.preemptions, log::Level::Warn, "engine",
                      "preemption_burst", "Requests preempted in the last second");
        publish_delta(last_quarantines, rt.pd_stats.quarantined_peers, log::Level::Warn, "pd",
                      "pd_peer_quarantined", "P/D peers quarantined");
        if (!config.backend_stats_provider) return;
        const auto stats = config.backend_stats_provider();
        if (!stats.eplb_enabled) return;
        publish_delta(last_plans_committed, stats.eplb.plans_committed, log::Level::Info, "eplb",
                      "eplb_plan_committed", "Expert placement plans committed");
        publish_delta(last_plans_aborted, stats.eplb.plans_aborted, log::Level::Warn, "eplb",
                      "eplb_plan_aborted", "Expert placement plans aborted");
    }

    // Sample cumulative counters even when periodic logging is disabled.
    void sample_status(std::uint64_t now_ns) {
        last_window_sample_ns = now_ns;
        const auto esnap      = engine_rt.snapshot();
        const auto ssnap      = step_observer.table.snapshot();
        const auto& es        = esnap.engine_stats;
        obs::WindowSample ws{};
        ws.monotonic_ns            = now_ns;
        ws.computed_prefill_tokens = es.computed_prefill_tokens;
        ws.reused_prompt_tokens    = es.reused_prompt_tokens;
        ws.committed_decode_tokens = es.committed_decode_tokens;
        ws.decode_steps            = es.decode_steps;
        ws.decode_row_rounds       = es.decode_row_rounds;
        ws.decode_busy_ns          = decode_busy_ns(ssnap);
        ws.spec_drafts_proposed    = es.speculative_drafts_proposed;
        ws.spec_drafts_accepted    = es.speculative_drafts_accepted;
        ws.spec_row_rounds         = es.spec_row_rounds;
        obs::WindowRates rates{};
        {
            std::lock_guard wlk(window_mu);
            rolling_window.record(ws);
            rates =
                rolling_window.rates(std::max<std::uint32_t>(1U, config.status_log_interval_sec));
        }

        publish_counter_events(esnap);
        const auto interval = config.status_log_interval_sec * 1'000'000'000ULL;
        if (!interval || now_ns - last_status_log_ns < interval) return;
        last_status_log_ns  = now_ns;
        const auto requests = request_counts();
        const bool active   = requests.active || requests.completed != last_status_completed ||
                            es.steps_completed != last_status_steps;
        last_status_completed = requests.completed;
        last_status_steps     = es.steps_completed;
        if (!active) return;

        obs::HeartbeatSnapshot hb{};
        hb.running_requests    = requests.active;
        hb.prefilling_requests = es.prefilling_requests;
        hb.decoding_requests   = es.decoding_requests;
        hb.queued_requests     = es.queued_requests;
        hb.window              = rates;
        hb.arena_live_bytes    = esnap.kv_pressure.total_live_bytes;
        hb.arena_usable_bytes  = esnap.kv_pressure.total_usable_bytes;
        hb.pressure_ratio =
            obs::context_pressure_ratio(hb.arena_usable_bytes, esnap.kv_pressure.total_avail_bytes);
        hb.speculative_enabled = config.engine.scheduler.speculative.enabled &&
                                 config.engine.model_spec.max_draft_tokens > 0U;
        const log::Field fields[] = {
            {"running_requests", hb.running_requests},
            {"prefilling_requests", hb.prefilling_requests},
            {"decoding_requests", hb.decoding_requests},
            {"queued_requests", hb.queued_requests},
            {"window_seconds", rates.window_seconds},
            {"prefill_tokens_per_second", rates.prefill_tokens_per_second},
            {"decode_tokens_per_second", rates.decode_tokens_per_second},
            {"average_decode_batch", rates.average_decode_batch},
            {"step_cadence_ms", rates.step_cadence_ms},
            {"speculative_acceptance_rate", rates.speculative_acceptance_rate},
            {"tokens_per_round", rates.tokens_per_round},
            {"prefix_cache_hit_ratio", rates.prefix_cache_hit_ratio},
            {"arena_live_bytes", hb.arena_live_bytes},
            {"arena_usable_bytes", hb.arena_usable_bytes},
            {"pressure_ratio", hb.pressure_ratio}};
        const auto pretty = obs::format_heartbeat_pretty(hb);
        event_hub.publish({.component   = "engine",
                           .event       = "heartbeat",
                           .message     = pretty,
                           .fields_json = log::encode_fields_json(fields)});
        // The pretty formatter already displays these values.
        const std::span<const log::Field> structured = log::format() == log::Format::Json
                                                           ? std::span<const log::Field>{fields}
                                                           : std::span<const log::Field>{};
        log::emit_event(log::Level::Info, "engine", "heartbeat", pretty, structured);
    }

    void delivery_loop() {
        for (;;) {
            delivery_drain_buf.clear();
            {
                std::unique_lock lk(delivery_mu);
                delivery_cv.wait_for(lk, std::chrono::milliseconds(20), [this]() {
                    return stop_flag.load(std::memory_order_acquire) || !delivery_queue.empty() ||
                           events_pending;
                });
                events_pending = false;
                delivery_drain_buf.swap(delivery_queue);
            }
            if (stop_flag.load(std::memory_order_acquire) && delivery_drain_buf.empty()) break;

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
                        mux_requests.emplace(item.req_id, std::move(item.mux_sess));
                    }
                    break;
                case DeliveryItem::Kind::UpdateMuxPrompt:
                    if (auto mit = mux_requests.find(item.req_id); mit != mux_requests.end()) {
                        mit->second->prompt_tokens = std::move(item.prompt_tokens);
                        mit->second->mm_tags       = std::move(item.mm_tags);
                    }
                    break;
                case DeliveryItem::Kind::UnregisterMux:
                    mux_requests.erase(item.req_id);
                    break;
                case DeliveryItem::Kind::EngineDeltas:
                    for (const auto& ev : item.deltas) {
                        tokens_generated.fetch_add(ev.new_tokens.size(), std::memory_order_relaxed);
                        if (auto dit = direct_sessions.find(ev.request_id);
                            dit != direct_sessions.end()) {
                            auto sess = dit->second;
                            handle_direct_delta(sess, ev, item.observed_ns);
                        } else if (auto mit = mux_requests.find(ev.request_id);
                                   mit != mux_requests.end()) {
                            auto ms = mit->second;
                            handle_mux_delta(ms, ev, item.observed_ns);
                        } else {
                            // A closed mux session can retire before its final engine delta.
                            release_unsent_prefill(ev);
                        }
                    }
                    break;
                case DeliveryItem::Kind::PdImported:
                    if (auto mit = mux_requests.find(item.req_id); mit != mux_requests.end()) {
                        const auto& ms      = *mit->second;
                        const auto duration = elapsed(ms.import_started_ns, item.observed_ns);
                        ledger.update_active(item.req_id, [&](auto& r) {
                            r.pd_transfer_ns = duration;
                            r.phase          = ms.imported_first_token ? "decoding" : "prefilling";
                        });
                        pd_transfer_hist.observe_ns(duration);
                        if (!ms.sess->send_frame(ms.stream_id, net::MuxTag::Imported, {})) {
                            engine_rt.cancel(item.req_id);
                            cancel_request(item.req_id, ms.received_ns);
                            erase_mux_tracking(ms);
                            mux_requests.erase(mit);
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
                        cancel_request(rid, mux_requests.at(rid)->received_ns);
                        mux_requests.erase(rid);
                    }
                    break;
                }
                case DeliveryItem::Kind::PrefixDeltas: {
                    const auto wire = encode_mux_prefix_deltas(
                        MuxPrefixDeltaBatch{std::move(item.prefix_deltas), item.prefix_overflowed});
                    broadcast_mux_control(net::MuxTag::PrefixDelta, wire, /*primary_only=*/true);
                    break;
                }
                case DeliveryItem::Kind::Control:
                    item.control();
                    break;
                }
            }
            check_refits();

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
                    finish_request(rid, sess->received_ns, "failed", 504, "error", "slow_consumer",
                                   "stream write timed out");
                    direct_sessions.erase(rid);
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
                    auto delta = build_telemetry_from_snapshot(engine_rt.snapshot());
                    delta.acked_prefill_dispatches.reserve(prefill_acks.size());
                    for (const auto& [_, ack] : prefill_acks)
                        delta.acked_prefill_dispatches.push_back(ack);
                    const auto wire = encode_mux_telemetry(delta);
                    broadcast_mux_control(net::MuxTag::TelemetryDelta, wire);
                }
            }

            if (now_ns - last_window_sample_ns >= 1'000'000'000ULL) sample_status(now_ns);
            drain_events(now_ns);
        }
        for (auto& writer : event_streams) writer.sub->close();
        event_streams.clear();
        for (const auto& [id, session] : direct_sessions) cancel_request(id, session->received_ns);
        for (const auto& [id, session] : mux_requests) cancel_request(id, session->received_ns);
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
        if (req.method == "GET" && req.path == "/obs/events") {
            subscribe_events(req, api, stream);
            return;
        }
        std::optional<QueryKind> kind;
        std::optional<bool> timing;
        if (req.method == "GET") {
            if (req.path == "/obs/info") kind = QueryKind::Info;
            if (req.path == "/obs/snapshot") kind = QueryKind::Snapshot;
            if (req.path == "/obs/requests") kind = QueryKind::Requests;
            if (req.path == "/obs/events/recent") kind = QueryKind::EventsRecent;
        } else if (req.method == "POST" && req.path == "/admin/step-timing") {
            try {
                timing = json::Doc::parse(req.body).root().find("enabled").try_bool();
            } catch (const std::exception&) {}
            if (!timing) {
                stream->send_response(api.error({400, "invalid_request_error", "invalid_enabled",
                                                 "expected a boolean enabled field"}));
                return;
            }
        }
        if (kind || timing) {
            dispatch_query({0, kind.value_or(QueryKind::Info), std::move(req.query)}, timing,
                           [stream, api](MuxObsQueryResp reply) {
                               stream->send_response({reply.http_status, "application/json",
                                                      api.headers(), std::move(reply.body)});
                           });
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
            const auto snap = snapshot(engine_rt.snapshot());
            const obs::ServePrometheusView view{snap,
                                                ttft_hist.snapshot(),
                                                tpot_hist.snapshot(),
                                                e2e_hist.snapshot(),
                                                queue_hist.snapshot(),
                                                pd_transfer_hist.snapshot()};
            stream->send_response({200, "text/plain; version=0.0.4", api.headers(),
                                   obs::render_prometheus_metrics(view)});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            start_drain();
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
            post_control([this, new_epoch, done = engine_rt.request_refit(new_epoch).share()] {
                pending_refits.emplace_back(new_epoch, done);
            });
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
            const auto received = steady_now_ns();
            const auto id =
                begin_request(obs::IngressKind::Direct, api_name(api.api), req.trace.traceparent,
                              req.header("x-request-id").value_or(""));
            TaskPool::Task task = [this, api, id, received, r = std::move(req), stream]() mutable {
                try {
                    prepare_and_submit_direct(std::move(r), stream, api, id, received);
                } catch (const std::exception& e) {
                    reject_direct(stream, api, id, received, protocol::classify_request_error(e));
                    DeliveryItem item;
                    item.kind   = DeliveryItem::Kind::ClientCancel;
                    item.req_id = id;
                    push_delivery(std::move(item));
                }
            };
            if (frontend_pool.try_enqueue(task) != EnqueueResult::Accepted)
                reject_direct(stream, api, id, received,
                              {503, "overloaded", "overloaded", "frontend queue saturated"});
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

    void reject_direct(const std::shared_ptr<net::ResponseStream>& stream, const HttpApi& api,
                       model::RequestId id, std::uint64_t received,
                       const protocol::ApiErrorResponse& error) {
        if (stream->is_cancelled()) {
            cancel_request(id, received);
            return;
        }
        finish_error(id, received, error, true);
        stream->send_response(api.error(error));
    }

    void prepare_and_submit_direct(net::HttpRequest http_req,
                                   std::shared_ptr<net::ResponseStream> stream, const HttpApi& api,
                                   model::RequestId eng_id, std::uint64_t received_ns) {
        auto reject = [&](const protocol::ApiErrorResponse& error) {
            reject_direct(stream, api, eng_id, received_ns, error);
        };
        const bool want_metrics         = header_requests_metrics(http_req);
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
            ledger.update_active(eng_id, [&](auto& r) {
                r.stream = creq.stream;
                if (!creq.model.empty()) r.model = creq.model;
            });
            if (creq.api != protocol::ApiFormat::AnthropicMessages && !creq.model.empty() &&
                creq.model != config.model_id)
                throw RequestError(RequestErrorKind::ModelNotFound, "unknown model: " + creq.model);
            if (creq.audio_output.enabled) {
                if (config.audio_synthesizer == nullptr) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "model does not support audio output", "/modalities");
                }
                (void)resolve_audio_voice(*config.audio_synthesizer, creq.audio_output.voice, "");
            }
        } catch (const std::exception& e) {
            reject(protocol::classify_request_error(e));
            return;
        }

        if (draining.load(std::memory_order_acquire)) {
            reject({503, "draining", "draining", "server is draining"});
            return;
        }
        const auto esnap = engine_rt.snapshot();
        if (!esnap.healthy) {
            reject({503, "service_unavailable", "service_unavailable",
                    esnap.fatal_error.empty() ? "engine is unhealthy" : esnap.fatal_error});
            return;
        }
        if (esnap.role == ServingRole::PrefillOnly || esnap.role == ServingRole::DecodeOnly) {
            const char* role_name =
                (esnap.role == ServingRole::PrefillOnly) ? "prefill-only" : "decode-only";
            reject({503, "role_mismatch", "role_mismatch",
                    std::string("this instance runs in ") + role_name +
                        " mode and only accepts internal PD mux requests"});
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
                if (stream->is_cancelled()) return cancel_request(eng_id, received_ns);
                ledger.update_active(eng_id, [](auto& r) { r.phase = "preparing_vision"; });
                expand_media(creq, prepared, rspec, count_only,
                             [stream] { return stream->is_cancelled(); });
                check_prompt_limit(prepared, limit);
            }
            protocol::validate_prompt_tokens(prepared.token_ids,
                                             config.engine.model_spec.vocab_size);
            if (count_only) {
                ledger.update_active(eng_id, [&](auto& r) {
                    r.prompt_tokens = static_cast<std::uint32_t>(prepared.token_ids.size());
                });
                finish_request(eng_id, received_ns, "completed", 200, "stop");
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
            reject(protocol::classify_request_error(e));
            return;
        }

        if (stream->is_cancelled()) return cancel_request(eng_id, received_ns);

        const std::string resp_id =
            (creq.api == protocol::ApiFormat::OpenAiResponses ? "resp_" + response_salt : "chatcmpl-") +
            std::to_string(next_resp_id.fetch_add(1, std::memory_order_relaxed));
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));

        const auto prompt_n     = static_cast<std::uint32_t>(rspec.prompt_tokens.size());
        rspec.request_id        = eng_id;
        rspec.namespace_id      = prepared.namespace_id;
        rspec.mm_tags           = std::move(prepared.mm_tags);
        rspec.require_exact_swa = creq.require_exact_swa;
        rspec.capture_hidden_states = creq.audio_output.enabled;
        rspec.sampling          = resolve_sampling(creq.sampling, prepared.sampling_defaults);
        rspec.constraint        = std::move(prepared.constraint);
        rspec.continuation      = std::move(prepared.continuation);
        copy_boundaries(rspec, prepared);
        const std::uint64_t arrival_ns = steady_now_ns();
        rspec.arrival_ns               = arrival_ns;

        const bool cap_tts = creq.audio_output.enabled && config.audio_synthesizer != nullptr;
        const bool start_in_tts =
            cap_tts && ((config.tts_bos_token_id >= 0 && !rspec.prompt_tokens.empty() &&
                         rspec.prompt_tokens.back() == config.tts_bos_token_id) ||
                        (config.tts_bos_token_id < 0 && !prepared.starts_in_reasoning));

        ledger.update_active(eng_id, [&](auto& r) {
            r.phase         = "queued";
            r.prompt_tokens = prompt_n;
            r.preprocess_ns = elapsed(received_ns, arrival_ns);
        });
        auto sess = std::make_shared<DirectRequestSession>(
            eng_id, std::move(creq), resp_id, now_ts, prompt_n, received_ns, want_metrics, stream,
            std::move(decoder), thdrs, cap_tts, start_in_tts);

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
        (void)sess->send_frame(
            0, net::MuxTag::TelemetryDelta,
            encode_mux_telemetry(build_telemetry_from_snapshot(engine_rt.snapshot())));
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

    void unregister_mux(model::RequestId id) {
        DeliveryItem unreg;
        unreg.kind   = DeliveryItem::Kind::UnregisterMux;
        unreg.req_id = id;
        push_delivery(std::move(unreg));
    }

    auto mux_rejection(const std::shared_ptr<net::MuxSession>& sess, std::uint32_t sid,
                       model::RequestId id) {
        return [this, sess, sid, id](MuxErrorPayload error) {
            std::shared_ptr<MuxRequestSession> ms;
            {
                std::lock_guard lk(mux_mu);
                const auto it = mux_stream_to_req.find(MuxStreamKey{sess->session_id(), sid});
                if (it == mux_stream_to_req.end() || it->second->req_id != id) return;
                ms = it->second;
                mux_stream_to_req.erase(it);
            }
            if (ms->cancelled() || error.http_status == 499)
                cancel_request(id, ms->received_ns);
            else
                finish_request(id, ms->received_ns, "rejected", error.http_status, "error",
                               error.error_code.empty() ? error.error_type : error.error_code,
                               error.message);
            unregister_mux(id);
            (void)sess->send_frame(sid, net::MuxTag::Error, encode_mux_error(error),
                                   net::kMuxFlagEndStream | net::kMuxFlagError);
        };
    }

    void count_media_tokens(const std::shared_ptr<MuxRequestSession>& ms,
                            frontend::PreparedPrompt prompt) {
        auto reject         = mux_rejection(ms->sess, ms->stream_id, ms->req_id);
        TaskPool::Task task = [this, ms, reject, prompt = std::move(prompt)]() mutable {
            if (ms->cancelled()) return;
            try {
                if (!config.multimodal_hook || !prompt.has_multimodal())
                    throw std::invalid_argument("model cannot count media tokens");
                engine::RequestSpec scratch;
                expand_media({}, prompt, scratch, true, [ms] { return ms->cancelled(); });
                erase_mux_tracking(*ms);
                unregister_mux(ms->req_id);
                if (ms->cancelled()) return cancel_request(ms->req_id, ms->received_ns);
                const auto count = static_cast<std::uint32_t>(prompt.token_ids.size());
                ledger.update_active(ms->req_id, [count](auto& r) { r.prompt_tokens = count; });
                finish_request(ms->req_id, ms->received_ns, "completed", 200, "stop");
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
    void handoff(const std::shared_ptr<MuxRequestSession>& ms, engine::RequestSpec& spec,
                 Submit submit) {
        // Serialize the CAS and enqueue with Cancel, so cancel never overtakes submit.
        std::lock_guard lk(mux_mu);
        auto pending = MuxRequestSession::State::Pending;
        if (!ms->state.compare_exchange_strong(pending, MuxRequestSession::State::Submitted))
            return;
        spec.arrival_ns = steady_now_ns();
        if (spec.imported_from_pd) ms->import_started_ns = spec.arrival_ns;
        ledger.update_active(ms->req_id, [&](auto& r) {
            r.preprocess_ns = elapsed(ms->received_ns, spec.arrival_ns);
            r.prompt_tokens = static_cast<std::uint32_t>(spec.prompt_tokens.size());
            r.phase         = spec.imported_from_pd ? "waiting_import" : "queued";
        });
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
                handoff(ms, target, [&] {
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

        if (frame.header.tag == net::MuxTag::ObsQueryReq ||
            frame.header.tag == net::MuxTag::SetStepTiming) {
            auto reply = [sess, sid](const MuxObsQueryResp& response) {
                (void)sess->send_frame(sid, net::MuxTag::ObsQueryResp,
                                       encode_mux_obs_query_resp(response));
            };
            try {
                if (frame.header.tag == net::MuxTag::ObsQueryReq)
                    dispatch_query(decode_mux_obs_query_req(frame.payload), {}, reply);
                else {
                    const auto toggle = decode_mux_set_step_timing(frame.payload);
                    dispatch_query({toggle.query_id}, toggle.enabled, reply);
                }
            } catch (const std::exception& e) { reply(query_error(0, 400, e.what())); }
            return;
        }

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

        const auto tag = frame.header.tag;
        if (tag != net::MuxTag::PrefillRequest && tag != net::MuxTag::DecodeImportRequest &&
            tag != net::MuxTag::UnifiedRequest)
            return;

        const auto received_ns = steady_now_ns();
        const auto ingress     = tag == net::MuxTag::PrefillRequest ? obs::IngressKind::MuxPrefill
                                 : tag == net::MuxTag::DecodeImportRequest
                                     ? obs::IngressKind::MuxDecode
                                     : obs::IngressKind::MuxUnified;
        // The wire carries traceparent but not the originating HTTP API or x-request-id.
        const auto req_id = begin_request(ingress, "mux");
        auto ms           = std::make_shared<MuxRequestSession>();
        ms->ingress       = ingress;
        ms->req_id        = req_id;
        ms->received_ns   = received_ns;
        ms->sess_id       = sess_id;
        ms->stream_id     = sid;
        ms->sess          = sess;
        {
            std::lock_guard lock(mux_mu);
            mux_stream_to_req[MuxStreamKey{sess_id, sid}] = ms;
        }
        auto reject             = mux_rejection(sess, sid, req_id);
        const auto register_mux = [&] {
            DeliveryItem reg;
            reg.kind     = DeliveryItem::Kind::RegisterMux;
            reg.req_id   = req_id;
            reg.mux_sess = ms;
            push_delivery(std::move(reg));
        };
        const auto metadata = [&](const auto& req, std::size_t tokens) {
            ledger.update_active(req_id, [&](auto& r) {
                r.trace_id      = req.traceparent;
                r.replica_id    = req.target_replica_id.value_or(0);
                r.prompt_tokens = static_cast<std::uint32_t>(tokens);
                r.stream        = !req.count_only && tag != net::MuxTag::PrefillRequest;
                if (!req.media_refs.empty()) r.phase = "preparing_vision";
            });
            if (!req.traceparent.empty()) {
                std::lock_guard lock(trace_mu);
                last_traceparent = req.traceparent;
            }
        };
        if (tag == net::MuxTag::PrefillRequest) {
            MuxPrefillRequest preq;
            try {
                preq = decode_mux_prefill_req(frame.payload);
                metadata(preq, preq.tokens.size());
                if (draining.load(std::memory_order_acquire))
                    return reject({503, "server_draining", "worker is draining"});
                if (!preq.media_refs.empty() && !config.multimodal_hook) {
                    throw std::invalid_argument("model cannot process media inputs");
                }
            } catch (const std::exception& e) {
                return reject(mux_error(protocol::classify_request_error(e)));
            }
            if (preq.count_only) {
                register_mux();
                count_media_tokens(
                    ms, take_mux_prompt(preq, std::move(preq.tokens), std::move(preq.mm_tags)));
                return;
            }
            ms->dispatch                  = preq.dispatch;
            ms->namespace_id              = preq.namespace_id;
            ms->lora_id                   = preq.lora_id;
            ms->prompt_tokens             = preq.tokens;
            ms->mm_tags                   = preq.mm_tags;
            ms->decode_peer               = context::PeerId{preq.decode_instance_id, preq.decode_epoch};
            register_mux();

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
            submit_mux_request(ms, preq, std::move(rspec));
            return;
        }

        {
            MuxDecodeRequest dreq;
            try {
                dreq = decode_mux_decode_req(frame.payload);
                metadata(dreq, dreq.prompt_tokens.size());
                if (draining.load(std::memory_order_acquire))
                    return reject({503, "server_draining", "worker is draining"});
                if (!dreq.media_refs.empty() &&
                    (!config.multimodal_hook || !dreq.is_unified_direct)) {
                    throw std::invalid_argument("model cannot process media inputs");
                }
            } catch (const std::exception& e) {
                return reject(mux_error(protocol::classify_request_error(e)));
            }
            const auto deadline_ns = received_ns + dreq.lease_expires_in_ms * 1'000'000ULL;
            if (!dreq.is_unified_direct && steady_now_ns() >= deadline_ns) {
                return reject(expired_lease());
            }
            if (dreq.count_only) {
                register_mux();
                count_media_tokens(ms, take_mux_prompt(dreq, std::move(dreq.prompt_tokens),
                                                       std::move(dreq.mm_tags)));
                return;
            }
            ms->imported_first_token = !dreq.is_unified_direct && dreq.first_token.has_value();
            ms->namespace_id  = dreq.namespace_id;
            ms->lora_id       = dreq.lora_id;
            ms->prompt_tokens = dreq.prompt_tokens;
            ms->mm_tags       = dreq.mm_tags;
            register_mux();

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

            rspec.mrope             = dreq.mrope;
            rspec.require_exact_swa = dreq.require_exact_swa;
            rspec.target_replica_id = dreq.target_replica_id;
            if (!dreq.is_unified_direct) {
                rspec.pd_lease_deadline_ns = deadline_ns;
                const context::PeerId ppeer{dreq.prefill_instance_id, dreq.prefill_epoch};
                if (!dreq.context_manifest_blob.empty()) {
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
                                handoff(ms, ictx->rspec, [&] {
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
    impl_->started_unix_ms       = unix_ms();
    impl_->rolling_window.record({impl_->started_monotonic_ns});
    impl_->last_window_sample_ns = impl_->started_monotonic_ns;
    impl_->last_status_log_ns    = impl_->started_monotonic_ns;
    impl_->delivery_thread       = std::thread([this]() { impl_->delivery_loop(); });
    impl_->engine_rt.start();
    impl_->http->start();
    impl_->event_hub.publish({.component = "serve",
                              .event     = "boot_completed",
                              .message   = "Listening on port " + std::to_string(port())});
}

void ServingRuntime::begin_drain() { impl_->start_drain(); }

bool ServingRuntime::wait_drained(std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    if (!impl_->http->wait_drained(timeout)) return false;
    std::unique_lock lock(impl_->counts_mu);
    return impl_->drained_cv.wait_until(lock, deadline, [&] {
        return std::none_of(impl_->counts.begin(), impl_->counts.end(),
                            [](const auto& row) { return row.active != 0; });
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
    const auto counts               = impl_->request_counts();
    out.completed_requests          = counts.completed;
    out.cancelled_requests          = counts.cancelled;
    out.failed_requests             = counts.failed;
    out.rejected_requests           = counts.rejected;
    out.computed_prefill_tokens = esnap.engine_stats.computed_prefill_tokens;
    out.reused_prompt_tokens    = esnap.engine_stats.reused_prompt_tokens;
    out.committed_decode_tokens = esnap.engine_stats.committed_decode_tokens;
    out.spec_drafts_proposed    = esnap.engine_stats.speculative_drafts_proposed;
    out.spec_drafts_accepted    = esnap.engine_stats.speculative_drafts_accepted;
    out.lifetime_max_pressure_ratio = esnap.lifetime_max_pressure_ratio;
    out.preemptions             = esnap.engine_stats.preemptions;
    return out;
}

void ServingRuntime::set_instance_info(obs::InstanceInfo info) {
    std::lock_guard lk(impl_->boot_mu);
    impl_->config.instance_info = std::move(info);
}

} // namespace ninfer::serve
