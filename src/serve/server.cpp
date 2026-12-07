#include "ninfer/serve/server.h"

#include "ninfer/core/task_pool.h"
#include "ninfer/error.h"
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
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace ninfer::serve {
namespace {

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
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

// Default CPU loopback TransferSubmitter (Stage II binds real DMA / IXLink / RDMA).
class LoopbackTransferSubmitter final : public engine::TransferSubmitter {
public:
    bool submit_copies(std::uint64_t transfer_id,
                       std::span<const context::TransferCopy>) override {
        std::lock_guard lk(mu_);
        completed_.push_back(transfer_id);
        return true;
    }

    std::vector<std::uint64_t> poll_completed() override {
        std::lock_guard lk(mu_);
        std::vector<std::uint64_t> out;
        out.swap(completed_);
        return out;
    }

    bool request_release_export_lease(context::PeerId, std::uint64_t) override { return true; }

private:
    std::mutex mu_;
    std::vector<std::uint64_t> completed_;
};

} // namespace

struct ServingRuntime::Impl {
    struct EngineSubmission {
        engine::RequestSpec spec;
        std::function<void(const engine::RequestDeltaEvent&)> on_delta;
    };

    struct PendingImportSpec {
        std::shared_ptr<net::MuxSession> sess;
        std::uint64_t sess_key = 0;
        std::uint32_t sid      = 0;
        context::PeerId prefill_peer{};
        std::uint64_t export_lease_id = 0;
        EngineSubmission sub;
    };

    struct PendingEngineCmd {
        enum class Kind : std::uint8_t {
            Submit,
            Cancel,
            SwitchRole,
            Refit,
            ReleaseExportLease,
            DisconnectPeer,
            StartImport,
        };
        Kind kind               = Kind::Submit;
        model::RequestId req_id = 0;
        EngineSubmission sub;
        PendingImportSpec import_spec;
        engine::ServingRole role = engine::ServingRole::Unified;
        std::uint64_t epoch      = 0;
        std::uint64_t lease_id   = 0;
        context::PeerId peer{};
        PendingEngineCmd() = default;
        PendingEngineCmd(PendingEngineCmd&&) noexcept = default;
        PendingEngineCmd& operator=(PendingEngineCmd&&) noexcept = default;
    };

    ServingConfig config;
    engine::EngineCore engine;
    std::unique_ptr<frontend::TextFrontend> frontend;
    std::unique_ptr<LoopbackTransferSubmitter> default_transfer;
    engine::PdCoordinator pd;
    protocol::InMemoryResponseStore response_store;
    TaskPool frontend_pool;
    std::unique_ptr<net::HttpServer> http;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> draining{false};
    std::atomic<std::uint64_t> next_req_id{1};
    std::atomic<std::uint64_t> requests_total{0};
    std::atomic<std::uint64_t> requests_active{0};
    std::atomic<std::uint64_t> tokens_generated{0};
    std::atomic<std::uint64_t> disconnect_rx{0};
    std::atomic<std::uint64_t> leases_released{0};
    std::thread engine_thread;

    // Cross-thread snapshot cache refreshed strictly by engine_thread.
    mutable std::mutex stats_mu;
    engine::EngineStats cached_engine_stats{};
    engine::PdStats cached_pd_stats{};
    double cached_peak_kv_util = 0.0;
    std::string last_traceparent;

    std::mutex cmd_mu;
    std::deque<PendingEngineCmd> cmd_queue;
    std::unordered_map<model::RequestId, std::function<void(const engine::RequestDeltaEvent&)>>
        active_callbacks;
    std::unordered_map<model::RequestId, PendingImportSpec> pending_imports;

    std::mutex mux_mu;
    std::vector<std::shared_ptr<net::MuxSession>> mux_sessions;
    std::unordered_map<std::uint64_t, model::RequestId> mux_stream_to_req;

    Impl(ServingConfig cfg, model::ExecutionBackend& backend,
         std::unique_ptr<frontend::TextFrontend> fe, text::GrammarCompiler* gc,
         engine::TransferSubmitter* transfer)
        : config(std::move(cfg)),
          engine(config.engine, backend, gc),
          frontend(std::move(fe)),
          default_transfer(transfer ? nullptr : std::make_unique<LoopbackTransferSubmitter>()),
          pd(transfer ? transfer : default_transfer.get()),
          frontend_pool(TaskPoolOptions{std::max(1U, config.frontend_threads),
                                        std::max<std::size_t>(16, config.frontend_queue_capacity),
                                        {}, {}}) {
        cached_engine_stats = engine.stats();
        cached_pd_stats     = pd.stats();
        http                = std::make_unique<net::HttpServer>(
            config.http,
            [this](net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
                handle_http(std::move(req), std::move(stream));
            },
            [this](std::shared_ptr<net::MuxSession> sess) { handle_mux_upgrade(std::move(sess)); });
    }

    void enqueue_cmd(PendingEngineCmd cmd) {
        std::lock_guard lk(cmd_mu);
        cmd_queue.push_back(std::move(cmd));
    }

    model::RequestId submit_async(engine::RequestSpec spec,
                                  std::function<void(const engine::RequestDeltaEvent&)> on_delta) {
        const model::RequestId id = next_req_id.fetch_add(1, std::memory_order_relaxed);
        spec.request_id           = id;
        PendingEngineCmd cmd;
        cmd.kind         = PendingEngineCmd::Kind::Submit;
        cmd.req_id       = id;
        cmd.sub.spec     = std::move(spec);
        cmd.sub.on_delta = std::move(on_delta);
        enqueue_cmd(std::move(cmd));
        return id;
    }

    void cancel_async(model::RequestId id) {
        std::lock_guard lk(cmd_mu);
        auto& cmd  = cmd_queue.emplace_back();
        cmd.kind   = PendingEngineCmd::Kind::Cancel;
        cmd.req_id = id;
    }

    void submit_on_engine_thread(model::RequestId id, EngineSubmission sub) {
        try {
            active_callbacks[id] = std::move(sub.on_delta);
            (void)engine.submit(std::move(sub.spec));
        } catch (const std::exception& e) {
            auto cb = std::move(active_callbacks[id]);
            active_callbacks.erase(id);
            if (cb) {
                engine::RequestDeltaEvent err;
                err.request_id    = id;
                err.finished      = true;
                err.finish_reason = engine::FinishReason::Error;
                err.error         = e.what();
                cb(err);
            }
        }
    }

    void refresh_cached_stats() {
        const auto es = engine.stats();
        const auto ps = pd.stats();
        const auto kv = engine.kv_pressure();
        std::lock_guard lk(stats_mu);
        cached_engine_stats = es;
        cached_pd_stats     = ps;
        cached_peak_kv_util = kv.peak_utilization;
    }

    void engine_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            std::deque<PendingEngineCmd> batch;
            {
                std::lock_guard lk(cmd_mu);
                batch.swap(cmd_queue);
            }
            const std::uint64_t now = steady_now_ns();
            for (auto& cmd : batch) {
                switch (cmd.kind) {
                case PendingEngineCmd::Kind::Submit:
                    submit_on_engine_thread(cmd.req_id, std::move(cmd.sub));
                    break;
                case PendingEngineCmd::Kind::Cancel:
                    pending_imports.erase(cmd.req_id);
                    (void)engine.cancel(cmd.req_id);
                    break;
                case PendingEngineCmd::Kind::SwitchRole:
                    engine.request_role_switch(cmd.role);
                    break;
                case PendingEngineCmd::Kind::Refit:
                    engine.pause_drain();
                    while (!engine.is_drained() && !stop_flag.load(std::memory_order_acquire)) {
                        (void)engine.tick(steady_now_ns());
                    }
                    if (engine.is_drained()) {
                        engine.refit_weights(cmd.epoch);
                        engine.resume();
                    }
                    break;
                case PendingEngineCmd::Kind::ReleaseExportLease:
                    if (pd.release_export_lease(engine.context_store(0), cmd.lease_id)) {
                        leases_released.fetch_add(1, std::memory_order_relaxed);
                    }
                    break;
                case PendingEngineCmd::Kind::DisconnectPeer:
                    (void)pd.on_peer_disconnected(engine.context_store(0), cmd.peer);
                    break;
                case PendingEngineCmd::Kind::StartImport: {
                    auto spec       = std::move(cmd.import_spec);
                    const auto rid  = cmd.req_id;
                    (void)pd.start_import(rid, spec.prefill_peer, spec.export_lease_id, {}, now);
                    pending_imports.emplace(rid, std::move(spec));
                    break;
                }
                }
            }

            // Strict AfterImport progression on single engine_thread (zero PdCoordinator data race).
            pd.tick_imports(now);
            for (model::RequestId imported_rid : pd.poll_imported_requests()) {
                auto it = pending_imports.find(imported_rid);
                if (it == pending_imports.end()) continue;
                auto spec = std::move(it->second);
                pending_imports.erase(it);
                if (spec.sess) {
                    (void)spec.sess->send_frame(spec.sid, net::MuxTag::Imported, {});
                }
                submit_on_engine_thread(imported_rid, std::move(spec.sub));
            }

            const bool progressed = engine.tick(now);
            (void)pd.expire_export_leases(engine.context_store(0), now);

            for (const auto& ev : engine.poll_events()) {
                tokens_generated.fetch_add(ev.new_tokens.size(), std::memory_order_relaxed);
                auto it = active_callbacks.find(ev.request_id);
                if (it != active_callbacks.end()) {
                    auto cb = it->second;
                    if (ev.finished) active_callbacks.erase(it);
                    if (cb) cb(ev);
                }
            }

            refresh_cached_stats();

            if (!progressed && batch.empty()) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
    }

    // ---------- External HTTP/1.1 handling ----------

    static std::vector<net::HttpHeader> trace_headers(const net::HttpRequest& req) {
        (void)req;
        return {};
    }

    void handle_http(net::HttpRequest req, std::shared_ptr<net::ResponseStream> stream) {
        if (req.method == "GET" && req.path == "/health") {
            stream->send_response(
                net::HttpResponse{200, "application/json", trace_headers(req), R"({"status":"ok"})"});
            return;
        }
        if (req.method == "GET" && req.path == "/ready") {
            bool is_healthy = true;
            {
                std::lock_guard lk(stats_mu);
                is_healthy = cached_engine_stats.healthy;
            }
            const bool is_ready = is_healthy && !draining.load(std::memory_order_acquire);
            stream->send_response(net::HttpResponse{
                is_ready ? 200 : 503, "application/json", trace_headers(req),
                is_ready ? R"({"ready":true})" : R"({"ready":false})"});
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
            snap.requests_total         = requests_total.load(std::memory_order_relaxed);
            snap.requests_active        = requests_active.load(std::memory_order_relaxed);
            snap.tokens_generated_total = tokens_generated.load(std::memory_order_relaxed);
            {
                std::lock_guard lk(stats_mu);
                snap.preemptions_total   = cached_engine_stats.preemptions;
                snap.peak_kv_utilization = cached_peak_kv_util;
            }
            stream->send_response(net::HttpResponse{
                200, "text/plain; version=0.0.4", trace_headers(req),
                protocol::render_prometheus_metrics(snap)});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/drain") {
            draining.store(true, std::memory_order_release);
            http->begin_drain();
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), R"({"draining":true})"});
            return;
        }
        if (req.method == "POST" && req.path == "/admin/refit") {
            std::uint64_t new_epoch = 1;
            {
                std::lock_guard lk(stats_mu);
                new_epoch = cached_engine_stats.weight_epoch + 1;
            }
            try {
                if (!req.body.empty()) {
                    const auto doc = json::Doc::parse(req.body);
                    if (const auto ep = doc.root().find("epoch").try_u64()) new_epoch = *ep;
                }
            } catch (...) {}
            PendingEngineCmd cmd;
            cmd.kind  = PendingEngineCmd::Kind::Refit;
            cmd.epoch = new_epoch;
            enqueue_cmd(std::move(cmd));
            stream->send_response(net::HttpResponse{
                200, "application/json", trace_headers(req), R"({"refit_queued":true})"});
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
            if (draining.load(std::memory_order_acquire)) {
                stream->send_response(net::HttpResponse{
                    503, "application/json", trace_headers(req),
                    protocol::encode_error_json(503, "draining", "server is draining")});
                return;
            }
            // Offload JSON parsing + Jinja + Tokenization strictly onto the isolated CPU Frontend Pool!
            auto req_ptr       = std::make_shared<net::HttpRequest>(std::move(req));
            TaskPool::Task tsk = [this, req_ptr, stream]() {
                execute_direct_generation(std::move(*req_ptr), stream);
            };
            if (frontend_pool.try_enqueue(tsk) != EnqueueResult::Accepted) {
                stream->send_response(net::HttpResponse{
                    503, "application/json", {},
                    protocol::encode_error_json(503, "overloaded", "frontend queue saturated")});
            }
            return;
        }

        stream->send_response(net::HttpResponse{
            404, "application/json", trace_headers(req),
            protocol::encode_error_json(404, "not_found", "unknown endpoint")});
    }

    void execute_direct_generation(net::HttpRequest http_req,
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
        auto prepared = frontend->prepare_prompt(creq);
        auto decoder  = frontend->create_output_decoder(creq);

        requests_total.fetch_add(1, std::memory_order_relaxed);
        requests_active.fetch_add(1, std::memory_order_relaxed);

        const std::string resp_id = "resp_" + std::to_string(next_req_id.load());
        const std::int64_t now_ts = static_cast<std::int64_t>(std::time(nullptr));

        struct GenState {
            std::mutex mu;
            std::condition_variable cv;
            bool done                       = false;
            std::string finish_reason       = "stop";
            std::string error;
            std::uint32_t completion_tokens = 0;
            std::string scratch;
        };
        auto gs = std::make_shared<GenState>();

        if (creq.stream) {
            stream->write_headers(200, "text/event-stream", thdrs);
            if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                gs->scratch.clear();
                protocol::append_openai_responses_sse_created(gs->scratch, resp_id, creq.model,
                                                              now_ts);
                (void)stream->write_chunk_blocking(
                    gs->scratch, std::chrono::milliseconds(config.stream_write_timeout_ms));
            } else if (creq.api == protocol::ApiFormat::AnthropicMessages) {
                gs->scratch.clear();
                protocol::append_anthropic_sse_start(
                    gs->scratch, resp_id, creq.model,
                    static_cast<std::uint32_t>(prepared.token_ids.size()));
                (void)stream->write_chunk_blocking(
                    gs->scratch, std::chrono::milliseconds(config.stream_write_timeout_ms));
            }
        }

        engine::RequestSpec rspec;
        rspec.namespace_id      = prepared.namespace_id;
        rspec.prompt_tokens     = prepared.token_ids;
        rspec.mm_tags           = prepared.mm_tags;
        rspec.max_output_tokens = creq.sampling.max_tokens;
        rspec.constraint        = prepared.constraint;
        rspec.reasoning_close   = prepared.reasoning_close;
        rspec.continuation      = prepared.continuation;
        rspec.arrival_ns        = steady_now_ns();

        auto dec_shared               = std::shared_ptr<frontend::StreamingOutputDecoder>(std::move(decoder));
        const model::RequestId eng_id = submit_async(
            std::move(rspec), [this, gs, creq, resp_id, now_ts, stream, dec_shared](
                                  const engine::RequestDeltaEvent& ev) {
                std::lock_guard lk(gs->mu);
                if (gs->done) return;

                if (!ev.new_tokens.empty()) {
                    gs->completion_tokens += static_cast<std::uint32_t>(ev.new_tokens.size());
                    const auto deltas = dec_shared->feed_tokens(ev.new_tokens);
                    if (creq.stream && !stream->is_cancelled()) {
                        for (const auto& d : deltas) {
                            gs->scratch.clear();
                            if (creq.api == protocol::ApiFormat::OpenAiChat) {
                                protocol::append_openai_chat_sse_chunk(gs->scratch, resp_id,
                                                                       creq.model, now_ts, d);
                            } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                                protocol::append_openai_completions_sse_chunk(
                                    gs->scratch, resp_id, creq.model, now_ts, d);
                            } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                                protocol::append_openai_responses_sse_delta(gs->scratch, resp_id, d);
                            } else {
                                if (!d.reasoning_delta.empty()) {
                                    protocol::append_anthropic_sse_thinking_delta(
                                        gs->scratch, 0, d.reasoning_delta);
                                }
                                if (!d.content_delta.empty()) {
                                    protocol::append_anthropic_sse_text_delta(gs->scratch, 0,
                                                                              d.content_delta);
                                }
                            }
                            if (!gs->scratch.empty()) {
                                (void)stream->write_chunk_blocking(
                                    gs->scratch,
                                    std::chrono::milliseconds(config.stream_write_timeout_ms));
                            }
                        }
                    }
                    if (dec_shared->stopped_by_stop_string()) {
                        cancel_async(ev.request_id);
                    }
                }

                if (ev.finished) {
                    const auto tail = dec_shared->finish();
                    if (creq.stream && !stream->is_cancelled()) {
                        for (const auto& d : tail) {
                            gs->scratch.clear();
                            if (creq.api == protocol::ApiFormat::OpenAiChat) {
                                protocol::append_openai_chat_sse_chunk(gs->scratch, resp_id,
                                                                       creq.model, now_ts, d);
                            } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                                protocol::append_openai_completions_sse_chunk(
                                    gs->scratch, resp_id, creq.model, now_ts, d);
                            } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                                protocol::append_openai_responses_sse_delta(gs->scratch, resp_id, d);
                            } else if (!d.content_delta.empty()) {
                                protocol::append_anthropic_sse_text_delta(gs->scratch, 0,
                                                                          d.content_delta);
                            }
                            if (!gs->scratch.empty()) {
                                (void)stream->write_chunk_blocking(
                                    gs->scratch,
                                    std::chrono::milliseconds(config.stream_write_timeout_ms));
                            }
                        }
                    }
                    gs->finish_reason = dec_shared->stopped_by_stop_string()
                                            ? "stop"
                                            : finish_reason_str(ev.finish_reason);
                    gs->error = ev.error;
                    gs->done  = true;
                    gs->cv.notify_all();
                }
            });

        stream->set_on_cancel([this, eng_id]() { cancel_async(eng_id); });

        {
            std::unique_lock lk(gs->mu);
            while (!gs->done && !stop_flag.load(std::memory_order_acquire)) {
                (void)gs->cv.wait_for(lk, std::chrono::milliseconds(20));
            }
        }

        requests_active.fetch_sub(1, std::memory_order_relaxed);
        if (stop_flag.load(std::memory_order_acquire) && !gs->done) return;

        protocol::CanonicalCompletion comp;
        comp.response_id   = resp_id;
        comp.model         = creq.model;
        comp.created_ts    = now_ts;
        comp.content       = dec_shared->accumulated_content();
        comp.reasoning     = dec_shared->accumulated_reasoning();
        comp.tool_calls    = dec_shared->completed_tool_calls();
        comp.finish_reason = gs->finish_reason;
        comp.usage = {static_cast<std::uint32_t>(prepared.token_ids.size()), gs->completion_tokens,
                      0, 0};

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
                gs->scratch.clear();
                if (creq.api == protocol::ApiFormat::OpenAiChat) {
                    protocol::CanonicalStreamDelta fin;
                    fin.finish_reason = comp.finish_reason;
                    if (creq.include_usage) fin.usage = comp.usage;
                    protocol::append_openai_chat_sse_chunk(gs->scratch, resp_id, creq.model, now_ts,
                                                           fin);
                    protocol::append_openai_sse_done(gs->scratch);
                } else if (creq.api == protocol::ApiFormat::OpenAiCompletions) {
                    protocol::CanonicalStreamDelta fin;
                    fin.finish_reason = comp.finish_reason;
                    if (creq.include_usage) fin.usage = comp.usage;
                    protocol::append_openai_completions_sse_chunk(gs->scratch, resp_id, creq.model,
                                                                  now_ts, fin);
                    protocol::append_openai_sse_done(gs->scratch);
                } else if (creq.api == protocol::ApiFormat::OpenAiResponses) {
                    protocol::append_openai_responses_sse_completed(gs->scratch, comp);
                } else {
                    protocol::append_anthropic_sse_stop(gs->scratch, "end_turn",
                                                        comp.usage.completion_tokens);
                }
                (void)stream->write_chunk_blocking(
                    gs->scratch, std::chrono::milliseconds(config.stream_write_timeout_ms));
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

    // ---------- Internal Same-Port Mux Worker handling ----------

    void handle_mux_upgrade(std::shared_ptr<net::MuxSession> sess) {
        const std::uint64_t sess_key = reinterpret_cast<std::uintptr_t>(sess.get());
        {
            std::lock_guard lk(mux_mu);
            mux_sessions.push_back(sess);
        }

        std::weak_ptr<net::MuxSession> weak_sess = sess;
        sess->set_callbacks(
            [this, weak_sess, sess_key](net::MuxFrame frame) {
                auto s = weak_sess.lock();
                if (!s) return;
                handle_mux_frame(std::move(s), sess_key, std::move(frame));
            },
            [](std::string) {});
        sess->start();
    }

    static std::uint64_t mux_key(std::uint64_t sess_key, std::uint32_t stream_id) noexcept {
        return (sess_key << 24) ^ stream_id;
    }

    void handle_mux_frame(std::shared_ptr<net::MuxSession> sess, std::uint64_t sess_key,
                          net::MuxFrame frame) {
        const std::uint32_t sid = frame.header.stream_id;

        if (frame.header.tag == net::MuxTag::DisconnectPeer) {
            try {
                const auto dp = decode_mux_disconnect(frame.payload);
                disconnect_rx.fetch_add(1, std::memory_order_relaxed);
                PendingEngineCmd cmd;
                cmd.kind = PendingEngineCmd::Kind::DisconnectPeer;
                cmd.peer = context::PeerId{dp.instance_id, dp.incarnation_epoch};
                enqueue_cmd(std::move(cmd));
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::ReleaseLease) {
            try {
                const auto rl = decode_mux_release_lease(frame.payload);
                PendingEngineCmd cmd;
                cmd.kind     = PendingEngineCmd::Kind::ReleaseExportLease;
                cmd.lease_id = rl.export_lease_id;
                enqueue_cmd(std::move(cmd));
            } catch (...) {}
            return;
        }

        if (frame.header.tag == net::MuxTag::Cancel) {
            model::RequestId req_id = 0;
            {
                std::lock_guard lk(mux_mu);
                const auto it = mux_stream_to_req.find(mux_key(sess_key, sid));
                if (it != mux_stream_to_req.end()) req_id = it->second;
            }
            if (req_id != 0) cancel_async(req_id);
            return;
        }

        if (frame.header.tag == net::MuxTag::PrefillRequest) {
            MuxPrefillRequest preq;
            try {
                preq = decode_mux_prefill_req(frame.payload);
            } catch (const std::exception& e) {
                (void)sess->send_frame(
                    sid, net::MuxTag::Error,
                    encode_mux_error(MuxErrorPayload{400, "invalid_request", e.what()}),
                    net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            if (!preq.traceparent.empty()) {
                std::lock_guard lk(stats_mu);
                last_traceparent = preq.traceparent;
            }

            const auto t0 = std::chrono::steady_clock::now();
            engine::RequestSpec rspec;
            rspec.namespace_id      = preq.namespace_id;
            rspec.prompt_tokens     = preq.tokens;
            rspec.max_output_tokens = preq.max_output_tokens;
            rspec.arrival_ns        = steady_now_ns();

            auto first_tok                = std::make_shared<std::optional<TokenId>>();
            const model::RequestId req_id = submit_async(
                std::move(rspec),
                [this, sess, sess_key, sid, t0, first_tok, tokens = preq.tokens,
                 ns = preq.namespace_id](const engine::RequestDeltaEvent& ev) {
                    if (!ev.new_tokens.empty() && !first_tok->has_value()) {
                        *first_tok = ev.new_tokens.front();
                    }
                    if (!ev.finished) return;
                    {
                        std::lock_guard lk(mux_mu);
                        mux_stream_to_req.erase(mux_key(sess_key, sid));
                    }
                    if (ev.finish_reason == engine::FinishReason::Error) {
                        (void)sess->send_frame(
                            sid, net::MuxTag::Error,
                            encode_mux_error(MuxErrorPayload{500, "prefill_error", ev.error}),
                            net::kMuxFlagEndStream | net::kMuxFlagError);
                        return;
                    }
                    // Issue real L3 export lease for any published blocks (runs on engine_thread!).
                    auto& store            = engine.context_store(0);
                    const auto keys        = store.compute_prefix_keys(ns, tokens);
                    const auto m           = keys.empty() ? context::PrefixMatch{}
                                                          : store.match_prefix(keys, false);
                    std::uint64_t lease_id = 0;
                    if (!m.node_ids.empty()) {
                        lease_id = pd.issue_export_lease(
                            store, context::PeerId{config.numeric_instance_id + 1000, 1},
                            m.node_ids, steady_now_ns(), 30'000'000'000ULL);
                    }
                    MuxPrefillManifest mf;
                    mf.export_lease_id     = lease_id;
                    mf.expires_in_ms       = 30000;
                    mf.prefill_instance_id = config.numeric_instance_id;
                    mf.prefill_epoch       = config.incarnation_epoch;
                    mf.exported_node_ids   = m.node_ids;
                    mf.first_token         = *first_tok;
                    mf.prefill_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
                    (void)sess->send_frame(sid, net::MuxTag::PrefillManifest,
                                           encode_mux_prefill_manifest(mf),
                                           net::kMuxFlagEndStream);
                });

            std::lock_guard lk(mux_mu);
            mux_stream_to_req[mux_key(sess_key, sid)] = req_id;
            return;
        }

        if (frame.header.tag == net::MuxTag::DecodeImportRequest ||
            frame.header.tag == net::MuxTag::UnifiedRequest) {
            MuxDecodeRequest dreq;
            try {
                dreq = decode_mux_decode_req(frame.payload);
            } catch (const std::exception& e) {
                (void)sess->send_frame(
                    sid, net::MuxTag::Error,
                    encode_mux_error(MuxErrorPayload{400, "invalid_request", e.what()}),
                    net::kMuxFlagEndStream | net::kMuxFlagError);
                return;
            }
            if (!dreq.traceparent.empty()) {
                std::lock_guard lk(stats_mu);
                last_traceparent = dreq.traceparent;
            }

            const model::RequestId req_id = next_req_id.fetch_add(1, std::memory_order_relaxed);
            engine::RequestSpec rspec;
            rspec.request_id        = req_id;
            rspec.prompt_tokens     = dreq.prompt_tokens;
            rspec.max_output_tokens = dreq.max_output_tokens;
            rspec.imported_from_pd  = !dreq.is_unified_direct;
            rspec.arrival_ns        = steady_now_ns();

            const auto tok_count         = std::make_shared<std::uint32_t>(0);
            const std::uint32_t prompt_n = static_cast<std::uint32_t>(dreq.prompt_tokens.size());

            auto on_delta = [this, sess, sess_key, sid, tok_count, prompt_n](
                                const engine::RequestDeltaEvent& ev) {
                if (!ev.new_tokens.empty()) {
                    *tok_count += static_cast<std::uint32_t>(ev.new_tokens.size());
                    (void)sess->send_frame(sid, net::MuxTag::TokenChunk,
                                           encode_mux_token_chunk(MuxTokenChunk{ev.new_tokens}));
                }
                if (ev.finished) {
                    {
                        std::lock_guard lk(mux_mu);
                        mux_stream_to_req.erase(mux_key(sess_key, sid));
                    }
                    if (ev.finish_reason == engine::FinishReason::Error) {
                        (void)sess->send_frame(
                            sid, net::MuxTag::Error,
                            encode_mux_error(MuxErrorPayload{500, "decode_error", ev.error}),
                            net::kMuxFlagEndStream | net::kMuxFlagError);
                    } else {
                        (void)sess->send_frame(
                            sid, net::MuxTag::StreamEnd,
                            encode_mux_stream_end(MuxStreamEnd{
                                finish_reason_str(ev.finish_reason), prompt_n, *tok_count}),
                            net::kMuxFlagEndStream);
                    }
                }
            };

            {
                std::lock_guard lk(mux_mu);
                mux_stream_to_req[mux_key(sess_key, sid)] = req_id;
            }

            if (!dreq.is_unified_direct) {
                // Strict AfterImport dispatched onto single engine_thread (zero PdCoordinator race).
                PendingEngineCmd cmd;
                cmd.kind                        = PendingEngineCmd::Kind::StartImport;
                cmd.req_id                      = req_id;
                cmd.import_spec.sess            = sess;
                cmd.import_spec.sess_key        = sess_key;
                cmd.import_spec.sid             = sid;
                cmd.import_spec.prefill_peer    = context::PeerId{dreq.prefill_instance_id,
                                                                  dreq.prefill_epoch};
                cmd.import_spec.export_lease_id = dreq.export_lease_id;
                cmd.import_spec.sub.spec        = std::move(rspec);
                cmd.import_spec.sub.on_delta    = std::move(on_delta);
                enqueue_cmd(std::move(cmd));
            } else {
                PendingEngineCmd cmd;
                cmd.kind         = PendingEngineCmd::Kind::Submit;
                cmd.req_id       = req_id;
                cmd.sub.spec     = std::move(rspec);
                cmd.sub.on_delta = std::move(on_delta);
                enqueue_cmd(std::move(cmd));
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
    impl_->engine_thread = std::thread([this]() { impl_->engine_loop(); });
    impl_->http->start();
}

void ServingRuntime::begin_drain() {
    impl_->draining.store(true, std::memory_order_release);
    impl_->http->begin_drain();
}

bool ServingRuntime::wait_drained(std::chrono::milliseconds timeout) {
    return impl_->http->wait_drained(timeout);
}

void ServingRuntime::stop() {
    if (!impl_) return;
    impl_->draining.store(true, std::memory_order_release);
    impl_->stop_flag.store(true, std::memory_order_release);
    if (impl_->http) impl_->http->stop();
    impl_->frontend_pool.shutdown();
    {
        std::lock_guard lk(impl_->mux_mu);
        for (auto& s : impl_->mux_sessions) {
            if (s) s->close();
        }
        impl_->mux_sessions.clear();
    }
    if (impl_->engine_thread.joinable()) impl_->engine_thread.join();
}

std::uint16_t ServingRuntime::port() const noexcept { return impl_->http->port(); }

bool ServingRuntime::ready() const noexcept {
    std::lock_guard lk(impl_->stats_mu);
    return impl_->cached_engine_stats.healthy &&
           !impl_->draining.load(std::memory_order_acquire);
}

std::uint64_t ServingRuntime::disconnect_notifications_received() const noexcept {
    return impl_->disconnect_rx.load(std::memory_order_acquire);
}

std::uint64_t ServingRuntime::export_leases_released() const noexcept {
    return impl_->leases_released.load(std::memory_order_acquire);
}

std::string ServingRuntime::last_mux_traceparent() const {
    std::lock_guard lk(impl_->stats_mu);
    return impl_->last_traceparent;
}

engine::PdStats ServingRuntime::pd_stats() const noexcept {
    std::lock_guard lk(impl_->stats_mu);
    return impl_->cached_pd_stats;
}

engine::EngineStats ServingRuntime::engine_stats() const noexcept {
    std::lock_guard lk(impl_->stats_mu);
    return impl_->cached_engine_stats;
}

} // namespace ninfer::serve
