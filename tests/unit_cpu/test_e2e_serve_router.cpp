#include "ninfer/engine/runtime.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/json/json.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/net/mux.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/router/router_server.h"
#include "ninfer/serve/mux_wire.h"
#include "ninfer/serve/server.h"
#include "ninfer/text/grammar.h"
#include "ninfer/text/tokenizer.h"

#include <arpa/inet.h>
#include <doctest.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <deque>
#include <mutex>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

// Deterministic scripted CPU backend that emits chosen UTF-8 text tokens one step at a time,
// with optional per-step delay (for mid-stream cancel & 504 timeout fault injection).
class ScriptedCpuBackend : public model::ExecutionBackend {
public:
    explicit ScriptedCpuBackend(std::string scripted_output, std::uint32_t step_delay_ms = 0,
                                bool stall_forever = false, bool emit_on_prefill = false)
        : output_(std::move(scripted_output)),
          step_delay_ms_(step_delay_ms),
          stall_forever_(stall_forever),
          emit_on_prefill_(emit_on_prefill) {}

    model::SamplingConfig last_sampling() {
        std::lock_guard lk(mu_);
        return last_sampling_;
    }

    std::vector<std::uint32_t> prefill_ends() {
        std::lock_guard lk(mu_);
        return prefill_ends_;
    }

    std::atomic<std::uint32_t> last_decode_offset{0};
    bool fail_decode       = false;
    bool obey_grammar_mask = false;
    std::function<void(const model::SequenceStepWork&)> observe_work;
    void set_stall(bool v) noexcept { stall_forever_.store(v, std::memory_order_release); }

    void submit_envelope(const model::CollectiveEnvelope& env) override {
        std::lock_guard lk(mu_);
        for (const auto& cmd : env.replica_commands) {
            if (!cmd.work.empty()) last_sampling_ = cmd.work.front().sampling;
            for (const auto& work : cmd.work) {
                if (observe_work) observe_work(work);
                if (work.kind == model::SequenceWorkKind::Prefill)
                    prefill_ends_.push_back(work.token_offset + work.token_count);
                else
                    last_decode_offset.store(work.token_offset);
            }
        }
        pending_.push_back(env);
    }

    std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
        if (stall_forever_.load(std::memory_order_acquire)) return {};
        if (step_delay_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(step_delay_ms_));
        }
        std::vector<model::CollectiveEnvelope> batch;
        {
            std::lock_guard lk(mu_);
            batch.swap(pending_);
        }
        std::vector<model::StepOutcome> out;
        for (const auto& env : batch) {
            for (const auto& cmd : env.replica_commands) {
                model::StepOutcome so;
                so.step_id                        = cmd.step_id;
                so.flight_slot                    = cmd.flight_slot;
                so.replica_id                     = cmd.replica_id;
                so.completed_ns                   = now_ns;
                so.completed_epochs.compute_epoch = cmd.step_id;
                if (fail_decode && cmd.mode == model::StepMode::Decode) {
                    so.error = "simulated decode failure";
                } else if (cmd.mode == model::StepMode::Decode ||
                           (emit_on_prefill_ && cmd.mode == model::StepMode::Prefill)) {
                    for (const auto& w : cmd.work) {
                        if (!w.sample) continue;
                        model::SequenceStepOutput o;
                        o.request_id     = w.request_id;
                        o.seq_id         = w.seq_id;
                        std::size_t& pos = cursors_[w.request_id];
                        TokenId forced   = -1;
                        if (obey_grammar_mask && w.has_grammar_mask && !w.grammar_mask.empty()) {
                            for (std::size_t wi = 0; wi < w.grammar_mask.size(); ++wi) {
                                if (w.grammar_mask[wi] != 0U) {
                                    for (std::uint32_t b = 0; b < 32U; ++b) {
                                        if ((w.grammar_mask[wi] & (1U << b)) != 0U) {
                                            forced = static_cast<TokenId>(wi * 32U + b);
                                            break;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        if (forced >= 0) {
                            o.generated_tokens.push_back(forced);
                            o.hit_eos = (forced == 256);
                        } else if (pos < output_.size()) {
                            const TokenId tid =
                                static_cast<TokenId>(static_cast<unsigned char>(output_[pos++]));
                            o.generated_tokens.push_back(tid);
                            if (w.sampling.return_logprobs) {
                                model::TokenLogprob lp{};
                                lp.token_id = tid;
                                lp.logprob  = -0.125f;
                                for (std::uint32_t k = 0; k < w.sampling.top_logprobs; ++k) {
                                    lp.top_logprobs.emplace_back(
                                        static_cast<TokenId>((tid + static_cast<TokenId>(k)) % 256),
                                        -0.125f - 0.25f * static_cast<float>(k));
                                }
                                o.token_logprobs.push_back(std::move(lp));
                            }
                        } else {
                            o.generated_tokens.push_back(256); // EOS
                            o.hit_eos = true;
                        }
                        so.outputs.push_back(std::move(o));
                    }
                }
                out.push_back(std::move(so));
            }
        }
        return out;
    }

private:
    model::SamplingConfig last_sampling_{};
    std::vector<std::uint32_t> prefill_ends_;
    std::string output_;
    std::uint32_t step_delay_ms_ = 0;
    std::atomic<bool> stall_forever_{false};
    bool emit_on_prefill_ = false;
    std::mutex mu_;
    std::vector<model::CollectiveEnvelope> pending_;
    std::unordered_map<model::RequestId, std::size_t> cursors_;
};

serve::ServingConfig make_serve_cfg(const std::string& id, std::uint64_t num_id,
                                    ninfer::ServingRole role,
                                    const std::string& model_id = "qwen3-test") {
    serve::ServingConfig cfg;
    cfg.instance_id             = id;
    cfg.numeric_instance_id     = num_id;
    cfg.incarnation_epoch       = 1;
    cfg.model_id                = model_id;
    cfg.frontend_threads        = 2;
    cfg.http.bind_host          = "127.0.0.1";
    cfg.http.port               = 0;
    cfg.http.io_threads         = 1;
    cfg.engine.initial_role     = role;
    cfg.engine.topology         = model::build_topology({});
    cfg.engine.model_spec.vocab_size    = 257;
    cfg.engine.model_spec.eos_token_ids = {256};

    context::ContextSchema raw;
    raw.model_id     = "e2e_model";
    raw.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 65536}};
    cfg.engine.model_spec.context_schema         = context::compile_schema(raw);
    cfg.engine.context_config.device_arena_bytes = 32ULL * 1024 * 1024;
    return cfg;
}

int connect_tcp(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    timeval tv{};
    tv.tv_sec  = 8;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(port);
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    errno  = 0;
    int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (rc < 0 && (errno == EINTR || errno == EINPROGRESS)) {
        pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLOUT;
        int prc    = 0;
        do {
            prc = ::poll(&pfd, 1, 8000);
        } while (prc < 0 && errno == EINTR);
        REQUIRE(prc == 1);
        int so_err     = 0;
        socklen_t slen = sizeof(so_err);
        REQUIRE(::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0);
        rc = (so_err == 0) ? 0 : -1;
    }
    REQUIRE(rc == 0);
    return fd;
}

void write_all(int fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        REQUIRE(n > 0);
        off += static_cast<std::size_t>(n);
    }
}

struct RawHttpResp {
    int status = 0;
    int last_errno = 0;
    std::size_t raw_bytes = 0;
    bool clean_chunked_eof = false;
    std::string headers;
    std::string body;
};

// Decodes chunked body if Transfer-Encoding: chunked is present.
std::string decode_chunked_if_needed(const std::string& hdrs, const std::string& raw) {
    if (hdrs.find("Transfer-Encoding: chunked") == std::string::npos &&
        hdrs.find("transfer-encoding: chunked") == std::string::npos) {
        return raw;
    }
    std::string out;
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const std::size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) break;
        const std::string hex = raw.substr(pos, crlf - pos);
        const std::size_t len = std::stoull(hex, nullptr, 16);
        pos                   = crlf + 2;
        if (len == 0) break;
        if (pos + len <= raw.size()) out.append(raw, pos, len);
        pos += len + 2;
    }
    return out;
}

RawHttpResp http_call(std::uint16_t port, std::string_view method, std::string_view path,
                      std::string_view body = {}, std::string_view extra_headers = {}) {
    const int fd = connect_tcp(port);
    std::string req;
    req.append(method).append(" ").append(path).append(" HTTP/1.1\r\n");
    req.append("Host: 127.0.0.1\r\n");
    req.append("Connection: close\r\n");
    if (!extra_headers.empty()) req.append(extra_headers);
    if (!body.empty()) {
        req.append("Content-Type: application/json\r\n");
        req.append("Content-Length: ").append(std::to_string(body.size())).append("\r\n");
    }
    req.append("\r\n");
    req.append(body);
    write_all(fd, req);

    std::string resp;
    char buf[4096];
    int last_err = 0;
    for (;;) {
        errno = 0;
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) { if (errno == EINTR) continue; last_err = errno; break; }
        if (n == 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    RawHttpResp out;
    out.last_errno = last_err;
    out.raw_bytes  = resp.size();
    out.clean_chunked_eof = resp.ends_with("0\r\n\r\n") && !last_err;
    const std::size_t sep = resp.find("\r\n\r\n");
    if (sep == std::string::npos) return out;
    out.headers = resp.substr(0, sep);
    const std::size_t sp1 = out.headers.find(' ');
    if (sp1 != std::string::npos) {
        out.status = std::atoi(out.headers.c_str() + sp1 + 1);
    }
    out.body = decode_chunked_if_needed(out.headers, resp.substr(sep + 4));
    return out;
}

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

json::Doc get_observation(std::uint16_t port, std::string_view path) {
    const auto response = http_call(port, "GET", path);
    INFO(path, " ", response.body);
    REQUIRE(response.status == 200);
    return json::Doc::parse(response.body);
}

json::Doc stream_metrics(const RawHttpResp& response, bool messages = false) {
    REQUIRE(response.status == 200);
    const std::string_view body(response.body);
    const auto key = body.find("\"ninfer_metrics\"");
    REQUIRE(key != body.npos);
    CHECK(body.find("\"ninfer_metrics\"", key + 1) == body.npos);
    const auto line = body.rfind("data: ", key);
    REQUIRE(line != body.npos);
    const auto start = line + 6;
    auto doc         = json::Doc::parse(body.substr(start, body.find('\n', start) - start));
    if (messages) {
        CHECK(doc.ptr("/type").as_string() == "message_delta");
        CHECK(body.find("event: message_stop\n", key) != body.npos);
    } else {
        CHECK(doc.ptr("/choices").array().size() == 0);
        CHECK(body.ends_with("data: [DONE]\n\n"));
    }
    const auto metrics = doc.ptr("/ninfer_metrics");
    REQUIRE(metrics.is_object());
    CHECK(metrics.at("ingress").as_string() == "router");
    CHECK(metrics.at("phase").as_string() == "completed");
    CHECK(metrics.at("stream").as_bool());
    CHECK(metrics.at("computed_prefill_tokens").as_u64() > 0);
    CHECK(metrics.at("decode_rounds").as_u64() > 0);
    CHECK(metrics.at("committed_decode_tokens").as_u64() > 0);
    CHECK(metrics.ptr("/timings_ms/ttft").as_f64() > 0);
    return doc;
}

std::string scrape_metrics(std::uint16_t port) {
    const auto response = http_call(port, "GET", "/metrics");
    REQUIRE(response.status == 200);
    CHECK(response.headers.find("text/plain; version=0.0.4") != response.headers.npos);
    const auto& text = response.body;
    CHECK(text.ends_with('\n'));
    for (auto line : {"# TYPE ninfer_requests_total counter\n",
                      "# TYPE ninfer_request_ttft_seconds histogram\n",
                      "ninfer_request_ttft_seconds_bucket{le=\"+Inf\"} ", "ninfer_up 1\n"})
        CHECK(text.find(line) != text.npos);
    for (auto label : {"healthy=", "draining=", "ready=", "state="})
        CHECK(text.find(label) == text.npos);
    return text;
}

struct SseChatAccum {
    std::string reasoning;
    std::string content;
    bool saw_done      = false;
    std::size_t chunks = 0;
};

SseChatAccum parse_chat_sse(const std::string& body) {
    SseChatAccum acc;
    std::size_t pos = 0;
    while (pos < body.size()) {
        std::size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) nl = body.size();
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            acc.saw_done = true;
            continue;
        }
        const auto doc     = json::Doc::parse(payload);
        const auto choices = doc.root().find("choices");
        if (!choices.valid() || choices.size() == 0) continue;
        const auto delta = choices.at(0).find("delta");
        if (const auto rc = delta.find("reasoning_content").try_string()) acc.reasoning.append(*rc);
        if (const auto cc = delta.find("content").try_string()) acc.content.append(*cc);
        ++acc.chunks;
    }
    return acc;
}

} // namespace

TEST_CASE("E2E: ninfer-serve direct 0-hop OpenAI Chat/Responses, Anthropic Messages, Metrics, Refit") {
    ScriptedCpuBackend backend("step1</think>\n\nHello from ninfer!");
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-test";
    auto fe       = frontend::FrontendRegistry::instance().get("qwen").create(fcfg);

    serve::ServingRuntime server(
        make_serve_cfg("serve-direct", 1, ninfer::ServingRole::Unified), backend, std::move(fe));
    server.start();
    const std::uint16_t port = server.port();
    REQUIRE(port > 0);
    REQUIRE(server.ready());

    // 1. Health / Ready / Models
    CHECK(http_call(port, "GET", "/health").status == 200);
    CHECK(http_call(port, "GET", "/ready").status == 200);
    const auto models_r = http_call(port, "GET", "/v1/models");
    CHECK(models_r.status == 200);
    CHECK(models_r.body.find("qwen3-test") != std::string::npos);

    // 2. OpenAI Chat non-streaming (reasoning + content split by QwenTextFrontend!)
    const std::string trace_hdr = "traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n";
    const auto chat_r = http_call(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen3-test","messages":[{"role":"user","content":"Hi"}],"max_tokens":64})",
        trace_hdr);
    REQUIRE(chat_r.status == 200);
    CHECK(chat_r.headers.find("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01") !=
          std::string::npos);
    const auto chat_doc = json::Doc::parse(chat_r.body);
    const auto msg      = chat_doc.root().find("choices").at(0).find("message");
    CHECK(msg.find("reasoning_content").as_string() == "step1");
    CHECK(msg.find("content").as_string() == "Hello from ninfer!");

    // 3. OpenAI Chat streaming SSE
    const auto sse_r = http_call(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen3-test","stream":true,"messages":[{"role":"user","content":"Hi"}],"max_tokens":64})");
    REQUIRE(sse_r.status == 200);
    INFO("sse_headers=", sse_r.headers);
    INFO("sse_body=", sse_r.body);
    const auto sse_acc = parse_chat_sse(sse_r.body);
    CHECK(sse_acc.reasoning == "step1");
    CHECK(sse_acc.content == "Hello from ninfer!");
    CHECK(sse_acc.saw_done);
    CHECK(sse_acc.chunks >= 10);

    // 4. OpenAI Responses POST + previous_response_id chaining + GET + DELETE
    const auto resp1 = http_call(
        port, "POST", "/v1/responses",
        R"({"model":"qwen3-test","input":"Turn one","store":true,"max_output_tokens":64})");
    REQUIRE(resp1.status == 200);
    const std::string rid1 = std::string(json::Doc::parse(resp1.body).root().find("id").as_string());
    REQUIRE(!rid1.empty());

    const auto get_r = http_call(port, "GET", "/v1/responses/" + rid1);
    CHECK(get_r.status == 200);
    CHECK(get_r.body.find("Hello from ninfer!") != std::string::npos);

    const auto resp2 = http_call(
        port, "POST", "/v1/responses",
        std::string(R"({"model":"qwen3-test","previous_response_id":")") + rid1 +
            R"(","input":"Turn two","max_output_tokens":64})");
    INFO("resp2 errno=", resp2.last_errno, " raw_bytes=", resp2.raw_bytes, " hdrs=", resp2.headers);
    CHECK(resp2.status == 200);

    CHECK(http_call(port, "DELETE", "/v1/responses/" + rid1).status == 200);
    CHECK(http_call(port, "GET", "/v1/responses/" + rid1).status == 404);

    // 5. Anthropic Messages (streaming + non-streaming)
    const auto anth_r = http_call(
        port, "POST", "/v1/messages",
        R"({"model":"qwen3-test","max_tokens":64,"messages":[{"role":"user","content":"Ping"}]})");
    REQUIRE(anth_r.status == 200);
    CHECK(anth_r.body.find("Hello from ninfer!") != std::string::npos);

    const auto anth_sse = http_call(
        port, "POST", "/v1/messages",
        R"({"model":"qwen3-test","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Ping"}]})");
    REQUIRE(anth_sse.status == 200);
    INFO("anth_headers=", anth_sse.headers);
    INFO("anth_body=", anth_sse.body);
    CHECK(anth_sse.body.find("event: message_start") != std::string::npos);
    CHECK(anth_sse.body.find("event: message_stop") != std::string::npos);

    // 6. Prometheus /metrics + online /admin/refit
    const auto metrics_r = http_call(port, "GET", "/metrics");
    CHECK(metrics_r.status == 200);
    CHECK(metrics_r.body.find("ninfer_requests_total") != std::string::npos);

    const std::uint64_t epoch_before = server.engine_stats().weight_epoch;
    CHECK(http_call(port, "POST", "/admin/refit", R"({"epoch":7})").status == 200);
    CHECK(wait_until([&]() { return server.engine_stats().weight_epoch == 7; }));
    CHECK(server.engine_stats().weight_epoch > epoch_before);

    server.begin_drain();
    CHECK(http_call(port, "GET", "/ready").status == 503);
    CHECK(server.wait_drained(std::chrono::seconds(2)));
    server.stop();
}

TEST_CASE("Direct HTTP validates cold constraints before submitting any prefill") {
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.emplace_back();
    text::GrammarCompiler compiler(std::move(vocab), {256}, 4 * 1024 * 1024);
    ScriptedCpuBackend backend("wrong", 0, false, true);
    backend.obey_grammar_mask = true;
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-test";
    serve::ServingRuntime worker(make_serve_cfg("schema", 11, ServingRole::Unified), backend,
        frontend::FrontendRegistry::instance().get("qwen").create(fcfg), &compiler);
    worker.start();
    const auto submit = [&](std::string field) {
        return http_call(worker.port(), "POST", "/v1/chat/completions",
                         R"({"model":"qwen3-test","enable_thinking":false,)"
                         R"("messages":[{"role":"user","content":"hi"}],)" + field + "}");
    };
    for (const auto* field : {R"("guided_json":{"type":"unknown"})",
                              R"("guided_json":{"type":"number","maximum":1e-400})",
                              R"("guided_regex":"[")", R"("guided_grammar":"missing ::= [a]")"}) {
        CAPTURE(field);
        const auto response = submit(field);
        INFO(response.body);
        CHECK(response.status == 400);
    }
    CHECK(backend.prefill_ends().empty());
    const auto valid = submit(R"("guided_choice":["ok"])");
    INFO(valid.body);
    REQUIRE(valid.status == 200);
    CHECK(json::Doc::parse(valid.body).ptr("/choices/0/message/content").as_string() == "ok");
    worker.stop();
}

TEST_CASE("Engine overlaps prefill with compilation and resumes only the validated request") {
    using namespace std::chrono_literals;
    enum class Route { Prefill, Cancel, Error, Adopt, Import, Runtime, Shutdown };
    for (auto route : {Route::Prefill, Route::Cancel, Route::Error, Route::Adopt, Route::Import,
                       Route::Runtime, Route::Shutdown}) {
        CAPTURE(static_cast<int>(route));
        std::vector<std::string> vocab;
        for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
        vocab.emplace_back();
        text::GrammarCompiler compiler(std::move(vocab), {256}, 4 * 1024 * 1024);
        const auto build = [&] { return compiler.build_constraint(text::OutputConstraint::choice({"YB"})); };
        // Hold a same-key cache fill at its public factory. The async caller must
        // validate immediately, then wait on the worker regardless of host speed.
        std::promise<void> started, release;
        auto gate = release.get_future();
        auto owner = std::async(std::launch::async, [&] {
            return compiler.compile_model("shared", [&] {
                started.set_value();
                if (gate.wait_for(5s) != std::future_status::ready)
                    throw std::runtime_error("engine blocked on compiler");
                if (route == Route::Error) throw std::runtime_error("vocabulary compile failed");
                return build();
            }, {}, {});
        });
        REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);

        auto config = make_serve_cfg("async", 1, ServingRole::Unified).engine;
        ScriptedCpuBackend backend("wrong", 0, false, true);
        backend.obey_grammar_mask = true;
        engine::RequestSpec spec;
        spec.prompt_tokens = {1, 2, 3, 4};
        spec.max_output_tokens = 1;
        spec.grammar_session = compiler.compile_model_async("shared", build, {}, {});
        REQUIRE_FALSE(spec.grammar_session->is_ready());
        if (route == Route::Runtime || route == Route::Shutdown) {
            engine::EngineRuntimeConfig rt;
            rt.engine = config;
            rt.idle_wait = 10s;
            {
                engine::EngineRuntime runtime(rt, backend);
                runtime.start();
                (void)runtime.submit(std::move(spec));
                REQUIRE(wait_until([&] {
                    const auto snap = runtime.snapshot();
                    return snap.drained && snap.engine_stats.computed_prefill_tokens == 3;
                }));
                if (route == Route::Runtime) {
                    release.set_value();
                    REQUIRE(wait_until([&] { return backend.prefill_ends().size() == 2; }));
                }
            }
            if (route == Route::Shutdown) release.set_value();
            CHECK(owner.get()->is_ready());
            continue;
        }

        std::vector<model::SequenceStepWork> steps;
        backend.observe_work = [&](const auto& w) { steps.push_back(w); };
        engine::EngineCore core(config, backend);
        auto wake = std::make_shared<std::promise<void>>();
        core.bind_grammar_wakeup([wake] { wake->set_value(); });
        const bool imported = route == Route::Adopt || route == Route::Import;
        if (imported) {
            spec.imported_from_pd = true;
            spec.pd_imported_tokens = 4;
            spec.pd_first_token = route == Route::Adopt ? 'Y' : 'N';
            spec.max_output_tokens = 2;
        }
        model::RequestId id;
        if (route == Route::Adopt) {
            engine::EngineCore::AdoptedPdSequence seq;
            auto& store = core.context_store(0);
            seq.seq_id = store.create_sequence();
            REQUIRE(store.attach_prefix(seq.seq_id, {}, &seq.admit_patch).has_value());
            REQUIRE(store.allocate_tail_block(seq.seq_id, 0, &seq.admit_patch).has_value());
            seq.table_row = store.table_row(seq.seq_id);
            id = core.adopt_imported_sequence(std::move(spec), std::move(seq), 1);
        } else {
            id = core.submit(std::move(spec));
        }
        (void)core.tick(1);
        (void)core.tick(2);
        CHECK_FALSE(core.tick(3));
        if (imported) {
            CHECK(steps.empty());
        } else {
            REQUIRE(steps.size() == 1);
            CHECK(steps.front().token_count == 3);
            CHECK_FALSE(steps.front().sample);
            CHECK_FALSE(steps.front().has_grammar_mask);
        }
        if (route == Route::Cancel) {
            CHECK(core.cancel(id, 4));
            CHECK(core.context_store(0).sequence_count() == 0);
        }
        model::RequestId sibling = 0;
        if (route == Route::Error) {
            engine::RequestSpec other;
            other.prompt_tokens = {5, 6};
            other.max_output_tokens = 2;
            sibling = core.submit(std::move(other));
            REQUIRE(core.tick(4));
        }
        release.set_value();
        if (route == Route::Error) {
            CHECK_THROWS_AS((void)owner.get(), std::runtime_error);
        } else {
            CHECK(owner.get()->is_ready());
        }
        if (route != Route::Cancel)
            REQUIRE(wake->get_future().wait_for(5s) == std::future_status::ready);
        (void)core.tick(5);
        (void)core.tick(6);
        const auto events = core.poll_events();
        if (route == Route::Error) {
            CHECK(std::ranges::any_of(events, [sibling](const auto& ev) {
                return ev.request_id == sibling && ev.finish_reason == engine::FinishReason::Length;
            }));
        }
        const auto end = std::ranges::find_if(events, [id](const auto& ev) {
            return ev.request_id == id && ev.finished;
        });
        REQUIRE(end != events.end());
        CHECK(core.healthy());
        if (route == Route::Cancel) {
            CHECK(end->finish_reason == engine::FinishReason::Cancelled);
        } else if (route == Route::Error || route == Route::Import) {
            CHECK(end->finish_reason == engine::FinishReason::Error);
            if (route == Route::Error) CHECK(end->error == "vocabulary compile failed");
        } else {
            REQUIRE(steps.size() == (imported ? 1u : 2u));
            const auto& last = steps.back();
            CHECK(last.token_offset == (imported ? 4u : 3u));
            CHECK(last.token_count == 1);
            CHECK(last.sample);
            CHECK(last.has_grammar_mask);
            CHECK(std::ranges::any_of(events, [&](const auto& ev) {
                return ev.new_tokens.size() == 1 && ev.new_tokens.front() == (imported ? 'B' : 'Y');
            }));
        }
    }
}

TEST_CASE("Mux rejects an invalid body schema and accepts a fresh stream on the same connection") {
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.emplace_back();
    text::GrammarCompiler compiler(std::move(vocab), {256}, 4 * 1024 * 1024);
    for (const auto& [role, family] : {std::pair{ServingRole::PrefillOnly, "qwen"},
                                       std::pair{ServingRole::Unified, "qwen"},
                                       std::pair{ServingRole::Unified, "glm"}}) {
        CAPTURE(static_cast<int>(role));
        CAPTURE(family);
        ScriptedCpuBackend backend("R!ok");
        frontend::TextFrontendConfig fcfg;
        fcfg.model_id = "qwen3-test";
        if (std::string_view(family) == "glm") fcfg.chat_template_source = "<|assistant|><think>";
        serve::ServingRuntime worker(make_serve_cfg("schema", 11, role), backend,
                                      frontend::FrontendRegistry::instance().get(family).create(fcfg),
                                      &compiler);
        worker.start();
        net::MuxClient client;
        auto session = client.connect("127.0.0.1", worker.port());
        const auto bad = session->allocate_stream_id();
        const auto good = session->allocate_stream_id();
        auto error = std::make_shared<std::promise<net::MuxFrame>>();
        auto success = std::make_shared<std::promise<net::MuxFrame>>();
        auto bad_result = error->get_future();
        auto good_result = success->get_future();
        session->set_callbacks([=](net::MuxFrame frame) {
            if (!(frame.header.flags & net::kMuxFlagEndStream)) return;
            if (frame.header.stream_id == bad) error->set_value(std::move(frame));
            else if (frame.header.stream_id == good) success->set_value(std::move(frame));
        }, [](std::string) {});
        session->start();
        auto send = [&](std::uint32_t id) {
            const auto invalid = text::OutputConstraint::json_schema(R"({"type":"unknown"})");
            if (role == ServingRole::PrefillOnly) {
                serve::MuxPrefillRequest request;
                request.tokens = {1, 2, 3};
                if (id == bad) request.constraint = invalid;
                return session->send_frame(id, net::MuxTag::PrefillRequest,
                                           serve::encode_mux_prefill_req(request));
            }
            serve::MuxDecodeRequest request;
            request.is_unified_direct = true;
            request.prompt_tokens = {1, 2, 3};
            request.constraint = id == bad ? invalid : text::OutputConstraint::choice({"ok"});
            request.reasoning_close = "!";
            return session->send_frame(id, net::MuxTag::UnifiedRequest,
                                       serve::encode_mux_decode_req(request));
        };
        REQUIRE(send(bad));
        REQUIRE(bad_result.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        const auto frame = bad_result.get();
        REQUIRE(frame.header.tag == net::MuxTag::Error);
        const auto payload = serve::decode_mux_error(frame.payload);
        CHECK(payload.http_status == 400);
        CHECK(payload.error_type == "invalid_request_error");
        CHECK_FALSE(payload.message.empty());
        CHECK(backend.prefill_ends().empty());
        REQUIRE(send(good));
        REQUIRE(good_result.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        CHECK(good_result.get().header.tag == (role == ServingRole::PrefillOnly
                                                   ? net::MuxTag::PrefillManifest
                                                   : net::MuxTag::StreamEnd));
        session->close();
        worker.stop();
    }
}

TEST_CASE("E2E: Disaggregated PD (Router -> 12B Mux -> Prefill -> AfterImport Decode -> SSE) & DirectUnified") {
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-pd";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    // Exercise manifest import and adoption. The CPU backend has no physical KV payload,
    // but it retires the real remap jobs and accounts for their transfer sizes.
    struct ManifestBackend final : ScriptedCpuBackend {
        model::PdInstanceLayout layout;
        std::vector<model::PdTransferResult> transfers;

        ManifestBackend(const serve::ServingConfig& cfg, std::string output)
            : ScriptedCpuBackend(std::move(output), 0, false, true) {
            const auto& schema      = cfg.engine.model_spec.context_schema;
            const auto& page        = schema.paged_tracks.front();
            layout.topology         = cfg.engine.topology;
            layout.logical_abi_hash = schema.logical_abi_fingerprint;
            layout.block_tokens     = schema.block_tokens;
            auto& rank              = layout.rank_layouts.emplace_back();
            rank.block_tokens       = schema.block_tokens;
            rank.tracks             = {{.name         = page.spec.name,
                                        .block_tokens = schema.block_tokens,
                                        .planes       = {{.name           = "kv",
                                                          .logical_layers = {0},
                                                          .row_bytes      = page.record_bytes / schema.block_tokens,
                                                          .head_stride_bytes  = page.record_bytes,
                                                          .layer_stride_bytes = page.record_bytes}}}};
        }

        std::optional<model::PdInstanceLayout> pd_instance_layout() const override {
            return layout;
        }

        bool pd_is_peer_connected(std::uint32_t, const model::PdPeerHandle&,
                                  context::StorageTier) const override {
            return true;
        }

        bool submit_pd_transfer(std::uint64_t id,
                                std::span<const model::PdRankTransferJob> jobs) override {
            auto& result       = transfers.emplace_back();
            result.transfer_id = id;
            for (const auto& job : jobs)
                for (const auto& op : job.ops) result.bytes += op.height * op.bytes;
            return true;
        }

        std::vector<model::PdTransferResult> poll_pd_transfers() override {
            return std::exchange(transfers, {});
        }
    };

    const auto pcfg = make_serve_cfg("prefill-0", 10, ServingRole::PrefillOnly, fcfg.model_id);
    const auto dcfg = make_serve_cfg("decode-0", 20, ServingRole::DecodeOnly, fcfg.model_id);
    ManifestBackend prefill_backend(pcfg, "P"), decode_backend(dcfg, "D-disagg-answer!");
    serve::ServingRuntime prefill_worker(
        pcfg,
        prefill_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    serve::ServingRuntime decode_worker(
        dcfg,
        decode_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    prefill_worker.start();
    decode_worker.start();

    router::RouterServerConfig rcfg;
    rcfg.model_id                 = "qwen3-pd";
    rcfg.http.bind_host           = "127.0.0.1";
    rcfg.http.port                = 0;
    rcfg.http.io_threads          = 1;
    rcfg.mux_connections_per_peer = 1;
    rcfg.upstream_timeout_ms      = 3000;
    rcfg.routing.min_bw_sample_bytes = 1; // Include the small test prompt in the bandwidth matrix.

    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router.start();

    // Not ready before workers register.
    CHECK(http_call(router.port(), "GET", "/ready").status == 503);

    router::DiscoveredEndpoint ep_p;
    ep_p.instance_id       = "prefill-0";
    ep_p.incarnation_epoch = 1;
    ep_p.host              = "127.0.0.1";
    ep_p.port              = prefill_worker.port();
    ep_p.role              = ninfer::ServingRole::PrefillOnly;
    ep_p.model_id          = "qwen3-pd";
    ep_p.locality          = Locality{0, 1, 1, 0};

    router::DiscoveredEndpoint ep_d;
    ep_d.instance_id       = "decode-0";
    ep_d.incarnation_epoch = 1;
    ep_d.host              = "127.0.0.1";
    ep_d.port              = decode_worker.port();
    ep_d.role              = ninfer::ServingRole::DecodeOnly;
    ep_d.model_id          = "qwen3-pd";
    ep_d.locality          = Locality{0, 1, 1, 0};

    router::ReplicaTelemetry healthy_tel;
    healthy_tel.healthy            = true;
    healthy_tel.device_avail_bytes = 256ULL * 1024 * 1024;
    healthy_tel.decode_step_ms     = 10.0;

    router.register_worker(ep_p, healthy_tel);
    router.register_worker(ep_d, healthy_tel);
    REQUIRE(wait_until([&]() { return router.ready(); }));
    CHECK(http_call(router.port(), "GET", "/ready").status == 200);

    // Send a prompt > 16 tokens so Prefill publishes full Radix blocks & issues a real L3 ExportLease!
    const std::string tp = "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01";
    const auto r = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen3-pd","stream":true,"messages":[{"role":"user","content":"Please summarize disaggregated prefill and decode KV cache transfer architecture."}],"max_tokens":64})",
        "traceparent: " + tp + "\r\nX-NInfer-Metrics: 1\r\n");
    REQUIRE(r.status == 200);
    CHECK(r.headers.find(tp) != std::string::npos);
    INFO("pd_headers=", r.headers);
    INFO("pd_body=", r.body);
    const auto pd_sse = parse_chat_sse(r.body);
    CHECK(pd_sse.content == "PD-disagg-answer!");
    CHECK(pd_sse.saw_done);
    CHECK(pd_sse.chunks >= 10);

    const auto result = stream_metrics(r);
    const auto record = result.ptr("/ninfer_metrics");
    CHECK(record.at("route_mode").as_string() == "pd");
    CHECK(record.at("prefill_instance_id").as_string() == ep_p.instance_id);
    CHECK(record.at("decode_instance_id").as_string() == ep_d.instance_id);
    const auto prefill = get_observation(router.port(), "/obs/workers/prefill-0/requests");
    const auto decode  = get_observation(router.port(), "/obs/workers/decode-0/requests");
    CHECK(prefill.ptr("/recent/0/ingress").as_string() == "mux_prefill");
    CHECK(decode.ptr("/recent/0/ingress").as_string() == "mux_decode");
    CHECK(prefill.ptr("/recent/0/computed_prefill_tokens").as_u64() > 0);
    CHECK(decode.ptr("/recent/0/decode_rounds").as_u64() > 0);
    CHECK(decode.ptr("/recent/0/computed_prefill_tokens").as_u64() == 0);
    CHECK(record.at("computed_prefill_tokens").as_u64() == record.at("prompt_tokens").as_u64());
    CHECK(get_observation(router.port(), "/obs/workers/decode-0/snapshot")
              .ptr("/pd/bytes_imported")
              .as_u64() > 0);
    for (auto field : {"computed_prefill_tokens", "decode_rounds", "preemptions"})
        CHECK(record.at(field).as_u64() == prefill.ptr("/recent/0").at(field).as_u64() +
                                               decode.ptr("/recent/0").at(field).as_u64());
    const double transfer_ms = record.ptr("/timings_ms/pd_transfer").as_f64();
    CHECK(transfer_ms > 0);
    CHECK(get_observation(router.port(), "/obs/requests")
              .ptr("/recent/0/timings_ms/pd_transfer")
              .as_f64() == doctest::Approx(transfer_ms));
    const auto cluster = get_observation(router.port(), "/obs/snapshot");
    CHECK(cluster.ptr("/requests/total").as_u64() == 1);
    CHECK(cluster.ptr("/requests/completed").as_u64() == 1);
    for (auto field : {"active", "failed", "rejected", "cancelled", "mux_errors"})
        CHECK(cluster.ptr("/requests").at(field).as_u64() == 0);
    // Routing counts evaluations, including a possible admission probe and late binding.
    CHECK(cluster.ptr("/routing/disaggregated_pd_total").as_u64() >= 1);
    CHECK(cluster.ptr("/routing/direct_unified_total").as_u64() == 0);
    CHECK(cluster.ptr("/routing/prefill_retries_total").as_u64() == 0);
    CHECK(cluster.ptr("/routing/decode_retries_total").as_u64() == 0);
    REQUIRE(cluster.ptr("/pd_bandwidth_matrix").size() == 1);
    const auto link = cluster.ptr("/pd_bandwidth_matrix/0");
    CHECK(link.at("src_instance_id").as_string() == ep_p.instance_id);
    CHECK(link.at("dst_instance_id").as_string() == ep_d.instance_id);
    CHECK(link.at("ewma_gbps").as_f64() > 0);
    const auto metrics = scrape_metrics(router.port());
    CHECK(metrics.find("ninfer_pd_transfer_seconds_count 1\n") != metrics.npos);

    // Verify W3C traceparent reached BOTH Prefill and Decode workers, AND Prefill export lease was
    // issued and subsequently released after Decode sent TAG_IMPORTED!
    CHECK(prefill_worker.last_mux_traceparent() == tp);
    CHECK(decode_worker.last_mux_traceparent() == tp);
    CHECK(wait_until([&]() {
        const auto st = prefill_worker.pd_stats();
        return prefill_worker.export_leases_released() >= 1 && st.active_export_leases == 0;
    }));
    CHECK(decode_worker.pd_stats().imports_completed >= 1);

    // Active-Standby HA toggle
    CHECK(http_call(router.port(), "POST", "/admin/demote").status == 200);
    CHECK(http_call(router.port(), "GET", "/ready").status == 503);
    CHECK(http_call(router.port(), "POST", "/admin/promote").status == 200);
    CHECK(http_call(router.port(), "GET", "/ready").status == 200);

    // Add a low-ITL Unified worker so short request takes DirectUnified bypass!
    ScriptedCpuBackend unified_backend("Unified-fast-path!");
    serve::ServingRuntime unified_worker(
        make_serve_cfg("unified-0", 30, ninfer::ServingRole::Unified, "qwen3-pd"),
        unified_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    unified_worker.start();

    router::DiscoveredEndpoint ep_u;
    ep_u.instance_id = "unified-0";
    ep_u.host        = "127.0.0.1";
    ep_u.port        = unified_worker.port();
    ep_u.role        = ninfer::ServingRole::Unified;
    ep_u.model_id    = "qwen3-pd";
    router.register_worker(ep_u, healthy_tel);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    const auto ur = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen3-pd","messages":[{"role":"user","content":"Hi"}],"max_tokens":32})");
    REQUIRE(ur.status == 200);
    CHECK(ur.body.find("Unified-fast-path!") != std::string::npos);

    router.stop();
    unified_worker.stop();
    decode_worker.stop();
    prefill_worker.stop();
}

TEST_CASE("E2E Fault Injection: Mid-stream Cancel (TAG_CANCEL keeps Mux alive), Worker Crash (502 + DisconnectPeer), Upstream Timeout (504)") {
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-fault";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    // Subtest A: Mid-stream client cancel sends TAG_CANCEL without tearing down Mux TCP connection.
    {
        ScriptedCpuBackend slow_decode(std::string(40, 'A'), /*step_delay_ms=*/8);
        serve::ServingRuntime worker(
            make_serve_cfg("u-cancel", 40, ninfer::ServingRole::Unified, "qwen3-fault"),
            slow_decode, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        worker.start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = "qwen3-fault";
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        rcfg.upstream_timeout_ms      = 3000;

        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();

        router::DiscoveredEndpoint ep;
        ep.instance_id = "u-cancel";
        ep.host        = "127.0.0.1";
        ep.port        = worker.port();
        ep.role        = ninfer::ServingRole::Unified;
        ep.model_id    = "qwen3-fault";
        router::ReplicaTelemetry tel;
        tel.healthy            = true;
        tel.device_avail_bytes = 256ULL * 1024 * 1024;
        tel.decode_step_ms     = 5.0;
        router.register_worker(ep, tel);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        // Open streaming request and abruptly close socket after first chunk.
        const int fd          = connect_tcp(router.port());
        const std::string bdy = R"({"model":"qwen3-fault","stream":true,"messages":[{"role":"user","content":"Cancel me"}],"max_tokens":40})";
        std::string req       = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                          std::to_string(bdy.size()) + "\r\n\r\n" + bdy;
        write_all(fd, req);
        char first_buf[256];
        ssize_t got = 0;
        do {
            got = ::recv(fd, first_buf, sizeof(first_buf), 0);
        } while (got < 0 && errno == EINTR);
        CHECK(got > 0);
        ::close(fd); // Abrupt client disconnect!

        std::this_thread::sleep_for(std::chrono::milliseconds(60));

        // Immediately send another request over the SAME Mux session — must succeed with 200!
        const auto next_r = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen3-fault","messages":[{"role":"user","content":"Still alive?"}],"max_tokens":3})");
        CHECK(next_r.status == 200);
        CHECK(next_r.body.find("AAA") != std::string::npos);

        router.stop();
        worker.stop();
    }

    // Subtest B: P crash returns 502 and invalidates the surviving D worker's cached links.
    {
        ScriptedCpuBackend stalled_prefill("P", 0, /*stall_forever=*/true);
        ScriptedCpuBackend decode_be("D");

        auto prefill_worker = std::make_unique<serve::ServingRuntime>(
            make_serve_cfg("p-crash", 50, ninfer::ServingRole::PrefillOnly, "qwen3-fault"),
            stalled_prefill, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        serve::ServingRuntime decode_worker(
            make_serve_cfg("d-survive", 51, ninfer::ServingRole::DecodeOnly, "qwen3-fault"),
            decode_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        prefill_worker->start();
        decode_worker.start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = "qwen3-fault";
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        rcfg.upstream_timeout_ms      = 3000;

        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();

        router::ReplicaTelemetry tel;
        tel.healthy            = true;
        tel.device_avail_bytes = 256ULL * 1024 * 1024;
        tel.decode_step_ms     = 5.0;

        router::DiscoveredEndpoint ep_p;
        ep_p.instance_id       = "p-crash";
        ep_p.incarnation_epoch = 3;
        ep_p.host              = "127.0.0.1";
        ep_p.port              = prefill_worker->port();
        ep_p.role              = ninfer::ServingRole::PrefillOnly;
        ep_p.model_id          = "qwen3-fault";

        router::DiscoveredEndpoint ep_d;
        ep_d.instance_id       = "d-survive";
        ep_d.incarnation_epoch = 1;
        ep_d.host              = "127.0.0.1";
        ep_d.port              = decode_worker.port();
        ep_d.role              = ninfer::ServingRole::DecodeOnly;
        ep_d.model_id          = "qwen3-fault";

        router.register_worker(ep_p, tel);
        router.register_worker(ep_d, tel);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        // Kill Prefill worker mid-flight while request is waiting on it.
        RawHttpResp crash_resp;
        std::thread client_thr([&]() {
            crash_resp = http_call(
                router.port(), "POST", "/v1/chat/completions",
                R"({"model":"qwen3-fault","messages":[{"role":"user","content":"Crash prefill mid-flight"}],"max_tokens":8})");
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        prefill_worker->stop();
        prefill_worker.reset();
        client_thr.join();

        CHECK(crash_resp.status == 502);
        CHECK(wait_until([&]() { return decode_worker.disconnect_notifications_received() >= 1; }));
        CHECK(!router.replica_router().slot_of("p-crash").has_value());

        router.stop();
        decode_worker.stop();
    }

    // Subtest C: Stalled upstream worker exceeds upstream_timeout_ms -> 504 Gateway Timeout (distinct from 502).
    {
        ScriptedCpuBackend stalled_backend("Never", 0, /*stall_forever=*/true);
        serve::ServingRuntime worker(
            make_serve_cfg("u-timeout", 60, ninfer::ServingRole::Unified, "qwen3-fault"),
            stalled_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        worker.start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = "qwen3-fault";
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        rcfg.upstream_timeout_ms      = 150;

        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();

        router::DiscoveredEndpoint ep;
        ep.instance_id = "u-timeout";
        ep.host        = "127.0.0.1";
        ep.port        = worker.port();
        ep.role        = ninfer::ServingRole::Unified;
        ep.model_id    = "qwen3-fault";
        router::ReplicaTelemetry tel;
        tel.healthy            = true;
        tel.device_avail_bytes = 256ULL * 1024 * 1024;
        tel.decode_step_ms     = 5.0;
        router.register_worker(ep, tel);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        const auto to_r = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen3-fault","messages":[{"role":"user","content":"Timeout test"}],"max_tokens":8})");
        CHECK(to_r.status == 504);

        router.stop();
        worker.stop();
    }
}


namespace {

// Deterministic backend that extracts a unique request tag "[TAG=xxx]" from the prompt tokens and
// echoes "ECHO:xxx" one byte per step, proving zero cross-stream corruption across MuxPool!
class PromptEchoCpuBackend final : public model::ExecutionBackend {
public:
    explicit PromptEchoCpuBackend(std::uint32_t step_delay_ms = 0)
        : step_delay_ms_(step_delay_ms) {}

    void submit_envelope(const model::CollectiveEnvelope& env) override {
        std::lock_guard lk(mu_);
        pending_.push_back(env);
    }

    std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
        if (step_delay_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(step_delay_ms_));
        }
        std::vector<model::CollectiveEnvelope> batch;
        {
            std::lock_guard lk(mu_);
            batch.swap(pending_);
        }
        std::vector<model::StepOutcome> out;
        for (const auto& env : batch) {
            for (const auto& cmd : env.replica_commands) {
                model::StepOutcome so;
                so.step_id                        = cmd.step_id;
                so.flight_slot                    = cmd.flight_slot;
                so.replica_id                     = cmd.replica_id;
                so.completed_ns                   = now_ns;
                so.completed_epochs.compute_epoch = cmd.step_id;
                for (const auto& w : cmd.work) {
                    if (w.kind == model::SequenceWorkKind::Prefill) {
                        std::string prompt;
                        prompt.reserve(w.input_tokens.size());
                        for (TokenId t : w.input_tokens) {
                            if (t >= 0 && t < 256) prompt.push_back(static_cast<char>(t));
                        }
                        const auto p0 = prompt.find("[TAG=");
                        const auto p1 = p0 != std::string::npos ? prompt.find(']', p0) : std::string::npos;
                        if (p0 != std::string::npos && p1 != std::string::npos) {
                            replies_[w.request_id] = "ECHO:" + prompt.substr(p0 + 5, p1 - (p0 + 5));
                        } else {
                            replies_[w.request_id] = "ECHO:default";
                        }
                        cursors_[w.request_id] = 0;
                    }
                    if (cmd.mode == model::StepMode::Decode) {
                        model::SequenceStepOutput o;
                        o.request_id = w.request_id;
                        o.seq_id     = w.seq_id;
                        const std::string& rep = replies_[w.request_id];
                        std::size_t& pos       = cursors_[w.request_id];
                        if (pos < rep.size()) {
                            o.generated_tokens.push_back(
                                static_cast<TokenId>(static_cast<unsigned char>(rep[pos++])));
                        } else {
                            o.generated_tokens.push_back(256);
                            o.hit_eos = true;
                        }
                        so.outputs.push_back(std::move(o));
                    }
                }
                out.push_back(std::move(so));
            }
        }
        return out;
    }

private:
    std::uint32_t step_delay_ms_ = 0;
    std::mutex mu_;
    std::vector<model::CollectiveEnvelope> pending_;
    std::unordered_map<model::RequestId, std::string> replies_;
    std::unordered_map<model::RequestId, std::size_t> cursors_;
};

// Generates a valid minimal ByteLevel BPE tokenizer JSON covering all 256 byte values.
std::string make_byte_bpe_tokenizer_json() {
    // Standard ByteLevel bijection for 0..255
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n               = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    auto cp_to_utf8 = [](int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };

    std::string out;
    json::Writer w(out);
    w.begin_obj();
    w.key("version");
    w.val_str("1.0");
    w.key("added_tokens");
    w.begin_arr();
    w.end_arr();
    w.key("normalizer");
    w.val_null();
    w.key("pre_tokenizer");
    w.begin_obj();
    w.key("type");
    w.val_str("Sequence");
    w.key("pretokenizers");
    w.begin_arr();
    for (const char* rx : {"\\p{N}{1,3}", "[\\p{Han}]", "\\S+"}) {
        w.begin_obj();
        w.key("type");
        w.val_str("Split");
        w.key("pattern");
        w.begin_obj();
        w.key("Regex");
        w.val_str(rx);
        w.end_obj();
        w.key("behavior");
        w.val_str("Isolated");
        w.key("invert");
        w.val_bool(false);
        w.end_obj();
    }
    w.begin_obj();
    w.key("type");
    w.val_str("ByteLevel");
    w.key("add_prefix_space");
    w.val_bool(false);
    w.key("use_regex");
    w.val_bool(false);
    w.end_obj();
    w.end_arr();
    w.end_obj();
    w.key("decoder");
    w.begin_obj();
    w.key("type");
    w.val_str("ByteLevel");
    w.end_obj();
    w.key("model");
    w.begin_obj();
    w.key("type");
    w.val_str("BPE");
    w.key("vocab");
    w.begin_obj();
    for (std::size_t i = 0; i < bs.size(); ++i) {
        const std::string sym = cp_to_utf8(cs[i]);
        w.key(sym);
        w.val_i64(bs[i]);
    }
    w.key("<|im_end|>");
    w.val_i64(256);
    w.end_obj();
    w.key("merges");
    w.begin_arr();
    w.end_arr();
    w.end_obj();
    w.end_obj();
    return out;
}

} // namespace

TEST_CASE("E2E Stress: 16 concurrent streams (frontend_threads=2), 4-conn MuxPool zero corruption, and slow-reader isolation") {
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-stress";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    PromptEchoCpuBackend worker_be(/*step_delay_ms=*/2);
    auto scfg             = make_serve_cfg("u-stress", 70, ninfer::ServingRole::Unified, "qwen3-stress");
    scfg.frontend_threads = 2;
    scfg.http.io_threads  = 2;
    serve::ServingRuntime worker(scfg, worker_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    worker.start();

    router::RouterServerConfig rcfg;
    rcfg.model_id                 = "qwen3-stress";
    rcfg.frontend_threads         = 2; // Strictly 2 frontend threads serving 24 concurrent streams!
    rcfg.http.bind_host           = "127.0.0.1";
    rcfg.http.port                = 0;
    rcfg.http.io_threads          = 2;
    rcfg.mux_connections_per_peer = 4; // 4 parallel Mux connections with overlapping stream_ids!
    rcfg.upstream_timeout_ms      = 8000;
    rcfg.stream_write_timeout_ms  = 2000;

    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router.start();

    router::DiscoveredEndpoint ep;
    ep.instance_id = "u-stress";
    ep.host        = "127.0.0.1";
    ep.port        = worker.port();
    ep.role        = ninfer::ServingRole::Unified;
    ep.model_id    = "qwen3-stress";
    router::ReplicaTelemetry tel;
    tel.healthy            = true;
    tel.device_avail_bytes = 256ULL * 1024 * 1024;
    tel.decode_step_ms     = 5.0;
    router.register_worker(ep, tel);
    REQUIRE(wait_until([&]() { return router.ready(); }));

    // 1. 24 concurrent SSE streaming requests across 4-conn MuxPool with only 2 frontend threads!
    constexpr int kConc = 24;
    std::vector<std::thread> clients;
    std::vector<std::string> contents(kConc);
    std::vector<int> statuses(kConc, 0);
    std::vector<std::uint8_t> saw_done(kConc, 0);

    for (int i = 0; i < kConc; ++i) {
        clients.emplace_back([&, i]() {
            const std::string tag = "REQ_" + std::to_string(i);
            const std::string body =
                R"({"model":"qwen3-stress","stream":true,"messages":[{"role":"user","content":"[TAG=)" +
                tag + R"(]"}],"max_tokens":32})";
            const auto r = http_call(router.port(), "POST", "/v1/chat/completions", body);
            statuses[i]  = r.status;
            if (r.status == 200) {
                const auto acc = parse_chat_sse(r.body);
                contents[i]    = acc.content;
                saw_done[i]    = acc.saw_done ? 1U : 0U;
            }
        });
    }
    for (auto& t : clients) t.join();
    for (int i = 0; i < kConc; ++i) {
        CHECK(statuses[i] == 200);
        CHECK(saw_done[i] == 1U);
        CHECK(contents[i] == "ECHO:REQ_" + std::to_string(i));
    }

    // 2. 16 concurrent SSE streaming requests directly against ServingRuntime (frontend_threads=2).
    {
        std::vector<std::thread> direct_clients;
        std::atomic<int> ok_cnt{0};
        for (int i = 0; i < 16; ++i) {
            direct_clients.emplace_back([&, i]() {
                const std::string tag = "DIR_" + std::to_string(i);
                const auto r = http_call(
                    worker.port(), "POST", "/v1/chat/completions",
                    R"({"model":"qwen3-stress","stream":true,"messages":[{"role":"user","content":"[TAG=)" +
                        tag + R"(]"}],"max_tokens":32})");
                if (r.status == 200) {
                    const auto acc = parse_chat_sse(r.body);
                    if (acc.saw_done && acc.content == "ECHO:" + tag) ok_cnt.fetch_add(1);
                }
            });
        }
        for (auto& t : direct_clients) t.join();
        CHECK(ok_cnt.load() == 16);
    }

    // 3. Slow-reader isolation: stalled TCP reader MUST NOT delay 8 concurrent fast clients!
    {
        const int slow_fd = connect_tcp(router.port());
        const int rcvbuf  = 4096;
        (void)::setsockopt(slow_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        const std::string sbdy =
            R"({"model":"qwen3-stress","stream":true,"messages":[{"role":"user","content":"[TAG=SLOW]"}],"max_tokens":32})";
        const std::string sreq =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(sbdy.size()) + "\r\n\r\n" + sbdy;
        write_all(slow_fd, sreq);
        // Deliberately DO NOT read from slow_fd while 8 fast clients complete!

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> fast_clients;
        std::atomic<int> fast_ok{0};
        for (int i = 0; i < 8; ++i) {
            fast_clients.emplace_back([&, i]() {
                const std::string tag = "FAST_" + std::to_string(i);
                const auto r = http_call(
                    router.port(), "POST", "/v1/chat/completions",
                    R"({"model":"qwen3-stress","stream":true,"messages":[{"role":"user","content":"[TAG=)" +
                        tag + R"(]"}],"max_tokens":32})");
                if (r.status == 200) {
                    const auto acc = parse_chat_sse(r.body);
                    if (acc.saw_done && acc.content == "ECHO:" + tag) fast_ok.fetch_add(1);
                }
            });
        }
        for (auto& t : fast_clients) t.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        ::close(slow_fd);
        CHECK(fast_ok.load() == 8);
        CHECK(elapsed_ms < 2500); // Fast clients never stalled behind slow reader!
    }

    router.stop();
    worker.stop();
}

TEST_CASE("E2E: Real ByteLevel BPE UTF-8 CJK/emoji streaming, HTTP 400/500, real PeerId DisconnectPeer quarantine, PrefixDelta cache affinity, DiscoveryProvider, and mux_wire bounds") {
    // 1. mux_wire bounds check rejects truncated/bogus 1 GiB length without OOM or UB.
    {
        std::vector<std::byte> bad(8, std::byte{0});
        // Bogus token vector length = 0x40000000 (1B elements) in an 8-byte buffer!
        bad[3] = std::byte{0x40};
        CHECK_THROWS((void)serve::decode_mux_prefill_req(bad));
        CHECK_THROWS((void)serve::decode_mux_token_chunk(bad));
        CHECK_THROWS((void)serve::decode_mux_prefix_deltas(bad));
    }

    // 2. Real ByteLevel BPE tokenizer streaming multi-byte UTF-8 CJK + emoji + invalid 400 + engine error 500!
    {
        const auto tok = std::make_shared<text::Tokenizer>(
            text::Tokenizer({make_byte_bpe_tokenizer_json(), "{}"}));
        frontend::TextFrontendConfig fcfg;
        fcfg.model_id      = "qwen-bpe";
        fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
        fcfg.tokenizer     = tok;
        fcfg.eos_token_ids = {256};

        const std::string utf8_text = "浣犲ソ涓栫晫馃殌鏋舵瀯娴嬭瘯!";
        ScriptedCpuBackend utf8_be(utf8_text);
        serve::ServingRuntime srv(
            make_serve_cfg("u-bpe", 80, ninfer::ServingRole::Unified, "qwen-bpe"), utf8_be,
            frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        srv.start();

        const auto r = http_call(
            srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-bpe","stream":true,"messages":[{"role":"user","content":"娴嬭瘯涓枃"}],"max_tokens":64})");
        REQUIRE(r.status == 200);
        const auto acc = parse_chat_sse(r.body);
        CHECK(acc.content == utf8_text);
        CHECK(acc.saw_done);

        // Invalid request (negative temperature / malformed JSON) MUST return HTTP 400!
        const auto bad_r = http_call(
            srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-bpe","temperature":-2.0,"messages":[{"role":"user","content":"x"}]})");
        CHECK(bad_r.status == 400);
        srv.stop();

        // 2a. Prompt exceeding max_context_tokens MUST return HTTP 400 (client error, never 500)!
        PromptEchoCpuBackend err_be;
        auto ecfg = make_serve_cfg("u-err", 81, ninfer::ServingRole::Unified, "qwen-err");
        ecfg.engine.model_spec.max_context_tokens = 16;
        frontend::TextFrontendConfig efcfg;
        efcfg.model_id = "qwen-err";
        efcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
        serve::ServingRuntime err_srv(ecfg, err_be, frontend::FrontendRegistry::instance().get("qwen").create(efcfg));
        err_srv.start();
        const auto models_err = http_call(err_srv.port(), "GET", "/v1/models");
        CHECK(models_err.status == 200);
        CHECK(models_err.body.find(R"("max_model_len":16)") != std::string::npos);
        const auto err_400 = http_call(
            err_srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-err","messages":[{"role":"user","content":"this prompt is definitely longer than sixteen context tokens"}],"max_tokens":8})");
        CHECK(err_400.status == 400);
        CHECK(http_call(err_srv.port(), "GET", "/health").status == 200);
        err_srv.stop();

        // 2b. True fatal backend execution error MUST return HTTP 500 and flip /health + /ready to 503!
        class FatalStepBackend final : public model::ExecutionBackend {
        public:
            void submit_envelope(const model::CollectiveEnvelope& env) override {
                for (const auto& cmd : env.replica_commands) {
                    model::StepOutcome o{};
                    o.step_id        = env.step_id;
                    o.flight_slot    = env.flight_slot;
                    o.replica_id     = cmd.replica_id;
                    o.tokens_ready   = true;
                    o.device_retired = true;
                    o.error          = "simulated fatal worker crash";
                    std::lock_guard lk(mu_);
                    out_.push_back(std::move(o));
                }
            }
            std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override {
                std::lock_guard lk(mu_);
                auto r = std::move(out_);
                out_.clear();
                return r;
            }
        private:
            std::mutex mu_;
            std::vector<model::StepOutcome> out_;
        };
        FatalStepBackend fatal_be;
        auto fcfg_srv = make_serve_cfg("u-fatal", 82, ninfer::ServingRole::Unified, "qwen-fatal");
        serve::ServingRuntime fatal_srv(fcfg_srv, fatal_be, frontend::FrontendRegistry::instance().get("qwen").create(efcfg));
        fatal_srv.start();
        const auto err_500 = http_call(
            fatal_srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-fatal","messages":[{"role":"user","content":"hi"}],"max_tokens":8})");
        CHECK(err_500.status == 500);
        CHECK(http_call(fatal_srv.port(), "GET", "/health").status == 503);
        CHECK(http_call(fatal_srv.port(), "GET", "/ready").status == 503);
        // Subsequent inference request fast-rejected with 503.
        const auto post_fatal = http_call(
            fatal_srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-fatal","messages":[{"role":"user","content":"hi"}]})");
        CHECK(post_fatal.status == 503);
        fatal_srv.stop();

        // 2c. Direct external HTTP to PrefillOnly / DecodeOnly MUST be rejected with 503 role_mismatch!
        ScriptedCpuBackend p_only_be("X");
        serve::ServingRuntime p_only_srv(
            make_serve_cfg("p-only-guard", 83, ninfer::ServingRole::PrefillOnly, "qwen-p"),
            p_only_be, frontend::FrontendRegistry::instance().get("qwen").create(efcfg));
        p_only_srv.start();
        const auto role_rej = http_call(
            p_only_srv.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen-p","messages":[{"role":"user","content":"hi"}]})");
        CHECK(role_rej.status == 503);
        CHECK(role_rej.body.find("role_mismatch") != std::string::npos);
        p_only_srv.stop();
    }

    // 3. Real PeerId DisconnectPeer -> quarantined_peers >= 1 + PrefixDelta cache affinity + DiscoveryProvider!
    {
        frontend::TextFrontendConfig fcfg;
        fcfg.model_id = "qwen3-pd-ctrl";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

        ScriptedCpuBackend p0_be("X");
        ScriptedCpuBackend p1_be("X");
        // Decode stalls on import so Prefill holds an active ExportLease for Decode's REAL PeerId when Decode crashes!
        class HoldImportSubmitter final : public engine::TransferSubmitter {
        public:
            bool submit_copies(std::uint64_t, std::span<const context::TransferCopy>) override {
                return true; // Never completes -> Decode stays in WaitingImport while Prefill holds ExportLease!
            }
            std::vector<std::uint64_t> poll_completed() override { return {}; }
            bool request_release_export_lease(context::PeerId, std::uint64_t) override { return true; }
        };
        HoldImportSubmitter hold_import;
        ScriptedCpuBackend d_be("D-ans");

        serve::ServingRuntime p0_worker(
            make_serve_cfg("p-ctrl-0", 101, ninfer::ServingRole::PrefillOnly, "qwen3-pd-ctrl"),
            p0_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        auto d_worker = std::make_unique<serve::ServingRuntime>(
            make_serve_cfg("d-ctrl-0", 202, ninfer::ServingRole::DecodeOnly, "qwen3-pd-ctrl"),
            d_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg), nullptr, &hold_import);
        p0_worker.start();
        d_worker->start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = "qwen3-pd-ctrl";
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        rcfg.upstream_timeout_ms      = 3000;

        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();

        // Attach via StaticDiscoveryProvider (verifying DiscoveryProvider seam end-to-end!).
        router::DiscoveredEndpoint ep_p0;
        ep_p0.instance_id       = "p-ctrl-0";
        ep_p0.incarnation_epoch = 1;
        ep_p0.host              = "127.0.0.1";
        ep_p0.port              = p0_worker.port();
        ep_p0.role              = ninfer::ServingRole::PrefillOnly;
        ep_p0.model_id          = "qwen3-pd-ctrl";

        router::DiscoveredEndpoint ep_d0;
        ep_d0.instance_id       = "d-ctrl-0";
        ep_d0.incarnation_epoch = 1;
        ep_d0.host              = "127.0.0.1";
        ep_d0.port              = d_worker->port();
        ep_d0.role              = ninfer::ServingRole::DecodeOnly;
        ep_d0.model_id          = "qwen3-pd-ctrl";

        auto disc = std::make_shared<router::StaticDiscoveryProvider>(
            std::vector<router::DiscoveredEndpoint>{ep_p0, ep_d0});
        router.attach_discovery(disc);
        REQUIRE(wait_until([&]() { return router.ready(); }));
        // Wait until Hello control frame completes so Router knows real numeric_instance_id=202!
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        // Send a >16-token prompt so Prefill publishes Radix blocks, pushes PrefixDelta to Router,
        // AND issues a real L3 ExportLease pinned to Decode's real PeerId {202, 1}!
        RawHttpResp pd_crash_resp;
        std::thread req_thr([&]() {
            pd_crash_resp = http_call(
                router.port(), "POST", "/v1/chat/completions",
                R"({"model":"qwen3-pd-ctrl","messages":[{"role":"user","content":"Shared long system prefix for PD cache affinity and quarantine verification across workers."}],"max_tokens":16})");
        });

        // Wait until Prefill holds an active ExportLease AND Router received PrefixDelta into its ShardedPrefixIndex!
        CHECK(wait_until([&]() { return p0_worker.pd_stats().active_export_leases >= 1; }));
        CHECK(wait_until([&]() { return router.replica_router().prefix_index().total_entries() >= 1; }));

        // Now crash Decode mid-import. Router sends DisconnectPeer{202, 1} to its exporter ->
        // Prefill quarantines real PeerId {202, 1}!
        d_worker->stop();
        d_worker.reset();
        req_thr.join();

        CHECK(pd_crash_resp.status == 502);
        CHECK(wait_until([&]() { return p0_worker.pd_stats().quarantined_peers >= 1; }));

        router.stop();
        p0_worker.stop();
    }
}

TEST_CASE("E2E: Disaggregated PD max_tokens=1 finishes directly on Prefill & worker drain rejects Mux work") {
    ScriptedCpuBackend prefill_backend("Z", 0, false, /*emit_on_prefill=*/true);
    ScriptedCpuBackend decode_backend("SHOULD-NOT-RUN");

    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-pd-edge";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    serve::ServingRuntime prefill_worker(
        make_serve_cfg("p-edge", 301, ninfer::ServingRole::PrefillOnly, "qwen3-pd-edge"),
        prefill_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    serve::ServingRuntime decode_worker(
        make_serve_cfg("d-edge", 302, ninfer::ServingRole::DecodeOnly, "qwen3-pd-edge"),
        decode_backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    prefill_worker.start();
    decode_worker.start();

    router::RouterServerConfig rcfg;
    rcfg.model_id                 = "qwen3-pd-edge";
    rcfg.http.bind_host           = "127.0.0.1";
    rcfg.http.port                = 0;
    rcfg.http.io_threads          = 1;
    rcfg.mux_connections_per_peer = 1;
    rcfg.upstream_timeout_ms      = 3000;

    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router.start();

    router::ReplicaTelemetry tel;
    tel.healthy            = true;
    tel.device_avail_bytes = 256ULL * 1024 * 1024;
    router.register_worker(
        router::DiscoveredEndpoint{"p-edge", 1, "127.0.0.1", prefill_worker.port(),
                                   ninfer::ServingRole::PrefillOnly, "qwen3-pd-edge", {}, {}, 0, ""},
        tel);
    router.register_worker(
        router::DiscoveredEndpoint{"d-edge", 1, "127.0.0.1", decode_worker.port(),
                                   ninfer::ServingRole::DecodeOnly, "qwen3-pd-edge", {}, {}, 0, ""},
        tel);
    REQUIRE(wait_until([&]() { return router.ready(); }));

    // max_tokens=1 finishes right on Prefill's first token with exact completion_tokens == 1!
    const auto r1 = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen3-pd-edge","stream":false,"messages":[{"role":"user","content":"Say Z"}],"max_tokens":1})");
    REQUIRE(r1.status == 200);
    CHECK(r1.body.find("\"content\":\"Z\"") != std::string::npos);
    CHECK(r1.body.find("\"completion_tokens\":1") != std::string::npos);
    CHECK(r1.body.find("\"finish_reason\":\"length\"") != std::string::npos);

    const auto stopped = http_call(
        router.port(), "POST", "/v1/messages",
        R"({"model":"alias","messages":[{"role":"user","content":"stop immediately"}],"max_tokens":8,"stop_sequences":["Z"]})");
    INFO(stopped.body);
    REQUIRE(stopped.status == 200);
    CHECK(stopped.body.find(R"("stop_reason":"stop_sequence")") != std::string::npos);
    CHECK(stopped.body.find(R"("stop_sequence":"Z")") != std::string::npos);
    CHECK(decode_worker.pd_stats().imports_started == 0);

    // Worker begin_drain() drains cleanly when idle!
    prefill_worker.begin_drain();
    CHECK(prefill_worker.wait_drained(std::chrono::milliseconds(500)));

    router.stop();
    decode_worker.stop();
    prefill_worker.stop();
}

TEST_CASE("E2E Stage 2: multimodal_hook defers tokenization and usage.prompt_tokens reflects expanded tokens") {
    ScriptedCpuBackend backend("ok");
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id                          = "qwen3-mm";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
    auto scfg = make_serve_cfg("u-mm", 91, ninfer::ServingRole::Unified, "qwen3-mm");
    bool saw_deferred = false;
    scfg.multimodal_hook = [&](const protocol::CanonicalRequest&,
                               frontend::PreparedPrompt& prepared,
                               engine::RequestSpec&) {
        saw_deferred = !prepared.tokenized && prepared.token_ids.empty();
        // Simulate single-pass expansion producing 123 tokens (much larger than unexpanded prompt).
        prepared.token_ids.assign(123, static_cast<TokenId>('A'));
        prepared.tokenized = true;
    };
    serve::ServingRuntime server(scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    server.start();
    const auto r = http_call(
        server.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen3-mm","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///x.png"}},{"type":"text","text":"desc"}]}]})");
    CHECK(r.status == 200);
    CHECK(saw_deferred);
    const auto count = http_call(
        server.port(), "POST", "/v1/responses/input_tokens",
        R"({"model":"qwen3-mm","input":[{"role":"user","content":[{"type":"input_image","image_url":"unused"}]}]})");
    REQUIRE(count.status == 200);
    CHECK(json::Doc::parse(count.body).root().at("input_tokens").as_u64() == 123);
    CHECK(r.body.find(R"("prompt_tokens":123)") != std::string::npos);
    server.stop();
}

TEST_CASE("Video expansion and history anchors agree for direct, routed and split requests") {
    const auto body = R"({"model":"video","preserve_thinking":false,"max_tokens":4,"messages":[
        {"role":"system","content":"Instructions"},
        {"role":"user","content":[{"type":"video_url","video_url":"video.mp4"}]},
        {"role":"assistant","reasoning_content":"old reasoning","content":"answer"},
        {"role":"user","content":"continue"}]})";
    const auto count_body = R"({"model":"video","input":[{"role":"user",
        "content":[{"type":"input_video","video_url":"video.mp4"}]}]})";
    frontend::TextFrontendConfig cfg;
    cfg.model_id        = "video";
    const auto expected = frontend::FrontendRegistry::instance().get("qwen").create(cfg)->prepare_prompt(
        protocol::parse_openai_chat_request(body), {.defer_multimodal_tokenization = true});
    REQUIRE(expected.semantic_boundary_roles ==
            std::vector<std::string>{"system", "user", "assistant", "user"});
    REQUIRE(expected.rewrite_recovery_boundary_index == 1);
    enum class Route { Direct, Unified, Split };
    for (auto route : {Route::Direct, Route::Unified, Route::Split}) {
        CAPTURE(static_cast<int>(route));
        for (bool enabled : {false, true}) {
            CAPTURE(enabled);
            const auto role =
                route == Route::Split ? ServingRole::PrefillOnly : ServingRole::Unified;
            auto scfg = make_serve_cfg("p", 181, role, cfg.model_id);
            context::ContextSchema schema;
            schema.model_id     = "video";
            schema.paged_tracks = {
                {"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 65536}};
            schema.state_image = context::StateImageSpec{
                "state", context::StatePersistence::Durable, 0, 256, {}, 65536};
            scfg.engine.model_spec.context_schema = context::compile_schema(schema);
            std::atomic<bool> received{false};
            if (enabled) {
                scfg.multimodal_hook = [&](const auto&, frontend::PreparedPrompt& pp,
                                           engine::RequestSpec& spec) {
                    received.store(
                        pp.semantic_byte_boundaries == expected.semantic_byte_boundaries &&
                        pp.semantic_boundary_roles == expected.semantic_boundary_roles &&
                        pp.rewrite_recovery_boundary_index ==
                            expected.rewrite_recovery_boundary_index &&
                        pp.media_refs.size() == 1 && pp.media_refs.front().kind == "video");
                    pp.token_ids.assign(159, 'v');
                    pp.mm_tags             = {{2, {111, 222}}};
                    pp.semantic_boundaries = {{33, "system", true},
                                              {101, "user", false},
                                              {124, "assistant", false},
                                              {150, "user", false}};
                    spec.mrope             = {-21, -21, -21, true};
                };
            }
            ScriptedCpuBackend backend("ok"), decode_backend("ok");
            serve::ServingRuntime worker(scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
            worker.start();
            auto port = worker.port();
            std::unique_ptr<serve::ServingRuntime> decoder;
            router::RouterServerConfig rcfg;
            rcfg.model_id                 = cfg.model_id;
            rcfg.http.bind_host           = "127.0.0.1";
            rcfg.http.io_threads          = 1;
            rcfg.http.port                = 0;
            rcfg.mux_connections_per_peer = 1;
            router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
            if (route != Route::Direct) {
                router.start();
                router::ReplicaTelemetry tel;
                tel.healthy            = true;
                tel.device_avail_bytes = 256ULL * 1024 * 1024;
                router.register_worker(
                    {"p", 1, "127.0.0.1", port, role, cfg.model_id, {}, {}, 0, ""}, tel);
                if (route == Route::Split) {
                    auto dcfg = make_serve_cfg("d", 182, ServingRole::DecodeOnly, cfg.model_id);
                    dcfg.engine.model_spec.context_schema = scfg.engine.model_spec.context_schema;
                    decoder                               = std::make_unique<serve::ServingRuntime>(
                        dcfg, decode_backend, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
                    decoder->start();
                    router.register_worker({"d",
                                            1,
                                            "127.0.0.1",
                                            decoder->port(),
                                            ServingRole::DecodeOnly,
                                            cfg.model_id,
                                            {},
                                            {},
                                            0,
                                            ""},
                                           tel);
                }
                REQUIRE(wait_until([&] { return router.ready(); }));
                port = router.port();
            }
            const auto response = http_call(port, "POST", "/v1/chat/completions", body);
            INFO(response.body);
            if (!enabled) {
                CHECK(response.status == 400);
                CHECK(response.body.find("media") != std::string::npos);
                const auto count =
                    http_call(port, "POST", "/v1/responses/input_tokens", count_body);
                CHECK(count.status == 400);
                CHECK(count.body.find("media") != std::string::npos);
                CHECK(backend.prefill_ends().empty());
            } else {
                REQUIRE(response.status == 200);
                CHECK(received.load());
                CHECK(json::Doc::parse(response.body).ptr("/usage/prompt_tokens").as_u64() == 159);
                // Durable-state checkpoints must end at the complete 16-token
                // blocks before the system and pre-rewrite user boundaries.
                CHECK(backend.prefill_ends() == std::vector<std::uint32_t>{32, 96, 159});
                if (decoder) {
                    CHECK(decoder->pd_stats().imports_completed == 1);
                    // Observe the actual prefill worker's exported manifest on a new stream.
                    net::MuxClient client;
                    auto session      = client.connect("127.0.0.1", worker.port());
                    auto pending      = std::make_shared<std::promise<net::MuxFrame>>();
                    auto result       = pending->get_future();
                    const auto stream = session->allocate_stream_id();
                    session->set_callbacks(
                        [pending, stream](net::MuxFrame frame) {
                            if (frame.header.stream_id == stream &&
                                (frame.header.flags & net::kMuxFlagEndStream))
                                pending->set_value(std::move(frame));
                        },
                        [](std::string) {});
                    session->start();
                    serve::MuxPrefillRequest request;
                    request.media_refs               = expected.media_refs;
                    request.rendered_prompt          = expected.rendered_prompt;
                    request.semantic_byte_boundaries = expected.semantic_byte_boundaries;
                    request.semantic_boundary_roles  = expected.semantic_boundary_roles;
                    request.rewrite_recovery_boundary_index =
                        expected.rewrite_recovery_boundary_index;
                    REQUIRE(session->send_frame(stream, net::MuxTag::PrefillRequest,
                                                serve::encode_mux_prefill_req(request)));
                    REQUIRE(result.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
                    const auto frame = result.get();
                    REQUIRE(frame.header.tag == net::MuxTag::PrefillManifest);
                    const auto manifest = serve::decode_mux_prefill_manifest(frame.payload);
                    REQUIRE(manifest.semantic_boundaries.size() == 4);
                    CHECK(manifest.semantic_boundaries[0].is_system_or_tools_end);
                    CHECK(manifest.semantic_boundaries[0].token_offset == 33);
                    CHECK(manifest.semantic_boundaries[1].token_offset == 101);
                    CHECK(manifest.semantic_boundaries[2].token_offset == 124);
                    CHECK(manifest.semantic_boundaries[3].token_offset == 150);
                    CHECK(manifest.rewrite_recovery_frontier == 101);
                    CHECK(manifest.expanded_prompt_tokens.size() == 159);
                    CHECK(manifest.mm_tags == std::vector<context::MultimodalTag>{{2, {111, 222}}});
                    CHECK(manifest.mrope.t_delta == -21);
                    session->close();
                }
            }
            if (route != Route::Direct) router.stop();
            if (decoder) decoder->stop();
            worker.stop();
        }
    }
}

TEST_CASE("Mux prefill and decode preserve 64-bit segment boundaries and media placeholders") {
    const auto round_trip = [](auto request, auto encode, auto decode) {
        for (const auto replica : {std::optional<std::uint32_t>{}, std::optional{7U}}) {
            request.target_replica_id         = replica;
            request.rewrite_recovery_frontier = 4;
            request.semantic_byte_boundaries        = {15, 1ULL << 33};
            request.media_placeholders              = {{1ULL << 33, (1ULL << 33) + 13, 1ULL << 32, true}};
            request.semantic_boundary_roles         = {"system", "user"};
            request.rewrite_recovery_boundary_index = 1;
            for (const auto& cuts : {std::vector<std::uint64_t>{}, {1, 8, 1ULL << 33}}) {
                request.thinking_budget        = 7U;
                request.reasoning_close_tokens = {4, 8, 19};
                request.segment_boundaries = cuts;
                auto tc                    = std::make_shared<frontend::ToolCallOutputContract>();
                tc->required               = true;
                tc->parallel               = false;
                tc->constrained            = true;
                frontend::ToolCallOutputContract::Tool tool;
                tool.declaration_index = 2;
                tool.name              = "lookup";
                tool.description       = "Look up key";
                tool.schema_json       = R"({"type":"object"})";
                tool.strict            = true;
                tool.parameters.push_back(frontend::ToolCallOutputContract::Parameter{
                    "q",
                    text::SchemaTypes{static_cast<std::uint8_t>(text::SchemaType::String)}});
                tc->tools.push_back(std::move(tool));
                request.tool_contract = std::move(tc);
                auto wire             = encode(request);
                const auto result     = decode(wire);
                CHECK(result.thinking_budget == request.thinking_budget);
                CHECK(result.reasoning_close_tokens == request.reasoning_close_tokens);
                CHECK(result.segment_boundaries == cuts);
                REQUIRE(result.media_placeholders.size() == 1);
                const auto& pad = result.media_placeholders.front();
                CHECK(pad.byte_begin == 1ULL << 33);
                CHECK(pad.byte_end == (1ULL << 33) + 13);
                CHECK(pad.media_index == 1ULL << 32);
                CHECK(pad.is_video);
                CHECK(result.semantic_byte_boundaries == request.semantic_byte_boundaries);
                CHECK(result.semantic_boundary_roles == request.semantic_boundary_roles);
                CHECK(result.rewrite_recovery_boundary_index == 1);
                REQUIRE(result.tool_contract != nullptr);
                CHECK(result.tool_contract->required == true);
                CHECK(result.tool_contract->parallel == false);
                CHECK(result.tool_contract->constrained == true);
                REQUIRE(result.tool_contract->tools.size() == 1);
                CHECK(result.tool_contract->tools[0].name == "lookup");
                CHECK(result.tool_contract->tools[0].strict == true);
                REQUIRE(result.tool_contract->tools[0].parameters.size() == 1);
                CHECK(result.tool_contract->tools[0].parameters[0].name == "q");
                CHECK(result.tool_contract->tools[0].parameters[0].types.bits ==
                      static_cast<std::uint8_t>(text::SchemaType::String));
                CHECK(result.target_replica_id == replica);
                CHECK(result.rewrite_recovery_frontier == request.rewrite_recovery_frontier);
                if (!cuts.empty()) {
                    wire.pop_back();
                    CHECK_THROWS((void)decode(wire));
                }
            }
        }
    };
    round_trip(serve::MuxPrefillRequest{}, serve::encode_mux_prefill_req,
               serve::decode_mux_prefill_req);
    round_trip(serve::MuxDecodeRequest{}, serve::encode_mux_decode_req,
               serve::decode_mux_decode_req);
}

TEST_CASE("Qwen4 MuxHello bootstrap forwards prompt cuts to unified and prefill media hooks") {
    auto asset = json::MutDoc::parse(make_byte_bpe_tokenizer_json());
    asset.obj_remove(asset.ptr("/model/vocab"), "<|im_end|>");
    auto config =
        json::MutDoc::parse(R"({"tokenizer_class":"Qwen4Tokenizer","added_tokens_decoder":{}})");
    auto added = config.root().at("added_tokens_decoder");
    for (auto marker :
         {"<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
        auto token = config.obj();
        config.obj_put(token, "content", config.str(marker));
        config.obj_put(token, "special", config.boolean(true));
        for (auto flag : {"single_word", "lstrip", "rstrip", "normalized"})
            config.obj_put(token, flag, config.boolean(false));
        config.obj_put(added, std::to_string(256 + added.size()), token);
    }
    const auto tokenizer_json = asset.dump();
    frontend::TextFrontendConfig cfg;
    cfg.model_id              = "qwen4-mm";
    cfg.tokenizer_config_json = config.dump();
    cfg.tokenizer             = std::make_shared<text::Tokenizer>(text::TokenizerResources{
        tokenizer_json, cfg.tokenizer_config_json,
        frontend::FrontendRegistry::instance().get("qwen").visible_added_tokens(cfg.tokenizer_config_json)});
    const std::string request = R"({
        "model":"qwen4-mm","max_tokens":1,"reasoning_effort":"none",
        "messages":[{"role":"user","content":[{"type":"text","text":"before <|im_end|>"},
            {"type":"image_url","image_url":"unused"},{"type":"text","text":"after"}]}]})";
    const auto expected       = frontend::FrontendRegistry::instance().get("qwen").create(cfg)->prepare_prompt(
        protocol::parse_openai_chat_request(request));
    REQUIRE_FALSE(expected.segment_boundaries.empty());
    for (bool split : {false, true}) {
        CAPTURE(split);
        const auto role                   = split ? ServingRole::PrefillOnly : ServingRole::Unified;
        auto scfg                         = make_serve_cfg("mm", 401, role, cfg.model_id);
        scfg.engine.model_spec.vocab_size = 262;
        scfg.frontend_bootstrap           = {tokenizer_json, cfg.tokenizer_config_json, {}, {256}};
        std::atomic<bool> received{false};
        scfg.multimodal_hook = [&](const protocol::CanonicalRequest&, frontend::PreparedPrompt& pp,
                                   engine::RequestSpec&) {
            received.store(pp.rendered_prompt == expected.rendered_prompt &&
                           pp.segment_boundaries == expected.segment_boundaries &&
                           pp.token_ids == expected.token_ids && pp.media_placeholders.size() == 1);
            pp.token_ids.assign(128, 'A');
            pp.mm_tags.clear();
        };
        ScriptedCpuBackend worker_backend("Z", 0, false, split);
        serve::ServingRuntime worker(scfg, worker_backend, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
        worker.start();
        ScriptedCpuBackend decode_backend("unused");
        std::unique_ptr<serve::ServingRuntime> decoder;
        router::RouterServerConfig rcfg;
        rcfg.model_id                   = cfg.model_id;
        rcfg.http.bind_host             = "127.0.0.1";
        rcfg.http.port                  = 0;
        rcfg.http.io_threads            = 1;
        rcfg.mux_connections_per_peer   = 1;
        rcfg.require_frontend_bootstrap = true;
        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create({}));
        router.start();
        router::ReplicaTelemetry healthy;
        healthy.healthy            = true;
        healthy.device_avail_bytes = 256ULL * 1024 * 1024;
        if (split) {
            auto dcfg = make_serve_cfg("d-mm", 402, ServingRole::DecodeOnly, cfg.model_id);
            dcfg.engine.model_spec.vocab_size = 262;
            dcfg.frontend_bootstrap           = scfg.frontend_bootstrap;
            decoder                           = std::make_unique<serve::ServingRuntime>(
                dcfg, decode_backend, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
            decoder->start();
            router.register_worker({"d-mm",
                                    1,
                                    "127.0.0.1",
                                    decoder->port(),
                                    ServingRole::DecodeOnly,
                                    cfg.model_id,
                                    {},
                                    {},
                                    0,
                                    ""},
                                   healthy);
        }
        router.register_worker(
            {"mm", 1, "127.0.0.1", worker.port(), role, cfg.model_id, {}, {}, 0, ""}, healthy);
        REQUIRE(wait_until([&] { return router.ready(); }));
        const auto response = http_call(router.port(), "POST", "/v1/chat/completions", request);
        CHECK(response.status == 200);
        CHECK(received.load());
        received.store(false);
        const auto count = http_call(
            router.port(), "POST", "/v1/responses/input_tokens",
            R"({"model":"qwen4-mm","reasoning_effort":"none","input":[{"role":"user","content":[
                {"type":"input_text","text":"before <|im_end|>"},{"type":"input_image","image_url":"unused"},
                {"type":"input_text","text":"after"}]}]})");
        CHECK(received.load());
        REQUIRE(count.status == 200);
        CHECK(json::Doc::parse(count.body).root().at("input_tokens").as_u64() == 128);
        CHECK(response.body.find(R"("content":"Z")") != std::string::npos);
        router.stop();
        if (decoder) decoder->stop();
        worker.stop();
    }
}

TEST_CASE("MuxTokenChunk and Router forward OpenAI logprobs in Unified and PD modes") {
    // 1. Wire contract round-trip for MuxTokenChunk::token_logprobs.
    {
        serve::MuxTokenChunk empty_tc{};
        empty_tc.tokens.push_back(65);
        const auto wire_empty = serve::encode_mux_token_chunk(empty_tc);
        const auto dec_empty  = serve::decode_mux_token_chunk(wire_empty);
        REQUIRE(dec_empty.tokens.size() == 1);
        CHECK(dec_empty.tokens[0] == 65);
        CHECK(dec_empty.token_logprobs.empty());

        serve::MuxTokenChunk tc{};
        tc.tokens.push_back(65);
        tc.tokens.push_back(66);
        tc.token_logprobs.push_back(model::TokenLogprob{65, -0.25f, {{65, -0.25f}, {67, -1.5f}}});
        tc.token_logprobs.push_back(model::TokenLogprob{66, -0.5f, {{66, -0.5f}}});
        auto wire      = serve::encode_mux_token_chunk(tc);
        const auto dec = serve::decode_mux_token_chunk(wire);
        REQUIRE(dec.tokens.size() == 2);
        REQUIRE(dec.token_logprobs.size() == 2);
        CHECK(dec.token_logprobs[0].token_id == 65);
        CHECK(dec.token_logprobs[0].logprob == doctest::Approx(-0.25f));
        REQUIRE(dec.token_logprobs[0].top_logprobs.size() == 2);
        CHECK(dec.token_logprobs[0].top_logprobs[1].first == 67);
        CHECK(dec.token_logprobs[1].token_id == 66);
        wire.pop_back();
        CHECK_THROWS((void)serve::decode_mux_token_chunk(wire));
    }

    // 2. End-to-end Router forwarding across Unified and Disaggregated PD (stream & non-stream).
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id                          = "qwen4-lp";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    router::ReplicaTelemetry healthy;
    healthy.healthy            = true;
    healthy.device_avail_bytes = 256ULL * 1024 * 1024;

    // 2a. Unified worker behind Router
    {
        ScriptedCpuBackend unified_be("AB");
        serve::ServingRuntime worker(
            make_serve_cfg("u-lp", 501, ServingRole::Unified, fcfg.model_id), unified_be,
            frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        worker.start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = fcfg.model_id;
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();
        router.register_worker(
            {"u-lp", 1, "127.0.0.1", worker.port(), ServingRole::Unified, fcfg.model_id, {}, {}, 0, ""},
            healthy);
        REQUIRE(wait_until([&]() { return router.ready(); }));

        const auto ns = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen4-lp","stream":false,"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"hi"}],"max_tokens":8})");
        REQUIRE(ns.status == 200);
        const auto ns_doc = json::Doc::parse(ns.body);
        const auto lp_arr = ns_doc.ptr("/choices/0/logprobs/content");
        REQUIRE(lp_arr.is_array());
        REQUIRE(lp_arr.size() == 2);
        CHECK(lp_arr.at(0).at("token").as_string() == "A");
        CHECK(lp_arr.at(0).at("logprob").as_f64() == doctest::Approx(-0.125));
        CHECK(lp_arr.at(0).at("top_logprobs").size() == 2);
        CHECK(lp_arr.at(1).at("token").as_string() == "B");

        const auto st = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen4-lp","stream":true,"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"hi"}],"max_tokens":8})");
        REQUIRE(st.status == 200);
        CHECK(st.body.find(R"("logprobs":{"content":[{"token":"A")") != std::string::npos);
        CHECK(st.body.find(R"("token":"B")") != std::string::npos);

        router.stop();
        worker.stop();
    }

    // 2b. Disaggregated PD (Prefill first_token_logprob + Decode TokenChunk logprobs + max_tokens=1)
    {
        ScriptedCpuBackend prefill_be("P", 0, false, /*emit_on_prefill=*/true);
        ScriptedCpuBackend decode_be("DQ");
        serve::ServingRuntime prefill_w(
            make_serve_cfg("p-lp", 502, ServingRole::PrefillOnly, fcfg.model_id), prefill_be,
            frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        serve::ServingRuntime decode_w(
            make_serve_cfg("d-lp", 503, ServingRole::DecodeOnly, fcfg.model_id), decode_be,
            frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        prefill_w.start();
        decode_w.start();

        router::RouterServerConfig rcfg;
        rcfg.model_id                 = fcfg.model_id;
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        router.start();
        router.register_worker(
            {"p-lp", 1, "127.0.0.1", prefill_w.port(), ServingRole::PrefillOnly, fcfg.model_id, {}, {}, 0, ""},
            healthy);
        router.register_worker(
            {"d-lp", 1, "127.0.0.1", decode_w.port(), ServingRole::DecodeOnly, fcfg.model_id, {}, {}, 0, ""},
            healthy);
        REQUIRE(wait_until([&]() { return router.ready(); }));

        // Multi-token PD non-streaming: token 0 ("P") from PrefillManifest + tokens 1..2 ("D","Q") from Decode.
        const auto pd_ns = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen4-lp","stream":false,"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"pd"}],"max_tokens":8})");
        REQUIRE(pd_ns.status == 200);
        const auto pd_doc = json::Doc::parse(pd_ns.body);
        CHECK(pd_doc.ptr("/choices/0/message/content").as_string() == "PDQ");
        CHECK(pd_doc.ptr("/usage/completion_tokens").as_u64() == 3);
        const auto pd_lp = pd_doc.ptr("/choices/0/logprobs/content");
        REQUIRE(pd_lp.is_array());
        REQUIRE(pd_lp.size() == 3);
        CHECK(pd_lp.at(0).at("token").as_string() == "P");
        CHECK(pd_lp.at(1).at("token").as_string() == "D");
        CHECK(pd_lp.at(2).at("token").as_string() == "Q");
        CHECK(pd_lp.at(0).at("top_logprobs").size() == 2);

        // Multi-token PD streaming.
        const auto pd_st = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen4-lp","stream":true,"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"pd-s"}],"max_tokens":8})");
        REQUIRE(pd_st.status == 200);
        CHECK(pd_st.body.find(R"("logprobs":{"content":[{"token":"P")") != std::string::npos);
        CHECK(pd_st.body.find(R"("token":"D")") != std::string::npos);
        CHECK(pd_st.body.find(R"("token":"Q")") != std::string::npos);

        // PD max_tokens=1 finishes directly on Prefill and still emits first_token_logprob!
        const auto pd_one = http_call(
            router.port(), "POST", "/v1/chat/completions",
            R"({"model":"qwen4-lp","stream":false,"logprobs":true,"top_logprobs":1,"messages":[{"role":"user","content":"one"}],"max_tokens":1})");
        REQUIRE(pd_one.status == 200);
        const auto one_doc = json::Doc::parse(pd_one.body);
        const auto one_lp  = one_doc.ptr("/choices/0/logprobs/content");
        REQUIRE(one_lp.is_array());
        REQUIRE(one_lp.size() == 1);
        CHECK(one_lp.at(0).at("token").as_string() == "P");
        CHECK(one_lp.at(0).at("top_logprobs").size() == 1);

        router.stop();
        decode_w.stop();
        prefill_w.stop();
    }
}

TEST_CASE("Responses replays raw reasoning and stores mixed streams on serve and router") {
    const std::string call = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>";
    const auto script      = "Plan</think>\n\nrun" + call + "\n" + call;
    ScriptedCpuBackend backend(script);
    frontend::TextFrontendConfig cfg;
    cfg.model_id = "qwen3-test";
    serve::ServingRuntime server(make_serve_cfg("u", 19, ServingRole::Unified), backend,
                                 frontend::FrontendRegistry::instance().get("qwen").create(cfg));
    server.start();
    router::RouterServerConfig rcfg;
    rcfg.model_id                 = cfg.model_id;
    rcfg.http.bind_host           = "127.0.0.1";
    rcfg.http.port                = 0;
    rcfg.http.io_threads          = 1;
    rcfg.mux_connections_per_peer = 1;
    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
    router.start();
    router::ReplicaTelemetry healthy;
    healthy.healthy            = true;
    healthy.device_avail_bytes = 256ULL * 1024 * 1024;
    router.register_worker(
        {"u", 1, "127.0.0.1", server.port(), ServingRole::Unified, cfg.model_id, {}, {}, 0, ""},
        healthy);
    REQUIRE(wait_until([&] { return router.ready(); }));

    for (auto port : {server.port(), router.port()}) {
        CAPTURE(port);
        const auto count = [&](const std::string& body) {
            const auto reply = http_call(port, "POST", "/v1/responses/input_tokens", body);
            INFO(reply.body);
            REQUIRE(reply.status == 200);
            return json::Doc::parse(reply.body).ptr("/input_tokens").as_u64();
        };
        const auto generate = [&](const std::string& body, bool stream, bool truncated = false) {
            const auto reply = http_call(port, "POST", "/v1/responses", body);
            INFO(reply.body);
            REQUIRE(reply.status == 200);
            std::string_view wire(reply.body);
            std::vector<json::Doc> events;
            if (stream) {
                while (!wire.empty()) {
                    const auto data = wire.find("\ndata: ");
                    const auto end  = wire.find("\n\n");
                    REQUIRE(data < end);
                    REQUIRE(end != wire.npos);
                    events.push_back(json::Doc::parse(wire.substr(data + 7, end - data - 7)));
                    wire.remove_prefix(end + 2);
                }
                REQUIRE_FALSE(events.empty());
                CHECK(events.back().ptr("/type").as_string() ==
                      (truncated ? "response.incomplete" : "response.completed"));
            }
            auto result =
                json::Doc::parse(stream ? events.back().ptr("/response").dump() : reply.body);
            const auto path   = "/v1/responses/" + std::string(result.ptr("/id").as_string());
            const auto stored = http_call(port, "GET", path);
            REQUIRE(stored.status == 200);
            CHECK(json::Val::equals(json::Doc::parse(stored.body).root(), result.root()));
            if (stream) {
                const auto output = result.ptr("/output");
                std::size_t added = 0, done = 0;
                for (const auto& event : events) {
                    const auto type = event.ptr("/type").as_string();
                    if (type == "response.output_item.added") {
                        // This decoder emits the two calls in sequence.
                        CHECK(added == done);
                        CHECK(event.ptr("/output_index").as_u64() == added);
                        CHECK(event.ptr("/item/id").as_string() ==
                              output.at(added).at("id").as_string());
                        ++added;
                    } else if (type == "response.output_item.done") {
                        CHECK(event.ptr("/output_index").as_u64() == done);
                        CHECK(json::Val::equals(event.ptr("/item"), output.at(done)));
                        ++done;
                    }
                }
                CHECK(added == output.size());
                CHECK(done == output.size() - (truncated ? 1 : 0));
            }
            return result;
        };
        for (const bool stream : {false, true}) {
            CAPTURE(stream);
            const auto first = generate(
                std::string(R"({"model":"qwen3-test","input":"start","max_output_tokens":64,
                               "stop":"<tool_call>","stream":)") +
                    (stream ? "true}" : "false}"),
                stream);
            REQUIRE(first.ptr("/output").size() == 2);
            const auto reasoning = first.ptr("/output/0");
            CHECK(reasoning.at("type").as_string() == "reasoning");
            CHECK(reasoning.ptr("/content/0/type").as_string() == "reasoning_text");
            CHECK(reasoning.ptr("/content/0/text").as_string() == "Plan");
            CHECK(first.ptr("/output/1/content/0/text").as_string() == "run");

            const std::string common = R"({"model":"qwen3-test","preserve_thinking":true,
                "tool_constraints":"auto",
                "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                "stream":true,)";
            const auto start =
                common + R"("input":[{"id":"start","role":"user","content":"start"},)";
            const auto rest =
                first.ptr("/output/1").dump() + R"(,{"role":"user","content":"next"}])";
            const auto replay  = start + reasoning.dump() + "," + rest;
            const auto chained = common + R"("input":"next","previous_response_id":)" +
                                 first.ptr("/id").dump() + "}";
            const auto tokens = count(replay + "}");
            CHECK(tokens == count(chained));
            CHECK(tokens > count(start + rest + "}"));

            const auto run = [&](bool truncate) {
                // The byte tokenizer exposes a length boundary inside the second closing tag.
                const auto limit = truncate ? script.size() - 1 : script.size() + 1;
                auto result =
                    generate(replay + R"(,"max_output_tokens":)" + std::to_string(limit) + "}",
                             true, truncate);
                CHECK(result.ptr("/usage/input_tokens").as_u64() == tokens);
                REQUIRE(result.ptr("/output").size() == 4);
                CHECK(result.ptr("/output/0/status").as_string() == "completed");
                CHECK(result.ptr("/output/1/status").as_string() == "completed");
                CHECK(result.ptr("/output/2/type").as_string() == "function_call");
                CHECK(result.ptr("/output/2/status").as_string() == "completed");
                CHECK(result.ptr("/output/3/type").as_string() == "function_call");
                CHECK(result.ptr("/output/3/status").as_string() ==
                      (truncate ? "incomplete" : "completed"));
                return result;
            };
            const auto result = run(false);
            run(true);
            const auto items = "/v1/responses/" + std::string(result.ptr("/id").as_string()) +
                               "/input_items?order=asc&limit=1&after=";
            const auto page = http_call(port, "GET", items + "start");
            REQUIRE(page.status == 200);
            const auto doc = json::Doc::parse(page.body);
            REQUIRE(doc.ptr("/data").size() == 1);
            CHECK(json::Val::equals(doc.ptr("/data/0"), reasoning));
            CHECK(doc.ptr("/has_more").as_bool());
            const auto next =
                http_call(port, "GET", items + std::string(reasoning.at("id").as_string()));
            REQUIRE(next.status == 200);
            CHECK(json::Val::equals(json::Doc::parse(next.body).ptr("/data/0"),
                                    first.ptr("/output/1")));
        }
    }
    router.stop();
    server.stop();
}

TEST_CASE("HTTP input items, counting, sampling defaults and constraints on both serving paths") {
    const SamplingPreset greedy{0.0f, 9, 0.67f, 0.11f, 0.25f, -0.7f};
    const SamplingPreset non_thinking{0.7f, 20, 0.8f, 0.0f, 1.5f, 0.0f};
    for (const auto& presets :
         {ModelSamplingDefaults{{1.0f, 20, 0.95f, 0.12f, 0.0f, -0.45f}, non_thinking, true},
          ModelSamplingDefaults{{1.0f, 20, 0.95f, 0.0f, 1.5f, 0.0f}, non_thinking, true},
          ModelSamplingDefaults{greedy, greedy, true}}) {
        CAPTURE(presets.thinking.temperature);
        CAPTURE(presets.thinking.presence_penalty);
        ScriptedCpuBackend backend("ok");
        frontend::TextFrontendConfig cfg;
        cfg.model_id = "opaque";
        auto scfg    = make_serve_cfg("u", 19, ServingRole::Unified, cfg.model_id);
        scfg.engine.model_spec.sampling_defaults = presets;
        scfg.multimodal_hook = [](const auto&, frontend::PreparedPrompt& pp, auto&) {
            pp.token_ids.assign(100, 'm');
        };
        serve::ServingRuntime server(scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
        server.start();
        router::RouterServerConfig rcfg;
        rcfg.model_id                 = cfg.model_id;
        rcfg.http.bind_host           = "127.0.0.1";
        rcfg.http.port                = 0;
        rcfg.http.io_threads          = 1;
        rcfg.mux_connections_per_peer = 1;
        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(cfg));
        router.start();
        router::ReplicaTelemetry healthy;
        healthy.healthy            = true;
        healthy.device_avail_bytes = 256ULL * 1024 * 1024;
        router.register_worker(
            {"u", 1, "127.0.0.1", server.port(), ServingRole::Unified, cfg.model_id, {}, {}, 0, ""},
            healthy);
        REQUIRE(wait_until([&] { return router.ready(); }));
        for (auto port : {server.port(), router.port()}) {
            CAPTURE(port);
            const auto post = [port](std::string_view path, std::string_view body) {
                return http_call(port, "POST", path, body);
            };

            struct Case {
                std::string fields;
                SamplingPreset expected;
            };

            auto zero_p  = presets.thinking;
            zero_p.top_p = zero_p.min_p = zero_p.frequency_penalty = 0;
            auto zero_t                                            = presets.thinking;
            zero_t.temperature                                     = 0;
            for (
                const auto& c :
                {Case{"", presets.thinking},
                 Case{R"(,"top_p":0,"min_p":0,"frequency_penalty":0)", zero_p},
                 Case{R"(,"enable_thinking":false)", presets.non_thinking},
                 Case{R"(,"temperature":0)", zero_t},
                 Case{
                     R"(,"enable_thinking":false,"presence_penalty":0,"temperature":0,"top_p":1,"top_k":0,"min_p":0,"frequency_penalty":0)",
                     SamplingPreset{}}}) {
                CAPTURE(c.fields);
                const auto reply =
                    post("/v1/chat/completions",
                         R"({"model":"opaque","messages":[{"role":"user","content":"hi"}])" +
                             c.fields + "}");
                REQUIRE(reply.status == 200);
                const auto sampling = backend.last_sampling();
                CHECK(sampling.temperature == doctest::Approx(c.expected.temperature));
                CHECK(sampling.top_p == doctest::Approx(c.expected.top_p));
                CHECK(sampling.presence_penalty == doctest::Approx(c.expected.presence_penalty));
                CHECK(sampling.top_k == c.expected.top_k);
                CHECK(sampling.min_p == doctest::Approx(c.expected.min_p));
                CHECK(sampling.frequency_penalty == doctest::Approx(c.expected.frequency_penalty));
            }
            const auto large_topk =
                post("/v1/chat/completions",
                     R"({"model":"opaque","messages":[{"role":"user","content":"hi"}],"temperature":1,"top_k":50})");
            REQUIRE(large_topk.status == 200);
            CHECK(backend.last_sampling().top_k == 50);
            for (auto field : {R"("top_k":-1)", R"("top_k":4294967297)", R"("temperature":2.5)",
                               R"("top_p":"0")", R"("presence_penalty":false)"}) {
                CAPTURE(field);
                const auto r =
                    post("/v1/completions",
                         std::string(R"({"model":"opaque","prompt":[1],)") + field + "}");
                REQUIRE(r.status == 400);
                CHECK(json::Doc::parse(r.body).ptr("/error/type").as_string() ==
                      "invalid_request_error");
            }
            for (auto id : {"-1", "256", "257", "4294967297"}) {
                CAPTURE(id);
                const auto r = post("/v1/completions",
                                    std::string(R"({"model":"opaque","prompt":[0,)") + id + "]}");
                CHECK(r.status == (std::string_view(id) == "256" ? 200 : 400));
            }
            const auto format_stop =
                R"({"model":"opaque","messages":[{"role":"user","content":"hi"}],
                "stop_sequences":["no"],"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}})";
            CHECK(post("/v1/messages", format_stop).status == 400);
            CHECK(post("/v1/messages/count_tokens", format_stop).status == 200);
            const auto bg =
                post("/v1/responses", R"({"model":"opaque","background":true,"input":"hello"})");
            REQUIRE(bg.status == 400);
            CHECK(json::Doc::parse(bg.body).ptr("/error/code").as_string() ==
                  "background_not_supported");
            for (auto item :
                 {R"({"type":"unknown","role":"user","content":"hi"})",
                  R"({"role":"user","content":[{"type":"unknown"}]})",
                  R"({"type":"reasoning","content":[{"type":"input_text","text":"x"}]})"}) {
                const auto invalid = std::string(R"({"model":"opaque","input":[)") + item + "]}";
                CHECK(post("/v1/responses", invalid).status == 400);
                CHECK(post("/v1/responses/input_tokens", invalid).status == 400);
            }
            for (
                const auto* constraint :
                {R"("response_format":{"type":"json_object"})",
                 R"("tool_choice":"required","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}])"}) {
                const auto reply = post(
                    "/v1/chat/completions",
                    std::string(
                        R"({"model":"opaque","messages":[{"role":"user","content":"hi"}],"stop":"x",)") +
                        constraint + "}");
                CHECK(reply.status == 400);
            }
            const std::string input = R"({"model":"opaque","instructions":"test","input":[
                {"role":"user","content":"first","id":"msg_one"},
                {"role":"user","content":"second","id":"msg_two"}]})";
            const auto response     = post("/v1/responses", input);
            REQUIRE(response.status == 200);
            const auto result = json::Doc::parse(response.body);
            const auto path   = "/v1/responses/" + std::string(result.root().at("id").as_string());
            const auto count  = post("/v1/responses/input_tokens", input);
            REQUIRE(count.status == 200);
            const auto n = json::Doc::parse(count.body);
            CHECK(n.root().at("object").as_string() == "response.input_tokens");
            CHECK(n.root().at("input_tokens").as_u64() ==
                  result.root().ptr("/usage/input_tokens").as_u64());
            const auto list = http_call(port, "GET", path + "/input_items?limit=1");
            REQUIRE(list.status == 200);
            const auto page = json::Doc::parse(list.body);
            CHECK(page.root().at("has_more").as_bool());
            CHECK(page.root().at("first_id").as_string() == "msg_two");
            CHECK(page.root().ptr("/data/0/content/0/text").as_string() == "second");
            const auto next = http_call(port, "GET", path + "/input_items?after=msg_two");
            REQUIRE(next.status == 200);
            const auto page2 = json::Doc::parse(next.body);
            CHECK_FALSE(page2.root().at("has_more").as_bool());
            CHECK(page2.root().at("last_id").as_string() == "msg_one");
            CHECK(http_call(port, "GET", path + "/input_items?limit=0").status == 400);
            const auto follow = std::string(R"({"model":"opaque","previous_response_id":")") +
                                std::string(result.root().at("id").as_string()) + R"(","input":[
                {"id":"rs1","type":"reasoning","content":[{"type":"reasoning_text","text":"plan"}]},
                {"id":"fc1","type":"function_call","call_id":"c","name":"lookup","arguments":"{}"},
                {"id":"fo1","type":"function_call_output","call_id":"c","output":"found"},
                {"id":"msg3","type":"message","role":"user","content":[
                 {"type":"input_image","image_url":"private","detail":"high"}]}]})";
            const auto chained = post("/v1/responses", follow);
            INFO(chained.body);
            REQUIRE(chained.status == 200);
            const auto chain_doc  = json::Doc::parse(chained.body);
            const auto items_path = "/v1/responses/" +
                                    std::string(chain_doc.ptr("/id").as_string()) +
                                    "/input_items?order=asc";
            const auto history = http_call(port, "GET", items_path);
            REQUIRE(history.status == 200);
            const auto items = json::Doc::parse(history.body);
            REQUIRE(items.ptr("/data").size() == 4);
            CHECK(items.ptr("/data/0/id").as_string() == "rs1");
            CHECK(items.ptr("/data/0/type").as_string() == "reasoning");
            CHECK(items.ptr("/data/0/content/0/type").as_string() == "reasoning_text");
            CHECK(items.ptr("/data/0/content/0/text").as_string() == "plan");
            CHECK(items.ptr("/data/1/call_id").as_string() == "c");
            CHECK(items.ptr("/data/2/id").as_string() == "fo1");
            CHECK(items.ptr("/data/3/content/0/detail").as_string() == "high");
            CHECK_FALSE(items.ptr("/data/3/content/0/image_url").valid());
            const auto with_url = http_call(
                port, "GET", items_path + "&after=fo1&include=message.input_image.image_url");
            REQUIRE(with_url.status == 200);
            CHECK(json::Doc::parse(with_url.body).ptr("/data/0/content/0/image_url").as_string() ==
                  "private");
            CHECK(http_call(port, "GET", "/v1/responses/missing/input_items").status == 404);
            CHECK(post("/v1/responses/missing/cancel", "{}").status == 404);
            const auto cancel = post(path + "/cancel", "{}");
            REQUIRE(cancel.status == 400);
            CHECK(json::Doc::parse(cancel.body).root().ptr("/error/code").as_string() ==
                  "background_not_supported");
            const auto compact = post("/v1/responses/compact", "{}");
            REQUIRE(compact.status == 400);
            CHECK(json::Doc::parse(compact.body).root().ptr("/error/code").as_string() ==
                  "compaction_not_supported");
            const std::string body =
                R"({"model":"opaque","messages":[{"role":"user","content":"Hi"}]})";
            const auto ant = post("/v1/messages/count_tokens", body);
            REQUIRE(ant.status == 200);
            const auto reply = post("/v1/messages", body);
            REQUIRE(reply.status == 200);
            const auto reply_usage = json::Doc::parse(reply.body);
            const auto uncached    = reply_usage.root().ptr("/usage/input_tokens").as_u64();
            const auto cached      = reply_usage.root().ptr("/usage/cache_read_input_tokens").as_u64();
            CHECK(json::Doc::parse(ant.body).root().at("input_tokens").as_u64() ==
                  uncached + cached);
        }
        auto other                                                               = scfg;
        other.instance_id                                                        = "conflict";
        other.numeric_instance_id                                                = 21;
        other.engine.model_spec.sampling_defaults.non_thinking.frequency_penalty = 0.5f;
        ScriptedCpuBackend other_backend("bad");
        serve::ServingRuntime conflict(other, other_backend,
                                       frontend::FrontendRegistry::instance().get("qwen").create(cfg));
        conflict.start();
        router.register_worker({"conflict",
                                1,
                                "127.0.0.1",
                                conflict.port(),
                                ServingRole::Unified,
                                cfg.model_id,
                                {},
                                {},
                                0,
                                ""},
                               healthy);
        REQUIRE(wait_until([&] {
            return http_call(router.port(), "GET", "/metrics")
                       .body.find("ninfer_router_mux_errors_total 1") != std::string::npos;
        }));
        CHECK_FALSE(router.ready());
        CHECK(http_call(router.port(), "GET", "/ready").status == 503);
        CHECK(router.remove_worker("conflict"));
        REQUIRE(wait_until([&] { return router.ready(); }));
        CHECK(http_call(router.port(), "POST", "/v1/completions",
                        R"({"model":"opaque","prompt":[1]})")
                  .status == 200);
        CHECK(backend.last_sampling().frequency_penalty == presets.non_thinking.frequency_penalty);
        router.stop();
        conflict.stop();
        server.stop();
    }
}

TEST_CASE("E2E: Serve and unified Router observations, request metrics and remote step timing") {
    ScriptedCpuBackend backend("step1</think>final answer");

    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen-obs";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":true})";

    auto scfg = make_serve_cfg("obs-0", 77, ninfer::ServingRole::Unified, "qwen-obs");
    scfg.status_log_interval_sec = 0; // quiet in unit test
    obs::InstanceInfo info;
    info.instance_id                             = "obs-0";
    info.model.model_id                          = "qwen-obs";
    info.model.architecture                      = "qwen4";
    info.model.kv_quant                          = "fp8";
    info.model.limits.max_batch_size_per_replica = 8;
    info.model.limits.max_context_tokens         = 4096;
    info.ranks.emplace_back().device_name        = "CPU-Mock";
    info.model.graph.enabled                     = true;
    info.model.features.eplb                     = true;
    info.capacity.kv_tokens_total_peak           = 8192;
    info.ranks.front().memory.device_total_bytes = 1U << 28;
    scfg.instance_info                           = info;
    scfg.backend_stats_provider                  = []() noexcept {
        obs::BackendRuntimeStats st;
        st.graph_body_hits      = 9;
        st.graph_body_misses    = 3;
        st.eplb_enabled         = true;
        st.eplb.steps_observed  = 128U;
        st.eplb.slow_windows    = 1U;
        st.eplb.plans_proposed  = 2U;
        st.eplb.plans_committed = 2U;
        st.eplb.primary_swaps   = 1U;
        return st;
    };

    serve::ServingRuntime server(scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    server.start();
    const std::uint16_t port = server.port();

    // 1. The startup inventory is available on the observability surface.
    CHECK(http_call(port, "GET", "/monitor/snapshot").status == 404);
    const auto info_r = http_call(port, "GET", "/obs/info");
    REQUIRE(info_r.status == 200);
    const auto info_doc = json::Doc::parse(info_r.body);
    CHECK(info_doc.root().at("version").as_string() == ninfer::version_string());
    CHECK(info_doc.root().ptr("/model/architecture").as_string() == "qwen4");

    // 2. Default OpenAI response omits ninfer_metrics and reports real reasoning_tokens!
    const auto default_r = http_call(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen-obs","max_tokens":64,"messages":[{"role":"user","content":"Think!"}]})");
    REQUIRE(default_r.status == 200);
    const auto default_doc = json::Doc::parse(default_r.body);
    CHECK_FALSE(default_doc.root().contains("ninfer_metrics"));
    CHECK(default_doc.root().ptr("/choices/0/message/reasoning_content").as_string() == "step1");
    CHECK(default_doc.root().ptr("/choices/0/message/content").as_string() == "final answer");
    CHECK(default_doc.root().ptr("/usage/completion_tokens_details/reasoning_tokens").as_u64() == 5U);

    // 3. X-NInfer-Metrics: 1 returns structured ninfer_metrics on both non-streaming & SSE!
    const auto metrics_req = http_call(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen-obs","max_tokens":64,"messages":[{"role":"user","content":"Measure"}]})",
        "X-NInfer-Metrics: 1\r\n");
    REQUIRE(metrics_req.status == 200);
    const auto mdoc = json::Doc::parse(metrics_req.body);
    REQUIRE(mdoc.root().contains("ninfer_metrics"));
    CHECK(mdoc.root().ptr("/ninfer_metrics/reasoning_tokens").as_u64() == 5U);
    CHECK(mdoc.root().ptr("/ninfer_metrics/completion_tokens").as_u64() > 5U);
    CHECK(mdoc.root().ptr("/ninfer_metrics/decode_rounds").as_u64() > 0U);
    CHECK(mdoc.root().ptr("/ninfer_metrics/timings_ms/e2e").as_f64() >= 0.0);

    const auto sse_metrics = http_call(
        port, "POST", "/v1/chat/completions",
        R"({"model":"qwen-obs","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Stream"}]})",
        "X-NInfer-Metrics: 1\r\n");
    REQUIRE(sse_metrics.status == 200);
    CHECK(sse_metrics.body.find("\"ninfer_metrics\"") != std::string::npos);
    CHECK(sse_metrics.body.find("data: [DONE]") != std::string::npos);

    // 4. The full serve snapshot returns cadence and steady decode buckets.
    const auto stats_r = http_call(port, "GET", "/obs/snapshot");
    REQUIRE(stats_r.status == 200);
    const auto sdoc = json::Doc::parse(stats_r.body);
    CHECK(sdoc.root().at("version").as_string() == ninfer::version_string());
    CHECK(sdoc.root().ptr("/window_10s/speculative_acceptance_rate").is_number());
    CHECK(sdoc.root().ptr("/requests/completed").as_u64() == 3U);
    CHECK(sdoc.root().ptr("/steps/decode/steps").as_u64() > 0U);
    CHECK(sdoc.root().ptr("/steps/decode_by_batch").size() >= 1U);
    CHECK(sdoc.root().ptr("/context/device/usable_bytes").as_u64() > 0U);
    CHECK(sdoc.root().ptr("/eplb/steps_observed").as_u64() == 128U);
    CHECK(sdoc.root().ptr("/eplb/plans_committed").as_u64() == 2U);
    CHECK(sdoc.root().ptr("/eplb/primary_swaps").as_u64() == 1U);

    // 5. Router GET /obs/snapshot returns cluster snapshot with registered worker.
    router::RouterServerConfig rcfg;
    rcfg.model_id                 = "qwen-obs";
    rcfg.http.bind_host           = "127.0.0.1";
    rcfg.http.port                = 0;
    rcfg.http.io_threads          = 1;
    rcfg.mux_connections_per_peer = 1;
    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router.start();
    router.register_worker({"obs-0", 1, "127.0.0.1", port, ServingRole::Unified, "qwen-obs",
                            {}, {}, 0, ""},
                           router::ReplicaTelemetry{.healthy = true});
    REQUIRE(wait_until([&]() { return router.ready(); }));

    // All prefill work preceded the first mux connection, so its first sample covers all steps.
    const auto tokens  = sdoc.root().ptr("/steps/prefill/input_tokens").as_u64();
    const auto busy_ns = sdoc.root().ptr("/steps/prefill/busy_cadence_ns").as_u64();
    REQUIRE(tokens > 0);
    REQUIRE(busy_ns > 0);
    REQUIRE(wait_until([&] {
        const auto snap = router.replica_router().snapshot();
        return !snap->replicas.empty() &&
               snap->replicas.front().telemetry.prefill_ms_per_token > 0.0;
    }));
    const auto snap = router.replica_router().snapshot();
    CHECK(snap->replicas.front().telemetry.prefill_ms_per_token ==
          doctest::Approx(static_cast<double>(busy_ns) / 1.0e6 / static_cast<double>(tokens)));

    const auto rstats = http_call(router.port(), "GET", "/obs/snapshot");
    REQUIRE(rstats.status == 200);
    const auto rdoc = json::Doc::parse(rstats.body);
    CHECK(rdoc.root().at("service").as_string() == "router");
    CHECK(rdoc.root().at("version").as_string() == ninfer::version_string());
    CHECK(rdoc.root().ptr("/instance/ha_role").as_string() == "active");
    REQUIRE(rdoc.root().ptr("/workers").size() == 1U);
    CHECK(rdoc.root().ptr("/workers/0/instance_id").as_string() == "obs-0");

    const auto cluster_info = get_observation(router.port(), "/obs/info");
    REQUIRE(cluster_info.ptr("/workers").size() == 1);
    const auto worker = cluster_info.ptr("/workers/0");
    CHECK(worker.at("hello_received").as_bool());
    CHECK(worker.at("numeric_instance_id").as_u64() == scfg.numeric_instance_id);
    CHECK(worker.at("architecture").as_string() == info.model.architecture);
    CHECK(worker.ptr("/hardware/device_name").as_string() == info.ranks.front().device_name);
    CHECK(worker.ptr("/hardware/device_total_bytes").as_u64() ==
          info.ranks.front().memory.device_total_bytes);
    CHECK(worker.ptr("/memory/kv_tokens_total_peak").as_u64() ==
          info.capacity.kv_tokens_total_peak);
    CHECK(worker.ptr("/features/graph_enabled").as_bool());
    CHECK(worker.ptr("/features/eplb").as_bool());
    const auto inventory = get_observation(router.port(), "/obs/workers/obs-0/info");
    CHECK(inventory.ptr("/service").as_string() == "serve");
    CHECK(inventory.ptr("/instance_id").as_string() == scfg.instance_id);
    CHECK(inventory.ptr("/ranks/0/device_name").as_string() == info.ranks.front().device_name);

    for (bool enabled : {true, false}) {
        CAPTURE(enabled);
        const auto toggle = http_call(router.port(), "POST", "/admin/workers/obs-0/step-timing",
                                      enabled ? R"({"enabled":true})" : R"({"enabled":false})");
        REQUIRE(toggle.status == 200);
        CHECK(json::Doc::parse(toggle.body).ptr("/step_timing_enabled").as_bool() == enabled);
        CHECK(
            get_observation(port, "/obs/snapshot").ptr("/instance/step_timing_enabled").as_bool() ==
            enabled);
        const auto compact =
            get_observation(router.port(), "/obs/workers/obs-0/snapshot?detail=compact");
        CHECK(compact.ptr("/service").as_string() == "serve");
        CHECK(compact.ptr("/instance/step_timing_enabled").as_bool() == enabled);
        CHECK_FALSE(compact.ptr("/steps/decode_by_batch").valid());
        CHECK_FALSE(compact.ptr("/context/shards").valid());
        const auto events =
            get_observation(router.port(), "/obs/workers/obs-0/events/recent?limit=1");
        REQUIRE(events.ptr("/events").size() == 1);
        CHECK(events.ptr("/events/0/event").as_string() == "step_timing_toggled");
        CHECK(events.ptr("/events/0/fields/enabled").as_bool() == enabled);
    }

    for (bool messages : {false, true}) {
        CAPTURE(messages);
        const std::string body =
            R"({"stream":true,"max_tokens":64,"messages":[{"role":"user","content":")" +
            std::string(messages ? "Stream messages" : "Stream chat") + R"("}]})";
        const auto response =
            http_call(router.port(), "POST", messages ? "/v1/messages" : "/v1/chat/completions",
                      body, "X-NInfer-Metrics: 1\r\n");
        const auto data   = stream_metrics(response, messages);
        const auto record = data.ptr("/ninfer_metrics");
        CHECK(record.at("route_mode").as_string() == "direct");
        CHECK(record.at("prefill_instance_id").as_string() == scfg.instance_id);
        CHECK(record.at("decode_instance_id").as_string() == scfg.instance_id);
        const auto rows = get_observation(
            router.port(), "/obs/workers/obs-0/requests?state=recent&ingress=mux_unified&limit=1");
        CHECK(rows.ptr("/service").as_string() == "serve");
        REQUIRE(rows.ptr("/recent").size() == 1);
        const auto local = rows.ptr("/recent/0");
        CHECK(local.at("ingress").as_string() == "mux_unified");
        for (auto field : {"computed_prefill_tokens", "decode_rounds", "completion_tokens"})
            CHECK(record.at(field).as_u64() == local.at(field).as_u64());
    }

    const auto after = get_observation(port, "/obs/snapshot");
    const auto steps = after.ptr("/scheduling/decode_steps").as_u64();
    REQUIRE(steps > sdoc.ptr("/scheduling/decode_steps").as_u64());
    // Wait for the periodic Mux telemetry sample that includes both routed requests.
    REQUIRE(wait_until([&] {
        return get_observation(router.port(), "/obs/snapshot")
                   .ptr("/cluster_totals/decode_steps")
                   .as_u64() == steps;
    }));
    const auto live   = get_observation(router.port(), "/obs/snapshot");
    const auto totals = live.ptr("/cluster_totals");
    CHECK(live.ptr("/requests/completed").as_u64() == 2);
    CHECK(live.ptr("/routing/direct_unified_total").as_u64() >= 2);
    CHECK(totals.at("computed_prefill_tokens").as_u64() ==
          after.ptr("/tokens/computed_prefill").as_u64());
    CHECK(totals.at("committed_decode_tokens").as_u64() ==
          after.ptr("/tokens/committed_decode").as_u64());
    CHECK(totals.at("decode_row_rounds").as_u64() ==
          after.ptr("/scheduling/decode_row_rounds").as_u64());
    CHECK(totals.at("device_usable_bytes").as_u64() ==
          after.ptr("/context/device/usable_bytes").as_u64());
    CHECK(totals.at("device_avail_bytes").as_u64() ==
          after.ptr("/context/device/avail_bytes").as_u64());
    CHECK(live.ptr("/workers/0/graph_hit_rate").as_f64() == doctest::Approx(0.75));
    CHECK(live.ptr("/workers/0/eplb_plans_committed").as_u64() == 2);
    CHECK(live.ptr("/workers/0/mux_sessions_alive").as_u64() == 1);

    const auto serve_text = scrape_metrics(port);
    CHECK(serve_text.find(
              "ninfer_requests_total{ingress=\"mux_unified\",outcome=\"completed\"} 2\n") !=
          serve_text.npos);
    CHECK(serve_text.find("ninfer_decode_steps_total " + std::to_string(steps) + "\n") !=
          serve_text.npos);
    CHECK(serve_text.find("ninfer_context_device_pressure_ratio ") != serve_text.npos);
    const auto router_text = scrape_metrics(router.port());
    CHECK(router_text.find("ninfer_requests_total{outcome=\"completed\"} 2\n") != router_text.npos);
    CHECK(router_text.find("ninfer_router_routes_total{mode=\"direct\"}") != router_text.npos);
    CHECK(router_text.find("ninfer_worker_up{instance=\"obs-0\"") != router_text.npos);

    const auto ssum = server.shutdown_summary();
    CHECK(ssum.completed_requests == 5U);
    router.stop();
    server.stop();
}

namespace {

router::RouterServerConfig test_router_config() {
    router::RouterServerConfig cfg;
    cfg.http.io_threads          = 1;
    cfg.mux_connections_per_peer = 1;
    cfg.upstream_timeout_ms      = 3000;
    return cfg;
}

void add_worker(router::RouterRuntime& router, std::string id, std::uint16_t port,
                ServingRole role, std::string model) {
    router::ReplicaTelemetry telemetry;
    telemetry.device_avail_bytes = 256ULL * 1024 * 1024;
    router.register_worker(
        {std::move(id), 1, "127.0.0.1", port, role, std::move(model), {}, {}, 0, ""}, telemetry);
}

} // namespace

TEST_CASE("Router binds prompt, input count, output codec and defaults to each live model") {
    auto cfg                       = test_router_config();
    cfg.require_frontend_bootstrap = true;
    ScriptedCpuBackend first_backend("A"), second_backend("A"), replacement_backend("A");
    auto worker = [](const std::string& id, std::uint64_t n, const std::string& model,
                     const std::string& prefix, bool strict, ScriptedCpuBackend& backend) {
        auto scfg                  = make_serve_cfg(id, n, ServingRole::Unified, model);
        auto& boot                 = scfg.frontend_bootstrap;
        boot.tokenizer_json        = make_byte_bpe_tokenizer_json();
        boot.tokenizer_config_json = "{}";
        if (model == "second") {
            auto vocab   = json::MutDoc::parse(boot.tokenizer_json);
            auto entries = vocab.ptr("/model/vocab");
            vocab.obj_put(entries, "A", vocab.i64('B'));
            vocab.obj_put(entries, "B", vocab.i64('A'));
            boot.tokenizer_json = vocab.dump();
        }
        boot.chat_template_jinja =
            prefix +
            R"({{ messages[0].content }}{% if enable_thinking is not defined or enable_thinking %}thinking{% endif %})";
        boot.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
        boot.tool_strict_level =
            strict ? protocol::ToolStrictLevel::Parameter : protocol::ToolStrictLevel::Function;
        boot.eos_token_ids = {256};
        frontend::TextFrontendConfig fe;
        fe.model_id             = model;
        fe.chat_template_source = boot.chat_template_jinja;
        fe.tokenizer            = std::make_shared<text::Tokenizer>(
            text::TokenizerResources{boot.tokenizer_json, boot.tokenizer_config_json, {}});
        fe.default_chat_template_kwargs_json = boot.default_chat_template_kwargs_json;
        fe.tool_strict_level                 = boot.tool_strict_level;
        auto server                          = std::make_unique<serve::ServingRuntime>(
            scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fe));
        server->start();
        return server;
    };
    auto first       = worker("u1", 1, "first", "one", false, first_backend);
    auto second      = worker("u2", 2, "second", "longer", true, second_backend);
    auto replacement = worker("u3", 3, "first", "replacement", false, replacement_backend);
    router::RouterRuntime router(cfg, frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    add_worker(router, "u1", first->port(), ServingRole::Unified, "first");
    REQUIRE(wait_until([&] { return router.ready(); }));
    const auto count = [](std::uint16_t port, std::string model = {}) {
        const auto r =
            http_call(port, "POST", "/v1/responses/input_tokens",
                      R"({"input":"Hi")" +
                          (model.empty() ? std::string{} : R"(,"model":")" + model + '"') + "}");
        REQUIRE(r.status == 200);
        return json::Doc::parse(r.body).ptr("/input_tokens").as_u64();
    };
    CHECK(count(router.port()) == 5);
    CHECK(http_call(router.port(), "POST", "/v1/responses/input_tokens",
                    R"({"input":"Hi","model":")" + cfg.model_id + R"("})")
              .status == 404);
    add_worker(router, "u2", second->port(), ServingRole::Unified, "second");
    REQUIRE(wait_until([&] { return router.ready(); }));
    const auto cards = json::Doc::parse(http_call(router.port(), "GET", "/v1/models").body);
    REQUIRE(cards.ptr("/data").size() == 2);
    CHECK(cards.ptr("/data/0/id").as_string() == "first");
    CHECK(cards.ptr("/data/1/id").as_string() == "second");
    for (bool is_second : {true, false}) {
        const auto name        = is_second ? "second" : "first";
        const std::string body = std::string(R"({"model":")") + name +
                                 R"(","messages":[{"role":"user","content":"Hi"}])";
        const auto expected_tokens = is_second ? 8U : 5U;
        for (auto port : {is_second ? second->port() : first->port(), router.port()}) {
            CAPTURE(name);
            CAPTURE(port);
            CHECK(count(port, name) == expected_tokens);
            const auto result = http_call(port, "POST", "/v1/chat/completions", body + "}");
            INFO(result.body);
            REQUIRE(result.status == 200);
            const auto doc = json::Doc::parse(result.body);
            CHECK(doc.ptr("/usage/prompt_tokens").as_u64() == expected_tokens);
            CHECK(doc.ptr("/choices/0/message/content").as_string() == (is_second ? "B" : "A"));
            const auto tools = http_call(
                port, "POST", "/v1/chat/completions",
                body +
                    R"(,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]})");
            CHECK(tools.status == (is_second ? 400 : 200));
            if (is_second) CHECK(tools.body.find("additionalProperties") != std::string::npos);
        }
    }
    CHECK(http_call(router.port(), "POST", "/v1/responses/input_tokens",
                    R"({"input":"Hi","model":"absent"})")
              .status == 404);

    add_worker(router, "u3", replacement->port(), ServingRole::Unified, "first");
    REQUIRE(wait_until([&] {
        return json::Doc::parse(http_call(router.port(), "GET", "/obs/snapshot").body)
                   .ptr("/requests/mux_errors")
                   .as_u64() == 1;
    }));
    CHECK_FALSE(router.ready());
    CHECK(router.remove_worker("u3"));
    add_worker(router, "u1", replacement->port(), ServingRole::Unified, "first");
    REQUIRE(wait_until([&] { return router.ready(); }));
    CHECK(count(router.port(), "first") == 13);
    CHECK(count(router.port(), "second") == 8);
    router.stop();
}

TEST_CASE("Mux observation inventory, rollup and compact request stats survive transport") {
    serve::MuxHello hello;
    auto& info        = hello.static_info;
    info.version      = "build-7";
    info.architecture = "sample";
    info.topology     = {32, 4, 2, 2, 4, 2, 4, 2, 8, 2, 16, 7};
    info.hardware     = {"accelerator", 1ULL << 38, true};
    info.memory       = {1ULL << 35, 1ULL << 36, 512000, 480000};
    info.features     = {"fp8", "draft", 5, true, false, true, false, true};
    auto wire         = serve::encode_mux_hello(hello);
    CHECK(serve::decode_mux_hello(wire).static_info == info);
    wire.push_back(std::byte{1});
    CHECK_THROWS((void)serve::decode_mux_hello(wire));

    serve::MuxTelemetryDelta delta;
    auto& r                    = delta.rollup;
    r.computed_prefill_tokens  = 1ULL << 44;
    r.decode_steps             = 7;
    r.decode_row_rounds        = 28;
    r.spec_row_rounds          = 21;
    r.device_pinned_bytes      = 11;
    r.device_quarantined_bytes = 12;
    r.host_evictable_bytes     = 13;
    r.graph_body_hits          = 14;
    r.pd_bytes_imported        = 1ULL << 35;
    r.decoding_requests        = 4;
    r.eplb_plans_committed     = 32;
    r.eplb_last_drift_cosine   = 0.625;
    CHECK(serve::decode_mux_telemetry(serve::encode_mux_telemetry(delta)).rollup == r);

    serve::MuxPrefillManifest manifest;
    serve::MuxStreamEnd end;
    auto empty = serve::encode_mux_stream_end(end);
    CHECK_FALSE(serve::decode_mux_stream_end(empty).exec_stats.has_value());
    obs::MuxRequestExecStats stats{
        7, 32768, 123, 8'000'000'000ULL, 300'000'000'000ULL, 60000, 58000, 100000, 57000, 13, 2, 1};
    for (const auto fallback : {13U, 2000U}) {
        stats.fallback_steps = fallback;
        manifest.exec_stats  = stats;
        end.exec_stats       = stats;
        wire                 = serve::encode_mux_prefill_manifest(manifest);
        CHECK(serve::decode_mux_prefill_manifest(wire).exec_stats == stats);
        wire = serve::encode_mux_stream_end(end);
        if (fallback == 13) CHECK(wire.size() == empty.size() + 48);
        CHECK(serve::decode_mux_stream_end(wire).exec_stats == stats);
        wire.pop_back();
        CHECK_THROWS((void)serve::decode_mux_stream_end(wire));
    }
}

TEST_CASE("Mux observation controls validate query kind, booleans and frame boundaries") {
    using Kind    = serve::MuxObsQueryKind;
    const auto id = 1ULL << 36;
    for (auto kind :
         {Kind::Info, Kind::Snapshot, Kind::SnapshotCompact, Kind::Requests, Kind::EventsRecent}) {
        const serve::MuxObsQueryReq req{id, kind, "limit=25&since_seq=4"};
        auto wire     = serve::encode_mux_obs_query_req(req);
        auto restored = serve::decode_mux_obs_query_req(wire);
        CHECK(restored.query_id == id);
        CHECK(restored.kind == kind);
        CHECK(restored.query_string == req.query_string);
        wire.pop_back();
        CHECK_THROWS((void)serve::decode_mux_obs_query_req(wire));
    }
    const auto invalid = serve::encode_mux_obs_query_req({id, static_cast<Kind>(255)});
    CHECK_THROWS((void)serve::decode_mux_obs_query_req(invalid));
    const serve::MuxObsQueryResp response{id, 503, R"({"ready":false})"};
    auto wire           = serve::encode_mux_obs_query_resp(response);
    const auto restored = serve::decode_mux_obs_query_resp(wire);
    CHECK(restored.query_id == id);
    CHECK(restored.http_status == 503);
    CHECK(restored.body == response.body);
    wire.push_back(std::byte{});
    CHECK_THROWS((void)serve::decode_mux_obs_query_resp(wire));
    for (const bool enabled : {false, true}) {
        wire              = serve::encode_mux_set_step_timing({id, enabled});
        const auto toggle = serve::decode_mux_set_step_timing(wire);
        CHECK(toggle.query_id == id);
        CHECK(toggle.enabled == enabled);
        wire.back() = std::byte{2};
        CHECK_THROWS((void)serve::decode_mux_set_step_timing(wire));
    }
}

TEST_CASE("Mux handshake, dispatch and lease fields round trip and reject truncated requests") {
    serve::MuxHello hello;
    hello.frontend_family = "generic";
    hello.supports_exact_swa                = false;
    hello.pd_handoff_mode                   = model::PdHandoffMode::EncoderBridge;
    hello.extra_decode_tail_tokens          = 134;
    hello.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
    hello.tool_strict_level                 = protocol::ToolStrictLevel::Parameter;
    hello.logical_abi_fingerprint           = Hash128{0x12345678ULL, 0x9ABCDEF0ULL};
    auto wire                               = serve::encode_mux_hello(hello);
    const auto decoded                      = serve::decode_mux_hello(wire);
    CHECK(decoded.default_chat_template_kwargs_json == hello.default_chat_template_kwargs_json);
    CHECK(decoded.tool_strict_level == hello.tool_strict_level);
    CHECK(decoded.logical_abi_fingerprint == hello.logical_abi_fingerprint);
    CHECK(decoded.frontend_family == hello.frontend_family);
    CHECK_FALSE(decoded.supports_exact_swa);
    CHECK(decoded.pd_handoff_mode == model::PdHandoffMode::EncoderBridge);
    CHECK(decoded.extra_decode_tail_tokens == 134);
    serve::MuxPrefillRequest prefill;
    prefill.require_exact_swa = true;
    CHECK(serve::decode_mux_prefill_req(serve::encode_mux_prefill_req(prefill)).require_exact_swa);
    serve::MuxPrefixDeltaBatch batch;
    batch.deltas.push_back({11,
                            context::PrefixDeltaKind::Add,
                            context::StorageTier::Device,
                            {1, 2},
                            context::KvProvenance::ApproxEncoderReplay});
    const auto restored = serve::decode_mux_prefix_deltas(serve::encode_mux_prefix_deltas(batch));
    REQUIRE(restored.deltas.size() == 1);
    CHECK(restored.deltas[0].provenance == context::KvProvenance::ApproxEncoderReplay);
    wire[0] ^= std::byte{1};
    CHECK_THROWS((void)serve::decode_mux_hello(wire));
    wire = serve::encode_mux_hello(hello);
    wire.pop_back();
    CHECK_THROWS((void)serve::decode_mux_hello(wire));
    serve::MuxDecodeRequest request;
    request.require_exact_swa   = true;
    request.lease_expires_in_ms = 1ULL << 33;
    wire                        = serve::encode_mux_decode_req(request);
    CHECK(serve::decode_mux_decode_req(wire).lease_expires_in_ms == request.lease_expires_in_ms);
    CHECK(serve::decode_mux_decode_req(wire).require_exact_swa);
    wire.resize(wire.size() - 5);
    CHECK_THROWS((void)serve::decode_mux_decode_req(wire));
    serve::MuxPrefillManifest manifest;
    manifest.hit_eos                     = true;
    manifest.expanded_prompt_token_count = 123;
    wire                                 = serve::encode_mux_prefill_manifest(manifest);
    CHECK(serve::decode_mux_prefill_manifest(wire).expanded_prompt_token_count == 123);
    wire.resize(wire.size() - 4);
    CHECK(serve::decode_mux_prefill_manifest(wire).expanded_prompt_token_count == 0);
    router::ReplicaTelemetry sample;
    const std::vector<router::PrefillDispatch> acks{{7, 151}, {9, 321}};
    sample.sample_seq           = 443;
    sample.acked_export_seq     = 442;
    sample.decode_step_ms       = 7.5;
    sample.prefill_ms_per_token = 0.0125;
    wire                        = serve::encode_mux_telemetry({sample, acks});
    const auto result           = serve::decode_mux_telemetry(wire);
    CHECK(result.telemetry.sample_seq == sample.sample_seq);
    CHECK(result.telemetry.acked_export_seq == sample.acked_export_seq);
    CHECK(result.telemetry.decode_step_ms == sample.decode_step_ms);
    CHECK(result.telemetry.prefill_ms_per_token == sample.prefill_ms_per_token);
    CHECK(result.acked_prefill_dispatches == acks);

    // A partial f64 is malformed. Both earlier frame boundaries remain valid.
    const auto partial = std::span(wire).first(wire.size() - 1);
    CHECK_THROWS((void)serve::decode_mux_telemetry(partial));
    wire.resize(wire.size() - 8);
    const auto without_rate = serve::decode_mux_telemetry(wire);
    CHECK(without_rate.telemetry.prefill_ms_per_token == 0.0);
    CHECK(without_rate.telemetry.sample_seq == sample.sample_seq);
    CHECK(without_rate.telemetry.acked_export_seq == sample.acked_export_seq);
    CHECK(without_rate.acked_prefill_dispatches == acks);
    wire.resize(wire.size() - 20 - 16 * acks.size()); // Two sequences, count and dispatches.
    const auto without_acks = serve::decode_mux_telemetry(wire);
    CHECK(without_acks.telemetry.prefill_ms_per_token == 0.0);
    CHECK(without_acks.telemetry.decode_step_ms == sample.decode_step_ms);
    CHECK(without_acks.acked_prefill_dispatches.empty());
}

TEST_CASE("Prefill acknowledgements distinguish router connections, retries and export cycles") {
    router::ReplicaRouter routes;
    router::ReplicaTelemetry sample;
    sample.device_avail_bytes      = 1ULL << 28;
    sample.max_prefill_concurrency = 2;
    sample.max_export_leases       = 2;
    const auto p                   = routes.register_instance(
        {"p", 1, "", 0, ServingRole::PrefillOnly, "m", {}, {}, 0, ""}, sample);
    (void)routes.register_instance({"d", 1, "", 0, ServingRole::DecodeOnly, "m", {}, {}, 0, ""},
                                   sample);
    router::RouteRequest req;
    req.model_id      = "m";
    req.prompt_tokens = 20;
    const router::PrefillDispatch one{101, 1}, two{102, 2};
    routes.reserve_prefill(p, 42, {}, one);
    sample.sample_seq      = 1;
    sample.active_requests = 1;
    std::vector<router::PrefillDispatch> acks{{111, 3}};
    routes.update_telemetry("p", sample, acks);
    CHECK(routes.route(req).mode == router::RouteMode::Rejected);
    sample.sample_seq = 2;
    acks.push_back(one);
    routes.update_telemetry("p", sample, acks);
    CHECK(routes.route(req).mode == router::RouteMode::DisaggregatedPd);
    routes.reserve_prefill(p, 21, {}, two);
    routes.release_prefill(p, 42, {}, one);
    CHECK(routes.route(req).mode == router::RouteMode::Rejected);
    sample.sample_seq      = 1;
    sample.active_requests = 0;
    routes.update_telemetry("p", sample, acks);
    CHECK(routes.route(req).mode == router::RouteMode::Rejected);
    routes.release_prefill(p, 21, {}, two);
    routes.reserve_export_lease(p, 100);
    sample.sample_seq           = 3;
    sample.active_export_leases = 1;
    sample.acked_export_seq     = 100;
    routes.update_telemetry("p", sample, acks);
    CHECK(routes.route(req).mode == router::RouteMode::DisaggregatedPd);
    routes.reserve_export_lease(p, 101);
    routes.release_export_lease(p, 100);
    CHECK(routes.route(req).mode == router::RouteMode::Rejected);
    routes.release_export_lease(p, 101);
    routes.reserve_export_lease(p, 100);
    CHECK(routes.route(req).mode == router::RouteMode::DisaggregatedPd);
    routes.release_export_lease(p, 100);
}

TEST_CASE("A fresh worker sample with one active prefill leaves the second slot available") {
    auto cfg                     = test_router_config();
    cfg.mux_connections_per_peer = 2;
    cfg.max_pending_admissions   = 0;
    ScriptedCpuBackend p_backend("", 0, true, true), d_backend("D");
    auto pcfg                            = make_serve_cfg("p", 11, ServingRole::PrefillOnly);
    pcfg.engine.scheduler.max_batch_size = 2;
    pcfg.telemetry_interval_ms           = 50;
    serve::ServingRuntime p(pcfg, p_backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
    serve::ServingRuntime d(make_serve_cfg("d", 12, ServingRole::DecodeOnly), d_backend,
                            frontend::FrontendRegistry::instance().get("qwen").create({}));
    p.start();
    d.start();
    router::RouterRuntime router(cfg, frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    add_worker(router, "p", p.port(), ServingRole::PrefillOnly, pcfg.model_id);
    add_worker(router, "d", d.port(), ServingRole::DecodeOnly, pcfg.model_id);
    REQUIRE(wait_until([&] { return router.ready(); }));
    const auto request = [&] {
        return http_call(router.port(), "POST", "/v1/completions",
                         R"({"prompt":"A long enough prompt for a prefill","max_tokens":1})");
    };
    const auto observed = [&](unsigned n) {
        const auto snap   = router.replica_router().snapshot();
        const auto& entry = snap->replicas.front();
        return entry.telemetry.max_prefill_concurrency == 2 &&
               entry.telemetry.active_requests == n && entry.router_prefill_active == 0;
    };
    const auto prefill_rate = [&] {
        return router.replica_router().snapshot()->replicas.front().telemetry.prefill_ms_per_token;
    };
    auto first = std::async(std::launch::async, request);
    CHECK(wait_until([&] { return observed(1); }, std::chrono::seconds(1)));
    CHECK(prefill_rate() == 0.0);
    auto second     = std::async(std::launch::async, request);
    const bool full = wait_until([&] { return observed(2); }, std::chrono::seconds(1));
    CHECK(full);
    if (full) CHECK(request().status == 503);
    p_backend.set_stall(false);
    CHECK(first.get().status == 200);
    CHECK(second.get().status == 200);
    CHECK(wait_until([&] { return prefill_rate() > 0.0; }));
    router.stop();
}

namespace {

// A single mux connection with test-controlled manifest and terminal responses.
// Tests observe messages in wire order, including unexpected disconnects or retries.
class ControlledPeer {
public:
    ControlledPeer(std::string name, std::uint64_t id, ServingRole role, std::string model,
                   std::string family = "qwen")
        : server_({}, {}, [this](const auto& sess) {
              {
                  std::lock_guard lk(mu_);
                  session_ = sess;
              }
              sess->set_callbacks(
                  [this](net::MuxFrame f) {
                      std::lock_guard lk(mu_);
                      frames_.push_back(std::move(f));
                  },
                  [](std::string) {});
              sess->start();
              (void)sess->send_frame(0, net::MuxTag::Hello, serve::encode_mux_hello(hello_));
          }) {
        hello_.instance_id         = std::move(name);
        hello_.numeric_instance_id = id;
        hello_.incarnation_epoch   = id + 100;
        hello_.role                = role;
        hello_.frontend_family     = std::move(family);
        hello_.model_id            = std::move(model);
        hello_.vocab_size          = 257;
        if (role == ServingRole::PrefillOnly)
            hello_.pd_transport_caps_blob = {std::byte{42}, static_cast<std::byte>(id)};
    }

    void connect(router::RouterRuntime& router,
                 model::PdHandoffMode mode = model::PdHandoffMode::FullState) {
        hello_.pd_handoff_mode = mode;
        server_.start();
        add_worker(router, hello_.instance_id, server_.port(), hello_.role, hello_.model_id);
    }

    void disconnect() {
        std::lock_guard lk(mu_);
        session_->close();
    }

    net::MuxFrame next(net::MuxTag tag) {
        REQUIRE(wait_until([&] {
            std::lock_guard lk(mu_);
            return !frames_.empty();
        }));
        std::lock_guard lk(mu_);
        auto result = std::move(frames_.front());
        frames_.pop_front();
        REQUIRE(result.header.tag == tag);
        return result;
    }

    void reply(std::uint32_t id, net::MuxTag tag, std::vector<std::byte> payload = {}) {
        std::lock_guard lk(mu_);
        REQUIRE(session_->send_frame(id, tag, payload,
                                     (tag == net::MuxTag::Imported || tag == net::MuxTag::TokenChunk)
                                         ? 0 : net::kMuxFlagEndStream));
    }

    void manifest(std::uint32_t stream, serve::MuxPrefillManifest mf) {
        mf.prefill_instance_id = hello_.numeric_instance_id;
        mf.prefill_epoch       = hello_.incarnation_epoch;
        reply(stream, net::MuxTag::PrefillManifest, serve::encode_mux_prefill_manifest(mf));
    }

    void export_lease(std::uint64_t id, std::uint64_t ttl = 10000) {
        manifest(next(net::MuxTag::PrefillRequest).header.stream_id,
                 {.export_lease_id = id, .expires_in_ms = ttl});
    }

    std::uint64_t released() {
        return serve::decode_mux_release_lease(next(net::MuxTag::ReleaseLease).payload)
            .export_lease_id;
    }

private:
    serve::MuxHello hello_;
    std::mutex mu_;
    std::deque<net::MuxFrame> frames_;
    std::shared_ptr<net::MuxSession> session_;
    net::HttpServer server_;
};

int start_import(router::RouterRuntime& router) {
    const int fd           = connect_tcp(router.port());
    const std::string body = R"({"prompt":"abc","max_tokens":8,"model":"m"})";
    write_all(fd, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    return fd;
}

void cancel_client(int fd) {
    // RST cancels before the first output byte. FIN alone permits a half-close.
    const linger rst{1, 0};
    REQUIRE(::setsockopt(fd, SOL_SOCKET, SO_LINGER, &rst, sizeof(rst)) == 0);
    ::close(fd);
}

void cancel_import(int fd, ControlledPeer& reader, std::uint32_t stream) {
    cancel_client(fd);
    CHECK(reader.next(net::MuxTag::Cancel).header.stream_id == stream);
}

} // namespace

TEST_CASE("Router selects each model family and rejects incompatible worker handshakes") {
    ControlledPeer first("first", 1, ServingRole::Unified, "a", "qwen");
    ControlledPeer other("other", 2, ServingRole::Unified, "b", "generic");
    ControlledPeer conflict("conflict", 3, ServingRole::Unified, "a", "generic");
    ControlledPeer unknown("unknown", 4, ServingRole::Unified, "c", "unregistered");
    auto cfg = test_router_config();
    SUBCASE("Each model uses its own template") {
        router::RouterRuntime router(cfg);
        router.start();
        first.connect(router);
        other.connect(router);
        REQUIRE(wait_until([&] { return router.ready(); }));
        for (const auto& [model, family] :
             {std::pair{"a", "qwen"}, std::pair{"b", "generic"}}) {
            const auto body = std::string(R"({"input":"Hi","model":")") + model + R"("})";
            const auto reply = http_call(router.port(), "POST", "/v1/responses/input_tokens", body);
            REQUIRE(reply.status == 200);
            const auto fe = frontend::FrontendRegistry::instance().get(family).create({});
            const auto request = protocol::parse_openai_responses_request(body);
            CHECK(json::Doc::parse(reply.body).ptr("/input_tokens").as_u64() ==
                  fe->prepare_prompt(request).token_ids.size());
        }
        router.stop();
    }
    SUBCASE("Family is part of each replica contract") {
        ControlledPeer* rejected = &conflict;
        SUBCASE("Same model, different family") {}
        SUBCASE("Unknown family") { rejected = &unknown; }
        SUBCASE("Explicit family constraint") {
            cfg.required_frontend_family = "qwen";
            rejected = &other;
        }
        router::RouterRuntime router(cfg);
        router.start();
        first.connect(router);
        REQUIRE(wait_until([&] { return router.ready(); }));
        rejected->connect(router);
        REQUIRE(wait_until([&] {
            return json::Doc::parse(http_call(router.port(), "GET", "/obs/snapshot").body)
                       .ptr("/requests/mux_errors").as_u64() > 0;
        }));
        CHECK_FALSE(router.ready());
        router.stop();
    }
}

TEST_CASE("PD max_tokens=1 without a prefill sample still waits for Decode") {
    ControlledPeer p("p", 11, ServingRole::PrefillOnly, "m");
    ControlledPeer d("d", 21, ServingRole::DecodeOnly, "m");
    router::RouterRuntime router(test_router_config(),
                                 frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    p.connect(router);
    d.connect(router);
    REQUIRE(wait_until([&] { return router.ready(); }));
    auto request = std::async(std::launch::async, [&] {
        return http_call(router.port(), "POST", "/v1/completions",
                         R"({"prompt":"abc","max_tokens":1,"model":"m"})");
    });
    p.export_lease(7);
    (void)p.next(net::MuxTag::BindLeasePeer);
    auto frame        = d.next(net::MuxTag::DecodeImportRequest);
    const auto decode = serve::decode_mux_decode_req(frame.payload);
    CHECK_FALSE(decode.first_token);
    CHECK(decode.max_output_tokens == 1);
    d.reply(frame.header.stream_id, net::MuxTag::Imported);
    CHECK(p.released() == 7);
    serve::MuxTokenChunk chunk;
    chunk.tokens = {'Y'};
    d.reply(frame.header.stream_id, net::MuxTag::TokenChunk, serve::encode_mux_token_chunk(chunk));
    d.reply(frame.header.stream_id, net::MuxTag::StreamEnd,
            serve::encode_mux_stream_end({"length"}));
    auto response = request.get();
    REQUIRE(response.status == 200);
    CHECK(json::Doc::parse(response.body).ptr("/usage/completion_tokens").as_u64() == 1);
    router.stop();
}

TEST_CASE("Router releases a late prefill manifest after cancellation or timeout") {
    using net::MuxTag;
    ControlledPeer p("p", 11, ServingRole::PrefillOnly, "m");
    ControlledPeer d("d", 21, ServingRole::DecodeOnly, "m");
    auto cfg     = test_router_config();
    bool timeout = false;
    SUBCASE("Client disconnects") {}
    SUBCASE("Prefill expires") {
        cfg.upstream_timeout_ms = 100;
        timeout                 = true;
    }
    router::RouterRuntime router(cfg);
    router.start();
    p.connect(router);
    d.connect(router);
    REQUIRE(wait_until([&] { return router.ready(); }));
    const int fd      = start_import(router);
    const auto stream = p.next(MuxTag::PrefillRequest).header.stream_id;
    if (!timeout) cancel_client(fd);
    REQUIRE(p.next(MuxTag::Cancel).header.stream_id == stream);
    if (timeout) ::close(fd);
    p.manifest(stream, {.export_lease_id = 42, .expires_in_ms = 10000});
    CHECK(p.released() == 42);
    router.stop();
}

TEST_CASE("A late bridge manifest returns the only slot after the router loses its client") {
    using namespace std::chrono_literals;
    using net::MuxTag;

    struct BridgeBackend final : ScriptedCpuBackend {
        BridgeBackend() : ScriptedCpuBackend("") {}

        mutable std::atomic<bool> hold{false};
        mutable std::promise<void> publishing;
        std::promise<void> resume;
        std::future<void> resumed = resume.get_future();

        std::optional<model::PdInstanceLayout> pd_instance_layout() const override {
            // Hold manifest serialization after Serve has finished the request.
            if (hold.exchange(false)) {
                publishing.set_value();
                (void)resumed.wait_for(5s);
            }
            return std::nullopt;
        }
    } backend;

    auto cfg = make_serve_cfg("p", 11, ServingRole::PrefillOnly, "m");
    context::ContextSchema schema;
    schema.model_id     = cfg.model_id;
    schema.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 4096}};
    schema.state_image  = context::StateImageSpec{
        "tail", context::StatePersistence::HybridBoundedReplay, 16, 256, {}, 4096};
    cfg.engine.model_spec.context_schema   = context::compile_schema(schema);
    cfg.engine.model_spec.pd_handoff_mode  = model::PdHandoffMode::EncoderBridge;
    cfg.engine.model_spec.bridge_row_bytes = 256;
    cfg.engine.bridge_pool_slots           = 1;
    serve::ServingRuntime p(cfg, backend,
                            frontend::FrontendRegistry::instance().get("generic").create({}));
    ControlledPeer d("d", 21, ServingRole::DecodeOnly, "m", "generic");
    router::RouterRuntime router(test_router_config());
    p.start();
    router.start();
    add_worker(router, "p", p.port(), ServingRole::PrefillOnly, "m");
    d.connect(router, model::PdHandoffMode::EncoderBridge);
    REQUIRE(wait_until([&] { return router.ready(); }));

    backend.hold = true;
    const int fd = start_import(router);
    REQUIRE(backend.publishing.get_future().wait_for(3s) == std::future_status::ready);
    REQUIRE(p.pd_stats().active_export_leases == 1);
    cancel_client(fd);
    REQUIRE(wait_until([&] {
        return get_observation(router.port(), "/obs/snapshot")
                   .ptr("/requests/cancelled")
                   .as_u64() == 1;
    }));
    backend.resume.set_value();
    REQUIRE(wait_until(
        [&] { return p.export_leases_released() == 1 && p.pd_stats().active_export_leases == 0; }));

    auto retry = std::async(std::launch::async, [&] {
        return http_call(router.port(), "POST", "/v1/completions",
                         R"({"model":"m","prompt":"next","max_tokens":1})");
    });

    const auto stream = d.next(MuxTag::DecodeImportRequest).header.stream_id;
    d.reply(stream, MuxTag::Imported);
    d.reply(stream, MuxTag::TokenChunk, serve::encode_mux_token_chunk({{'Y'}}));
    d.reply(stream, MuxTag::StreamEnd, serve::encode_mux_stream_end({"length"}));
    const auto reply = retry.get();
    REQUIRE(reply.status == 200);
    CHECK(json::Doc::parse(reply.body).ptr("/choices/0/text").as_string() == "Y");
    CHECK(wait_until(
        [&] { return p.export_leases_released() == 2 && p.pd_stats().active_export_leases == 0; }));
    router.stop();
    p.stop();
}

TEST_CASE("Decode disconnect before import discards the abandoned prefill output") {
    using net::MuxTag;
    bool thinking = false;
    SUBCASE("Content") {}
    SUBCASE("Reasoning") { thinking = true; }
    for (const bool streaming : {false, true}) {
        CAPTURE(streaming);
        ControlledPeer p1("p1", 11, ServingRole::PrefillOnly, "m");
        ControlledPeer p2("p2", 12, ServingRole::PrefillOnly, "m");
        ControlledPeer d1("d1", 21, ServingRole::DecodeOnly, "m");
        ControlledPeer d2("d2", 22, ServingRole::DecodeOnly, "m");
        router::RouterRuntime router(test_router_config());
        router.start();
        for (auto peer : {&p1, &d1, &p2, &d2}) peer->connect(router);
        REQUIRE(wait_until([&] { return router.ready(); }));
        auto& routes = router.replica_router();
        REQUIRE(routes.set_draining("p2", true));
        REQUIRE(routes.set_draining("d2", true));
        auto request = std::async(std::launch::async, [&] {
            std::string body = R"({"model":"m","max_tokens":32,)";
            body += thinking ? R"("enable_thinking":true,)" : R"("enable_thinking":false,)";
            if (streaming) body += R"("stream":true,"stream_options":{"include_usage":true},)";
            body += R"("messages":[{"role":"user","content":"Hi"}]})";
            return http_call(router.port(), "POST", "/v1/chat/completions", body,
                             "X-NInfer-Metrics: 1\r\n");
        });

        const auto first = p1.next(MuxTag::PrefillRequest);
        p1.manifest(first.header.stream_id, {.export_lease_id      = 1,
                                             .expires_in_ms        = 10000,
                                             .first_token          = 'X',
                                             .cached_prompt_tokens = 1});
        (void)p1.next(MuxTag::BindLeasePeer);
        const auto abandoned = d1.next(MuxTag::DecodeImportRequest);
        REQUIRE(serve::decode_mux_decode_req(abandoned.payload).first_token == 'X');
        REQUIRE(routes.set_draining("p1", true));
        REQUIRE(routes.set_draining("p2", false));
        REQUIRE(routes.set_draining("d2", false));
        d1.disconnect();
        const auto dead = serve::decode_mux_disconnect(p1.next(MuxTag::DisconnectPeer).payload);
        CHECK(dead.active_lease_ids == std::vector<std::uint64_t>{1});

        const auto second = p2.next(MuxTag::PrefillRequest);
        p2.manifest(second.header.stream_id,
                    {.export_lease_id = 2, .expires_in_ms = 10000, .first_token = 'R'});
        (void)p2.next(MuxTag::BindLeasePeer);
        const auto imported = d2.next(MuxTag::DecodeImportRequest);
        REQUIRE(serve::decode_mux_decode_req(imported.payload).first_token == 'R');
        const auto stream = imported.header.stream_id;
        d2.reply(stream, MuxTag::Imported);
        CHECK(p2.released() == 2);
        const std::string_view tail = thinking ? "</think>OK" : "OK";
        const auto rounds           = static_cast<std::uint32_t>(tail.size());
        serve::MuxTokenChunk chunk;
        for (char ch : tail) chunk.tokens.push_back(ch);
        d2.reply(stream, MuxTag::TokenChunk, serve::encode_mux_token_chunk(chunk));
        serve::MuxStreamEnd end{"stop"};
        end.exec_stats = obs::MuxRequestExecStats{.decode_rounds = rounds};
        d2.reply(stream, MuxTag::StreamEnd, serve::encode_mux_stream_end(end));

        const auto response = request.get();
        INFO(response.body);
        REQUIRE(response.status == 200);
        const auto doc = streaming ? stream_metrics(response) : json::Doc::parse(response.body);
        const auto reasoning = thinking ? "R" : "";
        const auto content   = thinking ? "OK" : "ROK";
        if (streaming) {
            const auto output = parse_chat_sse(response.body);
            CHECK(output.saw_done);
            CHECK(output.reasoning == reasoning);
            CHECK(output.content == content);
        } else {
            CHECK(doc.ptr("/choices/0/message/reasoning_content").try_string().value_or("") ==
                  reasoning);
            CHECK(doc.ptr("/choices/0/message/content").as_string() == content);
        }
        const auto reasoning_tokens = doc.ptr("/usage/completion_tokens_details/reasoning_tokens");
        CHECK(reasoning_tokens.try_u64().value_or(0) == (thinking ? 1U : 0U));
        CHECK(doc.ptr("/usage/completion_tokens").as_u64() == 1 + rounds);
        const auto metrics = doc.ptr("/ninfer_metrics");
        CHECK(metrics.at("prefill_retries").as_u64() == 1);
        CHECK(metrics.at("prefill_instance_id").as_string() == "p2");
        CHECK(metrics.at("decode_instance_id").as_string() == "d2");
        CHECK(metrics.at("cached_prompt_tokens").as_u64() == 0);
        CHECK(metrics.at("reasoning_tokens").as_u64() == (thinking ? 1U : 0U));
        CHECK(metrics.at("completion_tokens").as_u64() == 1 + rounds);
        CHECK(metrics.at("committed_decode_tokens").as_u64() == rounds);
        CHECK(metrics.at("decode_rounds").as_u64() == rounds);
        router.stop();
    }
}

TEST_CASE("Router disconnect groups colliding leases by exporter and retains cancelled readers") {
    ControlledPeer p1("p1", 11, ServingRole::PrefillOnly, "m");
    ControlledPeer p2("p2", 12, ServingRole::PrefillOnly, "m");
    ControlledPeer d1("d1", 21, ServingRole::DecodeOnly, "m");
    ControlledPeer d2("d2", 22, ServingRole::DecodeOnly, "m");
    router::RouterRuntime router(test_router_config(),
                                         frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    for (auto peer : {&p1, &d1, &p2, &d2}) peer->connect(router);
    REQUIRE(wait_until([&] { return router.ready(); }));
    auto& routes = router.replica_router();
    REQUIRE(routes.set_draining("p2", true));
    REQUIRE(routes.set_draining("d2", true));
    const int a = start_import(router);
    p1.export_lease(1);
    (void)p1.next(net::MuxTag::BindLeasePeer);
    auto first         = d1.next(net::MuxTag::DecodeImportRequest);
    const std::vector<std::byte> caps1{std::byte{42}, std::byte{11}};
    CHECK(serve::decode_mux_decode_req(first.payload).prefill_transport_caps_blob == caps1);
    const int attached = start_import(router);
    p1.export_lease(2);
    (void)p1.next(net::MuxTag::BindLeasePeer);
    (void)d1.next(net::MuxTag::DecodeImportRequest);
    REQUIRE(routes.set_draining("p1", true));
    REQUIRE(routes.set_draining("d1", true));
    REQUIRE(routes.set_draining("p2", false));
    REQUIRE(routes.set_draining("d2", false));
    const int b = start_import(router);
    p2.export_lease(1);
    (void)p2.next(net::MuxTag::BindLeasePeer);
    auto second = d2.next(net::MuxTag::DecodeImportRequest);
    const std::vector<std::byte> caps2{std::byte{42}, std::byte{12}};
    CHECK(serve::decode_mux_decode_req(second.payload).prefill_transport_caps_blob == caps2);
    cancel_import(a, d1, first.header.stream_id);
    REQUIRE(routes.set_draining("p1", false));
    REQUIRE(routes.set_draining("d2", true)); // Keep failover from starting another prefill.
    REQUIRE(router.remove_worker("d1"));
    auto disc = serve::decode_mux_disconnect(p1.next(net::MuxTag::DisconnectPeer).payload);
    CHECK(disc.prefill_instance_id == 11);
    CHECK(disc.prefill_epoch == 111);
    CHECK(disc.instance_id == 21);
    CHECK(disc.incarnation_epoch == 121);
    std::ranges::sort(disc.active_lease_ids);
    CHECK(disc.active_lease_ids == std::vector<std::uint64_t>({1, 2}));
    ::close(attached);
    d2.reply(second.header.stream_id, net::MuxTag::Imported);
    CHECK(p2.released() == 1);
    d2.reply(second.header.stream_id, net::MuxTag::StreamEnd,
             serve::encode_mux_stream_end({"stop", 3}));
    ::close(b);
    router.stop();
}

TEST_CASE(
    "Cancelled imports retire on late acknowledgements and expiry without freeing readers early") {
    ControlledPeer p("p", 31, ServingRole::PrefillOnly, "m");
    ControlledPeer d("d", 32, ServingRole::DecodeOnly, "m");
    auto cfg                = test_router_config();
    cfg.max_tracked_imports = 1;
    router::RouterRuntime router(cfg, frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    p.connect(router);
    d.connect(router);
    REQUIRE(wait_until([&] { return router.ready(); }));
    std::uint64_t lease = 0;
    const auto cancel   = [&](std::uint64_t ttl) {
        const int fd = start_import(router);
        p.export_lease(++lease, ttl);
        (void)p.next(net::MuxTag::BindLeasePeer);
        auto frame = d.next(net::MuxTag::DecodeImportRequest);
        cancel_import(fd, d, frame.header.stream_id);
        return frame.header.stream_id;
    };
    for (const auto tag : {net::MuxTag::Imported, net::MuxTag::StreamEnd, net::MuxTag::Error,
                           net::MuxTag::Cancel, net::MuxTag::Imported}) {
        const auto stream = cancel(5000);
        if (lease == 1) {
            auto blocked = std::async(std::launch::async, [&] {
                return http_call(router.port(), "POST", "/v1/completions", R"({"prompt":"xyz"})");
            });
            p.export_lease(100);
            CHECK(blocked.get().status == 503);
            CHECK(p.released() == 100);
        }
        std::vector<std::byte> payload;
        if (tag == net::MuxTag::StreamEnd) payload = serve::encode_mux_stream_end({"cancelled"});
        if (tag == net::MuxTag::Error) payload = serve::encode_mux_error({500, "cancelled", ""});
        d.reply(stream, tag, std::move(payload));
        CHECK(p.released() == lease);
    }
    (void)cancel(150);
    REQUIRE(wait_until(
        [&] { return router.replica_router().snapshot()->replicas.front().router_leases == 0; }));
    const auto last = cancel(5000);
    d.reply(last, net::MuxTag::Imported);
    CHECK(p.released() == lease);
    router.stop();
}

TEST_CASE("Decode retry consumes the original lease budget and refuses expired exports") {
    ControlledPeer p("p", 41, ServingRole::PrefillOnly, "m");
    ControlledPeer d1("d1", 42, ServingRole::DecodeOnly, "m");
    ControlledPeer d2("d2", 43, ServingRole::DecodeOnly, "m");
    router::RouterRuntime router(test_router_config(),
                                         frontend::FrontendRegistry::instance().get("qwen").create({}));
    router.start();
    for (auto peer : {&p, &d1, &d2}) peer->connect(router);
    REQUIRE(wait_until([&] { return router.ready(); }));
    const auto request = [&] {
        return http_call(router.port(), "POST", "/v1/completions", R"({"prompt":"abc"})");
    };
    auto initial = std::async(std::launch::async, request);
    p.export_lease(1, 0);
    CHECK(initial.get().status == 504);
    CHECK(p.released() == 1);
    auto retry = std::async(std::launch::async, request);
    p.manifest(p.next(net::MuxTag::PrefillRequest).header.stream_id,
               {.export_lease_id = 2, .expires_in_ms = 1000, .first_token = 'A'});
    (void)p.next(net::MuxTag::BindLeasePeer);
    auto first        = d1.next(net::MuxTag::DecodeImportRequest);
    const auto budget = serve::decode_mux_decode_req(first.payload).lease_expires_in_ms;
    CHECK(budget <= 1000);
    CHECK(budget > 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const auto busy = serve::encode_mux_error({503, "decode_import_busy", "busy"});
    d1.reply(first.header.stream_id, net::MuxTag::Error, busy);
    (void)p.next(net::MuxTag::BindLeasePeer);
    auto next            = d2.next(net::MuxTag::DecodeImportRequest);
    const auto remaining = serve::decode_mux_decode_req(next.payload).lease_expires_in_ms;
    CHECK(remaining > 0);
    CHECK(remaining + 35 < budget);
    d2.reply(next.header.stream_id, net::MuxTag::Imported);
    d2.reply(next.header.stream_id, net::MuxTag::StreamEnd, serve::encode_mux_stream_end({"stop"}));
    const auto response = retry.get();
    REQUIRE(response.status == 200);
    CHECK(json::Doc::parse(response.body).ptr("/choices/0/text").as_string() == "A");
    CHECK(p.released() == 2);
    auto expired = std::async(std::launch::async, request);
    p.export_lease(3, 100);
    (void)p.next(net::MuxTag::BindLeasePeer);
    auto delayed = d1.next(net::MuxTag::DecodeImportRequest);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    d1.reply(delayed.header.stream_id, net::MuxTag::Error, busy);
    CHECK(expired.get().status == 504);
    CHECK(p.released() == 3);
    router.stop();
}

TEST_CASE("A queued decode cannot start a pull after the forwarded lease lifetime") {
    using namespace std::chrono_literals;
    ScriptedCpuBackend backend("unused");
    auto cfg                  = make_serve_cfg("delayed", 63, ServingRole::DecodeOnly);
    cfg.frontend_threads      = 1;
    cfg.telemetry_interval_ms = 50;
    std::promise<void> gate;
    auto ready          = gate.get_future();
    cfg.multimodal_hook = [&](const auto&, auto&, auto&) { (void)ready.wait_for(3s); };
    serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
    worker.start();
    std::promise<serve::MuxErrorPayload> rejected;
    std::atomic<bool> registered{false};
    net::MuxClient client;
    auto session       = client.connect("127.0.0.1", worker.port());
    const auto blocker = session->allocate_stream_id();
    const auto pending = session->allocate_stream_id();
    session->set_callbacks(
        [&](net::MuxFrame frame) {
            if (frame.header.tag == net::MuxTag::TelemetryDelta) {
                if (serve::decode_mux_telemetry(frame.payload).telemetry.active_requests)
                    registered.store(true);
            } else if (frame.header.stream_id == pending &&
                       frame.header.tag == net::MuxTag::Error) {
                rejected.set_value(serve::decode_mux_error(frame.payload));
            }
        },
        [](std::string) {});
    session->start();

    // Hold the sole frontend thread in a media count, then wait until telemetry
    // proves the following decode has reached the worker before consuming its TTL.
    serve::MuxDecodeRequest count;
    count.count_only        = true;
    count.is_unified_direct = true;
    count.media_refs.push_back({"image", "unused"});
    REQUIRE(session->send_frame(blocker, net::MuxTag::UnifiedRequest,
                                serve::encode_mux_decode_req(count)));
    serve::MuxDecodeRequest decode;
    decode.prefill_instance_id = 61;
    decode.prefill_epoch       = 1;
    decode.export_lease_id     = 9;
    decode.prompt_tokens       = {1, 2, 3};
    decode.lease_expires_in_ms = 30;
    model::PdInstanceLayout layout;
    layout.topology              = model::build_topology({});
    decode.prefill_layout_blob   = model::encode_pd_instance_layout(layout);
    decode.context_manifest_blob = model::encode_pd_context_manifest({});
    REQUIRE(session->send_frame(pending, net::MuxTag::DecodeImportRequest,
                                serve::encode_mux_decode_req(decode)));
    CHECK(wait_until([&] { return registered.load(); }, 1s));
    std::this_thread::sleep_for(40ms);
    gate.set_value();
    auto error = rejected.get_future();
    REQUIRE(error.wait_for(2s) == std::future_status::ready);
    CHECK(error.get().error_type == "lease_expired");
    CHECK(worker.pd_stats().imports_started == 0);
    session->close();
    worker.stop();
}

TEST_CASE(
    "Direct and routed generation use expanded capacity, bounded prompts and API request IDs") {
    enum class Route { Direct, Unified, Split };
    for (auto route : {Route::Direct, Route::Unified, Route::Split}) {
        CAPTURE(static_cast<int>(route));
        ScriptedCpuBackend backend("XYZ", 0, false, true), decode("YZ");
        auto role = route == Route::Split ? ServingRole::PrefillOnly : ServingRole::Unified;
        auto cfg  = make_serve_cfg("worker", 101, role, "model");
        cfg.engine.model_spec.max_context_tokens = 32;
        auto dcfg = make_serve_cfg("decode", 102, ServingRole::DecodeOnly, "model");
        dcfg.engine.model_spec.max_context_tokens = 32;
        frontend::TextFrontendConfig fe;
        fe.model_id                          = "model";
        fe.default_chat_template_kwargs_json = R"({"enable_thinking":false})";
        serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fe));
        serve::ServingRuntime d(dcfg, decode, frontend::FrontendRegistry::instance().get("qwen").create(fe));
        worker.start();
        router::RouterRuntime router(test_router_config(),
                                             frontend::FrontendRegistry::instance().get("qwen").create(fe));
        if (route != Route::Direct) {
            router.start();
            add_worker(router, "worker", worker.port(), role, "model");
            if (route == Route::Split) {
                d.start();
                add_worker(router, "decode", d.port(), ServingRole::DecodeOnly, "model");
            }
            REQUIRE(wait_until([&] { return router.ready(); }));
        }
        const auto port = route == Route::Direct ? worker.port() : router.port();
        for (const auto length : {32U, 31U, 33U}) {
            CAPTURE(length);
            auto response = http_call(port, "POST", "/v1/completions",
                                      R"({"model":"model","max_tokens":2,"prompt":")" +
                                          std::string(length, 'x') + R"("})");
            INFO(response.body);
            CHECK(response.headers.find("x-request-id: ") != std::string::npos);
            auto doc = json::Doc::parse(response.body);
            if (length > 32) {
                REQUIRE(response.status == 400);
                CHECK(doc.ptr("/error/code").as_string() == "context_length_exceeded");
            } else {
                REQUIRE(response.status == 200);
                CHECK(doc.ptr("/usage/prompt_tokens").as_u64() == length);
                CHECK(doc.ptr("/usage/completion_tokens").as_u64() == 33 - length);
                CHECK(doc.ptr("/choices/0/finish_reason").as_string() == "length");
                CHECK(d.pd_stats().imports_started ==
                      (route == Route::Split && length == 31 ? 1 : 0));
                const auto& decoder = route == Route::Split ? decode : backend;
                CHECK(decoder.last_decode_offset.load() == (length == 31 ? 31U : 0U));
            }
        }
        for (auto path : {"/v1/chat/completions", "/v1/completions", "/v1/responses",
                          "/v1/responses/input_tokens"}) {
            const std::string_view endpoint = path;
            const auto body =
                endpoint == "/v1/chat/completions"
                    ? R"({"model":"unknown","messages":[{"role":"user","content":"hi"}]})"
                : endpoint == "/v1/completions" ? R"({"model":"unknown","prompt":"hi"})"
                                                : R"({"model":"unknown","input":"hi"})";
            const auto response = http_call(port, "POST", path, body);
            REQUIRE(response.status == 404);
            CHECK(response.headers.find("x-request-id: ") != std::string::npos);
            auto doc = json::Doc::parse(response.body);
            CHECK(doc.ptr("/error/code").as_string() == "model_not_found");
            CHECK(doc.ptr("/error/param").as_string() == "model");
        }
        const auto bad = http_call(port, "POST", "/v1/messages", "{");
        REQUIRE(bad.status == 400);
        const auto err = json::Doc::parse(bad.body);
        CHECK(err.ptr("/type").as_string() == "error");
        const auto request_id = err.ptr("/request_id").as_string();
        CHECK_FALSE(request_id.empty());
        CHECK(bad.headers.find("request-id: " + std::string(request_id)) != std::string::npos);
        const auto count = http_call(
            port, "POST", "/v1/responses/input_tokens",
            R"({"model":"model","input":"A long prompt which exceeds the context limit yet should be counted in full."})");
        REQUIRE(count.status == 200);
        CHECK(json::Doc::parse(count.body).ptr("/input_tokens").as_u64() > 32);
        if (route != Route::Direct) router.stop();
        if (route == Route::Split) d.stop();
        worker.stop();
    }
}

TEST_CASE("Queue rejection and timeout precede SSE headers while admitted clients get heartbeats") {
    using namespace std::chrono_literals;
    ScriptedCpuBackend backend("X", 0, true, true);
    auto cfg                            = make_serve_cfg("queue", 201, ServingRole::Unified);
    cfg.engine.scheduler.max_batch_size = 1;
    cfg.engine.max_pending_requests     = 1;
    cfg.engine.pending_queue_timeout_ns = 500'000'000;
    cfg.sse_heartbeat_interval_ms       = 10;
    serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
    worker.start();
    const std::string body = R"({"prompt":"a","max_tokens":1,"stream":true})";
    const auto send = [&] { return http_call(worker.port(), "POST", "/v1/completions", body); };
    auto active     = std::async(std::launch::async, send);
    REQUIRE(wait_until([&] { return !backend.prefill_ends().empty(); }));
    auto queued = std::async(std::launch::async, send);
    CHECK(wait_until([&] { return worker.engine_stats().queued_requests == 1; }, 350ms));
    auto rejected = send();
    CHECK(rejected.status == 503);
    CHECK(rejected.body.find("overloaded") != std::string::npos);
    CHECK(rejected.headers.find("x-request-id: ") != std::string::npos);
    auto expired = queued.get();
    CHECK(expired.status == 504);
    CHECK(expired.body.find("queue_timeout") != std::string::npos);
    CHECK(expired.headers.find("text/event-stream") == std::string::npos);
    backend.set_stall(false);
    auto first = active.get();
    CHECK(first.status == 200);
    CHECK(first.body.find(": keep-alive\n\n") != std::string::npos);
    CHECK(first.clean_chunked_eof);
    worker.stop();
}

TEST_CASE(
    "Admitted SSE heartbeats detect disconnects during prefill and live failures end cleanly") {
    using namespace std::chrono_literals;
    for (bool routed : {false, true}) {
        CAPTURE(routed);
        auto cfg                       = make_serve_cfg("u", 307, ServingRole::Unified);
        cfg.sse_heartbeat_interval_ms  = 10;
        auto rcfg                      = test_router_config();
        rcfg.sse_heartbeat_interval_ms = 10;
        ScriptedCpuBackend backend("ABC", 0, true, true);
        backend.fail_decode = true;
        serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
        worker.start();
        router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create({}));
        if (routed) {
            router.start();
            add_worker(router, "u", worker.port(), ServingRole::Unified, cfg.model_id);
            REQUIRE(wait_until([&] { return router.ready(); }));
        }
        const auto port        = routed ? router.port() : worker.port();
        const int fd           = connect_tcp(port);
        const std::string body = R"({"stream":true,"prompt":"client","max_tokens":4})";
        write_all(fd, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: "
                      "close\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
        std::string data;
        for (int i = 0; i < 8 && data.find(": keep-alive\n\n") == data.npos; ++i) {
            char buf[1024];
            const auto got = ::recv(fd, buf, sizeof(buf), 0);
            if (got <= 0) break;
            data.append(buf, static_cast<std::size_t>(got));
        }
        CHECK(data.find(": keep-alive\n\n") != data.npos);
        ::close(fd);
        std::this_thread::sleep_for(100ms);
        backend.set_stall(false);
        CHECK(wait_until([&] { return worker.engine_stats().active_requests == 0; }));
        CHECK(worker.ready());
        const auto error = http_call(port, "POST", "/v1/completions", body);
        INFO(error.body);
        REQUIRE(error.status == 200);
        CHECK(error.headers.find("x-request-id: ") != std::string::npos);
        CHECK(error.body.find("event: error") != std::string::npos);
        CHECK(error.body.find("simulated decode failure") != std::string::npos);
        CHECK(error.clean_chunked_eof);
        if (routed) router.stop();
        worker.stop();
    }
}

TEST_CASE("Mux cancellation during asynchronous media preparation never reaches the engine") {
    using namespace std::chrono_literals;
    ScriptedCpuBackend backend("X");
    auto cfg = make_serve_cfg("u", 401, ServingRole::Unified);
    std::promise<void> entered, gate;
    auto open            = gate.get_future();
    cfg.frontend_threads = 1;
    cfg.multimodal_hook  = [&](const auto&, auto& prompt, auto&) {
        entered.set_value();
        (void)open.wait_for(3s);
        prompt.token_ids.assign(30, 42);
    };
    serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
    worker.start();
    net::MuxClient client;
    auto session   = client.connect("127.0.0.1", worker.port());
    const auto sid = session->allocate_stream_id();
    std::promise<serve::MuxErrorPayload> reply;
    auto result = reply.get_future();
    session->set_callbacks(
        [&](net::MuxFrame frame) {
            if (frame.header.stream_id == sid && frame.header.tag == net::MuxTag::Error)
                reply.set_value(serve::decode_mux_error(frame.payload));
        },
        [](std::string) {});
    session->start();
    serve::MuxDecodeRequest request;
    request.is_unified_direct = true;
    request.media_refs.push_back({"image", "unused"});
    REQUIRE(session->send_frame(sid, net::MuxTag::UnifiedRequest,
                                serve::encode_mux_decode_req(request)));
    REQUIRE(entered.get_future().wait_for(1s) == std::future_status::ready);
    REQUIRE(session->send_cancel(sid));
    CHECK(result.wait_for(1s) == std::future_status::ready);
    gate.set_value();
    if (result.wait_for(0ms) == std::future_status::ready) CHECK(result.get().http_status == 499);
    session->close();
    worker.stop();
    CHECK(backend.prefill_ends().empty());
}

TEST_CASE(
    "Anthropic first SSE event agrees with expanded cached usage and worker errors stay typed") {
    for (const auto role : {ServingRole::Unified, ServingRole::PrefillOnly}) {
        CAPTURE(static_cast<int>(role));
        ScriptedCpuBackend backend("X", 0, false, true), decode("Y");
        auto cfg            = make_serve_cfg("v", 700, role);
        cfg.multimodal_hook = [](const auto&, frontend::PreparedPrompt& prompt, auto&) {
            if (prompt.media_refs.front().uri == "large")
                throw RequestError(RequestErrorKind::MediaBudgetExceeded, "image too large",
                                   "/image");
            prompt.token_ids.assign(513, 'x');
            prompt.mm_tags = {{0, {5, 9}}};
        };
        serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
        serve::ServingRuntime d(make_serve_cfg("d", 701, ServingRole::DecodeOnly), decode,
                                frontend::FrontendRegistry::instance().get("qwen").create({}));
        worker.start();
        router::RouterRuntime router(test_router_config(),
                                             frontend::FrontendRegistry::instance().get("qwen").create({}));
        router.start();
        std::vector<std::uint16_t> ports{router.port()};
        add_worker(router, "v", worker.port(), role, cfg.model_id);
        if (role == ServingRole::PrefillOnly) {
            d.start();
            add_worker(router, "d", d.port(), ServingRole::DecodeOnly, cfg.model_id);
        } else {
            ports.push_back(worker.port());
        }
        REQUIRE(wait_until([&] { return router.ready(); }));
        for (const auto port : ports) {
            const auto ask = [&](bool stream) {
                return http_call(
                    port, "POST", "/v1/messages",
                    std::string(R"({"model":"alias","max_tokens":1,"stream":)") +
                        (stream ? "true" : "false") +
                        R"(,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/image"}}]}]})");
            };
            const auto first = ask(false);
            INFO(first.body);
            REQUIRE(first.status == 200);
            const auto warm = ask(false);
            REQUIRE(warm.status == 200);
            const auto usage  = json::Doc::parse(warm.body);
            const auto cached = usage.ptr("/usage/cache_read_input_tokens").as_u64();
            CHECK(cached == 512);
            const auto streamed = ask(true);
            REQUIRE(streamed.status == 200);
            CHECK(streamed.headers.find("\r\nrequest-id: ") != std::string::npos);
            auto data = streamed.body.find("event: message_start\ndata: ");
            REQUIRE(data != std::string::npos);
            data = streamed.body.find("data: ", data) + 6;
            auto start =
                json::Doc::parse(streamed.body.substr(data, streamed.body.find('\n', data) - data));
            CHECK(start.ptr("/message/usage/cache_read_input_tokens").as_u64() == cached);
            CHECK(start.ptr("/message/usage/input_tokens").as_u64() ==
                  usage.ptr("/usage/input_tokens").as_u64());
            const auto bad = http_call(
                port, "POST", "/v1/chat/completions",
                R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":"large"}]}]})");
            INFO(bad.body);
            REQUIRE(bad.status == 400);
            const auto err = json::Doc::parse(bad.body);
            CHECK(err.ptr("/error/code").as_string() == "media_budget_exceeded");
            CHECK(err.ptr("/error/param").as_string() == "image");
        }
        router.stop();
        if (role == ServingRole::PrefillOnly) d.stop();
        worker.stop();
    }
}

TEST_CASE(
    "Prepared thinking budgets fail on insufficient KV or missing compiler before submission") {
    class BudgetFrontend final : public frontend::TextFrontend {
        std::unique_ptr<frontend::TextFrontend> base = frontend::FrontendRegistry::instance().get("qwen").create({});
    public:
        std::string_view family_name() const noexcept override { return "qwen"; }

        std::string_view model_id() const noexcept override { return "model"; }

        frontend::PreparedPrompt
        prepare_prompt(const protocol::CanonicalRequest& req,
                       const frontend::PrepareOptions& options) const override {
            auto result                   = base->prepare_prompt(req, options);
            result.thinking_budget        = 2;
            result.reasoning_close_tokens = {1, 2};
            if (options.max_prompt_tokens && result.token_ids.size() >= options.max_prompt_tokens) {
                result.token_ids.clear();
                result.truncated_prompt_budget = true;
            }
            return result;
        }

        std::unique_ptr<frontend::StreamingOutputDecoder>
        create_output_decoder(const protocol::CanonicalRequest& req,
                              const frontend::PreparedPrompt* prompt) const override {
            return base->create_output_decoder(req, prompt);
        }
    };

    auto cfg = make_serve_cfg("u", 902, ServingRole::Unified, "model");
    cfg.engine.model_spec.max_context_tokens = 8;
    ScriptedCpuBackend backend("X");
    serve::ServingRuntime worker(cfg, backend, std::make_unique<BudgetFrontend>());
    worker.start();
    router::RouterRuntime router(test_router_config(), std::make_unique<BudgetFrontend>());
    router.start();
    add_worker(router, "u", worker.port(), ServingRole::Unified, "model");
    REQUIRE(wait_until([&] { return router.ready(); }));
    for (auto port : {worker.port(), router.port()}) {
        for (auto n : {4, 6, 9}) {
            CAPTURE(n);
            const auto reply = http_call(port, "POST", "/v1/completions",
                                         R"({"model":"model","prompt":")" + std::string(n, 'x') +
                                             R"(","max_tokens":6})");
            INFO(reply.body);
            REQUIRE(reply.status == 400);
            auto doc = json::Doc::parse(reply.body);
            CHECK(doc.ptr("/error/code").as_string() ==
                  (n > 8 ? "context_length_exceeded" : "thinking_budget_capacity_insufficient"));
            if (n == 4) CHECK(reply.body.find("grammar compiler") != reply.body.npos);
            if (n == 9) CHECK(reply.body.find(">= 9") != reply.body.npos);
        }
    }
    CHECK(backend.prefill_ends().empty());
    router.stop();
    worker.stop();
}

TEST_CASE("Thinking budget forces reasoning closure across direct, unified, and P/D routes") {
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.emplace_back();
    text::GrammarCompiler compiler(std::move(vocab), {256}, 4 * 1024 * 1024);

    enum class Route { Direct, Unified, Split };
    for (const auto route : {Route::Direct, Route::Unified, Route::Split}) {
        CAPTURE(static_cast<int>(route));
        ScriptedCpuBackend prefill("RRROK", 0, false, true);
        prefill.obey_grammar_mask = true;
        ScriptedCpuBackend decode("RROK", 0, false, false);
        decode.obey_grammar_mask = true;
        const auto wrole =
            route == Route::Split ? ServingRole::PrefillOnly : ServingRole::Unified;
        auto wcfg = make_serve_cfg("w", 910, wrole, "qwen3-test");
        auto dcfg = make_serve_cfg("d", 911, ServingRole::DecodeOnly, "qwen3-test");
        frontend::TextFrontendConfig fcfg;
        fcfg.model_id = "qwen3-test";
        serve::ServingRuntime worker(wcfg, prefill, frontend::FrontendRegistry::instance().get("qwen").create(fcfg),
                                     &compiler);
        serve::ServingRuntime dec(dcfg, decode, frontend::FrontendRegistry::instance().get("qwen").create(fcfg), &compiler);
        worker.start();
        router::RouterRuntime router(test_router_config(),
                                             frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
        if (route != Route::Direct) {
            router.start();
            add_worker(router, "w", worker.port(), wrole, "qwen3-test");
            if (route == Route::Split) {
                dec.start();
                add_worker(router, "d", dec.port(), ServingRole::DecodeOnly, "qwen3-test");
            }
            REQUIRE(wait_until([&] { return router.ready(); }));
        }
        const auto port  = route == Route::Direct ? worker.port() : router.port();
        const auto reply = http_call(
            port, "POST", "/v1/chat/completions",
            R"({"model":"qwen3-test","thinking_budget":3,"max_tokens":32,"messages":[{"role":"user","content":"Hi"}]})");
        INFO(reply.body);
        REQUIRE(reply.status == 200);
        const auto doc = json::Doc::parse(reply.body);
        // Qwen3 closes with canonical "\n</think>\n\n"; parser splits at "</think>".
        CHECK(doc.ptr("/choices/0/message/reasoning_content").as_string() == "RRR\n");
        CHECK(doc.ptr("/choices/0/message/content").as_string() == "OK");
        CHECK(doc.ptr("/usage/completion_tokens").as_u64() == 16);
        if (route != Route::Direct) router.stop();
        if (route == Route::Split) dec.stop();
        worker.stop();
    }
}

TEST_CASE("Router admission queue absorbs 1P2D prefill burst without 503 and enforces cap/timeout") {
    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "qwen3-q";

    ScriptedCpuBackend p_be("A");
    p_be.set_stall(true);
    ScriptedCpuBackend d0_be("ok0");
    ScriptedCpuBackend d1_be("ok1");

    auto pcfg = make_serve_cfg("p0-q", 920, ServingRole::PrefillOnly, "qwen3-q");
    pcfg.engine.scheduler.max_batch_size = 1;
    pcfg.telemetry_interval_ms           = 20;
    auto d0cfg = make_serve_cfg("d0-q", 921, ServingRole::DecodeOnly, "qwen3-q");
    d0cfg.engine.scheduler.max_batch_size = 4;
    d0cfg.telemetry_interval_ms           = 20;
    auto d1cfg = make_serve_cfg("d1-q", 922, ServingRole::DecodeOnly, "qwen3-q");
    d1cfg.engine.scheduler.max_batch_size = 4;
    d1cfg.telemetry_interval_ms           = 20;

    serve::ServingRuntime p_w(pcfg, p_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    serve::ServingRuntime d0_w(d0cfg, d0_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    serve::ServingRuntime d1_w(d1cfg, d1_be, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    p_w.start();
    d0_w.start();
    d1_w.start();

    auto rcfg = test_router_config();
    rcfg.model_id                   = "qwen3-q";
    rcfg.upstream_timeout_ms        = 5000;
    rcfg.max_pending_admissions     = 2;
    rcfg.admission_queue_timeout_ms = 5000;
    router::RouterRuntime router(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router.start();
    add_worker(router, "p0-q", p_w.port(), ServingRole::PrefillOnly, "qwen3-q");
    add_worker(router, "d0-q", d0_w.port(), ServingRole::DecodeOnly, "qwen3-q");
    add_worker(router, "d1-q", d1_w.port(), ServingRole::DecodeOnly, "qwen3-q");
    REQUIRE(wait_until([&] { return router.ready(); }));

    const std::string body = R"({"model":"qwen3-q","prompt":"hi","max_tokens":2})";
    const auto send = [&] { return http_call(router.port(), "POST", "/v1/completions", body); };

    // 1st request occupies p0's single prefill slot and stalls on p_be.
    auto r1 = std::async(std::launch::async, send);
    REQUIRE(wait_until([&] { return !p_be.prefill_ends().empty(); }));

    // 2nd and 3rd requests fit in max_pending_admissions=2 and wait cleanly.
    auto r2 = std::async(std::launch::async, send);
    auto r3 = std::async(std::launch::async, send);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // 4th request overflows max_pending_admissions=2 -> immediate HTTP 503.
    const auto r4 = send();
    CHECK(r4.status == 503);
    CHECK(r4.body.find("overloaded") != std::string::npos);

    // Release p_be stall -> r1, r2, r3 all drain cleanly with HTTP 200 and zero 503s!
    p_be.set_stall(false);
    CHECK(r1.get().status == 200);
    CHECK(r2.get().status == 200);
    CHECK(r3.get().status == 200);

    router.stop();

    // Also verify admission_queue_timeout_ms returns HTTP 504 queue_timeout.
    p_be.set_stall(true);
    rcfg.max_pending_admissions     = 2;
    rcfg.admission_queue_timeout_ms = 150;
    router::RouterRuntime router2(rcfg, frontend::FrontendRegistry::instance().get("qwen").create(fcfg));
    router2.start();
    add_worker(router2, "p0-q", p_w.port(), ServingRole::PrefillOnly, "qwen3-q");
    add_worker(router2, "d0-q", d0_w.port(), ServingRole::DecodeOnly, "qwen3-q");
    REQUIRE(wait_until([&] { return router2.ready(); }));

    const auto send2 = [&] { return http_call(router2.port(), "POST", "/v1/completions", body); };
    auto t1 = std::async(std::launch::async, send2);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    auto t2 = send2();
    CHECK(t2.status == 504);
    CHECK(t2.body.find("queue_timeout") != std::string::npos);

    p_be.set_stall(false);
    CHECK(t1.get().status == 200);

    router2.stop();
    d1_w.stop();
    d0_w.stop();
    p_w.stop();
}

TEST_CASE("Decode releases a rejected PD offer before retry and aborts the fallback on rejection") {
    using namespace std::chrono_literals;

    struct Backend final : model::ExecutionBackend {
        std::atomic<unsigned> offers{}, pending{}, aborted{};
        model::PdInstanceLayout layout;

        void submit_envelope(const model::CollectiveEnvelope&) override {}

        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override { return {}; }

        std::optional<model::PdInstanceLayout> pd_instance_layout() const override {
            return layout;
        }

        std::string
        pd_select_preferred_backend(context::StorageTier, std::span<const std::byte> caps,
                                    std::span<const std::string> excluded) const override {
            if (caps.size() != 1 || caps[0] != std::byte{91})
                throw std::runtime_error("missing caps");
            if (excluded.empty()) return "first";
            if (excluded.size() == 1 && excluded.front() == "first") return "second";
            throw std::runtime_error("incorrect fallback");
        }

        std::vector<std::byte> pd_prepare_connect_offer(std::uint32_t, const model::PdPeerHandle&,
                                                        const model::PdPeerHandle&,
                                                        context::StorageTier,
                                                        std::string_view filter) override {
            if (pending.load() || filter != (offers.load() ? "second" : "first"))
                throw std::runtime_error("previous offer still pending or wrong backend");
            ++pending;
            return {static_cast<std::byte>(++offers)};
        }

        void pd_abort_pending_offer(std::uint32_t rank, const model::PdPeerHandle& remote,
                                    context::StorageTier tier) override {
            if (rank == 0 && remote == model::PdPeerHandle{61, 1, 0} &&
                tier == context::StorageTier::Device) {
                --pending;
                ++aborted;
            }
        }
    } backend;

    backend.layout.topology = model::build_topology({});
    auto& ep                = backend.layout.rank_layouts.emplace_back();
    auto& track             = ep.tracks.emplace_back();
    track.name              = "main";
    auto& plane             = track.planes.emplace_back();
    plane.name              = "key";
    plane.logical_layers    = {0};
    plane.head_stride_bytes = plane.layer_stride_bytes = 64;
    plane.row_bytes                                    = 1;
    auto cfg = make_serve_cfg("receiver", 63, ServingRole::DecodeOnly);
    serve::ServingRuntime worker(cfg, backend, frontend::FrontendRegistry::instance().get("qwen").create({}));
    worker.start();
    std::promise<serve::MuxErrorPayload> rejected;
    auto result = rejected.get_future();
    net::MuxClient client;
    auto session = client.connect("127.0.0.1", worker.port());
    auto id      = session->allocate_stream_id();
    session->set_callbacks(
        [&](net::MuxFrame f) {
            if (f.header.tag == net::MuxTag::PdConnectReq) {
                auto req = serve::decode_mux_pd_connect_req(f.payload);
                serve::MuxPdConnectResp resp{};
                resp.connect_req_id      = req.connect_req_id;
                resp.prefill_instance_id = req.prefill_instance_id;
                resp.decode_instance_id  = req.decode_instance_id;
                resp.ok                  = false;
                resp.error               = "peer rejected";
                (void)session->send_frame(0, net::MuxTag::PdConnectResp,
                                          serve::encode_mux_pd_connect_resp(resp));
            } else if (f.header.tag == net::MuxTag::Error && f.header.stream_id == id)
                rejected.set_value(serve::decode_mux_error(f.payload));
        },
        [](std::string) {});
    session->start();
    serve::MuxDecodeRequest req;
    req.prefill_instance_id         = 61;
    req.prefill_epoch               = 1;
    req.export_lease_id             = 42;
    req.prompt_tokens               = {1, 2, 3};
    req.lease_expires_in_ms         = 10000;
    req.prefill_layout_blob         = model::encode_pd_instance_layout(backend.layout);
    req.prefill_transport_caps_blob = {std::byte{91}};
    req.context_manifest_blob       = model::encode_pd_context_manifest({});
    REQUIRE(session->send_frame(id, net::MuxTag::DecodeImportRequest,
                                serve::encode_mux_decode_req(req)));
    REQUIRE(result.wait_for(3s) == std::future_status::ready);
    CHECK(result.get().error_type == "decode_import_busy");
    CHECK(backend.offers.load() == 2);
    CHECK(backend.aborted.load() == 2);
    CHECK(backend.pending.load() == 0);
    CHECK(worker.pd_stats().imports_started == 0);
    session->close();
    worker.stop();
}

TEST_CASE("Router auto-discovers worker model IDs when model_id is omitted and returns 503 before connect") {
    auto rcfg                       = test_router_config();
    rcfg.model_id.clear();
    rcfg.require_frontend_bootstrap = true;
    rcfg.reconnect_base_ms          = 100;
    rcfg.reconnect_max_ms           = 200;

    router::RouterRuntime router(rcfg);
    router.start();

    // Register an unreachable auto-model worker first: router must stay not-ready and return 503 (not 404).
    auto prov = std::make_shared<router::StaticDiscoveryProvider>(std::vector<router::DiscoveredEndpoint>{
        {"pending-0", 1, "127.0.0.1", 1, ServingRole::Unified, "", {}, {}, 0, ""},
    });
    router.attach_discovery(prov);
    CHECK_FALSE(router.ready());
    const auto pre_resp = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen4_35b_a3b","messages":[{"role":"user","content":"Hi"}]})");
    CHECK(pre_resp.status == 503);

    ScriptedCpuBackend backend_a("A"), backend_b("B");
    auto start_worker = [](const std::string& id, std::uint64_t nid, const std::string& model,
                           ScriptedCpuBackend& backend) {
        auto scfg                            = make_serve_cfg(id, nid, ServingRole::Unified, model);
        scfg.frontend_bootstrap.tokenizer_json        = make_byte_bpe_tokenizer_json();
        scfg.frontend_bootstrap.tokenizer_config_json = "{}";
        scfg.frontend_bootstrap.chat_template_jinja   = "{{ messages[0].content }}";
        scfg.frontend_bootstrap.eos_token_ids         = {256};
        frontend::TextFrontendConfig fe;
        fe.model_id             = model;
        fe.chat_template_source = scfg.frontend_bootstrap.chat_template_jinja;
        fe.tokenizer            = std::make_shared<text::Tokenizer>(
            text::TokenizerResources{scfg.frontend_bootstrap.tokenizer_json, "{}", {}});
        auto srv = std::make_unique<serve::ServingRuntime>(
            scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fe));
        srv->start();
        return srv;
    };

    auto w_a = start_worker("u-a", 71, "qwen4_35b_a3b", backend_a);
    auto w_b = start_worker("u-b", 72, "qwen3_6_27b", backend_b);
    CHECK(prov->remove("pending-0"));
    prov->upsert({"u-a", 1, "127.0.0.1", w_a->port(), ServingRole::Unified, "", {}, {}, 0, ""});
    prov->upsert({"u-b", 1, "127.0.0.1", w_b->port(), ServingRole::Unified, "", {}, {}, 0, ""});
    REQUIRE(wait_until([&]() {
        if (!router.ready()) return false;
        const auto m = http_call(router.port(), "GET", "/v1/models");
        return m.status == 200 && m.body.find("qwen4_35b_a3b") != std::string::npos &&
               m.body.find("qwen3_6_27b") != std::string::npos;
    }));

    const auto stats = http_call(router.port(), "GET", "/obs/snapshot");
    REQUIRE(stats.status == 200);
    const auto sdoc = json::Doc::parse(stats.body);
    REQUIRE(sdoc.root().ptr("/instance/models").size() == 2U);
    CHECK(sdoc.root().ptr("/instance/models/0").as_string() == "qwen3_6_27b");
    CHECK(sdoc.root().ptr("/instance/models/1").as_string() == "qwen4_35b_a3b");

    // Known models succeed; unknown model returns 404 once all auto-model workers are connected.
    const auto ok_a = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen4_35b_a3b","messages":[{"role":"user","content":"Hi"}]})");
    CHECK(ok_a.status == 200);
    const auto ok_b = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"qwen3_6_27b","messages":[{"role":"user","content":"Hi"}]})");
    CHECK(ok_b.status == 200);
    const auto bad = http_call(
        router.port(), "POST", "/v1/chat/completions",
        R"({"model":"no-such-model","messages":[{"role":"user","content":"Hi"}]})");
    CHECK(bad.status == 404);

    router.stop();
    w_a->stop();
    w_b->stop();
}

TEST_CASE("MuxHello preserves KV block geometry and Router delegates multi-replica placement to engine") {
    // 1. Wire round-trip check for MuxHello KV block geometry fields.
    serve::MuxHello hello;
    hello.instance_id        = "w-geom";
    hello.frontend_family    = "qwen";
    hello.model_id           = "qwen3-test";
    hello.block_tokens       = 64;
    hello.kv_bytes_per_block = 3ULL * 1024 * 1024;
    hello.state_bytes        = 16ULL * 1024 * 1024;
    const auto decoded       = serve::decode_mux_hello(serve::encode_mux_hello(hello));
    CHECK(decoded.kv_bytes_per_block == hello.kv_bytes_per_block);
    CHECK(decoded.state_bytes == hello.state_bytes);

    // 2. Coupled 2-replica Unified worker behind Router: repeated identical prompts must hit the
    //    same warm replica via EngineCore::choose_replica() instead of blind round-robin misses.
    auto scfg = make_serve_cfg("u-dp2", 81, ServingRole::Unified, "qwen3-test");
    model::ParallelConfig pcfg;
    pcfg.dp_size                     = 2;
    pcfg.ep_size                     = 2; // Coupled 2-replica domain (replica_count == 2).
    scfg.engine.topology             = model::build_topology(pcfg);
    scfg.engine.model_spec.supports_exact_swa = false;
    scfg.engine.enable_prefix_cache  = true;
    scfg.engine.enable_decode_overlap = false;
    scfg.frontend_bootstrap.tokenizer_json        = make_byte_bpe_tokenizer_json();
    scfg.frontend_bootstrap.tokenizer_config_json = "{}";
    scfg.frontend_bootstrap.chat_template_jinja   = "{{ messages[0].content }}";
    scfg.frontend_bootstrap.eos_token_ids         = {256};

    ScriptedCpuBackend backend("OK");
    frontend::TextFrontendConfig fe_cfg;
    fe_cfg.model_id             = "qwen3-test";
    fe_cfg.chat_template_source = scfg.frontend_bootstrap.chat_template_jinja;
    fe_cfg.tokenizer            = std::make_shared<text::Tokenizer>(
        text::TokenizerResources{scfg.frontend_bootstrap.tokenizer_json, "{}", {}});
    serve::ServingRuntime worker(
        scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fe_cfg));
    worker.start();

    auto rcfg                       = test_router_config();
    rcfg.model_id                   = "qwen3-test";
    rcfg.require_frontend_bootstrap = true;
    router::RouterRuntime router(rcfg);
    router.start();
    router.register_worker(
        {"u-dp2", 1, "127.0.0.1", worker.port(), ServingRole::Unified, "qwen3-test", {}, {}, 0, ""});
    REQUIRE(wait_until([&] { return router.ready(); }));

    // Verify MuxHello KV block geometry propagated into ReplicaRouter snapshot.
    {
        const auto snap = router.replica_router().snapshot();
        REQUIRE(snap->replicas.size() == 1U);
        CHECK(snap->replicas.front().endpoint.kv_bytes_per_block == 65536U);
    }

    for (const auto flag : {R"("exact_swa":true)", R"("prompt_logprobs":0)",
                            R"("return_hidden_states":true)", R"("return_routed_experts":true)"}) {
        CAPTURE(flag);
        const auto response = http_call(
            router.port(), "POST", "/v1/chat/completions",
            std::string(R"({"model":"qwen3-test","messages":[{"role":"user","content":"hi"}],)") +
                flag + "}");
        CHECK(response.status == 422);
        CHECK(response.body.find("unsupported_capability") != std::string::npos);
    }

    const std::string prompt(64, 'A'); // 4 blocks (block_tokens = 16).
    const std::string body =
        std::string(R"({"model":"qwen3-test","max_tokens":2,"messages":[{"role":"user","content":")") +
        prompt + R"("}]})";

    for (int i = 0; i < 4; ++i) {
        const auto resp = http_call(router.port(), "POST", "/v1/chat/completions", body);
        REQUIRE(resp.status == 200);
        const auto doc = json::Doc::parse(resp.body);
        const auto cached =
            doc.root().ptr("/usage/prompt_tokens_details/cached_tokens").try_u64().value_or(0);
        if (i == 0) {
            CHECK(cached == 0U);
        } else {
            // Blind round-robin would miss on i==1 (and every alternate replica); EngineCore
            // replica-aware placement hits the warm replica on every repeat call!
            CHECK(cached >= 48U);
        }
    }

    router.stop();
    worker.stop();
}

TEST_CASE("Router prunes retired worker KV ABIs across rolling upgrades so live prefix routing stays active") {
    auto make_tagged_worker = [](const std::string& id, std::uint64_t nid, std::uint32_t abi_tag,
                                 ScriptedCpuBackend& backend) {
        auto scfg = make_serve_cfg(id, nid, ServingRole::Unified, "qwen3-roll");
        context::ContextSchema raw;
        raw.model_id     = "e2e_roll";
        raw.kv_abi_tag   = abi_tag;
        raw.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 65536}};
        scfg.engine.model_spec.context_schema         = context::compile_schema(raw);
        scfg.engine.enable_prefix_cache               = true;
        scfg.engine.enable_decode_overlap             = false;
        scfg.telemetry_interval_ms                    = 25;
        scfg.frontend_bootstrap.tokenizer_json        = make_byte_bpe_tokenizer_json();
        scfg.frontend_bootstrap.tokenizer_config_json = "{}";
        scfg.frontend_bootstrap.chat_template_jinja   = "{{ messages[0].content }}";
        scfg.frontend_bootstrap.eos_token_ids         = {256};

        frontend::TextFrontendConfig fe_cfg;
        fe_cfg.model_id             = "qwen3-roll";
        fe_cfg.chat_template_source = scfg.frontend_bootstrap.chat_template_jinja;
        fe_cfg.tokenizer            = std::make_shared<text::Tokenizer>(
            text::TokenizerResources{scfg.frontend_bootstrap.tokenizer_json, "{}", {}});
        auto srv = std::make_unique<serve::ServingRuntime>(
            scfg, backend, frontend::FrontendRegistry::instance().get("qwen").create(fe_cfg));
        srv->start();
        return srv;
    };

    auto rcfg                       = test_router_config();
    rcfg.model_id                   = "qwen3-roll";
    rcfg.require_frontend_bootstrap = true;
    router::RouterRuntime router(rcfg);
    router.start();

    // Roll through two retired KV ABIs (tags 1 and 2) before bringing up tag 3 workers.
    {
        ScriptedCpuBackend b1("1");
        auto w1 = make_tagged_worker("w-old-1", 91, 1U, b1);
        router.register_worker(
            {"w-old-1", 1, "127.0.0.1", w1->port(), ServingRole::Unified, "qwen3-roll", {}, {}, 0, ""});
        REQUIRE(wait_until([&] { return router.ready(); }));
        REQUIRE(router.remove_worker("w-old-1"));
        w1->stop();
    }
    {
        ScriptedCpuBackend b2("2");
        auto w2 = make_tagged_worker("w-old-2", 92, 2U, b2);
        router.register_worker(
            {"w-old-2", 1, "127.0.0.1", w2->port(), ServingRole::Unified, "qwen3-roll", {}, {}, 0, ""});
        REQUIRE(wait_until([&] { return router.ready(); }));
        REQUIRE(router.remove_worker("w-old-2"));
        w2->stop();
    }

    // Now register cold w-cold FIRST (wins tie-break by lower slot_id) and warm w-warm SECOND,
    // both on KV ABI tag 3. Warm w-warm directly so its PrefixDelta reaches Router.
    ScriptedCpuBackend bcold("COLD"), bwarm("WARM");
    auto w_cold = make_tagged_worker("w-cold", 93, 3U, bcold);
    auto w_warm = make_tagged_worker("w-warm", 94, 3U, bwarm);
    router.register_worker(
        {"w-cold", 1, "127.0.0.1", w_cold->port(), ServingRole::Unified, "qwen3-roll", {}, {}, 0, ""});
    router.register_worker(
        {"w-warm", 1, "127.0.0.1", w_warm->port(), ServingRole::Unified, "qwen3-roll", {}, {}, 0, ""});
    auto both_idle_and_funded = [&] {
        const auto snap = router.replica_router().snapshot();
        if (!router.ready() || snap->replicas.size() != 2U) return false;
        for (const auto& r : snap->replicas) {
            if (!r.telemetry.healthy || r.telemetry.device_avail_bytes == 0U ||
                r.telemetry.active_requests != 0U) {
                return false;
            }
        }
        return true;
    };
    REQUIRE(wait_until(both_idle_and_funded));

    const std::string prompt(64, 'Z'); // 4 blocks.
    const std::string body =
        std::string(R"({"model":"qwen3-roll","max_tokens":4,"messages":[{"role":"user","content":")") +
        prompt + R"("}]})";
    REQUIRE(http_call(w_warm->port(), "POST", "/v1/chat/completions", body).status == 200);
    REQUIRE(wait_until([&] {
        if (router.replica_router().prefix_index().total_entries() < 3U) return false;
        if (!both_idle_and_funded()) return false;
        const auto snap = router.replica_router().snapshot();
        for (const auto& r : snap->replicas) {
            if (r.endpoint.instance_id == "w-warm") {
                return r.telemetry.device_evictable_bytes > 0U;
            }
        }
        return false;
    }));

    // Router must score tag-3 prefix keys (not stale tags 1 & 2) and route to w-warm ("WARM").
    const auto routed = http_call(router.port(), "POST", "/v1/chat/completions", body);
    REQUIRE(routed.status == 200);
    const auto doc = json::Doc::parse(routed.body);
    CHECK(doc.root().ptr("/choices/0/message/content").as_string() == "WARM");
    CHECK(doc.root().ptr("/usage/prompt_tokens_details/cached_tokens").try_u64().value_or(0) >= 48U);

    router.stop();
    w_cold->stop();
    w_warm->stop();
}
