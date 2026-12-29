#include <doctest.h>

#include "ninfer/core/log.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/obs/collectors.h"
#include "ninfer/serve/mux_wire.h"
#include "ninfer/serve/server.h"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>

namespace {

using namespace ninfer;
using namespace std::chrono_literals;
using net::MuxTag;
using serve::MuxObsQueryKind;

constexpr auto kPrompt = R"({"model":"obs","prompt":"abc","max_tokens":4})";
constexpr auto kTrace  = "00-0123456789abcdef0123456789abcdef-abcdef0123456789-01";

bool eventually(auto predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    do {
        if (predicate()) return true;
        std::this_thread::sleep_for(5ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

// Hold completions independently of the runtime command queue, so that active
// queries and cancellation can be tested without timing a race against inference.
class Backend final : public model::ExecutionBackend {
public:
    std::atomic<bool> hold{false};
    std::atomic<bool> fail_decode{false};
    std::atomic<bool> timing{false};

    void set_step_timing_enabled(bool enabled) override { timing = enabled; }

    bool step_timing_enabled() const noexcept override { return timing; }

    void submit_envelope(const model::CollectiveEnvelope& env) override {
        for (const auto& cmd : env.replica_commands) {
            model::StepOutcome out;
            out.step_id                        = cmd.step_id;
            out.replica_id                     = cmd.replica_id;
            out.flight_slot                    = cmd.flight_slot;
            out.completed_epochs.compute_epoch = cmd.step_id;
            if (timing) {
                out.timing.present           = true;
                out.timing.gpu_active_ns     = 1400;
                out.timing.min_gpu_active_ns = 1000;
            }
            for (const auto& w : cmd.work) {
                if (!w.sample) continue;
                model::SequenceStepOutput token;
                token.request_id = w.request_id;
                token.seq_id     = w.seq_id;
                if (cmd.mode != model::StepMode::Decode || !fail_decode)
                    token.generated_tokens.push_back('x');
                out.outputs.push_back(std::move(token));
            }
            pending.push_back(std::move(out));
        }
    }

    std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
        if (hold) return {};
        std::vector<model::StepOutcome> result;
        result.swap(pending);
        for (auto& step : result) step.completed_ns = now_ns;
        return result;
    }

private:
    std::vector<model::StepOutcome> pending;
};

serve::ServingConfig config(ServingRole role = ServingRole::Unified) {
    serve::ServingConfig c;
    c.instance_id                     = "obs-worker";
    c.model_id                        = "obs";
    c.frontend_threads                = 2;
    c.http.io_threads                 = 1;
    c.status_log_interval_sec         = 0;
    c.telemetry_interval_ms           = 50;
    c.engine.initial_role             = role;
    c.engine.topology                 = model::build_topology({});
    c.engine.model_spec.vocab_size    = 257;
    c.engine.model_spec.eos_token_ids = {256};
    context::ContextSchema raw;
    raw.model_id     = "obs";
    raw.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 65536}};
    c.engine.model_spec.context_schema         = context::compile_schema(raw);
    c.engine.context_config.device_arena_bytes = 32ULL << 20;
    return c;
}

struct Socket {
    int fd                           = -1;
    Socket(const Socket&)            = delete;
    Socket& operator=(const Socket&) = delete;

    ~Socket() {
        if (fd >= 0) ::close(fd);
    }

    explicit Socket(std::uint16_t port) : fd(::socket(AF_INET, SOCK_STREAM, 0)) {
        REQUIRE(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_port        = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        REQUIRE(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    }

    void send(std::string path, std::string body = {}, std::string headers = {}, bool sse = false) {
        std::string wire =
            (body.empty() ? "GET " : "POST ") + path +
            " HTTP/1.1\r\nHost: localhost\r\nConnection: " + (sse ? "keep-alive" : "close") +
            "\r\n" + headers;
        if (!body.empty())
            wire +=
                "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\n";
        wire += "\r\n" + body;
        std::string_view pending(wire);
        while (!pending.empty()) {
            auto n = ::send(fd, pending.data(), pending.size(), MSG_NOSIGNAL);
            REQUIRE(n > 0);
            pending.remove_prefix(static_cast<std::size_t>(n));
        }
    }

    std::string read(std::string_view until = {}) const {
        std::string data;
        const auto deadline = std::chrono::steady_clock::now() + 4s;
        const auto complete = [&] {
            if (until.empty()) return false;
            const auto at = data.find(until);
            return at != data.npos && data.find("\n\n", at) != data.npos;
        };
        while (!complete()) {
            pollfd pfd{fd, POLLIN, 0};
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                deadline - std::chrono::steady_clock::now())
                                .count();
            REQUIRE(ms > 0);
            REQUIRE(::poll(&pfd, 1, static_cast<int>(ms)) > 0);
            char buf[8192];
            const auto n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            data.append(buf, static_cast<std::size_t>(n));
        }
        return data;
    }
};

struct Worker {
    Backend backend;
    serve::ServingRuntime server;

    explicit Worker(serve::ServingConfig cfg = config())
        : server(std::move(cfg), backend,
                 frontend::FrontendRegistry::instance().get("qwen").create(
                     frontend::TextFrontendConfig{})) {
        server.start();
    }

    std::string call(std::string path, std::string body = {}, int status = 200,
                     std::string headers = {}) const {
        Socket socket(server.port());
        socket.send(path, body, headers);
        const auto wire = socket.read();
        INFO(path << " " << wire.substr(0, 600));
        REQUIRE(wire.starts_with("HTTP/1.1 " + std::to_string(status) + " "));
        REQUIRE(wire.find("\r\n\r\n") != wire.npos);
        return wire.substr(wire.find("\r\n\r\n") + 4);
    }

    json::Doc get(std::string path) const { return json::Doc::parse(call(path)); }

    json::Doc snapshot() const { return get("/obs/snapshot"); }

    void toggle(bool enabled) const {
        const auto result =
            call("/admin/step-timing", enabled ? R"({"enabled":true})" : R"({"enabled":false})");
        CHECK(json::Doc::parse(result).root().at("step_timing_enabled").as_bool() == enabled);
        CHECK(backend.timing.load() == enabled);
        CHECK(snapshot().root().ptr("/step_timing/enabled").as_bool() == enabled);
    }

    void check_counts(std::uint64_t active, std::uint64_t completed, std::uint64_t cancelled,
                      std::uint64_t failed, std::uint64_t rejected) const {
        const auto doc     = snapshot();
        const auto r       = doc.root().at("requests");
        const auto metrics = call("/metrics");
        CHECK(r.at("active").as_u64() == active);
        CHECK(r.at("completed").as_u64() == completed);
        CHECK(r.at("cancelled").as_u64() == cancelled);
        CHECK(r.at("failed").as_u64() == failed);
        CHECK(r.at("rejected").as_u64() == rejected);
        CHECK(r.at("total").as_u64() == active + completed + cancelled + failed + rejected);
        std::uint64_t totals = 0;
        for (auto kind : obs::kServeIngresses) {
            const std::string name(obs::ingress_name(kind));
            const auto row          = r.at("by_ingress").at(name);
            const std::string label = "{ingress=\"" + name + "\"";
            auto sum                = row.at("active").as_u64();
            CHECK(metrics.find("ninfer_requests_active" + label + "} " + std::to_string(sum) +
                               "\n") != metrics.npos);
            for (auto phase : {"completed", "cancelled", "failed", "rejected"}) {
                const auto value = row.at(phase).as_u64();
                const auto line = "ninfer_requests_total" + label + ",outcome=\"" + phase + "\"} " +
                                  std::to_string(value) + "\n";
                CAPTURE(line);
                CHECK(metrics.find(line) != metrics.npos);
                sum += value;
            }
            CHECK(row.at("total").as_u64() == sum);
            totals += sum;
        }
        CHECK(totals == r.at("total").as_u64());
    }
};

class Peer {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<net::MuxFrame> frames;
    net::MuxClient client;
    std::shared_ptr<net::MuxSession> session;
    std::uint64_t query_id = 0;
public:
    explicit Peer(const Worker& worker)
        : session(client.connect("127.0.0.1", worker.server.port())) {
        session->set_callbacks(
            [this](net::MuxFrame f) {
                std::lock_guard lock(mutex);
                frames.push_back(std::move(f));
                ready.notify_one();
            },
            [](std::string) {});
        session->start();
    }

    ~Peer() { session->close(); }

    void send(std::uint32_t stream, MuxTag tag, std::vector<std::byte> data = {}) {
        REQUIRE(session->send_frame(stream, tag, data));
    }

    bool received(MuxTag tag, std::uint32_t stream) {
        std::lock_guard lock(mutex);
        return std::ranges::any_of(frames, [&](const auto& f) {
            return f.header.tag == tag && f.header.stream_id == stream;
        });
    }

    std::vector<std::byte> receive(MuxTag tag, std::uint32_t stream = 0) {
        std::unique_lock lock(mutex);
        auto find = [&] {
            return std::find_if(frames.begin(), frames.end(), [&](auto& frame) {
                return frame.header.tag == tag && frame.header.stream_id == stream;
            });
        };
        CAPTURE(static_cast<int>(tag));
        CAPTURE(stream);
        REQUIRE(ready.wait_for(lock, 3s, [&] { return find() != frames.end(); }));
        const auto it = find();
        auto payload  = std::move(it->payload);
        frames.erase(it);
        return payload;
    }

    json::Doc reply(int status = 200) {
        const auto result = serve::decode_mux_obs_query_resp(receive(MuxTag::ObsQueryResp));
        REQUIRE(result.query_id == query_id);
        REQUIRE(result.http_status == status);
        return json::Doc::parse(result.body);
    }

    json::Doc query(MuxObsQueryKind kind, std::string query = {}, int status = 200) {
        send(0, MuxTag::ObsQueryReq, serve::encode_mux_obs_query_req({++query_id, kind, query}));
        return reply(status);
    }

    void toggle(bool enabled) {
        send(0, MuxTag::SetStepTiming, serve::encode_mux_set_step_timing({++query_id, enabled}));
        CHECK(reply().root().at("step_timing_enabled").as_bool() == enabled);
    }

    void generate(std::uint32_t sid) {
        serve::MuxDecodeRequest r;
        r.is_unified_direct = true;
        r.prompt_tokens     = {1, 2, 3};
        r.max_output_tokens = 4;
        r.traceparent       = kTrace;
        send(sid, MuxTag::UnifiedRequest, serve::encode_mux_decode_req(r));
    }
};

TEST_CASE("Serve inventory, compact snapshots, runtime timing and request metadata") {
    Worker w;
    const auto info = w.get("/obs/info");
    CHECK(info.root().at("service").as_string() == "serve");
    CHECK(info.root().at("instance_id").as_string() == "obs-worker");
    CHECK(info.root().at("listen_port").as_u64() == w.server.port());
    CHECK(info.root().ptr("/model/model_id").as_string() == "obs");
    CHECK(info.root().ptr("/topology/kv_cp").as_u64() == 1);
    for (auto path : {"/stats", "/v1/system/info"}) w.call(path, {}, 404);
    for (auto body : {"{", "{}", R"({"enabled":1})", R"({"enabled":"false"})"})
        CHECK(json::Doc::parse(w.call("/admin/step-timing", body, 400)).root().contains("error"));
    for (auto path :
         {"/obs/requests?state=bad", "/obs/requests?state=", "/obs/requests?limit=2.5",
          "/obs/requests?limit=-1", "/obs/requests?limit=1x", "/obs/events/recent?since_seq=x"})
        CHECK(json::Doc::parse(w.call(path, {}, 400)).root().contains("error"));

    w.toggle(true);
    const auto response = json::Doc::parse(
        w.call("/v1/completions", kPrompt, 200,
               std::string("X-NInfer-Metrics: 1\r\nX-Request-ID: sample-1\r\ntraceparent: ") +
                   kTrace + "\r\n"));
    CHECK(response.root().ptr("/ninfer_metrics/client_request_id").as_string() == "sample-1");
    CHECK(response.root().ptr("/ninfer_metrics/trace_id").as_string() == kTrace);
    CHECK(response.root().ptr("/ninfer_metrics/phase").as_string() == "completed");
    const auto full = w.snapshot();
    CHECK(full.root().ptr("/context/shards").size() == 1);
    CHECK(full.root().ptr("/steps/decode_by_batch").size() > 0);
    CHECK(full.root().ptr("/step_timing/samples").as_u64() > 0);
    CHECK(full.root().ptr("/step_timing/gpu_skew/mean_ms").as_f64() == doctest::Approx(0.0004));
    const auto compact = w.get("/obs/snapshot?detail=compact");
    CHECK_FALSE(compact.root().at("steps").contains("decode_by_batch"));
    CHECK_FALSE(compact.root().at("context").contains("shards"));
    w.toggle(false);
    CHECK(w.snapshot().root().ptr("/step_timing/samples").as_u64() == 0);
    w.toggle(true);
    CHECK(w.snapshot().root().ptr("/step_timing/samples").as_u64() == 0);
    const auto history = w.get("/obs/requests?state=recent&limit=1&ingress=direct");
    REQUIRE(history.root().at("recent").size() == 1);
    const auto rec = history.root().ptr("/recent/0");
    CHECK(rec.at("api").as_string() == "completions");
    CHECK(rec.at("completion_tokens").as_u64() == 4);
    CHECK(rec.at("committed_decode_tokens").as_u64() == 3);
    CHECK(rec.at("started_unix_ms").as_u64() > 0);
    CHECK(rec.ptr("/timings_ms/ttft").as_f64() > 0);
    CHECK(rec.ptr("/timings_ms/preprocess").as_f64() > 0);
    CHECK(rec.ptr("/timings_ms/e2e").as_f64() == rec.at("elapsed_ms").as_f64());
    CHECK(rec.at("elapsed_ms").as_f64() ==
          response.root().ptr("/ninfer_metrics/elapsed_ms").as_f64());
    CHECK(w.get("/obs/requests?state=recent&ingress=mux_decode").root().at("recent").size() == 0);
    CHECK(w.get("/obs/requests?limit=0").root().at("recent").size() == 0);
    w.call("/v1/completions", "{", 400);
    w.check_counts(0, 1, 0, 0, 1);
}

TEST_CASE("Serve Direct and Mux share counters, histograms and worker queries") {
    auto cfg                                         = config();
    auto& info                                       = cfg.instance_info.emplace();
    info.instance_id                                 = cfg.instance_id;
    info.model.model_id                              = cfg.model_id;
    info.model.architecture                          = "cpu-test";
    info.model.graph.enabled                         = true;
    info.ranks.emplace_back().warmup_graphs_captured = 3;
    info.ranks.front().memory.device_total_bytes     = 123456;
    cfg.backend_stats_provider                       = [] {
        obs::BackendRuntimeStats stats;
        stats.graph_body_hits      = 9;
        stats.graph_body_misses    = 1;
        stats.eplb_enabled         = true;
        stats.eplb.plans_committed = 7;
        return stats;
    };
    Worker w(cfg);
    Peer peer(w);
    const auto hello = serve::decode_mux_hello(peer.receive(MuxTag::Hello));
    CHECK(hello.static_info.architecture == "cpu-test");
    CHECK(hello.static_info.hardware.device_total_bytes == 123456);
    CHECK(hello.static_info.features.graph_enabled);
    CHECK(peer.query(MuxObsQueryKind::Info).root().ptr("/model/architecture").as_string() ==
          "cpu-test");
    peer.toggle(true);
    const auto snap = peer.query(MuxObsQueryKind::Snapshot);
    CHECK(snap.root().ptr("/step_timing/enabled").as_bool());
    CHECK(snap.root().ptr("/graph/captured").as_u64() == 3);
    CHECK(snap.root().ptr("/graph/hit_rate").as_f64() == doctest::Approx(0.9));
    CHECK_FALSE(
        peer.query(MuxObsQueryKind::SnapshotCompact).root().at("context").contains("shards"));
    CHECK(peer.query(MuxObsQueryKind::Requests, "limit=bad", 400).root().contains("error"));
    CHECK(peer.query(MuxObsQueryKind::EventsRecent, "limit=1")
              .root()
              .ptr("/events/0/event")
              .as_string() == "step_timing_toggled");

    w.backend.hold = true;
    Socket direct(w.server.port());
    direct.send("/v1/completions", kPrompt);
    peer.generate(1);
    REQUIRE(eventually([&] { return w.snapshot().root().ptr("/requests/active").as_u64() == 2; }));
    w.check_counts(2, 0, 0, 0, 0);
    const auto active = peer.query(MuxObsQueryKind::Requests, "state=active&ingress=mux_unified");
    REQUIRE(active.root().at("active").size() == 1);
    CHECK(active.root().ptr("/active/0/trace_id").as_string() == kTrace);
    CHECK(w.get("/obs/requests?state=active&ingress=direct").root().at("active").size() == 1);
    w.backend.hold = false;
    CHECK(direct.read().starts_with("HTTP/1.1 200 "));
    const auto end = serve::decode_mux_stream_end(peer.receive(MuxTag::StreamEnd, 1));
    REQUIRE(end.exec_stats.has_value());
    CHECK(end.exec_stats->computed_prefill_tokens == 3);
    CHECK(end.exec_stats->decode_rounds == 3);
    CHECK(end.exec_stats->decode_ns > 0);
    w.check_counts(0, 2, 0, 0, 0);
    const auto metrics = w.call("/metrics");
    for (auto metric : {"ttft", "tpot", "e2e", "queue"})
        CHECK(metrics.find(std::string("ninfer_request_") + metric + "_seconds_count 2\n") !=
              metrics.npos);
    obs::WorkerTelemetryRollup rollup;
    REQUIRE(eventually([&] {
        rollup = serve::decode_mux_telemetry(peer.receive(MuxTag::TelemetryDelta)).rollup;
        return rollup.committed_decode_tokens == 6;
    }));
    CHECK(rollup.graph_body_hits == 9);
    CHECK(rollup.eplb_plans_committed == 7);
    CHECK(rollup.device_usable_bytes > 0);
    CHECK(rollup.decode_row_rounds == 6);
    peer.toggle(false);
    CHECK_FALSE(w.snapshot().root().ptr("/step_timing/enabled").as_bool());

    w.backend.hold = true;
    peer.generate(3);
    peer.receive(MuxTag::Admitted, 3);
    peer.send(3, MuxTag::Cancel);
    (void)peer.query(
        MuxObsQueryKind::Snapshot); // same-connection control fence before releasing the backend
    w.backend.hold = false;
    REQUIRE(
        eventually([&] { return w.snapshot().root().ptr("/requests/cancelled").as_u64() == 1; }));
    w.backend.fail_decode = true;
    peer.generate(5);
    peer.receive(MuxTag::Error, 5);
    const auto failures = w.get("/obs/requests?state=failed");
    REQUIRE(failures.root().at("recent").size() == 1);
    CHECK(failures.root().ptr("/recent/0/ingress").as_string() == "mux_unified");
    CHECK_FALSE(failures.root().ptr("/recent/0/error_message").as_string().empty());
    w.call("/v1/completions", "{", 400);
    peer.send(7, MuxTag::DecodeImportRequest, serve::encode_mux_decode_req({}));
    CHECK(serve::decode_mux_error(peer.receive(MuxTag::Error, 7)).http_status == 504);
    peer.send(9, MuxTag::PrefillRequest, {});
    peer.receive(MuxTag::Error, 9);
    w.check_counts(0, 2, 1, 1, 3);
    const auto shutdown = w.server.shutdown_summary();
    CHECK(shutdown.completed_requests == 2);
    CHECK(shutdown.cancelled_requests == 1);
    CHECK(shutdown.failed_requests == 1);
    CHECK(shutdown.rejected_requests == 3);
}

TEST_CASE("Mux prefill and decode report execution statistics and the actual import interval") {
    Worker p(config(ServingRole::PrefillOnly));
    Worker d(config(ServingRole::DecodeOnly));
    Peer prefill(p);
    Peer decode(d);
    serve::MuxPrefillRequest prompt;
    prompt.tokens.assign(32, 42);
    prompt.max_output_tokens = 6;
    prompt.traceparent       = kTrace;
    prefill.send(1, MuxTag::PrefillRequest, serve::encode_mux_prefill_req(prompt));
    const auto manifest =
        serve::decode_mux_prefill_manifest(prefill.receive(MuxTag::PrefillManifest, 1));
    REQUIRE(manifest.exec_stats.has_value());
    CHECK(manifest.exec_stats->computed_prefill_tokens == 32);
    CHECK(manifest.exec_stats->prefill_ns > 0);
    REQUIRE(manifest.first_token.has_value());
    serve::MuxDecodeRequest request;
    request.prompt_tokens       = prompt.tokens;
    request.max_output_tokens   = 3;
    request.prefill_instance_id = manifest.prefill_instance_id;
    request.prefill_epoch       = manifest.prefill_epoch;
    request.export_lease_id     = manifest.export_lease_id;
    request.lease_expires_in_ms = manifest.expires_in_ms;
    request.exported_node_ids   = manifest.exported_node_ids;
    request.first_token         = manifest.first_token;
    request.traceparent         = kTrace;
    decode.send(1, MuxTag::DecodeImportRequest, serve::encode_mux_decode_req(request));
    decode.receive(MuxTag::Imported, 1);
    const auto end = serve::decode_mux_stream_end(decode.receive(MuxTag::StreamEnd, 1));
    REQUIRE(end.exec_stats.has_value());
    CHECK(end.exec_stats->decode_rounds == 3);
    CHECK(end.completion_tokens == 3);
    prefill.send(0, MuxTag::ReleaseLease,
                 serve::encode_mux_release_lease({manifest.export_lease_id}));
    p.check_counts(0, 1, 0, 0, 0);
    d.check_counts(0, 1, 0, 0, 0);
    const auto rec = d.get("/obs/requests?state=recent&ingress=mux_decode");
    CHECK(rec.root().ptr("/recent/0/timings_ms/pd_transfer").as_f64() > 0);
    CHECK(rec.root().ptr("/recent/0/committed_decode_tokens").as_u64() == 3);
    CHECK(d.call("/metrics").find("ninfer_pd_transfer_seconds_count 1\n") != std::string::npos);
    CHECK(p.call("/metrics").find("ninfer_pd_transfer_seconds_count 0\n") != std::string::npos);
    CHECK(p.get("/obs/requests").root().ptr("/recent/0/ingress").as_string() == "mux_prefill");
    d.call("/v1/completions", kPrompt, 503);
    d.check_counts(0, 1, 0, 0, 1);
}

TEST_CASE("Mux cancellation releases a queued prefill export before sending a bridge manifest") {
    auto cfg = config(ServingRole::PrefillOnly);
    context::ContextSchema schema;
    schema.model_id     = cfg.model_id;
    schema.paged_tracks = {{"kv", context::TrackResidency::DeviceResident, 16, 0, 256, {}, 4096}};
    schema.state_image  = context::StateImageSpec{
        "tail", context::StatePersistence::HybridBoundedReplay, 16, 256, {}, 4096};
    cfg.engine.model_spec.context_schema   = context::compile_schema(schema);
    cfg.engine.model_spec.pd_handoff_mode  = model::PdHandoffMode::EncoderBridge;
    cfg.engine.model_spec.bridge_row_bytes = 256;
    cfg.engine.bridge_pool_slots           = 1;

    // Pause periodic telemetry on the delivery thread. The engine and mux I/O keep running.
    std::atomic<bool> hold{false};
    std::promise<void> paused, resume;
    auto resumed               = resume.get_future();
    cfg.backend_stats_provider = [&] {
        if (hold.exchange(false)) {
            paused.set_value();
            (void)resumed.wait_for(5s);
        }
        return obs::BackendRuntimeStats{};
    };
    Worker worker(cfg);
    Peer peer(worker);
    peer.query(MuxObsQueryKind::Info);
    hold = true;
    REQUIRE(paused.get_future().wait_for(3s) == std::future_status::ready);

    serve::MuxPrefillRequest prompt;
    prompt.tokens.assign(17, 42);
    const auto payload = serve::encode_mux_prefill_req(prompt);
    peer.send(1, MuxTag::PrefillRequest, payload);
    REQUIRE(eventually([&] { return worker.server.pd_stats().active_export_leases == 1; }));
    peer.send(1, MuxTag::Cancel);
    peer.query(MuxObsQueryKind::Info); // The same connection has processed Cancel.
    resume.set_value();
    REQUIRE(eventually([&] {
        return worker.server.export_leases_released() == 1 &&
               worker.server.pd_stats().active_export_leases == 0;
    }));

    peer.send(2, MuxTag::PrefillRequest, payload);
    const auto next = serve::decode_mux_prefill_manifest(peer.receive(MuxTag::PrefillManifest, 2));
    CHECK_FALSE(peer.received(MuxTag::PrefillManifest, 1));
    REQUIRE(next.export_lease_id != 0);
    peer.send(0, MuxTag::ReleaseLease, serve::encode_mux_release_lease({next.export_lease_id}));
    CHECK(eventually([&] { return worker.server.export_leases_released() == 2; }));
    worker.check_counts(0, 1, 1, 0, 0);
}

TEST_CASE("Serve disconnect, engine failure and admission rejection finish exactly once") {
    auto cfg                    = config();
    cfg.request_ledger_capacity = 2;
    Worker w(cfg);
    Peer peer(w);
    w.backend.hold = true;
    {
        Socket direct(w.server.port());
        direct.send("/v1/completions", kPrompt);
        REQUIRE(eventually([&] { return w.server.engine_stats().active_requests == 1; }));
        const linger reset{1, 0};
        REQUIRE(::setsockopt(direct.fd, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)) == 0);
    }
    REQUIRE(
        eventually([&] { return w.snapshot().root().ptr("/requests/cancelled").as_u64() == 1; }));
    w.backend.hold = false;
    REQUIRE(eventually([&] { return !w.server.engine_stats().active_requests; }));
    w.backend.fail_decode = true;
    w.call("/v1/completions", kPrompt, 500);
    w.server.begin_drain();
    peer.generate(5);
    CHECK(serve::decode_mux_error(peer.receive(MuxTag::Error, 5)).http_status == 503);
    w.check_counts(0, 0, 1, 1, 1);
    const auto records = w.get("/obs/requests");
    REQUIRE(records.root().at("recent").size() == 2);
    CHECK(records.root().ptr("/recent/0/phase").as_string() == "rejected");
    CHECK(records.root().ptr("/recent/0/trace_id").as_string() == kTrace);
    CHECK(records.root().ptr("/recent/1/phase").as_string() == "failed");
}

TEST_CASE("Serve operational events replay, heartbeat, subscriber cap and drain") {
    Worker w;
    const auto port = w.server.port();
    Socket live(port);
    live.send("/obs/events?heartbeat_ms=1000", {}, {}, true);
    const auto headers = live.read(": connected\n\n");
    CHECK(headers.starts_with("HTTP/1.1 200"));
    CHECK(headers.find("text/event-stream") != headers.npos);
    CHECK(headers.find("Cache-Control: no-cache") != headers.npos);
    CHECK(headers.find("Connection: keep-alive") != headers.npos);
    w.toggle(true);
    const auto first = live.read("event: step_timing_toggled\ndata: ");
    CHECK(first.find("\"enabled\":true") != first.npos);
    const auto seq = w.get("/obs/events/recent?limit=1").root().ptr("/events/0/seq").as_u64();
    CHECK(first.find("id: " + std::to_string(seq) + "\n") != first.npos);
    w.toggle(false);
    Socket resume(port);
    resume.send("/obs/events", {}, "Last-Event-ID: " + std::to_string(seq) + "\r\n", true);
    const auto replay = resume.read("\"enabled\":false");
    CHECK(replay.find("id: " + std::to_string(seq + 1) + "\n") != replay.npos);
    CHECK(replay.find("id: " + std::to_string(seq) + "\n") == replay.npos);
    const auto recent = w.get("/obs/events/recent?since_seq=" + std::to_string(seq));
    REQUIRE(recent.root().at("events").size() == 1);
    CHECK(recent.root().at("latest_seq").as_u64() == seq + 1);
    w.call("/admin/refit", R"({"epoch":11})");
    CHECK(resume.read("event: refit_completed").find("\"weight_epoch\":11") != std::string::npos);
    const auto frame = live.read("event: snapshot\ndata: ");
    const auto start = frame.find("event: snapshot\ndata: ");
    REQUIRE(start != frame.npos);
    const auto data      = start + std::string_view("event: snapshot\ndata: ").size();
    const auto heartbeat = json::Doc::parse(frame.substr(data, frame.find('\n', data) - data));
    CHECK(heartbeat.root().at("service").as_string() == "serve");
    CHECK_FALSE(heartbeat.root().at("context").contains("shards"));
    std::deque<Socket> more;
    for (std::size_t i = 2; i < obs::EventHub::kMaxSubscribers; ++i) {
        auto& socket = more.emplace_back(port);
        socket.send("/obs/events?replay=1", {}, {}, true);
        CHECK(socket.read("event: refit_completed").find("event: refit_completed") !=
              std::string::npos);
    }
    w.call("/obs/events", {}, 503);
    w.call("/v1/completions", kPrompt);
    w.call("/admin/drain", "{}");
    CHECK(live.read().find("event: drain_started") != std::string::npos);
    CHECK(w.server.wait_drained(2s));
}

TEST_CASE("Quiet event streams send comments and reclaim a disconnected subscriber") {
    auto cfg                      = config();
    cfg.sse_heartbeat_interval_ms = 50;
    Worker w(cfg);
    const auto port = w.server.port();
    std::deque<Socket> clients;
    for (std::size_t i = 0; i < obs::EventHub::kMaxSubscribers; ++i) {
        auto& socket = clients.emplace_back(port);
        socket.send("/obs/events?heartbeat_ms=0", {}, {}, true);
        REQUIRE(socket.read(": connected\n\n").starts_with("HTTP/1.1 200"));
    }
    w.call("/obs/events", {}, 503);
    clients.pop_back();
    const auto frame = clients.front().read(": keepalive\n\n");
    CHECK(frame.find(": keepalive\n\n") != frame.npos);
    CHECK(frame.find("event: snapshot") == frame.npos);
    REQUIRE(eventually([&] {
        Socket replacement(port);
        replacement.send("/obs/events");
        return replacement.read(": connected\n\n").starts_with("HTTP/1.1 200");
    }));
}

TEST_CASE("A backpressured events replay is disconnected without stalling generation") {
    auto cfg = config();
    // A chunk is accepted on an empty socket. A burst cannot queue a second
    // frame before the I/O strand has flushed the first one.
    cfg.http.stream_high_watermark_bytes = 1;
    cfg.http.stream_low_watermark_bytes  = 0;
    Worker w(cfg);
    for (unsigned i = 0; i < obs::EventHub::kQueueFrames; ++i)
        w.call("/admin/step-timing", i % 2 ? R"({"enabled":false})" : R"({"enabled":true})");
    Socket slow(w.server.port());
    slow.send("/obs/events?replay=64", {}, {}, true);
    w.call("/v1/completions", kPrompt);
    const auto partial = slow.read();
    CHECK(partial.find("id: 64\n") == partial.npos);
    w.check_counts(0, 1, 0, 0, 0);
}

TEST_CASE(
    "Serve retains active requests without history and emits structured Mux-only heartbeats") {
    struct Capture {
        log::Level level   = log::level();
        log::Format format = log::format();
        std::mutex mu;
        std::vector<std::string> lines;

        Capture() {
            log::set_format(log::Format::Json);
            log::set_level(log::Level::Info);
            log::set_observer([this](log::Level, std::string_view, std::string_view line) {
                std::lock_guard lock(mu);
                lines.emplace_back(line);
            });
        }

        ~Capture() {
            log::set_observer({});
            log::set_format(format);
            log::set_level(level);
        }
    } capture;

    auto cfg                    = config();
    cfg.request_ledger_capacity = 0;
    cfg.log_requests            = true;
    cfg.status_log_interval_sec = 1;
    Worker w(cfg);
    Peer peer(w);
    w.backend.hold = true;
    peer.generate(1);
    peer.receive(MuxTag::Admitted, 1);
    CHECK(w.get("/obs/requests").root().at("active").size() == 1);
    w.backend.hold = false;
    peer.receive(MuxTag::StreamEnd, 1);
    CHECK(w.get("/obs/requests").root().at("recent").size() == 0);
    REQUIRE(eventually([&] {
        std::lock_guard lock(capture.mu);
        return std::any_of(capture.lines.begin(), capture.lines.end(), [](const auto& line) {
            return line.find("\"event\":\"heartbeat\"") != line.npos;
        });
    }));
    w.call("/v1/completions", "{", 400);
    bool saw_request = false, saw_rejection = false;
    std::lock_guard lock(capture.mu);
    for (const auto& line : capture.lines) {
        CHECK(line.find('\n') == line.npos);
        const auto doc   = json::Doc::parse(line);
        const auto root  = doc.root();
        const auto event = root.find("event").try_string();
        if (!event) continue;
        CHECK_FALSE(root.contains("message"));
        const auto fields = root.at("fields");
        if (*event == "heartbeat") {
            CHECK(fields.at("decode_tokens_per_second").as_f64() > 0);
        } else if (*event == "request_completed") {
            saw_request = true;
            CHECK(root.at("trace_id").as_string() == kTrace);
            CHECK(root.at("request_id").as_u64() > 0);
            CHECK(fields.at("ingress").as_string() == "mux_unified");
            CHECK(fields.at("status").as_u64() == 200);
            CHECK(fields.at("completion_tokens").as_u64() == 4);
            for (auto key :
                 {"prompt_tokens", "cached_prompt_tokens", "reasoning_tokens", "ttft_ms",
                  "prefill_tok_s", "decode_tok_s", "e2e_ms", "acceptance_rate", "tokens_per_round"})
                CHECK(fields.at(key).is_number());
        } else if (*event == "request_rejected") {
            saw_rejection = true;
            CHECK(fields.at("status").as_u64() == 400);
            CHECK(fields.at("ingress").as_string() == "direct");
        }
    }
    CHECK(saw_request);
    CHECK(saw_rejection);
}

} // namespace
