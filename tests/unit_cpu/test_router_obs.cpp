#include "ninfer/core/log.h"
#include "ninfer/json/json.h"
#include "ninfer/net/mux.h"
#include "ninfer/obs/collectors.h"
#include "ninfer/router/router_server.h"
#include "ninfer/serve/mux_wire.h"

#include <doctest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace {
using namespace ninfer;
using namespace std::chrono_literals;
using net::MuxTag;
using router::RouterRuntime;

bool eventually(auto ready) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    do {
        if (ready()) return true;
        std::this_thread::sleep_for(5ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

// Open a real HTTP exchange, leaving the response unread until the test advances the worker.
class Client {
public:
    Client(const RouterRuntime& router, std::string_view path, std::string_view body = {},
           std::string_view headers = {}) {
        REQUIRE(fd_ >= 0);
        const timeval timeout{7, 0};
        REQUIRE(::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_port        = htons(router.port());
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        REQUIRE(::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        std::string request = body.empty() ? "GET " : "POST ";
        request.append(path).append(" HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
        request.append(headers);
        if (!body.empty())
            request.append("Content-Type: application/json\r\nContent-Length: ")
                .append(std::to_string(body.size()))
                .append("\r\n");
        request.append("\r\n").append(body);
        std::string_view data = request;
        while (!data.empty()) {
            const auto n = ::send(fd_, data.data(), data.size(), MSG_NOSIGNAL);
            REQUIRE(n > 0);
            data.remove_prefix(static_cast<std::size_t>(n));
        }
    }

    Client(const Client&) = delete;

    ~Client() {
        if (fd_ >= 0) ::close(fd_);
    }

    void cancel() {
        const linger rst{1, 0};
        REQUIRE(::setsockopt(fd_, SOL_SOCKET, SO_LINGER, &rst, sizeof(rst)) == 0);
        ::close(fd_);
        fd_ = -1;
    }

    int status() {
        if (!status_) {
            const auto headers = read_until("\r\n\r\n");
            REQUIRE(headers.starts_with("HTTP/1.1 "));
            status_  = std::stoi(headers.substr(9, 3));
            chunked_ = headers.find("Transfer-Encoding: chunked") != headers.npos;
        }
        return status_;
    }

    std::string chunk() {
        REQUIRE(status() == 200);
        REQUIRE(chunked_);
        const auto len = std::stoull(read_until("\r\n"), nullptr, 16);
        while (input_.size() < len + 2) REQUIRE(receive());
        auto result = input_.substr(0, len);
        input_.erase(0, len + 2);
        return result;
    }

    std::string body() {
        REQUIRE(status() == 200);
        if (chunked_) {
            std::string text;
            for (;;) {
                auto frame = chunk();
                if (frame.empty()) return text;
                text += frame;
            }
        }
        while (receive()) {}
        return input_;
    }

    json::Doc json_body() { return json::Doc::parse(body()); }

private:
    bool receive() {
        char buf[4096];
        const auto n = ::recv(fd_, buf, sizeof(buf), 0);
        REQUIRE(n >= 0);
        input_.append(buf, static_cast<std::size_t>(n));
        return n != 0;
    }

    std::string read_until(std::string_view end) {
        while (input_.find(end) == input_.npos) REQUIRE(receive());
        const auto pos = input_.find(end);
        auto result    = input_.substr(0, pos);
        input_.erase(0, pos + end.size());
        return result;
    }

    int fd_       = ::socket(AF_INET, SOCK_STREAM, 0);
    int status_   = 0;
    bool chunked_ = false;
    std::string input_;
};

router::RouterServerConfig test_config() {
    router::RouterServerConfig config;
    config.model_id                    = "m";
    config.mux_connections_per_peer    = 1;
    config.frontend_threads            = 1;
    config.http.io_threads             = 1;
    config.reconnect_base_ms           = 10000;
    config.mux_heartbeat_interval_ms   = 50;
    config.routing.min_bw_sample_bytes = 1;
    return config;
}

class Worker {
public:
    explicit Worker(std::string name = "u", ServingRole role = ServingRole::Unified,
                    std::uint64_t id = 42)
        : server_({}, {}, [this](const auto& session) {
              {
                  std::lock_guard lk(mu_);
                  session_ = session;
              }
              session->set_callbacks(
                  [this](net::MuxFrame frame) {
                      std::lock_guard lk(mu_);
                      frames_.push_back(std::move(frame));
                      cv_.notify_one();
                  },
                  [](std::string) {});
              session->start();
              session->send_frame(0, MuxTag::Hello, serve::encode_mux_hello(hello_));
          }) {
        hello_.instance_id                           = std::move(name);
        hello_.numeric_instance_id                   = id;
        hello_.incarnation_epoch                     = 101;
        hello_.role                                  = role;
        hello_.model_id                              = "m";
        hello_.frontend_family                       = "qwen";
        hello_.vocab_size                            = 257;
        hello_.max_context_tokens                    = 8192;
        hello_.locality.node_id                      = 12;
        hello_.kv_bytes_per_block                    = 4096;
        hello_.static_info.version                   = "worker-build";
        hello_.static_info.architecture              = "unit-model";
        hello_.static_info.topology.world_size       = 4;
        hello_.static_info.features.prefix_cache     = true;
        hello_.static_info.memory.device_arena_bytes = 1000;
        server_.start();
    }

    router::DiscoveredEndpoint endpoint() const {
        router::DiscoveredEndpoint ep;
        ep.instance_id = hello_.instance_id;
        ep.port        = server_.port();
        ep.role        = hello_.role;
        ep.model_id    = hello_.model_id;
        return ep;
    }

    void connect(RouterRuntime& router, std::uint32_t concurrency = 32) const {
        router.register_worker(
            endpoint(), {.max_prefill_concurrency = concurrency, .device_avail_bytes = 1ULL << 30});
    }

    void disconnect() {
        std::lock_guard lk(mu_);
        session_->close();
    }

    net::MuxFrame next(MuxTag tag) {
        std::unique_lock lk(mu_);
        REQUIRE(cv_.wait_for(lk, 3s, [&] { return !frames_.empty(); }));
        auto result = std::move(frames_.front());
        frames_.pop_front();
        REQUIRE(result.header.tag == tag);
        return result;
    }

    void send(std::uint32_t stream, MuxTag tag, const std::vector<std::byte>& bytes = {}) {
        const bool terminal =
            tag == MuxTag::StreamEnd || tag == MuxTag::Error || tag == MuxTag::PrefillManifest;
        std::lock_guard lk(mu_);
        REQUIRE(session_->send_frame(stream, tag, bytes, terminal ? net::kMuxFlagEndStream : 0));
    }

    void telemetry(std::uint64_t seq, std::uint64_t tokens, bool healthy = true) {
        serve::MuxTelemetryDelta delta;
        delta.telemetry.sample_seq           = seq;
        delta.telemetry.healthy              = healthy;
        delta.telemetry.active_requests      = 3;
        delta.telemetry.queued_prefill_tokens = 17;
        delta.telemetry.active_export_leases = 2;
        delta.telemetry.decode_step_ms       = 5.5;
        delta.telemetry.device_avail_bytes   = 1ULL << 30;
        auto& r                              = delta.rollup;
        r.computed_prefill_tokens            = tokens;
        r.reused_prompt_tokens               = 20;
        r.committed_decode_tokens            = tokens / 2;
        r.decode_steps                       = 3;
        r.decode_row_rounds                  = 12;
        r.device_usable_bytes                = 1000;
        r.device_live_bytes                  = 800;
        r.device_avail_bytes                 = 700;
        r.device_evictable_bytes             = 500;
        r.graph_body_hits                    = 9;
        r.graph_body_misses                  = 1;
        r.prefilling_requests                = 1;
        r.decoding_requests                  = 2;
        r.promoting_requests                  = 1;
        send(0, MuxTag::TelemetryDelta, serve::encode_mux_telemetry(delta));
    }

    void manifest(std::uint32_t stream, std::uint64_t lease) {
        serve::MuxPrefillManifest m;
        m.prefill_instance_id         = hello_.numeric_instance_id;
        m.prefill_epoch               = hello_.incarnation_epoch;
        m.export_lease_id             = lease;
        m.expires_in_ms               = 10000;
        m.first_token                 = 'X';
        m.expanded_prompt_token_count = 3;
        m.cached_prompt_tokens        = 1;
        m.exec_stats                  = obs::MuxRequestExecStats{.replica_id              = 1,
                                                                 .computed_prefill_tokens = 2,
                                                                 .queue_ns                = 2'000'000,
                                                                 .prefill_ns              = 10'000'000,
                                                                 .preemptions             = 1,
                                                                 .host_restores           = 1};
        send(stream, MuxTag::PrefillManifest, serve::encode_mux_prefill_manifest(m));
    }

    void finish(std::uint32_t stream) {
        serve::MuxTokenChunk chunk;
        const bool unified = hello_.role == ServingRole::Unified;
        if (unified) chunk.tokens.push_back('X');
        chunk.tokens.push_back('Y');
        chunk.tokens.push_back('Z');
        send(stream, MuxTag::TokenChunk, serve::encode_mux_token_chunk(chunk));
        serve::MuxStreamEnd end{"stop", 3, unified ? 3U : 2U, unified ? 1U : 0U};
        end.exec_stats = obs::MuxRequestExecStats{.replica_id              = 2,
                                                  .computed_prefill_tokens = unified ? 2U : 0U,
                                                  .queue_ns                = 3'000'000,
                                                  .prefill_ns     = unified ? 10'000'000U : 0U,
                                                  .decode_ns      = 4'000'000,
                                                  .decode_rounds  = 1,
                                                  .spec_rounds    = 1,
                                                  .drafted        = 2,
                                                  .accepted       = 1,
                                                  .fallback_steps = 1,
                                                  .preemptions    = 2};
        send(stream, MuxTag::StreamEnd, serve::encode_mux_stream_end(end));
    }

private:
    serve::MuxHello hello_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<net::MuxFrame> frames_;
    std::shared_ptr<net::MuxSession> session_;
    net::HttpServer server_;
};

constexpr auto request        = R"({"model":"m","prompt":"abc","max_tokens":8})";
constexpr auto stream_request = R"({"model":"m","prompt":"abc","max_tokens":8,"stream":true})";
constexpr auto metrics_header = "X-NInfer-Metrics: 1\r\nX-Request-ID: my-request\r\n";

json::Doc snapshot(const RouterRuntime& router) {
    return Client(router, "/obs/snapshot").json_body();
}

json::Doc completion(Client& client, bool streaming) {
    if (!streaming) return client.json_body();
    const auto body = client.body();
    REQUIRE(body.ends_with("data: [DONE]\n\n"));
    const auto metric = body.find("\"ninfer_metrics\"");
    REQUIRE(metric != body.npos);
    const auto start = body.rfind("data: ", metric) + 6;
    return json::Doc::parse(body.substr(start, body.find('\n', start) - start));
}

TEST_CASE("ReplicaRouter counts route decisions and reports learned bandwidth in decimal Gbit/s") {
    router::ReplicaRouter routes(
        {.default_intra_clique_bw_bpms = 20'000'000.0, .ewma_bw_alpha = 0.5});
    router::RouteRequest req;
    req.model_id      = "m";
    req.prompt_tokens = 64;
    CHECK(routes.route(req).mode == router::RouteMode::Rejected);
    req.require_exact_swa = true;
    CHECK(routes.route(req).reject_kind == router::RouteRejectKind::UnsupportedCapability);
    req.require_exact_swa = false;
    router::DiscoveredEndpoint ep;
    ep.instance_id     = "u";
    ep.model_id        = "m";
    const auto unified = routes.register_instance(ep);
    CHECK(routes.route(req).mode == router::RouteMode::DirectUnified);
    const Hash128 key{5, 7};
    req.prefix_keys = std::span(&key, 1);
    CHECK(routes.route(req).prefill_cached_blocks == 0);
    routes.prefix_index().set_present(unified, key, context::StorageTier::Device,
                                      context::KvProvenance::ApproxEncoderReplay);
    CHECK(routes.route(req).prefill_cached_blocks == 1);
    CHECK(routes.routing_stats().prefix_index_entries == 1);
    CHECK(routes.routing_stats().prefix_index_approx_entries == 1);
    REQUIRE(routes.remove_instance("u"));
    ep.instance_id = "p";
    ep.role        = ServingRole::PrefillOnly;
    const auto p   = routes.register_instance(ep);
    ep.instance_id = "d";
    ep.role        = ServingRole::DecodeOnly;
    const auto d   = routes.register_instance(ep);
    routes.prefix_index().set_present(d, key, context::StorageTier::Device);
    const auto pd = routes.route(req);
    REQUIRE(pd.mode == router::RouteMode::DisaggregatedPd);
    CHECK(pd.decode_cached_blocks == 1);
    const auto stats = routes.routing_stats();
    CHECK(stats.direct_unified_total == 3);
    CHECK(stats.disaggregated_pd_total == 1);
    CHECK(stats.rejected_overload_total == 1);
    CHECK(stats.rejected_capability_total == 1);
    CHECK(stats.prefix_route_hits_total == 2);
    CHECK(stats.prefix_route_misses_total == 1);
    CHECK(routes.bandwidth_matrix_snapshot().empty());
    routes.observe_transfer(p, d, 20'000'000, 2.0);
    auto matrix = routes.bandwidth_matrix_snapshot();
    REQUIRE(matrix.size() == 1);
    CHECK(matrix[0].src_instance_id == "p");
    CHECK(matrix[0].dst_instance_id == "d");
    CHECK(matrix[0].ewma_gbps == doctest::Approx(120));
    REQUIRE(routes.remove_instance("d"));
    CHECK(routes.bandwidth_matrix_snapshot().empty());
}

TEST_CASE("Router assembles cluster metrics and exact import latency for JSON and SSE") {
    for (const bool split : {false, true}) {
        CAPTURE(split);
        Worker prefill("p", ServingRole::PrefillOnly, 11);
        Worker worker(split ? "d" : "u", split ? ServingRole::DecodeOnly : ServingRole::Unified);
        auto config = test_config();
        RouterRuntime router(config);
        router.start();
        if (split) prefill.connect(router);
        worker.connect(router);
        REQUIRE(eventually([&] { return router.ready(); }));
        for (const bool streaming : {false, true}) {
            CAPTURE(streaming);
            Client client(router, "/v1/completions", streaming ? stream_request : request,
                          metrics_header);
            if (split) {
                const auto start = prefill.next(MuxTag::PrefillRequest);
                CHECK(snapshot(router).ptr("/requests/waiting_prefill").as_u64() == 1);
                const auto ledger =
                    Client(router, "/obs/requests?state=active&ingress=router").json_body();
                CHECK(ledger.ptr("/active/0/phase").as_string() == "prefilling");
                CHECK(ledger.ptr("/active/0/prefill_instance_id").as_string() == "p");
                prefill.manifest(start.header.stream_id, streaming ? 2 : 1);
                (void)prefill.next(MuxTag::BindLeasePeer);
            }
            const auto decode =
                worker.next(split ? MuxTag::DecodeImportRequest : MuxTag::UnifiedRequest);
            const auto id = decode.header.stream_id;
            if (split) {
                CHECK(snapshot(router).ptr("/requests/waiting_import").as_u64() == 1);
                const auto waiting = Client(router, "/obs/requests").json_body();
                CHECK(waiting.ptr("/active/0/phase").as_string() == "waiting_import");
                CHECK(waiting.ptr("/active/0/decode_instance_id").as_string() == "d");
                worker.send(id, MuxTag::Imported);
                (void)prefill.next(MuxTag::ReleaseLease);
            }
            CHECK(snapshot(router).ptr("/requests/streaming_decode").as_u64() == 1);
            worker.finish(id);
            const auto doc = completion(client, streaming);
            const auto r   = doc.ptr("/ninfer_metrics");
            REQUIRE(r.is_object());
            CHECK(r.at("route_mode").as_string() == (split ? "pd" : "direct"));
            CHECK(r.at("prefill_instance_id").as_string() == (split ? "p" : "u"));
            CHECK(r.at("decode_instance_id").as_string() == (split ? "d" : "u"));
            CHECK(r.at("replica_id").as_u64() == 2);
            CHECK(r.at("phase").as_string() == "completed");
            CHECK(r.at("stream").as_bool() == streaming);
            CHECK(r.at("api").as_string() == "completions");
            CHECK(r.at("client_request_id").as_string() == "my-request");
            CHECK(r.at("ingress").as_string() == "router");
            CHECK(r.at("cached_prompt_tokens").as_u64() == 1);
            CHECK(r.at("computed_prefill_tokens").as_u64() == 2);
            CHECK(r.at("completion_tokens").as_u64() == 3);
            CHECK(r.at("committed_decode_tokens").as_u64() == 2);
            CHECK(r.at("acceptance_rate").as_f64() == doctest::Approx(0.5));
            CHECK(r.at("preemptions").as_u64() == (split ? 3 : 2));
            CHECK(r.at("host_restores").as_u64() == (split ? 1 : 0));
            const auto ms = r.at("timings_ms");
            CHECK(ms.at("preprocess").as_f64() > 0);
            CHECK(ms.at("queue").as_f64() >= (split ? 5.0 : 3.0));
            CHECK(ms.at("prefill").as_f64() == doctest::Approx(10.0));
            CHECK(ms.at("decode").as_f64() == doctest::Approx(4.0));
            CHECK(ms.at("tpot").as_f64() == doctest::Approx(2.0));
            CHECK((ms.at("pd_transfer").as_f64() > 0) == split);
            CHECK(ms.at("ttft").as_f64() > ms.at("pd_transfer").as_f64());
            CHECK(ms.at("e2e").as_f64() >= ms.at("ttft").as_f64());
            const auto recent = Client(router, "/obs/requests?state=recent&limit=1").json_body();
            REQUIRE(recent.ptr("/recent").size() == 1);
            CHECK(recent.ptr("/recent/0/request_id").as_u64() == r.at("request_id").as_u64());
            CHECK(recent.ptr("/recent/0/timings_ms/pd_transfer").as_f64() ==
                  doctest::Approx(ms.at("pd_transfer").as_f64()));
        }
        if (split) {
            prefill.telemetry(1, 10);
            worker.telemetry(1, 20);
            REQUIRE(eventually([&] {
                const auto s = snapshot(router);
                return s.ptr("/requests/promoting").as_u64() == 2 &&
                       s.ptr("/requests/queued_prefill_tokens").as_u64() == 34;
            }));
        }
        const auto snap = snapshot(router);
        CHECK(snap.ptr("/pd_bandwidth_matrix").size() == (split ? 1 : 0));
        CHECK(snap.ptr("/requests/completed").as_u64() == 2);
        CHECK(snap.ptr("/requests/active").as_u64() == 0);
        CHECK(snap.ptr("/requests/streaming_decode").as_u64() == 0);
        auto metrics = Client(router, "/metrics").body();
        for (const auto name : {"request_ttft", "request_tpot", "request_e2e", "request_queue"})
            CHECK(metrics.find(std::string("ninfer_") + name + "_seconds_count 2\n") !=
                  metrics.npos);
        CHECK(metrics.find(split ? "ninfer_pd_transfer_seconds_count 2\n"
                                 : "ninfer_pd_transfer_seconds_count 0\n") != metrics.npos);
    }
}

TEST_CASE("Router reports each streaming token chunk before the worker finishes") {
    Worker worker;
    RouterRuntime router(test_config());
    router.start();
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    Client client(router, "/v1/completions", stream_request, metrics_header);
    const auto id = worker.next(MuxTag::UnifiedRequest).header.stream_id;
    double ttft   = 0;
    for (unsigned count : {1U, 3U}) {
        serve::MuxTokenChunk chunk;
        chunk.tokens.assign(count == 1 ? 1 : 2, 'X');
        worker.send(id, MuxTag::TokenChunk, serve::encode_mux_token_chunk(chunk));
        REQUIRE(eventually([&] {
            const auto active = Client(router, "/obs/requests?state=active").json_body();
            return active.ptr("/active/0/completion_tokens").as_u64() == count;
        }));
        const auto active = Client(router, "/obs/requests?state=active").json_body();
        CHECK(active.ptr("/active/0/committed_decode_tokens").as_u64() == count - 1);
        CHECK(active.ptr("/active/0/reasoning_tokens").as_u64() == 0);
        const auto first = active.ptr("/active/0/timings_ms/ttft").as_f64();
        CHECK(first > 0);
        if (count == 1) ttft = first;
        CHECK(first == doctest::Approx(ttft));
    }
    worker.send(id, MuxTag::StreamEnd, serve::encode_mux_stream_end({"stop", 3, 3, 0}));
    CHECK(completion(client, true).ptr("/ninfer_metrics/completion_tokens").as_u64() == 3);
}

TEST_CASE("Router counts successful, failed, cancelled and rejected requests once") {
    Worker worker;
    auto config                   = test_config();
    config.max_pending_admissions = 0;
    RouterRuntime router(config);
    router.start();
    worker.connect(router, 1);
    REQUIRE(eventually([&] { return router.ready(); }));

    Client blocked(router, "/v1/completions", request);
    const auto frame = worker.next(MuxTag::UnifiedRequest);
    CHECK(Client(router, "/v1/completions", request).status() == 503);
    blocked.cancel();
    CHECK(worker.next(MuxTag::Cancel).header.stream_id == frame.header.stream_id);
    Client failed(router, "/v1/completions", request);
    const auto error = worker.next(MuxTag::UnifiedRequest);
    worker.send(
        error.header.stream_id, MuxTag::Error,
        serve::encode_mux_error({500, "upstream_error", std::string(300, 'x'), "internal"}));
    CHECK(failed.status() == 500);
    Client success(router, "/v1/completions", request);
    worker.finish(worker.next(MuxTag::UnifiedRequest).header.stream_id);
    CHECK_FALSE(success.json_body().root().contains("ninfer_metrics"));

    const auto snap = snapshot(router);
    CHECK(snap.ptr("/requests/total").as_u64() == 4);
    CHECK(snap.ptr("/requests/active").as_u64() == 0);
    for (const auto outcome : {"completed", "failed", "cancelled", "rejected"})
        CHECK(snap.ptr("/requests").at(outcome).as_u64() == 1);
    const auto ledger = Client(router, "/obs/requests?state=all&ingress=router").json_body();
    CHECK(ledger.ptr("/service").as_string() == "router");
    CHECK(ledger.ptr("/recent").size() == 4);
    CHECK(ledger.ptr("/active").size() == 0);
    CHECK(ledger.ptr("/recent/2/phase").as_string() == "cancelled");
    CHECK(ledger.ptr("/recent/3/phase").as_string() == "rejected");
    const auto errors = Client(router, "/obs/requests?state=failed").json_body();
    REQUIRE(errors.ptr("/recent").size() == 1);
    CHECK(errors.ptr("/recent/0/error_code").as_string() == "internal");
    CHECK(errors.ptr("/recent/0/error_message").as_string().size() == 256);
    const auto metrics = Client(router, "/metrics").body();
    for (const auto outcome : {"completed", "failed", "cancelled", "rejected"})
        CHECK(metrics.find(std::string("ninfer_requests_total{outcome=\"") + outcome + "\"} 1\n") !=
              metrics.npos);
    router.stop();
    const auto summary = router.shutdown_summary();
    CHECK(summary.completed_requests == 1);
    CHECK(summary.failed_requests == 1);
    CHECK(summary.cancelled_requests == 1);
    CHECK(summary.rejected_requests == 1);
}

TEST_CASE("Admission queue cancellations, timeouts and frontend rejects reach the router ledger") {
    Worker worker;
    auto config                       = test_config();
    config.max_pending_admissions     = 1;
    config.admission_queue_timeout_ms = 250;
    config.request_ledger_capacity    = 2;
    RouterRuntime router(config);
    router.start();
    worker.connect(router, 1);
    REQUIRE(eventually([&] { return router.ready(); }));
    Client active(router, "/v1/completions", request);
    const auto first = worker.next(MuxTag::UnifiedRequest);
    Client queued(router, "/v1/completions", request);
    REQUIRE(eventually([&] { return snapshot(router).ptr("/requests/queued").as_u64() == 1; }));
    CHECK(Client(router, "/obs/requests?state=active").json_body().ptr("/active").size() == 2);
    queued.cancel();
    REQUIRE(eventually([&] { return snapshot(router).ptr("/requests/cancelled").as_u64() == 1; }));
    CHECK(Client(router, "/v1/completions", request).status() == 504);
    CHECK(Client(router, "/v1/completions", "{").status() == 400);
    worker.finish(first.header.stream_id);
    REQUIRE(active.status() == 200);
    const auto snap = snapshot(router);
    CHECK(snap.ptr("/routing/admission_queue_timeouts_total").as_u64() == 1);
    CHECK(snap.ptr("/requests/total").as_u64() == 4);
    CHECK(snap.ptr("/requests/failed").as_u64() == 1);
    CHECK(snap.ptr("/requests/rejected").as_u64() == 1);
    CHECK(snap.ptr("/requests/queued").as_u64() == 0);
    CHECK(Client(router, "/obs/requests").json_body().ptr("/recent").size() == 2);
}

TEST_CASE("Router cluster inventory, reordered rollups, live gauges, histograms and worker loss") {
    Worker worker;
    RouterRuntime router(test_config());
    router.start();
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    const auto info = Client(router, "/obs/info").json_body();
    CHECK(info.ptr("/service").as_string() == "router");
    CHECK(info.ptr("/listen_port").as_u64() == router.port());
    CHECK(info.ptr("/config/frontend_threads").as_u64() == 1);
    CHECK(info.ptr("/models/0/id").as_string() == "m");
    CHECK(info.ptr("/models/0/max_context_tokens").as_u64() == 8192);
    CHECK(info.ptr("/models/0/frontend_family").as_string() == "qwen");
    const auto row = info.ptr("/workers/0");
    CHECK(row.at("connected").as_bool());
    CHECK(row.at("hello_received").as_bool());
    CHECK(row.at("numeric_instance_id").as_u64() == 42);
    CHECK(row.at("incarnation_epoch").as_u64() == 101);
    CHECK(row.ptr("/topology/world_size").as_u64() == 4);
    CHECK(row.ptr("/locality/node_id").as_u64() == 12);
    CHECK(row.at("version").as_string() == "worker-build");
    CHECK(row.ptr("/memory/device_arena_bytes").as_u64() == 1000);
    CHECK(row.ptr("/features/prefix_cache").as_bool());

    worker.telemetry(1, 10);
    worker.telemetry(3, 120);
    worker.telemetry(2, 80, false);
    REQUIRE(eventually([&] { return snapshot(router).ptr("/workers/0/mux_rtt_us").as_f64() > 0; }));
    const auto snap = snapshot(router);
    CHECK(snap.ptr("/instance/ready").as_bool());
    CHECK(snap.ptr("/cluster_totals/computed_prefill_tokens").as_u64() == 120);
    CHECK(snap.ptr("/cluster_totals/committed_decode_tokens").as_u64() == 60);
    CHECK(snap.ptr("/cluster_totals/device_live_bytes").as_u64() == 800);
    CHECK(snap.ptr("/cluster_totals/peak_pressure_ratio").as_f64() == doctest::Approx(0.3));
    CHECK(snap.ptr("/workers/0/occupancy_ratio").as_f64() == doctest::Approx(0.8));
    CHECK(snap.ptr("/workers/0/mux_sessions_alive").as_u64() == 1);
    CHECK(snap.ptr("/workers/0/graph_hit_rate").as_f64() == doctest::Approx(0.9));
    CHECK(snap.ptr("/workers/0/decoding_requests").as_u64() == 2);
    CHECK(snap.ptr("/requests/promoting").as_u64() == 1);
    CHECK(snap.ptr("/requests/queued_prefill_tokens").as_u64() == 17);
    CHECK(snap.ptr("/pd_bandwidth_matrix").is_array());
    const auto compact = Client(router, "/obs/snapshot?detail=compact").json_body();
    CHECK_FALSE(compact.root().contains("pd_bandwidth_matrix"));
    const auto metrics = Client(router, "/metrics").body();
    CHECK(metrics.find("healthy=") == metrics.npos);
    CHECK(metrics.find("draining=") == metrics.npos);
    CHECK(metrics.find("ninfer_requests_promoting 1\n") != metrics.npos);
    CHECK(metrics.find("ninfer_queued_prefill_tokens 17\n") != metrics.npos);
    for (const auto name : {"up", "active_requests", "export_leases", "kv_pressure_ratio",
                            "decode_step_seconds", "mux_rtt_seconds"})
        CHECK(metrics.find(std::string("ninfer_worker_") + name +
                           "{instance=\"u\",role=\"unified\",model=\"m\"}") != metrics.npos);
    for (const auto name : {"routes_total", "rejections_total", "retries_total", "failovers_total",
                            "mux_errors_total", "prefix_index_entries", "prefix_route_hits_total",
                            "prefix_route_misses_total"})
        CHECK(metrics.find(std::string("ninfer_router_") + name) != metrics.npos);
    CHECK(Client(router, "/stats").status() == 404);
    for (const auto path :
         {"/obs/requests?state=bogus", "/obs/requests?ingress=bogus", "/obs/requests?limit=-1",
          "/obs/requests?limit=3x", "/obs/events/recent?since_seq=x", "/obs/events?heartbeat_ms=-1",
          "/obs/events?replay=x", "/obs/snapshot?detail=unknown"})
        CHECK(Client(router, path).status() == 400);
    worker.telemetry(4, 125, false);
    REQUIRE(eventually([&] { return !router.ready(); }));
    worker.disconnect();
    REQUIRE(eventually([&] {
        return Client(router, "/obs/events/recent").body().find("worker_disconnected") !=
               std::string::npos;
    }));
    const auto offline = snapshot(router);
    CHECK(offline.ptr("/cluster_totals/computed_prefill_tokens").as_u64() == 125);
    CHECK(offline.ptr("/cluster_totals/device_live_bytes").as_u64() == 0);
    CHECK(offline.ptr("/requests/promoting").as_u64() == 0);
    CHECK(offline.ptr("/requests/queued_prefill_tokens").as_u64() == 0);
    CHECK_FALSE(offline.ptr("/workers/0/healthy").as_bool());
    CHECK(Client(router, "/obs/events/recent").body().find("worker_health_changed") !=
          std::string::npos);
    REQUIRE(eventually([&] {
        return snapshot(router).ptr("/window_10s/prefill_tokens_per_second").as_f64() > 0;
    }));
    router.stop();
    CHECK(router.shutdown_summary().computed_prefill_tokens == 125);
}

TEST_CASE("Discovery refresh preserves reconnect backoff and the worker counter baseline") {
    Worker worker;
    auto config              = test_config();
    config.reconnect_base_ms = 500;
    RouterRuntime router(config);
    router.start();
    auto discovery = std::make_shared<router::StaticDiscoveryProvider>();
    router.attach_discovery(discovery);
    discovery->upsert(worker.endpoint());
    REQUIRE(eventually([&] { return router.ready(); }));
    worker.telemetry(1, 500);
    REQUIRE(eventually([&] {
        return snapshot(router).ptr("/cluster_totals/computed_prefill_tokens").as_u64() == 500;
    }));
    const auto before_disconnect = std::chrono::steady_clock::now();
    worker.disconnect();
    REQUIRE(eventually([&] {
        return snapshot(router).ptr("/requests/mux_errors").as_u64() > 0 && !router.ready();
    }));
    discovery->upsert(worker.endpoint());
    REQUIRE(eventually([&] { return router.ready(); }));
    CHECK(std::chrono::steady_clock::now() - before_disconnect >= 500ms);
    // A reconnect can receive the unsequenced bootstrap sample before the next live one.
    worker.telemetry(0, 0);
    worker.telemetry(2, 510);
    REQUIRE(eventually([&] {
        return snapshot(router).ptr("/cluster_totals/computed_prefill_tokens").as_u64() == 510;
    }));

    // Re-register a live worker without changing its Hello identity.
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    worker.telemetry(3, 520);
    REQUIRE(eventually([&] {
        const auto snap = snapshot(router);
        const auto win  = snap.ptr("/window_10s");
        return snap.ptr("/cluster_totals/computed_prefill_tokens").as_u64() == 520 &&
               win.at("prefill_tokens_per_second").as_f64() * win.at("window_seconds").as_f64() ==
                   doctest::Approx(20);
    }));
    const auto snap = snapshot(router);
    CHECK(snap.ptr("/cluster_totals/committed_decode_tokens").as_u64() == 260);
    CHECK(snap.ptr("/window_10s/decode_tokens_per_second").as_f64() *
              snap.ptr("/window_10s/window_seconds").as_f64() ==
          doctest::Approx(10));
}

TEST_CASE(
    "Router SSE resumes journal events, emits compact heartbeats and enforces the subscriber cap") {
    Worker worker;
    RouterRuntime router(test_config());
    router.start();
    Client live(router, "/obs/events?heartbeat_ms=0");
    REQUIRE(live.status() == 200);
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    const auto joined = live.chunk();
    CHECK(joined.find("event: worker_connected\n") != joined.npos);
    const auto recent = Client(router, "/obs/events/recent?limit=1").json_body();
    CHECK(recent.ptr("/service").as_string() == "router");
    REQUIRE(recent.ptr("/events").size() == 1);
    const auto seq = recent.ptr("/events/0/seq").as_u64();
    CHECK(recent.ptr("/events/0/fields/instance_id").as_string() == "u");
    CHECK(joined.starts_with("id: " + std::to_string(seq) + "\n"));

    CHECK(Client(router, "/admin/demote", "{}").status() == 200);
    const auto changed = live.chunk();
    CHECK(changed.find("event: ha_role_changed\n") != changed.npos);
    CHECK(changed.find("\"ha_role\":\"standby\"") != changed.npos);
    Client resume(router, "/obs/events", {}, "Last-Event-ID: " + std::to_string(seq) + "\r\n");
    CHECK(resume.chunk() == changed);
    const auto since =
        Client(router, "/obs/events/recent?since_seq=" + std::to_string(seq)).json_body();
    REQUIRE(since.ptr("/events").size() == 1);
    CHECK(since.ptr("/events/0/seq").as_u64() == seq + 1);
    CHECK(since.ptr("/latest_seq").as_u64() == seq + 1);
    CHECK(Client(router, "/admin/promote", "{}").status() == 200);
    const auto promoted = live.chunk();
    CHECK(promoted.find("\"ha_role\":\"active\"") != promoted.npos);
    Client replay(router, "/obs/events?replay=1&heartbeat_ms=1");
    CHECK(replay.chunk() == promoted);
    const auto heartbeat = replay.chunk();
    REQUIRE(heartbeat.starts_with("event: snapshot\ndata: "));
    const auto compact = json::Doc::parse(heartbeat.substr(heartbeat.find("data: ") + 6));
    CHECK(compact.ptr("/service").as_string() == "router");
    CHECK_FALSE(compact.root().contains("pd_bandwidth_matrix"));
    std::vector<std::unique_ptr<Client>> clients;
    for (std::size_t i = 3; i < obs::EventHub::kMaxSubscribers; ++i) {
        clients.push_back(std::make_unique<Client>(router, "/obs/events"));
        REQUIRE(clients.back()->status() == 200);
    }
    CHECK(Client(router, "/obs/events").status() == 503);
    CHECK(Client(router, "/admin/drain", "{}").status() == 200);
    CHECK(live.chunk().find("event: drain_started\n") != std::string::npos);
    CHECK(router.wait_drained(2s));
}

TEST_CASE(
    "Worker controls resolve on the original mux session while other requests make progress") {
    Worker worker;
    RouterRuntime router(test_config());
    router.start();
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    using Kind = serve::MuxObsQueryKind;

    struct Query {
        std::string path;
        std::string params;
        Kind kind;
    };

    for (const auto& q : {Query{"info", "", Kind::Info}, Query{"snapshot", "", Kind::Snapshot},
                          Query{"snapshot", "detail=compact", Kind::SnapshotCompact},
                          Query{"requests", "state=failed&limit=7", Kind::Requests},
                          Query{"events/recent", "limit=2&since_seq=4", Kind::EventsRecent}}) {
        Client client(router,
                      "/obs/workers/u/" + q.path + (q.params.empty() ? "" : "?" + q.params));
        const auto frame = worker.next(MuxTag::ObsQueryReq);
        REQUIRE(frame.header.stream_id == 0);
        const auto decoded = serve::decode_mux_obs_query_req(frame.payload);
        CHECK(decoded.kind == q.kind);
        CHECK(decoded.query_string == q.params);
        REQUIRE(decoded.query_id != 0);
        worker.send(0, MuxTag::ObsQueryResp,
                    serve::encode_mux_obs_query_resp(
                        {decoded.query_id, 200, R"({"service":"serve","worker":42})"}));
        CHECK(client.json_body().ptr("/worker").as_u64() == 42);
    }
    CHECK(Client(router, "/obs/workers/unknown/info").status() == 404);
    for (const auto invalid : {"{}", "{", R"({"enabled":"true"})", R"({"enabled":1})"})
        CHECK(Client(router, "/admin/workers/u/step-timing", invalid).status() == 400);

    Client read(router, "/obs/workers/u/requests?state=invalid");
    const auto query = serve::decode_mux_obs_query_req(worker.next(MuxTag::ObsQueryReq).payload);
    Client toggle(router, "/admin/workers/u/step-timing", R"({"enabled":false})");
    const auto frame = worker.next(MuxTag::SetStepTiming);
    CHECK(frame.header.stream_id == 0);
    const auto set = serve::decode_mux_set_step_timing(frame.payload);
    CHECK_FALSE(set.enabled);
    REQUIRE(set.query_id != query.query_id);
    worker.send(0, MuxTag::ObsQueryResp,
                serve::encode_mux_obs_query_resp({set.query_id, 200, R"({"enabled":false})"}));
    CHECK_FALSE(toggle.json_body().ptr("/enabled").as_bool());
    worker.send(0, MuxTag::ObsQueryResp,
                serve::encode_mux_obs_query_resp({query.query_id, 400, "{}"}));
    CHECK(read.status() == 400);

    Client unanswered(router, "/obs/workers/u/info");
    (void)worker.next(MuxTag::ObsQueryReq);
    Client inference(router, "/v1/completions", request);
    worker.finish(worker.next(MuxTag::UnifiedRequest).header.stream_id);
    CHECK(inference.status() == 200);
    CHECK(unanswered.status() == 504);

    Client pending(router, "/admin/workers/u/step-timing", R"({"enabled":true})");
    (void)worker.next(MuxTag::SetStepTiming);
    worker.disconnect();
    CHECK(pending.status() == 503);
    REQUIRE(eventually([&] { return !router.ready(); }));
    CHECK(Client(router, "/obs/workers/u/info").status() == 503);
}

TEST_CASE(
    "Router late binding, prefill and import retries preserve request identity and final workers") {
    Worker p1("p1", ServingRole::PrefillOnly, 1);
    Worker p2("p2", ServingRole::PrefillOnly, 2);
    Worker d1("d1", ServingRole::DecodeOnly, 3);
    Worker d2("d2", ServingRole::DecodeOnly, 4);
    RouterRuntime router(test_config());
    router.start();
    for (auto peer : {&p1, &p2, &d1, &d2}) peer->connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    Client client(router, "/v1/completions", request, metrics_header);
    const auto first = p1.next(MuxTag::PrefillRequest);
    p1.send(first.header.stream_id, MuxTag::Error,
            serve::encode_mux_error({500, "worker_error", "failed"}));
    p2.manifest(p2.next(MuxTag::PrefillRequest).header.stream_id, 1);
    (void)p2.next(MuxTag::BindLeasePeer);
    const auto busy = d1.next(MuxTag::DecodeImportRequest);
    d1.send(busy.header.stream_id, MuxTag::Error,
            serve::encode_mux_error({503, "decode_import_busy", "busy"}));
    (void)p2.next(MuxTag::BindLeasePeer);
    const auto retry = d2.next(MuxTag::DecodeImportRequest);
    d2.send(retry.header.stream_id, MuxTag::Imported);
    d2.finish(retry.header.stream_id);
    const auto response = client.json_body();
    CHECK(response.ptr("/ninfer_metrics/prefill_instance_id").as_string() == "p2");
    CHECK(response.ptr("/ninfer_metrics/decode_instance_id").as_string() == "d2");
    CHECK(response.ptr("/ninfer_metrics/prefill_retries").as_u64() == 1);
    CHECK(response.ptr("/ninfer_metrics/decode_retries").as_u64() == 1);
    const auto snap = snapshot(router);
    CHECK(snap.ptr("/routing/prefill_retries_total").as_u64() == 1);
    CHECK(snap.ptr("/routing/decode_retries_total").as_u64() == 1);
    CHECK(snap.ptr("/routing/failovers_total").as_u64() == 2);
    CHECK(snap.ptr("/requests/total").as_u64() == 1);
    CHECK(snap.ptr("/requests/completed").as_u64() == 1);
    CHECK(snap.ptr("/requests/waiting_import").as_u64() == 0);
    CHECK(snap.ptr("/requests/waiting_prefill").as_u64() == 0);
}

TEST_CASE("Router NDJSON request and active traffic heartbeat are structured events") {
    struct LogCapture {
        log::Format format = log::format();
        log::Level level   = log::level();
        std::mutex mu;
        std::vector<std::string> lines;

        LogCapture() {
            log::set_format(log::Format::Json);
            log::set_level(log::Level::Info);
            log::set_observer([this](auto, auto component, auto line) {
                if (component != "router") return;
                std::lock_guard lk(mu);
                lines.emplace_back(line);
            });
        }

        ~LogCapture() {
            log::set_observer({});
            log::set_format(format);
            log::set_level(level);
        }
    } logs;

    Worker worker;
    auto config                    = test_config();
    config.log_requests            = true;
    config.always_return_metrics   = true;
    config.status_log_interval_sec = 1;
    config.request_ledger_capacity = 0;
    RouterRuntime router(config);
    router.start();
    worker.connect(router);
    REQUIRE(eventually([&] { return router.ready(); }));
    Client client(router, "/v1/completions", request);
    worker.finish(worker.next(MuxTag::UnifiedRequest).header.stream_id);
    CHECK(client.json_body().ptr("/ninfer_metrics/phase").as_string() == "completed");
    CHECK(Client(router, "/obs/requests").json_body().ptr("/recent").size() == 0);
    REQUIRE(eventually([&] {
        std::lock_guard lk(logs.mu);
        for (const auto& line : logs.lines)
            if (line.find("\"event\":\"heartbeat\"") != line.npos) return true;
        return false;
    }));
    router.stop();
    std::lock_guard lk(logs.mu);
    bool saw_request = false;
    for (const auto& line : logs.lines) {
        CHECK(line.find('\n') == line.npos);
        const auto doc   = json::Doc::parse(line);
        const auto event = doc.ptr("/event").try_string();
        if (event == "request") {
            saw_request = true;
            CHECK_FALSE(doc.root().contains("message"));
            CHECK(doc.ptr("/request_id").as_u64() != 0);
            CHECK_FALSE(doc.ptr("/trace_id").as_string().empty());
            CHECK(doc.ptr("/fields/route_mode").as_string() == "direct");
            CHECK(doc.ptr("/fields/tpot_ms").as_f64() == doctest::Approx(2));
        } else if (event == "heartbeat") {
            CHECK_FALSE(doc.root().contains("message"));
            CHECK(doc.ptr("/fields/workers_up").as_u64() == 1);
            CHECK(doc.ptr("/fields/requests_total").as_u64() == 1);
            CHECK(doc.ptr("/fields/decode_tokens_per_second").is_number());
        }
    }
    CHECK(saw_request);
}
} // namespace
