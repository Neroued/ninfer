#include "ninfer/net/http.h"
#include "ninfer/net/mux.h"

#include <doctest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace ninfer::net;
using namespace ninfer::engine;

int dial_loopback(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    timeval tv{5, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

void write_all(int fd, std::string_view s) {
    std::size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        REQUIRE(n > 0);
        off += static_cast<std::size_t>(n);
    }
}

std::string read_until_eof(int fd) {
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

std::vector<std::byte> to_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    if (!s.empty()) std::memcpy(out.data(), s.data(), s.size());
    return out;
}

TEST_CASE("MuxFrameHeader 12-byte little-endian codec round-trips exactly") {
    const MuxFrameHeader in{0x12345678U, 0x00ABCDEFU, MuxTag::TokenChunk, kMuxFlagEndStream, 42};
    const auto raw = encode_mux_header(in);
    CHECK(raw.size() == 12);
    const auto out = decode_mux_header(raw);
    CHECK(out == in);
}

TEST_CASE("HttpServer handles chunked bodies, Expect 100-continue, 413 reject, SHUT_WR half-close, "
          "and traceparent") {
    HttpServerConfig cfg;
    cfg.port                   = 0;
    cfg.io_threads             = 2;
    cfg.max_request_body_bytes = 1024;

    std::atomic<bool> saw_shut_wr_cancel{false};
    HttpServer server(cfg, [&](HttpRequest req, std::shared_ptr<ResponseStream> stream) {
        if (req.path == "/echo") {
            stream->send_response(HttpResponse{200, "text/plain", {}, req.body});
            return;
        }
        if (req.path == "/halfclose") {
            stream->set_on_cancel([&]() { saw_shut_wr_cancel.store(true); });
            // Simulate delayed streaming response AFTER client has called shutdown(SHUT_WR)!
            std::thread([stream]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                stream->write_headers(200, "text/event-stream");
                CHECK(stream->write_chunk_blocking("data: hello\n\n",
                                                   std::chrono::milliseconds(500)));
                CHECK(stream->write_chunk_blocking("data: world\n\n",
                                                   std::chrono::milliseconds(500)));
                stream->finish();
            }).detach();
            return;
        }
        stream->send_response(HttpResponse{404, "text/plain", {}, "nope"});
    });
    server.start();

    // 1. Chunked request body + W3C traceparent propagation.
    {
        const int fd         = dial_loopback(server.port());
        const std::string tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        write_all(fd, "POST /echo HTTP/1.1\r\n"
                      "Host: localhost\r\n"
                      "Transfer-Encoding: chunked\r\n"
                      "traceparent: " +
                          tp +
                          "\r\n"
                          "Connection: close\r\n\r\n"
                          "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
        const std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.find("HTTP/1.1 200 OK") == 0);
        CHECK(resp.find("traceparent: " + tp) != std::string::npos);
        CHECK(resp.ends_with("hello world"));
    }

    // 2. Expect: 100-continue accepted when within max_request_body_bytes.
    {
        const int fd = dial_loopback(server.port());
        write_all(fd, "POST /echo HTTP/1.1\r\n"
                      "Host: localhost\r\n"
                      "Expect: 100-continue\r\n"
                      "Content-Length: 4\r\n"
                      "Connection: close\r\n\r\n");
        char buf[128]{};
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        REQUIRE(n > 0);
        CHECK(std::string(buf, static_cast<std::size_t>(n)).find("100 Continue") !=
              std::string::npos);
        write_all(fd, "ping");
        const std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.ends_with("ping"));
    }

    // 3. Expect: 100-continue immediately rejected with 413 when > max_request_body_bytes!
    {
        const int fd = dial_loopback(server.port());
        write_all(fd, "POST /echo HTTP/1.1\r\n"
                      "Host: localhost\r\n"
                      "Expect: 100-continue\r\n"
                      "Content-Length: 99999\r\n"
                      "Connection: close\r\n\r\n");
        const std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.find("HTTP/1.1 413 Payload Too Large") == 0);
    }

    // 4. Client SHUT_WR half-close MUST NOT cancel active SSE stream!
    {
        const int fd = dial_loopback(server.port());
        write_all(fd, "GET /halfclose HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        REQUIRE(::shutdown(fd, SHUT_WR) == 0);
        const std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK_FALSE(saw_shut_wr_cancel.load());
        CHECK(resp.find("HTTP/1.1 200 OK") == 0);
        CHECK(resp.find("data: hello\n\n") != std::string::npos);
        CHECK(resp.find("data: world\n\n") != std::string::npos);
    }

    server.begin_drain();
    CHECK(server.wait_drained(std::chrono::milliseconds(1000)));
    server.stop();
}

TEST_CASE("HttpServer enforces slow-SSE output backpressure and triggers on_cancel") {
    HttpServerConfig cfg;
    cfg.port                        = 0;
    cfg.io_threads                  = 1;
    cfg.stream_high_watermark_bytes = 32 * 1024;
    cfg.stream_low_watermark_bytes  = 8 * 1024;
    cfg.write_timeout_ms            = 120;

    std::atomic<bool> backpressured{false};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> writer_done{false};

    HttpServer server(cfg, [&](HttpRequest, std::shared_ptr<ResponseStream> stream) {
        stream->set_on_cancel([&]() { cancelled.store(true); });
        std::thread([stream, &backpressured, &writer_done]() {
            stream->write_headers(200, "text/event-stream");
            const std::string big_chunk(16 * 1024, 'x');
            for (int i = 0; i < 256; ++i) {
                const auto st = stream->try_write_chunk(big_chunk);
                if (st == WriteStatus::Backpressured) {
                    backpressured.store(true);
                    if (!stream->write_chunk_blocking(big_chunk, std::chrono::milliseconds(150))) {
                        break;
                    }
                } else if (st == WriteStatus::Closed) {
                    break;
                }
            }
            writer_done.store(true);
        }).detach();
    });
    server.start();

    // Open socket, shrink SO_RCVBUF, send request, and deliberately DO NOT READ!
    const int fd        = dial_loopback(server.port());
    const int small_rcv = 4096;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    write_all(fd, "GET /slow HTTP/1.1\r\nHost: localhost\r\n\r\n");

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!writer_done.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::close(fd);
    CHECK(writer_done.load());
    CHECK((backpressured.load() || cancelled.load()));
    CHECK(cancelled.load());

    server.stop();
}

TEST_CASE("Same-port Upgrade ninfer-mux supports 100 concurrent streams, in-band TAG_CANCEL, and "
          "RST/blackhole eviction") {
    HttpServerConfig cfg;
    cfg.port                      = 0;
    cfg.io_threads                = 2;
    cfg.mux_heartbeat_interval_ms = 50;
    cfg.mux_heartbeat_timeout_ms  = 200;

    std::atomic<int> cancel_frames_seen{0};
    std::mutex srv_mu;
    std::vector<std::shared_ptr<MuxSession>> server_sessions;

    HttpServer server(
        cfg,
        [](HttpRequest, std::shared_ptr<ResponseStream> s) {
            s->send_response(HttpResponse{200, "text/plain", {}, "http-ok"});
        },
        [&](std::shared_ptr<MuxSession> sess) {
            {
                std::lock_guard lk(srv_mu);
                server_sessions.push_back(sess);
            }
            sess->set_callbacks(
                [sess, &cancel_frames_seen](MuxFrame f) {
                    if (f.header.tag == MuxTag::Cancel) {
                        cancel_frames_seen.fetch_add(1);
                        return;
                    }
                    // Echo payload back on the same stream_id!
                    (void)sess->send_frame(f.header.stream_id, MuxTag::TokenChunk, f.payload,
                                           kMuxFlagEndStream);
                },
                [](std::string) {});
            sess->start();
        });
    server.start();

    MuxClient client(2);
    MuxSessionConfig mcfg;
    mcfg.heartbeat_interval_ms = 50;
    mcfg.heartbeat_timeout_ms  = 200;
    auto sess                  = client.connect("127.0.0.1", server.port(), "/internal/mux", mcfg);

    std::mutex rx_mu;
    std::unordered_map<std::uint32_t, std::vector<std::byte>> responses;
    std::atomic<bool> closed_cb{false};

    sess->set_callbacks(
        [&](MuxFrame f) {
            std::lock_guard lk(rx_mu);
            responses[f.header.stream_id] = std::move(f.payload);
        },
        [&](std::string) { closed_cb.store(true); });
    sess->start();

    // 1. 100 interleaved concurrent streams over ONE TCP connection!
    std::vector<std::uint32_t> sids;
    sids.reserve(100);
    for (int i = 0; i < 100; ++i) {
        const std::uint32_t sid = sess->allocate_stream_id();
        sids.push_back(sid);
        const auto payload = to_bytes("stream_payload_" + std::to_string(i));
        REQUIRE(sess->send_frame(sid, MuxTag::PrefillRequest, payload));
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    for (;;) {
        {
            std::lock_guard lk(rx_mu);
            if (responses.size() == 100) break;
        }
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    for (int i = 0; i < 100; ++i) {
        CHECK(responses[sids[i]] == to_bytes("stream_payload_" + std::to_string(i)));
    }

    // 2. In-band TAG_CANCEL does NOT tear down the Mux TCP session!
    const std::uint32_t cancel_sid = sess->allocate_stream_id();
    REQUIRE(sess->send_cancel(cancel_sid));
    for (int i = 0; i < 100 && cancel_frames_seen.load() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(cancel_frames_seen.load() == 1);
    CHECK(sess->alive());

    // 3. Server abruptly closes -> client detects dead session in < 50 ms!
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard lk(srv_mu);
        for (auto& s : server_sessions) s->close();
    }
    while (sess->alive() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto detect_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    CHECK_FALSE(sess->alive());
    CHECK(closed_cb.load());
    CHECK(detect_ms < 50);

    server.stop();

    // 4. Silent blackhole peer (accepts Upgrade 101, then never sends Pong) -> heartbeat evicts!
    const int listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(listen_fd >= 0);
    int opt = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    REQUIRE(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    REQUIRE(::listen(listen_fd, 4) == 0);
    socklen_t slen = sizeof(addr);
    REQUIRE(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &slen) == 0);
    const std::uint16_t bh_port = ntohs(addr.sin_port);

    std::atomic<bool> stop_bh{false};
    std::thread bh_server([listen_fd, &stop_bh]() {
        const int cfd = ::accept(listen_fd, nullptr, nullptr);
        if (cfd >= 0) {
            char buf[512];
            (void)::recv(cfd, buf, sizeof(buf), 0);
            const char* ok101 = "HTTP/1.1 101 Switching Protocols\r\nConnection: "
                                "Upgrade\r\nUpgrade: ninfer-mux\r\n\r\n";
            const ssize_t rc  = ::send(cfd, ok101, std::strlen(ok101), MSG_NOSIGNAL);
            (void)rc;
            // Hold socket open silently without ever answering Ping!
            while (!stop_bh.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            ::close(cfd);
        }
        ::close(listen_fd);
    });

    MuxSessionConfig fast_hb;
    fast_hb.heartbeat_interval_ms = 40;
    fast_hb.heartbeat_timeout_ms  = 160;
    auto bh_sess                  = client.connect("127.0.0.1", bh_port, "/internal/mux", fast_hb);
    bh_sess->set_callbacks([](MuxFrame) {}, [](std::string) {});
    bh_sess->start();

    const auto bh_t0 = std::chrono::steady_clock::now();
    while (bh_sess->alive() &&
           std::chrono::steady_clock::now() - bh_t0 < std::chrono::milliseconds(1000)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_FALSE(bh_sess->alive());
    stop_bh.store(true);
    bh_server.join();
}

TEST_CASE("MuxRemoteControlTransport bridges Step 3 HierarchicalControlBus over real TCP 12B Mux") {
    ShmControlConfig node_cfg;
    node_cfg.rank_count = 2;
    ShmControlBus remote_shm(node_cfg);
    NodeProxy proxy(1, {0, 1}, remote_shm);

    ShmControlWorker w0(remote_shm.take_worker_fds(0), 200);
    ShmControlWorker w1(remote_shm.take_worker_fds(1), 200);

    std::atomic<bool> stop_workers{false};
    std::thread th0([&]() {
        while (!stop_workers.load()) {
            if (auto m = w0.wait_broadcast(20)) w0.send_ack(m->step_seq, 0, m->rank_delta);
        }
    });
    std::thread th1([&]() {
        while (!stop_workers.load()) {
            if (auto m = w1.wait_broadcast(20)) w1.send_ack(m->step_seq, 0, m->rank_delta);
        }
    });

    HttpServerConfig scfg;
    scfg.port       = 0;
    scfg.io_threads = 1;
    std::mutex proxy_mu;
    std::vector<std::shared_ptr<MuxSession>> proxy_sessions;
    HttpServer node_server(
        scfg,
        [](HttpRequest, std::shared_ptr<ResponseStream> s) {
            s->send_response(HttpResponse{404, "text/plain", {}, ""});
        },
        [&](std::shared_ptr<MuxSession> sess) {
            MuxRemoteControlTransport::bind_proxy_session(proxy, sess);
            std::lock_guard lk(proxy_mu);
            proxy_sessions.push_back(std::move(sess));
        });
    node_server.start();

    MuxClient client(1);
    MuxRemoteControlTransport transport;
    transport.attach_node_session(1, client.connect("127.0.0.1", node_server.port()));

    HierarchicalControlBus hbus(2, nullptr, {}, &transport, {{1, {0, 1}}});
    CHECK(hbus.peer_alive(0));
    CHECK(hbus.peer_alive(1));

    const auto shared = to_bytes("tcp_mux_shared_step");
    const std::vector<RankDelta> deltas{{0, to_bytes("d0")}, {1, to_bytes("d1")}};
    hbus.broadcast_step(1, shared, deltas);
    const auto acks1 = hbus.wait_acks(1, 2, 1000);
    CHECK(acks1.size() == 2);

    stop_workers.store(true);
    th0.join();
    th1.join();
    for (auto& s : proxy_sessions) s->close();
    node_server.stop();
}

} // namespace
