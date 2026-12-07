#include "ninfer/net/mux.h"

#include "mux_internal.h"

#include <asio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::net {
namespace {

void write_u32_le(std::byte* dst, std::uint32_t v) noexcept {
    dst[0] = static_cast<std::byte>(v & 0xFFU);
    dst[1] = static_cast<std::byte>((v >> 8) & 0xFFU);
    dst[2] = static_cast<std::byte>((v >> 16) & 0xFFU);
    dst[3] = static_cast<std::byte>((v >> 24) & 0xFFU);
}

void write_u16_le(std::byte* dst, std::uint16_t v) noexcept {
    dst[0] = static_cast<std::byte>(v & 0xFFU);
    dst[1] = static_cast<std::byte>((v >> 8) & 0xFFU);
}

void write_u64_le(std::byte* dst, std::uint64_t v) noexcept {
    write_u32_le(dst, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
    write_u32_le(dst + 4, static_cast<std::uint32_t>(v >> 32));
}

std::uint32_t read_u32_le(const std::byte* src) noexcept {
    return static_cast<std::uint32_t>(src[0]) | (static_cast<std::uint32_t>(src[1]) << 8) |
           (static_cast<std::uint32_t>(src[2]) << 16) | (static_cast<std::uint32_t>(src[3]) << 24);
}

std::uint16_t read_u16_le(const std::byte* src) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(src[0]) |
                                      (static_cast<std::uint16_t>(src[1]) << 8));
}

std::uint64_t read_u64_le(const std::byte* src) noexcept {
    return static_cast<std::uint64_t>(read_u32_le(src)) |
           (static_cast<std::uint64_t>(read_u32_le(src + 4)) << 32);
}

std::uint64_t steady_now_us() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

void append_u32(std::vector<std::byte>& buf, std::uint32_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 4);
    write_u32_le(buf.data() + off, v);
}

void append_u64(std::vector<std::byte>& buf, std::uint64_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 8);
    write_u64_le(buf.data() + off, v);
}

void append_bytes(std::vector<std::byte>& buf, std::span<const std::byte> data) {
    if (!data.empty()) buf.insert(buf.end(), data.begin(), data.end());
}

} // namespace

std::array<std::byte, kMuxHeaderBytes> encode_mux_header(MuxFrameHeader hdr) noexcept {
    std::array<std::byte, kMuxHeaderBytes> raw{};
    write_u32_le(raw.data() + 0, hdr.stream_id);
    write_u32_le(raw.data() + 4, hdr.length);
    raw[8] = static_cast<std::byte>(hdr.tag);
    raw[9] = static_cast<std::byte>(hdr.flags);
    write_u16_le(raw.data() + 10, hdr.reserved);
    return raw;
}

MuxFrameHeader decode_mux_header(std::span<const std::byte, kMuxHeaderBytes> raw) noexcept {
    MuxFrameHeader hdr;
    hdr.stream_id = read_u32_le(raw.data() + 0);
    hdr.length    = read_u32_le(raw.data() + 4);
    hdr.tag       = static_cast<MuxTag>(raw[8]);
    hdr.flags     = static_cast<std::uint8_t>(raw[9]);
    hdr.reserved  = read_u16_le(raw.data() + 10);
    return hdr;
}

// ---------- MuxSession ----------

struct MuxSessionCore : std::enable_shared_from_this<MuxSessionCore> {
    // Declared FIRST so io_context outlives strand, socket, and timer on destruction!
    std::shared_ptr<void> io_owner;
    asio::strand<asio::any_io_executor> strand;
    asio::ip::tcp::socket socket;
    asio::steady_timer hb_timer;
    MuxSessionConfig cfg;

    std::atomic<bool> alive{true};
    std::atomic<std::uint32_t> next_stream_id{1};
    std::atomic<std::uint64_t> last_rtt_us{0};
    std::atomic<std::size_t> queued_send_bytes{0};

    MuxSession::FrameCallback on_frame;
    MuxSession::ClosedCallback on_closed;
    std::mutex cb_mutex;

    std::vector<std::byte> read_buf;
    std::array<std::byte, 16384> tmp_read{};
    std::deque<std::vector<std::byte>> send_queue;
    bool writing = false;
    bool closed  = false;
    std::chrono::steady_clock::time_point last_rx;

    MuxSessionCore(std::shared_ptr<void> owner, asio::ip::tcp::socket sock, bool client,
                   MuxSessionConfig config, std::vector<std::byte> initial_bytes)
        : io_owner(std::move(owner)), strand(asio::make_strand(sock.get_executor())),
          socket(std::move(sock)), hb_timer(strand), cfg(config), next_stream_id(client ? 1U : 2U),
          read_buf(std::move(initial_bytes)), last_rx(std::chrono::steady_clock::now()) {
        asio::error_code ec;
        socket.set_option(asio::ip::tcp::no_delay(true), ec);
    }

    void start() {
        auto self = shared_from_this();
        asio::post(strand, [self]() {
            if (self->closed) return;
            self->last_rx = std::chrono::steady_clock::now();
            self->drain_read_buffer();
            if (!self->closed) {
                self->arm_read();
                self->arm_heartbeat();
            }
        });
    }

    void fail_and_close(const std::string& reason) {
        if (closed) return;
        closed = true;
        alive.store(false, std::memory_order_release);
        hb_timer.cancel();
        asio::error_code ec;
        socket.shutdown(asio::ip::tcp::socket::shutdown_both, ec);
        socket.close(ec);

        MuxSession::FrameCallback old_frame;
        MuxSession::ClosedCallback cb;
        {
            std::lock_guard lk(cb_mutex);
            cb        = std::move(on_closed);
            old_frame = std::move(on_frame);
            on_frame  = {};
            on_closed = {};
        }
        old_frame = {};
        if (cb) cb(reason);
    }

    void arm_heartbeat() {
        if (closed || cfg.heartbeat_interval_ms == 0 || cfg.heartbeat_timeout_ms == 0) return;
        hb_timer.expires_after(std::chrono::milliseconds(cfg.heartbeat_interval_ms));
        auto self = shared_from_this();
        hb_timer.async_wait([self](const asio::error_code& ec) {
            if (ec || self->closed) return;
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - self->last_rx)
                                        .count();
            if (elapsed_ms >= static_cast<std::int64_t>(self->cfg.heartbeat_timeout_ms)) {
                self->fail_and_close("mux heartbeat timeout");
                return;
            }
            std::vector<std::byte> ts_bytes(8);
            write_u64_le(ts_bytes.data(), steady_now_us());
            self->enqueue_on_strand(
                MuxFrame{MuxFrameHeader{0, 8, MuxTag::Ping, 0, 0}, std::move(ts_bytes)});
            self->arm_heartbeat();
        });
    }

    void arm_read() {
        if (closed) return;
        auto self = shared_from_this();
        socket.async_read_some(
            asio::buffer(tmp_read),
            asio::bind_executor(strand, [self](const asio::error_code& ec, std::size_t n) {
                if (self->closed) return;
                if (ec) {
                    self->fail_and_close(ec == asio::error::eof ? "mux peer eof" : ec.message());
                    return;
                }
                self->last_rx = std::chrono::steady_clock::now();
                self->read_buf.insert(self->read_buf.end(), self->tmp_read.begin(),
                                      self->tmp_read.begin() + n);
                self->drain_read_buffer();
                if (!self->closed) self->arm_read();
            }));
    }

    void drain_read_buffer() {
        std::size_t consumed = 0;
        while (!closed && (read_buf.size() - consumed) >= kMuxHeaderBytes) {
            std::span<const std::byte, kMuxHeaderBytes> hdr_span(read_buf.data() + consumed,
                                                                 kMuxHeaderBytes);
            const MuxFrameHeader hdr = decode_mux_header(hdr_span);
            if (hdr.length > cfg.max_frame_payload_bytes) {
                fail_and_close("mux frame payload exceeds limit");
                return;
            }
            const std::size_t frame_bytes = kMuxHeaderBytes + hdr.length;
            if ((read_buf.size() - consumed) < frame_bytes) break;

            MuxFrame frame;
            frame.header = hdr;
            if (hdr.length > 0) {
                frame.payload.assign(read_buf.begin() + consumed + kMuxHeaderBytes,
                                     read_buf.begin() + consumed + frame_bytes);
            }
            consumed += frame_bytes;

            if (hdr.stream_id == 0 && hdr.tag == MuxTag::Ping) {
                MuxFrame pong;
                pong.header  = MuxFrameHeader{0, static_cast<std::uint32_t>(frame.payload.size()),
                                             MuxTag::Pong, 0, 0};
                pong.payload = std::move(frame.payload);
                enqueue_on_strand(std::move(pong));
                continue;
            }
            if (hdr.stream_id == 0 && hdr.tag == MuxTag::Pong) {
                if (frame.payload.size() == 8) {
                    const std::uint64_t sent_us = read_u64_le(frame.payload.data());
                    const std::uint64_t now_us  = steady_now_us();
                    if (now_us >= sent_us) {
                        last_rtt_us.store(now_us - sent_us, std::memory_order_release);
                    }
                }
                continue;
            }

            MuxSession::FrameCallback cb;
            {
                std::lock_guard lk(cb_mutex);
                cb = on_frame;
            }
            if (cb) cb(std::move(frame));
        }
        if (consumed > 0) {
            if (consumed == read_buf.size()) {
                read_buf.clear();
            } else {
                read_buf.erase(read_buf.begin(), read_buf.begin() + consumed);
            }
        }
    }

    void enqueue_on_strand(MuxFrame frame) {
        if (closed) return;
        frame.header.length = static_cast<std::uint32_t>(frame.payload.size());
        const auto raw_hdr  = encode_mux_header(frame.header);
        std::vector<std::byte> wire(kMuxHeaderBytes + frame.payload.size());
        std::memcpy(wire.data(), raw_hdr.data(), kMuxHeaderBytes);
        if (!frame.payload.empty()) {
            std::memcpy(wire.data() + kMuxHeaderBytes, frame.payload.data(), frame.payload.size());
        }
        queued_send_bytes.fetch_add(wire.size(), std::memory_order_acq_rel);
        send_queue.push_back(std::move(wire));
        if (!writing) do_write();
    }

    void do_write() {
        if (closed || send_queue.empty()) {
            writing = false;
            return;
        }
        writing   = true;
        auto self = shared_from_this();
        std::vector<asio::const_buffer> bufs;
        const std::size_t batch = std::min<std::size_t>(send_queue.size(), 32);
        bufs.reserve(batch);
        std::size_t total_batch_bytes = 0;
        for (std::size_t i = 0; i < batch; ++i) {
            bufs.push_back(asio::buffer(send_queue[i]));
            total_batch_bytes += send_queue[i].size();
        }
        asio::async_write(socket, bufs,
                          asio::bind_executor(strand, [self, batch, total_batch_bytes](
                                                          const asio::error_code& ec, std::size_t) {
                              for (std::size_t i = 0; i < batch && !self->send_queue.empty(); ++i) {
                                  self->send_queue.pop_front();
                              }
                              const std::size_t prev = self->queued_send_bytes.fetch_sub(
                                  total_batch_bytes, std::memory_order_acq_rel);
                              if (prev < total_batch_bytes) {
                                  self->queued_send_bytes.store(0, std::memory_order_release);
                              }
                              if (ec) {
                                  self->fail_and_close(ec.message());
                                  return;
                              }
                              self->do_write();
                          }));
    }
};

struct MuxSession::Impl {
    std::shared_ptr<MuxSessionCore> core;
};

namespace detail {
std::shared_ptr<MuxSession> make_mux_session_from_socket(std::shared_ptr<void> io_owner,
                                                         asio::ip::tcp::socket socket,
                                                         bool is_client, MuxSessionConfig cfg,
                                                         std::vector<std::byte> initial_bytes) {
    auto core = std::make_shared<MuxSessionCore>(std::move(io_owner), std::move(socket), is_client,
                                                 cfg, std::move(initial_bytes));
    auto impl = std::make_unique<MuxSession::Impl>(MuxSession::Impl{std::move(core)});
    return std::make_shared<MuxSession>(std::move(impl));
}
} // namespace detail

MuxSession::MuxSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

MuxSession::~MuxSession() { close(); }

void MuxSession::set_callbacks(FrameCallback on_frame, ClosedCallback on_closed) {
    std::lock_guard lk(impl_->core->cb_mutex);
    impl_->core->on_frame  = std::move(on_frame);
    impl_->core->on_closed = std::move(on_closed);
}

void MuxSession::start() { impl_->core->start(); }

std::uint32_t MuxSession::allocate_stream_id() noexcept {
    return impl_->core->next_stream_id.fetch_add(2U, std::memory_order_relaxed);
}

bool MuxSession::send_frame(MuxFrame frame) {
    auto& core = *impl_->core;
    if (!core.alive.load(std::memory_order_acquire)) return false;
    const std::size_t bytes = kMuxHeaderBytes + frame.payload.size();
    if (frame.payload.size() > core.cfg.max_frame_payload_bytes) return false;
    if (core.queued_send_bytes.load(std::memory_order_acquire) + bytes >
        core.cfg.max_send_queue_bytes) {
        return false;
    }
    auto c = impl_->core;
    asio::post(c->strand,
               [c, f = std::move(frame)]() mutable { c->enqueue_on_strand(std::move(f)); });
    return true;
}

bool MuxSession::send_frame(std::uint32_t stream_id, MuxTag tag, std::span<const std::byte> payload,
                            std::uint8_t flags) {
    MuxFrame f;
    f.header.stream_id = stream_id;
    f.header.length    = static_cast<std::uint32_t>(payload.size());
    f.header.tag       = tag;
    f.header.flags     = flags;
    if (!payload.empty()) f.payload.assign(payload.begin(), payload.end());
    return send_frame(std::move(f));
}

bool MuxSession::send_cancel(std::uint32_t stream_id) {
    return send_frame(stream_id, MuxTag::Cancel, {}, kMuxFlagEndStream);
}

void MuxSession::close() {
    if (!impl_ || !impl_->core) return;
    auto c = impl_->core;
    // If already closed (e.g. during HttpServer::stop or peer EOF), never post onto a stopped
    // io_context!
    if (!c->alive.exchange(false, std::memory_order_acq_rel)) return;
    asio::post(c->strand, [c]() { c->fail_and_close("closed"); });
}

bool MuxSession::alive() const noexcept {
    return impl_ && impl_->core && impl_->core->alive.load(std::memory_order_acquire);
}

std::uint64_t MuxSession::last_rtt_us() const noexcept {
    return impl_ && impl_->core ? impl_->core->last_rtt_us.load(std::memory_order_acquire) : 0;
}

// ---------- MuxClient ----------

struct MuxClientIoHolder {
    asio::io_context ioc;
    asio::executor_work_guard<asio::io_context::executor_type> work;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::vector<std::weak_ptr<MuxSession>> live_sessions;
    std::atomic<bool> stopped{false};

    explicit MuxClientIoHolder(std::uint32_t io_threads) : work(asio::make_work_guard(ioc)) {
        const std::uint32_t n = std::max(1U, io_threads);
        threads.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            threads.emplace_back([this]() { ioc.run(); });
        }
    }

    ~MuxClientIoHolder() { stop(); }

    void register_session(const std::shared_ptr<MuxSession>& s) {
        std::lock_guard lk(mu);
        live_sessions.push_back(s);
    }

    void stop() {
        if (stopped.exchange(true, std::memory_order_acq_rel)) return;
        std::vector<std::shared_ptr<MuxSession>> to_close;
        {
            std::lock_guard lk(mu);
            for (const auto& w : live_sessions) {
                if (auto s = w.lock()) to_close.push_back(std::move(s));
            }
            live_sessions.clear();
        }
        for (auto& s : to_close) s->close();
        work.reset();
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
        threads.clear();
    }
};

struct MuxClient::Impl {
    std::shared_ptr<MuxClientIoHolder> io;

    explicit Impl(std::uint32_t io_threads) : io(std::make_shared<MuxClientIoHolder>(io_threads)) {}

    ~Impl() {
        if (io) io->stop();
    }
};

MuxClient::MuxClient(std::uint32_t io_threads) : impl_(std::make_unique<Impl>(io_threads)) {}

MuxClient::~MuxClient() = default;

std::shared_ptr<MuxSession> MuxClient::connect(std::string_view host, std::uint16_t port,
                                               std::string_view path, MuxSessionConfig cfg,
                                               std::uint32_t connect_timeout_ms) {
    asio::ip::tcp::resolver resolver(impl_->io->ioc);
    auto endpoints = resolver.resolve(std::string(host), std::to_string(port));

    asio::ip::tcp::socket sock(impl_->io->ioc);
    asio::steady_timer timer(impl_->io->ioc);
    asio::error_code connect_ec;
    bool done = false;
    std::mutex mu;
    std::condition_variable cv;

    timer.expires_after(std::chrono::milliseconds(std::max(1U, connect_timeout_ms)));
    timer.async_wait([&](const asio::error_code& ec) {
        if (!ec) {
            asio::error_code close_ec;
            sock.close(close_ec);
        }
    });

    asio::async_connect(sock, endpoints,
                        [&](const asio::error_code& ec, const asio::ip::tcp::endpoint&) {
                            timer.cancel();
                            {
                                std::lock_guard lk(mu);
                                connect_ec = ec;
                                done       = true;
                            }
                            cv.notify_one();
                        });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&]() { return done; });
    }
    if (connect_ec) {
        throw std::runtime_error("MuxClient connect failed: " + connect_ec.message());
    }

    asio::error_code ec;
    sock.set_option(asio::ip::tcp::no_delay(true), ec);

    // Fixed minimal HTTP/1.1 Upgrade: ninfer-mux handshake (zero full HTTP client library!).
    const std::string req = "GET " + std::string(path) + " HTTP/1.1\r\n" +
                            "Host: " + std::string(host) + ":" + std::to_string(port) + "\r\n" +
                            "Connection: Upgrade\r\n" + "Upgrade: ninfer-mux\r\n\r\n";
    asio::write(sock, asio::buffer(req));

    std::string resp;
    std::array<char, 1024> buf{};
    std::size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const std::size_t n = sock.read_some(asio::buffer(buf));
        resp.append(buf.data(), n);
        hdr_end = resp.find("\r\n\r\n");
        if (resp.size() > 8192) {
            throw std::runtime_error("MuxClient handshake response header too large");
        }
    }
    if (resp.find("HTTP/1.1 101") != 0) {
        throw std::runtime_error("MuxClient upgrade rejected: " +
                                 resp.substr(0, std::min<std::size_t>(resp.size(), 64)));
    }

    std::vector<std::byte> trailing;
    const std::size_t body_off = hdr_end + 4;
    if (body_off < resp.size()) {
        trailing.resize(resp.size() - body_off);
        std::memcpy(trailing.data(), resp.data() + body_off, trailing.size());
    }
    auto sess = detail::make_mux_session_from_socket(impl_->io, std::move(sock), /*is_client=*/true,
                                                     cfg, std::move(trailing));
    impl_->io->register_session(sess);
    return sess;
}

// ---------- MuxPool ----------

struct MuxPool::Impl {
    MuxClient& client;
    std::string host;
    std::uint16_t port  = 0;
    std::uint32_t count = 1;
    MuxSessionConfig cfg;
    std::string path;

    mutable std::mutex mu;
    std::vector<std::shared_ptr<MuxSession>> sessions;
    std::atomic<std::uint64_t> rr{0};
    std::atomic<bool> all_closed_notified{false};
    MuxSession::ClosedCallback on_all_closed;

    Impl(MuxClient& c, std::string h, std::uint16_t p, std::uint32_t n, MuxSessionConfig sc,
         std::string pa)
        : client(c), host(std::move(h)), port(p), count(std::max(1U, n)), cfg(sc),
          path(std::move(pa)) {}
};

MuxPool::MuxPool(MuxClient& client, std::string host, std::uint16_t port,
                 std::uint32_t connection_count, MuxSessionConfig cfg, std::string path)
    : impl_(std::make_shared<Impl>(client, std::move(host), port, connection_count, cfg,
                                   std::move(path))) {}

MuxPool::~MuxPool() { close_all(); }

void MuxPool::start(MuxSession::FrameCallback on_frame, MuxSession::ClosedCallback on_all_closed) {
    std::vector<std::shared_ptr<MuxSession>> created;
    created.reserve(impl_->count);
    {
        std::lock_guard lk(impl_->mu);
        impl_->on_all_closed = std::move(on_all_closed);
    }

    for (std::uint32_t i = 0; i < impl_->count; ++i) {
        auto sess = impl_->client.connect(impl_->host, impl_->port, impl_->path, impl_->cfg);
        std::weak_ptr<Impl> weak_impl = impl_;
        sess->set_callbacks(on_frame, [weak_impl](std::string reason) {
            auto imp = weak_impl.lock();
            if (!imp) return;
            std::size_t alive = 0;
            MuxSession::ClosedCallback cb;
            {
                std::lock_guard lk(imp->mu);
                for (const auto& s : imp->sessions) {
                    if (s && s->alive()) ++alive;
                }
                if (alive == 0 &&
                    !imp->all_closed_notified.exchange(true, std::memory_order_acq_rel)) {
                    cb = imp->on_all_closed;
                }
            }
            if (cb) cb(std::move(reason));
        });
        created.push_back(std::move(sess));
    }

    {
        std::lock_guard lk(impl_->mu);
        impl_->sessions = created;
    }
    for (auto& s : created) s->start();
}

std::shared_ptr<MuxSession> MuxPool::pick_session() noexcept {
    std::lock_guard lk(impl_->mu);
    if (impl_->sessions.empty()) return nullptr;
    const std::size_t n = impl_->sessions.size();
    const std::size_t start =
        static_cast<std::size_t>(impl_->rr.fetch_add(1U, std::memory_order_relaxed) % n);
    for (std::size_t i = 0; i < n; ++i) {
        auto& s = impl_->sessions[(start + i) % n];
        if (s && s->alive()) return s;
    }
    return nullptr;
}

std::size_t MuxPool::alive_sessions() const noexcept {
    std::lock_guard lk(impl_->mu);
    std::size_t n = 0;
    for (const auto& s : impl_->sessions) {
        if (s && s->alive()) ++n;
    }
    return n;
}

void MuxPool::close_all() {
    if (!impl_) return;
    impl_->all_closed_notified.store(true, std::memory_order_release);
    std::vector<std::shared_ptr<MuxSession>> to_close;
    {
        std::lock_guard lk(impl_->mu);
        impl_->on_all_closed = nullptr;
        to_close.swap(impl_->sessions);
    }
    for (auto& s : to_close) {
        if (s) s->close();
    }
}

// ---------- MuxRemoteControlTransport (Step 3 <-> Step 4 bridge) ----------

struct MuxRemoteControlTransport::NodeLink {
    std::shared_ptr<MuxSession> session;
    std::mutex ack_mu;
    std::vector<engine::WorkerAck> acks;
};

MuxRemoteControlTransport::~MuxRemoteControlTransport() {
    for (auto& link : nodes_) {
        if (link && link->session) link->session->close();
    }
}

void MuxRemoteControlTransport::attach_node_session(std::uint32_t node_id,
                                                    std::shared_ptr<MuxSession> session) {
    if (!session) throw std::invalid_argument("MuxRemoteControlTransport null session");
    if (node_id >= nodes_.size()) nodes_.resize(node_id + 1);
    auto link       = std::make_shared<NodeLink>();
    link->session   = session;
    nodes_[node_id] = link;

    session->set_callbacks(
        [link](MuxFrame frame) {
            if (frame.header.tag != MuxTag::ControlAck || frame.payload.size() < 20) return;
            const std::byte* p = frame.payload.data();
            engine::WorkerAck ack;
            ack.rank               = read_u32_le(p + 0);
            ack.status             = static_cast<std::int32_t>(read_u32_le(p + 4));
            ack.step_seq           = read_u64_le(p + 8);
            const std::uint32_t pl = read_u32_le(p + 16);
            if (20U + pl <= frame.payload.size() && pl > 0) {
                ack.payload.assign(frame.payload.begin() + 20, frame.payload.begin() + 20 + pl);
            }
            std::lock_guard lk(link->ack_mu);
            link->acks.push_back(std::move(ack));
        },
        [](std::string) {});
    session->start();
}

void MuxRemoteControlTransport::bind_proxy_session(engine::NodeProxy& proxy,
                                                   std::shared_ptr<MuxSession> session) {
    if (!session) throw std::invalid_argument("bind_proxy_session null session");
    std::weak_ptr<MuxSession> weak_sess = session;
    session->set_callbacks(
        [&proxy, weak_sess](MuxFrame frame) {
            if (frame.header.tag != MuxTag::ControlBroadcast || frame.payload.size() < 20) return;
            const std::byte* p = frame.payload.data();
            std::size_t off    = 0;
            engine::NodeEnvelope env;
            env.node_id = read_u32_le(p + off);
            off += 4;
            env.step_seq = read_u64_le(p + off);
            off += 8;
            const std::uint32_t shared_len = read_u32_le(p + off);
            off += 4;
            const std::uint32_t delta_cnt = read_u32_le(p + off);
            off += 4;
            if (off + shared_len > frame.payload.size()) return;
            env.shared_payload.assign(frame.payload.begin() + off,
                                      frame.payload.begin() + off + shared_len);
            off += shared_len;
            env.rank_deltas.reserve(delta_cnt);
            for (std::uint32_t i = 0; i < delta_cnt; ++i) {
                if (off + 8 > frame.payload.size()) return;
                const std::uint32_t r = read_u32_le(p + off);
                off += 4;
                const std::uint32_t dl = read_u32_le(p + off);
                off += 4;
                if (off + dl > frame.payload.size()) return;
                engine::RankDelta rd;
                rd.rank = r;
                rd.payload.assign(frame.payload.begin() + off, frame.payload.begin() + off + dl);
                off += dl;
                env.rank_deltas.push_back(std::move(rd));
            }
            proxy.on_node_envelope(env);

            // Collect local worker ACKs for this step (typically < 15 us over SHM) and relay back.
            if (auto s = weak_sess.lock()) {
                const std::size_t expected = proxy.global_ranks().size();
                std::size_t sent           = 0;
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (sent < expected && s->alive() &&
                       std::chrono::steady_clock::now() < deadline) {
                    const auto acks = proxy.poll_relayed_acks();
                    for (const auto& ack : acks) {
                        std::vector<std::byte> out;
                        out.reserve(20 + ack.payload.size());
                        append_u32(out, ack.rank);
                        append_u32(out, static_cast<std::uint32_t>(ack.status));
                        append_u64(out, ack.step_seq);
                        append_u32(out, static_cast<std::uint32_t>(ack.payload.size()));
                        append_bytes(out, ack.payload);
                        (void)s->send_frame(0, MuxTag::ControlAck, out);
                        if (ack.step_seq == env.step_seq) ++sent;
                    }
                    if (sent < expected) std::this_thread::yield();
                }
            }
        },
        [](std::string) {});
    session->start();
}

void MuxRemoteControlTransport::send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                                             std::span<const std::byte> shared_payload,
                                             std::span<const engine::RankDelta> rank_deltas) {
    if (node_id >= nodes_.size() || !nodes_[node_id] || !nodes_[node_id]->session) return;
    std::vector<std::byte> wire;
    wire.reserve(20 + shared_payload.size() + rank_deltas.size() * 16);
    append_u32(wire, node_id);
    append_u64(wire, step_seq);
    append_u32(wire, static_cast<std::uint32_t>(shared_payload.size()));
    append_u32(wire, static_cast<std::uint32_t>(rank_deltas.size()));
    append_bytes(wire, shared_payload);
    for (const auto& rd : rank_deltas) {
        append_u32(wire, rd.rank);
        append_u32(wire, static_cast<std::uint32_t>(rd.payload.size()));
        append_bytes(wire, rd.payload);
    }
    (void)nodes_[node_id]->session->send_frame(0, MuxTag::ControlBroadcast, wire);
}

std::vector<engine::WorkerAck> MuxRemoteControlTransport::poll_acks_from_nodes() {
    std::vector<engine::WorkerAck> out;
    for (auto& link : nodes_) {
        if (!link) continue;
        std::lock_guard lk(link->ack_mu);
        out.insert(out.end(), std::make_move_iterator(link->acks.begin()),
                   std::make_move_iterator(link->acks.end()));
        link->acks.clear();
    }
    return out;
}

bool MuxRemoteControlTransport::node_alive(std::uint32_t node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id] || !nodes_[node_id]->session) return false;
    return nodes_[node_id]->session->alive();
}

} // namespace ninfer::net
