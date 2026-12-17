#include "ninfer/net/mux.h"

#include "mux_internal.h"

#include <asio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <future>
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

std::uint64_t next_session_id() noexcept {
    static std::atomic<std::uint64_t> g_next_session_id{1};
    return g_next_session_id.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t steady_now_us() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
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

    std::uint64_t id = next_session_id();
    std::atomic<bool> alive{true};
    bool is_client = true;
    std::atomic<std::uint32_t> next_stream_id{1};
    std::atomic<std::uint64_t> last_rtt_us{0};
    std::atomic<std::size_t> queued_send_bytes{0};

    MuxSession::FrameCallback on_frame;
    MuxSession::ClosedCallback on_closed;
    std::mutex cb_mutex;

    std::vector<std::byte> read_buf;
    std::array<std::byte, 16384> tmp_read{};
    std::deque<std::vector<std::byte>> ctrl_send_queue;
    std::deque<std::vector<std::byte>> data_send_queue;
    bool writing = false;
    bool closed  = false;
    std::chrono::steady_clock::time_point last_rx;

    MuxSessionCore(std::shared_ptr<void> owner, asio::ip::tcp::socket sock, bool client,
                   MuxSessionConfig config, std::vector<std::byte> initial_bytes)
        : io_owner(std::move(owner)), strand(asio::make_strand(sock.get_executor())),
          socket(std::move(sock)), hb_timer(strand), cfg(config), is_client(client), next_stream_id(client ? 1U : 2U),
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

    static bool is_control_tag(MuxTag tag) noexcept {
        switch (tag) {
        case MuxTag::Ping:
        case MuxTag::Pong:
        case MuxTag::Cancel:
        case MuxTag::ControlBroadcast:
        case MuxTag::ControlAck:
        case MuxTag::Hello:
        case MuxTag::DrainNotice:
            return true;
        default:
            return false;
        }
    }

    void sub_queued_bytes(std::size_t n) noexcept {
        if (n == 0) return;
        const std::size_t prev = queued_send_bytes.fetch_sub(n, std::memory_order_acq_rel);
        if (prev < n) queued_send_bytes.store(0, std::memory_order_release);
    }

    void enqueue_on_strand(MuxFrame frame, bool pre_reserved = false) {
        const std::size_t wire_len = kMuxHeaderBytes + frame.payload.size();
        if (closed) {
            if (pre_reserved) sub_queued_bytes(wire_len);
            return;
        }
        frame.header.length = static_cast<std::uint32_t>(frame.payload.size());
        const auto raw_hdr  = encode_mux_header(frame.header);
        std::vector<std::byte> wire(wire_len);
        std::memcpy(wire.data(), raw_hdr.data(), kMuxHeaderBytes);
        if (!frame.payload.empty()) {
            std::memcpy(wire.data() + kMuxHeaderBytes, frame.payload.data(), frame.payload.size());
        }
        if (!pre_reserved) {
            queued_send_bytes.fetch_add(wire_len, std::memory_order_acq_rel);
        }
        // D09: Keep Cancel strictly causally ordered behind any unsent data frames for the same
        // stream_id; use the priority control lane only when stream_id's start is already sent!
        bool use_ctrl_lane = is_control_tag(frame.header.tag);
        if (frame.header.tag == MuxTag::Cancel && frame.header.stream_id != 0) {
            for (const auto& qf : data_send_queue) {
                if (qf.size() >= 4 && read_u32_le(qf.data()) == frame.header.stream_id) {
                    use_ctrl_lane = false;
                    break;
                }
            }
        }
        if (use_ctrl_lane) {
            ctrl_send_queue.push_back(std::move(wire));
        } else {
            data_send_queue.push_back(std::move(wire));
        }
        if (!writing) do_write();
    }

    void do_write() {
        if (closed || (ctrl_send_queue.empty() && data_send_queue.empty())) {
            writing = false;
            return;
        }
        writing       = true;
        auto self     = shared_from_this();
        auto inflight = std::make_shared<std::vector<std::vector<std::byte>>>();
        inflight->reserve(32);
        std::vector<asio::const_buffer> bufs;
        bufs.reserve(32);
        std::size_t total_batch_bytes = 0;
        while (!ctrl_send_queue.empty() && bufs.size() < 32) {
            inflight->push_back(std::move(ctrl_send_queue.front()));
            ctrl_send_queue.pop_front();
            bufs.push_back(asio::buffer(inflight->back()));
            total_batch_bytes += inflight->back().size();
        }
        while (!data_send_queue.empty() && bufs.size() < 32) {
            inflight->push_back(std::move(data_send_queue.front()));
            data_send_queue.pop_front();
            bufs.push_back(asio::buffer(inflight->back()));
            total_batch_bytes += inflight->back().size();
        }
        asio::async_write(
            socket, bufs,
            asio::bind_executor(strand, [self, inflight = std::move(inflight), total_batch_bytes](
                                            const asio::error_code& ec, std::size_t) {
                self->sub_queued_bytes(total_batch_bytes);
                if (ec || self->closed) {
                    self->writing = false;
                    self->fail_and_close(ec ? ec.message() : "mux closed");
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

std::uint64_t MuxSession::session_id() const noexcept { return impl_->core->id; }

std::uint32_t MuxSession::allocate_stream_id() noexcept {
    auto& core = *impl_->core;
    const std::uint32_t base = core.is_client ? 1U : 2U;
    std::uint32_t cur        = core.next_stream_id.load(std::memory_order_relaxed);
    for (;;) {
        const std::uint32_t id   = (cur == 0) ? base : cur;
        std::uint32_t next       = id + 2U;
        if (next == 0) next      = base;
        if (core.next_stream_id.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            return id;
        }
    }
}

void MuxSession::post(std::function<void()> task) {
    asio::post(impl_->core->strand, std::move(task));
}

bool MuxSession::send_frame(MuxFrame frame) {
    auto& core = *impl_->core;
    if (!core.alive.load(std::memory_order_acquire)) return false;
    const std::size_t bytes = kMuxHeaderBytes + frame.payload.size();
    if (frame.payload.size() > core.cfg.max_frame_payload_bytes) return false;

    const bool is_ctrl = MuxSessionCore::is_control_tag(frame.header.tag);
    // Atomically reserve send queue bytes before posting to strand (control frames get headroom).
    std::size_t cur = core.queued_send_bytes.load(std::memory_order_relaxed);
    const std::size_t limit =
        is_ctrl ? (core.cfg.max_send_queue_bytes + 1024 * 1024) : core.cfg.max_send_queue_bytes;
    for (;;) {
        if (cur + bytes > limit) return false;
        if (core.queued_send_bytes.compare_exchange_weak(cur, cur + bytes,
                                                         std::memory_order_acq_rel,
                                                         std::memory_order_relaxed)) {
            break;
        }
    }

    auto c = impl_->core;
    asio::post(c->strand,
               [c, f = std::move(frame)]() mutable { c->enqueue_on_strand(std::move(f), true); });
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
        std::erase_if(live_sessions, [](const auto& s) { return s.expired(); });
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
    struct ConnectOp : std::enable_shared_from_this<ConnectOp> {
        std::shared_ptr<MuxClientIoHolder> io;
        asio::strand<asio::io_context::executor_type> strand;
        asio::ip::tcp::resolver resolver;
        asio::ip::tcp::socket sock;
        asio::steady_timer timer;
        std::string host;
        std::uint16_t port;
        std::string req_str;
        MuxSessionConfig cfg;
        asio::streambuf resp_buf;
        std::promise<std::shared_ptr<MuxSession>> promise;
        bool completed = false;

        ConnectOp(std::shared_ptr<MuxClientIoHolder> io_in, std::string h, std::uint16_t p,
                  std::string pa, MuxSessionConfig sc)
            : io(std::move(io_in)), strand(asio::make_strand(io->ioc)), resolver(strand),
              sock(strand), timer(strand), host(std::move(h)), port(p), cfg(sc) {
            req_str = "GET " + pa + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
                      "\r\nConnection: Upgrade\r\nUpgrade: ninfer-mux\r\n\r\n";
        }

        void fail(const std::string& msg) {
            if (completed) return;
            completed = true;
            timer.cancel();
            resolver.cancel();
            asio::error_code ec;
            sock.close(ec);
            promise.set_exception(std::make_exception_ptr(std::runtime_error(msg)));
        }

        void start(std::uint32_t timeout_ms) {
            auto self = shared_from_this();
            asio::post(strand, [self, timeout_ms]() {
                self->timer.expires_after(std::chrono::milliseconds(std::max(1U, timeout_ms)));
                self->timer.async_wait([self](const asio::error_code& ec) {
                    if (!ec) self->fail("MuxClient::connect timed out");
                });
                self->resolver.async_resolve(
                    self->host, std::to_string(self->port),
                    asio::bind_executor(
                        self->strand,
                        [self](const asio::error_code& ec,
                               asio::ip::tcp::resolver::results_type results) {
                            if (self->completed) return;
                            if (ec) {
                                self->fail("MuxClient resolve failed: " + ec.message());
                                return;
                            }
                            self->do_connect(std::move(results));
                        }));
            });
        }

        void do_connect(asio::ip::tcp::resolver::results_type results) {
            auto self = shared_from_this();
            asio::async_connect(
                sock, std::move(results),
                asio::bind_executor(strand, [self](const asio::error_code& ec,
                                                   const asio::ip::tcp::endpoint&) {
                    if (self->completed) return;
                    if (ec) {
                        self->fail("MuxClient connect failed: " + ec.message());
                        return;
                    }
                    self->do_write_upgrade();
                }));
        }

        void do_write_upgrade() {
            auto self = shared_from_this();
            asio::async_write(
                sock, asio::buffer(req_str),
                asio::bind_executor(strand, [self](const asio::error_code& ec, std::size_t) {
                    if (self->completed) return;
                    if (ec) {
                        self->fail("MuxClient upgrade write failed: " + ec.message());
                        return;
                    }
                    self->do_read_upgrade();
                }));
        }

        void do_read_upgrade() {
            auto self = shared_from_this();
            asio::async_read_until(
                sock, resp_buf, "\r\n\r\n",
                asio::bind_executor(strand, [self](const asio::error_code& ec, std::size_t) {
                    if (self->completed) return;
                    if (ec) {
                        self->fail("MuxClient upgrade read failed: " + ec.message());
                        return;
                    }
                    const auto bufs = self->resp_buf.data();
                    std::string resp(asio::buffers_begin(bufs), asio::buffers_end(bufs));
                    const std::size_t hdr_end = resp.find("\r\n\r\n");
                    if (hdr_end == std::string::npos || resp.find(" 101 ") == std::string::npos ||
                        resp.find("HTTP/1.1") != 0) {
                        self->fail("MuxClient upgrade rejected: " +
                                   resp.substr(0, std::min<std::size_t>(resp.size(), 64)));
                        return;
                    }
                    std::vector<std::byte> trailing;
                    const std::size_t body_off = hdr_end + 4;
                    if (body_off < resp.size()) {
                        trailing.resize(resp.size() - body_off);
                        std::memcpy(trailing.data(), resp.data() + body_off, trailing.size());
                    }
                    self->completed = true;
                    self->timer.cancel();
                    auto sess = detail::make_mux_session_from_socket(
                        self->io, std::move(self->sock), /*is_client=*/true, self->cfg,
                        std::move(trailing));
                    self->io->register_session(sess);
                    self->promise.set_value(std::move(sess));
                }));
        }
    };

    auto op  = std::make_shared<ConnectOp>(impl_->io, std::string(host), port, std::string(path), cfg);
    auto fut = op->promise.get_future();
    op->start(connect_timeout_ms);
    return fut.get();
}

// ---------- MuxPool ----------

struct MuxPool::Impl : std::enable_shared_from_this<MuxPool::Impl> {
    MuxClient& client;
    std::string host;
    std::uint16_t port  = 0;
    std::uint32_t count = 1;
    MuxSessionConfig cfg;
    std::string path;
    bool auto_reconnect = false;

    mutable std::mutex mu;
    std::vector<std::shared_ptr<MuxSession>> sessions;
    std::atomic<std::uint64_t> rr{0};
    std::atomic<bool> closed{false};
    std::atomic<bool> all_closed_notified{false};
    MuxSession::FrameCallback on_frame;
    MuxPool::SessionFrameCallback on_session_frame;
    MuxPool::SessionClosedCallback on_session_closed;
    MuxSession::ClosedCallback on_all_closed;
    std::thread reconnect_thread;
    std::condition_variable reconnect_cv;
    std::atomic<bool> reconnect_needed{false};

    Impl(MuxClient& c, std::string h, std::uint16_t p, std::uint32_t n, MuxSessionConfig sc,
         std::string pa, bool ar)
        : client(c), host(std::move(h)), port(p), count(std::max(1U, n)), cfg(sc),
          path(std::move(pa)), auto_reconnect(ar) {}

    ~Impl() { stop_reconnect(); }

    void stop_reconnect() {
        closed.store(true, std::memory_order_release);
        reconnect_cv.notify_all();
        if (reconnect_thread.joinable()) reconnect_thread.join();
    }

    void attach_callbacks(const std::shared_ptr<MuxSession>& sess, std::size_t slot_idx) {
        std::weak_ptr<Impl> weak_impl = weak_from_this();
        const std::uint64_t sid       = sess->session_id();
        MuxSession::FrameCallback fcb;
        {
            std::lock_guard lk(mu);
            if (on_session_frame) {
                auto sfcb = on_session_frame;
                fcb       = [sfcb = std::move(sfcb), sid](MuxFrame f) { sfcb(sid, std::move(f)); };
            } else {
                fcb = on_frame;
            }
        }
        sess->set_callbacks(std::move(fcb), [weak_impl, slot_idx, sid](std::string reason) {
            (void)slot_idx;
            auto imp = weak_impl.lock();
            if (!imp || imp->closed.load(std::memory_order_acquire)) return;
            std::size_t alive = 0;
            MuxPool::SessionClosedCallback scb;
            MuxSession::ClosedCallback cb;
            {
                std::lock_guard lk(imp->mu);
                scb = imp->on_session_closed;
                for (const auto& s : imp->sessions) {
                    if (s && s->alive()) ++alive;
                }
                if (alive == 0 &&
                    !imp->all_closed_notified.exchange(true, std::memory_order_acq_rel)) {
                    cb = imp->on_all_closed;
                }
            }
            if (scb) scb(sid, reason);
            if (cb) cb(std::move(reason));
            if (imp->auto_reconnect && !imp->closed.load(std::memory_order_acquire)) {
                imp->reconnect_needed.store(true, std::memory_order_release);
                imp->reconnect_cv.notify_one();
            }
        });
    }

    void start_reconnect_worker() {
        if (!auto_reconnect || reconnect_thread.joinable()) return;
        reconnect_thread = std::thread([this]() {
            std::uint32_t backoff_ms = 100;
            while (!closed.load(std::memory_order_acquire)) {
                {
                    std::unique_lock lk(mu);
                    reconnect_cv.wait_for(lk, std::chrono::milliseconds(backoff_ms), [this]() {
                        return closed.load(std::memory_order_acquire) ||
                               reconnect_needed.load(std::memory_order_acquire);
                    });
                }
                if (closed.load(std::memory_order_acquire)) break;
                reconnect_needed.store(false, std::memory_order_release);

                bool any_dead      = false;
                bool any_recovered = false;
                for (std::size_t i = 0; i < count && !closed.load(std::memory_order_acquire); ++i) {
                    bool need = false;
                    {
                        std::lock_guard lk(mu);
                        need = (i < sessions.size()) && (!sessions[i] || !sessions[i]->alive());
                    }
                    if (!need) continue;
                    any_dead = true;
                    try {
                        auto s = client.connect(host, port, path, cfg, 1000);
                        if (closed.load(std::memory_order_acquire)) {
                            s->close();
                            break;
                        }
                        attach_callbacks(s, i);
                        {
                            std::lock_guard lk(mu);
                            if (i < sessions.size()) sessions[i] = s;
                            all_closed_notified.store(false, std::memory_order_release);
                        }
                        s->start();
                        any_recovered = true;
                    } catch (...) {}
                }
                if (any_dead && !any_recovered) {
                    backoff_ms = std::min<std::uint32_t>(backoff_ms * 2U, 2000U);
                } else {
                    backoff_ms = 100;
                }
            }
        });
    }
};

MuxPool::MuxPool(MuxClient& client, std::string host, std::uint16_t port,
                 std::uint32_t connection_count, MuxSessionConfig cfg, std::string path,
                 bool auto_reconnect)
    : impl_(std::make_shared<Impl>(client, std::move(host), port, connection_count, cfg,
                                   std::move(path), auto_reconnect)) {}

MuxPool::~MuxPool() { close_all(); }

void MuxPool::start(MuxSession::FrameCallback on_frame, MuxSession::ClosedCallback on_all_closed) {
    start_with_session(
        [cb = std::move(on_frame)](std::uint64_t, MuxFrame f) {
            if (cb) cb(std::move(f));
        },
        std::move(on_all_closed), {});
}

void MuxPool::start_with_session(SessionFrameCallback on_frame,
                                 MuxSession::ClosedCallback on_all_closed,
                                 SessionClosedCallback on_session_closed) {
    std::vector<std::shared_ptr<MuxSession>> created;
    created.reserve(impl_->count);
    {
        std::lock_guard lk(impl_->mu);
        impl_->on_frame          = nullptr;
        impl_->on_session_frame  = std::move(on_frame);
        impl_->on_session_closed = std::move(on_session_closed);
        impl_->on_all_closed     = std::move(on_all_closed);
    }

    try {
        for (std::uint32_t i = 0; i < impl_->count; ++i) {
            auto sess = impl_->client.connect(impl_->host, impl_->port, impl_->path, impl_->cfg);
            impl_->attach_callbacks(sess, i);
            created.push_back(std::move(sess));
        }
    } catch (...) {
        // Clean rollback of all already-established sockets on partial failure.
        for (auto& s : created) {
            if (s) s->close();
        }
        throw;
    }

    {
        std::lock_guard lk(impl_->mu);
        impl_->sessions = created;
    }
    for (auto& s : created) s->start();
    impl_->start_reconnect_worker();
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
    impl_->stop_reconnect();
    std::vector<std::shared_ptr<MuxSession>> to_close;
    {
        std::lock_guard lk(impl_->mu);
        impl_->on_all_closed     = nullptr;
        impl_->on_session_closed = nullptr;
        to_close.swap(impl_->sessions);
    }
    for (auto& s : to_close) {
        if (s) s->close();
    }
}

} // namespace ninfer::net
