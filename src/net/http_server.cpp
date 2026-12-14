#include "ninfer/protocol/codec.h"
#include "ninfer/net/http.h"

#include "mux_internal.h"

#include <asio.hpp>
#include <llhttp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace ninfer::net {
namespace {

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool icontains(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > hay.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        if (iequals(hay.substr(i, needle.size()), needle)) return true;
    }
    return false;
}

bool is_hex(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool valid_traceparent(std::string_view s) noexcept {
    // W3C traceparent: "00-<32hex>-<16hex>-<2hex>" (length 55).
    if (s.size() != 55) return false;
    if (s[2] != '-' || s[35] != '-' || s[52] != '-') return false;
    for (std::size_t i = 0; i < 55; ++i) {
        if (i == 2 || i == 35 || i == 52) continue;
        if (!is_hex(s[i])) return false;
    }
    return true;
}

std::string generate_traceparent() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    const std::uint64_t t_hi = rng() | 1ULL;
    const std::uint64_t t_lo = rng() | 1ULL;
    const std::uint64_t span = rng() | 1ULL;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "00-%016llx%016llx-%016llx-01",
                  static_cast<unsigned long long>(t_hi), static_cast<unsigned long long>(t_lo),
                  static_cast<unsigned long long>(span));
    return std::string(buf);
}

std::string format_hex_size(std::size_t n) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%zx", n);
    return std::string(buf);
}

} // namespace

TraceContext TraceContext::from_header_or_new(std::string_view header_val) {
    while (!header_val.empty() && (header_val.front() == ' ' || header_val.front() == '\t')) {
        header_val.remove_prefix(1);
    }
    while (!header_val.empty() && (header_val.back() == ' ' || header_val.back() == '\t')) {
        header_val.remove_suffix(1);
    }
    if (valid_traceparent(header_val)) { return TraceContext{std::string(header_val)}; }
    return TraceContext{generate_traceparent()};
}

std::optional<std::string_view> HttpRequest::header(std::string_view key) const noexcept {
    for (const auto& h : headers) {
        if (iequals(h.name, key)) return h.value;
    }
    return std::nullopt;
}

std::string_view http_status_reason(int status) noexcept {
    switch (status) {
    case 100:
        return "Continue";
    case 101:
        return "Switching Protocols";
    case 200:
        return "OK";
    case 201:
        return "Created";
    case 204:
        return "No Content";
    case 400:
        return "Bad Request";
    case 401:
        return "Unauthorized";
    case 403:
        return "Forbidden";
    case 404:
        return "Not Found";
    case 405:
        return "Method Not Allowed";
    case 408:
        return "Request Timeout";
    case 413:
        return "Payload Too Large";
    case 414:
        return "URI Too Long";
    case 431:
        return "Request Header Fields Too Large";
    case 429:
        return "Too Many Requests";
    case 500:
        return "Internal Server Error";
    case 502:
        return "Bad Gateway";
    case 503:
        return "Service Unavailable";
    case 504:
        return "Gateway Timeout";
    default:
        return "Unknown";
    }
}

// ---------- HttpServer internals ----------

class ConnectionResponseStream;

struct HttpServerState {
    HttpServerConfig config;
    HttpServer::RequestHandler request_handler;
    HttpServer::MuxUpgradeHandler mux_handler;

    asio::io_context ioc;
    std::optional<asio::executor_work_guard<asio::io_context::executor_type>> work_guard;
    asio::ip::tcp::acceptor acceptor;
    std::vector<std::thread> io_threads;

    std::atomic<bool> started{false};
    std::atomic<bool> draining{false};
    std::atomic<bool> stopped{false};
    std::atomic<std::size_t> active_connections{0};
    std::atomic<std::size_t> active_requests{0};
    std::atomic<std::size_t> inflight_body_bytes{0};
    std::atomic<std::size_t> total_write_queue_bytes{0};

    std::mutex drain_mu;
    std::condition_variable drain_cv;

    std::mutex conn_mu;
    std::unordered_set<std::shared_ptr<void>> live_connections;
    std::vector<std::weak_ptr<MuxSession>> live_mux_sessions;

    HttpServerState(HttpServerConfig cfg, HttpServer::RequestHandler rh,
                    HttpServer::MuxUpgradeHandler mh)
        : config(std::move(cfg)), request_handler(std::move(rh)), mux_handler(std::move(mh)),
          acceptor(ioc) {}

    bool try_reserve_body(std::size_t bytes) noexcept {
        std::size_t cur = inflight_body_bytes.load(std::memory_order_relaxed);
        while (true) {
            if (cur + bytes > config.max_inflight_body_bytes) return false;
            if (inflight_body_bytes.compare_exchange_weak(
                    cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return true;
            }
        }
    }

    void release_body(std::size_t bytes) noexcept {
        if (bytes == 0) return;
        const std::size_t prev = inflight_body_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
        if (prev < bytes) inflight_body_bytes.store(0, std::memory_order_release);
    }

    void notify_request_done() {
        const std::size_t prev = active_requests.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 1) {
            std::lock_guard lk(drain_mu);
            drain_cv.notify_all();
        }
    }

    std::mutex global_bp_mu;
    std::vector<std::weak_ptr<ConnectionResponseStream>> global_bp_waiters;

    bool register_global_bp_waiter(ConnectionResponseStream& st, std::size_t bytes);
    void notify_global_write_freed();
};

struct BodyBudgetLease {
    std::shared_ptr<HttpServerState> server;
    std::size_t bytes = 0;

    BodyBudgetLease(std::shared_ptr<HttpServerState> s, std::size_t b)
        : server(std::move(s)), bytes(b) {}

    ~BodyBudgetLease() {
        if (server && bytes > 0) server->release_body(bytes);
    }
};

class HttpConnection;

// Thread-safe ResponseStream bound to one active request on an HttpConnection.
class ConnectionResponseStream final
    : public ResponseStream,
      public std::enable_shared_from_this<ConnectionResponseStream> {
public:
    ConnectionResponseStream(std::shared_ptr<HttpServerState> server,
                             std::shared_ptr<HttpConnection> conn, bool keep_alive,
                             std::string traceparent)
        : server_(std::move(server)), conn_(std::move(conn)), keep_alive_(keep_alive),
          traceparent_(std::move(traceparent)) {}

    ~ConnectionResponseStream() override {
        release_active_request_once();
        const std::size_t rem = pending_bytes_.exchange(0, std::memory_order_acq_rel);
        if (rem > 0) {
            sub_global_write(rem);
            server_->notify_global_write_freed();
        }
    }

    bool send_response(HttpResponse resp) override;
    bool write_headers(int status, std::string_view content_type,
                       std::span<const HttpHeader> extra_headers) override;
    WriteStatus try_write_chunk(std::string data) override;
    bool write_chunk_blocking(std::string data, std::chrono::milliseconds wait_timeout) override;
    void finish() override;
    void abort() override;

    bool is_cancelled() const noexcept override {
        return cancelled_.load(std::memory_order_acquire);
    }

    void set_on_cancel(MoveOnlyFunction<void(), 48> cb) override {
        MoveOnlyFunction<void(), 48> fire_now;
        {
            std::lock_guard lk(mu_);
            on_cancel_ = std::move(cb);
            if (cancelled_.load(std::memory_order_acquire) && !cancel_fired_ && on_cancel_) {
                cancel_fired_ = true;
                fire_now      = std::move(on_cancel_);
            }
        }
        if (fire_now) fire_now();
    }

    void set_on_writable(std::function<void()> cb) override {
        std::lock_guard lk(mu_);
        on_writable_ = std::move(cb);
    }

    void wake_writable() {
        {
            std::lock_guard lk(bp_mu_);
            ++writable_epoch_;
            bp_cv_.notify_all();
        }
        std::function<void()> cb;
        {
            std::lock_guard lk(mu_);
            cb = on_writable_;
        }
        if (cb && !cancelled_.load(std::memory_order_acquire) &&
            !finished_.load(std::memory_order_acquire)) {
            cb();
        }
    }

    // Called from HttpConnection strand when write completes, fails, or peer RSTs.
    void on_bytes_flushed(std::size_t bytes) {
        if (bytes > 0) {
            const std::size_t prev = pending_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
            const std::size_t now  = prev >= bytes ? prev - bytes : 0;
            if (prev < bytes) pending_bytes_.store(0, std::memory_order_release);
            sub_global_write(bytes);
            server_->notify_global_write_freed();
            if (now <= server_->config.stream_low_watermark_bytes &&
                local_bp_registered_.exchange(false, std::memory_order_acq_rel)) {
                wake_writable();
            }
        }
    }

    void mark_cancelled_from_io() {
        cancelled_.store(true, std::memory_order_release);
        finished_.store(true, std::memory_order_release);
        release_active_request_once();
        {
            std::lock_guard lk(bp_mu_);
            bp_cv_.notify_all();
        }
        MoveOnlyFunction<void(), 48> cb;
        {
            std::lock_guard lk(mu_);
            if (!cancel_fired_ && on_cancel_) {
                cancel_fired_ = true;
                cb            = std::move(on_cancel_);
            }
        }
        if (cb) cb();
    }

    void mark_finished_from_io() {
        finished_.store(true, std::memory_order_release);
        release_active_request_once();
        std::lock_guard lk(bp_mu_);
        bp_cv_.notify_all();
    }

    [[nodiscard]] bool keep_alive() const noexcept { return keep_alive_; }

private:
    void sub_global_write(std::size_t bytes) noexcept {
        const std::size_t prev =
            server_->total_write_queue_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
        if (prev < bytes) server_->total_write_queue_bytes.store(0, std::memory_order_release);
    }

    void release_active_request_once() {
        if (!request_counted_released_.exchange(true, std::memory_order_acq_rel)) {
            server_->notify_request_done();
        }
    }

    bool try_reserve_write(std::size_t bytes) {
        // Allow a single chunk exceeding stream_high_watermark_bytes when stream queue is empty
        // (prevents livelock on >512 KiB single SSE payloads).
        const auto full = [&](std::size_t pending) {
            return pending > 0 && pending + bytes > server_->config.stream_high_watermark_bytes;
        };
        if (full(pending_bytes_.load(std::memory_order_acquire))) {
            // Pair with the flush-side exchange and recheck in case the queue already drained.
            local_bp_registered_.exchange(true, std::memory_order_acq_rel);
            if (full(pending_bytes_.load(std::memory_order_acquire))) return false;
            // Only the flusher clears the flag, since a concurrent larger writer may still wait.
        }

        std::size_t cur_global = server_->total_write_queue_bytes.load(std::memory_order_relaxed);
        while (true) {
            if (cur_global > 0 &&
                cur_global + bytes > server_->config.global_max_write_queue_bytes) {
                if (server_->register_global_bp_waiter(*this, bytes)) return false;
                cur_global = server_->total_write_queue_bytes.load(std::memory_order_acquire);
                continue;
            }
            if (server_->total_write_queue_bytes.compare_exchange_weak(
                    cur_global, cur_global + bytes, std::memory_order_acq_rel,
                    std::memory_order_relaxed)) {
                pending_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
                return true;
            }
        }
    }

    std::shared_ptr<HttpServerState> server_;
    std::shared_ptr<HttpConnection> conn_;
    bool keep_alive_ = true;
    std::string traceparent_;

    std::atomic<bool> headers_sent_{false};
    std::atomic<bool> chunked_mode_{false};
    std::atomic<bool> finished_{false};
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> request_counted_released_{false};
    std::atomic<std::size_t> pending_bytes_{0};

    std::mutex mu_;
    MoveOnlyFunction<void(), 48> on_cancel_;
    std::function<void()> on_writable_;
    bool cancel_fired_ = false;

    friend struct HttpServerState;
    std::atomic<bool> local_bp_registered_{false};
    std::atomic<bool> global_bp_registered_{false};
    std::uint64_t writable_epoch_ = 0;
    std::mutex bp_mu_;
    std::condition_variable bp_cv_;
};

inline bool HttpServerState::register_global_bp_waiter(ConnectionResponseStream& st,
                                                       std::size_t bytes) {
    std::lock_guard lk(global_bp_mu);
    const auto pending = total_write_queue_bytes.load(std::memory_order_acquire);
    if (pending == 0 || pending + bytes <= config.global_max_write_queue_bytes) return false;
    if (!st.global_bp_registered_.exchange(true, std::memory_order_acq_rel)) {
        global_bp_waiters.push_back(st.weak_from_this());
    }
    return true;
}

inline void HttpServerState::notify_global_write_freed() {
    std::vector<std::weak_ptr<ConnectionResponseStream>> waiters;
    {
        std::lock_guard lk(global_bp_mu);
        waiters.swap(global_bp_waiters);
    }
    for (auto& waiter : waiters) {
        if (auto st = waiter.lock()) {
            st->global_bp_registered_.store(false, std::memory_order_release);
            st->wake_writable();
        }
    }
}

class HttpConnection : public std::enable_shared_from_this<HttpConnection> {
public:
    HttpConnection(std::shared_ptr<HttpServerState> server, asio::ip::tcp::socket socket)
        : server_(std::move(server)), strand_(asio::make_strand(socket.get_executor())),
          socket_(std::move(socket)), write_timer_(strand_), header_timer_(strand_) {
        asio::error_code ec;
        socket_.set_option(asio::ip::tcp::no_delay(true), ec);

        llhttp_settings_init(&settings_);
        settings_.on_url              = &HttpConnection::cb_url;
        settings_.on_header_field     = &HttpConnection::cb_header_field;
        settings_.on_header_value     = &HttpConnection::cb_header_value;
        settings_.on_headers_complete = &HttpConnection::cb_headers_complete;
        settings_.on_body             = &HttpConnection::cb_body;
        settings_.on_message_complete = &HttpConnection::cb_message_complete;
        reset_parser();
    }

    ~HttpConnection() {
        release_reserved_body();
        server_->active_connections.fetch_sub(1, std::memory_order_acq_rel);
    }

    void start() {
        server_->active_connections.fetch_add(1, std::memory_order_acq_rel);
        auto self = shared_from_this();
        {
            std::lock_guard lk(server_->conn_mu);
            server_->live_connections.insert(self);
        }
        asio::post(strand_, [self]() {
            self->arm_header_timer();
            self->arm_read();
        });
    }

    void force_close() {
        auto self = shared_from_this();
        asio::post(strand_, [self]() { self->close_now(true); });
    }

    void enqueue_response_wire(std::shared_ptr<ConnectionResponseStream> stream, std::string wire,
                               std::size_t accounted_bytes, bool final_write) {
        auto self = shared_from_this();
        asio::post(strand_, [self, s = std::move(stream), w = std::move(wire), accounted_bytes,
                             final_write]() mutable {
            if (self->closed_ || self->upgraded_ || self->active_stream_.get() != s.get()) {
                s->on_bytes_flushed(accounted_bytes);
                return;
            }
            self->write_queue_.push_back(WriteItem{std::move(w), accounted_bytes, final_write});
            if (!self->writing_) self->do_write();
        });
    }

    void abort_stream(std::shared_ptr<ConnectionResponseStream> stream) {
        auto self = shared_from_this();
        asio::post(strand_, [self, s = std::move(stream)]() {
            if (self->active_stream_.get() == s.get()) { self->close_now(true); }
        });
    }

private:
    struct WriteItem {
        std::string data;
        std::size_t accounted_bytes = 0;
        bool final_write            = false;
    };

    void reset_parser() {
        llhttp_init(&parser_, HTTP_REQUEST, &settings_);
        parser_.data = this;
        cur_req_     = HttpRequest{};
        cur_header_name_.clear();
        cur_header_val_.clear();
        in_header_val_        = false;
        body_too_large_       = false;
        body_overflow_global_ = false;
        uri_too_long_         = false;
        headers_too_large_    = false;
        upgrade_requested_    = false;
        header_bytes_seen_    = 0;
        release_reserved_body();
    }

    void arm_header_timer() {
        if (closed_ || upgraded_ || server_->config.header_timeout_ms == 0) return;
        header_timer_.expires_after(std::chrono::milliseconds(server_->config.header_timeout_ms));
        auto self = shared_from_this();
        header_timer_.async_wait(asio::bind_executor(strand_, [self](const asio::error_code& ec) {
            if (!ec && !self->closed_ && !self->upgraded_ && !self->active_stream_) {
                self->send_immediate_error(408, "request header timeout");
            }
        }));
    }

    void release_reserved_body() noexcept {
        if (reserved_body_bytes_ > 0) {
            server_->release_body(reserved_body_bytes_);
            reserved_body_bytes_ = 0;
        }
    }

    void flush_pending_header() {
        if (!cur_header_name_.empty()) {
            cur_req_.headers.push_back(
                HttpHeader{std::move(cur_header_name_), std::move(cur_header_val_)});
            cur_header_name_.clear();
            cur_header_val_.clear();
        }
        in_header_val_ = false;
    }

    static int cb_url(llhttp_t* p, const char* at, std::size_t len) {
        auto* self = static_cast<HttpConnection*>(p->data);
        if (self->cur_req_.target.size() + len > self->server_->config.max_url_bytes) {
            self->uri_too_long_ = true;
            return HPE_USER;
        }
        self->cur_req_.target.append(at, len);
        return 0;
    }

    static int cb_header_field(llhttp_t* p, const char* at, std::size_t len) {
        auto* self = static_cast<HttpConnection*>(p->data);
        if (self->in_header_val_) {
            self->flush_pending_header();
            self->in_header_val_ = false;
        }
        if (self->cur_req_.headers.size() >= self->server_->config.max_header_count) {
            self->headers_too_large_ = true;
            return HPE_USER;
        }
        self->header_bytes_seen_ += len;
        if (self->header_bytes_seen_ > self->server_->config.max_header_bytes) {
            self->headers_too_large_ = true;
            return HPE_USER;
        }
        self->cur_header_name_.append(at, len);
        return 0;
    }

    static int cb_header_value(llhttp_t* p, const char* at, std::size_t len) {
        auto* self           = static_cast<HttpConnection*>(p->data);
        self->in_header_val_ = true;
        self->header_bytes_seen_ += len;
        if (self->header_bytes_seen_ > self->server_->config.max_header_bytes) {
            self->headers_too_large_ = true;
            return HPE_USER;
        }
        self->cur_header_val_.append(at, len);
        return 0;
    }

    static int cb_headers_complete(llhttp_t* p) {
        auto* self = static_cast<HttpConnection*>(p->data);
        self->header_timer_.cancel();
        self->flush_pending_header();
        self->cur_req_.method = llhttp_method_name(static_cast<llhttp_method_t>(p->method));
        self->cur_req_.keep_alive =
            llhttp_should_keep_alive(p) != 0 && !self->server_->draining.load();

        const auto qpos = self->cur_req_.target.find('?');
        if (qpos == std::string::npos) {
            self->cur_req_.path = self->cur_req_.target;
        } else {
            self->cur_req_.path  = self->cur_req_.target.substr(0, qpos);
            self->cur_req_.query = self->cur_req_.target.substr(qpos + 1);
        }

        // Check same-port Upgrade: ninfer-mux before body checks.
        if (p->upgrade != 0) {
            const auto upg = self->cur_req_.header("Upgrade");
            if (upg.has_value() && iequals(*upg, "ninfer-mux") && self->server_->mux_handler) {
                self->upgrade_requested_ = true;
                return 0; // llhttp returns HPE_PAUSED_UPGRADE right after headers
            }
        }

        // Check declared Content-Length against per-request and global inflight limits.
        std::size_t declared_len = 0;
        if (const auto cl = self->cur_req_.header("Content-Length")) {
            try {
                declared_len = std::stoull(std::string(*cl));
            } catch (...) { declared_len = 0; }
            if (declared_len > self->server_->config.max_request_body_bytes) {
                self->body_too_large_ = true;
                return HPE_USER;
            }
            if (declared_len > 0) {
                if (!self->server_->try_reserve_body(declared_len)) {
                    self->body_overflow_global_ = true;
                    return HPE_USER;
                }
                self->reserved_body_bytes_ += declared_len;
                self->cur_req_.body.reserve(std::min<std::size_t>(declared_len, 1024 * 1024));
            }
        }

        // Handle Expect: 100-continue ONLY AFTER verifying size & global body budget!
        if (const auto exp = self->cur_req_.header("Expect")) {
            if (icontains(*exp, "100-continue")) {
                self->write_queue_.push_back(WriteItem{"HTTP/1.1 100 Continue\r\n\r\n", 0, false});
                if (!self->writing_) self->do_write();
            }
        }
        // D15: Arm progress timeout while awaiting fixed/chunked request body bytes!
        self->arm_header_timer();
        return 0;
    }

    static int cb_body(llhttp_t* p, const char* at, std::size_t len) {
        auto* self                 = static_cast<HttpConnection*>(p->data);
        const std::size_t new_size = self->cur_req_.body.size() + len;
        if (new_size > self->server_->config.max_request_body_bytes) {
            self->body_too_large_ = true;
            return HPE_USER;
        }
        if (new_size > self->reserved_body_bytes_) {
            const std::size_t extra = new_size - self->reserved_body_bytes_;
            if (!self->server_->try_reserve_body(extra)) {
                self->body_overflow_global_ = true;
                return HPE_USER;
            }
            self->reserved_body_bytes_ += extra;
        }
        self->cur_req_.body.append(at, len);
        self->arm_header_timer();
        return 0;
    }

    static int cb_message_complete(llhttp_t* p) {
        auto* self = static_cast<HttpConnection*>(p->data);
        self->header_timer_.cancel();
        if (self->upgrade_requested_) return 0;
        self->message_ready_ = true;
        return HPE_PAUSED;
    }

    static constexpr std::size_t kMaxPipelinedBytes = 65536;

    void arm_read() {
        if (closed_ || upgraded_ || read_eof_ || reading_) return;
        reading_  = true;
        auto self = shared_from_this();
        socket_.async_read_some(
            asio::buffer(read_buf_),
            asio::bind_executor(strand_, [self](const asio::error_code& ec, std::size_t n) {
                self->reading_ = false;
                if (self->closed_ || self->upgraded_) return;
                if (ec) {
                    if (ec == asio::error::eof) {
                        // True SHUT_WR half-close: NEVER cancel an active response stream!
                        self->read_eof_ = true;
                        if (!self->active_stream_) {
                            (void)llhttp_finish(&self->parser_);
                            if (self->message_ready_) {
                                self->dispatch_request();
                                return;
                            }
                            if (!self->writing_ && self->write_queue_.empty()) {
                                self->close_now(false);
                            }
                        }
                        return;
                    }
                    // Peer RST or socket error -> immediately cancel active stream!
                    self->close_now(true);
                    return;
                }

                // Buffer pipelined HTTP/1.1 bytes up to 64 KiB while an active response runs;
                // stop reading if buffer hits cap until active stream completes.
                if (self->active_stream_) {
                    if (self->pending_input_.size() + n > kMaxPipelinedBytes) {
                        self->close_now(true);
                        return;
                    }
                    self->pending_input_.append(self->read_buf_.data(), n);
                    if (self->pending_input_.size() < kMaxPipelinedBytes) { self->arm_read(); }
                    return;
                }

                self->pending_input_.append(self->read_buf_.data(), n);
                self->parse_pending_input();
            }));
    }

    void parse_pending_input() {
        if (closed_ || upgraded_ || active_stream_) return;
        if (pending_input_.empty()) {
            arm_read();
            return;
        }

        const char* start        = pending_input_.data();
        const std::size_t n      = pending_input_.size();
        const llhttp_errno_t err = llhttp_execute(&parser_, start, n);

        if (err == HPE_PAUSED_UPGRADE && upgrade_requested_) {
            const char* pos = llhttp_get_error_pos(&parser_);
            const std::size_t at =
                (pos && pos >= start) ? static_cast<std::size_t>(pos - start) : n;
            std::vector<std::byte> trailing;
            if (at < n) {
                trailing.resize(n - at);
                std::memcpy(trailing.data(), start + at, n - at);
            }
            pending_input_.clear();
            handle_mux_upgrade(std::move(trailing));
            return;
        }

        if (err == HPE_PAUSED && message_ready_) {
            const char* pos = llhttp_get_error_pos(&parser_);
            const std::size_t at =
                (pos && pos >= start) ? static_cast<std::size_t>(pos - start) : n;
            pending_input_.erase(0, at);
            llhttp_resume(&parser_);
            dispatch_request();
            return;
        }

        if (err == HPE_OK) {
            pending_input_.clear();
            arm_read();
            return;
        }

        // Error path: distinguish 413 / 503 body limits vs 400 malformed HTTP.
        pending_input_.clear();
        if (uri_too_long_) {
            send_immediate_error(414, "request URI exceeds max_url_bytes");
        } else if (headers_too_large_) {
            send_immediate_error(431, "request headers exceed configured limits");
        } else if (body_too_large_) {
            send_immediate_error(413, "request body exceeds max_request_body_bytes");
        } else if (body_overflow_global_) {
            send_immediate_error(503, "server inflight body memory budget exceeded");
        } else {
            send_immediate_error(400, llhttp_errno_name(err));
        }
    }

    void send_immediate_error(int status, std::string_view msg) {
        release_reserved_body();
        const bool anthropic = cur_req_.target.starts_with("/v1/messages");
        const auto id        = "req_" + std::to_string(protocol::next_sampling_seed());
        const auto trace =
            TraceContext::from_header_or_new(cur_req_.header("traceparent").value_or(""));
        const auto api =
            anthropic ? protocol::ApiFormat::AnthropicMessages : protocol::ApiFormat::OpenAiChat;
        const auto body = protocol::encode_api_error_json(
            api,
            {status, status == 503 ? "overloaded_error" : "invalid_request_error",
             status == 413   ? "request_too_large"
             : status == 503 ? "overloaded"
                             : "invalid_request",
             std::string(msg)},
            id);
        std::string wire =
            "HTTP/1.1 " + std::to_string(status) + " " + std::string(http_status_reason(status)) +
            "\r\n" + (anthropic ? "request-id: " : "x-request-id: ") + id + "\r\n" +
            "traceparent: " + trace.traceparent + "\r\n" + "Content-Type: application/json\r\n" +
            "Content-Length: " + std::to_string(body.size()) + "\r\n" +
            "Connection: close\r\n\r\n" + body;
        close_after_write_ = true;
        write_queue_.push_back(WriteItem{std::move(wire), 0, true});
        if (!writing_) do_write();
    }

    void handle_mux_upgrade(std::vector<std::byte> trailing) {
        upgraded_ = true;
        header_timer_.cancel();
        release_reserved_body();

        auto resp = std::make_shared<std::string>("HTTP/1.1 101 Switching Protocols\r\n"
                                                  "Connection: Upgrade\r\n"
                                                  "Upgrade: ninfer-mux\r\n\r\n");
        auto self = shared_from_this();
        asio::async_write(
            socket_, asio::buffer(*resp),
            asio::bind_executor(strand_, [self, resp, trail = std::move(trailing)](
                                             const asio::error_code& ec, std::size_t) mutable {
                if (ec || self->closed_) {
                    self->close_now(false);
                    return;
                }
                std::shared_ptr<MuxSession> sess;
                {
                    // D12: Atomically transfer ownership from live_connections to live_mux_sessions
                    // while checking stopped under conn_mu so HttpServer::stop() never misses it!
                    std::lock_guard lk(self->server_->conn_mu);
                    self->server_->live_connections.erase(self);
                    if (self->server_->stopped.load(std::memory_order_acquire)) {
                        asio::error_code close_ec;
                        self->socket_.shutdown(asio::ip::tcp::socket::shutdown_both, close_ec);
                        self->socket_.close(close_ec);
                        return;
                    }
                    MuxSessionConfig mcfg;
                    mcfg.heartbeat_interval_ms = self->server_->config.mux_heartbeat_interval_ms;
                    mcfg.heartbeat_timeout_ms  = self->server_->config.mux_heartbeat_timeout_ms;
                    sess = detail::make_mux_session_from_socket(
                        self->server_, std::move(self->socket_), /*is_client=*/false, mcfg,
                        std::move(trail));
                    std::erase_if(self->server_->live_mux_sessions,
                                  [](const auto& s) { return s.expired(); });
                    self->server_->live_mux_sessions.push_back(sess);
                }
                if (self->server_->mux_handler && sess) {
                    self->server_->mux_handler(std::move(sess));
                }
            }));
    }

    void dispatch_request() {
        message_ready_  = false;
        HttpRequest req = std::move(cur_req_);
        const auto tp   = req.header("traceparent");
        req.trace       = TraceContext::from_header_or_new(tp.value_or(""));

        const bool keep_alive = req.keep_alive && !read_eof_ && !server_->draining.load();
        // Transfer reserved body budget to RAII lease attached to HttpRequest lifetime.
        if (reserved_body_bytes_ > 0) {
            req.body_lease       = std::make_shared<BodyBudgetLease>(server_, reserved_body_bytes_);
            reserved_body_bytes_ = 0;
        }

        server_->active_requests.fetch_add(1, std::memory_order_acq_rel);
        auto stream    = std::make_shared<ConnectionResponseStream>(server_, shared_from_this(),
                                                                    keep_alive, req.trace.traceparent);
        active_stream_ = stream;

        // Keep read armed ONLY to detect peer RST during streaming (SHUT_WR EOF is ignored!).
        if (!read_eof_) arm_read();

        if (server_->request_handler) {
            server_->request_handler(std::move(req), std::move(stream));
        } else {
            stream->send_response(HttpResponse{404, "text/plain", {}, "not found"});
        }
    }

    void do_write() {
        if (closed_ || upgraded_ || write_queue_.empty()) {
            writing_ = false;
            write_timer_.cancel();
            return;
        }
        writing_ = true;

        // Arm slow-reader write timeout on every outgoing batch.
        if (server_->config.write_timeout_ms > 0) {
            write_timer_.expires_after(std::chrono::milliseconds(server_->config.write_timeout_ms));
            auto self = shared_from_this();
            write_timer_.async_wait(
                asio::bind_executor(strand_, [self](const asio::error_code& ec) {
                    if (!ec && !self->closed_ && self->writing_) { self->close_now(true); }
                }));
        }

        const std::size_t batch = std::min<std::size_t>(write_queue_.size(), 32);
        auto inflight           = std::make_shared<std::vector<WriteItem>>();
        inflight->reserve(batch);
        std::vector<asio::const_buffer> bufs;
        bufs.reserve(batch);
        std::size_t total_accounted = 0;
        bool has_final              = false;
        for (std::size_t i = 0; i < batch; ++i) {
            inflight->push_back(std::move(write_queue_.front()));
            write_queue_.pop_front();
            const auto& item = inflight->back();
            bufs.push_back(asio::buffer(item.data));
            total_accounted += item.accounted_bytes;
            if (item.final_write) has_final = true;
        }

        auto self       = shared_from_this();
        auto stream_ref = active_stream_;
        asio::async_write(
            socket_, bufs,
            asio::bind_executor(strand_, [self, inflight = std::move(inflight),
                                          stream_ref = std::move(stream_ref), total_accounted,
                                          has_final](const asio::error_code& ec, std::size_t) {
                self->write_timer_.cancel();
                if (stream_ref) { stream_ref->on_bytes_flushed(total_accounted); }
                if (ec || self->closed_) {
                    self->writing_ = false;
                    self->close_now(true);
                    return;
                }
                if (has_final) {
                    auto done_stream = std::move(self->active_stream_);
                    const bool keep  = done_stream && done_stream->keep_alive() &&
                                      !self->read_eof_ && !self->close_after_write_ &&
                                      !self->server_->draining.load();
                    if (done_stream) done_stream->mark_finished_from_io();
                    self->writing_ = false;
                    if (keep) {
                        self->reset_parser();
                        self->arm_header_timer();
                        if (!self->pending_input_.empty()) {
                            self->parse_pending_input();
                        } else {
                            self->arm_read();
                        }
                    } else {
                        self->close_now(false);
                    }
                    return;
                }
                self->do_write();
            }));
    }

    void close_now(bool cancelled) {
        if (closed_) return;
        closed_ = true;
        write_timer_.cancel();
        header_timer_.cancel();
        release_reserved_body();
        asio::error_code ec;
        socket_.shutdown(asio::ip::tcp::socket::shutdown_both, ec);
        socket_.close(ec);

        std::size_t dropped_accounted = 0;
        for (const auto& wi : write_queue_) dropped_accounted += wi.accounted_bytes;
        write_queue_.clear();
        if (active_stream_) {
            auto s = std::move(active_stream_);
            if (dropped_accounted > 0) s->on_bytes_flushed(dropped_accounted);
            if (cancelled) {
                s->mark_cancelled_from_io();
            } else {
                s->mark_finished_from_io();
            }
        }

        std::lock_guard lk(server_->conn_mu);
        server_->live_connections.erase(shared_from_this());
    }

    std::shared_ptr<HttpServerState> server_;
    asio::strand<asio::any_io_executor> strand_;
    asio::ip::tcp::socket socket_;
    asio::steady_timer write_timer_;
    asio::steady_timer header_timer_;

    llhttp_settings_t settings_{};
    llhttp_t parser_{};
    HttpRequest cur_req_{};
    std::string cur_header_name_;
    std::string cur_header_val_;
    bool in_header_val_              = false;
    bool message_ready_              = false;
    bool body_too_large_             = false;
    bool body_overflow_global_       = false;
    bool uri_too_long_               = false;
    bool headers_too_large_          = false;
    bool upgrade_requested_          = false;
    bool read_eof_                   = false;
    bool reading_                    = false;
    bool writing_                    = false;
    std::size_t header_bytes_seen_   = 0;
    bool closed_                     = false;
    bool upgraded_                   = false;
    bool close_after_write_          = false;
    std::size_t reserved_body_bytes_ = 0;

    std::array<char, 16384> read_buf_{};
    std::string pending_input_;
    std::deque<WriteItem> write_queue_;
    std::shared_ptr<ConnectionResponseStream> active_stream_;
};

bool ConnectionResponseStream::send_response(HttpResponse resp) {
    if (cancelled_.load(std::memory_order_acquire) ||
        headers_sent_.exchange(true, std::memory_order_acq_rel)) {
        return false;
    }
    finished_.store(true, std::memory_order_release);

    std::string wire;
    wire.reserve(256 + resp.body.size());
    wire += "HTTP/1.1 ";
    wire += std::to_string(resp.status);
    wire += ' ';
    wire += http_status_reason(resp.status);
    wire += "\r\nContent-Type: ";
    wire += resp.content_type;
    wire += "\r\nContent-Length: ";
    wire += std::to_string(resp.body.size());
    wire += "\r\ntraceparent: ";
    wire += traceparent_;
    wire += keep_alive_ ? "\r\nConnection: keep-alive\r\n" : "\r\nConnection: close\r\n";
    for (const auto& h : resp.headers) {
        wire += h.name;
        wire += ": ";
        wire += h.value;
        wire += "\r\n";
    }
    wire += "\r\n";
    wire += resp.body;

    conn_->enqueue_response_wire(shared_from_this(), std::move(wire), 0, /*final_write=*/true);
    return true;
}

bool ConnectionResponseStream::write_headers(int status, std::string_view content_type,
                                             std::span<const HttpHeader> extra_headers) {
    if (cancelled_.load(std::memory_order_acquire) ||
        headers_sent_.exchange(true, std::memory_order_acq_rel)) {
        return false;
    }
    chunked_mode_.store(true, std::memory_order_release);

    std::string wire;
    wire.reserve(256);
    wire += "HTTP/1.1 ";
    wire += std::to_string(status);
    wire += ' ';
    wire += http_status_reason(status);
    wire += "\r\nContent-Type: ";
    wire += content_type;
    wire += "\r\nTransfer-Encoding: chunked";
    wire += "\r\nCache-Control: no-cache";
    wire += "\r\ntraceparent: ";
    wire += traceparent_;
    wire += keep_alive_ ? "\r\nConnection: keep-alive\r\n" : "\r\nConnection: close\r\n";
    for (const auto& h : extra_headers) {
        wire += h.name;
        wire += ": ";
        wire += h.value;
        wire += "\r\n";
    }
    wire += "\r\n";

    conn_->enqueue_response_wire(shared_from_this(), std::move(wire), 0, /*final_write=*/false);
    return true;
}

WriteStatus ConnectionResponseStream::try_write_chunk(std::string data) {
    if (cancelled_.load(std::memory_order_acquire) || finished_.load(std::memory_order_acquire)) {
        return WriteStatus::Closed;
    }
    if (!chunked_mode_.load(std::memory_order_acquire)) return WriteStatus::Closed;
    if (data.empty()) return WriteStatus::Ok;

    std::string wire;
    wire.reserve(data.size() + 24);
    wire += format_hex_size(data.size());
    wire += "\r\n";
    wire += data;
    wire += "\r\n";

    const std::size_t bytes = wire.size();
    if (!try_reserve_write(bytes)) {
        return WriteStatus::Backpressured;
    }

    conn_->enqueue_response_wire(shared_from_this(), std::move(wire), bytes, /*final_write=*/false);
    return WriteStatus::Ok;
}

bool ConnectionResponseStream::write_chunk_blocking(std::string data,
                                                    std::chrono::milliseconds wait_timeout) {
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    for (;;) {
        std::unique_lock lk(bp_mu_);
        const auto observed = writable_epoch_;
        lk.unlock();
        const WriteStatus st = try_write_chunk(data);
        if (st == WriteStatus::Ok) return true;
        if (st == WriteStatus::Closed) return false;

        lk.lock();
        const bool woke = bp_cv_.wait_until(lk, deadline, [&]() {
            return writable_epoch_ != observed || cancelled_.load(std::memory_order_acquire) ||
                   finished_.load(std::memory_order_acquire);
        });
        if (!woke || std::chrono::steady_clock::now() >= deadline) {
            lk.unlock();
            abort();
            return false;
        }
    }
}

void ConnectionResponseStream::finish() {
    if (cancelled_.load(std::memory_order_acquire) ||
        finished_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    if (chunked_mode_.load(std::memory_order_acquire)) {
        conn_->enqueue_response_wire(shared_from_this(), "0\r\n\r\n", 0, /*final_write=*/true);
    }
}

void ConnectionResponseStream::abort() {
    cancelled_.store(true, std::memory_order_release);
    conn_->abort_stream(shared_from_this());
}

// ---------- HttpServer public wrapper ----------

struct HttpServer::Impl {
    std::shared_ptr<HttpServerState> state;
    std::uint16_t bound_port = 0;

    Impl(HttpServerConfig cfg, RequestHandler rh, MuxUpgradeHandler mh)
        : state(std::make_shared<HttpServerState>(std::move(cfg), std::move(rh), std::move(mh))) {}

    void accept_loop() {
        if (state->stopped.load(std::memory_order_acquire)) return;
        state->acceptor.async_accept(
            [st = state, this](const asio::error_code& ec, asio::ip::tcp::socket sock) {
                if (st->stopped.load(std::memory_order_acquire)) return;
                if (!ec) {
                    auto conn = std::make_shared<HttpConnection>(st, std::move(sock));
                    conn->start();
                }
                accept_loop();
            });
    }
};

HttpServer::HttpServer(HttpServerConfig config, RequestHandler request_handler,
                       MuxUpgradeHandler mux_handler)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(request_handler),
                                   std::move(mux_handler))) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
    auto& st = *impl_->state;
    if (st.started.exchange(true, std::memory_order_acq_rel)) return;

    const auto addr = asio::ip::make_address(st.config.bind_host);
    asio::ip::tcp::endpoint ep(addr, st.config.port);
    st.acceptor.open(ep.protocol());
    st.acceptor.set_option(asio::ip::tcp::acceptor::reuse_address(true));
    st.acceptor.bind(ep);
    st.acceptor.listen(asio::socket_base::max_listen_connections);
    impl_->bound_port = st.acceptor.local_endpoint().port();

    st.work_guard.emplace(asio::make_work_guard(st.ioc));
    impl_->accept_loop();

    const std::uint32_t n = std::max(1U, st.config.io_threads);
    st.io_threads.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        st.io_threads.emplace_back([&st]() { st.ioc.run(); });
    }
}

void HttpServer::begin_drain() { impl_->state->draining.store(true, std::memory_order_release); }

bool HttpServer::wait_drained(std::chrono::milliseconds timeout) {
    auto& st = *impl_->state;
    std::unique_lock lk(st.drain_mu);
    return st.drain_cv.wait_for(
        lk, timeout, [&]() { return st.active_requests.load(std::memory_order_acquire) == 0; });
}

void HttpServer::stop() {
    auto& st = *impl_->state;
    if (st.stopped.exchange(true, std::memory_order_acq_rel)) return;
    st.draining.store(true, std::memory_order_release);

    asio::error_code ec;
    st.acceptor.cancel(ec);
    st.acceptor.close(ec);

    std::vector<std::shared_ptr<void>> conns;
    {
        std::lock_guard lk(st.conn_mu);
        conns.assign(st.live_connections.begin(), st.live_connections.end());
    }
    for (auto& c : conns) { std::static_pointer_cast<HttpConnection>(c)->force_close(); }
    std::vector<std::shared_ptr<MuxSession>> muxes;
    {
        std::lock_guard lk(st.conn_mu);
        for (const auto& w : st.live_mux_sessions) {
            if (auto s = w.lock()) muxes.push_back(std::move(s));
        }
        st.live_mux_sessions.clear();
    }
    for (auto& m : muxes) m->close();
    st.work_guard.reset();
    for (auto& th : st.io_threads) {
        if (th.joinable()) th.join();
    }
    st.io_threads.clear();
}

std::uint16_t HttpServer::port() const noexcept { return impl_->bound_port; }

bool HttpServer::is_draining() const noexcept {
    return impl_->state->draining.load(std::memory_order_acquire);
}

std::size_t HttpServer::active_connections() const noexcept {
    return impl_->state->active_connections.load(std::memory_order_acquire);
}

std::size_t HttpServer::active_requests() const noexcept {
    return impl_->state->active_requests.load(std::memory_order_acquire);
}

std::size_t HttpServer::inflight_body_bytes() const noexcept {
    return impl_->state->inflight_body_bytes.load(std::memory_order_acquire);
}

std::size_t HttpServer::total_write_queue_bytes() const noexcept {
    return impl_->state->total_write_queue_bytes.load(std::memory_order_acquire);
}

} // namespace ninfer::net
