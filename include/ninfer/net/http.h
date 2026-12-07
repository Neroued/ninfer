#pragma once

#include "ninfer/core/function.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::net {

class MuxSession;

struct TraceContext {
    std::string traceparent;

    [[nodiscard]] static TraceContext from_header_or_new(std::string_view header_val);
};

struct HttpHeader {
    std::string name;
    std::string value;
};

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::vector<HttpHeader> headers{};
    std::string body;
    TraceContext trace{};
    bool keep_alive = true;
    // Opaque RAII lease holding global inflight_body_bytes until this HttpRequest is destroyed.
    std::shared_ptr<void> body_lease{};

    [[nodiscard]] std::optional<std::string_view> header(std::string_view key) const noexcept;
};

struct HttpResponse {
    int status               = 200;
    std::string content_type = "application/json";
    std::vector<HttpHeader> headers{};
    std::string body;
};

enum class WriteStatus : std::uint8_t {
    Ok,
    Backpressured,
    Closed,
};

// Thread-safe handle to write either a complete HTTP response or a chunked/SSE stream.
// All socket operations execute on the owning I/O reactor strand; slow readers are bounded
// by per-stream high/low watermarks, global write queue cap, and write timeout.
class ResponseStream {
public:
    virtual ~ResponseStream() = default;

    // Sends a complete non-streaming HTTP/1.1 response with Content-Length.
    virtual bool send_response(HttpResponse response) = 0;

    // Starts a chunked/SSE response (writes status line + Transfer-Encoding: chunked).
    virtual bool write_headers(int status, std::string_view content_type,
                               std::span<const HttpHeader> extra_headers = {}) = 0;

    // Non-blocking chunk enqueue. Returns Backpressured if stream or global write queue is full.
    [[nodiscard]] virtual WriteStatus try_write_chunk(std::string data) = 0;

    // Writes a chunk, waiting up to wait_timeout if backpressured. Returns false on timeout/close.
    [[nodiscard]] virtual bool write_chunk_blocking(std::string data,
                                                    std::chrono::milliseconds wait_timeout) = 0;

    // Emits terminating chunk ("0\r\n\r\n") and completes the HTTP exchange.
    virtual void finish() = 0;

    // Immediately cancels the stream and closes the underlying connection.
    virtual void abort() = 0;

    // True only on actual write error, write timeout, client RST, abort, or server shutdown.
    // Never flipped by client read-side SHUT_WR half-close!
    [[nodiscard]] virtual bool is_cancelled() const noexcept = 0;

    // Registers a callback fired at most once when the stream transitions to cancelled.
    virtual void set_on_cancel(MoveOnlyFunction<void(), 48> cb) = 0;

    // Registers an optional callback invoked when write backpressure clears (below low watermark).
    virtual void set_on_writable(std::function<void()> cb) { (void)cb; }
};

struct HttpServerConfig {
    std::string bind_host                    = "127.0.0.1";
    std::uint16_t port                       = 0;
    std::uint32_t io_threads                 = 2;
    std::size_t max_request_body_bytes       = std::size_t{64} * 1024 * 1024;
    std::size_t max_inflight_body_bytes      = std::size_t{256} * 1024 * 1024;
    std::size_t stream_high_watermark_bytes  = std::size_t{512} * 1024;
    std::size_t stream_low_watermark_bytes   = std::size_t{128} * 1024;
    std::size_t global_max_write_queue_bytes = std::size_t{256} * 1024 * 1024;
    std::uint32_t write_timeout_ms           = 15000;
    std::uint32_t header_timeout_ms          = 15000;
    std::size_t max_url_bytes                = 16384;
    std::size_t max_header_count             = 128;
    std::size_t max_header_bytes             = 65536;
    std::uint32_t drain_timeout_ms           = 5000;
    std::uint32_t mux_heartbeat_interval_ms  = 1000;
    std::uint32_t mux_heartbeat_timeout_ms   = 3500;
};

class HttpServer {
public:
    using RequestHandler    = std::function<void(HttpRequest, std::shared_ptr<ResponseStream>)>;
    using MuxUpgradeHandler = std::function<void(std::shared_ptr<MuxSession>)>;

    explicit HttpServer(HttpServerConfig config, RequestHandler request_handler,
                        MuxUpgradeHandler mux_handler = {});
    ~HttpServer();

    HttpServer(const HttpServer&)            = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();
    void begin_drain();
    bool wait_drained(std::chrono::milliseconds timeout);
    void stop();

    [[nodiscard]] std::uint16_t port() const noexcept;
    [[nodiscard]] bool is_draining() const noexcept;
    [[nodiscard]] std::size_t active_connections() const noexcept;
    [[nodiscard]] std::size_t active_requests() const noexcept;
    [[nodiscard]] std::size_t inflight_body_bytes() const noexcept;
    [[nodiscard]] std::size_t total_write_queue_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::string_view http_status_reason(int status) noexcept;

} // namespace ninfer::net
