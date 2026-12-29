#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/net/http.h"
#include "ninfer/router/replica_router.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace ninfer::router {

enum class RouterHaRole : std::uint8_t {
    Active,
    Standby,
};

struct RouterServerConfig {
    std::string model_id                    = "default-model";
    RouterHaRole initial_ha_role            = RouterHaRole::Active;
    std::uint32_t frontend_threads          = 2;
    std::size_t frontend_queue_capacity     = 1024;
    std::uint32_t mux_connections_per_peer  = 2;
    // When upstream_timeout_ms > 0, overrides unset phase timeouts (preserved for fast unit tests).
    // Default 0 enables production phase-specific timeouts below (Prefill 5m / Import 60s / ITL 30s).
    std::uint32_t upstream_timeout_ms       = 0;
    std::uint32_t prefill_timeout_ms        = 300000;
    std::uint32_t import_timeout_ms         = 60000;
    std::uint32_t inter_token_timeout_ms    = 0; // 0 => upstream_timeout_ms (if >0) else 30000
    std::uint32_t reconnect_base_ms         = 500;
    std::uint32_t reconnect_max_ms          = 5000;
    std::uint32_t stream_write_timeout_ms   = 10000;
    std::uint32_t mux_heartbeat_interval_ms = 500;
    std::uint32_t mux_heartbeat_timeout_ms  = 2000;
    std::uint32_t default_block_tokens      = 16;
    std::string required_frontend_family;
    bool require_frontend_bootstrap         = false;
    net::HttpServerConfig http{};
    router::ReplicaRouterConfig routing{};
    // Includes cancelled imports awaiting a terminal reply or lease expiry.
    std::size_t max_tracked_imports = 262144;
    // Periodic SSE comment heartbeat while admitted prefill awaits first token (0 = disabled).
    std::uint32_t sse_heartbeat_interval_ms = 15000;
    // Bounded admission queue for transient worker saturation (e.g. 1P4D where total D capacity
    // exceeds P max_prefill_concurrency). 0 disables queueing and returns HTTP 503 immediately.
    std::size_t max_pending_admissions       = 1024;
    // Max wait in the router admission queue before returning HTTP 504 (0 = no queue timeout).
    std::uint32_t admission_queue_timeout_ms = 120000;
    std::uint32_t status_log_interval_sec    = 10; // 0 disables traffic heartbeats.
    bool log_requests                        = false;
    bool always_return_metrics               = false;
    std::size_t request_ledger_capacity      = 512; // 0 keeps only active requests.
};

// 100% pure-CPU cluster orchestrator (ninfer-router, zero GPU, zero src/media/):
// - Terminates external OpenAI Chat/Completions/Responses & Anthropic Messages asynchronously.
// - Prepares tokens / PrefixKeys / mm_hash on isolated CPU Frontend pool without blocking on I/O.
// - Routes via lock-free ReplicaRouter and drives DirectUnified or PD AfterImport over 12B MuxPool
//   keyed by (session_id, stream_id) with offloaded non-blocking client delivery.
class RouterRuntime {
public:
    RouterRuntime(RouterServerConfig config, std::unique_ptr<frontend::TextFrontend> frontend = {});
    ~RouterRuntime();

    RouterRuntime(const RouterRuntime&)            = delete;
    RouterRuntime& operator=(const RouterRuntime&) = delete;

    void start();
    void begin_drain();
    bool wait_drained(std::chrono::milliseconds timeout);
    void stop();

    // Registers and connects a worker instance over persistent 12B MuxPool.
    void register_worker(router::DiscoveredEndpoint ep, router::ReplicaTelemetry initial = {});
    bool remove_worker(std::string_view instance_id);

    // Subscribes to a DiscoveryProvider and dynamically reconciles registered workers.
    void attach_discovery(std::shared_ptr<router::DiscoveryProvider> provider);

    void set_ha_role(RouterHaRole role) noexcept;
    [[nodiscard]] RouterHaRole ha_role() const noexcept;
    [[nodiscard]] std::uint16_t port() const noexcept;
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] obs::ShutdownSummary shutdown_summary() const;
    [[nodiscard]] router::ReplicaRouter& replica_router() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::router
