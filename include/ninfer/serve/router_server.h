#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/net/http.h"
#include "ninfer/router/replica_router.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace ninfer::router_service {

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
    std::uint32_t upstream_timeout_ms       = 5000;
    std::uint32_t mux_heartbeat_interval_ms = 500;
    std::uint32_t mux_heartbeat_timeout_ms  = 2000;
    net::HttpServerConfig http{};
    router::ReplicaRouterConfig routing{};
};

// 100% pure-CPU cluster orchestrator (ninfer-router, zero GPU, zero src/media/):
// - Terminates external OpenAI Chat/Completions/Responses & Anthropic Messages.
// - Prepares tokens / PrefixKeys / mm_hash on isolated CPU Frontend pool.
// - Routes via shared ReplicaRouter and drives DirectUnified or PD AfterImport over 12B MuxPool.
class RouterRuntime {
public:
    RouterRuntime(RouterServerConfig config, std::unique_ptr<frontend::TextFrontend> frontend);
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

    void set_ha_role(RouterHaRole role) noexcept;
    [[nodiscard]] RouterHaRole ha_role() const noexcept;
    [[nodiscard]] std::uint16_t port() const noexcept;
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] router::ReplicaRouter& replica_router() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::router_service
