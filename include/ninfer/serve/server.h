#pragma once

#include "ninfer/obs/types.h"
#include "ninfer/engine/background.h"
#include "ninfer/engine/engine.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/model/audio_synthesizer.h"
#include "ninfer/net/http.h"
#include "ninfer/protocol/types.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>

namespace ninfer::serve {

struct ServingConfig {
    std::string instance_id               = "serve-0";
    std::uint64_t numeric_instance_id     = 1;
    std::uint64_t incarnation_epoch       = 1;
    std::string model_id                  = "default-model";
    Locality locality{};
    std::uint32_t coupled_ep_domain_id    = 0;
    std::uint32_t frontend_threads =
        std::clamp<std::uint32_t>(std::thread::hardware_concurrency() / 2U, 4U, 16U);
    std::size_t frontend_queue_capacity   = 1024;
    std::uint32_t stream_write_timeout_ms = 10000;
    std::uint32_t telemetry_interval_ms   = 200;
    std::uint32_t status_log_interval_sec = 10; // 0 disables periodic active-traffic heartbeat
    bool log_requests                     = false;
    bool always_return_metrics            = false;
    std::size_t request_ledger_capacity   = 512;
    std::optional<obs::InstanceInfo> instance_info{};
    obs::BackendStatsProvider backend_stats_provider{};
    net::HttpServerConfig http{};
    engine::EngineConfig engine{};
    engine::HostTransferPacerConfig pacer{};
    // Optional pure-CPU tokenizer/template metadata announced to ninfer-router in MuxHello.
    struct FrontendBootstrap {
        std::string tokenizer_json;
        std::string tokenizer_config_json;
        std::string chat_template_jinja;
        std::vector<TokenId> eos_token_ids{};
        std::string default_chat_template_kwargs_json{};
        protocol::ToolStrictLevel tool_strict_level = protocol::ToolStrictLevel::Auto;
    } frontend_bootstrap{};
    // Optional pure-CPU multimodal preprocessor hook (populated by GPU serving binary; null in router).
    std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                       engine::RequestSpec&)>
        multimodal_hook{};
    // Optional L2 native speech synthesizer (populated by GPU serving binary; null in router).
    model::AudioSynthesizer* audio_synthesizer = nullptr;
    TokenId tts_bos_token_id                   = -1;
    TokenId tts_eos_token_id                   = -1;
    // Periodic SSE comment heartbeat while admitted prefill awaits first token (0 = disabled).
    std::uint32_t sse_heartbeat_interval_ms = 15000;
    // Aggregate live host vision staging cap across concurrent requests (0 = unlimited).
    std::size_t max_vision_host_bytes       = std::size_t{256} << 20;
};

// Complete single-binary inference server (ninfer-serve):
// - Serves OpenAI Chat/Completions/Responses & Anthropic Messages asynchronously over unified
//   L4 EngineRuntime (0-hop, frontend_pool never blocks on generation).
// - Simultaneously accepts same-port Upgrade: ninfer-mux connections from ninfer-router for
//   PrefillOnly, DecodeOnly (strict AfterImport), and Unified cluster worker roles.
class ServingRuntime {
public:
    ServingRuntime(ServingConfig config, model::ExecutionBackend& backend,
                   std::unique_ptr<frontend::TextFrontend> frontend,
                   text::GrammarCompiler* grammar_compiler = nullptr,
                   engine::TransferSubmitter* transfer     = nullptr);
    ~ServingRuntime();

    ServingRuntime(const ServingRuntime&)            = delete;
    ServingRuntime& operator=(const ServingRuntime&) = delete;

    void start();
    void begin_drain();
    bool wait_drained(std::chrono::milliseconds timeout);
    void stop();

    [[nodiscard]] std::uint16_t port() const noexcept;
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] std::uint64_t disconnect_notifications_received() const noexcept;
    [[nodiscard]] std::uint64_t export_leases_released() const noexcept;
    [[nodiscard]] std::string last_mux_traceparent() const;
    [[nodiscard]] engine::PdStats pd_stats() const noexcept;
    [[nodiscard]] engine::EngineStats engine_stats() const noexcept;
    [[nodiscard]] obs::ShutdownSummary shutdown_summary() const;
    void set_instance_info(obs::InstanceInfo info);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::serve
