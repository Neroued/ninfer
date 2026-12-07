#pragma once

#include "ninfer/engine/control_bus.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::net {

enum class MuxTag : std::uint8_t {
    Ping                = 1,
    Pong                = 2,
    Hello               = 3,
    TelemetryDelta      = 4,
    DrainNotice         = 5,
    DisconnectPeer      = 6,
    ReleaseLease        = 7,
    PrefillRequest      = 16,
    PrefillManifest     = 17,
    DecodeImportRequest = 18,
    Imported            = 19,
    UnifiedRequest      = 20,
    TokenChunk          = 21,
    StreamEnd           = 22,
    Cancel              = 23,
    Error               = 24,
    ControlBroadcast    = 32,
    ControlAck          = 33,
};

inline constexpr std::uint8_t kMuxFlagEndStream  = 0x01;
inline constexpr std::uint8_t kMuxFlagError      = 0x02;
inline constexpr std::uint8_t kMuxFlagCompressed = 0x04;

inline constexpr std::size_t kMuxHeaderBytes = 12;

struct MuxFrameHeader {
    std::uint32_t stream_id = 0;
    std::uint32_t length    = 0;
    MuxTag tag              = MuxTag::Ping;
    std::uint8_t flags      = 0;
    std::uint16_t reserved  = 0;

    friend constexpr bool operator==(MuxFrameHeader, MuxFrameHeader) noexcept = default;
};

static_assert(sizeof(MuxFrameHeader) == kMuxHeaderBytes);

[[nodiscard]] std::array<std::byte, kMuxHeaderBytes> encode_mux_header(MuxFrameHeader hdr) noexcept;

[[nodiscard]] MuxFrameHeader
decode_mux_header(std::span<const std::byte, kMuxHeaderBytes> raw) noexcept;

struct MuxFrame {
    MuxFrameHeader header{};
    std::vector<std::byte> payload{};
};

struct MuxSessionConfig {
    std::size_t max_frame_payload_bytes = std::size_t{256} * 1024 * 1024;
    std::size_t max_send_queue_bytes    = std::size_t{128} * 1024 * 1024;
    std::uint32_t heartbeat_interval_ms = 1000;
    std::uint32_t heartbeat_timeout_ms  = 3500;
};

// Symmetric asynchronous 12B-framed multiplexed binary session over one TCP socket.
class MuxSession {
public:
    using FrameCallback  = std::function<void(MuxFrame)>;
    using ClosedCallback = std::function<void(std::string reason)>;

    struct Impl;
    explicit MuxSession(std::unique_ptr<Impl> impl);
    ~MuxSession();

    MuxSession(const MuxSession&)            = delete;
    MuxSession& operator=(const MuxSession&) = delete;

    void set_callbacks(FrameCallback on_frame, ClosedCallback on_closed);
    void start();

    [[nodiscard]] std::uint32_t allocate_stream_id() noexcept;

    bool send_frame(MuxFrame frame);
    bool send_frame(std::uint32_t stream_id, MuxTag tag, std::span<const std::byte> payload = {},
                    std::uint8_t flags = 0);
    bool send_cancel(std::uint32_t stream_id);

    void close();
    [[nodiscard]] bool alive() const noexcept;
    [[nodiscard]] std::uint64_t last_rtt_us() const noexcept;

private:
    std::unique_ptr<Impl> impl_;
};

// Lightweight standalone Upgrade client for dialing ninfer-mux endpoints.
class MuxClient {
public:
    explicit MuxClient(std::uint32_t io_threads = 1);
    ~MuxClient();

    MuxClient(const MuxClient&)            = delete;
    MuxClient& operator=(const MuxClient&) = delete;

    [[nodiscard]] std::shared_ptr<MuxSession> connect(std::string_view host, std::uint16_t port,
                                                      std::string_view path = "/internal/mux",
                                                      MuxSessionConfig cfg  = {},
                                                      std::uint32_t connect_timeout_ms = 5000);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Persistent 1..4 connection pool per (Router, Worker) peer with fast dead-session eviction.
class MuxPool {
public:
    MuxPool(MuxClient& client, std::string host, std::uint16_t port,
            std::uint32_t connection_count = 2, MuxSessionConfig cfg = {},
            std::string path = "/internal/mux");
    ~MuxPool();

    MuxPool(const MuxPool&)            = delete;
    MuxPool& operator=(const MuxPool&) = delete;

    void start(MuxSession::FrameCallback on_frame, MuxSession::ClosedCallback on_all_closed);
    [[nodiscard]] std::shared_ptr<MuxSession> pick_session() noexcept;
    [[nodiscard]] std::size_t alive_sessions() const noexcept;
    void close_all();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Thin adapter wiring Step 3's cross-node HierarchicalControlBus over 12B MuxSession frames.
class MuxRemoteControlTransport final : public engine::RemoteControlTransport {
public:
    MuxRemoteControlTransport() = default;
    ~MuxRemoteControlTransport() override;

    void attach_node_session(std::uint32_t node_id, std::shared_ptr<MuxSession> session);

    // Server-side helper: binds a NodeProxy to an incoming MuxSession from the Leader.
    static void bind_proxy_session(engine::NodeProxy& proxy, std::shared_ptr<MuxSession> session);

    void send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                      std::span<const std::byte> shared_payload,
                      std::span<const engine::RankDelta> rank_deltas) override;
    [[nodiscard]] std::vector<engine::WorkerAck> poll_acks_from_nodes() override;
    [[nodiscard]] bool node_alive(std::uint32_t node_id) const noexcept override;

private:
    struct NodeLink;
    std::vector<std::shared_ptr<NodeLink>> nodes_;
};

} // namespace ninfer::net
