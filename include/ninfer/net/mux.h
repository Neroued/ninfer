#pragma once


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
    PrefixDelta         = 8,
    BindLeasePeer       = 9,
    PdConnectReq        = 10,
    PdConnectResp       = 11,
    PrefixSnapshot      = 12,
    ObsQueryReq         = 13,
    ObsQueryResp        = 14,
    SetStepTiming       = 15,
    PrefillRequest      = 16,
    PrefillManifest     = 17,
    DecodeImportRequest = 18,
    Imported            = 19,
    UnifiedRequest      = 20,
    TokenChunk          = 21,
    StreamEnd           = 22,
    Cancel              = 23,
    Error               = 24,
    Admitted            = 25,
    ControlBroadcast    = 32,
    ControlAck          = 33,
    MediaBlobChunk      = 40,
    MediaRegister       = 41,
    MediaPrepare        = 42,
    MediaReady          = 43,
    MediaReleaseDecoded = 44,
    MediaDrop           = 45,
    MediaEvicted        = 46,
    MediaNeedBlobs      = 47,
    MediaChunkAck       = 48,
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

    [[nodiscard]] std::uint64_t session_id() const noexcept;
    [[nodiscard]] std::uint32_t allocate_stream_id() noexcept;

    // Serialize asynchronous producer work with the session callbacks.
    void post(std::function<void()> task);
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
            std::string path = "/internal/mux", bool auto_reconnect = false);
    ~MuxPool();

    MuxPool(const MuxPool&)            = delete;
    MuxPool& operator=(const MuxPool&) = delete;

    using SessionFrameCallback  = std::function<void(std::uint64_t session_id, MuxFrame)>;
    using SessionClosedCallback = std::function<void(std::uint64_t session_id, std::string reason)>;

    void start(MuxSession::FrameCallback on_frame, MuxSession::ClosedCallback on_all_closed);
    void start_with_session(SessionFrameCallback on_frame,
                            MuxSession::ClosedCallback on_all_closed,
                            SessionClosedCallback on_session_closed = {});
    [[nodiscard]] std::shared_ptr<MuxSession> pick_session() noexcept;
    [[nodiscard]] std::size_t alive_sessions() const noexcept;
    void close_all();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer::net
