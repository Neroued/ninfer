#pragma once

#include "distributed/transport.h"
#include "distributed/wire.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::distributed {

enum class ControlChannelKind : std::uint8_t {
    TcpSocket = 0,
    ShmRing   = 1,
};

// Compact Broadcast + Per-Rank Delta step frame codec for 1->8 / 1->16 fanout.
// Encodes the shared step header/broadcast payload once alongside a compact per-rank delta.
struct BroadcastDeltaView {
    std::uint64_t step_seq = 0;
    std::span<const std::byte> shared_broadcast;
    std::span<const std::byte> rank_delta;
};

struct BroadcastDeltaFrame {
    std::uint64_t step_seq = 0;
    wire::Bytes shared_broadcast;
    wire::Bytes rank_delta;
};

namespace broadcast_delta {

inline constexpr std::uint32_t kMagic = 0x4E494244U; // "NIBD"

[[nodiscard]] inline wire::Bytes encode(std::uint64_t step_seq,
                                        std::span<const std::byte> shared_broadcast,
                                        std::span<const std::byte> rank_delta) {
    wire::Encoder out;
    out.u32(kMagic);
    out.u64(step_seq);
    out.bytes(shared_broadcast);
    out.bytes(rank_delta);
    return std::move(out).take();
}

[[nodiscard]] inline BroadcastDeltaView decode(std::span<const std::byte> payload) {
    wire::Decoder in(payload);
    if (in.u32() != kMagic) throw std::invalid_argument("BroadcastDeltaFrame invalid magic");
    BroadcastDeltaView out;
    out.step_seq         = in.u64();
    out.shared_broadcast = in.bytes();
    out.rank_delta       = in.bytes();
    in.finish();
    return out;
}

} // namespace broadcast_delta

// Transport-agnostic Coordinator <-> Worker control channel SPI.
// Implementations:
//  - TcpControlChannel (cross-node ranks over Transport sockets)
//  - ShmControlChannel (same-node ranks over lock-free SHM SPSC rings + eventfd doorbells)
class ControlChannel {
public:
    virtual ~ControlChannel() = default;

    [[nodiscard]] virtual ControlChannelKind kind() const noexcept = 0;

    // Non-blocking send; returns false if the outbound queue/ring is full.
    [[nodiscard]] virtual bool try_send(wire::Kind kind, std::uint64_t epoch,
                                        std::span<const std::byte> payload,
                                        Traffic traffic = Traffic::Work) = 0;

    // Non-blocking receive; returns nullopt if no complete frame is currently available.
    [[nodiscard]] virtual std::optional<wire::Message> poll() = 0;

    // Level-triggered fd readable when messages or peer-exit/error events arrive (for epoll/ppoll).
    [[nodiscard]] virtual int poll_fd() const noexcept = 0;

    // Blocks cleanly up to `timeout` waiting for incoming message or peer failure (~0% idle CPU).
    virtual void wait(std::chrono::milliseconds timeout) const = 0;

    [[nodiscard]] virtual bool peer_alive() const noexcept = 0;
    [[nodiscard]] virtual std::string peer_error() const   = 0;
    virtual void close() noexcept                          = 0;
};

// Cross-node ControlChannel adapter wrapping an existing Transport endpoint.
class TcpControlChannel final : public ControlChannel {
public:
    TcpControlChannel(Transport& transport, RankId peer) : transport_(transport), peer_(peer) {}

    [[nodiscard]] ControlChannelKind kind() const noexcept override {
        return ControlChannelKind::TcpSocket;
    }

    [[nodiscard]] bool try_send(wire::Kind kind, std::uint64_t epoch,
                                std::span<const std::byte> payload,
                                Traffic traffic = Traffic::Work) override {
        wire::Bytes copy(payload.begin(), payload.end());
        auto shared = std::make_shared<wire::Message>(
            wire::Message{kind, epoch, wire::Payload(std::move(copy))});
        const OutgoingMessage out{peer_, std::move(shared)};
        return transport_.try_send(std::span(&out, 1), traffic);
    }

    [[nodiscard]] std::optional<wire::Message> poll() override {
        while (auto ev = transport_.poll()) {
            if (auto* status = std::get_if<PeerStatus>(&*ev)) {
                alive_ = false;
                error_ = status->stopped ? "peer stopped" : status->error;
                continue;
            }
            return std::move(std::get<IncomingMessage>(*ev).message);
        }
        return std::nullopt;
    }

    [[nodiscard]] int poll_fd() const noexcept override { return transport_.poll_fd(); }

    void wait(std::chrono::milliseconds timeout) const override { transport_.wait(timeout); }

    [[nodiscard]] bool peer_alive() const noexcept override {
        return alive_ && transport_.failure().empty();
    }

    [[nodiscard]] std::string peer_error() const override {
        if (!error_.empty()) return error_;
        return transport_.failure();
    }

    void close() noexcept override { transport_.close(); }

private:
    Transport& transport_;
    RankId peer_ = 0;
    bool alive_  = true;
    std::string error_;
};

} // namespace ninfer::distributed
