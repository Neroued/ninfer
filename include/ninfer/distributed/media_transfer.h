#pragma once

#include "ninfer/engine/vision_transfer.h"

#include <chrono>

namespace ninfer::distributed {

struct MediaTransferStats {
    std::uint64_t payload_bytes, chunks, registrations, windows, repairs;
};

// One independent Mux connection per remote DP producer, including loopback.
class MediaTransferHub final : public engine::VisionTransfer {
public:
    MediaTransferHub(std::string bind_host, std::uint32_t replicas);
    ~MediaTransferHub() override;
    [[nodiscard]] std::uint16_t port() const;
    void wait_connected(std::chrono::milliseconds timeout);
    [[nodiscard]] bool peer_alive(std::uint32_t replica) const noexcept;
    void prepare(std::uint32_t replica, model::RequestId id,
                 std::shared_ptr<const model::VisionRegistration> registration,
                 engine::VisionRange range, Ready ready) override;
    void release_decoded(std::uint32_t replica, model::RequestId id) override;
    void drop(std::uint32_t replica, model::RequestId id) override;
    [[nodiscard]] MediaTransferStats stats(std::uint32_t replica) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct MediaProducerStats {
    std::size_t requests, referenced_blobs, cold_bytes, partial_bytes;
};

class MediaTransferClient {
public:
    MediaTransferClient(std::string_view host, std::uint16_t port, std::uint32_t replica,
                        model::MultimodalPreprocessor& processor, std::size_t cold_budget,
                        std::uint32_t timeout_ms);
    ~MediaTransferClient();
    [[nodiscard]] MediaProducerStats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::distributed
