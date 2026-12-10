#pragma once

#include "ninfer/model/contract.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::distributed {

// Leader-side TCP rendezvous server coordinating topology digest verification,
// multi-group endpoint blob exchange, barriers, and instant failure-domain abort.
class BootstrapCoordinator {
public:
    BootstrapCoordinator(std::string bind_host, std::uint16_t port, std::uint32_t world_size,
                         std::uint64_t expected_topology_digest);
    ~BootstrapCoordinator();

    BootstrapCoordinator(const BootstrapCoordinator&)            = delete;
    BootstrapCoordinator& operator=(const BootstrapCoordinator&) = delete;

    void start();
    [[nodiscard]] std::uint16_t bound_port() const noexcept;

    // Broadcasts abort to all connected clients and stops the accept/service loop.
    void abort_all() noexcept;
    void stop() noexcept;

    [[nodiscard]] bool aborted() const noexcept;
    [[nodiscard]] std::string failure_reason() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-rank TCP rendezvous client connecting to BootstrapCoordinator.
class BootstrapClient final : public model::EndpointExchanger {
public:
    BootstrapClient();
    ~BootstrapClient() override;

    BootstrapClient(const BootstrapClient&)            = delete;
    BootstrapClient& operator=(const BootstrapClient&) = delete;
    BootstrapClient(BootstrapClient&&) noexcept;
    BootstrapClient& operator=(BootstrapClient&&) noexcept;

    void connect(const std::string& master_host, std::uint16_t port, std::uint32_t global_rank,
                 std::uint64_t topology_digest, int timeout_ms = 30000);

    // Submits this rank's endpoint blob for a communication group and returns ordered blobs [0..group_size-1].
    [[nodiscard]] std::vector<std::vector<std::byte>>
    exchange_group_endpoints(model::GroupId group_id, std::uint32_t group_size,
                             std::uint32_t local_group_rank,
                             std::span<const std::byte> local_endpoint,
                             int timeout_ms = 30000);

    [[nodiscard]] std::vector<std::vector<std::byte>>
    exchange(std::uint32_t group_id, std::uint32_t group_size, std::uint32_t local_group_rank,
             std::span<const std::byte> local_endpoint, int timeout_ms = 30000) override {
        return exchange_group_endpoints(static_cast<model::GroupId>(group_id), group_size,
                                        local_group_rank, local_endpoint, timeout_ms);
    }

    // World-wide synchronization barrier.
    void barrier(std::uint64_t tag, int timeout_ms = 30000);

    // Signals failure-domain abort to coordinator so all sibling ranks unblock immediately.
    void send_abort() noexcept;
    void close() noexcept;

    [[nodiscard]] bool connected() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::distributed
