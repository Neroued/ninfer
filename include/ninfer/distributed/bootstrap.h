#pragma once

#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::distributed {

// Leader-configured launch assignment for one remote node_id, returned on NodeProxy registration.
struct NodeProxyPlan {
    std::uint32_t node_id = 0;
    std::vector<std::uint32_t> global_ranks;
    std::vector<std::uint32_t> device_ids;
    std::string artifact_override;       // Optional per-node .ninfer path
    std::string ngram_artifact_override; // Optional per-node companion n-gram .ninfer path
};

// Peer endpoint reported back to Leader once a NodeProxy registers (supports dynamic Pod IPs).
struct RegisteredNodeProxy {
    std::uint32_t node_id  = 0;
    std::string host; // Explicit advertise_host or auto-resolved peer TCP IPv4
    std::uint16_t mux_port = 0;
    std::vector<std::uint32_t> global_ranks;
    std::vector<std::uint32_t> device_ids;
};

struct NodeProxyRegistration {
    std::uint32_t node_id            = 0;
    std::string advertise_host; // Empty -> coordinator resolves via getpeername()
    std::uint16_t mux_port           = 0;
    std::uint32_t local_device_count = 0;
};

struct NodeProxyWelcome {
    std::uint32_t node_id = 0;
    std::vector<std::uint32_t> global_ranks;
    std::vector<std::uint32_t> device_ids;
    std::string artifact_override;
    std::string ngram_artifact_override;
    std::vector<std::byte> runtime_spec_blob;
};

struct FetchedRuntimeSpec {
    std::vector<std::byte> runtime_spec_blob;
    std::string artifact_override;
    std::string ngram_artifact_override;
};

// Leader-side TCP rendezvous server coordinating topology digest verification,
// authoritative WorkerRuntimeSpec push, NodeProxy registration, multi-group endpoint
// blob exchange, barriers, and instant failure-domain abort.
class BootstrapCoordinator {
public:
    BootstrapCoordinator(std::string bind_host, std::uint16_t port, std::uint32_t world_size,
                         std::uint64_t expected_topology_digest);
    ~BootstrapCoordinator();

    BootstrapCoordinator(const BootstrapCoordinator&)            = delete;
    BootstrapCoordinator& operator=(const BootstrapCoordinator&) = delete;

    // Configures authoritative runtime spec blob and per-node/per-rank plans before start().
    void set_runtime_spec(std::vector<std::byte> spec_blob);
    void set_node_proxy_plans(std::vector<NodeProxyPlan> plans);
    void set_rank_artifact_override(std::uint32_t global_rank, std::string artifact_path);
    void set_rank_ngram_artifact_override(std::uint32_t global_rank,
                                          std::string ngram_artifact_path);

    void start();
    [[nodiscard]] std::uint16_t bound_port() const noexcept;

    [[nodiscard]] std::vector<RegisteredNodeProxy> registered_node_proxies() const;

    // Broadcasts abort to all connected clients and stops the accept/service loop.
    void abort_all() noexcept;
    void stop() noexcept;

    [[nodiscard]] bool aborted() const noexcept;
    [[nodiscard]] std::string failure_reason() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-rank TCP rendezvous client connecting to BootstrapCoordinator (supports IPv4 & hostnames).
class BootstrapClient {
public:
    BootstrapClient();
    ~BootstrapClient();

    BootstrapClient(const BootstrapClient&)            = delete;
    BootstrapClient& operator=(const BootstrapClient&) = delete;
    BootstrapClient(BootstrapClient&&) noexcept;
    BootstrapClient& operator=(BootstrapClient&&) noexcept;

    // Registers an SSH or external (K8s/Slurm) NodeProxy and receives its authoritative plan/spec.
    [[nodiscard]] static NodeProxyWelcome
    register_node_proxy(const std::string& master_host, std::uint16_t port,
                        const NodeProxyRegistration& reg, int timeout_ms = 30000);

    // Fetches authoritative WorkerRuntimeSpec (+ optional per-rank artifact override) before Hello.
    [[nodiscard]] static FetchedRuntimeSpec
    fetch_runtime_spec(const std::string& master_host, std::uint16_t port,
                       std::uint32_t global_rank, int timeout_ms = 30000);

    void connect(const std::string& master_host, std::uint16_t port, std::uint32_t global_rank,
                 std::uint64_t topology_digest, int timeout_ms = 30000);

    // Submits this rank's endpoint blob for a communication group and returns ordered blobs [0..group_size-1].
    [[nodiscard]] std::vector<std::vector<std::byte>>
    exchange_group_endpoints(model::GroupId group_id, std::uint32_t group_size,
                             std::uint32_t local_group_rank,
                             std::span<const std::byte> local_endpoint,
                             int timeout_ms = 30000);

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
