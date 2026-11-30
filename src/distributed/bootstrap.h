#pragma once

#include "distributed/communication.h"
#include "distributed/control_channel.h"
#include "distributed/launch.h"
#include "distributed/startup.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::distributed {

class ShmControlChannel;

// Independent post-startup control handle for one DP replica, receiving atomic ownership
// of that replica's dedicated Transport, buffered inbox, epoch, error priority state,
// and shared failure-domain process supervisor.
class ReplicaGroup {
public:
    ~ReplicaGroup();
    ReplicaGroup(const ReplicaGroup&)            = delete;
    ReplicaGroup& operator=(const ReplicaGroup&) = delete;

    void reserve_control_capacity(const TransportLimits&);
    [[nodiscard]] TransportLimits limits() const;
    [[nodiscard]] bool try_send(std::span<const OutgoingMessage>, Traffic = Traffic::Work);
    [[nodiscard]] std::optional<IncomingMessage> poll();
    void progress();
    [[nodiscard]] int poll_fd() const noexcept;
    [[nodiscard]] int process_exit_fd() const noexcept;
    void wait(std::chrono::milliseconds timeout) const;
    [[nodiscard]] const ExecutionTopology& topology() const noexcept;
    [[nodiscard]] const ReplicaTopology& replica() const noexcept;
    [[nodiscard]] std::span<const RankId> controlled_ranks() const noexcept;
    [[nodiscard]] std::uint32_t failure_domain_id() const noexcept;
    [[nodiscard]] std::uint64_t epoch() const noexcept;
    [[nodiscard]] std::chrono::milliseconds shutdown_timeout() const noexcept;
    [[nodiscard]] ControlChannelKind control_channel_kind() const noexcept;
    [[nodiscard]] std::uint64_t broadcast_delta_hits() const noexcept;
    void shutdown();
    void fail(std::string_view) noexcept;

private:
    friend class ExecutionGroup;
    struct Impl;
    explicit ReplicaGroup(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};

// Owns processes and per-replica control connections during cluster startup and single-replica
// execution. For multi-replica execution, each replica's dedicated Transport and protocol state
// can be atomically handed off to a standalone ReplicaGroup via extract_replica().
class ExecutionGroup {
public:
    ExecutionGroup(DeploymentOptions, ExecutionTopology, StartupObserver = {},
                   WorkerProcess::LogSink = {}, std::span<const std::string> worker_arguments = {});
    ~ExecutionGroup();
    ExecutionGroup(const ExecutionGroup&)            = delete;
    ExecutionGroup& operator=(const ExecutionGroup&) = delete;
    void reserve_control_capacity(const TransportLimits&);
    [[nodiscard]] TransportLimits limits() const;
    [[nodiscard]] bool try_send(std::span<const OutgoingMessage>, Traffic = Traffic::Work);
    [[nodiscard]] std::optional<IncomingMessage> poll();
    [[nodiscard]] std::vector<IncomingMessage> receive_all(wire::Kind,
                                                           std::chrono::milliseconds timeout);
    void progress();
    // For single-replica groups, returns the replica transport's eventfd directly.
    [[nodiscard]] int poll_fd() const noexcept;
    [[nodiscard]] int process_exit_fd() const noexcept;
    void wait(std::chrono::milliseconds timeout) const;
    [[nodiscard]] const ExecutionTopology& topology() const noexcept;
    [[nodiscard]] std::span<const RankId> controlled_ranks() const noexcept;
    [[nodiscard]] std::uint64_t epoch() const noexcept;
    [[nodiscard]] std::chrono::milliseconds shutdown_timeout() const noexcept;
    [[nodiscard]] ControlChannelKind control_channel_kind() const noexcept;
    [[nodiscard]] std::uint64_t broadcast_delta_hits() const noexcept;
    // Atomically extracts a replica's Transport, inbox, epoch, and error state.
    [[nodiscard]] std::unique_ptr<ReplicaGroup> extract_replica(std::uint32_t replica_id);
    void shutdown();
    void fail(std::string_view) noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class WorkerConnection {
public:
    explicit WorkerConnection(WorkerBootstrap);
    ~WorkerConnection();
    WorkerConnection(const WorkerConnection&)            = delete;
    WorkerConnection& operator=(const WorkerConnection&) = delete;

    [[nodiscard]] DeviceContext& device() noexcept { return *device_; }

    [[nodiscard]] CommunicationContext& communication() noexcept { return *communication_; }

    [[nodiscard]] DeviceMemorySnapshot memory_origin() const noexcept { return memory_origin_; }

    [[nodiscard]] const WorkerBootstrap& bootstrap() const noexcept { return bootstrap_; }

    [[nodiscard]] const ExecutionTopology& topology() const noexcept { return topology_; }

    [[nodiscard]] StartupObserver startup_observer() const { return startup_.observer(); }

    void startup_attempt(std::uint32_t attempt) noexcept { startup_.attempt(attempt); }

    void reserve_control_capacity(const TransportLimits&);
    void send(wire::Kind, wire::Bytes = {}, bool continuation = true);
    [[nodiscard]] bool try_send(wire::Kind, wire::Bytes, bool continuation);
    [[nodiscard]] bool try_send_telemetry(wire::Kind, wire::Bytes);
    [[nodiscard]] std::optional<wire::Message> poll();
    [[nodiscard]] int poll_fd() const noexcept;
    void wait(std::chrono::milliseconds timeout) const;
    [[nodiscard]] ControlChannelKind control_channel_kind() const noexcept;
    void shutdown();
    void fail(std::string_view, bool device_allocation = false) noexcept;
private:
    [[nodiscard]] bool try_send_raw(wire::Kind, wire::Bytes, Traffic);

    WorkerBootstrap bootstrap_;
    ExecutionTopology topology_;
    std::unique_ptr<Transport> transport_;
    std::unique_ptr<ShmControlChannel> shm_channel_;
    std::shared_ptr<std::atomic<bool>> shm_failure_signal_;
    StartupReporter startup_;
    std::unique_ptr<DeviceContext> device_;
    DeviceMemorySnapshot memory_origin_;
    std::unique_ptr<CommunicationContext> communication_;
    std::optional<PeerStatus> peer_failure_;
    Deadline receive_deadline_{};
    bool starting_ = true, closed_ = false;
};

} // namespace ninfer::distributed
