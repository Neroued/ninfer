#pragma once

#include "distributed/transport.h"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::distributed {

struct WorkerBootstrap {
    std::uint64_t epoch = 0;
    RankIdentity identity;
    Endpoint control;
    std::uint32_t connect_timeout_ms         = 60'000;
    std::filesystem::path artifact;
    std::map<std::string, std::string, std::less<>> environment;
    std::uint32_t shutdown_timeout_ms               = 30'000;
    std::uint32_t node_worker_count                 = 1;
    CommunicationPolicy communication_policy        = CommunicationPolicy::Auto;
    ControlTransportPolicy control_transport_policy = ControlTransportPolicy::Auto;
    std::uint32_t worker_active_spin_polls          = 64;
    std::uint32_t worker_active_poll_us             = 50;
};

[[nodiscard]] WorkerBootstrap read_worker_bootstrap();

struct WorkerSpawnSpec {
    DeploymentNode node;
    WorkerBootstrap bootstrap;
    std::uint32_t failure_domain_id = 0;
    bool local                      = true;
};

struct WorkerExitReport {
    RankId rank                     = 0;
    std::uint32_t failure_domain_id = 0;
    int exit_status                 = 0;
    std::string log_tail;
};

// Single-thread owner of all spawned local/SSH worker processes. posix_spawn, continuous log pipe
// draining, signal termination, and waitpid run exclusively on the resident supervisor thread so
// local PR_SET_PDEATHSIG stays valid for the cluster lifetime and concurrent domain teardowns
// never race on process descriptors or starve healthy log pipes.
class NodeProcessSupervisor {
public:
    using LogSink = std::function<void(RankId, std::string_view)>;

    explicit NodeProcessSupervisor(LogSink = {});
    ~NodeProcessSupervisor();
    NodeProcessSupervisor(const NodeProcessSupervisor&)            = delete;
    NodeProcessSupervisor& operator=(const NodeProcessSupervisor&) = delete;

    void launch_all(std::vector<WorkerSpawnSpec>, std::span<const std::string> arguments = {});
    [[nodiscard]] std::optional<WorkerExitReport> exit_report(RankId) const;
    void terminate_domain(std::uint32_t failure_domain_id) noexcept;
    // Immediately delivers SIGKILL to all non-exited workers in the failure domain without
    // blocking the caller on kernel process reaping (e.g., CUDA/RDMA exit_mm teardown).
    // The resident supervisor thread reaps exited workers asynchronously, and ~NodeProcessSupervisor
    // still reaps synchronously so no zombies or orphan workers survive process exit.
    void signal_terminate_domain(std::uint32_t failure_domain_id) noexcept;
    [[nodiscard]] bool is_domain_terminating(std::uint32_t failure_domain_id) const noexcept;
    void terminate_all() noexcept;
    void wait_ranks_exit(std::span<const RankId> ranks, Deadline);
    void wait_domain_exit(std::uint32_t failure_domain_id, Deadline);
    void wait_all_exit(Deadline);
    // Level-triggered eventfd signaled whenever any supervised worker exits.
    [[nodiscard]] int exit_poll_fd() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class WorkerProcess {
public:
    using LogSink = NodeProcessSupervisor::LogSink;

    WorkerProcess(const DeploymentNode&, WorkerBootstrap, bool local,
                  std::span<const std::string> arguments = {}, bool bind_launcher = false);
    ~WorkerProcess();
    WorkerProcess(WorkerProcess&&) noexcept;
    WorkerProcess& operator=(WorkerProcess&&) noexcept;
    WorkerProcess(const WorkerProcess&)            = delete;
    WorkerProcess& operator=(const WorkerProcess&) = delete;
    void read_logs(const LogSink&);
    [[nodiscard]] std::optional<int> exit_status();
    void send_kill() noexcept;
    [[nodiscard]] bool kill_pending() const noexcept;
    void terminate() noexcept;
    [[nodiscard]] RankId rank() const noexcept;
    [[nodiscard]] int output_fd() const noexcept;
    [[nodiscard]] std::string_view log_tail() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::distributed
