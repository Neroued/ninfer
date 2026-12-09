#pragma once

#include "ninfer/distributed/deployment.h"
#include "ninfer/engine/control_bus.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::distributed {

struct LaunchedChild {
    std::int32_t pid        = -1;
    std::uint32_t node_id   = 0;
    std::uint32_t rank      = 0;
    bool is_ssh_proxy       = false;
    std::string label;
};

// Manages local fork/exec workers (with SCM_RIGHTS ShmRankFds handoff) and remote SSH launchers
// with strict process-group isolation and bounded failure-domain teardown (0 zombies guaranteed).
class ProcessLauncher {
public:
    ProcessLauncher() = default;
    ~ProcessLauncher();

    ProcessLauncher(const ProcessLauncher&)            = delete;
    ProcessLauncher& operator=(const ProcessLauncher&) = delete;

    // Launches a local worker process and transfers ShmRankFds over an inherited Unix socketpair
    // exposed to the child via NINFER_SHM_SOCK_FD. Takes ownership of shm_fds (closes after handoff).
    std::int32_t launch_local_worker(std::uint32_t global_rank, engine::ShmRankFds shm_fds,
                                     const std::vector<std::string>& argv,
                                     const std::vector<std::pair<std::string, std::string>>& env = {},
                                     int handoff_timeout_ms = 5000);

    // Launches a remote command over SSH (`ssh -o BatchMode=yes ...`) in its own process group.
    std::int32_t launch_remote_ssh(const NodeLaunchSpec& node, const std::string& remote_cmd);

    // Non-blocking check returning PID/rank of any child that exited unexpectedly, or std::nullopt.
    struct ExitedChild {
        std::int32_t pid      = -1;
        std::uint32_t rank    = 0;
        int exit_status       = 0;
        int term_signal       = 0;
        std::string label;
    };
    [[nodiscard]] std::vector<ExitedChild> poll_exited();

    // Sends SIGTERM to all live child process groups, waits up to timeout_ms, then SIGKILLs
    // stragglers and reaps every child via waitpid() (0 zombie processes guaranteed).
    void teardown_all(int timeout_ms = 2500) noexcept;

    [[nodiscard]] std::size_t active_count() const noexcept;
    [[nodiscard]] const std::vector<LaunchedChild>& children() const noexcept { return children_; }

private:
    std::vector<LaunchedChild> children_;
};

// Helper called inside a child worker process to receive ShmRankFds from NINFER_SHM_SOCK_FD.
[[nodiscard]] engine::ShmRankFds recv_inherited_shm_fds(int timeout_ms = 5000);

} // namespace ninfer::distributed
