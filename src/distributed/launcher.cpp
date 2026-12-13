#include "ninfer/distributed/launcher.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#ifdef __linux__
#    include <sys/prctl.h>
#endif
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace ninfer::distributed {

namespace {

pid_t fork_launcher_child() {
#ifdef __linux__
    const pid_t parent_pid = ::getpid();
#endif
    const pid_t pid = ::fork();
#ifdef __linux__
    // Cover the interval between fork and arming the parent-death signal.
    if (pid == 0 && (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || ::getppid() != parent_pid)) {
        ::_exit(1);
    }
#endif
    return pid;
}

} // namespace

ProcessLauncher::~ProcessLauncher() { teardown_all(1500); }

std::int32_t ProcessLauncher::launch_local_worker(
    std::uint32_t global_rank, engine::ShmRankFds shm_fds, const std::vector<std::string>& argv,
    const std::vector<std::pair<std::string, std::string>>& env, int handoff_timeout_ms) {
    if (argv.empty()) {
        engine::close_shm_rank_fds(shm_fds);
        throw std::invalid_argument("ProcessLauncher::launch_local_worker: empty argv");
    }

    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        engine::close_shm_rank_fds(shm_fds);
        throw std::runtime_error("ProcessLauncher: socketpair() failed");
    }
    // Parent side CLOEXEC; child side stays open across exec().
    ::fcntl(sv[0], F_SETFD, FD_CLOEXEC);

    const pid_t pid = fork_launcher_child();
    if (pid < 0) {
        ::close(sv[0]);
        ::close(sv[1]);
        engine::close_shm_rank_fds(shm_fds);
        throw std::runtime_error("ProcessLauncher: fork() failed");
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::close(sv[0]);
        ::setenv("NINFER_SHM_SOCK_FD", std::to_string(sv[1]).c_str(), 1);
        ::setenv("NINFER_GLOBAL_RANK", std::to_string(global_rank).c_str(), 1);
        for (const auto& [k, v] : env) { ::setenv(k.c_str(), v.c_str(), 1); }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1U);
        for (const auto& a : argv) { cargv.push_back(const_cast<char*>(a.c_str())); }
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }

    ::close(sv[1]);
    try {
        engine::send_shm_rank_fds(sv[0], shm_fds, handoff_timeout_ms);
    } catch (...) {
        ::close(sv[0]);
        engine::close_shm_rank_fds(shm_fds);
        ::kill(-pid, SIGKILL);
        int st = 0;
        (void)::waitpid(pid, &st, 0);
        throw;
    }
    ::close(sv[0]);
    engine::close_shm_rank_fds(shm_fds);

    children_.push_back(LaunchedChild{static_cast<std::int32_t>(pid), 0U, global_rank, false,
                                      "local-rank-" + std::to_string(global_rank)});
    return static_cast<std::int32_t>(pid);
}

std::int32_t ProcessLauncher::launch_remote_ssh(const NodeLaunchSpec& node,
                                                const std::string& remote_cmd) {
    const std::string target = node.ssh_user.empty() ? node.host : (node.ssh_user + "@" + node.host);
    std::vector<std::string> argv = {
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=3",
        "-T",
    };
    if (node.ssh_port > 0U) {
        argv.emplace_back("-p");
        argv.push_back(std::to_string(node.ssh_port));
    }
    for (const auto& opt : node.ssh_options) { argv.push_back(opt); }
    argv.push_back(target);
    argv.push_back(remote_cmd);

    const pid_t pid = fork_launcher_child();
    if (pid < 0) { throw std::runtime_error("ProcessLauncher: fork() for ssh failed"); }
    if (pid == 0) {
        ::setpgid(0, 0);
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1U);
        for (const auto& a : argv) { cargv.push_back(const_cast<char*>(a.c_str())); }
        cargv.push_back(nullptr);
        ::execvp("ssh", cargv.data());
        ::_exit(127);
    }
    children_.push_back(LaunchedChild{static_cast<std::int32_t>(pid), node.node_id, 0U, true,
                                      "ssh-node-" + std::to_string(node.node_id)});
    return static_cast<std::int32_t>(pid);
}

std::vector<ProcessLauncher::ExitedChild> ProcessLauncher::poll_exited() {
    std::vector<ExitedChild> exited;
    for (auto it = children_.begin(); it != children_.end();) {
        int status      = 0;
        const pid_t res = ::waitpid(it->pid, &status, WNOHANG);
        if (res == it->pid) {
            ExitedChild ec{};
            ec.pid         = it->pid;
            ec.rank        = it->rank;
            ec.exit_status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            ec.term_signal = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
            ec.label       = it->label;
            exited.push_back(std::move(ec));
            it = children_.erase(it);
        } else {
            ++it;
        }
    }
    return exited;
}

void ProcessLauncher::teardown_all(int timeout_ms) noexcept {
    if (children_.empty()) { return; }
    for (const auto& c : children_) {
        if (c.pid > 0) {
            ::kill(-c.pid, SIGTERM);
            ::kill(c.pid, SIGTERM);
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!children_.empty() && std::chrono::steady_clock::now() < deadline) {
        (void)poll_exited();
        if (!children_.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
    }
    for (const auto& c : children_) {
        if (c.pid > 0) {
            ::kill(-c.pid, SIGKILL);
            ::kill(c.pid, SIGKILL);
        }
    }
    for (const auto& c : children_) {
        if (c.pid > 0) {
            int status = 0;
            while (::waitpid(c.pid, &status, 0) < 0 && errno == EINTR) {}
        }
    }
    children_.clear();
}

std::size_t ProcessLauncher::active_count() const noexcept { return children_.size(); }

engine::ShmRankFds recv_inherited_shm_fds(int timeout_ms) {
    const char* s = std::getenv("NINFER_SHM_SOCK_FD");
    if (s == nullptr || *s == '\0') {
        throw std::runtime_error("recv_inherited_shm_fds: NINFER_SHM_SOCK_FD not set");
    }
    const int fd = std::atoi(s);
    auto fds     = engine::recv_shm_rank_fds(fd, timeout_ms);
    ::close(fd);
    return fds;
}

} // namespace ninfer::distributed
