#include "distributed/launch.h"
#include "core/posix_eventfd.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

extern char** environ;

namespace ninfer::distributed {
namespace {

void check(int error, const char* operation) {
    if (error) throw std::system_error(error, std::generic_category(), operation);
}

std::string quote(std::string_view value) {
    std::string out = "'";
    for (char c : value) {
        if (c == '\'')
            out += "'\\''";
        else
            out += c;
    }
    return out + "'";
}

wire::Message bootstrap_message(const WorkerBootstrap& b, bool bind_launcher) {
    wire::Encoder out;
    wire::encode(out, b.identity);
    out.u8(b.control.kind == Endpoint::Kind::Tcp ? 0 : 1);
    out.string(b.control.host);
    out.u16(b.control.port);
    out.u32(b.connect_timeout_ms);
    out.string(b.artifact.string());
    out.u64(b.environment.size());
    for (const auto& [key, value] : b.environment) {
        out.string(key);
        out.string(value);
    }
    out.u32(b.shutdown_timeout_ms);
    out.u32(b.node_worker_count);
    out.u8(static_cast<std::uint8_t>(b.communication_policy));
    out.u8(static_cast<std::uint8_t>(b.control_transport_policy));
    out.u32(b.worker_active_spin_polls);
    out.u32(b.worker_active_poll_us);
    out.boolean(bind_launcher);
    return {wire::Kind::Join, b.epoch, std::move(out).take()};
}

void read_stdin(std::span<std::byte> bytes, Deadline deadline) {
    while (!bytes.empty()) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("worker bootstrap timed out");
        pollfd p{STDIN_FILENO, POLLIN, 0};
        const int status = ::poll(&p, 1, 100);
        if (status < 0) {
            if (errno == EINTR) continue;
            check(errno, "bootstrap poll");
        }
        if (!status) continue;
        const auto n = ::read(STDIN_FILENO, bytes.data(), bytes.size());
        if (n > 0)
            bytes = bytes.subspan(static_cast<std::size_t>(n));
        else if (n == 0)
            throw std::runtime_error("worker bootstrap input closed");
        else if (errno != EINTR && errno != EAGAIN)
            check(errno, "bootstrap read");
    }
}

struct SpawnActions {
    posix_spawn_file_actions_t value;

    SpawnActions() { check(posix_spawn_file_actions_init(&value), "spawn file actions"); }

    ~SpawnActions() { posix_spawn_file_actions_destroy(&value); }
};

struct SpawnAttributes {
    posix_spawnattr_t value;

    SpawnAttributes() { check(posix_spawnattr_init(&value), "spawn attributes"); }

    ~SpawnAttributes() { posix_spawnattr_destroy(&value); }
};

Socket make_eventfd() { return Socket(posix::create_eventfd("supervisor eventfd")); }

} // namespace

WorkerBootstrap read_worker_bootstrap() {
    const auto launcher = ::getppid();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    std::array<std::byte, wire::kHeaderBytes> header;
    read_stdin(header, deadline);
    const auto h = wire::decode_header(header);
    if (h.kind != wire::Kind::Join || !h.epoch || h.bytes > (1ULL << 20))
        throw std::invalid_argument("invalid worker bootstrap envelope");
    wire::Bytes data(static_cast<std::size_t>(h.bytes));
    read_stdin(data, deadline);
    wire::Decoder in(data);
    WorkerBootstrap out;
    out.epoch       = h.epoch;
    out.identity    = wire::decode_rank_identity(in);
    const auto kind = in.u8();
    if (kind > 1) throw std::invalid_argument("invalid worker control endpoint");
    out.control.kind       = kind ? Endpoint::Kind::Unix : Endpoint::Kind::Tcp;
    out.control.host       = in.string();
    out.control.port       = in.u16();
    out.connect_timeout_ms = in.u32();
    out.artifact           = in.string();
    for (auto n = in.count(16); n; --n) {
        auto key   = in.string();
        auto value = in.string();
        if (key.empty() || key.find('=') != std::string::npos ||
            key.find('\0') != std::string::npos || value.find('\0') != std::string::npos ||
            !out.environment.emplace(key, value).second)
            throw std::invalid_argument("invalid bootstrap environment");
    }
    out.shutdown_timeout_ms  = in.u32();
    out.node_worker_count    = in.u32();
    const auto policy        = static_cast<CommunicationPolicy>(in.u8());
    if (policy > CommunicationPolicy::Auto)
        throw std::invalid_argument("invalid bootstrap communication policy");
    out.communication_policy = policy;
    const auto ctrl_policy   = static_cast<ControlTransportPolicy>(in.u8());
    if (ctrl_policy > ControlTransportPolicy::Shm)
        throw std::invalid_argument("invalid bootstrap control transport policy");
    out.control_transport_policy = ctrl_policy;
    out.worker_active_spin_polls = in.u32();
    out.worker_active_poll_us    = in.u32();
    const auto bind_launcher     = in.boolean();
    in.finish();
    if (bind_launcher) {
        // Bind lifetime to launcher (resident supervisor thread locally, SSH session remotely).
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL)) check(errno, "bind worker to launcher lifetime");
        if (launcher <= 1 || ::getppid() != launcher) ::raise(SIGKILL);
    }
    for (const auto& [key, value] : out.environment)
        if (::setenv(key.c_str(), value.c_str(), 1)) check(errno, "set worker environment");
    const auto short_name = "ninfer-rank" + std::to_string(out.identity.rank);
    if (::prctl(PR_SET_NAME, short_name.c_str(), 0, 0, 0)) check(errno, "worker thread name");
    return out;
}

struct WorkerProcess::Impl {
    ~Impl() { terminate(); }

    void send_kill() noexcept {
        if (pid <= 0 || status || kill_sent) return;
        ::kill(-pid, SIGKILL);
        kill_sent = true;
    }

    void terminate() noexcept {
        if (pid <= 0 || status) return;
        send_kill();
        int value = SIGKILL;
        while (::waitpid(pid, &value, 0) < 0 && errno == EINTR) {}
        status = value;
    }

    pid_t pid   = -1;
    RankId rank = 0;
    Socket output;
    std::string partial, tail;
    std::optional<int> status;
    bool eof       = false;
    bool kill_sent = false;
};

WorkerProcess::WorkerProcess(const DeploymentNode& node, WorkerBootstrap bootstrap, bool local,
                             std::span<const std::string> extra, bool bind_launcher)
    : impl_(std::make_unique<Impl>()) {
    bootstrap.artifact = node.artifact;
    for (char** e = environ; *e; ++e) {
        const std::string_view assignment(*e);
        const auto equal = assignment.find('=');
        const auto name  = assignment.substr(0, equal);
        if (equal != assignment.npos &&
            (name.starts_with("NCCL_") || name == "NINFER_VRAM_BUDGET_MIB" ||
             name == "NINFER_CUDA_SYNC"))
            bootstrap.environment.emplace(name, assignment.substr(equal + 1));
    }
    for (const auto& [key, value] : node.environment) bootstrap.environment[key] = value;
    int input[2], output[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input))
        check(errno, "bootstrap socketpair");
    Socket parent_input(input[0]), child_input(input[1]);
    if (::pipe2(output, O_CLOEXEC)) check(errno, "worker output pipe");
    Socket parent_output(output[0]), child_output(output[1]);
    if (::fcntl(parent_output.fd(), F_SETFL, O_NONBLOCK) < 0) check(errno, "worker output flags");
    const int old_flags = ::fcntl(parent_input.fd(), F_GETFL);
    if (old_flags < 0 || ::fcntl(parent_input.fd(), F_SETFL, old_flags | O_NONBLOCK) < 0)
        check(errno, "bootstrap socket flags");
    const auto title = process_name(bootstrap.identity);
    std::vector<std::string> arguments;
    std::string executable;
    if (local) {
        executable = node.worker.string();
        arguments.push_back(title);
        arguments.insert(arguments.end(), extra.begin(), extra.end());
    } else {
        executable          = "ssh";
        std::string command = "exec -a " + quote(title) + " " + quote(node.worker.string());
        for (const auto& argument : extra) command += " " + quote(argument);
        arguments = {"ssh",
                     "-T",
                     "-o",
                     "BatchMode=yes",
                     "-o",
                     "ServerAliveInterval=15",
                     "-o",
                     "ServerAliveCountMax=3",
                     "-o",
                     "ExitOnForwardFailure=yes",
                     "-o",
                     "ConnectTimeout=" +
                         std::to_string((bootstrap.connect_timeout_ms + 999ULL) / 1000),
                     "--",
                     node.ssh,
                     "/bin/bash -c " + quote(command)};
    }
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);
    SpawnActions actions;
    check(posix_spawn_file_actions_adddup2(&actions.value, child_input.fd(), STDIN_FILENO),
          "spawn stdin");
    check(posix_spawn_file_actions_adddup2(&actions.value, child_output.fd(), STDOUT_FILENO),
          "spawn stdout");
    check(posix_spawn_file_actions_adddup2(&actions.value, child_output.fd(), STDERR_FILENO),
          "spawn stderr");
    SpawnAttributes attributes;
    check(posix_spawnattr_setflags(&attributes.value, POSIX_SPAWN_SETPGROUP), "spawn flags");
    check(posix_spawnattr_setpgroup(&attributes.value, 0), "spawn process group");
    check(posix_spawnp(&impl_->pid, executable.c_str(), &actions.value, &attributes.value,
                       argv.data(), environ),
          "launch worker");
    impl_->rank   = bootstrap.identity.rank;
    impl_->output = std::move(parent_output);
    child_input.close();
    child_output.close();
    try {
        send_message(parent_input, bootstrap_message(bootstrap, !local || bind_launcher),
                     std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(bootstrap.connect_timeout_ms));
    } catch (const std::exception& e) {
        try {
            read_logs({});
        } catch (...) {}
        throw std::runtime_error(std::string(e.what()) +
                                 (impl_->tail.empty() ? "" : "\n" + impl_->tail));
    }
}

WorkerProcess::~WorkerProcess()                                   = default;
WorkerProcess::WorkerProcess(WorkerProcess&&) noexcept            = default;
WorkerProcess& WorkerProcess::operator=(WorkerProcess&&) noexcept = default;

RankId WorkerProcess::rank() const noexcept { return impl_->rank; }

int WorkerProcess::output_fd() const noexcept { return impl_->eof ? -1 : impl_->output.fd(); }

std::string_view WorkerProcess::log_tail() const noexcept { return impl_->tail; }

void WorkerProcess::send_kill() noexcept { impl_->send_kill(); }

bool WorkerProcess::kill_pending() const noexcept {
    return impl_->kill_sent && !impl_->status;
}

void WorkerProcess::terminate() noexcept { impl_->terminate(); }

std::optional<int> WorkerProcess::exit_status() {
    if (!impl_->status) {
        int status        = 0;
        const auto result = ::waitpid(impl_->pid, &status, WNOHANG);
        if (result < 0 && errno != EINTR) check(errno, "wait worker");
        if (result > 0) impl_->status = status;
    }
    if (!impl_->status) return {};
    return WIFEXITED(*impl_->status) ? WEXITSTATUS(*impl_->status) : 128 + WTERMSIG(*impl_->status);
}

void WorkerProcess::read_logs(const LogSink& sink) {
    if (impl_->output.fd() < 0 || impl_->eof) return;
    const auto publish = [&](std::string_view line) noexcept {
        try {
            if (sink) sink(impl_->rank, line);
        } catch (...) {}
    };
    std::array<char, 8192> buffer;
    std::size_t remaining = 64 * 1024;
    while (remaining) {
        const auto n =
            ::read(impl_->output.fd(), buffer.data(), std::min(buffer.size(), remaining));
        if (n > 0) {
            remaining -= static_cast<std::size_t>(n);
            impl_->tail.append(buffer.data(), static_cast<std::size_t>(n));
            constexpr std::size_t kTailBytes = 32 * 1024;
            if (impl_->tail.size() > kTailBytes)
                impl_->tail.erase(0, impl_->tail.size() - kTailBytes);
            impl_->partial.append(buffer.data(), static_cast<std::size_t>(n));
            std::size_t begin = 0;
            for (;;) {
                const auto end = impl_->partial.find('\n', begin);
                if (end == std::string::npos) break;
                publish(std::string_view(impl_->partial).substr(begin, end - begin));
                begin = end + 1;
            }
            impl_->partial.erase(0, begin);
            if (impl_->partial.size() > buffer.size()) {
                publish(impl_->partial);
                impl_->partial.clear();
            }
            continue;
        }
        if (n == 0) {
            if (!impl_->partial.empty()) {
                publish(impl_->partial);
                impl_->partial.clear();
            }
            impl_->eof = true;
            impl_->output.close();
            return;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) check(errno, "worker log read");
        return;
    }
}

struct NodeProcessSupervisor::Impl {
    struct Managed {
        std::uint32_t failure_domain_id = 0;
        WorkerProcess process;
        bool exited = false;
    };

    struct LaunchCommand {
        std::vector<WorkerSpawnSpec> specs;
        std::vector<std::string> arguments;
        std::promise<void> done;
    };

    struct TerminateDomainCommand {
        std::uint32_t failure_domain_id = 0;
        std::promise<void> done;
    };

    struct SignalTerminateDomainCommand {
        std::uint32_t failure_domain_id = 0;
        std::promise<void> done;
    };

    struct TerminateAllCommand {
        std::promise<void> done;
    };

    using Command = std::variant<LaunchCommand, TerminateDomainCommand,
                                 SignalTerminateDomainCommand, TerminateAllCommand>;

    explicit Impl(LogSink sink) : sink(std::move(sink)) {
        thread = std::thread([this] { run(); });
    }

    ~Impl() {
        terminate_all();
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        posix::signal_eventfd(wake.fd());
        if (thread.joinable()) thread.join();
    }

    void enqueue(Command command) {
        {
            std::lock_guard lock(mutex);
            commands.push_back(std::move(command));
        }
        posix::signal_eventfd(wake.fd());
    }

    void terminate_all() noexcept {
        try {
            std::promise<void> done;
            auto future = done.get_future();
            enqueue(TerminateAllCommand{std::move(done)});
            future.wait();
        } catch (...) {}
    }

    void record_exit(Managed& item, int code) {
        if (item.exited) return;
        try {
            item.process.read_logs(sink);
        } catch (...) {}
        item.exited = true;
        WorkerExitReport report{item.process.rank(), item.failure_domain_id, code,
                                std::string(item.process.log_tail())};
        {
            std::lock_guard lock(mutex);
            exits[report.rank] = std::move(report);
            if (!exit_signaled) {
                exit_signaled = true;
                posix::signal_eventfd(exit_wake.fd());
            }
        }
        exit_cv.notify_all();
    }

    void signal_terminate_matching(std::uint32_t domain) noexcept {
        // Deliver SIGKILL to all non-exited workers in the domain immediately without blocking on
        // kernel process reaping (e.g., CUDA/RDMA exit_mm). Reaping continues in run().
        for (auto& item : workers) {
            if (item.failure_domain_id != domain || item.exited) continue;
            item.process.send_kill();
        }
        for (auto& item : workers) {
            if (item.failure_domain_id != domain || item.exited) continue;
            try {
                if (const auto code = item.process.exit_status()) record_exit(item, *code);
            } catch (...) {}
        }
    }

    void terminate_matching(std::optional<std::uint32_t> domain) noexcept {
        // Pass 1: broadcast SIGKILL to every matching worker in parallel before blocking on waitpid.
        for (auto& item : workers) {
            if (domain && item.failure_domain_id != *domain) continue;
            if (item.exited) continue;
            item.process.send_kill();
        }
        // Pass 2: reap every matching worker synchronously so no zombies or orphans survive.
        for (auto& item : workers) {
            if (domain && item.failure_domain_id != *domain) continue;
            if (item.exited) continue;
            item.process.terminate();
            try {
                if (const auto code = item.process.exit_status()) record_exit(item, *code);
            } catch (...) {}
        }
    }

    void run() noexcept {
        for (;;) {
            std::deque<Command> batch;
            bool stop_now = false;
            {
                std::lock_guard lock(mutex);
                batch.swap(commands);
                stop_now = stopping;
            }
            for (auto& cmd : batch) {
                if (auto* launch = std::get_if<LaunchCommand>(&cmd)) {
                    std::vector<Managed> newly_launched;
                    newly_launched.reserve(launch->specs.size());
                    try {
                        for (auto& spec : launch->specs) {
                            // Bind lifetime of both local and remote workers to this resident
                            // supervisor thread (local via PR_SET_PDEATHSIG, remote via ssh).
                            WorkerProcess proc(spec.node, std::move(spec.bootstrap), spec.local,
                                               launch->arguments, true);
                            newly_launched.push_back(
                                {spec.failure_domain_id, std::move(proc), false});
                        }
                        {
                            std::lock_guard lock(mutex);
                            for (const auto& item : newly_launched) {
                                ++domain_worker_counts[item.failure_domain_id];
                                ++total_worker_count;
                            }
                        }
                        for (auto& item : newly_launched) workers.push_back(std::move(item));
                        launch->done.set_value();
                    } catch (...) {
                        for (auto& item : newly_launched) item.process.terminate();
                        launch->done.set_exception(std::current_exception());
                    }
                } else if (auto* term = std::get_if<TerminateDomainCommand>(&cmd)) {
                    terminate_matching(term->failure_domain_id);
                    term->done.set_value();
                } else if (auto* sig = std::get_if<SignalTerminateDomainCommand>(&cmd)) {
                    signal_terminate_matching(sig->failure_domain_id);
                    sig->done.set_value();
                } else if (auto* all = std::get_if<TerminateAllCommand>(&cmd)) {
                    terminate_matching(std::nullopt);
                    all->done.set_value();
                }
            }
            if (stop_now) {
                terminate_matching(std::nullopt);
                workers.clear();
                return;
            }

            bool any_alive        = false;
            bool any_kill_pending = false;
            for (auto& item : workers) {
                if (item.exited) continue;
                try {
                    item.process.read_logs(sink);
                    if (const auto code = item.process.exit_status()) {
                        record_exit(item, *code);
                        continue;
                    }
                } catch (...) {}
                any_alive = true;
                if (item.process.kill_pending()) any_kill_pending = true;
            }

            std::vector<pollfd> pollers;
            pollers.reserve(1 + workers.size());
            pollers.push_back({wake.fd(), POLLIN, 0});
            std::vector<std::size_t> fd_indices;
            for (std::size_t i = 0; i < workers.size(); ++i) {
                const int fd = workers[i].process.output_fd();
                if (fd >= 0) {
                    pollers.push_back({fd, POLLIN, 0});
                    fd_indices.push_back(i);
                }
            }
            const int timeout_ms = any_kill_pending ? 5 : (any_alive ? 50 : -1);
            const int ready      = ::poll(pollers.data(), pollers.size(), timeout_ms);
            if (ready <= 0) continue;
            if (pollers[0].revents & POLLIN) (void)posix::drain_eventfd(wake.fd());
            for (std::size_t j = 0; j < fd_indices.size(); ++j) {
                if (pollers[j + 1].revents) {
                    auto& item = workers[fd_indices[j]];
                    try {
                        item.process.read_logs(sink);
                        if (!item.exited)
                            if (const auto code = item.process.exit_status())
                                record_exit(item, *code);
                    } catch (...) {}
                }
            }
        }
    }

    LogSink sink;
    Socket wake{make_eventfd()};
    Socket exit_wake{make_eventfd()};
    mutable std::mutex mutex;
    std::condition_variable exit_cv;
    std::deque<Command> commands;
    std::map<RankId, WorkerExitReport> exits;
    std::map<std::uint32_t, std::size_t> domain_worker_counts;
    std::set<std::uint32_t> terminating_domains;
    std::size_t total_worker_count = 0;
    bool exit_signaled             = false;
    bool stopping                  = false;
    std::vector<Managed> workers;
    std::thread thread;
};

NodeProcessSupervisor::NodeProcessSupervisor(LogSink sink)
    : impl_(std::make_unique<Impl>(std::move(sink))) {}

NodeProcessSupervisor::~NodeProcessSupervisor() = default;

void NodeProcessSupervisor::launch_all(std::vector<WorkerSpawnSpec> specs,
                                       std::span<const std::string> arguments) {
    std::promise<void> done;
    auto future = done.get_future();
    impl_->enqueue(Impl::LaunchCommand{
        std::move(specs), std::vector<std::string>(arguments.begin(), arguments.end()),
        std::move(done)});
    future.get();
}

std::optional<WorkerExitReport> NodeProcessSupervisor::exit_report(RankId rank) const {
    std::lock_guard lock(impl_->mutex);
    const auto found = impl_->exits.find(rank);
    if (found == impl_->exits.end()) return std::nullopt;
    return found->second;
}

void NodeProcessSupervisor::terminate_domain(std::uint32_t failure_domain_id) noexcept {
    try {
        {
            std::lock_guard lock(impl_->mutex);
            impl_->terminating_domains.insert(failure_domain_id);
        }
        std::promise<void> done;
        auto future = done.get_future();
        impl_->enqueue(Impl::TerminateDomainCommand{failure_domain_id, std::move(done)});
        future.wait();
    } catch (...) {}
}

void NodeProcessSupervisor::signal_terminate_domain(std::uint32_t failure_domain_id) noexcept {
    try {
        {
            std::lock_guard lock(impl_->mutex);
            impl_->terminating_domains.insert(failure_domain_id);
        }
        std::promise<void> done;
        auto future = done.get_future();
        impl_->enqueue(Impl::SignalTerminateDomainCommand{failure_domain_id, std::move(done)});
        future.wait();
    } catch (...) {}
}

bool NodeProcessSupervisor::is_domain_terminating(std::uint32_t failure_domain_id) const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->terminating_domains.contains(failure_domain_id);
}

void NodeProcessSupervisor::terminate_all() noexcept { impl_->terminate_all(); }

void NodeProcessSupervisor::wait_ranks_exit(std::span<const RankId> ranks, Deadline until) {
    std::unique_lock lock(impl_->mutex);
    impl_->exit_cv.wait_until(lock, until, [&] {
        return std::all_of(ranks.begin(), ranks.end(),
                           [&](RankId rank) { return impl_->exits.contains(rank); });
    });
}

void NodeProcessSupervisor::wait_domain_exit(std::uint32_t failure_domain_id, Deadline until) {
    std::unique_lock lock(impl_->mutex);
    impl_->exit_cv.wait_until(lock, until, [&] {
        const auto expected_it = impl_->domain_worker_counts.find(failure_domain_id);
        const std::size_t expected =
            expected_it == impl_->domain_worker_counts.end() ? 0U : expected_it->second;
        std::size_t exited = 0;
        for (const auto& [rank, report] : impl_->exits)
            if (report.failure_domain_id == failure_domain_id) ++exited;
        return exited >= expected;
    });
}

void NodeProcessSupervisor::wait_all_exit(Deadline until) {
    std::unique_lock lock(impl_->mutex);
    impl_->exit_cv.wait_until(lock, until,
                              [&] { return impl_->exits.size() >= impl_->total_worker_count; });
}

int NodeProcessSupervisor::exit_poll_fd() const noexcept { return impl_->exit_wake.fd(); }

} // namespace ninfer::distributed
