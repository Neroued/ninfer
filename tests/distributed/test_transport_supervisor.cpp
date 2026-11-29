#include "distributed/launch.h"
#include "distributed/transport.h"

#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
namespace dist = ninfer::distributed;
namespace wire = dist::wire;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::pair<dist::Socket, dist::Socket> make_pair() {
    int fds[2];
    require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, fds) == 0,
            "socketpair failed");
    return {dist::Socket(fds[0]), dist::Socket(fds[1])};
}

double process_cpu_seconds() {
    rusage usage{};
    require(::getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1.0e-6;
}

void test_eventfd_wake_latency_and_idle_cpu() {
    auto [s0, s1] = make_pair();
    dist::Transport sender, receiver;
    sender.add(1, std::move(s0));
    receiver.add(0, std::move(s1));
    sender.start();
    receiver.start();

    // 1. Measure idle CPU over 150ms while blocked on receiver.poll_fd().
    const double cpu_before = process_cpu_seconds();
    const auto idle_start   = std::chrono::steady_clock::now();
    pollfd p{receiver.poll_fd(), POLLIN, 0};
    const int idle_rc = ::poll(&p, 1, 150);
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_start).count();
    const double cpu_pct = (process_cpu_seconds() - cpu_before) / std::max(wall, 1e-6) * 100.0;
    require(idle_rc == 0, "idle poll_fd woke spuriously");
    require(cpu_pct < 5.0, "idle transport consumed excessive CPU");
    std::cout << "idle_cpu_pct=" << cpu_pct << "%\n";

    // 2. Measure single-hop wake latency over 200 ping-pong exchanges.
    std::vector<double> wake_us;
    wake_us.reserve(200);
    for (int i = 0; i < 200; ++i) {
        auto payload = wire::Bytes(32, static_cast<std::byte>(i & 0xff));
        auto msg     = std::make_shared<wire::Message>(
            wire::Message{wire::Kind::Submit, 1, std::move(payload)});
        const std::array out{dist::OutgoingMessage{1, msg}};
        const auto t0 = std::chrono::steady_clock::now();
        require(sender.try_send(out, dist::Traffic::Work), "send failed");
        pollfd waiter{receiver.poll_fd(), POLLIN, 0};
        require(::poll(&waiter, 1, 1000) == 1 && (waiter.revents & POLLIN), "poll_fd did not wake");
        auto event = receiver.poll();
        const auto t1 = std::chrono::steady_clock::now();
        require(event && std::holds_alternative<dist::IncomingMessage>(*event),
                "missing woken message");
        if (i >= 10) {
            wake_us.push_back(
                std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        // After draining incoming, poll_fd must go back to non-readable (level-triggered).
        pollfd quiet{receiver.poll_fd(), POLLIN, 0};
        require(::poll(&quiet, 1, 0) == 0, "poll_fd stayed signaled after queue emptied");
    }
    std::sort(wake_us.begin(), wake_us.end());
    const double p50 = wake_us[wake_us.size() / 2];
    const double p99 = wake_us[(wake_us.size() * 99) / 100];
    std::cout << "wake_latency_us p50=" << p50 << " p99=" << p99 << "\n";
    // Gate allows generous headroom for shared-host scheduling jitter while verifying sub-ms eventfd.
    require(p50 < 100.0 && p99 < 500.0, "eventfd single-hop wake latency exceeded gate");
}

void test_telemetry_coalescing_and_multi_transport_atomicity() {
    auto [a0, a1] = make_pair();
    auto [b0, b1] = make_pair();
    dist::TransportLimits small;
    small.queued_bytes       = 256;
    small.queued_messages    = 1;
    small.telemetry_bytes    = 4096;
    small.telemetry_messages = 4;

    dist::Transport ta(small), tb(small), ra(small), rb(small);
    ta.add(0, std::move(a0));
    ra.add(0, std::move(a1));
    tb.add(1, std::move(b0));
    rb.add(0, std::move(b1));

    // Before start(), flood 50 telemetry observations into ta — must coalesce into 1 pending slot.
    for (int i = 0; i < 50; ++i) {
        wire::Encoder enc;
        enc.u64(static_cast<std::uint64_t>(i));
        auto msg = std::make_shared<wire::Message>(
            wire::Message{wire::Kind::Observation, 7, std::move(enc).take()});
        const std::array out{dist::OutgoingMessage{0, msg}};
        require(ta.try_send(out, dist::Traffic::Telemetry), "telemetry coalescing rejected update");
    }

    // Fill tb's Work queue (1 message cap), then verify try_send_all across (ta, tb) fails atomically.
    auto fill_msg =
        std::make_shared<wire::Message>(wire::Message{wire::Kind::Submit, 7, wire::Bytes(64)});
    const std::array fill_b{dist::OutgoingMessage{1, fill_msg}};
    require(tb.try_send(fill_b, dist::Traffic::Work), "initial tb fill failed");

    const std::array batch_a{dist::OutgoingMessage{0, fill_msg}};
    const std::array batch_b{dist::OutgoingMessage{1, fill_msg}};
    const std::array batches{dist::Transport::SendBatch{&ta, batch_a},
                             dist::Transport::SendBatch{&tb, batch_b}};
    require(!dist::Transport::try_send_all(batches, dist::Traffic::Work),
            "try_send_all should fail when one transport is full");
    // ta must still have its 1-message Work slot untouched!
    require(ta.try_send(batch_a, dist::Traffic::Work),
            "failed try_send_all leaked partial enqueue into ta");

    ta.start();
    ra.start();
    tb.start();
    rb.start();

    // ra must receive both the Submit (Work) and the latest coalesced Observation (49).
    bool saw_submit = false, saw_latest_obs = false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((!saw_submit || !saw_latest_obs) && std::chrono::steady_clock::now() < until) {
        if (auto ev = ra.poll()) {
            const auto& msg = std::get<dist::IncomingMessage>(*ev).message;
            if (msg.kind == wire::Kind::Submit) saw_submit = true;
            if (msg.kind == wire::Kind::Observation) {
                wire::Decoder dec(msg.payload);
                const auto seq = dec.u64();
                dec.finish();
                require(seq == 49, "telemetry did not coalesce to latest snapshot");
                saw_latest_obs = true;
            }
        } else {
            ra.wait(std::chrono::milliseconds(20));
        }
    }
    require(saw_submit && saw_latest_obs, "did not receive expected work + coalesced telemetry");
}

void test_heartbeat_and_lease_timeout() {
    // 1. Both sides heartbeat at 25ms, lease 120ms -> stay alive for 220ms.
    {
        auto [s0, s1] = make_pair();
        dist::TransportLimits lim;
        lim.heartbeat_interval_ms = 25;
        lim.lease_timeout_ms      = 120;
        dist::Transport a(lim), b(lim);
        a.add(1, std::move(s0));
        b.add(0, std::move(s1));
        a.start();
        b.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(220));
        require(!a.poll().has_value() && !b.poll().has_value(),
                "healthy heartbeat peer triggered spurious event or lease timeout");
    }
    // 2. Peer has heartbeat disabled; local has 80ms lease -> detects lease expiry cleanly.
    {
        auto [s0, s1] = make_pair();
        dist::TransportLimits silent;
        dist::TransportLimits monitored;
        monitored.lease_timeout_ms = 80;
        dist::Transport a(monitored), b(silent);
        a.add(1, std::move(s0));
        b.add(0, std::move(s1));
        a.start();
        b.start();
        a.wait(std::chrono::milliseconds(500));
        auto ev = a.poll();
        require(ev && std::holds_alternative<dist::PeerStatus>(*ev),
                "lease expiration did not emit PeerStatus");
        const auto& st = std::get<dist::PeerStatus>(*ev);
        require(st.error.find("heartbeat lease expired") != std::string::npos,
                "unexpected lease expiration error message");
    }
    // 3. Arming lease_timeout_ms dynamically via reserve_capacity() after an idle startup window
    //    must start a fresh grace window (no retroactive expiry) and expire cleanly afterward.
    {
        auto [s0, s1] = make_pair();
        dist::Transport a, b;
        a.add(1, std::move(s0));
        b.add(0, std::move(s1));
        a.start();
        b.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        dist::TransportLimits armed;
        armed.lease_timeout_ms = 80;
        a.reserve_capacity(armed);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        require(!a.poll().has_value(),
                "arming lease via reserve_capacity retroactively expired prior idle time");
        a.wait(std::chrono::milliseconds(300));
        auto ev = a.poll();
        require(ev && std::holds_alternative<dist::PeerStatus>(*ev),
                "dynamically armed lease did not expire when peer stayed silent");
    }
}

int fake_worker_main() {
    auto boot = dist::read_worker_bootstrap();
    // Print PID on stdout so supervisor log sink captures it, then sleep until killed.
    std::cout << "PID=" << ::getpid() << " RANK=" << boot.identity.rank << std::endl;
    for (;;) ::pause();
}

void test_supervisor_domain_isolation_and_kill_zero_orphans(const std::filesystem::path& self_exe) {
    // 1. Domain isolation: domain 0 terminated -> domain 1 stays alive; exit_poll_fd wakes.
    {
        std::mutex log_mu;
        std::vector<std::string> lines;
        dist::NodeProcessSupervisor sup([&](dist::RankId, std::string_view line) {
            std::lock_guard lock(log_mu);
            lines.emplace_back(line);
        });
        DeploymentNode node{.id = 0, .worker = self_exe, .artifact = self_exe};
        std::vector<dist::WorkerSpawnSpec> specs;
        for (std::uint32_t r = 0; r < 2; ++r) {
            dist::WorkerBootstrap boot;
            boot.epoch       = 99;
            boot.identity    = {r, 0, r, 0};
            boot.control     = {dist::Endpoint::Kind::Unix, "@unused", 0};
            boot.artifact    = self_exe;
            specs.push_back({node, std::move(boot), r, true});
        }
        const std::array<std::string, 1> args{"--fake-worker"};
        sup.launch_all(std::move(specs), args);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard lock(log_mu);
                if (lines.size() >= 2) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        {
            std::lock_guard lock(log_mu);
            require(lines.size() >= 2, "fake workers did not start and log PIDs");
        }

        sup.terminate_domain(0);
        sup.wait_domain_exit(0, std::chrono::steady_clock::now() + std::chrono::seconds(2));
        require(sup.exit_report(0).has_value(), "domain 0 worker was not reaped");
        require(!sup.exit_report(1).has_value(),
                "terminating domain 0 unexpectedly killed domain 1 worker");
        pollfd ep{sup.exit_poll_fd(), POLLIN, 0};
        require(::poll(&ep, 1, 0) == 1 && (ep.revents & POLLIN),
                "supervisor exit_poll_fd was not signaled on worker exit");

        sup.terminate_domain(1);
        sup.wait_all_exit(std::chrono::steady_clock::now() + std::chrono::seconds(2));
        require(sup.exit_report(1).has_value(), "domain 1 worker was not reaped");
    }

    // 2. Kill-coordinator zero-orphan gate: fork a coordinator that spawns 2 workers via
    //    NodeProcessSupervisor, SIGKILL the coordinator, and assert both workers die immediately!
    int pid_pipe[2];
    require(::pipe(pid_pipe) == 0, "pipe failed");
    const pid_t coord = ::fork();
    require(coord >= 0, "fork failed");
    if (coord == 0) {
        ::close(pid_pipe[0]);
        std::mutex mu;
        std::vector<pid_t> child_pids;
        dist::NodeProcessSupervisor sup([&](dist::RankId, std::string_view line) {
            if (line.starts_with("PID=")) {
                const pid_t p = static_cast<pid_t>(std::stol(std::string(line.substr(4))));
                std::lock_guard lock(mu);
                child_pids.push_back(p);
                if (child_pids.size() == 2) {
                    const auto written =
                        ::write(pid_pipe[1], child_pids.data(), sizeof(pid_t) * 2);
                    (void)written;
                }
            }
        });
        DeploymentNode node{.id = 0, .worker = self_exe, .artifact = self_exe};
        std::vector<dist::WorkerSpawnSpec> specs;
        for (std::uint32_t r = 0; r < 2; ++r) {
            dist::WorkerBootstrap boot;
            boot.epoch    = 101;
            boot.identity = {r, 0, r, 0};
            boot.control  = {dist::Endpoint::Kind::Unix, "@unused2", 0};
            boot.artifact = self_exe;
            specs.push_back({node, std::move(boot), 0, true});
        }
        const std::array<std::string, 1> args{"--fake-worker"};
        sup.launch_all(std::move(specs), args);
        for (;;) ::pause();
    }
    ::close(pid_pipe[1]);
    std::array<pid_t, 2> worker_pids{-1, -1};
    std::size_t got = 0;
    const auto read_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (got < sizeof(worker_pids) && std::chrono::steady_clock::now() < read_deadline) {
        pollfd p{pid_pipe[0], POLLIN, 0};
        if (::poll(&p, 1, 100) > 0) {
            const auto n = ::read(pid_pipe[0], reinterpret_cast<char*>(worker_pids.data()) + got,
                                  sizeof(worker_pids) - got);
            if (n > 0) got += static_cast<std::size_t>(n);
        }
    }
    ::close(pid_pipe[0]);
    require(got == sizeof(worker_pids) && worker_pids[0] > 0 && worker_pids[1] > 0,
            "did not receive spawned worker PIDs from coordinator child");

    // Hard SIGKILL coordinator (simulates OOM-kill / crash)
    ::kill(coord, SIGKILL);
    int coord_status = 0;
    while (::waitpid(coord, &coord_status, 0) < 0 && errno == EINTR) {}

    // Both local workers MUST die via PR_SET_PDEATHSIG(SIGKILL) with zero orphans!
    const auto dead_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool all_dead            = false;
    while (std::chrono::steady_clock::now() < dead_deadline) {
        if (::kill(worker_pids[0], 0) == -1 && errno == ESRCH &&
            ::kill(worker_pids[1], 0) == -1 && errno == ESRCH) {
            all_dead = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!all_dead) {
        ::kill(worker_pids[0], SIGKILL);
        ::kill(worker_pids[1], SIGKILL);
    }
    require(all_dead, "SIGKILL coordinator left orphan local worker processes");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--fake-worker") return fake_worker_main();
        const auto self_exe = std::filesystem::canonical("/proc/self/exe");
        test_eventfd_wake_latency_and_idle_cpu();
        test_telemetry_coalescing_and_multi_transport_atomicity();
        test_heartbeat_and_lease_timeout();
        test_supervisor_domain_isolation_and_kill_zero_orphans(self_exe);
        std::cout << "PASS transport eventfd, coalescing, heartbeat, and supervisor zero-orphan\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
