#include "distributed/bootstrap.h"
#include "distributed/shm_control_channel.h"
#include "product/config/options.h"

#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::distributed;
using Clock = std::chrono::steady_clock;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

std::size_t count_ninfer_dev_shm_entries(const std::string& prefix) {
    std::size_t count = 0;
    std::error_code ec;
    if (!std::filesystem::exists("/dev/shm", ec)) return 0;
    for (const auto& entry : std::filesystem::directory_iterator("/dev/shm", ec)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with(prefix)) ++count;
    }
    return count;
}

void test_ring_wraparound_and_broadcast_delta_codec() {
    ShmChannelOptions opts;
    opts.ring_capacity_bytes = 4096; // small 4 KiB ring to stress wrap-around
    auto pair                = ShmControlChannel::create_pair(opts);

    for (std::uint64_t i = 1; i <= 500; ++i) {
        wire::Bytes shared(16 + (i * 13U) % 211U);
        wire::Bytes delta(8 + (i * 7U) % 97U);
        for (std::size_t k = 0; k < shared.size(); ++k)
            shared[k] = static_cast<std::byte>((i + k) & 0xFFU);
        for (std::size_t k = 0; k < delta.size(); ++k)
            delta[k] = static_cast<std::byte>((i * 3U + k) & 0xFFU);

        auto encoded = broadcast_delta::encode(i, shared, delta);
        require(pair.coordinator->try_send(wire::Kind::Submit, 77, encoded),
                "try_send failed on step " + std::to_string(i));
        auto got = pair.worker->poll();
        require(got.has_value() && got->kind == wire::Kind::Submit && got->epoch == 77,
                "worker poll failed on step " + std::to_string(i));
        const auto view = broadcast_delta::decode(got->payload);
        require(view.step_seq == i && view.shared_broadcast.size() == shared.size() &&
                    view.rank_delta.size() == delta.size() &&
                    std::memcmp(view.shared_broadcast.data(), shared.data(), shared.size()) == 0 &&
                    std::memcmp(view.rank_delta.data(), delta.data(), delta.size()) == 0,
                "BroadcastDeltaCodec mismatch on step " + std::to_string(i));

        // Reply in opposite direction.
        wire::Bytes ack(12);
        std::memcpy(ack.data(), &i, sizeof(i));
        require(pair.worker->try_send(wire::Kind::Event, 77, ack), "worker reply send failed");
        auto reply = pair.coordinator->poll();
        require(reply.has_value() && reply->kind == wire::Kind::Event &&
                    reply->payload.size() == 12,
                "coordinator poll reply failed");
    }
    std::cout << "RING_WRAPAROUND_AND_CODEC PASS (500 variable-size frames across 4 KiB ring)\n";
}

void test_named_shm_auto_unlink_zero_leak() {
    const std::string tag  = "ninfer_test_ctrl_" + std::to_string(::getpid());
    const std::string name = "/" + tag;
    {
        auto coord = ShmControlChannel::create_named_coordinator(name);
        require(count_ninfer_dev_shm_entries(tag) == 1, "named shm file should exist pre-attach");
        auto worker = ShmControlChannel::attach_named_worker(name, true);
        require(count_ninfer_dev_shm_entries(tag) == 0,
                "named shm must unlink immediately on attach");
        wire::Bytes p{std::byte{0x42}, std::byte{0x99}};
        require(coord->try_send(wire::Kind::Submit, 1, p), "named shm send");
        auto got = worker->poll();
        require(got.has_value() && got->payload == p, "named shm recv");
    }
    require(count_ninfer_dev_shm_entries(tag) == 0, "zero leaked /dev/shm files after destroy");
    std::cout << "NAMED_SHM_AUTO_UNLINK PASS (0 /dev/shm leaks)\n";
}

void test_multiprocess_hub_fanout_idle_and_sigkill(std::size_t num_workers, bool run_sigkill_check) {
    ShmChannelOptions opts;
    opts.ring_capacity_bytes = 256ULL << 10;
    opts.broadcast_slots     = 64;
    opts.max_broadcast_bytes = 4096;

    ShmControlHub hub(num_workers, opts);
    std::vector<pid_t> pids(num_workers, -1);

    for (std::size_t i = 0; i < num_workers; ++i) {
        int pair_sock[2] = {-1, -1};
        require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair_sock) == 0,
                "socketpair for SCM_RIGHTS");
        ShmTransferFds fds = hub.add_worker(static_cast<RankId>(i));

        const pid_t pid = ::fork();
        require(pid >= 0, "fork worker failed");
        if (pid == 0) {
            // Child worker process: close parent's copy of fds & parent socket, receive via SCM_RIGHTS!
            ::close(pair_sock[0]);
            close_shm_transfer_fds(fds);
            try {
                auto recv_fds = recv_shm_transfer_fds(pair_sock[1]);
                ::close(pair_sock[1]);
                auto ch = ShmControlChannel::attach_worker_endpoint(recv_fds);
                std::uint32_t spin = 0;
                while (true) {
                    if (auto frame = ch->poll_broadcast_delta()) {
                        spin = 0;
                        // Verify shared broadcast + rank-specific delta integrity.
                        if (frame->shared_broadcast.size() == 1 &&
                            frame->shared_broadcast[0] == std::byte{0xFF}) {
                            break; // clean shutdown command
                        }
                        if (frame->rank_delta.size() < sizeof(std::uint32_t)) _exit(2);
                        std::uint32_t target_rank = 0;
                        std::memcpy(&target_rank, frame->rank_delta.data(), sizeof(target_rank));
                        if (target_rank != static_cast<std::uint32_t>(i)) _exit(3);
                        wire::Bytes ack(sizeof(std::uint64_t));
                        std::memcpy(ack.data(), &frame->step_seq, sizeof(frame->step_seq));
                        while (!ch->try_send(wire::Kind::Event, 99, ack)) {
                            if (!ch->peer_alive()) _exit(0);
                        }
                    } else {
                        if (++spin < 16384U) {
#if defined(__x86_64__) || defined(_M_X64)
                            __builtin_ia32_pause();
#endif
                            continue;
                        }
                        if (!ch->peer_alive()) break;
                        ch->wait(std::chrono::milliseconds(50));
                        spin = 0;
                    }
                }
                ch->close();
                _exit(0);
            } catch (...) { _exit(4); }
        }
        // Parent coordinator: transfer fds over AF_UNIX SCM_RIGHTS, then close our dup copies!
        ::close(pair_sock[1]);
        send_shm_transfer_fds(pair_sock[0], fds);
        close_shm_transfer_fds(fds);
        ::close(pair_sock[0]);
        pids[i] = pid;
    }

    // 1. Measure 1->N Broadcast+Delta fanout send latency & full cross-process barrier RTT.
    constexpr std::size_t kWarmup = 100;
    constexpr std::size_t kIters  = 1000;
    wire::Bytes shared_buf(512, std::byte{0x5A});
    std::vector<wire::Bytes> delta_storage(num_workers, wire::Bytes(32, std::byte{0}));
    std::vector<std::span<const std::byte>> delta_spans(num_workers);
    for (std::size_t i = 0; i < num_workers; ++i) {
        const auto rank = static_cast<std::uint32_t>(i);
        std::memcpy(delta_storage[i].data(), &rank, sizeof(rank));
        delta_spans[i] = delta_storage[i];
    }

    std::vector<double> fanout_us;
    std::vector<double> rtt_us;
    fanout_us.reserve(kIters);
    rtt_us.reserve(kIters);

    for (std::size_t step = 1; step <= kWarmup + kIters; ++step) {
        const auto t0 = Clock::now();
        require(hub.broadcast_step(99, step, shared_buf, delta_spans), "broadcast_step failed");
        const auto t1 = Clock::now();
        std::size_t received    = 0;
        std::uint32_t hub_spins = 0;
        while (received < num_workers) {
            if (auto msg = hub.poll_any()) {
                hub_spins = 0;
                require(msg->message.kind == wire::Kind::Event &&
                            msg->message.payload.size() == sizeof(std::uint64_t),
                        "unexpected worker ack");
                std::uint64_t ack_seq = 0;
                std::memcpy(&ack_seq, msg->message.payload.data(), sizeof(ack_seq));
                require(ack_seq == step, "worker ack step mismatch");
                ++received;
            } else {
                if (++hub_spins < 4096U) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    continue;
                }
                require(hub.dead_workers().empty(), "worker died unexpectedly during benchmark");
                hub.wait(std::chrono::milliseconds(5));
                hub_spins = 0;
            }
        }
        const auto t2 = Clock::now();
        if (step > kWarmup) {
            fanout_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            rtt_us.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
        }
    }

    std::sort(fanout_us.begin(), fanout_us.end());
    std::sort(rtt_us.begin(), rtt_us.end());
    const double fanout_p50 = fanout_us[fanout_us.size() / 2];
    const double fanout_p99 = fanout_us[(fanout_us.size() * 99) / 100];
    const double rtt_p50    = rtt_us[rtt_us.size() / 2];
    const double rtt_p99    = rtt_us[(rtt_us.size() * 99) / 100];
    std::cout << "SHM_HUB N=" << num_workers << " fanout_p50=" << fanout_p50
              << "us fanout_p99=" << fanout_p99 << "us barrier_rtt_p50=" << rtt_p50
              << "us barrier_rtt_p99=" << rtt_p99 << "us\n";
    require(fanout_p50 < 15.0,
            "1->N SHM Broadcast+Delta fanout P50 exceeded 15us: " + std::to_string(fanout_p50));

    // 2. Idle CPU test: sleep cleanly in hub.wait(80ms) with zero traffic -> ~0% CPU!
    rusage ru0{}, ru1{};
    ::getrusage(RUSAGE_SELF, &ru0);
    hub.wait(std::chrono::milliseconds(80));
    ::getrusage(RUSAGE_SELF, &ru1);
    const double cpu_ms =
        (double(ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) * 1000.0 +
         double(ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec) / 1000.0) +
        (double(ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) * 1000.0 +
         double(ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec) / 1000.0);
    std::cout << "SHM_HUB_IDLE N=" << num_workers << " wall=80ms coord_cpu=" << cpu_ms << "ms\n";
    require(cpu_ms < 5.0, "idle coordinator CPU too high: " + std::to_string(cpu_ms));

    // 3. SIGKILL crash detection latency (< 50 ms) + 0 /dev/shm leaks!
    if (run_sigkill_check) {
        const std::size_t victim = num_workers / 2;
        const auto kill_t0       = Clock::now();
        require(::kill(pids[victim], SIGKILL) == 0, "SIGKILL victim failed");
        std::vector<RankId> dead;
        while (dead.empty()) {
            hub.wait(std::chrono::milliseconds(20));
            dead = hub.dead_workers();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - kill_t0).count();
            require(elapsed_ms < 200.0, "SIGKILL detection timed out > 200ms");
        }
        const double detect_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - kill_t0).count();
        std::cout << "SHM_SIGKILL_DETECT N=" << num_workers << " victim=" << victim
                  << " detect_ms=" << detect_ms << "ms\n";
        require(detect_ms < 50.0,
                "SIGKILL detection exceeded 50ms: " + std::to_string(detect_ms));
        require(std::find(dead.begin(), dead.end(), static_cast<RankId>(victim)) != dead.end(),
                "dead_workers must report killed victim rank");
        int st = 0;
        (void)::waitpid(pids[victim], &st, 0);
        pids[victim] = -1;
    }

    // Orderly shutdown remaining live workers.
    wire::Bytes stop_b{std::byte{0xFF}};
    (void)hub.broadcast_step(99, kWarmup + kIters + 1, stop_b, delta_spans);
    for (std::size_t i = 0; i < num_workers; ++i) {
        if (pids[i] > 0) {
            int st = 0;
            require(::waitpid(pids[i], &st, 0) == pids[i], "waitpid failed");
            require(WIFEXITED(st) && WEXITSTATUS(st) == 0,
                    "worker exited abnormally with status " + std::to_string(st));
        }
    }
    require(count_ninfer_dev_shm_entries("ninfer_") == 0, "leaked /dev/shm/ninfer_* files");
}

void test_toml_routing_and_scheduler_config_parsing() {
    const auto tmp =
        std::filesystem::temp_directory_path() / ("ninfer_c1_cfg_" + std::to_string(::getpid()) + ".toml");
    {
        std::ofstream f(tmp);
        f << R"(
[distributed]
coordinator_node = 0
control_host = "127.0.0.1"
control_port = 29500
communication_policy = "auto"
control_transport = "shm"
moe_backend = "dense_ag_rs"

[distributed.parallel]
dp = 8
tp = 1
ep = 8
vocab_tp = 8
mtp_expert_policy = "coupled-domain"

[distributed.routing]
alpha_saved_prefill = 1.5
beta_queue_wait = 0.8
gamma_kv_pressure = 1.2
delta_ep_skew = 2.0
prefill_ms_per_token = 0.015
hard_eviction_kv_threshold = 0.85

[distributed.scheduler]
graph_pad_skew_threshold = 0.0
cross_replica_prefill_budget = 256
max_consecutive_prefill_steps = 2
max_prefill_wait_steps = 6
allow_cross_replica_hybrid_moe = false
enable_decode_lookahead = true
worker_active_spin_polls = 128
worker_active_poll_us = 20

[[distributed.nodes]]
id = 0
worker = "/usr/bin/true"
artifact = "/tmp/model.ninfer"

)";
        for (int r = 0; r < 8; ++r) {
            f << "[[distributed.ranks]]\nrank = " << r << "\nnode = 0\ndevice = " << r
              << "\nfabric_domain_id = " << (r / 4) << "\nlocal_clique_id = " << (r / 2) << "\n\n";
        }
    }
    try {
        const auto dep = product::read_deployment_file(tmp);
        require(dep.control_transport_policy == ControlTransportPolicy::Shm,
                "control_transport = shm");
        require(dep.moe_backend == "dense_ag_rs", "moe_backend = dense_ag_rs");
        require(dep.routing.alpha_saved_prefill == 1.5 && dep.routing.delta_ep_skew == 2.0 &&
                    dep.routing.hard_eviction_kv_threshold == 0.85,
                "distributed.routing fields parsed accurately");
        require(dep.scheduler.graph_pad_skew_threshold == 0.0 &&
                    dep.scheduler.cross_replica_prefill_budget == 256 &&
                    dep.scheduler.max_prefill_wait_steps == 6 &&
                    !dep.scheduler.allow_cross_replica_hybrid_moe &&
                    dep.scheduler.enable_decode_lookahead &&
                    dep.scheduler.worker_active_spin_polls == 128 &&
                    dep.scheduler.worker_active_poll_us == 20,
                "distributed.scheduler fields parsed accurately");
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw;
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    std::cout << "TOML_ROUTING_AND_SCHEDULER_CONFIG PASS\n";
}

void test_broadcast_direct_auto_arm_and_nonblock_scm() {
    ShmChannelOptions opts;
    opts.ring_capacity_bytes = 256ULL << 10;
    opts.broadcast_slots     = 32;
    opts.max_broadcast_bytes = 4096;
    opts.auto_arm_doorbell   = true;

    constexpr std::size_t kWorkers = 4;
    ShmControlHub hub(kWorkers, opts);
    std::vector<pid_t> pids(kWorkers, -1);

    for (std::size_t i = 0; i < kWorkers; ++i) {
        int pair_sock[2] = {-1, -1};
        require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, pair_sock) == 0,
                "nonblock socketpair for SCM_RIGHTS");
        ShmTransferFds fds = hub.add_worker(static_cast<RankId>(i));

        const pid_t pid = ::fork();
        require(pid >= 0, "fork direct worker failed");
        if (pid == 0) {
            ::close(pair_sock[0]);
            close_shm_transfer_fds(fds);
            try {
                auto recv_fds = recv_shm_transfer_fds(pair_sock[1], 5000);
                ::close(pair_sock[1]);
                auto ch = ShmControlChannel::attach_worker_endpoint(recv_fds);
                ch->set_auto_arm_doorbell(true);
                while (true) {
                    if (auto msg = ch->poll()) {
                        if (msg->kind == wire::Kind::Shutdown) {
                            (void)ch->try_send(wire::Kind::Stopped, msg->epoch, {});
                            break;
                        }
                        if (msg->kind != wire::Kind::Submit || msg->payload.size() < 20) _exit(2);
                        // Echo back full length + last byte so coordinator verifies prefix+suffix!
                        wire::Bytes ack(sizeof(std::uint64_t));
                        const std::uint64_t tag =
                            (static_cast<std::uint64_t>(msg->payload.size()) << 8) |
                            static_cast<std::uint8_t>(msg->payload.back());
                        std::memcpy(ack.data(), &tag, sizeof(tag));
                        while (!ch->try_send(wire::Kind::Event, msg->epoch, ack)) {
                            if (!ch->peer_alive()) _exit(0);
                        }
                        continue;
                    }
                    if (!ch->peer_alive()) break;
                    // Block directly via poll(poll_fd) just like WorkerLoop::ppoll / EventReactor!
                    pollfd pfd{ch->poll_fd(), POLLIN, 0};
                    (void)::poll(&pfd, 1, 50);
                }
                ch->close();
                _exit(0);
            } catch (...) { _exit(5); }
        }
        ::close(pair_sock[1]);
        send_shm_transfer_fds(pair_sock[0], fds, 5000);
        close_shm_transfer_fds(fds);
        ::close(pair_sock[0]);
        pids[i] = pid;
    }

    // 100 rounds of transparent broadcast_message (shared prefix + per-rank suffix) woken solely
    // through hub.poll_fd() + auto_arm_doorbell (zero explicit hub.wait() calls!).
    wire::Bytes prefix(256, std::byte{0xAB});
    std::vector<wire::Bytes> suffixes(kWorkers, wire::Bytes(4));
    std::vector<std::span<const std::byte>> suffix_spans(kWorkers);
    for (std::size_t step = 1; step <= 100; ++step) {
        for (std::size_t i = 0; i < kWorkers; ++i) {
            suffixes[i][3] = static_cast<std::byte>((step + i) & 0xFFU);
            suffix_spans[i] = suffixes[i];
        }
        require(hub.broadcast_message(wire::Kind::Submit, 42, step, prefix, suffix_spans),
                "broadcast_message failed on step " + std::to_string(step));
        std::size_t got = 0;
        const auto deadline = Clock::now() + std::chrono::seconds(3);
        while (got < kWorkers) {
            if (auto msg = hub.poll_any()) {
                require(msg->message.kind == wire::Kind::Event &&
                            msg->message.payload.size() == sizeof(std::uint64_t),
                        "unexpected direct broadcast ack");
                std::uint64_t tag = 0;
                std::memcpy(&tag, msg->message.payload.data(), sizeof(tag));
                const std::uint64_t expected =
                    (static_cast<std::uint64_t>(prefix.size() + 4) << 8) |
                    static_cast<std::uint64_t>((step + msg->peer) & 0xFFU);
                require(tag == expected, "transparent broadcast prefix+suffix mismatch");
                ++got;
                continue;
            }
            require(Clock::now() < deadline, "auto_arm_doorbell poll_fd lost wakeup!");
            pollfd pfd{hub.poll_fd(), POLLIN, 0};
            (void)::poll(&pfd, 1, 200);
        }
    }

    // SIGKILL worker 1 and confirm hub.poll_fd() wakes in < 50ms!
    const auto kill_t0 = Clock::now();
    require(::kill(pids[1], SIGKILL) == 0, "SIGKILL direct worker failed");
    std::vector<RankId> dead;
    while (dead.empty()) {
        pollfd pfd{hub.poll_fd(), POLLIN, 0};
        (void)::poll(&pfd, 1, 20);
        dead = hub.dead_workers();
        require(std::chrono::duration<double, std::milli>(Clock::now() - kill_t0).count() < 200.0,
                "poll_fd SIGKILL wake timed out");
    }
    const double detect_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - kill_t0).count();
    require(detect_ms < 50.0, "auto_arm poll_fd SIGKILL exceeded 50ms: " + std::to_string(detect_ms));
    int st = 0;
    (void)::waitpid(pids[1], &st, 0);
    pids[1] = -1;

    // Cleanly stop remaining workers.
    for (std::size_t i = 0; i < kWorkers; ++i) {
        if (pids[i] > 0) (void)hub.worker_channel(i).try_send(wire::Kind::Shutdown, 42, {});
    }
    for (std::size_t i = 0; i < kWorkers; ++i) {
        if (pids[i] > 0) {
            int wst = 0;
            require(::waitpid(pids[i], &wst, 0) == pids[i] && WIFEXITED(wst) &&
                        WEXITSTATUS(wst) == 0,
                    "direct worker did not exit cleanly");
        }
    }
    require(count_ninfer_dev_shm_entries("ninfer_") == 0, "leaked /dev/shm files");
    std::cout << "BROADCAST_DIRECT_AUTO_ARM_AND_NONBLOCK_SCM PASS (detect_ms=" << detect_ms
              << "ms)\n";
}

void test_execution_group_shm_policy_and_bootstrap_wire(const char* self_exe) {
    // 1. ControlTransportPolicy::Shm with remote node MUST fail fast BEFORE spawning!
    {
        DeploymentOptions dep;
        dep.coordinator_node         = 0;
        dep.control_host             = "127.0.0.1";
        dep.control_port             = 0;
        dep.control_transport_policy = ControlTransportPolicy::Shm;
        dep.parallel                 = {.tp = 1, .ep = 2, .dp = 2, .pp = 1, .adp = 1};
        dep.nodes                    = {{0, {}, self_exe, "/tmp/model.ninfer", {}},
                                        {1, "127.0.0.2", self_exe, "/tmp/model.ninfer", {}}};
        dep.ranks                    = {{0, 0, 0}, {1, 1, 0}};
        auto topo                    = build_cluster_topology(dep);
        bool rejected                = false;
        try {
            ExecutionGroup grp(dep, topo);
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("control_transport = shm") != std::string::npos;
        }
        require(rejected, "ControlTransportPolicy::Shm with remote rank must fail fast");
    }

    // 2. WorkerBootstrap wire round-trip of control_transport_policy & worker wait policy!
    {
        DeploymentNode node{0, {}, self_exe, "/tmp/model.ninfer", {}};
        WorkerBootstrap boot;
        boot.epoch                    = 12345;
        boot.identity.rank            = 0;
        boot.identity.node            = 0;
        boot.identity.device          = 0;
        boot.control                  = {Endpoint::Kind::Unix, "@ninfer-test-unused", 0};
        boot.control_transport_policy = ControlTransportPolicy::Shm;
        boot.worker_active_spin_polls = 128;
        boot.worker_active_poll_us    = 20;
        const std::array<std::string, 1> args{"--verify-bootstrap"};
        WorkerProcess proc(node, boot, true, args, false);
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        std::optional<int> status;
        while (!(status = proc.exit_status()) && Clock::now() < deadline) {
            proc.read_logs({});
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(status.has_value() && *status == 0,
                "WorkerBootstrap wire round-trip verification failed");
    }
    std::cout << "EXECUTION_GROUP_SHM_POLICY_AND_BOOTSTRAP_WIRE PASS\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--verify-bootstrap") {
        try {
            const auto boot = read_worker_bootstrap();
            if (boot.epoch != 12345 || boot.control_transport_policy != ControlTransportPolicy::Shm ||
                boot.worker_active_spin_polls != 128 || boot.worker_active_poll_us != 20)
                return 2;
            return 0;
        } catch (...) { return 3; }
    }
    try {
        test_ring_wraparound_and_broadcast_delta_codec();
        test_named_shm_auto_unlink_zero_leak();
        test_multiprocess_hub_fanout_idle_and_sigkill(8, true);
        test_multiprocess_hub_fanout_idle_and_sigkill(16, true);
        test_toml_routing_and_scheduler_config_parsing();
        test_broadcast_direct_auto_arm_and_nonblock_scm();
        test_execution_group_shm_policy_and_bootstrap_wire(
            std::filesystem::canonical("/proc/self/exe").c_str());
        std::cout << "PASS: Wave C1 ShmControlChannel, 8/16-worker Broadcast+Delta Hub, SIGKILL <50ms, 0-leak /dev/shm, TOML config, ExecutionGroup SHM policy & WorkerBootstrap wire\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
