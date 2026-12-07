#include "ninfer/engine/control_bus.h"

#include <doctest.h>

#include <csignal>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::engine;

std::vector<std::byte> to_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    if (!s.empty()) std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::size_t count_ninfer_dev_shm_entries() {
    namespace fs = std::filesystem;
    if (!fs::exists("/dev/shm")) return 0;
    std::size_t n = 0;
    for (const auto& entry : fs::directory_iterator("/dev/shm")) {
        const auto name = entry.path().filename().string();
        if (name.find("ninfer") != std::string::npos) ++n;
    }
    return n;
}

TEST_CASE("ShmControlBus 1->8 Broadcast+Delta fanout delivers exact payloads with low latency") {
    constexpr std::uint32_t kRanks = 8;
    ShmControlConfig cfg;
    cfg.rank_count          = kRanks;
    cfg.ring_capacity_bytes = 65536;
    cfg.broadcast_slots     = 64;
    cfg.max_broadcast_bytes = 8192;
    cfg.spin_iters          = 4000;

    ShmControlBus bus(cfg);
    std::atomic<bool> stop{false};
    std::atomic<bool> payload_ok{true};
    std::vector<std::thread> workers;
    workers.reserve(kRanks);

    const std::vector<std::byte> shared_buf(4096, std::byte{0x5A});

    for (std::uint32_t r = 0; r < kRanks; ++r) {
        ShmRankFds fds = bus.take_worker_fds(r);
        workers.emplace_back([fds, r, &stop, &payload_ok, &shared_buf]() mutable {
            ShmControlWorker worker(fds, 4000);
            while (!stop.load(std::memory_order_acquire)) {
                auto msg = worker.wait_broadcast(50);
                if (!msg.has_value()) continue;
                if (msg->shared_payload != shared_buf) payload_ok.store(false);
                const std::string expected_delta =
                    "r" + std::to_string(r) + "_s" + std::to_string(msg->step_seq);
                if (msg->rank_delta != to_bytes(expected_delta)) payload_ok.store(false);
                worker.send_ack(msg->step_seq, 0, to_bytes("ok"));
            }
        });
    }

    // Warmup 20 steps.
    for (std::uint64_t seq = 1; seq <= 20; ++seq) {
        std::vector<RankDelta> deltas;
        deltas.reserve(kRanks);
        for (std::uint32_t r = 0; r < kRanks; ++r) {
            deltas.push_back(
                RankDelta{r, to_bytes("r" + std::to_string(r) + "_s" + std::to_string(seq))});
        }
        bus.broadcast_step(seq, shared_buf, deltas);
        const auto acks = bus.wait_acks(seq, kRanks, 2000);
        REQUIRE(acks.size() == kRanks);
    }

    // Measure 200 steady-state 1->8 fanout + 8->1 ACK round-trips.
    constexpr std::uint64_t kMeasureSteps = 200;
    const auto t0                         = std::chrono::steady_clock::now();
    for (std::uint64_t i = 1; i <= kMeasureSteps; ++i) {
        const std::uint64_t seq = 20 + i;
        std::vector<RankDelta> deltas;
        deltas.reserve(kRanks);
        for (std::uint32_t r = 0; r < kRanks; ++r) {
            deltas.push_back(
                RankDelta{r, to_bytes("r" + std::to_string(r) + "_s" + std::to_string(seq))});
        }
        bus.broadcast_step(seq, shared_buf, deltas);
        const auto acks = bus.wait_acks(seq, kRanks, 2000);
        REQUIRE(acks.size() == kRanks);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_roundtrip =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kMeasureSteps;
    MESSAGE("ShmControlBus 1->8 Broadcast+Delta+ACK RTT = " << us_per_roundtrip << " us");

    stop.store(true, std::memory_order_release);
    for (auto& th : workers) th.join();

    CHECK(payload_ok.load());
    // 1->8 round-trip (2x one-way fanout) well under 100 us in Release (generous bound under ASan).
#ifdef NDEBUG
    CHECK(us_per_roundtrip < 100.0);
#else
    CHECK(us_per_roundtrip < 2000.0);
#endif
}

TEST_CASE("ShmControlWorker wait_broadcast_with_fds wakes immediately on external eventfd") {
    ShmControlConfig cfg;
    cfg.rank_count = 1;
    cfg.spin_iters = 0; // Go straight to ppoll!
    ShmControlBus bus(cfg);
    ShmControlWorker worker(bus.take_worker_fds(0), 0);

    const int ext_efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    REQUIRE(ext_efd >= 0);

    std::thread trigger([ext_efd]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const std::uint64_t one = 1;
        const ssize_t rc        = ::write(ext_efd, &one, sizeof(one));
        (void)rc;
    });

    const auto t0  = std::chrono::steady_clock::now();
    const auto msg = worker.wait_broadcast_with_fds(std::chrono::milliseconds(500),
                                                    std::span<const int>(&ext_efd, 1));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();

    trigger.join();
    ::close(ext_efd);

    CHECK_FALSE(msg.has_value());
    CHECK(elapsed_ms < 250);
}

TEST_CASE(
    "ShmControlBus SCM_RIGHTS across fork() detects SIGKILL cleanly with zero /dev/shm leak") {
    const std::size_t shm_before = count_ninfer_dev_shm_entries();

    ShmControlConfig cfg;
    cfg.rank_count          = 1;
    cfg.ring_capacity_bytes = 32768;
    cfg.broadcast_slots     = 16;
    cfg.max_broadcast_bytes = 4096;
    ShmControlBus bus(cfg);

    int uds[2]{-1, -1};
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, uds) == 0);

    const pid_t pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        ::close(uds[0]);
        try {
            ShmRankFds fds = recv_shm_rank_fds(uds[1], 5000);
            ::close(uds[1]);
            ShmControlWorker worker(fds, 200);
            for (;;) {
                auto msg = worker.wait_broadcast(500);
                if (!msg.has_value()) {
                    if (!worker.leader_alive()) _exit(0);
                    continue;
                }
                worker.send_ack(msg->step_seq, 7, msg->rank_delta);
            }
        } catch (...) { _exit(2); }
    }

    ::close(uds[1]);
    ShmRankFds wfds = bus.take_worker_fds(0);
    send_shm_rank_fds(uds[0], wfds, 5000);
    close_shm_rank_fds(
        wfds); // Parent must close its copy of worker_liveness_fd so SIGKILL fires HUP!
    ::close(uds[0]);

    CHECK(bus.peer_alive(0));
    for (std::uint64_t seq = 1; seq <= 5; ++seq) {
        const auto shared = to_bytes("shared_payload_" + std::to_string(seq));
        const auto delta  = to_bytes("delta_" + std::to_string(seq));
        const RankDelta rd{0, delta};
        bus.broadcast_step(seq, shared, std::span(&rd, 1));
        const auto acks = bus.wait_acks(seq, 1, 2000);
        REQUIRE(acks.size() == 1);
        CHECK(acks[0].status == 7);
        CHECK(acks[0].payload == delta);
    }

    // SIGKILL child and verify millisecond-scale peer_alive() == false!
    REQUIRE(::kill(pid, SIGKILL) == 0);
    int status = 0;
    REQUIRE(::waitpid(pid, &status, 0) == pid);

    const auto t0 = std::chrono::steady_clock::now();
    bool dead     = false;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(100)) {
        if (!bus.peer_alive(0)) {
            dead = true;
            break;
        }
        std::this_thread::yield();
    }
    CHECK(dead);
    CHECK(count_ninfer_dev_shm_entries() == shm_before);
}

TEST_CASE("Two-tier HierarchicalControlBus fans out once per remote node via NodeProxy and "
          "propagates node death") {
    // 12 global ranks across 3 nodes (4 ranks per node):
    // Node 0: local ranks 0..3
    // Node 1: remote ranks 4..7 via NodeProxy + ShmControlBus
    // Node 2: remote ranks 8..11 via NodeProxy + ShmControlBus
    ShmControlConfig node_cfg;
    node_cfg.rank_count = 4;

    ShmControlBus shm0(node_cfg);
    ShmControlBus shm1(node_cfg);
    ShmControlBus shm2(node_cfg);

    NodeProxy proxy1(1, {4, 5, 6, 7}, shm1);
    NodeProxy proxy2(2, {8, 9, 10, 11}, shm2);

    LoopbackRemoteTransport transport;
    transport.attach_proxy(&proxy1);
    transport.attach_proxy(&proxy2);

    HierarchicalControlBus bus(12, &shm0, {0, 1, 2, 3}, &transport,
                               {{1, {4, 5, 6, 7}}, {2, {8, 9, 10, 11}}});

    std::vector<ShmControlWorker> workers;
    workers.reserve(12);
    for (std::uint32_t i = 0; i < 4; ++i) workers.emplace_back(shm0.take_worker_fds(i), 0);
    for (std::uint32_t i = 0; i < 4; ++i) workers.emplace_back(shm1.take_worker_fds(i), 0);
    for (std::uint32_t i = 0; i < 4; ++i) workers.emplace_back(shm2.take_worker_fds(i), 0);

    const auto shared = to_bytes("two_tier_shared_step_payload");
    std::vector<RankDelta> deltas;
    for (std::uint32_t r = 0; r < 12; ++r) {
        deltas.push_back(RankDelta{r, to_bytes("rank_" + std::to_string(r))});
    }

    bus.broadcast_step(1, shared, deltas);

    // Exactly 1 cross-node send per remote node (NOT 4 per rank!).
    CHECK(transport.node_sends(1) == 1);
    CHECK(transport.node_sends(2) == 1);

    for (std::uint32_t r = 0; r < 12; ++r) {
        const auto msg = workers[r].poll_broadcast();
        REQUIRE(msg.has_value());
        CHECK(msg->step_seq == 1);
        CHECK(msg->shared_payload == shared);
        CHECK(msg->rank_delta == to_bytes("rank_" + std::to_string(r)));
        workers[r].send_ack(1, 0, msg->rank_delta);
    }

    const auto acks = bus.wait_acks(1, 12, 1000);
    REQUIRE(acks.size() == 12);
    std::vector<std::uint32_t> seen_ranks;
    for (const auto& a : acks) seen_ranks.push_back(a.rank);
    std::ranges::sort(seen_ranks);
    CHECK(seen_ranks == std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});

    // Simulate Node 2 failure -> ranks 8..11 report dead while 0..7 remain alive.
    for (std::uint32_t r = 0; r < 12; ++r) CHECK(bus.peer_alive(r));
    transport.mark_node_dead(2);
    for (std::uint32_t r = 0; r < 8; ++r) CHECK(bus.peer_alive(r));
    for (std::uint32_t r = 8; r < 12; ++r) CHECK_FALSE(bus.peer_alive(r));
}

} // namespace
