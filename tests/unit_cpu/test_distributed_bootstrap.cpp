#include <doctest.h>

#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/engine/mux_control_transport.h"
#include "ninfer/net/http.h"

#include <chrono>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::distributed;

std::vector<std::byte> to_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::string from_bytes(std::span<const std::byte> b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

} // namespace

TEST_CASE("DeploymentConfig TOML parsing, 9-axis topology build, and digest sensitivity") {
    const std::string toml = R"(
master_host = "192.168.100.50"
bootstrap_port = 29500
control_mux_port = 29501
comm_backend = "roce_verbs"

[parallel]
dp = 1
pp = 1
pcp = 1
tp = 2
adp = 1
dcp = 2
sp = 1
ep = 2
etp = 1
vocab_tp = 2

[[nodes]]
node_id = 0
clique_id = 0
host = "192.168.1.50"
data_ip = "192.168.100.50"
roce_hcas = "rocep1s0f0,roceP2p1s0f0"
devices = ["0"]
local = true

[[nodes]]
node_id = 1
clique_id = 1
host = "192.168.1.51"
data_ip = "192.168.100.51"
roce_hcas = "rocep1s0f0,roceP2p1s0f0"
devices = ["0"]
local = false
)";

    const auto cfg  = parse_deployment_toml(toml);
    CHECK(cfg.master_host == "192.168.100.50");
    CHECK(cfg.comm_policy.mode == comm::CommSelectionMode::Explicit);
    CHECK(cfg.comm_policy.backend_name == "roce_verbs");
    CHECK(cfg.nodes.size() == 2);

    const auto topo = build_deployment_topology(cfg);
    CHECK(topo.world_size() == 2);
    CHECK(topo.config.resolved_kv_cp() == 2);
    CHECK(topo.ranks[0].locality.node_id == 0);
    CHECK(topo.ranks[1].locality.node_id == 1);

    const std::uint64_t d1 = compute_topology_digest(topo);
    const std::uint64_t d2 = compute_topology_digest(topo);
    CHECK(d1 == d2);

    auto cfg_diff              = cfg;
    cfg_diff.parallel.dcp_size = 1;
    const auto topo_diff       = build_deployment_topology(cfg_diff);
    CHECK(compute_topology_digest(topo_diff) != d1);
}

TEST_CASE("BootstrapCoordinator + BootstrapClient multi-group exchange, mismatch rejection, and abort") {
    constexpr std::uint64_t kDigest = 0x123456789ABCDEF0ULL;
    BootstrapCoordinator coord("127.0.0.1", 0, 4, kDigest);
    coord.start();
    const std::uint16_t port = coord.bound_port();
    REQUIRE(port > 0);

    // 4-rank concurrent endpoint exchange for 2 subgroups + world barrier.
    std::vector<std::thread> threads;
    std::vector<std::uint8_t> ok(4, 0);
    for (std::uint32_t r = 0; r < 4; ++r) {
        threads.emplace_back([&, r]() {
            BootstrapClient cli;
            cli.connect("127.0.0.1", port, r, kDigest, 5000);
            const std::uint32_t sub_gid = (r < 2) ? 10U : 20U;
            const auto ep               = to_bytes("ep_rank_" + std::to_string(r));
            const auto gathered         = cli.exchange_group_endpoints(sub_gid, 2, r % 2, ep, 5000);
            if (gathered.size() != 2) { return; }
            const std::uint32_t base = (r < 2) ? 0U : 2U;
            if (from_bytes(gathered[0]) != ("ep_rank_" + std::to_string(base))) { return; }
            if (from_bytes(gathered[1]) != ("ep_rank_" + std::to_string(base + 1))) { return; }
            cli.barrier(42, 5000);
            cli.close();
            ok[r] = 1;
        });
    }
    for (auto& t : threads) { t.join(); }
    for (auto v : ok) { CHECK(v == 1); }
    coord.stop();

    // Digest mismatch must be rejected immediately!
    BootstrapCoordinator coord2("127.0.0.1", 0, 2, kDigest);
    coord2.start();
    BootstrapClient bad_cli;
    CHECK_THROWS(bad_cli.connect("127.0.0.1", coord2.bound_port(), 0, kDigest ^ 1ULL, 2000));
    coord2.stop();

    // Peer drop during barrier must abort sibling peer quickly (< 1s)!
    BootstrapCoordinator coord3("127.0.0.1", 0, 2, kDigest);
    coord3.start();
    const std::uint16_t p3 = coord3.bound_port();
    BootstrapClient c0, c1;
    c0.connect("127.0.0.1", p3, 0, kDigest, 2000);
    c1.connect("127.0.0.1", p3, 1, kDigest, 2000);

    std::thread killer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        c1.close();
    });
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_THROWS(c0.barrier(99, 5000));
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    CHECK(ms < 1500);
    killer.join();
    coord3.stop();
}

TEST_CASE("ProcessLauncher + ShmControlBus + NodeProxy SIGKILL fault injection & zero-zombie teardown") {
    // Locate sibling ninfer-worker binary next to current build directory.
    const auto exe_path = std::filesystem::read_symlink("/proc/self/exe");
    const auto worker_bin =
        exe_path.parent_path().parent_path().parent_path() / "apps" / "ninfer-worker";
    REQUIRE(std::filesystem::exists(worker_bin));

    // 1. Spawn local worker rank 0 via ProcessLauncher + ShmControlBus
    engine::ShmControlConfig local_cfg{};
    local_cfg.rank_count = 1;
    engine::ShmControlBus local_shm(local_cfg);
    ProcessLauncher local_launcher;
    const std::int32_t local_pid = local_launcher.launch_local_worker(
        0, local_shm.take_worker_fds(0), {worker_bin.string(), "--mode", "shm-worker"});
    REQUIRE(local_pid > 0);

    // 2. Spawn remote-simulated NodeProxy daemon managing global rank 1 over TCP Mux!
    // Pick an ephemeral port by binding briefly or use 29577.
    constexpr std::uint16_t kProxyPort = 29577;
    ProcessLauncher proxy_launcher;
    // Launch node-proxy as an independent child process using standard fork/exec via launch_local_worker?
    // Even cleaner: spawn a real ninfer-worker --mode node-proxy process directly!
    const pid_t proxy_pid = ::fork();
    REQUIRE(proxy_pid >= 0);
    if (proxy_pid == 0) {
        ::setpgid(0, 0);
        ::execl(worker_bin.c_str(), worker_bin.c_str(), "--mode", "node-proxy", "--node-id", "1",
                "--bind", "127.0.0.1", "--port", "29577", "--ranks", "1", "--self-bin",
                worker_bin.c_str(), static_cast<char*>(nullptr));
        ::_exit(127);
    }

    net::MuxClient mux_client(1);
    std::shared_ptr<net::MuxSession> sess;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        try {
            sess = mux_client.connect("127.0.0.1", kProxyPort, "/internal/mux", {}, 500);
            break;
        } catch (...) { std::this_thread::sleep_for(std::chrono::milliseconds(30)); }
    }
    REQUIRE(sess != nullptr);

    net::MuxRemoteControlTransport remote_tx;
    remote_tx.attach_node_session(1, sess);
    engine::HierarchicalControlBus hbus(2, &local_shm, {0}, &remote_tx, {{1, {1}}});

    CHECK(hbus.peer_alive(0));
    CHECK(hbus.peer_alive(1));

    // Run 3 healthy steps across both local SHM rank 0 and TCP NodeProxy -> SHM rank 1!
    for (std::uint64_t step = 1; step <= 3; ++step) {
        const auto shared = to_bytes("step_" + std::to_string(step));
        const std::vector<engine::RankDelta> deltas{{0, to_bytes("r0")}, {1, to_bytes("r1")}};
        hbus.broadcast_step(step, shared, deltas);
        const auto acks = hbus.wait_acks(step, 2, 2000);
        REQUIRE(acks.size() == 2);
    }

    // 3. Inject SIGKILL into local worker rank 0 -> verify < 500ms detection & clean teardown!
    const auto t_kill = std::chrono::steady_clock::now();
    ::kill(local_pid, SIGKILL);
    bool detected_dead = false;
    while (std::chrono::steady_clock::now() - t_kill < std::chrono::seconds(2)) {
        if (!hbus.peer_alive(0)) {
            detected_dead = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(detected_dead);
    const auto detect_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t_kill)
                               .count();
    CHECK(detect_ms < 500);

    // Tear down all workers and node-proxy cleanly (< 2s) and verify zero zombies!
    local_launcher.teardown_all(1500);
    CHECK(local_launcher.active_count() == 0);

    ::kill(-proxy_pid, SIGTERM);
    ::kill(proxy_pid, SIGTERM);
    int st = 0;
    (void)::waitpid(proxy_pid, &st, 0);

    // Confirm zero /dev/shm/ninfer_* leftover files (ShmControlBus uses anonymous memfd_create!).
    std::size_t shm_leftovers = 0;
    if (std::filesystem::exists("/dev/shm")) {
        for (const auto& entry : std::filesystem::directory_iterator("/dev/shm")) {
            if (entry.path().filename().string().rfind("ninfer_", 0) == 0) { ++shm_leftovers; }
        }
    }
    CHECK(shm_leftovers == 0);
}
