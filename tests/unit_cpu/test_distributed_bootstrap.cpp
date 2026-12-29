#include <doctest.h>

#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/net/http.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#ifdef __linux__
#    include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <utility>
#include <stdexcept>
#include <string>
#include <string_view>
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

TEST_CASE("DeploymentConfig TOML parsing, 8-axis topology build, and digest sensitivity") {
    const std::string toml = R"(
master_host = "198.51.100.50"
bootstrap_port = 29500
control_mux_port = 29501
comm_backend = "roce_verbs"

[parallel]
dp = 1
pp = 1
pcp = 1
tp = 2
dcp = 2
sp = 1
ep = 2
etp = 1
vocab_tp = 2

[[nodes]]
node_id = 0
clique_id = 0
host = "192.168.1.50"
data_ip = "198.51.100.50"
rdma_hcas = "rocep1s0f0,roceP2p1s0f0"
devices = ["0"]
local = true

[[nodes]]
node_id = 1
clique_id = 1
host = "192.168.1.51"
data_ip = "198.51.100.51"
rdma_hcas = "rocep1s0f0,roceP2p1s0f0"
devices = ["0"]
local = false
)";

    const auto cfg  = parse_deployment_toml(toml);
    CHECK(cfg.master_host == "198.51.100.50");
    CHECK(cfg.comm_policy.mode == comm::CommSelectionMode::Explicit);
    CHECK(cfg.comm_policy.backend_name == "roce_verbs");
    REQUIRE(cfg.nodes.size() == 2);
    auto node = cfg.nodes[1];
    const auto csv = node.effective_env();
    const std::pair<std::string, std::string> expected{"NINFER_RDMA_HCAS", "rocep1s0f0,roceP2p1s0f0"};
    CHECK(std::find(csv.begin(), csv.end(), expected) != csv.end());
    node.env.emplace_back("NINFER_RDMA_HCAS", "override");
    const auto overridden = node.effective_env();
    CHECK(std::find(overridden.begin(), overridden.end(), expected) == overridden.end());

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

#ifdef __linux__
TEST_CASE("ProcessLauncher kills local workers and SSH clients when the launcher dies") {
    bool remote = false;
    SUBCASE("local worker") {}
    SUBCASE("remote connection") { remote = true; }
    const auto bin =
        std::filesystem::temp_directory_path() / ("ninfer-test-ssh-" + std::to_string(::getpid()));

    struct RemoveBin {
        std::filesystem::path path;

        ~RemoveBin() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    REQUIRE(std::filesystem::create_directory(bin));
    RemoveBin cleanup{bin};
    // A stopped stand-in lets us observe the SSH exec path without a remote host.
    std::ofstream(bin / "ssh") << "#!/bin/sh\nkill -STOP $$\n";
    std::filesystem::permissions(bin / "ssh", std::filesystem::perms::owner_all);
    // Adopt the orphan so we can observe the actual terminating signal and reap it.
    int old_subreaper = 0;
    REQUIRE(::prctl(PR_GET_CHILD_SUBREAPER, &old_subreaper) == 0);
    REQUIRE(::prctl(PR_SET_CHILD_SUBREAPER, 1) == 0);

    struct Restore {
        int previous;

        ~Restore() { ::prctl(PR_SET_CHILD_SUBREAPER, previous); }
    } restore{old_subreaper};

    int channel[2];
    REQUIRE(::pipe(channel) == 0);
    const pid_t parent = ::fork();
    if (parent == 0) {
        ::close(channel[0]);
        engine::ShmControlConfig cfg{};
        cfg.rank_count = 1;
        engine::ShmControlBus bus(cfg);
        ProcessLauncher launcher;
        if (remote && ::setenv("PATH", bin.c_str(), 1) != 0) ::_exit(1);
        const pid_t worker = remote
                                 ? launcher.launch_remote_ssh(NodeLaunchSpec{}, "unused")
                                 : launcher.launch_local_worker(0, bus.take_worker_fds(0),
                                                                {"/bin/sh", "-c", "kill -STOP $$"});
        int st             = 0;
        if (::waitpid(worker, &st, WUNTRACED) != worker || !WIFSTOPPED(st)) ::_exit(1);
        if (::write(channel[1], &worker, sizeof(worker)) != sizeof(worker)) ::_exit(1);
        ::kill(::getpid(), SIGKILL);
        ::_exit(1);
    }
    REQUIRE(parent > 0);
    ::close(channel[1]);
    pid_t worker = 0;
    const auto n = ::read(channel[0], &worker, sizeof(worker));
    ::close(channel[0]);
    int st = 0;
    REQUIRE(::waitpid(parent, &st, 0) == parent);
    REQUIRE(n == sizeof(worker));
    REQUIRE(worker > 0);
    CHECK(WIFSIGNALED(st));
    CHECK(WTERMSIG(st) == SIGKILL);
    pid_t reaped = 0;
    for (int i = 0; i < 200 && reaped == 0; ++i) {
        reaped = ::waitpid(worker, &st, WNOHANG);
        if (!reaped) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!reaped) {
        ::kill(worker, SIGKILL);
        (void)::waitpid(worker, &st, 0);
    }
    REQUIRE(reaped == worker);
    REQUIRE(WIFSIGNALED(st));
    CHECK(WTERMSIG(st) == SIGKILL);
}
#endif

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
        0, local_shm.take_worker_fds(0), {worker_bin.string(), "--mode", "shm-echo"});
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
                worker_bin.c_str(), "--echo-test", static_cast<char*>(nullptr));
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

    distributed::MuxRemoteControlTransport remote_tx;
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

TEST_CASE("Vocab groups receive peer prompt and grammar shards at submission and decision time") {
    struct Backend final : model::ExecutionBackend {
        std::promise<void> ready;
        std::vector<model::CollectiveEnvelope> envelopes;
        std::promise<model::DecisionBatch> decision;
        void on_refit_weights(std::uint64_t) override { ready.set_value(); }
        void submit_envelope(const model::CollectiveEnvelope& env) override {
            envelopes.push_back(env);
        }
        void submit_decisions(const model::DecisionBatch& batch) override {
            decision.set_value(batch);
        }
        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override { return {}; }
    };
    struct Geometry {
        std::uint32_t dp, tp, vtp;
    };
    for (const auto [dp, tp, vtp] : {Geometry{4, 2, 8}, Geometry{8, 1, 8}, Geometry{8, 1, 4}}) {
        CAPTURE(dp);
        CAPTURE(tp);
        CAPTURE(vtp);
        model::ParallelConfig pc;
        pc.dp_size       = dp;
        pc.tp_size       = tp;
        pc.vocab_tp_size = vtp;
        const auto topo = model::build_topology(pc);
        std::vector<Backend> ranks(topo.world_size());
        const std::vector<std::uint32_t> remote{1, 2, 3, 4, 5, 6, 7};
        engine::ShmControlConfig sc;
        sc.rank_count = remote.size();
        engine::ShmControlBus shm(sc);
        engine::HierarchicalControlBus bus(topo.world_size(), &shm, remote, nullptr, {});
        std::atomic<bool> stop{false};
        std::vector<std::jthread> workers;
        for (auto r : remote) {
            workers.emplace_back([&, r, fds = shm.take_worker_fds(r - 1)](std::stop_token token) {
                std::stop_callback finish(token, [&] { stop = true; });
                model::ModelRuntimeDescriptor desc;
                desc.topology              = topo;
                desc.rank                  = r;
                desc.local_mask_word_begin = topo.rank(r).vocab_tp.rank * 2;
                desc.local_mask_word_count = 2;
                engine::ShmControlWorker worker(fds);
                (void)run_rank_worker_loop(worker, ranks[r], stop, &desc);
            });
        }
        DistributedExecutionDriver driver(topo, ranks[0], bus, remote);
        // A control round trip ensures every worker has announced its shard before submission.
        driver.on_refit_weights(1);
        for (auto r : remote) {
            REQUIRE(ranks[r].ready.get_future().wait_for(std::chrono::seconds(2)) ==
                    std::future_status::ready);
        }
        CHECK(driver.poll_decisions(0).empty());

        model::CollectiveEnvelope env;
        env.step_id = 1;
        for (unsigned replica = 0; replica < dp; ++replica) {
            auto& cmd      = env.replica_commands.emplace_back();
            cmd.step_id    = env.step_id;
            cmd.replica_id = replica;
            cmd.mode       = model::StepMode::Prefill;
            auto& row      = cmd.work.emplace_back();
            row.reset_penalties             = true;
            row.sampling.repetition_penalty = 1.1F;
            for (unsigned i = 0; i < vtp * 2; ++i)
                row.prompt_bitmap.push_back(100 * replica + i);
        }
        driver.submit_envelope(env);
        env.step_id = 2;
        for (auto& cmd : env.replica_commands) {
            cmd.step_id = env.step_id;
            cmd.mode = model::StepMode::SpeculativeVerify;
            cmd.verify_width = 4;
            auto& row = cmd.work.front();
            row.has_grammar_mask = true;
            row.draft_budget = 1;
            for (unsigned i = 0; i < vtp * 4; ++i)
                row.grammar_mask.push_back(1000 + 100 * cmd.replica_id + i);
        }
        driver.submit_envelope(env);
        model::DecisionBatch batch;
        batch.step_id = env.step_id;
        batch.replica_id = 0;
        auto& input = batch.inputs.emplace_back();
        input.approved_drafts = {3};
        input.mask_active = true;
        input.grammar_mask = env.replica_commands.front().work.front().grammar_mask;
        driver.submit_decisions(batch);

        for (auto r : remote) {
            CAPTURE(r);
            auto decision = ranks[r].decision.get_future();
            REQUIRE(decision.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
            const auto offset = topo.rank(r).vocab_tp.rank * 2;
            const auto grammar = [&](unsigned replica) {
                const auto start = 1000 + 100 * replica + offset;
                return std::vector<std::uint32_t>{start, start + 1, start + 2 * vtp,
                                                  start + 2 * vtp + 1};
            };
            const auto& received = ranks[r].envelopes;
            REQUIRE(received.size() == 2);
            for (const auto& packet : received) {
                REQUIRE(packet.replica_commands.size() == dp);
                for (const auto& cmd : packet.replica_commands) {
                    const auto replica = cmd.replica_id;
                    REQUIRE(cmd.work.size() == 1);
                    const auto& row = cmd.work.front();
                    if (r / vtp != (replica * tp) / vtp) {
                        CHECK(row.prompt_bitmap.empty());
                        CHECK(row.grammar_mask.empty());
                        continue;
                    }
                    CHECK(row.prompt_bitmap_word_begin == offset);
                    CHECK(row.prompt_bitmap == std::vector<std::uint32_t>{
                        100 * replica + offset, 100 * replica + offset + 1});
                    if (packet.step_id == 1) {
                        CHECK(row.grammar_mask.empty());
                    } else {
                        CHECK(row.grammar_mask_word_begin == offset);
                        CHECK(row.grammar_mask == grammar(replica));
                    }
                }
            }
            auto answer = decision.get();
            REQUIRE(answer.inputs.size() == 1);
            if (r < vtp) {
                CHECK(answer.inputs[0].grammar_mask_word_begin == offset);
                CHECK(answer.inputs[0].grammar_mask == grammar(0));
            } else {
                CHECK(answer.inputs[0].grammar_mask.empty());
            }
        }
    }
}

TEST_CASE("Distributed CP workers apply their own state bindings and arena ranges") {
    struct Backend final : model::ExecutionBackend {
        std::promise<model::StepCommand> command;
        std::promise<std::vector<context::TransferCopy>> copied;
        std::vector<std::uint64_t> completed;
        void submit_envelope(const model::CollectiveEnvelope& env) override {
            command.set_value(env.replica_commands.front());
        }
        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override { return {}; }
        bool submit_arena_transfer(std::uint64_t id, std::span<const context::TransferCopy> copies,
                                   std::uint32_t) override {
            copied.set_value({copies.begin(), copies.end()});
            completed.push_back(id);
            return true;
        }
        std::vector<std::uint64_t> poll_arena_transfers() override {
            return std::exchange(completed, {});
        }
    };
    Backend primary, secondary;
    auto command = secondary.command.get_future();
    auto local_copy = primary.copied.get_future();
    auto remote_copy = secondary.copied.get_future();
    model::ParallelConfig pc;
    pc.pcp_size = 2;
    model::ModelRuntimeDescriptor desc;
    desc.topology = model::build_topology(pc);
    desc.rank = 1;
    engine::ShmControlBus shm(engine::ShmControlConfig{});
    engine::HierarchicalControlBus bus(2, &shm, {1}, nullptr, {});
    auto fds = shm.take_worker_fds(0);
    std::atomic<bool> stop{false};
    std::jthread worker([&](std::stop_token token) {
        std::stop_callback finished(token, [&] { stop = true; });
        engine::ShmControlWorker rank(fds);
        (void)run_rank_worker_loop(rank, secondary, stop, &desc);
    });
    DistributedExecutionDriver driver(desc.topology, primary, bus, {1});
    model::CollectiveEnvelope env;
    env.step_id = 22;
    auto& cmd = env.replica_commands.emplace_back();
    cmd.step_id = 22;
    cmd.mode = model::StepMode::SpeculativeVerify;
    auto& work = cmd.work.emplace_back();
    work.seq_id = 5;
    work.src_state_offset = 1024;
    work.dst_state_offset = 2048;
    cmd.spec_capture_targets.push_back({0, 1, 1024, 2048, 4096, 1});
    cmd.cp_context_patches.resize(2);
    cmd.cp_context_patches[1].state_bindings = {{7, 3, 8192, 12288}, {7, 3, 8192, 16384}};
    driver.submit_envelope(env);
    REQUIRE(command.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    auto local = command.get();
    REQUIRE(local.work.size() == 1);
    CHECK(local.work[0].src_state_offset == 8192);
    CHECK(local.work[0].dst_state_offset == 12288);
    CHECK(local.work[0].table_row == 3);
    REQUIRE(local.spec_capture_targets.size() == 1);
    CHECK(local.spec_capture_targets[0].src_state_offset == 8192);
    CHECK(local.spec_capture_targets[0].live_state_offset == 12288);
    CHECK(local.spec_capture_targets[0].dst_state_offset == 16384);

    std::vector<context::TransferCopy> copies{
        {context::StorageTier::Host, context::StorageTier::Device, 0, 4096, 16384, 256},
        {context::StorageTier::Host, context::StorageTier::Device, 0, 8192, 32768, 512}};
    const std::uint32_t ends[] = {1, 2};
    REQUIRE(driver.submit_arena_shards(44, copies, ends, 0));
    REQUIRE(remote_copy.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    CHECK(local_copy.get() == std::vector<context::TransferCopy>{copies[0]});
    CHECK(remote_copy.get() == std::vector<context::TransferCopy>{copies[1]});
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::vector<engine::ArenaTransferResult> done;
    while (done.empty() && std::chrono::steady_clock::now() < deadline)
        done = driver.poll_arena_transfer_results();
    REQUIRE(done.size() == 1);
    CHECK(done.front().transfer_id == 44);
    CHECK(done.front().ok);
    CHECK(done.front().remote_retired);
}

TEST_CASE("DistributedExecutionDriver two-tier control plane: split outcomes, remote decisions, and failure") {
    // PP2 topology: Rank 0 (stage 0, local in-process) + Rank 1 (stage 1, token authority over remote NodeProxy -> SHM!)
    model::ParallelConfig pcfg{};
    pcfg.pp_size      = 2;
    pcfg.stage_layers = {{0, 16}, {16, 32}};
    const auto topo   = model::build_topology(pcfg);
    REQUIRE(topo.world_size() == 2U);

    // Local Rank 0 stub backend: retires immediately with no tokens (not last PP stage).
    class StubRankBackend final : public model::ExecutionBackend {
    public:
        explicit StubRankBackend(bool is_authority) : is_authority_(is_authority) {}

        void submit_envelope(const model::CollectiveEnvelope& env) override {
            if (is_authority_) {
                model::DecisionNeeded dn{};
                dn.step_id     = env.step_id;
                dn.flight_slot = env.flight_slot;
                dn.replica_id  = 0;
                dn.stage       = model::DecisionStage::HeadSampling;
                dn.requests.push_back({101U, 1U, {7, 8}});
                decisions_.push_back(std::move(dn));
                pending_env_.push_back(env);
            } else {
                model::StepOutcome o{};
                o.step_id                        = env.step_id;
                o.flight_slot                    = env.flight_slot;
                o.replica_id                     = 0;
                o.tokens_ready                   = false;
                o.device_retired                 = true;
                o.completed_epochs.compute_epoch = env.step_id;
                outcomes_.push_back(std::move(o));
            }
        }

        std::vector<model::DecisionNeeded> poll_decisions(std::uint64_t) override {
            auto out = std::move(decisions_);
            decisions_.clear();
            return out;
        }

        void submit_decisions(const model::DecisionBatch& batch) override {
            received_decisions.push_back(batch);
            if (!is_authority_ || pending_env_.empty()) { return; }
            const auto env = pending_env_.front();
            pending_env_.erase(pending_env_.begin());
            // Emit split outcomes: tokens_ready first, then device_retired!
            model::StepOutcome tok{};
            tok.step_id        = env.step_id;
            tok.flight_slot    = env.flight_slot;
            tok.replica_id     = 0;
            tok.tokens_ready   = true;
            tok.device_retired = false;
            model::SequenceStepOutput so{};
            so.request_id = 101U;
            so.seq_id     = 1U;
            so.generated_tokens.push_back(42);
            tok.outputs.push_back(std::move(so));
            outcomes_.push_back(std::move(tok));

            model::StepOutcome ret{};
            ret.step_id                        = env.step_id;
            ret.flight_slot                    = env.flight_slot;
            ret.replica_id                     = 0;
            ret.tokens_ready                   = false;
            ret.device_retired                 = true;
            ret.completed_epochs.compute_epoch = env.step_id;
            outcomes_.push_back(std::move(ret));
        }

        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override {
            auto out = std::move(outcomes_);
            outcomes_.clear();
            return out;
        }

        void on_refit_weights(std::uint64_t ep) override { last_refit_epoch = ep; }
        void on_release_sequence(std::uint32_t, context::SequenceId sid) override {
            last_released_seq = sid;
        }

        bool submit_arena_transfer(std::uint64_t transfer_id,
                                   std::span<const context::TransferCopy> copies,
                                   std::uint32_t) override {
            std::lock_guard lk(tx_mu);
            last_transfer_copies = copies.size();
            pending_transfers.push_back(transfer_id);
            return true;
        }

        std::vector<std::uint64_t> poll_arena_transfers() override {
            std::lock_guard lk(tx_mu);
            std::vector<std::uint64_t> out;
            if (!hold_transfers) { out.swap(pending_transfers); }
            return out;
        }

        std::atomic<model::InboundDrainStatus> inbound{model::InboundDrainStatus::Drained};
        model::InboundDrainStatus pd_disconnect_inbound(std::uint64_t, std::uint64_t) override {
            return inbound.load();
        }
        bool submit_pd_transfer(std::uint64_t, std::span<const model::PdRankTransferJob>) override {
            return true; // Hold pending until peer death.
        }

        std::mutex tx_mu;
        bool hold_transfers = false;
        std::size_t last_transfer_copies = 0;
        std::vector<std::uint64_t> pending_transfers;
        std::uint64_t last_refit_epoch = 0;
        context::SequenceId last_released_seq = 0;
        std::vector<model::DecisionBatch> received_decisions;

    private:
        bool is_authority_ = false;
        std::vector<model::CollectiveEnvelope> pending_env_;
        std::vector<model::DecisionNeeded> decisions_;
        std::vector<model::StepOutcome> outcomes_;
    };

    // Wire two-tier control plane: Leader -> MuxSession -> NodeProxy -> ShmControlBus -> rank-worker thread
    engine::ShmControlConfig scfg{};
    scfg.rank_count = 1;
    engine::ShmControlBus remote_shm(scfg);
    auto rank1_fds = remote_shm.take_worker_fds(0);

    engine::NodeProxy proxy(1, {1}, remote_shm);
    net::HttpServerConfig hcfg{};
    hcfg.bind_host  = "127.0.0.1";
    hcfg.port       = 0;
    hcfg.io_threads = 1;
    std::shared_ptr<net::MuxSession> srv_sess;
    net::HttpServer srv(
        hcfg,
        [](net::HttpRequest, std::shared_ptr<net::ResponseStream> s) {
            s->send_response(net::HttpResponse{404, "text/plain", {}, "nope"});
        },
        [&](std::shared_ptr<net::MuxSession> s) {
            distributed::MuxRemoteControlTransport::bind_proxy_session(proxy, s);
            srv_sess = std::move(s);
        });
    srv.start();

    StubRankBackend rank1_backend(true);
    std::atomic<bool> stop_worker{false};
    std::thread worker_thr([&]() {
        engine::ShmControlWorker w(rank1_fds);
        (void)run_rank_worker_loop(w, rank1_backend, stop_worker);
    });

    net::MuxClient mux_client(1);
    auto cli_sess = mux_client.connect("127.0.0.1", srv.port(), "/internal/mux", {}, 2000);
    distributed::MuxRemoteControlTransport remote_tx;
    remote_tx.attach_node_session(1, cli_sess);
    engine::HierarchicalControlBus hbus(2, nullptr, {}, &remote_tx, {{1, {1}}});

    StubRankBackend rank0_backend(false);
    DistributedExecutionDriver driver(topo, rank0_backend, hbus, {1});

    // Submit 1 step -> expect remote DecisionNeeded -> reply DecisionBatch -> expect split tokens_ready + merged device_retired!
    model::CollectiveEnvelope env{};
    env.step_id     = 1;
    env.flight_slot = 0;
    model::StepCommand cmd{};
    cmd.step_id    = 1;
    cmd.replica_id = 0;
    cmd.mode       = model::StepMode::Decode;
    env.replica_commands.push_back(std::move(cmd));
    driver.submit_envelope(env);

    std::vector<model::DecisionNeeded> got_dn;
    const auto dl1 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (got_dn.empty() && std::chrono::steady_clock::now() < dl1) {
        got_dn = driver.poll_decisions(100);
        if (got_dn.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(got_dn.size() == 1U);
    CHECK(got_dn[0].step_id == 1U);
    CHECK(got_dn[0].stage == model::DecisionStage::HeadSampling);

    model::DecisionBatch db{};
    db.step_id = 1;
    db.stage   = model::DecisionStage::HeadSampling;
    db.inputs.push_back({101U, 1U, true, false, false, {7}, 0U, {0xFFFFFFFFU}});
    driver.submit_decisions(db);

    bool saw_tokens  = false;
    bool saw_retired = false;
    const auto dl2   = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!(saw_tokens && saw_retired) && std::chrono::steady_clock::now() < dl2) {
        for (const auto& o : driver.poll_outcomes(200)) {
            REQUIRE(o.ok());
            if (o.tokens_ready) {
                saw_tokens = true;
                REQUIRE(o.outputs.size() == 1U);
                CHECK(o.outputs[0].generated_tokens[0] == 42);
            }
            if (o.device_retired) { saw_retired = true; }
        }
        if (!(saw_tokens && saw_retired)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    CHECK(saw_tokens);
    CHECK(saw_retired);

    // Symmetric multi-rank ArenaTransfer: Rank 0 MUST wait until Rank 1 completes DMA!
    {
        std::lock_guard lk(rank1_backend.tx_mu);
        rank1_backend.hold_transfers = true;
    }
    const context::TransferCopy tx_copy{context::StorageTier::Device, context::StorageTier::Host,
                                        0U, 0ULL, 0ULL, 4096U};
    REQUIRE(driver.submit_arena_transfer(555U, std::span(&tx_copy, 1), 0U));
    CHECK(driver.poll_arena_transfers().empty()); // Rank 0 done, Rank 1 still holding!
    {
        std::lock_guard lk(rank1_backend.tx_mu);
        rank1_backend.hold_transfers = false;
    }
    bool saw_tx_done = false;
    const auto dl_tx = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!saw_tx_done && std::chrono::steady_clock::now() < dl_tx) {
        for (std::uint64_t tid : driver.poll_arena_transfers()) {
            if (tid == 555U) saw_tx_done = true;
        }
        if (!saw_tx_done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(saw_tx_done);
    CHECK(rank1_backend.last_transfer_copies == 1U);

    // A local success must not hide a worker that still has inbound readers.
    using Drain = model::InboundDrainStatus;
    rank1_backend.inbound = Drain::Pending;
    CHECK(driver.pd_disconnect_inbound(7, 1) == Drain::Pending);
    rank1_backend.inbound = Drain::Drained;
    CHECK(driver.pd_disconnect_inbound(7, 1) == Drain::Drained);
    rank0_backend.inbound = Drain::Pending;
    CHECK(driver.pd_disconnect_inbound(7, 1) == Drain::Pending);
    rank0_backend.inbound = Drain::Drained;

    // A live but silent rank times out, leaving the reader quarantined.
    {
        engine::ShmControlBus silent(scfg);
        auto fds = silent.take_worker_fds(0);
        engine::ShmControlWorker idle(fds);
        engine::HierarchicalControlBus bus(2, &silent, {1}, nullptr, {});
        DistributedExecutionDriver waiting(topo, rank0_backend, bus, {1});
        const auto begin = std::chrono::steady_clock::now();
        CHECK(waiting.pd_disconnect_inbound(7, 1) == Drain::Pending);
        CHECK(std::chrono::steady_clock::now() - begin < std::chrono::seconds(2));
    }

    // Control broadcast forwarding
    driver.on_refit_weights(77U);
    driver.on_release_sequence(0U, 999U);
    const auto dl3 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((rank1_backend.last_refit_epoch != 77U || rank1_backend.last_released_seq != 999U) &&
           std::chrono::steady_clock::now() < dl3) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(rank1_backend.last_refit_epoch == 77U);
    CHECK(rank1_backend.last_released_seq == 999U);

    {
        std::lock_guard lk(rank1_backend.tx_mu);
        rank1_backend.hold_transfers = true;
    }
    const model::PdRankTransferJob pull{1U, {17, 1, 0}, context::StorageTier::Device,
                                        {{0, 0, 4096}}};
    for (std::uint64_t id : {701U, 702U}) {
        REQUIRE(driver.submit_pd_transfer(id, std::span(&pull, 1)));
        REQUIRE(driver.submit_arena_transfer(id, std::span(&tx_copy, 1), 0U));
    }
    CHECK(driver.poll_pd_transfers().empty());
    CHECK(driver.poll_arena_transfers().empty());

    // Failure propagation: kill remote worker -> Leader surfaces error outcome < 500ms!
    const auto t_fail = std::chrono::steady_clock::now();
    stop_worker.store(true, std::memory_order_release);
    worker_thr.join();

    bool saw_err   = false;
    const auto dl4 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!saw_err && std::chrono::steady_clock::now() < dl4) {
        for (const auto& o : driver.poll_outcomes(300)) {
            if (!o.ok()) { saw_err = true; }
        }
        if (!saw_err) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(saw_err);
    const auto fail_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t_fail)
                             .count();
    CHECK(fail_ms < 500);
    auto pulls = driver.poll_pd_transfers();
    auto arenas = driver.poll_arena_transfer_results();
    REQUIRE(pulls.size() == 2);
    REQUIRE(arenas.size() == 2);
    for (std::uint64_t id : {701U, 702U}) {
        auto p = std::ranges::find(pulls, id, &model::PdTransferResult::transfer_id);
        auto a = std::ranges::find(arenas, id, &engine::ArenaTransferResult::transfer_id);
        REQUIRE(p != pulls.end());
        REQUIRE(a != arenas.end());
        CHECK_FALSE(p->ok);
        CHECK_FALSE(p->remote_retired);
        CHECK_FALSE(a->ok);
        CHECK_FALSE(a->remote_retired);
        CHECK(p->error.find("rank 1") != std::string::npos);
        CHECK(p->error == a->error);
    }
    CHECK(driver.poll_pd_transfers().empty());
    CHECK(driver.poll_arena_transfer_results().empty());
    CHECK(driver.poll_arena_transfers().empty());
    CHECK(driver.pd_disconnect_inbound(7, 1) == Drain::Pending);

    cli_sess->close();
    if (srv_sess) srv_sess->close();
    srv.stop();
}

TEST_CASE("Heterogeneous DeploymentConfig: node_defaults, per-node artifact/env/numa, stage_layer_counts, and strict keys") {
    const std::string het_toml = R"(
[cluster]
launcher = "ssh"
master_host = "192.168.1.50"
bootstrap_port = 29510
control_port = 29511
comm_backend = "nccl"

[parallel]
dp = 1
pp = 2
tp = 1
stage_layer_counts = [40, 24]

[node_defaults]
ssh_user = "ninfer"
env = { NCCL_IB_DISABLE = "1", COMMON = "yes" }

[[nodes]]
node_id = 0
domain_id = 0
clique_id = 0
host = "192.168.1.10"
devices = [0]
numa_nodes = [0]
artifact = "/opt/ninfer/models/qwen3_6_27b_nvfp4.ninfer"
worker_binary = "/opt/ninfer/build/rtx5090-release/apps/ninfer-worker"
env = { NCCL_SOCKET_IFNAME = "eth0" }

[[nodes]]
node_id = 1
domain_id = 0
clique_id = 1
host = "192.168.1.50"
ssh_port = 2222
control_port = 29611
devices = [0]
numa_nodes = [1]
artifact = "/opt/ninfer/models/Qwen3.5-NInfer/qwen3_6_27b_nvfp4.ninfer"
worker_binary = "/opt/ninfer/build/spark-release/apps/ninfer-worker"
env = { NCCL_SOCKET_IFNAME = "enP7s7", COMMON = "override" }
)";

    const auto cfg = parse_deployment_toml(het_toml);
    CHECK(cfg.launcher == ClusterLauncherKind::Ssh);
    CHECK(cfg.master_host == "192.168.1.50");
    CHECK(cfg.bootstrap_port == 29510U);
    CHECK(cfg.control_mux_port == 29511U);
    REQUIRE(cfg.parallel.stage_layers.size() == 2U);
    CHECK(cfg.parallel.stage_layers[0].begin == 0U);
    CHECK(cfg.parallel.stage_layers[0].end == 40U);
    CHECK(cfg.parallel.stage_layers[1].begin == 40U);
    CHECK(cfg.parallel.stage_layers[1].end == 64U);

    REQUIRE(cfg.nodes.size() == 2U);
    CHECK(cfg.nodes[0].artifact_path == "/opt/ninfer/models/qwen3_6_27b_nvfp4.ninfer");
    CHECK(cfg.nodes[1].artifact_path == "/opt/ninfer/models/Qwen3.5-NInfer/qwen3_6_27b_nvfp4.ninfer");
    CHECK(cfg.nodes[1].ssh_user == "ninfer");
    CHECK(cfg.nodes[1].ssh_port == 2222U);
    CHECK(cfg.nodes[1].control_port == 29611U);

    const auto env1 = cfg.nodes[1].effective_env();
    bool saw_ib = false, saw_common = false, saw_if = false;
    for (const auto& [k, v] : env1) {
        if (k == "NCCL_IB_DISABLE" && v == "1") saw_ib = true;
        if (k == "COMMON" && v == "override") saw_common = true;
        if (k == "NCCL_SOCKET_IFNAME" && v == "enP7s7") saw_if = true;
    }
    CHECK(saw_ib);
    CHECK(saw_common);
    CHECK(saw_if);

    const auto topo = build_deployment_topology(cfg);
    REQUIRE(topo.world_size() == 2U);
    CHECK(topo.ranks[0].locality.numa_node == 0U);
    CHECK(topo.ranks[1].locality.numa_node == 1U);

    // Unknown key typo (e.g. [bootstrap] instead of [cluster]) must fail fast!
    CHECK_THROWS((void)parse_deployment_toml(R"(
[bootstrap]
host = "192.168.1.50"
)"));

    // External K8s/Slurm dynamic rendezvous topology without static [[nodes]] IPs!
    const auto ext_cfg = parse_deployment_toml(R"(
[cluster]
launcher = "external"
master_host = "127.0.0.1"
expected_nodes = 2

[parallel]
dp = 2
ep = 16
tp = 8

[node_defaults]
devices = [0, 1, 2, 3, 6, 7, 4, 5]
numa_nodes = [0, 0, 0, 0, 1, 1, 1, 1]
)");
    CHECK(ext_cfg.launcher == ClusterLauncherKind::External);
    CHECK(ext_cfg.expected_nodes == 2U);
    const auto ext_topo = build_deployment_topology(ext_cfg);
    REQUIRE(ext_topo.world_size() == 16U);
    CHECK(ext_topo.ranks[4].device_id == 6U);
    CHECK(ext_topo.ranks[4].locality.numa_node == 1U);
    CHECK(ext_topo.ranks[8].locality.node_id == 1U);
    CHECK(ext_topo.ranks[12].device_id == 6U);
}

TEST_CASE("WorkerRuntimeSpec and worker CLI preserve draft and ngram policies") {
    using model::NgramPlacement;
    using model::ProposalHeadMode;
    WorkerRuntimeSpec spec{};
    spec.model_options.artifact_path       = "/models/base.ninfer";
    spec.model_options.ngram_artifact_path = "/models/override.q8.ninfer";
    spec.model_options.linear_state_dtype  = DType::BF16;
    spec.model_options.enable_prefix_cache = false;
    spec.model_options.enable_warmup = false;
    spec.model_options.memory.device_memory_budget = 1U << 30;
    spec.model_options.memory.vision_memory_budget = 1U << 20;
    spec.model_options.pd_transfer.rdma_hcas = {"hca0", "hca1"};
    for (const auto head : {ProposalHeadMode::Dedicated, ProposalHeadMode::Main}) {
        for (const auto placement :
             {NgramPlacement::Auto, NgramPlacement::Device, NgramPlacement::Host, NgramPlacement::Disk}) {
            spec.model_options.proposal_head = head;
            spec.model_options.ngram_placement = placement;
            spec.model_options.index_cache_quant =
                (head == ProposalHeadMode::Dedicated)
                    ? std::optional<model::KvQuantKind>{model::KvQuantKind::Fp8G128}
                    : std::nullopt;
            const auto decoded = decode_worker_runtime_spec(encode_worker_runtime_spec(spec));
            CHECK(decoded.model_options.ngram_artifact_path == "/models/override.q8.ninfer");
            CHECK(decoded.model_options.proposal_head == head);
            CHECK(decoded.model_options.ngram_placement == placement);
            CHECK(decoded.model_options.index_cache_quant == spec.model_options.index_cache_quant);

            const auto args =
                build_worker_model_args(decoded.model_options, "127.0.0.1", 1234, 5000);
            const auto check_flag = [&](const char* flag, std::string_view expected) {
                const auto it = std::find(args.begin(), args.end(), flag);
                REQUIRE(it != args.end());
                REQUIRE(it + 1 != args.end());
                CHECK(*(it + 1) == expected);
            };
            check_flag("--ngram-artifact", "/models/override.q8.ninfer");
            check_flag("--kv-quant", "fp8");
            if (spec.model_options.index_cache_quant.has_value()) {
                check_flag("--index-cache-quant", "fp8");
            } else {
                CHECK(std::find(args.begin(), args.end(), "--index-cache-quant") == args.end());
            }
            check_flag("--linear-state-dtype", "bf16");
            check_flag("--warmup", "0");
            check_flag("--prefix-cache", "0");
            check_flag("--device-memory-budget", "1073741824");
            check_flag("--vision-memory-budget", "1048576");
            check_flag("--rdma-hcas", "hca0,hca1");
            check_flag("--proposal-head", model::proposal_head_mode_name(head));
            check_flag("--ngram-placement", model::ngram_placement_name(placement));
        }
    }

    using enum model::DraftExpertPolicy;
    for (auto [policy, name] : {std::pair{CoLocatedWithLastStage, "co-located-with-last-stage"},
                                std::pair{ReplicatedAcrossDomain, "replicated-across-domain"}}) {
        spec.model_options.parallel.draft_expert_policy = policy;
        const auto decoded = decode_worker_runtime_spec(encode_worker_runtime_spec(spec));
        CHECK(decoded.model_options.parallel.draft_expert_policy == policy);
        const auto args = build_worker_model_args(decoded.model_options, "127.0.0.1", 1234, 5000);
        const auto it = std::find(args.begin(), args.end(), "--draft-expert-policy");
        REQUIRE(it != args.end());
        REQUIRE(it + 1 != args.end());
        CHECK(*(it + 1) == name);
    }
    auto bytes = encode_worker_runtime_spec(spec);
    REQUIRE(bytes.size() >= sizeof(std::uint32_t));
    // Corrupt magic and trailing/truncated payloads must fail fast.
    auto bad_magic = bytes;
    bad_magic[0] ^= std::byte{0xFF};
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bad_magic), std::runtime_error);
    auto extra = bytes;
    extra.push_back(std::byte{0});
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(extra), std::runtime_error);
    auto truncated = bytes;
    truncated.pop_back();
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(truncated), std::runtime_error);

    spec.model_options.index_cache_quant = static_cast<model::KvQuantKind>(99);
    bytes                                = encode_worker_runtime_spec(spec);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::invalid_argument);
    spec.model_options.index_cache_quant.reset();

    spec.model_options.linear_state_dtype = DType::FP16;
    bytes = encode_worker_runtime_spec(spec);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::invalid_argument);
    spec.model_options.linear_state_dtype = DType::BF16;
    spec.model_options.proposal_head = static_cast<ProposalHeadMode>(2);
    bytes                            = encode_worker_runtime_spec(spec);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::invalid_argument);
    spec.model_options.proposal_head = ProposalHeadMode::Dedicated;
    spec.model_options.ngram_placement = static_cast<NgramPlacement>(4);
    bytes                            = encode_worker_runtime_spec(spec);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::invalid_argument);
    spec.model_options.ngram_placement = NgramPlacement::Auto;

    for (const auto mode : {model::PdHandoffMode::FullState, model::PdHandoffMode::EncoderBridge}) {
        spec.model_options.serving_role    = ServingRole::PrefillOnly;
        spec.model_options.pd_handoff_mode = mode;
        const auto decoded = decode_worker_runtime_spec(encode_worker_runtime_spec(spec));
        CHECK(decoded.model_options.pd_handoff_mode == mode);
        const auto args = build_worker_model_args(decoded.model_options, "127.0.0.1", 1234, 5000);
        const auto it   = std::find(args.begin(), args.end(), "--pd-handoff-mode");
        if (mode == model::PdHandoffMode::EncoderBridge) {
            REQUIRE(it != args.end());
            REQUIRE(it + 1 != args.end());
            CHECK(*(it + 1) == "encoder-bridge");
        } else {
            CHECK(it == args.end());
        }
    }
    spec.model_options.pd_handoff_mode = static_cast<model::PdHandoffMode>(2);
    bytes                              = encode_worker_runtime_spec(spec);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::invalid_argument);

    spec.model_options.pd_handoff_mode = model::PdHandoffMode::FullState;
    bytes                              = encode_worker_runtime_spec(spec);
    REQUIRE(bytes.size() >= 8U);
    bytes[4] = static_cast<std::byte>(99U);
    CHECK_THROWS_AS((void)decode_worker_runtime_spec(bytes), std::runtime_error);
}

TEST_CASE("External expected_nodes honors ranks_per_clique and strict port parsing") {
    {
        const auto dep = parse_deployment_toml(R"(
[cluster]
launcher = "external"
expected_nodes = 4
[parallel]
dp = 2
tp = 4
ranks_per_clique = 4
)");
        const auto topo = build_deployment_topology(dep);
        REQUIRE(topo.world_size() == 8U);
        for (std::uint32_t r = 0; r < 8U; ++r) {
            CHECK(topo.rank(r).locality.node_id == r / 2U);
            CHECK(topo.rank(r).locality.clique_id == r / 4U);
        }
    }
    {
        const auto dep = parse_deployment_toml(R"(
[cluster]
launcher = "external"
expected_nodes = 2
[parallel]
tp = 2
[node_defaults]
clique_id = 0
)");
        const auto topo = build_deployment_topology(dep);
        REQUIRE(topo.world_size() == 2U);
        CHECK(topo.rank(0).locality.node_id == 0U);
        CHECK(topo.rank(1).locality.node_id == 1U);
        CHECK(topo.rank(0).locality.clique_id == 0U);
        CHECK(topo.rank(1).locality.clique_id == 0U);
    }
    CHECK_THROWS_AS((void)parse_deployment_toml("[cluster]\nbootstrap_port = 70000\n"), ConfigError);
    CHECK_THROWS_AS((void)parse_deployment_toml("[cluster]\ncontrol_port = 65536\n"), ConfigError);
    CHECK_THROWS_AS((void)parse_deployment_toml("[parallel]\npp = 2\nstage_layers = ['0:12abc', '12:24']\n"),
                    ConfigError);
}

TEST_CASE("Worker memory sizes preserve automatic, disabled and explicit values in wire and argv") {
    using Size = std::optional<std::size_t>;
    const std::array<Size, 3> values{std::nullopt, 0U, (std::size_t{5} << 30) + 17U};
    for (std::size_t i = 0; i < values.size(); ++i) {
        WorkerRuntimeSpec spec{};
        auto& policy = spec.model_options.memory;
        policy.device_headroom   = values[i];
        policy.host_headroom     = values[(i + 1) % values.size()];
        policy.media_cache_bytes = values[(i + 2) % values.size()];
        const auto decoded = decode_worker_runtime_spec(encode_worker_runtime_spec(spec));
        const auto& memory = decoded.model_options.memory;
        CHECK(memory.device_headroom == policy.device_headroom);
        CHECK(memory.host_headroom == policy.host_headroom);
        CHECK(memory.media_cache_bytes == policy.media_cache_bytes);

        const auto args = build_worker_model_args(decoded.model_options, "127.0.0.1", 1234, 5000);
        const auto check = [&](std::string_view flag, Size expected) {
            const auto it = std::find(args.begin(), args.end(), flag);
            if (expected) {
                REQUIRE(it != args.end());
                REQUIRE(it + 1 != args.end());
                CHECK(*(it + 1) == std::to_string(*expected));
            } else {
                CHECK(it == args.end());
            }
        };
        check("--device-headroom", policy.device_headroom);
        check("--host-headroom", policy.host_headroom);
        check("--media-cache", policy.media_cache_bytes);
    }
}

TEST_CASE("WorkerRuntimeSpec binary codec + Bootstrap NodeProxy registration & FetchRuntimeSpec") {
    WorkerRuntimeSpec spec{};
    spec.log_level                              = "debug";
    spec.model_options.artifact_path            = "/global/model.ninfer";
    spec.model_options.model_id                 = "qwen3_6_27b";
    spec.model_options.kv_quant                 = model::KvQuantKind::Fp8G128;
    spec.model_options.linear_state_dtype          = DType::BF16;
    spec.model_options.max_batch_size           = 32;
    spec.model_options.speculative              = model::SpeculativeKind::Mtp;
    spec.model_options.draft_tokens             = 3;
    spec.model_options.memory.device_headroom        = std::size_t{2} << 30U;
    spec.model_options.memory.kv_cache_budget        = std::size_t{16} << 30U;
    spec.model_options.memory.min_kv_tokens          = 32768U;
    spec.model_options.memory.host_cache_budget      = std::size_t{8} << 30U;
    spec.model_options.memory.host_headroom          = std::size_t{4} << 30U;
    spec.model_options.memory.expert_cache_budget    = std::size_t{6} << 30U;
    spec.model_options.memory.vision_memory_budget   = std::size_t{512} << 20U;
    spec.media_port = 48910;
    spec.model_options.parallel.pp_size         = 2;
    spec.model_options.parallel.stage_layers    = {{0, 40}, {40, 64}};
    spec.model_options.comm_backend             = "nccl";
    auto& pd = spec.model_options.pd_transfer;
    pd.enabled = true;
    pd.pool_role = model::PdPoolRole::DecodeOnly;
    pd.transfer_backends = {"rdma_staged", "tcp"};
    pd.staging_ring_mb = 48;
    pd.staging_chunk_kb = 512;
    pd.max_concurrent_staged_lanes = 3;
    pd.rdma_ctrl_srq_slots = 192;
    pd.rdma_shared_cq_entries = 8192;
    pd.rdma_max_inflight_per_peer = 321;
    pd.max_inflight_ipc_transfers = 8;

    const auto encoded = encode_worker_runtime_spec(spec);
    const auto decoded = decode_worker_runtime_spec(encoded);
    CHECK(decoded.media_port == spec.media_port);
    CHECK(decoded.model_options.pd_transfer == spec.model_options.pd_transfer);
    CHECK(decoded.log_level == "debug");
    CHECK(decoded.model_options.artifact_path == "/global/model.ninfer");
    CHECK(decoded.model_options.kv_quant == model::KvQuantKind::Fp8G128);
    CHECK(decoded.model_options.linear_state_dtype == DType::BF16);
    CHECK(decoded.model_options.max_batch_size == 32U);
    CHECK(decoded.model_options.speculative == model::SpeculativeKind::Mtp);
    CHECK(model::parse_speculative_kind("dspark") == model::SpeculativeKind::DSpark);
    CHECK(model::speculative_kind_name(model::SpeculativeKind::DSpark) == "dspark");
    CHECK(decoded.model_options.draft_tokens == 3U);
    CHECK(decoded.model_options.memory.device_headroom == (std::size_t{2} << 30U));
    CHECK(decoded.model_options.memory.kv_cache_budget == (std::size_t{16} << 30U));
    CHECK(decoded.model_options.memory.min_kv_tokens == 32768U);
    CHECK(decoded.model_options.memory.host_cache_budget == (std::size_t{8} << 30U));
    CHECK(decoded.model_options.memory.host_headroom == (std::size_t{4} << 30U));
    CHECK(decoded.model_options.memory.expert_cache_budget == (std::size_t{6} << 30U));
    CHECK(decoded.model_options.memory.vision_memory_budget == (std::size_t{512} << 20U));
    REQUIRE(decoded.model_options.parallel.stage_layers.size() == 2U);
    CHECK(decoded.model_options.parallel.stage_layers[0].end == 40U);
    CHECK(decoded.model_options.comm_backend == "nccl");

    // BootstrapCoordinator authoritative spec push + dynamic IP NodeProxy registration
    constexpr std::uint64_t kDigest = 0xCAFEBABE12345678ULL;
    BootstrapCoordinator coord("127.0.0.1", 0, 2, kDigest);
    coord.set_runtime_spec(encoded);
    coord.set_node_proxy_plans({NodeProxyPlan{
        .node_id                 = 1U,
        .global_ranks            = {1U},
        .device_ids              = {0U},
        .artifact_override       = "/node1/local/model.ninfer",
        .ngram_artifact_override = {},
    }});
    coord.start();
    const std::uint16_t bp = coord.bound_port();

    // 1. NodeProxy registers via hostname "localhost" with empty advertise_host -> resolved via getpeername!
    const auto welcome = BootstrapClient::register_node_proxy(
        "localhost", bp, NodeProxyRegistration{1U, "", 29777U, 1U}, 5000);
    CHECK(welcome.node_id == 1U);
    REQUIRE(welcome.global_ranks == std::vector<std::uint32_t>{1U});
    CHECK(welcome.artifact_override == "/node1/local/model.ninfer");
    CHECK(decode_worker_runtime_spec(welcome.runtime_spec_blob).model_options.model_id ==
          "qwen3_6_27b");

    const auto regs = coord.registered_node_proxies();
    REQUIRE(regs.size() == 1U);
    CHECK(regs[0].node_id == 1U);
    CHECK(regs[0].host == "127.0.0.1");
    CHECK(regs[0].mux_port == 29777U);

    // 2. Rank worker fetches runtime spec + per-rank artifact override before Hello!
    const auto fetched = BootstrapClient::fetch_runtime_spec("127.0.0.1", bp, 1U, 5000);
    CHECK(fetched.artifact_override == "/node1/local/model.ninfer");
    CHECK(decode_worker_runtime_spec(fetched.runtime_spec_blob).log_level == "debug");

    // 3. Closing those aux connections must NOT abort subsequent rank Hello + Barrier!
    BootstrapClient c0, c1;
    c0.connect("127.0.0.1", bp, 0U, kDigest, 5000);
    c1.connect("127.0.0.1", bp, 1U, kDigest, 5000);
    std::thread t0([&]() { c0.barrier(123U, 5000); });
    c1.barrier(123U, 5000);
    t0.join();
    CHECK_FALSE(coord.aborted());
    c0.close();
    c1.close();
    coord.stop();

    // 4. Local bootstrap host resolution matches specific IPv4 bind hosts (e.g. 127.0.0.2) cleanly!
    CHECK(resolve_local_bootstrap_host("") == "127.0.0.1");
    CHECK(resolve_local_bootstrap_host("0.0.0.0") == "127.0.0.1");
    CHECK(resolve_local_bootstrap_host("::") == "127.0.0.1");
    CHECK(resolve_local_bootstrap_host("198.51.100.50") == "198.51.100.50");
    BootstrapCoordinator specific_coord("127.0.0.2", 0, 1, kDigest);
    specific_coord.start();
    BootstrapClient specific_client;
    specific_client.connect(resolve_local_bootstrap_host("127.0.0.2"), specific_coord.bound_port(),
                            0U, kDigest, 3000);
    CHECK_FALSE(specific_coord.aborted());
    specific_client.close();
    specific_coord.stop();
}

TEST_CASE("PD handshake broadcasts to both workers before waiting on any rank") {
    using namespace std::chrono_literals;

    struct Backend final : model::ExecutionBackend {
        std::atomic<unsigned> arriving{}, aborted{};

        void submit_envelope(const model::CollectiveEnvelope&) override {}

        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override { return {}; }

        void rendezvous(unsigned goal) {
            ++arriving;
            auto end = std::chrono::steady_clock::now() + 2s;
            while (arriving.load() < goal) {
                if (std::chrono::steady_clock::now() >= end)
                    throw std::runtime_error("a handshake rank was serialized");
                std::this_thread::yield();
            }
        }

        std::vector<std::byte> pd_prepare_connect_offer(std::uint32_t r, const model::PdPeerHandle&,
                                                        const model::PdPeerHandle&,
                                                        context::StorageTier,
                                                        std::string_view filter) override {
            if (filter != "tcp") throw std::runtime_error("missing backend selection");
            rendezvous(3);
            return {static_cast<std::byte>(r)};
        }

        std::vector<std::byte> pd_accept_peer(std::uint32_t r, const model::PdPeerHandle&,
                                              const model::PdPeerHandle&, context::StorageTier,
                                              std::span<const std::byte> offer) override {
            if (offer.size() != 1 || offer[0] != static_cast<std::byte>(r))
                throw std::runtime_error("offer arrived on wrong rank");
            rendezvous(6);
            return {static_cast<std::byte>(r + 7)};
        }

        std::string pd_connect_peer(std::uint32_t r, const model::PdPeerHandle&,
                                    const model::PdPeerHandle&, context::StorageTier,
                                    std::span<const std::byte> answer) override {
            if (answer.size() != 1 || answer[0] != static_cast<std::byte>(r + 7))
                throw std::runtime_error("answer arrived on wrong rank");
            rendezvous(9);
            return "connected";
        }

        void pd_abort_pending_offer(std::uint32_t r, const model::PdPeerHandle& peer,
                                    context::StorageTier) override {
            if (peer.global_rank == 7 && r == 2) ++aborted;
        }
    } backend;

    model::ParallelConfig pc;
    pc.pcp_size = 3;
    auto topo   = model::build_topology(pc);
    engine::ShmControlConfig sc;
    sc.rank_count = 2;
    engine::ShmControlBus shm(sc);
    engine::HierarchicalControlBus bus(3, &shm, {1, 2}, nullptr, {});
    std::atomic<bool> stop{false};
    std::vector<std::jthread> workers;
    for (unsigned i = 0; i < 2; ++i) {
        workers.emplace_back([&, i, fds = shm.take_worker_fds(i)](std::stop_token token) {
            std::stop_callback finished(token, [&] { stop = true; });
            model::ModelRuntimeDescriptor desc;
            desc.topology = topo;
            desc.rank     = i + 1;
            engine::ShmControlWorker rank(fds);
            (void)run_rank_worker_loop(rank, backend, stop, &desc);
        });
    }
    DistributedExecutionDriver driver(topo, backend, bus, {1, 2});
    std::vector<model::PdHandshake> batch;
    for (unsigned r : {0, 2, 1})
        batch.push_back({r, {9, 1, r}, {8, 2, r}, context::StorageTier::Device, "tcp"});
    driver.pd_prepare_connect_offers(batch);
    driver.pd_accept_peers(batch);
    driver.pd_connect_peers(batch);
    CHECK(backend.arriving.load() == 9);
    for (auto& h : batch) CHECK(h.backend_filter == "connected");
    CHECK(driver.pd_is_peer_connected(2, {8, 2, 2}, context::StorageTier::Device));
    driver.pd_abort_pending_offer(2, {8, 2, 7}, context::StorageTier::Device);
    CHECK(backend.aborted.load() == 1);
}

TEST_CASE("Deployment TOML and Bootstrap propagate per-node ngram_artifact overrides") {
    const auto cfg = parse_deployment_toml(R"(
[cluster]
launcher = "ssh"
master_host = "192.168.1.50"

[parallel]
tp = 2

[node_defaults]
artifact = "/default/model.ninfer"
ngram_artifact = "/default/model.ngram-q8.ninfer"

[[nodes]]
node_id = 0
host = "192.168.1.50"
local = true
devices = [0]

[[nodes]]
node_id = 1
host = "192.168.1.51"
local = false
devices = [0]
artifact = "/node1/model.ninfer"
ngram_artifact = "/node1/model.ngram-bf16.ninfer"
)");
    REQUIRE(cfg.nodes.size() == 2U);
    CHECK(cfg.nodes[0].artifact_path == "/default/model.ninfer");
    CHECK(cfg.nodes[0].ngram_artifact_path == "/default/model.ngram-q8.ninfer");
    CHECK(cfg.nodes[1].artifact_path == "/node1/model.ninfer");
    CHECK(cfg.nodes[1].ngram_artifact_path == "/node1/model.ngram-bf16.ninfer");

    WorkerRuntimeSpec spec{};
    spec.model_options.artifact_path       = "/global/model.ninfer";
    spec.model_options.ngram_artifact_path = "/global/model.ngram-q8.ninfer";
    BootstrapCoordinator coord("127.0.0.1", 0, 2U, 0x12345678ULL);
    coord.set_runtime_spec(encode_worker_runtime_spec(spec));
    coord.set_node_proxy_plans({NodeProxyPlan{
        .node_id                 = 1U,
        .global_ranks            = {1U},
        .device_ids              = {0U},
        .artifact_override       = "/node1/model.ninfer",
        .ngram_artifact_override = "/node1/model.ngram-bf16.ninfer",
    }});
    coord.start();
    const auto port = coord.bound_port();
    REQUIRE(port != 0U);

    const auto welcome = BootstrapClient::register_node_proxy(
        "127.0.0.1", port, NodeProxyRegistration{1U, "127.0.0.1", 29501, 1U}, 5000);
    CHECK(welcome.artifact_override == "/node1/model.ninfer");
    CHECK(welcome.ngram_artifact_override == "/node1/model.ngram-bf16.ninfer");

    const auto fetched = BootstrapClient::fetch_runtime_spec("127.0.0.1", port, 1U, 5000);
    CHECK(fetched.artifact_override == "/node1/model.ninfer");
    CHECK(fetched.ngram_artifact_override == "/node1/model.ngram-bf16.ninfer");
    const auto decoded = decode_worker_runtime_spec(fetched.runtime_spec_blob);
    CHECK(decoded.model_options.ngram_artifact_path == "/global/model.ngram-q8.ninfer");
    coord.stop();
}
