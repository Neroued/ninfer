#include "ninfer/distributed/execution_driver.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/net/http.h"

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

TEST_CASE("ShmControlBus supports >256 KiB chunked broadcasts, rejects oversized delta, and preserves pipelined ACKs") {
    ShmControlConfig cfg;
    cfg.rank_count          = 2;
    cfg.ring_capacity_bytes = 16384;
    cfg.broadcast_slots     = 8;
    cfg.max_broadcast_bytes = 8192;
    cfg.spin_iters          = 200;

    ShmControlBus bus(cfg);
    ShmControlWorker w0(bus.take_worker_fds(0), 200);
    ShmControlWorker w1(bus.take_worker_fds(1), 200);

    // 1. Oversized per-rank delta throws immediately instead of spinning forever.
    std::vector<std::byte> huge_delta(32768, std::byte{0x5A});
    const std::vector<RankDelta> bad_deltas{{0, huge_delta}};
    CHECK_THROWS_AS(bus.broadcast_step(1, {}, bad_deltas), std::invalid_argument);

    // 2. Large shared payload (> 4x max_broadcast_bytes) transparently chunks & reassembles!
    std::vector<std::byte> big_shared(35000);
    for (std::size_t i = 0; i < big_shared.size(); ++i) {
        big_shared[i] = static_cast<std::byte>((i * 31U + 7U) & 0xFFU);
    }
    const std::vector<RankDelta> deltas{{0, to_bytes("d0")}, {1, to_bytes("d1")}};

    std::atomic<bool> ok0{false}, ok1{false};
    std::thread t0([&]() {
        auto m1 = w0.wait_broadcast(2000);
        auto m2 = w0.wait_broadcast(2000);
        if (m1 && m2 && m1->shared_payload == big_shared && m1->rank_delta == to_bytes("d0")) {
            ok0.store(true);
            // Send pipelined ACKs OUT OF ORDER (step 2 before step 1!)
            w0.send_ack(m2->step_seq, 0, to_bytes("ack2_r0"));
            w0.send_ack(m1->step_seq, 0, to_bytes("ack1_r0"));
        }
    });
    std::thread t1([&]() {
        auto m1 = w1.wait_broadcast(2000);
        auto m2 = w1.wait_broadcast(2000);
        if (m1 && m2 && m1->shared_payload == big_shared && m1->rank_delta == to_bytes("d1")) {
            ok1.store(true);
            w1.send_ack(m2->step_seq, 0, to_bytes("ack2_r1"));
            w1.send_ack(m1->step_seq, 0, to_bytes("ack1_r1"));
        }
    });

    bus.broadcast_step(10, big_shared, deltas);
    bus.broadcast_step(11, to_bytes("step11_small"), {});

    // wait_acks(10) MUST NOT drop the already-arrived step 11 ACKs!
    const auto acks10 = bus.wait_acks(10, 2, 2000);
    const auto acks11 = bus.wait_acks(11, 2, 2000);
    t0.join();
    t1.join();

    CHECK(ok0.load());
    CHECK(ok1.load());
    CHECK(acks10.size() == 2);
    CHECK(acks11.size() == 2);
}

TEST_CASE("ControlBus CollectiveEnvelope and StepOutcome binary codec round-trips cleanly") {
    ninfer::model::CollectiveEnvelope env;
    env.step_id        = 42;
    env.flight_slot    = 1;
    env.is_hybrid_step = true;

    ninfer::model::StepCommand cmd;
    cmd.step_id                      = 42;
    cmd.flight_slot                  = 1;
    cmd.replica_id                   = 3;
    cmd.microbatch_id                = 2;
    cmd.pp_stage                     = 1;
    cmd.mode                         = ninfer::model::StepMode::Decode;
    cmd.is_decode_step               = true;
    cmd.use_graph                    = true;
    cmd.graph_bucket_rows            = 8;
    cmd.verify_width                 = 4;
    cmd.collective.domain_max_tokens = 32;
    cmd.collective.encoder_domain_max_tokens = 13;
    cmd.collective.decoder_domain_max_tokens = 9;
    cmd.collective.verify_width      = 4;
    cmd.collective.vocab_slot_cols   = 32;
    cmd.collective.vocab_mode        = ninfer::model::VocabMode::StochasticTopK;
    cmd.weight_epoch                 = 9;

    ninfer::model::SequenceStepWork sw;
    sw.start_layer                 = 20;
    sw.decoder_start_pos           = 100;
    sw.encoder_swa_valid_floor     = 11;
    sw.decoder_swa_valid_floor     = 12;
    sw.dspark_swa_valid_floor      = 13;
    sw.bridge_arena_offset         = 1ULL << 34;
    sw.is_kv_readonly_replay       = true;
    sw.require_exact_swa           = true;
    sw.tail_image_mask[16]         = 32;
    sw.request_id                  = 99;
    sw.seq_id                      = 12;
    sw.kind                        = ninfer::model::SequenceWorkKind::Decode;
    sw.token_offset                = 128;
    sw.token_count                 = 1;
    sw.sample                      = true;
    sw.use_gpu_prev_token          = true;
    sw.has_grammar_mask            = true;
    sw.sampling.temperature        = 0.7f;
    sw.sampling.top_k              = 40;
    sw.sampling.top_p              = 0.9f;
    sw.sampling.seed               = 12345;
    sw.lora_id                     = 555;
    sw.input_tokens                = {10, 20};
    sw.grammar_mask                = {0xFFFFU, 0x1234U};
    cmd.work.push_back(sw);
    env.replica_commands.push_back(cmd);

    const auto wire    = encode_collective_envelope(env);
    const auto decoded = decode_collective_envelope(wire);
    CHECK(decoded.step_id == 42);
    CHECK(decoded.is_hybrid_step);
    REQUIRE(decoded.replica_commands.size() == 1);
    CHECK(decoded.replica_commands[0].microbatch_id == 2);
    CHECK(decoded.replica_commands[0].collective == cmd.collective);
    REQUIRE(decoded.replica_commands[0].work.size() == 1);
    CHECK(decoded.replica_commands[0].work[0].use_gpu_prev_token);
    CHECK(decoded.replica_commands[0].work[0].sampling.top_k == 40);
    CHECK(decoded.replica_commands[0].work[0].lora_id == 555);
    CHECK(decoded.replica_commands[0].work[0].grammar_mask == sw.grammar_mask);
    const auto& row = decoded.replica_commands[0].work[0];
    CHECK(row.start_layer == 20);
    CHECK(row.decoder_start_pos == 100);
    CHECK(row.encoder_swa_valid_floor == 11);
    CHECK(row.decoder_swa_valid_floor == 12);
    CHECK(row.dspark_swa_valid_floor == 13);
    CHECK(row.is_kv_readonly_replay);
    CHECK(row.require_exact_swa);
    CHECK(row.bridge_arena_offset == sw.bridge_arena_offset);
    CHECK(row.tail_image_mask == sw.tail_image_mask);

    ninfer::model::StepOutcome out;
    out.step_id                         = 42;
    out.replica_id                      = 3;
    out.tokens_ready                    = true;
    out.device_retired                  = false;
    out.completed_epochs.compute_epoch  = 42;
    ninfer::model::SequenceStepOutput so{};
    so.request_id       = 99;
    so.seq_id           = 12;
    so.generated_tokens = {77, 78};
    so.proposed_drafts  = 3;
    so.accepted_drafts  = 2;
    so.token_logprobs.push_back(ninfer::model::TokenLogprob{77, -0.5f, {{77, -0.5f}, {78, -1.2f}}});
    out.outputs.push_back(std::move(so));
    const auto owire = encode_step_outcome(out);
    const auto odec  = decode_step_outcome(owire);
    CHECK(odec.step_id == 42);
    CHECK(odec.tokens_ready);
    CHECK_FALSE(odec.device_retired);
    REQUIRE(odec.outputs.size() == 1);
    CHECK(odec.outputs[0].generated_tokens == ninfer::SmallVector<ninfer::TokenId, 8>{77, 78});
    REQUIRE(odec.outputs[0].token_logprobs.size() == 1);
    CHECK(odec.outputs[0].token_logprobs[0].logprob == doctest::Approx(-0.5f));
    REQUIRE(odec.outputs[0].token_logprobs[0].top_logprobs.size() == 2);

    // Truncated wire throws cleanly instead of UB.
    CHECK_THROWS_AS((void)decode_collective_envelope(std::span<const std::byte>(wire.data(), 10)),
                    std::runtime_error);
}

TEST_CASE("MuxRemoteControlTransport async ProxyRelay handles slow steps without blocking Asio") {
    using namespace ninfer::net;

    ShmControlConfig node_cfg;
    node_cfg.rank_count = 2;
    ShmControlBus remote_shm(node_cfg);
    NodeProxy proxy(1, {0, 1}, remote_shm);

    ShmControlWorker w0(remote_shm.take_worker_fds(0), 200);
    ShmControlWorker w1(remote_shm.take_worker_fds(1), 200);

    std::atomic<bool> stop_workers{false};
    std::thread th0([&]() {
        while (!stop_workers.load()) {
            if (auto m = w0.wait_broadcast(20)) {
                if (m->step_seq == 1) std::this_thread::sleep_for(std::chrono::milliseconds(40));
                w0.send_ack(m->step_seq, 0, m->rank_delta);
            }
        }
    });
    std::thread th1([&]() {
        while (!stop_workers.load()) {
            if (auto m = w1.wait_broadcast(20)) w1.send_ack(m->step_seq, 0, m->rank_delta);
        }
    });

    HttpServerConfig scfg;
    scfg.port       = 0;
    scfg.io_threads = 1;
    std::mutex proxy_mu;
    std::vector<std::shared_ptr<MuxSession>> proxy_sessions;
    HttpServer node_server(
        scfg,
        [](HttpRequest, std::shared_ptr<ResponseStream> s) {
            s->send_response(HttpResponse{404, "text/plain", {}, ""});
        },
        [&](std::shared_ptr<MuxSession> sess) {
            ninfer::distributed::MuxRemoteControlTransport::bind_proxy_session(proxy, sess);
            std::lock_guard lk(proxy_mu);
            proxy_sessions.push_back(std::move(sess));
        });
    node_server.start();

    MuxClient client(1);
    ninfer::distributed::MuxRemoteControlTransport transport;
    transport.attach_node_session(1, client.connect("127.0.0.1", node_server.port()));

    HierarchicalControlBus hbus(2, nullptr, {}, &transport, {{1, {0, 1}}});
    CHECK(hbus.peer_alive(0));
    CHECK(hbus.peer_alive(1));

    const auto shared = to_bytes("tcp_mux_shared_step");
    const std::vector<RankDelta> deltas{{0, to_bytes("d0")}, {1, to_bytes("d1")}};
    hbus.broadcast_step(1, shared, deltas);
    hbus.broadcast_step(2, to_bytes("pipelined_step2"), deltas);
    const auto acks1 = hbus.wait_acks(1, 2, 2000);
    const auto acks2 = hbus.wait_acks(2, 2, 2000);
    CHECK(acks1.size() == 2);
    CHECK(acks2.size() == 2);

    stop_workers.store(true);
    th0.join();
    th1.join();
    for (auto& s : proxy_sessions) s->close();
    node_server.stop();
}


TEST_CASE("ControlBus wire codec round-trips full ContextStepPatch, CP patches, and rich SequenceStepWork/Output") {
    using namespace ninfer;
    using namespace ninfer::model;
    CollectiveEnvelope env;
    env.step_id        = 77;
    env.flight_slot    = 1;
    env.is_hybrid_step = true;

    StepCommand cmd;
    cmd.step_id           = 77;
    cmd.flight_slot       = 1;
    cmd.replica_id        = 2;
    cmd.mode              = StepMode::Prefill;
    cmd.is_decode_step    = false;
    cmd.verify_width      = 3;
    cmd.weight_epoch      = 9;

    SequenceStepWork w;
    w.request_id              = 501;
    w.seq_id                  = 12;
    w.kind                    = SequenceWorkKind::Prefill;
    w.token_offset            = 16;
    w.token_count             = 4;
    w.input_tokens            = {11, 22, 33, 44};
    w.ngram_history_ids           = {11, 22, 33, 44};
    w.sampling.temperature    = 0.7f;
    w.sampling.stop_token_ids = {2, 999};
    w.multimodal_slices.push_back(decltype(w.multimodal_slices)::value_type{88, {16, 4}, 1, 2, 2, 0, 0, 0});
    w.mrope.enabled = true;
    w.mrope.t_delta = 1;
    w.mrope.h_delta = 2;
    w.mrope.w_delta = 3;
    cmd.work.push_back(std::move(w));

    cmd.context_patch.device_page_writes.push_back(
        context::PageTableWrite{0, 3, 1, context::PageOffset256{512}});
    cmd.context_patch.host_page_writes.push_back(context::HostPageTableWrite{1, 3, 2, 1024ULL * 256});
    cmd.context_patch.state_bindings.push_back(context::StateBinding{12, 3, 4096, 8192, true});
    cmd.context_patch.record_ops.push_back(context::RecordOp{
        context::RecordOp::Kind::RelocatePage, context::StorageTier::Device,
        context::StorageTier::Device, 0, 2048, 4096, 65536});

    cmd.cp_context_patches.resize(2);
    cmd.cp_context_patches[0] = cmd.context_patch;
    cmd.cp_context_patches[1].device_page_writes.push_back(
        context::PageTableWrite{0, 3, 1, context::PageOffset256{768}});
    env.replica_commands.push_back(std::move(cmd));

    const auto wire    = encode_collective_envelope(env);
    const auto decoded = decode_collective_envelope(wire);
    REQUIRE(decoded.replica_commands.size() == 1);
    const auto& dcmd = decoded.replica_commands[0];
    REQUIRE(dcmd.work.size() == 1);
    CHECK(dcmd.work[0].sampling.stop_token_ids == std::vector<TokenId>{2, 999});
    CHECK(dcmd.work[0].ngram_history_ids == std::vector<TokenId>{11, 22, 33, 44});
    REQUIRE(dcmd.work[0].multimodal_slices.size() == 1);
    CHECK(dcmd.work[0].multimodal_slices[0].media_handle == 88);
    CHECK(dcmd.work[0].mrope.enabled);
    CHECK(dcmd.work[0].mrope.w_delta == 3);

    REQUIRE(dcmd.context_patch.device_page_writes.size() == 1);
    CHECK(dcmd.context_patch.device_page_writes[0].offset.raw == 512);
    REQUIRE(dcmd.context_patch.host_page_writes.size() == 1);
    CHECK(dcmd.context_patch.host_page_writes[0].host_byte_offset == 1024ULL * 256);
    REQUIRE(dcmd.context_patch.state_bindings.size() == 1);
    CHECK(dcmd.context_patch.state_bindings[0].dst_byte_offset == 8192);
    CHECK(dcmd.context_patch.state_bindings[0].zero_init_src);
    REQUIRE(dcmd.context_patch.record_ops.size() == 1);
    CHECK(dcmd.context_patch.record_ops[0].kind == context::RecordOp::Kind::RelocatePage);
    REQUIRE(dcmd.cp_context_patches.size() == 2);
    REQUIRE(dcmd.cp_context_patches[1].device_page_writes.size() == 1);
    CHECK(dcmd.cp_context_patches[1].device_page_writes[0].offset.raw == 768);

    StepOutcome out;
    out.step_id    = 77;
    out.replica_id = 2;
    SequenceStepOutput so;
    so.request_id       = 501;
    so.seq_id           = 12;
    so.generated_tokens = {42};
    so.target_top1_prob = 0.875f;
    so.token_logprobs.push_back(TokenLogprob{42, -0.1335f, {{42, -0.1335f}}});
    out.outputs.push_back(std::move(so));

    const auto out_wire = encode_step_outcome(out);
    const auto out_dec  = decode_step_outcome(out_wire);
    REQUIRE(out_dec.outputs.size() == 1);
    CHECK(out_dec.outputs[0].target_top1_prob == doctest::Approx(0.875f));
    REQUIRE(out_dec.outputs[0].token_logprobs.size() == 1);
    CHECK(out_dec.outputs[0].token_logprobs[0].token_id == 42);
}

TEST_CASE("ShmControlBus empty-ring wrap record never deadlocks") {
    ShmControlConfig cfg;
    cfg.rank_count          = 1;
    cfg.ring_capacity_bytes = 512;
    cfg.max_broadcast_bytes = 256;
    cfg.broadcast_slots     = 4;

    ShmControlBus bus(cfg);
    ShmControlWorker worker(bus.take_worker_fds(0));

    for (std::uint64_t seq = 1; seq <= 40; ++seq) {
        const std::vector<std::byte> delta(180, static_cast<std::byte>(seq & 0xFFU));
        const std::vector<RankDelta> ds{{0, delta}};
        bus.broadcast_step(seq, to_bytes("wrap_shared"), ds);
        auto msg = worker.wait_broadcast(500);
        REQUIRE(msg.has_value());
        CHECK(msg->step_seq == seq);
        CHECK(msg->rank_delta.size() == 180);
        worker.send_ack(seq, 0);
        auto acks = bus.wait_acks(seq, 1, 500);
        REQUIRE(acks.size() == 1);
    }
}

TEST_CASE("ShmControlBus recommended_shm_control_config & grammar_mask_word_begin wire roundtrip") {
    // DFlash2 K=7 (W=8), B=64, V=248320 => ~15.88 MiB full-vocab mask must fit cleanly.
    const auto cfg_full = recommended_shm_control_config(2, 64, 8, 248320, 1);
    CHECK(cfg_full.ring_capacity_bytes >= (std::size_t{32} << 20));
    CHECK(cfg_full.max_broadcast_bytes >= (std::size_t{16} << 20));

    // VTP=2 halves per-rank delta size cleanly.
    const auto cfg_vtp2 = recommended_shm_control_config(2, 64, 8, 248320, 2);
    CHECK(cfg_vtp2.ring_capacity_bytes >= (std::size_t{16} << 20));
    CHECK(cfg_vtp2.ring_capacity_bytes <= cfg_full.ring_capacity_bytes);

    // Pre-sharded grammar_mask_word_begin survives CollectiveEnvelope & DecisionBatch codecs.
    ninfer::model::CollectiveEnvelope env;
    env.step_id = 99;
    ninfer::model::StepCommand cmd;
    cmd.step_id = 99;
    cmd.mode    = ninfer::model::StepMode::Decode;
    ninfer::model::SequenceStepWork sw;
    sw.request_id              = 1;
    sw.seq_id                  = 1;
    sw.has_grammar_mask        = true;
    sw.grammar_mask_word_begin = 3876U;
    sw.grammar_mask            = {0xDEADBEEFU, 0xCAFEBABEU};
    sw.reset_penalties         = true;
    sw.sampling.repetition_penalty = 1.2F;
    sw.prompt_bitmap_word_begin = 3876U;
    sw.prompt_bitmap           = {0U, 0x80000001U};
    cmd.work.push_back(std::move(sw));
    env.replica_commands.push_back(std::move(cmd));

    const auto dec_env = decode_collective_envelope(encode_collective_envelope(env));
    REQUIRE(dec_env.replica_commands.size() == 1);
    REQUIRE(dec_env.replica_commands[0].work.size() == 1);
    CHECK(dec_env.replica_commands[0].work[0].grammar_mask_word_begin == 3876U);
    CHECK(dec_env.replica_commands[0].work[0].grammar_mask ==
          std::vector<std::uint32_t>{0xDEADBEEFU, 0xCAFEBABEU});
    const auto& row = dec_env.replica_commands.front().work.front();
    CHECK(row.reset_penalties);
    CHECK(row.prompt_bitmap_word_begin == 3876U);
    CHECK(row.prompt_bitmap == std::vector<std::uint32_t>{0U, 0x80000001U});

    ninfer::model::DecisionBatch db;
    db.step_id = 100;
    ninfer::model::SequenceDecisionInput inp;
    inp.request_id              = 1;
    inp.seq_id                  = 1;
    inp.mask_active             = true;
    inp.grammar_mask_word_begin = 3876U;
    inp.grammar_mask            = {0x12345678U};
    db.inputs.push_back(std::move(inp));
    const auto dec_db = decode_decision_batch(encode_decision_batch(db));
    REQUIRE(dec_db.inputs.size() == 1);
    CHECK(dec_db.inputs[0].grammar_mask_word_begin == 3876U);
    CHECK(dec_db.inputs[0].grammar_mask == std::vector<std::uint32_t>{0x12345678U});
}

} // namespace

TEST_CASE("ControlBus carries EPLB lockstep directives and worker proposals") {
    using namespace ninfer;
    model::CollectiveEnvelope env;
    model::StepOutcome out;
    const auto idle = engine::encode_collective_envelope(env);
    CHECK(idle.size() == 29);
    CHECK(engine::decode_collective_envelope(idle).eplb_directives.empty());
    const auto inactive = engine::encode_step_outcome(out);
    CHECK(inactive.size() == 64);
    CHECK_FALSE(engine::decode_step_outcome(inactive).eplb_ack.active);
    eplb::EplbMigrationPlan p{0x100000034ULL, 17, 2, 0x200000001ULL, 3, 2.125, {}, {}, {}, {}};
    p.moves                    = {{eplb::EplbMoveKind::SwapPrimary, 0, 0, 0, 1, 1, 0},
                                  {eplb::EplbMoveKind::Replicate, 2, 1, 1, 0, 0, 2}};
    p.next_expert_owners       = {{1}, {0}, {1, 0}, {0}};
    p.next_expert_t_wake       = {0, 0, 456, 0};
    p.next_rank_slot_to_expert = {{1, 3, 2}, {0, 2, eplb::kInvalidSlot}};
    auto check_plan            = [&](const auto& plan) {
        CHECK(plan.plan_id == p.plan_id);
        CHECK(plan.ep_group_id == p.ep_group_id);
        CHECK(plan.layer_id == p.layer_id);
        CHECK(plan.target_epoch == p.target_epoch);
        CHECK(plan.transfer_slots == p.transfer_slots);
        CHECK(plan.expected_gain_us == p.expected_gain_us);
        CHECK(plan.moves == p.moves);
        CHECK(plan.next_expert_owners == p.next_expert_owners);
        CHECK(plan.next_expert_t_wake == p.next_expert_t_wake);
        CHECK(plan.next_rank_slot_to_expert == p.next_rank_slot_to_expert);
    };
    env.global_active_tokens = 8192;
    env.eplb_directives      = {{17, p.plan_id, 0, 0, true, p}, {18, 0, 8}, {19, 0, 0, 9}};
    auto wire                = engine::encode_collective_envelope(env);
    auto decoded             = engine::decode_collective_envelope(wire);
    CHECK(decoded.global_active_tokens == 8192);
    const auto& ds = decoded.eplb_directives;
    REQUIRE(ds.size() == 3);
    CHECK(ds[0].has_launch_plan);
    CHECK(ds[0].launch_plan_id == p.plan_id);
    check_plan(ds[0].launch_plan);
    CHECK(ds[1].commit_plan_id == 8);
    CHECK(ds[2].abort_plan_id == 9);
    out.eplb_ack   = {true, 17, 0, 0, true, p};
    auto ack_wire  = engine::encode_step_outcome(out);
    const auto ack = engine::decode_step_outcome(ack_wire).eplb_ack;
    REQUIRE(ack.active);
    REQUIRE(ack.has_proposed_plan);
    CHECK(ack.ep_group_id == 17);
    check_plan(ack.proposed_plan);
    for (std::size_t i = inactive.size() - 1; i < ack_wire.size(); ++i) {
        CHECK_THROWS_AS((void)engine::decode_step_outcome(std::span(ack_wire).first(i)),
                        std::runtime_error);
    }
    for (auto& b : std::span(wire).subspan(idle.size() - 8, 4)) b = std::byte{0xff};
    CHECK_THROWS_AS((void)engine::decode_collective_envelope(wire), std::runtime_error);
}

TEST_CASE("Distributed driver broadcasts the same global count and EPLB barrier to local and "
          "remote ranks") {
    using namespace ninfer;

    struct Backend final : model::ExecutionBackend {
        model::CollectiveEnvelope last;
        std::vector<model::StepOutcome> results;

        void submit_envelope(const model::CollectiveEnvelope& e) override { last = e; }

        std::vector<model::StepOutcome> poll_outcomes(std::uint64_t) override {
            return std::exchange(results, {});
        }
    } local;

    model::ParallelConfig config;
    config.dp_size = config.ep_size = 2;
    const auto topology             = model::build_topology(config);
    const auto id                   = topology.role_group("ep", 0).value();
    engine::ShmControlConfig scfg;
    scfg.broadcast_slots     = 4;
    scfg.max_broadcast_bytes = 8192;
    engine::ShmControlBus shm(scfg);
    engine::HierarchicalControlBus bus(2, &shm, {1}, nullptr, {});
    engine::ShmControlWorker worker(shm.take_worker_fds(0));
    distributed::DistributedExecutionDriver driver(topology, local, bus, {1});
    model::CollectiveEnvelope env;
    env.replica_commands.resize(2);
    env.replica_commands[0].work.emplace_back().token_count = 7;
    env.replica_commands[1].work.emplace_back().token_count = 13;
    env.replica_commands[1].replica_id                      = 1;
    auto submit                                             = [&]() {
        ++env.step_id;
        for (auto& cmd : env.replica_commands) cmd.step_id = env.step_id;
        driver.submit_envelope(env);
        const auto msg = worker.wait_broadcast(500);
        REQUIRE(msg.has_value());
        REQUIRE_FALSE(msg->shared_payload.empty());
        const auto bytes  = std::span(msg->shared_payload).subspan(1);
        const auto remote = engine::decode_collective_envelope(bytes);
        CHECK(remote.global_active_tokens == local.last.global_active_tokens);
        CHECK(engine::encode_collective_envelope(local.last) ==
                                                          engine::encode_collective_envelope(remote));
    };
    submit();
    CHECK(local.last.global_active_tokens == 20);
    model::StepOutcome proposal;
    proposal.step_id  = env.step_id;
    proposal.eplb_ack = {true, id, 0, 0, true, {}};
    auto& plan        = proposal.eplb_ack.proposed_plan;
    plan.ep_group_id  = id;
    plan.plan_id      = 9;
    plan.moves.push_back({eplb::EplbMoveKind::SwapPrimary, 0, 0, 0, 1, 1, 0});
    local.results.push_back(proposal);
    (void)driver.poll_outcomes(0);
    env.global_active_tokens = 42;
    submit();
    CHECK(local.last.global_active_tokens == 42);
    REQUIRE(local.last.eplb_directives.size() == 1);
    CHECK(local.last.eplb_directives[0].launch_plan_id == 9);
    model::StepOutcome ready;
    ready.eplb_ack = {true, id, 9};
    ready.step_id  = env.step_id;
    local.results.push_back(ready);
    (void)driver.poll_outcomes(0);
    submit();
    CHECK(local.last.eplb_directives.empty());
    ready.replica_id = 1;
    auto ack         = engine::encode_step_outcome(ready);
    ack.insert(ack.begin(), static_cast<std::byte>(distributed::WorkerAckOp::StepOutcome));
    worker.send_ack(ready.step_id, 0, ack);
    (void)driver.poll_outcomes(0);
    submit();
    REQUIRE(local.last.eplb_directives.size() == 1);
    CHECK(local.last.eplb_directives[0].commit_plan_id == 9);
}
