#include "models/qwen3_5/program/distributed_backend.h"

#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/net/http.h"
#include "ninfer/net/mux.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

enum class CtrlOp : std::uint8_t {
    Envelope        = 1,
    ReleaseSequence = 2,
    RefitWeights    = 3,
    EplbUpdate      = 4,
    Shutdown        = 5,
};

void append_u32(std::vector<std::byte>& buf, std::uint32_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 4U);
    std::memcpy(buf.data() + off, &v, 4U);
}

void append_u64(std::vector<std::byte>& buf, std::uint64_t v) {
    const std::size_t off = buf.size();
    buf.resize(off + 8U);
    std::memcpy(buf.data() + off, &v, 8U);
}

std::uint32_t read_u32(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 4U > b.size()) { throw std::runtime_error("distributed control frame truncated (u32)"); }
    std::uint32_t v = 0;
    std::memcpy(&v, b.data() + pos, 4U);
    pos += 4U;
    return v;
}

std::uint64_t read_u64(std::span<const std::byte> b, std::size_t& pos) {
    if (pos + 8U > b.size()) { throw std::runtime_error("distributed control frame truncated (u64)"); }
    std::uint64_t v = 0;
    std::memcpy(&v, b.data() + pos, 8U);
    pos += 8U;
    return v;
}

std::uint64_t now_steady_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct StepReplicaKey {
    model::StepId step_id    = 0;
    std::uint32_t replica_id = 0;
    bool operator==(const StepReplicaKey&) const noexcept = default;
};

struct StepReplicaKeyHash {
    std::size_t operator()(const StepReplicaKey& k) const noexcept {
        return std::hash<std::uint64_t>{}(k.step_id) ^
               (std::hash<std::uint32_t>{}(k.replica_id) << 1U);
    }
};

} // namespace

struct DistributedQwen35Backend::Impl {
    model::ExecutionTopology topo;
    std::uint32_t world_size = 1;
    DistributedLaunchConfig dist_cfg;

    std::unique_ptr<distributed::BootstrapCoordinator> coordinator;
    distributed::BootstrapClient local_client;
    std::unique_ptr<net::HttpServer> ctrl_server;
    std::unique_ptr<Qwen35Backend> local;

    struct RemoteRankSlot {
        std::shared_ptr<net::MuxSession> session;
        bool connected = false;
        bool closed    = false;
        std::string close_reason;
    };

    std::mutex mu;
    std::condition_variable cv;
    std::vector<RemoteRankSlot> remote_ranks; // indexed by global rank [0..W-1]
    std::deque<std::pair<std::uint32_t, model::StepOutcome>> remote_outcomes;

    std::vector<std::uint32_t> replica_member_counts;
    struct PendingRetire {
        std::uint32_t remaining      = 0;
        std::uint32_t flight_slot    = 0;
        std::uint64_t max_compute_ep = 0;
        std::uint64_t max_done_ns    = 0;
    };
    std::unordered_map<StepReplicaKey, PendingRetire, StepReplicaKeyHash> pending_retires;

    [[nodiscard]] bool is_token_authority(std::uint32_t rank,
                                          std::uint32_t replica_id) const noexcept {
        const auto& rid = topo.rank(rank);
        return rid.dp.rank == replica_id && (rid.pp.rank + 1U == rid.pp.size) &&
               rid.tp.rank == 0U && rid.pcp.rank == 0U;
    }

    Impl(const Qwen35BackendConfig& rank0_cfg, const DistributedLaunchConfig& dcfg)
        : topo(model::build_topology(rank0_cfg.parallel)),
          world_size(topo.world_size()),
          dist_cfg(dcfg),
          remote_ranks(world_size) {
        if (world_size <= 1U) {
            throw std::invalid_argument("DistributedQwen35Backend requires world_size > 1");
        }
        if (rank0_cfg.rank != 0U) {
            throw std::invalid_argument("DistributedQwen35Backend Leader must be rank 0");
        }

        const std::uint32_t dp_sz = std::max(1U, topo.config.dp_size);
        replica_member_counts.assign(dp_sz, 0U);
        for (std::uint32_t r = 0; r < world_size; ++r) {
            replica_member_counts[topo.rank(r).dp.rank] += 1U;
        }

        // 1. Start BootstrapCoordinator + Control MuxServer BEFORE connecting Rank 0
        coordinator = std::make_unique<distributed::BootstrapCoordinator>(
            dist_cfg.bootstrap_bind_host, dist_cfg.bootstrap_port, world_size,
            (topo.digest.lo ^ topo.digest.hi));
        coordinator->start();

        net::HttpServerConfig hcfg{};
        hcfg.bind_host  = dist_cfg.control_bind_host;
        hcfg.port       = dist_cfg.control_port;
        hcfg.io_threads = 2;
        ctrl_server     = std::make_unique<net::HttpServer>(
            hcfg,
            [](net::HttpRequest, std::shared_ptr<net::ResponseStream> s) {
                s->send_response(net::HttpResponse{404, "text/plain", {}, "control plane only"});
            },
            [this](std::shared_ptr<net::MuxSession> sess) { attach_remote_session(std::move(sess)); });
        ctrl_server->start();

        log::info("qwen3_5_dist", "leader started bootstrap=" + dist_cfg.bootstrap_bind_host + ":" +
                                      std::to_string(coordinator->bound_port()) +
                                      " control=" + dist_cfg.control_bind_host + ":" +
                                      std::to_string(ctrl_server->port()) +
                                      " world_size=" + std::to_string(world_size));

        // 2. Connect local Rank 0 BootstrapClient & initialize local Qwen35Backend (exchanges RDMA/NCCL endpoints!)
        local_client.connect("127.0.0.1", coordinator->bound_port(), 0U, (topo.digest.lo ^ topo.digest.hi),
                             dist_cfg.connect_timeout_ms);
        Qwen35BackendConfig cfg0 = rank0_cfg;
        cfg0.bootstrap           = &local_client;
        local                    = std::make_unique<Qwen35Backend>(cfg0);

        // 3. Wait for all remote ranks 1..W-1 to register on the control plane
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(dist_cfg.connect_timeout_ms);
        {
            std::unique_lock<std::mutex> lk(mu);
            const bool ok = cv.wait_until(lk, deadline, [&] {
                for (std::uint32_t r = 1; r < world_size; ++r) {
                    if (!remote_ranks[r].connected) { return false; }
                }
                return true;
            });
            if (!ok) {
                throw std::runtime_error("DistributedQwen35Backend: timed out waiting for remote "
                                         "worker control-plane registration");
            }
        }
        log::info("qwen3_5_dist", "all " + std::to_string(world_size) +
                                      " ranks connected and ready");
    }

    ~Impl() {
        try {
            std::vector<std::byte> bye{static_cast<std::byte>(CtrlOp::Shutdown)};
            std::lock_guard<std::mutex> lk(mu);
            for (std::uint32_t r = 1; r < world_size; ++r) {
                if (remote_ranks[r].session && remote_ranks[r].session->alive()) {
                    (void)remote_ranks[r].session->send_frame(0U, net::MuxTag::ControlBroadcast,
                                                              bye);
                    remote_ranks[r].session->close();
                }
            }
        } catch (...) {}
        local.reset();
        local_client.close();
        if (ctrl_server) { ctrl_server->stop(); }
        if (coordinator) { coordinator->stop(); }
    }

    void attach_remote_session(std::shared_ptr<net::MuxSession> sess) {
        auto rank_holder = std::make_shared<std::atomic<std::uint32_t>>(UINT32_MAX);
        sess->set_callbacks(
            [this, sess, rank_holder](net::MuxFrame frame) {
                if (frame.header.tag == net::MuxTag::Hello) {
                    if (frame.payload.size() < 4U) { return; }
                    std::size_t pos         = 0;
                    const std::uint32_t rk  = read_u32(frame.payload, pos);
                    if (rk == 0U || rk >= world_size) { return; }
                    rank_holder->store(rk, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        remote_ranks[rk].session   = sess;
                        remote_ranks[rk].connected = true;
                        remote_ranks[rk].closed    = false;
                    }
                    cv.notify_all();
                    log::info("qwen3_5_dist", "worker rank " + std::to_string(rk) +
                                                  " registered on control plane");
                    return;
                }
                if (frame.header.tag == net::MuxTag::ControlAck) {
                    const std::uint32_t rk = rank_holder->load(std::memory_order_acquire);
                    if (rk == UINT32_MAX) { return; }
                    try {
                        auto out = engine::decode_step_outcome(frame.payload);
                        std::lock_guard<std::mutex> lk(mu);
                        remote_outcomes.emplace_back(rk, std::move(out));
                    } catch (const std::exception& ex) {
                        model::StepOutcome err{};
                        err.error = std::string("decode remote outcome failed: ") + ex.what();
                        std::lock_guard<std::mutex> lk(mu);
                        remote_outcomes.emplace_back(rk, std::move(err));
                    }
                }
            },
            [this, rank_holder](std::string reason) {
                const std::uint32_t rk = rank_holder->load(std::memory_order_acquire);
                if (rk != UINT32_MAX && rk < world_size) {
                    std::lock_guard<std::mutex> lk(mu);
                    remote_ranks[rk].closed       = true;
                    remote_ranks[rk].close_reason = std::move(reason);
                }
                cv.notify_all();
            });
        sess->start();
    }

    void broadcast_frame(std::span<const std::byte> payload) {
        std::lock_guard<std::mutex> lk(mu);
        for (std::uint32_t r = 1; r < world_size; ++r) {
            if (!remote_ranks[r].session || !remote_ranks[r].session->alive()) {
                throw std::runtime_error("DistributedQwen35Backend: remote rank " +
                                         std::to_string(r) + " disconnected");
            }
            if (!remote_ranks[r].session->send_frame(0U, net::MuxTag::ControlBroadcast, payload)) {
                throw std::runtime_error("DistributedQwen35Backend: failed sending control frame to rank " +
                                         std::to_string(r));
            }
        }
    }

    void process_outcome(std::uint32_t rank, model::StepOutcome&& o,
                         std::vector<model::StepOutcome>& emit) {
        if (!o.ok()) {
            emit.push_back(std::move(o));
            return;
        }
        if (o.tokens_ready) {
            if (is_token_authority(rank, o.replica_id)) {
                model::StepOutcome tok_only = o;
                tok_only.device_retired     = false;
                emit.push_back(std::move(tok_only));
            }
        }
        if (o.device_retired) {
            const StepReplicaKey key{o.step_id, o.replica_id};
            auto it = pending_retires.find(key);
            if (it == pending_retires.end()) {
                emit.push_back(std::move(o));
                return;
            }
            auto& pr = it->second;
            pr.max_compute_ep =
                std::max(pr.max_compute_ep, o.completed_epochs.compute_epoch);
            pr.max_done_ns = std::max(pr.max_done_ns, o.completed_ns);
            if (pr.remaining > 0U) { --pr.remaining; }
            if (pr.remaining == 0U) {
                model::StepOutcome ret{};
                ret.step_id                        = o.step_id;
                ret.flight_slot                    = pr.flight_slot;
                ret.replica_id                     = o.replica_id;
                ret.completed_ns                   = pr.max_done_ns;
                ret.tokens_ready                   = false;
                ret.device_retired                 = true;
                ret.completed_epochs.compute_epoch = pr.max_compute_ep;
                pending_retires.erase(it);
                emit.push_back(std::move(ret));
            }
        }
    }
};

namespace {
Qwen35BackendConfig normalized_dist_cfg(Qwen35BackendConfig c) {
    normalize_qwen35_parallel_config(c.artifact_path, c.parallel);
    return c;
}
} // namespace

DistributedQwen35Backend::DistributedQwen35Backend(const Qwen35BackendConfig& rank0_cfg,
                                                   const DistributedLaunchConfig& dist_cfg)
    : impl_(std::make_unique<Impl>(normalized_dist_cfg(rank0_cfg), dist_cfg)) {}

DistributedQwen35Backend::~DistributedQwen35Backend() = default;

void DistributedQwen35Backend::submit_envelope(const model::CollectiveEnvelope& envelope) {
    for (const auto& rc : envelope.replica_commands) {
        const std::uint32_t cnt =
            (rc.replica_id < impl_->replica_member_counts.size())
                ? impl_->replica_member_counts[rc.replica_id]
                : 1U;
        impl_->pending_retires[StepReplicaKey{envelope.step_id, rc.replica_id}] =
            Impl::PendingRetire{cnt, envelope.flight_slot, 0U, 0U};
    }

    auto enc = engine::encode_collective_envelope(envelope);
    std::vector<std::byte> frame;
    frame.reserve(1U + enc.size());
    frame.push_back(static_cast<std::byte>(CtrlOp::Envelope));
    frame.insert(frame.end(), enc.begin(), enc.end());

    // Send to remote ranks first so network transit overlaps local Rank 0 CPU prep!
    impl_->broadcast_frame(frame);
    impl_->local->submit_envelope(envelope);
}

std::vector<model::DecisionNeeded>
DistributedQwen35Backend::poll_decisions(std::uint64_t now_ns) {
    return impl_->local->poll_decisions(now_ns);
}

void DistributedQwen35Backend::submit_decisions(const model::DecisionBatch& batch) {
    impl_->local->submit_decisions(batch);
}

std::vector<model::StepOutcome> DistributedQwen35Backend::poll_outcomes(std::uint64_t now_ns) {
    std::vector<model::StepOutcome> emit;
    auto loc = impl_->local->poll_outcomes(now_ns);
    for (auto& o : loc) { impl_->process_outcome(0U, std::move(o), emit); }

    std::deque<std::pair<std::uint32_t, model::StepOutcome>> rem;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        rem.swap(impl_->remote_outcomes);
    }
    for (auto& [rk, o] : rem) { impl_->process_outcome(rk, std::move(o), emit); }
    return emit;
}

void DistributedQwen35Backend::on_refit_weights(std::uint64_t new_weight_epoch) {
    std::vector<std::byte> frame;
    frame.push_back(static_cast<std::byte>(CtrlOp::RefitWeights));
    append_u64(frame, new_weight_epoch);
    impl_->broadcast_frame(frame);
    impl_->local->on_refit_weights(new_weight_epoch);
}

void DistributedQwen35Backend::on_eplb_update(
    std::uint64_t new_eplb_epoch,
    std::span<const std::vector<std::uint32_t>> expert_to_ranks) {
    std::vector<std::byte> frame;
    frame.push_back(static_cast<std::byte>(CtrlOp::EplbUpdate));
    append_u64(frame, new_eplb_epoch);
    append_u32(frame, static_cast<std::uint32_t>(expert_to_ranks.size()));
    for (const auto& v : expert_to_ranks) {
        append_u32(frame, static_cast<std::uint32_t>(v.size()));
        for (auto r : v) { append_u32(frame, r); }
    }
    impl_->broadcast_frame(frame);
    impl_->local->on_eplb_update(new_eplb_epoch, expert_to_ranks);
}

void DistributedQwen35Backend::on_release_sequence(std::uint32_t replica_id,
                                                   context::SequenceId seq_id) {
    std::vector<std::byte> frame;
    frame.push_back(static_cast<std::byte>(CtrlOp::ReleaseSequence));
    append_u32(frame, replica_id);
    append_u64(frame, seq_id);
    impl_->broadcast_frame(frame);
    impl_->local->on_release_sequence(replica_id, seq_id);
}

Qwen35Backend& DistributedQwen35Backend::local_backend() noexcept { return *impl_->local; }
const Qwen35Backend& DistributedQwen35Backend::local_backend() const noexcept {
    return *impl_->local;
}

int run_qwen35_worker(const Qwen35BackendConfig& worker_cfg_in,
                      const DistributedLaunchConfig& dist_cfg,
                      const std::atomic<bool>& stop_flag) {
    const Qwen35BackendConfig worker_cfg = normalized_dist_cfg(worker_cfg_in);
    const auto topo = model::build_topology(worker_cfg.parallel);
    if (worker_cfg.rank == 0U || worker_cfg.rank >= topo.world_size()) {
        throw std::invalid_argument("run_qwen35_worker: invalid worker rank");
    }

    log::info("qwen3_5_worker", "rank " + std::to_string(worker_cfg.rank) + "/" +
                                    std::to_string(topo.world_size()) +
                                    " connecting bootstrap=" + dist_cfg.bootstrap_host + ":" +
                                    std::to_string(dist_cfg.bootstrap_port));

    distributed::BootstrapClient client;
    client.connect(dist_cfg.bootstrap_host, dist_cfg.bootstrap_port, worker_cfg.rank,
                   (topo.digest.lo ^ topo.digest.hi), dist_cfg.connect_timeout_ms);

    Qwen35BackendConfig cfg = worker_cfg;
    cfg.bootstrap           = &client;
    Qwen35Backend backend(cfg);

    net::MuxClient mux_client(1);
    std::shared_ptr<net::MuxSession> sess;
    const auto dl = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(dist_cfg.connect_timeout_ms);
    while (!stop_flag.load(std::memory_order_acquire)) {
        try {
            sess = mux_client.connect(dist_cfg.bootstrap_host, dist_cfg.control_port,
                                      "/internal/mux", {}, 5000);
            break;
        } catch (const std::exception&) {
            if (std::chrono::steady_clock::now() >= dl) { throw; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    if (!sess) { return 0; }

    std::mutex qmu;
    std::condition_variable qcv;
    std::deque<std::vector<std::byte>> incoming;
    std::atomic<bool> closed{false};

    sess->set_callbacks(
        [&](net::MuxFrame frame) {
            if (frame.header.tag == net::MuxTag::ControlBroadcast) {
                {
                    std::lock_guard<std::mutex> lk(qmu);
                    incoming.push_back(std::move(frame.payload));
                }
                qcv.notify_one();
            }
        },
        [&](std::string reason) {
            log::info("qwen3_5_worker", "control session closed: " + reason);
            closed.store(true, std::memory_order_release);
            qcv.notify_one();
        });
    sess->start();

    std::vector<std::byte> hello;
    append_u32(hello, worker_cfg.rank);
    if (!sess->send_frame(0U, net::MuxTag::Hello, hello)) {
        throw std::runtime_error("run_qwen35_worker: failed sending Hello");
    }
    log::info("qwen3_5_worker", "rank " + std::to_string(worker_cfg.rank) + " ready and serving");

    std::uint64_t in_flight = 0;
    bool shutdown_rx        = false;
    while (!stop_flag.load(std::memory_order_acquire) &&
           !closed.load(std::memory_order_acquire) && !shutdown_rx) {
        std::deque<std::vector<std::byte>> batch;
        {
            std::unique_lock<std::mutex> lk(qmu);
            if (incoming.empty()) {
                const auto wait_us = (in_flight > 0U) ? std::chrono::microseconds(100)
                                                      : std::chrono::microseconds(2000);
                qcv.wait_for(lk, wait_us, [&] {
                    return !incoming.empty() || stop_flag.load(std::memory_order_acquire) ||
                           closed.load(std::memory_order_acquire);
                });
            }
            batch.swap(incoming);
        }

        for (const auto& payload : batch) {
            if (payload.empty()) { continue; }
            const auto op = static_cast<CtrlOp>(static_cast<std::uint8_t>(payload[0]));
            const auto body = std::span<const std::byte>(payload.data() + 1U, payload.size() - 1U);
            if (op == CtrlOp::Envelope) {
                auto env = engine::decode_collective_envelope(body);
                backend.submit_envelope(env);
                ++in_flight;
            } else if (op == CtrlOp::ReleaseSequence) {
                std::size_t pos        = 0;
                const auto rep_id      = read_u32(body, pos);
                const auto seq_id      = read_u64(body, pos);
                backend.on_release_sequence(rep_id, seq_id);
            } else if (op == CtrlOp::RefitWeights) {
                std::size_t pos = 0;
                backend.on_refit_weights(read_u64(body, pos));
            } else if (op == CtrlOp::EplbUpdate) {
                std::size_t pos   = 0;
                const auto epoch  = read_u64(body, pos);
                const auto num_ex = read_u32(body, pos);
                std::vector<std::vector<std::uint32_t>> table(num_ex);
                for (std::uint32_t e = 0; e < num_ex; ++e) {
                    const auto cnt = read_u32(body, pos);
                    table[e].resize(cnt);
                    for (std::uint32_t j = 0; j < cnt; ++j) { table[e][j] = read_u32(body, pos); }
                }
                backend.on_eplb_update(epoch, table);
            } else if (op == CtrlOp::Shutdown) {
                shutdown_rx = true;
                break;
            }
        }

        auto outs = backend.poll_outcomes(now_steady_ns());
        for (const auto& o : outs) {
            if (o.device_retired && in_flight > 0U) { --in_flight; }
            auto bytes = engine::encode_step_outcome(o);
            (void)sess->send_frame(0U, net::MuxTag::ControlAck, bytes);
        }
    }

    sess->close();
    client.close();
    return 0;
}

} // namespace ninfer::models::qwen3_5
