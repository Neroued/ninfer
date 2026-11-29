#include "distributed/topology.h"
#include "distributed/transport.h"
#include "runtime/domain/execution_domain.h"
#include "runtime/executor/distributed_executor.h"
#include "runtime/executor/worker_loop.h"
#include "runtime/router/cluster_router.h"

#include <sys/socket.h>

#include <atomic>
#include <chrono>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
namespace dist   = ninfer::distributed;
namespace wire   = dist::wire;
namespace rt     = ninfer::runtime;
namespace domain = ninfer::runtime::domain;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Per-replica AF_UNIX socket group mirroring distributed::ReplicaGroup.
class ReplicaSocketGroup {
public:
    ReplicaSocketGroup(dist::ExecutionTopology topology, std::vector<dist::RankId> ranks,
                       std::uint64_t epoch)
        : topology_(std::move(topology)), ranks_(std::move(ranks)), epoch_(epoch) {}

    void attach(dist::RankId rank, dist::Socket socket) { transport_.add(rank, std::move(socket)); }
    void start() { transport_.start(); }

    void reserve_control_capacity(const dist::TransportLimits& limits) {
        transport_.reserve_capacity(limits);
    }

    bool try_send(std::span<const dist::OutgoingMessage> messages,
                  dist::Traffic traffic = dist::Traffic::Work) {
        return transport_.try_send(messages, traffic);
    }

    std::optional<dist::IncomingMessage> poll() {
        while (auto ev = transport_.poll()) {
            if (auto* st = std::get_if<dist::PeerStatus>(&*ev)) {
                if (!st->stopped) throw std::runtime_error("worker disconnected: " + st->error);
                continue;
            }
            return std::move(std::get<dist::IncomingMessage>(*ev));
        }
        return std::nullopt;
    }

    void progress() {
        const auto err = transport_.failure();
        if (!err.empty()) throw std::runtime_error(err);
    }

    int poll_fd() const noexcept { return transport_.poll_fd(); }
    void wait(std::chrono::milliseconds timeout) const { transport_.wait(timeout); }
    const dist::ExecutionTopology& topology() const noexcept { return topology_; }
    std::span<const dist::RankId> controlled_ranks() const noexcept { return ranks_; }
    std::uint64_t epoch() const noexcept { return epoch_; }
    std::chrono::milliseconds shutdown_timeout() const noexcept { return std::chrono::seconds(5); }

    void shutdown() {
        auto msg = std::make_shared<wire::Message>(wire::Message{wire::Kind::Shutdown, epoch_, {}});
        std::vector<dist::OutgoingMessage> sends;
        for (auto r : ranks_) sends.push_back({r, msg});
        (void)transport_.try_send(sends, dist::Traffic::Continuation);
        const auto until    = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        std::size_t stopped = 0;
        while (stopped < ranks_.size() && std::chrono::steady_clock::now() < until) {
            if (auto incoming = poll()) {
                if (incoming->message.kind == wire::Kind::Stopped) ++stopped;
            } else {
                transport_.wait(std::chrono::milliseconds(10));
            }
        }
        transport_.close();
    }

    void fail(std::string_view) noexcept { transport_.close(); }

private:
    dist::ExecutionTopology topology_;
    std::vector<dist::RankId> ranks_;
    std::uint64_t epoch_;
    dist::Transport transport_;
};

class SocketWorkerConn {
public:
    SocketWorkerConn(dist::WorkerBootstrap boot, dist::ExecutionTopology topology,
                     dist::Socket socket)
        : bootstrap_(std::move(boot)), topology_(std::move(topology)) {
        transport_.add(0, std::move(socket));
        transport_.start();
    }

    const dist::WorkerBootstrap& bootstrap() const noexcept { return bootstrap_; }
    const dist::ExecutionTopology& topology() const noexcept { return topology_; }
    void reserve_control_capacity(const dist::TransportLimits& limits) {
        transport_.reserve_capacity(limits);
    }
    void send(wire::Kind kind, wire::Bytes payload = {}, bool continuation = true) {
        if (!try_send(kind, std::move(payload), continuation))
            throw std::runtime_error("worker socket queue full");
    }
    bool try_send(wire::Kind kind, wire::Bytes payload, bool continuation) {
        const std::array msgs{dist::OutgoingMessage{
            0, std::make_shared<wire::Message>(
                   wire::Message{kind, bootstrap_.epoch, std::move(payload)})}};
        return transport_.try_send(msgs,
                                   continuation ? dist::Traffic::Continuation : dist::Traffic::Work);
    }
    bool try_send_telemetry(wire::Kind kind, wire::Bytes payload) {
        const std::array msgs{dist::OutgoingMessage{
            0, std::make_shared<wire::Message>(
                   wire::Message{kind, bootstrap_.epoch, std::move(payload)})}};
        return transport_.try_send(msgs, dist::Traffic::Telemetry);
    }
    std::optional<wire::Message> poll() {
        while (auto ev = transport_.poll()) {
            if (auto* st = std::get_if<dist::PeerStatus>(&*ev)) {
                if (!st->stopped) throw std::runtime_error("coordinator closed: " + st->error);
                continue;
            }
            return std::move(std::get<dist::IncomingMessage>(*ev).message);
        }
        return std::nullopt;
    }
    void wait(std::chrono::milliseconds timeout) const { transport_.wait(timeout); }
    void shutdown() {
        send(wire::Kind::Stopped);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (transport_.sending() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        transport_.close();
    }
    void fail(std::string_view) noexcept { transport_.close(); }

    struct StubDevice {
        struct Properties {
            std::string name;
        };
        Properties properties() const { return {}; }
        Device device() const noexcept { return {}; }
    };

    struct StubCommunication {
        void reset_statistics() {}
        void set_active(bool) noexcept {}
        void check() {}
        std::vector<CommunicationStatistics> statistics() const { return {}; }
        void observe_totals(CommunicationWork&, CommunicationWork&) const noexcept {}
    };

    StubDevice& device() noexcept { return device_; }
    StubCommunication& communication() noexcept { return communication_; }

private:
    dist::WorkerBootstrap bootstrap_;
    dist::ExecutionTopology topology_;
    dist::Transport transport_;
    StubDevice device_;
    StubCommunication communication_;
};

struct StepWork {
    domain::StepMode mode     = domain::StepMode::Idle;
    std::uint32_t token_budget = 0;
    bool use_graph            = false;
    bool auto_retire          = false;
};

struct StepResult {
    std::uint32_t processed_tokens = 0;
};

struct StepCommit {
    std::uint32_t accepted = 1;
};

struct StepTypes {
    using Work   = StepWork;
    using Result = StepResult;
    using Commit = StepCommit;
    static ExecutionWork describe_work(const Work& w) {
        return {w.mode == domain::StepMode::Prefill ? ExecutionKind::Prefill : ExecutionKind::Decode,
                1, 1, std::max(1U, w.token_budget)};
    }
};

struct StepCodec {
    std::vector<dist::RankId> replica_ranks;
    dist::RankId result_rank = 0;

    rt::protocol::ControlBudget control_budget() const noexcept {
        return {2048, 2048, 2048, 1024, 2048, 65536};
    }
    bool is_auto_retire(const StepWork& w) const noexcept { return w.auto_retire; }
    void validate_work(const StepWork&, rt::FrameKind) const {}
    rt::protocol::Scope scope(const StepWork&, const dist::ExecutionTopology&) const {
        return {replica_ranks, result_rank};
    }
    void encode_work(wire::Encoder& out, const StepWork& w, dist::RankId) const {
        out.u8(static_cast<std::uint8_t>(w.mode));
        out.u32(w.token_budget);
        out.boolean(w.use_graph);
        out.boolean(w.auto_retire);
    }
    StepWork decode_work(wire::Decoder& in) const {
        return {static_cast<domain::StepMode>(in.u8()), in.u32(), in.boolean(), in.boolean()};
    }
    void encode_result(wire::Encoder& out, const StepResult& r) const {
        out.u32(r.processed_tokens);
    }
    StepResult decode_result(wire::Decoder& in) const { return {in.u32()}; }
    void encode_commit(wire::Encoder& out, const StepCommit& c, dist::RankId) const {
        out.u32(c.accepted);
    }
    StepCommit decode_commit(wire::Decoder& in) const { return {in.u32()}; }
    void validate_decision(const StepWork&, const rt::DecisionRequest&,
                           const rt::DecisionInput&) const {}
    void validate_commit(const StepWork&, const StepResult&, const StepCommit&) const {}
    StepResult merge_context_results(const rt::protocol::Scope&,
                                     const std::vector<std::optional<StepResult>>&) const {
        return {};
    }
    void bind_input_storage(MemorySpan) {}
    std::optional<std::uint64_t> receive_input(wire::Kind, std::span<const std::byte>) {
        throw std::logic_error("execution codec has no input resources");
    }
};

// Minimal worker-side program verifying collective step execution and auto_retire ZeroSource.
class StepWorkerProgram {
public:
    rt::ExecutionCapacity capacity() const noexcept { return {2, 1}; }
    void validate_work(const StepWork&, rt::FrameKind) const {}
    MemorySpan input_storage() const noexcept { return {}; }
    bool can_commit(rt::ExecutionTicket) const noexcept { return false; }

    void start(rt::ExecutionRequest<StepTypes>&& req) {
        ++started_steps_;
        if (req.work.mode == domain::StepMode::ZeroSource) ++zero_source_steps_;
        if (req.work.auto_retire) {
            // Lightweight ZeroSource retires directly with ZERO ResultReady/Commit RTT!
            events_.emplace_back(rt::DeviceRetired{req.ticket, req.command});
            return;
        }
        pending_commit_[req.ticket.id] = req.ticket;
        events_.emplace_back(rt::ResultReady<StepTypes>{req.ticket, {req.work.token_budget}});
    }

    void validate_decision(rt::ExecutionTicket, const rt::DecisionInput&) const {}
    void supply(rt::ExecutionTicket, rt::CommandSequence, rt::DecisionInput&&) {}
    void prepare_commit(rt::ExecutionTicket, StepCommit&) const {}
    void commit(rt::ExecutionTicket ticket, rt::CommandSequence cmd, StepCommit&&) {
        pending_commit_.erase(ticket.id);
        events_.emplace_back(rt::DeviceRetired{ticket, cmd});
    }
    bool can_discard(rt::ExecutionTicket) const { return true; }
    void discard(rt::ExecutionTicket ticket, rt::CommandSequence cmd) {
        pending_commit_.erase(ticket.id);
        events_.emplace_back(rt::DeviceRetired{ticket, cmd});
    }
    std::optional<rt::ExecutionEvent<StepTypes>> poll() {
        if (events_.empty()) return std::nullopt;
        auto ev = std::move(events_.front());
        events_.pop_front();
        return ev;
    }
    void drain() {}
    RankMemoryUsage observe_resources() const { return {}; }
    void reset_measurement_peaks() noexcept {}

    std::uint32_t started_steps() const noexcept { return started_steps_.load(); }
    std::uint32_t zero_source_steps() const noexcept { return zero_source_steps_.load(); }

private:
    std::map<std::uint64_t, rt::ExecutionTicket> pending_commit_;
    std::deque<rt::ExecutionEvent<StepTypes>> events_;
    std::atomic<std::uint32_t> started_steps_{0};
    std::atomic<std::uint32_t> zero_source_steps_{0};
};

struct DispatchReq {
    std::uint64_t id             = 0;
    std::uint32_t prefill_tokens = 0;
    std::uint32_t decode_steps   = 0;
};

using ReplicaExec = rt::DistributedExecutor<StepTypes, StepCodec, ReplicaSocketGroup>;

// Real ReplicaStateOwner connecting ExecutionDomain -> DistributedExecutor -> WorkerLoop sockets!
class SocketReplicaOwner {
public:
    SocketReplicaOwner(std::uint32_t replica_id, std::unique_ptr<ReplicaExec> exec,
                       rt::ClusterRouter& router)
        : replica_id_(replica_id), exec_(std::move(exec)), router_(router) {}

    ~SocketReplicaOwner() {
        if (exec_) exec_->drain();
    }

    std::uint32_t replica_id() const noexcept { return replica_id_; }
    int poll_fd() const noexcept { return exec_->poll_fd(); }
    bool failed() const noexcept { return failed_ || exec_->failed(); }
    std::string failure_reason() const { return failure_reason_; }

    void on_dispatch(DispatchReq req) {
        active_.push_back(req);
        router_.mark_bound(req.id);
    }

    void on_cancel(std::uint64_t id) {
        if (std::erase_if(active_, [&](const DispatchReq& r) { return r.id == id; }))
            (void)router_.on_resident_freed(replica_id_, id, true);
    }

    void on_domain_failed(std::string_view reason) {
        failed_         = true;
        failure_reason_ = std::string(reason);
        exec_->fail(failure_reason_);
        active_.clear();
    }

    bool poll_and_process() {
        bool any = false;
        while (auto ev = exec_->poll()) {
            any = true;
            if (const auto* fail = std::get_if<rt::ExecutionFailed>(&*ev)) {
                failed_         = true;
                failure_reason_ = fail->message;
                return true;
            }
            if (const auto* ready = std::get_if<rt::ResultReady<StepTypes>>(&*ev)) {
                require(in_flight_mode_.has_value() && *in_flight_mode_ != domain::StepMode::ZeroSource,
                        "ZeroSource auto_retire frame unexpectedly emitted ResultReady!");
                const auto mode = *in_flight_mode_;
                if (mode == domain::StepMode::Prefill) {
                    for (auto& r : active_) {
                        if (r.prefill_tokens > 0) {
                            r.prefill_tokens -=
                                std::min(r.prefill_tokens, ready->result.processed_tokens);
                            break;
                        }
                    }
                } else if (mode == domain::StepMode::Decode) {
                    for (auto it = active_.begin(); it != active_.end();) {
                        if (it->prefill_tokens == 0 && it->decode_steps > 0) {
                            if (--it->decode_steps == 0) {
                                const auto id = it->id;
                                ++completed_;
                                it = active_.erase(it);
                                (void)router_.on_resident_freed(replica_id_, id, true);
                                continue;
                            }
                        }
                        ++it;
                    }
                }
                (void)exec_->commit(ready->ticket, {1});
                // Non-lockstep stream readiness: once Commit is queued, local stream order is ready!
                stream_ready_ = true;
            } else if (std::holds_alternative<rt::DeviceRetired>(*ev)) {
                in_flight_mode_.reset();
                stream_ready_ = true;
            }
        }
        return any;
    }

    domain::ReplicaStepOffer collect_step_offer() const {
        domain::ReplicaStepOffer o;
        o.replica_id         = replica_id_;
        o.free_compute_slots = in_flight_mode_ ? 0 : 1;
        o.stream_order_ready = stream_ready_ && !in_flight_mode_;
        std::uint32_t dec_rows = 0, pf_seqs = 0, pf_toks = 0;
        for (const auto& r : active_) {
            if (r.prefill_tokens > 0) {
                ++pf_seqs;
                pf_toks += r.prefill_tokens;
            } else if (r.decode_steps > 0) {
                ++dec_rows;
            }
        }
        if (dec_rows) o.decode = domain::DecodeOffer{dec_rows, 2, {1, 2, 4, 8}, true, {}};
        if (pf_seqs)
            o.prefill = domain::PrefillOffer{pf_seqs, pf_toks, 1024, 128, false, true, {}, {}};
        return o;
    }

    void materialize_and_submit(const domain::ReplicaStepDecision& d) {
        auto res = exec_->try_reserve(rt::FrameKind::Compute);
        require(res.has_value(), "failed to reserve compute frame on socket executor");
        in_flight_mode_ = d.mode;
        stream_ready_   = false;
        StepWork work;
        work.mode         = d.mode;
        work.token_budget = d.prefill_token_budget ? d.prefill_token_budget : 1U;
        work.use_graph    = d.use_cuda_graph;
        work.auto_retire  = d.auto_retire;
        (void)exec_->submit(std::move(*res), work);
    }

    std::optional<std::chrono::steady_clock::time_point> next_deadline() const {
        return std::nullopt;
    }

    std::uint32_t completed() const noexcept { return completed_; }

private:
    std::uint32_t replica_id_ = 0;
    std::unique_ptr<ReplicaExec> exec_;
    rt::ClusterRouter& router_;
    std::vector<DispatchReq> active_;
    std::optional<domain::StepMode> in_flight_mode_;
    bool stream_ready_       = true;
    std::uint32_t completed_ = 0;
    bool failed_             = false;
    std::string failure_reason_;
};

void test_4replica_coupled_ep_socket_e2e() {
    // Real 4-replica dp4+tp1+ep4 topology: 4 independent per-replica Transports + 4 WorkerLoop
    // threads driven by ONE ExecutionDomain epoll Reactor thread and ONE ClusterRouter!
    DeploymentOptions dep;
    dep.control_host = "127.0.0.1";
    dep.parallel     = {.tp = 1, .ep = 4, .dp = 4, .pp = 1, .adp = 1};
    dep.nodes        = {{0, {}, "/worker", "/model.ninfer", {}}};
    dep.ranks        = {{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}};
    auto topology    = dist::build_cluster_topology(dep);
    require(topology.replicas.size() == 4 && topology.domains.size() == 1 &&
                topology.domains[0].coupled_ep,
            "dp4+tp1+ep4 topology mismatch");

    constexpr std::uint64_t kEpoch = 9001;
    std::array<std::unique_ptr<StepWorkerProgram>, 4> programs;
    std::array<std::thread, 4> worker_threads;
    std::array<std::string, 4> worker_errors;
    std::vector<std::unique_ptr<SocketReplicaOwner>> owners;

    std::vector<rt::ReplicaTopologyDescriptor> router_descs;
    for (std::uint32_t r = 0; r < 4; ++r)
        router_descs.push_back({r, 0, 0, 8, true});
    rt::ClusterRouter router(router_descs, 16);

    for (std::uint32_t r = 0; r < 4; ++r) {
        int fds[2];
        require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, fds) == 0,
                "socketpair failed");
        auto group = std::make_unique<ReplicaSocketGroup>(topology, std::vector<dist::RankId>{r},
                                                          kEpoch);
        group->attach(r, dist::Socket(fds[0]));
        group->start();

        programs[r] = std::make_unique<StepWorkerProgram>();
        dist::Socket wsock(fds[1]);
        worker_threads[r] = std::thread([&, r, ws = std::move(wsock)]() mutable {
            try {
                dist::WorkerBootstrap boot;
                boot.epoch    = kEpoch;
                boot.identity = topology.rank(r);
                SocketWorkerConn conn(boot, topology, std::move(ws));
                StepCodec codec{{r}, r};
                rt::WorkerLoop<StepTypes, StepWorkerProgram, StepCodec, SocketWorkerConn> loop(
                    conn, *programs[r], codec);
                while (loop.advance()) loop.wait_next(std::chrono::milliseconds(50));
                conn.shutdown();
            } catch (const std::exception& e) { worker_errors[r] = e.what(); }
        });

        auto exec = std::make_unique<ReplicaExec>(std::move(group), rt::ExecutionCapacity{2, 1},
                                                  StepCodec{{r}, r}, 8);
        owners.push_back(std::make_unique<SocketReplicaOwner>(r, std::move(exec), router));
    }

    {
        domain::ExecutionDomain<SocketReplicaOwner, DispatchReq>::Config dcfg;
        dcfg.domain_id                            = 0;
        dcfg.failure_domain_id                    = 0;
        dcfg.planner.replica_count                = 4;
        dcfg.planner.coupled_ep                   = true;
        dcfg.planner.cross_replica_prefill_budget = 512;

        domain::ExecutionDomain<SocketReplicaOwner, DispatchReq> exec_domain(
            dcfg, std::move(owners), &router);

        // Route 10 mixed requests (some long Prefill, some Decode-heavy; leaves some replicas
        // briefly idle so real auto_retire ZeroSource packets traverse AF_UNIX sockets!).
        for (std::uint64_t id = 1; id <= 10; ++id) {
            const auto decision = router.admit_and_route({id, 1024, 16, false, {}});
            require(decision.kind == rt::RouteOutcomeKind::Assigned, "routing failed");
            exec_domain.dispatch(decision.replica_id,
                                 DispatchReq{id, id <= 2 ? 1536U : 512U, id % 2 ? 6U : 10U});
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (router.stats().active_outstanding > 0 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(router.stats().active_outstanding == 0,
                "4-replica coupled-EP socket ExecutionDomain timed out draining requests");

        std::uint32_t completed = 0;
        domain::DomainPlannerStats stats{};
        exec_domain.run_on_reactor([&](std::span<std::unique_ptr<SocketReplicaOwner>> reps,
                                       const domain::DomainPlannerStats& st) {
            for (const auto& rep : reps) completed += rep->completed();
            stats = st;
        });
        require(completed == 10, "not all 10 requests completed over real sockets");
        // All 4 coupled EP worker ranks MUST execute the EXACT same number of collective steps!
        const auto s0 = programs[0]->started_steps();
        require(s0 > 0 && programs[1]->started_steps() == s0 &&
                    programs[2]->started_steps() == s0 && programs[3]->started_steps() == s0,
                "coupled EP workers diverged in collective step count!");
        std::uint32_t total_zeros = 0;
        for (const auto& p : programs) total_zeros += p->zero_source_steps();
        std::cout << "socket_4replica_e2e: completed=" << completed << " collective_steps=" << s0
                  << " hybrid=" << stats.hybrid_steps << " graph_decode=" << stats.graph_decode_steps
                  << " auto_retire_zero_sources=" << total_zeros << "\n";
    }

    for (auto& t : worker_threads) t.join();
    for (std::uint32_t r = 0; r < 4; ++r)
        require(worker_errors[r].empty(), "worker thread exited with error");
}

} // namespace

int main() {
    try {
        test_4replica_coupled_ep_socket_e2e();
        std::cout << "PASS S1+S2 end-to-end 4-replica coupled-EP socket ExecutionDomain\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
