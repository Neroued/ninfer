#include "distributed/topology.h"
#include "distributed/transport.h"
#include "runtime/domain/reactor.h"
#include "runtime/executor/distributed_executor.h"
#include "runtime/executor/worker_loop.h"

#include <sys/resource.h>
#include <sys/socket.h>

#include <atomic>
#include <chrono>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
namespace dist = ninfer::distributed;
namespace wire = dist::wire;
namespace rt   = ninfer::runtime;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

double process_cpu_seconds() {
    rusage usage{};
    require(::getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1.0e-6;
}

// Real AF_UNIX socketpair-backed coordinator channel satisfying DistributedExecutor's Group concept.
class SocketGroup {
public:
    SocketGroup(dist::ExecutionTopology topology, std::uint64_t epoch)
        : topology_(std::move(topology)), epoch_(epoch) {
        for (const auto& r : topology_.ranks) ranks_.push_back(r.rank);
    }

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
                if (!st->stopped) throw std::runtime_error("peer status: " + st->error);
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
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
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

// Real AF_UNIX socketpair-backed worker connection satisfying WorkerLoop's Connection concept.
class SocketWorkerConnection {
public:
    SocketWorkerConnection(dist::WorkerBootstrap boot, dist::ExecutionTopology topology,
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
                if (!st->stopped) throw std::runtime_error("coordinator disconnected: " + st->error);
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

struct Work {
    std::uint32_t tag      = 0;
    std::uint32_t delay_ms = 0;
    bool needs_decision    = false;
    bool auto_retire       = false;
    std::uint32_t post_supply_ms = 0;
};

struct Result {
    std::uint32_t tag = 0;
};

struct Commit {
    std::uint32_t accepted = 1;
};

struct Types {
    using Work   = ::Work;
    using Result = ::Result;
    using Commit = ::Commit;

    static ExecutionWork describe_work(const Work&) { return {ExecutionKind::Decode, 1, 1, 1}; }
};

struct Codec {
    rt::protocol::ControlBudget control_budget() const noexcept {
        return {4096, 4096, 4096, 1024, 4096, 65536};
    }

    bool is_auto_retire(const Work& w) const noexcept { return w.auto_retire; }

    void validate_work(const Work&, rt::FrameKind) const {}

    rt::protocol::Scope scope(const Work&, const dist::ExecutionTopology& topology) const {
        rt::protocol::Scope s{{}, topology.output_rank};
        for (const auto& r : topology.ranks) s.owners.push_back(r.rank);
        return s;
    }

    void encode_work(wire::Encoder& out, const Work& w, dist::RankId) const {
        out.u32(w.tag);
        out.u32(w.delay_ms);
        out.boolean(w.needs_decision);
        out.boolean(w.auto_retire);
        out.u32(w.post_supply_ms);
    }

    Work decode_work(wire::Decoder& in) const {
        return {in.u32(), in.u32(), in.boolean(), in.boolean(), in.u32()};
    }

    void encode_result(wire::Encoder& out, const Result& r) const { out.u32(r.tag); }
    Result decode_result(wire::Decoder& in) const { return {in.u32()}; }
    void encode_commit(wire::Encoder& out, const Commit& c, dist::RankId) const {
        out.u32(c.accepted);
    }
    Commit decode_commit(wire::Decoder& in) const { return {in.u32()}; }
    void validate_decision(const Work&, const rt::DecisionRequest&, const rt::DecisionInput&) const {}
    void validate_commit(const Work&, const Result&, const Commit&) const {}
    Result merge_context_results(const rt::protocol::Scope&,
                                 const std::vector<std::optional<Result>>&) const {
        return {};
    }
    void bind_input_storage(MemorySpan) {}
    std::optional<std::uint64_t> receive_input(wire::Kind, std::span<const std::byte>) {
        throw std::logic_error("execution codec has no input resources");
    }
};

class MultiFlightProgram {
public:
    explicit MultiFlightProgram(dist::RankId rank) : rank_(rank), compute_(3), context_(1) {}

    rt::ExecutionCapacity capacity() const noexcept { return {3, 1}; }
    void validate_work(const Work&, rt::FrameKind) const {}
    MemorySpan input_storage() const noexcept { return {}; }
    bool can_commit(rt::ExecutionTicket) const noexcept { return false; }

    void start(rt::ExecutionRequest<Types>&& req) {
        auto& f = slot(req.ticket.frame);
        require(f.phase == Phase::Empty, "slot already busy");
        {
            std::lock_guard lock(order_mutex_);
            started_tags_.push_back(req.work.tag);
        }
        f.req       = std::move(req);
        f.command   = f.req.command;
        f.phase     = Phase::Running;
        f.ready_at  = std::chrono::steady_clock::now() +
                      std::chrono::milliseconds(rank_ == 1 ? f.req.work.delay_ms : 0);
    }

    void validate_decision(rt::ExecutionTicket, const rt::DecisionInput&) const {}

    void supply(rt::ExecutionTicket ticket, rt::CommandSequence command, rt::DecisionInput&& input) {
        auto& f   = find(ticket);
        f.command = command;
        f.phase   = Phase::AfterSupply;
        f.ready_at =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(f.req.work.post_supply_ms);
        events_.emplace_back(rt::DecisionConsumed{ticket, input.stage, {{0, 4}}});
    }

    void prepare_commit(rt::ExecutionTicket ticket, Commit&) const {
        const auto& f = const_cast<MultiFlightProgram*>(this)->find(ticket);
        require(f.phase == Phase::Result, "commit before Result");
    }

    void commit(rt::ExecutionTicket ticket, rt::CommandSequence command, Commit&&) {
        auto& f    = find(ticket);
        f.command  = command;
        f.phase    = Phase::Retiring;
        f.ready_at = std::chrono::steady_clock::now();
    }

    bool can_discard(rt::ExecutionTicket ticket) const {
        const auto& f = const_cast<MultiFlightProgram*>(this)->find(ticket);
        // Collective-safe: allow discard in Decision (BeforeSupply) or Result (AfterSupply done).
        return f.phase == Phase::Decision || f.phase == Phase::Result;
    }

    void discard(rt::ExecutionTicket ticket, rt::CommandSequence command) {
        auto& f    = find(ticket);
        require(can_discard(ticket), "discard called at unsafe collective stage");
        f.command  = command;
        f.phase    = Phase::Retiring;
        f.ready_at = std::chrono::steady_clock::now();
    }

    std::optional<rt::ExecutionEvent<Types>> poll() {
        const auto now = std::chrono::steady_clock::now();
        for (auto* vec : {&compute_, &context_}) {
            for (auto& f : *vec) {
                if (f.phase == Phase::Empty || f.phase == Phase::Decision ||
                    f.phase == Phase::Result || now < f.ready_at)
                    continue;
                if (f.phase == Phase::Retiring) {
                    events_.emplace_back(rt::DeviceRetired{f.req.ticket, f.command});
                    f = {};
                    continue;
                }
                if (f.phase == Phase::Running && f.req.work.auto_retire) {
                    // Direct auto_retire retirement with zero ResultReady / Commit RTT.
                    events_.emplace_back(rt::DeviceRetired{f.req.ticket, f.command});
                    f = {};
                    continue;
                }
                if (f.phase == Phase::Running && f.req.work.needs_decision) {
                    f.phase = Phase::Decision;
                    events_.emplace_back(rt::DecisionNeeded{f.req.ticket, {0, 32, {{0, {}}}}});
                    continue;
                }
                f.phase = Phase::Result;
                events_.emplace_back(rt::ResultReady<Types>{f.req.ticket, {f.req.work.tag}});
            }
        }
        if (events_.empty()) return std::nullopt;
        auto ev = std::move(events_.front());
        events_.pop_front();
        return ev;
    }

    void drain() {}
    RankMemoryUsage observe_resources() const { return {}; }
    void reset_measurement_peaks() noexcept {}

    std::vector<std::uint32_t> started_tags() const {
        std::lock_guard lock(order_mutex_);
        return started_tags_;
    }

private:
    enum class Phase { Empty, Running, Decision, AfterSupply, Result, Retiring };

    struct Slot {
        rt::ExecutionRequest<Types> req;
        rt::CommandSequence command;
        Phase phase = Phase::Empty;
        std::chrono::steady_clock::time_point ready_at{};
    };

    Slot& slot(rt::FrameId id) {
        return (id.kind == rt::FrameKind::Compute ? compute_ : context_).at(id.index);
    }

    Slot& find(rt::ExecutionTicket ticket) {
        auto& s = slot(ticket.frame);
        require(s.phase != Phase::Empty && s.req.ticket == ticket, "stale program ticket");
        return s;
    }

    dist::RankId rank_;
    std::vector<Slot> compute_, context_;
    std::deque<rt::ExecutionEvent<Types>> events_;
    mutable std::mutex order_mutex_;
    std::vector<std::uint32_t> started_tags_;
};

void test_hol_free_out_of_order_and_auto_retire() {
    DeploymentOptions dep;
    dep.control_host = "127.0.0.1";
    dep.parallel     = {.tp = 2, .ep = 2, .dp = 1, .pp = 1, .adp = 1};
    dep.nodes        = {{0, {}, "/worker", "/model.ninfer", {}}};
    dep.ranks        = {{0, 0, 0}, {1, 0, 1}};
    auto topology    = dist::build_cluster_topology(dep);

    constexpr std::uint64_t kEpoch = 777;
    auto group                     = std::make_unique<SocketGroup>(topology, kEpoch);
    std::array<dist::Socket, 2> worker_sockets;
    for (std::uint32_t r = 0; r < 2; ++r) {
        int fds[2];
        require(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, fds) == 0,
                "socketpair failed");
        group->attach(r, dist::Socket(fds[0]));
        worker_sockets[r] = dist::Socket(fds[1]);
    }
    group->start();

    std::array<std::unique_ptr<MultiFlightProgram>, 2> programs;
    std::array<std::atomic<bool>, 2> worker_needs_poll{false, false};
    std::array<std::string, 2> worker_errors;
    std::array<std::thread, 2> threads;
    for (std::uint32_t r = 0; r < 2; ++r) {
        programs[r] = std::make_unique<MultiFlightProgram>(r);
        threads[r]  = std::thread([&, r]() {
            try {
                dist::WorkerBootstrap boot;
                boot.epoch    = kEpoch;
                boot.identity = topology.rank(r);
                SocketWorkerConnection conn(boot, topology, std::move(worker_sockets[r]));
                rt::WorkerLoop<Types, MultiFlightProgram, Codec, SocketWorkerConnection> loop(
                    conn, *programs[r], Codec{});
                while (loop.advance()) {
                    worker_needs_poll[r].store(loop.needs_device_poll(), std::memory_order_release);
                    loop.wait_next(std::chrono::milliseconds(50));
                }
                conn.shutdown();
            } catch (const std::exception& e) { worker_errors[r] = e.what(); }
        });
    }

    rt::DistributedExecutor<Types, Codec, SocketGroup> exec(std::move(group), {3, 1}, Codec{}, 4);
    rt::EventReactor reactor;
    reactor.add_fd(exec.poll_fd(), 1);

    struct CleanupGuard {
        rt::EventReactor& reactor;
        rt::DistributedExecutor<Types, Codec, SocketGroup>& exec;
        std::array<std::thread, 2>& threads;
        bool active = true;
        ~CleanupGuard() {
            if (!active) return;
            reactor.remove_fd(exec.poll_fd());
            exec.fail("test aborted");
            for (auto& t : threads)
                if (t.joinable()) t.join();
        }
    } guard{reactor, exec, threads};

    const auto next_event = [&]() -> rt::ExecutionEvent<Types> {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < until) {
            if (auto ev = exec.poll()) return std::move(*ev);
            (void)reactor.wait(std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
        }
        throw std::runtime_error("timed out waiting for execution event");
    };

    // === 1. HOL-Free Test: Ticket 1 stalls in Phase::Decision while Tickets 2 & 3 complete! ===
    auto r1       = exec.try_reserve(rt::FrameKind::Compute);
    const auto t1 = exec.submit(std::move(*r1), Work{.tag = 101, .needs_decision = true});
    {
        const auto ev = next_event();
        require(std::holds_alternative<rt::DecisionNeeded>(ev) &&
                    std::get<rt::DecisionNeeded>(ev).ticket == t1,
                "expected DecisionNeeded for Ticket 1");
    }
    // Give workers a brief moment to settle in Phase::Decision and drain any initial telemetry.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(!exec.poll().has_value(), "unexpected event while settled in Phase::Decision");
    require(!worker_needs_poll[0].load(std::memory_order_acquire) &&
                !worker_needs_poll[1].load(std::memory_order_acquire),
            "WorkerLoop must NOT spin-poll GPU while waiting on Host Decision!");

    // Measure idle CPU across a full 150ms window while Ticket 1 is blocked on Host Decision.
    const double cpu_before = process_cpu_seconds();
    const auto t_idle0      = std::chrono::steady_clock::now();
    const auto idle_until   = t_idle0 + std::chrono::milliseconds(150);
    while (std::chrono::steady_clock::now() < idle_until) {
        (void)reactor.wait(idle_until);
        require(!exec.poll().has_value(),
                "unexpected execution event while waiting on Host Decision");
    }
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_idle0).count();
    require(wall >= 0.14, "idle wait window returned prematurely");
    const double cpu_pct = (process_cpu_seconds() - cpu_before) / wall * 100.0;
    std::cout << "worker_decision_wait_cpu_pct=" << cpu_pct << "%\n";
    require(cpu_pct < 1.0, "idle/decision-waiting coordinator+workers burned CPU");

    // Now submit Ticket 2 and Ticket 3 while Ticket 1 STILL has no Supply!
    auto r2       = exec.try_reserve(rt::FrameKind::Compute);
    auto r3       = exec.try_reserve(rt::FrameKind::Compute);
    const auto t2 = exec.submit(std::move(*r2), Work{.tag = 102});
    const auto t3 = exec.submit(std::move(*r3), Work{.tag = 103});

    std::map<std::uint64_t, bool> retired;
    while (!retired[t2.id] || !retired[t3.id]) {
        const auto ev = next_event();
        if (const auto* res = std::get_if<rt::ResultReady<Types>>(&ev)) {
            require(res->ticket == t2 || res->ticket == t3, "unexpected result while t1 stalled");
            (void)exec.commit(res->ticket, {1});
        } else if (const auto* ret = std::get_if<rt::DeviceRetired>(&ev)) {
            retired[ret->ticket.id] = true;
        } else {
            throw std::runtime_error("unexpected event during HOL-free test");
        }
    }
    require(retired[t2.id] && retired[t3.id] && !retired[t1.id],
            "Tickets 2 and 3 MUST retire while Ticket 1 is still stalled in Decision!");

    // Now supply Ticket 1 and verify it completes cleanly.
    exec.supply(t1, rt::DecisionInput{0, {{0, 1, 0, {1}}}});
    bool t1_retired = false;
    while (!t1_retired) {
        const auto ev = next_event();
        if (const auto* res = std::get_if<rt::ResultReady<Types>>(&ev)) {
            require(res->ticket == t1, "expected t1 result");
            (void)exec.commit(t1, {1});
        } else if (const auto* ret = std::get_if<rt::DeviceRetired>(&ev)) {
            require(ret->ticket == t1, "expected t1 retirement");
            t1_retired = true;
        }
    }

    // === 2. Out-of-Order Commit: slow Ticket A (60ms) + fast Ticket B (0ms) ===
    auto ra       = exec.try_reserve(rt::FrameKind::Compute);
    auto rb       = exec.try_reserve(rt::FrameKind::Compute);
    const auto ta = exec.submit(std::move(*ra), Work{.tag = 201, .delay_ms = 60});
    const auto tb = exec.submit(std::move(*rb), Work{.tag = 202, .delay_ms = 0});
    std::vector<std::uint64_t> retire_order;
    while (retire_order.size() < 2) {
        const auto ev = next_event();
        if (const auto* res = std::get_if<rt::ResultReady<Types>>(&ev)) {
            (void)exec.commit(res->ticket, {1});
        } else if (const auto* ret = std::get_if<rt::DeviceRetired>(&ev)) {
            retire_order.push_back(ret->ticket.id);
        }
    }
    require(retire_order.size() == 2 && retire_order[0] == tb.id && retire_order[1] == ta.id,
            "fast Ticket B must retire ahead of slow Ticket A without HOL blocking");

    // === 3. BeforeSupply and AfterSupply Collective-Safe Discard ===
    {
        // BeforeSupply: request Decision, then discard before Supply.
        auto rx       = exec.try_reserve(rt::FrameKind::Compute);
        const auto tx = exec.submit(std::move(*rx), Work{.tag = 301, .needs_decision = true});
        const auto d  = next_event();
        require(std::holds_alternative<rt::DecisionNeeded>(d), "expected DecisionNeeded for tx");
        exec.discard(tx);
        const auto r = next_event();
        require(std::holds_alternative<rt::DeviceRetired>(r) &&
                    std::get<rt::DeviceRetired>(r).ticket == tx,
                "BeforeSupply discard did not retire cleanly");

        // AfterSupply: supply Decision (post_supply_ms=30), immediately discard while in flight,
        // and concurrently submit & retire Ticket W without blocking!
        auto rz       = exec.try_reserve(rt::FrameKind::Compute);
        const auto tz = exec.submit(std::move(*rz),
                                    Work{.tag = 302, .needs_decision = true, .post_supply_ms = 30});
        require(std::holds_alternative<rt::DecisionNeeded>(next_event()),
                "expected DecisionNeeded for tz");
        exec.supply(tz, rt::DecisionInput{0, {{0, 1, 0, {1}}}});
        exec.discard(tz);
        auto rw       = exec.try_reserve(rt::FrameKind::Compute);
        const auto tw = exec.submit(std::move(*rw), Work{.tag = 303});
        bool z_ret = false, w_ret = false;
        while (!z_ret || !w_ret) {
            const auto ev = next_event();
            if (const auto* res = std::get_if<rt::ResultReady<Types>>(&ev)) {
                require(res->ticket == tw, "discarded tz must not publish ResultReady");
                (void)exec.commit(tw, {1});
            } else if (const auto* ret = std::get_if<rt::DeviceRetired>(&ev)) {
                if (ret->ticket == tz) z_ret = true;
                if (ret->ticket == tw) w_ret = true;
            }
        }
    }

    // === 4. Lightweight ZeroSource / auto_retire Frame (Zero ResultReady/Commit RTT) ===
    {
        auto rs       = exec.try_reserve(rt::FrameKind::Compute);
        const auto ts = exec.submit(std::move(*rs), Work{.tag = 401, .auto_retire = true});
        const auto ev = next_event();
        require(std::holds_alternative<rt::DeviceRetired>(ev) &&
                    std::get<rt::DeviceRetired>(ev).ticket == ts,
                "auto_retire frame must emit DeviceRetired directly without ResultReady/Commit");
    }

    // Verify both ranks started Submit commands in EXACT collective order!
    const std::vector<std::uint32_t> expected_order{101, 102, 103, 201, 202, 301, 302, 303, 401};
    require(programs[0]->started_tags() == expected_order &&
                programs[1]->started_tags() == expected_order,
            "ranks diverged on Submit collective enqueue order");

    // Detach socket fds before testing isolated external wake() so late Progress/Observation
    // frames from worker threads cannot spuriously satisfy reactor.wait().
    reactor.remove_fd(exec.poll_fd());

    // === 5. EventReactor thread-safe external wake() ===
    {
        std::atomic<bool> woken{false};
        std::thread waker([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            woken.store(true, std::memory_order_release);
            reactor.wake();
        });
        const auto res = reactor.wait(std::chrono::steady_clock::now() + std::chrono::seconds(2));
        waker.join();
        require(res.woken_internal && woken.load(std::memory_order_acquire),
                "EventReactor missed external thread wake()");
    }

    guard.active = false;
    exec.drain();
    for (auto& t : threads) t.join();
    require(worker_errors[0].empty() && worker_errors[1].empty(),
            "worker thread reported an unexpected error");
}

} // namespace

int main() {
    try {
        test_hol_free_out_of_order_and_auto_retire();
        std::cout << "PASS HOL-free multi-flight protocol, auto_retire, and EventReactor\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
