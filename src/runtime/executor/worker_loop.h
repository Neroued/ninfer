#pragma once

#include "distributed/bootstrap.h"
#include "runtime/executor/measurement.h"
#include "runtime/executor/protocol.h"
#include "runtime/observability/snapshot.h"

#include <chrono>
#include <deque>
#include <map>
#include <poll.h>
#include <sched.h>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace ninfer::runtime {

struct WorkerWaitPolicy {
    // Number of short spin-relax iterations while a device flight is actively running before
    // falling back to a bounded fd-interruptible ppoll (eliminates fixed 25us sleep latency on
    // fast Decode steps while avoiding CPU spin burn during long Prefills).
    std::uint32_t active_spin_polls = 64;
    std::uint32_t active_poll_us    = 50;
};

namespace detail {
inline void worker_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    ::sched_yield();
#endif
}
} // namespace detail

// HOL-free distributed rank worker loop.
// Ordering contract:
//  - transport command sequence (`envelope.command`) validates link integrity & measurement fences.
//  - `Submit` commands enter Program strictly in `submit_seq` order (collective safety across ranks).
//  - Per-ticket continuations (`Supply` / `Commit` / `Discard`) are partitioned by `ticket.id`
//    and ordered only within their own ticket (`ticket_seq`), NEVER head-of-line blocked by
//    unrelated slow tickets!
//  - `auto_retire` service frames (e.g. ZeroSource) retire directly on completion without a
//    ResultReady -> Commit socket RTT.
//  - Waiting for Host commands (idle, Phase::Decision, Phase::Result) blocks directly on
//    `connection_.wait(...)` with ~0% CPU burn.
//  - While device kernels are active, uses short adaptive spin-relax followed by control-fd
//    interruptible `ppoll` so incoming Coordinator continuations wake with 0us delay!
template <class Types, class Program, class Codec, class Connection = distributed::WorkerConnection>
class WorkerLoop {
public:
    WorkerLoop(Connection& connection, Program& program, Codec codec,
               WorkerWaitPolicy wait_policy = {})
        : connection_(connection), program_(program), codec_(std::move(codec)),
          wait_policy_(wait_policy), budget_(initial_budget()),
          compute_(program.capacity().compute_frames),
          context_(program.capacity().context_frames) {
        connection_.reserve_control_capacity(protocol::control_transport_limits(
            budget_, program.capacity(), connection.topology().ranks.size(), false));
        codec_.bind_input_storage(program_.input_storage());
        connection_.communication().reset_statistics();
        const auto& identity  = connection_.bootstrap().identity;
        observation_.rank     = identity.rank;
        observation_.node     = identity.node;
        observation_.hardware = connection_.device().properties().name;
        connection_.communication().set_active(false);
    }

    // False means orderly shutdown with every frame retired.
    [[nodiscard]] bool advance() {
        try {
            return advance_impl();
        } catch (const std::exception& error) {
            // Abort communicators before Program unwinding waits on device work.
            connection_.fail(error.what());
            throw;
        }
    }

    // True strictly when at least one flight is actively running or retiring on the device.
    // Waiting on remote Host commands (Phase::Decision / Phase::Result) returns false!
    [[nodiscard]] bool needs_device_poll() const noexcept {
        for (const auto* flights : {&compute_, &context_})
            for (const auto& f : *flights)
                if (f.phase == Phase::Running || f.phase == Phase::Retiring ||
                    f.phase == Phase::Discarding)
                    return true;
        return false;
    }

    // Event-driven adaptive wait:
    //  - Progressed this tick -> return immediately (0us overhead).
    //  - Active device work   -> brief spin-relax (sub-us Decode completion), then fd-interruptible
    //                            `ppoll` on `connection_.poll_fd()` so incoming commands wake
    //                            immediately without waiting out a sleep timer.
    //  - Idle / waiting Host  -> block cleanly in `connection_.wait(idle_slice)` (~0% idle CPU).
    void wait_next(std::chrono::milliseconds idle_slice = std::chrono::milliseconds(50)) const {
        if (last_progressed_) {
            active_idle_polls_ = 0;
            return;
        }
        if (needs_device_poll()) {
            if (active_idle_polls_ < wait_policy_.active_spin_polls) {
                ++active_idle_polls_;
                detail::worker_cpu_relax();
                return;
            }
            const auto poll_us = std::max<std::uint32_t>(1U, wait_policy_.active_poll_us);
            if constexpr (requires { connection_.poll_fd(); }) {
                const int fd = connection_.poll_fd();
                if (fd >= 0) {
                    pollfd pfd{};
                    pfd.fd     = fd;
                    pfd.events = POLLIN;
                    timespec ts{};
                    ts.tv_sec  = static_cast<time_t>(poll_us / 1'000'000U);
                    ts.tv_nsec = static_cast<long>((poll_us % 1'000'000U) * 1'000U);
                    (void)::ppoll(&pfd, 1, &ts, nullptr);
                    return;
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(poll_us));
            return;
        }
        active_idle_polls_ = 0;
        connection_.wait(idle_slice);
    }

private:
    protocol::ControlBudget initial_budget() const {
        return protocol::with_communication_capacity(codec_.control_budget(),
                                                     connection_.communication().statistics());
    }

    std::size_t pending_command_count() const noexcept {
        std::size_t total = submit_queue_.size();
        for (const auto& [ticket_id, queue] : continuations_by_ticket_) total += queue.size();
        return total;
    }

    bool advance_impl() {
        last_progressed_ = false;
        connection_.communication().check();
        while (auto event = observe_host_call(host_.progress_ns, [&] { return program_.poll(); })) {
            last_progressed_ = true;
            consume(std::move(*event));
        }
        const auto command_capacity = 4 * (compute_.size() + context_.size()) + 4;
        while (pending_command_count() < command_capacity) {
            auto message = connection_.poll();
            if (!message) break;
            last_progressed_ = true;
            if (message->epoch != connection_.bootstrap().epoch)
                throw std::logic_error("worker received a stale epoch");
            if (message->kind == distributed::wire::Kind::InputBegin ||
                message->kind == distributed::wire::Kind::InputChunk ||
                message->kind == distributed::wire::Kind::InputEnd ||
                message->kind == distributed::wire::Kind::InputRelease) {
                if (auto ready = codec_.receive_input(message->kind, message->payload)) {
                    distributed::wire::Encoder out;
                    out.u64(*ready);
                    connection_.send(distributed::wire::Kind::InputReady, std::move(out).take());
                }
                continue;
            }
            if (message->kind == distributed::wire::Kind::Measurement) {
                distributed::wire::Decoder query(message->payload);
                if (measurement_boundary_)
                    throw std::logic_error("overlapping rank measurement boundaries");
                MeasurementBoundary boundary;
                boundary.id              = query.u64();
                boundary.through_command = query.u64();
                boundary.command.action  = static_cast<MeasurementAction>(query.u8());
                boundary.command.profile = query.boolean();
                query.finish();
                measurement_boundary_ = boundary;
                continue;
            }
            if (message->kind == distributed::wire::Kind::Shutdown) {
                if (pending_command_count() != 0 || active() || measurement_boundary_)
                    throw std::logic_error("shutdown arrived before execution retirement");
                program_.drain();
                measurement_.cancel();
                return false;
            }
            switch (message->kind) {
            case distributed::wire::Kind::Submit:
            case distributed::wire::Kind::Supply:
            case distributed::wire::Kind::Commit:
            case distributed::wire::Kind::Discard:
                break;
            default:
                throw std::logic_error("unexpected worker runtime command");
            }
            distributed::wire::Decoder in(message->payload);
            auto envelope = protocol::envelope(in);
            if (envelope.ticket.epoch.value != connection_.bootstrap().epoch ||
                envelope.plan != connection_.topology().plan ||
                envelope.command.value != received_ + 1)
                throw std::logic_error("worker command identity or transport order differs");
            envelope.scope.validate(connection_.topology());
            ++received_;
            if (message->kind == distributed::wire::Kind::Submit) {
                if (envelope.submit_seq != expected_received_submit_seq_ + 1 ||
                    envelope.ticket_seq != 1)
                    throw std::logic_error("worker Submit sequence is invalid");
                ++expected_received_submit_seq_;
                submit_queue_.push_back({std::move(envelope), std::move(*message)});
            } else {
                if (envelope.submit_seq != 0 || envelope.ticket_seq < 2)
                    throw std::logic_error("worker continuation sequence is invalid");
                const auto ticket_id = envelope.ticket.id;
                continuations_by_ticket_[ticket_id].push_back(
                    {std::move(envelope), std::move(*message)});
            }
        }
        if (apply_ready_commands()) last_progressed_ = true;
        progress_measurement();
        sample_resources();
        if (communication_active_ && !active()) {
            connection_.communication().set_active(false);
            communication_active_ = false;
        }
        return true;
    }

    void observe_resources(bool idle) {
        observation_.memory        = program_.observe_resources();
        observation_.host          = host_;
        observation_.communication = connection_.communication().statistics();
        const auto device          = connection_.device().device();
        if (idle && device.type() == DeviceType::CUDA)
            observation_.physical_memory = sample_physical_memory(device);
        observation_.stamp = {observation_.stamp.sequence + 1, observation_time_ns()};
    }

    void progress_measurement() {
        if (!measurement_boundary_) return;
        const auto& boundary = *measurement_boundary_;
        if (applied_prefix_ < boundary.through_command ||
            retired_prefix_ < boundary.through_command || active())
            return;
        std::string error;
        try {
            measurement_.apply(boundary.command, program_);
            if (boundary.command.action == MeasurementAction::ResetStartup) {
                host_ = {};
                connection_.communication().reset_statistics();
            }
        } catch (const std::exception& e) { error = e.what(); }
        observe_resources(true);
        distributed::wire::Encoder report;
        protocol::encode_measurement_report(report, boundary.id, error, observation_);
        auto payload = std::move(report).take();
        if (payload.size() > protocol::measurement_report_capacity(budget_.report))
            throw std::logic_error("rank measurement report exceeds its prepared capacity");
        connection_.send(distributed::wire::Kind::MeasurementComplete, std::move(payload));
        measurement_boundary_.reset();
    }

    void sample_resources() {
        if (!received_) return;
        const auto now = observation_time_ns();
        if (now - observation_.stamp.sampled_ns < kResourceSamplePeriodNs) return;
        observe_resources(!active());
        distributed::wire::Encoder out;
        protocol::encode(out, observation_);
        (void)connection_.try_send_telemetry(distributed::wire::Kind::Observation,
                                             std::move(out).take());
    }

    enum class Phase { Empty, Running, Decision, Result, Retiring, Discarding };

    struct Flight {
        protocol::Envelope envelope;
        Phase phase                   = Phase::Empty;
        std::uint32_t decision_stage  = 0;
        std::uint32_t last_ticket_seq = 0;
        bool auto_retire              = false;
        std::vector<std::uint64_t> commands;
    };

    struct Command {
        protocol::Envelope envelope;
        distributed::wire::Message message;
    };

    Flight& slot(FrameId frame) {
        return (frame.kind == FrameKind::Compute ? compute_ : context_).at(frame.index);
    }

    Flight* find_active(ExecutionTicket ticket) {
        auto& flight = slot(ticket.frame);
        if (flight.phase == Phase::Empty || flight.envelope.ticket != ticket) return nullptr;
        return &flight;
    }

    Flight& find(ExecutionTicket ticket) {
        if (auto* flight = find_active(ticket)) return *flight;
        throw std::logic_error("worker command refers to a stale frame");
    }

    bool active() const {
        for (const auto* flights : {&compute_, &context_})
            for (const auto& f : *flights)
                if (f.phase != Phase::Empty) return true;
        return false;
    }

    void mark_applied(std::uint64_t command_seq, bool already_completed) {
        applied_set_.emplace(command_seq, true);
        while (!applied_set_.empty() && applied_set_.begin()->first == applied_prefix_ + 1) {
            ++applied_prefix_;
            applied_set_.erase(applied_set_.begin());
        }
        completed_.emplace(command_seq, already_completed);
    }

    void progress() {
        while (!completed_.empty() && completed_.begin()->first == retired_prefix_ + 1 &&
               completed_.begin()->second) {
            ++retired_prefix_;
            completed_.erase(completed_.begin());
        }
        distributed::wire::Encoder out;
        out.u64(applied_prefix_);
        out.u64(retired_prefix_);
        connection_.send(distributed::wire::Kind::Progress, std::move(out).take());
    }

    bool within_measurement_gate(std::uint64_t command_seq) const noexcept {
        return !measurement_boundary_ || command_seq <= measurement_boundary_->through_command;
    }

    bool apply_ready_commands() {
        bool any_applied = false;
        const auto rank  = connection_.bootstrap().identity.rank;

        // 1. Apply pending Submit commands strictly in submit_seq order (collective safety).
        while (!submit_queue_.empty()) {
            auto& command        = submit_queue_.front();
            const auto& envelope = command.envelope;
            if (!within_measurement_gate(envelope.command.value)) break;
            if (envelope.submit_seq != next_submit_seq_ + 1)
                throw std::logic_error("worker Submit order diverged");
            if (!envelope.scope.contains(rank)) {
                distributed::wire::Decoder in(command.message.payload);
                (void)protocol::envelope(in);
                in.finish();
                ++next_submit_seq_;
                mark_applied(envelope.command.value, true);
                submit_queue_.pop_front();
                progress();
                any_applied = true;
                continue;
            }
            auto& flight = slot(envelope.ticket.frame);
            if (flight.phase != Phase::Empty) break;
            distributed::wire::Decoder in(command.message.payload);
            (void)protocol::envelope(in);
            auto work = codec_.decode_work(in);
            in.finish();
            program_.validate_work(work, envelope.ticket.frame.kind);
            flight = {envelope,
                      Phase::Running,
                      0,
                      envelope.ticket_seq,
                      envelope.auto_retire,
                      {envelope.command.value}};
            if (!communication_active_) {
                connection_.communication().set_active(true);
                communication_active_ = true;
            }
            observe_host_call(host_.submit_ns, [&] {
                program_.start(
                    ExecutionRequest<Types>{envelope.ticket, envelope.command, std::move(work)});
            });
            ++next_submit_seq_;
            mark_applied(envelope.command.value, false);
            submit_queue_.pop_front();
            any_applied = true;
        }

        // 2. Apply per-ticket continuations independently (HOL-free across distinct tickets!).
        for (auto it = continuations_by_ticket_.begin(); it != continuations_by_ticket_.end();) {
            auto& queue = it->second;
            while (!queue.empty()) {
                auto& command        = queue.front();
                const auto& envelope = command.envelope;
                if (!within_measurement_gate(envelope.command.value)) break;
                if (!envelope.scope.contains(rank)) {
                    distributed::wire::Decoder in(command.message.payload);
                    (void)protocol::envelope(in);
                    in.finish();
                    mark_applied(envelope.command.value, true);
                    queue.pop_front();
                    progress();
                    any_applied = true;
                    continue;
                }
                auto* flight = find_active(envelope.ticket);
                if (!flight) {
                    // Submit for this ticket might still be queued waiting for its slot.
                    break;
                }
                if (flight->envelope.scope.owners != envelope.scope.owners ||
                    flight->envelope.scope.result_owner != envelope.scope.result_owner)
                    throw std::logic_error("execution participants changed during a ticket");
                if (envelope.ticket_seq != flight->last_ticket_seq + 1)
                    throw std::logic_error("worker per-ticket continuation arrived out of order");

                distributed::wire::Decoder in(command.message.payload);
                (void)protocol::envelope(in);
                bool ready = false;
                switch (command.message.kind) {
                case distributed::wire::Kind::Supply: {
                    const auto& id = connection_.bootstrap().identity;
                    if (id.pp.size > 1 && id.pp.rank + 1 < id.pp.size) {
                        // Non-final PP stages do not sample; acknowledge DecisionConsumed so
                        // DistributedExecutor unblocks final-stage sampling without blocking PP.
                        auto input = protocol::decision_input(in);
                        in.finish();
                        auto payload = protocol::encode_event<Types>(
                            DecisionConsumed{envelope.ticket, input.stage, {}}, codec_);
                        if (payload.size() > budget_.event)
                            throw std::logic_error("decision ack exceeds prepared event capacity");
                        connection_.send(distributed::wire::Kind::Event, std::move(payload));
                        ready = true;
                        break;
                    }
                    if (flight->phase != Phase::Decision) break;
                    {
                        auto input = protocol::decision_input(in);
                        in.finish();
                        if (input.stage != flight->decision_stage)
                            throw std::logic_error("worker decision stage differs");
                        program_.validate_decision(envelope.ticket, input);
                        observe_host_call(host_.supply_ns, [&] {
                            program_.supply(envelope.ticket, envelope.command, std::move(input));
                        });
                        flight->phase = Phase::Running;
                        ready         = true;
                    }
                    break;
                }
                case distributed::wire::Kind::Commit:
                    if (flight->phase != Phase::Result) {
                        const auto& id          = connection_.bootstrap().identity;
                        const bool non_final_pp = id.pp.size > 1 && id.pp.rank + 1 < id.pp.size;
                        if (!non_final_pp || flight->phase != Phase::Running ||
                            !program_.can_commit(envelope.ticket))
                            break;
                    }
                    {
                        auto commit = codec_.decode_commit(in);
                        in.finish();
                        program_.prepare_commit(envelope.ticket, commit);
                        observe_host_call(host_.commit_ns, [&] {
                            program_.commit(envelope.ticket, envelope.command, std::move(commit));
                        });
                        flight->phase = Phase::Retiring;
                        ready         = true;
                    }
                    break;
                case distributed::wire::Kind::Discard:
                    if (!program_.can_discard(envelope.ticket)) break;
                    in.finish();
                    observe_host_call(host_.discard_ns, [&] {
                        program_.discard(envelope.ticket, envelope.command);
                    });
                    flight->phase = Phase::Discarding;
                    ready         = true;
                    break;
                default:
                    throw std::logic_error("invalid worker continuation");
                }
                if (!ready) break;
                flight->envelope.command = envelope.command;
                flight->last_ticket_seq  = envelope.ticket_seq;
                flight->commands.push_back(envelope.command.value);
                mark_applied(envelope.command.value, false);
                queue.pop_front();
                any_applied = true;
            }
            if (queue.empty())
                it = continuations_by_ticket_.erase(it);
            else
                ++it;
        }
        return any_applied;
    }

    void consume(ExecutionEvent<Types> event) {
        bool publish = true;
        std::visit(
            [&](auto& value) {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, ExecutionFailed>) {
                    throw std::runtime_error(value.message);
                } else {
                    auto& flight = find(value.ticket);
                    const bool result_owner =
                        connection_.bootstrap().identity.rank == flight.envelope.scope.result_owner;
                    if constexpr (std::is_same_v<T, DecisionNeeded>) {
                        flight.phase          = Phase::Decision;
                        flight.decision_stage = value.request.stage;
                        publish               = result_owner;
                    } else if constexpr (std::is_same_v<T, ResultReady<Types>>) {
                        if (flight.phase == Phase::Discarding) {
                            publish = false;
                            return;
                        }
                        if (flight.auto_retire) {
                            // Lightweight ZeroSource / auto-retire frame: skip ResultReady RTT.
                            flight.phase = Phase::Retiring;
                            publish      = false;
                            return;
                        }
                        flight.phase = value.ticket.frame.kind == FrameKind::Compute
                                           ? Phase::Result
                                           : Phase::Retiring;
                        publish = result_owner || value.ticket.frame.kind == FrameKind::Context;
                    } else if constexpr (std::is_same_v<T, DeviceRetired>) {
                        value.observed.host = host_;
                        connection_.communication().observe_totals(
                            value.observed.communication_eager,
                            value.observed.communication_graph);
                        const bool valid_auto_retire =
                            flight.auto_retire &&
                            (flight.phase == Phase::Running || flight.phase == Phase::Retiring ||
                             flight.phase == Phase::Discarding);
                        if (flight.envelope.command != value.command ||
                            (!valid_auto_retire && flight.phase != Phase::Retiring &&
                             flight.phase != Phase::Discarding))
                            throw std::logic_error("worker retired an unresolved frame");
                        for (auto sequence : flight.commands) completed_.at(sequence) = true;
                        flight = {};
                    }
                }
            },
            event);
        if (publish) {
            auto payload = protocol::encode_event<Types>(event, codec_);
            if (payload.size() > budget_.event)
                throw std::logic_error("execution event exceeds its prepared capacity");
            connection_.send(distributed::wire::Kind::Event, std::move(payload));
        }
        if (std::holds_alternative<DeviceRetired>(event)) progress();
    }

    Connection& connection_;
    Program& program_;
    Codec codec_;
    WorkerWaitPolicy wait_policy_;
    protocol::ControlBudget budget_;
    bool communication_active_               = false;
    bool last_progressed_                    = false;
    mutable std::uint32_t active_idle_polls_ = 0;
    RankSnapshot observation_;
    RankHostStatistics host_;
    std::vector<Flight> compute_, context_;
    std::deque<Command> submit_queue_;
    std::map<std::uint64_t, std::deque<Command>> continuations_by_ticket_;
    std::map<std::uint64_t, bool> applied_set_;
    std::map<std::uint64_t, bool> completed_;

    struct MeasurementBoundary {
        std::uint64_t id = 0, through_command = 0;
        MeasurementCommand command{};
    };

    RankMeasurement measurement_;
    std::optional<MeasurementBoundary> measurement_boundary_;
    std::uint64_t received_                     = 0;
    std::uint64_t expected_received_submit_seq_ = 0;
    std::uint64_t next_submit_seq_              = 0;
    std::uint64_t applied_prefix_               = 0;
    std::uint64_t retired_prefix_               = 0;
};

} // namespace ninfer::runtime
