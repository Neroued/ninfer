#include "ninfer/types.h"
#include "runtime/stage/stage_runtime.h"

#include <chrono>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::runtime;
using namespace ninfer::runtime::stage;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct StageWork {
    std::uint32_t tag         = 0;
    std::uint32_t stage_ms    = 0;
    bool needs_decision       = false;
    bool early_decision       = false;
    bool auto_retire          = false;
};

struct StageResult {
    std::uint32_t tag = 0;
};

struct StageCommit {
    std::uint32_t accepted = 1;
};

struct StageTypes {
    using Work   = StageWork;
    using Result = StageResult;
    using Commit = StageCommit;
    static ExecutionWork describe_work(const Work&) { return {ExecutionKind::Decode, 1, 1, 1}; }
};

// Simulates a double-buffered GPU-to-GPU PpStageLink between adjacent PP stages using virtual
// GPU-stream timelines (zero Host sync bubble: producer enqueues on GPU stream immediately!).
struct SimulatedGpuPipelineLink {
    using Clock = std::chrono::steady_clock;

    struct Packet {
        std::uint64_t seq = 0;
        std::uint32_t tag = 0;
        Clock::time_point gpu_ready_at;
    };

    explicit SimulatedGpuPipelineLink(std::size_t slots = 2, std::uint32_t transfer_ms = 2)
        : slot_count(slots), transfer_ms(transfer_ms) {}

    bool try_send(std::uint64_t seq, std::uint32_t tag, Clock::time_point producer_gpu_done) {
        if (in_flight.size() >= slot_count) return false;
        in_flight.push_back(
            {seq, tag, producer_gpu_done + std::chrono::milliseconds(transfer_ms)});
        return true;
    }

    std::optional<Packet> try_receive(std::uint64_t expected_seq) {
        if (in_flight.empty() || in_flight.front().seq != expected_seq) return std::nullopt;
        auto pkt = in_flight.front();
        in_flight.pop_front();
        return pkt;
    }

    std::size_t slot_count    = 2;
    std::uint32_t transfer_ms = 2;
    std::deque<Packet> in_flight;
};

// Model-agnostic test StageKernel verifying true multi-flight overlap and bubble-free PP relay!
class SimulatedStageKernel {
public:
    using Clock = std::chrono::steady_clock;

    struct SlotState {
        ExecutionTicket ticket;
        StageWork work;
        std::uint64_t seq = 0;
        bool received     = false;
        bool decision_req = false;
        bool supplied     = false;
        int forward_polls = 0;
        Clock::time_point gpu_done_at{};
        Clock::time_point retire_done_at{};
    };

    struct ContextState {
        bool done = true;
    };

    SimulatedStageKernel(StageRole role, SimulatedGpuPipelineLink* prev_link,
                         SimulatedGpuPipelineLink* next_link)
        : role_(role), prev_link_(prev_link), next_link_(next_link) {}

    void validate_work(const StageWork&, FrameKind) const {}
    bool is_auto_retire(const StageWork& w) const noexcept { return w.auto_retire; }

    SlotState begin_compute(const ExecutionRequest<StageTypes>& req) {
        SlotState s;
        s.ticket = req.ticket;
        s.work   = req.work;
        s.seq    = ++next_seq_;
        return s;
    }

    ForwardStepOutcome advance_forward(SlotState& s,
                                       std::deque<ExecutionEvent<StageTypes>>& events) {
        const auto now = Clock::now();
        if (s.work.auto_retire) {
            // Lightweight ZeroSource service step on GPU compute stream.
            const auto start = std::max(now, stream_tail_);
            stream_tail_     = start + std::chrono::milliseconds(1);
            s.retire_done_at = stream_tail_;
            return ForwardStepOutcome::AutoRetire;
        }

        // Non-first stage: wait for upstream PpStageLink packet (GPU stream-to-stream dependency).
        Clock::time_point input_ready = now;
        if (role_.receives_from_prev() && !s.received) {
            auto pkt = prev_link_->try_receive(s.seq);
            if (!pkt) return ForwardStepOutcome::InProgress;
            s.received  = true;
            input_ready = pkt->gpu_ready_at;
        }

        // Enqueue this stage's GPU compute on our FIFO GPU compute stream!
        const auto gpu_start = std::max(input_ready, stream_tail_);
        const auto gpu_done  = gpu_start + std::chrono::milliseconds(s.work.stage_ms);

        if (role_.sends_to_next()) {
            // Non-final stage: enqueue PpStageLink::try_send on GPU stream!
            // Crucially returns SentToNext IMMEDIATELY without waiting for `gpu_done` on Host!
            if (!next_link_->try_send(s.seq, s.work.tag, gpu_done))
                return ForwardStepOutcome::InProgress;
            stream_tail_  = gpu_done;
            s.gpu_done_at = gpu_done;
            ++enqueued_forwards_;
            return ForwardStepOutcome::SentToNext;
        }

        // Final stage: optional early Decision overlapped with RunningForward, or blocking Decision.
        if (s.work.early_decision && !s.decision_req) {
            s.decision_req = true;
            events.emplace_back(DecisionNeeded{s.ticket, {0, 32, {{0, {}}}}});
        }
        if (s.work.early_decision && ++s.forward_polls < 2) {
            return ForwardStepOutcome::InProgress;
        }
        if ((s.work.needs_decision || s.work.early_decision) && !s.supplied) {
            if (!s.decision_req) {
                s.decision_req = true;
                events.emplace_back(DecisionNeeded{s.ticket, {0, 32, {{0, {}}}}});
            }
            return ForwardStepOutcome::NeedDecision;
        }

        stream_tail_  = gpu_done;
        s.gpu_done_at = gpu_done;
        ++enqueued_forwards_;
        return ForwardStepOutcome::AwaitResult;
    }

    void validate_decision(const SlotState&, const DecisionInput&) const {}

    void supply_decision(SlotState& s, CommandSequence, DecisionInput&& input,
                         std::deque<ExecutionEvent<StageTypes>>& events) {
        s.supplied = true;
        events.emplace_back(DecisionConsumed{s.ticket, input.stage, {{0, 4}}});
    }

    bool result_ready(const SlotState& s) const { return Clock::now() >= s.gpu_done_at; }

    StageResult collect_result(SlotState& s) { return {s.work.tag}; }

    void prepare_commit(const SlotState&, const StageCommit&) const {}

    void begin_commit(SlotState& s, CommandSequence, StageCommit&&) {
        s.retire_done_at = std::max(Clock::now(), s.gpu_done_at);
    }

    bool can_discard(const SlotState&, FlightPhase phase) const {
        return phase == FlightPhase::Decision || phase == FlightPhase::AwaitResult ||
               phase == FlightPhase::PendingCommit;
    }

    void begin_discard(SlotState& s, CommandSequence) { s.retire_done_at = Clock::now(); }

    bool retire_ready(const SlotState& s) const { return Clock::now() >= s.retire_done_at; }

    RankExecutionObservation finish_retire(SlotState&) { return {}; }

    ContextState begin_context(const ExecutionRequest<StageTypes>&) { return {}; }
    bool context_ready(const ContextState&) const { return true; }
    std::pair<StageResult, RankExecutionObservation> finish_context(ContextState&) {
        return {{}, {}};
    }

    void drain_device() {}
    RankMemoryUsage observe_resources() const { return {}; }
    void reset_measurement_peaks() noexcept {}

    std::uint32_t enqueued_forwards() const noexcept { return enqueued_forwards_; }

private:
    StageRole role_;
    SimulatedGpuPipelineLink* prev_link_ = nullptr;
    SimulatedGpuPipelineLink* next_link_ = nullptr;
    std::uint64_t next_seq_              = 0;
    Clock::time_point stream_tail_       = Clock::now();
    std::uint32_t enqueued_forwards_     = 0;
};

using TestRuntime = StageProgramRuntime<StageTypes, SimulatedStageKernel>;

void test_pp4_bubble_free_utilization() {
    // 4-stage pipeline, each stage takes 20 ms GPU time, 2 ms inter-stage transfer, 4 micro-batches.
    // Serial (1-flight AwaitForward bubble) time would be: 4 micro-batches * (4 * 20ms + 3 * 2ms) = 344 ms!
    // Bubble-free 4-flight pipeline time is: (4 + 4 - 1) * 20ms + 3 * 2ms = ~146 ms -> speedup > 2.2x!
    // Utilization = total_stage_work / (PP * wall_time) = (4 * 4 * 20) / (4 * ~155) > 0.50 (>> 1/PP = 0.25)!
    constexpr std::uint32_t kPP       = 4;
    constexpr std::uint32_t kMicros   = 4;
    constexpr std::uint32_t kStageMs  = 20;
    constexpr std::uint32_t kXferMs   = 2;

    std::vector<std::unique_ptr<SimulatedGpuPipelineLink>> links;
    for (std::uint32_t s = 0; s + 1 < kPP; ++s)
        links.push_back(std::make_unique<SimulatedGpuPipelineLink>(kMicros, kXferMs));

    std::vector<std::unique_ptr<TestRuntime>> stages;
    for (std::uint32_t s = 0; s < kPP; ++s) {
        stages.push_back(std::make_unique<TestRuntime>(
            StageRole{s, kPP}, ExecutionCapacity{kMicros, 1},
            SimulatedStageKernel(StageRole{s, kPP}, s > 0 ? links[s - 1].get() : nullptr,
                                 s + 1 < kPP ? links[s].get() : nullptr)));
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Submit all 4 micro-batches immediately to all 4 stages (simulating PP micro-batch emitter!).
    for (std::uint32_t m = 0; m < kMicros; ++m) {
        ExecutionTicket ticket{{1}, m + 1, {FrameKind::Compute, m}};
        for (std::uint32_t s = 0; s < kPP; ++s) {
            stages[s]->start(ExecutionRequest<StageTypes>{ticket, {m + 1}, {100 + m, kStageMs}});
        }
    }

    // Verify Stage 0 IMMEDIATELY enqueued ALL 4 micro-batches with ZERO Host AwaitForward bubble!
    require(stages[0]->kernel().enqueued_forwards() == kMicros &&
                stages[0]->stats().overlapped_forward_handoffs >= kMicros - 1 &&
                stages[0]->stats().peak_concurrent_flights == kMicros,
            "Stage 0 failed to enqueue all 4 micro-batches back-to-back without Host AwaitForward bubble!");

    // Drive all 4 stages until every micro-batch produces ResultReady on final stage and retires on all stages.
    std::vector<std::uint32_t> retired_per_stage(kPP, 0);
    std::uint32_t total_results = 0;
    const auto deadline         = t0 + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        bool all_done = true;
        for (std::uint32_t s = 0; s < kPP; ++s) {
            while (auto ev = stages[s]->poll()) {
                if (const auto* res = std::get_if<ResultReady<StageTypes>>(&*ev)) {
                    require(s == kPP - 1, "non-final stage emitted ResultReady!");
                    ++total_results;
                    // Commit across all PP stages!
                    for (std::uint32_t k = 0; k < kPP; ++k)
                        stages[k]->commit(res->ticket, {100 + res->ticket.id}, {1});
                } else if (std::holds_alternative<DeviceRetired>(*ev)) {
                    ++retired_per_stage[s];
                }
            }
            if (retired_per_stage[s] < kMicros) all_done = false;
        }
        if (all_done) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double serial_ms   = static_cast<double>(kMicros * (kPP * kStageMs + (kPP - 1) * kXferMs));
    const double utilization = static_cast<double>(kMicros * kPP * kStageMs) / (kPP * wall_ms);
    std::cout << "pp4_4micros: wall_ms=" << wall_ms << " serial_ms=" << serial_ms
              << " speedup=" << (serial_ms / wall_ms) << "x utilization=" << (utilization * 100.0)
              << "% (1/PP=25%)\n";
    require(total_results == kMicros, "missing final-stage results");
    for (std::uint32_t s = 0; s < kPP; ++s)
        require(retired_per_stage[s] == kMicros && stages[s]->active_compute_flights() == 0,
                "stage leaked flights or missed retirements");
    require(utilization > 0.45,
            "PP=4 steady-state pipeline utilization failed to significantly beat 1/PP (25%)");
}

void test_cancel_fsm_and_auto_retire_and_ple_policy() {
    SimulatedGpuPipelineLink link(2, 0);
    TestRuntime stage(StageRole{0, 1}, ExecutionCapacity{3, 1},
                      SimulatedStageKernel(StageRole{0, 1}, nullptr, nullptr));

    // 1. auto_retire ZeroSource service frame -> direct DeviceRetired without ResultReady/Commit!
    ExecutionTicket tz{{1}, 1, {FrameKind::Compute, 0}};
    stage.start({tz, {1}, StageWork{.tag = 1, .auto_retire = true}});
    bool z_retired = false;
    const auto dl  = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!z_retired && std::chrono::steady_clock::now() < dl) {
        if (auto ev = stage.poll()) {
            require(std::holds_alternative<DeviceRetired>(*ev) &&
                        std::get<DeviceRetired>(*ev).ticket == tz,
                    "auto_retire emitted non-DeviceRetired event");
            z_retired = true;
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    require(z_retired && stage.stats().auto_retired_flights == 1,
            "auto_retire ZeroSource did not retire cleanly");

    // 2. BeforeSupply discard + concurrent unaffected flight completing in parallel!
    ExecutionTicket t1{{1}, 2, {FrameKind::Compute, 0}};
    ExecutionTicket t2{{1}, 3, {FrameKind::Compute, 1}};
    stage.start({t1, {2}, StageWork{.tag = 10, .stage_ms = 2, .needs_decision = true}});
    stage.start({t2, {3}, StageWork{.tag = 20, .stage_ms = 2, .needs_decision = false}});
    require(stage.can_discard(t1), "BeforeSupply ticket must be discardable in Decision");
    stage.discard(t1, {4});

    bool t1_ret = false, t2_ret = false;
    while ((!t1_ret || !t2_ret) && std::chrono::steady_clock::now() < dl) {
        if (auto ev = stage.poll()) {
            if (const auto* res = std::get_if<ResultReady<StageTypes>>(&*ev)) {
                require(res->ticket == t2, "discarded t1 leaked ResultReady");
                stage.commit(t2, {5}, {1});
            } else if (const auto* ret = std::get_if<DeviceRetired>(&*ev)) {
                if (ret->ticket == t1) t1_ret = true;
                if (ret->ticket == t2) t2_ret = true;
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    require(t1_ret && t2_ret && stage.active_compute_flights() == 0,
            "cancel FSM leaked slot or blocked sibling flight");

    // 3. Overlapped DecisionNeeded + supply arriving DURING RunningForward (before NeedDecision).
    ExecutionTicket t3{{1}, 4, {FrameKind::Compute, 0}};
    stage.start({t3, {6}, StageWork{.tag = 30, .stage_ms = 1, .early_decision = true}});
    auto ev_dn = stage.poll();
    require(ev_dn && std::holds_alternative<DecisionNeeded>(*ev_dn) &&
                std::get<DecisionNeeded>(*ev_dn).ticket == t3,
            "early_decision did not emit DecisionNeeded during RunningForward");
    DecisionInput early_input{0, {}};
    stage.validate_decision(t3, early_input);
    stage.supply(t3, {7}, std::move(early_input));
    bool t3_consumed = false, t3_result = false, t3_retired = false;
    while (!t3_retired && std::chrono::steady_clock::now() < dl) {
        if (auto ev = stage.poll()) {
            if (std::holds_alternative<DecisionConsumed>(*ev))
                t3_consumed = true;
            else if (const auto* res = std::get_if<ResultReady<StageTypes>>(&*ev)) {
                require(res->ticket == t3 && res->result.tag == 30, "early_decision result mismatch");
                t3_result = true;
                stage.commit(t3, {8}, {1});
            } else if (const auto* ret = std::get_if<DeviceRetired>(&*ev)) {
                require(ret->ticket == t3, "early_decision retire ticket mismatch");
                t3_retired = true;
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    require(t3_consumed && t3_result && t3_retired && stage.active_compute_flights() == 0,
            "overlapped early decision during RunningForward failed to complete cleanly");

    // 4. PLE placement policy parsing & names (platform-independent).
    require(ple_placement_from_option("auto") == PlePlacementPolicy::Auto &&
                ple_placement_from_option("disk") == PlePlacementPolicy::Disk &&
                ple_placement_from_option("device-replicated") ==
                    PlePlacementPolicy::DeviceReplicated &&
                ple_placement_from_option("device-sharded") == PlePlacementPolicy::DeviceSharded &&
                ple_placement_name(PlePlacementPolicy::DeviceSharded) == "device-sharded",
            "PlePlacementPolicy parse/name roundtrip mismatch");

    // 5. PP queued flight discard safety, context_frames > 1 rejection, and post-drain rejection.
    {
        bool rejected_ctx = false;
        try {
            TestRuntime bad(StageRole{0, 1}, ExecutionCapacity{1, 2},
                            SimulatedStageKernel(StageRole{0, 1}, nullptr, nullptr));
        } catch (const std::invalid_argument&) { rejected_ctx = true; }
        require(rejected_ctx, "StageProgramRuntime must reject context_frames > 1");

        SimulatedGpuPipelineLink pp_link(2, 0);
        TestRuntime pp_stage1(StageRole{1, 2}, ExecutionCapacity{2, 1},
                              SimulatedStageKernel(StageRole{1, 2}, &pp_link, nullptr));
        ExecutionTicket q1{{1}, 10, {FrameKind::Compute, 0}};
        ExecutionTicket q2{{1}, 11, {FrameKind::Compute, 1}};
        pp_stage1.start({q1, {10}, StageWork{.tag = 100, .stage_ms = 5}});
        pp_stage1.start({q2, {11}, StageWork{.tag = 101, .stage_ms = 5}});
        require(!pp_stage1.can_discard(q2),
                "PP stage must not discard QueuedForward flight before upstream/downstream lockstep");
        pp_stage1.drain();
        bool rejected_after_drain = false;
        try {
            pp_stage1.start({q1, {12}, StageWork{.tag = 102, .stage_ms = 1}});
        } catch (const std::logic_error&) { rejected_after_drain = true; }
        require(rejected_after_drain, "StageProgramRuntime must reject start() after drain()");
    }
}

} // namespace

int main() {
    try {
        test_pp4_bubble_free_utilization();
        test_cancel_fsm_and_auto_retire_and_ple_policy();
        std::cout << "PASS StageProgramRuntime multi-flight bubble-free PP, cancel FSM, "
                     "auto_retire, and PLE policy\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
