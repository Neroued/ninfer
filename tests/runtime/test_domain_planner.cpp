#include "runtime/domain/execution_domain.h"
#include "runtime/domain/step_planner.h"
#include "runtime/engine/lookahead.h"

#include <sys/eventfd.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace ninfer::runtime;
using namespace ninfer::runtime::domain;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

double process_cpu_seconds() {
    rusage usage{};
    require(::getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1.0e-6;
}

void test_heterogeneous_4replica_decode_and_hybrid_gates() {
    DomainPlannerConfig cfg;
    cfg.replica_count                  = 4;
    cfg.pp_size                        = 1;
    cfg.coupled_ep                     = true;
    cfg.graph_pad_skew_threshold       = 4.0;
    cfg.cross_replica_prefill_budget   = 512;
    cfg.max_consecutive_prefill_steps  = 1;
    cfg.max_prefill_wait_steps         = 3;
    cfg.allow_cross_replica_hybrid_moe = true;

    DomainStepPlanner planner(cfg);
    const std::vector<std::uint32_t> common_buckets{1, 2, 4, 8, 16, 32};

    // 1. Heterogeneous Decode rows = {16, 8, 12, 4} with varying MTP depths {3, 1, 2, 0}:
    //    Skew = 16 / 4 = 4.0 <= threshold -> ALL 4 replicas align upward to Graph bucket 16!
    //    ZERO healthy replicas kicked into ZeroSource ping-pong!
    {
        std::vector<ReplicaStepOffer> offers(4);
        const std::array<std::uint32_t, 4> rows{16, 8, 12, 4};
        const std::array<std::uint32_t, 4> drafts{3, 1, 2, 0};
        for (std::uint32_t i = 0; i < 4; ++i) {
            offers[i].replica_id         = i;
            offers[i].free_compute_slots = 1;
            offers[i].decode             = DecodeOffer{rows[i], drafts[i], common_buckets, true, {}};
        }
        const auto plan = planner.plan_step(offers);
        require(plan.has_value() && !plan->is_hybrid_step, "expected pure Graph Decode plan");
        for (std::uint32_t i = 0; i < 4; ++i) {
            const auto& d = plan->decisions[i];
            require(d.mode == StepMode::Decode && d.use_cuda_graph && d.graph_bucket_rows == 16 &&
                        d.draft_tokens == 0 && !d.auto_retire,
                    "heterogeneous Decode did not align upward onto common Graph bucket 16");
        }
    }

    // 2. Extreme skew rows = {32, 1, 2, 4} (skew = 32 > 4.0) -> switches all 4 active replicas
    //    to Eager + per-replica MTP together, STILL 0% forced ZeroSource ping-pong!
    {
        std::vector<ReplicaStepOffer> offers(4);
        const std::array<std::uint32_t, 4> rows{32, 1, 2, 4};
        const std::array<std::uint32_t, 4> drafts{3, 3, 2, 1};
        for (std::uint32_t i = 0; i < 4; ++i) {
            offers[i].replica_id         = i;
            offers[i].free_compute_slots = 1;
            offers[i].decode             = DecodeOffer{rows[i], drafts[i], common_buckets, true, {}};
        }
        const auto plan = planner.plan_step(offers);
        require(plan.has_value(), "expected Eager Decode plan under extreme skew");
        for (std::uint32_t i = 0; i < 4; ++i) {
            const auto& d = plan->decisions[i];
            require(d.mode == StepMode::Decode && !d.use_cuda_graph && d.draft_tokens == drafts[i],
                    "extreme skew did not switch cleanly to Eager + per-replica MTP");
        }
    }

    // 3. Continuous 200-step mixed workload simulation:
    //    Replica 0 runs long Prefill (32,768 tokens), Replicas 1 & 2 run continuous Decode (rows 8, 4),
    //    Replica 3 alternates idle and Decode (testing lightweight auto_retire ZeroSource!).
    //    Gates:
    //      - Zero intra-replica Prefill+Decode merging (1 single mode per replica)
    //      - Forced ZeroSource ping-pong rate < 5%
    //      - Decode consecutive starvation == 0
    //      - Prefill bounded chunk <= 512 and bounded wait <= max_prefill_wait_steps
    {
        DomainStepPlanner sim(cfg);
        std::uint32_t r0_remaining_prefill = 32768;
        for (int step = 0; step < 200; ++step) {
            std::vector<ReplicaStepOffer> offers(4);
            for (std::uint32_t i = 0; i < 4; ++i) {
                offers[i].replica_id         = i;
                offers[i].free_compute_slots = 1;
            }
            if (r0_remaining_prefill > 0) {
                offers[0].prefill = PrefillOffer{
                    .runnable_sequences     = 1,
                    .total_remaining_tokens = r0_remaining_prefill,
                    .max_chunk_tokens       = 4096,
                    .chunk_alignment        = 128,
                    .exclusive_phase        = false,
                    .moe_compatible         = true,
                };
            } else {
                // Once Prefill finishes, Replica 0 joins Decode!
                offers[0].decode = DecodeOffer{6, 3, common_buckets, true, {}};
            }
            offers[1].decode = DecodeOffer{8, 3, common_buckets, true, {}};
            offers[2].decode = DecodeOffer{4, 2, common_buckets, true, {}};
            if (step % 5 != 0) offers[3].decode = DecodeOffer{2, 3, common_buckets, true, {}};

            const auto plan = sim.plan_step(offers);
            require(plan.has_value(), "mixed simulation step returned nullopt");
            // When Replica 3 is idle, it MUST get lightweight ZeroSource(auto_retire=true).
            if (step % 5 == 0) {
                require(plan->decisions[3].mode == StepMode::ZeroSource &&
                            plan->decisions[3].auto_retire,
                        "idle replica did not receive lightweight auto_retire ZeroSource");
            }
            // Whenever Replica 0 ran Prefill alongside Decode peers, its chunk MUST be bounded!
            if (plan->decisions[0].mode == StepMode::Prefill) {
                require(plan->decisions[0].prefill_token_budget > 0 &&
                            plan->decisions[0].prefill_token_budget <= 512,
                        "cross-replica hybrid Prefill exceeded bounded chunk budget");
                r0_remaining_prefill -=
                    std::min(r0_remaining_prefill, plan->decisions[0].prefill_token_budget);
            }
        }
        const auto& st = sim.stats();
        const double ping_pong_pct =
            st.total_active_replica_slots
                ? static_cast<double>(st.forced_zero_source_with_work) /
                      static_cast<double>(st.total_active_replica_slots) * 100.0
                : 0.0;
        std::cout << "mixed_4replica_200steps: hybrid=" << st.hybrid_steps
                  << " graph_decode=" << st.graph_decode_steps
                  << " forced_zero_pct=" << ping_pong_pct << "%"
                  << " max_decode_starve=" << st.max_consecutive_decode_starvation
                  << " max_prefill_wait=" << st.max_consecutive_prefill_wait << "\n";
        require(r0_remaining_prefill == 0, "Prefill failed to drain during 200-step mixed run");
        require(ping_pong_pct < 5.0, "mixed 4-replica ping-pong forced ZeroSource rate >= 5%");
        require(st.max_consecutive_decode_starvation == 0,
                "Decode suffered consecutive starvation rounds in hybrid mode");
        require(st.max_consecutive_prefill_wait <= cfg.max_prefill_wait_steps,
                "Prefill wait exceeded fairness bound");
    }

    // 4. Exclusive-phase alternating fairness (e.g. Vision / non-MoE-compatible Prefill vs Decode):
    //    Guarantees Decode consecutive starvation <= max_consecutive_prefill_steps (1) AND
    //    Prefill max wait <= max_prefill_wait_steps (3)!
    {
        DomainStepPlanner alt(cfg);
        std::uint32_t vision_chunks = 10;
        for (int step = 0; step < 60 && vision_chunks > 0; ++step) {
            std::vector<ReplicaStepOffer> offers(4);
            for (std::uint32_t i = 0; i < 4; ++i) {
                offers[i].replica_id         = i;
                offers[i].free_compute_slots = 1;
            }
            offers[0].prefill = PrefillOffer{
                .runnable_sequences     = 1,
                .total_remaining_tokens = vision_chunks * 512,
                .max_chunk_tokens       = 512,
                .chunk_alignment        = 128,
                .exclusive_phase        = true,
                .moe_compatible         = false,
            };
            offers[1].decode = DecodeOffer{8, 2, common_buckets, true, {}};
            offers[2].decode = DecodeOffer{8, 2, common_buckets, true, {}};
            offers[3].decode = DecodeOffer{8, 2, common_buckets, true, {}};
            const auto plan  = alt.plan_step(offers);
            require(plan.has_value(), "alternating step returned nullopt");
            if (plan->decisions[0].mode == StepMode::Prefill) {
                --vision_chunks;
                require(plan->decisions[1].mode == StepMode::ZeroSource &&
                            plan->decisions[1].auto_retire,
                        "exclusive Prefill must isolate Decode peers via lightweight ZeroSource");
            }
        }
        require(vision_chunks == 0, "exclusive Vision Prefill starved");
        require(alt.stats().max_consecutive_decode_starvation <= cfg.max_consecutive_prefill_steps,
                "Decode starvation exceeded fairness ceiling");
        require(alt.stats().max_consecutive_prefill_wait <= cfg.max_prefill_wait_steps,
                "exclusive Prefill wait exceeded fairness ceiling");
    }
}

void test_pp_micro_batch_splitter() {
    // PP = 4, 8 runnable Decode rows -> 4 sequence-disjoint micro-batches of 2 rows each.
    {
        DomainStepPlanner pp4({.replica_count = 1, .pp_size = 4, .coupled_ep = false});
        ReplicaStepOffer o;
        o.replica_id         = 0;
        o.free_compute_slots = 4;
        o.decode = DecodeOffer{8, 3, {1, 2, 4, 8}, true, {10, 11, 12, 13, 14, 15, 16, 17}};
        const auto plan = pp4.plan_step(std::span(&o, 1));
        require(plan.has_value() && plan->decisions.size() == 1, "PP=4 Decode plan failed");
        const auto& mbs = plan->decisions[0].micro_batches;
        require(mbs.size() == 4, "PP=4 Decode did not split into 4 micro-batches");
        std::set<std::uint64_t> seen;
        for (const auto& mb : mbs) {
            require(mb.sequence_ids.size() == 2, "PP=4 micro-batch row balance mismatch");
            for (auto seq : mb.sequence_ids)
                require(seen.insert(seq).second, "PP=4 micro-batches shared a duplicate sequence!");
        }
        require(seen.size() == 8, "PP=4 micro-batches did not cover all 8 sequences");
        require(plan->decisions[0].use_cuda_graph && plan->decisions[0].graph_bucket_rows == 2,
                "PP=4 Decode did not select per-micro-batch Graph bucket 2");
    }

    // PP = 2, 5 runnable Decode rows -> 2 disjoint micro-batches (3 + 2).
    {
        DomainStepPlanner pp2({.replica_count = 1, .pp_size = 2, .coupled_ep = false});
        ReplicaStepOffer o;
        o.replica_id         = 0;
        o.free_compute_slots = 2;
        o.decode             = DecodeOffer{5, 0, {1, 2, 4}, true, {1, 2, 3, 4, 5}};
        const auto plan      = pp2.plan_step(std::span(&o, 1));
        require(plan.has_value() && plan->decisions[0].micro_batches.size() == 2 &&
                    plan->decisions[0].micro_batches[0].sequence_ids.size() == 3 &&
                    plan->decisions[0].micro_batches[1].sequence_ids.size() == 2,
                "PP=2 5-row micro-batch split mismatch");
    }

    // PP = 4, 4 multi-sequence Prefill -> 4 disjoint sequence micro-batches.
    {
        DomainStepPlanner pp4({.replica_count = 1, .pp_size = 4, .coupled_ep = false});
        ReplicaStepOffer o;
        o.replica_id         = 0;
        o.free_compute_slots = 4;
        o.prefill = PrefillOffer{4, 8192, 4096, 128, false, true, {101, 102, 103, 104},
                                 {2048, 2048, 2048, 2048}};
        const auto plan = pp4.plan_step(std::span(&o, 1));
        require(plan.has_value() && plan->decisions[0].micro_batches.size() == 4,
                "PP=4 multi-sequence Prefill did not split into 4 micro-batches");
        std::set<std::uint64_t> seen;
        for (const auto& mb : plan->decisions[0].micro_batches) {
            require(mb.sequence_ids.size() == 1 && mb.token_budget == 2048,
                    "PP=4 multi-sequence Prefill slice mismatch");
            seen.insert(mb.sequence_ids.front());
        }
        require(seen.size() == 4, "PP=4 Prefill micro-batches not disjoint");
    }

    // PP = 4, single long Prefill (16,384 tokens) -> 4 aligned 4096-token micro-chunks.
    {
        DomainStepPlanner pp4({.replica_count = 1, .pp_size = 4, .coupled_ep = false});
        ReplicaStepOffer o;
        o.replica_id         = 0;
        o.free_compute_slots = 4;
        o.prefill            = PrefillOffer{1, 16384, 4096, 128, false, true, {77}, {16384}};
        const auto plan      = pp4.plan_step(std::span(&o, 1));
        require(plan.has_value() && plan->decisions[0].micro_batches.size() == 4,
                "PP=4 long Prefill did not split into 4 aligned micro-chunks");
        std::uint32_t sum = 0;
        for (const auto& mb : plan->decisions[0].micro_batches) {
            require(mb.token_budget == 4096 && mb.sequence_ids == std::vector<std::uint64_t>{77},
                    "PP=4 long Prefill micro-chunk size mismatch");
            sum += mb.token_budget;
        }
        require(sum == 16384, "PP=4 long Prefill chunks did not sum to 16384");
    }
}

// Simulated replica backed by a real Linux eventfd (mirrors ReplicaGroup::poll_fd()) to verify
// ExecutionDomain's single epoll Reactor loop, zero-spin idle CPU, non-lockstep step progression,
// cancellation, and atomic failure-domain isolation!
struct SimRequest {
    std::uint64_t id             = 0;
    std::uint32_t prefill_tokens = 0;
    std::uint32_t decode_steps   = 0;
};

class SimReplicaOwner {
public:
    SimReplicaOwner(std::uint32_t replica_id, ClusterRouter& router)
        : replica_id_(replica_id), router_(router) {
        fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        require(fd_ >= 0, "eventfd failed");
    }

    ~SimReplicaOwner() {
        if (fd_ >= 0) ::close(fd_);
    }

    std::uint32_t replica_id() const noexcept { return replica_id_; }
    int poll_fd() const noexcept { return fd_; }
    bool failed() const noexcept { return failed_; }
    std::string failure_reason() const { return failure_reason_; }

    void on_dispatch(SimRequest req) {
        active_.push_back(req);
        router_.mark_bound(req.id);
    }

    void on_cancel(std::uint64_t req_id) {
        const auto erased = std::erase_if(active_, [&](const SimRequest& r) { return r.id == req_id; });
        if (erased) {
            ++cancelled_count_;
            (void)router_.on_resident_freed(replica_id_, req_id, true);
        }
    }

    void on_domain_failed(std::string_view reason) {
        failed_         = true;
        failure_reason_ = std::string(reason);
        active_.clear();
    }

    bool poll_and_process() {
        std::uint64_t val = 0;
        bool had_signal   = false;
        while (::read(fd_, &val, sizeof(val)) > 0) had_signal = true;
        if (!in_flight_) return had_signal;

        // Complete the simulated GPU step.
        const auto mode = *in_flight_;
        in_flight_.reset();
        if (mode == StepMode::Prefill) {
            for (auto& r : active_) {
                if (r.prefill_tokens > 0) {
                    r.prefill_tokens -= std::min(r.prefill_tokens, last_prefill_budget_);
                    break;
                }
            }
        } else if (mode == StepMode::Decode) {
            for (auto it = active_.begin(); it != active_.end();) {
                if (it->prefill_tokens == 0 && it->decode_steps > 0) {
                    if (--it->decode_steps == 0) {
                        const auto id = it->id;
                        ++completed_count_;
                        it = active_.erase(it);
                        (void)router_.on_resident_freed(replica_id_, id, true);
                        continue;
                    }
                }
                ++it;
            }
        } else if (mode == StepMode::ZeroSource) {
            ++zero_source_count_;
        }
        return true;
    }

    ReplicaStepOffer collect_step_offer() const {
        ReplicaStepOffer o;
        o.replica_id         = replica_id_;
        o.free_compute_slots = in_flight_ ? 0 : 1;
        o.stream_order_ready = !in_flight_;
        std::uint32_t dec_rows = 0, pf_seqs = 0, pf_toks = 0;
        for (const auto& r : active_) {
            if (r.prefill_tokens > 0) {
                ++pf_seqs;
                pf_toks += r.prefill_tokens;
            } else if (r.decode_steps > 0) {
                ++dec_rows;
            }
        }
        if (dec_rows) o.decode = DecodeOffer{dec_rows, 3, {1, 2, 4, 8, 16}, true, {}};
        if (pf_seqs)
            o.prefill = PrefillOffer{pf_seqs, pf_toks, 1024, 128, false, true, {}, {}};
        return o;
    }

    void materialize_and_submit(const ReplicaStepDecision& d) {
        require(!in_flight_, "submitted step while slot occupied");
        in_flight_           = d.mode;
        last_prefill_budget_ = d.prefill_token_budget;
        ++submitted_steps_;
        // Signal eventfd as GPU/Worker completion would on ReplicaGroup::poll_fd().
        const std::uint64_t one = 1;
        const auto w            = ::write(fd_, &one, sizeof(one));
        (void)w;
    }

    std::optional<std::chrono::steady_clock::time_point> next_deadline() const {
        return std::nullopt;
    }

    std::uint32_t completed() const noexcept { return completed_count_; }
    std::uint32_t cancelled() const noexcept { return cancelled_count_; }
    std::uint32_t zero_sources() const noexcept { return zero_source_count_; }

private:
    std::uint32_t replica_id_ = 0;
    ClusterRouter& router_;
    int fd_ = -1;
    std::vector<SimRequest> active_;
    std::optional<StepMode> in_flight_;
    std::uint32_t last_prefill_budget_ = 0;
    std::uint32_t submitted_steps_     = 0;
    std::uint32_t completed_count_     = 0;
    std::uint32_t cancelled_count_     = 0;
    std::uint32_t zero_source_count_   = 0;
    bool failed_                       = false;
    std::string failure_reason_;
};

void test_execution_domain_reactor_end_to_end() {
    const std::vector<ReplicaTopologyDescriptor> descs{
        {0, 0, 0, 8, true},
        {1, 0, 0, 8, true},
        {2, 0, 0, 8, true},
        {3, 0, 0, 8, true},
    };
    ClusterRouter router(descs, 16);

    std::vector<std::unique_ptr<SimReplicaOwner>> replicas;
    for (std::uint32_t r = 0; r < 4; ++r)
        replicas.push_back(std::make_unique<SimReplicaOwner>(r, router));

    ExecutionDomain<SimReplicaOwner, SimRequest>::Config cfg;
    cfg.domain_id                            = 0;
    cfg.failure_domain_id                    = 0;
    cfg.planner.replica_count                = 4;
    cfg.planner.coupled_ep                   = true;
    cfg.planner.cross_replica_prefill_budget = 512;
    cfg.planner.max_consecutive_prefill_steps = 4; // Allow hybrid continuous progress without idle

    ExecutionDomain<SimReplicaOwner, SimRequest> domain(cfg, std::move(replicas), &router);

    // 1. Verify idle ExecutionDomain Reactor burns ~0% CPU (no 1ms/100ms polling).
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const double cpu0 = process_cpu_seconds();
    const auto t0     = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double idle_cpu_pct = (process_cpu_seconds() - cpu0) / wall * 100.0;
    std::cout << "execution_domain_idle_cpu_pct=" << idle_cpu_pct << "%\n";
    require(idle_cpu_pct < 0.5, "idle ExecutionDomain Reactor burned excessive CPU");

    // 2. Dispatch mixed Prefill + Decode workload across all 4 replicas + 1 cancellation!
    for (std::uint64_t id = 1; id <= 12; ++id) {
        const auto d = router.admit_and_route({id, 1024, 16, false, {}});
        require(d.kind == RouteOutcomeKind::Assigned, "failed to route request");
        domain.dispatch(d.replica_id, SimRequest{id, id % 3 == 0 ? 2048U : 512U, 12});
        if (id == 12) domain.cancel(d.replica_id, id);
    }

    // Wait for all 11 non-cancelled requests to complete!
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (router.stats().active_outstanding == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(router.stats().active_outstanding == 0,
            "ExecutionDomain did not complete all mixed coupled-EP requests");

    std::uint32_t total_completed = 0, total_cancelled = 0;
    DomainPlannerStats final_stats{};
    domain.run_on_reactor([&](std::span<std::unique_ptr<SimReplicaOwner>> reps,
                              const DomainPlannerStats& st) {
        for (const auto& r : reps) {
            total_completed += r->completed();
            total_cancelled += r->cancelled();
        }
        final_stats = st;
    });
    const double ping_pong_pct =
        final_stats.total_active_replica_slots
            ? static_cast<double>(final_stats.forced_zero_source_with_work) /
                  static_cast<double>(final_stats.total_active_replica_slots) * 100.0
            : 0.0;
    std::cout << "domain_e2e: completed=" << total_completed << " cancelled=" << total_cancelled
              << " steps=" << final_stats.total_steps << " hybrid=" << final_stats.hybrid_steps
              << " graph_decode=" << final_stats.graph_decode_steps
              << " forced_zero_pct=" << ping_pong_pct << "%\n";
    require(total_completed + total_cancelled == 12 && total_completed >= 11,
            "completed+cancelled count mismatch");
    require(ping_pong_pct < 5.0, "ExecutionDomain ping-pong forced ZeroSource rate >= 5%");

    // 3. Failure injection -> atomically isolates failure domain 0 in ClusterRouter!
    domain.inject_failure("simulated worker crash");
    const auto fail_dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!domain.failed() && std::chrono::steady_clock::now() < fail_dl)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(domain.failed() && !router.is_replica_healthy(0) && !router.is_replica_healthy(3),
            "ExecutionDomain failure did not isolate failure domain in ClusterRouter");

    // 4. Stopping the domain must reject subsequent barrier commands instead of deadlocking.
    domain.stop_and_join();
    bool threw_after_stop = false;
    try {
        domain.run_on_reactor(
            [](std::span<std::unique_ptr<SimReplicaOwner>>, const DomainPlannerStats&) {});
    } catch (const std::runtime_error&) { threw_after_stop = true; }
    require(threw_after_stop, "run_on_reactor after stop_and_join did not reject cleanly");
}

void test_coupled_ep_multi_traversal_control_lockstep() {
    DomainPlannerConfig cfg;
    cfg.replica_count = 2;
    cfg.pp_size       = 1;
    cfg.coupled_ep    = true;
    DomainStepPlanner planner(cfg);

    // 1. Replica 0 needs 3 control traversals, Replica 1 is idle -> ZeroSource gets control_rounds=3.
    {
        std::vector<ReplicaStepOffer> offers(2);
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].control            = ControlOffer{.runnable_rows = 1, .traversals = 3};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;

        const auto plan = planner.plan_step(offers);
        require(plan.has_value(), "expected coupled-EP control plan");
        require(plan->decisions[0].mode == StepMode::Control &&
                    plan->decisions[0].control_rounds == 3,
                "active control replica did not keep control_rounds=3");
        require(plan->decisions[1].mode == StepMode::ZeroSource &&
                    plan->decisions[1].auto_retire && plan->decisions[1].control_rounds == 3,
                "idle coupled-EP peer did not get matching ZeroSource control_rounds=3");
    }

    // 2. Mismatched control traversal counts (3 vs 2) -> Replica 0 executes Control(3) while
    //    Replica 1 defers to ZeroSource(3) so collective round counts match identically.
    {
        std::vector<ReplicaStepOffer> offers(2);
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].control            = ControlOffer{.runnable_rows = 1, .traversals = 3};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        offers[1].control            = ControlOffer{.runnable_rows = 1, .traversals = 2};

        const auto plan = planner.plan_step(offers);
        require(plan.has_value(), "expected coupled-EP mismatched control plan");
        require(plan->decisions[0].mode == StepMode::Control &&
                    plan->decisions[0].control_rounds == 3,
                "primary control replica should run 3 traversals");
        require(plan->decisions[1].mode == StepMode::ZeroSource &&
                    plan->decisions[1].auto_retire && plan->decisions[1].control_rounds == 3,
                "mismatched control peer should defer to matching ZeroSource(3)");
    }
}

void test_graph_first_planner_and_lookahead_pipeline() {
    // 1. Graph-first mode: graph_pad_skew_threshold = 0.0 disables skew-induced Eager fallback
    //    even at 16:1 row skew across DP8+EP8, AND allow_cross_replica_hybrid_moe = false keeps
    //    Decode 100% on CUDA Graph!
    {
        DomainPlannerConfig cfg;
        cfg.replica_count                  = 8;
        cfg.coupled_ep                     = true;
        cfg.graph_pad_skew_threshold       = 0.0; // disabled -> Graph-first
        cfg.allow_cross_replica_hybrid_moe = false;
        cfg.enable_decode_lookahead        = true;
        DomainStepPlanner planner(cfg);

        std::vector<ReplicaStepOffer> offers(8);
        for (std::uint32_t i = 0; i < 8; ++i) {
            offers[i].replica_id         = i;
            offers[i].free_compute_slots = 2;
            offers[i].decode             = DecodeOffer{
                            .runnable_rows                   = (i == 0) ? 16U : 1U, // 16:1 skew!
                            .max_draft_tokens                = 0,
                            .graph_buckets                   = {1, 4, 8, 16},
                            .supports_eager                  = true,
                            .variable_speculative_acceptance = false};
        }
        const auto plan = planner.plan_step(offers);
        require(plan.has_value(), "Graph-first DP8 Decode plan expected");
        for (const auto& d : plan->decisions) {
            require(d.mode == StepMode::Decode && d.use_cuda_graph && d.graph_bucket_rows == 16U,
                    "Graph-first must never kick skewed Decode to Eager");
            require(d.lookahead_eligible,
                    "standard Graph Decode with lookahead enabled must be lookahead_eligible");
        }

        // Variable-length speculative verification must clear lookahead_eligible cleanly.
        offers[3].decode->variable_speculative_acceptance = true;
        offers[3].decode->max_draft_tokens                = 3;
        const auto spec_plan = planner.plan_step(offers);
        require(spec_plan.has_value() && spec_plan->decisions[0].use_cuda_graph &&
                    !spec_plan->decisions[0].lookahead_eligible,
                "variable speculative acceptance must fall back from device lookahead cleanly");

        // Mixed Decode + Prefill with allow_cross_replica_hybrid_moe = false must stay Graph Decode
        // (never Eager Hybrid) and alternate cleanly with bounded Pure Prefill!
        offers[3].decode->variable_speculative_acceptance = false;
        offers[3].decode->max_draft_tokens                = 0;
        offers[7].prefill = PrefillOffer{.runnable_sequences     = 1,
                                         .total_remaining_tokens = 1024,
                                         .max_chunk_tokens       = 1024};
        for (int s = 0; s < 6; ++s) {
            const auto mp = planner.plan_step(offers);
            require(mp.has_value() && !mp->is_hybrid_step,
                    "allow_cross_replica_hybrid_moe=false must never emit Eager Hybrid");
            if (mp->decisions[0].mode == StepMode::Decode)
                require(mp->decisions[0].use_cuda_graph, "Decode stays 100% Graph");
        }
        require(planner.stats().eager_decode_steps == 0,
                "Graph-first mode must record 0 eager Decode steps");
    }

    // 2. LookaheadPipeline host state machine: Depth=1 steady-state, EOS rollback preserving
    //    untouched recurrent slot, KV headroom guard, variable speculative depth=0, cancel/preempt
    //    & dynamic-insert drain!
    {
        LookaheadPipeline pipe;
        std::vector<LookaheadRowState> rows{
            {.request_id = 100, .kv_frontier = 10, .kv_capacity = 20, .authoritative_state = RecurrentStateSlot::SlotA},
            {.request_id = 200, .kv_frontier = 15, .kv_capacity = 20, .authoritative_state = RecurrentStateSlot::SlotA},
        };
        pipe.bind_batch(/*sig=*/1, rows);
        require(pipe.state() == LookaheadPipeline::State::Idle, "initial Idle");

        // Variable speculative decode only allows Depth=0 (max 1 flight in flight).
        const auto vf = pipe.record_launch(1, 1, /*fixed_width=*/false);
        require(!vf.optimistic && !pipe.can_launch_next(1, false),
                "variable speculative acceptance must cap depth to 0 (1 flight)");
        const std::array<bool, 2> no_eos{false, false};
        const auto vc = pipe.complete_oldest(no_eos);
        require(!vc.discarded && pipe.rows()[0].kv_frontier == 11 &&
                    pipe.rows()[0].authoritative_state == RecurrentStateSlot::SlotB,
                "slot 0 commit flips authoritative_state to SlotB");

        // Re-bind for standard Depth=1 lookahead: launch step 10 (slot 0) + optimistic step 11 (slot 1)!
        pipe.bind_batch(/*sig=*/2, pipe.rows());
        const auto f0 = pipe.record_launch(10, 2, true);
        require(pipe.state() == LookaheadPipeline::State::Primed && f0.slot == 0 && !f0.optimistic,
                "step 10 primes slot 0");
        require(pipe.can_launch_next(2, true), "Depth=1 allows launching optimistic step 11");
        const auto f1 = pipe.record_launch(11, 2, true);
        require(pipe.state() == LookaheadPipeline::State::Pipelined && f1.slot == 1 && f1.optimistic,
                "step 11 pipelines slot 1");
        require(!pipe.can_launch_next(2, true), "Depth=1 caps in-flight flights at 2");

        // Step 10 completes with EOS on row 1 while step 11 is ALREADY in flight!
        const std::array<bool, 2> row1_eos{false, true};
        const auto c10 = pipe.complete_oldest(row1_eos);
        require(!c10.discarded && c10.triggered_rollback &&
                    c10.finished_requests.size() == 1 && c10.finished_requests[0] == 200,
                "EOS on step 10 must trigger rollback of in-flight step 11");
        require(pipe.state() == LookaheadPipeline::State::Draining && !pipe.can_launch_next(2, true),
                "EOS rollback must drain before launching new steps");
        const auto frontier0_after_10 = pipe.rows()[0].kv_frontier;
        const auto frontier1_after_10 = pipe.rows()[1].kv_frontier;
        const auto state1_after_10    = pipe.rows()[1].authoritative_state;
        require(state1_after_10 == RecurrentStateSlot::SlotB,
                "step 10 (slot 0) finalized state must be SlotB");

        // Step 11 retires: must be DISCARDED without advancing kv_frontier or mutating SlotB!
        const auto c11 = pipe.complete_oldest(no_eos);
        require(c11.discarded && pipe.state() == LookaheadPipeline::State::Idle &&
                    pipe.total_rollbacks() == 1,
                "rolled-back step 11 must be discarded cleanly");
        require(pipe.rows()[0].kv_frontier == frontier0_after_10 &&
                    pipe.rows()[1].kv_frontier == frontier1_after_10 &&
                    pipe.rows()[1].authoritative_state == RecurrentStateSlot::SlotB,
                "rolled-back step 11 must leave step 10 KV frontier and recurrent SlotB intact");

        // KV headroom guard: kv_capacity == kv_frontier + 1 allows depth=0 but blocks depth=1!
        std::vector<LookaheadRowState> tight_rows{
            {.request_id = 300, .kv_frontier = 19, .kv_capacity = 20}};
        pipe.bind_batch(/*sig=*/3, tight_rows);
        require(pipe.can_launch_next(3, true), "1-token headroom allows depth=0 launch");
        (void)pipe.record_launch(20, 3, true);
        require(!pipe.can_launch_next(3, true),
                "depth=1 optimistic launch must require >= 2 preallocated KV slots ahead");
        pipe.update_kv_capacity(0, 22);
        require(pipe.can_launch_next(3, true), "after KV page growth, depth=1 becomes allowed");
        (void)pipe.record_launch(21, 3, true);

        // Cancel / dynamic batch mutation drains cleanly and discards optimistic flight.
        pipe.request_drain(/*discard_optimistic=*/true);
        require(pipe.state() == LookaheadPipeline::State::Draining, "request_drain enters Draining");
        const std::array<bool, 1> single_no_eos{false};
        const auto c20 = pipe.complete_oldest(single_no_eos);
        const auto c21 = pipe.complete_oldest(single_no_eos);
        require(!c20.discarded && c21.discarded && pipe.is_drained(),
                "hard drain commits step 20 and discards optimistic step 21");
    }
}

void test_coupled_vocab_planner_lockstep() {
    DomainPlannerConfig cfg;
    cfg.replica_count                  = 2;
    cfg.pp_size                        = 1;
    cfg.coupled_ep                     = true;
    cfg.coupled_mtp_ep                 = false; // Even with ReplicaLocal MTP EP, coupled_vocab locks MTP head!
    cfg.coupled_vocab                  = true;
    cfg.allow_cross_replica_hybrid_moe = true;
    DomainStepPlanner planner(cfg);

    // 1. Ordinary Decode (width=1, wants_top1=true) + ZeroSource -> KeysWithLse (2) + Graph!
    {
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].decode = DecodeOffer{.runnable_rows            = 3,
                                       .max_draft_tokens         = 0,
                                       .graph_buckets            = {1, 4, 8},
                                       .supports_eager           = true,
                                       .wants_top1_probabilities = true};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        const auto plan              = planner.plan_step(offers);
        require(plan.has_value() && plan->decisions.size() == 2, "coupled_vocab ordinary decode plan");
        require(plan->decisions[0].mode == StepMode::Decode && plan->decisions[0].use_cuda_graph &&
                    plan->decisions[0].graph_bucket_rows == 4,
                "ordinary decode uses Graph bucket 4");
        require(plan->decisions[1].mode == StepMode::ZeroSource && plan->decisions[1].auto_retire,
                "idle replica uses auto_retire ZeroSource");
        require(plan->decisions[0].vocab_slot_cols == 4 && plan->decisions[1].vocab_slot_cols == 4 &&
                    plan->decisions[0].vocab_mode == 2 && plan->decisions[1].vocab_mode == 2,
                "ordinary decode + ZeroSource agree on KeysWithLse (2) and slot_cols=4");
    }

    // 2. Speculative Decode (draft=3, width=4) + ZeroSource -> Keys (1), slot_cols=16, mtp_rounds=3!
    {
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].decode = DecodeOffer{.runnable_rows            = 3,
                                       .max_draft_tokens         = 3,
                                       .graph_buckets            = {1, 4, 8},
                                       .supports_eager           = true,
                                       .wants_top1_probabilities = true};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        const auto plan              = planner.plan_step(offers);
        require(plan.has_value(), "coupled_vocab verify decode plan");
        require(plan->decisions[0].use_cuda_graph && plan->decisions[0].vocab_slot_cols == 16 &&
                    plan->decisions[1].vocab_slot_cols == 16 && plan->decisions[0].vocab_mode == 1 &&
                    plan->decisions[1].vocab_mode == 1,
                "verify decode + ZeroSource agree on Keys (1) and slot_cols=16");
        require(plan->decisions[0].mtp_rounds == 3 && plan->decisions[1].mtp_rounds == 3 &&
                    plan->decisions[0].mtp_max_tokens == 4 && plan->decisions[1].mtp_max_tokens == 4,
                "coupled_vocab enforces MTP lockstep rounds=3 max_tokens=4 even if coupled_mtp_ep=false");
    }

    // 2b. Partial-draft Verify Graph (remaining=3 -> draft=2, graph_verify_width=4) + ZeroSource:
    //     active MTP rounds = 2, while target Graph width stays 4 -> dom_max & vocab_slot_cols = 16!
    {
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].decode = DecodeOffer{.runnable_rows            = 3,
                                       .max_draft_tokens         = 2,
                                       .graph_buckets            = {1, 4, 8},
                                       .supports_eager           = true,
                                       .wants_top1_probabilities = true,
                                       .graph_verify_width       = 4};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        const auto plan              = planner.plan_step(offers);
        require(plan.has_value() && plan->decisions[0].use_cuda_graph &&
                    plan->decisions[0].mtp_rounds == 2 && plan->decisions[1].mtp_rounds == 2 &&
                    plan->decisions[0].domain_max_tokens == 16 &&
                    plan->decisions[1].domain_max_tokens == 16 &&
                    plan->decisions[0].vocab_slot_cols == 16 &&
                    plan->decisions[1].vocab_slot_cols == 16 &&
                    plan->decisions[0].vocab_mode == 1 && plan->decisions[1].vocab_mode == 1,
                "partial-draft Verify Graph aligns dom_max & vocab_slot_cols to graph_verify_width=4");
    }

    // 3. Grammar Mask / Penalty Decode -> forces Eager + FullLogits (3)!
    {
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].decode = DecodeOffer{.runnable_rows     = 2,
                                       .max_draft_tokens  = 3,
                                       .graph_buckets     = {1, 4},
                                       .supports_eager    = true,
                                       .needs_full_logits = true};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        const auto plan              = planner.plan_step(offers);
        require(plan.has_value() && !plan->decisions[0].use_cuda_graph &&
                    plan->decisions[0].vocab_mode == 3 && plan->decisions[1].vocab_mode == 3 &&
                    plan->decisions[0].vocab_slot_cols == 8 && plan->decisions[1].vocab_slot_cols == 8,
                "Grammar/Penalty decode forces Eager + FullLogits (3) across all replicas");
    }

    // 4. Prefill intermediate chunk (rem > budget) -> vocab_slot_cols=0, vocab_mode=0 (zero vocab comm)!
    {
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].prefill            = PrefillOffer{.runnable_sequences        = 1,
                                                    .total_remaining_tokens    = 2048,
                                                    .max_chunk_tokens          = 512,
                                                    .chunk_alignment           = 128,
                                                    .sequence_ids              = {1},
                                                    .sequence_remaining_tokens = {2048}};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        const auto plan              = planner.plan_step(offers);
        require(plan.has_value() && plan->decisions[0].vocab_slot_cols == 0 &&
                    plan->decisions[1].vocab_slot_cols == 0 && plan->decisions[0].vocab_mode == 0,
                "intermediate prefill skips coupled vocab completely");
    }

    // 5. Hybrid step (Decode draft=3 + Finishing Prefill) -> agreed Keys (1) + MTP lockstep!
    {
        DomainStepPlanner hybrid_planner(cfg);
        std::array<ReplicaStepOffer, 2> offers{};
        offers[0].replica_id         = 0;
        offers[0].free_compute_slots = 1;
        offers[0].decode = DecodeOffer{.runnable_rows    = 2,
                                       .max_draft_tokens = 3,
                                       .graph_buckets    = {1, 4},
                                       .supports_eager   = true};
        offers[1].replica_id         = 1;
        offers[1].free_compute_slots = 1;
        offers[1].prefill            = PrefillOffer{.runnable_sequences        = 1,
                                                    .total_remaining_tokens    = 256,
                                                    .max_chunk_tokens          = 512,
                                                    .chunk_alignment           = 128,
                                                    .sequence_ids              = {2},
                                                    .sequence_remaining_tokens = {256}};
        const auto plan              = hybrid_planner.plan_step(offers);
        require(plan.has_value() && plan->is_hybrid_step &&
                    plan->decisions[0].vocab_slot_cols == 8 &&
                    plan->decisions[1].vocab_slot_cols == 8 &&
                    plan->decisions[0].vocab_mode == 1 && plan->decisions[1].vocab_mode == 1 &&
                    plan->decisions[1].mtp_rounds == 3 && plan->decisions[1].mtp_max_tokens == 2,
                "hybrid decode+prefill agrees on Keys (1), slot_cols=8, and MTP lockstep");
    }
}

} // namespace

int main() {
    try {
        test_heterogeneous_4replica_decode_and_hybrid_gates();
        test_pp_micro_batch_splitter();
        test_coupled_ep_multi_traversal_control_lockstep();
        test_execution_domain_reactor_end_to_end();
        test_graph_first_planner_and_lookahead_pipeline();
        test_coupled_vocab_planner_lockstep();
        std::cout << "PASS DomainStepPlanner (incl. Graph-first & coupled_vocab), LookaheadPipeline, PP micro-batches, and ExecutionDomain Reactor\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
