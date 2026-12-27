#include "ninfer/engine/engine.h"
#include "ninfer/engine/scheduler.h"

#include <doctest.h>

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

namespace {
using ninfer::ServingRole;
using namespace ninfer::context;
using namespace ninfer::engine;
using namespace ninfer::model;

struct SplitBackend final : ExecutionBackend {
    std::vector<CollectiveEnvelope> commands;
    std::vector<StepOutcome> ready;

    void submit_envelope(const CollectiveEnvelope& env) override { commands.push_back(env); }
    std::vector<StepOutcome> poll_outcomes(std::uint64_t) override {
        return std::exchange(ready, {});
    }
    std::uint32_t released = 0;
    void on_release_sequence(std::uint32_t, SequenceId) override { ++released; }

    void complete(std::size_t index, bool tokens, bool retired, bool eos = false) {
        const auto& env = commands.at(index);
        StepOutcome out;
        out.step_id = env.step_id;
        out.flight_slot = env.flight_slot;
        out.tokens_ready = tokens;
        out.device_retired = retired;
        if (retired) out.completed_epochs.compute_epoch = env.step_id;
        if (tokens) {
            const auto& w = env.replica_commands.front().work.front();
            SequenceStepOutput row;
            row.request_id = w.request_id;
            row.seq_id = w.seq_id;
            row.generated_tokens = {42};
            row.hit_eos = eos;
            out.outputs.push_back(std::move(row));
        }
        ready.push_back(std::move(out));
    }
};

EngineConfig hybrid_config(std::uint32_t pp) {
    ParallelConfig parallel;
    parallel.pp_size = pp;
    ContextSchema schema;
    schema.model_id = "hybrid";
    schema.paged_tracks = {{"kv", TrackResidency::DeviceResident, 64, 0, 256, {}, 4096}};
    schema.state_image = StateImageSpec{"state", StatePersistence::Durable, 0, 256, {}, 4096};
    EngineConfig config;
    config.topology = build_topology(parallel);
    config.model_spec.context_schema = compile_schema(schema);
    config.model_spec.vocab_size = 256;
    config.model_spec.max_context_tokens = 131072;
    config.scheduler.max_prefill_tokens_per_step = 16384;
    config.context_config.device_arena_bytes = 128ULL << 20;
    config.enable_prefix_cache = true;
    config.cache_policy.sparse_stride_blocks = 64;
    return config;
}

TEST_CASE("PP prefill scales with pending work, stage overhead and pipeline depth") {
    SchedulerPolicy policy;
    policy.max_prefill_tokens_per_step = 16384;
    CHECK(policy.pp_stage_overhead_tokens == 1024);
    SchedulableSeq seq;
    auto budget = [&](unsigned pp, unsigned block = 64, unsigned in_flight = 0) {
        return StepScheduler(policy)
            .build_offer(0, 1, ServingRole::Unified, false, false, std::span(&seq, 1), {}, 0,
                         pp, block, in_flight)
            .prefill_budget;
    };

    struct Case {
        unsigned tokens, pp2, pp4, pp8;
    };
    for (Case c : {Case{131072, 11648, 6720, 4416}, {262144, 16384, 9472, 6208}}) {
        CAPTURE(c.tokens);
        seq.total_tokens = c.tokens;
        seq.computed_tokens = 0;
        CHECK(budget(2) == c.pp2);
        CHECK(budget(4) == c.pp4);
        CHECK(budget(8) == c.pp8);
        // Moving a chunk from the unscheduled frontier to a flight preserves W.
        seq.computed_tokens = 8192;
        CHECK(budget(4, 64, 8192) == c.pp4);
    }
    seq.total_tokens = 131072;
    seq.computed_tokens = 0;
    CHECK(budget(4, 128) == 6784);
    CHECK(budget(1) == 16384);
    policy.pp_stage_overhead_tokens = 256;
    CHECK(budget(4) == 3392);
    policy.max_prefill_tokens_per_step = 2048;
    CHECK(budget(4) == 2048);
    policy.min_pp_chunk_tokens = 4096;
    seq.computed_tokens = 131008;
    CHECK(budget(4) == 2048);
    policy.min_pp_chunk_tokens = 0;
    CHECK(budget(4) == 2048);
}

TEST_CASE("PP prefill switches to steady per-stage sizing only when pipeline is continuously saturated") {
    SchedulerPolicy policy;
    policy.max_prefill_tokens_per_step = 16384;
    const StepScheduler scheduler(policy);

    auto run = [&](unsigned isl, unsigned in_flight, bool steady) {
        SchedulableSeq seq{};
        seq.total_tokens = isl;
        return scheduler
            .build_offer(0, 1, ServingRole::Unified, false, false, std::span(&seq, 1), {}, 0,
                         8, 64, in_flight, steady)
            .prefill_budget;
    };

    // Cold wave on PP8 charges (P - 1) bubble overhead.
    CHECK(run(4096, 7 * 4096, false) == 2240);
    CHECK(run(8192, 7 * 8192, false) == 3136);
    CHECK(run(32768, 7 * 32768, false) == 6208);

    // Sustained saturated stream removes the cold bubble and preserves whole/cap chunks.
    CHECK(run(4096, 7 * 4096, true) == 4096);
    CHECK(run(8192, 7 * 8192, true) == 8192);
    CHECK(run(32768, 7 * 32768, true) == 16384);
}

TEST_CASE("PP prefill snaps only a near-sized head within the effective budget") {
    // Keep W at 3072 so the PP4 optimum is exactly 1024, independent of the head.
    const StepScheduler scheduler({.budget = BudgetPolicy::ItlSloGuard});
    SchedulableSeq rows[2];
    rows[0].computed_tokens = 16384;
    rows[1].is_decode_ready = true;
    struct Case {
        unsigned remaining, expected;
    };
    for (Case c : {Case{767, 1024}, {768, 768}, {999, 999}, {1280, 1280}, {1281, 1024}}) {
        CAPTURE(c.remaining);
        rows[0].total_tokens = rows[0].computed_tokens + c.remaining;
        auto budget = [&](unsigned count) {
            return scheduler.build_offer(0, 1, ServingRole::Unified, false, false,
                                         std::span(rows, count), {}, 0, 4, 64, 3072 - c.remaining)
                .prefill_budget;
        };
        CHECK(budget(1) == c.expected);
        CHECK(budget(2) == std::min(1024U, c.expected));
    }
}

TEST_CASE("PP prefill packs repeat tails and shrinks on the first offer after a spike") {
    SchedulerPolicy policy;
    policy.max_prefill_tokens_per_step = 16384;
    const StepScheduler scheduler(policy);
    std::vector<SchedulableSeq> rows(9);
    rows.front().request_id = 1;
    rows.front().total_tokens = 131072;
    for (unsigned i = 1; i < rows.size(); ++i) {
        rows[i].request_id = i + 1;
        rows[i].computed_tokens = 131008;
        rows[i].total_tokens = 131072;
    }
    auto offer = [&](unsigned in_flight) {
        return scheduler.build_offer(0, 1, ServingRole::Unified, false, false, rows, {}, 0,
                                     4, 64, in_flight);
    };
    DomainPlanner planner;
    const auto burst = offer(0);
    REQUIRE(burst.prefill_budget == 6720);
    auto first = planner.plan_step(1, 0, std::span(&burst, 1), {}, policy, 0, 0, false);
    REQUIRE(first);
    const auto& work = first->replica_commands.front().work;
    REQUIRE(work.size() == 9);
    CHECK(work.back().request_id == 1);
    CHECK(work.back().token_count == 6208);
    CHECK_FALSE(work.back().sample);

    rows.erase(rows.begin());
    const auto tails = offer(64); // Still in flight, but the 128K request has drained.
    REQUIRE(tails.prefill_budget == 512);
    auto next = planner.plan_step(2, 0, std::span(&tails, 1), {}, policy, 0, 0, false);
    REQUIRE(next);
    const auto& packed = next->replica_commands.front().work;
    REQUIRE(packed.size() == 8);
    for (const auto& w : packed) {
        CHECK(w.token_offset == 131008);
        CHECK(w.token_count == 64);
        CHECK(w.sample);
    }
    CHECK(offer(2560).prefill_budget == 1024);
    CHECK(offer(64).prefill_budget == 512);
}

TEST_CASE("PP prefill fills the space after a sampling tail up to the next checkpoint") {
    struct Case {
        unsigned length, boundary, budget, packed;
    };
    for (Case c : {Case{512, 0, 512, 448}, {512, 320, 512, 320}, {1536, 0, 768, 704}}) {
        CAPTURE(c.length);
        CAPTURE(c.boundary);
        SchedulableSeq rows[2];
        rows[0].request_id = 1;
        rows[0].total_tokens = 64;
        rows[1].request_id = 2;
        rows[1].total_tokens = c.length;
        rows[1].next_capture_token = c.boundary;
        const auto offer = StepScheduler({}).build_offer(
            0, 1, ServingRole::Unified, false, false, rows, {}, 0, 4);
        REQUIRE(offer.prefill_budget == c.budget);
        DomainPlanner planner;
        auto step = planner.plan_step(1, 0, std::span(&offer, 1), {}, {}, 0, 0, false);
        REQUIRE(step);
        const auto& work = step->replica_commands.front().work;
        REQUIRE(work.size() == 2);
        CHECK(work.front().token_count == 64);
        CHECK(work.front().sample);
        CHECK(work.back().request_id == 2);
        CHECK(work.back().token_count == c.packed);
        CHECK_FALSE(work.back().sample);
    }
}

TEST_CASE("EngineCore uses pipeline order only when the user leaves order automatic") {
    struct Case {
        unsigned pp;
        OrderPolicy order, pipeline_order;
        RequestId first;
    };
    using enum OrderPolicy;
    for (Case c : {Case{1, Auto, SrptAging, 1}, {4, Auto, SrptAging, 2}, {4, Auto, Fcfs, 1},
                   {4, Fcfs, SrptAging, 1}, {4, SrptAging, Fcfs, 2}}) {
        CAPTURE(c.pp);
        CAPTURE(c.order);
        CAPTURE(c.pipeline_order);
        auto config = hybrid_config(c.pp);
        config.scheduler.order = c.order;
        config.scheduler.pipeline_order = c.pipeline_order;
        SplitBackend backend;
        EngineCore engine(config, backend);
        for (RequestId id : {1U, 2U}) {
            RequestSpec req;
            req.request_id = id;
            req.arrival_ns = id;
            req.prompt_tokens.assign(id == 1 ? 4096 : 64, 1);
            (void)engine.submit(std::move(req));
        }
        REQUIRE(engine.tick(1000));
        REQUIRE_FALSE(backend.commands.empty());
        const auto& work = backend.commands.front().replica_commands.front().work;
        REQUIRE_FALSE(work.empty());
        CHECK(work.front().request_id == c.first);
    }
}

TEST_CASE("Speculative next proposal can start before device retirement without slot reuse") {
    for (const auto role : {ServingRole::Unified, ServingRole::DecodeOnly}) {
        for (const bool overlap : {false, true}) {
            CAPTURE(static_cast<int>(role));
            CAPTURE(overlap);
            auto config = hybrid_config(1);
            config.initial_role = role;
            config.model_spec.max_draft_tokens = 3;
            config.scheduler.speculative.enabled = true;
            config.scheduler.speculative.max_draft_tokens = 3;
            config.scheduler.speculative.overlap_retirement = overlap;
            SplitBackend backend;
            EngineCore engine(config, backend);
            RequestSpec req;
            req.prompt_tokens = {1, 2, 3, 4};
            req.max_output_tokens = 16;
            RequestId id = 0;
            std::size_t first_spec_idx = 0;
            if (role == ServingRole::Unified) {
                id = engine.submit(std::move(req));
                REQUIRE(engine.tick(1000));
                backend.complete(0, true, true);
                REQUIRE(engine.tick(2000));
                first_spec_idx = 1;
            } else {
                auto& store = engine.context_store(0);
                const std::uint32_t target[] = {1};
                auto alloc = store.begin_pd_import_sequence({}, target, true);
                REQUIRE(alloc);
                store.set_sequence_importing(alloc->seq_id, false);
                EngineCore::AdoptedPdSequence adopted;
                adopted.seq_id = alloc->seq_id;
                adopted.table_row = alloc->table_row;
                adopted.has_draft_context = true;
                req.pd_first_token = 42;
                id = engine.adopt_imported_sequence(std::move(req), std::move(adopted));
                REQUIRE(engine.tick(2000));
                first_spec_idx = 0;
            }
            const std::size_t expected_after_first = first_spec_idx + 1U;
            REQUIRE(backend.commands.size() == expected_after_first);
            REQUIRE(backend.commands[first_spec_idx].replica_commands.front().mode ==
                    StepMode::SpeculativeVerify);
            backend.complete(first_spec_idx, true, false);
            REQUIRE(engine.tick(3000));
            CHECK(backend.commands.size() == (overlap ? expected_after_first + 1U
                                                      : expected_after_first));
            CHECK_FALSE(engine.is_drained());
            if (overlap) {
                CHECK(backend.commands[first_spec_idx + 1U].flight_slot !=
                      backend.commands[first_spec_idx].flight_slot);
            }
            backend.complete(first_spec_idx, false, true);
            REQUIRE(engine.tick(4000));
            REQUIRE(backend.commands.size() == expected_after_first + 1U);
            REQUIRE(engine.cancel(id));
            backend.complete(first_spec_idx + 1U, true, true);
            (void)engine.tick(5000);
            CHECK(engine.is_drained());
            CHECK(engine.context_store(0).sequence_count() == 0U);
        }
    }
}

TEST_CASE("Speculative token delivery keeps the retiring reader pinned until finish or cancel") {
    for (bool eos : {false, true}) {
        auto config = hybrid_config(1);
        config.model_spec.max_draft_tokens = 3;
        config.scheduler.speculative.enabled = true;
        config.scheduler.speculative.max_draft_tokens = 3;
        SplitBackend backend;
        EngineCore engine(config, backend);
        RequestSpec req;
        req.prompt_tokens.assign(63, 1);
        req.max_output_tokens = 16;
        const auto id = engine.submit(std::move(req));
        REQUIRE(engine.tick(1000));
        backend.complete(0, true, true);
        REQUIRE(engine.tick(2000));
        REQUIRE(backend.commands.size() == 2);
        engine.pause_drain();
        backend.complete(1, true, false, eos);
        REQUIRE(engine.tick(3000));
        REQUIRE(engine.request_status(id)->generated_tokens == 2);
        if (!eos) REQUIRE(engine.cancel(id));
        for (const auto& ev : engine.poll_events()) CHECK_FALSE(ev.finished);
        CHECK(engine.stats().steps_completed == 1);
        CHECK(backend.released == 0);
        CHECK(engine.context_store(0).sequence_count() == 1);
        CHECK_FALSE(engine.is_drained());
        backend.complete(1, false, true);
        REQUIRE(engine.tick(4000));
        CHECK(engine.stats().steps_completed == 2);
        CHECK(engine.is_drained());
        CHECK(backend.released == 1);
        CHECK(engine.context_store(0).sequence_count() == 0);
        auto events = engine.poll_events();
        REQUIRE(events.size() == 1);
        CHECK(events.front().finish_reason == (eos ? FinishReason::Eos : FinishReason::Cancelled));
    }
}

TEST_CASE("Speculative window admits one successor and retires old slots in order") {
    auto config = hybrid_config(1);
    config.model_spec.max_draft_tokens = 3;
    config.scheduler.speculative.enabled = true;
    config.scheduler.speculative.max_draft_tokens = 3;
    SplitBackend backend;
    EngineCore engine(config, backend);
    RequestSpec req;
    req.prompt_tokens.assign(63, 1);
    req.max_output_tokens = 16;
    const auto id = engine.submit(std::move(req));
    REQUIRE(engine.tick(1000));
    backend.complete(0, true, true);
    REQUIRE(engine.tick(2000));
    backend.complete(1, true, false);
    REQUIRE(engine.tick(3000));
    REQUIRE(backend.commands.size() == 3);
    CHECK(backend.commands[2].replica_commands[0].work[0].token_offset == 64);
    CHECK(backend.commands[2].replica_commands[0].work[0].input_tokens.front() == 42);
    backend.complete(2, true, false);
    REQUIRE(engine.tick(4000));
    CHECK(backend.commands.size() == 3);
    CHECK(engine.stats().steps_completed == 1);
    backend.complete(1, false, true);
    REQUIRE(engine.tick(5000));
    REQUIRE(backend.commands.size() == 4);
    CHECK(backend.commands[3].flight_slot == backend.commands[1].flight_slot);
    CHECK(engine.request_status(id)->generated_tokens == 3);
    REQUIRE(engine.cancel(id));
    backend.complete(2, false, true);
    REQUIRE(engine.tick(6000));
    CHECK(backend.released == 0);
    backend.complete(3, true, true);
    REQUIRE(engine.tick(7000));
    CHECK(backend.released == 1);
    CHECK(engine.is_drained());
}

TEST_CASE("KV pressure cannot evict a logically committed speculative reader") {
    auto config = hybrid_config(1);
    ContextSchema schema;
    schema.model_id = "hybrid";
    schema.paged_tracks = {{"kv", TrackResidency::DeviceResident, 64, 0, 256, {}, kChunkBytes}};
    schema.state_image = StateImageSpec{"state", StatePersistence::Durable, 0, 256, {}, kChunkBytes};
    config.model_spec.context_schema = compile_schema(schema);
    config.context_config.device_arena_bytes = 2 * kChunkBytes;
    config.model_spec.max_draft_tokens = 3;
    config.scheduler.speculative.enabled = true;
    config.scheduler.speculative.max_draft_tokens = 3;
    SplitBackend backend;
    EngineCore engine(config, backend);
    RequestSpec req;
    req.prompt_tokens.assign(60, 1);
    req.max_output_tokens = 16;
    const auto id = engine.submit(std::move(req));
    REQUIRE(engine.tick(1000));
    backend.complete(0, true, true);
    REQUIRE(engine.tick(2000));
    REQUIRE(backend.commands.size() == 2);
    REQUIRE(backend.commands[1].replica_commands[0].mode == StepMode::SpeculativeVerify);
    RequestSpec waiting;
    waiting.prompt_tokens = {2};
    waiting.max_output_tokens = 1;
    const auto next = engine.submit(std::move(waiting));
    backend.complete(1, true, false);
    REQUIRE(engine.tick(3000));
    CHECK(engine.request_status(id)->generated_tokens == 2);
    REQUIRE(engine.cancel(id));
    (void)engine.tick(4000);
    CHECK(engine.stats().preemptions == 0);
    CHECK(backend.released == 0);
    CHECK(engine.context_store(0).sequence_count() == 1);
    CHECK(backend.commands.size() == 2);
    backend.complete(1, false, true);
    REQUIRE(engine.tick(5000));
    CHECK(backend.released == 1);
    (void)engine.tick(6000);
    REQUIRE(backend.commands.size() == 3);
    CHECK(backend.commands[2].replica_commands[0].work[0].request_id == next);
    backend.complete(2, true, true);
    REQUIRE(engine.tick(7000));
    CHECK(backend.released == 2);
    CHECK(engine.is_drained());
}

} // namespace
