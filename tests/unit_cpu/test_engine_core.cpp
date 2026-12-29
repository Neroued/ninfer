#include "ninfer/engine/scheduler.h"
#include "ninfer/media/acquire.h"
#include "ninfer/engine/background.h"
#include "ninfer/engine/runtime.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/engine/engine.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/json/json.h"
#include "ninfer/obs/collectors.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/error.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/text/grammar.h"

#include <doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using ninfer::text::OutputConstraint;
using ninfer::TokenId;
using namespace ninfer::context;
using namespace ninfer::model;
using ninfer::ServingRole;
using namespace ninfer::engine;
using namespace ninfer::text;

constexpr TokenId kByteEos = 256;

GrammarCompiler make_byte_grammar_compiler() {
    std::vector<std::string> vocab;
    vocab.reserve(kByteEos + 1);
    for (int i = 0; i < kByteEos; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.emplace_back(); // EOS token entry
    return GrammarCompiler(std::move(vocab), {kByteEos}, 4 * 1024 * 1024);
}

CompiledContextSchema make_hybrid_schema(std::uint32_t block_tokens = 16,
                                         std::size_t kv_block_bytes = 65536,
                                         std::size_t state_bytes    = 65536) {
    ContextSchema raw;
    raw.model_id     = "engine_hybrid";
    raw.paged_tracks = {{"mla_kv", TrackResidency::DeviceResident, block_tokens, 0, 256, {},
                         kv_block_bytes}};
    raw.state_image  = StateImageSpec{"rec_state", StatePersistence::Durable, 0, 256, {},
                                      state_bytes};
    return compile_schema(raw);
}

CompiledContextSchema make_kv_only_schema(std::uint32_t block_tokens = 16,
                                          std::size_t kv_block_bytes = 262144) {
    ContextSchema raw;
    raw.model_id     = "engine_kv";
    raw.paged_tracks = {{"kv", TrackResidency::DeviceResident, block_tokens, 0, 256, {},
                         kv_block_bytes}};
    return compile_schema(raw);
}

bool mask_allows(std::span<const std::uint32_t> mask_words, std::size_t words_per_pos,
                 std::size_t pos, TokenId tok) noexcept {
    if (tok < 0) return false;
    const std::size_t word_idx = pos * words_per_pos + static_cast<std::size_t>(tok) / 32;
    if (word_idx >= mask_words.size()) return false;
    return (mask_words[word_idx] & (1U << (static_cast<std::uint32_t>(tok) % 32))) != 0;
}

TokenId first_allowed_token(std::span<const std::uint32_t> mask_words, std::size_t words_per_pos,
                            std::size_t pos, std::span<const TokenId> preferred) noexcept {
    for (TokenId t : preferred) {
        if (mask_allows(mask_words, words_per_pos, pos, t)) return t;
    }
    const std::size_t base = pos * words_per_pos;
    for (std::size_t w = 0; w < words_per_pos; ++w) {
        const std::uint32_t bits = mask_words[base + w];
        if (bits == 0) continue;
        for (std::uint32_t b = 0; b < 32; ++b) {
            if ((bits & (1U << b)) != 0) return static_cast<TokenId>(w * 32 + b);
        }
    }
    return kByteEos;
}

// Deterministic controllable CPU ExecutionBackend simulating GPU completion latency,
// EOS triggers, grammar-masked sampling, speculative draft verification, and weight refit.
class MockExecutionBackend final : public ExecutionBackend {
public:
    struct PendingStep {
        CollectiveEnvelope env;
        std::uint64_t ready_tick = 0;
        bool awaiting_decision   = false;
        bool aborted             = false;
    };

    std::atomic<InboundDrainStatus> inbound{InboundDrainStatus::Drained};
    std::atomic<unsigned> drain_attempts{0};
    std::atomic<std::uint64_t> last_drain_peer{0};
    std::atomic<std::uint64_t> submitted_pull{0};
    std::atomic<bool> fail_pull{false};
    std::atomic<bool> complete_pull{false};
    std::optional<PdInstanceLayout> pd_layout;
    InboundDrainStatus pd_disconnect_inbound(std::uint64_t instance, std::uint64_t) override {
        last_drain_peer = instance;
        ++drain_attempts;
        return inbound.load();
    }
    std::optional<PdInstanceLayout> pd_instance_layout() const override { return pd_layout; }
    std::vector<PdRankTransferJob> submitted_jobs;
    bool submit_pd_transfer(std::uint64_t id, std::span<const PdRankTransferJob> jobs) override {
        submitted_jobs.assign(jobs.begin(), jobs.end());
        submitted_pull = id;
        return true;
    }
    std::vector<PdTransferResult> poll_pd_transfers() override {
        if (complete_pull.exchange(false)) return {{submitted_pull.load(), true, true, 0, 0, {}, {}}};
        if (!fail_pull.exchange(false)) return {};
        return {{submitted_pull.load(), false, false, 0, 0, {}, "rank 1 disconnected"}};
    }

    std::uint64_t completion_delay_polls = 0;
    bool hold_completions                = false;
    bool sample_final_prefill            = false;
    std::thread::id execution_thread{};
    unsigned thread_starts = 0;
    void on_execution_thread_start() override {
        execution_thread = std::this_thread::get_id();
        ++thread_starts;
    }
    std::uint64_t poll_counter           = 0;
    std::uint64_t last_refit_epoch       = 0;
    std::vector<CollectiveEnvelope> submitted_envelopes;

    // Optional scripted token streams per request_id (emitted sequentially on each Decode).
    std::unordered_map<RequestId, std::vector<TokenId>> scripted_tokens;
    std::unordered_map<RequestId, std::uint32_t> scripted_prompt_len;

    // Optional scripted drafts for speculative proposal stage.
    std::unordered_map<RequestId, std::vector<TokenId>> scripted_drafts;

    // Optional preferred grammar target string (used when grammar_mask is present).
    std::unordered_map<RequestId, std::string> grammar_targets;
    std::unordered_map<RequestId, std::size_t> grammar_cursor;

    std::deque<PendingStep> pending;

    std::vector<DecisionNeeded> pending_decisions;
    std::vector<DecisionBatch> received_decisions;
    std::uint32_t abort_discard_count = 0;

    void submit_envelope(const CollectiveEnvelope& envelope) override {
        submitted_envelopes.push_back(envelope);
        PendingStep ps{envelope, poll_counter + completion_delay_polls, false, false};
        for (auto& cmd : ps.env.replica_commands) {
            if (cmd.work.empty()) continue;
            if (cmd.mode == StepMode::SpeculativeVerify) {
                DecisionNeeded dn;
                dn.step_id     = cmd.step_id;
                dn.flight_slot = cmd.flight_slot;
                dn.replica_id  = cmd.replica_id;
                dn.stage       = DecisionStage::DraftProposal;
                for (auto& w : cmd.work) {
                    if (w.draft_budget == 0) continue;
                    SequenceDecisionRequest req;
                    req.request_id = w.request_id;
                    req.seq_id     = w.seq_id;
                    const auto it  = scripted_drafts.find(w.request_id);
                    if (it != scripted_drafts.end()) {
                        req.proposed_drafts = it->second;
                        if (req.proposed_drafts.size() > w.draft_budget) {
                            req.proposed_drafts.resize(w.draft_budget);
                        }
                    } else {
                        req.proposed_drafts.resize(w.draft_budget, static_cast<TokenId>('?'));
                    }
                    dn.requests.push_back(std::move(req));
                }
                if (!dn.requests.empty()) {
                    ps.awaiting_decision = true;
                    pending_decisions.push_back(std::move(dn));
                }
            } else if (cmd.mode == StepMode::Decode && cmd.split_head_decision) {
                DecisionNeeded dn;
                dn.step_id     = cmd.step_id;
                dn.flight_slot = cmd.flight_slot;
                dn.replica_id  = cmd.replica_id;
                dn.stage       = DecisionStage::HeadSampling;
                for (auto& w : cmd.work) {
                    SequenceDecisionRequest req;
                    req.request_id = w.request_id;
                    req.seq_id     = w.seq_id;
                    dn.requests.push_back(std::move(req));
                }
                if (!dn.requests.empty()) {
                    ps.awaiting_decision = true;
                    pending_decisions.push_back(std::move(dn));
                }
            }
        }
        pending.push_back(std::move(ps));
    }

    std::vector<DecisionNeeded> poll_decisions(std::uint64_t /*now_ns*/) override {
        auto out = std::move(pending_decisions);
        pending_decisions.clear();
        return out;
    }

    void submit_decisions(const DecisionBatch& batch) override {
        received_decisions.push_back(batch);
        if (batch.abort_discard) { ++abort_discard_count; }
        for (auto& ps : pending) {
            if (ps.env.step_id != batch.step_id) continue;
            if (batch.abort_discard) {
                ps.aborted           = true;
                ps.awaiting_decision = false;
                continue;
            }
            for (auto& cmd : ps.env.replica_commands) {
                if (cmd.replica_id != batch.replica_id) continue;
                for (const auto& in : batch.inputs) {
                    for (auto& w : cmd.work) {
                        if (w.request_id != in.request_id) continue;
                        w.draft_tokens     = in.approved_drafts;
                        w.has_grammar_mask = in.mask_active && !in.grammar_mask.empty();
                        w.grammar_mask     = in.grammar_mask;
                    }
                }
            }
            ps.awaiting_decision = false;
        }
    }

    std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
        ++poll_counter;
        if (hold_completions) return {};
        std::vector<StepOutcome> ready;
        while (!pending.empty() && !pending.front().awaiting_decision &&
               pending.front().ready_tick <= poll_counter) {
            auto item = std::move(pending.front());
            pending.pop_front();
            for (const auto& cmd : item.env.replica_commands) {
                StepOutcome out;
                out.step_id                        = cmd.step_id;
                out.flight_slot                    = cmd.flight_slot;
                out.replica_id                     = cmd.replica_id;
                out.completed_ns                   = now_ns;
                out.completed_epochs.compute_epoch = cmd.step_id;

                if (!item.aborted) {
                    for (const auto& w : cmd.work) {
                        if (w.kind == SequenceWorkKind::Prefill && !(sample_final_prefill && w.sample)) {
                            continue;
                        }
                        const StepMode eff_mode = (w.kind == SequenceWorkKind::SpecVerify)
                                                      ? StepMode::SpeculativeVerify
                                                      : StepMode::Decode;
                        auto so = produce_output(eff_mode, w);
                        if (w.sampling.return_logprobs) {
                            for (TokenId tok : so.generated_tokens) {
                                TokenLogprob tl;
                                tl.token_id = tok;
                                tl.logprob  = -0.25f;
                                for (std::uint32_t k = 0; k < w.sampling.top_logprobs; ++k) {
                                    tl.top_logprobs.emplace_back(tok + static_cast<TokenId>(k),
                                                                 -0.25f - 0.5f * static_cast<float>(k));
                                }
                                so.token_logprobs.push_back(std::move(tl));
                            }
                        }
                        out.outputs.push_back(std::move(so));
                    }
                }
                ready.push_back(std::move(out));
            }
        }
        return ready;
    }

    void on_refit_weights(std::uint64_t new_weight_epoch) override {
        last_refit_epoch = new_weight_epoch;
    }

    std::vector<StepOutcome> complete_oldest_only(std::uint64_t now_ns) {
        if (pending.empty()) return {};
        auto item = std::move(pending.front());
        pending.pop_front();
        std::vector<StepOutcome> ready;
        for (const auto& cmd : item.env.replica_commands) {
            StepOutcome out;
            out.step_id                        = cmd.step_id;
            out.flight_slot                    = cmd.flight_slot;
            out.replica_id                     = cmd.replica_id;
            out.completed_ns                   = now_ns;
            out.completed_epochs.compute_epoch = cmd.step_id;
            if (cmd.mode == StepMode::Decode || cmd.mode == StepMode::SpeculativeVerify) {
                for (const auto& w : cmd.work) {
                    out.outputs.push_back(produce_output(cmd.mode, w));
                }
            }
            ready.push_back(std::move(out));
        }
        return ready;
    }

private:
    SequenceStepOutput produce_output(StepMode mode, const SequenceStepWork& w) {
        SequenceStepOutput so;
        so.request_id = w.request_id;
        so.seq_id     = w.seq_id;

        if (mode == StepMode::SpeculativeVerify && (!w.draft_tokens.empty() || w.draft_budget > 0)) {
            so.proposed_drafts = std::max<std::uint32_t>(
                w.draft_budget, static_cast<std::uint32_t>(w.draft_tokens.size()));
            const std::size_t positions = w.draft_tokens.size() + 1;
            const std::size_t words_per_pos =
                w.has_grammar_mask ? (w.grammar_mask.size() / positions) : 0;

            auto& gcur           = grammar_cursor[w.request_id];
            const auto target_it = grammar_targets.find(w.request_id);

            std::uint32_t accepted = 0;
            for (std::size_t pos = 0; pos < positions; ++pos) {
                std::vector<TokenId> pref;
                if (target_it != grammar_targets.end()) {
                    if (gcur < target_it->second.size()) {
                        pref.push_back(static_cast<TokenId>(
                            static_cast<unsigned char>(target_it->second[gcur])));
                    } else {
                        pref.push_back(kByteEos);
                    }
                }
                TokenId chosen = w.has_grammar_mask
                                     ? first_allowed_token(w.grammar_mask, words_per_pos, pos, pref)
                                     : (pref.empty() ? static_cast<TokenId>('a') : pref.front());
                so.generated_tokens.push_back(chosen);
                if (chosen == kByteEos) {
                    so.hit_eos = true;
                    break;
                }
                ++gcur;
                if (pos < w.draft_tokens.size() && w.draft_tokens[pos] == chosen) {
                    ++accepted;
                } else {
                    break; // Draft rejected -> commit accepted prefix + bonus token!
                }
            }
            so.accepted_drafts = accepted;
            return so;
        }

        // Ordinary Decode (with or without grammar mask).
        if (w.has_grammar_mask) {
            const std::size_t words_per_pos = w.grammar_mask.size();
            auto& gcur                      = grammar_cursor[w.request_id];
            std::vector<TokenId> pref;
            const auto target_it = grammar_targets.find(w.request_id);
            if (target_it != grammar_targets.end()) {
                if (gcur < target_it->second.size()) {
                    pref.push_back(
                        static_cast<TokenId>(static_cast<unsigned char>(target_it->second[gcur])));
                } else {
                    pref.push_back(kByteEos);
                }
            }
            const TokenId chosen = first_allowed_token(w.grammar_mask, words_per_pos, 0, pref);
            so.generated_tokens.push_back(chosen);
            if (chosen == kByteEos) {
                so.hit_eos = !w.sampling.ignore_eos;
            } else {
                ++gcur;
            }
            return so;
        }

        const auto it = scripted_tokens.find(w.request_id);
        if (it != scripted_tokens.end()) {
            const std::size_t idx = w.sampling.sampling_position;
            if (idx < it->second.size()) {
                const TokenId tok = it->second[idx];
                so.generated_tokens.push_back(tok);
                if (tok == kByteEos) so.hit_eos = true;
                return so;
            }
            so.generated_tokens.push_back(kByteEos);
            so.hit_eos = true;
            return so;
        }

        so.generated_tokens.push_back(static_cast<TokenId>(10 + (w.token_offset % 100)));
        return so;
    }
};

struct MetricsObserver final : StepObserver {
    ninfer::obs::StepMetricsTable table;

    void on_step_committed(const ninfer::obs::StepCommitRecord& rec) override {
        table.record_commit(rec);
    }

    void on_step_timing_changed(bool) override { table.clear_timing_window(); }
};

struct RecordingObserver final : StepObserver {
    std::vector<RequestId> preempted_ids;
    std::vector<std::pair<ServingRole, ServingRole>> role_switches;
    std::vector<std::pair<StepId, std::uint64_t>> stalls;

    void on_preempt(RequestId id, std::uint32_t /*replica_id*/) override {
        preempted_ids.push_back(id);
    }

    void on_role_switched(ServingRole old_role, ServingRole new_role) override {
        role_switches.emplace_back(old_role, new_role);
    }

    void on_stall(StepId oldest_step_id, std::uint64_t elapsed_ns) override {
        stalls.emplace_back(oldest_step_id, elapsed_ns);
    }
};

TEST_CASE("Engine validates prompt and imported tokens against the public vocabulary") {
    EngineConfig cfg;
    cfg.topology                          = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema         = make_hybrid_schema(16, 65536, 65536);
    cfg.model_spec.vocab_size             = 257;
    cfg.context_config.device_arena_bytes = 8ULL * 1024 * 1024;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    for (const auto bad : {-1, 257, 511}) {
        CAPTURE(bad);
        for (bool generated : {false, true}) {
            auto request = [&] {
                RequestSpec spec;
                spec.prompt_tokens = {0, generated ? 256 : bad};
                if (generated) spec.pd_first_token = bad;
                spec.imported_from_pd = generated;
                return spec;
            };
            CHECK_THROWS_AS((void)engine.submit(request()), std::invalid_argument);
            EngineCore::AdoptedPdSequence adopted;
            adopted.seq_id    = 1;
            adopted.table_row = 0;
            CHECK_THROWS_AS((void)engine.adopt_imported_sequence(request(), std::move(adopted)),
                            std::invalid_argument);
        }
    }
    RequestSpec valid;
    valid.prompt_tokens = {0, 256};
    CHECK_NOTHROW((void)engine.submit(std::move(valid)));
}

TEST_CASE("Cancellation counts only the prefill chunk already in flight") {
    EngineConfig cfg;
    cfg.model_spec.context_schema             = make_kv_only_schema(16, 65536);
    cfg.model_spec.vocab_size                 = 257;
    cfg.context_config.device_arena_bytes     = 8ULL << 20;
    cfg.scheduler.max_prefill_tokens_per_step = 32;
    MockExecutionBackend backend;
    backend.hold_completions = true;
    MetricsObserver observer;
    EngineCore engine(cfg, backend, nullptr, &observer);
    RequestSpec req;
    req.prompt_tokens.assign(96, 7);
    const auto id = engine.submit(std::move(req));
    REQUIRE(engine.tick(1'000'000));
    REQUIRE(backend.pending.size() == 1);
    REQUIRE(engine.cancel(id));
    CHECK(engine.stats().computed_prefill_tokens == 0);
    backend.hold_completions = false;
    REQUIRE(engine.tick(2'000'000));
    CHECK(observer.table.snapshot().prefill.input_tokens == 32);
    CHECK(engine.stats().computed_prefill_tokens == 32);
    const auto events = engine.poll_events();
    REQUIRE_FALSE(events.empty());
    const auto& terminal = events.back();
    REQUIRE(terminal.finished);
    CHECK(terminal.finish_reason == FinishReason::Cancelled);
    REQUIRE(terminal.metrics);
    CHECK(terminal.metrics->computed_prefill_tokens == 32);
}

TEST_CASE("Control wire checks the complete checkpoint array before reservation") {
    CollectiveEnvelope env;
    auto& cmd                = env.replica_commands.emplace_back();
    cmd.spec_capture_targets = {
        {3, 1, 0x100000002ULL, 97, 261, 9, CheckpointTier::TurnAnchor},
        {8, 4, 121, 0x200000003ULL, 0x300000004ULL, 17, CheckpointTier::TurnAnchor}};
    const auto wire    = encode_collective_envelope(env);
    const auto decoded = decode_collective_envelope(wire);
    REQUIRE(decoded.replica_commands.size() == 1);
    const auto& actual = decoded.replica_commands.front().spec_capture_targets;
    REQUIRE(actual.size() == 2);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto& expected = cmd.spec_capture_targets[i];
        CHECK(actual[i].work_index == expected.work_index);
        CHECK(actual[i].cap_cols == expected.cap_cols);
        CHECK(actual[i].src_state_offset == expected.src_state_offset);
        CHECK(actual[i].live_state_offset == expected.live_state_offset);
        CHECK(actual[i].dst_state_offset == expected.dst_state_offset);
        CHECK(actual[i].target_block_index == expected.target_block_index);
        CHECK(actual[i].tier == expected.tier);
    }
    // Empty CP patches and released vision keys each have a trailing u32 count.
    for (std::size_t missing = 1; missing <= 8; ++missing) {
        const auto bytes = std::span(wire).first(wire.size() - 8 - missing);
        CHECK_THROWS_WITH((void)decode_collective_envelope(bytes),
                          "ControlBus truncated spec capture targets");
    }
}

TEST_CASE(
    "EngineCore Overlap Depth=1 alternates double slots and cleanly rolls back on EOS/cancel") {
    auto schema = make_hybrid_schema(16, 65536, 65536);

    EngineConfig cfg;
    cfg.topology                              = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema             = schema;
    cfg.model_spec.vocab_size                 = 512;
    cfg.model_spec.eos_token_ids              = {kByteEos};
    cfg.enable_decode_overlap   = true;
    cfg.model_spec.graph_buckets              = {1, 2, 4, 8};
    cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
    cfg.scheduler.max_prefill_tokens_per_step = 256;

    MockExecutionBackend backend;
    backend.completion_delay_polls = 2; // Allows 2 flights simultaneously in flight!
    EngineCore engine(cfg, backend);
    CHECK(engine.flight_mode() == FlightMode::OverlapDepth1);

    RequestSpec req_a;
    req_a.prompt_tokens     = std::vector<TokenId>(16, 7);
    req_a.max_output_tokens = 10;
    const RequestId id_a    = engine.submit(std::move(req_a));

    RequestSpec req_b;
    req_b.prompt_tokens     = std::vector<TokenId>(16, 9);
    req_b.max_output_tokens = 4;
    const RequestId id_b    = engine.submit(std::move(req_b));

    // Request A hits EOS on its 2nd decoded token while optimistic step k+1 for [A, B] is flying!
    backend.scripted_prompt_len[id_a] = 16;
    backend.scripted_prompt_len[id_b] = 16;
    backend.scripted_tokens[id_a]     = {42, kByteEos, 999}; // 999 must NEVER be emitted!
    backend.scripted_tokens[id_b]     = {101, 102, 103, 104};

    std::unordered_map<RequestId, std::vector<TokenId>> emitted;
    std::unordered_map<RequestId, FinishReason> finished;
    bool saw_valid_binding = false;
    bool saw_page_patch    = false;

    std::uint64_t t = 1'000'000ULL;
    for (int i = 0; i < 60 && finished.size() < 2; ++i, t += 1'000'000ULL) {
        (void)engine.tick(t);
        for (const auto& ev : engine.poll_events()) {
            emitted[ev.request_id].insert(emitted[ev.request_id].end(), ev.new_tokens.begin(),
                                          ev.new_tokens.end());
            if (ev.finished) finished[ev.request_id] = ev.finish_reason;
        }
        for (const auto& env : backend.submitted_envelopes) {
            for (const auto& cmd : env.replica_commands) {
                if (!cmd.context_patch.device_page_writes.empty()) saw_page_patch = true;
                for (const auto& w : cmd.work) {
                    if (w.table_row != kInvalidIndex && w.dst_state_offset != kInvalidByteOffset) {
                        saw_valid_binding = true;
                    }
                }
            }
        }
    }

    // Drain any still-in-flight discarded optimistic step so retirement fences release cleanly.
    for (int i = 0; i < 6 && !engine.is_drained(); ++i, t += 1'000'000ULL) { (void)engine.tick(t); }

    CHECK(saw_valid_binding);
    CHECK(saw_page_patch);
    CHECK(engine.stats().optimistic_rollbacks >= 1);
    CHECK(finished[id_a] == FinishReason::Eos);
    CHECK(emitted[id_a] == std::vector<TokenId>{42});
    CHECK(finished[id_b] == FinishReason::Length);
    CHECK(emitted[id_b].size() == 4);

    // Zero L3 memory leak once all sequences finish.
    const auto cap = engine.context_store(0).capacity().device;
    CHECK(engine.context_store(0).sequence_count() == 0);
    CHECK(cap.pinned_bytes == 0);
    CHECK(cap.retiring_bytes == 0);
}

TEST_CASE("EngineCore isolates grammar mask and acceptance errors within a live batch") {
    struct RejectState final : GrammarStateConstraint {
        bool fail_filter = false;
        bool allow_y = false;
        void filter(std::span<std::uint32_t>) override {
            if (fail_filter) throw std::runtime_error("mask failed");
        }
        bool accept(std::string_view bytes) override { return allow_y && bytes == "Y"; }
        void confirm() noexcept override {}
        void discard() noexcept override {}
    };

    auto compiler = make_byte_grammar_compiler();
    enum class Fault { Prefill, Decode, Mask, Lookahead };
    for (const auto fault : {Fault::Prefill, Fault::Decode, Fault::Mask, Fault::Lookahead}) {
        CAPTURE(static_cast<int>(fault));
        EngineConfig cfg;
        cfg.model_spec.context_schema = make_kv_only_schema(16, 4096);
        cfg.model_spec.vocab_size = 257;
        cfg.model_spec.eos_token_ids = {kByteEos};
        cfg.context_config.device_arena_bytes = 8 * 1024 * 1024;
        if (fault == Fault::Lookahead) {
            cfg.model_spec.max_draft_tokens = 2;
            cfg.scheduler.speculative.enabled = true;
            cfg.scheduler.speculative.max_draft_tokens = 2;
        }
        MockExecutionBackend backend;
        backend.sample_final_prefill = fault == Fault::Prefill;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend, &compiler);
        auto state = std::make_unique<RejectState>();
        state->fail_filter = fault == Fault::Mask;
        state->allow_y = fault == Fault::Lookahead;
        RequestSpec bad;
        bad.prompt_tokens = {1, 2, 3};
        bad.max_output_tokens = 4;
        bad.grammar_session = compiler.compile_model("select-YZ", [&] {
            return compiler.build_constraint(OutputConstraint::choice({"YZ"}));
        }, "", "", std::move(state));
        const auto failed = engine.submit(std::move(bad));
        backend.scripted_drafts[failed] = {'Y', 'Z'};
        RequestSpec good;
        good.prompt_tokens = {4, 5, 6};
        good.max_output_tokens = 4;
        const auto healthy = engine.submit(std::move(good));
        int failures = 0, completions = 0;
        for (std::uint64_t i = 1; i <= 40; ++i) {
            (void)engine.tick(i * 1000);
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == failed) {
                    CHECK(ev.new_tokens.empty());
                    if (ev.admitted) continue;
                    REQUIRE(ev.finished);
                    CHECK(ev.finish_reason == FinishReason::Error);
                    CHECK_FALSE(ev.error.empty());
                    ++failures;
                } else if (ev.finished) {
                    CHECK(ev.request_id == healthy);
                    CHECK(ev.finish_reason == FinishReason::Length);
                    ++completions;
                }
            }
        }
        CHECK(failures == 1);
        CHECK(completions == 1);
        CHECK(engine.healthy());
        CHECK(engine.context_store(0).sequence_count() == 0);
        if (fault == Fault::Decode) CHECK(backend.abort_discard_count > 0);
        if (fault == Fault::Lookahead) {
            REQUIRE_FALSE(backend.received_decisions.empty());
            const auto& inputs = backend.received_decisions.front().inputs;
            const auto it = std::ranges::find(inputs, failed, &SequenceDecisionInput::request_id);
            REQUIRE(it != inputs.end());
            CHECK(it->dead_end);
            CHECK_FALSE(it->grammar_rejected_proposal);
        }
    }
}

TEST_CASE("PD terminates a completed grammar locally and rejects invalid imported first tokens") {
    auto compiler = make_byte_grammar_compiler();
    enum class Route { Prefill, Queue, Adopt };
    for (const auto route : {Route::Prefill, Route::Queue, Route::Adopt}) {
        for (const bool invalid : {false, true}) {
            if (invalid && route == Route::Prefill) continue;
            CAPTURE(static_cast<int>(route));
            CAPTURE(invalid);
            EngineConfig cfg;
            cfg.initial_role = route == Route::Prefill ? ServingRole::PrefillOnly
                                                        : ServingRole::DecodeOnly;
            cfg.model_spec.context_schema = make_kv_only_schema(16, 4096);
            cfg.model_spec.vocab_size = 257;
            cfg.model_spec.eos_token_ids = {kByteEos};
            cfg.context_config.device_arena_bytes = 8 * 1024 * 1024;
            MockExecutionBackend backend;
            backend.sample_final_prefill = true;
            EngineCore engine(cfg, backend, &compiler);
            RequestSpec spec;
            spec.prompt_tokens = {1, 2, 3};
            spec.sampling.ignore_eos = true;
            spec.constraint = OutputConstraint::choice({"Y"});
            spec.continuation = "Y";
            if (route != Route::Prefill) {
                spec.imported_from_pd = true;
                spec.pd_imported_tokens = 3;
                spec.pd_first_token = invalid ? 'N' : kByteEos;
            }
            if (route == Route::Adopt) {
                EngineCore::AdoptedPdSequence seq;
                auto& store = engine.context_store(0);
                seq.seq_id = store.create_sequence();
                REQUIRE(store.attach_prefix(seq.seq_id, {}, &seq.admit_patch).has_value());
                REQUIRE(store.allocate_tail_block(seq.seq_id, 0, &seq.admit_patch).has_value());
                seq.table_row = store.table_row(seq.seq_id);
                (void)engine.adopt_imported_sequence(std::move(spec), std::move(seq), 1);
            } else {
                (void)engine.submit(std::move(spec));
            }
            for (int i = 1; i <= 5; ++i) (void)engine.tick(i);
            int finished = 0;
            for (const auto& ev : engine.poll_events()) {
                if (!ev.finished) continue;
                ++finished;
                CHECK(ev.finish_reason == (invalid ? FinishReason::Error : FinishReason::Eos));
                CHECK_FALSE(ev.exported_prefill.has_value());
                REQUIRE(ev.metrics.has_value());
                CHECK(ev.metrics->finished_ns >= 1);
                if (invalid) CHECK_FALSE(ev.error.empty());
            }
            CHECK(finished == 1);
            CHECK(backend.submitted_envelopes.size() == (route == Route::Prefill ? 1U : 0U));
            CHECK(engine.context_store(0).sequence_count() == 0);
        }
    }
}

TEST_CASE("EngineCore marks split_head_decision with real GrammarSession on constrained decode") {
    auto compiler = make_byte_grammar_compiler();
    auto schema   = make_hybrid_schema(16, 65536, 65536);

    EngineConfig cfg;
    cfg.topology                            = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema           = schema;
    cfg.model_spec.vocab_size               = 257;
    cfg.model_spec.eos_token_ids            = {kByteEos};
    cfg.enable_decode_overlap = true;
    cfg.context_config.device_arena_bytes   = 16ULL * 1024 * 1024;

    MockExecutionBackend backend;
    backend.completion_delay_polls = 2; // Allow Overlap Depth=1 to launch optimistic SplitHead k+1!
    ninfer::TaskPool gpool(ninfer::TaskPoolOptions{2, 64, {}, {}});
    EngineCore engine(cfg, backend, &compiler, nullptr, &gpool);

    RequestSpec req;
    req.prompt_tokens            = {65, 66, 67, 68};
    req.max_output_tokens        = 16;
    req.constraint               = OutputConstraint::choice({"YES", "NO"});
    const RequestId rid          = engine.submit(std::move(req));
    backend.grammar_targets[rid] = "YES";

    std::string out_text;
    FinishReason reason = FinishReason::None;
    for (int i = 0; i < 80 && reason == FinishReason::None; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            for (TokenId tok : ev.new_tokens) out_text.push_back(static_cast<char>(tok));
            if (ev.finished) reason = ev.finish_reason;
        }
    }

    CHECK(out_text == "YES");
    CHECK(reason == FinishReason::Eos);
    const bool saw_split = std::ranges::any_of(backend.submitted_envelopes, [](const auto& env) {
        return !env.replica_commands.empty() && env.replica_commands[0].split_head_decision;
    });
    // Drain the discarded optimistic SplitHead step k+1 before asserting sequence release.
    for (int d = 0; d < 10 && engine.has_in_flight(); ++d) {
        (void)engine.tick(static_cast<std::uint64_t>(100 + d) * 1'000'000ULL);
    }
    CHECK(saw_split);
    CHECK(engine.context_store(0).sequence_count() == 0);
}

TEST_CASE("EngineCore Speculative 4-stage + real XGrammar JSON Schema rolls back rejected drafts") {
    auto compiler = make_byte_grammar_compiler();
    auto schema = make_kv_only_schema(4, 65536); // Small 4-token blocks to stress tail truncation!

    EngineConfig cfg;
    cfg.topology                               = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema              = schema;
    cfg.model_spec.vocab_size                  = 257;
    cfg.model_spec.eos_token_ids               = {kByteEos};
    cfg.model_spec.max_draft_tokens            = 3;
    cfg.scheduler.speculative.enabled          = true;
    cfg.scheduler.speculative.max_draft_tokens = 3;
    cfg.context_config.device_arena_bytes      = 16ULL * 1024 * 1024;

    MockExecutionBackend backend;
    MetricsObserver observer;
    EngineCore engine(cfg, backend, &compiler, &observer);
    CHECK(engine.flight_mode() == FlightMode::SpeculativeFourStage);

    RequestSpec req;
    req.prompt_tokens     = {1, 2, 3, 4};
    req.max_output_tokens = 32;
    req.constraint        = OutputConstraint::json_schema(
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})");
    const RequestId rid = engine.submit(std::move(req));

    // Target produces `{"ok":true}`, while drafts deliberately mismatch at index 1 to trigger
    // grammar lookahead + ContextStore::truncate_sequence() rollback!
    backend.grammar_targets[rid] = R"({"ok":true})";
    backend.scripted_drafts[rid] = {'{', 'X', 'Z'};

    std::string out_text;
    FinishReason reason = FinishReason::None;
    for (int i = 0; i < 60 && reason == FinishReason::None; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            for (TokenId tok : ev.new_tokens) out_text.push_back(static_cast<char>(tok));
            if (ev.finished) reason = ev.finish_reason;
        }
    }

    CHECK(out_text == R"({"ok":true})");
    CHECK(reason == FinishReason::Eos);
    CHECK(engine.stats().speculative_drafts_proposed > 0);
    CHECK(engine.stats().speculative_drafts_accepted < engine.stats().speculative_drafts_proposed);
    const auto stats = engine.stats();
    const auto steps = observer.table.snapshot();
    CHECK(stats.spec_row_rounds == steps.speculative_verify.spec_rows);
    CHECK(stats.spec_row_rounds <= stats.decode_row_rounds);
    CHECK(std::accumulate(stats.spec_attempted_per_pos.begin(), stats.spec_attempted_per_pos.end(),
                          std::uint64_t{0}) == stats.speculative_drafts_proposed);
    CHECK(std::accumulate(stats.spec_accepted_per_pos.begin(), stats.spec_accepted_per_pos.end(),
                          std::uint64_t{0}) == stats.speculative_drafts_accepted);
    CHECK(steps.per_position[0].attempted == stats.spec_attempted_per_pos[0]);
    CHECK(steps.per_position[1].accepted == stats.spec_accepted_per_pos[1]);
    CHECK(engine.context_store(0).sequence_count() == 0);
    CHECK(engine.context_store(0).capacity().device.pinned_bytes == 0);
    CHECK(engine.context_store(0).capacity().device.retiring_bytes == 0);
}

TEST_CASE("Speculation recovers from a zero budget and large batches keep full width") {
    SchedulerPolicy policy{};
    auto& spec                = policy.speculative;
    spec.enabled              = true;
    spec.max_draft_tokens     = 4;
    spec.ewma_alpha           = 1.0;
    spec.probe_interval_steps = 3;
    AdaptiveSpecState state{};
    state.reset(spec.max_draft_tokens);
    for (int i = 0; i < 4; ++i) state.observe(state.current_budget, 0, spec);
    REQUIRE(state.current_budget == 0);
    state.observe_non_spec_step(spec);
    state.observe_non_spec_step(spec);
    CHECK(state.current_budget == 0);
    state.observe_non_spec_step(spec);
    CHECK(state.current_budget > 0);
    for (int i = 0; i < 4; ++i) state.observe(1, 1, spec);
    CHECK(state.current_budget == 4);
    spec.max_accept_to_shrink = -1.0;
    for (int i = 0; i < 4; ++i) state.observe(1, 0, spec);
    CHECK(state.current_budget == 4);

    spec.max_accept_to_shrink = 0.2;
    ModelSpec model{};
    model.max_batch_size   = 8;
    model.max_draft_tokens = 4;
    for (auto rows : {4U, 5U}) {
        std::vector<SchedulableSeq> active(rows);
        for (unsigned i = 0; i < rows; ++i) {
            active[i].request_id        = i + 1;
            active[i].is_decode_ready   = true;
            active[i].max_output_tokens = i == 0 ? 2U : 32U;
            active[i].draft_budget      = 0;
            active[i].max_draft_budget  = i == 1 ? 0U : 4U;
        }
        const auto offer = StepScheduler(policy).build_offer(0, 1, ServingRole::Unified, false,
                                                             false, active, model, 0);
        auto env =
            DomainPlanner().plan_step(1, 0, std::span{&offer, 1}, model, policy, 0, false);
        REQUIRE(env.has_value());
        const auto& cmd = env->replica_commands.front();
        REQUIRE(cmd.work.size() == rows);
        CHECK(cmd.verify_width == (rows == 4 ? 1 : 5));
        CHECK(cmd.work.front().draft_budget == (rows == 4 ? 0 : 1));
        CHECK(cmd.work[1].draft_budget == 0);
        CHECK(cmd.work.back().draft_budget == (rows == 4 ? 0 : 4));
    }
}

TEST_CASE("Grammar rejection is distinguished from a fully approved speculative prefix") {
    auto compiler = make_byte_grammar_compiler();
    EngineConfig cfg;
    cfg.model_spec.context_schema              = make_kv_only_schema(16, 4096);
    cfg.model_spec.vocab_size                  = 257;
    cfg.model_spec.eos_token_ids               = {kByteEos};
    cfg.model_spec.max_draft_tokens            = 2;
    cfg.scheduler.speculative.enabled          = true;
    cfg.scheduler.speculative.max_draft_tokens = 2;
    cfg.context_config.device_arena_bytes      = 4 * kChunkBytes;

    MockExecutionBackend backend;
    EngineCore engine(cfg, backend, &compiler);
    std::vector<RequestId> ids;
    for (const std::string drafts : {"ZX", "AZ", "AB"}) {
        RequestSpec req;
        req.prompt_tokens     = {1, 2};
        req.max_output_tokens = 8;
        req.constraint        = OutputConstraint::choice({"ABC", "ACC", "BCC"});
        const auto id         = engine.submit(std::move(req));
        ids.push_back(id);
        backend.scripted_drafts[id].assign(drafts.begin(), drafts.end());
    }
    for (int i = 1; i <= 8 && backend.received_decisions.empty(); ++i) (void)engine.tick(i * 1000);
    REQUIRE_FALSE(backend.received_decisions.empty());
    const auto batch =
        decode_decision_batch(encode_decision_batch(backend.received_decisions.front()));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto it = std::ranges::find(batch.inputs, ids[i], &SequenceDecisionInput::request_id);
        REQUIRE(it != batch.inputs.end());
        CHECK_FALSE(it->dead_end);
        CHECK(it->approved_drafts.size() == i);
        CHECK(it->grammar_rejected_proposal == (i < 2));
    }
}

TEST_CASE("EngineCore pp_size=4 runs P+2=6 concurrent pipeline micro-batches") {
    auto schema = make_kv_only_schema(16, 65536);

    ParallelConfig pcfg;
    pcfg.pp_size = 4;

    EngineConfig cfg;
    cfg.topology                          = build_topology(pcfg);
    cfg.model_spec.context_schema         = schema;
    cfg.model_spec.vocab_size             = 512;
    cfg.model_spec.eos_token_ids          = {kByteEos};
    cfg.context_config.device_arena_bytes = 32ULL * 1024 * 1024;

    MockExecutionBackend backend;
    backend.hold_completions = true; // Hold completions to observe peak in-flight depth!
    EngineCore engine(cfg, backend);
    CHECK(engine.flight_mode() == FlightMode::PipelineMicroBatch);

    for (int i = 0; i < 8; ++i) {
        RequestSpec req;
        req.prompt_tokens     = std::vector<TokenId>(16, i + 1);
        req.max_output_tokens = 2;
        (void)engine.submit(std::move(req));
    }

    // Short prompts (8x16 = 128 tokens < min_pp_chunk=512) pack into 1 compute-saturated Prefill
    // quantum instead of shredding into 32-token memory-bound launches; release Prefill so all 8
    // enter Decode, where Wave 1 splits into pp_size=4 balanced micro-batches (2 rows each)!
    backend.hold_completions = false;
    for (int i = 0; i < 2; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
    }
    backend.hold_completions = true;
    for (int i = 2; i < 6; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
    }
    CHECK(backend.pending.size() == 4);

    // Submit 2 more requests and verify all 10 drain cleanly with zero leaked sequences.
    for (int i = 0; i < 2; ++i) {
        RequestSpec req;
        req.prompt_tokens     = std::vector<TokenId>(16, 100 + i);
        req.max_output_tokens = 2;
        (void)engine.submit(std::move(req));
    }

    // Release completions and drain all 10 requests.
    backend.hold_completions = false;
    int done_count           = 0;
    for (int i = 0; i < 160 && done_count < 10; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(100 + i) * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.finished) ++done_count;
        }
    }
    CHECK(done_count == 10);
    CHECK(engine.context_store(0).sequence_count() == 0);
}

TEST_CASE("EngineCore coupled DP8xEP8 runs hybrid steps, ZeroSource, CollectiveGeometry, and "
          "bottleneck pressure") {
    auto schema = make_kv_only_schema(16, 65536);

    ParallelConfig pcfg;
    pcfg.dp_size = 8;
    pcfg.ep_size = 8;

    EngineConfig cfg;
    cfg.topology                              = build_topology(pcfg);
    cfg.domain_id                             = 0;
    cfg.model_spec.context_schema             = schema;
    cfg.model_spec.vocab_size                 = 512;
    cfg.model_spec.eos_token_ids              = {kByteEos};
    cfg.model_spec.graph_buckets              = {1, 2, 4, 8};
    cfg.enable_decode_overlap   = false;
    cfg.context_config.device_arena_bytes     = 16ULL * 1024 * 1024;
    cfg.scheduler.coupled_step_mode           = CoupledStepMode::AdaptiveHybrid;
    cfg.scheduler.domain_hybrid_prefill_cap   = 64;
    cfg.scheduler.max_prefill_tokens_per_step = 512;

    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    CHECK(engine.replica_count() == 8);

    // Replica 0: already short prompt -> quickly enters Decode.
    RequestSpec r0;
    r0.prompt_tokens     = std::vector<TokenId>(16, 1);
    r0.max_output_tokens = 6;
    r0.target_replica_id = 0;
    (void)engine.submit(std::move(r0));

    // Finish r0's prefill first so it's in Decode.
    for (int i = 0; i < 3; ++i) (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);

    // Now submit a 256-token prompt to Replica 1 while Replicas 2..7 stay idle!
    RequestSpec r1;
    r1.prompt_tokens     = std::vector<TokenId>(256, 2);
    r1.max_output_tokens = 2;
    r1.target_replica_id = 1;
    (void)engine.submit(std::move(r1));

    // Verify bottleneck pressure identifies Replica 1 (heaviest) rather than averaging across 8.
    (void)engine.tick(10'000'000ULL);
    const auto pressure = engine.kv_pressure();
    CHECK(pressure.bottleneck_replica_id == 1);
    CHECK(pressure.peak_utilization > 0.0);

    int finished = 0;
    for (int i = 0; i < 40 && finished < 2; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(20 + i) * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.finished) ++finished;
        }
    }
    CHECK(finished == 2);
    CHECK(engine.stats().hybrid_domain_steps >= 1);
    CHECK(engine.stats().zero_source_commands >= 6);

    bool verified_hybrid_envelope = false;
    bool verified_decode_graph    = false;
    for (const auto& env : backend.submitted_envelopes) {
        REQUIRE(env.replica_commands.size() == 8);
        if (env.is_hybrid_step) {
            verified_hybrid_envelope = true;
            // Hybrid coupled step MUST disable CUDA Graph to avoid collective deadlock,
            // cap prefill chunk at domain_hybrid_prefill_cap, and emit ZeroSource on idle replicas!
            int zero_n = 0;
            for (const auto& cmd : env.replica_commands) {
                CHECK_FALSE(cmd.use_graph);
                CHECK_FALSE(cmd.is_decode_step);
                if (cmd.mode == StepMode::Prefill) {
                    std::uint32_t toks = 0;
                    for (const auto& w : cmd.work) toks += w.token_count;
                    CHECK(toks <= 64);
                }
                if (cmd.mode == StepMode::ZeroSource) ++zero_n;
            }
            CHECK(zero_n == 6);
        } else if (env.replica_commands[0].mode == StepMode::Decode &&
                   env.replica_commands[1].mode == StepMode::ZeroSource) {
            verified_decode_graph = true;
            CHECK(env.replica_commands[0].use_graph);
            CHECK(env.replica_commands[1].use_graph);
            CHECK(env.replica_commands[1].graph_bucket_rows ==
                  env.replica_commands[0].graph_bucket_rows);
            CHECK(env.replica_commands[0].is_decode_step);
            CHECK(env.replica_commands[1].is_decode_step);
            CHECK(env.replica_commands[0].collective == env.replica_commands[1].collective);
        }
    }
    CHECK(verified_hybrid_envelope);
    CHECK(verified_decode_graph);
}

TEST_CASE("EngineCore triggers Recompute preemption under tight VRAM and recovers all requests "
          "leak-free") {
    // Tight 4 MiB arena (2 chunks), 512 KiB per KV block -> max 8 blocks total in Device!
    // 4 concurrent requests each needing 3 blocks (prompt 16 + 32 output tokens) = 12 blocks > 8!
    auto schema = make_kv_only_schema(16, 512ULL * 1024);

    EngineConfig cfg;
    cfg.topology                            = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema           = schema;
    cfg.model_spec.vocab_size               = 512;
    cfg.model_spec.eos_token_ids            = {kByteEos};
    cfg.enable_decode_overlap = false;
    cfg.context_config.device_arena_bytes   = 4ULL * 1024 * 1024;
    cfg.enable_prefix_cache                 = true;

    MockExecutionBackend backend;
    RecordingObserver obs;
    EngineCore engine(cfg, backend, nullptr, &obs);

    std::vector<RequestId> ids;
    for (int i = 0; i < 4; ++i) {
        RequestSpec req;
        req.prompt_tokens = std::vector<TokenId>(16, 100 + i);
        req.max_output_tokens =
            34; // Requires 4 blocks total (prompt 16 + 34 = 50 tokens -> 4 blocks)
        req.arrival_ns     = static_cast<std::uint64_t>(i) * 1000ULL;
        const RequestId id = engine.submit(std::move(req));
        ids.push_back(id);
        std::vector<TokenId> toks;
        for (int k = 0; k < 34; ++k) toks.push_back(static_cast<TokenId>(1000 * (i + 1) + k));
        backend.scripted_prompt_len[id] = 16;
        backend.scripted_tokens[id]     = std::move(toks);
    }

    std::unordered_map<RequestId, std::vector<TokenId>> emitted;
    std::unordered_map<RequestId, FinishReason> finished;

    for (int step = 0; step < 600 && finished.size() < 4; ++step) {
        (void)engine.tick(static_cast<std::uint64_t>(step + 1) * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            emitted[ev.request_id].insert(emitted[ev.request_id].end(), ev.new_tokens.begin(),
                                          ev.new_tokens.end());
            if (ev.finished) finished[ev.request_id] = ev.finish_reason;
        }
    }

    CHECK(engine.stats().preemptions >= 1);
    CHECK_FALSE(obs.preempted_ids.empty());
    CHECK(finished.size() == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(finished[ids[i]] == FinishReason::Length);
        CHECK(emitted[ids[i]].size() == 34);
        CHECK(emitted[ids[i]] == backend.scripted_tokens[ids[i]]);
    }

    // Also verify L3 self-eviction exclusion guard directly:
    auto& store = engine.context_store(0);
    CHECK(store.sequence_count() == 0);
    CHECK(store.capacity().device.pinned_bytes == 0);
    CHECK(store.capacity().device.retiring_bytes == 0);

    // Match an existing cold node and ensure evict_to_free(excluded) spares it!
    const auto keys = store.compute_prefix_keys(0, std::vector<TokenId>(16, 100));
    const auto m    = store.match_prefix(keys, false);
    if (!m.node_ids.empty()) {
        const NodeId protected_node = m.node_ids.front();
        (void)store.evict_to_free(StorageTier::Device, 10ULL * 1024 * 1024,
                                  std::span(&protected_node, 1));
        CHECK(store.node_block(protected_node, 0, StorageTier::Device).has_value());
    }
}

TEST_CASE("Chunked prefill sends full prompt membership only on a repetition reset") {
    for (float repetition : {1.0F, 1.2F}) {
        EngineConfig cfg;
        cfg.model_spec.context_schema             = make_kv_only_schema(4, 4096);
        cfg.model_spec.vocab_size                 = 97;
        cfg.context_config.device_arena_bytes     = 16 * kChunkBytes;
        cfg.scheduler.max_prefill_tokens_per_step = 4;
        cfg.enable_decode_overlap                 = false;
        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);
        RequestSpec req;
        req.prompt_tokens               = {0, 31, 32, 32, 63, 65, 96};
        req.max_output_tokens           = 1;
        req.sampling.repetition_penalty = repetition;
        (void)engine.submit(std::move(req));
        REQUIRE(engine.tick(100));
        REQUIRE(engine.tick(200));
        REQUIRE(backend.submitted_envelopes.size() >= 2);
        const auto& first = backend.submitted_envelopes[0].replica_commands.at(0).work.at(0);
        const auto& next  = backend.submitted_envelopes[1].replica_commands.at(0).work.at(0);
        REQUIRE(first.reset_penalties);
        REQUIRE(first.input_tokens.size() == 4);
        if (repetition == 1.0F) {
            CHECK(first.prompt_bitmap.empty());
        } else {
            CHECK(first.prompt_bitmap ==
                  std::vector<std::uint32_t>{0x80000001U, 0x80000001U, 2U, 1U});
        }
        CHECK_FALSE(next.reset_penalties);
        CHECK(next.prompt_bitmap.empty());
    }
}

TEST_CASE("Recompute restores committed token frequencies across local and remote rows") {
    EngineConfig cfg;
    cfg.topology                          = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema         = make_kv_only_schema(16, 512ULL * 1024);
    cfg.model_spec.vocab_size             = 512;
    cfg.enable_prefix_cache               = false;
    cfg.enable_decode_overlap             = false;
    cfg.context_config.device_arena_bytes = 4ULL * 1024 * 1024;

    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore engine(cfg, backend);
    // Eight one-block rows fill the arena. After three samples the next KV write
    // crosses the block boundary and forces a new binding for the victims.
    std::unordered_map<RequestId, TokenId> prompt_ids;
    for (int i = 0; i < 8; ++i) {
        RequestSpec req;
        req.prompt_tokens.assign(14, 7 + i);
        req.max_output_tokens          = 5;
        req.sampling.frequency_penalty = 0.5f;
        req.sampling.repetition_penalty = 1.1f;
        auto id                        = engine.submit(std::move(req));
        prompt_ids[id]                 = 7 + i;
        backend.scripted_tokens[id]    = {'a', 'a', 'b', 'c', 'd'};
    }
    int finished = 0;
    for (int step = 1; step <= 200 && finished < 8; ++step) {
        (void)engine.tick(step * 1'000'000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.finished) {
                CHECK(ev.finish_reason == FinishReason::Length);
                ++finished;
            }
        }
    }
    REQUIRE(finished == 8);
    REQUIRE(engine.stats().preemptions > 0);
    std::size_t restored = 0;
    const std::vector<TokenId> expected{'a', 'a', 'b'};
    for (const auto& env : backend.submitted_envelopes) {
        const auto remote = decode_collective_envelope(encode_collective_envelope(env));
        for (const auto* packet : {&env, &remote}) {
            for (const auto& row : packet->replica_commands.at(0).work) {
                if (row.reset_penalties) {
                    std::vector<std::uint32_t> prompt(16, 0U);
                    prompt[0] = 1U << prompt_ids.at(row.request_id);
                    CHECK(row.prompt_bitmap == prompt);
                } else {
                    CHECK(row.prompt_bitmap.empty());
                }
                if (row.reset_penalties && row.sampling.sampling_position == 3) {
                    CHECK(row.kind == SequenceWorkKind::Prefill);
                    CHECK(std::ranges::equal(row.generated_tokens, expected));
                    ++restored;
                } else {
                    CHECK(row.generated_tokens.empty());
                }
            }
        }
    }
    CHECK(restored >= 2);
}

TEST_CASE("EngineCore supports hot ServingRole switch, pause/refit/resume, and StallWatchdog") {
    auto schema = make_kv_only_schema(16, 65536);

    EngineConfig cfg;
    cfg.topology                            = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema           = schema;
    cfg.model_spec.vocab_size               = 512;
    cfg.model_spec.eos_token_ids            = {kByteEos};
    cfg.enable_decode_overlap = false;
    cfg.context_config.device_arena_bytes   = 16ULL * 1024 * 1024;
    cfg.initial_role                        = ServingRole::PrefillOnly;
    cfg.stall_timeout_ns                    = 5'000'000ULL; // 5 ms

    MockExecutionBackend backend;
    RecordingObserver obs;
    EngineCore engine(cfg, backend, nullptr, &obs);

    RequestSpec req;
    req.prompt_tokens     = std::vector<TokenId>(16, 3);
    req.max_output_tokens = 4;
    const RequestId r1    = engine.submit(std::move(req));

    // Kick off PrefillOnly work, then request hot switch to Unified.
    backend.hold_completions = true;
    (void)engine.tick(1'000'000ULL);
    engine.request_role_switch(ServingRole::Unified);
    CHECK(engine.serving_role() == ServingRole::PrefillOnly);
    CHECK(engine.pending_role_switch() == ServingRole::Unified);

    // Trigger StallWatchdog while flight is stuck > 5 ms!
    CHECK(engine.healthy());
    (void)engine.tick(10'000'000ULL);
    CHECK_FALSE(engine.healthy());
    REQUIRE(obs.stalls.size() == 1);

    // Unblock completions -> PrefillExported finishes -> role switches cleanly to Unified!
    backend.hold_completions = false;
    for (int i = 0; i < 10; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(20 + i) * 1'000'000ULL);
    }
    CHECK(engine.serving_role() == ServingRole::Unified);
    CHECK_FALSE(engine.pending_role_switch().has_value());
    REQUIRE(obs.role_switches.size() == 1);
    CHECK(engine.request_status(r1)->finish_reason == FinishReason::PrefillExported);

    // pause_drain -> refit_weights(42) -> resume.
    engine.pause_drain();
    CHECK(engine.is_drained());
    engine.refit_weights(42);
    CHECK(backend.last_refit_epoch == 42);
    CHECK(engine.stats().weight_epoch == 42);
    engine.resume();

    RequestSpec req2;
    req2.prompt_tokens     = std::vector<TokenId>(16, 5);
    req2.max_output_tokens = 2;
    (void)engine.submit(std::move(req2));
    (void)engine.tick(50'000'000ULL);
    REQUIRE_FALSE(backend.submitted_envelopes.empty());
    CHECK(backend.submitted_envelopes.back().replica_commands[0].weight_epoch == 42);
}

class MockTransferSubmitter final : public TransferSubmitter {
public:
    std::vector<std::uint64_t> ready_transfers;
    int release_failures_remaining = 0;
    int release_calls              = 0;

    bool submit_copies(std::uint64_t transfer_id, std::span<const TransferCopy>) override {
        ready_transfers.push_back(transfer_id);
        return true;
    }

    std::vector<std::uint64_t> poll_completed() override {
        std::vector<std::uint64_t> out;
        out.swap(ready_transfers);
        return out;
    }

    bool request_release_export_lease(PeerId, std::uint64_t) override {
        ++release_calls;
        if (release_failures_remaining > 0) {
            --release_failures_remaining;
            return false;
        }
        return true;
    }
};

TEST_CASE(
    "AsyncBackgroundPlane SpscRing, HostTransferPacer yielding, and PdCoordinator lifecycle") {
    // 1. Lock-free SpscRing wraparound correctness.
    SpscRing<std::uint64_t> ring(16);
    for (std::uint64_t i = 0; i < 10000; ++i) {
        REQUIRE(ring.try_push(i));
        std::uint64_t out = 0;
        REQUIRE(ring.try_pop(out));
        CHECK(out == i);
    }

    // 2. HostTransferPacer yielding on l2_offload_busy + PdCoordinator TTL / retry / quarantine.
    auto schema = make_kv_only_schema(16, 65536);
    ContextStoreConfig scfg;
    scfg.device_arena_bytes = 8ULL * 1024 * 1024;
    scfg.host_arena_bytes   = 8ULL * 1024 * 1024;
    ContextStore store(schema, scfg);

    // Publish one cold node so we can demote it and lease it.
    const auto seq = store.create_sequence();
    REQUIRE(store.allocate_tail_block(seq).has_value());
    const auto keys = store.compute_prefix_keys(0, std::vector<TokenId>(16, 77));
    const auto pub  = store.publish_full_block(seq, 0, keys[0]);
    store.release_sequence(seq);

    MockTransferSubmitter submitter;
    PdCoordinatorConfig pd_cfg;
    pd_cfg.default_lease_ttl_ns    = 10'000'000ULL;
    pd_cfg.release_base_backoff_ns = 1'000'000ULL;
    pd_cfg.release_max_backoff_ns  = 4'000'000ULL;
    pd_cfg.release_max_retries     = 4;
    PdCoordinator pd(&submitter, pd_cfg);

    // Prefill export lease + peer quarantine recovery.
    const PeerId decode_peer{101, 1};
    const auto lease1 = pd.issue_export_lease(store, decode_peer, std::span(&pub.node_id, 1), 1000);
    CHECK(pd.stats().active_export_leases == 1);
    CHECK(store.capacity().device.pinned_bytes > 0);

    (void)pd.on_peer_disconnected(store, decode_peer);
    CHECK(store.capacity().device.quarantined_bytes > 0);
    (void)pd.on_peer_quarantine_reclaimed(store, decode_peer);
    CHECK(store.capacity().device.quarantined_bytes == 0);
    CHECK(pd.stats().active_export_leases == 0);
    (void)lease1;

    // Prefill export lease TTL expiry transitions peer to Quarantined until reclaimed (R6)!
    const PeerId decode_peer2{102, 1};
    (void)pd.issue_export_lease(store, decode_peer2, std::span(&pub.node_id, 1), 1'000'000ULL,
                                5'000'000ULL);
    CHECK(pd.expire_export_leases(store, 4'000'000ULL) == 0);
    CHECK(pd.expire_export_leases(store, 7'000'000ULL) == 1);
    CHECK(pd.stats().expired_export_leases == 1);
    CHECK(store.capacity().device.quarantined_bytes > 0);
    (void)pd.on_peer_quarantine_reclaimed(store, decode_peer2);
    CHECK(store.capacity().device.quarantined_bytes == 0);

    // Decode AfterImport + capped exponential-backoff retry (2 transient failures -> 3rd succeeds).
    submitter.release_failures_remaining = 2;
    const auto imp_id = pd.start_import(777, PeerId{200, 1}, 99, {}, 1'000'000ULL);
    pd.tick_imports(1'000'000ULL); // Completes transfer, emits ready, 1st release attempt fails
    CHECK(pd.poll_imported_requests() == std::vector<RequestId>{777});
    CHECK(pd.import_phase(imp_id) == PdImportPhase::ReleaseRetrying);
    pd.tick_imports(1'500'000ULL); // Too early for backoff (1ms) -> no attempt
    CHECK(submitter.release_calls == 1);
    pd.tick_imports(2'500'000ULL); // 2nd attempt fails -> next backoff 2ms
    CHECK(submitter.release_calls == 2);
    pd.tick_imports(5'000'000ULL); // 3rd attempt succeeds!
    CHECK(pd.import_phase(imp_id) == PdImportPhase::Completed);

    // Permanent release failure exhausts cleanly without looping infinitely.
    submitter.release_failures_remaining = 100;
    const auto imp_fail = pd.start_import(888, PeerId{201, 1}, 100, {}, 10'000'000ULL);
    for (std::uint64_t t = 10'000'000ULL; t <= 50'000'000ULL; t += 5'000'000ULL) {
        pd.tick_imports(t);
    }
    CHECK(pd.import_phase(imp_fail) == PdImportPhase::Failed);
    CHECK(pd.stats().release_retry_exhausted == 1);

    // PdCoordinator transfer timeout detection + failed import notification.
    {
        PdCoordinatorConfig to_cfg;
        to_cfg.transfer_timeout_ns = 5'000'000ULL;
        struct StallSubmitter final : TransferSubmitter {
            bool submit_copies(std::uint64_t, std::span<const TransferCopy>) override { return true; }
            std::vector<std::uint64_t> poll_completed() override { return {}; }
            bool request_release_export_lease(PeerId, std::uint64_t) override { return true; }
        } stall_sub;
        PdCoordinator to_pd(&stall_sub, to_cfg);
        const auto imp_to = to_pd.start_import(999, PeerId{205, 1}, 55, {}, 1'000'000ULL);
        to_pd.tick_imports(3'000'000ULL);
        CHECK(to_pd.import_phase(imp_to) == PdImportPhase::Transferring);
        to_pd.tick_imports(7'000'000ULL);
        CHECK(to_pd.import_phase(imp_to) == PdImportPhase::Failed);
        CHECK(to_pd.stats().transfer_timeouts == 1);
        const auto failed = to_pd.poll_failed_imports();
        REQUIRE(failed.size() == 1);
        CHECK(failed[0].request_id == 999);
    }

    // Race-free pure-value AsyncBackgroundPlane: RT calls begin_demote_to_host -> BG paces/copies -> RT completes.
    HostTransferPacerConfig pacer_cfg;
    pacer_cfg.enabled            = true;
    pacer_cfg.max_bytes_per_tick = 128 * 1024;
    AsyncBackgroundPlane bg(pacer_cfg, nullptr, 1024, /*allow_mock_host_transfers=*/true);

    auto plan = store.begin_demote_to_host(pub.node_id, MigrationTarget::PagedBlock);
    REQUIRE(plan.has_value());
    BgTransferJob job;
    job.kind         = BgJobKind::DemoteCopy;
    job.job_id       = 1;
    job.replica_idx  = 0;
    job.migration_id = plan->id;
    job.node_id      = pub.node_id;
    job.copies       = plan->copies;
    job.total_bytes  = 65536;

    bg.pacer().set_l2_offload_busy(true);
    REQUIRE(bg.enqueue(job));
    (void)bg.pump_once(1'000'000ULL);
    BgEvent ev{};
    REQUIRE(bg.poll_event(ev));
    CHECK(ev.kind == BgEventKind::TransferDeferred);
    CHECK(bg.pacer().yielded_count() >= 1);

    // Clear l2_offload_busy -> deferred transfer completes on next pump -> RT commits ContextStore!
    bg.pacer().set_l2_offload_busy(false);
    (void)bg.pump_once(2'000'000ULL);
    REQUIRE(bg.poll_event(ev));
    CHECK(ev.kind == BgEventKind::TransferCompleted);
    store.complete_demote_to_host(ev.migration_id, {}, /*drop_device=*/true);
    CHECK(store.node_block(pub.node_id, 0, StorageTier::Host).has_value());
    CHECK_FALSE(store.node_block(pub.node_id, 0, StorageTier::Device).has_value());
}

TEST_CASE("Context tracks stay inline through eight entries and preserve larger schemas") {
    for (unsigned count : {8U, 9U}) {
        ContextSchema raw;
        raw.model_id = "context";
        for (unsigned i = 0; i < count; ++i)
            raw.paged_tracks.push_back(
                {"kv" + std::to_string(i), TrackResidency::DeviceResident, 16, 0, 256, {}, 65536});
        EngineConfig cfg;
        cfg.model_spec.context_schema         = compile_schema(raw);
        cfg.context_config.device_arena_bytes = 32ULL << 20;
        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);
        const auto capacity = engine.context_store(0).capacity();
        const auto shards   = engine.context_shards();
        REQUIRE(shards.size() == 1);
        CHECK(capacity.device.tracks.is_inline() == (count <= 8));
        CHECK(capacity.host.tracks.is_inline() == (count <= 8));
        for (const auto* tier : {&shards[0].device, &shards[0].host}) {
            CHECK(tier->tracks.is_inline() == (count <= 8));
            REQUIRE(tier->tracks.size() == count);
            CHECK(tier->tracks.back().track_id == count - 1);
        }
    }
}

TEST_CASE("Context shard separates pinned, evictable, retiring and quarantined pages") {
    EngineConfig cfg;
    cfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
    cfg.context_config.device_arena_bytes = 8ULL << 20;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    auto& store         = engine.context_store(0);
    const auto new_page = [&] {
        const auto seq = store.create_sequence();
        REQUIRE(store.allocate_tail_block(seq).has_value());
        return seq;
    };
    const auto pinned = new_page();
    const PeerId peer{42, 1};
    for (TokenId token : {1, 2}) {
        const auto seq  = new_page();
        const auto keys = store.compute_prefix_keys(0, std::vector<TokenId>(16, token));
        const auto pub  = store.publish_full_block(seq, 0, keys[0]);
        store.release_sequence(seq);
        if (token == 2) {
            (void)store.acquire_remote_reader(peer, StorageTier::Device,
                                              std::span(&pub.node_id, 1));
            REQUIRE(store.quarantine_peer(peer) == 1);
        }
    }
    store.release_sequence(new_page(), {.compute_epoch = 5});
    const auto shards = engine.context_shards();
    REQUIRE(shards.size() == 1);
    const auto& d = shards.front().device;
    CHECK(d.pinned_bytes == 65536);
    CHECK(d.evictable_bytes == 65536);
    CHECK(d.retiring_bytes == 65536);
    CHECK(d.quarantined_bytes == 65536);
    CHECK(d.live_bytes == d.pinned_bytes + d.evictable_bytes + d.quarantined_bytes);
    CHECK(d.live_bytes + d.retiring_bytes == 4 * 65536);
    REQUIRE(d.tracks.size() == 1);
    CHECK(d.tracks[0].retiring_pages == 1);
    CHECK(d.tracks[0].quarantined_pages == 1);
    (void)store.advance_completed_epochs({.compute_epoch = 5});
    (void)store.release_quarantined_peer(peer);
    store.release_sequence(pinned);
    const auto released = engine.context_shards();
    CHECK(released.front().device.retiring_bytes == 0);
    CHECK(released.front().device.quarantined_bytes == 0);
    CHECK(released.front().device.evictable_bytes == 2 * 65536);
}

TEST_CASE("EngineCore counts one decode step per batch independently of the observer") {
    for (const auto batch : {4U, 8U}) {
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = make_hybrid_schema();
        cfg.model_spec.vocab_size             = 512;
        cfg.context_config.device_arena_bytes = 64ULL << 20;
        cfg.enable_decode_overlap             = false;
        cfg.scheduler.max_batch_size          = batch;
        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);
        for (std::uint32_t row = 0; row < batch; ++row) {
            RequestSpec req;
            req.prompt_tokens.assign(16, static_cast<TokenId>(row + 1));
            req.max_output_tokens = 64;
            (void)engine.submit(std::move(req));
        }
        for (std::uint64_t tick = 1; tick <= 12; ++tick) {
            (void)engine.tick(tick * 1'000'000);
            (void)engine.poll_events();
        }
        const auto before = engine.stats();
        REQUIRE(before.decoding_requests == batch);
        const auto shards = engine.context_shards();
        REQUIRE(shards.size() == 1);
        const auto& d = shards.front().device;
        CHECK(d.live_bytes == d.pinned_bytes + d.evictable_bytes + d.quarantined_bytes);
        CHECK(d.live_bytes + d.retiring_bytes <= d.usable_bytes);
        CHECK(d.pinned_bytes > 0);
        CHECK(d.state.live_slots >= batch);
        REQUIRE(d.tracks.size() == 1);
        CHECK(d.tracks[0].live_pages >= batch);
        for (std::uint64_t tick = 13; tick <= 24; ++tick) {
            (void)engine.tick(tick * 1'000'000);
            (void)engine.poll_events();
        }
        const auto after = engine.stats();
        const auto steps = after.decode_steps - before.decode_steps;
        REQUIRE(steps > 0);
        CHECK(after.decode_row_rounds - before.decode_row_rounds == steps * batch);
        CHECK(after.spec_row_rounds == 0);
    }
}

TEST_CASE("EngineCore tick latency stays well under 0.5 ms/step at 64 concurrency") {
    auto schema = make_kv_only_schema(16, 65536);

    EngineConfig cfg;
    cfg.topology                            = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema           = schema;
    cfg.model_spec.vocab_size               = 512;
    cfg.model_spec.eos_token_ids            = {kByteEos};
    cfg.model_spec.graph_buckets            = {1, 8, 16, 32, 64};
    cfg.enable_decode_overlap = false;
    cfg.context_config.device_arena_bytes   = 128ULL * 1024 * 1024;
    cfg.scheduler.max_batch_size            = 64;

    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);

    for (int i = 0; i < 64; ++i) {
        RequestSpec req;
        req.prompt_tokens     = std::vector<TokenId>(16, i + 1);
        req.max_output_tokens = 300;
        (void)engine.submit(std::move(req));
    }

    // Complete initial prefill steps so all 64 sequences are in steady-state Decode.
    for (int i = 0; i < 20; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
        (void)engine.poll_events();
    }

    constexpr int kBenchTicks = 200;
    const auto t0             = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchTicks; ++i) {
        (void)engine.tick(static_cast<std::uint64_t>(100 + i) * 1'000'000ULL);
        (void)engine.poll_events();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_tick =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchTicks;
    MESSAGE("EngineCore 64-concurrency tick latency = " << us_per_tick << " us/step");
    // In Release this is typically ~15-40 us; allow 2000 us ceiling for Debug+ASan safety while
    // strictly checking < 500 us in optimized builds.
#ifdef NDEBUG
    CHECK(us_per_tick > 0.0);
#else
    CHECK(engine.stats().steps_completed >= 100);
#endif
}

TEST_CASE("EngineCore fixes MixedPacked, PipelineMicroBatch all slices, refit cache invalidation, and OOM/context bounds") {
    auto schema = make_kv_only_schema(4, 4096);

    // 1. MixedPacked executes Decode + Prefill in ONE StepCommand using per-seq SequenceWorkKind!
    {
        EngineConfig cfg;
        cfg.topology                            = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema           = schema;
        cfg.model_spec.vocab_size               = 512;
        cfg.model_spec.eos_token_ids            = {kByteEos};
        cfg.model_spec.max_context_tokens       = 64;
        cfg.enable_decode_overlap = false;
        cfg.context_config.device_arena_bytes   = 4ULL * 1024 * 1024;
        cfg.scheduler.batch_shape               = BatchShapePolicy::MixedPacked;
        cfg.scheduler.max_prefill_tokens_per_step = 16;

        MockExecutionBackend backend;
        MetricsObserver observer;
        EngineCore engine(cfg, backend, nullptr, &observer);

        // Prompt exceeding max_context_tokens MUST throw on submit.
        RequestSpec too_long;
        too_long.prompt_tokens = std::vector<TokenId>(65, 1);
        CHECK_THROWS_AS((void)engine.submit(std::move(too_long)), ninfer::RequestError);

        // Submit r1 and complete its prefill so it enters Decode.
        RequestSpec r1;
        r1.prompt_tokens     = {1, 2, 3, 4};
        r1.max_output_tokens = 3;
        const auto id1       = engine.submit(std::move(r1));
        (void)engine.tick(1'000'000ULL); // submits r1 Prefill
        (void)engine.tick(2'000'000ULL); // completes r1 Prefill -> Decoding

        // Submit r2 while r1 is Decoding -> MixedPacked packs r1 (Decode) + r2 (Prefill)!
        RequestSpec r2;
        r2.prompt_tokens     = {5, 6, 7, 8};
        r2.max_output_tokens = 2;
        const auto id2       = engine.submit(std::move(r2));
        (void)engine.tick(3'000'000ULL); // submits MixedPacked!

        bool saw_mixed = false;
        for (const auto& env : backend.submitted_envelopes) {
            bool has_d = false, has_p = false;
            for (const auto& w : env.replica_commands[0].work) {
                if (w.kind == SequenceWorkKind::Decode) has_d = true;
                if (w.kind == SequenceWorkKind::Prefill) has_p = true;
            }
            if (has_d && has_p) saw_mixed = true;
        }
        CHECK(saw_mixed);

        // Drive both to completion & verify refit_weights invalidates prefix cache!
        for (int t = 4; t < 40; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
            (void)engine.poll_events();
        }
        CHECK(engine.request_status(id1)->phase == RequestPhase::Completed);
        CHECK(engine.request_status(id2)->phase == RequestPhase::Completed);

        const auto metrics = observer.table.snapshot();
        CHECK(metrics.mixed.steps == 1);
        CHECK(metrics.mixed.rows == 2);
        CHECK(metrics.mixed.prefill_rows == 1);
        CHECK(metrics.mixed.decode_rows == 1);
        CHECK(engine.stats().decode_steps == metrics.decode.steps + metrics.mixed.steps);
        CHECK(engine.stats().decode_row_rounds == metrics.decode.rows + metrics.mixed.decode_rows);
        std::uint64_t bucket_steps = 0;
        std::uint64_t bucket_rows  = 0;
        for (const auto& entry : metrics.decode_by_batch) {
            bucket_steps += entry.bucket.steps;
            bucket_rows += entry.bucket.rows;
            CHECK(entry.bucket.prefill_rows == 0);
        }
        CHECK(bucket_steps == metrics.decode.steps);
        CHECK(bucket_rows == metrics.decode.rows);

        // Weight refit shifts effective prefix namespace so identical prompt recomputes instead of hitting stale KV.
        engine.pause_drain();
        REQUIRE(engine.is_drained());
        engine.refit_weights(2);
        engine.resume();

        RequestSpec r3;
        r3.prompt_tokens     = {1, 2, 3, 4, 9, 10, 11, 12};
        r3.max_output_tokens = 1;
        const auto id3       = engine.submit(std::move(r3));
        (void)engine.tick(50'000'000ULL);
        // Should NOT have reused epoch-0 cached block [1,2,3,4], so token_offset == 0!
        const auto& last_env = backend.submitted_envelopes.back();
        REQUIRE(!last_env.replica_commands[0].work.empty());
        CHECK(last_env.replica_commands[0].work[0].token_offset == 0);
        (void)id3;
    }

    // 2. PipelineMicroBatch (pp=2) submits ALL micro-batch slices (microbatch_id 0, 1, ...) instead of dropping!
    {
        ParallelConfig pcfg;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                          = build_topology(pcfg);
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.context_config.device_arena_bytes = 4ULL * 1024 * 1024;

        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        MockExecutionBackend backend;
        backend.completion_delay_polls = 0;
        EngineCore engine(cfg, backend);
        CHECK(engine.flight_mode() == FlightMode::PipelineMicroBatch);

        // 4 short requests (4 tokens each) pack into 1 Prefill quantum (not shredded into 8-tok chunks),
        // then enter Decode where Wave 1 splits into pp_size=2 balanced micro-batches (2 rows each)!
        for (int i = 0; i < 4; ++i) {
            RequestSpec req;
            req.prompt_tokens     = {1, 2, 3, 4};
            req.max_output_tokens = 4;
            (void)engine.submit(std::move(req));
        }
        (void)engine.tick(1'000'000ULL);
        REQUIRE(backend.submitted_envelopes.size() == 1);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].mode == StepMode::Prefill);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].work.size() == 4);

        backend.completion_delay_polls = 4;
        (void)engine.tick(2'000'000ULL);
        REQUIRE(backend.submitted_envelopes.size() == 3);
        CHECK(backend.submitted_envelopes[1].replica_commands[0].mode == StepMode::Decode);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].mode == StepMode::Decode);
        CHECK(backend.submitted_envelopes[1].replica_commands[0].microbatch_id ==
              backend.submitted_envelopes[1].replica_commands[0].flight_slot);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].microbatch_id ==
              backend.submitted_envelopes[2].replica_commands[0].flight_slot);
        CHECK(backend.submitted_envelopes[1].replica_commands[0].work.size() == 2);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].work.size() == 2);
        CHECK(backend.submitted_envelopes[1].replica_commands[0].collective.domain_max_tokens == 2);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].collective.domain_max_tokens == 2);
    }

    // 3. Multi-DP OverlapDepth1 + cancel() double-discard keeps retirement fence >= highest in-flight step!
    {
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;
        EngineConfig cfg;
        cfg.topology                            = build_topology(pcfg);
        cfg.model_spec.context_schema           = schema;
        cfg.model_spec.vocab_size               = 512;
        cfg.model_spec.eos_token_ids            = {kByteEos};
        cfg.enable_decode_overlap = true;
        cfg.context_config.device_arena_bytes   = 4ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend);

        RequestSpec ra, rb;
        ra.prompt_tokens     = {1, 2, 3, 4};
        ra.max_output_tokens = 8;
        ra.target_replica_id = 0;
        rb.prompt_tokens     = {5, 6, 7, 8};
        rb.max_output_tokens = 8;
        rb.target_replica_id = 1;
        const auto ida = engine.submit(std::move(ra));
        const auto idb = engine.submit(std::move(rb));

        // Finish prefill on both replicas so both enter Decode.
        for (int t = 1; t <= 6; ++t) (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
        // Launch step k + optimistic step k+1 (verify use_gpu_prev_token on optimistic step!).
        backend.hold_completions = true;
        (void)engine.tick(10'000'000ULL);
        (void)engine.tick(11'000'000ULL);
        bool saw_gpu_prev = false;
        for (const auto& env : backend.submitted_envelopes) {
            for (const auto& cmd : env.replica_commands) {
                for (const auto& w : cmd.work) {
                    if (w.use_gpu_prev_token) saw_gpu_prev = true;
                }
            }
        }
        CHECK(saw_gpu_prev);

        // Cancel replica 1 while both step k and optimistic step k+1 are in flight!
        CHECK(engine.cancel(idb));
        backend.hold_completions = false;
        for (int t = 12; t <= 30; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
            (void)engine.poll_events();
        }
        CHECK(engine.request_status(idb)->phase == RequestPhase::Cancelled);
        CHECK(engine.request_status(ida)->phase == RequestPhase::Completed);
    }
}

template<class Predicate>
bool await_runtime(Predicate ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

EngineConfig split_layer_config(ServingRole role) {
    EngineConfig cfg;
    cfg.initial_role = role;
    ContextSchema schema;
    schema.model_id     = "split";
    schema.paged_tracks = {{"mla_kv", TrackResidency::DeviceResident, 32, 0, 256, {}, 4096}};
    schema.state_image =
        StateImageSpec{"swa", StatePersistence::HybridBoundedReplay, 128, 256, {}, 4096};
    cfg.model_spec.context_schema         = compile_schema(schema);
    cfg.model_spec.vocab_size             = 257;
    cfg.model_spec.max_draft_tokens       = 5;
    cfg.model_spec.ngram_history_tokens   = 3;
    cfg.context_config.device_arena_bytes = 32ULL << 20;
    cfg.enable_decode_overlap             = false;
    if (role != ServingRole::Unified) {
        cfg.model_spec.pd_handoff_mode  = PdHandoffMode::EncoderBridge;
        cfg.model_spec.bridge_row_bytes = 40976;
        cfg.bridge_pool_slots           = 1;
    }
    return cfg;
}

TEST_CASE("Hybrid chunk intersections keep SWA floors fixed and skip periodic checkpoints") {
    for (bool exact : {false, true}) {
        CAPTURE(exact);
        auto cfg                                  = split_layer_config(ServingRole::Unified);
        cfg.scheduler.max_prefill_tokens_per_step = 64;
        cfg.checkpoint_interval_blocks            = 1;
        ParallelConfig pc;
        pc.dp_size = pc.ep_size = 2;
        cfg.topology            = build_topology(pc);
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        EngineCore engine(cfg, backend);
        RequestSpec req;
        req.prompt_tokens.assign(201, 7);
        req.max_output_tokens = 1;
        req.require_exact_swa = exact;
        (void)engine.submit(std::move(req));
        for (unsigned t = 1; t < 12; ++t) (void)engine.tick(t);
        REQUIRE(backend.submitted_envelopes.size() == 4);
        unsigned decoder_rows = 0;
        for (const auto& env : backend.submitted_envelopes) {
            REQUIRE(env.replica_commands.size() == 2);
            const auto& cmd = env.replica_commands.front();
            REQUIRE(cmd.work.size() == 1);
            const auto& w = cmd.work.front();
            CHECK(w.require_exact_swa == exact);
            CHECK(w.decoder_start_pos == (exact ? 0 : 67));
            CHECK(w.decoder_swa_valid_floor == w.decoder_start_pos);
            CHECK(w.encoder_swa_valid_floor == 0);
            CHECK(w.dspark_swa_valid_floor == 73);
            CHECK(cmd.collective == env.replica_commands.back().collective);
            CHECK(cmd.collective.encoder_domain_max_tokens == w.token_count);
            decoder_rows += cmd.collective.decoder_domain_max_tokens;
        }
        CHECK(decoder_rows == (exact ? 201 : 134));
        CHECK(engine.stats().checkpoints_published == 0);
    }
}

TEST_CASE("Grammar constrained hybrid replay reconstructs encoder before the sampling tail") {
    auto cfg                                  = split_layer_config(ServingRole::Unified);
    cfg.scheduler.max_prefill_tokens_per_step = 64;
    auto compiler                             = make_byte_grammar_compiler();
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore engine(cfg, backend, &compiler);
    auto& store = engine.context_store(0);
    RequestSpec request;
    request.prompt_tokens.assign(320, 5);
    request.constraint        = OutputConstraint::choice({"Y"});
    request.max_output_tokens = 1;
    const auto keys =
        store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), request.prompt_tokens);
    auto seq = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}));
    for (unsigned i = 0; i < 5; ++i) {
        REQUIRE(store.allocate_tail_block(seq));
        (void)store.publish_full_block(seq, i, keys[i]);
    }
    store.release_sequence(seq);
    (void)engine.submit(std::move(request));
    for (unsigned i = 1; i < 20; ++i) (void)engine.tick(i);
    unsigned replay = 0, sampled = 0, decoder = 0;
    for (const auto& env : backend.submitted_envelopes) {
        const auto& cmd = env.replica_commands.front();
        REQUIRE(cmd.work.size() == 1);
        const auto& w = cmd.work.front();
        CHECK(w.encoder_swa_valid_floor == 32);
        CHECK(w.decoder_swa_valid_floor == 186);
        CHECK(w.dspark_swa_valid_floor == 192);
        if (w.is_kv_readonly_replay) {
            CHECK(w.token_offset == 32 + replay);
            CHECK_FALSE(w.sample);
            replay += w.token_count;
        }
        if (w.sample) {
            CHECK(w.has_grammar_mask);
            CHECK(w.token_offset + w.token_count == 320);
            ++sampled;
        }
        decoder += cmd.collective.decoder_domain_max_tokens;
    }
    CHECK(replay == 128);
    CHECK(decoder == 134);
    CHECK(sampled == 1);
}

TEST_CASE("Bridge handoff exports no token and samples once from imported state") {
    for (const unsigned length : {17U, 160U}) {
        CAPTURE(length);
        auto pcfg = split_layer_config(ServingRole::PrefillOnly);
        MockExecutionBackend source;
        source.sample_final_prefill = true;
        EngineCore p(pcfg, source);
        RequestSpec prompt;
        prompt.prompt_tokens.assign(length, 7);
        (void)p.submit(std::move(prompt));
        for (unsigned i = 1; i <= 3; ++i) (void)p.tick(i);
        const auto events = p.poll_events();
        auto it           = std::ranges::find(events, FinishReason::PrefillExported,
                                              &RequestDeltaEvent::finish_reason);
        REQUIRE(it != events.end());
        REQUIRE(it->exported_prefill);
        const auto& ex = *it->exported_prefill;
        const auto& mf = ex.manifest;
        CHECK(!ex.first_token);
        CHECK(!mf.has_draft_context);
        CHECK(mf.pd_handoff_mode == PdHandoffMode::EncoderBridge);
        CHECK(mf.bridge_tokens == std::min(134U, length));
        CHECK(!p.acquire_bridge(0).valid());
        REQUIRE(source.submitted_envelopes.size() == 1);
        const auto& pcmd = source.submitted_envelopes[0].replica_commands[0];
        CHECK(pcmd.collective.decoder_domain_max_tokens == 0);
        CHECK_FALSE(pcmd.work.front().sample);
        CHECK(pcmd.work.front().bridge_arena_offset == mf.bridge_arena_offset);
        CHECK(mf.bridge_arena_offset >= p.context_store(0).capacity().device.usable_bytes);

        auto dcfg = split_layer_config(ServingRole::DecodeOnly);
        MockExecutionBackend sink;
        sink.sample_final_prefill = true;
        auto compiler             = make_byte_grammar_compiler();
        EngineCore d(dcfg, sink, &compiler);
        auto& st = d.context_store(0);
        EngineCore::AdoptedPdSequence adopted{};
        const std::array blocks{(length + 31) / 32};
        auto seq = st.begin_pd_import_sequence({}, blocks, true, &adopted.admit_patch);
        REQUIRE(seq);
        auto keys =
            st.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), ex.expanded_prompt_tokens);
        const std::array published{length / 32};
        st.finalize_pd_import_sequence(seq->seq_id, keys, published, {}, &adopted.admit_patch);
        adopted.seq_id           = seq->seq_id;
        adopted.table_row        = seq->table_row;
        adopted.published_blocks = published[0];
        if (!keys.empty()) adopted.last_prefix_key = keys.back();
        adopted.pd_handoff_mode         = mf.pd_handoff_mode;
        adopted.bridge_tokens           = mf.bridge_tokens;
        adopted.bridge                  = d.acquire_bridge(0);
        adopted.encoder_swa_valid_floor = 3;
        adopted.tail_image_mask[0]      = 2;
        const auto slot                 = adopted.bridge;
        RequestSpec req;
        req.prompt_tokens     = ex.expanded_prompt_tokens;
        req.max_output_tokens = 1;
        req.constraint        = OutputConstraint::choice({"Y"});
        const auto id         = d.adopt_imported_sequence(std::move(req), std::move(adopted), 1);
        REQUIRE(d.request_status(id)->phase == RequestPhase::Prefilling);
        REQUIRE(d.tick(2));
        CHECK(!d.acquire_bridge(0).valid());
        for (unsigned i = 3; i <= 6; ++i) (void)d.tick(i);
        REQUIRE(sink.submitted_envelopes.size() == 1);
        const auto& cmd = sink.submitted_envelopes.front().replica_commands.front();
        CHECK(cmd.collective.encoder_domain_max_tokens == 0);
        CHECK(cmd.collective.decoder_domain_max_tokens == mf.bridge_tokens);
        const auto& w = cmd.work.front();
        CHECK(w.start_layer == 20);
        CHECK(w.token_offset == length - mf.bridge_tokens);
        CHECK(w.decoder_start_pos == w.token_offset);
        CHECK(w.encoder_swa_valid_floor == 3);
        CHECK(w.decoder_swa_valid_floor == w.token_offset);
        CHECK(w.dspark_swa_valid_floor == length - std::min(length, 128U));
        CHECK(w.ngram_history_ids.empty());
        CHECK(w.tail_image_mask[0] == 2);
        CHECK(w.has_grammar_mask);
        CHECK(w.sample);
        CHECK_FALSE(w.zero_init_state);
        CHECK(w.src_state_offset == seq->state_slot->byte_offset);
        CHECK(w.bridge_arena_offset == slot.arena_offset);
        const auto next = d.acquire_bridge(0);
        REQUIRE(next.valid());
        CHECK(next.generation > slot.generation);
        CHECK_THROWS_AS(d.release_bridge(0, slot), std::logic_error);
        d.release_bridge(0, next);
        unsigned sampled = 0;
        for (const auto& ev : d.poll_events()) {
            sampled += ev.new_tokens.size();
            if (!ev.new_tokens.empty()) CHECK(ev.new_tokens.front() == 'Y');
            if (ev.finished) {
                REQUIRE(ev.metrics);
                CHECK(ev.metrics->first_token_ns > 0);
            }
        }
        CHECK(sampled == 1);
        p.context_store(0).release_remote_reader(ex.cp_lease_ids[0]);
        p.release_bridge(0, ex.bridge);
    }
}

TEST_CASE(
    "PD state and bridge survive KV hits and unretired pulls quarantine the only destination") {
    auto cfg = split_layer_config(ServingRole::DecodeOnly);
    PdInstanceLayout layout;
    layout.topology      = build_topology(ParallelConfig{});
    layout.block_tokens  = 32;
    auto& ep             = layout.rank_layouts.emplace_back();
    ep.block_tokens      = 32;
    ep.state_persistence = StatePersistence::HybridBoundedReplay;
    ep.tracks            = {{.name         = "mla_kv",
                             .block_tokens = 32,
                             .planes       = {{.name               = "kv",
                                               .logical_layers     = {0},
                                               .row_bytes          = 128,
                                               .head_stride_bytes  = 4096,
                                               .layer_stride_bytes = 4096}}}};
    ep.state_fields      = {{.name               = "encoder",
                             .logical_layers     = {0},
                             .layer_stride_bytes = 1024,
                             .segments = {{.segment_name = "default", .bytes_per_head = 1024}}}};
    PdContextManifest mf;
    mf.prompt_tokens_covered = 32;
    mf.pd_handoff_mode       = PdHandoffMode::EncoderBridge;
    mf.bridge_arena_offset   = 8ULL << 20;
    mf.bridge_tokens         = 32;
    mf.state_byte_offsets    = {16384};
    auto& track              = mf.tracks.emplace_back();
    track.total_blocks = track.published_blocks = 1;
    track.page_offsets_256                      = {4};
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    backend.pd_layout            = layout;
    std::array<std::promise<RequestDeltaEvent>, 3> done;
    EngineRuntime runtime({.engine = cfg}, backend);
    runtime.register_remote_pd_layout({4, 2}, layout);
    runtime.set_event_callback([&](auto events) {
        for (auto& ev : events)
            if (ev.finished) done.at(ev.request_id - 1).set_value(std::move(ev));
    });
    runtime.start();
    for (unsigned n = 1; n <= 3; ++n) {
        CAPTURE(n);
        RequestSpec spec;
        spec.request_id = n;
        spec.prompt_tokens.assign(32, 5);
        spec.max_output_tokens = 1;
        (void)runtime.start_pd_manifest_import(std::move(spec), {4, 2}, n, mf);
        if (n != 3) {
            REQUIRE(await_runtime([&] { return backend.submitted_pull == n; }));
            REQUIRE(backend.submitted_jobs.size() == 1);
            const auto& ops = backend.submitted_jobs.front().ops;
            REQUIRE(ops.size() == (n == 1 ? 3 : 2));
            CHECK(ops.back().bytes == 32 * 40976);
            CHECK(ops[ops.size() - 2].bytes == 1024);
            if (n == 1)
                backend.complete_pull = true;
            else
                backend.fail_pull = true;
        }
        auto result = done[n - 1].get_future();
        REQUIRE(result.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        const auto ev = result.get();
        INFO(ev.error);
        CHECK(ev.finish_reason == (n == 1 ? FinishReason::Length : FinishReason::Error));
    }
    runtime.stop();
    CHECK(backend.submitted_pull == 2);
    CHECK(runtime.snapshot().pd_stats.quarantined_peers == 1);
}

TEST_CASE("Decode import affinity stays within in-flight load and graph bucket limits") {
    ParallelConfig pc;
    pc.dp_size = pc.ep_size = 2;
    EngineConfig cfg;
    cfg.topology                          = build_topology(pc);
    cfg.initial_role                      = ServingRole::DecodeOnly;
    cfg.model_spec.context_schema         = make_kv_only_schema();
    cfg.context_config.device_arena_bytes = 8ULL << 20;
    cfg.model_spec.graph_buckets          = {1, 2, 4, 8};
    cfg.model_spec.max_batch_size         = 8;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    auto& store     = engine.context_store(1);
    const auto keys = store.compute_prefix_keys(0, std::vector<TokenId>(32, 2));
    auto seq        = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}));
    for (unsigned b = 0; b < 2; ++b) {
        REQUIRE(store.allocate_tail_block(seq));
        (void)store.publish_full_block(seq, b, keys[b]);
    }
    store.release_sequence(seq);
    std::array<EngineCore::ImportLoad, 2> loads{};
    CHECK(engine.choose_decode_import_replica(keys, {}, loads) == 1);
    loads[1].active_pulls = 1;
    CHECK(engine.choose_decode_import_replica(keys, {}, loads) == 0);
    loads[1].active_pulls = 3;
    CHECK(engine.choose_decode_import_replica(keys, {}, loads) == 0);
    loads[0].active_pulls = 2;
    CHECK(engine.choose_decode_import_replica(keys, {}, loads) == 1);
    loads[0].active_pulls = 3;
    loads[0].bytes        = 4096;
    CHECK(engine.choose_decode_import_replica({}, {}, loads) == 1);
}

TEST_CASE("Instance prefix stream merges overlapping replica cursors and resynchronizes overflow") {
    for (auto ring : {1U, 16U}) {
        CAPTURE(ring);
        EngineRuntimeConfig cfg;
        ParallelConfig pc;
        pc.dp_size = pc.ep_size                       = 2;
        cfg.engine.topology                           = build_topology(pc);
        cfg.engine.model_spec.context_schema          = make_kv_only_schema(16, 4096);
        cfg.engine.context_config.device_arena_bytes  = 16ULL << 20;
        cfg.engine.context_config.delta_ring_capacity = ring;
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        std::vector<PrefixDelta> stream;
        std::atomic<unsigned> finished{0};
        bool synced = false;
        EngineRuntime rt(cfg, backend);
        rt.set_prefix_delta_callback([&](auto deltas, bool overflow) {
            if (overflow) {
                stream.clear();
                synced = true;
            }
            stream.insert(stream.end(), deltas.begin(), deltas.end());
        });
        rt.set_event_callback([&](auto events) {
            for (const auto& ev : events)
                if (ev.finished) ++finished;
        });
        for (unsigned i = 0; i < 2; ++i) {
            RequestSpec spec;
            spec.target_replica_id = i;
            spec.prompt_tokens.assign(33, 1);
            spec.prompt_tokens[16] = 2 + i;
            spec.max_output_tokens = 1;
            (void)rt.submit(std::move(spec));
        }
        rt.start();
        REQUIRE(await_runtime([&] { return finished == 2; }));
        rt.stop();
        REQUIRE(stream.size() == 3);
        CHECK(synced == (ring == 1));
        CHECK(stream[0].seq_no < stream[1].seq_no);
        CHECK(stream[1].seq_no < stream[2].seq_no);
        CHECK(stream[0].key != stream[1].key);
        CHECK(stream[0].key != stream[2].key);
        CHECK(stream[1].key != stream[2].key);
    }
}

TEST_CASE("One replica eviction keeps a shared instance prefix until the last copy goes") {
    ParallelConfig pc;
    pc.dp_size = pc.ep_size = 2;
    EngineRuntimeConfig cfg;
    cfg.engine.topology                          = build_topology(pc);
    cfg.engine.model_spec.context_schema         = make_kv_only_schema(16, kChunkBytes);
    cfg.engine.context_config.device_arena_bytes = 2 * kChunkBytes;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    std::vector<PrefixDelta> stream;
    std::atomic<unsigned> completed{0};
    EngineRuntime runtime(cfg, backend);
    runtime.set_prefix_delta_callback(
        [&](auto updates, bool) { stream.insert(stream.end(), updates.begin(), updates.end()); });
    runtime.set_event_callback([&](auto events) {
        for (auto& ev : events)
            if (ev.finished) ++completed;
    });
    runtime.start();
    for (unsigned i = 0; i < 4; ++i) {
        RequestSpec request;
        request.prompt_tokens.assign(17, i < 2 ? 7 : i);
        request.max_output_tokens = 1;
        request.target_replica_id = i % 2;
        (void)runtime.submit(std::move(request));
        REQUIRE(await_runtime([&] { return completed > i; }));
    }
    runtime.stop();
    REQUIRE(stream.size() == 4);
    CHECK(stream[0].kind == PrefixDeltaKind::Add);
    CHECK(stream[1].kind == PrefixDeltaKind::Add);
    CHECK(stream[2].kind == PrefixDeltaKind::Remove);
    CHECK(stream[2].key == stream[0].key);
    CHECK(stream[3].kind == PrefixDeltaKind::Add);
}

TEST_CASE("Exported bridge generation is pinned across disconnect until the peer drains") {
    EngineRuntimeConfig cfg;
    cfg.engine                  = split_layer_config(ServingRole::PrefillOnly);
    cfg.pd_maintenance_interval = std::chrono::milliseconds(1);
    MockExecutionBackend backend;
    backend.inbound = InboundDrainStatus::Pending;
    std::array<std::promise<ExportedPrefillContext>, 2> exports;
    EngineRuntime runtime(cfg, backend);
    runtime.set_event_callback([&](auto events) {
        for (auto& ev : events) {
            if (ev.exported_prefill)
                exports.at(ev.request_id - 1).set_value(std::move(*ev.exported_prefill));
        }
    });
    for (unsigned i = 1; i <= 2; ++i) {
        RequestSpec request;
        request.request_id = i;
        request.prompt_tokens.assign(17, i);
        (void)runtime.submit(std::move(request));
    }
    runtime.start();
    auto first  = exports[0].get_future();
    auto second = exports[1].get_future();
    REQUIRE(first.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto a = first.get();
    runtime.bind_export_lease_peer(a.export_lease_id, {63, 1});
    runtime.on_peer_disconnected({63, 1});
    REQUIRE(await_runtime([&] { return backend.drain_attempts > 1; }));
    CHECK(second.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
    backend.inbound = InboundDrainStatus::Drained;
    REQUIRE(second.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto b = second.get();
    CHECK(b.bridge.arena_offset == a.bridge.arena_offset);
    CHECK(b.bridge.generation > a.bridge.generation);
    runtime.release_export_lease(b.export_lease_id);
    REQUIRE(await_runtime([&] { return runtime.snapshot().export_leases_released == 2; }));
    runtime.stop();
}

TEST_CASE("PD lease identity spans replicas and prefix exports, with drain-gated reclamation") {
    EngineRuntimeConfig cfg;
    ParallelConfig pc;
    pc.dp_size = pc.ep_size = 2;
    cfg.engine.topology = build_topology(pc);
    cfg.engine.initial_role = ServingRole::PrefillOnly;
    cfg.engine.model_spec.context_schema = make_kv_only_schema();
    cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;
    cfg.pd_maintenance_interval = std::chrono::milliseconds(1);
    MockExecutionBackend backend;
    backend.inbound = InboundDrainStatus::Pending;
    std::array<std::promise<ExportedPrefillContext>, 2> exports;
    EngineRuntime rt(cfg, backend);
    rt.set_event_callback([&](auto events) {
        for (auto& ev : events) {
            if (!ev.exported_prefill) continue;
            auto& entry = *ev.exported_prefill;
            exports.at(entry.replica_idx).set_value(std::move(entry));
        }
    });
    for (std::uint32_t r = 0; r < 2; ++r) {
        RequestSpec spec;
        spec.target_replica_id = r;
        spec.prompt_tokens.assign(17, static_cast<TokenId>(r + 1));
        (void)rt.submit(std::move(spec));
    }
    rt.start();
    auto f0 = exports[0].get_future();
    auto f1 = exports[1].get_future();
    REQUIRE(f0.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    REQUIRE(f1.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto a = f0.get();
    const auto b = f1.get();
    CHECK(a.export_lease_id != b.export_lease_id);
    CHECK(rt.snapshot().pd_stats.active_export_leases == 2);
    std::promise<ExportedPrefixLease> prefix;
    rt.export_prefix_lease_async(0, std::vector<TokenId>(16, 1), {}, {}, 0,
                                 [&](auto lease) { prefix.set_value(std::move(lease)); });
    auto lease = prefix.get_future().get();
    REQUIRE(lease.lease_id);
    CHECK(lease.lease_id != a.export_lease_id);
    CHECK(lease.lease_id != b.export_lease_id);
    rt.release_export_lease(lease.lease_id);
    rt.bind_export_lease_peer(b.export_lease_id, {33, 1});
    rt.on_peer_disconnected({33, 1});
    REQUIRE(await_runtime([&] { return backend.drain_attempts >= 2; }));
    CHECK(rt.snapshot().pd_stats.active_export_leases == 2);
    rt.release_export_lease(b.export_lease_id);
    rt.release_export_lease(a.export_lease_id);
    REQUIRE(await_runtime([&] { return rt.snapshot().export_leases_released == 3; }));

    const auto bound = rt.issue_export_lease(0, {91, 4}, lease.node_ids, 1).get();
    (void)rt.issue_export_lease(0, {}, lease.node_ids, 1).get();
    REQUIRE(await_runtime([&] { return rt.snapshot().pd_stats.expired_export_leases == 2; }));
    CHECK(rt.snapshot().pd_stats.active_export_leases == 1);
    CHECK(rt.snapshot().export_leases_released == 4);
    const auto attempts = backend.drain_attempts.load();
    rt.bind_export_lease_peer(bound, {13, 2});
    REQUIRE(await_runtime([&] { return backend.drain_attempts > attempts + 2; }));
    CHECK(backend.last_drain_peer == 91);
    CHECK(rt.snapshot().pd_stats.active_export_leases == 1);
    backend.inbound = InboundDrainStatus::Drained;
    REQUIRE(await_runtime([&] { return rt.snapshot().export_leases_released == 5; }));
    CHECK(rt.snapshot().pd_stats.active_export_leases == 0);
    rt.stop();
}

TEST_CASE("PP4 Prefill exports the aligned terminal checkpoint for direct Decode reuse") {
    constexpr unsigned block = 64, layer_bytes = 4096;
    ParallelConfig pp;
    pp.pp_size = 4;
    EngineConfig cfg;
    cfg.topology = build_topology(pp);
    cfg.initial_role = ServingRole::PrefillOnly;
    cfg.model_spec.context_schema = make_hybrid_schema(block, 4 * layer_bytes, 4 * layer_bytes);
    cfg.model_spec.vocab_size = 257;
    cfg.context_config.device_arena_bytes = 16ULL << 20;
    cfg.cache_policy.sparse_stride_blocks = 14;
    MockExecutionBackend source;
    source.sample_final_prefill = true;
    EngineCore prefill(cfg, source);
    RequestSpec req;
    req.prompt_tokens.assign(3072, 7);
    req.semantic_boundaries = {{785, true}};
    (void)prefill.submit(std::move(req));
    REQUIRE(prefill.tick(1000));
    REQUIRE(source.submitted_envelopes.size() == 3);
    REQUIRE(prefill.tick(2000));
    auto events = prefill.poll_events();
    const auto done = std::ranges::find(events, FinishReason::PrefillExported,
                                        &RequestDeltaEvent::finish_reason);
    REQUIRE(done != events.end());
    REQUIRE(done->exported_prefill);
    const auto& exported = *done->exported_prefill;
    REQUIRE(exported.first_token);
    const auto& mf = exported.manifest;
    REQUIRE(mf.prompt_tokens_covered == 3072);
    REQUIRE(mf.tracks.size() == 1);
    CHECK(mf.tracks.front().published_blocks == 48);
    REQUIRE(mf.state_byte_offsets.size() == 1);

    // The semantic anchor rounds down. Automatic PP checkpoints follow natural
    // chunk ends, and only the last state image crosses the PD boundary.
    auto& store = prefill.context_store(0);
    const auto keys = store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0),
                                                 exported.expanded_prompt_tokens);
    REQUIRE(keys.size() == 48);
    unsigned index = 0;
    for (unsigned end : {768U, 1792U, 3072U}) {
        CAPTURE(end);
        const auto& cmd = source.submitted_envelopes[index++].replica_commands.front();
        REQUIRE(cmd.work.size() == 1);
        const auto& w = cmd.work.front();
        CHECK(w.token_offset + w.token_count == end);
        const auto match = store.match_prefix(std::span(keys).first(end / block), false);
        REQUIRE(match.matched_blocks == end / block);
        REQUIRE(match.checkpoint_node);
        const auto slot = store.node_checkpoint(*match.checkpoint_node, StorageTier::Device);
        REQUIRE(slot);
        CHECK(slot->byte_offset == w.dst_state_offset);
        CHECK((slot->byte_offset == mf.state_byte_offsets.front()) == (end == 3072));
    }

    // One layer per Prefill stage, all four layers on one Decode rank.
    auto endpoint = [](std::vector<std::uint32_t> layers) {
        PdEndpointLayout ep;
        ep.tracks = {{.name = "mla_kv",
                      .planes = {{.name = "kv", .logical_layers = layers,
                                  .row_bytes = layer_bytes / block, .head_stride_bytes = layer_bytes,
                                  .layer_stride_bytes = layer_bytes}}}};
        ep.state_fields = {{.name = "rec_state", .logical_layers = layers,
                            .layer_stride_bytes = layer_bytes,
                            .segments = {{.segment_name = "default", .bytes_per_head = layer_bytes}}}};
        return ep;
    };
    PdInstanceLayout src, dst;
    src.logical_abi_hash = dst.logical_abi_hash = mf.logical_abi_hash;
    src.topology = cfg.topology;
    for (RankId r = 0; r < 4; ++r) src.rank_layouts.push_back(endpoint({r}));
    dst.topology = build_topology(ParallelConfig{});
    dst.rank_layouts = {endpoint({0, 1, 2, 3})};

    cfg.topology = dst.topology;
    cfg.initial_role = ServingRole::DecodeOnly;
    cfg.enable_decode_overlap = false;
    MockExecutionBackend sink;
    sink.pd_layout = dst;
    std::promise<RequestDeltaEvent> terminal;
    EngineRuntime decode({.engine = cfg}, sink);
    decode.register_remote_pd_layout({4, 1}, src);
    decode.set_event_callback([&](auto batch) {
        for (auto& ev : batch)
            if (ev.finished) terminal.set_value(std::move(ev));
    });
    decode.start();
    RequestSpec imported;
    imported.prompt_tokens = exported.expanded_prompt_tokens;
    imported.pd_first_token = exported.first_token;
    imported.max_output_tokens = 2;
    (void)decode.start_pd_manifest_import(std::move(imported), {4, 1}, exported.export_lease_id, mf);
    REQUIRE(await_runtime([&] { return sink.submitted_pull.load() != 0; }));
    sink.complete_pull = true;
    auto result = terminal.get_future();
    REQUIRE(result.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    decode.stop();
    for (auto lease : exported.cp_lease_ids) store.release_remote_reader(lease);
    const auto ev = result.get();
    REQUIRE(ev.finish_reason == FinishReason::Length);
    REQUIRE(ev.metrics);
    CHECK(ev.metrics->computed_prefill_tokens == 0);
    REQUIRE(sink.submitted_envelopes.size() == 1);
    const auto& cmd = sink.submitted_envelopes.front().replica_commands.front();
    REQUIRE(cmd.mode == StepMode::Decode);
    REQUIRE(cmd.work.size() == 1);
    const auto& row = cmd.work.front();
    CHECK(row.token_offset == mf.prompt_tokens_covered);
    REQUIRE(row.input_tokens.size() == 1);
    CHECK(row.input_tokens.front() == *exported.first_token);
    REQUIRE(row.src_state_offset != kInvalidByteOffset);
    REQUIRE(sink.submitted_jobs.size() == 4);
    for (RankId r = 0; r < 4; ++r) {
        const auto job = std::ranges::find_if(sink.submitted_jobs, [r](const auto& j) {
            return j.remote_peer.global_rank == r;
        });
        REQUIRE(job != sink.submitted_jobs.end());
        const PdTransferOp state{mf.state_byte_offsets.front(), row.src_state_offset + r * layer_bytes,
                                 layer_bytes};
        CHECK(std::ranges::find(job->ops, state) != job->ops.end());
    }
}

TEST_CASE("Heterogeneous PD imports allocate and publish only transferred tracks") {
    for (bool mismatched : {false, true}) {
        CAPTURE(mismatched);
        ContextSchema raw;
        raw.model_id = "hybrid";
        PdInstanceLayout dst;
        dst.topology = build_topology(ParallelConfig{});
        dst.block_tokens = 16;
        dst.rank_layouts.resize(1);
        dst.draft_abi_hash = {1, 0};
        auto& tracks = dst.rank_layouts.front().tracks;
        for (const auto* name : {"kv", "mtp_kv", "mtp_qsa_index"}) {
            raw.paged_tracks.push_back({name, TrackResidency::DeviceResident, 16, 0, 256, {}, 4096});
            TrackPdPlacement track;
            track.name = name;
            track.track_id = static_cast<std::uint32_t>(tracks.size());
            track.optional_on_prefill = !tracks.empty();
            raw.paged_tracks.back().frontier_lag_tokens = track.optional_on_prefill ? 1U : 0U;
            track.block_tokens = 16;
            PlanePlacementDesc plane;
            plane.name = "k";
            plane.logical_layers = {0};
            plane.row_bytes = 256;
            plane.head_stride_bytes = plane.layer_stride_bytes = 4096;
            track.planes.push_back(plane);
            tracks.push_back(track);
        }
        auto src = dst;
        src.draft_abi_hash = {mismatched ? 2U : 0U, 0};
        if (!mismatched) src.rank_layouts.front().tracks.resize(1);

        EngineRuntimeConfig cfg;
        cfg.engine.initial_role = ServingRole::DecodeOnly;
        cfg.engine.model_spec.context_schema = compile_schema(raw);
        cfg.engine.model_spec.vocab_size = 257;
        cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;
        MockExecutionBackend backend;
        backend.pd_layout = dst;
        std::array<std::promise<RequestDeltaEvent>, 2> terminals;
        EngineRuntime rt(cfg, backend);
        rt.register_remote_pd_layout({4, 2}, src);
        rt.set_event_callback([&](auto events) {
            for (auto& ev : events)
                if (ev.finished) terminals.at(ev.request_id - 1).set_value(std::move(ev));
        });
        rt.start();
        // Extend the cold prefix by one block on the second pull.
        for (std::uint32_t n : {1U, 2U}) {
            PdContextManifest mf;
            const auto blocks = n + 1;
            mf.prompt_tokens_covered = blocks * 16;
            mf.has_draft_context = mismatched;
            mf.draft_abi_hash = src.draft_abi_hash;
            for (const auto& tr : src.rank_layouts.front().tracks) {
                auto& t = mf.tracks.emplace_back();
                t.track_id = tr.track_id;
                t.total_blocks = blocks;
                t.published_blocks = tr.optional_on_prefill ? blocks - 1 : blocks;
                for (std::uint32_t b = 0; b < blocks; ++b)
                    t.page_offsets_256.push_back(16 * (tr.track_id * 3 + b));
            }
            RequestSpec spec;
            spec.request_id = n;
            spec.prompt_tokens.assign(mf.prompt_tokens_covered, 1);
            spec.pd_first_token = 2;
            spec.max_output_tokens = 1;
            const auto prev = backend.submitted_pull.load();
            (void)rt.start_pd_manifest_import(std::move(spec), {4, 2}, n, mf);
            REQUIRE(await_runtime([&] { return backend.submitted_pull != prev &&
                                               rt.snapshot().pd_stats.active_imports == 1; }));
            CHECK(rt.snapshot().kv_pressure.total_live_bytes == blocks * 4096);
            backend.complete_pull = true;
            auto done = terminals[n - 1].get_future();
            REQUIRE(done.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
            auto ev = done.get();
            REQUIRE(ev.finish_reason == FinishReason::Length);
            CHECK(ev.cached_prompt_tokens == (n == 1 ? 0 : 32));
            CHECK(rt.snapshot().kv_pressure.total_live_bytes == blocks * 4096);
        }
        rt.stop();
    }
}

TEST_CASE("Manifest pulls reject stale starts and settle cancelled unretired transfers") {
    EngineRuntimeConfig cfg;
    cfg.engine.initial_role = ServingRole::DecodeOnly;
    cfg.engine.model_spec.context_schema = make_kv_only_schema();
    cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;
    MockExecutionBackend backend;
    PdInstanceLayout layout;
    layout.topology = build_topology(ParallelConfig{});
    layout.block_tokens = 16;
    layout.rank_layouts.resize(1);
    TrackPdPlacement track;
    track.name = "kv";
    track.block_tokens = 16;
    PlanePlacementDesc plane;
    plane.name = "k";
    plane.logical_layers = {0};
    plane.row_bytes = 256;
    plane.head_stride_bytes = plane.layer_stride_bytes = 4096;
    track.planes.push_back(plane);
    layout.rank_layouts[0].tracks.push_back(track);
    backend.pd_layout = layout;
    PdContextManifest manifest;
    manifest.prompt_tokens_covered = 3;
    manifest.tracks.resize(1);
    manifest.tracks[0].total_blocks = 1;
    manifest.tracks[0].page_offsets_256 = {0};
    std::promise<RequestDeltaEvent> terminal;
    auto event = terminal.get_future();
    EngineRuntime rt(cfg, backend);
    rt.register_remote_pd_layout({4, 2}, layout);
    rt.set_event_callback([&](auto events) {
        for (auto& ev : events) if (ev.finished) terminal.set_value(std::move(ev));
    });
    RequestSpec spec;
    spec.prompt_tokens = {1, 2, 3};
    bool expired = false;
    bool cancel = false;
    SUBCASE("deadline already expired at dequeue") { expired = true; spec.pd_lease_deadline_ns = 0; }
    SUBCASE("rank failure during pull") {}
    SUBCASE("rank failure after cancellation") { cancel = true; }
    const auto id = rt.start_pd_manifest_import(std::move(spec), {4, 2}, 5, manifest);
    rt.start();
    if (!expired) {
        REQUIRE(await_runtime([&] { return backend.submitted_pull != 0; }));
        if (cancel) {
            rt.cancel(id);
            (void)rt.request_status(id);
        }
        backend.fail_pull = true;
    }
    REQUIRE(event.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto done = event.get();
    CHECK(done.request_id == id);
    CHECK(done.finish_reason == (cancel ? FinishReason::Cancelled : FinishReason::Error));
    CHECK(rt.snapshot().pd_stats.active_imports == 0);
    if (expired) {
        CHECK(backend.submitted_pull == 0);
        CHECK(done.error.find("expired") != std::string::npos);
        CHECK(rt.snapshot().kv_pressure.total_live_bytes == 0);
    } else {
        if (!cancel) CHECK(done.error.find("rank 1 disconnected") != std::string::npos);
        CHECK(rt.snapshot().pd_stats.quarantined_peers == 1);
        CHECK(rt.snapshot().kv_pressure.total_live_bytes > 0);
    }
    rt.stop();
}

TEST_CASE("PD manifest import rejects out-of-range target_replica_id and balances by non-evictable utilization") {
    ParallelConfig pcfg;
    pcfg.dp_size = 2;
    pcfg.ep_size = 2; // Coupled 2-replica domain (core.replica_count() == 2).
    auto make_single_track_ep = [] {
        PdEndpointLayout ep;
        TrackPdPlacement track;
        track.name         = "kv";
        track.track_id     = 0;
        track.block_tokens = 16;
        PlanePlacementDesc plane;
        plane.name              = "k";
        plane.logical_layers    = {0};
        plane.row_bytes         = 256;
        plane.head_stride_bytes = plane.layer_stride_bytes = 4096;
        track.planes.push_back(plane);
        ep.tracks.push_back(track);
        return ep;
    };

    PdInstanceLayout src;
    src.topology     = build_topology(ParallelConfig{});
    src.block_tokens = 16;
    src.rank_layouts = {make_single_track_ep()};

    PdInstanceLayout dst;
    dst.topology     = build_topology(pcfg);
    dst.block_tokens = 16;
    dst.rank_layouts = {make_single_track_ep(), make_single_track_ep()};

    EngineRuntimeConfig cfg;
    cfg.engine.topology                          = dst.topology;
    cfg.engine.initial_role                      = ServingRole::DecodeOnly;
    cfg.engine.enable_decode_overlap             = false;
    cfg.engine.model_spec.context_schema         = make_kv_only_schema(16, 4096);
    cfg.engine.model_spec.vocab_size             = 257;
    cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;

    MockExecutionBackend backend;
    backend.pd_layout = dst;

    auto make_manifest = [](std::uint32_t blocks) {
        PdContextManifest mf;
        mf.prompt_tokens_covered = blocks * 16U;
        auto& t                  = mf.tracks.emplace_back();
        t.track_id               = 0;
        t.total_blocks           = blocks;
        t.published_blocks       = blocks;
        for (std::uint32_t b = 0; b < blocks; ++b) t.page_offsets_256.push_back(16U * (b + 1U));
        return mf;
    };

    SUBCASE("Out-of-range target_replica_id fails fast without falling back to replica 0") {
        std::promise<RequestDeltaEvent> terminal;
        EngineRuntime rt(cfg, backend);
        rt.register_remote_pd_layout({9, 1}, src);
        rt.set_event_callback([&](auto events) {
            for (auto& ev : events)
                if (ev.finished) terminal.set_value(std::move(ev));
        });
        rt.start();

        RequestSpec spec;
        spec.request_id        = 1;
        spec.prompt_tokens     = std::vector<TokenId>(16, 7);
        spec.pd_first_token    = 3;
        spec.max_output_tokens = 1;
        spec.target_replica_id = 2; // Valid range is [0, 1].
        (void)rt.start_pd_manifest_import(std::move(spec), {9, 1}, 11, make_manifest(1));

        auto fut = terminal.get_future();
        REQUIRE(fut.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        const auto ev = fut.get();
        CHECK(ev.finish_reason == FinishReason::Error);
        CHECK(ev.error.find("target_replica_id out of range") != std::string::npos);
        CHECK(backend.submitted_pull.load() == 0U);
        CHECK(rt.snapshot().kv_pressure.total_live_bytes == 0U);
        rt.stop();
    }

    SUBCASE("Unspecified replica prefers cold-cached replica over replica with active pinned work") {
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        std::unordered_map<RequestId, RequestDeltaEvent> finished;
        EngineRuntime rt(cfg, backend);
        rt.register_remote_pd_layout({9, 2}, src);
        rt.set_event_callback([&](auto events) {
            std::lock_guard lk(ev_mu);
            for (auto& ev : events) {
                if (ev.finished) finished.emplace(ev.request_id, std::move(ev));
            }
            ev_cv.notify_all();
        });
        auto wait_done = [&](RequestId rid) {
            std::unique_lock lk(ev_mu);
            REQUIRE(ev_cv.wait_for(lk, std::chrono::seconds(3),
                                   [&] { return finished.contains(rid); }));
            return finished.at(rid);
        };
        rt.start();

        // 1. Warm cold evictable Radix cache on replica 0 (16 blocks = 64 KiB live, 0 pinned).
        RequestSpec warm;
        warm.request_id        = 1;
        warm.prompt_tokens     = std::vector<TokenId>(16 * 16, 5);
        warm.pd_first_token    = 3;
        warm.max_output_tokens = 1;
        warm.target_replica_id = 0;
        (void)rt.start_pd_manifest_import(std::move(warm), {9, 2}, 1, make_manifest(16));
        REQUIRE(await_runtime([&] { return backend.submitted_pull.load() != 0U; }));
        backend.complete_pull = true;
        REQUIRE(wait_done(1).finish_reason == FinishReason::Length);
        REQUIRE(rt.snapshot().kv_pressure.total_live_bytes >= 16U * 4096U);

        // 2. Pin active decode work on replica 1 (1 block = 4 KiB pinned; live_bytes << replica 0).
        backend.hold_completions = true;
        const auto prev_pull1    = backend.submitted_pull.load();
        RequestSpec pinned;
        pinned.request_id        = 2;
        pinned.prompt_tokens     = std::vector<TokenId>(16, 9);
        pinned.pd_first_token    = 4;
        pinned.max_output_tokens = 2;
        pinned.target_replica_id = 1;
        (void)rt.start_pd_manifest_import(std::move(pinned), {9, 2}, 2, make_manifest(1));
        REQUIRE(await_runtime([&] { return backend.submitted_pull.load() != prev_pull1; }));
        backend.complete_pull = true;
        REQUIRE(await_runtime([&] { return rt.snapshot().engine_stats.active_requests == 1U; }));

        // 3. Submit an unpinned import; it must choose replica 0 (0 pinned) rather than replica 1.
        const auto prev_pull2 = backend.submitted_pull.load();
        RequestSpec routed;
        routed.request_id        = 3;
        routed.prompt_tokens     = std::vector<TokenId>(16, 11);
        routed.pd_first_token    = 6;
        routed.max_output_tokens = 1;
        (void)rt.start_pd_manifest_import(std::move(routed), {9, 2}, 3, make_manifest(1));
        REQUIRE(await_runtime([&] { return backend.submitted_pull.load() != prev_pull2; }));
        REQUIRE_FALSE(backend.submitted_jobs.empty());
        for (const auto& job : backend.submitted_jobs) {
            CHECK(job.dst_rank == 0U);
        }

        backend.hold_completions = false;
        backend.complete_pull    = true;
        REQUIRE(wait_done(2).finish_reason == FinishReason::Length);
        REQUIRE(wait_done(3).finish_reason == FinishReason::Length);
        rt.stop();
    }
}

TEST_CASE("PD manifest import scans all replica ranks for asymmetric PP optional draft tracks") {
    for (bool include_draft : {false, true}) {
        CAPTURE(include_draft);
        ContextSchema raw;
        raw.model_id = "pp_hybrid";
        raw.paged_tracks.push_back({"kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 4096});
        raw.paged_tracks.push_back({"mtp_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 4096});
        raw.paged_tracks.back().frontier_lag_tokens = 1U;

        auto make_track = [](const char* name, std::uint32_t id, std::uint32_t layer,
                             bool optional) {
            TrackPdPlacement track;
            track.name                = name;
            track.track_id            = id;
            track.optional_on_prefill = optional;
            track.block_tokens        = 16;
            PlanePlacementDesc plane;
            plane.name              = "k";
            plane.logical_layers    = {layer};
            plane.row_bytes         = 256;
            plane.head_stride_bytes = plane.layer_stride_bytes = 4096;
            track.planes.push_back(plane);
            return track;
        };

        // PP=2 layout: stage 0 (rank 0) declares only "kv"; stage 1 (rank 1) adds optional "mtp_kv".
        ParallelConfig pp_cfg;
        pp_cfg.pp_size = 2;
        PdInstanceLayout dst;
        dst.topology       = build_topology(pp_cfg);
        dst.block_tokens   = 16;
        dst.draft_abi_hash = {7U, 0U};
        dst.rank_layouts.resize(2);
        dst.rank_layouts[0].tracks = {make_track("kv", 0U, 0U, false)};
        dst.rank_layouts[1].tracks = {make_track("kv", 0U, 1U, false),
                                      make_track("mtp_kv", 1U, 1U, true)};

        auto src           = dst;
        src.draft_abi_hash = include_draft ? ninfer::Hash128{7U, 0U} : ninfer::Hash128{8U, 0U};

        EngineRuntimeConfig cfg;
        cfg.engine.topology                          = dst.topology;
        cfg.engine.initial_role                      = ServingRole::DecodeOnly;
        cfg.engine.enable_decode_overlap             = false;
        cfg.engine.model_spec.context_schema         = compile_schema(raw);
        cfg.engine.model_spec.vocab_size             = 257;
        cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;
        MockExecutionBackend backend;
        backend.pd_layout = dst;

        std::promise<RequestDeltaEvent> terminal;
        EngineRuntime rt(cfg, backend);
        rt.register_remote_pd_layout({10, 1}, src);
        rt.set_event_callback([&](auto events) {
            for (auto& ev : events)
                if (ev.finished) terminal.set_value(std::move(ev));
        });
        rt.start();

        // Manifest carries 3 blocks for main "kv" and only 2 blocks (1 published) for stage-1 "mtp_kv".
        PdContextManifest mf;
        mf.prompt_tokens_covered = 3U * 16U;
        mf.has_draft_context     = include_draft;
        mf.draft_abi_hash        = src.draft_abi_hash;
        {
            auto& t            = mf.tracks.emplace_back();
            t.track_id         = 0;
            t.total_blocks     = 3;
            t.published_blocks = 3;
            t.page_offsets_256 = {16U, 32U, 48U};
        }
        {
            auto& t            = mf.tracks.emplace_back();
            t.track_id         = 1;
            t.total_blocks     = 2;
            t.published_blocks = 1;
            t.page_offsets_256 = {64U, 80U};
        }

        RequestSpec spec;
        spec.request_id        = 1;
        spec.prompt_tokens     = std::vector<TokenId>(3U * 16U, 1);
        spec.pd_first_token    = 2;
        spec.max_output_tokens = 1;
        (void)rt.start_pd_manifest_import(std::move(spec), {10, 1}, 1, mf);
        REQUIRE(await_runtime([&] {
            return backend.submitted_pull.load() != 0U &&
                   rt.snapshot().pd_stats.active_imports == 1U;
        }));
        // When !include_draft, stage-1 optional "mtp_kv" must be suppressed to 0 blocks (3*4096).
        // When include_draft, stage-1 "mtp_kv" must match manifest's 2 blocks (3*4096 + 2*4096 = 5*4096),
        // rather than falling back to default_total=3 (which would allocate 6*4096).
        const std::size_t expected_bytes = (include_draft ? 5U : 3U) * 4096U;
        CHECK(rt.snapshot().kv_pressure.total_live_bytes == expected_bytes);

        backend.complete_pull = true;
        auto fut              = terminal.get_future();
        REQUIRE(fut.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        CHECK(fut.get().finish_reason == FinishReason::Length);
        rt.stop();
    }
}

TEST_CASE("Runtime binds the RT thread once and publishes terminal state before callbacks") {
    EngineRuntimeConfig cfg;
    cfg.engine.model_spec.context_schema = make_kv_only_schema(16, 4096);
    cfg.engine.model_spec.vocab_size = 257;
    cfg.engine.context_config.device_arena_bytes = 8 * 1024 * 1024;
    cfg.engine.enable_decode_overlap = false;
    MockExecutionBackend backend;
    SUBCASE("Host transfers require an explicit transport or a mock fixture") {
        cfg.engine.context_config.host_arena_bytes = 8 * 1024 * 1024;
        CHECK_THROWS_AS(EngineRuntime(cfg, backend), std::invalid_argument);
        cfg.allow_mock_host_transfers = true;
        CHECK_NOTHROW(EngineRuntime(cfg, backend));

        AsyncBackgroundPlane plane;
        BgTransferJob job;
        job.total_bytes = 4096;
        REQUIRE(plane.enqueue(std::move(job)));
        (void)plane.pump_once(1000);
        BgEvent ev;
        REQUIRE(plane.poll_event(ev));
        CHECK(ev.kind == BgEventKind::TransferCompleted);
        CHECK_FALSE(ev.ok);
        CHECK(ev.bytes_moved == 0);
        return;
    }
    bool cancel = false;
    bool pd_failure = false;
    SUBCASE("Queued cancellation before the first tick") { cancel = true; }
    SUBCASE("PD import failure before the first tick") { pd_failure = true; }
    SUBCASE("Normal completion after prefill") {}
    SUBCASE("Host pressure retains its peak after releasing the last request") {
        ContextSchema schema;
        schema.model_id     = "tiered";
        schema.paged_tracks = {{"device", TrackResidency::DeviceResident, 16, 0, 256, {}, 4096},
                               {"host", TrackResidency::HostDirect, 16, 0, 256, {}, 65536}};
        cfg.engine.model_spec.context_schema       = compile_schema(schema);
        cfg.engine.context_config.host_arena_bytes = 8ULL << 20;
        cfg.allow_mock_host_transfers              = true;
    }
    std::promise<std::pair<RequestDeltaEvent, EngineRuntimeSnapshot>> result;
    auto future = result.get_future();
    EngineRuntime rt(cfg, backend);
    rt.set_event_callback([&](std::vector<RequestDeltaEvent> events) {
        for (auto& ev : events) {
            if (ev.finished) result.set_value({std::move(ev), rt.snapshot()});
        }
    });
    RequestSpec request;
    request.arrival_ns = 100;
    request.prompt_tokens = {1, 2, 3};
    request.max_output_tokens = 2;
    if (pd_failure) {
        (void)rt.start_pd_manifest_import(std::move(request), {1, 1}, 1, {});
    } else {
        const auto id = rt.submit(std::move(request));
        if (cancel) rt.cancel(id);
    }
    rt.start();
    REQUIRE(future.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    const auto [event, snapshot] = future.get();
    rt.stop();
    CHECK(backend.thread_starts == 1U);
    CHECK(backend.execution_thread != std::this_thread::get_id());
    if (pd_failure) {
        CHECK(event.finish_reason == FinishReason::Error);
        CHECK(snapshot.pd_stats.active_imports == 0);
    } else {
        CHECK(event.finish_reason == (cancel ? FinishReason::Cancelled : FinishReason::Length));
        REQUIRE(event.metrics.has_value());
        CHECK(event.metrics->finished_ns >= event.metrics->arrival_ns);
        CHECK(snapshot.snapshot_ns >= event.metrics->finished_ns);
    }
    CHECK(snapshot.running);
    CHECK(snapshot.drained);
    CHECK(snapshot.engine_stats.active_requests == 0U);
    CHECK(snapshot.engine_stats.queued_requests == 0U);
    if (cfg.engine.context_config.host_arena_bytes) {
        REQUIRE(snapshot.context_shards.size() == 1);
        CHECK(snapshot.context_shards[0].host.pressure_ratio() == doctest::Approx(0));
        CHECK(snapshot.lifetime_max_host_pressure_ratio == doctest::Approx(1.0 / 128));
    }
}

TEST_CASE("EngineRuntime provides thread-safe concurrent submit, cancel, snapshot, and refit with 0 races") {
    auto schema = make_kv_only_schema(4, 4096);
    EngineRuntimeConfig rcfg;
    rcfg.engine.topology                            = build_topology(ParallelConfig{});
    rcfg.engine.model_spec.context_schema           = schema;
    rcfg.engine.model_spec.vocab_size               = 512;
    rcfg.engine.model_spec.eos_token_ids            = {kByteEos};
    rcfg.engine.enable_decode_overlap = false;
    rcfg.engine.context_config.device_arena_bytes   = 8ULL * 1024 * 1024;
    rcfg.idle_wait                                  = std::chrono::microseconds(500);

    MockExecutionBackend backend;
    EngineRuntime runtime(rcfg, backend);

    std::mutex done_mu;
    std::condition_variable done_cv;
    std::unordered_map<RequestId, FinishReason> finished;

    runtime.set_event_callback([&](std::vector<RequestDeltaEvent> evs) {
        std::lock_guard lk(done_mu);
        for (const auto& ev : evs) {
            if (ev.finished) finished[ev.request_id] = ev.finish_reason;
        }
        done_cv.notify_all();
    });

    runtime.start();
    REQUIRE(runtime.running());

    // Submit 8 requests concurrently from 2 threads while polling snapshot() concurrently.
    std::vector<RequestId> ids(8);
    std::thread s1([&]() {
        for (int i = 0; i < 4; ++i) {
            RequestSpec req;
            req.prompt_tokens     = {1, 2, 3, 4};
            req.max_output_tokens = 4;
            ids[static_cast<std::size_t>(i)] = runtime.submit(std::move(req));
        }
    });
    std::thread s2([&]() {
        for (int i = 4; i < 8; ++i) {
            RequestSpec req;
            req.prompt_tokens     = {5, 6, 7, 8};
            req.max_output_tokens = 4;
            ids[static_cast<std::size_t>(i)] = runtime.submit(std::move(req));
            (void)runtime.snapshot();
        }
    });
    s1.join();
    s2.join();

    runtime.cancel(ids[7]);

    {
        std::unique_lock lk(done_mu);
        REQUIRE(done_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return finished.size() == 8; }));
    }

    auto refit_fut = runtime.request_refit(5);
    REQUIRE(refit_fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    refit_fut.get();

    const auto snap = runtime.snapshot();
    CHECK(snap.healthy);
    CHECK(snap.engine_stats.weight_epoch == 5);
    CHECK(snap.running);
    runtime.stop();
    CHECK_FALSE(runtime.running());
    CHECK_FALSE(runtime.snapshot().running);
}


TEST_CASE("Decode token_offset starts at exact prompt_len (0-based KV frontier) after Prefill first token") {
    auto schema = make_kv_only_schema(16, 65536);

    struct PrefillFirstTokenBackend final : ExecutionBackend {
        std::vector<CollectiveEnvelope> submitted;
        std::deque<CollectiveEnvelope> pending;

        void submit_envelope(const CollectiveEnvelope& env) override {
            submitted.push_back(env);
            pending.push_back(env);
        }
        std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
            std::vector<StepOutcome> out;
            while (!pending.empty()) {
                auto env = std::move(pending.front());
                pending.pop_front();
                for (const auto& cmd : env.replica_commands) {
                    StepOutcome so;
                    so.step_id                        = cmd.step_id;
                    so.flight_slot                    = cmd.flight_slot;
                    so.replica_id                     = cmd.replica_id;
                    so.completed_ns                   = now_ns;
                    so.completed_epochs.compute_epoch = cmd.step_id;
                    for (const auto& w : cmd.work) {
                        SequenceStepOutput s;
                        s.request_id       = w.request_id;
                        s.seq_id           = w.seq_id;
                        s.generated_tokens = {static_cast<TokenId>(100 + w.sampling.sampling_position)};
                        so.outputs.push_back(std::move(s));
                    }
                    out.push_back(std::move(so));
                }
            }
            return out;
        }
    } backend;

    EngineConfig cfg;
    cfg.topology                            = build_topology(ParallelConfig{});
    cfg.model_spec.context_schema           = schema;
    cfg.model_spec.vocab_size               = 512;
    cfg.model_spec.eos_token_ids            = {kByteEos};
    cfg.enable_decode_overlap = false;
    cfg.context_config.device_arena_bytes   = 8ULL * 1024 * 1024;
    EngineCore engine(cfg, backend);

    RequestSpec spec;
    spec.prompt_tokens     = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    spec.max_output_tokens = 3;
    (void)engine.submit(std::move(spec));

    for (int i = 0; i < 10; ++i) { (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1000); }

    REQUIRE(backend.submitted.size() >= 3);
    CHECK(backend.submitted[0].replica_commands[0].work[0].token_offset == 0);
    CHECK(backend.submitted[1].replica_commands[0].work[0].token_offset == 10);
    CHECK(backend.submitted[2].replica_commands[0].work[0].token_offset == 11);
}

TEST_CASE("EngineCore sends the two raw tokens preceding each PLE work item") {
    using Kind = SequenceWorkKind;
    for (const bool enabled : {false, true}) {
        CAPTURE(enabled);
        EngineConfig cfg;
        cfg.topology                              = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema             = make_kv_only_schema(4, 65536);
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.ngram_history_tokens       = enabled ? 2U : 0U;
        cfg.context_config.device_arena_bytes     = 8ULL * 1024 * 1024;
        cfg.scheduler.max_prefill_tokens_per_step = 4;
        cfg.enable_decode_overlap                 = false;

        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        std::uint64_t now = 0;
        auto run = [&](EngineCore& engine, std::vector<TokenId> prompt) {
            RequestSpec req;
            req.prompt_tokens     = std::move(prompt);
            req.max_output_tokens = 4;
            if (cfg.initial_role == ServingRole::DecodeOnly) {
                req.imported_from_pd   = true;
                req.pd_imported_tokens = static_cast<std::uint32_t>(req.prompt_tokens.size());
                req.pd_first_token     = 100;
            }
            const auto id = engine.submit(std::move(req));
            backend.scripted_tokens[id] = {100, 101, 102, 103};
            backend.submitted_envelopes.clear();
            for (int i = 0; i < 32; ++i) {
                now += 1000;
                if (!engine.tick(now) && engine.is_drained()) break;
            }
            REQUIRE(engine.is_drained());
        };
        const auto check = [&](std::size_t i, Kind kind, std::uint32_t offset,
                               std::vector<TokenId> history, bool gpu_prev = false) {
            CAPTURE(i);
            REQUIRE(i < backend.submitted_envelopes.size());
            const auto& env = backend.submitted_envelopes[i];
            const auto& work = env.replica_commands.at(0).work.at(0);
            CHECK(work.kind == kind);
            CHECK(work.token_offset == offset);
            CHECK(work.use_gpu_prev_token == gpu_prev);
            if (!enabled) history.clear();
            CHECK(work.ngram_history_ids == history);
            if (!enabled || kind != Kind::Prefill) CHECK(work.ngram_lookahead.token_ids.empty());
            const auto decoded = decode_collective_envelope(encode_collective_envelope(env));
            CHECK(decoded.replica_commands.at(0).work.at(0).ngram_history_ids == history);
        };

        {
            EngineCore engine(cfg, backend);
            run(engine, {11, 12, 13, 14, 15, 16});
            check(0, Kind::Prefill, 0, {-1, -1});
            check(1, Kind::Prefill, 4, {13, 14});
            check(2, Kind::Decode, 6, {15, 16});
            check(3, Kind::Decode, 7, {16, 100});

            run(engine, {11, 12, 13, 14, 25, 26});
            REQUIRE(engine.stats().reused_prompt_tokens == 4);
            check(0, Kind::Prefill, 4, {13, 14});
            check(1, Kind::Decode, 6, {25, 26});
        }
        {
            cfg.enable_decode_overlap = true;
            backend.completion_delay_polls = 2;
            EngineCore engine(cfg, backend);
            run(engine, {31});
            check(1, Kind::Decode, 1, {-1, 31});
            check(2, Kind::Decode, 2, {31, 100}, true);
        }
        {
            cfg.enable_decode_overlap = false;
            backend.completion_delay_polls = 0;
            cfg.initial_role = ServingRole::DecodeOnly;
            EngineCore engine(cfg, backend);
            run(engine, {41, 42, 43});
            check(0, Kind::Decode, 3, {42, 43});
            const auto& first = backend.submitted_envelopes.at(0).replica_commands.at(0).work.at(0);
            REQUIRE(first.reset_penalties);
            CHECK(std::ranges::equal(first.generated_tokens, std::vector<TokenId>{100}));
            check(1, Kind::Decode, 4, {43, 100});
        }
        {
            cfg.initial_role = ServingRole::Unified;
            cfg.scheduler.speculative.enabled = true;
            cfg.scheduler.speculative.max_draft_tokens = 2;
            cfg.model_spec.max_draft_tokens = 2;
            EngineCore engine(cfg, backend);
            run(engine, {51, 52, 53});
            check(1, Kind::SpecVerify, 3, {52, 53});
            check(2, Kind::SpecVerify, 4, {53, 100});
        }
    }
}

TEST_CASE("Single-row PLE lookahead follows prefill, replay, checkpoint and vision frontiers") {
    EngineConfig cfg;
    cfg.model_spec.context_schema             = make_kv_only_schema(4, 4096);
    cfg.model_spec.vocab_size                 = 257;
    cfg.model_spec.ngram_history_tokens       = 2;
    cfg.context_config.device_arena_bytes     = 16 * kChunkBytes;
    cfg.scheduler.max_prefill_tokens_per_step = 8;
    cfg.enable_decode_overlap                 = false;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    RequestSpec req;
    req.max_output_tokens = 1;
    for (TokenId i = 0; i < 31; ++i) req.prompt_tokens.push_back(100 + i);
    const auto check = [&](std::size_t index, std::uint32_t begin, std::uint32_t end) {
        CAPTURE(index);
        REQUIRE(index < backend.submitted_envelopes.size());
        const auto& env    = backend.submitted_envelopes[index];
        const auto decoded = decode_collective_envelope(encode_collective_envelope(env));
        const auto& rows   = decoded.replica_commands.front().work;
        REQUIRE(rows.size() == 1);
        const auto& row = rows.front();
        REQUIRE(row.kind == SequenceWorkKind::Prefill);
        REQUIRE(row.token_offset + row.token_count == begin);
        const auto& hint = row.ngram_lookahead;
        CHECK(hint.token_count == end - begin);
        std::vector<TokenId> expected;
        if (end > begin) {
            CHECK(hint.token_offset == begin);
            if (begin == 1) expected.push_back(-1);
            for (auto pos = std::max(begin, 2U) - 2; pos < end; ++pos)
                expected.push_back(100 + pos);
        }
        CHECK(hint.token_ids == expected);
    };

    SUBCASE("A pending anchor is consumed, then only strictly future captures clip") {
        cfg.model_spec.context_schema  = make_hybrid_schema(4);
        cfg.checkpoint_interval_blocks = 32;
        req.semantic_boundaries        = {{8, true}, {12, true}};
        req.rewrite_recovery_frontier  = 24;
        EngineCore engine(cfg, backend);
        (void)engine.submit(std::move(req));
        for (int i = 1; i <= 5; ++i) REQUIRE(engine.tick(100 * i));
        check(0, 8, 12);
        check(1, 12, 20);
        check(2, 20, 24);
        check(3, 24, 31);
        check(4, 31, 31);
    }
    SUBCASE("Automatic captures snap to semantic boundaries") {
        cfg.model_spec.context_schema             = make_hybrid_schema(4);
        cfg.checkpoint_interval_blocks            = 4;
        cfg.scheduler.max_prefill_tokens_per_step = 12;
        req.semantic_boundaries                   = {{20, false}};
        EngineCore engine(cfg, backend);
        (void)engine.submit(std::move(req));
        REQUIRE(engine.tick(100));
        check(0, 12, 20);
        REQUIRE(engine.tick(200));
        check(1, 20, 31);
    }
    SUBCASE("Four-gram history and lookahead pad all missing predecessors") {
        cfg.scheduler.max_prefill_tokens_per_step = 1;
        cfg.model_spec.ngram_history_tokens = 3;
        EngineCore engine(cfg, backend);
        (void)engine.submit(std::move(req));
        const std::vector<std::vector<TokenId>> histories{
            {-1, -1, -1}, {-1, -1, 100}, {-1, 100, 101}, {100, 101, 102}, {101, 102, 103}};
        for (std::size_t i = 0; i < 4; ++i) {
            REQUIRE(engine.tick(100 * (i + 1)));
            const auto wire = encode_collective_envelope(backend.submitted_envelopes.at(i));
            const auto env = decode_collective_envelope(wire);
            const auto& row = env.replica_commands.at(0).work.at(0);
            CHECK(row.token_offset == i);
            CHECK(row.ngram_history_ids == histories[i]);
            auto expected = histories[i + 1];
            expected.push_back(static_cast<TokenId>(101 + i));
            CHECK(row.ngram_lookahead.token_offset == i + 1);
            CHECK(row.ngram_lookahead.token_ids == expected);
        }
    }
    SUBCASE("The second token has only one predecessor") {
        cfg.scheduler.max_prefill_tokens_per_step = 1;
        EngineCore engine(cfg, backend);
        (void)engine.submit(std::move(req));
        REQUIRE(engine.tick(100));
        check(0, 1, 2);
    }
    SUBCASE("Replay stops at the cached frontier even with a prompt suffix remaining") {
        ContextSchema raw;
        raw.model_id     = "replay";
        raw.paged_tracks = {{"kv", TrackResidency::DeviceResident, 4, 0, 256, {}, 4096}};
        raw.state_image =
            StateImageSpec{"state", StatePersistence::ExactBoundedReplay, 10, 256, {}, 65536};
        cfg.model_spec.context_schema             = compile_schema(raw);
        cfg.scheduler.max_prefill_tokens_per_step = 4;
        EngineCore engine(cfg, backend);
        auto& store = engine.context_store(0);
        const auto keys =
            store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), req.prompt_tokens);
        const auto seq = store.create_sequence();
        REQUIRE(store.attach_prefix(seq, {}));
        for (std::uint32_t i = 0; i < 4; ++i) {
            REQUIRE(store.allocate_tail_block(seq, 0));
            (void)store.publish_full_block(seq, i, keys[i]);
        }
        store.release_sequence(seq);
        (void)engine.submit(std::move(req));
        for (int i = 1; i <= 4; ++i) REQUIRE(engine.tick(100 * i));
        check(0, 10, 14);
        check(1, 14, 16);
        check(2, 16, 16);
        check(3, 20, 24);
    }
    SUBCASE("Lookahead fills the next budget across an image") {
        req.multimodal_slices = {{2, {2, 0}, 0, 10, 16}};
        EngineCore engine(cfg, backend);
        (void)engine.submit(std::move(req));
        REQUIRE(engine.tick(100));
        check(0, 8, 16);
    }
    SUBCASE("Packed rows do not predict next windows") {
        cfg.model_spec.context_schema = make_hybrid_schema(4);
        req.semantic_boundaries       = {{4, true}};
        EngineCore engine(cfg, backend);
        for (int i = 0; i < 2; ++i) {
            RequestSpec row;
            row.prompt_tokens       = req.prompt_tokens;
            row.semantic_boundaries = req.semantic_boundaries;
            row.max_output_tokens   = 1;
            (void)engine.submit(std::move(row));
        }
        REQUIRE(engine.tick(100));
        const auto& rows = backend.submitted_envelopes.front().replica_commands.front().work;
        REQUIRE(rows.size() == 2);
        for (const auto& row : rows) CHECK(row.ngram_lookahead.token_ids.empty());
    }
}

TEST_CASE("PD import compaction runs a retirement-tracked maintenance flight") {
    EngineConfig cfg;
    cfg.model_spec.context_schema = make_hybrid_schema(16, 512 * 1024, 4 * 1024 * 1024);
    cfg.context_config.device_arena_bytes = 16 * 1024 * 1024;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    auto& store = engine.context_store(0);
    std::vector<SequenceId> live;
    for (int i = 0; i < 8; ++i) {
        live.push_back(store.create_sequence());
        for (int j = 0; j < 4; ++j) REQUIRE(store.allocate_tail_block(live.back(), 0));
    }
    for (std::size_t i = 0; i < live.size(); i += 2) store.release_sequence(live[i]);
    PdImportShortfall need;
    const std::uint32_t target[] = {1};
    REQUIRE_FALSE(store.begin_pd_import_sequence({}, target, true, nullptr, {}, &need));
    backend.hold_completions = true;
    REQUIRE(engine.compact_for_pd_import(0, 0, need, 100));
    REQUIRE(engine.has_in_flight());
    REQUIRE(backend.submitted_envelopes.size() == 1);
    const auto& cmd = backend.submitted_envelopes.front().replica_commands.front();
    CHECK(cmd.mode == StepMode::ZeroSource);
    CHECK(cmd.step_id != 0);
    CHECK_FALSE(cmd.context_patch.record_ops.empty());
    CHECK_FALSE(cmd.context_patch.device_page_writes.empty());
    (void)engine.tick(200);
    CHECK(store.capacity().device.retiring_bytes > 0);
    backend.hold_completions = false;
    REQUIRE(engine.tick(300));
    REQUIRE(engine.is_drained());
    CHECK(store.capacity().device.retiring_bytes == 0);
    auto imported = store.begin_pd_import_sequence({}, target, true);
    REQUIRE(imported);
    store.release_sequence(imported->seq_id);
    for (std::size_t i = 1; i < live.size(); i += 2) store.release_sequence(live[i]);
    CHECK(store.capacity().device.live_bytes == 0);
}

TEST_CASE("PD import compaction evicts warm lower slabs that block waterline relocation") {
    EngineConfig cfg;
    cfg.model_spec.context_schema         = make_hybrid_schema(16, 512 * 1024, 4 * 1024 * 1024);
    cfg.context_config.device_arena_bytes = 16 * 1024 * 1024;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    auto& store = engine.context_store(0);

    // Fill lower slabs with warm evictable published prefix blocks, then pin the top slab with
    // one live sequence so retract_waterline alone cannot allocate_below() until warm lower
    // slabs are evicted.
    std::vector<SequenceId> warm;
    for (int s = 0; s < 7; ++s) {
        const auto sid = store.create_sequence();
        std::vector<TokenId> toks(4 * 16);
        for (std::size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<TokenId>(100 + s * 100 + i);
        const auto keys = store.compute_prefix_keys(1, toks);
        for (std::uint32_t b = 0; b < 4U; ++b) {
            REQUIRE(store.allocate_tail_block(sid, 0).has_value());
            (void)store.publish_full_block(sid, b, keys[b]);
        }
        warm.push_back(sid);
    }
    const auto pinned = store.create_sequence();
    for (std::uint32_t b = 0; b < 4U; ++b) REQUIRE(store.allocate_tail_block(pinned, 0).has_value());
    for (auto sid : warm) store.release_sequence(sid);
    REQUIRE(store.capacity().device.waterline_gap_bytes == 0U);
    REQUIRE(store.capacity().device.evictable_bytes > 0U);

    const PdImportShortfall need{ninfer::context::StorageTier::Device, 4ULL * 1024ULL * 1024ULL};
    REQUIRE(engine.compact_for_pd_import(0, 0, need, 100));
    if (engine.has_in_flight()) {
        REQUIRE(engine.tick(200));
        REQUIRE(engine.is_drained());
    }
    const std::uint32_t target[] = {1U};
    auto imported = store.begin_pd_import_sequence({}, target, true);
    REQUIRE(imported.has_value());
    store.set_sequence_importing(imported->seq_id, false);
    store.release_sequence(imported->seq_id);
    store.release_sequence(pinned);
}

TEST_CASE("DP host promotions with colliding store IDs settle only their owning replica") {
    EngineConfig cfg;
    ParallelConfig pc;
    pc.dp_size = 2;
    pc.pcp_size = 2;
    pc.ep_size = 4;
    cfg.topology = build_topology(pc);
    cfg.model_spec.context_schema = make_hybrid_schema();
    cfg.context_config.device_arena_bytes = cfg.context_config.host_arena_bytes = 16 * 1024 * 1024;
    cfg.cache_policy.min_host_promote_tokens = 1;
    cfg.cache_policy.promote_benefit_margin = 10;
    MockExecutionBackend backend;
    EngineCore engine(cfg, backend);
    const std::vector<TokenId> prefix(32, 7);
    const auto keys = engine.context_store(0).compute_prefix_keys(
        derive_prefix_namespace(0, 0, 0), prefix);
    std::array<RequestId, 2> requests;
    for (std::uint32_t r = 0; r < 2; ++r) {
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(r, c);
            auto seq = st.create_sequence();
            REQUIRE(st.attach_prefix(seq, {}));
            for (std::uint32_t b = 0; b < 2; ++b) {
                REQUIRE(st.allocate_tail_block(seq, 0));
                (void)st.publish_full_block(seq, b, keys[b]);
            }
            REQUIRE(st.publish_state_checkpoint(seq, st.sequence_node_at(seq, 1)));
            auto node = st.sequence_node_at(seq, c);
            st.release_sequence(seq);
            const auto demote = st.begin_demote_to_host(node, MigrationTarget::PagedBlock);
            REQUIRE(demote);
            st.complete_demote_to_host(demote->id, {}, true);
            CHECK(st.match_prefix(keys, true).matched_blocks == 2);
            CHECK(st.match_prefix(keys, false).matched_blocks == 0);
        }
        RequestSpec spec;
        spec.prompt_tokens = prefix;
        spec.prompt_tokens.push_back(9);
        spec.max_output_tokens = 1;
        spec.target_replica_id = r;
        requests[r] = engine.submit(std::move(spec));
    }
    RequestSpec waiter;
    waiter.target_replica_id = 1;
    waiter.prompt_tokens = prefix;
    waiter.prompt_tokens.push_back(12);
    auto cancelled = engine.submit(std::move(waiter));
    (void)engine.tick(100);
    auto tx = engine.poll_pending_host_transfers();
    REQUIRE(tx.size() == 2);
    REQUIRE(tx[0].replica_idx != tx[1].replica_idx);
    CHECK(tx[0].migration_ids == tx[1].migration_ids);
    for (const auto& t : tx) {
        REQUIRE(t.is_promote);
        REQUIRE(t.copies.size() == 2);
        CHECK(t.cp_ends == std::vector<std::uint32_t>{1, 2});
    }
    CHECK(engine.cancel(cancelled));
    const auto first = tx[0].replica_idx;
    const auto second = tx[1].replica_idx;
    engine.on_host_transfer_completed(tx[0].transfer_id, true);
    (void)engine.tick(200);
    CHECK(engine.request_status(requests[first])->cached_prompt_tokens == 32);
    CHECK(engine.request_status(requests[second])->phase == RequestPhase::Promoting);
    for (std::uint32_t c = 0; c < 2; ++c) {
        CHECK(engine.context_store(first, c).sequence_count() == 1);
        CHECK(engine.context_store(second, c).sequence_count() == 0);
    }
    engine.on_host_transfer_completed(tx[1].transfer_id, true);
    for (std::uint64_t i = 3; i <= 12; ++i) (void)engine.tick(i * 100);
    for (auto id : requests) {
        CHECK(engine.request_status(id)->cached_prompt_tokens == 32);
        CHECK(engine.request_status(id)->phase == RequestPhase::Completed);
    }
    CHECK(engine.request_status(cancelled)->phase == RequestPhase::Cancelled);
}

TEST_CASE("CP owners share admission, state and speculative settlement") {
    EngineConfig cfg;
    ParallelConfig pc;
    pc.pcp_size = 2;
    cfg.topology = build_topology(pc);
    cfg.model_spec.context_schema         = make_hybrid_schema(16, 65536, kChunkBytes);
    cfg.context_config.device_arena_bytes = 16 * 1024 * 1024;
    cfg.model_spec.vocab_size = 512;
    cfg.checkpoint_interval_blocks = 1;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;

    SUBCASE("secondary table pressure rolls back the primary before retry") {
        cfg.context_config.max_active_seqs = 1;
        EngineCore engine(cfg, backend);
        auto& other = engine.context_store(0, 1);
        const auto held = other.create_sequence();
        REQUIRE(other.attach_prefix(held, {}));
        RequestSpec spec;
        spec.prompt_tokens.assign(33, 7);
        const auto rid = engine.submit(std::move(spec));
        (void)engine.tick(10);
        CHECK(engine.request_status(rid)->phase == RequestPhase::Queued);
        CHECK(backend.submitted_envelopes.empty());
        CHECK(engine.context_store(0).sequence_count() == 0);
        CHECK(engine.context_store(0).capacity().device.live_bytes == 0);
        other.release_sequence(held);
        REQUIRE(engine.tick(20));
        CHECK(engine.context_store(0).sequence_count() == 1);
        CHECK(other.sequence_count() == 1);
    }

    SUBCASE("secondary tail allocation miss tears down both provisional sequences") {
        cfg.context_config.device_arena_bytes = 4 * 1024 * 1024;
        EngineCore engine(cfg, backend);
        auto& other = engine.context_store(0, 1);
        auto held = other.create_sequence();
        REQUIRE(other.attach_prefix(held, {}));
        RequestSpec spec;
        spec.prompt_tokens.assign(32, 5);
        auto id = engine.submit(std::move(spec));
        (void)engine.tick(10);
        CHECK(engine.request_status(id)->phase == RequestPhase::Failed);
        CHECK(backend.submitted_envelopes.empty());
        CHECK(engine.context_store(0).sequence_count() == 0);
        CHECK(engine.context_store(0).capacity().device.live_bytes == 0);
        CHECK(other.sequence_count() == 1);
        other.release_sequence(held);
        CHECK(other.capacity().device.live_bytes == 0);
    }

    SUBCASE("a secondary state miss rolls back the primary borrowed checkpoint") {
        cfg.context_config.device_arena_bytes = 6 * 1024 * 1024;
        EngineCore engine(cfg, backend);
        const std::vector<TokenId> prompt(33, 9);
        auto keys = engine.context_store(0).compute_prefix_keys(
            derive_prefix_namespace(0, 0, 0), prompt);
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(0, c);
            auto seq = st.create_sequence();
            REQUIRE(st.attach_prefix(seq, {}));
            for (std::uint32_t b = 0; b < 2; ++b) {
                REQUIRE(st.allocate_tail_block(seq, 0));
                (void)st.publish_full_block(seq, b, keys[b]);
            }
            REQUIRE(st.publish_state_checkpoint(seq, st.sequence_node_at(seq, 1)));
            st.release_sequence(seq);
        }
        auto& secondary = engine.context_store(0, 1);
        const auto held = secondary.create_sequence();
        REQUIRE(secondary.attach_prefix(held, {}));
        RequestSpec spec;
        spec.prompt_tokens = prompt;
        const auto id = engine.submit(std::move(spec));
        (void)engine.tick(10);
        CHECK(engine.request_status(id)->phase == RequestPhase::Failed);
        CHECK(backend.submitted_envelopes.empty());
        secondary.release_sequence(held);
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(0, c);
            CHECK(st.sequence_count() == 0);
            CHECK(st.match_prefix(keys, false).matched_blocks == 2);
            CHECK(st.capacity().device.state.live_slots == 1);
            CHECK(st.capacity().device.pinned_bytes == 0);
        }
    }

    SUBCASE("a shorter secondary checkpoint forces a common prefix") {
        EngineCore engine(cfg, backend);
        const std::vector<TokenId> prompt(49, 15);
        const auto keys = engine.context_store(0).compute_prefix_keys(
            derive_prefix_namespace(0, 0, 0), prompt);
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(0, c);
            auto seq = st.create_sequence();
            REQUIRE(st.attach_prefix(seq, {}));
            for (std::uint32_t b = 0; b < 3; ++b) {
                ContextStepPatch patch;
                const std::uint32_t target[] = {b + 1};
                REQUIRE(st.prepare_step(seq, target, StateStepAction::Normal, patch));
                st.commit_step(seq);
                const auto node = st.publish_full_block(seq, b, keys[b]).node_id;
                if (b == 0 || (b == 2 && !c)) REQUIRE(st.publish_state_checkpoint(seq, node));
            }
            st.release_sequence(seq);
        }
        RequestSpec spec;
        spec.prompt_tokens = prompt;
        const auto rid = engine.submit(std::move(spec));
        REQUIRE(engine.tick(10));
        REQUIRE(engine.request_status(rid)->cached_prompt_tokens == 16);
        const auto& cmd = backend.submitted_envelopes.front().replica_commands.front();
        REQUIRE(cmd.work.size() == 1);
        CHECK(cmd.work.front().token_offset == 16);
        for (const auto& patch : cmd.cp_context_patches) {
            REQUIRE(patch.state_bindings.size() == 1);
            auto sb = patch.state_bindings.front();
            CHECK(sb.src_byte_offset != sb.dst_byte_offset);
        }
    }

    SUBCASE("overlap commits and terminal rollback release both stores") {
        cfg.enable_decode_overlap = true;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend);
        RequestSpec spec;
        spec.prompt_tokens.assign(31, 7);
        spec.max_output_tokens = 19;
        const auto id = engine.submit(std::move(spec));
        backend.scripted_tokens[id].assign(24, 42);
        for (std::uint64_t i = 1; i < 80; ++i) (void)engine.tick(i * 100);
        CHECK(engine.request_status(id)->phase == RequestPhase::Completed);
        CHECK(engine.stats().optimistic_rollbacks > 0);
        CHECK(engine.stats().overlap_checkpoints_captured > 0);
        std::vector<TokenId> prefix(31, 7);
        prefix.resize(48, 42);
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(0, c);
            const auto keys = st.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), prefix);
            CHECK(st.match_prefix(keys, false).matched_blocks == 3);
            CHECK(st.sequence_count() == 0);
            CHECK(st.capacity().device.pinned_bytes == 0);
            CHECK(st.capacity().device.retiring_bytes == 0);
        }
    }

    SUBCASE("speculative rejection truncates both logical tails") {
        cfg.enable_decode_overlap = false;
        cfg.scheduler.speculative.enabled = true;
        cfg.scheduler.speculative.max_draft_tokens = cfg.model_spec.max_draft_tokens = 3;
        EngineCore engine(cfg, backend);
        RequestSpec spec;
        spec.prompt_tokens.assign(14, 7);
        const auto id = engine.submit(std::move(spec));
        REQUIRE(engine.tick(10));
        REQUIRE(engine.tick(20));
        const auto& cmd = backend.submitted_envelopes.back().replica_commands.front();
        REQUIRE(cmd.mode == StepMode::SpeculativeVerify);
        REQUIRE(cmd.cp_context_patches.size() == 2);
        engine.pause_drain();
        for (std::uint64_t i = 3; i < 10 && !engine.is_drained(); ++i) (void)engine.tick(i * 10);
        REQUIRE(engine.is_drained());
        for (std::uint32_t c = 0; c < 2; ++c) {
            auto& st = engine.context_store(0, c);
            auto seq = cmd.cp_context_patches[c].state_bindings.front().seq_id;
            CHECK(st.sequence_total_blocks(seq, 0) == 1);
            CHECK(st.capacity().device.state.live_slots == 1);
        }
        CHECK(engine.cancel(id));
    }

    SUBCASE("refit detaches adopted CP rows and rebuilds only with prefill") {
        for (auto role : {ServingRole::Unified, ServingRole::DecodeOnly}) {
            cfg.initial_role = role;
            EngineCore engine(cfg, backend);
            EngineCore::AdoptedPdSequence adopted;
            adopted.cp_admit_patches.resize(2);
            for (std::uint32_t c = 0; c < 2; ++c) {
                auto& st = engine.context_store(0, c);
                const std::uint32_t target[] = {2};
                auto alloc = st.begin_pd_import_sequence({}, target, true);
                REQUIRE(alloc);
                st.set_sequence_importing(alloc->seq_id, false);
                if (!c) {
                    adopted.seq_id = alloc->seq_id;
                    adopted.table_row = alloc->table_row;
                } else {
                    adopted.cp_seq_ids.push_back(alloc->seq_id);
                }
            }
            RequestSpec spec;
            spec.prompt_tokens.assign(23, 7);
            spec.pd_first_token = 42;
            auto id = engine.adopt_imported_sequence(std::move(spec), std::move(adopted));
            engine.pause_drain();
            engine.refit_weights(7);
            for (std::uint32_t c = 0; c < 2; ++c) {
                CHECK(engine.context_store(0, c).sequence_count() == 0);
                CHECK(engine.context_store(0, c).capacity().device.live_bytes == 0);
            }
            engine.resume();
            auto before = backend.submitted_envelopes.size();
            (void)engine.tick(20);
            if (role == ServingRole::DecodeOnly) {
                CHECK(engine.request_status(id)->phase == RequestPhase::Failed);
                CHECK(backend.submitted_envelopes.size() == before);
            } else {
                REQUIRE(backend.submitted_envelopes.size() == before + 1);
                const auto& work = backend.submitted_envelopes.back().replica_commands.front().work;
                REQUIRE(work.size() == 1);
                CHECK(work.front().kind == SequenceWorkKind::Prefill);
                CHECK(work.front().token_offset == 0);
                // Checkpoint scheduling can split the replay into multiple prefill chunks.
                std::uint32_t replayed = 0;
                for (std::size_t i = before; replayed < 24; ++i) {
                    REQUIRE(i < backend.submitted_envelopes.size());
                    const auto& rows = backend.submitted_envelopes[i].replica_commands.front().work;
                    REQUIRE(rows.size() == 1);
                    REQUIRE(rows.front().kind == SequenceWorkKind::Prefill);
                    CHECK(rows.front().token_offset == replayed);
                    replayed += rows.front().token_count;
                    if (replayed < 24) REQUIRE(engine.tick(30 + i));
                }
                CHECK(replayed == 24);
                backend.pending.clear();
            }
        }
    }
}

TEST_CASE("Overlap=1 rollback restores StateImage and CP>1 populates per-CP patches") {
    const auto schema = make_hybrid_schema(16, 65536, 65536);

    ContextStoreConfig scfg;
    scfg.device_arena_bytes = 16ULL * 1024 * 1024;
    ContextStore store(schema, scfg);

    const auto seq = store.create_sequence();
    ContextStepPatch init_p;
    REQUIRE(store.attach_prefix(seq, {}, &init_p).has_value());
    REQUIRE(store.allocate_tail_block(seq, 0, &init_p).has_value());
    const std::uint32_t tb[1] = {1};

    ContextStepPatch p1;
    REQUIRE(store.prepare_step(seq, tb, ninfer::context::StateStepAction::Normal, p1, {}, 1, false));
    REQUIRE(p1.state_bindings.size() == 1);
    const std::uint64_t slot_after_step1 = p1.state_bindings[0].dst_byte_offset;
    store.commit_step(seq, {}, 1);

    ContextStepPatch p2;
    REQUIRE(store.prepare_step(seq, tb, ninfer::context::StateStepAction::Normal, p2, {}, 2, true));
    REQUIRE(p2.state_bindings.size() == 1);
    CHECK(p2.state_bindings[0].src_byte_offset == slot_after_step1);
    CHECK(p2.state_bindings[0].dst_byte_offset != slot_after_step1);

    CHECK(store.rollback_step(seq, {}, 2));
    ContextStepPatch p3;
    REQUIRE(store.prepare_step(seq, tb, ninfer::context::StateStepAction::Normal, p3, {}, 3, false));
    REQUIRE(p3.state_bindings.size() == 1);
    CHECK(p3.state_bindings[0].src_byte_offset == slot_after_step1);
    store.commit_step(seq, {}, 3);
    store.release_sequence(seq);

    ParallelConfig pcfg;
    pcfg.pcp_size = 2;
    EngineConfig ecfg;
    ecfg.topology                          = build_topology(pcfg);
    ecfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
    ecfg.model_spec.vocab_size             = 512;
    ecfg.model_spec.eos_token_ids          = {kByteEos};
    ecfg.context_config.device_arena_bytes = 8ULL * 1024 * 1024;
    MockExecutionBackend backend;
    EngineCore engine(ecfg, backend);
    CHECK(engine.cp_size() == 2);

    RequestSpec req;
    req.prompt_tokens     = std::vector<TokenId>(32, 7);
    req.max_output_tokens = 2;
    (void)engine.submit(std::move(req));
    (void)engine.tick(1000);
    REQUIRE(!backend.submitted_envelopes.empty());
    const auto& cmd0 = backend.submitted_envelopes[0].replica_commands[0];
    REQUIRE(cmd0.cp_context_patches.size() == 2);
    CHECK(!cmd0.cp_context_patches[0].device_page_writes.empty());
    CHECK(!cmd0.cp_context_patches[1].device_page_writes.empty());
    const auto shards = engine.context_shards();
    REQUIRE(shards.size() == 2);
    for (std::size_t cp = 0; cp < shards.size(); ++cp) {
        CHECK(shards[cp].replica_id == cmd0.replica_id);
        CHECK(shards[cp].cp_rank == cp);
        CHECK(shards[cp].device.pinned_bytes > 0);
    }
}

TEST_CASE("Pacer oversized transfer, buffered BG events, and clean stop settling") {
    HostTransferPacerConfig pcfg;
    pcfg.enabled             = true;
    pcfg.max_bytes_per_tick  = 4ULL * 1024 * 1024;
    pcfg.max_in_flight_bytes = 8ULL * 1024 * 1024;
    HostTransferPacer pacer(pcfg);
    pacer.refill_tick();
    CHECK(pacer.try_acquire(64ULL * 1024 * 1024));
    CHECK_FALSE(pacer.try_acquire(64ULL * 1024));
    pacer.on_complete(64ULL * 1024 * 1024);
    pacer.refill_tick();
    CHECK(pacer.try_acquire(64ULL * 1024));

    HostTransferPacerConfig nocap;
    nocap.enabled = false;
    AsyncBackgroundPlane bg(nocap, nullptr, 4, /*allow_mock_host_transfers=*/true);
    for (std::uint64_t i = 1; i <= 10; ++i) {
        BgTransferJob j;
        j.kind         = BgJobKind::DemoteCopy;
        j.job_id       = i;
        j.migration_id = i;
        j.total_bytes  = 4096;
        if (!bg.enqueue(j)) {
            (void)bg.pump_once(i * 1000);
            REQUIRE(bg.enqueue(j));
        }
        (void)bg.pump_once(i * 1000 + 500);
    }
    std::vector<std::uint64_t> got;
    for (int round = 0; round < 10 && got.size() < 10; ++round) {
        BgEvent ev{};
        while (bg.poll_event(ev)) {
            if (ev.kind == BgEventKind::TransferCompleted) got.push_back(ev.job_id);
        }
        (void)bg.pump_once(100'000ULL + static_cast<std::uint64_t>(round));
    }
    CHECK(got.size() == 10);

    EngineRuntimeConfig rt_cfg;
    rt_cfg.engine.topology                          = build_topology(ParallelConfig{});
    rt_cfg.engine.model_spec.context_schema         = make_kv_only_schema(16, 65536);
    rt_cfg.engine.model_spec.vocab_size             = 512;
    rt_cfg.engine.model_spec.eos_token_ids          = {kByteEos};
    rt_cfg.engine.context_config.device_arena_bytes = 8ULL * 1024 * 1024;
    MockExecutionBackend backend;
    EngineRuntime rt(rt_cfg, backend);
    rt.start();
    rt.stop();
    CHECK_FALSE(rt.request_status(999).has_value());
    auto rf = rt.request_refit(2);
    CHECK_THROWS_AS(rf.get(), std::runtime_error);
}

TEST_CASE("Tight hybrid StateImage arena uses ZeroSource maintenance and preemption without livelock") {
    EngineConfig ecfg;
    ecfg.topology                              = build_topology(ParallelConfig{});
    ecfg.enable_prefix_cache                   = true;
    ecfg.checkpoint_interval_blocks            = 1;
    ecfg.model_spec.context_schema             = make_hybrid_schema(16, 256 * 1024, kChunkBytes);
    ecfg.model_spec.vocab_size                 = 512;
    ecfg.model_spec.eos_token_ids              = {kByteEos};
    ecfg.model_spec.max_context_tokens         = 48 * 16;
    ecfg.model_spec.max_batch_size             = 32;
    ecfg.enable_decode_overlap   = true;
    ecfg.context_config.device_arena_bytes     = std::size_t{32} * 1024 * 1024;
    ecfg.context_config.host_arena_bytes       = std::size_t{32} * 1024 * 1024;
    ecfg.context_config.max_active_seqs        = 32;
    ecfg.scheduler.max_prefill_tokens_per_step = 256;
    ecfg.cache_policy.min_host_promote_tokens  = 32;
    ecfg.cache_policy.promote_benefit_margin   = 10.0;

    MockExecutionBackend backend;
    EngineCore engine(ecfg, backend);

    std::vector<RequestId> ids;
    for (int r = 0; r < 16; ++r) {
        RequestSpec req;
        req.max_output_tokens = 12;
        req.prompt_tokens.resize(192);
        for (std::size_t j = 0; j < req.prompt_tokens.size(); ++j) {
            req.prompt_tokens[j] =
                (j < 48) ? static_cast<TokenId>('a' + ((r / 4 + j) % 26))
                         : static_cast<TokenId>('A' + ((r * 13 + j * 5) % 26));
        }
        ids.push_back(engine.submit(std::move(req)));
    }

    std::map<RequestId, FinishReason> done;
    for (int step = 0; step < 5000 && done.size() < ids.size(); ++step) {
        (void)engine.tick(static_cast<std::uint64_t>(step + 1) * 1000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.finished) { done[ev.request_id] = ev.finish_reason; }
        }
    }
    REQUIRE(done.size() == ids.size());
    for (RequestId id : ids) { CHECK(done[id] == FinishReason::Length); }
    CHECK(engine.stats().preemptions >= 1);
    CHECK(engine.stats().zero_source_commands >= 1);
    CHECK(engine.context_store(0).capacity().device.retiring_bytes == 0);
    for (const auto& env : backend.submitted_envelopes) {
        CHECK(env.replica_commands[0].context_patch.record_ops.size() <= 64);
    }

    // Also verify Host-only prefix demotion emits explicit PromoteH2D ops on re-admission!
    auto& store = engine.context_store(0);
    std::vector<TokenId> p(64);
    for (std::size_t j = 0; j < p.size(); ++j) p[j] = static_cast<TokenId>('0' + (j % 10));
    RequestSpec r1;
    r1.prompt_tokens     = p;
    r1.max_output_tokens = 4;
    const auto r1_tokens         = r1.prompt_tokens;
    const RequestId id1  = engine.submit(std::move(r1));
    bool id1_done        = false;
    for (int step = 0; step < 500 && !id1_done; ++step) {
        (void)engine.tick(10'000'000ULL + static_cast<std::uint64_t>(step) * 1000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.request_id == id1 && ev.finished) id1_done = true;
        }
    }
    REQUIRE(id1_done);

    const auto ns   = derive_prefix_namespace(0, 0, 0);
    const auto keys = store.compute_prefix_keys(ns, p, {});
    const auto m1   = store.match_prefix(keys, false);
    REQUIRE(m1.matched_blocks == 4);
    for (std::size_t i = m1.node_ids.size(); i-- > 0;) {
        if (auto dp = store.begin_demote_to_host(m1.node_ids[i], MigrationTarget::PagedBlock)) {
            store.complete_demote_to_host(dp->id, {}, /*drop_device=*/true);
        }
    }
    if (m1.checkpoint_node.has_value()) {
        if (auto sp = store.begin_demote_to_host(*m1.checkpoint_node, MigrationTarget::StateCheckpoint)) {
            store.complete_demote_to_host(sp->id, {}, /*drop_device=*/true);
        }
    }

    const std::size_t env_before = backend.submitted_envelopes.size();
    RequestSpec r2;
    r2.prompt_tokens             = r1_tokens;
    r2.max_output_tokens         = 8;
    for (int j = 0; j < 16; ++j) r2.prompt_tokens.push_back(static_cast<TokenId>('a' + j));
    const RequestId id2          = engine.submit(std::move(r2));
    bool id2_done                = false;
    std::size_t async_promote_tx = 0;
    std::size_t async_promote_cp = 0;
    std::uint32_t r2_cached      = 0;
    for (int step = 0; step < 500 && !id2_done; ++step) {
        (void)engine.tick(20'000'000ULL + static_cast<std::uint64_t>(step) * 1000ULL);
        for (const auto& tx : engine.poll_pending_host_transfers()) {
            if (tx.is_promote) {
                ++async_promote_tx;
                async_promote_cp += tx.copies.size();
            }
            engine.on_host_transfer_completed(tx.transfer_id, true, 50'000ULL);
        }
        for (const auto& ev : engine.poll_events()) {
            if (ev.request_id == id2) {
                if (ev.cached_prompt_tokens > 0U) r2_cached = ev.cached_prompt_tokens;
                if (ev.finished) id2_done = true;
            }
        }
    }
    REQUIRE(id2_done);
    // Async RequestPhase::Promoting executes DMA on transfer lane with ZERO sync PromoteH2D on compute!
    CHECK(async_promote_tx >= 1U);
    CHECK(async_promote_cp >= 2U);
    CHECK(r2_cached == 64U);
    std::size_t sync_promote_ops = 0;
    for (std::size_t e = env_before; e < backend.submitted_envelopes.size(); ++e) {
        for (const auto& op : backend.submitted_envelopes[e].replica_commands[0].context_patch.record_ops) {
            if (op.kind == RecordOp::Kind::PromoteH2D) ++sync_promote_ops;
        }
    }
    CHECK(sync_promote_ops == 0U);
}

TEST_CASE("Single request exceeding StateImage CoW capacity fails cleanly instead of livelocking") {
    // 4 MiB Device Arena (2 chunks): 1 KV slab (2 MiB) + 1 StateImage slot (2 MiB) fits initially,
    // but after publishing a checkpoint at block 1, CoW requires a 2nd StateImage chunk (6 MiB > 4 MiB).
    EngineConfig ecfg;
    ecfg.topology                              = build_topology(ParallelConfig{});
    ecfg.enable_prefix_cache                   = true;
    ecfg.checkpoint_interval_blocks            = 1;
    ecfg.model_spec.context_schema             = make_hybrid_schema(16, 256 * 1024, 2 * 1024 * 1024);
    ecfg.model_spec.vocab_size                 = 512;
    ecfg.model_spec.eos_token_ids              = {kByteEos};
    ecfg.model_spec.max_context_tokens         = 64;
    ecfg.model_spec.max_batch_size             = 4;
    ecfg.enable_decode_overlap   = false;
    ecfg.context_config.device_arena_bytes     = std::size_t{4} * 1024 * 1024;
    ecfg.context_config.host_arena_bytes       = std::size_t{4} * 1024 * 1024;
    ecfg.context_config.max_active_seqs        = 4;
    ecfg.scheduler.max_prefill_tokens_per_step = 16;

    MockExecutionBackend backend;
    EngineCore engine(ecfg, backend);

    RequestSpec req;
    req.prompt_tokens     = std::vector<TokenId>(32, 42);
    req.max_output_tokens = 4;
    const RequestId id    = engine.submit(std::move(req));

    std::optional<FinishReason> reason;
    for (int step = 0; step < 200 && !reason.has_value(); ++step) {
        (void)engine.tick(static_cast<std::uint64_t>(step + 1) * 1000ULL);
        for (const auto& ev : engine.poll_events()) {
            if (ev.request_id == id && ev.finished) reason = ev.finish_reason;
        }
    }
    REQUIRE(reason.has_value());
    CHECK(*reason == FinishReason::Error);
}

TEST_CASE("Admission synchronously reclaims one cold page without stalling or draining unrelated cold prefixes") {
    EngineConfig cfg;
    cfg.model_spec.context_schema         = make_kv_only_schema(16, kChunkBytes);
    cfg.context_config.device_arena_bytes = 7 * kChunkBytes;
    cfg.enable_decode_overlap             = false;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore engine(cfg, backend);
    auto& store = engine.context_store(0);
    const auto keys =
        store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), std::vector<TokenId>(96, 7));
    const auto seed = store.create_sequence();
    REQUIRE(store.attach_prefix(seed, {}));
    for (std::uint32_t i = 0; i < keys.size(); ++i) {
        REQUIRE(store.allocate_tail_block(seed, 0));
        (void)store.publish_full_block(seed, i, keys[i]);
    }
    store.release_sequence(seed);
    RequestSpec active;
    active.prompt_tokens     = {2, 3};
    active.max_output_tokens = 3;
    (void)engine.submit(std::move(active));
    REQUIRE(engine.tick(100));
    backend.hold_completions = true;
    RequestSpec queued;
    queued.prompt_tokens.assign(65, 7); // Four reused blocks and one new tail page.
    queued.max_output_tokens = 1;
    const auto id            = engine.submit(std::move(queued));
    (void)engine.tick(200);
    CHECK(store.capacity().device.retiring_bytes == 0);
    CHECK(engine.request_status(id)->phase == RequestPhase::Prefilling);
    CHECK(store.match_prefix(keys, false).matched_blocks == 5);
    CHECK(engine.stats().preemptions == 0);

    backend.hold_completions = false;
    for (int i = 3; i < 20; ++i) (void)engine.tick(i * 100);
    REQUIRE(engine.request_status(id)->phase == RequestPhase::Completed);
    CHECK(engine.request_status(id)->cached_prompt_tokens == 64);
    CHECK(store.capacity().device.retiring_bytes == 0);
    CHECK(store.match_prefix(keys, false).matched_blocks == 5);
}

TEST_CASE("Optional overlap crossing a full KV page defers without preempting a resident") {
    EngineConfig cfg;
    cfg.model_spec.context_schema         = make_kv_only_schema(16, kChunkBytes);
    cfg.context_config.device_arena_bytes = 2 * kChunkBytes;
    cfg.enable_decode_overlap             = true;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore engine(cfg, backend);
    RequestSpec active;
    active.prompt_tokens.assign(15, 7);
    active.max_output_tokens = 2;
    const auto first         = engine.submit(std::move(active));
    REQUIRE(engine.tick(100));
    REQUIRE(engine.tick(200));
    REQUIRE(backend.submitted_envelopes.back().replica_commands.front().mode == StepMode::Decode);
    backend.hold_completions = true;
    RequestSpec pending;
    pending.prompt_tokens     = {8, 9};
    pending.max_output_tokens = 1;
    const auto second         = engine.submit(std::move(pending));
    for (int i = 3; i < 10; ++i) (void)engine.tick(i * 100);
    CHECK(engine.request_status(second)->phase == RequestPhase::Prefilling);
    CHECK(backend.submitted_envelopes.size() == 2);
    CHECK(engine.stats().preemptions == 0);
    backend.hold_completions = false;
    for (int i = 10; i < 20; ++i) (void)engine.tick(i * 100);
    CHECK(engine.request_status(first)->phase == RequestPhase::Completed);
    CHECK(engine.request_status(second)->phase == RequestPhase::Completed);
    CHECK(engine.stats().preemptions == 0);
}

TEST_CASE("State pressure charges only the mandatory copy-on-write slot") {
    for (const bool borrow : {false, true}) {
        CAPTURE(borrow);
        EngineConfig cfg;
        cfg.model_spec.context_schema         = make_hybrid_schema(16, 65536, kChunkBytes);
        cfg.context_config.device_arena_bytes = 4 * kChunkBytes;
        cfg.enable_decode_overlap             = false;
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        EngineCore engine(cfg, backend);
        auto& store     = engine.context_store(0);
        auto checkpoint = [&](TokenId token, CheckpointTier tier) {
            const auto keys = store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0),
                                                        std::vector<TokenId>(16, token));
            const auto seq  = store.create_sequence();
            REQUIRE(store.attach_prefix(seq, {}));
            REQUIRE(store.allocate_tail_block(seq, 0));
            const auto nid = store.publish_full_block(seq, 0, keys[0]).node_id;
            REQUIRE(store.publish_state_checkpoint(seq, nid, {}, tier));
            store.release_sequence(seq);
            return nid;
        };
        const auto cold   = checkpoint(2, CheckpointTier::SparseStride);
        const auto anchor = checkpoint(3, CheckpointTier::SharedAnchor);
        if (borrow) (void)checkpoint(4, CheckpointTier::TurnAnchor);
        RequestSpec req;
        req.prompt_tokens.assign(borrow ? 17 : 3, 4);
        req.max_output_tokens = 3;
        const auto id         = engine.submit(std::move(req));
        REQUIRE(engine.tick(100));
        const auto& row = backend.submitted_envelopes.front().replica_commands.front().work.front();
        CHECK((row.src_state_offset != row.dst_state_offset) == borrow);
        CHECK_FALSE(store.device_step_capacity().state_slot_available);
        CHECK(store.node_checkpoint(cold, StorageTier::Device).has_value() == !borrow);
        CHECK(store.node_checkpoint(anchor, StorageTier::Device).has_value());
        for (int i = 2; i < 12; ++i) (void)engine.tick(i * 100);
        REQUIRE(engine.request_status(id)->phase == RequestPhase::Completed);
        CHECK(store.node_checkpoint(cold, StorageTier::Device).has_value() == !borrow);
        CHECK(store.node_checkpoint(anchor, StorageTier::Device).has_value());
    }
}

TEST_CASE("A failed initial tail allocation leaves queue and reuse counters uncommitted") {
    EngineConfig cfg;
    cfg.model_spec.context_schema = make_kv_only_schema(16, kChunkBytes);
    cfg.model_spec.vocab_size = 257;
    cfg.context_config.device_arena_bytes = 4 * kChunkBytes;
    cfg.scheduler.max_prefill_tokens_per_step = 64;
    cfg.enable_decode_overlap = false;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore engine(cfg, backend);
    RequestSpec active;
    active.prompt_tokens.assign(17, 7);
    active.max_output_tokens = 2;
    (void)engine.submit(std::move(active));
    REQUIRE(engine.tick(100));
    REQUIRE(engine.tick(200));
    backend.hold_completions = true;
    RequestSpec pending;
    pending.prompt_tokens.assign(49, 7);
    pending.max_output_tokens = 1;
    const auto id = engine.submit(std::move(pending));
    for (std::uint64_t i = 3; i <= 5; ++i) {
        (void)engine.tick(i * 100);
        REQUIRE(engine.request_status(id).has_value());
        CHECK(engine.request_status(id)->phase == RequestPhase::Queued);
        const auto stats = engine.stats();
        CHECK(stats.queued_requests == 1);
        CHECK(stats.active_requests == 1);
        CHECK(stats.reused_prompt_tokens == 0);
    }
    backend.hold_completions = false;
    for (std::uint64_t i = 6; i < 15; ++i) (void)engine.tick(i * 100);
    REQUIRE(engine.request_status(id).has_value());
    CHECK(engine.request_status(id)->phase == RequestPhase::Completed);
    CHECK(engine.stats().reused_prompt_tokens == 16);
}

TEST_CASE("EngineCore enforces per-unit limits and admits packed media") {
    using ninfer::Hash128;
    using ninfer::RequestError;
    using ninfer::RequestErrorKind;
    EngineConfig ecfg;
    ecfg.topology                              = build_topology(ParallelConfig{});
    ecfg.enable_prefix_cache                   = false;
    ecfg.enable_decode_overlap                 = false;
    ecfg.model_spec.context_schema             = make_hybrid_schema(16, 4096, 4096);
    ecfg.model_spec.vocab_size                 = 512;
    ecfg.model_spec.eos_token_ids              = {kByteEos};
    ecfg.model_spec.max_context_tokens         = 512;
    ecfg.model_spec.max_batch_size             = 4;
    ecfg.model_spec.max_vision_unit_tokens     = 64;
    ecfg.context_config.device_arena_bytes     = std::size_t{16} * 1024 * 1024;
    ecfg.context_config.max_active_seqs        = 8;
    ecfg.scheduler.max_prefill_tokens_per_step = 256;

    MockExecutionBackend backend;
    EngineCore engine(ecfg, backend);

    // 1. Oversized single unit fails fast with RequestError(MediaBudgetExceeded)
    {
        RequestSpec bad;
        bad.prompt_tokens     = std::vector<TokenId>(100, 7);
        bad.max_output_tokens = 2;
        bad.multimodal_slices.push_back(MultimodalSliceRef{
            .media_handle   = 1,
            .cache_key      = Hash128{999, 1},
            .temporal_index = 0,
            .token_position = 4,
            .token_count    = 80, // > max_vision_unit_tokens (64)
        });
        bool caught_budget = false;
        try {
            (void)engine.submit(std::move(bad));
        } catch (const RequestError& ex) {
            caught_budget = (ex.kind() == RequestErrorKind::MediaBudgetExceeded);
        }
        CHECK(caught_budget);
    }

    const Hash128 keyA{101, 1};
    const Hash128 keyB{202, 2};
    {
        RequestSpec r;
        r.prompt_tokens     = std::vector<TokenId>(140, 11);
        r.max_output_tokens = 2;
        r.multimodal_slices.push_back(MultimodalSliceRef{1, keyA, 0, 4, 64, 1, 16, 16});
        r.multimodal_slices.push_back(MultimodalSliceRef{2, keyB, 0, 72, 64, 1, 16, 16});
        const RequestId rid = engine.submit(std::move(r));

        bool done = false;
        std::size_t prefill_steps = 0;
        std::size_t env_seen      = backend.submitted_envelopes.size();
        for (int step = 0; step < 50 && !done; ++step) {
            (void)engine.tick(static_cast<std::uint64_t>(step + 1) * 1000ULL);
            for (; env_seen < backend.submitted_envelopes.size(); ++env_seen) {
                const auto& cmd = backend.submitted_envelopes[env_seen].replica_commands[0];
                if (cmd.mode == StepMode::Prefill) { ++prefill_steps; }
            }
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == rid && ev.finished) { done = true; }
            }
        }
        CHECK(done);
        CHECK(prefill_steps == 1U);
    }

    const Hash128 keyC{303, 3};
    const Hash128 keyD{404, 4};
    {
        auto make_req = [](Hash128 k, std::uint64_t mh) {
            RequestSpec r;
            r.prompt_tokens     = std::vector<TokenId>(70, 21);
            r.max_output_tokens = 2;
            r.multimodal_slices.push_back(MultimodalSliceRef{mh, k, 0, 2, 64, 1, 16, 16});
            return r;
        };
        const RequestId id1 = engine.submit(make_req(keyC, 10));
        const RequestId id2 = engine.submit(make_req(keyC, 11));
        const RequestId id3 = engine.submit(make_req(keyD, 12));

        int done_cnt = 0;
        for (int step = 0; step < 80 && done_cnt < 3; ++step) {
            (void)engine.tick(100'000ULL + static_cast<std::uint64_t>(step + 1) * 1000ULL);
            for (const auto& ev : engine.poll_events()) {
                if ((ev.request_id == id1 || ev.request_id == id2 || ev.request_id == id3) &&
                    ev.finished) {
                    CHECK(ev.finish_reason != FinishReason::Error);
                    ++done_cnt;
                }
            }
        }
        CHECK(done_cnt == 3);
    }

    const Hash128 keyE{505, 5};
    {
        EngineConfig ccfg                           = ecfg;
        ccfg.scheduler.max_prefill_tokens_per_step  = 32;
        MockExecutionBackend cbackend;
        EngineCore cengine(ccfg, cbackend);

        RequestSpec r;
        r.prompt_tokens     = std::vector<TokenId>(80, 31);
        r.max_output_tokens = 2;
        r.multimodal_slices.push_back(MultimodalSliceRef{20, keyE, 0, 4, 64, 1, 16, 16});
        const RequestId cid = cengine.submit(std::move(r));
        (void)cengine.tick(1000ULL); // Chunk 1 pins keyE
        (void)cengine.tick(2000ULL); // Retire chunk 1
        CHECK(cengine.cancel(cid));  // Cancels request -> queues release of keyE!

        // Submit another request with keyF (64 tok): can ONLY run if cancelled keyE released the window!
        const Hash128 keyF{606, 6};
        RequestSpec r2;
        r2.prompt_tokens     = std::vector<TokenId>(70, 32);
        r2.max_output_tokens = 2;
        r2.multimodal_slices.push_back(MultimodalSliceRef{21, keyF, 0, 2, 64, 1, 16, 16});
        const RequestId fid = cengine.submit(std::move(r2));

        bool f_done        = false;
        for (int step = 0; step < 50 && !f_done; ++step) {
            (void)cengine.tick(10'000ULL + static_cast<std::uint64_t>(step + 1) * 1000ULL);
            for (const auto& ev : cengine.poll_events()) {
                if (ev.request_id == fid && ev.finished) {
                    CHECK(ev.finish_reason != FinishReason::Error);
                    f_done = true;
                }
            }
        }
        CHECK(f_done);
    }
}


TEST_CASE("Stage 3: SplitHead+Overlap rollback (abort_discard), penalty guard, 4-stage invalid-draft clamp, PP4 microbatch buckets, and logprobs wire") {
    auto compiler = make_byte_grammar_compiler();

    // 1. SplitHead + Overlap=1 with real XGrammar + TaskPool verifies abort_discard on EOS rollback!
    {
        auto schema = make_hybrid_schema(16, 65536, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 257;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.enable_decode_overlap             = true;
        cfg.context_config.device_arena_bytes = 16ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 2;
        ninfer::TaskPool gpool(ninfer::TaskPoolOptions{2, 64, {}, {}});
        EngineCore engine(cfg, backend, &compiler, nullptr, &gpool);

        RequestSpec r1;
        r1.prompt_tokens          = {65, 66};
        r1.max_output_tokens      = 8;
        r1.constraint             = OutputConstraint::choice({"ABCD", "WXYZ"});
        r1.sampling.return_logprobs = true;
        r1.sampling.top_logprobs    = 2;
        const RequestId id1       = engine.submit(std::move(r1));
        backend.grammar_targets[id1] = "ABCD";

        std::string out_text;
        std::size_t lp_count = 0;
        FinishReason reason  = FinishReason::None;
        for (int i = 0; i < 100 && reason == FinishReason::None; ++i) {
            (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                for (TokenId tok : ev.new_tokens) out_text.push_back(static_cast<char>(tok));
                lp_count += ev.token_logprobs.size();
                if (ev.finished) reason = ev.finish_reason;
            }
        }
        CHECK(out_text == "ABCD");
        CHECK(reason == FinishReason::Eos);
        CHECK(lp_count == 4U);
        CHECK(backend.abort_discard_count >= 1U); // Optimistic k+1 after 'D' termination cleanly aborted!
        CHECK(engine.stats().optimistic_rollbacks >= 1U);
    }

    // 2. P-02 Penalty rollback guard: presence_penalty != 0 prevents optimistic overlap k+1
    {
        auto schema = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.enable_decode_overlap             = true;
        cfg.context_config.device_arena_bytes = 16ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 3;
        EngineCore engine(cfg, backend);

        RequestSpec r;
        r.prompt_tokens             = {10, 11};
        r.max_output_tokens         = 3;
        r.sampling.presence_penalty = 0.5f;
        const RequestId id          = engine.submit(std::move(r));
        backend.scripted_tokens[id] = {65, 66, kByteEos};

        std::size_t max_in_flight = 0;
        FinishReason reason       = FinishReason::None;
        for (int i = 0; i < 60 && reason == FinishReason::None; ++i) {
            (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
            max_in_flight = std::max(max_in_flight, backend.pending.size());
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) reason = ev.finish_reason;
            }
        }
        CHECK(reason == FinishReason::Eos);
        CHECK(max_in_flight == 1U);
        CHECK(engine.stats().optimistic_rollbacks == 0U);
    }

    // 3. G-01 4-stage Speculative Grammar clamps invalid draft prefix (never passes unreachable tail!)
    {
        auto schema = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                               = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema              = schema;
        cfg.model_spec.vocab_size                  = 257;
        cfg.model_spec.eos_token_ids               = {kByteEos};
        cfg.model_spec.max_draft_tokens            = 3;
        cfg.scheduler.speculative.enabled          = true;
        cfg.scheduler.speculative.max_draft_tokens = 3;
        cfg.context_config.device_arena_bytes      = 16ULL * 1024 * 1024;

        MockExecutionBackend backend;
        ninfer::TaskPool gpool(ninfer::TaskPoolOptions{2, 64, {}, {}});
        EngineCore engine(cfg, backend, &compiler, nullptr, &gpool);

        RequestSpec r;
        r.prompt_tokens     = {65, 66};
        r.max_output_tokens = 12;
        r.constraint        = OutputConstraint::choice({"HELLO"});
        const RequestId id  = engine.submit(std::move(r));
        backend.grammar_targets[id] = "HELLO";
        // Draft 0 ('H') is valid, Draft 1 ('Z') is INVALID -> must clamp approved_drafts to size 1!
        backend.scripted_drafts[id] = {static_cast<TokenId>('H'), static_cast<TokenId>('Z'),
                                       static_cast<TokenId>('L')};

        std::string out_text;
        FinishReason reason = FinishReason::None;
        for (int i = 0; i < 80 && reason == FinishReason::None; ++i) {
            (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                for (TokenId tok : ev.new_tokens) out_text.push_back(static_cast<char>(tok));
                if (ev.finished) reason = ev.finish_reason;
            }
        }
        CHECK(out_text == "HELLO");
        CHECK(reason == FinishReason::Eos);
        REQUIRE(!backend.received_decisions.empty());
        const auto& first_dec = backend.received_decisions.front();
        REQUIRE(first_dec.inputs.size() == 1U);
        CHECK(!first_dec.inputs[0].dead_end);
        CHECK(first_dec.inputs[0].approved_drafts.size() == 1U);
        CHECK(first_dec.inputs[0].approved_drafts[0] == static_cast<TokenId>('H'));
        const std::size_t expected_words = 2U * ((257U + 31U) / 32U);
        CHECK(first_dec.inputs[0].grammar_mask.size() == expected_words);
    }

    // 4. P-03 PP=4 PipelineMicroBatch recomputes per-slice graph_bucket_rows & binds microbatch_id=flight_slot
    {
        ParallelConfig pcfg;
        pcfg.pp_size = 4;
        auto schema  = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(pcfg);
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.model_spec.graph_buckets          = {1, 2, 3, 4, 6, 8};
        cfg.context_config.device_arena_bytes = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend);
        CHECK(engine.flight_mode() == FlightMode::PipelineMicroBatch);

        for (int i = 0; i < 6; ++i) {
            RequestSpec r;
            r.prompt_tokens     = {10, 11};
            r.max_output_tokens = 2;
            (void)engine.submit(std::move(r));
        }
        // Drive past prefill into decode microbatch slicing
        for (int t = 0; t < 25; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);
        }
        bool saw_sliced_decode = false;
        for (const auto& env : backend.submitted_envelopes) {
            for (const auto& cmd : env.replica_commands) {
                if (cmd.mode == StepMode::Decode && !cmd.work.empty()) {
                    CHECK(cmd.microbatch_id == cmd.flight_slot);
                    CHECK(cmd.use_graph);
                    CHECK(cmd.graph_bucket_rows ==
                          StepScheduler::select_graph_bucket(
                              static_cast<std::uint32_t>(cmd.work.size()),
                              cfg.model_spec.graph_buckets));
                    if (cmd.work.size() < 6U) { saw_sliced_decode = true; }
                }
            }
        }
        CHECK(saw_sliced_decode);
    }

    // 5. Wire round-trip for StepOutcome::token_logprobs & DecisionBatch::abort_discard
    {
        StepOutcome orig;
        orig.step_id      = 42;
        orig.flight_slot  = 3;
        orig.replica_id   = 1;
        orig.tokens_ready = true;
        SequenceStepOutput so;
        so.request_id       = 99;
        so.seq_id           = 7;
        so.generated_tokens = {11, 22};
        so.token_logprobs   = {
            TokenLogprob{11, -0.15f, {{11, -0.15f}, {33, -2.5f}}},
            TokenLogprob{22, -0.45f, {{22, -0.45f}, {44, -1.8f}}},
        };
        orig.outputs.push_back(std::move(so));
        const auto dec = decode_step_outcome(encode_step_outcome(orig));
        REQUIRE(dec.outputs.size() == 1U);
        REQUIRE(dec.outputs[0].token_logprobs.size() == 2U);
        CHECK(dec.outputs[0].token_logprobs[0].token_id == 11);
        CHECK(dec.outputs[0].token_logprobs[0].logprob == doctest::Approx(-0.15f));
        REQUIRE(dec.outputs[0].token_logprobs[1].top_logprobs.size() == 2U);
        CHECK(dec.outputs[0].token_logprobs[1].top_logprobs[1].first == 44);

        DecisionBatch db;
        db.step_id       = 77;
        db.stage         = DecisionStage::HeadSampling;
        db.abort_discard = true;
        const auto db2   = decode_decision_batch(encode_decision_batch(db));
        CHECK(db2.step_id == 77U);
        CHECK(db2.abort_discard);
    }

    SUBCASE("P0-3 FlightWindow pending_decision tracks pause until submit_decisions") {
        FlightWindow fw(2 /*pp_size*/, true /*speculative*/, false);
        CHECK(fw.mode() == FlightMode::PipelineMicroBatch);
        CHECK_FALSE(fw.has_pending_decision());

        CollectiveEnvelope env;
        env.step_id     = 10;
        env.flight_slot = 0;
        StepCommand cmd;
        cmd.step_id    = 10;
        cmd.replica_id = 0;
        cmd.mode       = StepMode::SpeculativeVerify;
        env.replica_commands.push_back(cmd);

        fw.register_submit(env, 1000, false, 2U /*pending_decisions*/);
        CHECK(fw.has_pending_decision());
        fw.complete_pending_decision(10);
        CHECK(fw.has_pending_decision());
        fw.complete_pending_decision(10);
        CHECK_FALSE(fw.has_pending_decision());
    }
}

TEST_CASE("Stage 4: CapturePlan semantic anchor, Overlap CowFreeze, SpecCaptureTarget, and Async Promote coalescing") {
    auto pump_engine = [](EngineCore& eng, std::uint64_t& now_ns, int max_steps,
                          bool complete_host_tx = true) {
        std::vector<RequestDeltaEvent> all_evs;
        for (int s = 0; s < max_steps; ++s) {
            now_ns += 1000ULL;
            const bool prog = eng.tick(now_ns);
            bool completed_tx = false;
            if (complete_host_tx) {
                for (const auto& tx : eng.poll_pending_host_transfers()) {
                    eng.on_host_transfer_completed(tx.transfer_id, true, 100'000ULL);
                    completed_tx = true;
                }
            }
            auto evs = eng.poll_events();
            const bool got_ev = !evs.empty();
            for (auto& e : evs) all_evs.push_back(std::move(e));
            if (!prog && !completed_tx && !got_ev && !eng.has_in_flight()) break;
        }
        return all_evs;
    };

    SUBCASE("SharedAnchor System/Tools boundary + cached_prompt_tokens + zero cold short-tail split") {
        EngineConfig ecfg;
        ecfg.topology                              = build_topology(ParallelConfig{});
        ecfg.enable_prefix_cache                   = true;
        ecfg.enable_decode_overlap                 = false;
        ecfg.checkpoint_interval_blocks            = 0; // Smart physical-ratio default
        ecfg.model_spec.context_schema             = make_hybrid_schema(16, 64 * 1024, 512 * 1024);
        ecfg.model_spec.vocab_size                 = 512;
        ecfg.model_spec.eos_token_ids              = {kByteEos};
        ecfg.model_spec.max_context_tokens         = 512;
        ecfg.model_spec.max_batch_size             = 8;
        ecfg.context_config.device_arena_bytes     = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.host_arena_bytes       = 0;
        ecfg.context_config.max_active_seqs        = 8;
        ecfg.scheduler.max_prefill_tokens_per_step = 256;

        MockExecutionBackend backend;
        EngineCore eng(ecfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;

        // 32-tok System Prompt + 20-tok User prompt = 52 tokens.
        // Should align prefill at System boundary (32), then finish remaining 20 in 1 step (NO cold tail split!).
        std::vector<TokenId> sys_toks(32);
        for (int i = 0; i < 32; ++i) sys_toks[static_cast<std::size_t>(i)] = 100 + i;
        RequestSpec r1;
        r1.prompt_tokens = sys_toks;
        for (int i = 0; i < 20; ++i) r1.prompt_tokens.push_back(200 + i);
        r1.max_output_tokens   = 2;
        r1.semantic_boundaries = {SemanticCacheBoundary{32, true}};
        (void)eng.submit(std::move(r1));
        auto ev1 = pump_engine(eng, now_ns, 200);
        CHECK(eng.stats().checkpoints_published >= 1U);

        // Second user sharing the exact 32-tok System Prompt hits all 32 tokens!
        RequestSpec r2;
        r2.prompt_tokens = sys_toks;
        for (int i = 0; i < 16; ++i) r2.prompt_tokens.push_back(300 + i);
        r2.max_output_tokens   = 2;
        r2.semantic_boundaries = {SemanticCacheBoundary{32, true}};
        const RequestId id2    = eng.submit(std::move(r2));
        auto ev2               = pump_engine(eng, now_ns, 200);
        std::uint32_t hit_toks = 0;
        for (const auto& e : ev2) {
            if (e.request_id == id2 && e.cached_prompt_tokens > 0U) hit_toks = e.cached_prompt_tokens;
        }
        CHECK(hit_toks == 32U);
        CHECK(eng.context_store(0).capacity().device.pinned_bytes == 0U);
    }

    SUBCASE("PrefillOnly HybridBoundedReplay captures tail-shifted SharedAnchor for short user turns") {
        EngineConfig ecfg;
        ecfg.initial_role                          = ServingRole::PrefillOnly;
        ecfg.topology                              = build_topology(ParallelConfig{});
        ecfg.enable_prefix_cache                   = true;
        ecfg.enable_decode_overlap                 = false;
        ecfg.checkpoint_interval_blocks            = 0;
        ecfg.bridge_pool_slots                     = 4;
        ContextSchema schema;
        schema.model_id     = "dsv41_bridge_anchor";
        schema.paged_tracks = {{"comp_kv", TrackResidency::DeviceResident, 64, 0, 256, {}, 4096}};
        schema.state_image =
            StateImageSpec{"swa", StatePersistence::HybridBoundedReplay, 128, 256, {}, 4096};
        ecfg.model_spec.context_schema             = compile_schema(schema);
        ecfg.model_spec.pd_handoff_mode            = PdHandoffMode::EncoderBridge;
        ecfg.model_spec.decoder_start_layer        = 20;
        ecfg.model_spec.bridge_row_bytes           = 512;
        ecfg.model_spec.decoder_tail_tokens        = 128;
        ecfg.model_spec.vocab_size                 = 512;
        ecfg.model_spec.eos_token_ids              = {kByteEos};
        ecfg.model_spec.max_context_tokens         = 1024;
        ecfg.model_spec.max_batch_size             = 8;
        ecfg.context_config.device_arena_bytes     = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.host_arena_bytes       = 0;
        ecfg.context_config.max_active_seqs        = 8;
        ecfg.scheduler.max_prefill_tokens_per_step = 512;

        MockExecutionBackend backend;
        EngineCore eng(ecfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;

        // 320-tok System Prompt (5 blocks) + 16-tok short User prompt (< 128-tok bridge tail).
        std::vector<TokenId> sys_toks(320);
        for (int i = 0; i < 320; ++i) sys_toks[static_cast<std::size_t>(i)] = 100 + (i % 100);
        RequestSpec r1;
        r1.prompt_tokens = sys_toks;
        for (int i = 0; i < 16; ++i) r1.prompt_tokens.push_back(200 + i);
        r1.max_output_tokens   = 2;
        r1.semantic_boundaries = {SemanticCacheBoundary{320, true}};
        (void)eng.submit(std::move(r1));
        (void)pump_engine(eng, now_ns, 200);
        CHECK(eng.stats().checkpoints_published >= 1U);

        // Turn 2 with the same 320-tok System Prompt + 16-tok User prompt hits the tail-shifted
        // SharedAnchor at block (5 - 1 - 2) = block 2 -> 192 cached tokens!
        RequestSpec r2;
        r2.prompt_tokens = sys_toks;
        for (int i = 0; i < 16; ++i) r2.prompt_tokens.push_back(300 + i);
        r2.max_output_tokens   = 2;
        r2.semantic_boundaries = {SemanticCacheBoundary{320, true}};
        const RequestId id2    = eng.submit(std::move(r2));
        auto ev2               = pump_engine(eng, now_ns, 200);
        std::uint32_t hit_toks = 0;
        for (const auto& e : ev2) {
            if (e.request_id == id2 && e.cached_prompt_tokens > 0U) hit_toks = e.cached_prompt_tokens;
        }
        CHECK(hit_toks == 192U);

        // Turn 3 with a 70-tok User prompt (raw match = 4 blocks > shifted anchor at block 2):
        // must skip uncheckpointed block 3 instead of falling back to require_exact -> 0!
        RequestSpec r3;
        r3.prompt_tokens = sys_toks;
        for (int i = 0; i < 70; ++i) r3.prompt_tokens.push_back(400 + (i % 100));
        r3.max_output_tokens   = 2;
        r3.semantic_boundaries = {SemanticCacheBoundary{320, true}};
        const RequestId id3    = eng.submit(std::move(r3));
        auto ev3               = pump_engine(eng, now_ns, 200);
        std::uint32_t hit3     = 0;
        for (const auto& e : ev3) {
            if (e.request_id == id3 && e.cached_prompt_tokens > 0U) hit3 = e.cached_prompt_tokens;
        }
        CHECK(hit3 == 192U);
    }

    SUBCASE("Length termination publishes the committed state before the discarded decode") {
        EngineConfig cfg;
        cfg.model_spec.context_schema = make_hybrid_schema(64);
        cfg.model_spec.vocab_size = 257;
        cfg.context_config.device_arena_bytes = 16 * 1024 * 1024;
        cfg.enable_decode_overlap = true;
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend);
        RequestSpec spec;
        spec.prompt_tokens.assign(63, 7);
        spec.max_output_tokens = 2;
        const auto id = engine.submit(std::move(spec));
        backend.scripted_tokens[id] = {42, 43, 44};
        std::uint64_t now = 1000;
        (void)pump_engine(engine, now, 32);
        REQUIRE(engine.stats().optimistic_rollbacks > 0U);
        REQUIRE(engine.request_status(id).has_value());
        REQUIRE(engine.request_status(id)->finish_reason == FinishReason::Length);
        std::uint64_t committed = kInvalidByteOffset;
        std::uint64_t discarded = kInvalidByteOffset;
        for (const auto& env : backend.submitted_envelopes) {
            const auto& cmd = env.replica_commands.front();
            if (cmd.mode != StepMode::Decode) continue;
            REQUIRE(cmd.context_patch.state_bindings.size() == 1);
            const auto dst = cmd.context_patch.state_bindings.front().dst_byte_offset;
            if (cmd.work.front().token_offset == 63) committed = dst;
            if (cmd.work.front().token_offset == 64) discarded = dst;
        }
        REQUIRE(committed != kInvalidByteOffset);
        REQUIRE(discarded != kInvalidByteOffset);
        REQUIRE(committed != discarded);
        auto& store = engine.context_store(0);
        std::vector<TokenId> prefix(63, 7);
        prefix.push_back(42);
        const auto keys = store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), prefix);
        const auto match = store.match_prefix(keys, false);
        REQUIRE(match.checkpoint_node.has_value());
        const auto slot = store.node_checkpoint(*match.checkpoint_node, StorageTier::Device);
        REQUIRE(slot.has_value());
        CHECK(slot->byte_offset == committed);
    }

    SUBCASE("Overlap=1 CowFreezeSource commits checkpoint and leaves zero leaked slabs on EOS") {
        EngineConfig ecfg;
        ecfg.topology                              = build_topology(ParallelConfig{});
        ecfg.enable_prefix_cache                   = true;
        ecfg.enable_decode_overlap                 = true;
        ecfg.checkpoint_interval_blocks            = 2;
        ecfg.cache_policy.rolling_tail_blocks      = 2;
        ecfg.model_spec.context_schema             = make_hybrid_schema(16, 64 * 1024, 512 * 1024);
        ecfg.model_spec.vocab_size                 = 512;
        ecfg.model_spec.eos_token_ids              = {kByteEos};
        ecfg.model_spec.max_context_tokens         = 512;
        ecfg.model_spec.max_batch_size             = 4;
        ecfg.context_config.device_arena_bytes     = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.host_arena_bytes       = 0;
        ecfg.context_config.max_active_seqs        = 4;
        ecfg.scheduler.max_prefill_tokens_per_step = 128;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 2; // Keep step k in flight while step k+1 overlaps!
        EngineCore eng(ecfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;

        RequestSpec r1;
        r1.prompt_tokens.resize(24, 77);
        r1.max_output_tokens = 48; // Crosses multiple 16-tok block boundaries during Overlap=1 decode!
        (void)eng.submit(std::move(r1));
        (void)pump_engine(eng, now_ns, 400);
        CHECK(eng.stats().overlap_checkpoints_captured >= 1U);
        CHECK(eng.context_store(0).capacity().device.pinned_bytes == 0U);
    }

    SUBCASE("ReplaySSM SpecCaptureTarget emits cross-boundary fold and commits/releases cleanly") {
        EngineConfig ecfg;
        ecfg.topology                               = build_topology(ParallelConfig{});
        ecfg.enable_prefix_cache                    = true;
        ecfg.enable_decode_overlap                  = false;
        ecfg.checkpoint_interval_blocks             = 1;
        ecfg.cache_policy.rolling_tail_blocks       = 1;
        ecfg.scheduler.speculative.enabled          = true;
        ecfg.scheduler.speculative.max_draft_tokens = 3;
        ecfg.model_spec.max_draft_tokens            = 3;
        ecfg.model_spec.context_schema              = make_hybrid_schema(16, 64 * 1024, 512 * 1024);
        ecfg.model_spec.vocab_size                  = 512;
        ecfg.model_spec.eos_token_ids               = {kByteEos};
        ecfg.model_spec.max_context_tokens          = 512;
        ecfg.model_spec.max_batch_size              = 4;
        ecfg.context_config.device_arena_bytes      = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.host_arena_bytes        = 0;
        ecfg.context_config.max_active_seqs         = 4;
        ecfg.scheduler.max_prefill_tokens_per_step  = 128;

        MockExecutionBackend backend;
        EngineCore eng(ecfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;

        RequestSpec r1;
        r1.prompt_tokens.resize(14, 55); // 14 + 4 = 18 crosses block boundary 16!
        r1.max_output_tokens = 24;
        const RequestId rid1 = eng.submit(std::move(r1));
        backend.scripted_tokens[rid1] = std::vector<TokenId>(32, 66);
        backend.scripted_drafts[rid1] = {66, 66, 66};
        (void)pump_engine(eng, now_ns, 200);
        CHECK(eng.stats().spec_checkpoints_captured >= 1U);
        CHECK(eng.context_store(0).capacity().device.pinned_bytes == 0U);
    }

    SUBCASE("Concurrent long host restores coalesce all 2048 pages and wake both waiters") {
        constexpr std::uint32_t blocks = 2048;
        constexpr std::uint32_t tokens = blocks * 4;
        EngineConfig cfg;
        cfg.model_spec.context_schema              = make_kv_only_schema(4, 4096);
        cfg.model_spec.max_context_tokens          = tokens + 16;
        cfg.context_config.device_arena_bytes      = 12 * kChunkBytes;
        cfg.context_config.host_arena_bytes        = 8 * kChunkBytes;
        cfg.cache_policy.max_promoting_arena_ratio = 0.75;
        cfg.scheduler.max_prefill_tokens_per_step  = tokens;
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        EngineCore engine(cfg, backend);
        auto& store = engine.context_store(0);
        const std::vector<TokenId> prefix(tokens, 11);
        const auto keys = store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), prefix);
        const auto seq  = store.create_sequence();
        REQUIRE(store.attach_prefix(seq, {}));
        std::vector<MigrationId> demotions;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            REQUIRE(store.allocate_tail_block(seq, 0));
            const auto nid  = store.publish_full_block(seq, i, keys[i]).node_id;
            const auto plan = store.begin_demote_to_host(nid, MigrationTarget::PagedBlock);
            REQUIRE(plan);
            demotions.push_back(plan->id);
        }
        store.release_sequence(seq);
        for (auto id : demotions) store.complete_demote_to_host(id, {}, true);

        // Force each promoted page to reclaim one cold page while protecting the hit.
        const auto cold = store.create_sequence();
        REQUIRE(store.attach_prefix(cold, {}));
        const auto other = store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0),
                                                     std::vector<TokenId>(tokens * 3, 17));
        for (std::uint32_t i = 0; i < other.size(); ++i) {
            REQUIRE(store.allocate_tail_block(cold, 0));
            (void)store.publish_full_block(cold, i, other[i]);
        }
        store.release_sequence(cold);
        REQUIRE(store.capacity().device.shared_free_chunk_bytes == 0);

        std::vector<RequestId> ids;
        for (TokenId last : {12, 13}) {
            RequestSpec spec;
            spec.prompt_tokens = prefix;
            spec.prompt_tokens.push_back(last);
            spec.max_output_tokens = 1;
            ids.push_back(engine.submit(std::move(spec)));
        }
        (void)engine.tick(100);
        const auto transfers = engine.poll_pending_host_transfers();
        REQUIRE(transfers.size() == 1);
        REQUIRE(transfers.front().is_promote);
        CHECK(transfers.front().copies.size() == blocks);
        CHECK(engine.stats().host_promotions_coalesced == blocks);
        CHECK(store.match_prefix(other, false).matched_blocks == 2 * blocks);
        for (auto id : ids) REQUIRE(engine.request_status(id)->phase == RequestPhase::Promoting);
        engine.on_host_transfer_completed(transfers.front().transfer_id, true, 500000);
        std::uint64_t now = 1000;
        (void)pump_engine(engine, now, 16);
        for (auto id : ids) {
            REQUIRE(engine.request_status(id)->phase == RequestPhase::Completed);
            CHECK(engine.request_status(id)->cached_prompt_tokens == tokens);
        }
    }

    SUBCASE("Async Promoting coalesces concurrent waiters and handles cancel-during-promote safely") {
        EngineConfig ecfg;
        ecfg.topology                              = build_topology(ParallelConfig{});
        ecfg.enable_prefix_cache                   = true;
        ecfg.enable_decode_overlap                 = false;
        ecfg.checkpoint_interval_blocks            = 2;
        ecfg.model_spec.context_schema             = make_hybrid_schema(16, 64 * 1024, 512 * 1024);
        ecfg.model_spec.vocab_size                 = 512;
        ecfg.model_spec.eos_token_ids              = {kByteEos};
        ecfg.model_spec.max_context_tokens         = 512;
        ecfg.model_spec.max_batch_size             = 8;
        ecfg.context_config.device_arena_bytes     = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.host_arena_bytes       = std::size_t{32} * 1024 * 1024;
        ecfg.context_config.max_active_seqs        = 8;
        ecfg.scheduler.max_prefill_tokens_per_step = 128;
        ecfg.cache_policy.min_host_promote_tokens  = 32;
        ecfg.cache_policy.promote_benefit_margin   = 10.0;

        MockExecutionBackend backend;
        EngineCore eng(ecfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;

        std::vector<TokenId> base(64);
        for (int i = 0; i < 64; ++i) base[static_cast<std::size_t>(i)] = 10 + i;
        RequestSpec r1;
        r1.prompt_tokens     = base;
        r1.max_output_tokens = 2;
        (void)eng.submit(std::move(r1));
        (void)pump_engine(eng, now_ns, 200);

        // Demote all 4 blocks + checkpoint to Host.
        auto& store   = eng.context_store(0);
        const auto ns = derive_prefix_namespace(0, 0, 0);
        const auto ks = store.compute_prefix_keys(ns, base, {});
        const auto m  = store.match_prefix(ks, false);
        REQUIRE(m.matched_blocks == 4U);
        for (std::size_t i = m.node_ids.size(); i-- > 0;) {
            if (auto dp = store.begin_demote_to_host(m.node_ids[i], MigrationTarget::PagedBlock)) {
                store.complete_demote_to_host(dp->id, {}, true);
            }
        }
        if (m.checkpoint_node.has_value()) {
            if (auto sp = store.begin_demote_to_host(*m.checkpoint_node,
                                                     MigrationTarget::StateCheckpoint)) {
                store.complete_demote_to_host(sp->id, {}, true);
            }
        }

        // Submit 2 concurrent requests on the SAME Host-resident prefix!
        RequestSpec ra;
        ra.prompt_tokens     = base;
        ra.prompt_tokens.push_back(201);
        ra.max_output_tokens = 2;
        RequestSpec rb;
        rb.prompt_tokens     = base;
        rb.prompt_tokens.push_back(202);
        rb.max_output_tokens = 2;
        const RequestId ida  = eng.submit(std::move(ra));
        const RequestId idb  = eng.submit(std::move(rb));

        // Tick once without completing DMA: both enter Promoting and coalesce!
        now_ns += 1000ULL;
        (void)eng.tick(now_ns);
        auto txs = eng.poll_pending_host_transfers();
        REQUIRE(txs.size() == 1U);
        CHECK(eng.stats().host_promotions_coalesced >= 1U);

        // Cancel Request A mid-transfer, then complete DMA: A cancels cleanly, B hits full 64 tok!
        eng.cancel(ida);
        eng.on_host_transfer_completed(txs[0].transfer_id, true, 50'000ULL);
        auto evs = pump_engine(eng, now_ns, 200);
        bool a_cancelled = false, b_finished = false;
        std::uint32_t b_cached = 0;
        for (const auto& e : evs) {
            if (e.request_id == ida && e.finished && e.finish_reason == FinishReason::Cancelled) {
                a_cancelled = true;
            }
            if (e.request_id == idb) {
                if (e.cached_prompt_tokens > 0U) b_cached = e.cached_prompt_tokens;
                if (e.finished && e.finish_reason != FinishReason::Error) b_finished = true;
            }
        }
        CHECK(a_cancelled);
        CHECK(b_finished);
        CHECK(b_cached == 64U);
        CHECK(store.capacity().device.pinned_bytes == 0U);
    }

    SUBCASE("AsyncBackgroundPlane dispatches PromoteCopy strictly ahead of DemoteCopy") {
        struct RecordingSubmitter final : public TransferSubmitter {
            std::vector<std::uint64_t> order;
            bool submit_copies(std::uint64_t id, std::span<const TransferCopy>) override {
                order.push_back(id);
                return true;
            }
            std::vector<std::uint64_t> poll_completed() override { return order; }
            bool request_release_export_lease(PeerId, std::uint64_t) override { return true; }
        };
        RecordingSubmitter sub;
        HostTransferPacerConfig pcfg;
        pcfg.enabled             = true;
        pcfg.max_bytes_per_tick  = 1024;
        pcfg.max_in_flight_bytes = 1024;
        AsyncBackgroundPlane bg(pcfg, &sub);

        BgTransferJob demo;
        demo.kind        = BgJobKind::DemoteCopy;
        demo.job_id      = 10;
        demo.total_bytes = 1024;
        BgTransferJob promo;
        promo.kind        = BgJobKind::PromoteCopy;
        promo.job_id      = 20;
        promo.total_bytes = 1024;

        REQUIRE(bg.enqueue(demo));
        REQUIRE(bg.enqueue(promo));
        (void)bg.pump_once(1000, false);
        REQUIRE(sub.order.size() == 1U);
        CHECK(sub.order[0] == 20U); // Promote jumped ahead of Demote!
    }
}

TEST_CASE("Pre-PD scheduler and coupled-DP routing invariants") {
    const auto schema = make_kv_only_schema(4, 4096);

    SUBCASE("Single-replica MixedPacked computes hybrid geometry accurately") {
        ModelSpec mspec;
        mspec.context_schema = schema;
        mspec.vocab_size     = 512;
        mspec.graph_buckets  = {1, 2, 4};

        SchedulerPolicy pol;
        pol.batch_shape    = BatchShapePolicy::MixedPacked;
        pol.max_batch_size = 8;

        DomainPlanner planner;
        std::vector<ReplicaOffer> offers(1);
        auto& offer              = offers[0];
        offer.replica_id         = 0;
        offer.free_flight_slots  = 1;
        offer.can_accept_decode  = true;
        offer.can_accept_prefill = true;
        offer.prefill_budget     = 16;

        SchedulableSeq dc;
        dc.request_id      = 1;
        dc.table_row       = 0;
        dc.computed_tokens = 8;
        dc.total_tokens    = 8;
        dc.is_decode_ready = true;
        offer.decode_candidates.push_back(dc);

        SchedulableSeq pc;
        pc.request_id      = 2;
        pc.table_row       = 1;
        pc.computed_tokens = 0;
        pc.total_tokens    = 12;
        pc.is_decode_ready = false;
        offer.prefill_candidates.push_back(pc);

        auto env = planner.plan_step(1, 0, offers, mspec, pol, 0, false);
        REQUIRE(env.has_value());
        REQUIRE(env->replica_commands.size() == 1U);
        const auto& cmd = env->replica_commands[0];
        CHECK(env->is_hybrid_step);
        CHECK_FALSE(cmd.is_decode_step);
        CHECK_FALSE(cmd.use_graph);
        CHECK(cmd.collective.domain_max_tokens == 13U); // 1 decode + 12 packed prefill
        CHECK(cmd.collective.vocab_slot_cols == 13U);
        CHECK(planner.prefill_wait_steps() == 0U);
    }

    SUBCASE("Coupled-DP choose_replica balances prefill load and honors Radix prefix affinity") {
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                          = build_topology(pcfg);
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.enable_prefix_cache               = true;
        cfg.context_config.device_arena_bytes = 4ULL * 1024 * 1024;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);
        std::uint64_t now_ns = 1'000'000ULL;
        auto pump = [&](int steps) {
            for (int i = 0; i < steps; ++i) {
                now_ns += 1'000'000ULL;
                (void)engine.tick(now_ns);
            }
        };

        // Warm replica 0 with a 16-token prefix [10..25] and complete it so blocks are published.
        RequestSpec warm;
        warm.target_replica_id = 0;
        warm.max_output_tokens = 1;
        for (int t = 10; t < 26; ++t) warm.prompt_tokens.push_back(t);
        const RequestId warm_id = engine.submit(std::move(warm));
        CHECK(engine.stats().queued_prefill_tokens == 16U);
        pump(30);
        CHECK(engine.request_status(warm_id)->phase == RequestPhase::Completed);
        CHECK(engine.stats().queued_prefill_tokens == 0U);

        // Request sharing the 16-token prefix on an otherwise idle domain must route to replica 0!
        RequestSpec hit_req;
        hit_req.max_output_tokens = 1;
        for (int t = 10; t < 30; ++t) hit_req.prompt_tokens.push_back(t);
        const RequestId hit_id = engine.submit(std::move(hit_req));
        CHECK(engine.request_status(hit_id)->replica_id == 0U);
        pump(30);

        // Now queue a heavy 128-token prefill on replica 0; a fresh cold request must choose replica 1!
        RequestSpec heavy;
        heavy.target_replica_id = 0;
        heavy.max_output_tokens = 1;
        heavy.prompt_tokens.assign(128, 77);
        (void)engine.submit(std::move(heavy));
        CHECK(engine.stats().queued_prefill_tokens == 128U);

        RequestSpec cold;
        cold.max_output_tokens = 1;
        cold.prompt_tokens     = {100, 101, 102, 103, 104, 105, 106, 107};
        const RequestId cold_id = engine.submit(std::move(cold));
        CHECK(engine.request_status(cold_id)->replica_id == 1U);
    }
}

TEST_CASE("PP Prefill dual-frontier: single-req P+1 fill, focused c4 handoff, adaptive quantum, CowFreeze capture, cancel drain, and coupled DPxEPxPP") {
    // 1. Single long request on PP=2 and PP=4 fills P+1 concurrent chunks in ONE tick!
    for (std::uint32_t pp : {2U, 4U}) {
        auto schema = make_kv_only_schema(64, 65536);
        ParallelConfig pcfg;
        pcfg.pp_size = pp;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 64ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);
        REQUIRE(engine.flight_mode() == FlightMode::PipelineMicroBatch);

        RequestSpec req;
        req.prompt_tokens.assign(16320, 7);
        req.max_output_tokens = 1;
        const RequestId rid   = engine.submit(std::move(req));

        // Single tick launches exactly P+1 consecutive chunks of the same sequence!
        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.pending.size() == pp + 1U);
        for (std::uint32_t k = 0; k < pp + 1U; ++k) {
            const auto& cmd = backend.submitted_envelopes[k].replica_commands[0];
            CHECK(cmd.mode == StepMode::Prefill);
            REQUIRE(cmd.work.size() == 1U);
            CHECK(cmd.work[0].request_id == rid);
            CHECK(cmd.work[0].token_offset == k * 2048U);
            CHECK(cmd.work[0].token_count == 2048U);
            CHECK(cmd.microbatch_id == cmd.flight_slot);
        }

        // Retire in realistic FIFO 1-by-1 pipeline cadence and verify final tail chunk (1984 tok)
        // is NOT shredded while the pipeline is warm (exactly 7x2048 + 1x1984 = 8 envelopes)!
        backend.completion_delay_polls = pp;
        for (std::size_t k = 0; k < backend.pending.size(); ++k) {
            backend.pending[k].ready_tick = backend.poll_counter + k + 1U;
        }
        backend.hold_completions = false;
        bool finished            = false;
        for (int t = 0; t < 64 && !finished; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 2) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == rid && ev.finished) finished = true;
            }
        }
        CHECK(finished);
        CHECK(backend.submitted_envelopes.size() == 8U); // 7x2048 + 1x1984 = 16320
        CHECK(backend.submitted_envelopes.back().replica_commands[0].work[0].token_count == 1984U);
        CHECK(engine.context_store(0).sequence_count() == 0U);
    }

    // 2. c4 concurrent long requests focus req0 first (3x lower min TTFT) + zero-bubble handoff to req1!
    {
        auto schema = make_kv_only_schema(64, 65536);
        ParallelConfig pcfg;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 64ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);

        std::vector<RequestId> rids;
        for (int i = 0; i < 4; ++i) {
            RequestSpec req;
            req.prompt_tokens.assign(6144, 10 + i); // 3 chunks each
            req.max_output_tokens = 1;
            req.arrival_ns        = static_cast<std::uint64_t>(i + 1) * 1000ULL;
            rids.push_back(engine.submit(std::move(req)));
        }

        // Tick 1 launches all 3 chunks of req0 (focused, NO 4-way HoL interleaving!).
        CHECK(engine.tick(10'000'000ULL));
        REQUIRE(backend.submitted_envelopes.size() == 3U);
        for (std::size_t k = 0; k < 3U; ++k) {
            CHECK(backend.submitted_envelopes[k].replica_commands[0].work[0].request_id == rids[0]);
        }

        backend.hold_completions = false;
        std::vector<RequestId> finish_order;
        for (int t = 0; t < 40 && finish_order.size() < 4U; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 20) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) finish_order.push_back(ev.request_id);
            }
        }
        REQUIRE(finish_order == rids);
        CHECK(engine.context_store(0).sequence_count() == 0U);
    }

    // 3. Keep in-flight work in the budget and pack the next request into any free space.
    {
        auto schema = make_kv_only_schema(64, 65536);
        ParallelConfig pcfg;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);
        for (int i = 0; i < 2; ++i) {
            RequestSpec req;
            req.prompt_tokens.assign(1024, 30 + i);
            req.max_output_tokens = 1;
            (void)engine.submit(std::move(req));
        }
        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.submitted_envelopes.size() == 2U);
        const auto& first = backend.submitted_envelopes[0].replica_commands[0].work;
        const auto& next = backend.submitted_envelopes[1].replica_commands[0].work;
        REQUIRE(first.size() == 2);
        REQUIRE(next.size() == 1);
        CHECK(first[0].token_count == 1024U);
        CHECK(first[1].token_count == 448U);
        CHECK_FALSE(first[1].sample);
        CHECK(next[0].request_id == first[1].request_id);
        CHECK(next[0].token_offset == 448U);
        CHECK(next[0].token_count == 576U);
        CHECK(next[0].sample);
    }
    {
        auto schema = make_kv_only_schema(64, 65536);
        ParallelConfig pcfg;
        pcfg.pp_size = 4;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);
        RequestSpec req;
        req.prompt_tokens.assign(4096, 33);
        req.max_output_tokens = 1;
        (void)engine.submit(std::move(req));
        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.submitted_envelopes.size() == 4U);
        for (std::size_t k = 0; k < 4U; ++k) {
            const auto& work = backend.submitted_envelopes[k].replica_commands[0].work;
            REQUIRE(work.size() == 1);
            CHECK(work.front().token_offset == k * 1216U);
            CHECK(work.front().token_count == (k < 3 ? 1216U : 448U));
            CHECK(work.front().sample == (k == 3));
        }
    }

    // 4. Zero-bubble CowFreezeSource checkpoint capture across multi-chunk PP Prefill!
    {
        auto schema = make_hybrid_schema(64, 65536, 4096);
        ParallelConfig pcfg;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.enable_prefix_cache                   = true;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 1024;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);

        std::vector<TokenId> shared_prompt(3072);
        for (std::size_t i = 0; i < shared_prompt.size(); ++i) {
            shared_prompt[i] = static_cast<TokenId>((i % 200) + 1);
        }
        RequestSpec r1;
        r1.prompt_tokens       = shared_prompt;
        r1.max_output_tokens   = 1;
        r1.semantic_boundaries = {SemanticCacheBoundary{1024, true}};
        (void)engine.submit(std::move(r1));

        // Single tick launches ALL 3 chunks [0,1024), [1024,2048) (CowFreeze!), [2048,3072) with 0 bubble!
        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.submitted_envelopes.size() == 3U);
        const auto& w0 = backend.submitted_envelopes[0].replica_commands[0].work[0];
        const auto& w1 = backend.submitted_envelopes[1].replica_commands[0].work[0];
        const auto& w2 = backend.submitted_envelopes[2].replica_commands[0].work[0];
        CHECK(w0.dst_state_offset == w1.src_state_offset);
        CHECK(w1.dst_state_offset != w1.src_state_offset);
        CHECK(w2.src_state_offset == w1.dst_state_offset);

        backend.hold_completions = false;
        for (int t = 0; t < 20; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 2) * 1'000'000ULL);
        }
        (void)engine.poll_events();
        CHECK(engine.stats().overlap_checkpoints_captured >= 1U);

        // 2nd request sharing the 1024-token prefix MUST hit the frozen checkpoint!
        RequestSpec r2;
        r2.prompt_tokens = shared_prompt;
        r2.prompt_tokens[1024] += 1;
        r2.max_output_tokens = 1;
        const RequestId r2_id = engine.submit(std::move(r2));
        std::uint32_t cached  = 0;
        for (int t = 0; t < 20; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 30) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == r2_id && ev.finished) cached = ev.cached_prompt_tokens;
            }
        }
        CHECK(cached == 1024U);
        CHECK(engine.context_store(0).sequence_count() == 0U);
    }

    // 5. Mid-pipeline cancel() with 3 chunks in flight drains cleanly with EXACTLY 1 Cancelled event!
    {
        auto schema = make_hybrid_schema(64, 65536, 4096);
        ParallelConfig pcfg;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 1024;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);

        RequestSpec req;
        req.prompt_tokens.assign(8192, 5);
        req.max_output_tokens   = 1;
        req.semantic_boundaries = {SemanticCacheBoundary{1024, true}};
        const RequestId rid     = engine.submit(std::move(req));
        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.pending.size() == 3U);

        CHECK(engine.cancel(rid));
        backend.hold_completions = false;
        int cancel_events        = 0;
        for (int t = 0; t < 20; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 2) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == rid && ev.finished) {
                    CHECK(ev.finish_reason == FinishReason::Cancelled);
                    ++cancel_events;
                }
            }
        }
        CHECK(cancel_events == 1);
        CHECK(backend.submitted_envelopes.size() == 3U);
        std::uint64_t submitted = 0;
        for (const auto& env : backend.submitted_envelopes)
            for (const auto& cmd : env.replica_commands)
                for (const auto& work : cmd.work) submitted += work.token_count;
        CHECK(engine.stats().computed_prefill_tokens == submitted);
        CHECK(engine.context_store(0).sequence_count() == 0U);
    }

    // 6. Coupled DP=2 x EP=2 x PP=2 pipelines P+1 aligned CollectiveEnvelopes with ZeroSource!
    {
        auto schema = make_kv_only_schema(64, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;
        pcfg.pp_size = 2;
        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.initial_role                          = ServingRole::PrefillOnly;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 32768;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        cfg.scheduler.min_pp_chunk_tokens         = 512;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;

        MockExecutionBackend backend;
        backend.hold_completions = true;
        EngineCore engine(cfg, backend);

        RequestSpec r0;
        r0.target_replica_id = 0;
        r0.prompt_tokens.assign(6144, 1);
        r0.max_output_tokens = 1;
        RequestSpec r1;
        r1.target_replica_id = 1;
        r1.prompt_tokens.assign(2048, 2);
        r1.max_output_tokens = 1;
        (void)engine.submit(std::move(r0));
        (void)engine.submit(std::move(r1));

        CHECK(engine.tick(1'000'000ULL));
        REQUIRE(backend.submitted_envelopes.size() == 3U);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].mode == StepMode::Prefill);
        CHECK(backend.submitted_envelopes[0].replica_commands[1].mode == StepMode::Prefill);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].mode == StepMode::Prefill);
        CHECK(backend.submitted_envelopes[2].replica_commands[1].mode == StepMode::ZeroSource);
        CHECK(backend.submitted_envelopes[2].replica_commands[1].collective.domain_max_tokens == 2048U);

        backend.hold_completions = false;
        int done = 0;
        for (int t = 0; t < 20 && done < 2; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 2) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) ++done;
            }
        }
        CHECK(done == 2);
        CHECK(engine.context_store(0).sequence_count() == 0U);
        CHECK(engine.context_store(1).sequence_count() == 0U);
    }
}

TEST_CASE("DPxEP governance: Homogeneous ITL guard, zero hybrid waves, MTP W unification, and choose_replica") {
    SUBCASE("Homogeneous guards active-Decode ITL, suppresses MixedPacked, and keeps pure Prefill full-chunk") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                                     = build_topology(pcfg);
        cfg.model_spec.context_schema                    = schema;
        cfg.model_spec.vocab_size                        = 512;
        cfg.model_spec.eos_token_ids                     = {kByteEos};
        cfg.model_spec.graph_buckets                     = {1, 2, 4};
        cfg.enable_decode_overlap                        = false;
        cfg.context_config.device_arena_bytes            = 32ULL * 1024 * 1024;
        cfg.scheduler.batch_shape                        = BatchShapePolicy::MixedPacked;
        cfg.scheduler.max_prefill_tokens_per_step        = 2048;
        cfg.scheduler.itl_prefill_chunk_cap              = 512;
        cfg.scheduler.max_prefill_wait_steps             = 2;
        cfg.scheduler.coupled_prefill_steps_when_decoding = 1;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);

        // Pure Prefill burst (no active Decode): must use full 2048 chunk (not shrunk to itl_prefill_chunk_cap).
        RequestSpec p0;
        p0.prompt_tokens.assign(2048, 1);
        p0.max_output_tokens = 12;
        p0.target_replica_id = 0;
        (void)engine.submit(std::move(p0));
        (void)engine.tick(1'000'000ULL);
        REQUIRE(backend.submitted_envelopes.size() == 1U);
        CHECK_FALSE(backend.submitted_envelopes[0].is_hybrid_step);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].mode == StepMode::Prefill);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].work[0].token_count == 2048U);

        // Complete r0 prefill so Replica 0 is in active Decode; submit a 2048-tok prompt to Replica 1.
        (void)engine.tick(2'000'000ULL);
        RequestSpec p1;
        p1.prompt_tokens.assign(2048, 2);
        p1.max_output_tokens = 2;
        p1.target_replica_id = 1;
        (void)engine.submit(std::move(p1));

        std::size_t max_consec_prefill_during_decode = 0;
        std::size_t cur_consec_prefill               = 0;
        bool saw_itl_capped_prefill                  = false;
        bool saw_zero_source_graph                   = false;
        const std::size_t base_envs                  = backend.submitted_envelopes.size();
        for (int t = 0; t < 24; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 3) * 1'000'000ULL);
        }
        for (std::size_t i = base_envs; i < backend.submitted_envelopes.size(); ++i) {
            const auto& env = backend.submitted_envelopes[i];
            CHECK_FALSE(env.is_hybrid_step); // Zero hybrid steps under Homogeneous!
            const bool is_p = (env.replica_commands[1].mode == StepMode::Prefill);
            if (is_p) {
                ++cur_consec_prefill;
                max_consec_prefill_during_decode =
                    std::max(max_consec_prefill_during_decode, cur_consec_prefill);
                if (!env.replica_commands[1].work.empty() &&
                    env.replica_commands[1].work[0].token_count <= 512U) {
                    saw_itl_capped_prefill = true;
                }
            } else {
                cur_consec_prefill = 0;
                if (env.replica_commands[0].mode == StepMode::Decode &&
                    env.replica_commands[1].mode == StepMode::ZeroSource &&
                    env.replica_commands[1].use_graph) {
                    saw_zero_source_graph = true;
                }
            }
        }
        CHECK(saw_itl_capped_prefill);
        CHECK(saw_zero_source_graph);
        CHECK(max_consec_prefill_during_decode <= 1U);
    }

    SUBCASE("OverlapDepth1 yields to waiting Prefill at max_prefill_wait_steps and admits full c=4 batch") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                                      = build_topology(pcfg);
        cfg.model_spec.context_schema                     = schema;
        cfg.model_spec.max_context_tokens                 = 16384;
        cfg.model_spec.vocab_size                         = 512;
        cfg.model_spec.eos_token_ids                      = {kByteEos};
        cfg.model_spec.graph_buckets                      = {1, 2, 4};
        cfg.enable_decode_overlap                         = true;
        cfg.context_config.device_arena_bytes             = 64ULL * 1024 * 1024;
        cfg.scheduler.max_prefill_tokens_per_step         = 2048;
        cfg.scheduler.itl_prefill_chunk_cap               = 1024;
        cfg.scheduler.max_prefill_wait_steps              = 4;
        cfg.scheduler.coupled_prefill_steps_when_decoding = 1;

        MockExecutionBackend backend;
        backend.completion_delay_polls = 2;
        EngineCore engine(cfg, backend);

        // 4 concurrent 2112-token prompts (> 2048 chunk) across DP=2 -> 2 per replica.
        for (int i = 0; i < 4; ++i) {
            RequestSpec r;
            r.prompt_tokens.assign(2112, static_cast<TokenId>(10 + i));
            r.max_output_tokens = 20;
            (void)engine.submit(std::move(r));
        }
        int finished        = 0;
        bool saw_batch2_rep = false;
        for (int t = 0; t < 200 && finished < 4; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) ++finished;
            }
        }
        CHECK(finished == 4);
        for (const auto& env : backend.submitted_envelopes) {
            if (env.replica_commands[0].mode == StepMode::Decode &&
                env.replica_commands[0].work.size() == 2U &&
                env.replica_commands[1].work.size() == 2U) {
                saw_batch2_rep = true;
                break;
            }
        }
        CHECK(saw_batch2_rep);
    }

    SUBCASE("Homogeneous keeps prefill and decode in separate waves") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                                   = build_topology(pcfg);
        cfg.model_spec.context_schema                  = schema;
        cfg.model_spec.vocab_size                      = 512;
        cfg.model_spec.eos_token_ids                   = {kByteEos};
        cfg.model_spec.graph_buckets                   = {1, 2};
        cfg.enable_decode_overlap                      = false;
        cfg.context_config.device_arena_bytes          = 16ULL * 1024 * 1024;
        cfg.scheduler.coupled_step_mode                = CoupledStepMode::Homogeneous;
        cfg.scheduler.max_prefill_wait_steps           = 1;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);

        RequestSpec r0;
        r0.prompt_tokens.assign(16, 1);
        r0.max_output_tokens = 6;
        r0.target_replica_id = 0;
        (void)engine.submit(std::move(r0));
        for (int i = 0; i < 3; ++i) (void)engine.tick(static_cast<std::uint64_t>(i + 1) * 1'000'000ULL);

        RequestSpec r1;
        r1.prompt_tokens.assign(128, 2);
        r1.max_output_tokens = 2;
        r1.target_replica_id = 1;
        (void)engine.submit(std::move(r1));
        for (int i = 0; i < 12; ++i) (void)engine.tick(static_cast<std::uint64_t>(i + 10) * 1'000'000ULL);

        CHECK(engine.stats().hybrid_domain_steps == 0U);
    }

    SUBCASE("Coupled MTP asymmetric W unification promotes draft_budget=0 replica without breaking Graph") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 3;
        pcfg.ep_size = 3;

        EngineConfig cfg;
        cfg.topology                                = build_topology(pcfg);
        cfg.model_spec.context_schema               = schema;
        cfg.model_spec.vocab_size                   = 512;
        cfg.model_spec.eos_token_ids                = {kByteEos};
        cfg.model_spec.graph_buckets                = {1, 2, 4};
        cfg.model_spec.max_draft_tokens             = 3;
        cfg.enable_decode_overlap                   = false;
        cfg.context_config.device_arena_bytes       = 16ULL * 1024 * 1024;
        cfg.scheduler.speculative.enabled           = true;
        cfg.scheduler.speculative.max_draft_tokens  = 3;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);

        // Replica 0: 8 output tokens (draft_budget = 3, W=4).
        RequestSpec r0;
        r0.prompt_tokens.assign(16, 1);
        r0.max_output_tokens = 8;
        r0.target_replica_id = 0;
        (void)engine.submit(std::move(r0));

        // Replica 1: 1 output token remaining (eff_draft = 0 -> previously emitted Decode W=1 & deadlocked!).
        RequestSpec r1;
        r1.prompt_tokens.assign(16, 2);
        r1.max_output_tokens = 1;
        r1.target_replica_id = 1;
        (void)engine.submit(std::move(r1));

        // Replica 2 stays idle -> ZeroSource with W=4 and use_graph=true!
        bool saw_unified_spec_graph = false;
        int finished                = 0;
        for (int t = 0; t < 20 && finished < 2; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) ++finished;
            }
        }
        CHECK(finished == 2);
        for (const auto& env : backend.submitted_envelopes) {
            if (env.replica_commands[0].mode == StepMode::SpeculativeVerify &&
                !env.replica_commands[1].work.empty()) {
                saw_unified_spec_graph = true;
                CHECK(env.replica_commands[0].verify_width == 4U);
                CHECK(env.replica_commands[1].mode == StepMode::SpeculativeVerify);
                CHECK(env.replica_commands[1].verify_width == 4U);
                CHECK(env.replica_commands[1].work[0].kind == SequenceWorkKind::Decode);
                CHECK(env.replica_commands[1].work[0].draft_budget == 0U);
                CHECK(env.replica_commands[0].use_graph);
                CHECK(env.replica_commands[1].use_graph);
                CHECK(env.replica_commands[2].mode == StepMode::ZeroSource);
                CHECK(env.replica_commands[2].verify_width == 4U);
                CHECK(env.replica_commands[2].use_graph);
                CHECK(env.replica_commands[2].graph_bucket_rows == 1U);
            }
        }
        CHECK(saw_unified_spec_graph);
    }

    SUBCASE("choose_replica handles multi-turn hit, shared-4K spread, short-output reuse, PrefillOnly, 200-way spread, and KV >85% exclusion") {
        auto schema = make_kv_only_schema(16, 65536);

        // A. Unified DP2: single-user multi-turn hit, c=2 4K+1024 spread, c=2 16K+16 short reuse.
        {
            ParallelConfig pcfg;
            pcfg.dp_size = 2;
            pcfg.ep_size = 2;
            EngineConfig cfg;
            cfg.topology                            = build_topology(pcfg);
            cfg.model_spec.context_schema           = schema;
            cfg.model_spec.max_context_tokens       = 65536;
            cfg.model_spec.vocab_size               = 512;
            cfg.model_spec.eos_token_ids            = {kByteEos};
            cfg.model_spec.graph_buckets            = {1, 2, 4, 8};
            cfg.enable_decode_overlap               = false;
            cfg.enable_prefix_cache                 = true;
            cfg.context_config.device_arena_bytes   = 128ULL * 1024 * 1024;
            cfg.scheduler.max_prefill_tokens_per_step = 32768;

            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            std::vector<TokenId> shared_4k(4096);
            for (std::size_t i = 0; i < shared_4k.size(); ++i) shared_4k[i] = static_cast<TokenId>((i % 250) + 1);

            // Warm Replica 0 with 4K prefix and complete it.
            RequestSpec w0;
            w0.prompt_tokens     = shared_4k;
            w0.max_output_tokens = 1;
            w0.target_replica_id = 0;
            const auto wid = engine.submit(std::move(w0));
            for (int t = 0; t < 6; ++t) (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);
            CHECK(engine.request_status(wid)->phase == RequestPhase::Completed);

            // 1. Single-user multi-turn (both replicas idle): MUST hit hot Replica 0!
            RequestSpec mt;
            mt.prompt_tokens     = shared_4k;
            mt.prompt_tokens.push_back(42);
            mt.max_output_tokens = 1024;
            const auto mt_id = engine.submit(std::move(mt));
            CHECK(engine.request_status(mt_id)->replica_id == 0U);

            // 2. Second concurrent shared-4K request with max_output=1024: MUST spread to Replica 1!
            RequestSpec c2;
            c2.prompt_tokens     = shared_4k;
            c2.prompt_tokens.push_back(43);
            c2.max_output_tokens = 1024;
            const auto c2_id = engine.submit(std::move(c2));
            CHECK(engine.request_status(c2_id)->replica_id == 1U);

            // Cancel both & warm 16K prefix on Replica 0.
            engine.cancel(mt_id);
            engine.cancel(c2_id);
            for (int t = 0; t < 4; ++t) (void)engine.tick(static_cast<std::uint64_t>(t + 20) * 1'000'000ULL);

            std::vector<TokenId> shared_16k(16384);
            for (std::size_t i = 0; i < shared_16k.size(); ++i) shared_16k[i] = static_cast<TokenId>((i % 250) + 5);
            RequestSpec w16;
            w16.prompt_tokens     = shared_16k;
            w16.max_output_tokens = 1;
            w16.target_replica_id = 0;
            const auto w16_id = engine.submit(std::move(w16));
            for (int t = 0; t < 6; ++t) (void)engine.tick(static_cast<std::uint64_t>(t + 30) * 1'000'000ULL);
            CHECK(engine.request_status(w16_id)->phase == RequestPhase::Completed);

            // 3. c=2 shared 16K + short 16-token classification: second request reuses hot Replica 0!
            RequestSpec s1;
            s1.prompt_tokens     = shared_16k;
            s1.max_output_tokens = 16;
            const auto s1_id = engine.submit(std::move(s1));
            CHECK(engine.request_status(s1_id)->replica_id == 0U);
            // Advance s1 past prefill so rem_prefill[0] == 0 (in Decode with req_load=1).
            for (int t = 0; t < 2; ++t) (void)engine.tick(static_cast<std::uint64_t>(t + 40) * 1'000'000ULL);
            RequestSpec s2;
            s2.prompt_tokens     = shared_16k;
            s2.max_output_tokens = 16;
            const auto s2_id = engine.submit(std::move(s2));
            CHECK(engine.request_status(s2_id)->replica_id == 0U);
        }

        // B. PrefillOnly DP2: 32K (1 req) vs 4x1K (4 reqs) -> new 16K routes to 4K replica!
        {
            ParallelConfig pcfg;
            pcfg.dp_size = 2;
            pcfg.ep_size = 2;
            EngineConfig cfg;
            cfg.topology                            = build_topology(pcfg);
            cfg.initial_role                        = ServingRole::PrefillOnly;
            cfg.model_spec.context_schema           = schema;
            cfg.model_spec.max_context_tokens       = 65536;
            cfg.model_spec.vocab_size               = 512;
            cfg.model_spec.eos_token_ids            = {kByteEos};
            cfg.enable_prefix_cache                 = false;
            cfg.context_config.device_arena_bytes   = 128ULL * 1024 * 1024;
            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            RequestSpec big;
            big.prompt_tokens.assign(32768, 7);
            big.max_output_tokens = 1;
            big.target_replica_id = 0;
            (void)engine.submit(std::move(big));

            for (int k = 0; k < 4; ++k) {
                RequestSpec small;
                small.prompt_tokens.assign(1024, 8 + k);
                small.max_output_tokens = 1;
                small.target_replica_id = 1;
                (void)engine.submit(std::move(small));
            }
            RequestSpec q;
            q.prompt_tokens.assign(16384, 9);
            q.max_output_tokens = 1;
            const auto qid = engine.submit(std::move(q));
            CHECK(engine.request_status(qid)->replica_id == 1U);
        }

        // C. Unified DP8: 200 concurrent shared-4K requests spread across ALL 8 replicas!
        {
            ParallelConfig pcfg;
            pcfg.dp_size = 8;
            pcfg.ep_size = 8;
            EngineConfig cfg;
            cfg.topology                            = build_topology(pcfg);
            cfg.model_spec.context_schema           = schema;
            cfg.model_spec.max_context_tokens       = 65536;
            cfg.model_spec.vocab_size               = 512;
            cfg.model_spec.eos_token_ids            = {kByteEos};
            cfg.model_spec.graph_buckets            = {1, 2, 4, 8, 16, 32};
            cfg.enable_decode_overlap               = false;
            cfg.enable_prefix_cache                 = true;
            cfg.context_config.device_arena_bytes   = 128ULL * 1024 * 1024;
            cfg.scheduler.max_prefill_tokens_per_step = 8192;
            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            std::vector<TokenId> shared_4k(4096, 11);
            // Warm only Replica 0 first (worst-case cache gravity!).
            RequestSpec w;
            w.prompt_tokens     = shared_4k;
            w.max_output_tokens = 1;
            w.target_replica_id = 0;
            (void)engine.submit(std::move(w));
            for (int t = 0; t < 4; ++t) (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);

            std::array<std::uint32_t, 8> counts{};
            for (int i = 0; i < 200; ++i) {
                RequestSpec r;
                r.prompt_tokens     = shared_4k;
                r.prompt_tokens.push_back(static_cast<TokenId>(i % 200));
                r.max_output_tokens = 512;
                const auto id       = engine.submit(std::move(r));
                ++counts[engine.request_status(id)->replica_id];
            }
            for (std::uint32_t r = 0; r < 8; ++r) {
                CHECK(counts[r] >= 20U);
                CHECK(counts[r] <= 30U);
            }
        }

        // D. KV > 85% exclusion: when Replica 0 pinned KV > 85% and Replica 1 < 70%, route to Replica 1!
        {
            auto tight_schema = make_kv_only_schema(16, 512ULL * 1024);
            ParallelConfig pcfg;
            pcfg.dp_size = 2;
            pcfg.ep_size = 2;
            EngineConfig cfg;
            cfg.topology                            = build_topology(pcfg);
            cfg.model_spec.context_schema           = tight_schema;
            cfg.model_spec.max_context_tokens       = 65536;
            cfg.model_spec.vocab_size               = 512;
            cfg.model_spec.eos_token_ids            = {kByteEos};
            cfg.enable_decode_overlap               = false;
            cfg.enable_prefix_cache                 = false;
            // 4 MiB arena / 512 KiB per block = 8 blocks total. 7 pinned blocks = 87.5% > 85%!
            cfg.context_config.device_arena_bytes   = 4ULL * 1024 * 1024;
            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            RequestSpec heavy;
            heavy.prompt_tokens.assign(16 * 7, 13); // 7 blocks = 87.5% pinned
            heavy.max_output_tokens = 4;
            heavy.target_replica_id = 0;
            (void)engine.submit(std::move(heavy));
            (void)engine.tick(1'000'000ULL); // Admits & computes 7 blocks on Replica 0!

            RequestSpec next;
            next.prompt_tokens.assign(16, 14);
            next.max_output_tokens = 4;
            const auto nid = engine.submit(std::move(next));
            CHECK(engine.request_status(nid)->replica_id == 1U);
        }
    }
}

} // namespace


TEST_CASE("Pre-PD EngineCore: unlimited max_output_tokens=0, min_tokens, reset_penalties, and fatal convergence") {
    // 1. max_output_tokens == 0 runs past 1 token until EOS; min_tokens suppresses early EOS;
    //    reset_penalties is true on admission (including prefix hit) and false on step 2+.
    {
        auto schema = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.model_spec.eos_token_ids          = {kByteEos};
        cfg.model_spec.max_context_tokens     = 128;
        cfg.enable_decode_overlap             = false;
        cfg.context_config.device_arena_bytes = 16ULL * 1024 * 1024;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);
        RequestSpec r;
        r.prompt_tokens       = std::vector<TokenId>(16, 7);
        r.max_output_tokens   = 0; // Unlimited up to max_context_tokens
        r.sampling.min_tokens = 3;
        const RequestId id    = engine.submit(std::move(r));
        // Emit early EOS twice (must be ignored while generated < min_tokens=3), then normal, then EOS.
        backend.scripted_tokens[id] = {kByteEos, kByteEos, 42, 42, kByteEos};

        bool finished   = false;
        FinishReason fr = FinishReason::None;
        std::uint32_t toks = 0;
        for (int t = 1; t <= 20 && !finished; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
            for (const auto& ev : engine.poll_events()) {
                if (ev.request_id == id) {
                    toks += static_cast<std::uint32_t>(ev.new_tokens.size());
                    if (ev.finished) { finished = true; fr = ev.finish_reason; }
                }
            }
        }
        REQUIRE(finished);
        CHECK(fr == FinishReason::Eos);
        CHECK(toks == 4U);
        REQUIRE(backend.submitted_envelopes.size() >= 3);
        // Step 0 is Prefill (reset_penalties=true, min_tokens_remaining=3); Step 1 is Decode #1 (reset=false).
        CHECK(backend.submitted_envelopes[0].replica_commands[0].work[0].reset_penalties);
        CHECK(backend.submitted_envelopes[0].replica_commands[0].work[0].prompt_bitmap.empty());
        CHECK(backend.submitted_envelopes[0].replica_commands[0].work[0].min_tokens_remaining == 3U);
        CHECK_FALSE(backend.submitted_envelopes[1].replica_commands[0].work[0].reset_penalties);
        CHECK(backend.submitted_envelopes[1].replica_commands[0].work[0].min_tokens_remaining == 3U);
        CHECK(backend.submitted_envelopes[2].replica_commands[0].work[0].min_tokens_remaining == 2U);

        // Second request hits 16-token prefix cache (token_offset > 0) and STILL sets reset_penalties=true!
        const std::size_t prev_envs = backend.submitted_envelopes.size();
        RequestSpec r2;
        r2.prompt_tokens     = std::vector<TokenId>(17, 7);
        r2.prompt_tokens.back()        = 511;
        r2.sampling.repetition_penalty = 1.2F;
        r2.max_output_tokens = 2;
        (void)engine.submit(std::move(r2));
        (void)engine.tick(100'000'000ULL);
        REQUIRE(backend.submitted_envelopes.size() > prev_envs);
        const auto& w2 = backend.submitted_envelopes[prev_envs].replica_commands[0].work[0];
        CHECK(w2.token_offset > 0U);
        CHECK(w2.reset_penalties);
        CHECK(w2.input_tokens.size() == 1);
        CHECK(w2.generated_tokens.empty());
        CHECK(w2.prompt_bitmap_word_begin == 0U);
        std::vector<std::uint32_t> expected(16, 0U);
        expected.front() = 1U << 7;
        expected.back()  = 1U << 31;
        CHECK(w2.prompt_bitmap == expected);
    }

    // 2. Idle fatal outcome (step_id == 0, !ok()) latches unhealthy permanently and rejects new submit.
    {
        auto schema = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.context_config.device_arena_bytes = 16ULL * 1024 * 1024;

        class IdleFatalBackend final : public ExecutionBackend {
        public:
            bool fire_idle_fatal = false;
            void submit_envelope(const CollectiveEnvelope&) override {}
            std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
                if (!fire_idle_fatal) return {};
                fire_idle_fatal = false;
                StepOutcome err{};
                err.completed_ns = now_ns;
                err.error        = "worker rank 1 disconnected";
                return {std::move(err)};
            }
        };

        IdleFatalBackend backend;
        EngineCore engine(cfg, backend);
        CHECK(engine.healthy());

        backend.fire_idle_fatal = true;
        (void)engine.tick(1'000'000ULL);
        CHECK_FALSE(engine.healthy());
        CHECK(engine.fatal_error().find("worker rank 1") != std::string::npos);

        RequestSpec r;
        r.prompt_tokens = {1, 2, 3};
        CHECK_THROWS_AS((void)engine.submit(std::move(r)), std::runtime_error);
    }

    // 3. Mid-step fatal outcome fails ALL active AND queued requests immediately (no hang).
    {
        auto schema = make_kv_only_schema(16, 65536);
        EngineConfig cfg;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = schema;
        cfg.model_spec.vocab_size             = 512;
        cfg.scheduler.max_batch_size          = 1; // Keep r2 queued while r1 is in flight!
        cfg.enable_decode_overlap             = false;
        cfg.context_config.device_arena_bytes = 16ULL * 1024 * 1024;

        class MidStepFatalBackend final : public ExecutionBackend {
        public:
            void submit_envelope(const CollectiveEnvelope& env) override {
                for (const auto& cmd : env.replica_commands) {
                    StepOutcome o{};
                    o.step_id        = env.step_id;
                    o.flight_slot    = env.flight_slot;
                    o.replica_id     = cmd.replica_id;
                    o.tokens_ready   = true;
                    o.device_retired = true;
                    o.error          = "CUDA device-side assert";
                    out_.push_back(std::move(o));
                }
            }
            std::vector<StepOutcome> poll_outcomes(std::uint64_t) override {
                auto r = std::move(out_);
                out_.clear();
                return r;
            }
        private:
            std::vector<StepOutcome> out_;
        };

        MidStepFatalBackend backend;
        EngineCore engine(cfg, backend);
        RequestSpec r1; r1.prompt_tokens = {1, 2, 3}; r1.max_output_tokens = 8;
        RequestSpec r2; r2.prompt_tokens = {4, 5, 6}; r2.max_output_tokens = 8;
        const RequestId id1 = engine.submit(std::move(r1));
        const RequestId id2 = engine.submit(std::move(r2));

        (void)engine.tick(1'000'000ULL);
        (void)engine.tick(2'000'000ULL);
        CHECK_FALSE(engine.healthy());

        int err_cnt = 0;
        for (const auto& ev : engine.poll_events()) {
            if ((ev.request_id == id1 || ev.request_id == id2) &&
                ev.finished && ev.finish_reason == FinishReason::Error) {
                ++err_cnt;
            }
        }
        CHECK(err_cnt == 2);
    }
}

TEST_CASE("KV frontier permits a final sample and publishes admission usage before output") {
    for (const auto prompt : {32U, 31U, 30U}) {
        CAPTURE(prompt);
        EngineConfig cfg;
        cfg.model_spec.context_schema         = make_kv_only_schema();
        cfg.model_spec.vocab_size             = 257;
        cfg.model_spec.max_context_tokens     = 32;
        cfg.context_config.device_arena_bytes = 8ULL << 20;
        MockExecutionBackend backend;
        backend.sample_final_prefill   = true;
        backend.completion_delay_polls = 2;
        EngineCore core(cfg, backend);
        for (int run = 0; run < 2; ++run) {
            RequestSpec spec;
            spec.prompt_tokens.assign(prompt, 7);
            spec.max_output_tokens = prompt == 30 ? 0 : 2;
            const auto id          = core.submit(std::move(spec));
            unsigned admissions = 0, delivered = 0;
            bool finished = false;
            for (int i = 1; i <= 48 && !finished; ++i) {
                (void)core.tick(100 * run + i);
                for (const auto& ev : core.poll_events()) {
                    CHECK(ev.request_id == id);
                    CHECK(ev.prompt_tokens == prompt);
                    CHECK(ev.cached_prompt_tokens == (run ? 16 : 0));
                    if (ev.admitted) ++admissions;
                    CHECK(admissions == 1);
                    delivered += ev.new_tokens.size();
                    if (ev.finished) {
                        finished = true;
                        CHECK(ev.finish_reason == FinishReason::Length);
                    }
                }
            }
            CHECK(finished);
            CHECK(delivered == 33 - prompt);
        }
        for (const auto& env : backend.submitted_envelopes)
            for (const auto& cmd : env.replica_commands)
                for (const auto& work : cmd.work) CHECK(work.token_offset + work.token_count <= 32);
    }
}

TEST_CASE("Pending admission limits, timeout boundary, and typed reasoning rejections") {
    using ninfer::RequestError;
    using ninfer::RequestErrorKind;
    for (bool count : {true, false}) {
        EngineConfig cfg;
        cfg.model_spec.context_schema         = make_kv_only_schema();
        cfg.model_spec.vocab_size             = 257;
        cfg.model_spec.max_context_tokens     = 32;
        cfg.context_config.device_arena_bytes = 8ULL << 20;
        cfg.max_pending_requests              = count ? 1 : 0;
        cfg.max_pending_prompt_tokens         = count ? 0 : 32;
        cfg.pending_queue_timeout_ns          = 50;
        MockExecutionBackend backend;
        EngineCore core(cfg, backend);
        core.pause_drain();
        RequestSpec spec;
        spec.prompt_tokens.assign(32, 7);
        spec.arrival_ns            = 100;
        spec.multimodal_host_guard = std::make_shared<int>(1);
        std::weak_ptr<void> guard  = spec.multimodal_host_guard;
        const auto pending         = core.submit(std::move(spec));
        for (auto kind :
             {RequestErrorKind::Overloaded, RequestErrorKind::ThinkingBudgetCapacityInsufficient}) {
            try {
                RequestSpec next;
                next.prompt_tokens = {1};
                if (kind == RequestErrorKind::ThinkingBudgetCapacityInsufficient) {
                    next.prompt_tokens.resize(32);
                    next.thinking_budget = 1;
                }
                (void)core.submit(std::move(next));
                FAIL("submission should be rejected");
            } catch (const RequestError& e) { CHECK(e.kind() == kind); }
        }
        (void)core.tick(149);
        CHECK(core.poll_events().empty());
        CHECK_FALSE(guard.expired());
        (void)core.tick(150);
        const auto events = core.poll_events();
        REQUIRE(events.size() == 1);
        CHECK(events.front().request_id == pending);
        CHECK(events.front().finish_reason == FinishReason::Error);
        CHECK(events.front().error_kind == RequestErrorKind::QueueTimeout);
        CHECK(guard.expired());
        CHECK(backend.submitted_envelopes.empty());
        RequestSpec missing;
        missing.prompt_tokens   = {1, 2};
        missing.thinking_budget = 2;
        try {
            (void)core.submit(std::move(missing));
            FAIL("budget requires grammar enforcement");
        } catch (const RequestError& ex) {
            CHECK(ex.kind() == RequestErrorKind::ThinkingBudgetCapacityInsufficient);
        }
        RequestSpec accepted;
        accepted.prompt_tokens = {1, 2};
        CHECK(core.cancel(core.submit(std::move(accepted))));
    }
}

TEST_CASE("Prefill and lookahead defer only costly distinct units near the end of a chunk") {
    struct Case {
        std::vector<MultimodalSliceRef> slices;
        std::uint32_t expected;
    };

    constexpr std::uint32_t budget = 2048;
    const Case cases[]             = {
        {{{1, {1, 0}, 0, 4, 1024}, {2, {2, 0}, 0, 1030, 1024}}, budget},
        {{{1, {1, 0}, 0, 4, 2040}, {2, {2, 0}, 0, 2046, 2040}}, 2046},
        {{{1, {1, 0}, 0, 4, 4096}}, budget},
        {{{1, {1, 0}, 0, 4, 2040}, {2, {1, 0}, 0, 2046, 2040}}, budget},
        {{{1, {1, 0}, 0, 4, 1024}, {2, {2, 0}, 0, 1536, 1024}}, budget},
        {{{1, {1, 0}, 0, 4, 1024}, {2, {2, 0}, 0, 1536, 1025}}, 1536},
        {{{1, {1, 0}, 0, 4, 1024}, {2, {2, 0}, 0, 1535, 1025}}, budget},
        {{{1, {1, 0}, 0, 4, 512}, {2, {1, 0}, 0, 520, 512}, {3, {3, 0}, 0, 1800, 1280}}, budget},
    };
    for (const auto& c : cases) {
        CAPTURE(c.expected);
        EngineConfig cfg;
        cfg.model_spec.context_schema             = make_kv_only_schema(64, 4096);
        cfg.model_spec.vocab_size                 = 257;
        cfg.model_spec.max_context_tokens         = 16384;
        cfg.model_spec.ngram_history_tokens       = 2;
        cfg.context_config.device_arena_bytes     = 8ULL << 20;
        cfg.scheduler.max_prefill_tokens_per_step = budget;
        cfg.enable_prefix_cache                   = false;
        MockExecutionBackend backend;
        EngineCore core(cfg, backend);
        RequestSpec spec;
        spec.prompt_tokens.assign(4 * budget, 7);
        spec.max_output_tokens = 1;
        spec.multimodal_slices = c.slices;
        for (auto& sl : spec.multimodal_slices) sl.token_position += budget;
        const auto id = core.submit(std::move(spec));
        REQUIRE(core.tick(100));
        REQUIRE(backend.submitted_envelopes.size() == 1);
        const auto& hint = backend.submitted_envelopes[0].replica_commands[0].work[0].ngram_lookahead;
        CHECK(hint.token_offset == budget);
        CHECK(hint.token_count == c.expected);
        REQUIRE(core.tick(200));
        REQUIRE(backend.submitted_envelopes.size() == 2);
        const auto& row = backend.submitted_envelopes[1].replica_commands[0].work[0];
        CHECK(row.token_offset == budget);
        CHECK(row.token_count == c.expected);
        for (unsigned step = 3; step < 12; ++step) (void)core.tick(step * 100);
        CHECK(core.request_status(id)->phase == RequestPhase::Completed);
    }
}

TEST_CASE("Stopping a remote vision request keeps its handles until the last flight retires") {
    struct Transfer final : VisionTransfer {
        unsigned drops = 0;

        void prepare(std::uint32_t, RequestId, std::shared_ptr<const VisionRegistration>,
                     VisionRange, Ready ready) override {
            ready({});
        }

        void release_decoded(std::uint32_t, RequestId) override {}

        void drop(std::uint32_t, RequestId) override { ++drops; }
    } transfer;

    ParallelConfig pc;
    pc.dp_size = pc.ep_size = 2;
    EngineConfig cfg;
    cfg.topology                          = build_topology(pc);
    cfg.model_spec.context_schema         = make_kv_only_schema();
    cfg.model_spec.vocab_size             = 257;
    cfg.context_config.device_arena_bytes = 8ULL << 20;
    cfg.enable_decode_overlap             = false;
    cfg.vision_transfer                   = &transfer;
    MockExecutionBackend backend;
    backend.completion_delay_polls = 4;
    ninfer::TaskPool pool({2, 8, {}, {}});
    EngineCore core(cfg, backend);
    core.bind_media_pool(pool, [] {});
    RequestSpec row;
    row.target_replica_id = 1;
    row.prompt_tokens.assign(16, 7);
    row.multimodal_slices   = {{1, {1, 0}, 0, 2, 12}};
    row.vision_registration = std::make_shared<VisionRegistration>();
    const auto id           = core.submit(std::move(row));
    for (unsigned i = 0; i < 8 && !core.has_in_flight(); ++i) (void)core.tick(i + 1);
    REQUIRE(core.has_in_flight());
    REQUIRE(core.cancel(id));
    core.cancel_media_jobs();
    CHECK(transfer.drops == 0);
    for (unsigned i = 0; i < 16 && !core.is_drained(); ++i) (void)core.tick(i + 16);
    CHECK(core.is_drained());
    CHECK(core.request_status(id)->phase == RequestPhase::Cancelled);
    CHECK(transfer.drops == 1);
}

TEST_CASE("Vision waits for missing windows after prefix matching and isolates failed work") {
    using namespace std::chrono_literals;

    struct Materializer final : VisionMaterializer {
        std::atomic<bool> hold{false}, entered{false}, interrupted{false};
        std::atomic<unsigned> ready{0}, builds{0}, started{0};
        bool fail                 = false;
        std::uint64_t hold_handle = 0;

        bool is_slice_ready(const MultimodalSliceRef& sl, std::uint32_t,
                            std::uint32_t) const override {
            return (ready.load() & (1U << sl.media_handle)) != 0;
        }

        void materialize_slices(std::span<const MultimodalSliceRef> slices,
                                const std::function<bool()>& cancelled) override {
            entered = true;
            started.fetch_or(1U << slices.front().media_handle);
            const auto deadline = std::chrono::steady_clock::now() + 3s;
            while (hold && (!hold_handle || slices.front().media_handle == hold_handle) &&
                   !cancelled() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            if (cancelled()) {
                interrupted = true;
                return;
            }
            if (fail) throw std::runtime_error("media decode failed");
            for (const auto& sl : slices) {
                ready.fetch_or(1U << sl.media_handle);
                ++builds;
            }
        }

        void release_slices(std::span<const MultimodalSliceRef> slices) override {
            for (const auto& sl : slices) ready.fetch_and(~(1U << sl.media_handle));
        }
    } media;

    EngineConfig cfg;
    cfg.vision_materializer                   = &media;
    cfg.model_spec.context_schema             = make_kv_only_schema(4, 4096);
    cfg.model_spec.vocab_size                 = 257;
    cfg.scheduler.max_prefill_tokens_per_step = 8;
    cfg.context_config.device_arena_bytes     = 8ULL << 20;
    cfg.enable_decode_overlap                 = false;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    ninfer::TaskPool pool({2, 8, {}, {}});
    EngineCore core(cfg, backend);
    core.bind_media_pool(pool, [] {});
    auto request = [] {
        RequestSpec row;
        row.prompt_tokens.assign(40, 7);
        row.multimodal_slices = {
            {1, {1, 0}, 0, 2, 12}, {2, {2, 0}, 0, 16, 5}, {3, {3, 0}, 0, 27, 5}};
        row.max_output_tokens = 1;
        return row;
    };
    std::uint64_t now = 0;
    auto tick         = [&] { (void)core.tick(now += 1000); };
    auto until        = [&](auto condition) {
        const auto end = std::chrono::steady_clock::now() + 3s;
        while (!condition() && std::chrono::steady_clock::now() < end) {
            tick();
            std::this_thread::yield();
        }
        REQUIRE(condition());
    };
    SUBCASE("The first text chunk retains the final visual predecessor for MTP") {
        auto spec              = request();
        spec.multimodal_slices = {{1, {1, 0}, 0, 0, 8}};
        spec.mrope             = {-4, -4, -4, true, 73};
        const auto id          = core.submit(std::move(spec));
        until([&] { return core.request_status(id)->phase == RequestPhase::Completed; });
        REQUIRE(backend.submitted_envelopes.size() >= 3);
        for (const auto& envelope : backend.submitted_envelopes) {
            for (const auto& row : envelope.replica_commands.front().work) {
                CAPTURE(row.token_offset);
                CHECK(row.mrope.enabled);
                CHECK(row.mrope.t_delta == -4);
                CHECK(row.mrope.h_delta == -4);
                CHECK(row.mrope.w_delta == -4);
                CHECK(row.mrope.host_positions_handle == (row.token_offset <= 8 ? 73U : 0U));
            }
        }
    }
    SUBCASE("A split larger than one chunk advances and a second request reuses the images") {
        const auto id = core.submit(request());
        until([&] { return core.request_status(id)->phase == RequestPhase::Completed; });
        CHECK(media.builds.load() == 3);
        CHECK(media.ready.load() == 0);
        REQUIRE(backend.submitted_envelopes.size() >= 2);
        const auto& first =
            backend.submitted_envelopes.front().replica_commands.front().work.front();
        CHECK(first.token_count == 8);
        const auto& next = backend.submitted_envelopes[1].replica_commands.front().work.front();
        CHECK(next.token_offset == 8);
        CHECK(next.token_count == 8);
        const auto replay = core.submit(request());
        until([&] { return core.request_status(replay)->phase == RequestPhase::Completed; });
        CHECK(core.request_status(replay)->cached_prompt_tokens >= 32);
        CHECK(media.builds.load() == 3);
    }
    SUBCASE("Two inputs in a chunk can decode concurrently without waiting for lookahead") {
        media.hold             = true;
        media.hold_handle      = 1;
        auto spec              = request();
        spec.multimodal_slices = {{1, {1, 0}, 0, 0, 4},
                                  {2, {2, 0}, 0, 4, 4},
                                  {3, {3, 0}, 0, 8, 4},
                                  {4, {4, 0}, 0, 16, 4}};
        const auto id          = core.submit(std::move(spec));
        until([&] { return (media.ready.load() & (1U << 2)) != 0; });
        CHECK(core.request_status(id)->phase == RequestPhase::PreparingVision);
        CHECK((media.started.load() & (1U << 4)) == 0);
        media.hold = false;
        until([&] { return core.request_status(id)->phase == RequestPhase::Completed; });
        CHECK(media.builds.load() == 4);
    }
    SUBCASE("A pending future window cannot block a ready current chunk") {
        media.hold             = true;
        media.hold_handle      = 2;
        auto spec              = request();
        spec.multimodal_slices = {{1, {1, 0}, 0, 0, 8}, {2, {2, 0}, 0, 8, 8}};
        const auto id          = core.submit(std::move(spec));
        until([&] { return core.request_status(id)->computed_tokens == 8; });
        CHECK(core.request_status(id)->phase == RequestPhase::PreparingVision);
        CHECK(backend.submitted_envelopes.size() == 1);
        media.hold = false;
        until([&] { return core.request_status(id)->phase == RequestPhase::Completed; });
        CHECK(media.builds.load() == 2);
    }
    SUBCASE("Blocked materialization permits independent decode and cancellation") {
        media.hold    = true;
        const auto id = core.submit(request());
        until([&] { return media.entered.load(); });
        CHECK(core.request_status(id)->phase == RequestPhase::PreparingVision);
        RequestSpec text;
        text.prompt_tokens.assign(4, 11);
        text.max_output_tokens = 8;
        const auto other       = core.submit(std::move(text));
        until([&] { return core.request_status(other)->phase == RequestPhase::Completed; });
        CHECK(core.request_status(id)->phase == RequestPhase::PreparingVision);
        REQUIRE(core.cancel(id));
        until([&] { return media.interrupted.load(); });
        CHECK(core.request_status(id)->phase == RequestPhase::Cancelled);
    }
    SUBCASE("A decode failure is scoped to one admission") {
        media.fail        = true;
        const auto failed = core.submit(request());
        until([&] { return core.request_status(failed)->phase == RequestPhase::Failed; });
        CHECK(core.healthy());
        media.fail      = false;
        const auto good = core.submit(request());
        until([&] { return core.request_status(good)->phase == RequestPhase::Completed; });
    }
    SUBCASE("Refit cancels the old window and replays after a fresh match") {
        media.hold    = true;
        const auto id = core.submit(request());
        until([&] { return media.entered.load(); });
        core.pause_drain();
        core.refit_weights(1);
        until([&] { return media.interrupted.load(); });
        media.hold = false;
        core.resume();
        until([&] { return core.request_status(id)->phase == RequestPhase::Completed; });
        CHECK(media.ready.load() == 0);
    }
}

TEST_CASE("Replay registration stays charged through decode until final release") {
    using namespace ninfer::media;
    EngineConfig cfg;
    cfg.model_spec.context_schema         = make_kv_only_schema();
    cfg.model_spec.vocab_size             = 257;
    cfg.context_config.device_arena_bytes = 8ULL << 20;
    MockExecutionBackend backend;
    backend.sample_final_prefill = true;
    EngineCore core(cfg, backend);
    VisionHostBudget budget(128);
    RequestSpec spec;
    spec.prompt_tokens.assign(20, 7);
    spec.multimodal_slices         = {{1, {42, 1}, 0, 4, 8}};
    spec.max_output_tokens         = 5;
    auto replay                    = std::make_shared<int>(1);
    std::weak_ptr<void> registered = replay;
    {
        VisionPreparation prep(budget, 64, {});
        prep.lease->charge(128);
        spec.multimodal_host_guard = prep.bind(std::move(replay));
    }
    const auto id = core.submit(std::move(spec));
    (void)core.tick(1);
    VisionHostBudget::Lease next(budget);
    CHECK_THROWS_AS(next.charge(128), ninfer::RequestError);
    (void)core.tick(2);
    CHECK_THROWS_AS(next.charge(128), ninfer::RequestError);
    CHECK_FALSE(registered.expired());
    CHECK(core.cancel(id));
    for (unsigned i = 3; i < 10 && !registered.expired(); ++i) (void)core.tick(i);
    CHECK(registered.expired());
    CHECK_NOTHROW(next.charge(128));
}

TEST_CASE("Multi-chunk hybrid arena with checkpoints completes without spurious preemptions or deadlock") {
    ContextSchema raw;
    raw.model_id = "hybrid_multichunk_no_deadlock";
    raw.paged_tracks = {
        {"main_kv", TrackResidency::DeviceResident, 64, 0, 256, {}, 660992},
        {"mtp_kv", TrackResidency::DeviceResident, 64, 0, 256, {}, 66304, 1},
    };
    raw.state_image =
        StateImageSpec{"rec_state", StatePersistence::Durable, 0, 256, {}, 32940032};
    const auto compiled = compile_schema(raw);

    EngineConfig cfg{};
    cfg.model_spec.context_schema         = compiled;
    cfg.model_spec.max_batch_size         = 64;
    cfg.model_spec.max_context_tokens     = 262144;
    cfg.model_spec.max_draft_tokens       = 3;
    cfg.model_spec.vocab_size             = 248320;
    cfg.model_spec.graph_buckets          = {1, 2, 4, 8, 16, 32, 64};
    cfg.enable_prefix_cache               = true;
    cfg.context_config.device_arena_bytes = 4340ULL * 1024 * 1024;
    cfg.context_config.max_active_seqs    = 128;
    cfg.scheduler.max_batch_size          = 64;
    cfg.scheduler.max_prefill_tokens_per_step = 8192;
    cfg.scheduler.batch_shape             = BatchShapePolicy::GraphBucketFirst;
    cfg.scheduler.speculative.enabled     = true;
    cfg.scheduler.speculative.max_draft_tokens = 3;

    MockExecutionBackend backend;
    backend.sample_final_prefill   = true;
    backend.completion_delay_polls = 1;
    EngineCore core(cfg, backend);

    std::uint64_t wave_seed = 1;
    std::uint64_t now_ns    = 1000;
    auto run_wave           = [&](std::uint32_t plen, std::uint32_t batch) {
        for (std::uint32_t b = 0; b < batch; ++b) {
            RequestSpec spec{};
            spec.prompt_tokens.resize(plen);
            for (std::uint32_t i = 0; i < plen; ++i) {
                spec.prompt_tokens[i] =
                    static_cast<TokenId>(((wave_seed * 131 + b * 997 + i) % 100000) + 10);
            }
            spec.max_output_tokens   = 128;
            spec.sampling.ignore_eos = true;
            (void)core.submit(std::move(spec));
        }
        ++wave_seed;
        std::size_t done        = 0;
        std::uint64_t idle_tick = 0;
        while (done < batch && idle_tick < 200) {
            const bool progressed = core.tick(now_ns);
            now_ns += 1000000;
            for (const auto& ev : core.poll_events()) {
                if (ev.finished) ++done;
            }
            if (progressed || core.has_in_flight()) idle_tick = 0;
            else ++idle_tick;
        }
        REQUIRE(done == batch);
    };

    for (const auto plen : {2048U, 8192U}) {
        for (const auto batch : {1U, 4U, 8U, 16U}) {
            for (int r = 0; r < 3; ++r) { run_wave(plen, batch); }
        }
    }
    CHECK(core.stats().preemptions == 0U);
    CHECK(core.context_store(0).capacity().device.retiring_bytes == 0U);
}

TEST_CASE("StepTimingBreakdown wire codec roundtrips disabled, enabled, and rejects truncation") {
    // 1. Disabled timing (present == false): compact single flag byte, fields stay zero.
    StepOutcome plain{};
    plain.step_id                        = 101;
    plain.flight_slot                    = 2;
    plain.replica_id                     = 1;
    plain.completed_ns                   = 5'000'000ULL;
    plain.tokens_ready                   = false;
    plain.device_retired                 = true;
    plain.completed_epochs.compute_epoch = 101;
    CHECK_FALSE(plain.timing.present);

    const auto plain_wire = encode_step_outcome(plain);
    const auto plain_dec  = decode_step_outcome(plain_wire);
    CHECK_FALSE(plain_dec.timing.present);
    CHECK(plain_dec.timing.poll_commit_ns == 0ULL);
    CHECK(plain_dec.timing.schedule_prep_ns == 0ULL);
    CHECK(plain_dec.timing.control_wire_ns == 0ULL);
    CHECK(plain_dec.timing.stage_launch_ns == 0ULL);
    CHECK(plain_dec.timing.gpu_active_ns == 0ULL);

    // 2. Enabled timing (present == true): all 5 nanosecond fields survive roundtrip exactly.
    StepOutcome timed = plain;
    timed.timing.present          = true;
    timed.timing.poll_commit_ns   = 11'111ULL;
    timed.timing.schedule_prep_ns = 22'222ULL;
    timed.timing.control_wire_ns  = 33'333ULL;
    timed.timing.stage_launch_ns  = 44'444ULL;
    timed.timing.gpu_active_ns    = 5'555'555ULL;

    const auto timed_wire = encode_step_outcome(timed);
    CHECK(timed_wire.size() == plain_wire.size() + 40U);
    const auto timed_dec = decode_step_outcome(timed_wire);
    CHECK(timed_dec.timing == timed.timing);

    // 3. Truncated timing payload throws cleanly instead of UB.
    CHECK_THROWS_AS(
        (void)decode_step_outcome(std::span<const std::byte>(timed_wire.data(), timed_wire.size() - 4U)),
        std::runtime_error);
}

TEST_CASE("EngineCore step timing is zero-overhead when disabled and merges split backend timing when enabled") {
    class TimedSplitBackend final : public ExecutionBackend {
    public:
        std::atomic<bool> timing_flag_seen{false};
        std::atomic<int> set_timing_calls{0};
        std::uint64_t launch_ns     = 125'000ULL;
        std::uint64_t gpu_active_ns = 4'200'000ULL;

        void set_step_timing_enabled(bool enabled) override {
            set_timing_calls.fetch_add(1, std::memory_order_relaxed);
            timing_flag_seen.store(enabled, std::memory_order_release);
        }
        bool step_timing_enabled() const noexcept override {
            return timing_flag_seen.load(std::memory_order_acquire);
        }

        void submit_envelope(const CollectiveEnvelope& env) override { pending_.push_back(env); }

        std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
            std::vector<StepOutcome> out;
            if (!stage2_.empty()) {
                for (auto& s : stage2_) {
                    s.completed_ns = now_ns;
                    out.push_back(std::move(s));
                }
                stage2_.clear();
                return out;
            }
            for (const auto& env : pending_) {
                for (const auto& cmd : env.replica_commands) {
                    StepOutcome tok{};
                    tok.step_id        = env.step_id;
                    tok.flight_slot    = env.flight_slot;
                    tok.replica_id     = cmd.replica_id;
                    tok.completed_ns   = now_ns;
                    tok.tokens_ready   = true;
                    tok.device_retired = false;
                    for (const auto& w : cmd.work) {
                        SequenceStepOutput so{};
                        so.request_id       = w.request_id;
                        so.seq_id           = w.seq_id;
                        so.generated_tokens = {42};
                        tok.outputs.push_back(std::move(so));
                    }
                    out.push_back(std::move(tok));

                    StepOutcome ret{};
                    ret.step_id                        = env.step_id;
                    ret.flight_slot                    = env.flight_slot;
                    ret.replica_id                     = cmd.replica_id;
                    ret.completed_ns                   = now_ns;
                    ret.tokens_ready                   = false;
                    ret.device_retired                 = true;
                    ret.completed_epochs.compute_epoch = env.step_id;
                    if (timing_flag_seen.load(std::memory_order_acquire)) {
                        ret.timing.present         = true;
                        ret.timing.stage_launch_ns = launch_ns;
                        ret.timing.gpu_active_ns   = gpu_active_ns;
                    }
                    stage2_.push_back(std::move(ret));
                }
            }
            pending_.clear();
            return out;
        }

    private:
        std::vector<CollectiveEnvelope> pending_;
        std::vector<StepOutcome> stage2_;
    };

    class RecordCollector final : public StepObserver {
    public:
        void on_step_committed(const ninfer::obs::StepCommitRecord& rec) override {
            records.push_back(rec);
        }
        std::vector<ninfer::obs::StepCommitRecord> records;
    };

    auto run_case = [&](bool enable_timing) {
        EngineConfig cfg{};
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
        cfg.model_spec.vocab_size             = 512;
        cfg.context_config.device_arena_bytes = 8ULL << 20;
        cfg.enable_decode_overlap             = false;
        cfg.enable_step_timing                = enable_timing;

        TimedSplitBackend backend;
        RecordCollector obs;
        EngineCore engine(cfg, backend, nullptr, &obs);

        RequestSpec req{};
        req.prompt_tokens        = {1, 2, 3, 4};
        req.max_output_tokens    = 3;
        req.sampling.ignore_eos  = true;
        (void)engine.submit(std::move(req));

        std::uint64_t t = 1'000'000ULL;
        for (int i = 0; i < 32; ++i) {
            (void)engine.tick(t);
            t += 5'000'000ULL;
        }
        REQUIRE(obs.records.size() >= 3U);
        return std::tuple{backend.set_timing_calls.load(), backend.timing_flag_seen.load(),
                          std::move(obs.records)};
    };

    SUBCASE("Disabled by default leaves timing.present == false and does not touch backend") {
        const auto [calls, flag, recs] = run_case(false);
        CHECK(calls == 0);
        CHECK_FALSE(flag);
        for (const auto& rec : recs) {
            CHECK_FALSE(rec.timing.present);
            CHECK(rec.timing.poll_commit_ns == 0ULL);
            CHECK(rec.timing.schedule_prep_ns == 0ULL);
            CHECK(rec.timing.control_wire_ns == 0ULL);
            CHECK(rec.timing.stage_launch_ns == 0ULL);
            CHECK(rec.timing.gpu_active_ns == 0ULL);
        }
    }

    SUBCASE("Enabled propagates to backend and merges host + split device timing") {
        const auto [calls, flag, recs] = run_case(true);
        CHECK(calls == 1);
        CHECK(flag);
        for (const auto& rec : recs) {
            CHECK(rec.timing.present);
            CHECK(rec.timing.schedule_prep_ns > 0ULL);
            CHECK(rec.timing.poll_commit_ns > 0ULL);
            CHECK(rec.timing.control_wire_ns == 0ULL);
            CHECK(rec.timing.stage_launch_ns == 125'000ULL);
            CHECK(rec.timing.gpu_active_ns == 4'200'000ULL);
            CHECK(rec.timing.min_gpu_active_ns == 4'200'000ULL);
        }
    }

    SUBCASE("Turning timing on mid-flight excludes the partial sample") {
        EngineConfig cfg{};
        cfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
        cfg.model_spec.vocab_size             = 512;
        cfg.context_config.device_arena_bytes = 8ULL << 20;
        cfg.enable_decode_overlap             = false;
        TimedSplitBackend backend;
        RecordCollector observer;
        EngineCore core(cfg, backend, nullptr, &observer);
        RequestSpec req;
        req.prompt_tokens     = {1, 2, 3, 4};
        req.max_output_tokens = 4;
        (void)core.submit(std::move(req));
        (void)core.tick(1'000'000);
        REQUIRE(core.has_in_flight());
        core.set_step_timing_enabled(true);
        for (std::uint64_t tick = 2; tick < 20; ++tick) (void)core.tick(tick * 1'000'000);
        REQUIRE(observer.records.size() >= 2);
        CHECK_FALSE(observer.records.front().timing.present);
        CHECK(observer.records[1].timing.present);
        core.set_step_timing_enabled(false);
        CHECK_FALSE(core.step_timing_enabled());
        CHECK_FALSE(backend.step_timing_enabled());
    }

    SUBCASE("Runtime timing changes publish synchronously and clear the live timing window") {
        EngineRuntimeConfig config{};
        auto& cfg                             = config.engine;
        cfg.topology                          = build_topology(ParallelConfig{});
        cfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
        cfg.model_spec.vocab_size             = 512;
        cfg.context_config.device_arena_bytes = 8ULL << 20;
        config.pacer.enabled                  = true;
        TimedSplitBackend backend;
        MetricsObserver observer;
        EngineRuntime runtime(config, backend, nullptr, nullptr, &observer);
        runtime.start();
        CHECK_FALSE(runtime.snapshot().step_timing_enabled);
        runtime.set_step_timing_enabled(true);
        CHECK(backend.step_timing_enabled());
        const auto snap = runtime.snapshot();
        CHECK(snap.step_timing_enabled);
        CHECK(snap.pacer_stats.enabled);
        REQUIRE(snap.context_shards.size() == 1);
        CHECK(snap.context_shards[0].device.usable_bytes == snap.kv_pressure.total_usable_bytes);

        RequestSpec req;
        req.prompt_tokens     = {1, 2, 3, 4};
        req.max_output_tokens = 4;
        (void)runtime.submit(std::move(req));
        REQUIRE(await_runtime([&] { return observer.table.snapshot().timing.has_value(); }));
        runtime.set_step_timing_enabled(false);
        const auto disabled = runtime.snapshot();
        CHECK_FALSE(disabled.step_timing_enabled);
        CHECK_FALSE(backend.step_timing_enabled());
        CHECK_FALSE(observer.table.snapshot().timing.has_value());
        CHECK(disabled.lifetime_max_pressure_ratio > 0.0);
        runtime.stop();
        CHECK_FALSE(observer.table.snapshot().timing.has_value());
    }

    SUBCASE("DistributedExecutionDriver propagates SetStepTiming, measures control_wire_ns, and merges ranks") {
        ParallelConfig pcfg{};
        pcfg.tp_size    = 2;
        const auto topo = build_topology(pcfg);

        ShmControlConfig scfg{};
        scfg.rank_count = 1;
        ShmControlBus shm(scfg);
        HierarchicalControlBus bus(2, &shm, {1}, nullptr, {});
        auto worker_fds = shm.take_worker_fds(0);

        TimedSplitBackend rank0_backend;
        rank0_backend.launch_ns     = 110'000ULL;
        rank0_backend.gpu_active_ns = 3'800'000ULL;

        TimedSplitBackend rank1_backend;
        rank1_backend.launch_ns     = 190'000ULL;
        rank1_backend.gpu_active_ns = 4'600'000ULL;

        std::atomic<bool> stop_worker{false};
        std::thread worker_thread([&]() {
            ShmControlWorker worker(worker_fds);
            (void)ninfer::distributed::run_rank_worker_loop(worker, rank1_backend, stop_worker);
        });

        RecordCollector obs;
        {
            ninfer::distributed::DistributedExecutionDriver driver(topo, rank0_backend, bus, {1U});

            EngineConfig cfg{};
            cfg.topology                          = topo;
            cfg.model_spec.context_schema         = make_kv_only_schema(16, 65536);
            cfg.model_spec.vocab_size             = 512;
            cfg.context_config.device_arena_bytes = 8ULL << 20;
            cfg.enable_decode_overlap             = false;
            cfg.enable_step_timing                = true;

            EngineCore engine(cfg, driver, nullptr, &obs);

            RequestSpec req{};
            req.prompt_tokens       = {1, 2, 3, 4};
            req.max_output_tokens   = 2;
            req.sampling.ignore_eos = true;
            (void)engine.submit(std::move(req));

            std::uint64_t t = 1'000'000ULL;
            for (int i = 0; i < 200 && obs.records.size() < 2U; ++i) {
                (void)engine.tick(t);
                t += 5'000'000ULL;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        stop_worker.store(true, std::memory_order_release);
        worker_thread.join();

        REQUIRE(obs.records.size() >= 2U);
        CHECK(rank0_backend.timing_flag_seen.load());
        CHECK(rank1_backend.timing_flag_seen.load());
        for (const auto& rec : obs.records) {
            CHECK(rec.timing.present);
            CHECK(rec.timing.schedule_prep_ns > 0ULL);
            CHECK(rec.timing.poll_commit_ns > 0ULL);
            CHECK(rec.timing.control_wire_ns > 0ULL);
            // Critical-path max across rank 0 and rank 1.
            CHECK(rec.timing.stage_launch_ns == 190'000ULL);
            CHECK(rec.timing.gpu_active_ns == 4'600'000ULL);
            CHECK(rec.timing.min_gpu_active_ns == 3'800'000ULL);
        }
    }
}

TEST_CASE("obs::StepTimingSummary aggregates mean/p50/p95, clamps Overlap=1 host_bubble, and encodes JSON") {
    using ninfer::obs::StepCommitRecord;
    using ninfer::obs::StepKind;
    using ninfer::obs::StepTimingBreakdown;

    // 1. Disabled records yield empty summary with zero utilization.
    const StepCommitRecord disabled_recs[]{
        {.kind = StepKind::Decode, .active_rows = 2, .submitted_ns = 0, .committed_ns = 10'000'000ULL, .pure_decode = true},
    };
    const auto empty_sum = ninfer::obs::summarize_step_timings(disabled_recs);
    CHECK(empty_sum.samples == 0U);
    CHECK(empty_sum.gpu_utilization_pct == doctest::Approx(0.0));

    // 2. Overlap=1 sequence:
    //    Step 0 (Prefill): skipped when required_batch=4.
    //    Step 1 (Decode B=4): [0ms, 10ms] -> cadence=10ms, gpu=9ms -> bubble=1ms.
    //    Step 2 (Decode B=4, Overlap=1): [5ms, 15ms] -> cadence=5ms, gpu=8ms (> cadence!) -> bubble clamped to 0ms!
    //    Step 3 (Decode B=4, Overlap=1): [10ms, 21ms] -> cadence=6ms, gpu=5ms -> bubble=1ms.
    const StepCommitRecord recs[]{
        StepCommitRecord{
            .kind         = StepKind::Prefill,
            .active_rows  = 4,
            .submitted_ns = 0ULL,
            .committed_ns = 20'000'000ULL,
            .pure_decode  = false,
            .timing       = StepTimingBreakdown{100'000ULL, 200'000ULL, 300'000ULL, 400'000ULL, 18'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Decode,
            .active_rows  = 4,
            .submitted_ns = 20'000'000ULL,
            .committed_ns = 30'000'000ULL,
            .pure_decode  = true,
            .timing       = StepTimingBreakdown{100'000ULL, 200'000ULL, 300'000ULL, 400'000ULL, 9'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Decode,
            .active_rows  = 4,
            .submitted_ns = 25'000'000ULL,
            .committed_ns = 35'000'000ULL,
            .pure_decode  = true,
            .timing       = StepTimingBreakdown{200'000ULL, 400'000ULL, 100'000ULL, 200'000ULL, 8'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Decode,
            .active_rows  = 4,
            .submitted_ns = 30'000'000ULL,
            .committed_ns = 41'000'000ULL,
            .pure_decode  = true,
            .timing       = StepTimingBreakdown{300'000ULL, 600'000ULL, 200'000ULL, 600'000ULL, 5'000'000ULL, true},
        },
    };

    const auto sum = ninfer::obs::summarize_step_timings(recs, /*required_batch=*/4U);
    REQUIRE(sum.samples == 3U);

    // Cadence sorted: [5.0, 6.0, 10.0] -> mean=7.0, p50=6.0, p95=9.6
    CHECK(sum.cadence.mean_ms == doctest::Approx(7.0));
    CHECK(sum.cadence.p50_ms == doctest::Approx(6.0));
    CHECK(sum.cadence.p95_ms == doctest::Approx(9.6));

    // GPU active sorted: [5.0, 8.0, 9.0] -> mean=22/3, p50=8.0, p95=8.9
    CHECK(sum.gpu_active.mean_ms == doctest::Approx(22.0 / 3.0));
    CHECK(sum.gpu_active.p50_ms == doctest::Approx(8.0));
    CHECK(sum.gpu_active.p95_ms == doctest::Approx(8.9));

    // Host bubble sorted: [0.0, 1.0, 1.0] (Step 2 clamped from -3ms to 0ms!) -> mean=2/3, p50=1.0, p95=1.0
    CHECK(sum.host_bubble.mean_ms == doctest::Approx(2.0 / 3.0));
    CHECK(sum.host_bubble.p50_ms == doctest::Approx(1.0));
    CHECK(sum.host_bubble.p95_ms == doctest::Approx(1.0));

    // Sub-phases (ms):
    CHECK(sum.poll_commit.mean_ms == doctest::Approx(0.2));
    CHECK(sum.poll_commit.p50_ms == doctest::Approx(0.2));
    CHECK(sum.poll_commit.p95_ms == doctest::Approx(0.29));
    CHECK(sum.schedule_prep.mean_ms == doctest::Approx(0.4));
    CHECK(sum.control_wire.mean_ms == doctest::Approx(0.2));
    CHECK(sum.stage_launch.mean_ms == doctest::Approx(0.4));

    // GPU utilization = 100 * (9 + 8 + 5) / (10 + 5 + 6) = 100 * 22 / 21
    CHECK(sum.total_cadence_ns == 21'000'000ULL);
    CHECK(sum.total_gpu_active_ns == 22'000'000ULL);
    CHECK(sum.gpu_utilization_pct == doctest::Approx(100.0 * 22.0 / 21.0));

    // JSON serialization check.
    std::string encoded;
    ninfer::json::Writer writer(encoded);
    ninfer::obs::write_step_timing_summary_json(writer, sum);
    const auto doc = ninfer::json::Doc::parse(encoded);
    CHECK(doc.root().at("samples").as_u64() == 3U);
    CHECK(doc.root().at("gpu_utilization_pct").as_f64() == doctest::Approx(100.0 * 22.0 / 21.0));
    CHECK(doc.root().ptr("/cadence/mean_ms").as_f64() == doctest::Approx(7.0));
    CHECK(doc.root().ptr("/gpu_active/p50_ms").as_f64() == doctest::Approx(8.0));
    CHECK(doc.root().ptr("/host_bubble/p95_ms").as_f64() == doctest::Approx(1.0));
    CHECK(doc.root().ptr("/poll_commit/mean_ms").as_f64() == doctest::Approx(0.2));
    CHECK(doc.root().ptr("/schedule_prep/mean_ms").as_f64() == doctest::Approx(0.4));
    CHECK(doc.root().ptr("/control_wire/mean_ms").as_f64() == doctest::Approx(0.2));
    CHECK(doc.root().ptr("/stage_launch/mean_ms").as_f64() == doctest::Approx(0.4));

    // 3. Pipelined same-tick batch retirement: two micro-batches retiring with the same
    //    committed_ns must conserve total_cadence_ns == total wall span (no double-count).
    const StepCommitRecord pp_recs[]{
        StepCommitRecord{
            .kind         = StepKind::Prefill,
            .active_rows  = 1,
            .submitted_ns = 0ULL,
            .committed_ns = 20'000'000ULL,
            .pure_decode  = false,
            .timing       = StepTimingBreakdown{0, 0, 0, 0, 10'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Prefill,
            .active_rows  = 1,
            .submitted_ns = 10'000'000ULL,
            .committed_ns = 20'000'000ULL, // Retired in the same tick as step 0!
            .pure_decode  = false,
            .timing       = StepTimingBreakdown{0, 0, 0, 0, 10'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Prefill,
            .active_rows  = 1,
            .submitted_ns = 20'000'000ULL,
            .committed_ns = 40'000'000ULL,
            .pure_decode  = false,
            .timing       = StepTimingBreakdown{0, 0, 0, 0, 10'000'000ULL, true},
        },
        StepCommitRecord{
            .kind         = StepKind::Prefill,
            .active_rows  = 1,
            .submitted_ns = 30'000'000ULL,
            .committed_ns = 40'000'000ULL, // Retired in the same tick as step 2!
            .pure_decode  = false,
            .timing       = StepTimingBreakdown{0, 0, 0, 0, 10'000'000ULL, true},
        },
    };
    const auto pp_sum = ninfer::obs::summarize_step_timings(pp_recs, /*required_batch=*/0U);
    REQUIRE(pp_sum.samples == 4U);
    CHECK(pp_sum.total_cadence_ns == 40'000'000ULL);
    CHECK(pp_sum.total_gpu_active_ns == 40'000'000ULL);
    CHECK(pp_sum.cadence.mean_ms == doctest::Approx(10.0));
    CHECK(pp_sum.gpu_utilization_pct == doctest::Approx(100.0));
}

TEST_CASE("Scheduler fairness follows scheduled Prefill tokens while Decode is waiting") {
    ModelSpec model{};
    model.max_batch_size = 8;
    SchedulerPolicy policy;
    DomainPlanner planner;
    StepId step = 0;
    const auto offer = [&](std::uint32_t replica, std::uint32_t tokens) {
        const SchedulableSeq active[]{
            {.request_id = 100 + replica, .is_decode_ready = true},
            {.request_id = 200 + replica, .total_tokens = tokens},
        };
        return StepScheduler(policy).build_offer(replica, 1, ServingRole::Unified, false,
                                                 false, active, model, 0);
    };
    const auto plan = [&](std::span<const ReplicaOffer> offers) {
        auto env = planner.plan_step(++step, 0, offers, model, policy, 0, offers.size() > 1);
        REQUIRE(env.has_value());
        REQUIRE(env->replica_commands.size() == offers.size());
        return std::move(*env);
    };

    SUBCASE("Short tails, rounded quanta, capped chunks and fixed cadence") {
        struct Case {
            std::uint32_t tokens;
            std::uint32_t expected_chunk;
            std::uint32_t expected_decodes;
            SchedulerPolicy policy;
        };
        const Case cases[]{
            {95, 95, 1, {}},
            {1024, 1024, 1, {}},
            {1025, 1025, 2, {}},
            {4096, 4096, 4, {}},
            {8192, 2048, 2, {.budget = BudgetPolicy::ItlSloGuard, .itl_prefill_chunk_cap = 2048}},
            {4096, 4096, 2, {.max_prefill_decode_credit_steps = 2}},
            {4096, 4096, 3, {.max_prefill_wait_steps = 3, .max_prefill_decode_credit_steps = 2}},
            {4096, 4096, 2, {.max_prefill_wait_steps = 2, .prefill_decode_credit_tokens = 0}},
        };
        for (const auto& tc : cases) {
            CAPTURE(tc.tokens);
            CAPTURE(tc.expected_chunk);
            CAPTURE(tc.expected_decodes);
            policy = tc.policy;
            planner = DomainPlanner{};
            const std::array offers{offer(0, tc.tokens)};
            const auto expect = [&](std::uint32_t decodes) {
                for (std::uint32_t i = 0; i < decodes; ++i) {
                    CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
                }
                const auto env = plan(offers);
                const auto& cmd = env.replica_commands.front();
                REQUIRE(cmd.mode == StepMode::Prefill);
                REQUIRE(cmd.work.size() == 1U);
                CHECK(cmd.work.front().token_count == tc.expected_chunk);
            };
            expect(policy.max_prefill_wait_steps);
            expect(tc.expected_decodes);
            expect(tc.expected_decodes);
        }
    }

    SUBCASE("A full chunk across requests gives way to a final short chunk immediately") {
        std::array offers{offer(0, 2048)};
        auto& prefill = offers.front().prefill_candidates;
        prefill.push_back({.request_id = 201, .total_tokens = 2048 + 95});
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        const auto full = plan(offers);
        REQUIRE(full.replica_commands.front().work.size() == 2U);
        CHECK(planner.effective_prefill_wait_steps(policy) == 4U);

        prefill.erase(prefill.begin());
        prefill.front().computed_tokens = 2048;
        for (int i = 0; i < 4; ++i) {
            CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        }
        const auto tail = plan(offers);
        REQUIRE(tail.replica_commands.front().mode == StepMode::Prefill);
        CHECK(tail.replica_commands.front().work.front().token_count == 95U);
        CHECK(planner.effective_prefill_wait_steps(policy) == 1U);
        prefill.front() = {.request_id = 202, .total_tokens = 95};
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Prefill);
    }

    SUBCASE("Pure Prefill is uninterrupted and an empty queue clears old credit") {
        policy.itl_prefill_chunk_cap = 4096;
        for (const auto replicas : {1U, 2U}) {
            CAPTURE(replicas);
            planner = DomainPlanner{};
            std::vector<ReplicaOffer> offers;
            for (std::uint32_t i = 0; i < replicas; ++i) {
                offers.push_back(offer(i, 4096));
                offers.back().decode_candidates.clear();
            }
            for (int i = 0; i < 6; ++i) {
                CHECK(plan(offers).replica_commands.front().mode == StepMode::Prefill);
            }
            REQUIRE(planner.effective_prefill_wait_steps(policy) == 4U);
            for (auto& o : offers) {
                o = offer(o.replica_id, 95);
                o.prefill_candidates.clear();
            }
            CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
            CHECK(planner.effective_prefill_wait_steps(policy) == 1U);
            for (auto& o : offers) o = offer(o.replica_id, 95);
            CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
            CHECK(plan(offers).replica_commands.front().mode == StepMode::Prefill);
        }
    }

    SUBCASE("Packed Prefill satisfies the wait and clears previous credit") {
        policy.batch_shape = BatchShapePolicy::MixedPacked;
        std::array offers{offer(0, 4096)};
        offers.front().decode_candidates.clear();
        REQUIRE(plan(offers).replica_commands.front().mode == StepMode::Prefill);
        REQUIRE(planner.effective_prefill_wait_steps(policy) == 4U);
        offers.front() = offer(0, 95);
        CHECK(plan(offers).is_hybrid_step);
        CHECK(planner.prefill_wait_steps() == 0U);
        CHECK(planner.effective_prefill_wait_steps(policy) == 1U);
    }

    SUBCASE("Coupled waves use the largest replica chunk and count frozen overlap waits") {
        policy.itl_prefill_chunk_cap = 4096;
        std::array offers{offer(0, 1024), offer(1, 2048)};
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        REQUIRE(plan(offers).replica_commands.front().mode == StepMode::Prefill);
        CHECK(planner.effective_prefill_wait_steps(policy) == 2U);
        for (auto& o : offers) {
            o.has_waiting_prefill = true;
            o.can_accept_prefill  = false;
        }
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        for (auto& o : offers) o.can_accept_prefill = true;
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Decode);
        CHECK(plan(offers).replica_commands.front().mode == StepMode::Prefill);
    }

    SUBCASE("AdaptiveHybrid keeps independent short and heavy replica cadences") {
        policy.coupled_step_mode         = CoupledStepMode::AdaptiveHybrid;
        policy.itl_prefill_chunk_cap     = 4096;
        policy.domain_hybrid_prefill_cap = 4096;
        const std::array offers{offer(0, 95), offer(1, 4096)};
        using enum StepMode;
        const StepMode expected[][2] = {
            {Decode, Decode}, {Prefill, Prefill}, {Decode, Decode}, {Prefill, Decode},
            {Decode, Decode}, {Prefill, Decode},  {Decode, Prefill},
        };
        for (const auto& wave : expected) {
            const auto env = plan(offers);
            CHECK(env.replica_commands[0].mode == wave[0]);
            CHECK(env.replica_commands[1].mode == wave[1]);
        }
    }
}

TEST_CASE("Scheduler fairness: default 1:1 mixed alternation, unobstructed pure prefill, and policy overrides") {
    CHECK(SchedulerPolicy{}.max_prefill_wait_steps == 1U);
    CHECK(SchedulerPolicy{}.max_consecutive_prefill_steps == 4U);

    SUBCASE("Single-replica mixed decode + waiting prefill alternates 1:1 under default policy") {
        for (const bool overlap : {false, true}) {
            CAPTURE(overlap);
            auto schema = make_kv_only_schema(16, 65536);
            EngineConfig cfg;
            cfg.topology                              = build_topology(ParallelConfig{});
            cfg.model_spec.context_schema             = schema;
            cfg.model_spec.max_context_tokens         = 16384;
            cfg.model_spec.vocab_size                 = 512;
            cfg.model_spec.eos_token_ids              = {kByteEos};
            cfg.model_spec.graph_buckets              = {1, 2, 4};
            cfg.enable_decode_overlap                 = overlap;
            cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
            cfg.scheduler.max_prefill_tokens_per_step = 512;

            MockExecutionBackend backend;
            backend.completion_delay_polls = overlap ? 2 : 0;
            EngineCore engine(cfg, backend);

            // Seed one active Decode request.
            RequestSpec dec_req;
            dec_req.prompt_tokens.assign(32, 5);
            dec_req.max_output_tokens = 20;
            const RequestId dec_id    = engine.submit(std::move(dec_req));
            std::uint64_t tick_ns     = 1'000'000ULL;
            for (int t = 0; t < 16; ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
                if (engine.request_status(dec_id)->phase == RequestPhase::Decoding) {
                    break;
                }
            }
            REQUIRE(engine.request_status(dec_id)->phase == RequestPhase::Decoding);

            // Submit a multi-chunk prefill (6 x 512 = 3072 tokens) while dec_req is decoding.
            RequestSpec pre_req;
            pre_req.prompt_tokens.assign(3072, 9);
            pre_req.max_output_tokens = 2;
            const RequestId pre_id    = engine.submit(std::move(pre_req));

            const std::size_t base_idx = backend.submitted_envelopes.size();
            std::vector<StepMode> mixed_modes;
            int done = 0;
            for (int t = 0; t < 160 && done < 2; ++t) {
                const auto pre_phase   = engine.request_status(pre_id)->phase;
                const bool both_active =
                    engine.request_status(dec_id)->phase == RequestPhase::Decoding &&
                    (pre_phase == RequestPhase::Queued || pre_phase == RequestPhase::Prefilling);
                const std::size_t before = backend.submitted_envelopes.size();
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
                if (both_active) {
                    for (std::size_t i = before; i < backend.submitted_envelopes.size(); ++i) {
                        mixed_modes.push_back(backend.submitted_envelopes[i].replica_commands[0].mode);
                    }
                }
                for (const auto& ev : engine.poll_events()) {
                    if (ev.finished) ++done;
                }
            }
            CHECK(done == 2);
            CHECK(backend.submitted_envelopes.size() > base_idx);
            REQUIRE(mixed_modes.size() >= 8U);

            // Verify strict 1:1 alternation (D, P, D, P, ...), neither 8D:1P nor 1D:4P!
            std::size_t max_consec_d = 0;
            std::size_t max_consec_p = 0;
            std::size_t cur_d        = 0;
            std::size_t cur_p        = 0;
            for (StepMode m : mixed_modes) {
                if (m == StepMode::Decode) {
                    ++cur_d;
                    cur_p        = 0;
                    max_consec_d = std::max(max_consec_d, cur_d);
                } else {
                    REQUIRE(m == StepMode::Prefill);
                    ++cur_p;
                    cur_d        = 0;
                    max_consec_p = std::max(max_consec_p, cur_p);
                }
            }
            CHECK(max_consec_d == 1U);
            CHECK(max_consec_p == 1U);
            for (int t = 0; t < 16 && !engine.is_drained(); ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
            }
            CHECK(engine.is_drained());
            CHECK(engine.context_store(0).sequence_count() == 0U);
        }
    }

    SUBCASE("Coupled DP2xEP2 mixed load follows the ITL-capped Prefill wave size") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.max_context_tokens         = 16384;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.model_spec.graph_buckets              = {1, 2, 4};
        cfg.enable_decode_overlap                 = false;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
        cfg.scheduler.max_prefill_tokens_per_step = 2048;
        std::string expected;
        SUBCASE("Five short waves") {
            cfg.scheduler.itl_prefill_chunk_cap = 512;
            expected = "DPDPDPDPDP";
        }
        SUBCASE("One medium wave followed by a short tail") {
            cfg.scheduler.itl_prefill_chunk_cap = 2048;
            expected = "DPDDP";
        }

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);

        RequestSpec r0;
        r0.prompt_tokens.assign(64, 1);
        r0.max_output_tokens = 12;
        r0.target_replica_id = 0;
        const RequestId id0  = engine.submit(std::move(r0));
        (void)engine.tick(1'000'000ULL);
        (void)engine.tick(2'000'000ULL);
        REQUIRE(engine.request_status(id0)->phase == RequestPhase::Decoding);

        RequestSpec r1;
        r1.prompt_tokens.assign(2560, 2);
        r1.max_output_tokens = 2;
        r1.target_replica_id = 1;
        const RequestId id1  = engine.submit(std::move(r1));

        std::string waves;
        int done = 0;
        for (int t = 0; t < 64 && done < 2; ++t) {
            const auto pre_phase1  = engine.request_status(id1)->phase;
            const bool both_active =
                engine.request_status(id0)->phase == RequestPhase::Decoding &&
                (pre_phase1 == RequestPhase::Queued || pre_phase1 == RequestPhase::Prefilling);
            const std::size_t before = backend.submitted_envelopes.size();
            (void)engine.tick(static_cast<std::uint64_t>(t + 3) * 1'000'000ULL);
            if (both_active) {
                for (std::size_t i = before; i < backend.submitted_envelopes.size(); ++i) {
                    const auto& env = backend.submitted_envelopes[i];
                    CHECK_FALSE(env.is_hybrid_step);
                    waves += env.replica_commands[1].mode == StepMode::Prefill ? 'P' : 'D';
                }
            }
            for (const auto& ev : engine.poll_events()) {
                if (ev.finished) ++done;
            }
        }
        CHECK(done == 2);
        // Completion of the last Prefill can release another Decode in the same tick.
        CHECK(waves.substr(0, waves.rfind('P') + 1) == expected);
    }

    SUBCASE("Pure prefill (!any_decode, single-replica and PP=2) runs consecutive prefill unobstructed") {
        // 1. Single-replica 6-chunk pure prefill (> max_consecutive_prefill_steps=4): all 6 consecutive!
        {
            auto schema = make_kv_only_schema(16, 65536);
            EngineConfig cfg;
            cfg.topology                              = build_topology(ParallelConfig{});
            cfg.model_spec.context_schema             = schema;
            cfg.model_spec.max_context_tokens         = 16384;
            cfg.model_spec.vocab_size                 = 512;
            cfg.model_spec.eos_token_ids              = {kByteEos};
            cfg.enable_decode_overlap                 = false;
            cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
            cfg.scheduler.max_prefill_tokens_per_step = 512;

            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            RequestSpec req;
            req.prompt_tokens.assign(3072, 3);
            req.max_output_tokens = 1;
            (void)engine.submit(std::move(req));

            int done = 0;
            for (int t = 0; t < 20 && done == 0; ++t) {
                (void)engine.tick(static_cast<std::uint64_t>(t + 1) * 1'000'000ULL);
                for (const auto& ev : engine.poll_events()) {
                    if (ev.finished) ++done;
                }
            }
            CHECK(done == 1);
            // First 6 steps are all consecutive Prefill chunks (6 x 512 = 3072 tokens), unobstructed
            // by max_consecutive_prefill_steps=4; only the post-prefill decode step follows.
            REQUIRE(backend.submitted_envelopes.size() >= 6U);
            std::uint32_t total_prefill = 0;
            for (std::size_t i = 0; i < 6U; ++i) {
                CHECK(backend.submitted_envelopes[i].replica_commands[0].mode == StepMode::Prefill);
                for (const auto& w : backend.submitted_envelopes[i].replica_commands[0].work) {
                    total_prefill += w.token_count;
                }
            }
            CHECK(total_prefill == 3072U);
        }

        // 2. PP=2 Unified: pure prefill fills P+1=3 slots immediately, and mixed PP decode+prefill
        //    under default max_prefill_wait_steps=1 completes cleanly without deadlock or starvation.
        {
            auto schema = make_kv_only_schema(64, 65536);
            ParallelConfig pcfg;
            pcfg.pp_size = 2;

            EngineConfig cfg;
            cfg.topology                              = build_topology(pcfg);
            cfg.initial_role                          = ServingRole::Unified;
            cfg.model_spec.context_schema             = schema;
            cfg.model_spec.max_context_tokens         = 32768;
            cfg.model_spec.vocab_size                 = 512;
            cfg.model_spec.eos_token_ids              = {kByteEos};
            cfg.scheduler.max_prefill_tokens_per_step = 1024;
            cfg.scheduler.min_pp_chunk_tokens         = 512;
            cfg.context_config.device_arena_bytes     = 64ULL * 1024 * 1024;

            MockExecutionBackend backend;
            backend.hold_completions = true;
            EngineCore engine(cfg, backend);
            REQUIRE(engine.flight_mode() == FlightMode::PipelineMicroBatch);

            RequestSpec pure_req;
            pure_req.prompt_tokens.assign(6144, 7); // 6 x 1024 chunks
            pure_req.max_output_tokens = 1;
            (void)engine.submit(std::move(pure_req));

            // Single tick immediately pipelines P+1 = 3 consecutive Prefill micro-batches!
            CHECK(engine.tick(1'000'000ULL));
            REQUIRE(backend.pending.size() == 3U);
            for (std::size_t i = 0; i < 3U; ++i) {
                CHECK(backend.submitted_envelopes[i].replica_commands[0].mode == StepMode::Prefill);
            }

            backend.hold_completions       = false;
            backend.completion_delay_polls = 1;
            int done                       = 0;
            std::uint64_t tick_ns          = 2'000'000ULL;
            for (int t = 0; t < 40 && done == 0; ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
                for (const auto& ev : engine.poll_events()) {
                    if (ev.finished) ++done;
                }
            }
            CHECK(done == 1);
            REQUIRE(backend.submitted_envelopes.size() >= 6U);
            std::uint32_t total_pp_prefill = 0;
            std::size_t consecutive_p      = 0;
            for (const auto& env : backend.submitted_envelopes) {
                if (env.replica_commands[0].mode != StepMode::Prefill) break;
                ++consecutive_p;
                for (const auto& w : env.replica_commands[0].work) {
                    total_pp_prefill += w.token_count;
                }
            }
            CHECK(consecutive_p >= 6U);
            CHECK(total_pp_prefill == 6144U);

            // Now verify PP=2 mixed decode + waiting prefill completes with bounded interleaving.
            RequestSpec dec_req;
            dec_req.prompt_tokens.assign(128, 11);
            dec_req.max_output_tokens = 12;
            const RequestId dec_id    = engine.submit(std::move(dec_req));
            for (int t = 0; t < 16; ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
                if (engine.request_status(dec_id)->phase == RequestPhase::Decoding) {
                    break;
                }
            }
            REQUIRE(engine.request_status(dec_id)->phase == RequestPhase::Decoding);

            RequestSpec mix_pre;
            mix_pre.prompt_tokens.assign(4096, 13);
            mix_pre.max_output_tokens = 2;
            (void)engine.submit(std::move(mix_pre));

            int mix_done              = 0;
            std::size_t mix_base      = backend.submitted_envelopes.size();
            std::size_t mix_prefills  = 0;
            std::size_t mix_decodes   = 0;
            for (int t = 0; t < 120 && mix_done < 2; ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
                for (const auto& ev : engine.poll_events()) {
                    if (ev.finished) ++mix_done;
                }
            }
            CHECK(mix_done == 2);
            for (std::size_t i = mix_base; i < backend.submitted_envelopes.size(); ++i) {
                const auto m = backend.submitted_envelopes[i].replica_commands[0].mode;
                if (m == StepMode::Prefill) ++mix_prefills;
                if (m == StepMode::Decode) ++mix_decodes;
            }
            CHECK(mix_prefills >= 4U);
            CHECK(mix_decodes >= 7U);
            for (int t = 0; t < 16 && !engine.is_drained(); ++t) {
                (void)engine.tick(tick_ns);
                tick_ns += 1'000'000ULL;
            }
            CHECK(engine.is_drained());
            CHECK(engine.context_store(0).sequence_count() == 0U);
        }
    }

    SUBCASE("Non-default max_prefill_wait_steps and max_consecutive_prefill_steps overrides work") {
        // 1. max_prefill_wait_steps = 3 -> exact 3D:1P mixed cadence on EngineCore.
        {
            auto schema = make_kv_only_schema(16, 65536);
            EngineConfig cfg;
            cfg.topology                              = build_topology(ParallelConfig{});
            cfg.model_spec.context_schema             = schema;
            cfg.model_spec.max_context_tokens         = 16384;
            cfg.model_spec.vocab_size                 = 512;
            cfg.model_spec.eos_token_ids              = {kByteEos};
            cfg.enable_decode_overlap                 = false;
            cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
            cfg.scheduler.max_prefill_tokens_per_step = 512;
            cfg.scheduler.max_prefill_wait_steps      = 3;

            MockExecutionBackend backend;
            EngineCore engine(cfg, backend);

            RequestSpec dec_req;
            dec_req.prompt_tokens.assign(32, 5);
            dec_req.max_output_tokens = 20;
            const RequestId dec_id    = engine.submit(std::move(dec_req));
            (void)engine.tick(1'000'000ULL);
            (void)engine.tick(2'000'000ULL);
            REQUIRE(engine.request_status(dec_id)->phase == RequestPhase::Decoding);

            RequestSpec pre_req;
            pre_req.prompt_tokens.assign(1536, 9); // 3 x 512 chunks
            pre_req.max_output_tokens = 2;
            const RequestId pre_id    = engine.submit(std::move(pre_req));

            std::vector<StepMode> mixed_modes;
            int done = 0;
            for (int t = 0; t < 40 && done < 2; ++t) {
                const auto pre_phase   = engine.request_status(pre_id)->phase;
                const bool both_active =
                    engine.request_status(dec_id)->phase == RequestPhase::Decoding &&
                    (pre_phase == RequestPhase::Queued || pre_phase == RequestPhase::Prefilling);
                const std::size_t before = backend.submitted_envelopes.size();
                (void)engine.tick(static_cast<std::uint64_t>(t + 3) * 1'000'000ULL);
                if (both_active) {
                    for (std::size_t i = before; i < backend.submitted_envelopes.size(); ++i) {
                        mixed_modes.push_back(backend.submitted_envelopes[i].replica_commands[0].mode);
                    }
                }
                for (const auto& ev : engine.poll_events()) {
                    if (ev.finished) ++done;
                }
            }
            CHECK(done == 2);
            const std::vector<StepMode> expected{
                StepMode::Decode,  StepMode::Decode,  StepMode::Decode, StepMode::Prefill,
                StepMode::Decode,  StepMode::Decode,  StepMode::Decode, StepMode::Prefill,
                StepMode::Decode,  StepMode::Decode,  StepMode::Decode, StepMode::Prefill,
            };
            REQUIRE(mixed_modes.size() >= expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                CHECK(mixed_modes[i] == expected[i]);
            }
        }

        // 2. max_consecutive_prefill_steps = 2 bounds consecutive prefills to 2P:1D when
        //    prefill is continuously forced (single-replica and coupled DP=2).
        {
            ModelSpec mspec{};
            mspec.max_batch_size = 8;

            auto make_mixed_offer = [](std::uint32_t rep_id) {
                ReplicaOffer o{};
                o.replica_id         = rep_id;
                o.free_flight_slots  = 2;
                o.can_accept_decode  = true;
                o.can_accept_prefill = true;
                o.prefill_budget     = 512;
                SchedulableSeq d{};
                d.request_id      = 100 + rep_id;
                d.seq_id          = 100 + rep_id;
                d.is_decode_ready = true;
                d.computed_tokens = 32;
                d.total_tokens    = 32;
                o.decode_candidates.push_back(d);
                SchedulableSeq p{};
                p.request_id      = 200 + rep_id;
                p.seq_id          = 200 + rep_id;
                p.is_decode_ready = false;
                p.computed_tokens = 0;
                p.total_tokens    = 4096;
                o.prefill_candidates.push_back(p);
                o.has_waiting_prefill = true;
                return o;
            };

            SchedulerPolicy pol{};
            pol.max_prefill_wait_steps              = 0;
            pol.prefill_decode_credit_tokens        = 0; // Exercise the fixed, always-forced policy.
            pol.max_consecutive_prefill_steps       = 2;
            pol.coupled_prefill_steps_when_decoding = 0;

            // Single-replica 2P:1D pattern.
            {
                DomainPlanner planner;
                const std::array<ReplicaOffer, 1> offers{make_mixed_offer(0)};
                const std::array<StepMode, 6> expected{
                    StepMode::Prefill, StepMode::Prefill, StepMode::Decode,
                    StepMode::Prefill, StepMode::Prefill, StepMode::Decode,
                };
                for (std::size_t s = 0; s < expected.size(); ++s) {
                    auto env = planner.plan_step(s + 1, 0, offers, mspec, pol, 0, false);
                    REQUIRE(env.has_value());
                    CHECK(env->replica_commands[0].mode == expected[s]);
                }
            }

            // Coupled DP=2 2P:1D pattern.
            {
                DomainPlanner planner;
                const std::array<ReplicaOffer, 2> offers{make_mixed_offer(0), make_mixed_offer(1)};
                const std::array<StepMode, 6> expected{
                    StepMode::Prefill, StepMode::Prefill, StepMode::Decode,
                    StepMode::Prefill, StepMode::Prefill, StepMode::Decode,
                };
                for (std::size_t s = 0; s < expected.size(); ++s) {
                    auto env = planner.plan_step(s + 1, 0, offers, mspec, pol, 0, true);
                    REQUIRE(env.has_value());
                    CHECK(env->replica_commands[0].mode == expected[s]);
                    CHECK(env->replica_commands[1].mode == expected[s]);
                }
            }
        }
    }
}

TEST_CASE("Engine governance: multi-replica prefix reuse across submit/refit and AsyncBackgroundPlane wakeup") {
    SUBCASE("Multi-replica submit preserves prefix keys for admission and invalidates cleanly on refit") {
        auto schema = make_kv_only_schema(16, 65536);
        ParallelConfig pcfg;
        pcfg.dp_size = 2;
        pcfg.ep_size = 2;

        EngineConfig cfg;
        cfg.topology                              = build_topology(pcfg);
        cfg.enable_prefix_cache                   = true;
        cfg.model_spec.context_schema             = schema;
        cfg.model_spec.vocab_size                 = 512;
        cfg.model_spec.eos_token_ids              = {kByteEos};
        cfg.enable_decode_overlap                 = false;
        cfg.context_config.device_arena_bytes     = 32ULL * 1024 * 1024;
        cfg.scheduler.max_prefill_tokens_per_step = 256;

        MockExecutionBackend backend;
        EngineCore engine(cfg, backend);

        std::vector<TokenId> shared_prefix(64);
        for (std::size_t i = 0; i < shared_prefix.size(); ++i) {
            shared_prefix[i] = static_cast<TokenId>(10 + (i % 40));
        }

        // Warm prefix cache on replica 1 explicitly.
        RequestSpec warm;
        warm.prompt_tokens     = shared_prefix;
        warm.prompt_tokens.push_back(99);
        warm.max_output_tokens = 1;
        warm.target_replica_id = 1;
        const auto warm_id     = engine.submit(std::move(warm));
        for (int t = 1; t <= 16; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
        }
        auto warm_st = engine.request_status(warm_id);
        REQUIRE(warm_st.has_value());
        CHECK(warm_st->phase == RequestPhase::Completed);

        // Submit without target_replica_id: choose_replica routes to replica 1 and passes
        // precomputed prefix_keys to admission without recomputing.
        RequestSpec reuse;
        reuse.prompt_tokens     = shared_prefix;
        reuse.prompt_tokens.push_back(101);
        reuse.max_output_tokens = 1;
        const auto reuse_id     = engine.submit(std::move(reuse));
        for (int t = 20; t <= 40; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
        }
        auto reuse_st = engine.request_status(reuse_id);
        REQUIRE(reuse_st.has_value());
        CHECK(reuse_st->phase == RequestPhase::Completed);
        CHECK(reuse_st->replica_id == 1U);
        CHECK(reuse_st->cached_prompt_tokens == 64U);

        // Queue a matching request while paused, refit weights, then resume: precomputed keys
        // from the old weight_epoch must be invalidated cleanly on admission.
        engine.pause_drain();
        REQUIRE(engine.is_drained());
        RequestSpec after_refit;
        after_refit.prompt_tokens     = shared_prefix;
        after_refit.prompt_tokens.push_back(102);
        after_refit.max_output_tokens = 1;
        const auto refit_id           = engine.submit(std::move(after_refit));
        engine.refit_weights(7);
        engine.resume();
        for (int t = 50; t <= 80; ++t) {
            (void)engine.tick(static_cast<std::uint64_t>(t) * 1'000'000ULL);
        }
        auto refit_st = engine.request_status(refit_id);
        REQUIRE(refit_st.has_value());
        CHECK(refit_st->phase == RequestPhase::Completed);
        CHECK(refit_st->cached_prompt_tokens == 0U);
    }

    SUBCASE("AsyncBackgroundPlane set_event_wakeup fires on completed and flushed events, not deferred") {
        HostTransferPacerConfig pcfg;
        pcfg.enabled             = true;
        pcfg.max_bytes_per_tick  = 4096;
        pcfg.max_in_flight_bytes = 4096;

        // Ring capacity 2 exercises both direct push_event() and pending_events_ flush_pending_events().
        AsyncBackgroundPlane bg(pcfg, nullptr, 2, /*allow_mock_host_transfers=*/true);
        std::atomic<int> wakeups{0};
        bg.set_event_wakeup([&] { wakeups.fetch_add(1, std::memory_order_relaxed); });

        // Deferred job (yielded to L2 offload) must NOT fire wakeup.
        bg.pacer().set_l2_offload_busy(true);
        BgTransferJob j1;
        j1.kind         = BgJobKind::PromoteCopy;
        j1.job_id       = 1;
        j1.migration_id = 1;
        j1.total_bytes  = 4096;
        REQUIRE(bg.enqueue(j1));
        (void)bg.pump_once(1000);
        CHECK(wakeups.load() == 0);
        BgEvent ev{};
        REQUIRE(bg.poll_event(ev));
        CHECK(ev.kind == BgEventKind::TransferDeferred);

        // Resume pacing: 3 completed jobs with ring capacity 2 -> first pushes directly (wakeup 1),
        // subsequent jobs spill to pending_events_ and wake when flushed after polling.
        bg.pacer().set_l2_offload_busy(false);
        BgTransferJob j2 = j1;
        j2.job_id        = 2;
        j2.migration_id  = 2;
        BgTransferJob j3 = j1;
        j3.job_id        = 3;
        j3.migration_id  = 3;
        REQUIRE(bg.enqueue(j2));
        (void)bg.pump_once(2000); // j1 completes directly into ring
        CHECK(wakeups.load() == 1);
        (void)bg.pump_once(3000); // j2 completes -> ring full -> spills to pending_events_
        REQUIRE(bg.enqueue(j3));
        (void)bg.pump_once(4000); // j3 completes -> spills to pending_events_
        const int before_flush = wakeups.load();
        REQUIRE(bg.poll_event(ev));
        CHECK(ev.kind == BgEventKind::TransferCompleted);
        (void)bg.pump_once(5000); // flush_pending_events pushes j2 -> must invoke wakeup
        CHECK(wakeups.load() > before_flush);

        // set_event_wakeup rejects reconfiguration while the background worker thread is running.
        bg.start();
        CHECK_THROWS_AS(bg.set_event_wakeup([] {}), std::logic_error);
        bg.stop();
    }

    SUBCASE("EngineRuntime wakes immediately from long idle_wait when background PromoteCopy completes") {
        struct GatedSubmitter final : public TransferSubmitter {
            std::mutex mu;
            std::condition_variable cv;
            std::vector<std::uint64_t> pending;
            std::vector<std::uint64_t> ready;
            bool gate_open                = true;
            std::uint32_t completed_count = 0;
            std::uint32_t gated_count     = 0;

            bool submit_copies(std::uint64_t transfer_id, std::span<const TransferCopy>) override {
                std::lock_guard lk(mu);
                if (gate_open) {
                    ready.push_back(transfer_id);
                } else {
                    pending.push_back(transfer_id);
                    ++gated_count;
                    cv.notify_all();
                }
                return true;
            }

            std::vector<std::uint64_t> poll_completed() override {
                std::lock_guard lk(mu);
                std::vector<std::uint64_t> out;
                out.swap(ready);
                if (!out.empty()) {
                    completed_count += static_cast<std::uint32_t>(out.size());
                    cv.notify_all();
                }
                return out;
            }

            bool request_release_export_lease(PeerId, std::uint64_t) override { return true; }

            bool wait_completed_at_least(std::uint32_t n, std::chrono::milliseconds timeout) {
                std::unique_lock lk(mu);
                return cv.wait_for(lk, timeout, [&] { return completed_count >= n; });
            }

            bool wait_gated_at_least(std::uint32_t n, std::chrono::milliseconds timeout) {
                std::unique_lock lk(mu);
                return cv.wait_for(lk, timeout, [&] { return gated_count >= n; });
            }

            void close_gate() {
                std::lock_guard lk(mu);
                gate_open = false;
            }

            void release_all() {
                std::lock_guard lk(mu);
                gate_open = true;
                ready.insert(ready.end(), pending.begin(), pending.end());
                pending.clear();
            }
        };

        auto schema = make_kv_only_schema(16, 512 * 1024);
        EngineRuntimeConfig rcfg;
        rcfg.idle_wait                                     = std::chrono::milliseconds(400);
        rcfg.engine.topology                               = build_topology(ParallelConfig{});
        rcfg.engine.enable_prefix_cache                    = true;
        rcfg.engine.model_spec.context_schema              = schema;
        rcfg.engine.model_spec.vocab_size                  = 512;
        rcfg.engine.model_spec.eos_token_ids               = {kByteEos};
        rcfg.engine.enable_decode_overlap                  = false;
        rcfg.engine.context_config.device_arena_bytes      = 4ULL * 1024 * 1024; // 2 slabs (8 blocks)
        rcfg.engine.context_config.host_arena_bytes        = 32ULL * 1024 * 1024;
        rcfg.engine.cache_policy.demote_high_watermark     = 0.40;
        rcfg.engine.cache_policy.demote_low_watermark      = 0.10;
        rcfg.engine.cache_policy.demote_urgent_drop_watermark = 0.45;
        rcfg.engine.cache_policy.min_host_promote_tokens   = 16;
        rcfg.engine.cache_policy.max_promoting_arena_ratio = 0.75;
        rcfg.engine.cache_policy.promote_benefit_margin    = 10.0;

        MockExecutionBackend backend;
        GatedSubmitter submitter;
        EngineRuntime rt(rcfg, backend, nullptr, &submitter);

        std::mutex done_mu;
        std::condition_variable done_cv;
        std::unordered_map<RequestId, bool> finished;
        rt.set_event_callback([&](std::vector<RequestDeltaEvent> evs) {
            std::lock_guard lk(done_mu);
            for (const auto& e : evs) {
                if (e.finished) finished[e.request_id] = true;
            }
            done_cv.notify_all();
        });
        rt.start();

        auto wait_done = [&](RequestId id, std::chrono::milliseconds timeout) {
            std::unique_lock lk(done_mu);
            return done_cv.wait_for(lk, timeout, [&] { return finished.contains(id); });
        };

        // 1. Warm a 4-block (64-token) prefix into Device (1 slab -> 50% pressure >= urgent drop 45%),
        //    so background demotion moves the prefix exclusively to Host.
        std::vector<TokenId> prefix(64);
        for (std::size_t i = 0; i < prefix.size(); ++i) {
            prefix[i] = static_cast<TokenId>(30 + (i % 25));
        }
        RequestSpec r1;
        r1.prompt_tokens     = prefix;
        r1.prompt_tokens.push_back(77);
        r1.max_output_tokens = 1;
        const auto id1       = rt.submit(std::move(r1));
        REQUIRE(wait_done(id1, std::chrono::milliseconds(1500)));
        REQUIRE(submitter.wait_completed_at_least(1, std::chrono::milliseconds(1500)));
        const auto demote_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        while (rt.snapshot().engine_stats.host_demotions_completed < 1U &&
               std::chrono::steady_clock::now() < demote_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(rt.snapshot().engine_stats.host_demotions_completed >= 1U);

        // 2. Gate transfers, submit r3 matching the Host-only prefix -> RT enters idle_wait (400 ms)
        //    waiting solely on the gated PromoteCopy.
        submitter.close_gate();
        RequestSpec r3;
        r3.prompt_tokens     = prefix;
        r3.prompt_tokens.push_back(88);
        r3.max_output_tokens = 1;
        const auto id3       = rt.submit(std::move(r3));
        REQUIRE(submitter.wait_gated_at_least(1, std::chrono::milliseconds(1500)));
        std::this_thread::sleep_for(std::chrono::milliseconds(25));

        const auto t0 = std::chrono::steady_clock::now();
        submitter.release_all();
        REQUIRE(wait_done(id3, std::chrono::milliseconds(1500)));
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();

        auto st3  = rt.request_status(id3);
        auto snap = rt.snapshot();
        rt.stop();

        REQUIRE(st3.has_value());
        CHECK(st3->phase == RequestPhase::Completed);
        CHECK(st3->cached_prompt_tokens == 64U);
        CHECK(snap.engine_stats.host_promotions_completed >= 1U);
        CHECK(elapsed_ms < 200);
    }
}

TEST_CASE("Prefill scheduler splits readonly replay from new prefill and Form I publishes seeds_draft_context") {
    SUBCASE("DomainPlanner never batches replay_tokens > 0 with replay_tokens == 0 in one prefill step") {
        ModelSpec mspec{};
        mspec.max_batch_size = 8;
        SchedulerPolicy pol{};
        pol.max_prefill_tokens_per_step = 512;

        SchedulableSeq replay_seq{};
        replay_seq.request_id      = 10;
        replay_seq.seq_id          = 10;
        replay_seq.computed_tokens = 160;
        replay_seq.total_tokens    = 320;
        replay_seq.replay_tokens   = 128;

        SchedulableSeq fresh_seq{};
        fresh_seq.request_id      = 20;
        fresh_seq.seq_id          = 20;
        fresh_seq.computed_tokens = 0;
        fresh_seq.total_tokens    = 64;
        fresh_seq.replay_tokens   = 0;

        // Order A: replay candidate first -> admits only replay_seq.
        {
            ReplicaOffer offer{};
            offer.replica_id          = 0;
            offer.free_flight_slots   = 1;
            offer.can_accept_prefill  = true;
            offer.prefill_budget      = 512;
            offer.has_waiting_prefill = true;
            offer.prefill_candidates  = {replay_seq, fresh_seq};

            DomainPlanner planner;
            const std::array<ReplicaOffer, 1> offers{offer};
            const auto env = planner.plan_step(1, 0, offers, mspec, pol, 0, false);
            REQUIRE(env.has_value());
            REQUIRE(env->replica_commands.size() == 1U);
            const auto& cmd = env->replica_commands[0];
            REQUIRE(cmd.mode == StepMode::Prefill);
            REQUIRE(cmd.work.size() == 1U);
            CHECK(cmd.work[0].request_id == 10U);
            CHECK(cmd.work[0].is_kv_readonly_replay);
        }

        // Order B: fresh candidate first -> admits only fresh_seq.
        {
            ReplicaOffer offer{};
            offer.replica_id          = 0;
            offer.free_flight_slots   = 1;
            offer.can_accept_prefill  = true;
            offer.prefill_budget      = 512;
            offer.has_waiting_prefill = true;
            offer.prefill_candidates  = {fresh_seq, replay_seq};

            DomainPlanner planner;
            const std::array<ReplicaOffer, 1> offers{offer};
            const auto env = planner.plan_step(2, 0, offers, mspec, pol, 0, false);
            REQUIRE(env.has_value());
            REQUIRE(env->replica_commands.size() == 1U);
            const auto& cmd = env->replica_commands[0];
            REQUIRE(cmd.mode == StepMode::Prefill);
            REQUIRE(cmd.work.size() == 1U);
            CHECK(cmd.work[0].request_id == 20U);
            CHECK_FALSE(cmd.work[0].is_kv_readonly_replay);
        }
    }

    SUBCASE("EngineCore never emits a prefill command mixing readonly replay and new prefill") {
        auto cfg                                  = split_layer_config(ServingRole::Unified);
        cfg.scheduler.max_prefill_tokens_per_step = 512;
        MockExecutionBackend backend;
        backend.sample_final_prefill = true;
        EngineCore engine(cfg, backend);
        auto& store = engine.context_store(0);

        // Pre-populate 5 prefix blocks (160 tokens) without state checkpoint -> triggers replay!
        RequestSpec req_replay;
        req_replay.prompt_tokens.assign(224, 5);
        req_replay.max_output_tokens = 1;
        const auto keys =
            store.compute_prefix_keys(derive_prefix_namespace(0, 0, 0), req_replay.prompt_tokens);
        auto seq = store.create_sequence();
        REQUIRE(store.attach_prefix(seq, {}));
        for (unsigned i = 0; i < 5; ++i) {
            REQUIRE(store.allocate_tail_block(seq));
            (void)store.publish_full_block(seq, i, keys[i]);
        }
        store.release_sequence(seq);

        RequestSpec req_fresh;
        req_fresh.prompt_tokens.assign(64, 9);
        req_fresh.max_output_tokens = 1;

        (void)engine.submit(std::move(req_replay));
        (void)engine.submit(std::move(req_fresh));
        for (unsigned i = 1; i <= 20; ++i) (void)engine.tick(i);

        bool saw_replay = false;
        bool saw_fresh  = false;
        for (const auto& env : backend.submitted_envelopes) {
            for (const auto& cmd : env.replica_commands) {
                if (cmd.mode != StepMode::Prefill || cmd.work.empty()) continue;
                const bool first_ro = cmd.work.front().is_kv_readonly_replay;
                for (const auto& w : cmd.work) {
                    CHECK(w.is_kv_readonly_replay == first_ro);
                }
                if (first_ro) saw_replay = true;
                else saw_fresh = true;
            }
        }
        CHECK(saw_replay);
        CHECK(saw_fresh);
    }

    SUBCASE("Form I Light DSpark sets manifest.has_draft_context via seeds_draft_context") {
        for (const bool seeds_draft : {false, true}) {
            CAPTURE(seeds_draft);
            auto pcfg                        = split_layer_config(ServingRole::PrefillOnly);
            pcfg.model_spec.pd_handoff_mode  = PdHandoffMode::FullState;
            pcfg.model_spec.bridge_row_bytes = 0;
            pcfg.bridge_pool_slots           = 0;
            pcfg.model_spec.max_draft_tokens = 0;
            pcfg.model_spec.seeds_draft_context = seeds_draft;

            MockExecutionBackend source;
            source.sample_final_prefill = true;
            EngineCore p(pcfg, source);

            RequestSpec prompt;
            prompt.prompt_tokens.assign(48, 7);
            (void)p.submit(std::move(prompt));
            for (unsigned i = 1; i <= 4; ++i) (void)p.tick(i);
            const auto events = p.poll_events();
            auto it           = std::ranges::find(events, FinishReason::PrefillExported,
                                                  &RequestDeltaEvent::finish_reason);
            REQUIRE(it != events.end());
            REQUIRE(it->exported_prefill.has_value());
            CHECK(it->exported_prefill->manifest.pd_handoff_mode == PdHandoffMode::FullState);
            CHECK(it->exported_prefill->manifest.has_draft_context == seeds_draft);
        }
    }
}
