#include "ninfer/engine/engine.h"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::engine {
namespace {

std::uint32_t ceil_blocks(std::uint32_t tokens, std::uint32_t block_tokens) noexcept {
    if (block_tokens == 0 || tokens == 0) return 0;
    return (tokens + block_tokens - 1U) / block_tokens;
}

bool is_eos_token(TokenId tok, const model::ModelSpec& spec) noexcept {
    return std::ranges::find(spec.eos_token_ids, tok) != spec.eos_token_ids.end();
}

} // namespace

struct EngineCore::Impl {
    struct RequestRecord {
        model::RequestId id             = 0;
        std::uint32_t replica_id        = 0;
        std::uint32_t local_replica_idx = 0;
        context::SequenceId seq_id      = context::kInvalidId;
        std::uint64_t namespace_id      = 0;
        std::uint64_t arrival_ns        = 0;
        std::vector<TokenId> prompt_tokens;
        std::vector<context::MultimodalTag> mm_tags;
        std::vector<TokenId> generated_tokens;
        std::uint32_t max_output_tokens = 0;
        std::uint32_t computed_tokens   = 0;
        std::uint32_t published_blocks  = 0;
        std::uint32_t active_state_slot = 0;
        std::uint32_t in_flight_count   = 0;
        std::uint32_t preemption_count  = 0;
        bool high_priority_recovery     = false;
        bool cancel_requested           = false;
        bool imported_from_pd           = false;
        RequestPhase phase              = RequestPhase::Queued;
        FinishReason finish_reason      = FinishReason::None;
        std::unique_ptr<text::GrammarSession> grammar;
        AdaptiveSpecState spec_state;

        [[nodiscard]] std::uint32_t total_tokens() const noexcept {
            return static_cast<std::uint32_t>(prompt_tokens.size() + generated_tokens.size());
        }

        [[nodiscard]] std::vector<TokenId> all_tokens() const {
            std::vector<TokenId> out;
            out.reserve(prompt_tokens.size() + generated_tokens.size());
            out.insert(out.end(), prompt_tokens.begin(), prompt_tokens.end());
            out.insert(out.end(), generated_tokens.begin(), generated_tokens.end());
            return out;
        }
    };

    struct ReplicaState {
        std::uint32_t replica_id = 0;
        std::unique_ptr<context::ContextStore> store;
        std::deque<model::RequestId> recovery_queue;
        std::deque<model::RequestId> pending_queue;
        std::vector<model::RequestId> active_ids;
        bool prefill_frozen = false;
    };

    EngineConfig config;
    model::ExecutionBackend& backend;
    text::GrammarCompiler* grammar_compiler = nullptr;
    StepObserver* observer                  = nullptr;
    StepScheduler scheduler;
    DomainPlanner domain_planner;
    FlightWindow flight_window;
    StallWatchdog watchdog;

    ServingRole role = ServingRole::Unified;
    std::optional<ServingRole> pending_role;
    bool paused                  = false;
    bool coupled_domain          = false;
    std::uint32_t pp_size        = 1;
    std::uint32_t block_tokens   = 0;
    bool has_durable_fixed_state = false;

    model::RequestId next_request_id  = 1;
    model::StepId next_step_id        = 1;
    model::StepId last_submitted_step = 0;
    std::uint64_t eplb_epoch          = 0;
    std::uint64_t weight_epoch        = 0;
    context::CompletedEpochs completed_epochs{};

    std::vector<ReplicaState> replicas;
    std::unordered_map<std::uint32_t, std::uint32_t> replica_id_to_local;
    std::unordered_map<model::RequestId, RequestRecord> requests;
    std::vector<RequestDeltaEvent> events;
    EngineStats stats{};

    Impl(EngineConfig cfg, model::ExecutionBackend& be, text::GrammarCompiler* gc,
         StepObserver* obs)
        : config(std::move(cfg)), backend(be), grammar_compiler(gc), observer(obs),
          scheduler(config.scheduler),
          flight_window(resolve_pp_size(config),
                        config.scheduler.speculative.enabled &&
                            config.scheduler.speculative.max_draft_tokens > 0 &&
                            config.model_spec.max_draft_tokens > 0,
                        config.model_spec.decode_overlap_supported),
          watchdog(config.stall_timeout_ns), role(config.initial_role) {
        if (config.topology.domains.empty()) {
            config.topology = model::build_topology(model::ParallelConfig{});
        }
        const auto& dom = config.topology.domain(config.domain_id);
        coupled_domain  = dom.coupled_ep || dom.coupled_vocab || (dom.replica_ids.size() > 1);
        pp_size         = config.topology.config.pp_size;
        block_tokens    = config.model_spec.context_schema.block_tokens;
        has_durable_fixed_state = config.model_spec.context_schema.has_durable_fixed_state;

        replicas.reserve(dom.replica_ids.size());
        for (std::uint32_t i = 0; i < dom.replica_ids.size(); ++i) {
            const std::uint32_t rid = dom.replica_ids[i];
            ReplicaState rs;
            rs.replica_id = rid;
            rs.store = std::make_unique<context::ContextStore>(config.model_spec.context_schema,
                                                               config.context_config);
            replica_id_to_local[rid] = i;
            replicas.push_back(std::move(rs));
        }
    }

    static std::uint32_t resolve_pp_size(const EngineConfig& cfg) noexcept {

        return cfg.topology.domains.empty() ? std::max(1U, cfg.topology.config.pp_size)
                                            : std::max(1U, cfg.topology.config.pp_size);
    }

    [[nodiscard]] std::uint32_t choose_replica(std::optional<std::uint32_t> target) const {
        if (target.has_value()) {
            const auto it = replica_id_to_local.find(*target);
            if (it == replica_id_to_local.end()) {
                throw std::invalid_argument("RequestSpec target_replica_id not in engine domain");
            }
            return it->second;
        }
        std::uint32_t best_idx = 0;
        std::size_t best_load  = replicas[0].active_ids.size() + replicas[0].pending_queue.size() +
                                replicas[0].recovery_queue.size();
        for (std::uint32_t i = 1; i < replicas.size(); ++i) {
            const std::size_t load = replicas[i].active_ids.size() +
                                     replicas[i].pending_queue.size() +
                                     replicas[i].recovery_queue.size();
            if (load < best_load) {
                best_load = load;
                best_idx  = i;
            }
        }
        return best_idx;
    }

    void remove_active_id(ReplicaState& rep, model::RequestId id) noexcept {
        const auto it = std::ranges::find(rep.active_ids, id);
        if (it != rep.active_ids.end()) rep.active_ids.erase(it);
    }

    [[nodiscard]] context::RetirementFence
    current_compute_fence(model::StepId step_id) const noexcept {
        context::RetirementFence f;
        f.compute_epoch = step_id;
        return f;
    }

    void finish_request(RequestRecord& req, FinishReason reason, model::StepId release_fence_step,
                        std::string err = {}) {
        auto& rep = replicas[req.local_replica_idx];
        remove_active_id(rep, req.id);
        if (req.seq_id != context::kInvalidId) {
            rep.store->release_sequence(req.seq_id, current_compute_fence(release_fence_step));
            req.seq_id = context::kInvalidId;
        }
        if (req.grammar) req.grammar->discard();

        req.finish_reason = reason;
        if (reason == FinishReason::Cancelled) {
            req.phase = RequestPhase::Cancelled;
        } else if (reason == FinishReason::Error) {
            req.phase = RequestPhase::Failed;
        } else {
            req.phase = RequestPhase::Completed;
        }

        RequestDeltaEvent ev;
        ev.request_id    = req.id;
        ev.finished      = true;
        ev.finish_reason = reason;
        ev.error         = std::move(err);
        events.push_back(std::move(ev));
    }

    // Attempts to free Device memory by evicting cold cache entries (excluding protected nodes).
    std::size_t try_evict_cold(ReplicaState& rep, std::size_t target_bytes,
                               std::span<const context::NodeId> excluded_nodes = {}) {
        if (target_bytes == 0) target_bytes = context::kChunkBytes;
        const std::size_t freed = rep.store->evict_to_free(
            context::StorageTier::Device, target_bytes,
            current_compute_fence(completed_epochs.compute_epoch), excluded_nodes);
        (void)rep.store->advance_completed_epochs(completed_epochs);
        return freed;
    }

    // Ensures seq has at least needed_blocks allocated. Returns false if still OOM.
    bool ensure_tail_blocks(ReplicaState& rep, RequestRecord& req, std::uint32_t needed_blocks) {
        if (block_tokens == 0 || req.seq_id == context::kInvalidId) return true;
        while (rep.store->sequence_total_blocks(req.seq_id) < needed_blocks) {
            if (rep.store->allocate_tail_block(req.seq_id).has_value()) continue;
            // First try evicting cold unpinned cache.
            try_evict_cold(rep, context::kChunkBytes * 2);
            if (rep.store->allocate_tail_block(req.seq_id).has_value()) continue;
            return false;
        }
        return true;
    }

    // vLLM v1 style Recompute preemption: pick youngest active victim != protected_id,
    // immediately release its L3 sequence, and push it to the front of high-priority recovery.
    bool try_preempt_victim(ReplicaState& rep, model::RequestId protected_id) {
        RequestRecord* victim = nullptr;
        for (model::RequestId id : rep.active_ids) {
            if (id == protected_id) continue;
            auto& cand = requests.at(id);
            if (cand.in_flight_count > 0) continue; // Don't yank while GPU is writing it
            if (!victim) {
                victim = &cand;
                continue;
            }
            // Prefer preempting Prefilling before Decoding; then youngest (largest arrival / id).
            const bool cand_prefill   = cand.computed_tokens < cand.total_tokens();
            const bool victim_prefill = victim->computed_tokens < victim->total_tokens();
            if (cand_prefill != victim_prefill) {
                if (cand_prefill) victim = &cand;
            } else if (cand.arrival_ns > victim->arrival_ns ||
                       (cand.arrival_ns == victim->arrival_ns && cand.id > victim->id)) {
                victim = &cand;
            }
        }
        if (!victim) return false;

        // If any optimistic step is flying on this replica, mark it for discard.
        const auto [discard_step, discarded_n] =
            flight_window.mark_optimistic_discard_for_replica(rep.replica_id);
        stats.optimistic_rollbacks += discarded_n;

        const model::StepId fence_step =
            discard_step > 0 ? discard_step : completed_epochs.compute_epoch;

        remove_active_id(rep, victim->id);
        if (victim->seq_id != context::kInvalidId) {
            rep.store->release_sequence(victim->seq_id, current_compute_fence(fence_step));
            victim->seq_id = context::kInvalidId;
        }
        (void)rep.store->advance_completed_epochs(completed_epochs);

        victim->computed_tokens        = 0;
        victim->published_blocks       = 0;
        victim->active_state_slot      = 0;
        victim->phase                  = RequestPhase::PreemptedRecovery;
        victim->high_priority_recovery = true;
        ++victim->preemption_count;

        rep.recovery_queue.push_front(victim->id);
        rep.prefill_frozen = true;
        ++stats.preemptions;
        if (observer) observer->on_preempt(victim->id, rep.replica_id);
        return true;
    }

    void publish_completed_blocks(ReplicaState& rep, RequestRecord& req) {
        if (block_tokens == 0 || req.seq_id == context::kInvalidId) return;
        const std::uint32_t full_blocks = req.computed_tokens / block_tokens;
        if (full_blocks <= req.published_blocks) return;

        const auto tokens = req.all_tokens();
        const auto keys   = rep.store->compute_prefix_keys(req.namespace_id, tokens, req.mm_tags);

        while (req.published_blocks < full_blocks && req.published_blocks < keys.size()) {
            const std::uint32_t b = req.published_blocks;
            const auto pub        = rep.store->publish_full_block(
                req.seq_id, b, keys[b], current_compute_fence(last_submitted_step));
            ++req.published_blocks;

            if (has_durable_fixed_state && config.checkpoint_interval_blocks > 0 &&
                ((b + 1U) % config.checkpoint_interval_blocks == 0)) {
                (void)rep.store->publish_state_checkpoint(req.seq_id, pub.node_id,
                                                          /*copy_mode=*/true);
            }
        }
    }

    bool admit_one_from_queue(ReplicaState& rep, std::deque<model::RequestId>& q) {
        while (!q.empty()) {
            const model::RequestId id = q.front();
            auto& req                 = requests.at(id);
            if (req.cancel_requested) {
                q.pop_front();
                finish_request(req, FinishReason::Cancelled, completed_epochs.compute_epoch);
                continue;
            }
            if (rep.active_ids.size() >= config.scheduler.max_batch_size) return false;

            const bool use_double_slot = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                         config.model_spec.decode_overlap_supported;

            context::PrefixMatch match{};
            const auto tokens = req.all_tokens();
            if (config.enable_prefix_cache && block_tokens > 0 && !tokens.empty()) {
                const auto keys =
                    rep.store->compute_prefix_keys(req.namespace_id, tokens, req.mm_tags);
                if (!keys.empty()) {
                    match = rep.store->match_prefix(keys, /*allow_host_hit=*/true);
                    // Ensure at least 1 token remains for forward logits unless imported_from_pd.
                    if (!req.imported_from_pd &&
                        match.matched_blocks * block_tokens >= tokens.size() &&
                        match.matched_blocks > 0) {
                        --match.matched_blocks;
                        match.node_ids.resize(match.matched_blocks);
                        if (match.checkpoint_node.has_value() && match.matched_blocks == 0) {
                            match.checkpoint_node.reset();
                        } else if (match.checkpoint_node.has_value()) {
                            match.checkpoint_node = match.node_ids.back();
                        }
                    }
                }
            }

            const context::SequenceId seq_id = rep.store->create_sequence(use_double_slot);
            auto attach = rep.store->attach_prefix(seq_id, match, config.enable_warm_hint);
            if (!attach.has_value()) {
                // First reclaim cold cache WITHOUT evicting the matched prefix/checkpoint nodes!
                (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
                attach = rep.store->attach_prefix(seq_id, match, config.enable_warm_hint);
                if (!attach.has_value() && !match.node_ids.empty()) {
                    // Fallback: unexcluded reclaim + re-match prefix cleanly.
                    (void)try_evict_cold(rep, context::kChunkBytes * 2);
                    const auto keys =
                        rep.store->compute_prefix_keys(req.namespace_id, tokens, req.mm_tags);
                    match = keys.empty() ? context::PrefixMatch{}
                                         : rep.store->match_prefix(keys, /*allow_host_hit=*/true);
                    if (!req.imported_from_pd &&
                        match.matched_blocks * block_tokens >= tokens.size() &&
                        match.matched_blocks > 0) {
                        --match.matched_blocks;
                        match.node_ids.resize(match.matched_blocks);
                        if (match.checkpoint_node.has_value() && match.matched_blocks == 0) {
                            match.checkpoint_node.reset();
                        } else if (match.checkpoint_node.has_value()) {
                            match.checkpoint_node = match.node_ids.back();
                        }
                    }
                    attach = rep.store->attach_prefix(seq_id, match, config.enable_warm_hint);
                }
            }
            if (!attach.has_value()) {
                rep.store->release_sequence(seq_id,
                                            current_compute_fence(completed_epochs.compute_epoch));
                return false;
            }

            // Note: if any matched blocks live only on Host tier, promote synchronously in pure
            // CPU engine simulation (real GPU backends handle Host->Device async via
            // BackgroundPlane).
            for (context::NodeId nid : attach->blocks_needing_promote) {
                auto plan =
                    rep.store->begin_promote_to_device(nid, context::MigrationTarget::PagedBlock);
                if (plan.has_value()) { rep.store->complete_promote_to_device(plan->id); }
            }

            q.pop_front();
            req.seq_id            = seq_id;
            req.active_state_slot = 0;
            req.published_blocks  = match.matched_blocks;
            if (req.imported_from_pd) {
                req.computed_tokens = req.total_tokens();
                req.phase           = RequestPhase::Decoding;
            } else {
                req.computed_tokens = match.matched_blocks * block_tokens;
                req.phase = (req.computed_tokens < req.total_tokens()) ? RequestPhase::Prefilling
                                                                       : RequestPhase::Decoding;
            }

            // Pre-allocate first tail block if needed; if OOM on admission, cleanly roll back.
            const std::uint32_t init_needed =
                ceil_blocks(std::min<std::uint32_t>(
                                req.total_tokens(),
                                req.computed_tokens + config.scheduler.max_prefill_tokens_per_step),
                            block_tokens);
            if (!ensure_tail_blocks(rep, req, init_needed)) {
                rep.store->release_sequence(seq_id,
                                            current_compute_fence(completed_epochs.compute_epoch));
                req.seq_id           = context::kInvalidId;
                req.computed_tokens  = 0;
                req.published_blocks = 0;
                q.push_front(req.id);
                return false;
            }

            rep.active_ids.push_back(req.id);
            return true;
        }
        return false;
    }

    void admit_requests() {
        if (paused || pending_role.has_value()) return;
        for (auto& rep : replicas) {
            // Re-enable new prefill admission once recovery queue drains and Device has room.
            if (rep.prefill_frozen && rep.recovery_queue.empty()) {
                const auto cap            = rep.store->capacity();
                const std::size_t min_buf = std::max<std::size_t>(
                    config.model_spec.context_schema.device_paged_bytes_per_block * 2,
                    std::size_t{1});
                if (rep.active_ids.empty() || cap.device.avail_bytes >= min_buf) {
                    rep.prefill_frozen = false;
                }
            }

            // Always admit preempted victims FIRST (even while new prefill is frozen).
            while (admit_one_from_queue(rep, rep.recovery_queue)) {}

            if (rep.prefill_frozen) continue;

            if (role == ServingRole::DecodeOnly) {
                // Only admit imported_from_pd requests in DecodeOnly mode.
                if (!rep.pending_queue.empty() &&
                    requests.at(rep.pending_queue.front()).imported_from_pd) {
                    while (!rep.pending_queue.empty() &&
                           requests.at(rep.pending_queue.front()).imported_from_pd &&
                           admit_one_from_queue(rep, rep.pending_queue)) {}
                }
                continue;
            }
            while (admit_one_from_queue(rep, rep.pending_queue)) {}
        }
    }

    bool poll_and_process_outcomes(std::uint64_t now_ns) {
        bool progressed = false;
        // Pump two-phase async CPU decisions (e.g., speculative draft proposal masks).
        for (auto& needed : backend.poll_decisions(now_ns)) {
            progressed = true;
            model::DecisionBatch batch;
            batch.step_id     = needed.step_id;
            batch.flight_slot = needed.flight_slot;
            batch.replica_id  = needed.replica_id;
            batch.stage       = needed.stage;
            batch.inputs.reserve(needed.requests.size());
            for (const auto& dreq : needed.requests) {
                model::SequenceDecisionInput in;
                in.request_id      = dreq.request_id;
                in.seq_id          = dreq.seq_id;
                in.approved_drafts = dreq.proposed_drafts;
                const auto rit     = requests.find(dreq.request_id);
                if (rit != requests.end() && rit->second.grammar) {
                    auto& gs              = *rit->second.grammar;
                    const std::size_t pos = in.approved_drafts.size() + 1;
                    in.grammar_mask.resize(pos * gs.mask_words());
                    const auto res = gs.fill_masks_ex(in.approved_drafts, in.grammar_mask);
                    in.mask_active = res.active_mask != 0;
                    in.dead_end    = res.dead_mask != 0;
                }
                batch.inputs.push_back(std::move(in));
            }
            backend.submit_decisions(batch);
        }

        auto outcomes = backend.poll_outcomes(now_ns);
        if (outcomes.empty()) return progressed;

        for (auto& outcome : outcomes) {
            if (observer) observer->on_step_completed(outcome);

            completed_epochs.compute_epoch =
                std::max(completed_epochs.compute_epoch, outcome.completed_epochs.compute_epoch);
            completed_epochs.pipeline_epoch =
                std::max(completed_epochs.pipeline_epoch, outcome.completed_epochs.pipeline_epoch);
            completed_epochs.transfer_epoch =
                std::max(completed_epochs.transfer_epoch, outcome.completed_epochs.transfer_epoch);

            auto finished_flight = flight_window.record_outcome(std::move(outcome));
            if (!finished_flight.has_value()) continue;

            ++stats.steps_completed;

            // Advance epochs on every replica store before processing completions.
            for (auto& rep : replicas) {
                (void)rep.store->advance_completed_epochs(completed_epochs);
            }

            if (finished_flight->discard_on_complete) {
                handle_discarded_flight(*finished_flight);
                continue;
            }

            handle_committed_flight(*finished_flight);
        }
        return true;
    }

    void handle_discarded_flight(const InFlightStep& flight) {
        // Discarded optimistic step k+1:
        // - Ignore all generated tokens;
        // - Restore active_state_slot back to pristine step k slot;
        // - Truncate any unpublished tail blocks allocated optimistically;
        // - Decrement in_flight_count.
        for (const auto& cmd : flight.envelope.replica_commands) {
            const auto local_it = replica_id_to_local.find(cmd.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            for (const auto& w : cmd.work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;

                if (req.seq_id != context::kInvalidId) {
                    rep.store->swap_active_state_slot(req.seq_id);
                    req.active_state_slot ^= 1U;
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(completed_epochs.compute_epoch));
                }
            }
            (void)rep.store->advance_completed_epochs(completed_epochs);
        }
    }

    void handle_committed_flight(const InFlightStep& flight) {
        for (const auto& out : flight.collected_outcomes) {
            const auto local_it = replica_id_to_local.find(out.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            // Match command for this replica.
            const model::StepCommand* cmd_ptr = nullptr;
            for (const auto& c : flight.envelope.replica_commands) {
                if (c.replica_id == out.replica_id) {
                    cmd_ptr = &c;
                    break;
                }
            }
            if (!cmd_ptr) continue;

            // Index outputs by request_id.
            std::unordered_map<model::RequestId, const model::SequenceStepOutput*> out_map;
            out_map.reserve(out.outputs.size());
            for (const auto& so : out.outputs) out_map[so.request_id] = &so;

            bool batch_invalidated = !out.ok();
            std::vector<model::RequestId> to_finish_eos;
            std::vector<model::RequestId> to_finish_len;
            std::vector<model::RequestId> to_finish_cancel;
            std::vector<model::RequestId> to_finish_prefill_export;

            for (const auto& w : cmd_ptr->work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;

                if (!out.ok()) {
                    finish_request(req, FinishReason::Error, last_submitted_step, out.error);
                    continue;
                }

                if (req.cancel_requested) {
                    batch_invalidated = true;
                    to_finish_cancel.push_back(req.id);
                    continue;
                }

                const auto so_it = out_map.find(w.request_id);
                if (cmd_ptr->mode == model::StepMode::Prefill) {
                    req.computed_tokens =
                        std::min(req.total_tokens(), req.computed_tokens + w.token_count);
                    publish_completed_blocks(rep, req);

                    if (req.computed_tokens == req.total_tokens()) {
                        // Prefill complete!
                        req.high_priority_recovery = false;
                        if (role == ServingRole::PrefillOnly) {
                            // PrefillOnly finishes after prompt KV is computed and emitted.
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId first_tok = so_it->second->generated_tokens.front();
                                if (req.grammar) {
                                    req.grammar->accept(first_tok);
                                    req.grammar->confirm();
                                }
                                req.generated_tokens.push_back(first_tok);
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                ev.new_tokens.push_back(first_tok);
                                events.push_back(std::move(ev));
                            }
                            to_finish_prefill_export.push_back(req.id);
                        } else {
                            // Transition to Decoding; emit first sampled token if backend returned
                            // one.
                            req.phase = RequestPhase::Decoding;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId tok = so_it->second->generated_tokens.front();
                                const bool hit_eos =
                                    so_it->second->hit_eos || is_eos_token(tok, config.model_spec);
                                if (req.grammar) {
                                    req.grammar->accept(tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.generated_tokens.push_back(tok);
                                    ++req.computed_tokens;
                                    publish_completed_blocks(rep, req);
                                }
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                if (!hit_eos) ev.new_tokens.push_back(tok);
                                events.push_back(std::move(ev));

                                const bool grammar_done =
                                    req.grammar && req.grammar->observation().terminated;
                                if (hit_eos || grammar_done) {
                                    to_finish_eos.push_back(req.id);
                                } else if (req.generated_tokens.size() >= req.max_output_tokens) {
                                    to_finish_len.push_back(req.id);
                                }
                            }
                        }
                    }
                    continue;
                }

                // Decode or SpeculativeVerify completion.
                if (so_it == out_map.end()) continue;
                const auto& so = *so_it->second;

                if (cmd_ptr->mode == model::StepMode::SpeculativeVerify) {
                    stats.speculative_drafts_proposed += so.proposed_drafts;
                    stats.speculative_drafts_accepted += so.accepted_drafts;
                    req.spec_state.observe(so.proposed_drafts, so.accepted_drafts,
                                           config.scheduler.speculative);
                }

                std::vector<TokenId> committed_tokens;
                bool hit_eos = so.hit_eos;
                bool hit_len = false;

                for (TokenId tok : so.generated_tokens) {
                    const bool tok_is_eos = is_eos_token(tok, config.model_spec);
                    if (req.grammar) {
                        req.grammar->accept(tok);
                        req.grammar->confirm();
                    }
                    if (tok_is_eos) {
                        hit_eos = true;
                        break;
                    }
                    req.generated_tokens.push_back(tok);
                    committed_tokens.push_back(tok);
                    ++req.computed_tokens;

                    if (req.grammar && req.grammar->observation().terminated) {
                        hit_eos = true;
                        break;
                    }
                    if (req.generated_tokens.size() >= req.max_output_tokens) {
                        hit_len = true;
                        break;
                    }
                }

                publish_completed_blocks(rep, req);

                // Speculative rollback: truncate any pre-allocated excess tail blocks beyond
                // actual committed tokens!
                if (cmd_ptr->mode == model::StepMode::SpeculativeVerify &&
                    req.seq_id != context::kInvalidId && block_tokens > 0) {
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(completed_epochs.compute_epoch));
                }

                if (!committed_tokens.empty()) {
                    RequestDeltaEvent ev;
                    ev.request_id = req.id;
                    ev.new_tokens = std::move(committed_tokens);
                    events.push_back(std::move(ev));
                }

                if (hit_eos) {
                    batch_invalidated = true;
                    to_finish_eos.push_back(req.id);
                } else if (hit_len) {
                    batch_invalidated = true;
                    to_finish_len.push_back(req.id);
                }
            }

            // If Overlap Depth=1 had an optimistic step k+1 flying on this replica:
            // - If batch changed (EOS/length/cancel/error), mark step k+1 for discard and fence
            //   released sequences on step k+1's completion epoch!
            // - Otherwise promote step k+1 to authoritative so steady-state Overlap continues!
            model::StepId release_fence_step = completed_epochs.compute_epoch;
            if (batch_invalidated) {
                const auto [discard_step, count] =
                    flight_window.mark_optimistic_discard_for_replica(rep.replica_id);
                stats.optimistic_rollbacks += count;
                if (discard_step > 0) release_fence_step = discard_step;
            } else {
                flight_window.promote_oldest_optimistic(rep.replica_id);
            }

            for (model::RequestId id : to_finish_cancel) {
                finish_request(requests.at(id), FinishReason::Cancelled, release_fence_step);
            }
            for (model::RequestId id : to_finish_eos) {
                finish_request(requests.at(id), FinishReason::Eos, release_fence_step);
            }
            for (model::RequestId id : to_finish_len) {
                finish_request(requests.at(id), FinishReason::Length, release_fence_step);
            }
            for (model::RequestId id : to_finish_prefill_export) {
                finish_request(requests.at(id), FinishReason::PrefillExported, release_fence_step);
            }

            (void)rep.store->advance_completed_epochs(completed_epochs);
        }
    }

    void maybe_complete_role_switch() {
        if (!pending_role.has_value()) return;
        if (!flight_window.empty()) return;
        for (const auto& rep : replicas) {
            if (!rep.active_ids.empty()) return;
        }
        const ServingRole old_role = role;
        role                       = *pending_role;
        pending_role.reset();
        if (observer) observer->on_role_switched(old_role, role);
    }

    bool try_submit_next_step(std::uint64_t now_ns) {
        if (paused || !flight_window.has_free_slot()) return false;

        const bool is_overlap_second = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                       (flight_window.in_flight_count() == 1);

        // When launching the optimistic second slot of Overlap Depth=1, only overlap if the
        // currently flying step is a pure non-grammar Decode step without pending discard.
        if (is_overlap_second) {
            const auto& first = flight_window.active_flights().front();
            if (first.discard_on_complete) return false;
            for (const auto& cmd : first.envelope.replica_commands) {
                if (cmd.mode != model::StepMode::Decode &&
                    cmd.mode != model::StepMode::ZeroSource) {
                    return false;
                }
                if (cmd.split_head_decision) return false;
            }
        }

        // Build per-replica offers.
        std::vector<ReplicaOffer> offers;
        offers.reserve(replicas.size());

        const std::uint32_t free_slots = flight_window.free_slots();
        for (auto& rep : replicas) {
            std::vector<SchedulableSeq> candidates;
            candidates.reserve(rep.active_ids.size());

            for (model::RequestId id : rep.active_ids) {
                const auto& req = requests.at(id);
                if (req.cancel_requested) continue;
                if (is_overlap_second) {
                    // Overlap Depth=1 step k+1 runs the SAME decode batch already in flight (1
                    // flight).
                    if (req.in_flight_count != 1 || req.computed_tokens < req.total_tokens()) {
                        continue;
                    }
                } else {
                    // Normal / Speculative / PP micro-batch: do not double-schedule a sequence
                    // already in flight.
                    if (req.in_flight_count > 0) continue;
                }

                SchedulableSeq s;
                s.request_id             = req.id;
                s.seq_id                 = req.seq_id;
                s.arrival_ns             = req.arrival_ns;
                s.computed_tokens        = req.computed_tokens + (is_overlap_second ? 1U : 0U);
                s.total_tokens           = req.total_tokens() + (is_overlap_second ? 1U : 0U);
                s.max_output_tokens      = req.max_output_tokens;
                s.generated_tokens       = static_cast<std::uint32_t>(req.generated_tokens.size());
                s.active_state_slot      = req.active_state_slot;
                s.draft_budget           = req.spec_state.current_budget;
                s.high_priority_recovery = req.high_priority_recovery;
                s.has_grammar            = (req.grammar != nullptr);
                candidates.push_back(s);
            }

            const bool freeze_for_overlap = is_overlap_second;
            offers.push_back(scheduler.build_offer(rep.replica_id, free_slots, role,
                                                   freeze_for_overlap, candidates,
                                                   config.model_spec, now_ns));
        }

        const model::StepId step_id     = next_step_id;
        const std::uint32_t flight_slot = flight_window.allocate_slot();
        auto env_opt =
            domain_planner.plan_step(step_id, flight_slot, offers, config.model_spec,
                                     config.scheduler, eplb_epoch, weight_epoch, coupled_domain);
        if (!env_opt.has_value()) return false;

        auto& env = *env_opt;

        // In PipelineMicroBatch (pp_size > 1), cap per-microbatch sequence count so multiple
        // micro-batches can simultaneously fill up to P+2 flights.
        if (flight_window.mode() == FlightMode::PipelineMicroBatch) {
            for (auto& cmd : env.replica_commands) {
                if (cmd.work.size() > 1) {
                    const auto slices =
                        FlightWindow::split_micro_batches(cmd.work, flight_window.max_flights());
                    if (!slices.empty()) cmd.work = slices.front();
                }
            }
        }

        // Prepare each replica command:
        // 1) Stage 1 Proposal + Stage 2 GrammarSession masks (for SpeculativeVerify & constrained
        // Decode) 2) Ensure L3 tail blocks exist, triggering Recompute preemption on OOM! 3) Swap
        // active_state_slot for Overlap Depth=1 optimistic step k+1.
        for (auto& cmd : env.replica_commands) {
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                continue;
            }
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];

            // Speculative drafts are proposed asynchronously by the backend via
            // poll_decisions(DraftProposal) / submit_decisions(); reserve up to draft_budget here.
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                std::uint32_t max_k = 0;
                for (const auto& w : cmd.work) {
                    max_k = std::max<std::uint32_t>(max_k, w.draft_budget);
                }
                cmd.verify_width = max_k + 1;
            }

            // Stage 2: Allocate tail blocks (with Recompute preemption on OOM!) + compute masks.
            for (auto it = cmd.work.begin(); it != cmd.work.end();) {
                auto& req                    = requests.at(it->request_id);
                std::uint32_t horizon_tokens = req.total_tokens();
                if (cmd.mode == model::StepMode::Prefill) {
                    horizon_tokens = req.computed_tokens + it->token_count;
                } else if (cmd.mode == model::StepMode::SpeculativeVerify) {
                    horizon_tokens = req.total_tokens() + it->draft_budget + 1U;
                } else {
                    // Decode (if optimistic step k+1, reserve +2 ahead of committed total_tokens).
                    horizon_tokens = req.total_tokens() + (is_overlap_second ? 2U : 1U);
                }

                const std::uint32_t needed_blocks = ceil_blocks(horizon_tokens, block_tokens);
                bool alloc_ok                     = ensure_tail_blocks(rep, req, needed_blocks);
                while (!alloc_ok) {
                    if (!try_preempt_victim(rep, req.id)) break;
                    alloc_ok = ensure_tail_blocks(rep, req, needed_blocks);
                }

                if (!alloc_ok) {
                    // Even after preempting every possible victim, cannot fit this tick (likely
                    // waiting for in-flight retirement fence to release blocks). Drop from this
                    // step and retry next tick!
                    it = cmd.work.erase(it);
                    continue;
                }

                // Populate input_tokens for backend.
                if (cmd.mode == model::StepMode::Prefill) {
                    const auto all            = req.all_tokens();
                    const std::uint32_t begin = std::min<std::uint32_t>(
                        it->token_offset, static_cast<std::uint32_t>(all.size()));
                    const std::uint32_t end = std::min<std::uint32_t>(
                        begin + it->token_count, static_cast<std::uint32_t>(all.size()));
                    it->input_tokens.assign(all.begin() + begin, all.begin() + end);
                } else {
                    const auto all = req.all_tokens();
                    if (!all.empty()) it->input_tokens = {all.back()};
                }

                // Compute exact XGrammar bitmasks (1 mask for Decode, K+1 masks for Speculative).
                if (req.grammar != nullptr && cmd.mode != model::StepMode::Prefill) {
                    const std::size_t positions = it->draft_tokens.size() + 1;
                    it->grammar_mask.assign(positions * req.grammar->mask_words(), 0U);
                    (void)req.grammar->masks(it->draft_tokens, it->grammar_mask);
                    it->has_grammar_mask = true;
                }
                ++it;
            }

            // If preemption pruned all work from a non-ZeroSource command, convert to ZeroSource.
            if (cmd.work.empty()) { cmd.mode = model::StepMode::ZeroSource; }
        }

        // Verify at least one replica still has active work.
        const bool any_real_work =
            std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                return c.mode != model::StepMode::ZeroSource && c.mode != model::StepMode::Idle &&
                       !c.work.empty();
            });
        if (!any_real_work) return false;

        // Commit launch bookkeeping: increment in_flight_count and swap double slot if optimistic.
        for (auto& cmd : env.replica_commands) {
            if (cmd.mode == model::StepMode::ZeroSource) {
                ++stats.zero_source_commands;
                continue;
            }
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
            for (auto& w : cmd.work) {
                auto& req = requests.at(w.request_id);
                if (is_overlap_second && req.seq_id != context::kInvalidId) {
                    rep.store->swap_active_state_slot(req.seq_id);
                    req.active_state_slot ^= 1U;
                    w.active_state_slot = req.active_state_slot;
                }
                ++req.in_flight_count;
            }
        }

        if (env.is_hybrid_step) ++stats.hybrid_domain_steps;
        ++next_step_id;
        last_submitted_step = env.step_id;
        ++stats.steps_submitted;

        const SpeculativeStage spec_stage =
            (flight_window.mode() == FlightMode::SpeculativeFourStage)
                ? SpeculativeStage::TargetVerify
                : SpeculativeStage::Idle;

        if (observer) observer->on_step_submitted(env);
        backend.submit_envelope(env);
        flight_window.register_submit(std::move(env), now_ns, is_overlap_second, spec_stage);
        return true;
    }
};

EngineCore::EngineCore(EngineConfig config, model::ExecutionBackend& backend,
                       text::GrammarCompiler* grammar_compiler, StepObserver* observer)
    : impl_(std::make_unique<Impl>(std::move(config), backend, grammar_compiler, observer)) {}

EngineCore::~EngineCore()                                = default;
EngineCore::EngineCore(EngineCore&&) noexcept            = default;
EngineCore& EngineCore::operator=(EngineCore&&) noexcept = default;

model::RequestId EngineCore::submit(RequestSpec spec) {
    if (!spec.imported_from_pd && spec.prompt_tokens.empty()) {
        throw std::invalid_argument("EngineCore::submit prompt_tokens cannot be empty");
    }
    const model::RequestId id = spec.request_id != 0 ? spec.request_id : impl_->next_request_id++;
    if (impl_->requests.contains(id)) {
        throw std::invalid_argument("EngineCore::submit duplicate request_id");
    }
    if (id >= impl_->next_request_id) impl_->next_request_id = id + 1;

    const std::uint32_t local_idx = impl_->choose_replica(spec.target_replica_id);
    auto& rep                     = impl_->replicas[local_idx];

    Impl::RequestRecord rec;
    rec.id                = id;
    rec.replica_id        = rep.replica_id;
    rec.local_replica_idx = local_idx;
    rec.namespace_id      = spec.namespace_id;
    rec.arrival_ns        = spec.arrival_ns;
    rec.prompt_tokens     = std::move(spec.prompt_tokens);
    rec.mm_tags           = std::move(spec.mm_tags);
    rec.max_output_tokens = spec.max_output_tokens;
    rec.imported_from_pd  = spec.imported_from_pd;
    rec.phase             = RequestPhase::Queued;
    rec.spec_state.reset(std::min(impl_->config.scheduler.speculative.max_draft_tokens,
                                  impl_->config.model_spec.max_draft_tokens));

    if (spec.constraint.has_value()) {
        if (!impl_->grammar_compiler) {
            throw std::invalid_argument(
                "EngineCore::submit request has OutputConstraint but GrammarCompiler is null");
        }
        rec.grammar = impl_->grammar_compiler->compile(*spec.constraint, spec.reasoning_close,
                                                       spec.continuation);
    }

    impl_->requests.emplace(id, std::move(rec));
    rep.pending_queue.push_back(id);
    return id;
}

bool EngineCore::cancel(model::RequestId request_id) {
    const auto it = impl_->requests.find(request_id);
    if (it == impl_->requests.end()) return false;
    auto& req = it->second;
    if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
        req.phase == RequestPhase::Failed) {
        return false;
    }

    req.cancel_requested = true;
    auto& rep            = impl_->replicas[req.local_replica_idx];

    if (req.in_flight_count == 0) {
        // Not in flight: cancel immediately!
        std::erase(rep.pending_queue, request_id);
        std::erase(rep.recovery_queue, request_id);
        impl_->finish_request(req, FinishReason::Cancelled, impl_->completed_epochs.compute_epoch);
        (void)rep.store->advance_completed_epochs(impl_->completed_epochs);
        return true;
    }

    // In flight: invalidate any optimistic step k+1 on this replica immediately.
    const auto [discard_step, count] =
        impl_->flight_window.mark_optimistic_discard_for_replica(rep.replica_id);
    (void)discard_step;
    impl_->stats.optimistic_rollbacks += count;
    return true;
}

std::vector<RequestDeltaEvent> EngineCore::poll_events() {
    std::vector<RequestDeltaEvent> out;
    out.swap(impl_->events);
    return out;
}

std::optional<RequestStatusView> EngineCore::request_status(model::RequestId id) const {
    const auto it = impl_->requests.find(id);
    if (it == impl_->requests.end()) return std::nullopt;
    const auto& r = it->second;
    RequestStatusView view;
    view.request_id             = r.id;
    view.replica_id             = r.replica_id;
    view.phase                  = r.phase;
    view.finish_reason          = r.finish_reason;
    view.prompt_tokens          = static_cast<std::uint32_t>(r.prompt_tokens.size());
    view.computed_tokens        = r.computed_tokens;
    view.generated_tokens       = static_cast<std::uint32_t>(r.generated_tokens.size());
    view.preemption_count       = r.preemption_count;
    view.high_priority_recovery = r.high_priority_recovery;
    return view;
}

bool EngineCore::tick(std::uint64_t now_ns) {
    bool progressed = false;

    // 1. Poll completed steps and commit / rollback.
    if (impl_->poll_and_process_outcomes(now_ns)) progressed = true;

    // 2. Check stall watchdog.
    if (const auto stall = impl_->watchdog.check(impl_->flight_window, now_ns)) {
        impl_->stats.healthy = false;
        if (impl_->observer) impl_->observer->on_stall(stall->oldest_step_id, stall->elapsed_ns);
    }

    // 3. Complete pending hot role switch once drained.
    impl_->maybe_complete_role_switch();

    // 4. Admit queued / preempted-recovery requests.
    impl_->admit_requests();

    // 5. Submit next step (or optimistic Overlap Depth=1 slot / PP micro-batch).
    if (impl_->try_submit_next_step(now_ns)) progressed = true;

    return progressed;
}

void EngineCore::request_role_switch(ServingRole new_role) {
    if (new_role == impl_->role && !impl_->pending_role.has_value()) return;
    impl_->pending_role = new_role;
    impl_->maybe_complete_role_switch();
}

ServingRole EngineCore::serving_role() const noexcept { return impl_->role; }

std::optional<ServingRole> EngineCore::pending_role_switch() const noexcept {
    return impl_->pending_role;
}

void EngineCore::pause_drain() { impl_->paused = true; }

bool EngineCore::is_drained() const noexcept { return impl_->flight_window.empty(); }

void EngineCore::refit_weights(std::uint64_t new_weight_epoch) {
    if (!impl_->paused || !impl_->flight_window.empty()) {
        throw std::logic_error("EngineCore::refit_weights requires paused and drained flights");
    }
    impl_->weight_epoch       = new_weight_epoch;
    impl_->stats.weight_epoch = new_weight_epoch;
    impl_->backend.on_refit_weights(new_weight_epoch);
}

void EngineCore::resume() { impl_->paused = false; }

bool EngineCore::healthy() const noexcept { return impl_->watchdog.healthy(); }

EngineStats EngineCore::stats() const noexcept {
    EngineStats s = impl_->stats;
    s.healthy     = impl_->watchdog.healthy();
    return s;
}

KvPressureSummary EngineCore::kv_pressure() const {
    KvPressureSummary out{};
    bool first = true;
    for (const auto& rep : impl_->replicas) {
        const auto cap = rep.store->capacity().device;
        out.total_usable_bytes += cap.usable_bytes;
        out.total_live_bytes += cap.live_bytes;
        out.total_avail_bytes += cap.avail_bytes;
        out.total_evictable_bytes += cap.evictable_bytes;
        out.total_retiring_bytes += cap.retiring_bytes;

        const double used_ratio =
            cap.usable_bytes > 0
                ? static_cast<double>(cap.usable_bytes -
                                      std::min(cap.usable_bytes, cap.avail_bytes)) /
                      static_cast<double>(cap.usable_bytes)
                : 0.0;
        if (first || used_ratio > out.peak_utilization) {
            out.peak_utilization      = used_ratio;
            out.bottleneck_replica_id = rep.replica_id;
        }
        if (first || cap.avail_tokens < out.min_avail_tokens) {
            out.min_avail_tokens = cap.avail_tokens;
        }
        first = false;
    }
    return out;
}

FlightMode EngineCore::flight_mode() const noexcept { return impl_->flight_window.mode(); }

std::uint32_t EngineCore::replica_count() const noexcept {
    return static_cast<std::uint32_t>(impl_->replicas.size());
}

const context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx) const {
    return *impl_->replicas.at(local_replica_idx).store;
}

context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx) {
    return *impl_->replicas.at(local_replica_idx).store;
}

} // namespace ninfer::engine
