#include "ninfer/engine/engine.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::engine {
namespace {

constexpr std::size_t kMaxCompletedHistory = 4096;

std::uint32_t ceil_blocks(std::uint32_t tokens, std::uint32_t block_tokens) noexcept {
    if (block_tokens == 0 || tokens == 0) return 0;
    return (tokens + block_tokens - 1U) / block_tokens;
}

bool is_eos_token(TokenId tok, const model::ModelSpec& spec,
                  const model::SamplingConfig& sampling) noexcept {
    if (sampling.ignore_eos) return false;
    if (std::ranges::find(spec.eos_token_ids, tok) != spec.eos_token_ids.end()) return true;
    return std::ranges::find(sampling.stop_token_ids, tok) != sampling.stop_token_ids.end();
}

std::uint64_t effective_prefix_namespace(std::uint64_t base_ns, std::uint64_t weight_epoch) noexcept {
    if (weight_epoch == 0) return base_ns;
    // Mix weight_epoch into prefix namespace so weight refits never hit stale KV blocks.
    const std::uint64_t mix = (weight_epoch * 0x9e3779b97f4a7c15ULL);
    return base_ns ^ (mix ^ (mix >> 30U));
}

void recompute_collective_geometry(model::CollectiveEnvelope& env, bool coupled_domain) noexcept {
    std::uint32_t domain_verify_width = 1;
    std::uint32_t domain_max_tokens   = 0;
    bool any_decode_mode              = false;
    bool any_prefill_mode             = false;
    bool any_stochastic               = false;
    bool any_full_logits              = false;

    for (auto& cmd : env.replica_commands) {
        if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
            cmd.work.empty()) {
            continue;
        }
        std::uint32_t local_tokens = 0;
        std::uint32_t local_max_k  = 0;
        for (const auto& w : cmd.work) {
            if (w.kind == model::SequenceWorkKind::Prefill) {
                any_prefill_mode = true;
                local_tokens += w.token_count;
            } else {
                any_decode_mode = true;
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    local_max_k = std::max(local_max_k, w.draft_budget);
                }
                local_tokens += 1U;
            }
            if (w.sampling.return_logprobs) any_full_logits = true;
            if (w.sampling.temperature > 0.0f) any_stochastic = true;
        }
        if (cmd.mode == model::StepMode::SpeculativeVerify) {
            cmd.verify_width    = local_max_k + 1U;
            domain_verify_width = std::max(domain_verify_width, cmd.verify_width);
            local_tokens        = static_cast<std::uint32_t>(cmd.work.size()) * cmd.verify_width;
        } else {
            cmd.verify_width = 1U;
        }
        const std::uint32_t rows =
            (cmd.use_graph && cmd.graph_bucket_rows > 0) ? cmd.graph_bucket_rows : local_tokens;
        domain_max_tokens = std::max(domain_max_tokens, rows);
    }

    model::CollectiveGeometry geom;
    geom.domain_max_tokens = domain_max_tokens;
    geom.verify_width      = coupled_domain ? domain_verify_width : 1U;
    geom.mtp_rounds        = geom.verify_width > 1 ? (geom.verify_width - 1U) : 0U;
    geom.mtp_max_tokens    = geom.mtp_rounds;
    geom.vocab_slot_cols   = domain_max_tokens;
    geom.vocab_mode        = any_full_logits
                                 ? model::VocabMode::FullLogits
                                 : (any_stochastic ? model::VocabMode::StochasticTopK
                                                   : model::VocabMode::GreedyTop1);

    env.is_hybrid_step = any_decode_mode && any_prefill_mode;
    for (auto& cmd : env.replica_commands) {
        if (coupled_domain) {
            cmd.verify_width   = domain_verify_width;
            cmd.collective     = geom;
            cmd.is_decode_step = any_decode_mode && !any_prefill_mode;
        } else {
            cmd.collective               = geom;
            cmd.collective.verify_width  = cmd.verify_width;
            cmd.collective.mtp_rounds    = cmd.verify_width > 1 ? (cmd.verify_width - 1U) : 0U;
            cmd.collective.mtp_max_tokens = cmd.collective.mtp_rounds;
        }
    }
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
        // Single flat token buffer: [0..prompt_len) = prompt, [prompt_len..size) = generated.
        // Zero per-step all_tokens() copies; O(1) tail access via tokens.back().
        std::vector<TokenId> tokens;
        std::uint32_t prompt_len = 0;
        std::vector<context::MultimodalTag> mm_tags;
        std::uint32_t max_output_tokens = 0;
        model::SamplingConfig sampling{};
        std::uint64_t lora_id = 0;
        // kv_computed_tokens tracks strictly how many prefix tokens have finished GPU KV compute.
        // Newly sampled tokens live in tokens[] past kv_computed_tokens until the next forward!
        std::uint32_t kv_computed_tokens = 0;
        std::uint32_t published_blocks   = 0;
        context::TableRow table_row      = context::kInvalidIndex;
        context::PrefixKey last_prefix_key{};
        std::uint32_t in_flight_count    = 0;
        std::uint32_t preemption_count   = 0;
        bool high_priority_recovery      = false;
        bool cancel_requested            = false;
        bool imported_from_pd            = false;
        RequestPhase phase               = RequestPhase::Queued;
        FinishReason finish_reason       = FinishReason::None;
        std::unique_ptr<text::GrammarSession> grammar;
        AdaptiveSpecState spec_state;

        [[nodiscard]] std::uint32_t total_tokens() const noexcept {
            return static_cast<std::uint32_t>(tokens.size());
        }

        [[nodiscard]] std::uint32_t generated_count() const noexcept {
            return tokens.size() >= prompt_len ? static_cast<std::uint32_t>(tokens.size() - prompt_len)
                                               : 0U;
        }
    };

    struct ReplicaState {
        std::uint32_t replica_id = 0;
        std::unique_ptr<context::ContextStore> store;
        context::ContextStepPatch pending_patch;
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
    bool paused                      = false;
    bool coupled_domain              = false;
    std::uint32_t pp_size            = 1;
    std::uint32_t block_tokens       = 0;
    std::uint32_t effective_max_batch = 64;
    bool has_durable_fixed_state     = false;

    model::RequestId next_request_id  = 1;
    model::StepId next_step_id        = 1;
    model::StepId last_submitted_step = 0;
    std::uint64_t eplb_epoch          = 0;
    std::uint64_t weight_epoch        = 0;
    context::CompletedEpochs completed_epochs{};

    std::vector<ReplicaState> replicas;
    FlatMap<std::uint32_t, std::uint32_t> replica_id_to_local;
    FlatMap<model::RequestId, RequestRecord> requests;

    // Bounded history of recently finished requests so completed RequestRecords are freed promptly.
    std::deque<model::RequestId> completed_order;
    FlatMap<model::RequestId, RequestStatusView> completed_history;
    FlatMap<model::RequestId, const model::SequenceStepOutput*> scratch_out_map;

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
        has_durable_fixed_state = config.model_spec.context_schema.has_durable_state;
        effective_max_batch     = std::min(config.scheduler.max_batch_size,
                                       config.model_spec.max_batch_size > 0
                                           ? config.model_spec.max_batch_size
                                           : config.scheduler.max_batch_size);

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
        return std::max(1U, cfg.topology.config.pp_size);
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

    [[nodiscard]] model::StepId safe_fence_for_replica(std::uint32_t replica_id) const noexcept {
        return std::max(completed_epochs.compute_epoch,
                        flight_window.highest_in_flight_step(replica_id));
    }

    [[nodiscard]] RequestStatusView make_status_view(const RequestRecord& r) const noexcept {
        RequestStatusView view;
        view.request_id             = r.id;
        view.replica_id             = r.replica_id;
        view.phase                  = r.phase;
        view.finish_reason          = r.finish_reason;
        view.prompt_tokens          = r.prompt_len;
        view.computed_tokens        = r.kv_computed_tokens;
        view.generated_tokens       = r.generated_count();
        view.preemption_count       = r.preemption_count;
        view.high_priority_recovery = r.high_priority_recovery;
        return view;
    }

    void record_completed_status(const RequestRecord& r) {
        const RequestStatusView view = make_status_view(r);
        if (completed_history.emplace(r.id, view).second) {
            completed_order.push_back(r.id);
            while (completed_order.size() > kMaxCompletedHistory) {
                completed_history.erase(completed_order.front());
                completed_order.pop_front();
            }
        } else {
            completed_history[r.id] = view;
        }
    }

    void finish_request_by_id(model::RequestId req_id, FinishReason reason,
                              model::StepId release_fence_step, std::string err = {}) {
        const auto it = requests.find(req_id);
        if (it == requests.end()) return;
        auto& req = it->second;
        auto& rep = replicas[req.local_replica_idx];

        const model::StepId safe_fence =
            std::max(release_fence_step, safe_fence_for_replica(rep.replica_id));

        remove_active_id(rep, req.id);
        std::erase(rep.pending_queue, req.id);
        std::erase(rep.recovery_queue, req.id);

        if (req.seq_id != context::kInvalidId) {
            const context::SequenceId old_seq = req.seq_id;
            rep.store->release_sequence(old_seq, current_compute_fence(safe_fence));
            req.seq_id = context::kInvalidId;
            backend.on_release_sequence(rep.replica_id, old_seq);
        }
        if (req.grammar) {
            req.grammar->discard();
            req.grammar.reset();
        }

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

        record_completed_status(req);
        // Free heavy RequestRecord immediately once no flights still reference it.
        if (req.in_flight_count == 0) { requests.erase(it); }
    }

    std::size_t try_evict_cold(ReplicaState& rep, std::size_t target_bytes,
                               std::span<const context::NodeId> excluded_nodes = {}) {
        if (target_bytes == 0) target_bytes = context::kChunkBytes;
        const std::size_t freed = rep.store->evict_to_free(
            context::StorageTier::Device, target_bytes, excluded_nodes,
            current_compute_fence(completed_epochs.compute_epoch));
        (void)rep.store->advance_completed_epochs(completed_epochs);
        return freed;
    }

    bool ensure_tail_blocks(ReplicaState& rep, RequestRecord& req, std::uint32_t needed_blocks) {
        if (block_tokens == 0 || req.seq_id == context::kInvalidId) return true;
        const std::uint32_t tc = rep.store->schema().track_count();
        for (std::uint32_t t = 0; t < tc; ++t) {
            while (rep.store->sequence_total_blocks(req.seq_id, t) < needed_blocks) {
                if (rep.store->allocate_tail_block(req.seq_id, t, &rep.pending_patch).has_value()) {
                    continue;
                }
                try_evict_cold(rep, context::kChunkBytes * 2);
                if (rep.store->allocate_tail_block(req.seq_id, t, &rep.pending_patch).has_value()) {
                    continue;
                }
                return false;
            }
        }
        return true;
    }

    bool try_preempt_victim(ReplicaState& rep, model::RequestId protected_id) {
        RequestRecord* victim = nullptr;
        for (model::RequestId id : rep.active_ids) {
            if (id == protected_id) continue;
            auto& cand = requests.at(id);
            if (cand.in_flight_count > 0) continue;
            if (!victim) {
                victim = &cand;
                continue;
            }
            const bool cand_prefill   = cand.kv_computed_tokens < cand.prompt_len;
            const bool victim_prefill = victim->kv_computed_tokens < victim->prompt_len;
            if (cand_prefill != victim_prefill) {
                if (cand_prefill) victim = &cand;
            } else if (cand.arrival_ns > victim->arrival_ns ||
                       (cand.arrival_ns == victim->arrival_ns && cand.id > victim->id)) {
                victim = &cand;
            }
        }
        if (!victim) return false;

        const auto [discard_step, discarded_n] = flight_window.mark_optimistic_discard_for_domain();
        stats.optimistic_rollbacks += discarded_n;
        const model::StepId fence_step =
            std::max(discard_step, safe_fence_for_replica(rep.replica_id));

        const model::RequestId victim_id = victim->id;
        ++stats.preemptions;
        if (observer) observer->on_preempt(victim_id, rep.replica_id);

        // DecodeOnly cannot recompute prompt KV from scratch -> fail cleanly instead of hanging.
        if (role == ServingRole::DecodeOnly) {
            finish_request_by_id(victim_id, FinishReason::Error, fence_step,
                                 "DecodeOnly KV cache capacity exhausted during preemption");
            (void)rep.store->advance_completed_epochs(completed_epochs);
            return true;
        }

        remove_active_id(rep, victim_id);
        if (victim->seq_id != context::kInvalidId) {
            const context::SequenceId old_seq = victim->seq_id;
            rep.store->release_sequence(old_seq, current_compute_fence(fence_step));
            victim->seq_id = context::kInvalidId;
            backend.on_release_sequence(rep.replica_id, old_seq);
        }
        (void)rep.store->advance_completed_epochs(completed_epochs);

        // Clear imported_from_pd so recovery properly recomputes prompt+generated prefix KV!
        victim->imported_from_pd       = false;
        victim->kv_computed_tokens     = 0;
        victim->published_blocks       = 0;
        victim->table_row              = context::kInvalidIndex;
        victim->last_prefix_key        = context::PrefixKey{};
        victim->phase                  = RequestPhase::PreemptedRecovery;
        victim->high_priority_recovery = true;
        ++victim->preemption_count;

        rep.recovery_queue.push_front(victim_id);
        rep.prefill_frozen = true;
        return true;
    }

    void publish_completed_blocks(ReplicaState& rep, RequestRecord& req) {
        if (!config.enable_prefix_cache || block_tokens == 0 || req.seq_id == context::kInvalidId) {
            return;
        }
        const std::uint32_t full_blocks = req.kv_computed_tokens / block_tokens;
        if (full_blocks <= req.published_blocks) return;

        const std::uint64_t ns  = effective_prefix_namespace(req.namespace_id, weight_epoch);
        const Hash128 abi       = rep.store->schema().kv_abi_fingerprint;
        const std::size_t limit = std::min<std::size_t>(req.kv_computed_tokens, req.tokens.size());

        while (req.published_blocks < full_blocks) {
            const std::uint32_t b = req.published_blocks;
            const std::size_t off = static_cast<std::size_t>(b) * block_tokens;
            if (off + block_tokens > limit) break;

            const std::span<const TokenId> blk_span(req.tokens.data() + off, block_tokens);
            req.last_prefix_key = context::compute_next_prefix_key(
                req.last_prefix_key, b, blk_span, req.mm_tags, ns, abi);

            const auto pub = rep.store->publish_full_block(
                req.seq_id, b, req.last_prefix_key, current_compute_fence(last_submitted_step),
                &rep.pending_patch);
            ++req.published_blocks;

            const bool interval_hit = config.checkpoint_interval_blocks > 0 &&
                                      ((b + 1U) % config.checkpoint_interval_blocks == 0);
            if (has_durable_fixed_state && (interval_hit || pub.wants_checkpoint)) {
                (void)rep.store->publish_state_checkpoint(
                    req.seq_id, pub.node_id, current_compute_fence(last_submitted_step));
            }
        }

        // Release expired sliding-window prefix blocks for any Paged SWA tracks.
        if (rep.store->schema().has_windowed_tracks) {
            const auto fence = current_compute_fence(last_submitted_step);
            for (const auto& tl : rep.store->schema().paged_tracks) {
                if (tl.spec.sliding_window_blocks > 0) {
                    (void)rep.store->release_prefix_window(req.seq_id, tl.track_id,
                                                           req.kv_computed_tokens, fence);
                }
            }
        }
    }

    bool admit_one_from_queue(ReplicaState& rep, std::deque<model::RequestId>& q) {
        while (!q.empty()) {
            const model::RequestId id = q.front();
            auto req_it               = requests.find(id);
            if (req_it == requests.end()) {
                q.pop_front();
                continue;
            }
            auto& req = req_it->second;
            if (req.cancel_requested) {
                q.pop_front();
                finish_request_by_id(id, FinishReason::Cancelled,
                                     safe_fence_for_replica(rep.replica_id));
                continue;
            }
            if (rep.active_ids.size() >= effective_max_batch) return false;

            const std::uint64_t ns = effective_prefix_namespace(req.namespace_id, weight_epoch);
            std::vector<context::PrefixKey> keys;
            auto compute_match = [&]() -> context::PrefixMatch {
                if (!config.enable_prefix_cache || block_tokens == 0 || req.tokens.empty()) {
                    return {};
                }
                keys = rep.store->compute_prefix_keys(ns, req.tokens, req.mm_tags);
                if (keys.empty()) return {};
                std::span<const context::PrefixKey> query = keys;
                if (!req.imported_from_pd &&
                    static_cast<std::size_t>(keys.size()) * block_tokens >= req.tokens.size()) {
                    query = query.subspan(0, query.size() - 1);
                }
                return query.empty() ? context::PrefixMatch{}
                                     : rep.store->match_prefix(query, /*allow_host_hit=*/true);
            };

            context::PrefixMatch match       = compute_match();
            const context::SequenceId seq_id = rep.store->create_sequence();
            auto attach = rep.store->attach_prefix(seq_id, match, &rep.pending_patch);
            if (!attach.has_value()) {
                (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
                attach = rep.store->attach_prefix(seq_id, match, &rep.pending_patch);
                if (!attach.has_value() && !match.node_ids.empty()) {
                    (void)try_evict_cold(rep, context::kChunkBytes * 2);
                    match  = compute_match();
                    attach = rep.store->attach_prefix(seq_id, match, &rep.pending_patch);
                }
            }
            if (!attach.has_value()) {
                rep.store->release_sequence(seq_id,
                                            current_compute_fence(completed_epochs.compute_epoch));
                return false;
            }

            for (context::NodeId nid : attach->blocks_needing_promote) {
                auto plan =
                    rep.store->begin_promote_to_device(nid, context::MigrationTarget::PagedBlock);
                if (plan.has_value()) { rep.store->complete_promote_to_device(plan->id); }
            }

            q.pop_front();
            req.seq_id           = seq_id;
            req.table_row        = attach->table_row;
            req.published_blocks = match.matched_blocks;
            req.last_prefix_key =
                (match.matched_blocks > 0 && match.matched_blocks <= keys.size())
                    ? keys[match.matched_blocks - 1]
                    : context::PrefixKey{};
            if (req.imported_from_pd) {
                req.kv_computed_tokens = req.prompt_len;
                req.phase              = RequestPhase::Decoding;
            } else {
                req.kv_computed_tokens = match.matched_blocks * block_tokens;
                req.phase = (req.kv_computed_tokens < req.total_tokens()) ? RequestPhase::Prefilling
                                                                          : RequestPhase::Decoding;
            }

            const std::uint32_t init_needed = ceil_blocks(
                std::min<std::uint32_t>(
                    req.total_tokens(),
                    req.kv_computed_tokens + config.scheduler.max_prefill_tokens_per_step),
                block_tokens);
            if (!ensure_tail_blocks(rep, req, init_needed)) {
                rep.store->release_sequence(seq_id,
                                            current_compute_fence(completed_epochs.compute_epoch));
                req.seq_id             = context::kInvalidId;
                req.kv_computed_tokens = 0;
                req.published_blocks   = 0;
                // If zero active requests and nothing in flight, this single request exceeds capacity!
                if (rep.active_ids.empty() && flight_window.empty()) {
                    finish_request_by_id(id, FinishReason::Error,
                                         safe_fence_for_replica(rep.replica_id),
                                         "Request exceeds available KV cache capacity");
                    continue;
                }
                q.push_front(id);
                return false;
            }

            rep.active_ids.push_back(id);
            return true;
        }
        return false;
    }

    void admit_requests() {
        if (paused || pending_role.has_value()) return;
        for (auto& rep : replicas) {
            if (rep.prefill_frozen && rep.recovery_queue.empty()) {
                const auto cap            = rep.store->capacity();
                const std::size_t min_buf = std::max<std::size_t>(
                    config.model_spec.context_schema.device_paged_bytes_per_block * 2,
                    std::size_t{1});
                if (rep.active_ids.empty() || cap.device.avail_bytes >= min_buf) {
                    rep.prefill_frozen = false;
                }
            }

            while (admit_one_from_queue(rep, rep.recovery_queue)) {}

            if (rep.prefill_frozen) continue;

            if (role == ServingRole::DecodeOnly) {
                while (!rep.pending_queue.empty()) {
                    const auto it = requests.find(rep.pending_queue.front());
                    if (it == requests.end() || !it->second.imported_from_pd) break;
                    if (!admit_one_from_queue(rep, rep.pending_queue)) break;
                }
                continue;
            }
            while (admit_one_from_queue(rep, rep.pending_queue)) {}
        }
    }

    bool poll_and_process_outcomes(std::uint64_t now_ns) {
        bool progressed = false;

        // 1a. Pump two-phase async CPU decisions (speculative draft masks & split head sampling).
        for (auto& needed : backend.poll_decisions(now_ns)) {
            progressed = true;
            model::DecisionBatch batch;
            batch.step_id     = needed.step_id;
            batch.flight_slot = needed.flight_slot;
            batch.replica_id  = needed.replica_id;
            batch.stage       = needed.stage;
            batch.inputs.resize(needed.requests.size());

            std::vector<text::GrammarBatchItem> batch_items;
            std::vector<std::size_t> item_indices;
            batch_items.reserve(needed.requests.size());
            item_indices.reserve(needed.requests.size());

            for (std::size_t i = 0; i < needed.requests.size(); ++i) {
                const auto& dreq = needed.requests[i];
                auto& in         = batch.inputs[i];
                in.request_id      = dreq.request_id;
                in.seq_id          = dreq.seq_id;
                in.approved_drafts = dreq.proposed_drafts;

                const auto rit = requests.find(dreq.request_id);
                if (rit != requests.end() && rit->second.grammar) {
                    auto& gs              = *rit->second.grammar;
                    const std::size_t pos = in.approved_drafts.size() + 1;
                    in.grammar_mask.assign(pos * gs.mask_words(), 0U);
                    text::GrammarBatchItem gi;
                    gi.session = &gs;
                    gi.drafts  = in.approved_drafts;
                    gi.words   = in.grammar_mask;
                    batch_items.push_back(gi);
                    item_indices.push_back(i);
                }
            }

            if (!batch_items.empty()) {
                const auto results = text::fill_grammar_masks_batch(batch_items);
                for (std::size_t k = 0; k < results.size(); ++k) {
                    auto& in       = batch.inputs[item_indices[k]];
                    in.mask_active = results[k].active_mask != 0;
                    in.dead_end    = results[k].dead_mask != 0;
                    if (!in.mask_active && !in.dead_end) in.grammar_mask.clear();
                }
            }
            backend.submit_decisions(batch);
        }

        // 1b. Poll completed replica outcomes from ExecutionBackend.
        auto outcomes = backend.poll_outcomes(now_ns);
        if (outcomes.empty()) return progressed;

        for (auto& outcome : outcomes) {
            if (observer) observer->on_step_completed(outcome);

            if (outcome.device_retired) {
                completed_epochs.compute_epoch =
                    std::max(completed_epochs.compute_epoch, outcome.completed_epochs.compute_epoch);
                completed_epochs.pipeline_epoch = std::max(
                    completed_epochs.pipeline_epoch, outcome.completed_epochs.pipeline_epoch);
                completed_epochs.transfer_epoch = std::max(
                    completed_epochs.transfer_epoch, outcome.completed_epochs.transfer_epoch);
            }

            auto finished_flight = flight_window.record_outcome(std::move(outcome));
            if (!finished_flight.has_value()) continue;

            ++stats.steps_completed;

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
        for (const auto& cmd : flight.envelope.replica_commands) {
            const auto local_it = replica_id_to_local.find(cmd.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            std::vector<model::RequestId> deferred_erase;
            for (const auto& w : cmd.work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;

                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) deferred_erase.push_back(req.id);
                    continue;
                }

                if (req.seq_id != context::kInvalidId) {
                    rep.store->commit_step(
                        req.seq_id,
                        current_compute_fence(safe_fence_for_replica(rep.replica_id)));
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(safe_fence_for_replica(rep.replica_id)));
                }
            }
            for (model::RequestId id : deferred_erase) requests.erase(id);
            (void)rep.store->advance_completed_epochs(completed_epochs);
        }
    }

    void handle_committed_flight(const InFlightStep& flight) {
        struct PendingFinish {
            model::RequestId id = 0;
            FinishReason reason = FinishReason::None;
            std::string error;
        };

        // Pass 1: Process ALL replica outcomes across the domain BEFORE deciding whether
        // to promote or discard an optimistic step k+1 (prevents multi-DP premature promote UAF!).
        bool domain_batch_invalidated = false;
        std::vector<PendingFinish> pending_finishes;

        for (const auto& out : flight.collected_outcomes) {
            const auto local_it = replica_id_to_local.find(out.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            const model::StepCommand* cmd_ptr = nullptr;
            for (const auto& c : flight.envelope.replica_commands) {
                if (c.replica_id == out.replica_id) {
                    cmd_ptr = &c;
                    break;
                }
            }
            if (!cmd_ptr) continue;

            scratch_out_map.clear();
            scratch_out_map.reserve(out.outputs.size());
            for (const auto& so : out.outputs) scratch_out_map[so.request_id] = &so;
            auto& out_map = scratch_out_map;

            if (!out.ok()) domain_batch_invalidated = true;

            for (const auto& w : cmd_ptr->work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;
                if (req.seq_id != context::kInvalidId) {
                    rep.store->commit_step(
                        req.seq_id,
                        current_compute_fence(out.completed_epochs.compute_epoch));
                }

                if (!out.ok()) {
                    pending_finishes.push_back({req.id, FinishReason::Error, out.error});
                    continue;
                }

                if (req.cancel_requested) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Cancelled, {}});
                    continue;
                }

                const auto so_it = out_map.find(w.request_id);

                // Branch strictly on per-sequence SequenceWorkKind (supports MixedPacked!).
                if (w.kind == model::SequenceWorkKind::Prefill) {
                    const std::uint32_t target_prefill_end =
                        std::min<std::uint32_t>(req.total_tokens(), w.token_offset + w.token_count);
                    req.kv_computed_tokens =
                        std::max(req.kv_computed_tokens, target_prefill_end);
                    publish_completed_blocks(rep, req);

                    if (req.kv_computed_tokens >= req.total_tokens()) {
                        req.high_priority_recovery = false;
                        if (role == ServingRole::PrefillOnly) {
                            bool hit_eos = false;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId first_tok = so_it->second->generated_tokens.front();
                                hit_eos = so_it->second->hit_eos ||
                                          is_eos_token(first_tok, config.model_spec, req.sampling);
                                if (req.grammar) {
                                    req.grammar->accept(first_tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(first_tok);
                                    RequestDeltaEvent ev;
                                    ev.request_id = req.id;
                                    ev.new_tokens.push_back(first_tok);
                                    events.push_back(std::move(ev));
                                }
                            }
                            domain_batch_invalidated = true;
                            pending_finishes.push_back(
                                {req.id, hit_eos ? FinishReason::Eos : FinishReason::PrefillExported,
                                 {}});
                        } else {
                            req.phase = RequestPhase::Decoding;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId tok = so_it->second->generated_tokens.front();
                                const bool hit_eos =
                                    so_it->second->hit_eos ||
                                    is_eos_token(tok, config.model_spec, req.sampling);
                                if (req.grammar) {
                                    req.grammar->accept(tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(tok);
                                    // Do NOT increment kv_computed_tokens: tok's KV is computed in Decode!
                                }
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                if (!hit_eos) ev.new_tokens.push_back(tok);
                                if (!ev.new_tokens.empty()) events.push_back(std::move(ev));

                                const bool grammar_done =
                                    req.grammar && req.grammar->observation().terminated;
                                const bool hit_ctx =
                                    config.model_spec.max_context_tokens > 0 &&
                                    req.total_tokens() >= config.model_spec.max_context_tokens;
                                if (hit_eos || grammar_done) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                                } else if (req.generated_count() >= req.max_output_tokens ||
                                           hit_ctx) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back({req.id, FinishReason::Length, {}});
                                }
                            }
                        }
                    }
                    continue;
                }

                // Decode or SpecVerify completion.
                if (so_it == out_map.end()) continue;
                const auto& so = *so_it->second;

                const bool had_uncomputed_tail = (req.total_tokens() > req.kv_computed_tokens);
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    stats.speculative_drafts_proposed += so.proposed_drafts;
                    stats.speculative_drafts_accepted += so.accepted_drafts;
                    req.spec_state.observe(so.proposed_drafts, so.accepted_drafts,
                                           config.scheduler.speculative);
                }

                // Tokens whose KV was ACTUALLY written on GPU by this forward pass:
                // - If an uncomputed tail token was fed in, its KV is now computed (+1).
                // - For SpecVerify, all accepted draft tokens ALSO had their KV computed in target pass!
                const std::uint32_t newly_kv_computed =
                    (had_uncomputed_tail ? 1U : 0U) +
                    (w.kind == model::SequenceWorkKind::SpecVerify ? so.accepted_drafts : 0U);
                req.kv_computed_tokens =
                    std::min<std::uint32_t>(req.kv_computed_tokens + newly_kv_computed,
                                            req.total_tokens() + so.accepted_drafts);

                SmallVector<TokenId, 8> committed_tokens;
                bool hit_eos = so.hit_eos;
                bool hit_len = false;

                for (TokenId tok : so.generated_tokens) {
                    const bool tok_is_eos = is_eos_token(tok, config.model_spec, req.sampling);
                    if (req.grammar) {
                        req.grammar->accept(tok);
                        req.grammar->confirm();
                    }
                    if (tok_is_eos) {
                        hit_eos = true;
                        break;
                    }
                    req.tokens.push_back(tok);
                    committed_tokens.push_back(tok);

                    if (req.grammar && req.grammar->observation().terminated) {
                        hit_eos = true;
                        break;
                    }
                    const bool hit_ctx =
                        config.model_spec.max_context_tokens > 0 &&
                        req.total_tokens() >= config.model_spec.max_context_tokens;
                    if (req.generated_count() >= req.max_output_tokens || hit_ctx) {
                        hit_len = true;
                        break;
                    }
                }

                // Publish ONLY blocks strictly covered by kv_computed_tokens (zero off-by-one!).
                publish_completed_blocks(rep, req);

                if (w.kind == model::SequenceWorkKind::SpecVerify &&
                    req.seq_id != context::kInvalidId && block_tokens > 0) {
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(safe_fence_for_replica(rep.replica_id)));
                }

                if (!committed_tokens.empty()) {
                    RequestDeltaEvent ev;
                    ev.request_id = req.id;
                    ev.new_tokens = std::move(committed_tokens);
                    events.push_back(std::move(ev));
                }

                if (hit_eos) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                } else if (hit_len) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Length, {}});
                }
            }
        }

        // Pass 2: Domain-wide decision for any optimistic step k+1 in flight.
        model::StepId domain_discard_step = 0;
        if (domain_batch_invalidated) {
            const auto [dstep, count] = flight_window.mark_optimistic_discard_for_domain();
            stats.optimistic_rollbacks += count;
            domain_discard_step = dstep;
        } else {
            flight_window.promote_oldest_optimistic_domain();
        }

        // Pass 3: Execute finishes using max(completed_epoch, domain_discard_step, highest_in_flight).
        for (auto& pf : pending_finishes) {
            finish_request_by_id(pf.id, pf.reason,
                                 std::max(completed_epochs.compute_epoch, domain_discard_step),
                                 std::move(pf.error));
        }

        for (auto& rep : replicas) {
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

    bool prepare_and_launch_envelope(model::CollectiveEnvelope env, bool is_overlap_second,
                                     std::uint64_t now_ns) {
        std::vector<model::RequestId> dead_end_ids;
        std::vector<model::RequestId> oom_fail_ids;

        // Collect all grammar mask jobs across the entire domain to run in ONE batched call!
        struct GrammarJobRef {
            std::size_t cmd_idx  = 0;
            std::size_t work_idx = 0;
            model::RequestId req_id = 0;
        };

        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                continue;
            }
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];

            for (auto it = cmd.work.begin(); it != cmd.work.end();) {
                auto& req = requests.at(it->request_id);
                it->sampling = req.sampling;
                it->sampling.sampling_position = req.generated_count();
                it->lora_id  = req.lora_id;

                std::uint32_t horizon_tokens = req.total_tokens();
                if (it->kind == model::SequenceWorkKind::Prefill) {
                    horizon_tokens = std::max(req.total_tokens(),
                                              it->token_offset + it->token_count);
                } else if (it->kind == model::SequenceWorkKind::SpecVerify) {
                    horizon_tokens = req.total_tokens() + it->draft_budget + 1U;
                } else {
                    horizon_tokens = req.total_tokens() + (is_overlap_second ? 2U : 1U);
                }

                const std::uint32_t needed_blocks = ceil_blocks(horizon_tokens, block_tokens);
                bool alloc_ok                     = ensure_tail_blocks(rep, req, needed_blocks);
                while (!alloc_ok) {
                    if (!try_preempt_victim(rep, req.id)) break;
                    alloc_ok = ensure_tail_blocks(rep, req, needed_blocks);
                }

                if (!alloc_ok) {
                    // Single-request OOM with nothing in flight -> fail cleanly instead of hanging!
                    if (rep.active_ids.size() <= 1 && flight_window.empty()) {
                        oom_fail_ids.push_back(req.id);
                    }
                    it = cmd.work.erase(it);
                    continue;
                }

                // Populate input_tokens strictly based on SequenceWorkKind (zero all_tokens() copy!).
                if (it->kind == model::SequenceWorkKind::Prefill) {
                    const std::uint32_t begin =
                        std::min<std::uint32_t>(it->token_offset, req.total_tokens());
                    const std::uint32_t end =
                        std::min<std::uint32_t>(begin + it->token_count, req.total_tokens());
                    it->input_tokens.assign(req.tokens.begin() + begin, req.tokens.begin() + end);
                    it->use_gpu_prev_token = false;
                } else if (is_overlap_second) {
                    // Overlap Depth=1 step k+1 consumes step k's GPU-resident sampled token!
                    it->input_tokens.clear();
                    it->use_gpu_prev_token = true;
                } else {
                    it->use_gpu_prev_token = false;
                    if (!req.tokens.empty()) it->input_tokens = {req.tokens.back()};
                }

                ++it;
            }

            if (cmd.work.empty()) { cmd.mode = model::StepMode::ZeroSource; }
        }

        // Batch-fill XGrammar bitmasks for Decode AND Prefill final chunks (when sample == true).
        // SpecVerify masks are computed asynchronously via poll_decisions(DraftProposal).
        std::vector<GrammarJobRef> gjobs;
        std::vector<text::GrammarBatchItem> gitems;
        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                continue;
            }
            for (std::size_t wi = 0; wi < cmd.work.size(); ++wi) {
                auto& w   = cmd.work[wi];
                auto& req = requests.at(w.request_id);
                const bool needs_sync_mask =
                    (req.grammar != nullptr) &&
                    (w.kind == model::SequenceWorkKind::Decode ||
                     (w.kind == model::SequenceWorkKind::Prefill && w.sample));
                w.has_grammar_mask = false;
                w.grammar_mask.clear();
                if (needs_sync_mask) {
                    w.grammar_mask.assign(req.grammar->mask_words(), 0U);
                    text::GrammarBatchItem item;
                    item.session = req.grammar.get();
                    item.drafts  = {};
                    item.words   = w.grammar_mask;
                    gitems.push_back(item);
                    gjobs.push_back({ci, wi, req.id});
                }
            }
        }

        if (!gitems.empty()) {
            const auto results = text::fill_grammar_masks_batch(gitems);
            for (std::size_t k = 0; k < results.size(); ++k) {
                auto& w = env.replica_commands[gjobs[k].cmd_idx].work[gjobs[k].work_idx];
                if (results[k].dead_mask != 0) {
                    dead_end_ids.push_back(gjobs[k].req_id);
                    w.grammar_mask.clear();
                    w.has_grammar_mask = false;
                } else if (results[k].active_mask != 0) {
                    w.has_grammar_mask = true;
                } else {
                    // Unconstrained free-text/reasoning phase: skip uploading all-ones mask!
                    w.grammar_mask.clear();
                    w.has_grammar_mask = false;
                }
            }
        }

        // Remove any dead-end requests from commands and fail them cleanly with ConstraintDeadEnd.
        if (!dead_end_ids.empty()) {
            for (auto& cmd : env.replica_commands) {
                std::erase_if(cmd.work, [&](const model::SequenceStepWork& w) {
                    return std::ranges::find(dead_end_ids, w.request_id) != dead_end_ids.end();
                });
                if (cmd.work.empty() && cmd.mode != model::StepMode::Idle) {
                    cmd.mode = model::StepMode::ZeroSource;
                }
            }
            for (model::RequestId id : dead_end_ids) {
                const auto it = requests.find(id);
                if (it != requests.end()) {
                    const std::uint32_t rid = it->second.replica_id;
                    finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                         "ConstraintDeadEnd");
                }
            }
        }

        for (model::RequestId id : oom_fail_ids) {
            const auto it = requests.find(id);
            if (it != requests.end()) {
                const std::uint32_t rid = it->second.replica_id;
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                     "Request exceeds available KV cache capacity");
            }
        }

        // Realign CollectiveGeometry & verify_width across ALL coupled replicas AFTER pruning!
        recompute_collective_geometry(env, coupled_domain);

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
            if (!rep.pending_patch.empty()) {
                cmd.context_patch = std::move(rep.pending_patch);
                rep.pending_patch.clear();
            }
            const std::uint32_t tc = rep.store->schema().track_count();
            const auto fence       = current_compute_fence(last_submitted_step);
            for (auto& w : cmd.work) {
                auto& req = requests.at(w.request_id);
                if (req.seq_id != context::kInvalidId) {
                    SmallVector<std::uint32_t, 4> target_blocks(tc, 0);
                    for (std::uint32_t t = 0; t < tc; ++t) {
                        target_blocks[t] = rep.store->sequence_total_blocks(req.seq_id, t);
                    }
                    const std::size_t sb_idx = cmd.context_patch.state_bindings.size();
                    (void)rep.store->prepare_step(
                        req.seq_id,
                        std::span<const std::uint32_t>(target_blocks.data(), target_blocks.size()),
                        /*checkpoint_this_step=*/false, cmd.context_patch, fence);
                    w.table_row = rep.store->table_row(req.seq_id);
                    if (cmd.context_patch.state_bindings.size() > sb_idx) {
                        const auto& sb     = cmd.context_patch.state_bindings.back();
                        w.src_state_offset = sb.src_byte_offset;
                        w.dst_state_offset = sb.dst_byte_offset;
                        w.zero_init_state  = sb.zero_init_src;
                    }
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

    bool try_submit_next_step(std::uint64_t now_ns) {
        if (paused || !flight_window.has_free_slot()) return false;

        const bool is_overlap_second = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                       (flight_window.in_flight_count() == 1);

        if (is_overlap_second) {
            const auto& first = flight_window.active_flights().front();
            if (first.discard_on_complete) return false;
            for (const auto& cmd : first.envelope.replica_commands) {
                if (cmd.mode != model::StepMode::Decode &&
                    cmd.mode != model::StepMode::ZeroSource) {
                    return false;
                }
                if (cmd.split_head_decision) return false;
                for (const auto& w : cmd.work) {
                    if (w.kind != model::SequenceWorkKind::Decode) return false;
                }
            }
        }

        std::vector<ReplicaOffer> offers;
        offers.reserve(replicas.size());

        const std::uint32_t free_slots = flight_window.free_slots();
        for (auto& rep : replicas) {
            std::vector<SchedulableSeq> candidates;
            candidates.reserve(rep.active_ids.size());

            for (model::RequestId id : rep.active_ids) {
                const auto& req = requests.at(id);
                if (req.cancel_requested) continue;
                const bool needs_prefill = (req.phase == RequestPhase::Prefilling) &&
                                           (req.kv_computed_tokens < req.total_tokens());
                if (is_overlap_second) {
                    if (req.in_flight_count != 1 || needs_prefill) continue;
                } else {
                    if (req.in_flight_count > 0) continue;
                }

                SchedulableSeq s;
                s.request_id = req.id;
                s.seq_id     = req.seq_id;
                s.arrival_ns = req.arrival_ns;
                if (needs_prefill) {
                    s.computed_tokens = req.kv_computed_tokens;
                    s.total_tokens    = req.total_tokens();
                } else {
                    // Ready for Decode: needs_prefill() is false when computed_tokens == total_tokens.
                    s.computed_tokens = req.total_tokens() + (is_overlap_second ? 1U : 0U);
                    s.total_tokens    = s.computed_tokens;
                }
                s.max_output_tokens      = req.max_output_tokens;
                s.generated_tokens       = req.generated_count();
                s.table_row              = req.table_row;
                s.draft_budget           = req.spec_state.current_budget;
                s.high_priority_recovery = req.high_priority_recovery;
                s.has_grammar            = (req.grammar != nullptr);
                candidates.push_back(s);
            }

            offers.push_back(scheduler.build_offer(rep.replica_id, free_slots, role,
                                                   is_overlap_second, candidates, config.model_spec,
                                                   now_ns));
        }

        const model::StepId base_step_id = next_step_id;
        const std::uint32_t first_slot   = flight_window.allocate_slot();
        auto env_opt =
            domain_planner.plan_step(base_step_id, first_slot, offers, config.model_spec,
                                     config.scheduler, eplb_epoch, weight_epoch, coupled_domain);
        if (!env_opt.has_value()) return false;

        // PipelineMicroBatch (pp_size > 1): partition work across up to free_slots() micro-batches
        // and submit ALL slices cleanly with incrementing step_id / flight_slot / microbatch_id!
        if (flight_window.mode() == FlightMode::PipelineMicroBatch) {
            std::uint32_t max_slices = 1;
            for (const auto& cmd : env_opt->replica_commands) {
                if (cmd.work.size() > 1) {
                    const auto s = static_cast<std::uint32_t>(
                        std::min<std::size_t>(cmd.work.size(), flight_window.free_slots()));
                    max_slices = std::max(max_slices, s);
                }
            }
            if (max_slices > 1) {
                std::vector<std::vector<std::vector<model::SequenceStepWork>>> per_cmd_slices(
                    env_opt->replica_commands.size());
                for (std::size_t ci = 0; ci < env_opt->replica_commands.size(); ++ci) {
                    const auto& cmd = env_opt->replica_commands[ci];
                    if (!cmd.work.empty()) {
                        per_cmd_slices[ci] =
                            FlightWindow::split_micro_batches(cmd.work, max_slices);
                    }
                }
                bool any_launched = false;
                for (std::uint32_t mb = 0; mb < max_slices && flight_window.has_free_slot(); ++mb) {
                    model::CollectiveEnvelope mb_env = *env_opt;
                    mb_env.step_id                   = next_step_id;
                    mb_env.flight_slot               = flight_window.allocate_slot();
                    for (std::size_t ci = 0; ci < mb_env.replica_commands.size(); ++ci) {
                        auto& cmd         = mb_env.replica_commands[ci];
                        cmd.step_id       = mb_env.step_id;
                        cmd.flight_slot   = mb_env.flight_slot;
                        cmd.microbatch_id = mb;
                        if (mb < per_cmd_slices[ci].size()) {
                            cmd.work = std::move(per_cmd_slices[ci][mb]);
                        } else {
                            cmd.work.clear();
                            if (cmd.mode != model::StepMode::Idle) {
                                cmd.mode = model::StepMode::ZeroSource;
                            }
                        }
                    }
                    if (prepare_and_launch_envelope(std::move(mb_env), false, now_ns)) {
                        any_launched = true;
                    }
                }
                return any_launched;
            }
        }

        return prepare_and_launch_envelope(std::move(*env_opt), is_overlap_second, now_ns);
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
    if (impl_->config.model_spec.max_context_tokens > 0 &&
        spec.prompt_tokens.size() > impl_->config.model_spec.max_context_tokens) {
        throw std::invalid_argument("EngineCore::submit prompt_tokens exceeds max_context_tokens");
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
    rec.prompt_len        = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    rec.tokens            = std::move(spec.prompt_tokens);
    rec.mm_tags           = std::move(spec.mm_tags);
    rec.max_output_tokens = spec.max_output_tokens;
    rec.sampling          = std::move(spec.sampling);
    rec.lora_id           = spec.lora_id;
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
        impl_->finish_request_by_id(request_id, FinishReason::Cancelled,
                                    impl_->safe_fence_for_replica(rep.replica_id));
        (void)rep.store->advance_completed_epochs(impl_->completed_epochs);
        return true;
    }

    const auto [discard_step, count] = impl_->flight_window.mark_optimistic_discard_for_domain();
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
    if (it != impl_->requests.end()) { return impl_->make_status_view(it->second); }
    const auto hit = impl_->completed_history.find(id);
    if (hit != impl_->completed_history.end()) return hit->second;
    return std::nullopt;
}

bool EngineCore::tick(std::uint64_t now_ns) {
    bool progressed = false;

    if (impl_->poll_and_process_outcomes(now_ns)) progressed = true;

    if (const auto stall = impl_->watchdog.check(impl_->flight_window, now_ns)) {
        impl_->stats.healthy = false;
        ninfer::log::error("engine", "stall detected: oldest_step_id=" + std::to_string(stall->oldest_step_id) + " elapsed_ns=" + std::to_string(stall->elapsed_ns));
        if (impl_->observer) impl_->observer->on_stall(stall->oldest_step_id, stall->elapsed_ns);
    }

    impl_->maybe_complete_role_switch();
    impl_->admit_requests();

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
