#include "engine_internal.h"

namespace ninfer::engine {

void recompute_collective_geometry(model::CollectiveEnvelope& env, bool coupled_domain) noexcept {
    std::uint32_t domain_verify_width = 1;
    bool any_decode_mode              = false;
    bool any_prefill_mode             = false;
    bool any_stochastic               = false;
    bool any_full_logits              = false;

    // Pass 1: discover per-replica modes, hybrid flag, and negotiated domain_verify_width FIRST.
    for (auto& cmd : env.replica_commands) {
        if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
            cmd.work.empty()) {
            cmd.verify_width = 1U;
            continue;
        }
        std::uint32_t local_max_k = 0;
        bool has_spec             = false;
        for (const auto& w : cmd.work) {
            if (w.kind == model::SequenceWorkKind::Prefill) {
                any_prefill_mode = true;
            } else {
                any_decode_mode = true;
                if (w.kind == model::SequenceWorkKind::SpecVerify && w.draft_budget > 0) {
                    local_max_k = std::max(local_max_k, w.draft_budget);
                    has_spec    = true;
                }
            }
            if (w.sampling.return_logprobs) any_full_logits = true;
            if (w.sampling.temperature > 0.0f) any_stochastic = true;
        }
        if (has_spec) {
            cmd.mode            = model::StepMode::SpeculativeVerify;
            cmd.verify_width    = local_max_k + 1U;
            domain_verify_width = std::max(domain_verify_width, cmd.verify_width);
        } else {
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                cmd.mode = model::StepMode::Decode;
            }
            cmd.verify_width = 1U;
        }
    }

    env.is_hybrid_step = any_decode_mode && any_prefill_mode;
    if (coupled_domain && env.is_hybrid_step) {
        // Hybrid coupled steps must run eager and non-speculative (W=1) across all coupled peers
        // so Prefill and Decode replicas follow an identical collective sequence without deadlocking.
        domain_verify_width = 1U;
        for (auto& cmd : env.replica_commands) {
            cmd.use_graph         = false;
            cmd.graph_bucket_rows = 0;
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                cmd.mode         = model::StepMode::Decode;
                cmd.verify_width = 1U;
                for (auto& w : cmd.work) {
                    if (w.kind == model::SequenceWorkKind::SpecVerify) {
                        w.kind         = model::SequenceWorkKind::Decode;
                        w.draft_budget = 0U;
                    }
                }
            }
        }
    } else if (coupled_domain && !env.is_hybrid_step && any_decode_mode && domain_verify_width > 1U) {
        // Keep active Decode-only replicas (e.g., all rows with draft_budget == 0) promoted to
        // SpeculativeVerify(domain_verify_width) so MTP MoE collectives stay strictly lockstep.
        for (auto& cmd : env.replica_commands) {
            if (cmd.mode == model::StepMode::Decode && !cmd.work.empty()) {
                cmd.mode         = model::StepMode::SpeculativeVerify;
                cmd.verify_width = domain_verify_width;
            }
        }
    }

    // Pass 2: compute final padded token dimensions using the NEGOTIATED domain_verify_width (F5).
    std::uint32_t domain_max_tokens = 0;
    for (auto& cmd : env.replica_commands) {
        if (coupled_domain) { cmd.verify_width = domain_verify_width; }
        if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
            cmd.work.empty()) {
            continue;
        }
        const std::uint32_t eff_w =
            (cmd.mode == model::StepMode::SpeculativeVerify) ? cmd.verify_width : 1U;
        std::uint32_t local_tokens = 0;
        for (const auto& w : cmd.work) {
            local_tokens += (w.kind == model::SequenceWorkKind::Prefill) ? w.token_count : eff_w;
        }
        const std::uint32_t rows = (cmd.use_graph && cmd.graph_bucket_rows > 0)
                                       ? (cmd.graph_bucket_rows * eff_w)
                                       : local_tokens;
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

    for (auto& cmd : env.replica_commands) {
        if (coupled_domain) {
            cmd.verify_width   = domain_verify_width;
            cmd.collective     = geom;
            cmd.is_decode_step = any_decode_mode && !any_prefill_mode;
        } else {
            cmd.collective                = geom;
            cmd.collective.verify_width   = cmd.verify_width;
            cmd.collective.mtp_rounds     = cmd.verify_width > 1 ? (cmd.verify_width - 1U) : 0U;
            cmd.collective.mtp_max_tokens = cmd.collective.mtp_rounds;
        }
    }
}



EngineCore::Impl::Impl(EngineConfig cfg, model::ExecutionBackend& be, text::GrammarCompiler* gc,
         StepObserver* obs, TaskPool* gp)
        : config(std::move(cfg)), backend(be), grammar_compiler(gc), observer(obs),
          grammar_pool(gp),
          scheduler(config.scheduler),
          flight_window(resolve_pp_size(config),
                        config.scheduler.speculative.enabled &&
                            config.scheduler.speculative.max_draft_tokens > 0 &&
                            config.model_spec.max_draft_tokens > 0,
                        config.enable_decode_overlap),
          watchdog(config.stall_timeout_ns), role(config.initial_role) {
        if (config.topology.domains.empty()) {
            config.topology = model::build_topology(model::ParallelConfig{});
        }
        const auto& dom = config.topology.domain(config.domain_id);
        coupled_domain  = dom.coupled_ep || dom.coupled_vocab || (dom.replica_ids.size() > 1);
        pp_size         = config.topology.config.pp_size;
        block_tokens    = config.model_spec.context_schema.block_tokens;
        has_durable_fixed_state = config.model_spec.context_schema.has_durable_state;
        ewma_h2d_bytes_per_ms      = config.cache_policy.initial_h2d_bytes_per_ms;
        ewma_prefill_tokens_per_ms = config.cache_policy.initial_prefill_tokens_per_ms;
        effective_max_batch     = std::min(config.scheduler.max_batch_size,
                                       config.model_spec.max_batch_size > 0
                                           ? config.model_spec.max_batch_size
                                           : config.scheduler.max_batch_size);

        const std::uint32_t cp_sz = std::max(1U, config.topology.config.resolved_kv_cp());
        replicas.reserve(dom.replica_ids.size());
        for (std::uint32_t i = 0; i < dom.replica_ids.size(); ++i) {
            const std::uint32_t rid = dom.replica_ids[i];
            ReplicaState rs;
            rs.replica_id = rid;
            rs.cp_stores.reserve(cp_sz);
            for (std::uint32_t c = 0; c < cp_sz; ++c) {
                auto ccfg   = config.context_config;
                ccfg.cp_size = cp_sz;
                ccfg.cp_rank = c;
                rs.cp_stores.push_back(std::make_unique<context::ContextStore>(
                    config.model_spec.context_schema, ccfg));
            }
            rs.store                 = rs.cp_stores[0].get();
            rs.cp_pending_patches.resize(cp_sz);
            replica_id_to_local[rid] = i;
            replicas.push_back(std::move(rs));
        }
    }


[[nodiscard]] std::uint32_t EngineCore::Impl::choose_replica(const RequestSpec& spec) const {
        if (spec.target_replica_id.has_value()) {
            const auto it = replica_id_to_local.find(*spec.target_replica_id);
            if (it == replica_id_to_local.end()) {
                throw std::invalid_argument("RequestSpec target_replica_id not in engine domain");
            }
            return it->second;
        }
        if (replicas.size() <= 1U) { return 0U; }

        const std::size_t prompt_len = spec.prompt_tokens.size();
        std::vector<context::PrefixKey> prefix_keys;
        if (config.enable_prefix_cache && prompt_len > 0 && block_tokens > 0 &&
            replicas[0].store != nullptr) {
            const std::uint64_t eff_ns =
                context::derive_prefix_namespace(spec.namespace_id, weight_epoch, spec.lora_id);
            prefix_keys = replicas[0].store->compute_prefix_keys(eff_ns, spec.prompt_tokens,
                                                                 spec.mm_tags);
        }

        // Role-aware, KV-safe, monotonic replica selection:
        // 1. Exclude non-evictable KV pressure > 85% whenever another replica is below 70%.
        // 2. PrefillOnly: minimize queued + new prefill tokens (never misjudge 32K vs 4x1K by count).
        // 3. DecodeOnly:  minimize active request load (tie-break: no graph-bucket bump, then KV).
        // 4. Unified:     compare token-equivalent prefill savings against decode concurrency cost
        //                 W_dec(spec) + graph-bucket bump penalty + extreme active-decode skew guard.
        const std::size_t n_rep = replicas.size();
        std::vector<std::uint64_t> rem_prefill(n_rep, 0);
        std::vector<std::size_t> req_load(n_rep, 0);
        std::vector<std::size_t> active_decode(n_rep, 0);
        std::vector<double> kv_util(n_rep, 0.0);
        std::vector<std::uint64_t> new_prefill(n_rep, prompt_len);

        for (const auto& [rid, r] : requests) {
            (void)rid;
            if (r.phase == RequestPhase::Completed || r.phase == RequestPhase::Cancelled ||
                r.phase == RequestPhase::Failed) {
                continue;
            }
            if (r.local_replica_idx >= n_rep) continue;
            if (r.prompt_len > r.kv_computed_tokens) {
                rem_prefill[r.local_replica_idx] += (r.prompt_len - r.kv_computed_tokens);
            } else {
                ++active_decode[r.local_replica_idx];
            }
        }

        bool any_kv_below_70    = false;
        std::size_t max_load    = 0;
        for (std::uint32_t i = 0; i < n_rep; ++i) {
            const auto& rep = replicas[i];
            req_load[i] = rep.active_ids.size() + rep.promoting_ids.size() +
                          rep.pending_queue.size() + rep.recovery_queue.size();
            max_load = std::max(max_load, req_load[i]);

            if (rep.store != nullptr) {
                const auto& cap = rep.store->capacity().device;
                if (cap.usable_bytes > 0U) {
                    // Non-evictable working set only (cold evictable Radix cache is reclaimable).
                    const std::size_t non_evict =
                        cap.pinned_bytes + cap.retiring_bytes + cap.quarantined_bytes;
                    kv_util[i] = std::min(1.0, static_cast<double>(non_evict) /
                                                   static_cast<double>(cap.usable_bytes));
                }
            }
            if (kv_util[i] < 0.70) { any_kv_below_70 = true; }

            std::uint64_t hit_credit = 0;
            if (!prefix_keys.empty() && rep.store != nullptr) {
                const auto m = rep.store->match_prefix(prefix_keys, true);
                const std::uint64_t dev_hit =
                    static_cast<std::uint64_t>(m.device_only_blocks) * block_tokens;
                const std::uint64_t host_only =
                    m.matched_blocks > m.device_only_blocks
                        ? static_cast<std::uint64_t>(m.matched_blocks - m.device_only_blocks) *
                              block_tokens / 2ULL
                        : 0ULL;
                hit_credit = std::min<std::uint64_t>(prompt_len, dev_hit + host_only);
            }
            new_prefill[i] = prompt_len > hit_credit ? (prompt_len - hit_credit) : 0ULL;
        }

        std::vector<std::uint8_t> eligible(n_rep, 1U);
        if (any_kv_below_70) {
            bool any_kept = false;
            for (std::uint32_t i = 0; i < n_rep; ++i) {
                if (kv_util[i] > 0.85) {
                    eligible[i] = 0U;
                } else {
                    any_kept = true;
                }
            }
            if (!any_kept) { std::ranges::fill(eligible, std::uint8_t{1U}); }
        }

        std::uint32_t cur_domain_bucket = 0;
        bool any_fits_cur_bucket        = false;
        if (coupled_domain && max_load > 0U && !config.model_spec.graph_buckets.empty()) {
            cur_domain_bucket = StepScheduler::select_graph_bucket(
                static_cast<std::uint32_t>(max_load), config.model_spec.graph_buckets);
            if (cur_domain_bucket > 0U) {
                for (std::uint32_t i = 0; i < n_rep; ++i) {
                    if (eligible[i] && (req_load[i] + 1U <= cur_domain_bucket)) {
                        any_fits_cur_bucket = true;
                        break;
                    }
                }
            }
        }

        if (role == ServingRole::PrefillOnly) {
            std::uint32_t best_idx   = 0;
            std::uint64_t best_score = UINT64_MAX;
            double best_kv           = 2.0;
            std::size_t best_load    = SIZE_MAX;
            for (std::uint32_t i = 0; i < n_rep; ++i) {
                if (!eligible[i]) continue;
                const std::uint64_t score = rem_prefill[i] + new_prefill[i];
                if (score < best_score ||
                    (score == best_score &&
                     (kv_util[i] + 1e-6 < best_kv ||
                      (std::abs(kv_util[i] - best_kv) <= 1e-6 && req_load[i] < best_load)))) {
                    best_score = score;
                    best_kv    = kv_util[i];
                    best_load  = req_load[i];
                    best_idx   = i;
                }
            }
            return best_idx;
        }

        if (role == ServingRole::DecodeOnly) {
            std::uint32_t best_idx = 0;
            std::size_t best_load  = SIZE_MAX;
            bool best_fits_bucket  = false;
            double best_kv         = 2.0;
            for (std::uint32_t i = 0; i < n_rep; ++i) {
                if (!eligible[i]) continue;
                const bool fits =
                    (cur_domain_bucket > 0U && req_load[i] + 1U <= cur_domain_bucket);
                const bool better =
                    (req_load[i] < best_load) ||
                    (req_load[i] == best_load && fits && !best_fits_bucket) ||
                    (req_load[i] == best_load && fits == best_fits_bucket &&
                     kv_util[i] + 1e-6 < best_kv);
                if (better) {
                    best_load        = req_load[i];
                    best_fits_bucket = fits;
                    best_kv          = kv_util[i];
                    best_idx         = i;
                }
            }
            return best_idx;
        }

        // ServingRole::Unified
        const std::uint32_t eff_max_out =
            (spec.max_output_tokens > 0U) ? spec.max_output_tokens : 512U;
        const std::uint64_t w_dec =
            static_cast<std::uint64_t>(std::clamp<std::uint32_t>(eff_max_out, 64U, 2048U)) * 4ULL;
        const std::uint64_t bucket_bump_penalty =
            std::max<std::uint64_t>(256ULL, w_dec / 2ULL);

        // Extreme active-Decode skew guard for long-output traffic (guards against runaway skew).
        if (spec.max_output_tokens == 0U || spec.max_output_tokens >= 64U) {
            std::size_t min_dec = SIZE_MAX;
            for (std::uint32_t i = 0; i < n_rep; ++i) {
                if (eligible[i]) { min_dec = std::min(min_dec, active_decode[i]); }
            }
            const std::size_t abs_thresh =
                std::max<std::size_t>(2U, static_cast<std::size_t>(effective_max_batch) / 8U);
            const std::size_t rel_base = std::max<std::size_t>(1U, min_dec);
            bool any_non_skewed        = false;
            std::vector<std::uint8_t> skewed(n_rep, 0U);
            for (std::uint32_t i = 0; i < n_rep; ++i) {
                if (!eligible[i]) continue;
                if (active_decode[i] >= min_dec + abs_thresh &&
                    active_decode[i] * 2U >= rel_base * 3U) {
                    skewed[i] = 1U;
                } else {
                    any_non_skewed = true;
                }
            }
            if (any_non_skewed) {
                for (std::uint32_t i = 0; i < n_rep; ++i) {
                    if (skewed[i]) { eligible[i] = 0U; }
                }
            }
        }

        std::uint32_t best_idx   = 0;
        std::uint64_t best_score = UINT64_MAX;
        std::size_t best_load    = SIZE_MAX;
        double best_kv           = 2.0;

        for (std::uint32_t i = 0; i < n_rep; ++i) {
            if (!eligible[i]) continue;
            const std::uint64_t p_bucket =
                (any_fits_cur_bucket && cur_domain_bucket > 0U &&
                 req_load[i] + 1U > cur_domain_bucket)
                    ? bucket_bump_penalty
                    : 0ULL;
            const std::uint64_t score =
                rem_prefill[i] + new_prefill[i] +
                static_cast<std::uint64_t>(req_load[i]) * w_dec + p_bucket;
            const bool better =
                (score < best_score) ||
                (score == best_score && req_load[i] < best_load) ||
                (score == best_score && req_load[i] == best_load && kv_util[i] + 1e-6 < best_kv);
            if (better) {
                best_score = score;
                best_load  = req_load[i];
                best_kv    = kv_util[i];
                best_idx   = i;
            }
        }
        return best_idx;
    }

void EngineCore::Impl::remove_active_id(ReplicaState& rep, model::RequestId id) noexcept {
        const auto it = std::ranges::find(rep.active_ids, id);
        if (it != rep.active_ids.end()) rep.active_ids.erase(it);
    }

[[nodiscard]] context::RetirementFence
    EngineCore::Impl::current_compute_fence(model::StepId step_id) const noexcept {
        context::RetirementFence f;
        f.compute_epoch = step_id;
        return f;
    }

[[nodiscard]] model::StepId EngineCore::Impl::safe_fence_for_replica(std::uint32_t replica_id) const noexcept {
        return std::max(completed_epochs.compute_epoch,
                        flight_window.highest_in_flight_step(replica_id));
    }

[[nodiscard]] RequestStatusView EngineCore::Impl::make_status_view(const RequestRecord& r) const noexcept {
        RequestStatusView view;
        view.request_id             = r.id;
        view.replica_id             = r.replica_id;
        view.phase                  = r.phase;
        view.finish_reason          = r.finish_reason;
        view.prompt_tokens          = r.prompt_len;
        view.cached_prompt_tokens   = r.cached_prompt_tokens;
        view.computed_tokens        = r.kv_computed_tokens;
        view.generated_tokens       = r.generated_count();
        view.preemption_count       = r.preemption_count;
        view.high_priority_recovery = r.high_priority_recovery;
        return view;
    }

void EngineCore::Impl::record_completed_status(const RequestRecord& r) {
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



void EngineCore::Impl::remove_promoting_id(ReplicaState& rep, model::RequestId id) noexcept {
    const auto it = std::ranges::find(rep.promoting_ids, id);
    if (it != rep.promoting_ids.end()) rep.promoting_ids.erase(it);
}

void EngineCore::Impl::finalize_deferred_sequence_release(ReplicaState& rep, RequestRecord& req) {
        const model::StepId fence_step =
            std::max(req.deferred_release_fence, safe_fence_for_replica(rep.replica_id));
        const auto fence = current_compute_fence(fence_step);
        const bool normal_end = (req.finish_reason == FinishReason::Eos || req.finish_reason == FinishReason::Length);
        if (normal_end) {
            capture_eos_checkpoint_if_aligned(rep, req, fence);
        } else {
            clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/false, fence);
        }
        for (const auto& fr : req.pending_state_freezes) {
            rep.store->discard_frozen_checkpoint(req.seq_id, fr.freeze_step_id, fence);
        }
        req.pending_state_freezes.clear();
        if (req.pending_spec_capture.has_value()) {
            rep.store->release_spec_checkpoint_slot(req.seq_id,
                                                    req.pending_spec_capture->step_id, fence);
            req.pending_spec_capture.reset();
        }
        if (req.seq_id != context::kInvalidId) {
            const context::SequenceId old_seq = req.seq_id;
            rep.store->release_sequence(old_seq, fence);
            req.seq_id = context::kInvalidId;
            backend.on_release_sequence(rep.replica_id, old_seq);
        }
        for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
            if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                rep.cp_stores[c]->release_sequence(req.cp_seq_ids[c - 1], fence);
            }
        }
        req.cp_seq_ids.clear();
    }

void EngineCore::Impl::enter_fatal_state(std::string reason) {
    if (reason.empty()) reason = "fatal execution backend error";
    if (!backend_fatal) {
        backend_fatal   = true;
        fatal_error_msg = reason;
        stats.healthy   = false;
        paused          = true;
        ninfer::log::error("engine", "fatal backend error latched: " + fatal_error_msg);
    }
    flight_window.clear();
    pending_head_decisions.clear();

    std::vector<model::RequestId> live_ids;
    live_ids.reserve(requests.size());
    for (const auto& [rid, r] : requests) {
        if (r.phase != RequestPhase::Completed && r.phase != RequestPhase::Cancelled &&
            r.phase != RequestPhase::Failed) {
            live_ids.push_back(rid);
        }
    }
    for (const model::RequestId rid : live_ids) {
        auto it = requests.find(rid);
        if (it == requests.end()) continue;
        auto& req                  = it->second;
        const std::uint32_t rep_id = req.replica_id;
        // Backend is dead; drop in-flight count so sequence & RAII guards release immediately.
        req.in_flight_count = 0;
        finish_request_by_id(rid, FinishReason::Error, safe_fence_for_replica(rep_id),
                             fatal_error_msg);
    }
    for (auto it = requests.begin(); it != requests.end();) {
        auto& req = it->second;
        auto& rep = replicas[req.local_replica_idx];
        req.in_flight_count = 0;
        finalize_deferred_sequence_release(rep, req);
        it = requests.erase(it);
    }
}


std::optional<ExportedPrefillContext>
EngineCore::Impl::export_prefill_sequence(ReplicaState& rep, RequestRecord& req) {
    if (req.seq_id == context::kInvalidId || rep.store == nullptr) { return std::nullopt; }
    const std::uint32_t kv_cp = static_cast<std::uint32_t>(rep.cp_stores.size());
    const std::uint32_t tc    = rep.store->schema().track_count();
    const std::uint64_t ttl   = std::max<std::uint64_t>(5000U, config.pd_export_lease_ttl_ms);

    std::vector<context::ExportedSequenceContext> exported(kv_cp);
    exported[0] = rep.store->export_sequence_context(req.seq_id, context::PeerId{0, 0});
    for (std::uint32_t c = 1; c < kv_cp; ++c) {
        if (c - 1U < req.cp_seq_ids.size() && req.cp_seq_ids[c - 1U] != context::kInvalidId) {
            exported[c] = rep.cp_stores[c]->export_sequence_context(
                req.cp_seq_ids[c - 1U], context::PeerId{0, 0});
        }
    }

    ExportedPrefillContext out{};
    out.export_lease_id = exported[0].lease_id;
    out.cp_lease_ids.reserve(kv_cp);
    for (std::uint32_t c = 0; c < kv_cp; ++c) { out.cp_lease_ids.push_back(exported[c].lease_id); }
    out.replica_idx            = req.local_replica_idx;
    out.ttl_ms                 = ttl;
    out.mrope                  = req.mrope;
    out.expanded_prompt_tokens.assign(req.tokens.begin(),
                                      req.tokens.begin() + static_cast<std::ptrdiff_t>(req.prompt_len));
    out.mm_tags                = req.mm_tags;
    out.semantic_boundaries    = req.semantic_boundaries;
    out.rewrite_recovery_frontier = req.rewrite_recovery_frontier;
    out.first_token            = req.pd_first_token;
    out.first_token_logprob    = req.pd_first_token_logprob;

    auto& mf                  = out.manifest;
    mf.prompt_tokens_covered  = req.prompt_len;
    mf.src_replica_id         = rep.replica_id;
    mf.src_adp_lane           = (config.adp_size > 1U)
                                    ? static_cast<std::uint32_t>(req.seq_id % config.adp_size)
                                    : 0U;
    mf.src_kv_cp_size         = kv_cp;
    mf.has_draft_context      = (config.model_spec.max_draft_tokens > 0U);
    mf.logical_abi_hash       = rep.store->schema().logical_abi_fingerprint;
    mf.draft_abi_hash         = rep.store->schema().draft_abi_fingerprint;
    mf.tracks.resize(tc);
    for (std::uint32_t t = 0; t < tc; ++t) {
        auto& mt = mf.tracks[t];
        mt.track_id = t;
        if (t < exported[0].tracks.size()) {
            mt.published_blocks = exported[0].tracks[t].published_blocks;
            mt.total_blocks     = static_cast<std::uint32_t>(exported[0].tracks[t].blocks.size());
        }
        mt.page_offsets_256.assign(mt.total_blocks, context::PageOffset256::kInvalidRaw);
        mt.tiers.assign(mt.total_blocks, 0U);
        bool any_host = false;
        for (std::uint32_t b = 0; b < mt.total_blocks; ++b) {
            const std::uint32_t owner_cp = (kv_cp > 1U) ? (b % kv_cp) : 0U;
            if (owner_cp < exported.size() && t < exported[owner_cp].tracks.size() &&
                b < exported[owner_cp].tracks[t].blocks.size()) {
                const auto& sref = exported[owner_cp].tracks[t].blocks[b];
                if (sref.valid()) {
                    mt.page_offsets_256[b] =
                        context::PageOffset256::from_bytes(sref.byte_offset).raw;
                    const std::uint8_t tv = (sref.tier == context::StorageTier::Host) ? 1U : 0U;
                    mt.tiers[b]           = tv;
                    if (tv != 0U) { any_host = true; }
                }
            }
        }
        if (!any_host) { mt.tiers.clear(); }
    }
    mf.state_byte_offsets.resize(kv_cp, context::kInvalidByteOffset);
    for (std::uint32_t c = 0; c < kv_cp; ++c) {
        if (exported[c].state_slot.has_value() && exported[c].state_slot->valid()) {
            mf.state_byte_offsets[c] = exported[c].state_slot->byte_offset;
        }
    }
    return out;
}

void EngineCore::Impl::finish_request_by_id(model::RequestId req_id, FinishReason reason,
                              model::StepId release_fence_step, std::string err) {
        const auto it = requests.find(req_id);
        if (it == requests.end()) return;
        auto& req = it->second;
        auto& rep = replicas[req.local_replica_idx];

        const model::StepId safe_fence =
            std::max(release_fence_step, safe_fence_for_replica(rep.replica_id));
        req.deferred_release_fence = std::max(req.deferred_release_fence, safe_fence);

        release_all_req_vision_pins(rep, req, /*emit_release=*/true);
        remove_active_id(rep, req.id);
        remove_promoting_id(rep, req.id);
        for (const context::MigrationId mid : req.waiting_migrations) {
            const auto wit = migration_waiters.find(mid);
            if (wit != migration_waiters.end()) {
                std::erase(wit->second, req.id);
                if (wit->second.empty()) migration_waiters.erase(wit);
            }
        }
        req.waiting_migrations.clear();
        std::erase(rep.pending_queue, req.id);
        std::erase(rep.recovery_queue, req.id);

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
        ev.request_id           = req.id;
        ev.cached_prompt_tokens = req.cached_prompt_tokens;
        ev.finished             = true;
        ev.finish_reason        = reason;
        ev.error                = std::move(err);
        if (reason == FinishReason::PrefillExported) {
            ev.exported_prefill = export_prefill_sequence(rep, req);
        }
        ev.metrics = RequestExecutionMetrics{
            .replica_id              = req.replica_id,
            .computed_prefill_tokens = req.computed_prefill_tokens,
            .decode_rounds           = req.decode_rounds,
            .speculative_rounds      = req.speculative_rounds,
            .drafted_tokens          = req.drafted_tokens,
            .accepted_tokens         = req.accepted_tokens,
            .fallback_steps          = req.fallback_steps,
            .preemptions             = req.preemption_count,
            .host_restores           = req.host_restores,
            .arrival_ns              = req.arrival_ns,
            .first_scheduled_ns      = req.first_scheduled_ns,
            .prefill_done_ns         = req.prefill_done_ns,
            .first_token_ns          = req.first_token_ns,
            .finished_ns             = last_tick_ns,
        };
        events.push_back(std::move(ev));

        record_completed_status(req);
        // Defer sequence/row/backend release until the last referencing flight drains (F2).
        if (req.in_flight_count == 0) {
            finalize_deferred_sequence_release(rep, req);
            requests.erase(it);
        }
    }

void EngineCore::Impl::advance_all_cp_epochs(ReplicaState& rep) noexcept {
        for (auto& st : rep.cp_stores) {
            (void)st->advance_completed_epochs(rep.completed_epochs);
        }
    }


[[nodiscard]] bool EngineCore::Impl::patch_has_gpu_ops(const context::ContextStepPatch& p) noexcept {
        return !p.record_ops.empty() || !p.device_page_writes.empty() ||
               !p.host_page_writes.empty();
    }

[[nodiscard]] bool EngineCore::Impl::patch_has_relocation_ops(const context::ContextStepPatch& p) noexcept {
        for (const auto& op : p.record_ops) {
            if (op.kind == context::RecordOp::Kind::RelocatePage ||
                op.kind == context::RecordOp::Kind::CopyState ||
                op.kind == context::RecordOp::Kind::PromoteH2D) {
                return true;
            }
        }
        return false;
    }

[[nodiscard]] bool
    EngineCore::Impl::envelope_has_maintenance_ops(const model::CollectiveEnvelope& env) noexcept {
        for (const auto& c : env.replica_commands) {
            if (patch_has_gpu_ops(c.context_patch)) return true;
            for (const auto& cp : c.cp_context_patches) {
                if (patch_has_gpu_ops(cp)) return true;
            }
        }
        return false;
    }


void EngineCore::Impl::dispatch_decision_batch(const model::DecisionNeeded& needed) {
        model::DecisionBatch batch;
        batch.step_id     = needed.step_id;
        batch.flight_slot = needed.flight_slot;
        batch.replica_id  = needed.replica_id;
        batch.stage       = needed.stage;
        batch.inputs.resize(needed.requests.size());

        std::vector<text::GrammarBatchItem> batch_items;
        std::vector<std::size_t> item_indices;
        std::vector<model::RequestId> item_req_ids;
        batch_items.reserve(needed.requests.size());
        item_indices.reserve(needed.requests.size());
        item_req_ids.reserve(needed.requests.size());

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
                item_req_ids.push_back(dreq.request_id);
            }
        }

        if (!batch_items.empty()) {
            const auto results = text::fill_grammar_masks_batch(batch_items, grammar_pool);
            for (std::size_t k = 0; k < results.size(); ++k) {
                auto& in             = batch.inputs[item_indices[k]];
                const bool base_dead = (results[k].dead_mask & 1U) != 0U;
                if (base_dead) {
                    in.dead_end    = true;
                    in.mask_active = false;
                    in.approved_drafts.clear();
                    in.grammar_mask.clear();
                    if (const auto rit = requests.find(item_req_ids[k]); rit != requests.end()) {
                        rit->second.pending_constraint_dead_end = true;
                    }
                    continue;
                }
                in.dead_end = false;
                // G-01: Clamp approved drafts to longest valid/reachable prefix so GPU never sees
                // an all-zero or unreachable tail column (prevents asm("trap") & trims H2D bytes).
                const std::uint32_t eff_k = std::min<std::uint32_t>(
                    results[k].valid_drafts, static_cast<std::uint32_t>(in.approved_drafts.size()));
                in.approved_drafts.resize(eff_k);
                const std::uint32_t active_bits =
                    (eff_k + 1U >= 32U) ? ~0U : ((1U << (eff_k + 1U)) - 1U);
                in.mask_active = (results[k].active_mask & active_bits) != 0U;
                if (!in.mask_active) {
                    in.grammar_mask.clear();
                } else {
                    const std::size_t mw = batch_items[k].session->mask_words();
                    in.grammar_mask.resize(static_cast<std::size_t>(eff_k + 1U) * mw);
                }
            }
        }
        flight_window.complete_pending_decision(batch.step_id);
        backend.submit_decisions(batch);
    }

bool EngineCore::Impl::flush_pending_head_decisions() {
        bool flushed = false;
        std::deque<model::DecisionNeeded> remaining;
        while (!pending_head_decisions.empty()) {
            auto needed = std::move(pending_head_decisions.front());
            pending_head_decisions.pop_front();
            const auto* fl = flight_window.find(needed.step_id);
            if (!fl) { continue; }
            if (fl->discard_on_complete) {
                model::DecisionBatch abort_batch;
                abort_batch.step_id       = needed.step_id;
                abort_batch.flight_slot   = needed.flight_slot;
                abort_batch.replica_id    = needed.replica_id;
                abort_batch.stage         = needed.stage;
                abort_batch.abort_discard = true;
                flight_window.complete_pending_decision(abort_batch.step_id);
                backend.submit_decisions(abort_batch);
                flushed = true;
                continue;
            }
            if (fl->optimistic) {
                remaining.push_back(std::move(needed));
                continue;
            }
            dispatch_decision_batch(needed);
            flushed = true;
        }
        pending_head_decisions = std::move(remaining);
        return flushed;
    }

bool EngineCore::Impl::poll_and_process_outcomes(std::uint64_t now_ns) {
        bool progressed = flush_pending_head_decisions();

        // 1a. Pump two-phase async CPU decisions (speculative draft masks & split head sampling).
        for (auto& needed : backend.poll_decisions(now_ns)) {
            progressed = true;
            if (needed.stage == model::DecisionStage::HeadSampling) {
                const auto* fl = flight_window.find(needed.step_id);
                if (!fl) { continue; }
                if (fl->discard_on_complete) {
                    model::DecisionBatch abort_batch;
                    abort_batch.step_id       = needed.step_id;
                    abort_batch.flight_slot   = needed.flight_slot;
                    abort_batch.replica_id    = needed.replica_id;
                    abort_batch.stage         = needed.stage;
                    abort_batch.abort_discard = true;
                    flight_window.complete_pending_decision(abort_batch.step_id);
                    backend.submit_decisions(abort_batch);
                    continue;
                }
                if (fl->optimistic) {
                    // Hold until step k commits & promotes this flight (grammar must advance on tok_k first).
                    pending_head_decisions.push_back(std::move(needed));
                    continue;
                }
            }
            dispatch_decision_batch(needed);
        }

        // 1b. Poll completed replica outcomes from ExecutionBackend.
        auto outcomes = backend.poll_outcomes(now_ns);
        if (outcomes.empty()) return progressed;

        for (auto& outcome : outcomes) {
            if (observer) observer->on_step_completed(outcome);

            if (!outcome.ok()) {
                enter_fatal_state(outcome.error);
                return true;
            }

            if (outcome.device_retired) {
                const auto lit = replica_id_to_local.find(outcome.replica_id);
                if (lit != replica_id_to_local.end()) {
                    auto& rce = replicas[lit->second].completed_epochs;
                    rce.compute_epoch =
                        std::max(rce.compute_epoch, outcome.completed_epochs.compute_epoch);
                    rce.pipeline_epoch =
                        std::max(rce.pipeline_epoch, outcome.completed_epochs.pipeline_epoch);
                    rce.transfer_epoch =
                        std::max(rce.transfer_epoch, outcome.completed_epochs.transfer_epoch);
                }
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
                advance_all_cp_epochs(rep);
            }

            if (finished_flight->discard_on_complete) {
                handle_discarded_flight(*finished_flight);
                continue;
            }

            handle_committed_flight(*finished_flight, now_ns);
        }
        return true;
    }

void EngineCore::Impl::handle_discarded_flight(const InFlightStep& flight) {
        for (const auto& cmd : flight.envelope.replica_commands) {
            const auto local_it = replica_id_to_local.find(cmd.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            std::vector<model::RequestId> deferred_erase;
            std::vector<model::RequestId> deferred_cancels;
            const auto disc_fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));
            for (const auto& w : cmd.work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;
                req.pending_constraint_dead_end = false;

                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) {
                        finalize_deferred_sequence_release(rep, req);
                        deferred_erase.push_back(req.id);
                    }
                    continue;
                }

                if (req.seq_id != context::kInvalidId) {
                    // E5: Roll back tentative StateImage CoW slot instead of keeping mutated state!
                    for (std::size_t fi = 0; fi < req.pending_state_freezes.size();) {
                        if (req.pending_state_freezes[fi].freeze_step_id == flight.step_id) {
                            req.pending_state_freezes.erase(
                                req.pending_state_freezes.begin() +
                                static_cast<std::ptrdiff_t>(fi));
                        } else {
                            ++fi;
                        }
                    }
                    if (req.pending_spec_capture.has_value() &&
                        req.pending_spec_capture->step_id == flight.step_id) {
                        rep.store->release_spec_checkpoint_slot(req.seq_id, flight.step_id,
                                                                disc_fence);
                        req.pending_spec_capture.reset();
                    }
                    (void)rep.store->rollback_step(req.seq_id, disc_fence, flight.step_id);
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(req.seq_id, keep_blocks, disc_fence);
                }

                // F3: Finalize cancel requests that arrived during the discard-only interval!
                if (req.cancel_requested && req.in_flight_count == 0) {
                    deferred_cancels.push_back(req.id);
                }
            }
            for (model::RequestId id : deferred_erase) requests.erase(id);
            for (model::RequestId id : deferred_cancels) {
                finish_request_by_id(id, FinishReason::Cancelled,
                                     safe_fence_for_replica(rep.replica_id));
            }
            advance_all_cp_epochs(rep);
        }
    }

void EngineCore::Impl::handle_committed_flight(const InFlightStep& flight, std::uint64_t now_ns) {
        struct PendingFinish {
            model::RequestId id = 0;
            FinishReason reason = FinishReason::None;
            std::string error;
        };

        // Pass 1: Process ALL replica outcomes across the domain BEFORE deciding whether
        // to promote or discard an optimistic step k+1 (prevents multi-DP premature promote UAF!).
        bool domain_batch_invalidated = false;
        std::vector<PendingFinish> pending_finishes;
        std::vector<model::RequestId> deferred_terminal_erases;

        bool step_any_prefill                  = false;
        bool step_any_decode                   = false;
        bool step_any_spec_verify              = false;
        std::uint32_t step_rows                = 0;
        std::uint32_t step_input_tokens        = 0;
        std::uint32_t step_committed_decode    = 0;
        std::uint32_t step_drafted_tokens      = 0;
        std::uint32_t step_accepted_tokens     = 0;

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
                        current_compute_fence(out.completed_epochs.compute_epoch), flight.step_id);
                }

                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) {
                        deferred_terminal_erases.push_back(req.id);
                    }
                    continue;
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
                    step_any_prefill = true;
                    ++step_rows;
                    step_input_tokens += w.token_count;
                    stats.computed_prefill_tokens += w.token_count;
                    req.computed_prefill_tokens += w.token_count;
                    if (req.replay_tokens_pending > 0) {
                        // E6: ExactBoundedReplay suffix step reconstructs state against bound KV.
                        req.replay_tokens_pending =
                            w.token_count >= req.replay_tokens_pending
                                ? 0U
                                : (req.replay_tokens_pending - w.token_count);
                        if (req.replay_tokens_pending == 0 &&
                            req.kv_computed_tokens >= req.prompt_len) {
                            req.phase = RequestPhase::Decoding;
                        }
                        continue;
                    }
                    const std::uint32_t target_prefill_end =
                        std::min<std::uint32_t>(req.total_tokens(), w.token_offset + w.token_count);
                    req.kv_computed_tokens =
                        std::max(req.kv_computed_tokens, target_prefill_end);
                    req.kv_scheduled_tokens =
                        std::max(req.kv_scheduled_tokens, req.kv_computed_tokens);
                    release_consumed_req_vision_pins(rep, req);
                    publish_completed_blocks(rep, req, flight.step_id);

                    if (req.kv_computed_tokens >= req.total_tokens()) {
                        req.high_priority_recovery = false;
                        if (req.prefill_done_ns == 0U) req.prefill_done_ns = now_ns;
                        if (role == ServingRole::PrefillOnly) {
                            bool hit_eos = false;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId first_tok = so_it->second->generated_tokens.front();
                                if (first_tok < 0) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back(
                                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                                    continue;
                                }
                                hit_eos = (req.generated_count() >= req.sampling.min_tokens &&
                                           so_it->second->hit_eos) ||
                                          is_eos_token(first_tok, config.model_spec, req.sampling,
                                                       req.generated_count());
                                if (req.grammar) {
                                    req.grammar->accept(first_tok);
                                    req.grammar->confirm();
                                }
                                req.pd_first_token = first_tok;
                                if (!so_it->second->token_logprobs.empty()) {
                                    req.pd_first_token_logprob = so_it->second->token_logprobs.front();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(first_tok);
                                    RequestDeltaEvent ev;
                                    ev.request_id = req.id;
                                    ev.new_tokens.push_back(first_tok);
                                    if (!so_it->second->token_logprobs.empty()) {
                                        ev.token_logprobs.push_back(so_it->second->token_logprobs.front());
                                    }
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
                                if (tok < 0) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back(
                                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                                    continue;
                                }
                                const bool hit_eos =
                                    (req.generated_count() >= req.sampling.min_tokens &&
                                     so_it->second->hit_eos) ||
                                    is_eos_token(tok, config.model_spec, req.sampling,
                                                 req.generated_count());
                                if (req.grammar) {
                                    req.grammar->accept(tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(tok);
                                    // Do NOT increment kv_computed_tokens: tok's KV is computed in Decode!
                                }
                                if (req.first_token_ns == 0U) req.first_token_ns = now_ns;
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                if (!hit_eos) {
                                    ev.new_tokens.push_back(tok);
                                    if (!so_it->second->token_logprobs.empty()) {
                                        ev.token_logprobs.push_back(so_it->second->token_logprobs.front());
                                    }
                                }
                                if (!ev.new_tokens.empty()) events.push_back(std::move(ev));

                                const bool grammar_done =
                                    req.grammar && req.grammar->observation().terminated;
                                const bool hit_ctx =
                                    config.model_spec.max_context_tokens > 0 &&
                                    req.total_tokens() >= config.model_spec.max_context_tokens;
                                if (hit_eos || grammar_done) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                                } else if ((req.max_output_tokens > 0U &&
                                            req.generated_count() >= req.max_output_tokens) ||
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
                if (req.pending_constraint_dead_end) {
                    req.pending_constraint_dead_end = false;
                    domain_batch_invalidated        = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, "ConstraintDeadEnd"});
                    continue;
                }
                if (so_it == out_map.end()) continue;
                const auto& so = *so_it->second;
                if (so.generated_tokens.empty()) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, "EmptySamplingSupport"});
                    continue;
                }

                stats.decode_rounds += 1;
                ++req.decode_rounds;
                ++step_rows;
                const std::uint32_t eff_w =
                    (cmd_ptr->mode == model::StepMode::SpeculativeVerify) ? cmd_ptr->verify_width : 1U;
                step_input_tokens += eff_w;
                const bool had_uncomputed_tail = (req.total_tokens() > req.kv_computed_tokens);
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    step_any_spec_verify = true;
                    stats.speculative_drafts_proposed += so.proposed_drafts;
                    stats.speculative_drafts_accepted += so.accepted_drafts;
                    ++req.speculative_rounds;
                    req.drafted_tokens += so.proposed_drafts;
                    req.accepted_tokens += so.accepted_drafts;
                    step_drafted_tokens += so.proposed_drafts;
                    step_accepted_tokens += so.accepted_drafts;
                    req.spec_state.observe(so.proposed_drafts, so.accepted_drafts,
                                           config.scheduler.speculative);
                } else {
                    if (cmd_ptr->mode == model::StepMode::SpeculativeVerify) {
                        step_any_spec_verify = true;
                    } else {
                        step_any_decode = true;
                    }
                    if (config.scheduler.speculative.enabled) { ++req.fallback_steps; }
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
                req.kv_scheduled_tokens = req.kv_computed_tokens;

                SmallVector<TokenId, 8> committed_tokens;
                std::vector<model::TokenLogprob> committed_logprobs;
                if (!so.token_logprobs.empty()) {
                    committed_logprobs.reserve(so.token_logprobs.size());
                }
                bool hit_eos = false;
                bool hit_len = false;

                bool hit_empty_support = false;
                for (std::size_t ti = 0; ti < so.generated_tokens.size(); ++ti) {
                    const TokenId tok = so.generated_tokens[ti];
                    if (tok < 0) {
                        hit_empty_support = true;
                        break;
                    }
                    const bool tok_is_eos = is_eos_token(tok, config.model_spec, req.sampling,
                                                         req.generated_count());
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
                    if (ti < so.token_logprobs.size()) {
                        committed_logprobs.push_back(so.token_logprobs[ti]);
                    }

                    if (req.grammar && req.grammar->observation().terminated) {
                        hit_eos = true;
                        break;
                    }
                    const bool hit_ctx =
                        config.model_spec.max_context_tokens > 0 &&
                        req.total_tokens() >= config.model_spec.max_context_tokens;
                    if ((req.max_output_tokens > 0U &&
                         req.generated_count() >= req.max_output_tokens) ||
                        hit_ctx) {
                        hit_len = true;
                        break;
                    }
                }
                if (!hit_eos && so.hit_eos && req.generated_count() >= req.sampling.min_tokens) {
                    hit_eos = true;
                }

                // Publish ONLY blocks strictly covered by kv_computed_tokens (zero off-by-one!).
                publish_completed_blocks(rep, req, flight.step_id);

                if (w.kind == model::SequenceWorkKind::SpecVerify &&
                    req.seq_id != context::kInvalidId && block_tokens > 0) {
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(safe_fence_for_replica(rep.replica_id)));
                }

                stats.committed_decode_tokens += committed_tokens.size();
                step_committed_decode += static_cast<std::uint32_t>(committed_tokens.size());
                if (!committed_tokens.empty()) {
                    if (req.first_token_ns == 0U) req.first_token_ns = now_ns;
                    RequestDeltaEvent ev;
                    ev.request_id     = req.id;
                    ev.new_tokens           = std::move(committed_tokens);
                    ev.cached_prompt_tokens = req.cached_prompt_tokens;
                    ev.token_logprobs = std::move(committed_logprobs);
                    events.push_back(std::move(ev));
                }

                if (hit_empty_support) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back(
                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                } else if (hit_eos) {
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
        // Immediately drain any held SplitHead DecisionNeeded(k+1) in the same tick!
        (void)flush_pending_head_decisions();

        // Pass 3: Execute finishes using max(completed_epoch, domain_discard_step, highest_in_flight).
        for (auto& pf : pending_finishes) {
            finish_request_by_id(pf.id, pf.reason,
                                 std::max(completed_epochs.compute_epoch, domain_discard_step),
                                 std::move(pf.error));
        }
        for (model::RequestId id : deferred_terminal_erases) {
            const auto it = requests.find(id);
            if (it == requests.end() || it->second.in_flight_count != 0) continue;
            auto& rep = replicas[it->second.local_replica_idx];
            finalize_deferred_sequence_release(rep, it->second);
            requests.erase(it);
        }

        for (auto& rep : replicas) {
            advance_all_cp_epochs(rep);
        }

        if (observer && step_rows > 0U) {
            obs::StepCommitRecord rec{};
            if (step_any_prefill && !step_any_decode && !step_any_spec_verify) {
                rec.kind = obs::StepKind::Prefill;
            } else if (step_any_spec_verify) {
                rec.kind = obs::StepKind::SpeculativeVerify;
            } else {
                rec.kind = obs::StepKind::Decode;
            }
            rec.active_rows             = step_rows;
            rec.input_tokens            = step_input_tokens;
            rec.committed_decode_tokens = step_committed_decode;
            rec.drafted_tokens          = step_drafted_tokens;
            rec.accepted_tokens         = step_accepted_tokens;
            rec.submitted_ns            = flight.submitted_ns;
            rec.committed_ns            = now_ns;
            rec.pure_decode             = !step_any_prefill && (step_any_decode || step_any_spec_verify);
            rec.preemption_occurred     = (stats.preemptions != last_observed_preemptions);
            last_observed_preemptions   = stats.preemptions;
            observer->on_step_committed(rec);
        }
    }

void EngineCore::Impl::maybe_complete_role_switch() {
        if (!pending_role.has_value()) return;
        if (!flight_window.empty()) return;
        for (const auto& rep : replicas) {
            if (!rep.active_ids.empty() || !rep.promoting_ids.empty()) return;
        }
        const ServingRole old_role = role;
        role                       = *pending_role;
        pending_role.reset();
        if (observer) observer->on_role_switched(old_role, role);
    }

bool EngineCore::Impl::prepare_and_launch_envelope(model::CollectiveEnvelope env, bool is_overlap_second,
                                     std::uint64_t now_ns) {
        std::vector<model::RequestId> dead_end_ids;
        std::vector<model::RequestId> oom_fail_ids;

        // Collect all grammar mask jobs across the entire domain to run in ONE batched call!
        struct GrammarJobRef {
            std::size_t cmd_idx  = 0;
            std::size_t work_idx = 0;
            model::RequestId req_id = 0;
        };

        // E2: Protect requests already allocated & kept for this envelope; if a later candidate
        // in cmd.work must be preempted under VRAM pressure, immediately prune it from cmd.work!
        FlatSet<model::RequestId> kept_ids;

        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                continue;
            }
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];

            for (std::size_t wi = 0; wi < cmd.work.size();) {
                const model::RequestId rid = cmd.work[wi].request_id;
                auto req_it                = requests.find(rid);
                if (req_it == requests.end() || req_it->second.seq_id == context::kInvalidId) {
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    continue;
                }
                auto& req = req_it->second;
                auto& w   = cmd.work[wi];
                w.sampling = req.sampling;
                // E1: Advance RNG sampling_position on optimistic overlap step k+1!
                const std::uint32_t eff_gen =
                    req.generated_count() + (is_overlap_second ? 1U : 0U);
                w.sampling.sampling_position = eff_gen;
                w.min_tokens_remaining =
                    (req.sampling.min_tokens > eff_gen) ? (req.sampling.min_tokens - eff_gen) : 0U;
                w.reset_penalties = req.penalties_reset_pending;
                if (w.reset_penalties && req.generated_count() != 0) {
                    w.own_generated_tokens({req.tokens.begin() + req.prompt_len, req.tokens.end()});
                }
                w.lora_id = req.lora_id;

                // E10: Reserve strictly through this step's write frontier (not full 1M prompt)!
                std::uint32_t horizon_tokens = w.token_offset + w.token_count;
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    horizon_tokens = w.token_offset + w.draft_budget + 1U;
                } else if (w.kind == model::SequenceWorkKind::Decode) {
                    horizon_tokens = w.token_offset + 1U;
                }

                const std::uint32_t needed_blocks = ceil_blocks(horizon_tokens, block_tokens);
                bool alloc_ok                     = ensure_tail_blocks(rep, req, needed_blocks);
                const model::StepId pending_reloc_fence =
                    patch_has_relocation_ops(rep.pending_patch) ? env.step_id : 0;
                while (!alloc_ok) {
                    auto victim = try_preempt_victim(rep, rid, &kept_ids, pending_reloc_fence);
                    if (!victim.has_value()) break;
                    // Prune preempted victim from the remainder of cmd.work (strictly > wi).
                    for (std::size_t j = wi + 1; j < cmd.work.size();) {
                        if (cmd.work[j].request_id == *victim) {
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(j));
                        } else {
                            ++j;
                        }
                    }
                    // Re-fetch req reference (requests map may have erased victim in DecodeOnly).
                    alloc_ok = ensure_tail_blocks(rep, requests.at(rid), needed_blocks);
                }

                auto& req_cur = requests.at(rid);
                auto& w_cur   = cmd.work[wi];
                if (!alloc_ok) {
                    if (rep.active_ids.size() <= 1 && flight_window.empty()) {
                        oom_fail_ids.push_back(rid);
                    }
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    continue;
                }

                kept_ids.insert(rid);

                // Populate input_tokens strictly based on SequenceWorkKind (zero all_tokens() copy!).
                if (w_cur.kind == model::SequenceWorkKind::Prefill) {
                    const std::uint32_t begin =
                        std::min<std::uint32_t>(w_cur.token_offset, req_cur.total_tokens());
                    std::uint32_t end =
                        std::min<std::uint32_t>(begin + w_cur.token_count, req_cur.total_tokens());

                    // Model-agnostic Stage-0 vision windowing & backpressure (when vision_window_tokens > 0).
                    const std::uint32_t win_cap = config.model_spec.vision_window_tokens;
                    if (win_cap > 0U && !req_cur.multimodal_slices.empty()) {
                        std::vector<std::size_t> newly_pinned;
                        bool backpressured = false;
                        for (std::size_t si = 0; si < req_cur.multimodal_slices.size(); ++si) {
                            const auto& sl             = req_cur.multimodal_slices[si];
                            const std::uint32_t sl_end = sl.token_position + sl.token_count;
                            if (sl_end <= begin) continue;
                            if (sl.token_position >= end) break;
                            if (req_cur.pinned_vision_slices.contains(si)) continue;

                            const Hash128 key = slice_vision_key(sl);
                            const std::uint32_t aligned = align_vision_tokens(
                                sl.token_count, config.model_spec.vision_block_tokens);
                            auto pit = rep.active_vision_pins.find(key);
                            if (pit != rep.active_vision_pins.end()) {
                                ++pit->second.refcount;
                                req_cur.pinned_vision_slices.emplace(si, key);
                                newly_pinned.push_back(si);
                            } else if (rep.active_vision_tokens + aligned <= win_cap) {
                                rep.active_vision_pins.emplace(
                                    key, ReplicaState::ActiveVisionPin{1U, aligned});
                                rep.active_vision_tokens += aligned;
                                req_cur.pinned_vision_slices.emplace(si, key);
                                newly_pinned.push_back(si);
                            } else if (sl.token_position > begin) {
                                // Window truncation: run [begin, sl.token_position) now and stream next unit later.
                                end              = sl.token_position;
                                w_cur.token_count = end - begin;
                                w_cur.sample     = false;
                                break;
                            } else {
                                // First unit at `begin` does not fit yet: rollback and defer this request.
                                for (std::size_t r_si : newly_pinned) {
                                    release_req_vision_slice(rep, req_cur, r_si, /*emit_release=*/false);
                                }
                                backpressured = true;
                                break;
                            }
                        }
                        if (backpressured) {
                            if (rep.active_ids.size() <= 1 && flight_window.empty() &&
                                rep.active_vision_tokens == 0U) {
                                oom_fail_ids.push_back(rid);
                            }
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                            continue;
                        }
                    }

                    w_cur.input_tokens.assign(req_cur.tokens.begin() + begin,
                                              req_cur.tokens.begin() + end);
                    w_cur.multimodal_slices.clear();
                    for (const auto& sl : req_cur.multimodal_slices) {
                        const std::uint32_t sl_end = sl.token_position + sl.token_count;
                        if (sl_end > begin && sl.token_position < end) {
                            w_cur.multimodal_slices.push_back(sl);
                        }
                    }
                    w_cur.use_gpu_prev_token = false;
                } else if (is_overlap_second && req_cur.in_flight_count > 0U) {
                    // Overlap Depth=1 step k+1 consumes step k's GPU-resident sampled token!
                    w_cur.input_tokens.clear();
                    w_cur.use_gpu_prev_token = true;
                } else {
                    w_cur.use_gpu_prev_token = false;
                    if (!req_cur.tokens.empty()) w_cur.input_tokens = {req_cur.tokens.back()};
                }
                w_cur.mrope = req_cur.mrope;
                if (config.model_spec.needs_ple_tokens) {
                    const auto tok_or_neg1 = [&](std::int64_t idx) -> TokenId {
                        return (idx >= 0 && static_cast<std::size_t>(idx) < req_cur.tokens.size())
                                   ? req_cur.tokens[static_cast<std::size_t>(idx)]
                                   : TokenId{-1};
                    };
                    const auto pos      = static_cast<std::int64_t>(w_cur.token_offset);
                    w_cur.ple_token_ids = {tok_or_neg1(pos - 2), tok_or_neg1(pos - 1)};
                }

                ++wi;
            }

            if (cmd.work.empty()) { cmd.mode = model::StepMode::ZeroSource; }
        }

        // Bind microbatch_id 1-to-1 to active flight_slot so PP P+2 slots never alias across ticks.
        for (auto& cmd : env.replica_commands) {
            cmd.microbatch_id = cmd.flight_slot;
        }

        // Batch-fill XGrammar bitmasks for non-split Decode AND Prefill final chunks (when sample == true).
        // Optimistic Overlap k+1 Decode sets split_head_decision=true (masks computed in HeadSampling
        // after step k commits); SpecVerify masks are computed asynchronously via DraftProposal.
        std::vector<GrammarJobRef> gjobs;
        std::vector<text::GrammarBatchItem> gitems;
        bool any_split_head = false;
        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                cmd.split_head_decision = false;
                continue;
            }
            bool any_decode_grammar = false;
            bool all_decode_work    = (cmd.mode == model::StepMode::Decode && !cmd.work.empty());
            for (const auto& w : cmd.work) {
                if (w.kind != model::SequenceWorkKind::Decode) { all_decode_work = false; }
                const auto& req = requests.at(w.request_id);
                if (req.grammar != nullptr) { any_decode_grammar = true; }
            }
            cmd.split_head_decision =
                (is_overlap_second && all_decode_work && any_decode_grammar &&
                 config.enable_decode_overlap);
            if (cmd.split_head_decision) { any_split_head = true; }

            for (std::size_t wi = 0; wi < cmd.work.size(); ++wi) {
                auto& w   = cmd.work[wi];
                auto& req = requests.at(w.request_id);
                if (cmd.split_head_decision || cmd.mode == model::StepMode::SpeculativeVerify) {
                    w.has_grammar_mask = (req.grammar != nullptr);
                    w.grammar_mask.clear();
                    continue;
                }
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

        // Under coupled_vocab (VTP > 1), every non-Idle peer (including ZeroSource and non-grammar
        // Decode replicas) must synchronize SplitHead pause / abort_discard so VTP sample_step
        // collectives never mismatch when optimistic step k+1 rolls back.
        if (any_split_head && config.topology.domain(config.domain_id).coupled_vocab) {
            for (auto& cmd : env.replica_commands) {
                if (cmd.mode != model::StepMode::Idle) {
                    cmd.split_head_decision = true;
                }
            }
        }

        if (!gitems.empty()) {
            const auto results = text::fill_grammar_masks_batch(gitems, grammar_pool);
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

        // If AdaptiveHybrid demoted a SpeculativeVerify command to ordinary Decode (W=1) AFTER
        // synchronous grammar masks were skipped for SpecVerify, fill those masks synchronously now!
        {
            std::vector<text::GrammarBatchItem> demoted_gitems;
            std::vector<GrammarJobRef> demoted_gjobs;
            for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
                auto& cmd = env.replica_commands[ci];
                if (cmd.mode != model::StepMode::Decode || cmd.split_head_decision) { continue; }
                for (std::size_t wi = 0; wi < cmd.work.size(); ++wi) {
                    auto& w = cmd.work[wi];
                    if (!w.has_grammar_mask || !w.grammar_mask.empty()) { continue; }
                    auto it = requests.find(w.request_id);
                    if (it == requests.end() || it->second.grammar == nullptr) {
                        w.has_grammar_mask = false;
                        continue;
                    }
                    auto& req = it->second;
                    w.grammar_mask.assign(req.grammar->mask_words(), 0U);
                    text::GrammarBatchItem item;
                    item.session = req.grammar.get();
                    item.drafts  = {};
                    item.words   = w.grammar_mask;
                    demoted_gitems.push_back(item);
                    demoted_gjobs.push_back({ci, wi, req.id});
                }
            }
            if (!demoted_gitems.empty()) {
                std::vector<model::RequestId> demoted_dead_ids;
                const auto results = text::fill_grammar_masks_batch(demoted_gitems, grammar_pool);
                for (std::size_t k = 0; k < results.size(); ++k) {
                    auto& w =
                        env.replica_commands[demoted_gjobs[k].cmd_idx].work[demoted_gjobs[k].work_idx];
                    if (results[k].dead_mask != 0) {
                        demoted_dead_ids.push_back(demoted_gjobs[k].req_id);
                        w.grammar_mask.clear();
                        w.has_grammar_mask = false;
                    } else if (results[k].active_mask != 0) {
                        w.has_grammar_mask = true;
                    } else {
                        w.grammar_mask.clear();
                        w.has_grammar_mask = false;
                    }
                }
                if (!demoted_dead_ids.empty()) {
                    for (auto& cmd : env.replica_commands) {
                        std::erase_if(cmd.work, [&](const model::SequenceStepWork& w) {
                            return std::ranges::find(demoted_dead_ids, w.request_id) !=
                                   demoted_dead_ids.end();
                        });
                        if (cmd.work.empty() && cmd.mode != model::StepMode::Idle) {
                            cmd.mode = model::StepMode::ZeroSource;
                        }
                    }
                    for (model::RequestId id : demoted_dead_ids) {
                        const auto it = requests.find(id);
                        if (it != requests.end()) {
                            const std::uint32_t rid = it->second.replica_id;
                            finish_request_by_id(id, FinishReason::Error,
                                                 safe_fence_for_replica(rid), "ConstraintDeadEnd");
                        }
                    }
                    recompute_collective_geometry(env, coupled_domain);
                }
            }
        }

        const bool any_real_work =
            std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                return c.mode != model::StepMode::ZeroSource && c.mode != model::StepMode::Idle &&
                       !c.work.empty();
            });
        const bool any_pending_reloc =
            !is_overlap_second &&
            std::ranges::any_of(replicas, [](const ReplicaState& r) {
                if (patch_has_relocation_ops(r.pending_patch)) return true;
                for (std::size_t c = 1; c < r.cp_pending_patches.size(); ++c) {
                    if (patch_has_relocation_ops(r.cp_pending_patches[c])) return true;
                }
                return false;
            });
        if (!any_real_work && !any_pending_reloc) return false;

        // Commit launch bookkeeping: increment in_flight_count and swap double slot if optimistic.
        bool any_prep_pruned  = false;
        bool launch_as_maint  = false;
        const auto step_fence = current_compute_fence(env.step_id);
        const bool spec_state_cow = is_overlap_second && has_durable_fixed_state;
        FlatSet<model::RequestId> prep_kept_ids;
        std::vector<model::RequestId> prep_oom_fail_ids;

        for (auto& cmd : env.replica_commands) {
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
            if (!rep.pending_vision_releases.empty()) {
                cmd.released_vision_keys = std::move(rep.pending_vision_releases);
                rep.pending_vision_releases.clear();
            }
            if (!rep.pending_patch.empty()) {
                cmd.context_patch = std::move(rep.pending_patch);
                rep.pending_patch.clear();
            }
            if (rep.cp_stores.size() > 1) {
                cmd.cp_context_patches.resize(rep.cp_stores.size());
                for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
                    if (!rep.cp_pending_patches[c].empty()) {
                        cmd.cp_context_patches[c] = std::move(rep.cp_pending_patches[c]);
                        rep.cp_pending_patches[c].clear();
                    }
                }
            }
            if (cmd.mode == model::StepMode::ZeroSource) {
                if (rep.cp_stores.size() > 1 && !cmd.cp_context_patches.empty()) {
                    cmd.cp_context_patches[0] = cmd.context_patch;
                }
                ++stats.zero_source_commands;
                continue;
            }

            const auto& store_schema = rep.store->schema();
            const std::uint32_t tc   = store_schema.track_count();
            for (std::size_t wi = 0; wi < cmd.work.size();) {
                const model::RequestId rid = cmd.work[wi].request_id;
                auto req_it                = requests.find(rid);
                if (req_it == requests.end()) {
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    any_prep_pruned = true;
                    continue;
                }

                if (req_it->second.seq_id != context::kInvalidId) {
                    if (store_schema.has_state_image()) {
                        const auto cap = rep.store->device_step_capacity();
                        // Defer speculative CoW when it would require waterline relocation.
                        if (is_overlap_second && spec_state_cow && !cap.state_slot_available) {
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                            any_prep_pruned = true;
                            continue;
                        }
                        // Prefer cold LRU eviction to D2D relocation.
                        if (!cap.state_slot_available && cap.evictable_bytes > 0) {
                            const std::size_t evict_target = std::max(
                                store_schema.state_image->slab_bytes * 2, context::kChunkBytes * 2);
                            (void)try_evict_cold(rep, evict_target);
                        }
                    }

                    SmallVector<std::uint32_t, 4> target_blocks(tc, 0);
                    for (std::uint32_t t = 0; t < tc; ++t) {
                        target_blocks[t] =
                            rep.store->sequence_total_blocks(req_it->second.seq_id, t);
                    }
                    const std::size_t sb_idx     = cmd.context_patch.state_bindings.size();
                    const std::size_t ops_before = cmd.context_patch.record_ops.size();
                    context::StateStepAction state_action = context::StateStepAction::Normal;
                    std::optional<PendingOverlapFreeze> candidate_freeze;
                    if (is_overlap_second && has_durable_fixed_state && block_tokens > 0 &&
                        req_it->second.phase == RequestPhase::Decoding &&
                        req_it->second.in_flight_count == 1U) {
                        const std::uint32_t step_k_end = req_it->second.kv_computed_tokens + 1U;
                        if ((step_k_end % block_tokens) == 0U) {
                            const std::uint32_t cap_blk = (step_k_end / block_tokens) - 1U;
                            const bool already_staged = std::ranges::any_of(
                                req_it->second.pending_state_freezes,
                                [cap_blk](const PendingOverlapFreeze& f) {
                                    return f.target_block == cap_blk;
                                });
                            if (!already_staged) {
                                if (const auto dec =
                                        should_capture_decode_block(rep, req_it->second, cap_blk)) {
                                    state_action     = context::StateStepAction::CowFreezeSource;
                                    candidate_freeze = PendingOverlapFreeze{
                                        env.step_id, cap_blk, dec->first, dec->second};
                                }
                            }
                        }
                    } else if (!is_overlap_second && has_durable_fixed_state && block_tokens > 0 &&
                               cmd.work[wi].kind == model::SequenceWorkKind::Prefill &&
                               req_it->second.replay_tokens_pending == 0 &&
                               req_it->second.in_flight_count > 0 &&
                               cmd.work[wi].token_offset > 0 &&
                               (cmd.work[wi].token_offset % block_tokens) == 0U) {
                        if (const auto tier = planned_capture_tier_at_token(
                                req_it->second, cmd.work[wi].token_offset)) {
                            const std::uint32_t cap_blk =
                                (cmd.work[wi].token_offset / block_tokens) - 1U;
                            const bool already_staged = std::ranges::any_of(
                                req_it->second.pending_state_freezes,
                                [cap_blk](const PendingOverlapFreeze& f) {
                                    return f.target_block == cap_blk;
                                });
                            if (!already_staged) {
                                // Mandatory SharedAnchor: if HBM cannot allocate a freeze slot,
                                // defer this lookahead chunk so the prior chunk retires at exact
                                // frontier instead of dropping the anchor or failing OOM.
                                if (*tier == context::CheckpointTier::SharedAnchor &&
                                    store_schema.has_state_image() &&
                                    !rep.store->device_step_capacity().state_slot_available) {
                                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                                    any_prep_pruned = true;
                                    continue;
                                }
                                state_action     = context::StateStepAction::CowFreezeSource;
                                candidate_freeze = PendingOverlapFreeze{
                                    env.step_id, cap_blk, *tier, false};
                            }
                        }
                    }

                    bool froze_src = false;
                    bool ok = rep.store->prepare_step(
                        req_it->second.seq_id,
                        std::span<const std::uint32_t>(target_blocks.data(), target_blocks.size()),
                        state_action, cmd.context_patch, step_fence, env.step_id, spec_state_cow,
                        &froze_src);
                    if (!ok) {
                        (void)try_evict_cold(rep, context::kChunkBytes * 4);
                        ok = rep.store->prepare_step(
                            req_it->second.seq_id,
                            std::span<const std::uint32_t>(target_blocks.data(),
                                                           target_blocks.size()),
                            state_action, cmd.context_patch, step_fence, env.step_id,
                            spec_state_cow, &froze_src);
                    }

                    // If prepare_step still failed (e.g. StateImage CoW exhausted Arena chunks)
                    // and no pending RelocatePage is actively compacting the waterline for this
                    // step, preempt a non-in-flight victim so the replica never livelocks!
                    const bool has_reloc_pending =
                        (cmd.context_patch.record_ops.size() > ops_before) ||
                        patch_has_relocation_ops(cmd.context_patch);
                    if (!ok && !is_overlap_second && !has_reloc_pending) {
                        while (!ok) {
                            auto victim = try_preempt_victim(rep, rid, &prep_kept_ids);
                            if (!victim.has_value()) break;
                            any_prep_pruned = true;
                            for (std::size_t j = wi + 1; j < cmd.work.size();) {
                                if (cmd.work[j].request_id == *victim) {
                                    cmd.work.erase(cmd.work.begin() +
                                                   static_cast<std::ptrdiff_t>(j));
                                } else {
                                    ++j;
                                }
                            }
                            auto& req_cur = requests.at(rid);
                            for (std::uint32_t t = 0; t < tc; ++t) {
                                target_blocks[t] =
                                    rep.store->sequence_total_blocks(req_cur.seq_id, t);
                            }
                            const std::size_t ops_pre_retry = cmd.context_patch.record_ops.size();
                            ok = rep.store->prepare_step(
                                req_cur.seq_id,
                                std::span<const std::uint32_t>(target_blocks.data(),
                                                               target_blocks.size()),
                                context::StateStepAction::Normal, cmd.context_patch, step_fence,
                                env.step_id, spec_state_cow);
                            if (!ok && cmd.context_patch.record_ops.size() > ops_pre_retry) {
                                // Freeing the victim unlocked waterline RelocatePage compaction;
                                // execute that relocation step before preempting any more victims.
                                break;
                            }
                        }
                    }

                    if (!ok) {
                        if (!is_overlap_second && rep.active_ids.size() <= 1 &&
                            flight_window.empty() && !patch_has_gpu_ops(cmd.context_patch) &&
                            rep.store->device_step_capacity().retiring_bytes == 0) {
                            prep_oom_fail_ids.push_back(rid);
                        }
                        // E3: Never launch work whose state binding failed!
                        cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                        any_prep_pruned = true;
                        continue;
                    }

                    auto& req_ok = requests.at(rid);
                    auto& w_ok   = cmd.work[wi];
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req_ok.cp_seq_ids.size(); ++c) {
                        if (req_ok.cp_seq_ids[c - 1] != context::kInvalidId &&
                            c < cmd.cp_context_patches.size()) {
                            (void)rep.cp_stores[c]->prepare_step(
                                req_ok.cp_seq_ids[c - 1],
                                std::span<const std::uint32_t>(target_blocks.data(),
                                                               target_blocks.size()),
                                context::StateStepAction::Normal, cmd.cp_context_patches[c],
                                step_fence, env.step_id, spec_state_cow);
                        }
                    }
                    w_ok.table_row = rep.store->table_row(req_ok.seq_id);
                    if (froze_src && candidate_freeze.has_value()) {
                        req_ok.pending_state_freezes.push_back(*candidate_freeze);
                    }
                    if (cmd.context_patch.state_bindings.size() > sb_idx) {
                        const auto& sb        = cmd.context_patch.state_bindings.back();
                        w_ok.src_state_offset = sb.src_byte_offset;
                        w_ok.dst_state_offset = sb.dst_byte_offset;
                        w_ok.zero_init_state  = sb.zero_init_src;
                    }
                    if (has_durable_fixed_state && block_tokens > 0 &&
                        w_ok.kind == model::SequenceWorkKind::SpecVerify &&
                        w_ok.draft_budget > 0 && !req_ok.pending_spec_capture.has_value() &&
                        w_ok.src_state_offset != context::kInvalidByteOffset) {
                        const std::uint32_t base_tok   = w_ok.token_offset;
                        const std::uint32_t step_width = w_ok.draft_budget + 1U;
                        const std::uint32_t next_blk   = base_tok / block_tokens;
                        const std::uint32_t cap_tok    = (next_blk + 1U) * block_tokens;
                        if (cap_tok > base_tok && cap_tok < base_tok + step_width) {
                            if (const auto dec = should_capture_decode_block(rep, req_ok, next_blk)) {
                                if (const auto ckpt_off = rep.store->allocate_spec_checkpoint_slot(
                                        req_ok.seq_id, env.step_id, cmd.context_patch,
                                        step_fence)) {
                                    cmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
                                        .work_index         = static_cast<std::uint32_t>(wi),
                                        .cap_cols           = cap_tok - base_tok,
                                        .src_state_offset   = w_ok.src_state_offset,
                                        .live_state_offset  = w_ok.dst_state_offset,
                                        .dst_state_offset   = *ckpt_off,
                                        .target_block_index = next_blk,
                                        .tier               = dec->first,
                                    });
                                    req_ok.pending_spec_capture = PendingSpecCapture{
                                        env.step_id, next_blk, cap_tok, dec->first, dec->second};
                                }
                            }
                        }
                    }
                    prep_kept_ids.insert(rid);
                    req_ok.penalties_reset_pending = false;
                    ++req_ok.in_flight_count;
                    if (req_ok.first_scheduled_ns == 0U) req_ok.first_scheduled_ns = now_ns;
                    if (w_ok.kind == model::SequenceWorkKind::Prefill &&
                        req_ok.replay_tokens_pending == 0) {
                        req_ok.kv_scheduled_tokens = std::max(
                            req_ok.kv_scheduled_tokens, w_ok.token_offset + w_ok.token_count);
                    }
                    ++wi;
                } else {
                    prep_kept_ids.insert(rid);
                    req_it->second.penalties_reset_pending = false;
                    ++req_it->second.in_flight_count;
                    if (req_it->second.first_scheduled_ns == 0U) {
                        req_it->second.first_scheduled_ns = now_ns;
                    }
                    const auto& w_no_seq = cmd.work[wi];
                    if (w_no_seq.kind == model::SequenceWorkKind::Prefill &&
                        req_it->second.replay_tokens_pending == 0) {
                        req_it->second.kv_scheduled_tokens =
                            std::max(req_it->second.kv_scheduled_tokens,
                                     w_no_seq.token_offset + w_no_seq.token_count);
                    }
                    ++wi;
                }
            }
            if (rep.cp_stores.size() > 1 && !cmd.cp_context_patches.empty()) {
                cmd.cp_context_patches[0] = cmd.context_patch;
            }
            if (cmd.work.empty()) {
                cmd.mode = model::StepMode::ZeroSource;
                ++stats.zero_source_commands;
            }
        }

        for (model::RequestId id : prep_oom_fail_ids) {
            const auto it = requests.find(id);
            if (it != requests.end()) {
                const std::uint32_t rid = it->second.replica_id;
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                     "Request exceeds available KV/State cache capacity");
            }
        }

        if (any_prep_pruned || !any_real_work) {
            recompute_collective_geometry(env, coupled_domain);
            const bool still_work =
                std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                    return c.mode != model::StepMode::ZeroSource &&
                           c.mode != model::StepMode::Idle && !c.work.empty();
                });
            if (!still_work) {
                if (!is_overlap_second && envelope_has_maintenance_ops(env)) {
                    // Submit as a ZeroSource maintenance envelope so RelocatePage D2D copies
                    // execute on GPU and advance compute_epoch to reclaim retracted slabs!
                    launch_as_maint = true;
                } else {
                    // Save any committed relocation maintenance ops back to pending_patch!
                    for (auto& cmd : env.replica_commands) {
                        if (!cmd.context_patch.empty()) {
                            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
                            auto& dst = rep.pending_patch;
                            dst.device_page_writes.insert(
                                dst.device_page_writes.end(),
                                cmd.context_patch.device_page_writes.begin(),
                                cmd.context_patch.device_page_writes.end());
                            dst.host_page_writes.insert(dst.host_page_writes.end(),
                                                        cmd.context_patch.host_page_writes.begin(),
                                                        cmd.context_patch.host_page_writes.end());
                            dst.record_ops.insert(dst.record_ops.end(),
                                                  cmd.context_patch.record_ops.begin(),
                                                  cmd.context_patch.record_ops.end());
                        }
                    }
                    return false;
                }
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

        const std::uint32_t pending_dec_cnt =
            launch_as_maint ? 0U : count_envelope_pending_decisions(env);
        if (observer) observer->on_step_submitted(env);
        backend.submit_envelope(env);
        flight_window.register_submit(std::move(env), now_ns,
                                      launch_as_maint ? false : is_overlap_second,
                                      launch_as_maint ? SpeculativeStage::Idle : spec_stage,
                                      pending_dec_cnt);
        return true;
    }

[[nodiscard]] std::uint32_t EngineCore::Impl::count_envelope_pending_decisions(
        const model::CollectiveEnvelope& env) const noexcept {
        std::uint32_t count = 0U;
        for (const auto& cmd : env.replica_commands) {
            if (cmd.mode == model::StepMode::Idle) { continue; }
            if (cmd.split_head_decision) {
                ++count;
                continue;
            }
            if (cmd.mode == model::StepMode::ZeroSource || cmd.work.empty()) {
                continue;
            }
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                for (const auto& w : cmd.work) {
                    const auto it = requests.find(w.request_id);
                    if (w.has_grammar_mask || (it != requests.end() && it->second.grammar != nullptr)) {
                        ++count;
                        break;
                    }
                }
            }
        }
        return count;
    }

[[nodiscard]] bool EngineCore::Impl::envelope_will_pause_for_decision(
        const model::CollectiveEnvelope& env) const noexcept {
        return count_envelope_pending_decisions(env) > 0U;
    }

bool EngineCore::Impl::try_submit_next_step(std::uint64_t now_ns, bool* out_pure_prefill) {
        if (out_pure_prefill) *out_pure_prefill = false;
        if (paused || !flight_window.has_free_slot()) return false;
        // P0-3: Never overlap a new flight while an in-flight step holds shared GPU scratch/meta
        // awaiting on_decision_batch (prevents PP>1 micro-batch clobbering under 4-stage grammar).
        if (flight_window.has_pending_decision()) return false;

        const bool is_overlap_second = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                       (flight_window.in_flight_count() == 1);

        SmallVector<std::uint8_t, 8> rep_waiting_prefill(replicas.size(), 0U);
        bool any_waiting_prefill       = false;
        bool any_waiting_decode_joiner = false;
        for (std::size_t ri = 0; ri < replicas.size(); ++ri) {
            for (model::RequestId id : replicas[ri].active_ids) {
                const auto& r = requests.at(id);
                if (r.cancel_requested) continue;
                if (r.phase == RequestPhase::Prefilling &&
                    (r.kv_scheduled_tokens < r.total_tokens() || r.replay_tokens_pending > 0)) {
                    rep_waiting_prefill[ri] = 1U;
                    any_waiting_prefill     = true;
                } else if (r.phase == RequestPhase::Decoding && r.in_flight_count == 0) {
                    any_waiting_decode_joiner = true;
                }
            }
        }

        if (is_overlap_second) {
            // Drain flight k cleanly (1 step) whenever a newly ready Decode sequence is waiting
            // to join the batch, OR waiting Prefill reached max_prefill_wait_steps fairness budget.
            // Without this gate, OverlapDepth1 pins in_flight_count>=1 continuously and starves
            // waiting Prefill/new-Decode sequences until the existing Decode batch drains completely!
            if (any_waiting_decode_joiner) return false;
            if (any_waiting_prefill &&
                domain_planner.prefill_wait_steps() >= config.scheduler.max_prefill_wait_steps) {
                return false;
            }
            const auto& first = flight_window.active_flights().front();
            if (first.discard_on_complete) return false;
            for (const auto& cmd : first.envelope.replica_commands) {
                if (cmd.mode != model::StepMode::Decode &&
                    cmd.mode != model::StepMode::ZeroSource) {
                    return false;
                }
                for (const auto& w : cmd.work) {
                    if (w.kind != model::SequenceWorkKind::Decode) return false;
                    // P-02 rollback safety: skip optimistic k+1 when token-count penalties are active
                    // so discarding k+1 cannot double-count surviving rows' token_counts_dev.
                    if (w.sampling.presence_penalty != 0.0f ||
                        w.sampling.frequency_penalty != 0.0f ||
                        w.sampling.repetition_penalty != 1.0f) {
                        return false;
                    }
                }
            }
        }

        std::vector<ReplicaOffer> offers;
        offers.reserve(replicas.size());

        const bool is_pp_pipeline = (flight_window.mode() == FlightMode::PipelineMicroBatch);
        bool has_in_flight_decode = false;
        SmallVector<std::uint64_t, 8> rep_in_flight_prefill_toks(replicas.size(), 0ULL);
        if (is_pp_pipeline) {
            for (const auto& fl : flight_window.active_flights()) {
                for (const auto& cmd : fl.envelope.replica_commands) {
                    if (cmd.mode == model::StepMode::Decode ||
                        cmd.mode == model::StepMode::SpeculativeVerify) {
                        if (!cmd.work.empty()) has_in_flight_decode = true;
                    }
                    const auto lit = replica_id_to_local.find(cmd.replica_id);
                    if (lit == replica_id_to_local.end()) continue;
                    for (const auto& w : cmd.work) {
                        if (w.kind == model::SequenceWorkKind::Prefill) {
                            rep_in_flight_prefill_toks[lit->second] += w.token_count;
                        }
                    }
                }
            }
        }
        bool has_active_decoding = false;
        if (is_pp_pipeline && has_in_flight_decode) {
            for (const auto& rep : replicas) {
                for (model::RequestId id : rep.active_ids) {
                    const auto& r = requests.at(id);
                    if (!r.cancel_requested && r.phase == RequestPhase::Decoding) {
                        has_active_decoding = true;
                        break;
                    }
                }
                if (has_active_decoding) break;
            }
        }
        // PP Prefill depth cap = P + 1 (P active stages + 1 Stage-0 lookahead, leaving 1 slot
        // in P+2 for async turnover). Also preserve max_prefill_wait_steps fairness when a
        // Decode wave is already in flight on Unified role.
        const bool pp_prefill_allowed =
            !is_pp_pipeline ||
            ((flight_window.in_flight_count() < pp_size + 1U) &&
             !(has_in_flight_decode && has_active_decoding &&
               domain_planner.prefill_wait_steps() < config.scheduler.max_prefill_wait_steps));

        const std::uint32_t free_slots = flight_window.free_slots();
        for (std::size_t ri = 0; ri < replicas.size(); ++ri) {
            auto& rep = replicas[ri];
            std::vector<SchedulableSeq> candidates;
            candidates.reserve(rep.active_ids.size());

            for (model::RequestId id : rep.active_ids) {
                const auto& req = requests.at(id);
                if (req.cancel_requested) continue;
                const bool is_prefill_phase = (req.phase == RequestPhase::Prefilling);
                const bool has_unscheduled_prefill =
                    is_prefill_phase && (req.kv_scheduled_tokens < req.total_tokens());
                if (is_overlap_second) {
                    if (req.in_flight_count != 1 || is_prefill_phase) continue;
                } else if (is_pp_pipeline && has_unscheduled_prefill &&
                           req.replay_tokens_pending == 0) {
                    if (req.in_flight_count >= pp_size + 1U) continue;
                } else {
                    // Decode, ExactBoundedReplay, or a Prefill whose final chunk is in flight.
                    if (req.in_flight_count > 0) continue;
                }

                SchedulableSeq s;
                s.request_id    = req.id;
                s.seq_id        = req.seq_id;
                s.arrival_ns    = req.arrival_ns;
                s.replay_tokens = req.replay_tokens_pending;
                if (has_unscheduled_prefill || req.replay_tokens_pending > 0) {
                    const std::uint32_t frontier =
                        (req.replay_tokens_pending > 0) ? req.kv_computed_tokens
                                                        : req.kv_scheduled_tokens;
                    s.is_decode_ready    = false;
                    s.computed_tokens    = frontier;
                    s.total_tokens       = req.total_tokens();
                    s.next_capture_token = next_prefill_capture_token(req, frontier);
                } else {
                    // E1: computed_tokens is the TRUE 0-based KV write offset for the next token!
                    s.is_decode_ready    = true;
                    s.computed_tokens    = req.kv_computed_tokens + (is_overlap_second ? 1U : 0U);
                    s.total_tokens       = req.total_tokens();
                    s.next_capture_token = 0U;
                }
                s.max_output_tokens      = req.max_output_tokens;
                s.generated_tokens       = req.generated_count();
                s.table_row              = req.table_row;
                s.has_grammar            = (req.grammar != nullptr);
                s.draft_budget           = req.spec_state.current_budget;
                s.high_priority_recovery = req.high_priority_recovery;
                candidates.push_back(s);
            }

            auto offer = scheduler.build_offer(
                rep.replica_id, free_slots, role, is_overlap_second || !pp_prefill_allowed,
                config.enable_decode_overlap, candidates, config.model_spec, now_ns, pp_size,
                block_tokens, rep_in_flight_prefill_toks[ri]);
            offer.has_waiting_prefill = (rep_waiting_prefill[ri] != 0U);
            offers.push_back(std::move(offer));
        }

        const model::StepId base_step_id = next_step_id;
        const std::uint32_t first_slot   = flight_window.allocate_slot();
        auto env_opt =
            domain_planner.plan_step(base_step_id, first_slot, offers, config.model_spec,
                                     config.scheduler, eplb_epoch, weight_epoch, coupled_domain);
        if (!env_opt.has_value()) {
            if (!is_overlap_second && flight_window.empty()) {
                const bool need_maint_flush =
                    std::ranges::any_of(replicas, [](const ReplicaState& r) {
                        if (patch_has_relocation_ops(r.pending_patch)) return true;
                        for (std::size_t c = 1; c < r.cp_pending_patches.size(); ++c) {
                            if (patch_has_relocation_ops(r.cp_pending_patches[c])) return true;
                        }
                        return false;
                    });
                if (need_maint_flush) {
                    model::CollectiveEnvelope maint_env;
                    maint_env.step_id      = base_step_id;
                    maint_env.flight_slot  = first_slot;
                    maint_env.replica_commands.reserve(replicas.size());
                    for (const auto& r : replicas) {
                        model::StepCommand cmd;
                        cmd.step_id      = base_step_id;
                        cmd.flight_slot  = first_slot;
                        cmd.replica_id   = r.replica_id;
                        cmd.mode         = model::StepMode::ZeroSource;
                        cmd.eplb_epoch   = eplb_epoch;
                        cmd.weight_epoch = weight_epoch;
                        maint_env.replica_commands.push_back(std::move(cmd));
                    }
                    return prepare_and_launch_envelope(std::move(maint_env), false, now_ns);
                }
            }
            return false;
        }

        // PipelineMicroBatch (pp_size > 1): partition one wave across at most min(pp_size,
        // free_slots()) micro-batches so every PP stage stays saturated without shredding Decode
        // batches into extra weight-read passes (leaving the +2 headroom in P+2 for inter-wave
        // overlap). Recompute aligned graph buckets & CollectiveGeometry for every slice.
        // PipelineMicroBatch Decode/SpecVerify wave splitter: Prefill steps are ALREADY sized
        // to one adaptive quantum Q per micro-batch and pipelined via EngineCore::tick().
        const bool has_splittable_decode = std::ranges::any_of(
            env_opt->replica_commands, [](const model::StepCommand& c) {
                return (c.mode == model::StepMode::Decode ||
                        c.mode == model::StepMode::SpeculativeVerify) &&
                       c.work.size() > 1;
            });
        if (is_pp_pipeline && has_splittable_decode &&
            !envelope_will_pause_for_decision(*env_opt)) {
            const std::uint32_t wave_cap =
                std::min<std::uint32_t>(pp_size, flight_window.free_slots());
            std::uint32_t max_slices = 1;
            for (const auto& cmd : env_opt->replica_commands) {
                if ((cmd.mode == model::StepMode::Decode ||
                     cmd.mode == model::StepMode::SpeculativeVerify) &&
                    cmd.work.size() > 1) {
                    const auto s = static_cast<std::uint32_t>(
                        std::min<std::size_t>(cmd.work.size(), wave_cap));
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
                        auto& cmd             = mb_env.replica_commands[ci];
                        cmd.step_id           = mb_env.step_id;
                        cmd.flight_slot       = mb_env.flight_slot;
                        cmd.microbatch_id     = mb_env.flight_slot;
                        cmd.use_graph         = false;
                        cmd.graph_bucket_rows = 0;
                        if (mb < per_cmd_slices[ci].size()) {
                            cmd.work = std::move(per_cmd_slices[ci][mb]);
                        } else {
                            cmd.work.clear();
                            if (cmd.mode != model::StepMode::Idle) {
                                cmd.mode = model::StepMode::ZeroSource;
                            }
                        }
                    }
                    recompute_collective_geometry(mb_env, coupled_domain);

                    if (!mb_env.is_hybrid_step && !config.model_spec.graph_buckets.empty()) {
                        bool graph_ok                = true;
                        std::uint32_t max_rows       = 0;
                        std::uint32_t ref_width      = 0;
                        bool any_spec                = false;
                        for (const auto& cmd : mb_env.replica_commands) {
                            if (cmd.work.empty()) continue;
                            if (cmd.mode != model::StepMode::Decode &&
                                cmd.mode != model::StepMode::SpeculativeVerify) {
                                graph_ok = false;
                                break;
                            }
                            if (cmd.mode == model::StepMode::SpeculativeVerify) any_spec = true;
                            if (ref_width == 0) {
                                ref_width = cmd.verify_width;
                            } else if (coupled_domain && cmd.verify_width != ref_width) {
                                graph_ok = false;
                                break;
                            }
                            max_rows =
                                std::max(max_rows, static_cast<std::uint32_t>(cmd.work.size()));
                        }
                        if (graph_ok && max_rows > 0) {
                            const std::uint32_t mb_bucket = StepScheduler::select_graph_bucket(
                                max_rows, config.model_spec.graph_buckets);
                            if (mb_bucket > 0 &&
                                (!coupled_domain || !any_spec ||
                                 ref_width == mb_env.replica_commands[0].collective.verify_width)) {
                                for (auto& cmd : mb_env.replica_commands) {
                                    if (!cmd.work.empty() ||
                                        (coupled_domain &&
                                         cmd.mode == model::StepMode::ZeroSource)) {
                                        cmd.use_graph         = true;
                                        cmd.graph_bucket_rows = mb_bucket;
                                    }
                                }
                                recompute_collective_geometry(mb_env, coupled_domain);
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

        bool any_prefill_cmd = false;
        bool any_decode_cmd  = false;
        for (const auto& c : env_opt->replica_commands) {
            if (c.work.empty()) continue;
            if (c.mode == model::StepMode::Prefill) any_prefill_cmd = true;
            if (c.mode == model::StepMode::Decode ||
                c.mode == model::StepMode::SpeculativeVerify) {
                any_decode_cmd = true;
            }
        }
        const bool launched =
            prepare_and_launch_envelope(std::move(*env_opt), is_overlap_second, now_ns);
        if (launched && out_pure_prefill) {
            *out_pure_prefill = (is_pp_pipeline && any_prefill_cmd && !any_decode_cmd);
        }
        return launched;
    }


EngineCore::EngineCore(EngineConfig config, model::ExecutionBackend& backend,
                       text::GrammarCompiler* grammar_compiler, StepObserver* observer,
                       TaskPool* grammar_pool)
    : impl_(std::make_unique<Impl>(std::move(config), backend, grammar_compiler, observer,
                                   grammar_pool)) {}

EngineCore::~EngineCore()                                = default;
EngineCore::EngineCore(EngineCore&&) noexcept            = default;
EngineCore& EngineCore::operator=(EngineCore&&) noexcept = default;

static void validate_token_domain(const RequestSpec& spec, std::uint32_t vocab_size) {
    const auto invalid = [vocab_size](TokenId id) {
        return id < 0 || (vocab_size && static_cast<std::uint32_t>(id) >= vocab_size);
    };
    if (std::ranges::any_of(spec.prompt_tokens, invalid) ||
        (spec.pd_first_token && invalid(*spec.pd_first_token))) {
        throw std::invalid_argument("token id outside model vocabulary");
    }
}

model::RequestId EngineCore::submit(RequestSpec spec) {
    validate_token_domain(spec, impl_->config.model_spec.vocab_size);
    if (impl_->backend_fatal) {
        throw std::runtime_error("EngineCore fatal backend error: " + impl_->fatal_error_msg);
    }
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

    const std::uint32_t local_idx = impl_->choose_replica(spec);
    auto& rep                     = impl_->replicas[local_idx];

    Impl::RequestRecord rec;
    rec.id                = id;
    rec.replica_id        = rep.replica_id;
    rec.local_replica_idx = local_idx;
    rec.namespace_id      = spec.namespace_id;
    rec.arrival_ns        = spec.arrival_ns;
    rec.prompt_len        = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    rec.tokens            = std::move(spec.prompt_tokens);
    if (!spec.multimodal_slices.empty()) {
        const std::uint32_t max_u = impl_->config.model_spec.max_vision_unit_tokens;
        const std::uint32_t win_c = impl_->config.model_spec.vision_window_tokens;
        const std::uint32_t blk_t = impl_->config.model_spec.vision_block_tokens;
        for (const auto& sl : spec.multimodal_slices) {
            if (max_u > 0U && sl.token_count > max_u) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: multimodal unit requires " +
                        std::to_string(sl.token_count) +
                        " tokens, exceeding max_vision_unit_tokens=" + std::to_string(max_u),
                    {}, RequestErrorSource::Engine);
            }
            if (win_c > 0U && align_vision_tokens(sl.token_count, blk_t) > win_c) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: multimodal unit requires " +
                        std::to_string(align_vision_tokens(sl.token_count, blk_t)) +
                        " aligned tokens, exceeding vision_window_tokens=" + std::to_string(win_c),
                    {}, RequestErrorSource::Engine);
            }
        }
    }
    rec.mm_tags                   = std::move(spec.mm_tags);
    rec.semantic_boundaries       = std::move(spec.semantic_boundaries);
    rec.rewrite_recovery_frontier = spec.rewrite_recovery_frontier;
    rec.multimodal_slices     = std::move(spec.multimodal_slices);
    rec.mrope                 = spec.mrope;
    rec.multimodal_host_guard = std::move(spec.multimodal_host_guard);
    rec.max_output_tokens = spec.max_output_tokens;
    rec.sampling          = std::move(spec.sampling);
    rec.lora_id           = spec.lora_id;
    rec.imported_from_pd   = spec.imported_from_pd;
    rec.pd_imported_tokens = spec.pd_imported_tokens;
    rec.pd_first_token     = spec.pd_first_token;
    rec.phase             = RequestPhase::Queued;
    rec.spec_state.reset(std::min(impl_->config.scheduler.speculative.max_draft_tokens,
                                  impl_->config.model_spec.max_draft_tokens));

    if (spec.grammar_session != nullptr) {
        rec.grammar = std::move(spec.grammar_session);
    } else if (spec.constraint.has_value()) {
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

model::RequestId EngineCore::adopt_imported_sequence(RequestSpec spec,
                                                     AdoptedPdSequence adopted) {
    validate_token_domain(spec, impl_->config.model_spec.vocab_size);
    if (!impl_->fatal_error_msg.empty()) {
        throw std::runtime_error("EngineCore is unhealthy: " + impl_->fatal_error_msg);
    }
    if (adopted.local_replica_idx >= impl_->replicas.size()) {
        throw std::invalid_argument("EngineCore::adopt_imported_sequence: invalid replica index");
    }
    if (adopted.seq_id == context::kInvalidId || adopted.table_row == context::kInvalidIndex) {
        throw std::invalid_argument("EngineCore::adopt_imported_sequence: invalid sequence/row");
    }

    const model::RequestId id =
        spec.request_id != 0 ? spec.request_id : impl_->next_request_id++;
    if (impl_->requests.contains(id)) {
        throw std::invalid_argument("EngineCore::adopt_imported_sequence: duplicate request_id");
    }

    auto& rep = impl_->replicas[adopted.local_replica_idx];
    Impl::RequestRecord rec;
    rec.id                        = id;
    rec.replica_id                = rep.replica_id;
    rec.local_replica_idx         = adopted.local_replica_idx;
    rec.seq_id                    = adopted.seq_id;
    rec.cp_seq_ids                = std::move(adopted.cp_seq_ids);
    rec.table_row                 = adopted.table_row;
    rec.namespace_id              = spec.namespace_id;
    rec.arrival_ns                = spec.arrival_ns;
    rec.tokens                    = std::move(spec.prompt_tokens);
    rec.prompt_len                = static_cast<std::uint32_t>(rec.tokens.size());
    rec.cached_prompt_tokens      = adopted.cached_prompt_tokens;
    rec.mm_tags                   = std::move(spec.mm_tags);
    rec.semantic_boundaries       = std::move(spec.semantic_boundaries);
    rec.rewrite_recovery_frontier = spec.rewrite_recovery_frontier;
    rec.mrope                     = spec.mrope;
    rec.max_output_tokens         = spec.max_output_tokens;
    rec.sampling                  = std::move(spec.sampling);
    rec.lora_id                   = spec.lora_id;
    rec.imported_from_pd          = true;
    rec.pd_imported_tokens        = rec.prompt_len;
    rec.pd_first_token            = spec.pd_first_token;
    rec.published_blocks          = adopted.published_blocks;
    rec.last_prefix_key           = adopted.last_prefix_key;
    rec.kv_computed_tokens        = rec.prompt_len;
    rec.kv_scheduled_tokens       = rec.prompt_len;
    rec.penalties_reset_pending   = true;
    rec.phase                     = RequestPhase::Decoding;

    if (spec.grammar_session) {
        rec.grammar = std::move(spec.grammar_session);
    } else if (spec.constraint.has_value() && impl_->grammar_compiler != nullptr) {
        rec.grammar = impl_->grammar_compiler->compile(*spec.constraint, spec.reasoning_close, spec.continuation);
    }
    if (rec.pd_first_token.has_value()) {
        rec.tokens.push_back(*rec.pd_first_token);
        if (rec.grammar) {
            rec.grammar->accept(*rec.pd_first_token);
            rec.grammar->confirm();
        }
    }

    if (impl_->config.model_spec.max_draft_tokens > 0U && adopted.has_draft_context) {
        rec.spec_state.reset(impl_->config.model_spec.max_draft_tokens);
    } else {
        rec.spec_state.reset(0U);
    }

    auto merge_patch = [](context::ContextStepPatch& dst, const context::ContextStepPatch& src) {
        dst.device_page_writes.insert(dst.device_page_writes.end(),
                                      src.device_page_writes.begin(), src.device_page_writes.end());
        dst.host_page_writes.insert(dst.host_page_writes.end(),
                                    src.host_page_writes.begin(), src.host_page_writes.end());
        dst.state_bindings.insert(dst.state_bindings.end(),
                                  src.state_bindings.begin(), src.state_bindings.end());
        dst.record_ops.insert(dst.record_ops.end(), src.record_ops.begin(), src.record_ops.end());
    };
    merge_patch(rep.pending_patch, adopted.admit_patch);
    for (std::size_t c = 1; c < rep.cp_pending_patches.size() && c < adopted.cp_admit_patches.size();
         ++c) {
        merge_patch(rep.cp_pending_patches[c], adopted.cp_admit_patches[c]);
    }

    impl_->stats.reused_prompt_tokens += adopted.cached_prompt_tokens;
    impl_->requests.emplace(id, std::move(rec));
    rep.active_ids.push_back(id);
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
        Impl::advance_all_cp_epochs(rep);
        return true;
    }

    if (impl_->flight_window.mode() == FlightMode::OverlapDepth1) {
        const auto [discard_step, count] =
            impl_->flight_window.mark_optimistic_discard_for_domain();
        (void)discard_step;
        impl_->stats.optimistic_rollbacks += count;
    }
    return true;
}

std::vector<RequestDeltaEvent> EngineCore::poll_events() {
    std::vector<RequestDeltaEvent> out;
    out.swap(impl_->events);
    return out;
}

std::vector<PendingHostTransfer> EngineCore::poll_pending_host_transfers() {
    std::vector<PendingHostTransfer> out;
    out.swap(impl_->outgoing_host_transfers);
    return out;
}

void EngineCore::on_host_transfer_completed(std::uint64_t transfer_id, bool ok,
                                            std::uint64_t elapsed_ns) {
    impl_->handle_host_transfer_completed(transfer_id, ok, elapsed_ns);
}

std::optional<RequestStatusView> EngineCore::request_status(model::RequestId id) const {
    const auto it = impl_->requests.find(id);
    if (it != impl_->requests.end()) { return impl_->make_status_view(it->second); }
    const auto hit = impl_->completed_history.find(id);
    if (hit != impl_->completed_history.end()) return hit->second;
    return std::nullopt;
}

bool EngineCore::tick(std::uint64_t now_ns) {
    impl_->last_tick_ns = now_ns;
    bool progressed     = false;

    if (impl_->poll_and_process_outcomes(now_ns)) progressed = true;

    if (const auto stall = impl_->watchdog.check(impl_->flight_window, now_ns)) {
        impl_->stats.healthy = false;
        ninfer::log::error("engine", "stall detected: oldest_step_id=" + std::to_string(stall->oldest_step_id) + " elapsed_ns=" + std::to_string(stall->elapsed_ns));
        if (impl_->observer) impl_->observer->on_stall(stall->oldest_step_id, stall->elapsed_ns);
    }
    impl_->stats.healthy = impl_->watchdog.healthy() && !impl_->backend_fatal;

    if (impl_->backend_fatal || !impl_->watchdog.healthy()) {
        return progressed;
    }

    impl_->maybe_complete_role_switch();
    impl_->admit_requests();

    const std::uint32_t max_submits =
        (impl_->flight_window.mode() == FlightMode::PipelineMicroBatch)
            ? (impl_->pp_size + 1U)
            : 1U;
    for (std::uint32_t s = 0; s < max_submits; ++s) {
        bool pure_prefill = false;
        if (!impl_->try_submit_next_step(now_ns, &pure_prefill)) break;
        progressed = true;
        if (!pure_prefill) break;
    }
    impl_->maybe_schedule_host_demotions();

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
    // E8: Apply backend refit FIRST; only publish new weight_epoch after backend succeeds!
    impl_->backend.on_refit_weights(new_weight_epoch);
    impl_->weight_epoch       = new_weight_epoch;
    impl_->stats.weight_epoch = new_weight_epoch;

    // Reset any still-active sequences back to recovery so none resume on old-epoch KV/State!
    for (auto& rep : impl_->replicas) {
        const auto active_copy = rep.active_ids;
        rep.active_ids.clear();
        for (model::RequestId id : active_copy) {
            auto it = impl_->requests.find(id);
            if (it == impl_->requests.end()) continue;
            auto& req = it->second;
            if (req.seq_id != context::kInvalidId) {
                const auto old_seq = req.seq_id;
                rep.store->release_sequence(
                    old_seq, impl_->current_compute_fence(rep.completed_epochs.compute_epoch));
                req.seq_id = context::kInvalidId;
                impl_->backend.on_release_sequence(rep.replica_id, old_seq);
            }
            req.kv_computed_tokens     = 0;
            req.kv_scheduled_tokens    = 0;
            req.published_blocks       = 0;
            req.replay_tokens_pending  = 0;
            req.high_priority_recovery = true;
            req.phase                  = RequestPhase::PreemptedRecovery;
            rep.recovery_queue.push_back(id);
        }
    }
}

void EngineCore::resume() { impl_->paused = false; }

bool EngineCore::healthy() const noexcept {
    return impl_->watchdog.healthy() && !impl_->backend_fatal;
}

std::string EngineCore::fatal_error() const {
    if (impl_->backend_fatal) return impl_->fatal_error_msg;
    if (!impl_->watchdog.healthy()) return "GPU execution stall detected";
    return {};
}

EngineStats EngineCore::stats() const noexcept {
    EngineStats s           = impl_->stats;
    s.healthy               = impl_->watchdog.healthy() && !impl_->backend_fatal;
    std::uint64_t queued_rq = 0;
    for (const auto& rep : impl_->replicas) {
        queued_rq += rep.pending_queue.size() + rep.recovery_queue.size();
    }
    s.queued_requests       = queued_rq;
    std::uint64_t queued_pt     = 0;
    std::uint64_t active_rq     = 0;
    std::uint64_t prefilling_rq = 0;
    std::uint64_t decoding_rq   = 0;
    std::uint64_t promoting_rq  = 0;
    for (const auto& [rid, r] : impl_->requests) {
        (void)rid;
        if (r.phase == RequestPhase::Completed || r.phase == RequestPhase::Cancelled ||
            r.phase == RequestPhase::Failed) {
            continue;
        }
        if (r.phase == RequestPhase::Prefilling) {
            ++active_rq;
            ++prefilling_rq;
        } else if (r.phase == RequestPhase::Decoding) {
            ++active_rq;
            ++decoding_rq;
        } else if (r.phase == RequestPhase::Promoting) {
            ++promoting_rq;
        }
        if (r.prompt_len > r.kv_computed_tokens) {
            queued_pt += (r.prompt_len - r.kv_computed_tokens);
        }
    }
    s.queued_prefill_tokens = queued_pt;
    s.active_requests       = active_rq;
    s.prefilling_requests   = prefilling_rq;
    s.decoding_requests     = decoding_rq;
    s.promoting_requests    = promoting_rq;
    return s;
}

KvPressureSummary EngineCore::kv_pressure() const {
    KvPressureSummary out{};
    bool first = true;
    for (const auto& rep : impl_->replicas) {
        const auto tiered = rep.store->capacity();
        const auto& cap   = tiered.device;
        out.total_usable_bytes += cap.usable_bytes;
        out.total_live_bytes += cap.live_bytes;
        out.total_avail_bytes += cap.avail_bytes;
        out.total_evictable_bytes += cap.evictable_bytes;
        out.total_retiring_bytes += cap.retiring_bytes;
        out.total_host_avail_bytes += tiered.host.avail_bytes;
        if (rep.store->schema().has_host_direct_tracks) {
            out.total_host_direct_avail_bytes += tiered.host.avail_bytes;
        }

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

bool EngineCore::has_in_flight() const noexcept { return !impl_->flight_window.empty(); }

std::uint32_t EngineCore::replica_count() const noexcept {
    return static_cast<std::uint32_t>(impl_->replicas.size());
}

std::uint32_t EngineCore::cp_size() const noexcept {
    return impl_->replicas.empty()
               ? 1U
               : static_cast<std::uint32_t>(impl_->replicas[0].cp_stores.size());
}

const context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx,
                                                       std::uint32_t cp_rank) const {
    return *impl_->replicas.at(local_replica_idx).cp_stores.at(cp_rank);
}

context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx,
                                                 std::uint32_t cp_rank) {
    return *impl_->replicas.at(local_replica_idx).cp_stores.at(cp_rank);
}

} // namespace ninfer::engine
