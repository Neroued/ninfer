#include "engine_internal.h"

#include <chrono>

namespace ninfer::engine {

namespace {

[[nodiscard]] std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace

void recompute_collective_geometry(model::CollectiveEnvelope& env, bool coupled_domain,
                                   bool split) noexcept {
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
    model::CollectiveGeometry geom;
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
        if (split) {
            std::uint32_t encoder = 0, decoder = 0;
            for (const auto& w : cmd.work) {
                if (w.kind != model::SequenceWorkKind::Prefill) {
                    encoder += eff_w;
                    decoder += eff_w;
                    continue;
                }
                if (!w.start_layer) encoder += w.token_count;
                const auto end = w.token_offset + w.token_count;
                if (w.start_layer || w.bridge_arena_offset == context::kInvalidByteOffset)
                    decoder += end - std::clamp(w.decoder_start_pos, w.token_offset, end);
            }
            if (encoder == local_tokens) encoder = rows;
            if (decoder == local_tokens) decoder = rows;
            geom.encoder_domain_max_tokens = std::max(geom.encoder_domain_max_tokens, encoder);
            geom.decoder_domain_max_tokens = std::max(geom.decoder_domain_max_tokens, decoder);
        }
    }

    geom.domain_max_tokens = domain_max_tokens;
    geom.verify_width      = coupled_domain ? domain_verify_width : 1U;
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
        const auto& spec  = config.model_spec;
        const bool bridge = spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge;
        const auto& image = spec.context_schema.state_image;
        hybrid_replay =
            image && image->spec.persistence == context::StatePersistence::HybridBoundedReplay;
        has_durable_fixed_state   = spec.context_schema.has_durable_state || hybrid_replay;
        std::size_t bridge_stride = 0;
        if (bridge) {
            if (!hybrid_replay || !spec.bridge_row_bytes || !config.bridge_pool_slots ||
                !spec.decoder_start_layer || !spec.tail_tokens() ||
                spec.tail_tokens() > model::TailImageMask{}.size() * 8 ||
                spec.bridge_row_bytes > (SIZE_MAX - 255) / spec.tail_tokens() ||
                (role != ServingRole::PrefillOnly &&
                 config.scheduler.max_prefill_tokens_per_step < spec.tail_tokens()))
                throw std::invalid_argument("Invalid encoder bridge dimensions or prefill budget");
            bridge_stride = (spec.bridge_row_bytes * spec.tail_tokens() + 255) & ~std::size_t{255};
            auto& bytes   = config.context_config.device_arena_bytes;
            if (bridge_stride > bytes / config.bridge_pool_slots)
                throw std::invalid_argument("Insufficient device arena for encoder bridge");
            bytes -= bridge_stride * config.bridge_pool_slots;
            bytes -= bytes % context::kChunkBytes;
            if (!bytes) throw std::invalid_argument("Empty context arena after bridge reservation");
        }
        // Host migrations have an independent transfer stream. They require
        // device retirement before publishing a newly checkpointed state image.
        if (config.scheduler.speculative.overlap_retirement &&
            !config.context_config.host_arena_bytes && has_durable_fixed_state) {
            flight_window.enable_speculative_retirement_overlap();
        }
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
            if (bridge) {
                rs.bridges.base   = config.context_config.device_arena_bytes;
                rs.bridges.stride = bridge_stride;
                rs.bridges.slots.resize(config.bridge_pool_slots);
            }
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
        if (config.enable_step_timing) {
            backend.set_step_timing_enabled(true);
        }
    }


[[nodiscard]] std::uint32_t EngineCore::Impl::choose_replica(
        const RequestSpec& spec, std::vector<context::PrefixKey>* out_prefix_keys,
        std::uint64_t* out_prefix_namespace) const {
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
        std::uint64_t prefix_namespace = 0;
        if (role != ServingRole::DecodeOnly && config.enable_prefix_cache && block_tokens > 0 &&
            prompt_len >= block_tokens && replicas[0].store != nullptr) {
            prefix_namespace =
                context::derive_prefix_namespace(spec.namespace_id, weight_epoch, spec.lora_id);
            prefix_keys = replicas[0].store->compute_prefix_keys(prefix_namespace,
                                                                 spec.prompt_tokens, spec.mm_tags);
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

            for (const auto& store : rep.cp_stores) {
                const auto& cap = store->capacity().device;
                if (cap.usable_bytes > 0U) {
                    // Non-evictable working set only (cold evictable Radix cache is reclaimable).
                    const std::size_t non_evict =
                        cap.pinned_bytes + cap.retiring_bytes + cap.quarantined_bytes;
                    kv_util[i] = std::max(kv_util[i], std::min(1.0, static_cast<double>(non_evict) /
                                                   static_cast<double>(cap.usable_bytes)));
                }
            }
            if (kv_util[i] < 0.70) { any_kv_below_70 = true; }

            std::uint64_t hit_credit = 0;
            if (!prefix_keys.empty() && rep.store != nullptr) {
                const auto matches = match_shards(
                    rep,
                    std::span(prefix_keys)
                        .first(std::min(prefix_keys.size(), (prompt_len - 1) / block_tokens)),
                    true, spec.require_exact_swa, static_cast<std::uint32_t>(prompt_len));
                const auto& m = matches.front();
                const std::uint64_t dev_hit =
                    static_cast<std::uint64_t>(m.device_only_blocks) * block_tokens;
                const std::uint64_t host_only =
                    m.matched_blocks > m.device_only_blocks
                        ? static_cast<std::uint64_t>(m.matched_blocks - m.device_only_blocks) *
                              block_tokens / 2ULL
                        : 0ULL;
                hit_credit = std::min<std::uint64_t>(prompt_len, dev_hit + host_only);
                hit_credit -= std::min<std::uint64_t>(hit_credit, m.exact_replay_tokens);
            }
            new_prefill[i] = prompt_len > hit_credit ? (prompt_len - hit_credit) : 0ULL;
        }

        if (!prefix_keys.empty()) {
            if (out_prefix_keys != nullptr) { *out_prefix_keys = std::move(prefix_keys); }
            if (out_prefix_namespace != nullptr) { *out_prefix_namespace = prefix_namespace; }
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
        view.finish_reason          = r.phase == RequestPhase::Decoding ? FinishReason::None
                                                                       : r.finish_reason;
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
        // A Drop on the independent media socket must not overtake the final PP reader.
        if (req.remote_registered) config.vision_transfer->drop(req.replica_id, req.id);
        const model::StepId fence_step =
            std::max(req.deferred_release_fence, safe_fence_for_replica(rep.replica_id));
        const auto fence = current_compute_fence(fence_step);
        const bool normal_end = (req.finish_reason == FinishReason::Eos || req.finish_reason == FinishReason::Length);
        if (normal_end) {
            capture_eos_checkpoint_if_aligned(rep, req, fence);
        } else {
            clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/false, fence);
        }
        release_sequences(rep, req, fence);
    }

void EngineCore::Impl::release_sequences(ReplicaState& rep, RequestRecord& req,
                                          context::RetirementFence fence) {
    // Each store releases its own staged captures and unresolved borrows with the sequence.
    rep.bridges.release(std::exchange(req.bridge, {}), fence.compute_epoch);
    req.pending_state_freezes.clear();
    req.pending_spec_capture.reset();
    if (req.seq_id == context::kInvalidId) return;
    for (std::size_t c = 0; c < rep.cp_stores.size(); ++c)
        rep.cp_stores[c]->release_sequence(req.sequence(c), fence);
    backend.on_release_sequence(rep.replica_id, req.seq_id);
    req.seq_id = context::kInvalidId;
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
    retiring_record.reset();
    pending_head_decisions.clear();
    // A failed rank cannot certify DMA retirement. Stop dispatch and settle waiters
    // below, retaining the store's migration pins until backend teardown.
    outgoing_host_transfers.clear();
    active_host_transfers.clear();
    for (auto& rep : replicas) {
        rep.inflight_promotions = 0;
        rep.inflight_demotions = 0;
        rep.promoting_reserved_bytes = 0;
    }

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
    out.export_lease_id = allocate_external_lease_id();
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
    mf.src_kv_cp_size         = kv_cp;
    mf.pd_handoff_mode         = config.model_spec.pd_handoff_mode;
    mf.encoder_swa_valid_floor = req.encoder_swa_valid_floor;
    mf.decoder_truncated       = req.decoder_truncated;
    mf.has_draft_context       = !req.bridge.valid() &&
                                 (config.model_spec.max_draft_tokens > 0U ||
                                  config.model_spec.seeds_draft_context);
    if (req.bridge.valid()) {
        out.bridge             = std::exchange(req.bridge, {});
        mf.bridge_tokens       = std::min(req.prompt_len, config.model_spec.tail_tokens());
        mf.bridge_arena_offset = out.bridge.arena_offset;
        mf.tail_image_mask     = req.tail_image_mask;
    }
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
                              model::StepId release_fence_step, std::string err,
                              std::optional<RequestErrorKind> error_kind) {
        const auto it = requests.find(req_id);
        if (it == requests.end()) return;
        auto& req = it->second;
        auto& rep = replicas[req.local_replica_idx];

        const model::StepId safe_fence =
            std::max(release_fence_step, safe_fence_for_replica(rep.replica_id));
        req.deferred_release_fence = std::max(req.deferred_release_fence, safe_fence);

        drop_vision(req);
        remove_active_id(rep, req.id);
        remove_promoting_id(rep, req.id);
        for (const auto& mid : req.waiting_migrations) {
            const auto wit = rep.migration_waiters.find(mid);
            if (wit != rep.migration_waiters.end()) {
                std::erase(wit->second, req.id);
                if (wit->second.empty()) rep.migration_waiters.erase(wit);
            }
        }
        req.waiting_migrations.clear();
        if (!req.admitted) leave_pending(req);
        std::erase(rep.pending_queue, req.id);
        std::erase(rep.recovery_queue, req.id);

        if (req.grammar) {
            if (req.grammar_pending) std::erase(pending_grammars, req.id);
            if (req.grammar->is_ready())
                req.grammar->discard();
            else
                req.grammar->cancel();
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
        ev.prompt_tokens        = req.prompt_len;
        ev.error_kind           = error_kind;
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
            .finished_ns             = cycle_time_ns,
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


static const char* grammar_mask_error(const text::MaskFillResult& result) noexcept {
    if (result.terminated_base) return "Grammar matcher already terminated";
    if (result.state_violated) return "Grammar state violation during mask generation";
    if ((result.dead_mask & 1U) != 0U) return "ConstraintDeadEnd";
    return nullptr;
}

void EngineCore::Impl::dispatch_decision_batch(const model::DecisionNeeded& needed) {
        const std::uint64_t dec_t0 = config.enable_step_timing ? steady_now_ns() : 0ULL;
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
                if (const auto* error = grammar_mask_error(results[k])) {
                    in.dead_end    = true;
                    in.mask_active = false;
                    in.approved_drafts.clear();
                    in.grammar_mask.clear();
                    if (const auto rit = requests.find(item_req_ids[k]); rit != requests.end()) {
                        rit->second.pending_grammar_error = error;
                    }
                    continue;
                }
                in.dead_end = false;
                // G-01: Clamp approved drafts to longest valid/reachable prefix so GPU never sees
                // an all-zero or unreachable tail column (prevents asm("trap") & trims H2D bytes).
                const std::uint32_t eff_k = std::min<std::uint32_t>(
                    results[k].valid_drafts, static_cast<std::uint32_t>(in.approved_drafts.size()));
                in.grammar_rejected_proposal = eff_k < in.approved_drafts.size();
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
        if (config.enable_step_timing) {
            const std::uint64_t dec_t1 = steady_now_ns();
            if (dec_t1 > dec_t0) {
                flight_window.add_poll_commit_ns(batch.step_id, dec_t1 - dec_t0);
            }
        }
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
        const bool timing_enabled           = config.enable_step_timing;
        std::uint64_t poll_segment_start_ns = timing_enabled ? steady_now_ns() : 0ULL;
        auto outcomes                       = backend.poll_outcomes(now_ns);
        if (outcomes.empty()) return progressed;

        for (auto& outcome : outcomes) {
            const model::StepId outcome_step_id = outcome.step_id;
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
            if (!finished_flight.has_value()) {
                if (timing_enabled) {
                    const std::uint64_t seg_now = steady_now_ns();
                    if (seg_now > poll_segment_start_ns) {
                        flight_window.add_poll_commit_ns(outcome_step_id,
                                                         seg_now - poll_segment_start_ns);
                    }
                    poll_segment_start_ns = seg_now;
                }
                continue;
            }

            ++stats.steps_completed;

            for (auto& rep : replicas) {
                advance_all_cp_epochs(rep);
            }

            if (finished_flight->discard_on_complete) {
                handle_discarded_flight(*finished_flight);
                if (timing_enabled) { poll_segment_start_ns = steady_now_ns(); }
                continue;
            }

            if (finished_flight->tokens_committed) {
                handle_committed_flight(*finished_flight, now_ns, poll_segment_start_ns);
                if (retiring_record) {
                    retiring_record->committed_ns = now_ns;
                    report_retired_step(*finished_flight, *retiring_record);
                    retiring_record.reset();
                }
            } else {
                handle_committed_flight(*finished_flight, now_ns, poll_segment_start_ns);
            }
            if (timing_enabled) { poll_segment_start_ns = steady_now_ns(); }
        }

        // Authority outputs fix the next input and accepted length. Commit
        // exactly once without advancing any compute epoch or recycling a slot.
        // A later target joins background state work even for mapping-only steps.
        if (auto* flight = flight_window.speculative_commit_candidate();
            flight && role != ServingRole::PrefillOnly &&
            std::ranges::all_of(flight->envelope.replica_commands, [](const auto& cmd) {
                return cmd.mode == model::StepMode::SpeculativeVerify ||
                       cmd.mode == model::StepMode::ZeroSource;
            }) && std::ranges::any_of(flight->envelope.replica_commands, [](const auto& cmd) {
                return cmd.mode == model::StepMode::SpeculativeVerify;
            })) {
            flight->tokens_committed = true;
            handle_committed_flight(*flight, now_ns, poll_segment_start_ns);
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
                req.pending_grammar_error = nullptr;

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
                        for (std::size_t c = 0; c < rep.cp_stores.size(); ++c)
                            rep.cp_stores[c]->release_spec_checkpoint_slot(
                                req.sequence(c), flight.step_id, disc_fence);
                        req.pending_spec_capture.reset();
                    }
                    const auto keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    for (std::size_t c = 0; c <= req.cp_seq_ids.size(); ++c) {
                        const auto seq = c == 0 ? req.seq_id : req.cp_seq_ids[c - 1];
                        if (seq == context::kInvalidId) continue;
                        (void)rep.cp_stores[c]->rollback_step(seq, disc_fence, flight.step_id);
                        (void)rep.cp_stores[c]->truncate_sequence(seq, keep_blocks, disc_fence);
                    }
                }

                // Terminal release can publish a checkpoint. Restore its committed image first.
                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) {
                        finalize_deferred_sequence_release(rep, req);
                        deferred_erase.push_back(req.id);
                    }
                    continue;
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

void EngineCore::Impl::handle_committed_flight(const InFlightStep& flight, std::uint64_t now_ns,
                                               std::uint64_t poll_segment_start_ns) {
        struct PendingFinish {
            model::RequestId id = 0;
            FinishReason reason = FinishReason::None;
            std::string error;
        };

        // A split verification runs the token pass once, then only the resource
        // pass. in_flight_count counts device references throughout both passes.
        const bool early = flight.tokens_committed && flight.pending_retirements != 0;
        const bool retiring = flight.tokens_committed && !early;

        // Pass 1: Process ALL replica outcomes across the domain BEFORE deciding whether
        // to promote or discard an optimistic step k+1 (prevents multi-DP premature promote UAF!).
        bool domain_batch_invalidated = false;
        std::vector<PendingFinish> pending_finishes;
        std::vector<model::RequestId> deferred_terminal_erases;

        obs::StepCommitRecord rec{};
        bool verify_step = false;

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

            if (!retiring) {
                scratch_out_map.clear();
                scratch_out_map.reserve(out.outputs.size());
                for (const auto& so : out.outputs) scratch_out_map[so.request_id] = &so;
            } else {
                // A rejected boundary can be staged again by the next flight.
                // The old slot remains pinned by step id until this retirement.
                for (const auto& cap : cmd_ptr->spec_capture_targets) {
                    auto& req = requests.at(cmd_ptr->work[cap.work_index].request_id);
                    if (req.pending_spec_capture && req.pending_spec_capture->step_id != flight.step_id) {
                        for (std::size_t c = 0; c < rep.cp_stores.size(); ++c)
                            rep.cp_stores[c]->release_spec_checkpoint_slot(req.sequence(c), flight.step_id);
                    }
                }
            }
            auto& out_map = scratch_out_map;

            if (!out.ok()) domain_batch_invalidated = true;

            for (const auto& w : cmd_ptr->work) {
                const auto so_it = retiring ? out_map.end() : out_map.find(w.request_id);
                // Work is accounted once, even if cancellation races the result.
                // A split device retirement only releases resources.
                if (!retiring) {
                    if (w.kind == model::SequenceWorkKind::Prefill) {
                        ++rec.prefill_rows;
                        rec.input_tokens += w.token_count;
                    } else {
                        ++rec.decode_rows;
                        const bool verify = cmd_ptr->mode == model::StepMode::SpeculativeVerify;
                        verify_step |= verify;
                        rec.input_tokens += verify ? cmd_ptr->verify_width : 1U;
                        if (w.kind == model::SequenceWorkKind::SpecVerify) {
                            ++rec.spec_rows;
                            if (so_it != out_map.end()) {
                                const auto& so = *so_it->second;
                                rec.drafted_tokens += so.proposed_drafts;
                                rec.accepted_tokens += so.accepted_drafts;
                                const auto count = std::min<std::size_t>(so.proposed_drafts,
                                                                         obs::kMaxSpecPositions);
                                for (std::size_t i = 0; i < count; ++i) {
                                    ++rec.spec_attempted_per_pos[i];
                                    rec.spec_accepted_per_pos[i] += i < so.accepted_drafts;
                                }
                            }
                        }
                    }
                }

                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (!early && req.in_flight_count > 0) --req.in_flight_count;
                if (!early && req.seq_id != context::kInvalidId) {
                    const auto fence = current_compute_fence(out.completed_epochs.compute_epoch);
                    rep.store->commit_step(req.seq_id, fence, flight.step_id);
                    for (std::size_t c = 1; c <= req.cp_seq_ids.size(); ++c) {
                        rep.cp_stores[c]->commit_step(req.cp_seq_ids[c - 1], fence, flight.step_id);
                    }
                }

                // A cancelled pipeline can still retire successful prefill chunks.
                if (w.kind == model::SequenceWorkKind::Prefill && !retiring && out.ok()) {
                    stats.computed_prefill_tokens += w.token_count;
                    req.computed_prefill_tokens += w.token_count;
                }

                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) {
                        deferred_terminal_erases.push_back(req.id);
                    }
                    continue;
                }

                auto retire_decode = [&] {
                    publish_completed_blocks(rep, req, flight.step_id);
                    // A successor may already have reserved a longer write horizon.
                    if (w.kind != model::SequenceWorkKind::SpecVerify || req.in_flight_count ||
                        req.seq_id == context::kInvalidId || !block_tokens) return;
                    const auto keep = ceil_blocks(req.total_tokens(), block_tokens);
                    const auto trim = current_compute_fence(safe_fence_for_replica(rep.replica_id));
                    for (std::size_t c = 0; c < rep.cp_stores.size(); ++c)
                        rep.cp_stores[c]->truncate_sequence(req.sequence(c), keep, trim);
                };
                if (retiring) {
                    if (req.finish_reason != FinishReason::Error &&
                        req.finish_reason != FinishReason::Cancelled) retire_decode();
                    if (!req.in_flight_count) {
                        if (req.finish_reason != FinishReason::None)
                            pending_finishes.push_back({req.id, req.finish_reason, std::move(req.error)});
                        else if (req.cancel_requested)
                            pending_finishes.push_back({req.id, FinishReason::Cancelled, {}});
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

                // Branch strictly on per-sequence SequenceWorkKind (supports MixedPacked!).
                if (w.kind == model::SequenceWorkKind::Prefill) {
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
                    publish_completed_blocks(rep, req, flight.step_id);

                    if (req.kv_computed_tokens >= req.prefill_end()) {
                        req.high_priority_recovery       = false;
                        rep.pp_prefill_completed_in_busy = true;
                        if (req.prefill_done_ns == 0U) req.prefill_done_ns = now_ns;
                        const bool exporting = role == ServingRole::PrefillOnly;
                        if (!exporting) req.phase = RequestPhase::Decoding;
                        if (req.start_layer) {
                            rep.bridges.release(std::exchange(req.bridge, {}), flight.step_id);
                            req.start_layer = 0;
                            req.spec_state.reset(
                                std::min(config.scheduler.speculative.max_draft_tokens,
                                         config.model_spec.max_draft_tokens));
                        }
                        if (req.imported_from_pd && req.pd_first_token) continue;
                        const bool sampled = so_it != out_map.end() &&
                                             !so_it->second->generated_tokens.empty();
                        bool hit_eos = false;
                        if (sampled) {
                            const auto& output = *so_it->second;
                            const TokenId tok = output.generated_tokens.front();
                            const auto* error = tok < 0 ? "EmptySamplingSupport"
                                                        : req.try_grammar_token(tok);
                            if (error) {
                                domain_batch_invalidated = true;
                                pending_finishes.push_back({req.id, FinishReason::Error, error});
                                continue;
                            }
                            if (req.grammar) req.grammar->confirm();
                            hit_eos = (req.generated_count() >= req.sampling.min_tokens &&
                                       output.hit_eos) ||
                                      is_eos_token(tok, config.model_spec, req.sampling,
                                                   req.generated_count());
                            if (exporting) {
                                req.pd_first_token = tok;
                                if (!output.token_logprobs.empty()) {
                                    req.pd_first_token_logprob = output.token_logprobs.front();
                                }
                            }
                            if (req.first_token_ns == 0U) req.first_token_ns = now_ns;
                            if (!hit_eos) {
                                // The sampled token's KV is computed by the next decode.
                                req.tokens.push_back(tok);
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                ev.prompt_tokens = req.prompt_len;
                                ev.cached_prompt_tokens = req.cached_prompt_tokens;
                                ev.new_tokens.push_back(tok);
                                if (!output.token_logprobs.empty()) {
                                    ev.token_logprobs.push_back(output.token_logprobs.front());
                                }
                                events.push_back(std::move(ev));
                            }
                        }
                        if (exporting && req.bridge.valid()) {
                            domain_batch_invalidated = true;
                            pending_finishes.push_back({req.id, FinishReason::PrefillExported, {}});
                        } else if (!sampled && w.start_layer) {
                            pending_finishes.push_back(
                                {req.id, FinishReason::Error, "Missing decoder bridge sample"});
                        } else if (!sampled && config.model_spec.max_context_tokens &&
                            req.kv_computed_tokens >= config.model_spec.max_context_tokens) {
                            domain_batch_invalidated = true;
                            pending_finishes.push_back({req.id, FinishReason::Error,
                                                        "Missing final prefill sample at context limit"});
                        } else if (hit_eos || (req.grammar && req.grammar->is_terminated())) {
                            domain_batch_invalidated = true;
                            pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                        } else if (exporting) {
                            domain_batch_invalidated = true;
                            pending_finishes.push_back({req.id, FinishReason::PrefillExported, {}});
                        } else if (sampled && req.max_output_tokens &&
                                   req.generated_count() >= req.max_output_tokens) {
                            domain_batch_invalidated = true;
                            pending_finishes.push_back({req.id, FinishReason::Length, {}});
                        }
                    }
                    continue;
                }

                // Decode or SpecVerify completion.
                if (req.pending_grammar_error) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, req.pending_grammar_error});
                    continue;
                }
                if (so_it == out_map.end()) continue;
                const auto& so = *so_it->second;
                if (so.generated_tokens.empty()) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, "EmptySamplingSupport"});
                    continue;
                }

                ++req.decode_rounds;
                const bool had_uncomputed_tail = (req.total_tokens() > req.kv_computed_tokens);
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    ++req.speculative_rounds;
                    req.drafted_tokens += so.proposed_drafts;
                    req.accepted_tokens += so.accepted_drafts;
                    if (cmd_ptr->work.size() <= kAdaptiveSpecBatchLimit) {
                        req.spec_state.observe(so.proposed_drafts, so.accepted_drafts,
                                               config.scheduler.speculative);
                    }
                } else if (config.scheduler.speculative.enabled) {
                    ++req.fallback_steps;
                    req.spec_state.observe_non_spec_step(config.scheduler.speculative);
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

                const char* sampling_error = nullptr;
                for (std::size_t ti = 0; ti < so.generated_tokens.size(); ++ti) {
                    const TokenId tok = so.generated_tokens[ti];
                    if (tok < 0) {
                        sampling_error = "EmptySamplingSupport";
                        break;
                    }
                    const bool tok_is_eos = is_eos_token(tok, config.model_spec, req.sampling,
                                                         req.generated_count());
                    sampling_error = req.try_grammar_token(tok);
                    if (sampling_error) break;
                    if (tok_is_eos) {
                        hit_eos = true;
                        break;
                    }
                    req.tokens.push_back(tok);
                    committed_tokens.push_back(tok);
                    if (ti < so.token_logprobs.size()) {
                        committed_logprobs.push_back(so.token_logprobs[ti]);
                    }

                    if (req.grammar && req.grammar->is_terminated()) {
                        hit_eos = true;
                        break;
                    }
                    if (req.max_output_tokens && req.generated_count() >= req.max_output_tokens) {
                        hit_len = true;
                        break;
                    }
                }
                if (sampling_error) {
                    // A speculative row is one transaction. Never publish a partial prefix
                    // against KV and recurrent state computed for the entire accepted run.
                    req.tokens.resize(req.tokens.size() - committed_tokens.size());
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, sampling_error});
                    continue;
                }
                if (req.grammar) req.grammar->confirm();
                if (!hit_eos && so.hit_eos && req.generated_count() >= req.sampling.min_tokens) {
                    hit_eos = true;
                }

                if (!early) retire_decode();

                stats.committed_decode_tokens += committed_tokens.size();
                rec.committed_decode_tokens += static_cast<std::uint32_t>(committed_tokens.size());
                if (!committed_tokens.empty() || !so.input_hidden_bf16.empty()) {
                    if (!committed_tokens.empty() && req.first_token_ns == 0U) {
                        req.first_token_ns = now_ns;
                    }
                    RequestDeltaEvent ev;
                    ev.request_id           = req.id;
                    ev.prompt_tokens        = req.prompt_len;
                    ev.new_tokens           = std::move(committed_tokens);
                    ev.cached_prompt_tokens = req.cached_prompt_tokens;
                    ev.token_logprobs       = std::move(committed_logprobs);
                    ev.input_hidden_bf16    = std::move(so.input_hidden_bf16);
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
        // Immediately drain any held SplitHead DecisionNeeded(k+1) in the same tick!
        (void)flush_pending_head_decisions();

        // Pass 3: Execute finishes using max(completed_epoch, domain_discard_step, highest_in_flight).
        for (auto& pf : pending_finishes) {
            if (early) {
                auto& req = requests.at(pf.id);
                req.finish_reason = pf.reason;
                req.error = std::move(pf.error);
                continue;
            }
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

        if (rec.decode_rows) {
            ++stats.decode_steps;
            stats.decode_row_rounds += rec.decode_rows;
            stats.spec_row_rounds += rec.spec_rows;
            if (config.scheduler.speculative.enabled && rec.decode_rows > rec.spec_rows)
                ++stats.spec_fallback_steps;
            stats.speculative_drafts_proposed += rec.drafted_tokens;
            stats.speculative_drafts_accepted += rec.accepted_tokens;
            for (std::size_t i = 0; i < obs::kMaxSpecPositions && rec.spec_attempted_per_pos[i];
                 ++i) {
                stats.spec_attempted_per_pos[i] += rec.spec_attempted_per_pos[i];
                stats.spec_accepted_per_pos[i] += rec.spec_accepted_per_pos[i];
            }
        }

        rec.active_rows = rec.prefill_rows + rec.decode_rows;
        if (observer && rec.active_rows) {
            if (rec.prefill_rows) {
                rec.kind = rec.decode_rows ? obs::StepKind::Mixed : obs::StepKind::Prefill;
            } else {
                rec.kind = (verify_step || rec.spec_rows) ? obs::StepKind::SpeculativeVerify
                                                          : obs::StepKind::Decode;
            }
            rec.submitted_ns            = flight.submitted_ns;
            rec.committed_ns            = now_ns;
            rec.pure_decode             = rec.prefill_rows == 0;
            rec.preemption_occurred     = (stats.preemptions != last_observed_preemptions);
            last_observed_preemptions   = stats.preemptions;
            if (config.enable_step_timing && flight.step_id >= timing_start_step) {
                const std::uint64_t commit_done_ns = steady_now_ns();
                const std::uint64_t commit_delta =
                    (commit_done_ns >= poll_segment_start_ns)
                        ? (commit_done_ns - poll_segment_start_ns)
                        : 0ULL;
                rec.timing.present          = true;
                rec.timing.poll_commit_ns   = flight.poll_commit_ns + commit_delta;
                rec.timing.schedule_prep_ns = flight.schedule_prep_ns;
            }
            // The benchmark and observers retain the original device-retired
            // boundary, including timing sent only in the retirement outcome.
            if (flight.tokens_committed) retiring_record = rec;
            else report_retired_step(flight, rec);
        }
    }

void EngineCore::Impl::report_retired_step(const InFlightStep& flight, obs::StepCommitRecord& rec) {
    if (rec.timing.present) {
        for (const auto& out : flight.collected_outcomes) {
            if (!out.timing.present) continue;
            rec.timing.control_wire_ns =
                std::max(rec.timing.control_wire_ns, out.timing.control_wire_ns);
            rec.timing.stage_launch_ns =
                std::max(rec.timing.stage_launch_ns, out.timing.stage_launch_ns);
            rec.timing.merge_gpu_activity(out.timing);
        }
    }
    observer->on_step_committed(rec);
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
                                     std::uint64_t now_ns, std::uint64_t prep_start_ns) {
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
                const auto vocab_size = config.model_spec.vocab_size;
                if (w.reset_penalties && w.sampling.repetition_penalty != 1.0F &&
                    req.prompt_len > 0 && vocab_size > 0) {
                    w.prompt_bitmap_word_begin = 0;
                    w.prompt_bitmap.assign((vocab_size + 31U) / 32U, 0U);
                    for (std::uint32_t i = 0; i < req.prompt_len; ++i) {
                        const auto tok = static_cast<std::uint32_t>(req.tokens[i]);
                        if (tok < vocab_size) w.prompt_bitmap[tok >> 5] |= 1U << (tok & 31U);
                    }
                }
                w.lora_id = req.lora_id;
                w.capture_hidden_state =
                    req.capture_hidden_states && (w.kind == model::SequenceWorkKind::Decode);

                // E10: Reserve strictly through this step's write frontier (not full 1M prompt)!
                std::uint32_t horizon_tokens = w.token_offset + w.token_count;
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    horizon_tokens = w.token_offset + w.draft_budget + 1U;
                } else if (w.kind == model::SequenceWorkKind::Decode) {
                    horizon_tokens = w.token_offset + 1U;
                }

                const std::uint32_t needed_blocks = ceil_blocks(horizon_tokens, block_tokens);
                auto tail = ensure_tail_blocks(rep, req, needed_blocks, is_overlap_second);
                const model::StepId pending_reloc_fence =
                    (patch_has_relocation_ops(rep.pending_patch) ||
                     std::ranges::any_of(rep.cp_pending_patches, patch_has_relocation_ops))
                        ? env.step_id : 0;
                while (tail == TailAllocation::Exhausted && flight_window.empty()) {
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
                    tail =
                        ensure_tail_blocks(rep, requests.at(rid), needed_blocks, is_overlap_second);
                }

                auto& req_cur = requests.at(rid);
                auto& w_cur   = cmd.work[wi];
                if (tail != TailAllocation::Ready) {
                    if (tail == TailAllocation::Exhausted && rep.active_ids.size() <= 1 &&
                        flight_window.empty()) {
                        oom_fail_ids.push_back(rid);
                    }
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    continue;
                }

                kept_ids.insert(rid);
                w_cur.start_layer             = req_cur.start_layer;
                w_cur.decoder_start_pos       = req_cur.decoder_start_pos;
                w_cur.encoder_swa_valid_floor = req_cur.encoder_swa_valid_floor;
                w_cur.decoder_swa_valid_floor = req_cur.decoder_swa_valid_floor;
                w_cur.dspark_swa_valid_floor  = req_cur.dspark_swa_valid_floor;
                w_cur.is_kv_readonly_replay   = req_cur.replay_tokens_pending != 0;
                w_cur.require_exact_swa       = req_cur.require_exact_swa;
                w_cur.tail_image_mask         = req_cur.tail_image_mask;
                w_cur.bridge_arena_offset     = req_cur.bridge.arena_offset;

                // Populate input_tokens strictly based on SequenceWorkKind (zero all_tokens() copy!).
                if (w_cur.kind == model::SequenceWorkKind::Prefill) {
                    if ((req_cur.imported_from_pd && req_cur.pd_first_token) ||
                        (role == ServingRole::PrefillOnly && req_cur.bridge.valid())) {
                        w_cur.sample = false;
                        w_cur.has_grammar_mask = false;
                    }
                    const std::uint32_t begin =
                        std::min<std::uint32_t>(w_cur.token_offset, req_cur.total_tokens());
                    const std::uint32_t end =
                        std::min<std::uint32_t>(begin + w_cur.token_count, req_cur.total_tokens());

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
                if (!req_cur.multimodal_slices.empty()) {
                    const auto& last = req_cur.multimodal_slices.back();
                    // MTP also reads offset - 1, which must be in the linear text suffix.
                    if (w_cur.token_offset > last.token_position + last.token_count)
                        w_cur.mrope.host_positions_handle = 0;
                }
                if (!w_cur.start_layer && config.model_spec.ngram_history_tokens) {
                    populate_ngram_ids(req_cur, w_cur.token_offset, 0, w_cur.ngram_history_ids);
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

        auto fill_sync_masks = [&](auto& items, const auto& jobs) {
            if (items.empty()) return false;
            std::vector<model::RequestId> dead_end_ids;
            const auto results = text::fill_grammar_masks_batch(items, grammar_pool);
            for (std::size_t k = 0; k < results.size(); ++k) {
                const auto& job = jobs[k];
                auto& w = env.replica_commands[job.cmd_idx].work[job.work_idx];
                if (const auto* error = grammar_mask_error(results[k])) {
                    requests.at(job.req_id).pending_grammar_error = error;
                    dead_end_ids.push_back(job.req_id);
                } else if (results[k].active_mask != 0) {
                    w.has_grammar_mask = true;
                } else {
                    // Free-text reasoning needs no upload.
                    w.grammar_mask.clear();
                    w.has_grammar_mask = false;
                }
            }
            if (dead_end_ids.empty()) return false;
            for (auto& cmd : env.replica_commands) {
                std::erase_if(cmd.work, [&](const auto& w) {
                    return std::ranges::find(dead_end_ids, w.request_id) != dead_end_ids.end();
                });
                if (cmd.work.empty() && cmd.mode != model::StepMode::Idle) {
                    cmd.mode = model::StepMode::ZeroSource;
                }
            }
            for (const auto id : dead_end_ids) {
                const auto& req = requests.at(id);
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(req.replica_id),
                                     req.pending_grammar_error);
            }
            return true;
        };
        fill_sync_masks(gitems, gjobs);

        for (model::RequestId id : oom_fail_ids) {
            const auto it = requests.find(id);
            if (it != requests.end()) {
                const std::uint32_t rid = it->second.replica_id;
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                     "Request exceeds available KV cache capacity");
            }
        }

        // Realign CollectiveGeometry & verify_width across ALL coupled replicas AFTER pruning!
        recompute_collective_geometry(env, coupled_domain, hybrid_replay);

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
            if (fill_sync_masks(demoted_gitems, demoted_gjobs)) {
                recompute_collective_geometry(env, coupled_domain, hybrid_replay);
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
        if (!any_real_work && !any_pending_reloc && !drain_for_import) return false;

        // Commit launch bookkeeping: increment in_flight_count and swap double slot if optimistic.
        bool any_prep_pruned  = false;
        bool launch_as_maint  = false;
        const auto step_fence = current_compute_fence(env.step_id);
        const bool spec_state_cow = is_overlap_second && has_durable_fixed_state;
        FlatSet<model::RequestId> prep_kept_ids;
        std::vector<model::RequestId> prep_oom_fail_ids;

        for (auto& cmd : env.replica_commands) {
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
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
                    SmallVector<std::uint32_t, 4> target_blocks(tc, 0);
                    for (std::uint32_t t = 0; t < tc; ++t) {
                        target_blocks[t] =
                            rep.store->sequence_total_blocks(req_it->second.seq_id, t);
                    }
                    const std::size_t sb_idx     = cmd.context_patch.state_bindings.size();
                    auto shard_patch = [&](std::size_t c) -> context::ContextStepPatch& {
                        return c ? cmd.cp_context_patches[c] : cmd.context_patch;
                    };
                    auto state_available = [&] {
                        return std::ranges::all_of(rep.cp_stores, [](const auto& store) {
                            return store->device_step_capacity().state_slot_available;
                        });
                    };
                    context::StateStepAction state_action = context::StateStepAction::Normal;
                    std::optional<PendingOverlapFreeze> candidate_freeze;
                    const bool after_verify = flight_window.has_retiring_verification();
                    if ((is_overlap_second || after_verify) && has_durable_fixed_state &&
                        block_tokens > 0 && req_it->second.phase == RequestPhase::Decoding &&
                        req_it->second.in_flight_count == 1U) {
                        const auto step_k_end = req_it->second.kv_computed_tokens +
                                                (is_overlap_second ? 1U : 0U);
                        if (step_k_end && step_k_end % block_tokens == 0U &&
                            !req_it->second.pending_spec_capture) {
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
                                    !state_available()) {
                                    rollback_growth(rep, req_it->second, &cmd);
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

                    const auto evict_fence =
                        current_compute_fence(safe_fence_for_replica(rep.replica_id));
                    if (store_schema.has_state_image()) {
                        bool defer = spec_state_cow && !state_available();
                        for (std::size_t c = 0; !defer && c < rep.cp_stores.size(); ++c) {
                            auto& store = *rep.cp_stores[c];
                            while (const auto deficit = store.step_state_reclaim_bytes(
                                       req_it->second.sequence(c), state_action, spec_state_cow)) {
                                const auto res = store.reclaim_for_allocation(
                                    context::StorageTier::Device, deficit, {}, evict_fence,
                                    /*prefer_state_slot=*/true);
                                if (res == context::ReclaimResult::PendingRetirement) {
                                    defer = true;
                                    break;
                                }
                                if (res == context::ReclaimResult::Exhausted) break;
                            }
                        }
                        if (defer) {
                            rollback_growth(rep, req_it->second, &cmd);
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                            any_prep_pruned = true;
                            continue;
                        }
                        if (candidate_freeze && !spec_state_cow && !state_available())
                            state_action = context::StateStepAction::Normal;
                    }

                    bool froze_src = false;
                    auto prepare = [&](RequestRecord& req) {
                        froze_src = candidate_freeze.has_value();
                        for (std::size_t c = 0; c < rep.cp_stores.size(); ++c) {
                            bool frozen = false;
                            if (!rep.cp_stores[c]->prepare_step(req.sequence(c), target_blocks,
                                    state_action, shard_patch(c), step_fence, env.step_id,
                                    spec_state_cow, &frozen, evict_fence)) {
                                // Only tentative state bindings are local to this row.
                                // Relocations are owned by the envelope and must still run.
                                for (std::size_t j = 0; j < c; ++j) {
                                    rep.cp_stores[j]->rollback_step(req.sequence(j), {}, env.step_id);
                                    shard_patch(j).state_bindings.pop_back();
                                }
                                return false;
                            }
                            froze_src &= frozen;
                        }
                        return true;
                    };
                    auto reloc_pending = [&] {
                        return patch_has_relocation_ops(cmd.context_patch) ||
                               std::ranges::any_of(cmd.cp_context_patches, patch_has_relocation_ops);
                    };
                    bool ok = prepare(req_it->second);
                    while (!ok && !is_overlap_second && !reloc_pending()) {
                        auto victim = try_preempt_victim(rep, rid, &prep_kept_ids);
                        if (!victim) break;
                        any_prep_pruned = true;
                        std::erase_if(cmd.work, [&](const auto& work) {
                            return work.request_id == *victim;
                        });
                        ok = prepare(requests.at(rid));
                    }
                    auto& req_ok = requests.at(rid);
                    if (!ok) {
                        rollback_growth(rep, req_ok, &cmd);
                        if (!is_overlap_second && rep.active_ids.size() <= 1 &&
                            flight_window.empty() && !reloc_pending() &&
                            std::ranges::none_of(rep.cp_stores, [](const auto& store) {
                                return store->device_step_capacity().retiring_bytes != 0;
                            })) {
                            // No launch will consume this row. Its admission may have supplied
                            // page writes before the last CP owner rejected the state binding.
                            for (std::size_t c = 0; c < rep.cp_stores.size(); ++c) {
                                const auto row = rep.cp_stores[c]->table_row(req_ok.sequence(c));
                                auto& patch = shard_patch(c);
                                auto abandoned = [row](const auto& w) { return w.table_row == row; };
                                std::erase_if(patch.device_page_writes, abandoned);
                                std::erase_if(patch.host_page_writes, abandoned);
                            }
                            prep_oom_fail_ids.push_back(rid);
                        }
                        cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                        any_prep_pruned = true;
                        continue;
                    }
                    req_ok.growth_base.clear();
                    auto& w_ok = cmd.work[wi];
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
                        w_ok.draft_budget > 0 && (!req_ok.pending_spec_capture ||
                            req_ok.kv_computed_tokens < req_ok.pending_spec_capture->cap_tokens) &&
                        w_ok.src_state_offset != context::kInvalidByteOffset) {
                        const std::uint32_t base_tok   = w_ok.token_offset;
                        const std::uint32_t step_width = w_ok.draft_budget + 1U;
                        const std::uint32_t next_blk   = base_tok / block_tokens;
                        const std::uint32_t cap_tok    = (next_blk + 1U) * block_tokens;
                        if (cap_tok > base_tok && cap_tok < base_tok + step_width) {
                            if (const auto dec = should_capture_decode_block(rep, req_ok, next_blk)) {
                                SmallVector<std::uint64_t, 4> capture_offsets;
                                for (std::size_t c = 0; c < rep.cp_stores.size(); ++c) {
                                    auto dst = rep.cp_stores[c]->allocate_spec_checkpoint_slot(
                                        req_ok.sequence(c), env.step_id, shard_patch(c), step_fence,
                                        evict_fence);
                                    if (!dst) break;
                                    capture_offsets.push_back(*dst);
                                }
                                if (capture_offsets.size() != rep.cp_stores.size()) {
                                    for (std::size_t c = 0; c < capture_offsets.size(); ++c)
                                        rep.cp_stores[c]->release_spec_checkpoint_slot(
                                            req_ok.sequence(c), env.step_id);
                                } else {
                                    // On secondary shards the capture binding follows its live
                                    // row binding. The worker resolves both before dispatch.
                                    for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
                                        auto& bindings = shard_patch(c).state_bindings;
                                        auto capture = bindings.back();
                                        capture.dst_byte_offset = capture_offsets[c];
                                        bindings.push_back(capture);
                                    }
                                    cmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
                                        .work_index         = static_cast<std::uint32_t>(wi),
                                        .cap_cols           = cap_tok - base_tok,
                                        .src_state_offset   = w_ok.src_state_offset,
                                        .live_state_offset  = w_ok.dst_state_offset,
                                        .dst_state_offset   = capture_offsets.front(),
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
            if (config.model_spec.ngram_history_tokens && cmd.work.size() == 1 &&
                !cmd.work.front().start_layer &&
                cmd.work.front().kind == model::SequenceWorkKind::Prefill) {
                auto& work = cmd.work.front();
                populate_ngram_lookahead(requests.at(work.request_id), work);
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
            recompute_collective_geometry(env, coupled_domain, hybrid_replay);
            const bool still_work =
                std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                    return c.mode != model::StepMode::ZeroSource &&
                           c.mode != model::StepMode::Idle && !c.work.empty();
                });
            if (!still_work) {
                if (!is_overlap_second && (drain_for_import || envelope_has_maintenance_ops(env))) {
                    // Submit as a ZeroSource maintenance envelope so RelocatePage D2D copies
                    // execute on GPU and advance compute_epoch to reclaim retracted slabs!
                    launch_as_maint = true;
                } else {
                    for (auto& cmd : env.replica_commands) {
                        auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
                        append_step_patch(rep.pending_patch, cmd.context_patch);
                        for (std::size_t c = 1; c < cmd.cp_context_patches.size(); ++c)
                            append_step_patch(rep.patch(c), cmd.cp_context_patches[c]);
                    }
                    return false;
                }
            }
        }

        if (env.is_hybrid_step) ++stats.hybrid_domain_steps;
        ++next_step_id;
        last_submitted_step = env.step_id;
        ++stats.steps_submitted;

        const std::uint32_t pending_dec_cnt =
            launch_as_maint ? 0U : count_envelope_pending_decisions(env);
        std::uint64_t schedule_prep_ns = 0ULL;
        if (config.enable_step_timing) {
            const std::uint64_t before_submit_ns = steady_now_ns();
            schedule_prep_ns =
                (before_submit_ns >= prep_start_ns) ? (before_submit_ns - prep_start_ns) : 0ULL;
        }
        if (observer) observer->on_step_submitted(env);
        backend.submit_envelope(env);
        flight_window.register_submit(std::move(env), now_ns,
                                      launch_as_maint ? false : is_overlap_second,
                                      pending_dec_cnt, schedule_prep_ns);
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

        const std::uint64_t prep_start_ns = config.enable_step_timing ? steady_now_ns() : 0ULL;
        const bool is_overlap_second = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                       (flight_window.in_flight_count() == 1);

        SmallVector<std::uint8_t, 8> rep_waiting_prefill(replicas.size(), 0U);
        SmallVector<std::uint32_t, 8> rep_active_prefill_seqs(replicas.size(), 0U);
        bool any_waiting_prefill       = false;
        bool any_waiting_decode_joiner = false;
        for (std::size_t ri = 0; ri < replicas.size(); ++ri) {
            for (model::RequestId id : replicas[ri].active_ids) {
                const auto& r = requests.at(id);
                if (r.cancel_requested || r.blocked_on_grammar()) continue;
                if (r.phase == RequestPhase::Prefilling) {
                    ++rep_active_prefill_seqs[ri];
                    if (r.kv_scheduled_tokens < r.prefill_end() || r.replay_tokens_pending > 0) {
                        rep_waiting_prefill[ri] = 1U;
                        any_waiting_prefill     = true;
                    }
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
                domain_planner.prefill_wait_steps() >=
                    domain_planner.effective_prefill_wait_steps(config.scheduler)) {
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
                        w.sampling.repetition_penalty != 1.0f ||
                        w.capture_hidden_state) {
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
                    if (!r.cancel_requested && r.phase == RequestPhase::Decoding && !r.grammar_pending) {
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
               domain_planner.prefill_wait_steps() <
                   domain_planner.effective_prefill_wait_steps(config.scheduler)));

        const bool continuing_verification = flight_window.has_retiring_verification();
        const std::uint32_t free_slots = flight_window.free_slots();
        for (std::size_t ri = 0; ri < replicas.size(); ++ri) {
            auto& rep = replicas[ri];
            std::vector<SchedulableSeq> candidates;
            candidates.reserve(rep.active_ids.size());

            for (model::RequestId id : rep.active_ids) {
                const auto& req = requests.at(id);
                if (req.cancel_requested || req.finish_reason != FinishReason::None ||
                    req.phase == RequestPhase::PreparingVision ||
                    req.blocked_on_grammar()) continue;
                const bool is_prefill_phase = (req.phase == RequestPhase::Prefilling);
                const bool has_unscheduled_prefill =
                    is_prefill_phase && (req.kv_scheduled_tokens < req.prefill_end());
                if (is_overlap_second) {
                    if (req.in_flight_count != 1 || is_prefill_phase) continue;
                    // The previous flight may sample the final token. It needs no KV write.
                    if (config.model_spec.max_context_tokens &&
                        req.kv_computed_tokens + 1 >= config.model_spec.max_context_tokens)
                        continue;
                } else if (is_pp_pipeline && has_unscheduled_prefill &&
                           req.replay_tokens_pending == 0) {
                    if (req.in_flight_count >= pp_size + 1U) continue;
                } else {
                    // Decode, ExactBoundedReplay, or a Prefill whose final chunk is in flight.
                    if (req.in_flight_count && !continuing_verification) continue;
                }

                SchedulableSeq s;
                s.request_id    = req.id;
                s.seq_id        = req.seq_id;
                s.arrival_ns    = req.arrival_ns;
                s.replay_tokens = req.replay_tokens_pending;
                s.indivisible_prefill = req.start_layer != 0;
                if (has_unscheduled_prefill || req.replay_tokens_pending > 0) {
                    const std::uint32_t frontier =
                        (req.replay_tokens_pending > 0) ? req.kv_computed_tokens
                                                        : req.kv_scheduled_tokens;
                    s.is_decode_ready    = false;
                    s.computed_tokens    = frontier;
                    s.total_tokens       = req.prefill_end();
                    s.next_capture_token = next_prefill_capture_token(req, frontier);
                    if (req.grammar_pending && !s.replay_tokens) {
                        // Leave the sampling token unscheduled. Earlier checkpoint
                        // boundaries and the scheduler's own chunk cap still apply.
                        const auto stop = s.total_tokens - 1;
                        s.next_capture_token = s.next_capture_token > frontier
                                                   ? std::min(s.next_capture_token, stop)
                                                   : stop;
                    }
                    s.multimodal_slices = req.multimodal_slices;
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
                s.max_draft_budget       = req.spec_state.max_budget;
                s.high_priority_recovery = req.high_priority_recovery;
                candidates.push_back(s);
            }

            if (rep_in_flight_prefill_toks[ri] == 0U && rep_active_prefill_seqs[ri] == 0U) {
                rep.pp_prefill_completed_in_busy = false;
                rep.pp_sustained_prefill         = false;
            }
            const bool pp_steady_saturated =
                (pp_size > 1U) && rep.pp_sustained_prefill &&
                (rep_active_prefill_seqs[ri] + 1U >= pp_size);
            auto offer = scheduler.build_offer(
                rep.replica_id, free_slots, role, is_overlap_second || !pp_prefill_allowed,
                config.enable_decode_overlap, candidates, config.model_spec, now_ns, pp_size,
                block_tokens, rep_in_flight_prefill_toks[ri], pp_steady_saturated);
            offer.has_waiting_prefill = (rep_waiting_prefill[ri] != 0U);
            offers.push_back(std::move(offer));
        }

        const model::StepId base_step_id = next_step_id;
        const std::uint32_t first_slot   = flight_window.allocate_slot();
        auto env_opt =
            domain_planner.plan_step(base_step_id, first_slot, offers, config.model_spec,
                                     config.scheduler, weight_epoch, coupled_domain);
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
                    return launch_maintenance(now_ns);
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
                bool any_launched              = false;
                std::uint64_t mb_prep_start_ns = prep_start_ns;
                for (std::uint32_t mb = 0; mb < max_slices && flight_window.has_free_slot(); ++mb) {
                    if (mb > 0U && config.enable_step_timing) { mb_prep_start_ns = steady_now_ns(); }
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
                    recompute_collective_geometry(mb_env, coupled_domain, hybrid_replay);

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
                                recompute_collective_geometry(mb_env, coupled_domain,
                                                              hybrid_replay);
                            }
                        }
                    }

                    if (prepare_and_launch_envelope(std::move(mb_env), false, now_ns,
                                                    mb_prep_start_ns)) {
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
        const bool launched = prepare_and_launch_envelope(std::move(*env_opt), is_overlap_second,
                                                          now_ns, prep_start_ns);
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

namespace {

void limit_output(RequestSpec& spec, std::uint32_t context) {
    if (context) {
        if (spec.prompt_tokens.size() > context)
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt exceeds max_context_tokens");
        if (!spec.prompt_tokens.empty()) {
            const auto capacity = context - static_cast<std::uint32_t>(spec.prompt_tokens.size()) + 1U;
            if (!spec.max_output_tokens || spec.max_output_tokens > capacity)
                spec.max_output_tokens = capacity;
        }
    }
    if (spec.thinking_budget && spec.max_output_tokens &&
        spec.max_output_tokens < *spec.thinking_budget +
            std::max<std::size_t>(1, spec.reasoning_close_tokens.size()))
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                           "insufficient output capacity to close reasoning", "/thinking_budget");
}

std::unique_ptr<text::GrammarSession> request_grammar(RequestSpec& spec,
                                                       text::GrammarCompiler* compiler) {
    auto session = std::move(spec.grammar_session);
    if (!session && spec.constraint && compiler)
        session = compiler->compile(*spec.constraint, spec.reasoning_close, spec.continuation);
    if (spec.thinking_budget) {
        if (session) {
            session->attach_thinking_budget(*spec.thinking_budget, spec.reasoning_close,
                                              spec.reasoning_close_tokens);
        } else if (compiler) {
            session = compiler->compile_thinking_budget(*spec.thinking_budget, spec.reasoning_close,
                                                         spec.reasoning_close_tokens);
        } else {
            throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                               "thinking_budget enforcement requires a grammar compiler on this route");
        }
    }
    if (!session && spec.constraint)
        throw std::invalid_argument("OutputConstraint requires a grammar compiler");
    return session;
}

} // namespace

void EngineCore::bind_grammar_wakeup(std::function<void()> wake) {
    impl_->grammar_wakeup = std::move(wake);
}

void EngineCore::Impl::track_grammar(RequestRecord& req) {
    if (!req.grammar) return;
    const bool ready = req.grammar->is_ready();
    if (ready && !req.grammar->has_error()) return;
    if (!ready && grammar_wakeup) req.grammar->set_ready_callback(grammar_wakeup);
    req.grammar_pending = true;
    pending_grammars.push_back(req.id);
}

void EngineCore::Impl::resolve_grammars() {
    for (std::size_t i = 0; i < pending_grammars.size();) {
        auto& req = requests.at(pending_grammars[i]);
        if (!req.grammar->is_ready()) {
            ++i;
            continue;
        }
        pending_grammars[i] = pending_grammars.back();
        pending_grammars.pop_back();
        req.grammar_pending = false;
        if (req.cancel_requested) continue;
        if (req.grammar->has_error()) {
            finish_request_by_id(req.id, FinishReason::Error, safe_fence_for_replica(req.replica_id),
                                 req.grammar->error_message());
        } else if (req.admitted && (req.imported_from_pd || req.pd_first_token)) {
            // Admission may already have bound the imported KV. Consume the P
            // token exactly once, before the first decode or recovery step.
            if (!finish_if_import_terminated(req) && !req.imported_from_pd)
                req.pd_first_token.reset();
        }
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
    const auto& cfg = impl_->config;
    if (spec.require_exact_swa &&
        (!cfg.model_spec.supports_exact_swa ||
         cfg.model_spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge))
        throw std::invalid_argument("Exact SWA unavailable");
    limit_output(spec, cfg.model_spec.max_context_tokens);
    if ((cfg.max_pending_requests && impl_->pending_count >= cfg.max_pending_requests) ||
        (cfg.max_pending_prompt_tokens &&
         spec.prompt_tokens.size() > cfg.max_pending_prompt_tokens - impl_->pending_prompt_tokens))
        throw RequestError(RequestErrorKind::Overloaded, "pending request queue full");

    const model::RequestId id = spec.request_id != 0 ? spec.request_id : impl_->next_request_id++;
    if (impl_->requests.contains(id)) {
        throw std::invalid_argument("EngineCore::submit duplicate request_id");
    }
    if (id >= impl_->next_request_id) impl_->next_request_id = id + 1;

    std::vector<context::PrefixKey> routed_prefix_keys;
    std::uint64_t routed_prefix_namespace = 0;
    const std::uint32_t local_idx =
        impl_->choose_replica(spec, &routed_prefix_keys, &routed_prefix_namespace);
    auto& rep = impl_->replicas[local_idx];

    Impl::RequestRecord rec;
    rec.require_exact_swa = spec.require_exact_swa;
    rec.id                = id;
    rec.replica_id        = rep.replica_id;
    rec.local_replica_idx = local_idx;
    rec.namespace_id      = spec.namespace_id;
    if (!routed_prefix_keys.empty()) {
        rec.prefix_keys      = std::move(routed_prefix_keys);
        rec.prefix_namespace = routed_prefix_namespace;
    }
    rec.arrival_ns        = spec.arrival_ns;
    rec.prompt_len        = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    rec.tokens            = std::move(spec.prompt_tokens);
    if (!spec.multimodal_slices.empty()) {
        const std::uint32_t max_u = impl_->config.model_spec.max_vision_unit_tokens;
        for (const auto& sl : spec.multimodal_slices) {
            if (max_u > 0U && sl.token_count > max_u) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: multimodal unit requires " +
                        std::to_string(sl.token_count) +
                        " tokens, exceeding max_vision_unit_tokens=" + std::to_string(max_u),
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
    if (rec.replica_id && !rec.multimodal_slices.empty()) {
        if (!impl_->config.vision_transfer || !spec.vision_registration)
            throw std::invalid_argument("Missing remote vision registration or transfer channel");
        rec.vision_registration = std::move(spec.vision_registration);
    }
    rec.max_output_tokens = spec.max_output_tokens;
    rec.sampling          = std::move(spec.sampling);
    rec.lora_id               = spec.lora_id;
    rec.capture_hidden_states = spec.capture_hidden_states;
    rec.imported_from_pd      = spec.imported_from_pd;
    rec.pd_imported_tokens = spec.pd_imported_tokens;
    rec.pd_first_token     = spec.pd_first_token;
    rec.phase             = RequestPhase::Queued;
    rec.spec_state.reset(std::min(impl_->config.scheduler.speculative.max_draft_tokens,
                                  impl_->config.model_spec.max_draft_tokens));

    rec.grammar = request_grammar(spec, impl_->grammar_compiler);
    impl_->track_grammar(rec);
    ++impl_->pending_count;
    impl_->pending_prompt_tokens += rec.prompt_len;
    impl_->requests.emplace(id, std::move(rec));
    rep.pending_queue.push_back(id);
    return id;
}

model::RequestId EngineCore::adopt_imported_sequence(RequestSpec spec,
                                                     AdoptedPdSequence adopted,
                                                     std::uint64_t now_ns) {
    validate_token_domain(spec, impl_->config.model_spec.vocab_size);
    limit_output(spec, impl_->config.model_spec.max_context_tokens);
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
    if (adopted.cp_seq_ids.size() + 1 != rep.cp_stores.size() ||
        std::ranges::find(adopted.cp_seq_ids, context::kInvalidId) != adopted.cp_seq_ids.end()) {
        throw std::invalid_argument("EngineCore::adopt_imported_sequence: missing CP sequence");
    }
    Impl::RequestRecord rec;
    rec.require_exact_swa         = spec.require_exact_swa;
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
    rec.capture_hidden_states     = spec.capture_hidden_states;
    rec.imported_from_pd          = true;
    rec.pd_imported_tokens        = rec.prompt_len;
    rec.pd_first_token            = spec.pd_first_token;
    rec.published_blocks          = adopted.published_blocks;
    rec.last_prefix_key           = adopted.last_prefix_key;
    rec.kv_computed_tokens        = rec.prompt_len;
    rec.kv_scheduled_tokens       = rec.prompt_len;
    rec.penalties_reset_pending   = true;
    rec.phase                     = RequestPhase::Decoding;

    rec.decoder_truncated       = adopted.decoder_truncated;
    rec.encoder_swa_valid_floor = adopted.encoder_swa_valid_floor;
    const auto& model           = impl_->config.model_spec;
    const auto window           = model.context_schema.exact_replay_tokens;
    rec.dspark_swa_valid_floor  = rec.prompt_len - std::min(rec.prompt_len, window);
    rec.decoder_swa_valid_floor = rec.dspark_swa_valid_floor;
    if (adopted.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        if (!adopted.bridge.valid() || !adopted.bridge_tokens ||
            adopted.bridge_tokens != std::min(rec.prompt_len, model.tail_tokens()) ||
            rec.require_exact_swa || rec.pd_first_token)
            throw std::invalid_argument("Invalid encoder bridge adoption");
        rec.phase                   = RequestPhase::Prefilling;
        rec.start_layer             = model.decoder_start_layer;
        rec.decoder_truncated       = true;
        rec.decoder_start_pos       = rec.prompt_len - adopted.bridge_tokens;
        rec.decoder_swa_valid_floor = rec.decoder_start_pos;
        rec.kv_computed_tokens = rec.kv_scheduled_tokens = rec.decoder_start_pos;
        rec.bridge                                       = adopted.bridge;
        rec.tail_image_mask                              = adopted.tail_image_mask;
        adopted.has_draft_context                        = false;
    }
    rec.admitted = true;
    rec.grammar = request_grammar(spec, impl_->grammar_compiler);
    impl_->track_grammar(rec);
    if (impl_->config.model_spec.max_draft_tokens > 0U && adopted.has_draft_context) {
        rec.spec_state.reset(std::min(impl_->config.scheduler.speculative.max_draft_tokens,
                                      impl_->config.model_spec.max_draft_tokens));
    } else {
        rec.spec_state.reset(0U);
    }

    impl_->stats.reused_prompt_tokens += adopted.cached_prompt_tokens;
    auto& request = impl_->requests.emplace(id, std::move(rec)).first->second;
    if (now_ns != 0) impl_->cycle_time_ns = now_ns;
    if (impl_->finish_if_import_terminated(request)) return id;

    append_step_patch(rep.pending_patch, adopted.admit_patch);
    for (std::size_t c = 1; c < rep.cp_pending_patches.size() && c < adopted.cp_admit_patches.size();
         ++c) {
        append_step_patch(rep.cp_pending_patches[c], adopted.cp_admit_patches[c]);
    }
    rep.active_ids.push_back(id);
    return id;
}

bool EngineCore::cancel(model::RequestId request_id, std::uint64_t now_ns) {
    const auto it = impl_->requests.find(request_id);
    if (it == impl_->requests.end()) return false;
    auto& req = it->second;
    if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
        req.phase == RequestPhase::Failed) {
        return false;
    }

    req.cancel_requested = true;
    if (req.grammar_pending) req.grammar->cancel();
    if (const auto window = impl_->vision_windows.find(request_id);
        window != impl_->vision_windows.end())
        window->second.cancel();
    auto& rep            = impl_->replicas[req.local_replica_idx];

    if (req.in_flight_count == 0) {
        if (now_ns != 0) impl_->cycle_time_ns = now_ns;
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

bool EngineCore::Impl::launch_maintenance(std::uint64_t now_ns) {
    const auto base_step_id = next_step_id;
    const auto first_slot = flight_window.allocate_slot();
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
        cmd.weight_epoch = weight_epoch;
        maint_env.replica_commands.push_back(std::move(cmd));
    }
    const std::uint64_t prep_start_ns = config.enable_step_timing ? steady_now_ns() : 0ULL;
    return prepare_and_launch_envelope(std::move(maint_env), false, now_ns, prep_start_ns);
}

BridgeSlot EngineCore::acquire_bridge(std::uint32_t replica) {
    auto& rep = impl_->replicas.at(replica);
    return rep.bridges.acquire(rep.completed_epochs.compute_epoch);
}

void EngineCore::release_bridge(std::uint32_t replica, BridgeSlot slot) {
    if (slot.valid()) impl_->replicas.at(replica).bridges.release(slot);
}

std::optional<std::uint32_t>
EngineCore::choose_decode_import_replica(std::span<const context::PrefixKey> keys,
                                         std::span<const std::uint32_t> required_tracks,
                                         std::span<const ImportLoad> loads) const {
    struct Candidate {
        std::uint32_t index;
        std::size_t load;
        double pressure;
    };

    std::vector<Candidate> candidates;
    std::size_t min_load = SIZE_MAX, max_load = 0;
    for (std::uint32_t i = 0; i < replica_count(); ++i) {
        const auto& rep = impl_->replicas[i];
        const auto load = rep.active_ids.size() + rep.pending_queue.size() +
                          rep.promoting_ids.size() + rep.recovery_queue.size() +
                          loads[i].active_pulls;
        max_load        = std::max(max_load, load);
        double pressure = 0;
        for (const auto& store : rep.cp_stores) {
            const auto& cap = store->capacity().device;
            // In-flight destinations already contribute to pinned_bytes.
            const auto used = cap.pinned_bytes + cap.retiring_bytes + cap.quarantined_bytes;
            pressure = std::max(pressure, cap.usable_bytes ? double(used) / cap.usable_bytes : 1.);
        }
        if (pressure > .85 || load >= impl_->effective_max_batch) continue;
        if (!rep.bridges.slots.empty() &&
            !rep.bridges.available(rep.completed_epochs.compute_epoch))
            continue;
        min_load = std::min(min_load, load);
        candidates.push_back({i, load, pressure});
    }
    if (candidates.empty()) return std::nullopt;
    const auto& buckets = impl_->config.model_spec.graph_buckets;
    // Only grow a domain when the least loaded admissible replica requires it.
    const auto bucket = StepScheduler::select_graph_bucket(
        static_cast<std::uint32_t>(std::max(max_load, min_load + 1)), buckets);
    const auto skew_cap = std::max(1U, impl_->effective_max_batch / 8);
    std::optional<std::uint32_t> best;
    std::tuple<std::size_t, std::size_t, std::size_t, double> score{};
    for (const auto& [i, load, pressure] : candidates) {
        if ((impl_->coupled_domain && bucket && load + 1 > bucket) || load > min_load + skew_cap)
            continue;
        auto hit = keys.size();
        for (const auto& store : impl_->replicas[i].cp_stores)
            hit =
                store->match_kv_prefix_for_import(keys.first(hit), required_tracks).matched_blocks;
        const auto cost = std::tuple{keys.size() - hit, load, loads[i].bytes, pressure};
        if (!best || cost < score) {
            best  = i;
            score = cost;
        }
    }
    return best;
}

context::PrefixMatch EngineCore::match_export_prefix(
    std::uint32_t replica_idx, std::span<const context::PrefixKey> keys) const {
    auto matches = impl_->match_shards(impl_->replicas.at(replica_idx), keys, false);
    return std::move(matches.front());
}

context::RetirementFence EngineCore::replica_retirement_fence(std::uint32_t replica_idx) const {
    const auto& rep = impl_->replicas.at(replica_idx);
    return impl_->current_compute_fence(impl_->safe_fence_for_replica(rep.replica_id));
}

bool EngineCore::compact_for_pd_import(std::uint32_t replica_idx, std::uint32_t cp_rank,
                                        context::PdImportShortfall need, std::uint64_t now_ns) {
    if (!need.slab_bytes || !healthy() || impl_->paused) return false;
    if (!is_drained()) {
        impl_->drain_for_import = true;
        return true;
    }
    auto& rep   = impl_->replicas.at(replica_idx);
    auto& store = *rep.cp_stores.at(cp_rank);
    auto& patch = rep.patch(cp_rank);
    const auto before = patch.record_ops.size();
    const auto tier_cap = [&] {
        const auto cap = store.capacity();
        return need.tier == context::StorageTier::Device ? cap.device : cap.host;
    };
    const auto retiring     = tier_cap().retiring_bytes;
    const auto reloc_fence  = impl_->current_compute_fence(impl_->next_step_id);
    const auto safe_fence   = impl_->current_compute_fence(impl_->safe_fence_for_replica(rep.replica_id));
    std::size_t freed       = store.retract_waterline(need.tier, need.slab_bytes, patch,
                                                      reloc_fence, safe_fence);
    // Warm evictable blocks in lower slabs can block Level-3 allocate_below() even when
    // plenty of evictable capacity exists. Evict lower warm blocks and retry retraction.
    bool reclaimed_cold = false;
    while (freed == 0U && patch.record_ops.size() == before &&
           tier_cap().retiring_bytes == retiring && tier_cap().evictable_bytes > 0U) {
        const auto rc = store.reclaim_for_allocation(
            need.tier, std::max(need.slab_bytes, context::kChunkBytes * 2U), {}, safe_fence,
            /*prefer_state_slot=*/false);
        if (rc == context::ReclaimResult::Retry) {
            reclaimed_cold = true;
            freed = store.retract_waterline(need.tier, need.slab_bytes, patch, reloc_fence,
                                            safe_fence);
            if (freed != 0U || patch.record_ops.size() != before ||
                tier_cap().retiring_bytes != retiring) {
                break;
            }
            continue;
        }
        break;
    }
    if (patch.record_ops.size() == before && tier_cap().retiring_bytes == retiring) {
        return freed != 0U || reclaimed_cold;
    }
    impl_->drain_for_import = true;
    return impl_->launch_maintenance(now_ns);
}

bool EngineCore::tick(std::uint64_t now_ns) {
    impl_->cycle_time_ns = now_ns;
    bool progressed     = false;

    if (impl_->poll_and_process_outcomes(now_ns)) progressed = true;
    impl_->expire_pending();
    impl_->resolve_grammars();

    if (const auto stall = impl_->watchdog.check(impl_->flight_window, now_ns)) {
        impl_->stats.healthy = false;
        ninfer::log::error("engine", "stall detected: oldest_step_id=" + std::to_string(stall->oldest_step_id) + " elapsed_ns=" + std::to_string(stall->elapsed_ns));
        if (impl_->observer) impl_->observer->on_stall(stall->oldest_step_id, stall->elapsed_ns);
    }
    impl_->stats.healthy = impl_->watchdog.healthy() && !impl_->backend_fatal;

    if (impl_->backend_fatal || !impl_->watchdog.healthy()) {
        return progressed;
    }

    if (impl_->drain_for_import) {
        if (is_drained()) impl_->drain_for_import = false;
        return progressed;
    }
    impl_->maybe_complete_role_switch();
    impl_->admit_requests();
    if (!impl_->vision_windows.empty()) impl_->advance_vision();

    const std::uint32_t max_submits =
        (impl_->flight_window.mode() == FlightMode::PipelineMicroBatch)
            ? (impl_->pp_size + 1U)
            : 1U;
    for (std::uint32_t s = 0; s < max_submits; ++s) {
        bool pure_prefill = false;
        if (!impl_->try_submit_next_step(now_ns, &pure_prefill)) break;
        progressed = true;
        if (!impl_->vision_windows.empty()) impl_->advance_vision();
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

    // A decode-only worker has no prefill route. Imported media may also have no
    // retained input slices, so require a fresh import for those requests.
    std::vector<model::RequestId> incompatible;
    for (const auto& [id, req] : impl_->requests) {
        if (req.imported_from_pd && (impl_->role == ServingRole::DecodeOnly ||
            req.prompt_len == 0 || !req.mm_tags.empty() || req.seq_id == context::kInvalidId)) {
            incompatible.push_back(id);
        }
    }
    for (const auto id : incompatible) {
        impl_->finish_request_by_id(id, FinishReason::Error, impl_->completed_epochs.compute_epoch,
                                    "Weight refit invalidated PD context and requires a new import");
    }
    for (auto& rep : impl_->replicas) {
        const auto active_copy = rep.active_ids;
        for (auto id : active_copy) {
            auto& req = impl_->requests.at(id);
            impl_->detach_for_recovery(rep, req, rep.completed_epochs.compute_epoch);
            rep.recovery_queue.push_back(id);
        }
        Impl::advance_all_cp_epochs(rep);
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

void EngineCore::set_step_timing_enabled(bool enabled) {
    if (impl_->config.enable_step_timing == enabled) return;
    impl_->backend.set_step_timing_enabled(enabled);
    impl_->config.enable_step_timing = enabled;
    // Ignore partial samples submitted before the toggle, including split retirements.
    impl_->timing_start_step = impl_->next_step_id;
    if (impl_->retiring_record) impl_->retiring_record->timing = {};
    if (impl_->observer) impl_->observer->on_step_timing_changed(enabled);
}

bool EngineCore::step_timing_enabled() const noexcept { return impl_->config.enable_step_timing; }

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
        if (r.phase == RequestPhase::Prefilling || r.phase == RequestPhase::PreparingVision) {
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

namespace {

void capture_tier(const context::TierCapacity& src, obs::ContextTierSnapshot& dst,
                  std::uint32_t replica_id) {
    dst.total_bytes                 = src.total_bytes;
    dst.usable_bytes                = src.usable_bytes;
    dst.shared_free_chunk_bytes     = src.shared_free_chunk_bytes;
    dst.allocated_slab_bytes        = src.allocated_slab_bytes;
    dst.slab_free_bytes             = src.slab_free_bytes;
    dst.live_bytes                  = src.live_bytes;
    dst.pinned_bytes                = src.pinned_bytes;
    dst.evictable_bytes             = src.evictable_bytes;
    dst.retiring_bytes              = src.retiring_bytes;
    dst.quarantined_bytes           = src.quarantined_bytes;
    dst.avail_bytes                 = src.avail_bytes;
    dst.avail_tokens                = src.avail_tokens;
    dst.waterline_gap_bytes         = src.waterline_gap_bytes;
    dst.bottleneck_replica_id       = replica_id;
    dst.min_avail_tokens            = src.avail_tokens;
    dst.lifetime_max_pressure_ratio = dst.pressure_ratio();
    dst.tracks.resize(src.tracks.size());
    for (std::size_t i = 0; i < src.tracks.size(); ++i) {
        const auto& track        = src.tracks[i];
        auto& row                = dst.tracks[i];
        row.track_id             = track.track_id;
        row.host_direct          = track.residency == context::TrackResidency::HostDirect;
        row.live_pages           = track.live_pages;
        row.free_pages           = track.free_pages;
        row.evictable_pages      = track.evictable_pages;
        row.retiring_pages       = track.retiring_pages;
        row.quarantined_pages    = track.quarantined_pages;
        row.allocated_slab_bytes = track.allocated_slab_bytes;
    }
    dst.state.live_slots        = src.state.live_slots;
    dst.state.free_slots        = src.state.free_slots;
    dst.state.evictable_slots   = src.state.evictable_slots;
    dst.state.retiring_slots    = src.state.retiring_slots;
    dst.state.quarantined_slots = src.state.quarantined_slots;
    dst.state.allocated_bytes   = src.state.allocated_bytes;
}

} // namespace

std::vector<obs::ContextShardSnapshot> EngineCore::context_shards() const {
    std::vector<obs::ContextShardSnapshot> result;
    (void)kv_pressure(&result);
    return result;
}

KvPressureSummary EngineCore::kv_pressure(std::vector<obs::ContextShardSnapshot>* shards) const {
    if (shards) shards->resize(impl_->replicas.size() * cp_size());
    std::size_t index = 0;
    KvPressureSummary out{};
    bool first = true;
    for (const auto& rep : impl_->replicas) {
        for (std::size_t cp = 0; cp < rep.cp_stores.size(); ++cp) {
            const auto& shard = rep.cp_stores[cp];
            const auto tiered = shard->capacity();
            const auto& cap   = tiered.device;
            if (shards) {
                auto& detail                  = (*shards)[index++];
                detail.replica_id             = rep.replica_id;
                detail.cp_rank                = static_cast<std::uint32_t>(cp);
                detail.shared_physical_memory = tiered.shared_physical_memory;
                capture_tier(cap, detail.device, rep.replica_id);
                capture_tier(tiered.host, detail.host, rep.replica_id);
                detail.host.host_direct_avail_bytes =
                    shard->schema().has_host_direct_tracks ? tiered.host.avail_bytes : 0;
            }
            out.total_usable_bytes += cap.usable_bytes;
            out.total_live_bytes += cap.live_bytes;
            out.total_avail_bytes += cap.avail_bytes;
            out.total_evictable_bytes += cap.evictable_bytes;
            out.total_retiring_bytes += cap.retiring_bytes;
            out.total_host_usable_bytes += tiered.host.usable_bytes;
            out.total_host_avail_bytes += tiered.host.avail_bytes;
            if (shard->schema().has_host_direct_tracks) {
                out.total_host_direct_avail_bytes += tiered.host.avail_bytes;
            }

            const double used_ratio =
                obs::context_pressure_ratio(cap.usable_bytes, cap.avail_bytes);
            if (first || used_ratio > out.peak_utilization) {
                out.peak_utilization      = used_ratio;
                out.bottleneck_replica_id = rep.replica_id;
            }
            if (first || cap.avail_tokens < out.min_avail_tokens) {
                out.min_avail_tokens = cap.avail_tokens;
            }
            first = false;
        }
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
