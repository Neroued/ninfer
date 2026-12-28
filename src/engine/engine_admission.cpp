#include "engine_internal.h"
#include "ninfer/core/task_pool.h"

namespace ninfer::engine {

void EngineCore::Impl::rollback_growth(ReplicaState& rep, RequestRecord& req,
                                        model::StepCommand* cmd) {
    if (req.growth_base.empty()) return;
    for (std::size_t c = 0; c < rep.cp_stores.size(); ++c) {
        auto& store = *rep.cp_stores[c];
        auto& patch = !cmd ? rep.patch(c) : c ? cmd->cp_context_patches[c] : cmd->context_patch;
        const auto row = store.table_row(req.sequence(c));
        auto provisional = [&](const auto& write) {
            return write.table_row == row && write.logical_page >= req.growth_base[write.track_id];
        };
        std::erase_if(patch.device_page_writes, provisional);
        std::erase_if(patch.host_page_writes, provisional);
        store.truncate_sequence(req.sequence(c), req.growth_base);
    }
    req.growth_base.clear();
}

EngineCore::Impl::TailAllocation EngineCore::Impl::ensure_tail_blocks(
    ReplicaState& rep, RequestRecord& req, std::uint32_t target_blocks, bool optimistic,
    context::ContextStepPatch* dst_patch, std::vector<context::ContextStepPatch>* dst_cp) {
    if (block_tokens == 0 || req.seq_id == context::kInvalidId) return TailAllocation::Ready;
    // Admission owns and rolls back its entire sequence. For active CP rows snapshot the
    // common frontier only on growth, so a later owner or CoW miss can unwind the delta.
    req.growth_base.clear();
    auto fail = [&](TailAllocation result) {
        rollback_growth(rep, req);
        return result;
    };
    for (std::size_t c = 0; c < rep.cp_stores.size(); ++c) {
        auto& store    = *rep.cp_stores[c];
        const auto seq = req.sequence(c);
        auto* patch = c ? (dst_cp ? &(*dst_cp)[c] : &rep.cp_pending_patches[c])
                        : (dst_patch ? dst_patch : &rep.pending_patch);
        for (std::uint32_t t = 0; t < store.schema().track_count(); ++t) {
            while (store.sequence_total_blocks(seq, t) < target_blocks) {
                if (!dst_patch && !req.cp_seq_ids.empty() && req.growth_base.empty()) {
                    for (std::uint32_t i = 0; i < store.schema().track_count(); ++i)
                        req.growth_base.push_back(store.sequence_total_blocks(seq, i));
                }
                if (store.allocate_tail_block(seq, t, patch)) continue;
                if (optimistic) return fail(TailAllocation::Deferred);
                // A hole in an existing slab suffices. Recheck physical fit after each
                // reclaim, and only charge the CP shard that actually missed.
                const auto& track = store.schema().paged_tracks[t];
                const auto tier   = track.spec.residency == context::TrackResidency::HostDirect
                                        ? context::StorageTier::Host
                                        : context::StorageTier::Device;
                const auto fence  = current_compute_fence(safe_fence_for_replica(rep.replica_id));
                const auto result =
                    store.reclaim_for_allocation(tier, track.stride_bytes, {}, fence);
                if (result == context::ReclaimResult::PendingRetirement)
                    return fail(TailAllocation::Deferred);
                if (result == context::ReclaimResult::Exhausted) return fail(TailAllocation::Exhausted);
            }
        }
    }
    return TailAllocation::Ready;
}

std::optional<model::RequestId>
EngineCore::Impl::try_preempt_victim(ReplicaState& rep, model::RequestId protected_id,
                                     const FlatSet<model::RequestId>* protected_batch,
                                     model::StepId min_fence_step) {
    RequestRecord* victim = nullptr;
    for (model::RequestId id : rep.active_ids) {
        if (id == protected_id) continue;
        if (protected_batch != nullptr && protected_batch->contains(id)) continue;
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
    if (!victim) return std::nullopt;

    const auto [discard_step, discarded_n] = flight_window.mark_optimistic_discard_for_domain();
    stats.optimistic_rollbacks += discarded_n;
    const model::StepId fence_step =
        std::max({discard_step, safe_fence_for_replica(rep.replica_id), min_fence_step});

    const model::RequestId victim_id = victim->id;
    ++stats.preemptions;
    if (observer) observer->on_preempt(victim_id, rep.replica_id);

    if (role == ServingRole::DecodeOnly) {
        finish_request_by_id(victim_id, FinishReason::Error, fence_step,
                             "DecodeOnly KV cache capacity exhausted during preemption");
        advance_all_cp_epochs(rep);
        return victim_id;
    }

    ++victim->preemption_count;
    detach_for_recovery(rep, *victim, fence_step);
    rep.recovery_queue.push_front(victim_id);
    rep.prefill_frozen = true;
    return victim_id;
}

void EngineCore::Impl::detach_for_recovery(ReplicaState& rep, RequestRecord& req,
                                            model::StepId fence_step) {
    drop_vision(req);
    if (req.remote_registered) config.vision_transfer->release_decoded(req.replica_id, req.id);
    remove_active_id(rep, req.id);
    const auto rel_fence = current_compute_fence(fence_step);
    clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/true, rel_fence);
    release_sequences(rep, req, rel_fence);
    // Release the imported KV binding but keep tokens[prompt_len:] for exact recovery.
    req.imported_from_pd       = false;
    req.pd_imported_tokens     = 0;
    // The token may still be waiting for grammar acceptance. In that case
    // resolve_grammars will append it to the recovery input once ready.
    if (!req.grammar_pending) req.pd_first_token.reset();
    req.pd_first_token_logprob.reset();
    req.blocked_admission_epoch.reset();
    req.table_row              = context::kInvalidIndex;
    req.kv_computed_tokens     = 0;
    req.kv_scheduled_tokens    = 0;
    req.replay_tokens_pending  = 0;
    req.published_blocks       = 0;
    req.last_prefix_key        = context::PrefixKey{};
    req.capture_plan.clear();
    req.next_capture_idx       = 0;
    req.last_ckpt_blocks       = 0;
    req.high_priority_recovery = true;
    req.phase                  = RequestPhase::PreemptedRecovery;
    advance_all_cp_epochs(rep);
}

EngineCore::Impl::ShardMatches EngineCore::Impl::match_shards(
    const ReplicaState& rep, std::span<const context::PrefixKey> keys, bool allow_host,
    bool require_exact, std::uint32_t prompt_tokens) const {
    const auto& spec = config.model_spec;
    const bool bridge = role == ServingRole::PrefillOnly &&
                        spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge;
    const auto tail = spec.tail_tokens();
    // Imported paged blocks must be exact. A bridge also needs every tail activation,
    // including when the cached tip already has a full checkpoint.
    if (bridge && block_tokens)
        keys = keys.first(std::min<std::size_t>(
            keys.size(), (prompt_tokens - std::min(prompt_tokens, tail)) / block_tokens));
    const context::PrefixMatchOptions options{
        .allow_host_hit     = allow_host,
        .require_exact      = require_exact,
        // PD imports publish exact KV. Encoder-only checkpoints are safe producers,
        // but a cold reconstruction or approximate edge cannot be exported as exact.
        .require_checkpoint = hybrid_replay && role == ServingRole::PrefillOnly && !require_exact,
        .prompt_tokens      = prompt_tokens,
        .min_uncached_tail  = hybrid_replay && !require_exact ? tail : 0U};
    ShardMatches matches(rep.cp_stores.size());
    // Clipping to the shortest path can invalidate another owner's checkpoint or SWA
    // window. Descend until every shard can attach at exactly the same frontier.
    auto limit = keys.size();
    for (;;) {
        bool aligned = true;
        for (std::size_t c = 0; c < matches.size(); ++c) {
            auto& m = matches[c];
            if (m.matched_blocks == limit) continue;
            m = rep.cp_stores[c]->match_prefix(keys.first(limit), options);
            // An encoder checkpoint already covers the read-only replay region.
            // Decoder work begins at the uncached tail guaranteed by the match options.
            if (hybrid_replay && m.checkpoint_scope == context::CheckpointScope::EncoderRegion1Only)
                m.exact_replay_tokens = 0;
            // PD imports publish exact KV. Encoder-only checkpoints are safe producers,
            // but a cold reconstruction or approximate edge cannot be exported as exact.
            if (hybrid_replay && role == ServingRole::PrefillOnly && !require_exact &&
                (m.provenance != context::KvProvenance::Exact || m.exact_replay_tokens)) {
                auto exact              = options;
                exact.require_exact     = true;
                exact.min_uncached_tail = 0;
                m                       = rep.cp_stores[c]->match_prefix(keys.first(limit), exact);
            }
            if (m.matched_blocks < limit) {
                limit = m.matched_blocks;
                aligned = c == 0;
            }
        }
        if (aligned) break;
    }
    auto& common = matches.front();
    for (std::size_t c = 1; c < matches.size(); ++c) {
        const auto& m = matches[c];
        common.host_promote_bytes += m.host_promote_bytes;
        common.device_only_blocks = std::min(common.device_only_blocks, m.device_only_blocks);
        common.checkpoint_scope    = std::min(common.checkpoint_scope, m.checkpoint_scope);
        common.provenance          = std::max(common.provenance, m.provenance);
        common.exact_replay_tokens = std::max(common.exact_replay_tokens, m.exact_replay_tokens);
    }
    if (common.exact_replay_tokens) {
        for (auto& m : matches) {
            m.checkpoint_node.reset();
            m.checkpoint_scope = context::CheckpointScope::None;
        }
    }
    return matches;
}

bool EngineCore::Impl::start_async_promote_for_request(ReplicaState& rep, RequestRecord& req,
                                                       const ShardMatches& matches) {
    PendingHostTransfer xfer;
    xfer.is_promote = true;
    xfer.replica_idx = req.local_replica_idx;
    FlatSet<ShardMigration> waited;
    const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));
    for (std::uint32_t c = 0; c < matches.size(); ++c) {
        auto& store = *rep.cp_stores[c];
        const auto& match = matches[c];
        auto stage = [&](context::NodeId nid, context::MigrationTarget target) {
            if (const auto mid = store.active_promote_migration(nid, target)) {
                waited.emplace(c, *mid);
                ++stats.host_promotions_coalesced;
                return true;
            }
            auto plan = store.begin_promote_to_device(nid, target);
            if (!plan) {
                const auto need = target == context::MigrationTarget::StateCheckpoint
                                      ? store.schema().state_image->per_slot_reserved_bytes()
                                      : store.schema().device_paged_bytes_per_block;
                if (store.reclaim_for_allocation(
                        context::StorageTier::Device, need, match.node_ids, fence,
                        target == context::MigrationTarget::StateCheckpoint) ==
                    context::ReclaimResult::Retry)
                    plan = store.begin_promote_to_device(nid, target);
            }
            if (!plan) return false;
            for (const auto& copy : plan->copies) {
                xfer.total_bytes += copy.bytes;
                xfer.copies.push_back(copy);
            }
            xfer.migration_ids.emplace_back(c, plan->id);
            waited.emplace(c, plan->id);
            return true;
        };
        bool ok = std::ranges::all_of(match.promote_kv_nodes, [&](auto nid) {
            return stage(nid, context::MigrationTarget::PagedBlock);
        });
        if (ok && match.checkpoint_node && match.checkpoint_tier == context::StorageTier::Host) {
            ok = stage(*match.checkpoint_node, context::MigrationTarget::StateCheckpoint);
        }
        if (!ok) {
            for (const auto& [owner, mid] : xfer.migration_ids)
                rep.cp_stores[owner]->abort_promote_to_device(mid);
            return false;
        }
        xfer.cp_ends.push_back(static_cast<std::uint32_t>(xfer.copies.size()));
    }
    if (waited.empty()) return false;
    req.phase = RequestPhase::Promoting;
    req.waiting_migrations = std::move(waited);
    rep.promoting_ids.push_back(req.id);
    for (const auto& mid : req.waiting_migrations) rep.migration_waiters[mid].push_back(req.id);

    if (!xfer.migration_ids.empty()) {
        rep.promoting_reserved_bytes += xfer.total_bytes;
        xfer.transfer_id = next_host_transfer_id++;
        active_host_transfers.emplace(xfer.transfer_id, ActiveHostTransfer{
            xfer.transfer_id, true, xfer.replica_idx, xfer.migration_ids, xfer.total_bytes, false});
        outgoing_host_transfers.push_back(std::move(xfer));
        ++rep.inflight_promotions;
        ++stats.host_promotions_started;
    }
    return true;
}

bool EngineCore::Impl::finish_if_import_terminated(RequestRecord& req) {
    if (req.grammar_pending) return false;
    if (req.pd_first_token && req.tokens.size() == req.prompt_len) {
        if (const auto* error = req.try_grammar_token(*req.pd_first_token)) {
            finish_request_by_id(req.id, FinishReason::Error,
                                 safe_fence_for_replica(req.replica_id), error);
            return true;
        }
        if (req.grammar) req.grammar->confirm();
        req.tokens.push_back(*req.pd_first_token);
    }
    if (req.pd_first_token && req.max_output_tokens &&
        req.generated_count() >= req.max_output_tokens) {
        finish_request_by_id(req.id, FinishReason::Length, safe_fence_for_replica(req.replica_id));
        return true;
    }
    if (req.grammar && req.grammar->is_terminated()) {
        finish_request_by_id(req.id, FinishReason::Eos, safe_fence_for_replica(req.replica_id));
        return true;
    }
    return false;
}

bool EngineCore::Impl::admit_one_from_queue(ReplicaState& rep, std::deque<model::RequestId>& q) {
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

        const std::uint64_t ns =
            context::derive_prefix_namespace(req.namespace_id, weight_epoch, req.lora_id);
        if (ns != req.prefix_namespace) {
            req.prefix_namespace = ns;
            req.prefix_keys.clear();
            req.blocked_admission_epoch.reset();
        }
        if (req.blocked_admission_epoch && *req.blocked_admission_epoch == rep.allocation_epoch())
            return false;
        req.blocked_admission_epoch.reset();
        auto wait_for_capacity = [&] {
            // Snapshot after tearing down provisional resources, never before rollback.
            req.blocked_admission_epoch = rep.allocation_epoch();
            return false;
        };

        const bool bridge =
            role == ServingRole::PrefillOnly &&
            config.model_spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge;
        if (bridge && !rep.bridges.available(rep.completed_epochs.compute_epoch)) return false;
        auto& keys = req.prefix_keys;
        if (keys.empty() && config.enable_prefix_cache && block_tokens &&
            req.prompt_len >= block_tokens) {
            const std::span<const TokenId> prompt_span(req.tokens.data(), req.prompt_len);
            keys = rep.store->compute_prefix_keys(ns, prompt_span, req.mm_tags);
        }
        std::span<const context::PrefixKey> query = keys;
        if (!query.empty() && !req.imported_from_pd && query.size() * block_tokens >= req.prompt_len)
            query = query.first(query.size() - 1);
        const bool host_enabled = !config.context_config.shared_physical_memory &&
                                  rep.store->capacity().host.usable_bytes > 0;
        auto matches =
            match_shards(rep, query, host_enabled, req.require_exact_swa, req.prompt_len);
        if (matches.front().host_promote_bytes) {
            if (should_use_host_match(rep, matches.front())) {
                if (start_async_promote_for_request(rep, req, matches)) {
                    q.pop_front();
                    return true;
                }
            } else {
                ++stats.host_promotions_skipped_cost;
            }
            matches = match_shards(rep, query, false, req.require_exact_swa, req.prompt_len);
        }

        context::ContextStepPatch admit_patch;
        std::vector<context::ContextStepPatch> cp_admit_patches(rep.cp_stores.size());
        const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));
        auto rollback = [&] {
            if (req.seq_id != context::kInvalidId) rep.store->release_sequence(req.seq_id);
            for (std::size_t c = 1; c <= req.cp_seq_ids.size(); ++c)
                rep.cp_stores[c]->release_sequence(req.sequence(c));
            req.cp_seq_ids.clear();
            req.seq_id = context::kInvalidId;
        };
        for (std::size_t c = 0; c < matches.size();) {
            auto& store = *rep.cp_stores[c];
            const auto& local = matches[c];
            context::AdmissionDemand demand;
            demand.need_state_slot = store.schema().has_state_image() && !local.checkpoint_node;
            if (!store.can_admit(demand)) {
                rollback();
                return wait_for_capacity();
            }
            const auto seq = store.create_sequence();
            if (c) req.cp_seq_ids.push_back(seq);
            else req.seq_id = seq;
            auto& patch = c ? cp_admit_patches[c] : admit_patch;
            if (store.attach_prefix(seq, local, &patch)) {
                ++c;
                continue;
            }
            const auto need = demand.need_state_slot ? store.schema().state_image->per_slot_reserved_bytes()
                                                     : store.schema().device_paged_bytes_per_block;
            rollback();
            auto result = store.reclaim_for_allocation(context::StorageTier::Device, need,
                                                        local.node_ids, fence,
                                                        demand.need_state_slot);
            if (result == context::ReclaimResult::Exhausted && !local.node_ids.empty()) {
                result = store.reclaim_for_allocation(context::StorageTier::Device, need, {}, fence,
                                                      demand.need_state_slot);
            }
            if (result != context::ReclaimResult::Retry) return wait_for_capacity();
            matches = match_shards(rep, query, false, req.require_exact_swa, req.prompt_len);
            admit_patch.clear();
            for (auto& cp : cp_admit_patches) cp.clear();
            c = 0;
        }

        q.pop_front();
        const auto& match = matches.front();
        const auto matched_tokens = match.matched_blocks * block_tokens;
        const auto cached = req.imported_from_pd
                                ? std::min(req.prompt_len, std::max(matched_tokens, req.pd_imported_tokens))
                                : matched_tokens;
        const auto initial_tokens = req.total_tokens() +
            (req.imported_from_pd && req.pd_first_token && req.tokens.size() == req.prompt_len ? 1U : 0U);
        const auto init_needed = ceil_blocks(
            std::min(initial_tokens, cached + config.scheduler.max_prefill_tokens_per_step),
            block_tokens);
        const auto tail = ensure_tail_blocks(rep, req, init_needed, /*optimistic=*/false,
                                             &admit_patch, &cp_admit_patches);
        if (tail != TailAllocation::Ready) {
            rollback();
            if (tail == TailAllocation::Exhausted && rep.active_ids.empty() &&
                flight_window.empty()) {
                finish_request_by_id(id, FinishReason::Error,
                                     safe_fence_for_replica(rep.replica_id),
                                     "Request exceeds available KV cache capacity");
                continue;
            }
            q.push_front(id);
            return wait_for_capacity();
        }

        if (bridge) req.bridge = rep.bridges.acquire(rep.completed_epochs.compute_epoch);
        // Commit the admission only once its initial writable tail is secured.
        req.table_row               = rep.store->table_row(req.seq_id);
        req.penalties_reset_pending = true;
        req.published_blocks        = match.matched_blocks;
        req.replay_tokens_pending = match.exact_replay_tokens;
        if (hybrid_replay) {
            const auto& spec      = config.model_spec;
            const auto window     = rep.store->schema().exact_replay_tokens;
            const bool warm       = match.checkpoint_scope >= context::CheckpointScope::FullYoCo;
            const auto tail       = req.prompt_len - std::min(req.prompt_len, spec.tail_tokens());
            req.active_provenance = match.exact_replay_tokens
                                        ? context::KvProvenance::ApproxEncoderReplay
                                        : match.provenance;
            req.encoder_swa_valid_floor = cached - std::min(cached, window);
            req.decoder_start_pos       = req.require_exact_swa || warm ? cached : tail;
            req.decoder_swa_valid_floor =
                warm ? req.encoder_swa_valid_floor : req.decoder_start_pos;
            req.dspark_swa_valid_floor = req.prompt_len - std::min(req.prompt_len, window);
            req.decoder_truncated      = bridge ||
                                    match.checkpoint_scope == context::CheckpointScope::FullYoCo ||
                                    req.decoder_start_pos > cached;
            if (bridge) {
                req.decoder_start_pos = tail;
                for (const auto& sl : req.multimodal_slices) {
                    const auto end = std::min(req.prompt_len, sl.token_position + sl.token_count);
                    for (auto pos = std::max(tail, sl.token_position); pos < end; ++pos)
                        req.tail_image_mask[(pos - tail) / 8] |= 1U << ((pos - tail) % 8);
                }
            }
        }
        req.last_prefix_key =
            (match.matched_blocks > 0 && match.matched_blocks <= keys.size())
                ? keys[match.matched_blocks - 1]
                : context::PrefixKey{};
        // Active rows only need the rolling key. Release the admission scratch now.
        req.prefix_keys          = std::vector<context::PrefixKey>{};
        req.kv_computed_tokens   = cached;
        req.kv_scheduled_tokens  = cached;
        if (!req.admitted) req.cached_prompt_tokens = std::min(req.prompt_len, cached);
        if (req.imported_from_pd) {
            if (finish_if_import_terminated(req)) continue;
        } else {
            stats.reused_prompt_tokens += std::min(req.prompt_len, cached);
        }
        req.phase = (cached < req.prefill_end() || req.replay_tokens_pending > 0)
                        ? RequestPhase::Prefilling
                        : RequestPhase::Decoding;
        build_capture_plan(rep, req, match);
        append_step_patch(rep.pending_patch, admit_patch);
        for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
            append_step_patch(rep.cp_pending_patches[c], cp_admit_patches[c]);
        }
        rep.active_ids.push_back(id);
        if (req.phase == RequestPhase::Prefilling && rep.pp_prefill_completed_in_busy) {
            rep.pp_sustained_prefill = true;
        }
        if (media_pool && !req.multimodal_slices.empty() && req.phase == RequestPhase::Prefilling)
            vision_windows.try_emplace(id);
        if (!req.admitted) {
            leave_pending(req);
            req.admitted = true;
            RequestDeltaEvent ev;
            ev.request_id           = id;
            ev.admitted             = true;
            ev.prompt_tokens        = req.prompt_len;
            ev.cached_prompt_tokens = req.cached_prompt_tokens;
            events.push_back(std::move(ev));
        }
        return true;
    }
    return false;
}

void EngineCore::bind_media_pool(TaskPool& pool, std::function<void()> wake) {
    impl_->media_pool = &pool;
    impl_->wake_media = std::move(wake);
}

void EngineCore::cancel_media_jobs() {
    for (auto& [id, window] : impl_->vision_windows) {
        window.cancel();
        window = {};
    }
    if (impl_->config.vision_transfer) {
        for (auto& [id, req] : impl_->requests) {
            // A forced stop may leave an envelope queued on the independent
            // control bus. Its inputs live until retirement or worker teardown.
            if (req.remote_registered && !req.in_flight_count) {
                impl_->config.vision_transfer->drop(req.replica_id, id);
                req.remote_registered = false;
            }
        }
    }
}

void EngineCore::Impl::drop_vision(RequestRecord& req) {
    if (req.multimodal_slices.empty()) return;
    auto it = vision_windows.find(req.id);
    if (it == vision_windows.end()) return;
    it->second.cancel();
    if (!req.replica_id && !req.in_flight_count)
        config.vision_materializer->release_slices(req.multimodal_slices);
    vision_windows.erase(it);
}

void EngineCore::Impl::advance_vision() {
    for (auto it = vision_windows.begin(); it != vision_windows.end();) {
        auto& [id, window] = *it++;
        auto& req          = requests.at(id);
        if (req.cancel_requested) continue;
        if (req.phase == RequestPhase::Decoding) {
            drop_vision(req);
            continue;
        }
        std::string error;
        if (window.remote) {
            if (!window.remote->done.load(std::memory_order_acquire)) continue;
            {
                // Drain the wake callback before dropping the runtime's last reference.
                std::lock_guard lock(window.remote->mutex);
                error = std::move(window.remote->error);
            }
            window.remote.reset();
            req.phase = RequestPhase::Prefilling;
        }
        for (auto task = window.jobs.begin(); task != window.jobs.end();) {
            const auto& job = task->second;
            if (!job->done.load(std::memory_order_acquire)) {
                ++task;
                continue;
            }
            if (!job->error.empty()) {
                error = std::move(job->error);
                break;
            }
            task = window.jobs.erase(task);
            window.checked_frontier.reset();
        }
        if (!error.empty()) {
            finish_request_by_id(req.id, FinishReason::Error,
                                 safe_fence_for_replica(req.replica_id), std::move(error));
            continue;
        }
        prepare_vision(req, window);
    }
}

void EngineCore::Impl::prepare_vision(RequestRecord& req, VisionWindow& window) {
    const auto begin = req.replay_tokens_pending
                           ? req.kv_computed_tokens - req.replay_tokens_pending
                           : req.kv_scheduled_tokens;
    if (begin >= req.prefill_end()) return;
    if (window.checked_frontier == begin && !(window.awaiting_retirement && !req.in_flight_count))
        return;

    window.checked_frontier    = begin;
    window.awaiting_retirement = false;
    const auto chunk           = config.scheduler.max_prefill_tokens_per_step;
    SchedulableSeq next;
    next.computed_tokens    = begin;
    next.total_tokens       = req.replay_tokens_pending ? req.kv_computed_tokens : req.prefill_end();
    next.next_capture_token = req.replay_tokens_pending ? 0 : next_prefill_capture_token(req, begin);
    next.multimodal_slices  = req.multimodal_slices;
    const auto current_end = begin + next.prefill_chunk(chunk);
    const auto horizon = begin + 2 * chunk;
    if (req.replica_id) {
        const auto& last = req.multimodal_slices.back();
        if (begin > last.token_position + last.token_count) {
            req.phase = RequestPhase::Prefilling;
            return;
        }
        // A split unit can still be in use by the previous PP flight. Wait
        // until it has published or retired the suffix before probing the pool.
        if (req.in_flight_count && std::ranges::any_of(req.multimodal_slices, [begin](auto& s) {
                return s.token_position < begin && begin < s.token_position + s.token_count;
            })) {
            window.awaiting_retirement = true;
            req.phase = RequestPhase::PreparingVision;
            return;
        }
        req.phase = RequestPhase::PreparingVision;
        req.remote_registered = true;
        window.remote = std::make_shared<RemoteWindow>();
        config.vision_transfer->prepare(
            req.replica_id, req.id, req.vision_registration, {begin, current_end, horizon},
            [job = window.remote, wake = wake_media](std::string error) {
                std::lock_guard lock(job->mutex);
                if (job->cancelled) return;
                job->error = std::move(error);
                job->done.store(true, std::memory_order_release);
                wake();
            });
        return;
    }
    auto* materializer = config.vision_materializer;
    const auto slices  = std::span<const model::MultimodalSliceRef>(req.multimodal_slices);
    bool waiting       = false;
    // Current work precedes lookahead in the FIFO. Each independent input can
    // make progress on a different worker. One video range shares one scan.
    for (std::size_t i = 0; i < slices.size();) {
        const auto& first = slices[i];
        if (first.token_position >= horizon) break;
        if (first.token_position + first.token_count <= begin) {
            ++i;
            continue;
        }
        const bool current = first.token_position < current_end;
        if (const auto pending = window.jobs.find(i); pending != window.jobs.end()) {
            waiting |= current;
            i = pending->second->end;
            continue;
        }
        if (first.token_position < begin && req.in_flight_count) {
            // The previous PP flight may still consume or publish the suffix.
            window.awaiting_retirement = waiting = true;
            ++i;
            continue;
        }
        const auto limit = current ? current_end : horizon;
        const auto ready = [&](const auto& sl) {
            const auto start = std::max(begin, sl.token_position);
            const auto end   = std::min(limit, sl.token_position + sl.token_count);
            return materializer->is_slice_ready(sl, start - sl.token_position, end - start);
        };
        if (ready(first)) {
            ++i;
            continue;
        }
        waiting |= current;
        auto last = i + 1;
        while (last < slices.size() && slices[last].token_position < limit &&
               slices[last].media_handle == first.media_handle &&
               slices[last].temporal_index == slices[last - 1].temporal_index + 1 &&
               !window.jobs.contains(last) && !ready(slices[last]))
            ++last;
        auto job            = std::make_shared<VisionJob>();
        job->end            = last;
        TaskPool::Task task = [job, materializer,
                               work  = std::vector(slices.begin() + i, slices.begin() + last),
                               guard = req.multimodal_host_guard, wake = wake_media] {
            const auto cancelled = [&] { return job->cancelled.load(); };
            try {
                if (!cancelled()) materializer->materialize_slices(work, cancelled);
            } catch (const std::exception& ex) {
                job->error = std::string("Preparing vision inputs failed: ") + ex.what();
            } catch (...) { job->error = "Preparing vision inputs failed"; }
            job->done.store(true, std::memory_order_release);
            wake();
        };
        if (media_pool->try_enqueue(task) != EnqueueResult::Accepted) {
            window.checked_frontier.reset();
            break;
        }
        window.jobs.emplace(i, std::move(job));
        i = last;
    }
    req.phase = waiting ? RequestPhase::PreparingVision : RequestPhase::Prefilling;
}

void EngineCore::Impl::expire_pending() {
    if (!config.pending_queue_timeout_ns || !pending_count) return;
    // Promotion can return requests to the front in a different arrival order.
    SmallVector<model::RequestId, 8> expired;
    for (const auto& rep : replicas) {
        for (auto id : rep.pending_queue) {
            const auto& req = requests.at(id);
            if (!req.admitted && cycle_time_ns > req.arrival_ns &&
                cycle_time_ns - req.arrival_ns >= config.pending_queue_timeout_ns)
                expired.push_back(id);
        }
    }
    for (auto id : expired)
        finish_request_by_id(id, FinishReason::Error, 0, "pending request queue timeout",
                             RequestErrorKind::QueueTimeout);
}

void EngineCore::Impl::admit_requests() {
    if (paused || pending_role.has_value()) return;
    for (auto& rep : replicas) {
        if (rep.prefill_frozen && rep.recovery_queue.empty()) {
            const auto cap            = rep.store->capacity();
            const std::size_t min_buf = std::max<std::size_t>(
                config.model_spec.context_schema.device_paged_bytes_per_block * 2, std::size_t{1});
            if (rep.active_ids.empty() || cap.device.avail_bytes >= min_buf) {
                rep.prefill_frozen = false;
            }
        }
        while (rep.active_ids.size() < effective_max_batch && !rep.recovery_queue.empty()) {
            if (!admit_one_from_queue(rep, rep.recovery_queue)) break;
        }
        if (rep.prefill_frozen) continue;
        while (rep.active_ids.size() < effective_max_batch && !rep.pending_queue.empty()) {
            if (!admit_one_from_queue(rep, rep.pending_queue)) break;
        }
    }
}

} // namespace ninfer::engine
