#include "engine_internal.h"

namespace ninfer::engine {

void EngineCore::Impl::release_req_vision_slice(ReplicaState& rep, RequestRecord& req,
                                                std::size_t slice_idx, bool emit_release) {
    const auto it = req.pinned_vision_slices.find(slice_idx);
    if (it == req.pinned_vision_slices.end()) return;
    const Hash128 key = it->second;
    req.pinned_vision_slices.erase(it);
    const auto pit = rep.active_vision_pins.find(key);
    if (pit == rep.active_vision_pins.end()) return;
    if (pit->second.refcount > 1U) {
        --pit->second.refcount;
        return;
    }
    rep.active_vision_tokens = rep.active_vision_tokens >= pit->second.aligned_tokens
                                   ? (rep.active_vision_tokens - pit->second.aligned_tokens)
                                   : 0U;
    rep.active_vision_pins.erase(pit);
    if (emit_release) { rep.pending_vision_releases.push_back(key); }
}

void EngineCore::Impl::release_all_req_vision_pins(ReplicaState& rep, RequestRecord& req,
                                                   bool emit_release) {
    if (req.pinned_vision_slices.empty()) return;
    std::vector<std::size_t> idxs;
    idxs.reserve(req.pinned_vision_slices.size());
    for (const auto& [si, key] : req.pinned_vision_slices) {
        (void)key;
        idxs.push_back(si);
    }
    for (std::size_t si : idxs) { release_req_vision_slice(rep, req, si, emit_release); }
}

void EngineCore::Impl::release_consumed_req_vision_pins(ReplicaState& rep, RequestRecord& req,
                                                        std::uint32_t through) {
    if (req.pinned_vision_slices.empty()) return;
    std::vector<std::size_t> done;
    for (const auto& [si, key] : req.pinned_vision_slices) {
        (void)key;
        if (si < req.multimodal_slices.size()) {
            const auto& sl = req.multimodal_slices[si];
            if (sl.token_position + sl.token_count <= through) { done.push_back(si); }
        }
    }
    for (std::size_t si : done) { release_req_vision_slice(rep, req, si, /*emit_release=*/true); }
}

context::ReclaimResult
EngineCore::Impl::try_evict_cold(ReplicaState& rep, std::size_t target_bytes,
                                 std::span<const context::NodeId> protected_path,
                                 context::StorageTier tier) {
    const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));
    return rep.store->reclaim_for_allocation(tier, target_bytes, protected_path, fence);
}

EngineCore::Impl::TailAllocation EngineCore::Impl::ensure_tail_blocks(
    ReplicaState& rep, RequestRecord& req, std::uint32_t target_blocks, bool optimistic,
    context::ContextStepPatch* dst_patch, std::vector<context::ContextStepPatch>* dst_cp) {
    if (block_tokens == 0 || req.seq_id == context::kInvalidId) return TailAllocation::Ready;
    for (std::size_t c = 0; c <= req.cp_seq_ids.size(); ++c) {
        auto& store    = *rep.cp_stores[c];
        const auto seq = c ? req.cp_seq_ids[c - 1] : req.seq_id;
        if (seq == context::kInvalidId) continue;
        auto* patch = c ? (dst_cp ? &(*dst_cp)[c] : &rep.cp_pending_patches[c])
                        : (dst_patch ? dst_patch : &rep.pending_patch);
        for (std::uint32_t t = 0; t < store.schema().track_count(); ++t) {
            while (store.sequence_total_blocks(seq, t) < target_blocks) {
                if (store.allocate_tail_block(seq, t, patch)) continue;
                if (optimistic) return TailAllocation::Deferred;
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
                    return TailAllocation::Deferred;
                if (result == context::ReclaimResult::Exhausted) return TailAllocation::Exhausted;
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

    remove_active_id(rep, victim_id);
    const auto rel_fence = current_compute_fence(fence_step);
    release_all_req_vision_pins(rep, *victim, /*emit_release=*/true);
    clear_rolling_tail_on_release(rep, *victim, /*preserve_as_durable=*/true, rel_fence);
    victim->pending_state_freezes.clear();
    victim->pending_spec_capture.reset();

    if (victim->seq_id != context::kInvalidId) {
        const context::SequenceId old_seq = victim->seq_id;
        rep.store->release_sequence(old_seq, rel_fence);
        victim->seq_id = context::kInvalidId;
        backend.on_release_sequence(rep.replica_id, old_seq);
    }
    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= victim->cp_seq_ids.size(); ++c) {
        if (victim->cp_seq_ids[c - 1] != context::kInvalidId) {
            rep.cp_stores[c]->release_sequence(victim->cp_seq_ids[c - 1], rel_fence);
        }
    }
    victim->cp_seq_ids.clear();
    // Release the imported KV binding but keep tokens[prompt_len:] for exact recovery.
    victim->imported_from_pd       = false;
    victim->table_row              = context::kInvalidIndex;
    victim->kv_computed_tokens     = 0;
    victim->kv_scheduled_tokens    = 0;
    victim->replay_tokens_pending  = 0;
    victim->published_blocks       = 0;
    victim->last_prefix_key        = context::PrefixKey{};
    victim->capture_plan.clear();
    victim->next_capture_idx       = 0;
    victim->last_ckpt_blocks       = 0;
    ++victim->preemption_count;
    victim->high_priority_recovery = true;
    victim->phase                  = RequestPhase::PreemptedRecovery;
    advance_all_cp_epochs(rep);

    rep.recovery_queue.push_front(victim_id);
    rep.prefill_frozen = true;
    return victim_id;
}

bool EngineCore::Impl::start_async_promote_for_request(ReplicaState& rep, RequestRecord& req,
                                                       const context::PrefixMatch& match) {
    struct TargetItem {
        context::NodeId nid;
        context::MigrationTarget target;
    };
    std::vector<TargetItem> needed;
    const std::uint32_t tc = rep.store->schema().track_count();
    for (std::uint32_t b = 0; b < match.matched_blocks; ++b) {
        if (!rep.store->owns_block(b)) continue;
        const context::NodeId nid = match.node_ids[b];
        bool needs_kv             = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tspec = rep.store->schema().paged_tracks[t].spec;
            if (tspec.residency != context::TrackResidency::DeviceResident) continue;
            if (tspec.sliding_window_blocks > 0 &&
                b + tspec.sliding_window_blocks < match.matched_blocks) {
                continue;
            }
            if (!rep.store->node_block(nid, t, context::StorageTier::Device).has_value() &&
                rep.store->node_block(nid, t, context::StorageTier::Host).has_value()) {
                needs_kv = true;
                break;
            }
        }
        if (needs_kv) needed.push_back(TargetItem{nid, context::MigrationTarget::PagedBlock});
    }
    if (match.checkpoint_node.has_value() && match.checkpoint_tier == context::StorageTier::Host) {
        const context::NodeId cid = *match.checkpoint_node;
        if (!rep.store->node_checkpoint(cid, context::StorageTier::Device).has_value() &&
            rep.store->node_checkpoint(cid, context::StorageTier::Host).has_value()) {
            needed.push_back(TargetItem{cid, context::MigrationTarget::StateCheckpoint});
        }
    }
    if (needed.empty()) return false;

    std::vector<context::MigrationId> newly_started;
    FlatSet<context::MigrationId> all_waited;
    all_waited.reserve(needed.size());
    std::vector<context::TransferCopy> copies;
    std::size_t new_bytes = 0;

    auto abort_new = [&]() {
        for (const context::MigrationId mid : newly_started) {
            rep.store->abort_promote_to_device(mid);
        }
    };

    for (const auto& item : needed) {
        // Coalesce onto an already in-flight promote of the exact same Radix node (0 duplicate H2D!).
        if (const auto existing = rep.store->active_promote_migration(item.nid, item.target)) {
            all_waited.insert(*existing);
            ++stats.host_promotions_coalesced;
            continue;
        }
        auto plan = rep.store->begin_promote_to_device(item.nid, item.target);
        if (!plan.has_value()) {
            const std::size_t evict_b = (item.target == context::MigrationTarget::StateCheckpoint &&
                                         rep.store->schema().state_image.has_value())
                                            ? rep.store->schema().state_image->slab_bytes
                                            : rep.store->schema().device_paged_bytes_per_block;
            if (try_evict_cold(rep, evict_b, match.node_ids) == context::ReclaimResult::Retry)
                plan = rep.store->begin_promote_to_device(item.nid, item.target);
        }
        if (!plan.has_value()) {
            abort_new();
            return false;
        }
        for (const auto& cp : plan->copies) {
            new_bytes += cp.bytes;
            copies.push_back(cp);
        }
        newly_started.push_back(plan->id);
        all_waited.insert(plan->id);
    }

    if (all_waited.empty()) return false;

    req.phase              = RequestPhase::Promoting;
    req.waiting_migrations = std::move(all_waited);
    rep.promoting_ids.push_back(req.id);
    for (const context::MigrationId mid : req.waiting_migrations) {
        rep.migration_waiters[mid].push_back(req.id);
    }

    if (!newly_started.empty()) {
        rep.promoting_reserved_bytes += new_bytes;

        PendingHostTransfer xfer;
        xfer.transfer_id = next_host_transfer_id++;
        xfer.is_promote  = true;
        xfer.replica_idx = req.local_replica_idx;
        xfer.migration_ids = newly_started;
        xfer.copies      = std::move(copies);
        xfer.total_bytes = new_bytes;

        ActiveHostTransfer act;
        act.transfer_id   = xfer.transfer_id;
        act.is_promote    = true;
        act.replica_idx   = req.local_replica_idx;
        act.migration_ids = std::move(newly_started);
        act.total_bytes   = new_bytes;

        active_host_transfers.emplace(act.transfer_id, std::move(act));
        outgoing_host_transfers.push_back(std::move(xfer));
        ++rep.inflight_promotions;
        ++stats.host_promotions_started;
    }
    return true;
}

bool EngineCore::Impl::finish_if_import_terminated(RequestRecord& req) {
    if (req.pd_first_token && req.tokens.size() == req.prompt_len) {
        if (const auto* error = req.try_grammar_token(*req.pd_first_token)) {
            finish_request_by_id(req.id, FinishReason::Error,
                                 safe_fence_for_replica(req.replica_id), error);
            return true;
        }
        if (req.grammar) req.grammar->confirm();
        req.tokens.push_back(*req.pd_first_token);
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

        auto& keys = req.prefix_keys;
        if (keys.empty() && config.enable_prefix_cache && block_tokens &&
            req.prompt_len >= block_tokens) {
            const std::span<const TokenId> prompt_span(req.tokens.data(), req.prompt_len);
            keys = rep.store->compute_prefix_keys(ns, prompt_span, req.mm_tags);
        }
        auto compute_match = [&](bool allow_host) -> context::PrefixMatch {
            if (keys.empty()) return {};
            std::span<const context::PrefixKey> query = keys;
            if (!req.imported_from_pd &&
                static_cast<std::size_t>(keys.size()) * block_tokens >= req.prompt_len) {
                query = query.subspan(0, query.size() - 1);
            }
            return query.empty() ? context::PrefixMatch{}
                                 : rep.store->match_prefix(query, allow_host);
        };

        const bool host_enabled =
            !config.context_config.shared_physical_memory &&
            rep.store->capacity().host.usable_bytes > 0;
        context::PrefixMatch match = compute_match(/*allow_host=*/host_enabled);

        // Cost-aware async Host Promote gate (zero synchronous PromoteH2D blocking compute!).
        if (match.host_promote_bytes > 0) {
            if (should_use_host_match(rep, match)) {
                if (start_async_promote_for_request(rep, req, match)) {
                    q.pop_front();
                    return true;
                }
            } else {
                ++stats.host_promotions_skipped_cost;
            }
            // Fall back cleanly to Device-only match (0 bytes H2D).
            match = compute_match(/*allow_host=*/false);
        }

        context::AdmissionDemand demand;
        demand.need_state_slot =
            rep.store->schema().has_state_image() && !match.checkpoint_node.has_value();
        // can_admit already counts evictable storage. Eviction cannot create a
        // table row or turn a genuine capacity deficit into a viable admission.
        if (!rep.store->can_admit(demand)) return wait_for_capacity();

        context::ContextStepPatch admit_patch;
        std::vector<context::ContextStepPatch> cp_admit_patches(rep.cp_stores.size());

        const context::SequenceId seq_id = rep.store->create_sequence();
        auto attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
        while (!attach) {
            const auto& schema = rep.store->schema();
            const auto need    = schema.state_image && !match.checkpoint_node
                                     ? schema.state_image->slab_bytes
                                     : schema.device_paged_bytes_per_block;
            auto result        = try_evict_cold(rep, need, match.node_ids);
            if (result == context::ReclaimResult::Exhausted && !match.node_ids.empty()) {
                result = try_evict_cold(rep, need);
                if (result == context::ReclaimResult::Retry)
                    match = compute_match(/*allow_host=*/false);
            }
            if (result != context::ReclaimResult::Retry) break;
            attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
        }
        if (!attach) {
            rep.store->release_sequence(seq_id);
            return wait_for_capacity();
        }

        q.pop_front();
        req.seq_id = seq_id;
        req.cp_seq_ids.clear();
        for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
            const auto cseq = rep.cp_stores[c]->create_sequence();
            context::PrefixMatch cm{};
            if (match.matched_blocks) {
                cm = rep.cp_stores[c]->match_prefix(
                    std::span<const context::PrefixKey>(keys).first(match.matched_blocks), false);
            }
            (void)rep.cp_stores[c]->attach_prefix(cseq, cm, &cp_admit_patches[c]);
            req.cp_seq_ids.push_back(cseq);
        }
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
            const auto rel_fence = current_compute_fence(rep.completed_epochs.compute_epoch);
            rep.store->release_sequence(seq_id, rel_fence);
            for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                    rep.cp_stores[c]->release_sequence(req.cp_seq_ids[c - 1], rel_fence);
                }
            }
            req.cp_seq_ids.clear();
            req.seq_id = context::kInvalidId;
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

        // Commit the admission only once its initial writable tail is secured.
        req.table_row               = attach->table_row;
        req.penalties_reset_pending = true;
        req.published_blocks        = match.matched_blocks;
        req.replay_tokens_pending = match.exact_replay_tokens;
        req.last_prefix_key =
            (match.matched_blocks > 0 && match.matched_blocks <= keys.size())
                ? keys[match.matched_blocks - 1]
                : context::PrefixKey{};
        // Active rows only need the rolling key. Release the admission scratch now.
        req.prefix_keys          = std::vector<context::PrefixKey>{};
        req.kv_computed_tokens   = cached;
        req.kv_scheduled_tokens  = cached;
        req.cached_prompt_tokens = std::min(req.prompt_len, cached);
        if (req.imported_from_pd) {
            if (finish_if_import_terminated(req)) continue;
        } else {
            stats.reused_prompt_tokens += req.cached_prompt_tokens;
        }
        const auto prefill_end = req.imported_from_pd ? req.prompt_len : req.total_tokens();
        req.phase = (cached < prefill_end || req.replay_tokens_pending > 0)
                        ? RequestPhase::Prefilling
                        : RequestPhase::Decoding;
        build_capture_plan(rep, req, match);
        append_step_patch(rep.pending_patch, admit_patch);
        for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
            append_step_patch(rep.cp_pending_patches[c], cp_admit_patches[c]);
        }
        rep.active_ids.push_back(id);
        return true;
    }
    return false;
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
