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
    remove_active_id(rep, req.id);
    const auto rel_fence = current_compute_fence(fence_step);
    release_all_req_vision_pins(rep, req, /*emit_release=*/true);
    clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/true, rel_fence);
    release_sequences(rep, req, rel_fence);
    // Release the imported KV binding but keep tokens[prompt_len:] for exact recovery.
    req.imported_from_pd       = false;
    req.pd_imported_tokens     = 0;
    req.pd_first_token.reset();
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
    const ReplicaState& rep, std::span<const context::PrefixKey> keys, bool allow_host) const {
    ShardMatches matches(rep.cp_stores.size());
    // Clipping to the shortest path can invalidate another owner's checkpoint or SWA
    // window. Descend until every shard can attach at exactly the same frontier.
    auto limit = keys.size();
    for (;;) {
        bool aligned = true;
        for (std::size_t c = 0; c < matches.size(); ++c) {
            auto& m = matches[c];
            if (m.matched_blocks == limit) continue;
            m = rep.cp_stores[c]->match_prefix(keys.first(limit), allow_host);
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
        common.exact_replay_tokens = std::max(common.exact_replay_tokens, m.exact_replay_tokens);
    }
    if (common.exact_replay_tokens) {
        for (auto& m : matches) m.checkpoint_node.reset();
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
                                      ? store.schema().state_image->slab_bytes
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
        auto matches = match_shards(rep, query, host_enabled);
        if (matches.front().host_promote_bytes) {
            if (should_use_host_match(rep, matches.front())) {
                if (start_async_promote_for_request(rep, req, matches)) {
                    q.pop_front();
                    return true;
                }
            } else {
                ++stats.host_promotions_skipped_cost;
            }
            matches = match_shards(rep, query, false);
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
            const auto need = demand.need_state_slot ? store.schema().state_image->slab_bytes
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
            matches = match_shards(rep, query, false);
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

        // Commit the admission only once its initial writable tail is secured.
        req.table_row               = rep.store->table_row(req.seq_id);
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
