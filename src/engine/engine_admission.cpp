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

void EngineCore::Impl::release_consumed_req_vision_pins(ReplicaState& rep, RequestRecord& req) {
    if (req.pinned_vision_slices.empty()) return;
    std::vector<std::size_t> done;
    for (const auto& [si, key] : req.pinned_vision_slices) {
        (void)key;
        if (si < req.multimodal_slices.size()) {
            const auto& sl = req.multimodal_slices[si];
            if (sl.token_position + sl.token_count <= req.kv_computed_tokens) {
                done.push_back(si);
            }
        }
    }
    for (std::size_t si : done) { release_req_vision_slice(rep, req, si, /*emit_release=*/true); }
}

std::size_t EngineCore::Impl::try_evict_cold(ReplicaState& rep, std::size_t target_bytes,
                                             std::span<const context::NodeId> excluded_nodes,
                                             context::StorageTier tier) {
    const auto fence        = current_compute_fence(safe_fence_for_replica(rep.replica_id));
    const std::size_t freed = rep.store->evict_to_free(tier, target_bytes, excluded_nodes, fence);
    for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
        (void)rep.cp_stores[c]->evict_to_free(tier, target_bytes, {}, fence);
    }
    advance_all_cp_epochs(rep);
    return freed;
}

bool EngineCore::Impl::ensure_tail_blocks(ReplicaState& rep, RequestRecord& req,
                                          std::uint32_t target_blocks,
                                          context::ContextStepPatch* dst_patch,
                                          std::vector<context::ContextStepPatch>* dst_cp) {
    if (block_tokens == 0 || req.seq_id == context::kInvalidId) return true;
    context::ContextStepPatch* patch = dst_patch ? dst_patch : &rep.pending_patch;
    const std::uint32_t tc           = rep.store->schema().track_count();
    for (std::uint32_t t = 0; t < tc; ++t) {
        while (rep.store->sequence_total_blocks(req.seq_id, t) < target_blocks) {
            if (rep.store->allocate_tail_block(req.seq_id, t, patch).has_value()) {
                for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size();
                     ++c) {
                    if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                        context::ContextStepPatch* cp_p =
                            (dst_cp && c < dst_cp->size()) ? &(*dst_cp)[c]
                                                           : &rep.cp_pending_patches[c];
                        (void)rep.cp_stores[c]->allocate_tail_block(req.cp_seq_ids[c - 1], t, cp_p);
                    }
                }
                continue;
            }
            const auto tier =
                rep.store->schema().paged_tracks[t].spec.residency ==
                        context::TrackResidency::HostDirect
                    ? context::StorageTier::Host
                    : context::StorageTier::Device;
            const std::size_t need =
                std::max(rep.store->schema().paged_tracks[t].slab_bytes, context::kChunkBytes);
            (void)try_evict_cold(rep, need, {}, tier);
            if (rep.store->allocate_tail_block(req.seq_id, t, patch).has_value()) {
                for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size();
                     ++c) {
                    if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                        context::ContextStepPatch* cp_p =
                            (dst_cp && c < dst_cp->size()) ? &(*dst_cp)[c]
                                                           : &rep.cp_pending_patches[c];
                        (void)rep.cp_stores[c]->allocate_tail_block(req.cp_seq_ids[c - 1], t, cp_p);
                    }
                }
                continue;
            }
            return false;
        }
    }
    return true;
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
    std::vector<context::MigrationId> all_waited;
    std::vector<context::TransferCopy> copies;
    std::size_t new_bytes = 0;
    std::vector<std::pair<context::MigrationId, std::size_t>> new_mig_bytes;

    auto abort_new = [&]() {
        for (const context::MigrationId mid : newly_started) {
            rep.store->abort_promote_to_device(mid);
        }
    };

    for (const auto& item : needed) {
        // Coalesce onto an already in-flight promote of the exact same Radix node (0 duplicate H2D!).
        if (const auto existing = rep.store->active_promote_migration(item.nid, item.target)) {
            all_waited.push_back(*existing);
            ++stats.host_promotions_coalesced;
            continue;
        }
        auto plan = rep.store->begin_promote_to_device(item.nid, item.target);
        if (!plan.has_value()) {
            const std::size_t evict_b =
                (item.target == context::MigrationTarget::StateCheckpoint &&
                 rep.store->schema().state_image.has_value())
                    ? rep.store->schema().state_image->slab_bytes * 2
                    : context::kChunkBytes * 2;
            (void)try_evict_cold(rep, evict_b, match.node_ids, context::StorageTier::Device);
            plan = rep.store->begin_promote_to_device(item.nid, item.target);
        }
        if (!plan.has_value()) {
            abort_new();
            return false;
        }
        std::size_t mb = 0;
        for (const auto& cp : plan->copies) {
            mb += cp.bytes;
            copies.push_back(cp);
        }
        newly_started.push_back(plan->id);
        all_waited.push_back(plan->id);
        new_mig_bytes.emplace_back(plan->id, mb);
        new_bytes += mb;
    }

    if (all_waited.empty()) return false;

    req.phase              = RequestPhase::Promoting;
    req.waiting_migrations = all_waited;
    rep.promoting_ids.push_back(req.id);
    for (const context::MigrationId mid : all_waited) {
        migration_waiters[mid].push_back(req.id);
    }

    if (!newly_started.empty()) {
        for (const auto& [mid, mb] : new_mig_bytes) {
            promote_migration_bytes[mid] = mb;
        }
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
        std::vector<context::PrefixKey> keys;
        auto compute_match = [&](bool allow_host) -> context::PrefixMatch {
            if (!config.enable_prefix_cache || block_tokens == 0 || req.tokens.empty()) {
                return {};
            }
            const std::span<const TokenId> prompt_span(req.tokens.data(), req.prompt_len);
            keys = rep.store->compute_prefix_keys(ns, prompt_span, req.mm_tags);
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
        if (!rep.store->can_admit(demand)) {
            (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
            if (!rep.store->can_admit(demand)) return false;
        }

        context::ContextStepPatch admit_patch;
        std::vector<context::ContextStepPatch> cp_admit_patches(rep.cp_stores.size());

        const context::SequenceId seq_id = rep.store->create_sequence();
        auto attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
        if (!attach.has_value()) {
            admit_patch.clear();
            (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
            attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
            if (!attach.has_value() && !match.node_ids.empty()) {
                admit_patch.clear();
                (void)try_evict_cold(rep, context::kChunkBytes * 2);
                match  = compute_match(/*allow_host=*/false);
                attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
            }
        }
        if (!attach.has_value()) {
            rep.store->release_sequence(
                seq_id, current_compute_fence(rep.completed_epochs.compute_epoch));
            return false;
        }

        q.pop_front();
        req.seq_id = seq_id;
        req.cp_seq_ids.clear();
        for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
            const auto cseq  = rep.cp_stores[c]->create_sequence();
            const auto ckeys = (config.enable_prefix_cache && block_tokens > 0 && !req.tokens.empty())
                                   ? rep.cp_stores[c]->compute_prefix_keys(
                                         ns, std::span<const TokenId>(req.tokens.data(), req.prompt_len),
                                         req.mm_tags)
                                   : std::vector<context::PrefixKey>{};
            context::PrefixMatch cm{};
            if (!ckeys.empty()) {
                const std::size_t qn = std::min<std::size_t>(ckeys.size(), match.matched_blocks);
                if (qn > 0) {
                    cm = rep.cp_stores[c]->match_prefix(
                        std::span<const context::PrefixKey>(ckeys.data(), qn), false);
                }
            }
            (void)rep.cp_stores[c]->attach_prefix(cseq, cm, &cp_admit_patches[c]);
            req.cp_seq_ids.push_back(cseq);
        }
        req.table_row               = attach->table_row;
        req.penalties_reset_pending = true;
        req.published_blocks        = match.matched_blocks;
        req.replay_tokens_pending = match.exact_replay_tokens;
        req.last_prefix_key =
            (match.matched_blocks > 0 && match.matched_blocks <= keys.size())
                ? keys[match.matched_blocks - 1]
                : context::PrefixKey{};
        if (req.imported_from_pd) {
            const std::uint32_t matched_toks = match.matched_blocks * block_tokens;
            req.kv_computed_tokens =
                std::min<std::uint32_t>(req.prompt_len, std::max(matched_toks, req.pd_imported_tokens));
            req.kv_scheduled_tokens  = req.kv_computed_tokens;
            req.cached_prompt_tokens = req.kv_computed_tokens;
            if (req.pd_first_token.has_value() && req.tokens.size() == req.prompt_len) {
                req.tokens.push_back(*req.pd_first_token);
                if (req.grammar) {
                    req.grammar->accept(*req.pd_first_token);
                    req.grammar->confirm();
                }
            }
            req.phase = (req.kv_computed_tokens < req.prompt_len || req.replay_tokens_pending > 0)
                            ? RequestPhase::Prefilling
                            : RequestPhase::Decoding;
        } else {
            req.kv_computed_tokens   = match.matched_blocks * block_tokens;
            req.kv_scheduled_tokens  = req.kv_computed_tokens;
            req.cached_prompt_tokens = std::min<std::uint32_t>(req.prompt_len, req.kv_computed_tokens);
            stats.reused_prompt_tokens += req.cached_prompt_tokens;
            req.phase = (req.kv_computed_tokens < req.total_tokens() || req.replay_tokens_pending > 0)
                            ? RequestPhase::Prefilling
                            : RequestPhase::Decoding;
        }

        // Build high-value CapturePlan (System/Tools + Radix forks + confirmed repeats + SparseStride).
        build_capture_plan(rep, req, match);

        const std::uint32_t init_needed = ceil_blocks(
            std::min<std::uint32_t>(
                req.total_tokens(),
                req.kv_computed_tokens + config.scheduler.max_prefill_tokens_per_step),
            block_tokens);
        if (!ensure_tail_blocks(rep, req, init_needed, &admit_patch, &cp_admit_patches)) {
            const auto rel_fence = current_compute_fence(rep.completed_epochs.compute_epoch);
            rep.store->release_sequence(seq_id, rel_fence);
            for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                    rep.cp_stores[c]->release_sequence(req.cp_seq_ids[c - 1], rel_fence);
                }
            }
            req.cp_seq_ids.clear();
            req.seq_id               = context::kInvalidId;
            req.kv_computed_tokens   = 0;
            req.kv_scheduled_tokens  = 0;
            req.cached_prompt_tokens = 0;
            req.published_blocks     = 0;
            req.table_row            = context::kInvalidIndex;
            req.capture_plan.clear();
            if (rep.active_ids.empty() && flight_window.empty()) {
                finish_request_by_id(id, FinishReason::Error,
                                     safe_fence_for_replica(rep.replica_id),
                                     "Request exceeds available KV cache capacity");
                continue;
            }
            q.push_front(id);
            return false;
        }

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
