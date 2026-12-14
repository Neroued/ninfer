#include "engine_internal.h"

namespace ninfer::engine {

std::uint32_t
EngineCore::Impl::effective_sparse_stride_blocks(const ReplicaState& rep) const noexcept {
    if (config.checkpoint_interval_blocks > 0) return config.checkpoint_interval_blocks;
    if (config.cache_policy.sparse_stride_blocks > 0) {
        return config.cache_policy.sparse_stride_blocks;
    }
    const auto& sc = rep.store->schema();
    if (!sc.state_image.has_value() || sc.device_paged_bytes_per_block == 0) return 32U;
    // Physical byte-ratio stride: 0.5 * (state_slab_bytes / kv_block_bytes), clamped [16, 64].
    const double ratio = static_cast<double>(sc.state_image->slab_bytes) /
                         static_cast<double>(sc.device_paged_bytes_per_block);
    const auto raw = static_cast<std::uint32_t>(std::lround(ratio * 0.5));
    return std::clamp<std::uint32_t>(raw, 16U, 64U);
}

void EngineCore::Impl::build_capture_plan(const ReplicaState& rep, RequestRecord& req,
                                          const context::PrefixMatch& match) const {
    req.capture_plan.clear();
    req.next_capture_idx = 0;
    req.last_ckpt_blocks = match.matched_blocks;

    if (!config.enable_prefix_cache || !has_durable_fixed_state || block_tokens == 0) return;

    const std::uint32_t prompt_full_blocks =
        req.prompt_len > 1U ? ((req.prompt_len - 1U) / block_tokens) : 0U;
    if (prompt_full_blocks <= match.matched_blocks) return;

    // Collect deduplicated map: block_index -> highest CheckpointTier.
    FlatMap<std::uint32_t, context::CheckpointTier> anchors;
    auto add_anchor = [&](std::uint32_t blk, context::CheckpointTier tier) {
        if (blk < match.matched_blocks || blk >= prompt_full_blocks) return;
        auto it = anchors.find(blk);
        if (it == anchors.end()) {
            anchors.emplace(blk, tier);
        } else if (static_cast<std::uint8_t>(tier) > static_cast<std::uint8_t>(it->second)) {
            it->second = tier;
        }
    };

    // 1. Tier A (SharedAnchor): System/Tools end boundaries (down-aligned to complete block).
    std::vector<std::uint32_t> sem_blocks;
    sem_blocks.reserve(req.semantic_boundaries.size());
    for (const auto& sb : req.semantic_boundaries) {
        if (sb.token_offset < block_tokens) continue;
        const std::uint32_t blk = (sb.token_offset / block_tokens) - 1U;
        if (blk < prompt_full_blocks) {
            sem_blocks.push_back(blk);
            if (sb.is_system_or_tools_end) {
                add_anchor(blk, context::CheckpointTier::SharedAnchor);
            }
        }
    }
    std::ranges::sort(sem_blocks);
    sem_blocks.erase(std::unique(sem_blocks.begin(), sem_blocks.end()), sem_blocks.end());

    // 2. Tier A (SharedAnchor): Radix fork hotspots + confirmed repeat shared KV tip!
    for (const std::uint32_t fb : match.fork_hint_blocks) {
        add_anchor(fb, context::CheckpointTier::SharedAnchor);
    }
    if (match.raw_kv_blocks > match.matched_blocks) {
        // Exact deepest KV block already present in Radix without a checkpoint:
        // confirms this prefix is genuinely reused -> promote it to SharedAnchor on the 2nd hit!
        const std::uint32_t tip_blk = match.raw_kv_blocks - 1U;
        if (tip_blk < prompt_full_blocks) {
            add_anchor(tip_blk, context::CheckpointTier::SharedAnchor);
        }
    }

    // 3. Tier B (TurnAnchor): Explicit rewrite_recovery_frontier (non-preserve-thinking strip only).
    if (req.rewrite_recovery_frontier.has_value() &&
        *req.rewrite_recovery_frontier >= block_tokens) {
        const std::uint32_t rblk = (*req.rewrite_recovery_frontier / block_tokens) - 1U;
        add_anchor(rblk, context::CheckpointTier::TurnAnchor);
    }

    // Sort deterministic high-value anchors.
    std::vector<PlannedCapture> high_anchors;
    high_anchors.reserve(anchors.size());
    for (const auto& [b, t] : anchors) high_anchors.push_back(PlannedCapture{b, t});
    std::ranges::sort(high_anchors, [](const PlannedCapture& a, const PlannedCapture& b) {
        return a.block_index < b.block_index;
    });

    // 4. Tier C (SparseStride): Fill long unanchored gaps (> stride) with semantic-snapped
    //    periodic anchors (v1 capture_policy +-stride/4 snap, skip if next anchor <= stride/2).
    //    Note: NEVER splits short cold prompt tails (0 cold TTFT penalty!).
    const std::uint32_t stride = effective_sparse_stride_blocks(rep);
    if (stride > 0) {
        const std::uint32_t snap_radius = stride / 4U;
        const std::uint32_t skip_margin = stride / 2U;

        std::uint32_t last_saved_cnt = match.matched_blocks; // 1-based block count
        std::size_t ha_idx           = 0;

        auto fill_gap = [&](std::uint32_t gap_end_cnt, bool has_anchor_at_end) {
            while (last_saved_cnt + stride <= gap_end_cnt) {
                const std::uint32_t target_cnt = last_saved_cnt + stride;
                if (has_anchor_at_end && gap_end_cnt <= target_cnt + skip_margin) break;
                const std::uint32_t target_blk = target_cnt - 1U;
                std::uint32_t chosen_blk       = target_blk;

                // Snap to nearest semantic boundary within +-stride/4.
                if (snap_radius > 0 && !sem_blocks.empty()) {
                    const std::uint32_t lo =
                        target_blk > snap_radius ? (target_blk - snap_radius) : 0U;
                    const std::uint32_t hi =
                        std::min<std::uint32_t>(target_blk + snap_radius, gap_end_cnt - 1U);
                    std::uint32_t best_dist = UINT32_MAX;
                    for (auto it = std::ranges::lower_bound(sem_blocks, lo);
                         it != sem_blocks.end() && *it <= hi; ++it) {
                        if (*it < last_saved_cnt) continue;
                        const std::uint32_t d =
                            *it >= target_blk ? (*it - target_blk) : (target_blk - *it);
                        if (d < best_dist) {
                            best_dist  = d;
                            chosen_blk = *it;
                        }
                    }
                }
                add_anchor(chosen_blk, context::CheckpointTier::SparseStride);
                last_saved_cnt = chosen_blk + 1U;
            }
        };

        while (ha_idx < high_anchors.size()) {
            const std::uint32_t anchor_cnt = high_anchors[ha_idx].block_index + 1U;
            fill_gap(anchor_cnt, /*has_anchor_at_end=*/true);
            last_saved_cnt = std::max(last_saved_cnt, anchor_cnt);
            ++ha_idx;
        }
        fill_gap(prompt_full_blocks, /*has_anchor_at_end=*/false);
    }

    req.capture_plan.reserve(anchors.size());
    for (const auto& [b, t] : anchors) req.capture_plan.push_back(PlannedCapture{b, t});
    std::ranges::sort(req.capture_plan, [](const PlannedCapture& a, const PlannedCapture& b) {
        return a.block_index < b.block_index;
    });
}

std::uint32_t
EngineCore::Impl::next_prefill_capture_token(const RequestRecord& req,
                                             std::uint32_t from_tokens) const noexcept {
    if (!config.enable_prefix_cache || !has_durable_fixed_state || block_tokens == 0) return 0U;
    std::size_t idx = req.next_capture_idx;
    while (idx < req.capture_plan.size()) {
        const std::uint32_t cap_tok = (req.capture_plan[idx].block_index + 1U) * block_tokens;
        if (cap_tok > from_tokens) {
            return cap_tok < req.prompt_len ? cap_tok : 0U;
        }
        ++idx;
    }
    return 0U;
}

void EngineCore::Impl::populate_ple_lookahead(const ReplicaState& rep, const RequestRecord& req,
                                              model::SequenceStepWork& work) const {
    const auto begin  = work.token_offset + work.token_count;
    const bool replay = req.replay_tokens_pending != 0;
    const auto limit  = replay ? req.kv_computed_tokens : req.prompt_len;
    if (begin >= limit) return;
    auto end = begin + std::min(limit - begin, config.scheduler.max_prefill_tokens_per_step);
    if (!replay) {
        // The plan already spaces sparse captures from each reserved anchor. Skip the
        // current frontier even when publication is still waiting for this flight.
        const auto capture = next_prefill_capture_token(req, begin);
        if (capture) end = std::min(end, capture);
    }
    if (config.model_spec.vision_window_tokens && !req.multimodal_slices.empty()) {
        // Project just this row's consumed references. Shared keys remain charged until
        // the last user retires. The live reservation table changes only at commit.
        auto pins      = rep.active_vision_pins;
        auto available = config.model_spec.vision_window_tokens - rep.active_vision_tokens;
        for (const auto& [idx, key] : req.pinned_vision_slices) {
            const auto& slice = req.multimodal_slices[idx];
            if (slice.token_position + slice.token_count > begin) continue;
            const auto pin = pins.find(key);
            if (--pin->second.refcount == 0) {
                available += pin->second.aligned_tokens;
                pins.erase(pin);
            }
        }
        FlatSet<Hash128> reserved;
        end = limit_vision_window(req, begin, end, pins, reserved, available);
    }
    if (begin >= end) return;

    auto& hint        = work.ple_lookahead;
    hint.token_offset = begin;
    hint.token_count  = end - begin;
    // Every emitted row consumes at least one token, so only predecessor -2 can be absent.
    hint.ple_token_ids.reserve(hint.token_count + 2);
    if (begin == 1) hint.ple_token_ids.push_back(-1);
    hint.ple_token_ids.insert(hint.ple_token_ids.end(),
                              req.tokens.begin() + (begin > 1 ? begin - 2 : 0),
                              req.tokens.begin() + end);
}

std::optional<context::CheckpointTier>
EngineCore::Impl::planned_capture_tier_at_token(const RequestRecord& req,
                                                std::uint32_t token_boundary) const noexcept {
    if (!config.enable_prefix_cache || !has_durable_fixed_state || block_tokens == 0) {
        return std::nullopt;
    }
    if (token_boundary < block_tokens || (token_boundary % block_tokens) != 0U) {
        return std::nullopt;
    }
    const std::uint32_t target_blk = (token_boundary / block_tokens) - 1U;
    for (std::size_t idx = req.next_capture_idx; idx < req.capture_plan.size(); ++idx) {
        if (req.capture_plan[idx].block_index == target_blk) {
            return req.capture_plan[idx].tier;
        }
        if (req.capture_plan[idx].block_index > target_blk) break;
    }
    return std::nullopt;
}

std::optional<std::pair<context::CheckpointTier, bool>>
EngineCore::Impl::should_capture_decode_block(const ReplicaState& rep, const RequestRecord& req,
                                              std::uint32_t block_index) const noexcept {
    if (!config.enable_prefix_cache || !has_durable_fixed_state || block_tokens == 0) {
        return std::nullopt;
    }

    // 1. Explicit planned anchor (Prefill / fork / semantic).
    for (std::size_t i = req.next_capture_idx; i < req.capture_plan.size(); ++i) {
        if (req.capture_plan[i].block_index == block_index) {
            return std::make_pair(req.capture_plan[i].tier, false);
        }
        if (req.capture_plan[i].block_index > block_index) break;
    }

    const std::uint32_t block_cnt = block_index + 1U;
    const std::uint32_t stride    = effective_sparse_stride_blocks(rep);

    // 2. Durable SparseStride during long generation (or explicit checkpoint_interval_blocks).
    if (stride > 0 && block_cnt >= req.last_ckpt_blocks + stride) {
        return std::make_pair(context::CheckpointTier::SparseStride, false);
    }

    // 3. Capacity-gated adaptive Rolling Turn-Tail Anchor during Decode/Spec generation
    //    (guarantees 95-99% next-turn hit even when EOS stops mid-block, e.g. tok 1,350!).
    const std::uint32_t roll_base = config.cache_policy.rolling_tail_blocks;
    if (roll_base > 0 && req.kv_computed_tokens >= req.prompt_len) {
        const auto& sc = rep.store->schema();
        if (sc.state_image.has_value()) {
            const auto dev = rep.store->capacity().device;
            const std::size_t slab_b = sc.state_image->slab_bytes;
            const std::size_t budget = static_cast<std::size_t>(
                static_cast<double>(dev.usable_bytes) *
                std::clamp(config.cache_policy.rolling_state_budget_ratio, 0.05, 0.80));
            const std::size_t cached_state_b =
                (dev.state.evictable_slots + rep.active_rolling_slots) * slab_b;
            if (cached_state_b + slab_b <= budget &&
                dev.waterline_gap_bytes >= slab_b) {
                // Widen rolling interval gracefully as concurrency / state load grows.
                std::uint32_t eff_roll = roll_base;
                if (cached_state_b * 2U > budget || rep.active_ids.size() > 8U) {
                    eff_roll = std::max<std::uint32_t>(roll_base * 4U, 16U);
                }
                if (block_cnt >= req.last_ckpt_blocks + eff_roll) {
                    return std::make_pair(context::CheckpointTier::TurnAnchor, true);
                }
            }
        }
    }
    return std::nullopt;
}

void EngineCore::Impl::record_checkpoint_published(ReplicaState& rep, RequestRecord& req,
                                                   context::NodeId node_id,
                                                   std::uint32_t block_index, bool is_rolling,
                                                   context::RetirementFence fence) {
    ++stats.checkpoints_published;
    req.last_ckpt_blocks = std::max(req.last_ckpt_blocks, block_index + 1U);
    while (req.next_capture_idx < req.capture_plan.size() &&
           req.capture_plan[req.next_capture_idx].block_index <= block_index) {
        ++req.next_capture_idx;
    }

    if (is_rolling) {
        ++stats.rolling_tail_captures;
        // Replace previous temporary rolling slot so each active sequence holds <= 1 rolling slot.
        if (req.rolling_tail_node != context::kInvalidId && req.rolling_tail_node != node_id) {
            (void)rep.store->evict_node_checkpoint(req.rolling_tail_node,
                                                   context::StorageTier::Device, fence);
            if (rep.active_rolling_slots > 0) --rep.active_rolling_slots;
        }
        if (req.rolling_tail_node != node_id) {
            req.rolling_tail_node = node_id;
            ++rep.active_rolling_slots;
        }
    } else if (req.rolling_tail_node != context::kInvalidId && req.rolling_tail_node != node_id) {
        // A durable checkpoint superseded the older temporary rolling tail -> retire the temp one.
        (void)rep.store->evict_node_checkpoint(req.rolling_tail_node,
                                               context::StorageTier::Device, fence);
        req.rolling_tail_node = context::kInvalidId;
        if (rep.active_rolling_slots > 0) --rep.active_rolling_slots;
    }
}

void EngineCore::Impl::publish_completed_blocks(ReplicaState& rep, RequestRecord& req,
                                                model::StepId committed_step_id) {
    if (block_tokens == 0 || req.seq_id == context::kInvalidId) return;

    const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));

    if (config.enable_prefix_cache) {
        const std::uint32_t full_blocks = req.kv_computed_tokens / block_tokens;
        if (full_blocks > req.published_blocks) {
            const std::uint64_t ns =
                context::derive_prefix_namespace(req.namespace_id, weight_epoch, req.lora_id);
            const Hash128 abi       = rep.store->schema().kv_abi_fingerprint;
            const std::size_t limit = std::min<std::size_t>(req.kv_computed_tokens, req.tokens.size());

            while (req.published_blocks < full_blocks) {
                const std::uint32_t b = req.published_blocks;
                const std::size_t off = static_cast<std::size_t>(b) * block_tokens;
                if (off + block_tokens > limit) break;

                const std::span<const TokenId> blk_span(req.tokens.data() + off, block_tokens);
                req.last_prefix_key = context::compute_next_prefix_key(
                    req.last_prefix_key, b, blk_span, req.mm_tags, ns, abi);

                const auto pub = rep.store->publish_full_block(req.seq_id, b, req.last_prefix_key,
                                                               fence, &rep.pending_patch);

                bool published_ckpt_here = false;
                context::CheckpointTier ckpt_tier = context::CheckpointTier::TurnAnchor;
                bool ckpt_is_rolling              = false;

                // Path 1: ReplaySSM cross-boundary speculative capture (pre-folded before Commit!).
                if (has_durable_fixed_state && req.pending_spec_capture.has_value() &&
                    req.pending_spec_capture->step_id == committed_step_id &&
                    req.pending_spec_capture->target_block == b) {
                    const auto sc = *req.pending_spec_capture;
                    req.pending_spec_capture.reset();
                    if (rep.store->commit_spec_checkpoint_slot(req.seq_id, sc.step_id, pub.node_id,
                                                               fence, sc.tier)) {
                        published_ckpt_here = true;
                        ckpt_tier           = sc.tier;
                        ckpt_is_rolling     = sc.is_rolling;
                        ++stats.spec_checkpoints_captured;
                        record_checkpoint_published(rep, req, pub.node_id, b, sc.is_rolling, fence);
                    }
                }

                // Path 2: Zero-copy CowFreezeSource capture (Overlap=1 Decode or multi-chunk PP Prefill).
                if (!published_ckpt_here && has_durable_fixed_state &&
                    !req.pending_state_freezes.empty()) {
                    for (std::size_t fi = 0; fi < req.pending_state_freezes.size(); ++fi) {
                        if (req.pending_state_freezes[fi].target_block == b) {
                            const auto fr = req.pending_state_freezes[fi];
                            req.pending_state_freezes.erase(
                                req.pending_state_freezes.begin() +
                                static_cast<std::ptrdiff_t>(fi));
                            if (rep.store->publish_frozen_checkpoint(
                                    req.seq_id, fr.freeze_step_id, pub.node_id, fence, fr.tier)) {
                                published_ckpt_here = true;
                                ckpt_tier           = fr.tier;
                                ckpt_is_rolling     = fr.is_rolling;
                                ++stats.overlap_checkpoints_captured;
                                record_checkpoint_published(rep, req, pub.node_id, b,
                                                            fr.is_rolling, fence);
                            }
                            break;
                        }
                    }
                }

                // Path 3: Exact frontier zero-copy handoff (Prefill aligned boundary / non-Overlap
                //         Decode / speculative exact-boundary landing).
                const bool exact_state_frontier =
                    ((b + 1U) * block_tokens == req.kv_computed_tokens) &&
                    (req.in_flight_count == 0);
                if (!published_ckpt_here && has_durable_fixed_state && exact_state_frontier) {
                    auto decision = should_capture_decode_block(rep, req, b);
                    if (!decision.has_value() && pub.wants_checkpoint) {
                        decision = std::make_pair(context::CheckpointTier::SharedAnchor, false);
                    }
                    if (decision.has_value()) {
                        ckpt_tier       = decision->first;
                        ckpt_is_rolling = decision->second;
                        if (rep.store->publish_state_checkpoint(req.seq_id, pub.node_id, fence,
                                                                ckpt_tier)) {
                            published_ckpt_here = true;
                            record_checkpoint_published(rep, req, pub.node_id, b, ckpt_is_rolling,
                                                        fence);
                        }
                    }
                }

                for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size();
                     ++c) {
                    if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                        const auto cpub = rep.cp_stores[c]->publish_full_block(
                            req.cp_seq_ids[c - 1], b, req.last_prefix_key, fence,
                            &rep.cp_pending_patches[c]);
                        if (published_ckpt_here && exact_state_frontier) {
                            (void)rep.cp_stores[c]->publish_state_checkpoint(
                                req.cp_seq_ids[c - 1], cpub.node_id, fence, ckpt_tier);
                        }
                    }
                }
                ++req.published_blocks;
            }
        }
    }

    // If a speculative capture target was NOT reached (rejected before cap_tokens), release slot!
    if (req.pending_spec_capture.has_value() &&
        req.pending_spec_capture->step_id == committed_step_id) {
        const auto sc = *req.pending_spec_capture;
        req.pending_spec_capture.reset();
        rep.store->release_spec_checkpoint_slot(req.seq_id, sc.step_id, fence);
    }

    // E10: Always release expired sliding-window prefix blocks regardless of prefix cache flag!
    if (rep.store->schema().has_windowed_tracks) {
        for (const auto& tl : rep.store->schema().paged_tracks) {
            if (tl.spec.sliding_window_blocks > 0) {
                (void)rep.store->release_prefix_window(req.seq_id, tl.track_id,
                                                       req.kv_computed_tokens, fence);
                for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size();
                     ++c) {
                    if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                        (void)rep.cp_stores[c]->release_prefix_window(
                            req.cp_seq_ids[c - 1], tl.track_id, req.kv_computed_tokens, fence);
                    }
                }
            }
        }
    }
}

void EngineCore::Impl::clear_rolling_tail_on_release(ReplicaState& rep, RequestRecord& req,
                                                     bool preserve_as_durable,
                                                     context::RetirementFence fence) {
    if (req.rolling_tail_node == context::kInvalidId) return;
    if (!preserve_as_durable) {
        (void)rep.store->evict_node_checkpoint(req.rolling_tail_node, context::StorageTier::Device,
                                               fence);
    }
    req.rolling_tail_node = context::kInvalidId;
    if (rep.active_rolling_slots > 0) --rep.active_rolling_slots;
}

void EngineCore::Impl::capture_eos_checkpoint_if_aligned(ReplicaState& rep, RequestRecord& req,
                                                         context::RetirementFence fence) {
    if (!config.enable_prefix_cache || !has_durable_fixed_state || block_tokens == 0 ||
        req.seq_id == context::kInvalidId) {
        clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/false, fence);
        return;
    }

    // If EOS/Length landed EXACTLY on a complete block boundary and we have no in-flight writer,
    // zero-copy transfer the active StateImage slot straight into the Radix node!
    if (req.kv_computed_tokens > 0 && (req.kv_computed_tokens % block_tokens) == 0 &&
        req.in_flight_count == 0) {
        const std::uint32_t final_blocks = req.kv_computed_tokens / block_tokens;
        if (final_blocks > req.last_ckpt_blocks && final_blocks == req.published_blocks) {
            const context::NodeId tip = rep.store->sequence_node_at(req.seq_id, final_blocks - 1U);
            if (tip != context::kInvalidId &&
                rep.store->publish_state_checkpoint(req.seq_id, tip, fence,
                                                    context::CheckpointTier::TurnAnchor)) {
                record_checkpoint_published(rep, req, tip, final_blocks - 1U, /*is_rolling=*/false,
                                            fence);
                return;
            }
        }
    }

    // Otherwise preserve the latest rolling Turn-Tail checkpoint as a durable TurnAnchor!
    clear_rolling_tail_on_release(rep, req, /*preserve_as_durable=*/true, fence);
}

bool EngineCore::Impl::should_use_host_match(const ReplicaState& rep,
                                             const context::PrefixMatch& match) const noexcept {
    if (match.host_promote_bytes == 0) return false;
    if (match.matched_blocks <= match.device_only_blocks) return false;

    const auto& pol = config.cache_policy;
    const std::uint32_t delta_tokens =
        (match.matched_blocks - match.device_only_blocks) * block_tokens;
    if (delta_tokens < pol.min_host_promote_tokens) return false;

    const auto dev_cap = rep.store->capacity().device;
    const std::size_t max_prom = static_cast<std::size_t>(
        static_cast<double>(dev_cap.usable_bytes) *
        std::clamp(pol.max_promoting_arena_ratio, 0.05, 0.75));
    if (rep.promoting_reserved_bytes + match.host_promote_bytes > max_prom) return false;

    const double h2d_bw = std::max(ewma_h2d_bytes_per_ms, 1.0 * 1024.0 * 1024.0);
    const double pf_spd = std::max(ewma_prefill_tokens_per_ms, 0.25);
    const double promote_ms   = static_cast<double>(match.host_promote_bytes) / h2d_bw + 0.5;
    const double recompute_ms = static_cast<double>(delta_tokens) / pf_spd;
    return promote_ms < pol.promote_benefit_margin * recompute_ms;
}

void EngineCore::Impl::maybe_schedule_host_demotions() {
    if (!config.enable_prefix_cache || config.context_config.shared_physical_memory) return;
    const auto& pol = config.cache_policy;

    for (std::uint32_t ri = 0; ri < replicas.size(); ++ri) {
        auto& rep      = replicas[ri];
        const auto cap = rep.store->capacity();
        if (cap.host.usable_bytes == 0 || cap.device.usable_bytes == 0) continue;

        // Promote always has strict priority over background Demote.
        if (rep.inflight_promotions > 0 || rep.inflight_demotions >= pol.max_inflight_demotions) {
            continue;
        }

        const std::size_t used_bytes =
            cap.device.usable_bytes >= cap.device.shared_free_chunk_bytes
                ? (cap.device.usable_bytes - cap.device.shared_free_chunk_bytes)
                : 0U;
        const double used_ratio =
            static_cast<double>(used_bytes) / static_cast<double>(cap.device.usable_bytes);

        if (!rep.demote_active) {
            if (used_ratio < pol.demote_high_watermark) continue;
            rep.demote_active = true;
        } else if (used_ratio < pol.demote_low_watermark) {
            rep.demote_active = false;
            continue;
        }

        const double host_free_ratio =
            cap.host.usable_bytes > 0
                ? static_cast<double>(cap.host.avail_bytes) /
                      static_cast<double>(cap.host.usable_bytes)
                : 0.0;
        const bool allow_cold_sparse = (host_free_ratio > 0.40);
        const auto cands = rep.store->pick_demote_candidates(
            pol.demote_batch_max_bytes, pol.demote_kv_batch_blocks, allow_cold_sparse);
        if (cands.empty()) continue;

        PendingHostTransfer xfer;
        xfer.transfer_id             = next_host_transfer_id++;
        xfer.is_promote              = false;
        xfer.replica_idx             = ri;
        xfer.drop_device_on_complete = (used_ratio >= pol.demote_urgent_drop_watermark);

        for (const auto& c : cands) {
            auto plan = rep.store->begin_demote_to_host(c.node_id, c.target);
            if (!plan.has_value()) {
                // Evict cold Host entries to make room only if candidate is valuable or Host has
                // evictable cold data.
                if (try_evict_cold(rep, c.bytes, {}, context::StorageTier::Host) !=
                    context::ReclaimResult::Retry)
                    continue;
                plan = rep.store->begin_demote_to_host(c.node_id, c.target);
            }
            if (!plan.has_value()) continue;
            xfer.migration_ids.push_back(plan->id);
            for (const auto& cp : plan->copies) {
                xfer.total_bytes += cp.bytes;
                xfer.copies.push_back(cp);
            }
        }

        if (xfer.migration_ids.empty()) continue;

        ActiveHostTransfer act;
        act.transfer_id             = xfer.transfer_id;
        act.is_promote              = false;
        act.replica_idx             = ri;
        act.migration_ids           = xfer.migration_ids;
        act.total_bytes             = xfer.total_bytes;
        act.drop_device_on_complete = xfer.drop_device_on_complete;

        active_host_transfers.emplace(act.transfer_id, std::move(act));
        outgoing_host_transfers.push_back(std::move(xfer));
        ++rep.inflight_demotions;
        ++stats.host_demotions_started;
    }
}

void EngineCore::Impl::handle_host_transfer_completed(std::uint64_t transfer_id, bool ok,
                                                      std::uint64_t elapsed_ns) {
    const auto it = active_host_transfers.find(transfer_id);
    if (it == active_host_transfers.end()) return;
    ActiveHostTransfer xfer = std::move(it->second);
    active_host_transfers.erase(it);

    if (xfer.replica_idx >= replicas.size()) return;
    auto& rep        = replicas[xfer.replica_idx];
    const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));

    if (!xfer.is_promote) {
        if (rep.inflight_demotions > 0) --rep.inflight_demotions;
        for (const context::MigrationId mid : xfer.migration_ids) {
            if (ok) {
                rep.store->complete_demote_to_host(mid, fence, xfer.drop_device_on_complete);
            } else {
                rep.store->abort_demote_to_host(mid);
            }
        }
        if (ok) ++stats.host_demotions_completed;
        return;
    }

    // Async Promote completion: update EWMA bandwidth, commit/abort shared Radix nodes, wake waiters!
    if (rep.inflight_promotions > 0) --rep.inflight_promotions;
    if (ok && elapsed_ns > 0 && xfer.total_bytes > 0) {
        const double elapsed_ms = std::max(static_cast<double>(elapsed_ns) * 1e-6, 0.05);
        const double sample_bw  = static_cast<double>(xfer.total_bytes) / elapsed_ms;
        ewma_h2d_bytes_per_ms   = 0.25 * sample_bw + 0.75 * ewma_h2d_bytes_per_ms;
    }
    if (ok) ++stats.host_promotions_completed;

    rep.promoting_reserved_bytes -= xfer.total_bytes;
    std::vector<model::RequestId> ready_requests;
    for (const context::MigrationId mid : xfer.migration_ids) {
        if (ok) {
            rep.store->complete_promote_to_device(mid, fence, &rep.pending_patch);
        } else {
            rep.store->abort_promote_to_device(mid);
        }

        const auto wit = rep.migration_waiters.find(mid);
        if (wit != rep.migration_waiters.end()) {
            auto waiters = std::move(wit->second);
            rep.migration_waiters.erase(wit);
            for (const model::RequestId rid : waiters) {
                const auto rit = requests.find(rid);
                if (rit == requests.end()) continue;
                auto& req = rit->second;
                req.waiting_migrations.erase(mid);
                if (ok) ++req.host_restores;
                if (req.waiting_migrations.empty() && req.phase == RequestPhase::Promoting) {
                    ready_requests.push_back(rid);
                }
            }
        }
    }

    for (const model::RequestId rid : ready_requests) {
        const auto rit = requests.find(rid);
        if (rit == requests.end()) continue;
        auto& req = rit->second;
        remove_promoting_id(rep, rid);
        if (req.cancel_requested) {
            finish_request_by_id(rid, FinishReason::Cancelled,
                                 safe_fence_for_replica(rep.replica_id));
            continue;
        }
        // Re-enqueue at the front of pending_queue (or recovery_queue) so admit_requests attaches
        // immediately on Device with 0 synchronous H2D!
        req.phase = RequestPhase::Queued;
        if (req.high_priority_recovery) {
            rep.recovery_queue.push_front(rid);
        } else {
            rep.pending_queue.push_front(rid);
        }
    }
}

} // namespace ninfer::engine
