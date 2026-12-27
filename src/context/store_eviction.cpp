#include "store_internal.h"

namespace ninfer::context {

namespace {

bool state_is_unpinned_on_tier(const PrefixNode& n, std::size_t ti) noexcept {
    return n.state_active_refs == 0 && n.remote_readers[ti] == 0 &&
           n.quarantined_readers[ti] == 0 && !n.migrating_state_to_host &&
           !n.migrating_state_to_dev;
}

bool kv_is_unpinned_on_tier(const PrefixNode& n, std::size_t ti) noexcept {
    return n.total_track_active_refs == 0 && n.remote_readers[ti] == 0 &&
           n.quarantined_readers[ti] == 0 && !n.migrating_kv_to_host &&
           !n.migrating_kv_to_device;
}

// Cold unpinned Radix nodes have already waited for their releasing steps via
// retire_node_ref. Use the node's own last_compute_epoch (never an unrelated
// caller's future in-flight fence) so cold eviction frees synchronously without
// stalling PP/Decode admission; retire_slot still enforces any pending copy_epoch.
RetirementFence node_eviction_fence(const PrefixNode& n, RetirementFence caller_fence) noexcept {
    RetirementFence f = caller_fence;
    f.compute_epoch   = std::min(caller_fence.compute_epoch, n.last_compute_epoch);
    return f;
}

} // namespace

// Releases a node's Device or Host KV blocks cleanly.
// Enforces Topology Invariant I-1: if eviction leaves the node with NO KV blocks on EITHER tier,
// any unpinned StateImage checkpoints on that node are unrecoverable orphans and are cascaded
// immediately so zombie checkpoints never leak HBM/Host RAM.
// Note: Host demotion (complete_demote_to_host) does NOT call this function, so demoting KV
// while preserving Device checkpoint keeps them cleanly decoupled!
std::size_t ContextStore::Impl::drop_node_kv_tier(NodeId id, StorageTier tier,
                                                  RetirementFence fence, bool emit_delta,
                                                  bool use_node_fence) {
    auto it = nodes.find(id);
    if (it == nodes.end()) return 0;
    PrefixNode& n       = it->second;
    auto& blocks        = (tier == StorageTier::Device) ? n.device_blocks : n.host_blocks;
    std::size_t freed   = 0;
    bool dropped_any    = false;

    const std::size_t ti = tier_idx(tier);
    const RetirementFence kv_fence =
        (use_node_fence && kv_is_unpinned_on_tier(n, ti)) ? node_eviction_fence(n, fence) : fence;
    for (std::uint32_t t = 0; t < blocks.size(); ++t) {
        if (blocks[t].valid()) {
            freed += blocks[t].bytes;
            retire_slot(blocks[t], kv_fence);
            blocks[t]   = SlotRef{};
            dropped_any = true;
        }
    }

    // Invariant I-1: cascade-release orphan checkpoints when no KV remains on either tier.
    if (dropped_any && !n.has_any_device_block() && !n.has_any_host_block()) {
        if (n.device_checkpoint.valid() && state_is_unpinned_on_tier(n, 0)) {
            if (tier == StorageTier::Device) freed += n.device_checkpoint.bytes;
            retire_slot(n.device_checkpoint,
                        use_node_fence ? node_eviction_fence(n, fence) : fence);
            n.device_checkpoint = SlotRef{};
            n.device_ckpt_scope = CheckpointScope::None;
        }
        if (n.host_checkpoint.valid() && state_is_unpinned_on_tier(n, 1)) {
            if (tier == StorageTier::Host) freed += n.host_checkpoint.bytes;
            retire_slot(n.host_checkpoint,
                        use_node_fence ? node_eviction_fence(n, fence) : fence);
            n.host_checkpoint = SlotRef{};
            n.host_ckpt_scope = CheckpointScope::None;
        }
    }

    if (dropped_any && tier == StorageTier::Host) demote_cursors = {};
    if (dropped_any && emit_delta) { record_delta(PrefixDeltaKind::Remove, tier, n); }
    maybe_prune_empty_node(id);
    return freed;
}

std::size_t ContextStore::Impl::drop_node_state_tier(NodeId id, StorageTier tier,
                                                     RetirementFence fence,
                                                     bool use_node_fence) {
    auto it = nodes.find(id);
    if (it == nodes.end()) return 0;
    PrefixNode& n = it->second;
    SlotRef& ckpt = (tier == StorageTier::Device) ? n.device_checkpoint : n.host_checkpoint;
    if (!ckpt.valid()) return 0;
    const std::size_t freed = ckpt.bytes;
    const std::size_t ti    = tier_idx(tier);
    const RetirementFence st_fence =
        (use_node_fence && state_is_unpinned_on_tier(n, ti)) ? node_eviction_fence(n, fence)
                                                             : fence;
    retire_slot(ckpt, st_fence);
    ckpt = SlotRef{};
    (ti == 0 ? n.device_ckpt_scope : n.host_ckpt_scope) = CheckpointScope::None;
    maybe_prune_empty_node(id);
    return freed;
}

std::size_t ContextStore::Impl::drop_node_aux(NodeId id, RetirementFence fence,
                                              bool use_node_fence) {
    auto it = nodes.find(id);
    if (it == nodes.end()) return 0;
    PrefixNode& n     = it->second;
    std::size_t freed = 0;
    const RetirementFence aux_fence =
        (use_node_fence && kv_is_unpinned_on_tier(n, 0)) ? node_eviction_fence(n, fence) : fence;
    for (std::size_t i = 0; i < n.device_blocks.size(); ++i) {
        if (n.device_blocks[i].valid() && reclaimable_aux(n, i)) {
            freed += n.device_blocks[i].bytes;
            retire_slot(n.device_blocks[i], aux_fence);
            n.device_blocks[i] = SlotRef{};
        }
    }
    maybe_prune_empty_node(id);
    return freed;
}

std::size_t ContextStore::Impl::evict_impl(StorageTier tier, std::size_t target_bytes,
                                           std::span<const NodeId> excluded_nodes,
                                           RetirementFence fence, bool for_allocation,
                                           bool prefer_state_slot) {
    if (target_bytes == 0) return 0;
    FlatSet<NodeId> excluded;
    if (!for_allocation) {
        excluded.reserve(excluded_nodes.size());
        for (NodeId ex : excluded_nodes) excluded.insert(ex);
    }
    auto protected_node = [&](NodeId id) {
        if (!for_allocation) return excluded.contains(id);
        if (excluded_nodes.empty()) return false;
        // Allocation retries protect one radix path. Index it by depth instead of
        // rebuilding a full exclusion set on every page miss during promotion.
        const auto depth = nodes.at(id).depth;
        return depth < excluded_nodes.size() && excluded_nodes[depth] == id;
    };

    std::size_t freed = 0;
    // A free slot is immediately useful for state. Only a completely empty slab
    // can fund pages. Keep evict_to_free's logical byte contract independent.
    const auto* states               = for_allocation ? tier_pools(tier).state_pool.get() : nullptr;
    const auto free_states           = states ? states->free_slots() : 0;
    const auto trimmable             = states ? states->trimmable_bytes() : 0;
    const auto pending_states_before = states ? retirement.pending_state_slots(tier) : 0;
    auto enough                      = [&] {
        if (!states) return freed >= target_bytes;
        if (retirement.pending_state_slots(tier) > pending_states_before) return true;
        const auto released_slots = states->free_slots() - free_states;
        if (released_slots && (prefer_state_slot || states->trimmable_bytes() > trimmable))
            return true;
        return freed - released_slots * states->layout().stride_bytes >= target_bytes;
    };

    auto peek_eligible = [&](LruKind kind) -> NodeId {
        const std::size_t slot = lru_slot_of(kind);
        NodeId cur             = lrus[static_cast<std::size_t>(kind)].head();
        while (cur != kInvalidId) {
            if (!protected_node(cur)) return cur;
            cur = nodes.at(cur).lru[slot].next;
        }
        return kInvalidId;
    };

    auto drain_list = [&](LruKind kind, auto&& action) {
        while (!enough()) {
            const NodeId id = peek_eligible(kind);
            if (id == kInvalidId) break;
            const std::size_t f = action(id);
            if (f == 0) break;
            freed += f;
        }
    };

    if (tier == StorageTier::Device) {
        auto drop_dev_kv = [&](NodeId id) {
            return drop_node_kv_tier(id, StorageTier::Device, fence, /*emit_delta=*/true, for_allocation);
        };
        auto drop_dev_state = [&](NodeId id) {
            return drop_node_state_tier(id, StorageTier::Device, fence, for_allocation);
        };
        auto drain_zero_loss = [&]() {
            drain_list(LruKind::DeviceAux, [&](NodeId id) { return drop_node_aux(id, fence, for_allocation); });
            // Invariant I-2: cascade-reclaim unreachable leaf KV tails (0 hit-rate loss).
            drain_list(LruKind::DeadTailKvDev, drop_dev_kv);
        };

        // Pass 0: Zero-loss garbage collection (expired SWA, unreachable templates and dead-tail KV
        // leaves).
        drain_zero_loss();
        if (enough()) return freed;

        // Pass 1: Evict Host-backed Device State checkpoints first (0 recompute loss, huge HBM).
        while (!enough()) {
            const NodeId id = peek_eligible(LruKind::DevStateBacked);
            if (id == kInvalidId) break;
            const std::size_t f = drop_dev_state(id);
            if (f == 0) break;
            freed += f;
            drain_zero_loss();
        }
        if (enough()) return freed;

        // State-slot allocation fast path: releasing one evictable StateImage checkpoint directly
        // feeds StatePool::free_slots() in O(1) without fragmenting or evicting unrelated KV cache.
        if (prefer_state_slot && states && states->free_slots() == free_states &&
            retirement.pending_state_slots(tier) == pending_states_before) {
            for (const LruKind k :
                 {LruKind::DevStateCold, LruKind::DevStateWarm, LruKind::DevStateAnchor}) {
                const NodeId id = peek_eligible(k);
                if (id != kInvalidId) {
                    const std::size_t f = drop_dev_state(id);
                    if (f > 0) {
                        freed += f;
                        drain_zero_loss();
                        return freed;
                    }
                }
            }
        }

        // Pass 2: Soft State-cache guardrail — if *evictable cached* Device State exceeds the
        // soft ratio of Device Arena, trim cold un-hit State checkpoints first (and immediately
        // sweep any newly exposed DeadTailKv leaves). Protects SharedAnchor & warm TurnAnchors!
        const std::size_t state_reservation =
            schema.state_image.has_value() ? schema.state_image->per_slot_reserved_bytes() : 0;
        const double ratio = std::clamp(config.state_cache_soft_ratio, 0.05, 0.95);
        const std::size_t soft_state_limit =
            static_cast<std::size_t>(static_cast<double>(effective_device_bytes) * ratio);
        while (!enough() && state_reservation > 0 &&
               stats[0].evictable_state_slots * state_reservation > soft_state_limit) {
            const NodeId id = peek_eligible(LruKind::DevStateCold);
            if (id == kInvalidId) break;
            const std::size_t f = drop_dev_state(id);
            if (f == 0) break;
            freed += f;
            drain_zero_loss();
        }
        if (enough()) return freed;

        // Pass 3: O(1) age-balanced head-to-head competition between DeviceKv and
        // DevStateCold / DevStateWarm (SharedAnchor stays strictly protected until Pass 4!).
        while (!enough()) {
            const NodeId kv_id = peek_eligible(LruKind::DeviceKv);
            NodeId st_id       = peek_eligible(LruKind::DevStateCold);
            bool st_is_warm    = false;
            if (st_id == kInvalidId) {
                st_id      = peek_eligible(LruKind::DevStateWarm);
                st_is_warm = (st_id != kInvalidId);
            }
            if (kv_id == kInvalidId && st_id == kInvalidId) break;

            bool choose_state = false;
            if (kv_id == kInvalidId) {
                choose_state = true;
            } else if (st_id != kInvalidId) {
                const std::uint64_t kv_tick = nodes.at(kv_id).last_access_tick;
                std::uint64_t st_tick       = nodes.at(st_id).last_access_tick;
                if (st_is_warm) {
                    const std::uint64_t bonus = config.warm_state_age_bonus_ticks;
                    st_tick = (st_tick > std::numeric_limits<std::uint64_t>::max() - bonus)
                                  ? std::numeric_limits<std::uint64_t>::max()
                                  : (st_tick + bonus);
                }
                choose_state = (st_tick < kv_tick);
            }

            const std::size_t f = choose_state ? drop_dev_state(st_id) : drop_dev_kv(kv_id);
            if (f == 0) break;
            freed += f;
            drain_zero_loss();
        }
        if (enough()) return freed;

        // Pass 4: Fallback under extreme pressure — drain remaining Warm, Anchor, and KV.
        while (!enough()) {
            const std::size_t before = freed;
            for (const LruKind k :
                 {LruKind::DevStateWarm, LruKind::DevStateAnchor}) {
                const NodeId id = peek_eligible(k);
                if (id != kInvalidId) {
                    freed += drop_dev_state(id);
                    drain_zero_loss();
                    if (enough()) return freed;
                    break;
                }
            }
            if (freed == before) {
                NodeId kv_id = peek_eligible(LruKind::DeviceKv);
                if (kv_id == kInvalidId) kv_id = peek_eligible(LruKind::AnchorKvDev);
                if (kv_id == kInvalidId) break;
                freed += drop_dev_kv(kv_id);
                drain_zero_loss();
            }
            if (freed == before) break;
        }
        return freed;
    }

    // Host Tier eviction: Pass 0 DeadTailKvHost -> Pass 1 age-balanced HostKv vs HostStateCold/Warm
    // -> Pass 2 fallback HostStateAnchor & remaining HostKv.
    auto drop_host_kv = [&](NodeId id) {
        return drop_node_kv_tier(id, StorageTier::Host, fence, /*emit_delta=*/true, for_allocation);
    };
    auto drop_host_state = [&](NodeId id) {
        return drop_node_state_tier(id, StorageTier::Host, fence, for_allocation);
    };
    auto drain_host_dead = [&]() { drain_list(LruKind::DeadTailKvHost, drop_host_kv); };

    drain_host_dead();
    if (enough()) return freed;

    while (!enough()) {
        const NodeId kv_id = peek_eligible(LruKind::HostKv);
        NodeId st_id       = peek_eligible(LruKind::HostStateCold);
        bool st_is_warm    = false;
        if (st_id == kInvalidId) {
            st_id      = peek_eligible(LruKind::HostStateWarm);
            st_is_warm = (st_id != kInvalidId);
        }
        if (kv_id == kInvalidId && st_id == kInvalidId) break;

        bool choose_state = false;
        if (kv_id == kInvalidId) {
            choose_state = true;
        } else if (st_id != kInvalidId) {
            const std::uint64_t kv_tick = nodes.at(kv_id).last_access_tick;
            std::uint64_t st_tick       = nodes.at(st_id).last_access_tick;
            if (st_is_warm) {
                const std::uint64_t bonus = config.warm_state_age_bonus_ticks;
                st_tick = (st_tick > std::numeric_limits<std::uint64_t>::max() - bonus)
                              ? std::numeric_limits<std::uint64_t>::max()
                              : (st_tick + bonus);
            }
            choose_state = (st_tick < kv_tick);
        }

        const std::size_t f = choose_state ? drop_host_state(st_id) : drop_host_kv(kv_id);
        if (f == 0) break;
        freed += f;
        drain_host_dead();
    }
    if (enough()) return freed;

    while (!enough()) {
        const std::size_t before = freed;
        const NodeId anc_id      = peek_eligible(LruKind::HostStateAnchor);
        if (anc_id != kInvalidId) {
            freed += drop_host_state(anc_id);
            drain_host_dead();
        } else {
            NodeId kv_id = peek_eligible(LruKind::HostKv);
            if (kv_id == kInvalidId) kv_id = peek_eligible(LruKind::AnchorKvHost);
            if (kv_id == kInvalidId) break;
            freed += drop_host_kv(kv_id);
            drain_host_dead();
        }
        if (freed == before) break;
    }
    return freed;
}

void ContextStore::Impl::notify_sequences_of_relocation(NodeId node_id, std::uint32_t track_id,
                                                        std::uint32_t depth, SlotRef new_slot,
                                                        ContextStepPatch& patch) const {
    const auto logical_block = depth - seal_delay(track_id);
    for (const auto& [sid, seq] : sequences) {
        (void)sid;
        if (seq.row == kInvalidIndex) continue;
        if (logical_block < seq.published_track_blocks[track_id] &&
            depth < seq.pinned_nodes.size() && seq.pinned_nodes[depth] == node_id &&
            logical_block >= seq.track_window_begin[track_id]) {
            emit_page_write(&patch, seq.row, track_id, logical_block, new_slot);
        }
    }
}

std::size_t ContextStore::Impl::retract_waterline_impl(StorageTier tier, std::size_t min_gap_bytes,
                                                       ContextStepPatch& patch,
                                                       RetirementFence fence,
                                                       std::optional<RetirementFence> evict_fence) {
    auto& tp                      = tier_pools(tier);
    const std::size_t initial_gap = tp.arena.waterline_gap_bytes();
    if (initial_gap >= min_gap_bytes) return 0;

    // Level 1: trim retained low-tail free slots from StatePool (O(1), 0 copy).
    if (tp.state_pool && tp.state_pool->trimmable_bytes() > 0) {
        const std::size_t deficit = min_gap_bytes - tp.arena.waterline_gap_bytes();
        const std::uint32_t need_chunks =
            static_cast<std::uint32_t>((deficit + kChunkBytes - 1) / kChunkBytes);
        (void)tp.state_pool->trim_lowest_free(need_chunks);
        if (tp.arena.waterline_gap_bytes() >= min_gap_bytes) {
            return tp.arena.waterline_gap_bytes() - initial_gap;
        }
    }

    // Level 2 & 3: target ONLY the highest-address active Paged slab(s) touching the waterline.
    // Zero-copy cold drops (Level 2) use cold_fence (already-submitted in-flight fence) and are
    // not bounded by the D2D copy cap so cold waterline slabs never strand slots behind an
    // unsubmitted step or force premature preemption.
    constexpr std::uint32_t kMaxRelocatedSlabsPerRetract = 4;
    std::uint32_t search_below                           = std::numeric_limits<std::uint32_t>::max();
    std::size_t pending_reclaimed_bytes                  = 0;
    const std::size_t kv_slot                            = (tier == StorageTier::Device) ? 0U : 1U;
    const RetirementFence cold_fence                     = evict_fence.value_or(fence);
    std::uint32_t relocated_slabs                        = 0;

    while (relocated_slabs < kMaxRelocatedSlabsPerRetract) {
        if (tp.arena.waterline_gap_bytes() + pending_reclaimed_bytes >= min_gap_bytes) break;

        std::uint32_t best_track = kInvalidIndex;
        PagedSlabPool::HighestSlabInfo best_slab{};
        for (std::uint32_t t = 0; t < tp.track_pools.size(); ++t) {
            if (!tp.track_pools[t]) continue;
            const auto hi = tp.track_pools[t]->highest_active_slab_below(search_below);
            if (!hi.has_value()) continue;
            if (best_track == kInvalidIndex || hi->chunks.start > best_slab.chunks.start) {
                best_track = t;
                best_slab  = *hi;
            }
        }
        if (best_track == kInvalidIndex) break;
        search_below = best_slab.chunks.start;

        auto& pool                   = *tp.track_pools[best_track];
        const std::size_t gap_before = tp.arena.waterline_gap_bytes();
        bool any_moved               = false;
        bool any_relocated           = false;
        bool blocked_pin             = false;

        // Level 2 fixed-point pass: drop all cold/evictable leaves in this slab before any
        // Level-3 D2D relocation. Reverse slot order collapses intra-slab prefix chains
        // (allocated root->leaf in ascending slot order) in a single pass with zero copies.
        FlatSet<std::uint64_t> level2_dropped;
        for (;;) {
            bool dropped_any    = false;
            const auto cur_live = pool.live_slots_in_slab(best_slab.slab_id);
            for (auto it = cur_live.rbegin(); it != cur_live.rend(); ++it) {
                const SlotRef old_slot    = *it;
                const std::uint64_t lkey  = slot_loc_key(old_slot.slab_id, old_slot.slot_index);
                if (level2_dropped.contains(lkey)) continue;
                const auto oit = tp.slot_owners[best_track].find(lkey);
                if (oit == tp.slot_owners[best_track].end()) continue;
                const SlotOwner owner = oit->second;
                if (owner.kind != SlotOwner::Kind::NodeBlock) continue;
                auto nit = nodes.find(owner.id);
                if (nit == nodes.end()) continue;
                const PrefixNode& n  = nit->second;
                const std::size_t ti = tier_idx(tier);
                if (n.remote_readers[ti] > 0 || n.quarantined_readers[ti] > 0 ||
                    n.migrating_kv_to_host || n.migrating_kv_to_device) {
                    continue;
                }
                if (n.lru[kv_slot].in_list) {
                    (void)drop_node_kv_tier(owner.id, tier, cold_fence, /*emit_delta=*/true);
                    level2_dropped.insert(lkey);
                    any_moved   = true;
                    dropped_any = true;
                } else if (tier == StorageTier::Device && reclaimable_aux(n, owner.index)) {
                    (void)drop_node_aux(owner.id, cold_fence);
                    level2_dropped.insert(lkey);
                    any_moved   = true;
                    dropped_any = true;
                }
            }
            if (!dropped_any) break;
        }

        // Level 3: relocate only genuinely live/pinned slots remaining in this slab.
        const auto live = pool.live_slots_in_slab(best_slab.slab_id);
        for (const SlotRef old_slot : live) {
            const std::uint64_t lkey = slot_loc_key(old_slot.slab_id, old_slot.slot_index);
            if (level2_dropped.contains(lkey)) continue;
            const auto oit = tp.slot_owners[best_track].find(lkey);
            if (oit == tp.slot_owners[best_track].end()) {
                blocked_pin = true;
                continue;
            }
            SlotOwner owner = oit->second;
            owner.copy_epoch = std::max(owner.copy_epoch, fence.compute_epoch);
            if (owner.kind == SlotOwner::Kind::PinnedExternal) {
                blocked_pin = true;
                continue;
            }

            if (owner.kind == SlotOwner::Kind::NodeBlock) {
                auto nit = nodes.find(owner.id);
                if (nit == nodes.end()) {
                    blocked_pin = true;
                    continue;
                }
                PrefixNode& n        = nit->second;
                const std::size_t ti = tier_idx(tier);
                if (n.remote_readers[ti] > 0 || n.quarantined_readers[ti] > 0 ||
                    n.migrating_kv_to_host || n.migrating_kv_to_device) {
                    blocked_pin = true;
                    continue;
                }

                // Import admission patches remain private until adoption. A relocation of a
                // shared prefix in that interval would make its deferred table write stale.
                if (std::ranges::any_of(sequences, [&](const auto& item) {
                        const auto& seq = item.second;
                        return seq.importing && n.depth < seq.pinned_nodes.size() &&
                               seq.pinned_nodes[n.depth] == owner.id;
                    })) {
                    blocked_pin = true;
                    continue;
                }

                // Level 3: relocate live page strictly below the waterline slab.
                const auto dst = pool.allocate_below(best_slab.chunks.start);
                if (!dst.has_value()) {
                    blocked_pin = true;
                    continue;
                }
                auto& blocks       = (tier == StorageTier::Device) ? n.device_blocks : n.host_blocks;
                blocks[owner.index] = *dst;
                register_slot_owner(*dst, owner);
                patch.record_ops.push_back(RecordOp{
                    RecordOp::Kind::RelocatePage,
                    tier,
                    tier,
                    best_track,
                    old_slot.byte_offset,
                    dst->byte_offset,
                    old_slot.bytes,
                });
                if (owner.index < schema.track_count()) {
                    notify_sequences_of_relocation(owner.id, best_track, n.depth, *dst, patch);
                }
                retire_slot(old_slot, fence);
                any_moved     = true;
                any_relocated = true;
            } else {
                auto sit = sequences.find(owner.id);
                if (sit == sequences.end()) {
                    blocked_pin = true;
                    continue;
                }
                auto& seq                 = sit->second;
                if (seq.importing) {
                    blocked_pin = true;
                    continue;
                }
                const std::uint32_t pub_b = seq.published_track_blocks[best_track];
                if (owner.index < pub_b) {
                    blocked_pin = true;
                    continue;
                }
                const std::size_t tidx = owner.index - pub_b;
                if (tidx >= seq.tail_blocks[best_track].size()) {
                    blocked_pin = true;
                    continue;
                }
                const auto dst = pool.allocate_below(best_slab.chunks.start);
                if (!dst.has_value()) {
                    blocked_pin = true;
                    continue;
                }
                seq.tail_blocks[best_track][tidx] = *dst;
                register_slot_owner(*dst, owner);
                patch.record_ops.push_back(RecordOp{
                    RecordOp::Kind::RelocatePage,
                    tier,
                    tier,
                    best_track,
                    old_slot.byte_offset,
                    dst->byte_offset,
                    old_slot.bytes,
                });
                emit_page_write(&patch, seq.row, best_track, owner.index, *dst);
                retire_slot(old_slot, fence);
                any_moved     = true;
                any_relocated = true;
            }
        }

        if (any_relocated) ++relocated_slabs;
        if (any_moved && !blocked_pin) {
            if (tp.arena.waterline_gap_bytes() == gap_before) {
                pending_reclaimed_bytes += best_slab.chunks.bytes();
            }
        }
        if (!any_moved || blocked_pin) break;
    }

    const std::size_t after_gap = tp.arena.waterline_gap_bytes();
    return after_gap > initial_gap ? (after_gap - initial_gap) : 0;
}

std::size_t ContextStore::retract_waterline(StorageTier tier, std::size_t min_gap_bytes,
                                            ContextStepPatch& patch, RetirementFence fence,
                                            std::optional<RetirementFence> evict_fence) {
    return impl_->retract_waterline_impl(tier, min_gap_bytes, patch, fence, evict_fence);
}

ReclaimResult ContextStore::reclaim_for_allocation(StorageTier tier, std::size_t target_bytes,
                                                   std::span<const NodeId> protected_path,
                                                   RetirementFence fence,
                                                   bool prefer_state_slot) {
    const std::size_t pending_before = impl_->retirement.pending_bytes(tier);
    const auto* states               = impl_->tier_pools(tier).state_pool.get();
    const std::size_t free_st_before = states ? states->free_slots() : 0;
    const std::size_t trimmable      = states ? states->trimmable_bytes() : 0;
    if (prefer_state_slot && states)
        target_bytes = std::min(target_bytes, states->layout().per_slot_reserved_bytes());
    const auto removed = impl_->evict_impl(tier, target_bytes, protected_path, fence,
                                           /*for_allocation=*/true, prefer_state_slot);
    const std::size_t pending_after  = impl_->retirement.pending_bytes(tier);
    const std::size_t added_pending =
        pending_after > pending_before ? (pending_after - pending_before) : 0;
    auto reusable = removed - added_pending;
    if (states && states->free_slots() > free_st_before) {
        if (prefer_state_slot || states->trimmable_bytes() > trimmable) return ReclaimResult::Retry;
        reusable -= (states->free_slots() - free_st_before) * states->layout().stride_bytes;
    }
    if (reusable) return ReclaimResult::Retry;
    return pending_after ? ReclaimResult::PendingRetirement : ReclaimResult::Exhausted;
}

std::size_t ContextStore::evict_to_free(StorageTier tier, std::size_t target_bytes,
                                        std::span<const NodeId> excluded_nodes,
                                        RetirementFence fence) {
    return impl_->evict_impl(tier, target_bytes, excluded_nodes, fence);
}

bool ContextStore::evict_node_checkpoint(NodeId node_id, StorageTier tier, RetirementFence fence) {
    const auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return false;
    const PrefixNode& n  = nit->second;
    const std::size_t ti = tier_idx(tier);
    if (!state_is_unpinned_on_tier(n, ti)) return false;
    return impl_->drop_node_state_tier(node_id, tier, fence) > 0;
}

} // namespace ninfer::context
