#include "store_internal.h"

namespace ninfer::context {

ContextStore::Impl::Impl(CompiledContextSchema s, ContextStoreConfig cfg)
    : schema(std::move(s)), config(cfg), retirement(schema.track_count()) {
    if (config.cp_size == 0 || config.cp_rank >= config.cp_size) {
        throw std::invalid_argument("ContextStoreConfig invalid cp_rank/cp_size");
    }
    if (config.max_active_seqs == 0) {
        throw std::invalid_argument("ContextStoreConfig max_active_seqs must be positive");
    }

    effective_device_bytes = config.device_arena_bytes;
    effective_host_bytes   = config.host_arena_bytes;

    if (schema.has_host_direct_tracks && effective_host_bytes == 0) {
        throw std::invalid_argument(
            "ContextSchema with HostDirect tracks requires positive host_arena_bytes");
    }

    const std::uint32_t tc = schema.track_count();
    device_tier            = std::make_unique<TierPools>(effective_device_bytes, tc);
    host_tier              = std::make_unique<TierPools>(effective_host_bytes, tc);

    template_slot.assign(tc, kInvalidIndex);
    for (std::uint32_t t = 0; t < tc; ++t) node_slot_tracks.push_back(t);
    for (std::uint32_t t = 0; t < tc; ++t) {
        const auto& tl = schema.paged_tracks[t];
        if (tl.spec.frontier_lag_tokens) {
            template_slot[t] = static_cast<std::uint32_t>(node_slot_tracks.size());
            node_slot_tracks.push_back(t);
        }
        if (tl.spec.residency == TrackResidency::DeviceResident &&
            device_tier->arena.total_chunks() >= tl.slab_chunks) {
            device_tier->track_pools[t] =
                std::make_unique<PagedSlabPool>(device_tier->arena, StorageTier::Device, tl);
        }
        if (host_tier->arena.total_chunks() >= tl.slab_chunks) {
            host_tier->track_pools[t] =
                std::make_unique<PagedSlabPool>(host_tier->arena, StorageTier::Host, tl);
        }
    }

    if (schema.state_image.has_value()) {
        const auto& sl = *schema.state_image;
        if (device_tier->arena.total_chunks() >= sl.slab_chunks) {
            device_tier->state_pool =
                std::make_unique<StatePool>(device_tier->arena, StorageTier::Device, sl);
        }
        if (schema.host_state_bytes && host_tier->arena.total_chunks() >= sl.slab_chunks) {
            host_tier->state_pool =
                std::make_unique<StatePool>(host_tier->arena, StorageTier::Host, sl);
        }
    }

    for (std::size_t ti = 0; ti < 2; ++ti) {
        stats[ti].evictable_track_pages.assign(tc, 0);
        stats[ti].quarantined_track_pages.assign(tc, 0);
    }

    free_table_rows.reserve(config.max_active_seqs);
    for (std::uint32_t r = config.max_active_seqs; r-- > 0;) { free_table_rows.push_back(r); }
}

void ContextStore::Impl::record_delta(PrefixDeltaKind kind, StorageTier tier,
                                      const PrefixNode& node) {
    if (config.delta_ring_capacity == 0) return;
    const std::uint64_t seq = next_delta_seq++;
    if (delta_ring.size() < config.delta_ring_capacity) {
        delta_ring.push_back(PrefixDelta{seq, kind, tier, node.key, node.provenance});
    } else {
        const std::size_t idx =
            static_cast<std::size_t>((seq - 1) % config.delta_ring_capacity);
        delta_ring[idx]  = PrefixDelta{seq, kind, tier, node.key, node.provenance};
        oldest_delta_seq = seq - config.delta_ring_capacity + 1;
    }
}

void ContextStore::Impl::register_slot_owner(SlotRef slot, SlotOwner owner) {
    if (!slot.valid() || slot.track_id == kStateTrackId) return;
    auto& tp = tier_pools(slot.tier);
    auto& entry      = tp.slot_owners[slot.track_id][slot_loc_key(slot.slab_id, slot.slot_index)];
    owner.copy_epoch = std::max(entry.copy_epoch, owner.copy_epoch);
    entry            = owner;
}

std::uint64_t ContextStore::Impl::unregister_slot_owner(SlotRef slot) {
    if (slot.track_id == kStateTrackId) return 0;
    auto& owners = tier_pools(slot.tier).slot_owners[slot.track_id];
    const auto it = owners.find(slot_loc_key(slot.slab_id, slot.slot_index));
    if (it == owners.end()) return 0;
    const auto epoch = it->second.copy_epoch;
    owners.erase(it);
    return epoch;
}

void ContextStore::Impl::free_slot_immediately(SlotRef slot) {
    if (!slot.valid()) return;
    unregister_slot_owner(slot);
    free_unowned_slot(slot);
}

void ContextStore::Impl::free_unowned_slot(SlotRef slot) {
    ++allocation_epoch;
    auto& tp = tier_pools(slot.tier);
    if (slot.track_id == kStateTrackId) {
        if (tp.state_pool) tp.state_pool->free(slot);
    } else {
        if (tp.track_pools[slot.track_id]) tp.track_pools[slot.track_id]->free(slot);
    }
}

void ContextStore::Impl::retire_slot(SlotRef slot, RetirementFence fence) {
    if (!slot.valid()) return;
    fence.compute_epoch = std::max(fence.compute_epoch, unregister_slot_owner(slot));
    if (completed_epochs.satisfies(fence)) {
        free_unowned_slot(slot);
    } else {
        retirement.enqueue(slot, fence);
    }
}

void ContextStore::Impl::retire_table_row(TableRow row, RetirementFence fence) {
    if (row == kInvalidIndex) return;
    if (completed_epochs.satisfies(fence)) {
        free_table_rows.push_back(row);
        ++allocation_epoch;
    } else {
        retirement.enqueue_row(row, fence);
    }
}

void ContextStore::Impl::apply_node_ref_release(NodeId nid, DeferredRefKind kind,
                                                std::uint32_t index) {
    auto nit = nodes.find(nid);
    if (nit == nodes.end()) return;
    PrefixNode& n = nit->second;
    ++allocation_epoch;
    switch (kind) {
    case DeferredRefKind::TrackActive:
        if (index < n.track_active_refs.size() && n.track_active_refs[index] > 0) {
            --n.track_active_refs[index];
            if (n.total_track_active_refs > 0) --n.total_track_active_refs;
        }
        break;
    case DeferredRefKind::StateActive:
        if (n.state_active_refs > 0) --n.state_active_refs;
        break;
    case DeferredRefKind::RemoteReader:
        if (index < 2U && n.remote_readers[index] > 0) --n.remote_readers[index];
        break;
    case DeferredRefKind::QuarantinedReader:
        if (index < 2U && n.quarantined_readers[index] > 0) --n.quarantined_readers[index];
        break;
    }
    maybe_prune_empty_node(nid);
}

void ContextStore::Impl::retire_node_ref(NodeId nid, DeferredRefKind kind, std::uint32_t index,
                                         RetirementFence fence) {
    if (nid == kInvalidId) return;
    if (auto nit = nodes.find(nid); nit != nodes.end()) {
        nit->second.last_compute_epoch =
            std::max(nit->second.last_compute_epoch, fence.compute_epoch);
    }
    if (completed_epochs.satisfies(fence)) {
        apply_node_ref_release(nid, kind, index);
    } else {
        retirement.enqueue_node_ref(nid, kind, index, fence);
    }
}

std::optional<SlotRef> ContextStore::Impl::alloc_track_slot_raw(StorageTier tier,
                                                                std::uint32_t track_id) {
    auto& tp = tier_pools(tier);
    if (track_id >= tp.track_pools.size() || !tp.track_pools[track_id]) return std::nullopt;
    if (auto s = tp.track_pools[track_id]->allocate()) return s;
    if (tp.state_pool && tp.state_pool->trimmable_bytes() > 0) {
        const std::uint32_t need = schema.paged_tracks[track_id].slab_chunks;
        if (tp.state_pool->trim_lowest_free(need) > 0) {
            if (auto s = tp.track_pools[track_id]->allocate()) return s;
        }
    }
    return std::nullopt;
}

std::optional<SlotRef> ContextStore::Impl::alloc_state_slot_raw(StorageTier tier) {
    auto& tp = tier_pools(tier);
    if (!tp.state_pool) return std::nullopt;
    return tp.state_pool->allocate();
}

void ContextStore::Impl::emit_page_write(ContextStepPatch* patch, TableRow row,
                                         std::uint32_t track_id, std::uint32_t logical_page,
                                         SlotRef slot) const {
    if (!patch || row == kInvalidIndex || !slot.valid()) return;
    if (slot.tier == StorageTier::Device) {
        patch->device_page_writes.push_back(
            PageTableWrite{track_id, row, logical_page, slot.device_page_offset()});
    } else {
        patch->host_page_writes.push_back(
            HostPageTableWrite{track_id, row, logical_page, slot.byte_offset});
    }
}

void ContextStore::Impl::refresh_node(NodeId id) {
    while (id != kInvalidId) {
        auto it = nodes.find(id);
        if (it == nodes.end()) return;
        PrefixNode& n = it->second;

        // 1. Recompute per-tier KV subtree presence & decoupled KV pin status.
        const bool has_dev_kv  = n.has_any_device_block();
        const bool has_host_kv = n.has_any_host_block();

        const bool new_has_tier[2] = {
            has_dev_kv || n.tier_kv_children[0] > 0,
            has_host_kv || n.tier_kv_children[1] > 0,
        };
        const bool old_has_tier[2] = {n.has_tier_subtree[0], n.has_tier_subtree[1]};
        n.has_tier_subtree[0]      = new_has_tier[0];
        n.has_tier_subtree[1]      = new_has_tier[1];

        const bool self_pinned_kv_dev =
            n.total_track_active_refs > 0 || n.remote_readers[0] > 0 ||
            n.quarantined_readers[0] > 0 || n.migrating_kv_to_host || n.migrating_kv_to_device;
        const bool self_pinned_kv_host =
            n.total_track_active_refs > 0 || n.remote_readers[1] > 0 ||
            n.quarantined_readers[1] > 0 || n.migrating_kv_to_host || n.migrating_kv_to_device;

        const bool new_blocked[2] = {
            (has_dev_kv && self_pinned_kv_dev) || n.pinned_children[0] > 0,
            (has_host_kv && self_pinned_kv_host) || n.pinned_children[1] > 0,
        };
        const bool old_blocked[2] = {n.subtree_blocked[0], n.subtree_blocked[1]};
        n.subtree_blocked[0]      = new_blocked[0];
        n.subtree_blocked[1]      = new_blocked[1];

        // 2. Update all 5 mutually exclusive LRU slots covering 14 tiered buckets.
        const bool dev_kv_leaf_evict =
            n.tier_kv_children[0] == 0 && !self_pinned_kv_dev && has_dev_kv;
        const bool host_kv_leaf_evict =
            n.tier_kv_children[1] == 0 && !self_pinned_kv_host && has_host_kv;
        const bool dev_state_evict = n.device_checkpoint.valid() && n.state_active_refs == 0 &&
                                     n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
                                     !n.migrating_state_to_host && !n.migrating_state_to_dev;
        const bool host_state_evict = n.host_checkpoint.valid() && n.state_active_refs == 0 &&
                                      n.remote_readers[1] == 0 && n.quarantined_readers[1] == 0 &&
                                      !n.migrating_state_to_host && !n.migrating_state_to_dev;

        bool has_reclaimable_aux = false;
        if (!dev_kv_leaf_evict && n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
            !n.migrating_kv_to_host && !n.migrating_kv_to_device) {
            for (std::size_t i = 0; i < n.device_blocks.size(); ++i) {
                if (n.device_blocks[i].valid() && reclaimable_aux(n, i)) {
                    has_reclaimable_aux = true;
                    break;
                }
            }
        }

        // Invariant I-2: A true Radix leaf (child_count == 0) on a Durable model with no
        // checkpoint on EITHER tier is guaranteed unreachable by match_prefix -> DeadTailKv.
        const bool is_dead_tail_node = schema.has_durable_state && n.child_count == 0 &&
                                       !n.device_checkpoint.valid() && !n.host_checkpoint.valid();

        std::uint8_t want[kLruSlotCount] = {kNoLruKind, kNoLruKind, kNoLruKind, kNoLruKind,
                                            kNoLruKind};
        const bool protects_dev_anchor =
            n.device_checkpoint.valid() && !n.host_checkpoint.valid() &&
            n.ckpt_tier == CheckpointTier::SharedAnchor && !n.has_any_host_block();
        const bool protects_host_anchor =
            n.host_checkpoint.valid() && !n.device_checkpoint.valid() &&
            n.ckpt_tier == CheckpointTier::SharedAnchor && !n.has_any_device_block();
        if (dev_kv_leaf_evict) {
            const LruKind k0 = is_dead_tail_node
                                   ? LruKind::DeadTailKvDev
                                   : (protects_dev_anchor ? LruKind::AnchorKvDev : LruKind::DeviceKv);
            want[0] = static_cast<std::uint8_t>(k0);
        }
        if (host_kv_leaf_evict) {
            const LruKind k1 = is_dead_tail_node
                                   ? LruKind::DeadTailKvHost
                                   : (protects_host_anchor ? LruKind::AnchorKvHost : LruKind::HostKv);
            want[1] = static_cast<std::uint8_t>(k1);
        }
        if (dev_state_evict) {
            LruKind dk = LruKind::DevStateCold;
            if (n.host_ckpt_scope >= n.device_ckpt_scope) {
                dk = LruKind::DevStateBacked;
            } else if (n.ckpt_tier == CheckpointTier::SharedAnchor) {
                dk = LruKind::DevStateAnchor;
            } else if (n.ckpt_tier == CheckpointTier::TurnAnchor && n.ckpt_hit_count > 0) {
                dk = LruKind::DevStateWarm;
            }
            want[2] = static_cast<std::uint8_t>(dk);
        }
        if (host_state_evict) {
            LruKind hk = LruKind::HostStateCold;
            if (n.ckpt_tier == CheckpointTier::SharedAnchor) {
                hk = LruKind::HostStateAnchor;
            } else if (n.ckpt_tier == CheckpointTier::TurnAnchor && n.ckpt_hit_count > 0) {
                hk = LruKind::HostStateWarm;
            }
            want[3] = static_cast<std::uint8_t>(hk);
        }
        if (has_reclaimable_aux) { want[4] = static_cast<std::uint8_t>(LruKind::DeviceAux); }

        for (std::size_t slot = 0; slot < kLruSlotCount; ++slot) {
            const std::uint8_t cur_k = n.lru_kind[slot];
            if (cur_k != want[slot]) {
                if (cur_k != kNoLruKind) {
                    const auto kind = static_cast<LruKind>(cur_k);
                    if (kind == LruKind::DeviceKv || kind == LruKind::AnchorKvDev) {
                        // A migration unlinks the leaf and can reinsert it at the tail.
                        // Continue with its old successor so other lineages aren't skipped.
                        auto& cursor = demote_cursor(kind);
                        if (cursor && cursor->leaf == id) {
                            const auto next = n.lru[slot].next;
                            cursor          = DemoteCursor{next, next};
                        }
                    }
                    lrus[cur_k].remove(nodes, id, kind);
                }
                if (want[slot] != kNoLruKind) {
                    const auto kind = static_cast<LruKind>(want[slot]);
                    lrus[want[slot]].push_back(nodes, id, kind);
                    if (kind == LruKind::DeviceKv || kind == LruKind::AnchorKvDev) {
                        auto& cursor = demote_cursor(kind);
                        if (cursor && cursor->leaf == kInvalidId) cursor = DemoteCursor{id, id};
                    }
                }
            }
        }

        // 3. Reconcile exact O(1) accounting.
        auto& acc = accounted[id];
        if (acc.track_cat[0].size() != node_slot_tracks.size()) {
            acc.track_cat[0].assign(node_slot_tracks.size(), 0);
            acc.track_cat[1].assign(node_slot_tracks.size(), 0);
        }

        for (std::size_t ti = 0; ti < 2; ++ti) {
            const auto& blocks              = (ti == 0) ? n.device_blocks : n.host_blocks;
            const SlotRef& ckpt             = (ti == 0) ? n.device_checkpoint : n.host_checkpoint;
            const bool quarantined          = n.quarantined_readers[ti] > 0;
            const bool kv_evictable_subtree = !new_blocked[ti];
            const bool state_evict          = (ti == 0) ? dev_state_evict : host_state_evict;

            std::size_t new_evict_bytes = 0;
            std::size_t new_quar_bytes  = 0;

            for (std::size_t i = 0; i < blocks.size(); ++i) {
                const auto t     = node_slot_tracks[i];
                std::uint8_t cat = 0;
                if (blocks[i].valid()) {
                    if (quarantined) {
                        cat = 2;
                        new_quar_bytes += blocks[i].bytes;
                    } else if (kv_evictable_subtree ||
                               (ti == 0 && has_reclaimable_aux && reclaimable_aux(n, i))) {
                        cat = 1;
                        new_evict_bytes += blocks[i].bytes;
                    }
                }
                const std::uint8_t old = acc.track_cat[ti][i];
                if (old != cat) {
                    if (old == 1 && stats[ti].evictable_track_pages[t] > 0) {
                        --stats[ti].evictable_track_pages[t];
                    } else if (old == 2 && stats[ti].quarantined_track_pages[t] > 0) {
                        --stats[ti].quarantined_track_pages[t];
                    }
                    if (cat == 1) {
                        ++stats[ti].evictable_track_pages[t];
                    } else if (cat == 2) {
                        ++stats[ti].quarantined_track_pages[t];
                    }
                    acc.track_cat[ti][i] = cat;
                }
            }

            std::uint8_t new_sc = 0;
            if (ckpt.valid()) {
                if (quarantined) {
                    new_sc = 2;
                    new_quar_bytes += ckpt.bytes;
                } else if (state_evict) {
                    new_sc = 1;
                    new_evict_bytes += ckpt.bytes;
                }
            }
            const auto slab = new_sc == 1 ? ckpt.slab_id : kInvalidIndex;
            auto& old_slab  = acc.evictable_slab[ti];
            if (slab != old_slab) {
                auto& pool = ti == 0 ? device_tier->state_pool : host_tier->state_pool;
                if (old_slab != kInvalidIndex) pool->update_evictable(old_slab, false);
                if (slab != kInvalidIndex) pool->update_evictable(slab, true);
                old_slab = slab;
            }
            const std::uint8_t old_sc = acc.state_cat[ti];
            if (old_sc != new_sc) {
                if (old_sc == 1 && stats[ti].evictable_state_slots > 0) {
                    --stats[ti].evictable_state_slots;
                } else if (old_sc == 2 && stats[ti].quarantined_state_slots > 0) {
                    --stats[ti].quarantined_state_slots;
                }
                if (new_sc == 1) {
                    ++stats[ti].evictable_state_slots;
                } else if (new_sc == 2) {
                    ++stats[ti].quarantined_state_slots;
                }
                acc.state_cat[ti] = new_sc;
            }

            stats[ti].evictable_bytes =
                stats[ti].evictable_bytes - acc.evictable_bytes[ti] + new_evict_bytes;
            stats[ti].quarantined_bytes =
                stats[ti].quarantined_bytes - acc.quarantined_bytes[ti] + new_quar_bytes;
            acc.evictable_bytes[ti]   = new_evict_bytes;
            acc.quarantined_bytes[ti] = new_quar_bytes;
        }

        // 4. Propagate per-tier KV subtree & pin flips upward (amortized O(1) early-stop).
        const bool blk_chg0  = (old_blocked[0] != new_blocked[0]);
        const bool blk_chg1  = (old_blocked[1] != new_blocked[1]);
        const bool tier_chg0 = (old_has_tier[0] != new_has_tier[0]);
        const bool tier_chg1 = (old_has_tier[1] != new_has_tier[1]);
        if ((!blk_chg0 && !blk_chg1 && !tier_chg0 && !tier_chg1) || n.parent_id == kInvalidId) {
            break;
        }

        auto pit = nodes.find(n.parent_id);
        if (pit == nodes.end()) break;
        if (blk_chg0) {
            if (new_blocked[0]) {
                ++pit->second.pinned_children[0];
            } else if (pit->second.pinned_children[0] > 0) {
                --pit->second.pinned_children[0];
            }
        }
        if (blk_chg1) {
            if (new_blocked[1]) {
                ++pit->second.pinned_children[1];
            } else if (pit->second.pinned_children[1] > 0) {
                --pit->second.pinned_children[1];
            }
        }
        if (tier_chg0) {
            if (new_has_tier[0]) {
                ++pit->second.tier_kv_children[0];
            } else if (pit->second.tier_kv_children[0] > 0) {
                --pit->second.tier_kv_children[0];
            }
        }
        if (tier_chg1) {
            if (new_has_tier[1]) {
                ++pit->second.tier_kv_children[1];
            } else if (pit->second.tier_kv_children[1] > 0) {
                --pit->second.tier_kv_children[1];
            }
        }
        id = n.parent_id;
    }
}

void ContextStore::Impl::maybe_prune_empty_node(NodeId id) {
    while (id != kInvalidId) {
        auto it = nodes.find(id);
        if (it == nodes.end()) break;
        PrefixNode& n = it->second;
        if (n.child_count > 0 || n.total_track_active_refs > 0 || n.state_active_refs > 0 ||
            n.remote_readers[0] > 0 || n.remote_readers[1] > 0 || n.quarantined_readers[0] > 0 ||
            n.quarantined_readers[1] > 0 || n.migrating_kv_to_host || n.migrating_kv_to_device ||
            n.migrating_state_to_host || n.migrating_state_to_dev || n.has_any_storage()) {
            refresh_node(id);
            break;
        }

        const NodeId parent_id = n.parent_id;
        const PrefixKey key    = n.key;

        for (std::size_t slot = 0; slot < kLruSlotCount; ++slot) {
            const std::uint8_t k = n.lru_kind[slot];
            if (k != kNoLruKind) { lrus[k].remove(nodes, id, static_cast<LruKind>(k)); }
        }
        refresh_node(id);
        children_index.erase(ParentChildKey{parent_id, key, n.provenance});
        accounted.erase(id);
        nodes.erase(id);

        if (parent_id != kInvalidId) {
            auto pit = nodes.find(parent_id);
            if (pit != nodes.end() && pit->second.child_count > 0) {
                --pit->second.child_count;
            }
        }
        id = parent_id;
    }
}

void ContextStore::Impl::touch_node_lrus(NodeId id, bool update_clock) {
    auto it = nodes.find(id);
    if (it == nodes.end()) return;
    if (update_clock) { it->second.last_access_tick = ++access_clock; }
    for (std::size_t slot = 0; slot < kLruSlotCount; ++slot) {
        const std::uint8_t k = it->second.lru_kind[slot];
        if (k != kNoLruKind) { lrus[k].touch(nodes, id, static_cast<LruKind>(k)); }
    }
}

TableRow ContextStore::Impl::ensure_table_row(SequenceRecord& seq) {
    if (seq.row != kInvalidIndex) return seq.row;
    if (free_table_rows.empty()) {
        throw std::runtime_error("ContextStore exhausted max_active_seqs table_row budget");
    }
    seq.row = free_table_rows.back();
    free_table_rows.pop_back();
    return seq.row;
}

bool ContextStore::Impl::tip_intact(const std::vector<NodeId>& path, std::uint32_t length,
                                    bool allow_host_hit) const {
    if (!schema.has_windowed_tracks && node_slot_tracks.size() == schema.track_count()) return true;
    const auto& tip        = nodes.at(path[length - 1]);
    const std::uint32_t tc = schema.track_count();
    for (std::uint32_t t = 0; t < tc; ++t) {
        if (seal_delay(t) && owns_block(length - 1)) {
            const auto i = template_slot[t];
            if (!tip.device_blocks[i].valid() && !(allow_host_hit && tip.host_blocks[i].valid())) {
                return false;
            }
        }
        const std::uint32_t wb = schema.paged_tracks[t].spec.sliding_window_blocks;
        if (wb == 0) continue;
        const std::uint32_t win_begin = length > wb ? (length - wb) : 0;
        for (std::uint32_t b = win_begin; b < length; ++b) {
            if (!owns_block(b)) continue;
            const auto& node = nodes.at(path[b]);
            const bool ok =
                node.device_blocks[t].valid() || (allow_host_hit && node.host_blocks[t].valid());
            if (!ok) return false;
        }
    }
    return true;
}

TierCapacity ContextStore::Impl::build_tier_capacity(StorageTier tier) const {
    const auto& tp         = tier_pools(tier);
    const std::size_t ti   = tier_idx(tier);
    const auto& st         = stats[ti];
    const std::uint32_t tc = schema.track_count();

    TierCapacity out;
    out.total_bytes             = tp.arena.total_bytes();
    out.usable_bytes            = tp.arena.usable_bytes();
    out.shared_free_chunk_bytes = tp.arena.free_bytes();
    out.waterline_gap_bytes     = tp.arena.waterline_gap_bytes();
    out.retiring_bytes          = retirement.pending_bytes(tier);
    out.evictable_bytes         = st.evictable_bytes;
    out.quarantined_bytes       = st.quarantined_bytes;
    out.tracks.resize(tc);

    std::size_t raw_live_bytes        = 0;
    std::size_t paged_free_slot_bytes = 0;

    for (std::uint32_t t = 0; t < tc; ++t) {
        auto& tr             = out.tracks[t];
        tr.track_id          = t;
        tr.residency         = schema.paged_tracks[t].spec.residency;
        tr.evictable_pages   = st.evictable_track_pages[t];
        tr.quarantined_pages = st.quarantined_track_pages[t];
        tr.retiring_pages    = retirement.pending_track_slots(tier, t);
        if (tp.track_pools[t]) {
            const auto& pool        = *tp.track_pools[t];
            tr.free_pages           = pool.free_slots_in_slabs();
            tr.live_pages           = pool.live_slots() >= tr.retiring_pages
                                          ? (pool.live_slots() - tr.retiring_pages)
                                          : 0;
            tr.allocated_slab_bytes = pool.allocated_slab_bytes();
            out.allocated_slab_bytes += tr.allocated_slab_bytes;
            out.slab_free_bytes += pool.free_slot_bytes();
            paged_free_slot_bytes += pool.free_slot_bytes();
            raw_live_bytes += pool.live_bytes();
        }
    }

    out.state.evictable_slots   = st.evictable_state_slots;
    out.state.quarantined_slots = st.quarantined_state_slots;
    out.state.retiring_slots    = retirement.pending_state_slots(tier);
    if (tp.state_pool) {
        const auto& sp              = *tp.state_pool;
        out.state.free_slots        = sp.free_slots();
        out.state.live_slots        = sp.live_slots() >= out.state.retiring_slots
                                          ? (sp.live_slots() - out.state.retiring_slots)
                                          : 0;
        out.state.allocated_bytes   = sp.allocated_bytes();
        out.allocated_slab_bytes += sp.allocated_bytes();
        out.slab_free_bytes += sp.free_slot_bytes();
        raw_live_bytes += sp.live_bytes();
    }

    out.live_bytes = raw_live_bytes >= out.retiring_bytes ? (raw_live_bytes - out.retiring_bytes)
                                                          : 0;
    const std::size_t non_pinned = out.evictable_bytes + out.quarantined_bytes;
    out.pinned_bytes = out.live_bytes >= non_pinned ? (out.live_bytes - non_pinned) : 0;

    // Logical evictable payload includes state, but only complete slabs can fund KV.
    std::size_t shared_reclaimable = out.shared_free_chunk_bytes + out.evictable_bytes;
    if (tp.state_pool) {
        const auto& sp = *tp.state_pool;
        shared_reclaimable -= st.evictable_state_slots * sp.layout().stride_bytes;
        shared_reclaimable += sp.reclaimable_slabs() * sp.layout().slab_bytes;
    }

    out.avail_bytes = shared_reclaimable + paged_free_slot_bytes;

    if (schema.block_tokens > 0) {
        const std::size_t per_block =
            (tier == StorageTier::Device)
                ? (schema.device_full_bytes_per_block > 0 ? schema.device_full_bytes_per_block
                                                          : schema.device_windowed_bytes_per_block)
                : schema.host_paged_bytes_per_block;
        if (per_block > 0) {
            std::size_t usable_for_tokens = shared_reclaimable;
            std::uint32_t contributing    = 0;
            std::size_t contrib_free      = 0;
            for (std::uint32_t t = 0; t < tc; ++t) {
                if (!tp.track_pools[t]) continue;
                const bool counts =
                    (tier == StorageTier::Host) ||
                    (schema.paged_tracks[t].spec.residency == TrackResidency::DeviceResident &&
                     (schema.device_full_bytes_per_block == 0 ||
                      schema.paged_tracks[t].spec.sliding_window_blocks == 0));
                if (counts) {
                    ++contributing;
                    contrib_free += tp.track_pools[t]->free_slot_bytes();
                }
            }
            if (contributing == 1) usable_for_tokens += contrib_free;

            const std::uint64_t avail_blocks =
                static_cast<std::uint64_t>(usable_for_tokens / per_block);
            out.avail_tokens = avail_blocks * schema.block_tokens * config.cp_size;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// ContextStore public lifecycle & matching
// ---------------------------------------------------------------------------

ContextStore::ContextStore(CompiledContextSchema schema, ContextStoreConfig config)
    : impl_(std::make_unique<Impl>(std::move(schema), config)) {}

ContextStore::~ContextStore()                            = default;
ContextStore::ContextStore(ContextStore&&) noexcept      = default;
ContextStore& ContextStore::operator=(ContextStore&&) noexcept = default;

const CompiledContextSchema& ContextStore::schema() const noexcept { return impl_->schema; }
const ContextStoreConfig& ContextStore::config() const noexcept { return impl_->config; }

std::vector<PrefixKey>
ContextStore::compute_prefix_keys(std::uint64_t namespace_id, std::span<const TokenId> tokens,
                                  std::span<const MultimodalTag> mm_tags) const {
    return ninfer::context::compute_prefix_keys(namespace_id, impl_->schema.kv_abi_fingerprint,
                                                impl_->schema.block_tokens, tokens, mm_tags);
}

bool ContextStore::owns_block(std::uint32_t logical_block_index) const noexcept {
    return impl_->owns_block(logical_block_index);
}

PrefixMatch ContextStore::match_prefix(std::span<const PrefixKey> keys, bool allow_host_hit) const {
    return match_prefix(keys, PrefixMatchOptions{.allow_host_hit = allow_host_hit});
}

PrefixMatch ContextStore::match_prefix(std::span<const PrefixKey> keys,
                                       PrefixMatchOptions options) const {
    const bool allow_host_hit = options.allow_host_hit;
    PrefixMatch out;
    if (keys.empty() || impl_->schema.paged_tracks.empty()) return out;

    const auto& schema          = impl_->schema;
    const auto tc               = schema.track_count();
    const bool hybrid_relaxed   = schema.has_hybrid_bounded_replay && !options.require_exact;
    const bool allow_approx     = hybrid_relaxed && !options.require_checkpoint;
    auto cold_limit             = std::numeric_limits<std::uint32_t>::max();
    if (hybrid_relaxed && options.prompt_tokens && options.min_uncached_tail) {
        cold_limit = options.prompt_tokens > options.min_uncached_tail
                         ? (options.prompt_tokens - options.min_uncached_tail) / schema.block_tokens
                         : 0;
    }
    auto eligible = [&](std::uint32_t len, CheckpointScope scope) {
        if (!schema.has_state_image()) return true;
        if (options.require_exact || schema.has_durable_state)
            return scope == CheckpointScope::FullExact;
        if (options.require_checkpoint && scope < CheckpointScope::EncoderRegion1Only) return false;
        return scope >= CheckpointScope::FullYoCo || len <= cold_limit;
    };

    // Each Exact edge can fork into a single approximate suffix. Visit the Exact
    // spine first, then each suffix once, retaining the common path in place.
    std::vector<NodeId> path;
    path.reserve(keys.size());

    struct Candidate {
        std::uint32_t blocks  = 0;
        NodeId tip            = kInvalidId;
        CheckpointScope scope = CheckpointScope::None;
        StorageTier tier      = StorageTier::Device;
    };

    Candidate best, device;
    // A shorter warm ancestor may exceed the cold tail cap. At equal depth
    // prefer stronger state, then the first (Exact) path.
    auto consider = [&](Candidate& candidate, std::uint32_t limit, std::uint32_t base, bool host) {
        for (auto len = limit; len > base && len >= candidate.blocks; --len) {
            const auto& n       = impl_->nodes.at(path[len - 1]);
            const bool use_host = host && n.host_ckpt_scope > n.device_ckpt_scope;
            const auto scope    = use_host ? n.host_ckpt_scope : n.device_ckpt_scope;
            if (len == candidate.blocks && scope <= candidate.scope) break;
            if (!eligible(len, scope) || !impl_->tip_intact(path, len, host)) continue;
            candidate = {len, n.id, scope, use_host ? StorageTier::Host : StorageTier::Device};
            break;
        }
    };

    struct Fork {
        NodeId id;
        std::uint32_t device_limit;
    };

    SmallVector<Fork, 4> forks;
    NodeId raw_tip    = kInvalidId;
    NodeId next       = kInvalidId;
    auto device_limit = std::numeric_limits<std::uint32_t>::max();
    do {
        const auto base  = next ? impl_->nodes.at(next).depth : 0U;
        bool approximate = next != kInvalidId;
        path.resize(base);
        while (path.size() < keys.size()) {
            const auto b = static_cast<std::uint32_t>(path.size());
            if (!next) {
                const auto parent = b ? path.back() : kInvalidId;
                auto child        = [&](KvProvenance provenance) {
                    const auto it = impl_->children_index.find({parent, keys[b], provenance});
                    return it == impl_->children_index.end() ? kInvalidId : it->second;
                };
                if (!approximate) {
                    next = child(KvProvenance::Exact);
                    if (allow_approx) {
                        const auto alt = child(KvProvenance::ApproxEncoderReplay);
                        if (next && alt) forks.push_back(Fork{alt, device_limit});
                        if (!next) next = alt;
                    }
                } else {
                    next = child(KvProvenance::ApproxEncoderReplay);
                }
                if (!next) break;
            }
            const auto& n  = impl_->nodes.at(next);
            next           = kInvalidId;
            approximate    = n.provenance == KvProvenance::ApproxEncoderReplay;
            bool available = true;
            for (std::uint32_t t = 0; t < tc; ++t) {
                const auto delay = impl_->seal_delay(t);
                if (b < delay || !impl_->owns_block(b - delay) || impl_->is_windowed_track(t))
                    continue;
                const bool direct = impl_->native_tier_for_track(t) == StorageTier::Host;
                if (!direct && n.device_blocks[t].valid()) continue;
                if ((!direct && !allow_host_hit) || !n.host_blocks[t].valid()) {
                    available = false;
                    break;
                }
                if (!direct) device_limit = std::min(device_limit, b);
            }
            if (!available) break;
            path.push_back(n.id);
        }

        const auto raw = static_cast<std::uint32_t>(path.size());
        if (raw > out.raw_kv_blocks) {
            out.raw_kv_blocks = raw;
            raw_tip           = path.back();
        }
        consider(best, raw, base, allow_host_hit);
        // The deepest device-only path can belong to a sibling of a Host hit.
        if (allow_host_hit) consider(device, std::min(device_limit, raw), base, false);
        if (forks.empty()) break;
        next         = forks.back().id;
        device_limit = forks.back().device_limit;
        forks.pop_back();
    } while (true);

    // Hints include the raw suffix even when state or the tail window clips the hit.
    for (auto id = raw_tip; id != kInvalidId;) {
        const auto& n = impl_->nodes.at(id);
        if (n.wants_checkpoint && !n.device_checkpoint.valid() && !n.host_checkpoint.valid()) {
            out.fork_hint_blocks.push_back(n.depth);
            out.wants_checkpoint_hint = true;
        }
        id = n.parent_id;
    }
    std::reverse(out.fork_hint_blocks.begin(), out.fork_hint_blocks.end());

    if (!best.blocks) return out;
    if (!allow_host_hit) device = best;
    out.device_only_blocks           = device.blocks;
    out.device_only_checkpoint_scope = device.scope;
    if (device.scope != CheckpointScope::None) out.device_only_checkpoint_node = device.tip;
    out.matched_blocks   = best.blocks;
    out.checkpoint_scope = best.scope;
    out.checkpoint_tier  = best.tier;
    out.provenance       = impl_->nodes.at(best.tip).provenance;
    if (best.scope != CheckpointScope::None) out.checkpoint_node = best.tip;
    const auto effective_blocks = best.blocks;
    auto best_tip               = best.tip;
    if (out.checkpoint_scope == CheckpointScope::None)
        out.exact_replay_tokens =
            std::min(effective_blocks * schema.block_tokens, schema.exact_replay_tokens);

    path.resize(effective_blocks);
    for (auto len = effective_blocks; len && path[len - 1] != best_tip; --len) {
        path[len - 1] = best_tip;
        best_tip      = impl_->nodes.at(best_tip).parent_id;
    }
    out.node_ids = std::move(path);
    for (std::uint32_t b = 0; b < effective_blocks; ++b) {
        const PrefixNode& n = impl_->nodes.at(out.node_ids[b]);
        if (n.wants_checkpoint) out.wants_checkpoint_hint = true;
        bool block_needs_promote = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tspec = impl_->schema.paged_tracks[t].spec;
            if (tspec.residency != TrackResidency::DeviceResident) continue;
            if (tspec.sliding_window_blocks > 0 &&
                b + tspec.sliding_window_blocks < effective_blocks) {
                continue;
            }
            const auto count_promote = [&](std::uint32_t i) {
                if (!n.device_blocks[i].valid() && n.host_blocks[i].valid()) {
                    block_needs_promote = true;
                    out.host_promote_bytes += n.host_blocks[i].bytes;
                }
            };
            count_promote(t);
            if (impl_->seal_delay(t)) count_promote(impl_->template_slot[t]);
        }
        if (block_needs_promote) {
            ++out.host_only_blocks;
            out.promote_kv_nodes.push_back(n.id);
        }
    }

    if (out.checkpoint_tier == StorageTier::Host)
        out.host_promote_bytes += impl_->nodes.at(*out.checkpoint_node).host_checkpoint.bytes;
    return out;
}

SequenceId ContextStore::create_sequence() {
    const SequenceId id = impl_->next_seq_id++;
    SequenceRecord rec;
    rec.id                 = id;
    const std::uint32_t tc = impl_->schema.track_count();
    rec.published_track_blocks.assign(tc, 0);
    rec.track_window_begin.assign(tc, 0);
    rec.tail_blocks.resize(tc);
    impl_->sequences.emplace(id, std::move(rec));
    return id;
}

std::optional<AttachResult> ContextStore::attach_prefix(SequenceId seq_id, const PrefixMatch& match,
                                                        ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::attach_prefix unknown sequence");
    }
    auto& seq = sit->second;
    if (!seq.pinned_nodes.empty() || seq.state_slot.valid()) {
        throw std::logic_error("ContextStore::attach_prefix already attached");
    }
    if (match.node_ids.size() != match.matched_blocks) {
        throw std::invalid_argument("ContextStore::attach_prefix match.node_ids size mismatch");
    }

    if (seq.row == kInvalidIndex && impl_->free_table_rows.empty()) { return std::nullopt; }
    const TableRow row     = impl_->ensure_table_row(seq);
    const std::uint32_t tc = impl_->schema.track_count();

    AttachResult res;
    res.table_row = row;

    for (NodeId nid : match.node_ids) {
        if (!impl_->nodes.contains(nid)) return std::nullopt;
    }

    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint32_t wb = impl_->schema.paged_tracks[t].spec.sliding_window_blocks;
        seq.track_window_begin[t] =
            (wb > 0 && match.matched_blocks > wb) ? (match.matched_blocks - wb) : 0;
    }

    SmallVector<SlotRef, 4> frontiers;
    auto fail = [&]() -> std::optional<AttachResult> {
        for (const auto& slot : frontiers) impl_->free_slot_immediately(slot);
        return std::nullopt;
    };
    if (match.matched_blocks && impl_->owns_block(match.matched_blocks - 1)) {
        const auto& tip = impl_->nodes.at(match.node_ids.back());
        for (std::size_t i = tc; i < impl_->node_slot_tracks.size(); ++i) {
            if (!patch || (!tip.device_blocks[i].valid() && !tip.host_blocks[i].valid())) {
                return fail();
            }
            auto slot =
                impl_->alloc_track_slot_raw(StorageTier::Device, impl_->node_slot_tracks[i]);
            if (!slot) return fail();
            frontiers.push_back(*slot);
        }
    }

    if (impl_->schema.has_state_image()) {
        if (match.checkpoint_node.has_value()) {
            auto cit = impl_->nodes.find(*match.checkpoint_node);
            if (cit == impl_->nodes.end()) return fail();
            PrefixNode& cn = cit->second;
            // Record confirmed reuse hit (promotes TurnAnchor from Cold -> Warm in O(1)).
            if (cn.ckpt_hit_count < std::numeric_limits<std::uint16_t>::max()) {
                ++cn.ckpt_hit_count;
            }
            if (cn.device_checkpoint.valid() && cn.device_ckpt_scope >= match.checkpoint_scope) {
                seq.state_slot               = cn.device_checkpoint;
                seq.borrowed_checkpoint_node = *match.checkpoint_node;
                seq.state_shared_immutable   = true;
                ++cn.state_active_refs;
                impl_->refresh_node(*match.checkpoint_node);
                impl_->touch_node_lrus(*match.checkpoint_node);
            } else if (cn.host_checkpoint.valid() && cn.host_ckpt_scope >= match.checkpoint_scope) {
                res.needs_state_promote = true;
                auto fresh              = impl_->alloc_state_slot_raw(StorageTier::Device);
                if (!fresh.has_value()) return fail();
                seq.state_slot             = *fresh;
                seq.state_shared_immutable = false;
                if (patch) {
                    ++cn.state_active_refs;
                    seq.host_promote_pin = *match.checkpoint_node;
                    impl_->refresh_node(*match.checkpoint_node);
                    impl_->touch_node_lrus(*match.checkpoint_node);
                    patch->record_ops.push_back(RecordOp{
                        RecordOp::Kind::PromoteH2D,
                        StorageTier::Host,
                        StorageTier::Device,
                        kStateTrackId,
                        cn.host_checkpoint.byte_offset,
                        fresh->byte_offset,
                        fresh->bytes,
                    });
                }
            } else {
                return fail();
            }
        } else {
            auto fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!fresh.has_value()) return fail();
            seq.state_slot             = *fresh;
            seq.state_shared_immutable = false;
            if (patch) {
                patch->record_ops.push_back(RecordOp{
                    RecordOp::Kind::ClearState,
                    StorageTier::Device,
                    StorageTier::Device,
                    kStateTrackId,
                    0,
                    fresh->byte_offset,
                    fresh->bytes,
                });
            }
        }
    }

    seq.pinned_nodes = match.node_ids;
    seq.published_track_blocks.assign(tc, match.matched_blocks);
    if (match.matched_blocks) {
        const auto b    = match.matched_blocks - 1;
        const auto& tip = impl_->nodes.at(match.node_ids.back());
        for (std::size_t i = tc; i < impl_->node_slot_tracks.size(); ++i) {
            const auto t                  = impl_->node_slot_tracks[i];
            seq.published_track_blocks[t] = b;
            const SlotRef dst             = impl_->owns_block(b) ? frontiers[i - tc] : SlotRef{};
            seq.tail_blocks[t].push_back(dst);
            if (!dst.valid()) continue;
            const auto src =
                tip.device_blocks[i].valid() ? tip.device_blocks[i] : tip.host_blocks[i];
            impl_->register_slot_owner(dst, SlotOwner{SlotOwner::Kind::SeqTail, seq_id, b});
            patch->record_ops.push_back(
                RecordOp{src.tier == StorageTier::Device ? RecordOp::Kind::RelocatePage
                                                         : RecordOp::Kind::PromoteH2D,
                         src.tier, dst.tier, t, src.byte_offset, dst.byte_offset, dst.bytes});
            impl_->emit_page_write(patch, row, t, b, dst);
        }
    }
    for (std::uint32_t b = 0; b < match.matched_blocks; ++b) {
        const NodeId nid = match.node_ids[b];
        PrefixNode& n    = impl_->nodes.at(nid);
        bool needs_prom  = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (b < seq.track_window_begin[t]) continue;
            ++n.track_active_refs[t];
            ++n.total_track_active_refs;
            const auto delay = impl_->seal_delay(t);
            if (b < delay || !impl_->owns_block(b - delay)) continue;
            if (impl_->native_tier_for_track(t) == StorageTier::Device) {
                if (n.device_blocks[t].valid()) {
                    impl_->emit_page_write(patch, row, t, b - delay, n.device_blocks[t]);
                } else if (n.host_blocks[t].valid()) {
                    needs_prom = true;
                }
            } else if (n.host_blocks[t].valid()) {
                impl_->emit_page_write(patch, row, t, b - delay, n.host_blocks[t]);
            }
        }
        if (needs_prom) res.blocks_needing_promote.push_back(nid);
        impl_->refresh_node(nid);
        impl_->touch_node_lrus(nid);
    }

    return res;
}

std::optional<SlotRef> ContextStore::allocate_tail_block(SequenceId seq_id, std::uint32_t track_id,
                                                         ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::allocate_tail_block unknown sequence");
    }
    if (track_id >= impl_->schema.track_count()) {
        throw std::out_of_range("ContextStore::allocate_tail_block invalid track_id");
    }
    auto& seq              = sit->second;
    const TableRow row     = impl_->ensure_table_row(seq);
    const std::uint32_t lb = static_cast<std::uint32_t>(seq.published_track_blocks[track_id] +
                                                        seq.tail_blocks[track_id].size());

    if (!impl_->owns_block(lb)) {
        seq.tail_blocks[track_id].push_back(SlotRef{});
        return SlotRef{};
    }

    const StorageTier tier = impl_->native_tier_for_track(track_id);
    auto slot              = impl_->alloc_track_slot_raw(tier, track_id);
    if (!slot.has_value()) return std::nullopt;

    seq.tail_blocks[track_id].push_back(*slot);
    impl_->register_slot_owner(*slot, SlotOwner{SlotOwner::Kind::SeqTail, seq_id, lb});
    impl_->emit_page_write(patch, row, track_id, lb, *slot);
    return slot;
}

bool ContextStore::prepare_step(SequenceId seq_id,
                                std::span<const std::uint32_t> target_track_blocks,
                                StateStepAction state_action, ContextStepPatch& patch,
                                RetirementFence relocate_fence, std::uint64_t step_id,
                                bool speculative_state_cow, bool* out_froze_source,
                                std::optional<RetirementFence> evict_fence) {
    if (out_froze_source) *out_froze_source = false;
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::prepare_step unknown sequence");
    }
    const std::uint32_t tc = impl_->schema.track_count();
    if (target_track_blocks.size() != tc) {
        throw std::invalid_argument("ContextStore::prepare_step target_track_blocks size mismatch");
    }
    auto& seq          = sit->second;
    const TableRow row = impl_->ensure_table_row(seq);

    ContextStepPatch reloc_patch;
    ContextStepPatch seq_patch;

    SmallVector<std::uint32_t, 4> added_per_track;
    added_per_track.assign(tc, 0);

    auto rollback = [&]() {
        for (std::uint32_t t = 0; t < tc; ++t) {
            for (std::uint32_t k = 0; k < added_per_track[t]; ++k) {
                const SlotRef s = seq.tail_blocks[t].back();
                seq.tail_blocks[t].pop_back();
                impl_->free_slot_immediately(s);
            }
        }
        append_patch(patch, reloc_patch);
    };

    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint32_t target = target_track_blocks[t];
        while (seq.published_track_blocks[t] + seq.tail_blocks[t].size() < target) {
            auto s = allocate_tail_block(seq_id, t, &seq_patch);
            if (!s.has_value()) {
                const StorageTier tier = impl_->native_tier_for_track(t);
                (void)impl_->retract_waterline_impl(
                    tier, impl_->schema.paged_tracks[t].slab_bytes, reloc_patch, relocate_fence,
                    evict_fence);
                s = allocate_tail_block(seq_id, t, &seq_patch);
                if (!s.has_value()) {
                    rollback();
                    return false;
                }
            }
            ++added_per_track[t];
        }
    }

    if (impl_->schema.has_state_image()) {
        StateBinding binding;
        binding.seq_id    = seq_id;
        binding.table_row = row;

        const auto demand = seq.state_demand(state_action, speculative_state_cow);

        if (!seq.state_slot.valid()) {
            auto fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!fresh.has_value()) {
                (void)impl_->retract_waterline_impl(
                    StorageTier::Device, impl_->schema.state_image->slab_bytes, reloc_patch,
                    relocate_fence, evict_fence);
                fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
                if (!fresh.has_value()) {
                    rollback();
                    return false;
                }
            }
            seq.state_slot             = *fresh;
            seq.state_shared_immutable = false;
            binding.src_byte_offset    = kInvalidByteOffset;
            binding.dst_byte_offset    = fresh->byte_offset;
            binding.zero_init_src      = true;
            seq_patch.record_ops.push_back(RecordOp{
                RecordOp::Kind::ClearState,
                StorageTier::Device,
                StorageTier::Device,
                kStateTrackId,
                0,
                fresh->byte_offset,
                fresh->bytes,
            });
            SequenceRecord::StepBorrowPin step_pin{};
            step_pin.step_id = step_id;
            if (seq.host_promote_pin != kInvalidId) {
                step_pin.primary     = seq.host_promote_pin;
                seq.host_promote_pin = kInvalidId;
            }
            seq.pending_step_borrows.push_back(step_pin);
        } else if (demand != SequenceRecord::StateDemand::InPlace) {
            auto dst = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!dst.has_value() && demand == SequenceRecord::StateDemand::Required) {
                (void)impl_->retract_waterline_impl(
                    StorageTier::Device, impl_->schema.state_image->slab_bytes, reloc_patch,
                    relocate_fence, evict_fence);
                dst = impl_->alloc_state_slot_raw(StorageTier::Device);
            }
            if (!dst.has_value()) {
                if (demand == SequenceRecord::StateDemand::OptionalFreeze) {
                    // Graceful degradation: skip optional Overlap=1 freeze when HBM is tight!
                    binding.src_byte_offset = seq.state_slot.byte_offset;
                    binding.dst_byte_offset = seq.state_slot.byte_offset;
                    binding.zero_init_src   = false;
                    SequenceRecord::StepBorrowPin step_pin{};
                    step_pin.step_id = step_id;
                    if (seq.host_promote_pin != kInvalidId) {
                        step_pin.primary     = seq.host_promote_pin;
                        seq.host_promote_pin = kInvalidId;
                    }
                    seq.pending_step_borrows.push_back(step_pin);
                } else {
                    rollback();
                    return false;
                }
            } else {
                binding.src_byte_offset = seq.state_slot.byte_offset;
                binding.dst_byte_offset = dst->byte_offset;
                binding.zero_init_src   = false;
                SequenceRecord::StepBorrowPin step_pin{};
                step_pin.step_id = step_id;
                if (seq.host_promote_pin != kInvalidId) {
                    step_pin.secondary   = seq.host_promote_pin;
                    seq.host_promote_pin = kInvalidId;
                }
                if (seq.state_shared_immutable) {
                    if (seq.borrowed_checkpoint_node != kInvalidId) {
                        step_pin.primary = seq.borrowed_checkpoint_node;
                    }
                    // A later CP owner may still reject this reservation.
                    step_pin.rollback_src             = seq.state_slot;
                    step_pin.rollback_dst             = *dst;
                    step_pin.restore_shared_immutable = true;
                } else if (state_action == StateStepAction::CowFreezeSource) {
                    // Preserve old private slot for step-k publish (and allow safe rollback!).
                    step_pin.rollback_src = seq.state_slot;
                    step_pin.rollback_dst = *dst;
                    step_pin.froze_source = true;
                    seq.pending_frozen_captures.push_back(
                        SequenceRecord::StagedCaptureSlot{step_id, seq.state_slot});
                    if (out_froze_source) *out_froze_source = true;
                } else {
                    // speculative_state_cow on private slot: keep alive until commit / rollback.
                    step_pin.rollback_src = seq.state_slot;
                    step_pin.rollback_dst = *dst;
                }
                seq.pending_step_borrows.push_back(step_pin);
                seq.state_slot               = *dst;
                seq.borrowed_checkpoint_node = kInvalidId;
                seq.state_shared_immutable   = false;
            }
        } else {
            binding.src_byte_offset = seq.state_slot.byte_offset;
            binding.dst_byte_offset = seq.state_slot.byte_offset;
            binding.zero_init_src   = false;
            SequenceRecord::StepBorrowPin step_pin{};
            step_pin.step_id = step_id;
            if (seq.host_promote_pin != kInvalidId) {
                step_pin.primary     = seq.host_promote_pin;
                seq.host_promote_pin = kInvalidId;
            }
            seq.pending_step_borrows.push_back(step_pin);
        }
        seq_patch.state_bindings.push_back(binding);
    }

    append_patch(patch, reloc_patch);
    append_patch(patch, seq_patch);
    return true;
}

void ContextStore::commit_step(SequenceId seq_id, RetirementFence cow_retire_fence,
                               std::uint64_t step_id) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    auto& seq = sit->second;
    if (seq.pending_step_borrows.empty()) return;

    std::size_t idx = 0;
    if (step_id != 0) {
        bool found = false;
        for (std::size_t i = 0; i < seq.pending_step_borrows.size(); ++i) {
            if (seq.pending_step_borrows[i].step_id == step_id) {
                idx   = i;
                found = true;
                break;
            }
        }
        if (!found) return;
    }

    const auto pin = seq.pending_step_borrows[idx];
    seq.pending_step_borrows.erase(seq.pending_step_borrows.begin() +
                                   static_cast<std::ptrdiff_t>(idx));
    if (pin.primary != kInvalidId) {
        impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, cow_retire_fence);
    }
    if (pin.secondary != kInvalidId) {
        impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, cow_retire_fence);
    }
    if (pin.froze_source) {
        // If caller never published/discarded the frozen capture by the time step k+1 commits,
        // retire it safely here so it never leaks.
        for (std::size_t i = 0; i < seq.pending_frozen_captures.size(); ++i) {
            if (seq.pending_frozen_captures[i].step_id == pin.step_id) {
                const SlotRef s = seq.pending_frozen_captures[i].slot;
                seq.pending_frozen_captures.erase(seq.pending_frozen_captures.begin() +
                                                  static_cast<std::ptrdiff_t>(i));
                impl_->retire_slot(s, cow_retire_fence);
                break;
            }
        }
    } else if (pin.rollback_src.valid() && !pin.restore_shared_immutable) {
        impl_->retire_slot(pin.rollback_src, cow_retire_fence);
    }
}

bool ContextStore::rollback_step(SequenceId seq_id, RetirementFence discard_fence,
                                 std::uint64_t step_id) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return false;
    auto& seq = sit->second;
    if (seq.pending_step_borrows.empty()) return false;

    std::size_t idx = seq.pending_step_borrows.size() - 1U;
    if (step_id != 0) {
        bool found = false;
        for (std::size_t i = seq.pending_step_borrows.size(); i-- > 0;) {
            if (seq.pending_step_borrows[i].step_id == step_id) {
                idx   = i;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }

    const auto pin = seq.pending_step_borrows[idx];
    seq.pending_step_borrows.erase(seq.pending_step_borrows.begin() +
                                   static_cast<std::ptrdiff_t>(idx));

    if (pin.secondary != kInvalidId) {
        impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, discard_fence);
    }

    if (pin.froze_source) {
        // Check if frozen capture is still unpublished; if so reclaim ownership directly.
        bool was_unpublished = false;
        for (std::size_t i = 0; i < seq.pending_frozen_captures.size(); ++i) {
            if (seq.pending_frozen_captures[i].step_id == pin.step_id) {
                seq.pending_frozen_captures.erase(seq.pending_frozen_captures.begin() +
                                                  static_cast<std::ptrdiff_t>(i));
                was_unpublished = true;
                break;
            }
        }
        if (pin.rollback_dst.valid()) impl_->retire_slot(pin.rollback_dst, discard_fence);
        if (was_unpublished) {
            seq.state_slot               = pin.rollback_src;
            seq.state_shared_immutable   = false;
            seq.borrowed_checkpoint_node = kInvalidId;
            if (pin.primary != kInvalidId) {
                impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
            }
            return true;
        }
        // Otherwise publish_frozen_checkpoint ALREADY moved the slot into pin.primary!
        // Transfer pin.primary's StateActive ref seamlessly to seq.borrowed_checkpoint_node!
        if (pin.restore_shared_immutable && pin.primary != kInvalidId &&
            pin.rollback_src.valid()) {
            seq.state_slot               = pin.rollback_src;
            seq.state_shared_immutable   = true;
            seq.borrowed_checkpoint_node = pin.primary;
            return true;
        }
        if (pin.primary != kInvalidId) {
            impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
        }
        return false;
    }

    if (pin.rollback_src.valid() && pin.rollback_dst.valid()) {
        impl_->retire_slot(pin.rollback_dst, discard_fence);
        seq.state_slot = pin.rollback_src;
        if (pin.restore_shared_immutable) {
            seq.state_shared_immutable   = true;
            seq.borrowed_checkpoint_node = pin.primary;
        } else {
            seq.state_shared_immutable   = false;
            seq.borrowed_checkpoint_node = kInvalidId;
            if (pin.primary != kInvalidId) {
                impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
            }
        }
        return true;
    }

    if (pin.primary != kInvalidId) {
        impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
    }
    return false;
}

BlockPublishResult ContextStore::publish_full_block(SequenceId seq_id, std::uint32_t block_index,
                                                    PrefixKey key, RetirementFence dedup_fence,
                                                    ContextStepPatch* patch,
                                                    KvProvenance provenance) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::publish_full_block unknown sequence");
    }
    return impl_->publish_block(sit->second, block_index, key, dedup_fence, patch, provenance);
}

BlockPublishResult ContextStore::Impl::publish_block(SequenceRecord& seq, std::uint32_t depth,
                                                     PrefixKey key, RetirementFence fence,
                                                     ContextStepPatch* patch,
                                                     KvProvenance provenance,
                                                     std::span<const std::uint32_t> import_limits) {
    if (depth > seq.pinned_nodes.size()) {
        throw std::invalid_argument(
            "ContextStore::publish_full_block must publish the oldest unpublished block in order");
    }

    const auto tc        = schema.track_count();
    const bool extending = depth == seq.pinned_nodes.size();
    BlockPublishResult res;
    if (!extending) {
        res.node_id      = seq.pinned_nodes[depth];
        if (nodes.at(res.node_id).provenance != provenance)
            throw std::invalid_argument("KV provenance changed on an already published block");
        res.deduplicated = true;
    } else {
        const auto parent = depth ? seq.pinned_nodes.back() : kInvalidId;
        if (provenance == KvProvenance::Exact && parent != kInvalidId &&
            nodes.at(parent).provenance != KvProvenance::Exact)
            throw std::invalid_argument("Exact KV cannot extend approximate replay");
        const auto [it, inserted] =
            children_index.emplace(ParentChildKey{parent, key, provenance}, next_node_id);
        res.node_id      = it->second;
        res.deduplicated = !inserted;
        if (inserted) {
            ++next_node_id;
            auto& node     = nodes[res.node_id];
            node.id        = res.node_id;
            node.parent_id = parent;
            node.key       = key;
            node.provenance = provenance;
            node.depth     = depth;
            node.device_blocks.resize(node_slot_tracks.size());
            node.host_blocks.resize(node_slot_tracks.size());
            node.track_active_refs.assign(tc, 0);
            if (parent != kInvalidId) {
                auto& p = nodes.at(parent);
                ++p.child_count;
                if (config.fork_checkpoint_threshold &&
                    p.child_count >= config.fork_checkpoint_threshold) {
                    p.wants_checkpoint   = true;
                    res.wants_checkpoint = true;
                }
                refresh_node(parent);
            }
        }
        seq.pinned_nodes.push_back(res.node_id);
    }

    auto& node = nodes.at(res.node_id);
    node.last_compute_epoch = std::max(node.last_compute_epoch, fence.compute_epoch);
    const bool had_device   = res.deduplicated && node.has_any_device_block();
    const bool had_host     = res.deduplicated && node.has_any_host_block();
    if (res.deduplicated) res.wants_checkpoint = node.wants_checkpoint;
    for (std::uint32_t t = 0; t < tc; ++t) {
        auto& tail       = seq.tail_blocks[t];
        auto& published  = seq.published_track_blocks[t];
        const auto delay = seal_delay(t);
        // The first shifted node has no sealed page, but still pins the template.
        if (depth < delay && extending) {
            ++node.track_active_refs[t];
            ++node.total_track_active_refs;
        }
        if (!import_limits.empty() && depth >= import_limits[t] + delay) continue;
        if (depth >= delay && published == depth - delay &&
            (!tail.empty() || !owns_block(published))) {
            const auto page = published++;
            const auto slot = tail.empty() ? SlotRef{} : tail.pop_front();
            if (page < seq.track_window_begin[t]) {
                retire_slot(slot, fence);
                continue;
            }
            ++node.track_active_refs[t];
            ++node.total_track_active_refs;
            if (slot.valid()) {
                auto& dst =
                    slot.tier == StorageTier::Device ? node.device_blocks[t] : node.host_blocks[t];
                if (dst.valid()) {
                    retire_slot(slot, fence);
                    emit_page_write(patch, seq.row, t, page, dst);
                } else {
                    dst = slot;
                    if (res.deduplicated && slot.tier == StorageTier::Device) demote_cursors = {};
                    register_slot_owner(slot, SlotOwner{SlotOwner::Kind::NodeBlock, node.id, t});
                }
            }
        }

        // Only the first B-lag positions belong to this key. The final positions are
        // overwritten on continuation, even if a packed prefill already populated them.
        if (!delay || !patch || published != depth || tail.empty() || !tail.front().valid())
            continue;
        const auto i = template_slot[t];
        if (node.device_blocks[i].valid() || node.host_blocks[i].valid()) continue;
        const auto snapshot = alloc_track_slot_raw(StorageTier::Device, t);
        if (!snapshot) continue; // Still usable as an ancestor, never as a fork tip.
        const auto src        = tail.front();
        node.device_blocks[i] = *snapshot;
        if (res.deduplicated) demote_cursors = {};
        // Publication queues work after the already-issued flights covered by fence.
        // Preserve both endpoints through that patch even on immediate dedup or release.
        const auto epoch = fence.compute_epoch ? fence.compute_epoch + 1 : 0;
        register_slot_owner(src, SlotOwner{SlotOwner::Kind::SeqTail, seq.id, depth, epoch});
        register_slot_owner(*snapshot, SlotOwner{SlotOwner::Kind::NodeBlock, node.id, i, epoch});
        patch->record_ops.push_back(RecordOp{RecordOp::Kind::RelocatePage, src.tier, snapshot->tier,
                                             t, src.byte_offset, snapshot->byte_offset, src.bytes});
    }
    refresh_node(node.id);
    touch_node_lrus(node.id);
    if (!had_device && node.has_any_device_block())
        record_delta(PrefixDeltaKind::Add, StorageTier::Device, node);
    if (!had_host && node.has_any_host_block())
        record_delta(PrefixDeltaKind::Add, StorageTier::Host, node);
    return res;
}

bool ContextStore::publish_state_checkpoint(SequenceId seq_id, NodeId node_id,
                                            RetirementFence replace_fence, CheckpointTier tier,
                                            CheckpointScope scope) {
    if (!impl_->schema.has_state_image()) return false;
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::publish_state_checkpoint unknown sequence");
    }
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) {
        throw std::invalid_argument("ContextStore::publish_state_checkpoint unknown node");
    }
    auto& seq     = sit->second;
    PrefixNode& n = nit->second;
    if (!seq.state_slot.valid() || !n.can_publish(scope)) return false;

    if (seq.state_shared_immutable) {
        if (seq.borrowed_checkpoint_node != node_id || scope != n.device_ckpt_scope) return false;
        n.ckpt_tier          = max_ckpt_tier(n.ckpt_tier, tier);
        n.last_compute_epoch = std::max(n.last_compute_epoch, replace_fence.compute_epoch);
        impl_->refresh_node(node_id);
        impl_->touch_node_lrus(node_id);
        return true;
    }

    if (n.device_checkpoint.valid()) {
        n.ckpt_tier          = max_ckpt_tier(n.ckpt_tier, tier);
        n.last_compute_epoch = std::max(n.last_compute_epoch, replace_fence.compute_epoch);
        if (n.device_checkpoint_pinned()) {
            impl_->refresh_node(node_id);
            impl_->touch_node_lrus(node_id);
            return scope == n.device_ckpt_scope;
        }
        impl_->retire_slot(n.device_checkpoint, replace_fence);
        n.device_checkpoint = SlotRef{};
    }

    n.device_ckpt_scope          = scope;
    n.device_checkpoint          = seq.state_slot;
    n.ckpt_tier                  = max_ckpt_tier(n.ckpt_tier, tier);
    n.wants_checkpoint           = false;
    n.last_compute_epoch         = std::max(n.last_compute_epoch, replace_fence.compute_epoch);
    ++n.state_active_refs;
    seq.borrowed_checkpoint_node = node_id;
    seq.state_shared_immutable   = true;
    impl_->refresh_node(node_id);
    impl_->touch_node_lrus(node_id);
    return true;
}

bool ContextStore::publish_frozen_checkpoint(SequenceId seq_id, std::uint64_t freeze_step_id,
                                             NodeId node_id, RetirementFence replace_fence,
                                             CheckpointTier tier, CheckpointScope scope) {
    if (!impl_->schema.has_state_image()) return false;
    auto sit = impl_->sequences.find(seq_id);
    auto nit = impl_->nodes.find(node_id);
    if (sit == impl_->sequences.end() || nit == impl_->nodes.end()) return false;

    auto& seq = sit->second;
    if (!nit->second.can_publish(scope) ||
        (nit->second.device_checkpoint.valid() && nit->second.device_checkpoint_pinned() &&
         scope != nit->second.device_ckpt_scope))
        return false;
    SlotRef frozen{};
    bool found = false;
    for (std::size_t i = 0; i < seq.pending_frozen_captures.size(); ++i) {
        if (seq.pending_frozen_captures[i].step_id == freeze_step_id) {
            frozen = seq.pending_frozen_captures[i].slot;
            seq.pending_frozen_captures.erase(seq.pending_frozen_captures.begin() +
                                              static_cast<std::ptrdiff_t>(i));
            found = true;
            break;
        }
    }
    if (!found || !frozen.valid()) return false;

    PrefixNode& n = nit->second;
    n.ckpt_tier          = max_ckpt_tier(n.ckpt_tier, tier);
    n.wants_checkpoint   = false;
    n.last_compute_epoch = std::max(n.last_compute_epoch, replace_fence.compute_epoch);

    bool reused_existing = false;
    if (n.device_checkpoint.valid()) {
        if (n.device_checkpoint_pinned()) {
            reused_existing = true;
        } else {
            impl_->retire_slot(n.device_checkpoint, replace_fence);
            n.device_checkpoint = SlotRef{};
        }
    }
    if (!reused_existing) {
        n.device_ckpt_scope = scope;
        n.device_checkpoint = frozen;
    } else {
        // Step k+1 may still be reading `frozen` on GPU; retire it at replace_fence.
        impl_->retire_slot(frozen, replace_fence);
    }

    // Bind in-flight step k+1's borrow pin to node_id so `n.device_checkpoint` stays pinned
    // until step k+1 commits OR cleanly transfers to seq.borrowed_checkpoint_node on rollback!
    for (auto& pin : seq.pending_step_borrows) {
        if (pin.step_id == freeze_step_id && pin.froze_source) {
            if (pin.primary != kInvalidId && pin.primary != node_id) {
                impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, replace_fence);
            }
            ++n.state_active_refs;
            pin.primary                  = node_id;
            pin.rollback_src             = n.device_checkpoint;
            pin.restore_shared_immutable = true;
            break;
        }
    }

    impl_->refresh_node(node_id);
    impl_->touch_node_lrus(node_id);
    return true;
}

void ContextStore::discard_frozen_checkpoint(SequenceId seq_id, std::uint64_t freeze_step_id,
                                             RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    auto& seq = sit->second;
    for (std::size_t i = 0; i < seq.pending_frozen_captures.size(); ++i) {
        if (seq.pending_frozen_captures[i].step_id == freeze_step_id) {
            const SlotRef s = seq.pending_frozen_captures[i].slot;
            seq.pending_frozen_captures.erase(seq.pending_frozen_captures.begin() +
                                              static_cast<std::ptrdiff_t>(i));
            impl_->retire_slot(s, fence);
            break;
        }
    }
}

std::optional<std::uint64_t>
ContextStore::allocate_spec_checkpoint_slot(SequenceId seq_id, std::uint64_t step_id,
                                            ContextStepPatch& patch,
                                            RetirementFence relocate_fence,
                                            std::optional<RetirementFence> evict_fence) {
    if (!impl_->schema.has_state_image()) return std::nullopt;
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return std::nullopt;
    auto& seq = sit->second;

    auto fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
    if (!fresh.has_value()) {
        // Only Level-1/2 zero-copy trim or bounded retract; never preempt for optional checkpoint.
        (void)impl_->retract_waterline_impl(StorageTier::Device,
                                            impl_->schema.state_image->slab_bytes, patch,
                                            relocate_fence, evict_fence);
        fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
        if (!fresh.has_value()) return std::nullopt;
    }
    seq.pending_spec_captures.push_back(SequenceRecord::StagedCaptureSlot{step_id, *fresh});
    return fresh->byte_offset;
}

bool ContextStore::commit_spec_checkpoint_slot(SequenceId seq_id, std::uint64_t step_id,
                                               NodeId node_id, RetirementFence replace_fence,
                                               CheckpointTier tier, CheckpointScope scope) {
    if (!impl_->schema.has_state_image()) return false;
    auto sit = impl_->sequences.find(seq_id);
    auto nit = impl_->nodes.find(node_id);
    if (sit == impl_->sequences.end() || nit == impl_->nodes.end()) return false;

    auto& seq = sit->second;
    SlotRef captured{};
    bool found = false;
    for (std::size_t i = 0; i < seq.pending_spec_captures.size(); ++i) {
        if (seq.pending_spec_captures[i].step_id == step_id) {
            captured = seq.pending_spec_captures[i].slot;
            seq.pending_spec_captures.erase(seq.pending_spec_captures.begin() +
                                            static_cast<std::ptrdiff_t>(i));
            found = true;
            break;
        }
    }
    if (!found || !captured.valid()) return false;

    PrefixNode& n        = nit->second;
    if (!n.can_publish(scope)) {
        impl_->retire_slot(captured, replace_fence);
        return false;
    }
    n.ckpt_tier          = max_ckpt_tier(n.ckpt_tier, tier);
    n.wants_checkpoint   = false;
    n.last_compute_epoch = std::max(n.last_compute_epoch, replace_fence.compute_epoch);
    if (n.device_checkpoint.valid()) {
        if (n.device_checkpoint_pinned()) {
            impl_->retire_slot(captured, replace_fence);
            impl_->refresh_node(node_id);
            impl_->touch_node_lrus(node_id);
            return scope == n.device_ckpt_scope;
        }
        impl_->retire_slot(n.device_checkpoint, replace_fence);
    }
    n.device_ckpt_scope = scope;
    n.device_checkpoint = captured;
    impl_->refresh_node(node_id);
    impl_->touch_node_lrus(node_id);
    return true;
}

void ContextStore::release_spec_checkpoint_slot(SequenceId seq_id, std::uint64_t step_id,
                                                RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    auto& seq = sit->second;
    for (std::size_t i = 0; i < seq.pending_spec_captures.size(); ++i) {
        if (seq.pending_spec_captures[i].step_id == step_id) {
            const SlotRef s = seq.pending_spec_captures[i].slot;
            seq.pending_spec_captures.erase(seq.pending_spec_captures.begin() +
                                            static_cast<std::ptrdiff_t>(i));
            impl_->retire_slot(s, fence);
            break;
        }
    }
}

std::size_t ContextStore::release_prefix_window(SequenceId seq_id, std::uint32_t track_id,
                                                std::uint32_t current_frontier_tokens,
                                                RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return 0;
    if (track_id >= impl_->schema.track_count()) {
        throw std::out_of_range("ContextStore::release_prefix_window invalid track_id");
    }
    const std::uint32_t wb = impl_->schema.paged_tracks[track_id].spec.sliding_window_blocks;
    if (wb == 0 || impl_->schema.block_tokens == 0) return 0;

    auto& seq                           = sit->second;
    const std::uint32_t frontier_blocks = current_frontier_tokens / impl_->schema.block_tokens;
    if (frontier_blocks <= wb) return 0;

    const std::uint32_t pub_limit = seq.published_track_blocks[track_id];
    const std::uint32_t new_begin = std::min<std::uint32_t>(frontier_blocks - wb, pub_limit);
    std::uint32_t& cur_begin      = seq.track_window_begin[track_id];
    if (new_begin <= cur_begin) return 0;

    std::size_t unbound = 0;
    for (std::uint32_t b = cur_begin; b < new_begin; ++b) {
        const NodeId nid = seq.pinned_nodes[b];
        if (impl_->nodes.contains(nid)) {
            impl_->retire_node_ref(nid, DeferredRefKind::TrackActive, track_id, fence);
            ++unbound;
        }
    }
    cur_begin = new_begin;
    return unbound;
}

std::size_t ContextStore::truncate_sequence(SequenceId seq_id,
                                            std::span<const std::uint32_t> keep_track_blocks,
                                            RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return 0;
    const std::uint32_t tc = impl_->schema.track_count();
    if (keep_track_blocks.size() != tc) {
        throw std::invalid_argument("ContextStore::truncate_sequence track count mismatch");
    }
    auto& seq           = sit->second;
    std::size_t dropped = 0;
    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::size_t pub       = seq.published_track_blocks[t];
        const std::size_t keep_tail = keep_track_blocks[t] > pub ? (keep_track_blocks[t] - pub) : 0;
        while (seq.tail_blocks[t].size() > keep_tail) {
            impl_->retire_slot(seq.tail_blocks[t].back(), fence);
            seq.tail_blocks[t].pop_back();
            ++dropped;
        }
    }
    return dropped;
}

std::size_t ContextStore::truncate_sequence(SequenceId seq_id, std::uint32_t keep_blocks,
                                            RetirementFence fence) {
    SmallVector<std::uint32_t, 4> per_track;
    per_track.assign(impl_->schema.track_count(), keep_blocks);
    return truncate_sequence(seq_id, std::span<const std::uint32_t>(per_track.data(),
                                                                    per_track.size()),
                             fence);
}

void ContextStore::release_sequence(SequenceId seq_id, RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    SequenceRecord seq = std::move(sit->second);
    impl_->sequences.erase(sit);

    const std::uint32_t tc = impl_->schema.track_count();

    if (seq.host_promote_pin != kInvalidId) {
        impl_->retire_node_ref(seq.host_promote_pin, DeferredRefKind::StateActive, 0, fence);
    }
    for (const auto& fc : seq.pending_frozen_captures) { impl_->retire_slot(fc.slot, fence); }
    for (const auto& sc : seq.pending_spec_captures) { impl_->retire_slot(sc.slot, fence); }
    for (const auto& pin : seq.pending_step_borrows) {
        if (pin.primary != kInvalidId) {
            impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, fence);
        }
        if (pin.secondary != kInvalidId) {
            impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, fence);
        }
        if (pin.rollback_src.valid() && !pin.restore_shared_immutable && !pin.froze_source) {
            impl_->retire_slot(pin.rollback_src, fence);
        }
    }

    if (seq.state_shared_immutable) {
        if (seq.borrowed_checkpoint_node != kInvalidId) {
            impl_->retire_node_ref(seq.borrowed_checkpoint_node, DeferredRefKind::StateActive, 0,
                                   fence);
        }
    } else if (seq.state_slot.valid()) {
        impl_->retire_slot(seq.state_slot, fence);
    }

    for (std::uint32_t t = 0; t < tc; ++t) {
        for (std::size_t i = 0; i < seq.tail_blocks[t].size(); ++i) {
            impl_->retire_slot(seq.tail_blocks[t][i], fence);
        }
    }

    for (std::size_t b = seq.pinned_nodes.size(); b-- > 0;) {
        const NodeId nid = seq.pinned_nodes[b];
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (b < seq.track_window_begin[t] ||
                b >= seq.published_track_blocks[t] + impl_->seal_delay(t))
                continue;
            impl_->retire_node_ref(nid, DeferredRefKind::TrackActive, t, fence);
        }
    }

    impl_->retire_table_row(seq.row, fence);
}

TableRow ContextStore::table_row(SequenceId seq_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return kInvalidIndex;
    return sit->second.row;
}

std::uint32_t ContextStore::sequence_total_blocks(SequenceId seq_id,
                                                  std::uint32_t track_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || track_id >= impl_->schema.track_count()) return 0;
    return static_cast<std::uint32_t>(sit->second.published_track_blocks[track_id] +
                                      sit->second.tail_blocks[track_id].size());
}

std::uint32_t ContextStore::sequence_published_blocks(SequenceId seq_id,
                                                      std::uint32_t track_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || track_id >= impl_->schema.track_count()) return 0;
    return sit->second.published_track_blocks[track_id];
}

void ContextStore::set_sequence_importing(SequenceId seq_id, bool importing) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit != impl_->sequences.end()) { sit->second.importing = importing; }
}

ImportKvMatch ContextStore::match_kv_prefix_for_import(
    std::span<const PrefixKey> keys, std::span<const std::uint32_t> required_tracks) const {
    ImportKvMatch out;
    if (keys.empty()) return out;
    const std::uint32_t tc = impl_->schema.track_count();
    SmallVector<std::uint32_t, 4> req_ts;
    if (!required_tracks.empty()) {
        for (std::uint32_t t : required_tracks) {
            if (t < tc && !impl_->is_windowed_track(t)) req_ts.push_back(t);
        }
    } else {
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (!impl_->is_windowed_track(t)) req_ts.push_back(t);
        }
    }

    NodeId parent = kInvalidId;
    for (std::uint32_t b = 0; b < keys.size(); ++b) {
        const auto it =
            impl_->children_index.find(ParentChildKey{parent, keys[b], KvProvenance::Exact});
        if (it == impl_->children_index.end()) break;
        const NodeId nid    = it->second;
        const PrefixNode& n = impl_->nodes.at(nid);
        bool all_ready      = true;
        for (std::uint32_t t : req_ts) {
            const auto delay = impl_->seal_delay(t);
            if (b < delay || !impl_->owns_block(b - delay)) continue;
            const auto& slots = impl_->native_tier_for_track(t) == StorageTier::Device
                                    ? n.device_blocks
                                    : n.host_blocks;
            if (!slots[t].valid()) {
                all_ready = false;
                break;
            }
        }
        if (!all_ready) break;
        out.node_ids.push_back(nid);
        parent = nid;
    }
    out.matched_blocks = static_cast<std::uint32_t>(out.node_ids.size());
    return out;
}

std::optional<PdImportAllocation> ContextStore::begin_pd_import_sequence(
    const ImportKvMatch& match, std::span<const std::uint32_t> target_track_blocks,
    bool allocate_private_state, ContextStepPatch* patch, RetirementFence evict_fence,
    PdImportShortfall* shortfall) {
    if (shortfall) *shortfall = {};
    const std::uint32_t tc = impl_->schema.track_count();
    if (target_track_blocks.size() != tc) {
        throw std::invalid_argument(
            "ContextStore::begin_pd_import_sequence target_track_blocks size mismatch");
    }
    if (impl_->free_table_rows.empty()) return std::nullopt;
    for (NodeId nid : match.node_ids) {
        auto it = impl_->nodes.find(nid);
        if (it == impl_->nodes.end()) return std::nullopt;
        if (it->second.provenance != KvProvenance::Exact)
            throw std::invalid_argument("PD imports require exact KV history");
    }

    const SequenceId seq_id = create_sequence();
    auto& seq               = impl_->sequences.at(seq_id);
    seq.importing           = true;
    const TableRow row      = impl_->ensure_table_row(seq);

    ContextStepPatch local_patch;
    seq.pinned_nodes = match.node_ids;
    seq.published_track_blocks.assign(tc, 0);
    seq.track_window_begin.assign(tc, 0);

    PdImportAllocation out;
    out.seq_id         = seq_id;
    out.table_row      = row;
    out.matched_blocks = match.matched_blocks;
    out.tracks.resize(tc);

    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint32_t wb = impl_->schema.paged_tracks[t].spec.sliding_window_blocks;
        if (wb > 0 && target_track_blocks[t] > wb) {
            seq.track_window_begin[t] = target_track_blocks[t] - wb;
        }
        const StorageTier native = impl_->native_tier_for_track(t);
        std::uint32_t skip_t     = 0;
        // Only skip sealed pages. The sender's private frontier always arrives via PD.
        const auto delay = impl_->seal_delay(t);
        const auto cap   = std::min(match.matched_blocks ? match.matched_blocks - delay : 0U,
                                  target_track_blocks[t]);
        if (delay && match.matched_blocks) {
            auto& root = impl_->nodes.at(match.node_ids.front());
            ++root.track_active_refs[t];
            ++root.total_track_active_refs;
            impl_->refresh_node(root.id);
        }
        while (skip_t < cap) {
            if (skip_t >= seq.track_window_begin[t] && impl_->owns_block(skip_t)) {
                const PrefixNode& n = impl_->nodes.at(match.node_ids[skip_t + delay]);
                const SlotRef& s =
                    (native == StorageTier::Device) ? n.device_blocks[t] : n.host_blocks[t];
                if (!s.valid()) break;
            }
            ++skip_t;
        }
        seq.published_track_blocks[t]  = skip_t;
        out.tracks[t].track_id         = t;
        out.tracks[t].published_blocks = skip_t;
        out.tracks[t].blocks.reserve(target_track_blocks[t]);

        for (std::uint32_t b = 0; b < skip_t; ++b) {
            const NodeId nid = match.node_ids[b + delay];
            PrefixNode& n    = impl_->nodes.at(nid);
            if (b < seq.track_window_begin[t]) {
                out.tracks[t].blocks.push_back(SlotRef{});
                continue;
            }
            ++n.track_active_refs[t];
            ++n.total_track_active_refs;
            if (impl_->owns_block(b)) {
                const SlotRef s = (native == StorageTier::Device) ? n.device_blocks[t]
                                                                  : n.host_blocks[t];
                out.tracks[t].blocks.push_back(s);
                impl_->emit_page_write(&local_patch, row, t, b, s);
            } else {
                out.tracks[t].blocks.push_back(SlotRef{});
            }
            impl_->refresh_node(nid);
            impl_->touch_node_lrus(nid);
        }
    }

    // No DMA has been posted. Only these provisional slots and pins may be undone
    // here. Live-page relocation belongs to a separate engine maintenance flight.
    auto rollback_and_fail = [&](StorageTier tier, std::size_t bytes)
        -> std::optional<PdImportAllocation> {
        if (shortfall) *shortfall = {tier, bytes};
        seq.importing = false;
        release_sequence(seq_id);
        return std::nullopt;
    };

    if (allocate_private_state && impl_->schema.has_state_image()) {
        const std::size_t st_b = impl_->schema.state_image->per_slot_reserved_bytes();
        auto st                = impl_->alloc_state_slot_raw(StorageTier::Device);
        while (!st.has_value() && impl_->retirement.pending_bytes(StorageTier::Device) == 0U) {
            const std::size_t freed = impl_->evict_impl(StorageTier::Device, st_b, match.node_ids,
                                                        evict_fence, /*for_allocation=*/true,
                                                        /*prefer_state_slot=*/true);
            st = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (freed == 0U) break;
        }
        // Maintenance must recover a contiguous slab if no existing slot can be reused.
        if (!st)
            return rollback_and_fail(StorageTier::Device, impl_->schema.state_image->slab_bytes);
        seq.state_slot             = *st;
        seq.state_shared_immutable = false;
        out.state_slot             = *st;
    }

    for (std::uint32_t t = 0; t < tc; ++t) {
        const StorageTier native = impl_->native_tier_for_track(t);
        const std::size_t slab_b = impl_->schema.paged_tracks[t].slab_bytes;
        while (seq.published_track_blocks[t] + seq.tail_blocks[t].size() < target_track_blocks[t]) {
            const std::uint32_t lb = static_cast<std::uint32_t>(seq.published_track_blocks[t] +
                                                                seq.tail_blocks[t].size());
            if (lb < seq.track_window_begin[t] || !impl_->owns_block(lb)) {
                seq.tail_blocks[t].push_back(SlotRef{});
                out.tracks[t].blocks.push_back(SlotRef{});
                continue;
            }
            auto slot = allocate_tail_block(seq_id, t, &local_patch);
            while (!slot.has_value() && impl_->retirement.pending_bytes(native) == 0U) {
                const std::size_t freed =
                    impl_->evict_impl(native, std::max(slab_b, kChunkBytes * 2U), match.node_ids,
                                      evict_fence, /*for_allocation=*/true,
                                      /*prefer_state_slot=*/false);
                slot = allocate_tail_block(seq_id, t, &local_patch);
                if (freed == 0U) break;
            }
            if (!slot) return rollback_and_fail(native, slab_b);
            out.tracks[t].blocks.push_back(*slot);
        }
    }

    if (patch) append_patch(*patch, local_patch);
    return out;
}

void ContextStore::finalize_pd_import_sequence(
    SequenceId seq_id, std::span<const PrefixKey> full_block_keys,
    std::span<const std::uint32_t> publish_blocks_per_track, RetirementFence dedup_fence,
    ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::finalize_pd_import_sequence unknown sequence");
    }
    auto& seq              = sit->second;
    const std::uint32_t tc = impl_->schema.track_count();
    if (publish_blocks_per_track.size() != tc) {
        throw std::invalid_argument(
            "ContextStore::finalize_pd_import_sequence publish_blocks_per_track size mismatch");
    }

    seq.importing = false;

    std::uint32_t max_pub = 0;
    for (std::uint32_t t = 0; t < tc; ++t) {
        if (publish_blocks_per_track[t]) {
            max_pub = std::max(max_pub, publish_blocks_per_track[t] + impl_->seal_delay(t));
        }
    }
    for (std::uint32_t b = 0; b < max_pub && b < full_block_keys.size(); ++b) {
        impl_->publish_block(seq, b, full_block_keys[b], dedup_fence, patch, KvProvenance::Exact,
                             publish_blocks_per_track);
    }
}

std::optional<SlotRef> ContextStore::sequence_block(SequenceId seq_id, std::uint32_t track_id,
                                                    std::uint32_t block_index) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || track_id >= impl_->schema.track_count()) {
        return std::nullopt;
    }
    const auto& seq           = sit->second;
    const std::uint32_t pub_b = seq.published_track_blocks[track_id];
    if (block_index < pub_b) {
        if (block_index < seq.track_window_begin[track_id]) return std::nullopt;
        const auto nit =
            impl_->nodes.find(seq.pinned_nodes[block_index + impl_->seal_delay(track_id)]);
        if (nit == impl_->nodes.end()) return std::nullopt;
        const StorageTier tier = impl_->native_tier_for_track(track_id);
        const SlotRef s        = (tier == StorageTier::Device) ? nit->second.device_blocks[track_id]
                                                               : nit->second.host_blocks[track_id];
        return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
    }
    const std::size_t tidx = block_index - pub_b;
    if (tidx >= seq.tail_blocks[track_id].size()) return std::nullopt;
    const SlotRef s = seq.tail_blocks[track_id][tidx];
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

std::optional<SlotRef> ContextStore::active_state(SequenceId seq_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || !sit->second.state_slot.valid()) return std::nullopt;
    return sit->second.state_slot;
}

NodeId ContextStore::sequence_node_at(SequenceId seq_id,
                                      std::uint32_t block_index) const noexcept {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || block_index >= sit->second.pinned_nodes.size()) {
        return kInvalidId;
    }
    return sit->second.pinned_nodes[block_index];
}

std::uint64_t ContextStore::allocation_epoch() const noexcept { return impl_->allocation_epoch; }

std::size_t ContextStore::step_state_reclaim_bytes(SequenceId seq_id, StateStepAction action,
                                                   bool speculative_state_cow) const {
    const auto& tp = *impl_->device_tier;
    if (!tp.state_pool || tp.state_pool->free_slots()) return 0;
    const auto& seq = impl_->sequences.at(seq_id);
    if (seq.state_demand(action, speculative_state_cow) != SequenceRecord::StateDemand::Required)
        return 0;
    const auto& layout = tp.state_pool->layout();
    if (tp.arena.waterline_gap_chunks() >= layout.slab_chunks ||
        tp.arena.largest_contiguous_chunks() >= layout.slab_chunks) {
        return 0;
    }
    return layout.per_slot_reserved_bytes();
}

DeviceStepCapacity ContextStore::device_step_capacity() const noexcept {
    const auto& tp = *impl_->device_tier;
    const auto& pool = tp.state_pool;
    const bool available = pool && (pool->free_slots() != 0 ||
                                    tp.arena.waterline_gap_chunks() >= pool->layout().slab_chunks ||
                                    tp.arena.largest_contiguous_chunks() >= pool->layout().slab_chunks);
    return {available, impl_->stats[tier_idx(StorageTier::Device)].evictable_bytes,
            impl_->retirement.pending_bytes(StorageTier::Device)};
}

TieredCapacity ContextStore::capacity() const {
    TieredCapacity out;
    out.device                 = impl_->build_tier_capacity(StorageTier::Device);
    out.host                   = impl_->build_tier_capacity(StorageTier::Host);
    out.shared_physical_memory = impl_->config.shared_physical_memory;
    return out;
}

bool ContextStore::can_admit(const AdmissionDemand& demand) const noexcept {
    if (impl_->free_table_rows.empty()) return false;
    const std::uint32_t tc = impl_->schema.track_count();

    auto check_tier = [&](StorageTier tier) -> bool {
        const auto& tp     = impl_->tier_pools(tier);
        const std::size_t ti = tier_idx(tier);
        const auto& stats = impl_->stats[ti];
        std::size_t shared_budget       = tp.arena.free_bytes();
        std::size_t needed_shared_bytes = 0;
        const bool needs_state          = tier == StorageTier::Device && demand.need_state_slot &&
                                 impl_->schema.has_state_image();
        if (tp.state_pool) {
            const auto& sp         = *tp.state_pool;
            const auto reclaimable = sp.reclaimable_slabs();
            shared_budget += reclaimable * sp.layout().slab_bytes;
            // If a pinned slab has a reusable slot, no whole slab needs to be reserved.
            if (needs_state && sp.free_slots() + stats.evictable_state_slots ==
                                   reclaimable * sp.layout().slots_per_slab)
                needed_shared_bytes += sp.layout().slab_bytes;
        } else if (needs_state) {
            return false;
        }
        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tl = impl_->schema.paged_tracks[t];
            const bool belongs =
                (tier == StorageTier::Device &&
                 tl.spec.residency == TrackResidency::DeviceResident) ||
                (tier == StorageTier::Host && tl.spec.residency == TrackResidency::HostDirect);
            if (!tp.track_pools[t]) {
                if (belongs && (t < demand.track_new_blocks.size() ? demand.track_new_blocks[t]
                                                                   : demand.total_sequence_blocks))
                    return false;
                continue;
            }
            auto req_blocks = t < demand.track_new_blocks.size() ? demand.track_new_blocks[t]
                                                                 : demand.total_sequence_blocks;
            if (tl.spec.sliding_window_blocks > 0)
                req_blocks = std::min(req_blocks, tl.spec.sliding_window_blocks);
            const std::size_t local_blocks =
                belongs ? (req_blocks + impl_->config.cp_size - 1) / impl_->config.cp_size : 0;
            const auto reusable =
                tp.track_pools[t]->free_slots_in_slabs() + stats.evictable_track_pages[t];
            if (local_blocks > reusable) {
                const auto extra = local_blocks - reusable;
                needed_shared_bytes +=
                    ((extra + tl.slots_per_slab - 1) / tl.slots_per_slab) * tl.slab_bytes;
            } else {
                shared_budget += ((reusable - local_blocks) / tl.slots_per_slab) * tl.slab_bytes;
            }
        }
        return needed_shared_bytes <= shared_budget;
    };

    return check_tier(StorageTier::Device) && check_tier(StorageTier::Host);
}

DeltaPollResult ContextStore::poll_prefix_deltas(std::uint64_t after_seq) const {
    DeltaPollResult res;
    res.next_seq_no = impl_->next_delta_seq - 1;
    if (impl_->config.delta_ring_capacity == 0 || after_seq >= res.next_seq_no) return res;
    if (after_seq + 1 < impl_->oldest_delta_seq) {
        res.overflowed = true;
        return res;
    }
    const std::uint64_t first = after_seq + 1;
    const std::uint64_t count = res.next_seq_no - after_seq;
    res.deltas.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t s = first; s <= res.next_seq_no; ++s) {
        const std::size_t idx =
            static_cast<std::size_t>((s - 1) % impl_->config.delta_ring_capacity);
        res.deltas.push_back(impl_->delta_ring[idx]);
    }
    return res;
}

std::vector<PrefixKey> ContextStore::snapshot_prefix_keys(StorageTier tier,
                                                          bool exact_only) const {
    std::vector<PrefixKey> keys;
    keys.reserve(impl_->nodes.size());
    for (const auto& [nid, n] : impl_->nodes) {
        (void)nid;
        const bool present =
            (tier == StorageTier::Device) ? n.has_any_device_block() : n.has_any_host_block();
        if (present && (!exact_only || n.provenance == KvProvenance::Exact)) keys.push_back(n.key);
    }
    return keys;
}

std::size_t ContextStore::node_count() const noexcept { return impl_->nodes.size(); }
std::size_t ContextStore::sequence_count() const noexcept { return impl_->sequences.size(); }

std::optional<SlotRef> ContextStore::node_block(NodeId node_id, std::uint32_t track_id,
                                                StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end() || track_id >= impl_->schema.track_count()) return std::nullopt;
    const SlotRef s = (tier == StorageTier::Device) ? it->second.device_blocks[track_id]
                                                    : it->second.host_blocks[track_id];
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

std::optional<SlotRef> ContextStore::node_checkpoint(NodeId node_id, StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return std::nullopt;
    const SlotRef s =
        (tier == StorageTier::Device) ? it->second.device_checkpoint : it->second.host_checkpoint;
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

bool ContextStore::node_wants_checkpoint(NodeId node_id) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    return it != impl_->nodes.end() && it->second.wants_checkpoint;
}

CheckpointTier ContextStore::node_checkpoint_tier(NodeId node_id) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    return it != impl_->nodes.end() ? it->second.ckpt_tier : CheckpointTier::SparseStride;
}

CheckpointScope ContextStore::node_checkpoint_scope(NodeId node_id,
                                                    StorageTier tier) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return CheckpointScope::None;
    return tier == StorageTier::Device ? it->second.device_ckpt_scope : it->second.host_ckpt_scope;
}

KvProvenance ContextStore::node_provenance(NodeId node_id) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    return it == impl_->nodes.end() ? KvProvenance::Exact : it->second.provenance;
}

std::uint16_t ContextStore::node_checkpoint_hits(NodeId node_id) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    return it != impl_->nodes.end() ? it->second.ckpt_hit_count : 0U;
}

} // namespace ninfer::context
