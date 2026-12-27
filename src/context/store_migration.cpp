#include "store_internal.h"

namespace ninfer::context {

std::vector<DemoteCandidate> ContextStore::Impl::pick_demote_candidates_impl(
    std::size_t max_bytes, std::size_t max_kv_batch_blocks, bool allow_cold_sparse_state) {
    std::vector<DemoteCandidate> out;
    if (effective_host_bytes == 0 || max_bytes == 0) return out;

    std::size_t accum = 0;

    // 1. Prioritize high-value un-backed Device State checkpoints (SharedAnchor -> Warm -> Cold).
    //    Single 60-148 MiB async D2H buys massive future HBM headroom at tiny PCIe cost.
    const std::array<LruKind, 3> state_lists = {
        LruKind::DevStateAnchor,
        LruKind::DevStateWarm,
        LruKind::DevStateCold,
    };
    for (const LruKind kind : state_lists) {
        if (!host_tier->state_pool || accum >= max_bytes) break;
        const std::size_t slot = lru_slot_of(kind);
        NodeId cur             = lrus[static_cast<std::size_t>(kind)].head();
        std::size_t scanned    = 0;
        while (cur != kInvalidId && accum < max_bytes && scanned < 16U) {
            ++scanned;
            const PrefixNode& n = nodes.at(cur);
            if (n.device_ckpt_scope > n.host_ckpt_scope && !n.migrating_state_to_host &&
                !n.migrating_state_to_dev) {
                const bool skip_sparse = !allow_cold_sparse_state &&
                                         n.ckpt_tier == CheckpointTier::SparseStride &&
                                         n.ckpt_hit_count == 0;
                if (!skip_sparse) {
                    const std::size_t b = n.device_checkpoint.bytes;
                    if (out.empty() || accum + b <= max_bytes) {
                        out.push_back(DemoteCandidate{
                            .node_id = cur,
                            .target  = MigrationTarget::StateCheckpoint,
                            .tier    = n.ckpt_tier,
                            .bytes   = b,
                        });
                        accum += b;
                        if (out.size() >= 2U) break; // Keep each demote wave bounded
                    }
                }
            }
            cur = n.lru[slot].next;
        }
        if (!out.empty()) return out;
    }

    // Bound visits as well as copies. Keep the first offered block as the resume point
    // until it is backed or in flight, so declining a batch never loses a candidate.
    if (max_kv_batch_blocks == 0) return out;
    const std::size_t visit_limit = std::max<std::size_t>(8, 2 * max_kv_batch_blocks);
    std::size_t visited           = 0;
    for (const auto kind : {LruKind::DeviceKv, LruKind::AnchorKvDev}) {
        auto& cursor    = demote_cursor(kind);
        const auto list = static_cast<std::size_t>(kind);
        const auto slot = lru_slot_of(kind);
        if (cursor && cursor->leaf != kInvalidId) {
            const auto it = nodes.find(cursor->leaf);
            if (it == nodes.end() || it->second.lru_kind[slot] != list) cursor.reset();
        }
        if (!cursor) {
            const auto head = lrus[list].head();
            cursor          = DemoteCursor{head, head};
        }
        while (cursor->leaf != kInvalidId && visited < visit_limit) {
            auto cur = cursor->next;
            while (cur != kInvalidId && visited < visit_limit && out.size() < max_kv_batch_blocks &&
                   accum < max_bytes) {
                ++visited;
                const auto& n     = nodes.at(cur);
                std::size_t bytes = 0;
                if (!n.migrating_kv_to_host && !n.migrating_kv_to_device) {
                    for (std::size_t i = 0; i < n.device_blocks.size(); ++i) {
                        if (!n.device_blocks[i].valid() || n.host_blocks[i].valid()) continue;
                        if (!host_tier->track_pools[node_slot_tracks[i]]) {
                            bytes = 0; // All missing tracks must fit the destination class.
                            break;
                        }
                        bytes += n.device_blocks[i].bytes;
                    }
                }
                if (bytes) {
                    if (!out.empty() && accum + bytes > max_bytes) break;
                    out.push_back({cur, MigrationTarget::PagedBlock, n.ckpt_tier, bytes});
                    accum += bytes;
                }
                cur = n.parent_id;
                if (out.empty()) cursor->next = cur;
            }
            if (!out.empty()) return out;
            if (cur != kInvalidId) break;
            const auto leaf = nodes.at(cursor->leaf).lru[slot].next;
            cursor          = DemoteCursor{leaf, leaf};
        }
    }
    return out;
}

std::vector<DemoteCandidate>
ContextStore::pick_demote_candidates(std::size_t max_bytes, std::size_t max_kv_batch_blocks,
                                     bool allow_cold_sparse_state) const {
    return impl_->pick_demote_candidates_impl(max_bytes, max_kv_batch_blocks,
                                              allow_cold_sparse_state);
}

std::vector<PrefixKey> ContextStore::prefix_path_keys(std::span<const NodeId> path) const {
    std::vector<PrefixKey> keys;
    keys.reserve(path.size());
    for (auto nid : path) keys.push_back(impl_->nodes.at(nid).key);
    return keys;
}

ReaderLeaseId ContextStore::acquire_remote_reader(PeerId peer, StorageTier tier,
                                                  std::span<const NodeId> node_ids,
                                                  bool pin_host_tier) {
    for (NodeId nid : node_ids) {
        if (!impl_->nodes.contains(nid)) {
            throw std::invalid_argument("ContextStore::acquire_remote_reader unknown node_id");
        }
    }
    const ReaderLeaseId lid = impl_->next_lease_id++;
    const std::size_t ti    = tier_idx(tier);
    RemoteLease lease;
    lease.id   = lid;
    lease.peer = peer;
    lease.tier = tier;
    lease.pin_host_tier = pin_host_tier;
    lease.node_ids.assign(node_ids.begin(), node_ids.end());
    for (NodeId nid : lease.node_ids) {
        auto& n = impl_->nodes.at(nid);
        ++n.remote_readers[ti];
        if (pin_host_tier) ++n.remote_readers[1];
        impl_->refresh_node(nid);
    }
    impl_->leases.emplace(lid, std::move(lease));
    return lid;
}

void ContextStore::Impl::account_ephemeral_quarantine(const RemoteLease& lease, bool add) noexcept {
    for (const SlotRef& s : lease.ephemeral_slots) {
        if (!s.valid()) continue;
        const std::size_t ti = tier_idx(s.tier);
        auto& st             = stats[ti];
        if (add) {
            st.quarantined_bytes += s.bytes;
            if (s.track_id == kStateTrackId) {
                ++st.quarantined_state_slots;
            } else if (s.track_id < st.quarantined_track_pages.size()) {
                ++st.quarantined_track_pages[s.track_id];
            }
        } else {
            st.quarantined_bytes =
                st.quarantined_bytes >= s.bytes ? (st.quarantined_bytes - s.bytes) : 0;
            if (s.track_id == kStateTrackId) {
                if (st.quarantined_state_slots > 0) --st.quarantined_state_slots;
            } else if (s.track_id < st.quarantined_track_pages.size() &&
                       st.quarantined_track_pages[s.track_id] > 0) {
                --st.quarantined_track_pages[s.track_id];
            }
        }
    }
}

ExportedSequenceContext ContextStore::export_sequence_context(SequenceId seq_id, PeerId peer) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::export_sequence_context unknown sequence");
    }
    auto& seq              = sit->second;
    const std::uint32_t tc = impl_->schema.track_count();
    const ReaderLeaseId lid = impl_->next_lease_id++;

    RemoteLease lease;
    lease.id            = lid;
    lease.peer          = peer;
    lease.tier          = StorageTier::Device;
    lease.pin_host_tier = impl_->schema.has_host_direct_tracks;
    lease.node_ids      = seq.pinned_nodes;

    if (seq.state_shared_immutable && seq.borrowed_checkpoint_node != kInvalidId) {
        if (std::find(lease.node_ids.begin(), lease.node_ids.end(),
                      seq.borrowed_checkpoint_node) == lease.node_ids.end()) {
            lease.node_ids.push_back(seq.borrowed_checkpoint_node);
        }
    }

    for (NodeId nid : lease.node_ids) {
        auto nit = impl_->nodes.find(nid);
        if (nit == impl_->nodes.end()) continue;
        ++nit->second.remote_readers[0];
        if (lease.pin_host_tier) ++nit->second.remote_readers[1];
        impl_->refresh_node(nid);
    }

    ExportedSequenceContext out;
    out.lease_id     = lid;
    out.pinned_nodes = seq.pinned_nodes;
    out.tracks.resize(tc);

    for (std::uint32_t t = 0; t < tc; ++t) {
        auto& et                 = out.tracks[t];
        et.track_id              = t;
        et.published_blocks      = seq.published_track_blocks[t];
        const std::size_t tail_n = seq.tail_blocks[t].size();
        et.blocks.reserve(et.published_blocks + tail_n);

        const StorageTier native = impl_->native_tier_for_track(t);
        for (std::uint32_t b = 0; b < et.published_blocks; ++b) {
            const auto depth = b + impl_->seal_delay(t);
            if (b < seq.track_window_begin[t] || depth >= seq.pinned_nodes.size()) {
                et.blocks.push_back(SlotRef{});
                continue;
            }
            const auto nit = impl_->nodes.find(seq.pinned_nodes[depth]);
            if (nit == impl_->nodes.end()) {
                et.blocks.push_back(SlotRef{});
                continue;
            }
            const SlotRef s = (native == StorageTier::Device) ? nit->second.device_blocks[t]
                                                              : nit->second.host_blocks[t];
            et.blocks.push_back(s);
        }

        while (!seq.tail_blocks[t].empty()) {
            const SlotRef s = seq.tail_blocks[t].pop_front();
            et.blocks.push_back(s);
            if (s.valid()) {
                impl_->register_slot_owner(s, SlotOwner{SlotOwner::Kind::PinnedExternal, lid, 0});
                lease.ephemeral_slots.push_back(s);
                lease.ephemeral_bytes += s.bytes;
                impl_->ephemeral_export_bytes[tier_idx(s.tier)] += s.bytes;
            }
        }
    }

    if (impl_->schema.has_state_image() && seq.state_slot.valid()) {
        out.state_slot = seq.state_slot;
        if (!seq.state_shared_immutable) {
            const SlotRef s = seq.state_slot;
            seq.state_slot  = SlotRef{};
            lease.ephemeral_slots.push_back(s);
            lease.ephemeral_bytes += s.bytes;
            impl_->ephemeral_export_bytes[tier_idx(s.tier)] += s.bytes;
        }
    }

    out.ephemeral_bytes = lease.ephemeral_bytes;
    impl_->leases.emplace(lid, std::move(lease));
    return out;
}

bool ContextStore::bind_remote_reader_peer(ReaderLeaseId lease_id, PeerId peer) {
    auto lit = impl_->leases.find(lease_id);
    if (lit == impl_->leases.end() || lit->second.quarantined) return false;
    lit->second.peer = peer;
    return true;
}

std::size_t ContextStore::quarantine_lease(ReaderLeaseId lease_id, PeerId peer) {
    auto lit = impl_->leases.find(lease_id);
    if (lit == impl_->leases.end() || lit->second.quarantined) return 0;
    auto& lease          = lit->second;
    lease.peer           = peer;
    lease.quarantined    = true;
    const std::size_t ti = tier_idx(lease.tier);
    std::size_t affected = 0;
    for (NodeId nid : lease.node_ids) {
        auto nit = impl_->nodes.find(nid);
        if (nit == impl_->nodes.end()) continue;
        if (nit->second.remote_readers[ti] > 0) --nit->second.remote_readers[ti];
        ++nit->second.quarantined_readers[ti];
        if (lease.pin_host_tier) {
            if (nit->second.remote_readers[1] > 0) --nit->second.remote_readers[1];
            ++nit->second.quarantined_readers[1];
        }
        impl_->refresh_node(nid);
        ++affected;
    }
    impl_->account_ephemeral_quarantine(lease, /*add=*/true);
    affected += lease.ephemeral_slots.size();
    return affected;
}

std::size_t ContextStore::export_ephemeral_bytes(StorageTier tier) const noexcept {
    return impl_->ephemeral_export_bytes[tier_idx(tier)];
}

void ContextStore::release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence) {
    const auto lit = impl_->leases.find(lease_id);
    if (lit == impl_->leases.end()) return;
    const RemoteLease lease = std::move(lit->second);
    impl_->leases.erase(lit);
    const std::uint32_t ti = static_cast<std::uint32_t>(tier_idx(lease.tier));
    const DeferredRefKind kind =
        lease.quarantined ? DeferredRefKind::QuarantinedReader : DeferredRefKind::RemoteReader;
    for (NodeId nid : lease.node_ids) {
        if (impl_->nodes.contains(nid)) {
            impl_->retire_node_ref(nid, kind, ti, fence);
            if (lease.pin_host_tier) impl_->retire_node_ref(nid, kind, 1U, fence);
        }
    }
    if (lease.quarantined) impl_->account_ephemeral_quarantine(lease, /*add=*/false);
    for (const SlotRef& s : lease.ephemeral_slots) {
        if (!s.valid()) continue;
        const std::size_t sti = tier_idx(s.tier);
        impl_->ephemeral_export_bytes[sti] =
            impl_->ephemeral_export_bytes[sti] >= s.bytes
                ? (impl_->ephemeral_export_bytes[sti] - s.bytes)
                : 0;
        impl_->retire_slot(s, fence);
    }
}

std::size_t ContextStore::quarantine_peer(PeerId peer) {
    std::size_t affected = 0;
    for (auto& [lid, lease] : impl_->leases) {
        (void)lid;
        if (lease.peer != peer || lease.quarantined) continue;
        lease.quarantined    = true;
        const std::size_t ti = tier_idx(lease.tier);
        for (NodeId nid : lease.node_ids) {
            auto nit = impl_->nodes.find(nid);
            if (nit == impl_->nodes.end()) continue;
            if (nit->second.remote_readers[ti] > 0) --nit->second.remote_readers[ti];
            ++nit->second.quarantined_readers[ti];
            if (lease.pin_host_tier) {
                if (nit->second.remote_readers[1] > 0) --nit->second.remote_readers[1];
                ++nit->second.quarantined_readers[1];
            }
            impl_->refresh_node(nid);
            ++affected;
        }
        impl_->account_ephemeral_quarantine(lease, /*add=*/true);
        affected += lease.ephemeral_slots.size();
    }
    return affected;
}

std::size_t ContextStore::release_quarantined_peer(PeerId peer, RetirementFence fence) {
    std::vector<ReaderLeaseId> to_erase;
    std::size_t released = 0;
    for (const auto& [lid, lease] : impl_->leases) {
        if (lease.peer == peer && lease.quarantined) to_erase.push_back(lid);
    }
    for (ReaderLeaseId lid : to_erase) {
        const auto lit          = impl_->leases.find(lid);
        const RemoteLease lease = std::move(lit->second);
        impl_->leases.erase(lit);
        const std::uint32_t ti = static_cast<std::uint32_t>(tier_idx(lease.tier));
        for (NodeId nid : lease.node_ids) {
            if (impl_->nodes.contains(nid)) {
                impl_->retire_node_ref(nid, DeferredRefKind::QuarantinedReader, ti, fence);
                if (lease.pin_host_tier) {
                    impl_->retire_node_ref(nid, DeferredRefKind::QuarantinedReader, 1U, fence);
                }
                ++released;
            }
        }
        impl_->account_ephemeral_quarantine(lease, /*add=*/false);
        for (const SlotRef& s : lease.ephemeral_slots) {
            if (!s.valid()) continue;
            const std::size_t sti = tier_idx(s.tier);
            impl_->ephemeral_export_bytes[sti] =
                impl_->ephemeral_export_bytes[sti] >= s.bytes
                    ? (impl_->ephemeral_export_bytes[sti] - s.bytes)
                    : 0;
            impl_->retire_slot(s, fence);
            ++released;
        }
    }
    return released;
}

std::size_t ContextStore::advance_completed_epochs(CompletedEpochs completed) {
    if (completed.compute_epoch > impl_->completed_epochs.compute_epoch) ++impl_->allocation_epoch;
    impl_->completed_epochs.compute_epoch =
        std::max(impl_->completed_epochs.compute_epoch, completed.compute_epoch);
    impl_->completed_epochs.pipeline_epoch =
        std::max(impl_->completed_epochs.pipeline_epoch, completed.pipeline_epoch);
    impl_->completed_epochs.transfer_epoch =
        std::max(impl_->completed_epochs.transfer_epoch, completed.transfer_epoch);

    std::vector<SlotRef> ready_slots;
    std::vector<TableRow> ready_rows;
    std::vector<RetiringNodeRef> ready_refs;
    const std::size_t n =
        impl_->retirement.drain_ready(impl_->completed_epochs, ready_slots, ready_rows, ready_refs);
    for (const SlotRef s : ready_slots) impl_->free_unowned_slot(s);
    if (!ready_rows.empty()) ++impl_->allocation_epoch;
    for (const TableRow r : ready_rows) impl_->free_table_rows.push_back(r);
    for (const auto& rr : ready_refs) {
        impl_->apply_node_ref_release(rr.node_id, rr.kind, rr.index);
    }
    return n;
}

std::optional<MigrationPlan> ContextStore::begin_demote_to_host(NodeId node_id,
                                                                MigrationTarget target) {
    if (impl_->effective_host_bytes == 0) return std::nullopt;
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return std::nullopt;
    PrefixNode& n          = nit->second;
    const auto slots       = impl_->node_slot_tracks.size();

    MigrationPlan plan;
    ActiveMigration mig;
    mig.node_id = node_id;
    mig.kind    = target;
    mig.to_host = true;

    if (target == MigrationTarget::PagedBlock) {
        if (n.migrating_kv_to_host || n.migrating_kv_to_device || !n.has_any_device_block()) {
            return std::nullopt;
        }
        mig.staged_blocks.resize(slots);
        for (std::uint32_t i = 0; i < slots; ++i) {
            const auto t = impl_->node_slot_tracks[i];
            if (!n.device_blocks[i].valid() || n.host_blocks[i].valid()) continue;
            {
                const auto& src   = n.device_blocks[i];
                const auto& owner = impl_->device_tier->slot_owners[t].at(
                    slot_loc_key(src.slab_id, src.slot_index));
                if (owner.copy_epoch > impl_->completed_epochs.compute_epoch) {
                    for (const auto& staged : mig.staged_blocks)
                        impl_->free_slot_immediately(staged);
                    return std::nullopt;
                }
            }
            auto hs = impl_->alloc_track_slot_raw(StorageTier::Host, t);
            if (!hs.has_value()) {
                for (std::uint32_t k = 0; k < i; ++k) {
                    impl_->free_slot_immediately(mig.staged_blocks[k]);
                }
                return std::nullopt;
            }
            mig.staged_blocks[i] = *hs;
            plan.copies.push_back(TransferCopy{
                StorageTier::Device,
                StorageTier::Host,
                t,
                n.device_blocks[i].byte_offset,
                hs->byte_offset,
                hs->bytes,
            });
        }
        if (plan.copies.empty()) return std::nullopt;
        n.migrating_kv_to_host = true;
    } else {
        if (!impl_->host_tier->state_pool || n.migrating_state_to_host ||
            n.migrating_state_to_dev || n.device_ckpt_scope <= n.host_ckpt_scope ||
            (n.host_checkpoint.valid() &&
             (n.remote_readers[1] || n.quarantined_readers[1] || n.state_active_refs))) {
            return std::nullopt;
        }
        auto hs = impl_->alloc_state_slot_raw(StorageTier::Host);
        if (!hs.has_value()) return std::nullopt;
        mig.staged_state = *hs;
        plan.copies.push_back(TransferCopy{
            StorageTier::Device,
            StorageTier::Host,
            kStateTrackId,
            n.device_checkpoint.byte_offset,
            hs->byte_offset,
            hs->bytes,
        });
        n.migrating_state_to_host = true;
    }

    mig.id  = impl_->next_migration_id++;
    plan.id = mig.id;
    impl_->migrations.emplace(mig.id, std::move(mig));
    impl_->refresh_node(node_id);
    return plan;
}

void ContextStore::complete_demote_to_host(MigrationId id, RetirementFence transfer_fence,
                                           bool drop_device) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || !mit->second.to_host) {
        throw std::invalid_argument("ContextStore::complete_demote_to_host invalid migration id");
    }
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);
    ++impl_->allocation_epoch;

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    PrefixNode& n = nit->second;

    if (mig.kind == MigrationTarget::PagedBlock) {
        n.migrating_kv_to_host = false;
        for (std::uint32_t i = 0; i < mig.staged_blocks.size(); ++i) {
            const auto t = impl_->node_slot_tracks[i];
            if (!mig.staged_blocks[i].valid()) continue;
            if (n.host_blocks[i].valid()) {
                impl_->retire_slot(mig.staged_blocks[i], transfer_fence);
            } else {
                n.host_blocks[i] = mig.staged_blocks[i];
                impl_->register_slot_owner(mig.staged_blocks[i],
                                           SlotOwner{SlotOwner::Kind::NodeBlock, mig.node_id, i});
            }
            if (drop_device && n.device_blocks[i].valid() && n.track_active_refs[t] == 0 &&
                n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
                !n.migrating_kv_to_device) {
                impl_->retire_slot(n.device_blocks[i], transfer_fence);
                n.device_blocks[i] = SlotRef{};
            }
        }
        // Strictly decoupled: NEVER touches n.device_checkpoint!
        // Emit Add(Host) when Device blocks remain resident (Write-Back or pinned),
        // and DemoteToHost only when Device blocks were actually dropped.
        impl_->record_delta(n.has_any_device_block() ? PrefixDeltaKind::Add
                                                     : PrefixDeltaKind::DemoteToHost,
                            StorageTier::Host, n);
    } else {
        n.migrating_state_to_host = false;
        // A stronger Device capture may replace a weaker Host copy. Preserve readers
        // acquired after the transfer started and retry the upgrade on a later scan.
        if (n.host_checkpoint.valid() &&
            (n.state_active_refs || n.remote_readers[1] || n.quarantined_readers[1])) {
            impl_->retire_slot(mig.staged_state, transfer_fence);
            impl_->refresh_node(n.id);
            return;
        }
        impl_->retire_slot(n.host_checkpoint, transfer_fence);
        n.host_checkpoint = mig.staged_state;
        n.host_ckpt_scope = n.device_ckpt_scope;
        if (drop_device && n.device_checkpoint.valid() && n.state_active_refs == 0 &&
            n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
            !n.migrating_state_to_dev) {
            impl_->retire_slot(n.device_checkpoint, transfer_fence);
            n.device_checkpoint = SlotRef{};
            n.device_ckpt_scope = CheckpointScope::None;
        }
    }
    impl_->maybe_prune_empty_node(mig.node_id);
}

void ContextStore::abort_demote_to_host(MigrationId id) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || !mit->second.to_host) return;
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);
    ++impl_->allocation_epoch;

    for (const SlotRef s : mig.staged_blocks) impl_->free_slot_immediately(s);
    impl_->free_slot_immediately(mig.staged_state);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    if (mig.kind == MigrationTarget::PagedBlock) {
        nit->second.migrating_kv_to_host = false;
        impl_->demote_cursors            = {};
    } else {
        nit->second.migrating_state_to_host = false;
    }
    impl_->refresh_node(mig.node_id);
}

std::optional<MigrationPlan> ContextStore::begin_promote_to_device(NodeId node_id,
                                                                   MigrationTarget target) {
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return std::nullopt;
    PrefixNode& n          = nit->second;
    const auto slots       = impl_->node_slot_tracks.size();

    MigrationPlan plan;
    ActiveMigration mig;
    mig.node_id = node_id;
    mig.kind    = target;
    mig.to_host = false;

    if (target == MigrationTarget::PagedBlock) {
        if (n.migrating_kv_to_device || n.migrating_kv_to_host || !n.has_any_host_block()) {
            return std::nullopt;
        }
        mig.staged_blocks.resize(slots);
        for (std::uint32_t i = 0; i < slots; ++i) {
            const auto t      = impl_->node_slot_tracks[i];
            const auto& tspec = impl_->schema.paged_tracks[t].spec;
            if (tspec.residency != TrackResidency::DeviceResident) continue;
            if (!n.host_blocks[i].valid() || n.device_blocks[i].valid()) continue;
            auto ds = impl_->alloc_track_slot_raw(StorageTier::Device, t);
            if (!ds.has_value()) {
                for (std::uint32_t k = 0; k < i; ++k) {
                    impl_->free_slot_immediately(mig.staged_blocks[k]);
                }
                return std::nullopt;
            }
            mig.staged_blocks[i] = *ds;
            plan.copies.push_back(TransferCopy{
                StorageTier::Host,
                StorageTier::Device,
                t,
                n.host_blocks[i].byte_offset,
                ds->byte_offset,
                ds->bytes,
            });
        }
        if (plan.copies.empty()) return std::nullopt;
        n.migrating_kv_to_device = true;
    } else {
        if (n.migrating_state_to_dev || n.migrating_state_to_host || !n.host_checkpoint.valid() ||
            n.device_checkpoint.valid()) {
            return std::nullopt;
        }
        auto ds = impl_->alloc_state_slot_raw(StorageTier::Device);
        if (!ds.has_value()) return std::nullopt;
        mig.staged_state = *ds;
        plan.copies.push_back(TransferCopy{
            StorageTier::Host,
            StorageTier::Device,
            kStateTrackId,
            n.host_checkpoint.byte_offset,
            ds->byte_offset,
            ds->bytes,
        });
        n.migrating_state_to_dev = true;
    }

    mig.id  = impl_->next_migration_id++;
    plan.id = mig.id;
    impl_->promotion_index(target).emplace(node_id, mig.id);
    impl_->migrations.emplace(mig.id, std::move(mig));
    impl_->refresh_node(node_id);
    return plan;
}

void ContextStore::complete_promote_to_device(MigrationId id, RetirementFence transfer_fence,
                                              ContextStepPatch* patch) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || mit->second.to_host) {
        throw std::invalid_argument(
            "ContextStore::complete_promote_to_device invalid migration id");
    }
    ActiveMigration mig = std::move(mit->second);
    impl_->promotion_index(mig.kind).erase(mig.node_id);
    impl_->migrations.erase(mit);
    ++impl_->allocation_epoch;

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    PrefixNode& n = nit->second;

    if (mig.kind == MigrationTarget::PagedBlock) {
        n.migrating_kv_to_device = false;
        for (std::uint32_t i = 0; i < mig.staged_blocks.size(); ++i) {
            const auto t = impl_->node_slot_tracks[i];
            if (!mig.staged_blocks[i].valid()) continue;
            if (n.device_blocks[i].valid()) {
                impl_->retire_slot(mig.staged_blocks[i], transfer_fence);
            } else {
                n.device_blocks[i] = mig.staged_blocks[i];
                impl_->register_slot_owner(mig.staged_blocks[i],
                                           SlotOwner{SlotOwner::Kind::NodeBlock, mig.node_id, i});
                if (patch && i < impl_->schema.track_count()) {
                    impl_->notify_sequences_of_relocation(mig.node_id, t, n.depth,
                                                          mig.staged_blocks[i], *patch);
                }
            }
        }
        impl_->record_delta(PrefixDeltaKind::PromoteToDevice, StorageTier::Device, n);
    } else {
        n.migrating_state_to_dev = false;
        if (mig.staged_state.valid()) {
            if (n.device_checkpoint.valid()) {
                impl_->retire_slot(mig.staged_state, transfer_fence);
            } else {
                n.device_checkpoint = mig.staged_state;
                n.device_ckpt_scope = n.host_ckpt_scope;
            }
        }
    }
    impl_->refresh_node(mig.node_id);
    impl_->touch_node_lrus(mig.node_id);
}

void ContextStore::abort_promote_to_device(MigrationId id) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || mit->second.to_host) return;
    ActiveMigration mig = std::move(mit->second);
    impl_->promotion_index(mig.kind).erase(mig.node_id);
    impl_->migrations.erase(mit);
    ++impl_->allocation_epoch;

    for (const SlotRef s : mig.staged_blocks) impl_->free_slot_immediately(s);
    impl_->free_slot_immediately(mig.staged_state);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    if (mig.kind == MigrationTarget::PagedBlock) {
        nit->second.migrating_kv_to_device = false;
    } else {
        nit->second.migrating_state_to_dev = false;
    }
    impl_->refresh_node(mig.node_id);
}

std::optional<MigrationId>
ContextStore::active_promote_migration(NodeId node_id, MigrationTarget target) const noexcept {
    const auto& index = impl_->promotion_index(target);
    if (const auto it = index.find(node_id); it != index.end()) return it->second;
    return std::nullopt;
}

bool ContextStore::node_has_device_data(NodeId node_id, MigrationTarget target) const noexcept {
    const auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return false;
    if (target == MigrationTarget::StateCheckpoint) {
        return nit->second.device_checkpoint.valid();
    }
    return nit->second.has_any_device_block();
}

} // namespace ninfer::context
