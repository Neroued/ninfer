#include "ninfer/context/store.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using ninfer::Hash128;
using ninfer::TokenId;
using namespace ninfer::context;

CompiledContextSchema make_pure_kv_schema(std::uint32_t block_tokens = 16) {
    ContextSchema s;
    s.streams = {
        {"kv_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, block_tokens, 1, 256ULL * 1024, 256},
        {"kv_scale", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, block_tokens, 1, 16ULL * 1024, 256},
    };
    return compile_schema(s);
}

CompiledContextSchema make_hybrid_schema(std::uint32_t block_tokens = 16) {
    ContextSchema s;
    s.streams = {
        {"kv_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, block_tokens, 1, 256ULL * 1024, 256},
        {"recurrent", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 2, 512ULL * 1024, 256},
        {"conv_tail", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::ExactBoundedReplay, 0, 1, 64ULL * 1024, 256, 32},
        {"warm_hint", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable, 0, 1,
         256ULL * 1024, 256},
    };
    return compile_schema(s);
}

std::vector<TokenId> make_tokens(std::uint32_t count, std::int32_t base = 100) {
    std::vector<TokenId> out(count);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = base + static_cast<TokenId>(i);
    return out;
}

void check_capacity_invariants(const ContextStore& store) {
    const auto cap        = store.capacity();
    const auto check_tier = [](const TierCapacity& t) {
        if (t.usable_bytes == 0) return;
        CHECK(t.free_chunk_bytes + t.allocated_slab_bytes == t.usable_bytes);
        CHECK(t.live_bytes == t.pinned_bytes + t.evictable_bytes);
        CHECK(t.avail_bytes == t.free_chunk_bytes + t.slab_free_bytes + t.evictable_bytes);
        CHECK(t.live_bytes + t.retiring_bytes + t.quarantined_bytes + t.slab_free_bytes <=
              t.allocated_slab_bytes);
    };
    check_tier(cap.device);
    check_tier(cap.host);
}

TEST_CASE("Prefix keys enforce namespace_id, multimodal tags, and CP length-independent rotation") {
    const auto schema = make_pure_kv_schema(16);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = 8ULL * kChunkBytes;
    cfg.shared_physical_memory = false;
    cfg.cp_rank                = 1;
    cfg.cp_size                = 4;
    ContextStore store(schema, cfg);

    // CP rotation depends solely on logical block index, not sequence length.
    for (std::uint32_t b = 0; b < 12; ++b) { CHECK(store.owns_block(b) == ((b % 4) == 1)); }

    const auto tokens   = make_tokens(6 * 16);
    const auto keys_ns0 = store.compute_prefix_keys(0, tokens);
    const auto keys_ns1 = store.compute_prefix_keys(42, tokens);
    REQUIRE(keys_ns0.size() == 6);
    REQUIRE(keys_ns1.size() == 6);
    CHECK(keys_ns0[0] != keys_ns1[0]);

    // Multimodal tag on block 2 leaves blocks 0..1 identical and diverges from block 2 onward.
    const std::array<MultimodalTag, 1> mm{{{2, Hash128{0x1234, 0x5678}}}};
    const auto keys_mm = store.compute_prefix_keys(0, tokens, mm);
    CHECK(keys_mm[0] == keys_ns0[0]);
    CHECK(keys_mm[1] == keys_ns0[1]);
    CHECK(keys_mm[2] != keys_ns0[2]);
    CHECK(keys_mm[3] != keys_ns0[3]);

    // Publish all 6 blocks on cp_rank=1: only blocks 1 and 5 consume physical Device bytes.
    const auto seq = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, store.match_prefix(keys_ns0)).has_value());
    for (std::uint32_t b = 0; b < 6; ++b) {
        const auto blk = store.allocate_tail_block(seq);
        REQUIRE(blk.has_value());
        CHECK(blk->total_bytes() ==
              (store.owns_block(b) ? schema.device_paged_bytes_per_block : 0));
        const auto pub = store.publish_full_block(seq, b, keys_ns0[b]);
        CHECK_FALSE(pub.deduplicated);
    }
    CHECK(store.capacity().device.live_bytes == 2 * schema.device_paged_bytes_per_block);

    // Matching the full 6-block prefix succeeds even on non-owning blocks.
    store.release_sequence(seq);
    const auto match = store.match_prefix(keys_ns0);
    CHECK(match.matched_blocks == 6);
    CHECK(match.raw_kv_blocks == 6);
    check_capacity_invariants(store);
}

TEST_CASE("Hybrid model truncates prefix match to last checkpoint and evicts in 3-tier LRU order") {
    const auto schema = make_hybrid_schema(16);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = 16ULL * kChunkBytes;
    cfg.shared_physical_memory = false;
    ContextStore store(schema, cfg);

    const auto tokens = make_tokens(4 * 16);
    const auto keys   = store.compute_prefix_keys(0, tokens);
    REQUIRE(keys.size() == 4);

    const auto seq = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}, /*allocate_warm_hint=*/true).has_value());
    REQUIRE(store.active_warm_hint(seq) != nullptr);

    std::vector<NodeId> node_ids;
    for (std::uint32_t b = 0; b < 4; ++b) {
        REQUIRE(store.allocate_tail_block(seq).has_value());
        const auto pub = store.publish_full_block(seq, b, keys[b]);
        node_ids.push_back(pub.node_id);
        if (b == 1) {
            // copy_mode=true returns TransferCopy descriptors for durable + replayable slots.
            const auto copies = store.publish_state_checkpoint(seq, pub.node_id, true);
            REQUIRE(copies.has_value());
            CHECK(copies->size() == 3); // 2 recurrent groups + 1 conv_tail
        } else if (b == 3) {
            // copy_mode=false hands off active state zero-copy and replaces active slot.
            const auto* old_active = store.active_state(seq);
            REQUIRE(old_active != nullptr);
            const auto old_off = old_active->slots[0].byte_offset;
            const auto copies  = store.publish_state_checkpoint(seq, pub.node_id, false);
            REQUIRE(copies.has_value());
            CHECK(copies->empty());
            CHECK(store.node_checkpoint(pub.node_id, StorageTier::Device)->slots[0].byte_offset ==
                  old_off);
            CHECK(store.active_state(seq)->slots[0].byte_offset != old_off);
            CHECK(store.attach_warm_hint_to_node(seq, pub.node_id));
        }
    }
    store.release_sequence(seq);
    check_capacity_invariants(store);

    // Full match hits block 3's checkpoint.
    auto match = store.match_prefix(keys);
    CHECK(match.raw_kv_blocks == 4);
    CHECK(match.matched_blocks == 4);
    CHECK(match.checkpoint_node == node_ids[3]);
    CHECK(match.exact_replay_tokens == 32);

    // Priority 1 eviction: WarmHint drops first, checkpoints and KV stay intact.
    const std::size_t freed_hint = store.evict_to_free(StorageTier::Device, 1);
    CHECK(freed_hint == schema.warm_hint_bytes_per_state);
    CHECK(store.node_warm_hint(node_ids[3]) == nullptr);
    CHECK(store.node_checkpoint(node_ids[1], StorageTier::Device) != nullptr);
    CHECK(store.node_checkpoint(node_ids[3], StorageTier::Device) != nullptr);

    // Priority 2 eviction: decoupled StateCheckpoint LRU can evict an internal node's checkpoint
    // while leaving its child KV blocks completely intact!
    const std::size_t freed_ckpt1 = store.evict_to_free(StorageTier::Device, 1);
    CHECK(freed_ckpt1 == schema.device_fixed_bytes_per_state);
    // Notice release_sequence touched leaf-to-root (3, 2, 1, 0), so node 3 became older than node 1
    // in Checkpoint LRU and evicted first!
    CHECK(store.node_checkpoint(node_ids[3], StorageTier::Device) == nullptr);
    CHECK(store.node_checkpoint(node_ids[1], StorageTier::Device) != nullptr);
    // KV chain still has all 4 blocks, so match_prefix MUST truncate to node 1 (2 blocks)!
    match = store.match_prefix(keys);
    CHECK(match.raw_kv_blocks == 4);
    CHECK(match.matched_blocks == 2);
    CHECK(match.checkpoint_node == node_ids[1]);

    // Evicting the remaining checkpoint leaves 4 KV blocks with zero checkpoints -> 0 usable
    // prefix!
    const std::size_t freed_ckpt2 = store.evict_to_free(StorageTier::Device, 1);
    CHECK(freed_ckpt2 == schema.device_fixed_bytes_per_state);
    match = store.match_prefix(keys);
    CHECK(match.raw_kv_blocks == 4);
    CHECK(match.matched_blocks == 0);
    CHECK_FALSE(match.checkpoint_node.has_value());

    // Priority 3 eviction: PagedHistory evicts strictly leaf-to-root (3 -> 2 -> 1 -> 0).
    for (int b = 3; b >= 0; --b) {
        CHECK(store.node_block(node_ids[b], StorageTier::Device) != nullptr);
        const std::size_t f = store.evict_to_free(StorageTier::Device, 1);
        CHECK(f == schema.device_paged_bytes_per_block);
        CHECK(store.node_block(node_ids[b], StorageTier::Device) == nullptr);
    }
    CHECK(store.node_count() == 0);
    CHECK(store.capacity().device.free_chunk_bytes == store.capacity().device.usable_bytes);
}

TEST_CASE("Active sequences handle dedup, ActiveDoubleSlot, truncation, and Recompute retirement") {
    const auto schema = make_hybrid_schema(16);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = 16ULL * kChunkBytes;
    cfg.shared_physical_memory = false;
    ContextStore store(schema, cfg);

    const auto tokens = make_tokens(3 * 16);
    const auto keys   = store.compute_prefix_keys(0, tokens);

    // Create two concurrent sequences computing the same block 0; seq2 uses ActiveDoubleSlot.
    const auto seq1 = store.create_sequence(/*active_double_state_slot=*/false);
    const auto seq2 = store.create_sequence(/*active_double_state_slot=*/true);
    REQUIRE(store.attach_prefix(seq1, {}).has_value());
    REQUIRE(store.attach_prefix(seq2, {}).has_value());

    REQUIRE(store.active_state(seq1) != nullptr);
    CHECK(store.previous_state(seq1) == nullptr);
    REQUIRE(store.active_state(seq2) != nullptr);
    REQUIRE(store.previous_state(seq2) != nullptr);
    const auto s2_off0 = store.active_state(seq2)->slots[0].byte_offset;
    const auto s2_off1 = store.previous_state(seq2)->slots[0].byte_offset;
    CHECK(s2_off0 != s2_off1);
    store.swap_active_state_slot(seq2);
    CHECK(store.active_state(seq2)->slots[0].byte_offset == s2_off1);
    CHECK(store.previous_state(seq2)->slots[0].byte_offset == s2_off0);

    // Both allocate and publish block 0 with identical key -> seq2 deduplicates & retires its tail.
    REQUIRE(store.allocate_tail_block(seq1).has_value());
    REQUIRE(store.allocate_tail_block(seq2).has_value());
    const auto pub1 = store.publish_full_block(seq1, 0, keys[0]);
    CHECK_FALSE(pub1.deduplicated);
    const auto pub2 =
        store.publish_full_block(seq2, 0, keys[0], RetirementFence{.compute_epoch = 4});
    CHECK(pub2.deduplicated);
    CHECK(pub2.node_id == pub1.node_id);
    CHECK(store.capacity().device.retiring_bytes == schema.device_paged_bytes_per_block);

    // Speculative rollback: allocate 2 unpublished tail blocks on seq2, then truncate back to 1
    // total.
    REQUIRE(store.allocate_tail_block(seq2).has_value());
    REQUIRE(store.allocate_tail_block(seq2).has_value());
    CHECK(store.sequence_total_blocks(seq2) == 3);
    CHECK_THROWS_AS((void)store.truncate_sequence(seq2, 0), std::invalid_argument);
    CHECK(store.truncate_sequence(seq2, 1, RetirementFence{.compute_epoch = 5}) == 2);
    CHECK(store.sequence_total_blocks(seq2) == 1);

    // Recompute preemption releases seq2's 2x state slots under fence (5, 2, 1).
    store.release_sequence(seq2, RetirementFence{5, 2, 1});
    store.release_sequence(seq1, RetirementFence{6, 2, 1});
    CHECK(store.sequence_count() == 0);
    check_capacity_invariants(store);

    // Partial epoch advancement does NOT release fence {5,2,1} or {6,2,1}; block 0 dedup {4,0,0}
    // frees.
    CHECK(store.advance_completed_epochs(CompletedEpochs{5, 2, 0}) > 0);
    CHECK(store.capacity().device.retiring_bytes > 0);

    // Advancing all three axes drains every retired slot.
    CHECK(store.advance_completed_epochs(CompletedEpochs{6, 2, 1}) > 0);
    CHECK(store.capacity().device.retiring_bytes == 0);
    CHECK_THROWS_AS((void)store.advance_completed_epochs(CompletedEpochs{5, 2, 1}),
                    std::invalid_argument);

    // Evict node 0 and verify 100% arena recovery.
    store.evict_to_free(StorageTier::Device, std::numeric_limits<std::size_t>::max(),
                        RetirementFence{6, 2, 1});
    CHECK(store.node_count() == 0);
    CHECK(store.capacity().device.free_chunk_bytes == store.capacity().device.usable_bytes);
}

TEST_CASE("Remote reader leases and peer quarantine block eviction until confirmed disconnect") {
    const auto schema = make_pure_kv_schema(16);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = 8ULL * kChunkBytes;
    cfg.shared_physical_memory = false;
    ContextStore store(schema, cfg);

    const auto keys = store.compute_prefix_keys(0, make_tokens(2 * 16));
    const auto seq  = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}).has_value());
    REQUIRE(store.allocate_tail_block(seq).has_value());
    const auto n0 = store.publish_full_block(seq, 0, keys[0]).node_id;
    REQUIRE(store.allocate_tail_block(seq).has_value());
    const auto n1 = store.publish_full_block(seq, 1, keys[1]).node_id;
    store.release_sequence(seq);

    const PeerId peer{101, 1};
    const std::array<NodeId, 2> leased{n0, n1};
    const auto lease = store.acquire_remote_reader(peer, StorageTier::Device, leased);
    CHECK(store.capacity().device.evictable_bytes == 0);
    CHECK(store.evict_to_free(StorageTier::Device, 1024 * 1024) == 0);

    // Peer disconnects unexpectedly -> quarantine locks leaf bytes in quarantined_bytes.
    CHECK(store.quarantine_peer(peer) == 1);
    CHECK_THROWS_AS(store.release_remote_reader(lease), std::logic_error);
    CHECK(store.capacity().device.quarantined_bytes == schema.device_paged_bytes_per_block);
    CHECK(store.evict_to_free(StorageTier::Device, 1024 * 1024) == 0);
    check_capacity_invariants(store);

    // Transfer layer confirms peer disconnect -> release quarantine with fence {10, 0, 3}.
    CHECK(store.release_quarantined_peer(peer, RetirementFence{10, 0, 3}) == 1);
    CHECK(store.capacity().device.quarantined_bytes == 0);
    CHECK(store.capacity().device.evictable_bytes == 2 * schema.device_paged_bytes_per_block);

    // Evicting immediately MUST honor the node's retirement fence {10, 0, 3}.
    CHECK(store.evict_to_free(StorageTier::Device, std::numeric_limits<std::size_t>::max()) ==
          2 * schema.device_paged_bytes_per_block);
    CHECK(store.capacity().device.retiring_bytes == 2 * schema.device_paged_bytes_per_block);

    CHECK(store.advance_completed_epochs(CompletedEpochs{10, 0, 2}) == 0);
    CHECK(store.advance_completed_epochs(CompletedEpochs{10, 0, 3}) > 0);
    CHECK(store.capacity().device.retiring_bytes == 0);
    CHECK(store.capacity().device.free_chunk_bytes == store.capacity().device.usable_bytes);
}

TEST_CASE("Host migrations, abort rollback, unified memory budget, and PrefixDeltaRing") {
    const auto schema = make_hybrid_schema(16);

    // 1. Unified memory reserves host_cpu_reserve_bytes and disables duplicate Host arena.
    {
        ContextStoreConfig unified;
        unified.device_arena_bytes     = 10ULL * kChunkBytes;
        unified.host_arena_bytes       = 16ULL * kChunkBytes;
        unified.shared_physical_memory = true;
        unified.host_cpu_reserve_bytes = 2ULL * kChunkBytes;
        ContextStore store(schema, unified);
        const auto cap = store.capacity();
        CHECK(cap.shared_physical_memory);
        CHECK(cap.cpu_reserved_bytes == 2ULL * kChunkBytes);
        CHECK(cap.device.usable_bytes == 8ULL * kChunkBytes);
        CHECK(cap.host.usable_bytes == 0);
    }

    // 2. Discrete GPU + Host tier migrations + PrefixDeltaRing overflow.
    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = 12ULL * kChunkBytes;
    cfg.host_arena_bytes       = 12ULL * kChunkBytes;
    cfg.shared_physical_memory = false;
    cfg.delta_ring_capacity    = 4;
    ContextStore store(schema, cfg);

    const auto keys = store.compute_prefix_keys(0, make_tokens(2 * 16));
    const auto seq  = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}).has_value());
    REQUIRE(store.allocate_tail_block(seq).has_value());
    (void)store.publish_full_block(seq, 0, keys[0]);
    REQUIRE(store.allocate_tail_block(seq).has_value());
    const auto n1 = store.publish_full_block(seq, 1, keys[1]).node_id;
    REQUIRE(store.publish_state_checkpoint(seq, n1, true).has_value());
    store.release_sequence(seq);

    // Abort demote leaves zero leaked Host slots.
    const auto abort_plan = store.begin_demote_to_host(n1, MigrationTarget::PagedBlock);
    REQUIRE(abort_plan.has_value());
    CHECK(abort_plan->copies.size() == 1);
    store.abort_demote_to_host(abort_plan->id);
    CHECK(store.capacity().host.live_bytes == 0);
    CHECK(store.capacity().host.free_chunk_bytes == store.capacity().host.usable_bytes);

    // Complete demote of block n1 and checkpoint n1 (dropping Device copies).
    const auto demote_blk = store.begin_demote_to_host(n1, MigrationTarget::PagedBlock);
    REQUIRE(demote_blk.has_value());
    store.complete_demote_to_host(demote_blk->id, RetirementFence{}, /*drop_device=*/true);

    // Notice: n1 was dropped from Device while checkpoint on n1 was dropped along with leaf!
    // Re-publish n1 on Device to test demoting checkpoint BEFORE dropping leaf block.
    const auto seq_re = store.create_sequence();
    const auto m_dev  = store.match_prefix(keys, /*allow_host_hit=*/false);
    CHECK(m_dev.matched_blocks == 0); // No checkpoint left on Device yet
    REQUIRE(store.attach_prefix(seq_re, m_dev).has_value());
    REQUIRE(store.allocate_tail_block(seq_re).has_value());
    CHECK(store.publish_full_block(seq_re, 0, keys[0]).deduplicated);
    REQUIRE(store.allocate_tail_block(seq_re).has_value());
    const auto pub_n1 = store.publish_full_block(seq_re, 1, keys[1]);
    CHECK_FALSE(pub_n1.deduplicated); // Attached Device copy onto existing Host-only node!
    CHECK(pub_n1.node_id == n1);
    REQUIRE(store.publish_state_checkpoint(seq_re, n1, true).has_value());
    store.release_sequence(seq_re);

    // Demote checkpoint of n1 to Host (dropping Device checkpoint).
    const auto demote_ckpt = store.begin_demote_to_host(n1, MigrationTarget::StateCheckpoint);
    REQUIRE(demote_ckpt.has_value());
    // conv_tail is ExactBoundedReplay, so only the 2 DurableCheckpoint recurrent groups copy to
    // Host.
    CHECK(demote_ckpt->copies.size() == 2);
    store.complete_demote_to_host(demote_ckpt->id, RetirementFence{}, /*drop_device=*/true);

    // Match with allow_host_hit=true finds the Host checkpoint!
    const auto m_host = store.match_prefix(keys, /*allow_host_hit=*/true);
    CHECK(m_host.matched_blocks == 2);
    CHECK(m_host.checkpoint_node == n1);
    CHECK(m_host.checkpoint_tier == StorageTier::Host);

    // Promote checkpoint back to Device (after testing abort first).
    const auto abort_prom = store.begin_promote_to_device(n1, MigrationTarget::StateCheckpoint);
    REQUIRE(abort_prom.has_value());
    store.abort_promote_to_device(abort_prom->id);
    CHECK(store.node_checkpoint(n1, StorageTier::Device) == nullptr);

    const auto prom_ckpt = store.begin_promote_to_device(n1, MigrationTarget::StateCheckpoint);
    REQUIRE(prom_ckpt.has_value());
    store.complete_promote_to_device(prom_ckpt->id);
    CHECK(store.node_checkpoint(n1, StorageTier::Device) != nullptr);

    // PrefixDeltaRing capacity is 4 and we emitted > 4 events -> polling from 0 overflows cleanly.
    const auto overflow_poll = store.poll_prefix_deltas(0);
    CHECK(overflow_poll.overflowed);
    const auto latest_seq = overflow_poll.next_seq_no;
    CHECK(latest_seq > 4);
    const auto recent_poll = store.poll_prefix_deltas(latest_seq - 2);
    CHECK_FALSE(recent_poll.overflowed);
    CHECK(recent_poll.deltas.size() == 2);
    CHECK(store.snapshot_prefix_keys(StorageTier::Device).size() == 2);
    CHECK(store.snapshot_prefix_keys(StorageTier::Host).size() == 1);
    check_capacity_invariants(store);
}

TEST_CASE(
    "1,000,000-step deterministic ownership fuzz test verifies 0 UAF, 0 overlap, and 0 leak") {
    // Every record size is a multiple of 256 KiB inside 16 MiB arenas (64 units per tier),
    // allowing an O(1) independent shadow ledger to verify EVERY physical byte interval!
    static constexpr std::size_t kUnitBytes = 256ULL * 1024;
    static constexpr std::size_t kUnits     = 64; // 16 MiB

    ContextSchema raw;
    raw.streams = {
        {"kv", StreamKind::PagedHistory, Residency::MustResident, Persistence::DurableCheckpoint,
         16, 1, kUnitBytes, 256},
        {"state", StreamKind::FixedSlot, Residency::MustResident, Persistence::DurableCheckpoint, 0,
         2, 2 * kUnitBytes, 256},
        {"hint", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable, 0, 1,
         kUnitBytes, 256},
    };
    const auto schema = compile_schema(raw);

    ContextStoreConfig cfg;
    cfg.device_arena_bytes     = kUnits * kUnitBytes;
    cfg.host_arena_bytes       = kUnits * kUnitBytes;
    cfg.shared_physical_memory = false;
    cfg.delta_ring_capacity    = 256;
    ContextStore store(schema, cfg);

    // Independent shadow physical-byte ledger: tracks which units are live and the minimum epoch
    // before any unit may be reallocated.
    struct ShadowLedger {
        std::array<std::array<std::uint64_t, kUnits>, 2> active_owner{};
        std::array<std::array<RetirementFence, kUnits>, 2> min_reuse_fence{};

        static std::size_t tidx(StorageTier t) noexcept { return t == StorageTier::Device ? 0 : 1; }

        void claim(StorageTier tier, const std::vector<SlotRef>& slots, std::uint64_t owner_tag,
                   CompletedEpochs now) {
            const auto t = tidx(tier);
            for (const auto& s : slots) {
                if (!s.valid()) continue;
                REQUIRE((s.byte_offset % kUnitBytes) == 0);
                REQUIRE((s.bytes % kUnitBytes) == 0);
                const std::size_t u0    = s.byte_offset / kUnitBytes;
                const std::size_t count = s.bytes / kUnitBytes;
                REQUIRE(u0 + count <= kUnits);
                for (std::size_t u = u0; u < u0 + count; ++u) {
                    // Zero double-allocation AND zero GPU/RDMA Use-After-Free!
                    REQUIRE(active_owner[t][u] == 0);
                    REQUIRE(now.satisfies(min_reuse_fence[t][u]));
                    active_owner[t][u] = owner_tag;
                }
            }
        }

        void release(StorageTier tier, const std::vector<SlotRef>& slots, RetirementFence fence) {
            const auto t = tidx(tier);
            for (const auto& s : slots) {
                if (!s.valid()) continue;
                const std::size_t u0    = s.byte_offset / kUnitBytes;
                const std::size_t count = s.bytes / kUnitBytes;
                for (std::size_t u = u0; u < u0 + count; ++u) {
                    REQUIRE(active_owner[t][u] != 0);
                    active_owner[t][u] = 0;
                    auto& f            = min_reuse_fence[t][u];
                    f.compute_epoch    = std::max(f.compute_epoch, fence.compute_epoch);
                    f.pipeline_epoch   = std::max(f.pipeline_epoch, fence.pipeline_epoch);
                    f.transfer_epoch   = std::max(f.transfer_epoch, fence.transfer_epoch);
                }
            }
        }
    } shadow;

    // Fast deterministic xorshift64* PRNG.
    std::uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    const auto next_u64     = [&]() noexcept {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        return rng_state * 0x2545F4914F6CDD1DULL;
    };

    // Precompute 16 token sequences (each 8 blocks = 128 tokens) with shared prefixes to force
    // realistic branching, deduplication, and checkpoint hits.
    std::vector<std::vector<PrefixKey>> key_pool;
    for (int i = 0; i < 16; ++i) {
        std::vector<TokenId> toks(8 * 16);
        for (int b = 0; b < 8; ++b) {
            const TokenId branch = (b < 2) ? (i & 1) : ((b < 4) ? (i & 3) : i);
            for (int t = 0; t < 16; ++t) toks[b * 16 + t] = branch * 1000 + b * 32 + t;
        }
        key_pool.push_back(store.compute_prefix_keys(0, toks));
    }

    struct TrackedSeq {
        SequenceId id         = kInvalidId;
        std::size_t prompt_id = 0;
        bool double_slot      = false;
        std::vector<std::vector<SlotRef>> tail_slots;
        std::array<std::vector<SlotRef>, 2> state_slots;
        std::vector<SlotRef> warm_hint_slots;
    };

    struct TrackedMig {
        MigrationId id         = kInvalidId;
        NodeId node_id         = kInvalidId;
        MigrationTarget target = MigrationTarget::PagedBlock;
        bool demote            = true;
        StorageTier dst_tier   = StorageTier::Host;
        std::vector<SlotRef> dst_slots;
    };

    struct TrackedLease {
        ReaderLeaseId id = kInvalidId;
        PeerId peer{};
        StorageTier tier = StorageTier::Device;
        bool quarantined = false;
    };

    std::vector<TrackedSeq> active_seqs;
    std::vector<TrackedMig> active_migs;
    std::vector<TrackedLease> active_leases;
    std::unordered_map<NodeId, std::vector<SlotRef>> tracked_dev_blk;
    std::unordered_map<NodeId, std::vector<SlotRef>> tracked_host_blk;
    std::unordered_map<NodeId, std::vector<SlotRef>> tracked_dev_ckpt;
    std::unordered_map<NodeId, std::vector<SlotRef>> tracked_host_ckpt;
    std::unordered_map<NodeId, std::vector<SlotRef>> tracked_dev_hint;
    std::vector<NodeId> known_nodes;
    std::unordered_set<NodeId> known_node_set;

    const auto remember_node = [&](NodeId nid) {
        if (known_node_set.insert(nid).second) known_nodes.push_back(nid);
    };

    CompletedEpochs completed{};
    std::uint64_t next_owner_tag = 1;
    std::uint64_t c_epoch = 1, p_epoch = 1, t_epoch = 1;

    const auto next_fence = [&]() {
        const std::uint64_t r = next_u64();
        if (r & 1) ++c_epoch;
        if (r & 2) ++p_epoch;
        if (r & 4) ++t_epoch;
        return RetirementFence{c_epoch, p_epoch, t_epoch};
    };

    // Sync shadow ledger after an eviction call by diffing which tracked node slots disappeared.
    const auto sync_evicted = [&](RetirementFence fence) {
        auto prune_map = [&](StorageTier tier, auto& map, auto getter) {
            for (auto it = map.begin(); it != map.end();) {
                if (getter(it->first) == nullptr) {
                    shadow.release(tier, it->second, fence);
                    it = map.erase(it);
                } else {
                    ++it;
                }
            }
        };
        prune_map(StorageTier::Device, tracked_dev_hint,
                  [&](NodeId nid) { return store.node_warm_hint(nid); });
        prune_map(StorageTier::Device, tracked_dev_ckpt,
                  [&](NodeId nid) { return store.node_checkpoint(nid, StorageTier::Device); });
        prune_map(StorageTier::Device, tracked_dev_blk,
                  [&](NodeId nid) { return store.node_block(nid, StorageTier::Device); });
        prune_map(StorageTier::Host, tracked_host_ckpt,
                  [&](NodeId nid) { return store.node_checkpoint(nid, StorageTier::Host); });
        prune_map(StorageTier::Host, tracked_host_blk,
                  [&](NodeId nid) { return store.node_block(nid, StorageTier::Host); });
    };

    constexpr std::uint32_t kSteps = 1'000'000;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
        const std::uint32_t op = static_cast<std::uint32_t>(next_u64() % 100);

        if (op < 16 && active_seqs.size() < 6) {
            // Create sequence + match + attach.
            const std::size_t pid = next_u64() % key_pool.size();
            const bool dbl        = (next_u64() & 1) != 0;
            const bool want_hint  = (next_u64() & 3) == 0;
            const auto match      = store.match_prefix(key_pool[pid], /*allow_host_hit=*/true);
            const auto sid        = store.create_sequence(dbl);
            if (auto attached = store.attach_prefix(sid, match, want_hint)) {
                TrackedSeq ts;
                ts.id          = sid;
                ts.prompt_id   = pid;
                ts.double_slot = dbl;
                if (const auto* s0 = store.active_state(sid)) {
                    ts.state_slots[0] = s0->slots;
                    shadow.claim(StorageTier::Device, s0->slots, next_owner_tag++, completed);
                }
                if (const auto* s1 = store.previous_state(sid)) {
                    ts.state_slots[1] = s1->slots;
                    shadow.claim(StorageTier::Device, s1->slots, next_owner_tag++, completed);
                }
                if (const auto* wh = store.active_warm_hint(sid)) {
                    ts.warm_hint_slots = wh->slots;
                    shadow.claim(StorageTier::Device, wh->slots, next_owner_tag++, completed);
                }
                active_seqs.push_back(std::move(ts));
            } else {
                store.release_sequence(sid);
            }
        } else if (op < 34 && !active_seqs.empty()) {
            // Allocate tail block or publish oldest tail block.
            auto& ts         = active_seqs[next_u64() % active_seqs.size()];
            const auto total = store.sequence_total_blocks(ts.id);
            const auto pub_n = store.sequence_published_blocks(ts.id);
            if (!ts.tail_slots.empty() && ((next_u64() & 1) || total >= 8)) {
                const auto f = next_fence();
                const auto res =
                    store.publish_full_block(ts.id, pub_n, key_pool[ts.prompt_id][pub_n], f);
                auto moved = std::move(ts.tail_slots.front());
                ts.tail_slots.erase(ts.tail_slots.begin());
                remember_node(res.node_id);
                if (res.deduplicated) {
                    shadow.release(StorageTier::Device, moved, f);
                } else {
                    tracked_dev_blk[res.node_id] = std::move(moved);
                }
                // Optionally publish state checkpoint on this newly published block.
                if ((next_u64() & 3) == 0 &&
                    store.node_checkpoint(res.node_id, StorageTier::Device) == nullptr) {
                    const bool copy_mode = (next_u64() & 1) != 0;
                    if (auto cp = store.publish_state_checkpoint(ts.id, res.node_id, copy_mode)) {
                        const auto* ck = store.node_checkpoint(res.node_id, StorageTier::Device);
                        REQUIRE(ck != nullptr);
                        if (copy_mode) {
                            shadow.claim(StorageTier::Device, ck->slots, next_owner_tag++,
                                         completed);
                            tracked_dev_ckpt[res.node_id] = ck->slots;
                        } else {
                            // Zero-copy handoff: old active slot moved to node; new active claimed.
                            const auto* new_act = store.active_state(ts.id);
                            REQUIRE(new_act != nullptr);
                            const auto idx =
                                (ts.state_slots[0] == ck->slots) ? std::size_t{0} : std::size_t{1};
                            tracked_dev_ckpt[res.node_id] = std::move(ts.state_slots[idx]);
                            ts.state_slots[idx]           = new_act->slots;
                            shadow.claim(StorageTier::Device, new_act->slots, next_owner_tag++,
                                         completed);
                        }
                    }
                }
            } else if (total < 8) {
                if (auto blk = store.allocate_tail_block(ts.id)) {
                    shadow.claim(StorageTier::Device, blk->slots, next_owner_tag++, completed);
                    ts.tail_slots.push_back(std::move(blk->slots));
                }
            }
        } else if (op < 44 && !active_seqs.empty()) {
            // Speculative truncate or double-slot swap or warm-hint attach.
            auto& ts       = active_seqs[next_u64() % active_seqs.size()];
            const auto sub = next_u64() % 3;
            if (sub == 0 && ts.double_slot) {
                store.swap_active_state_slot(ts.id);
            } else if (sub == 1 && !ts.tail_slots.empty()) {
                const auto f       = next_fence();
                const auto pub     = store.sequence_published_blocks(ts.id);
                const auto dropped = store.truncate_sequence(ts.id, pub, f);
                REQUIRE(dropped == ts.tail_slots.size());
                for (auto& s : ts.tail_slots) shadow.release(StorageTier::Device, s, f);
                ts.tail_slots.clear();
            } else if (sub == 2 && !ts.warm_hint_slots.empty() && !known_nodes.empty()) {
                const NodeId nid = known_nodes[next_u64() % known_nodes.size()];
                if (store.node_block(nid, StorageTier::Device) != nullptr) {
                    const auto f = next_fence();
                    if (const auto it = tracked_dev_hint.find(nid); it != tracked_dev_hint.end()) {
                        shadow.release(StorageTier::Device, it->second, f);
                        tracked_dev_hint.erase(it);
                    }
                    if (store.attach_warm_hint_to_node(ts.id, nid, f)) {
                        tracked_dev_hint[nid] = std::move(ts.warm_hint_slots);
                        ts.warm_hint_slots.clear();
                    }
                }
            }
        } else if (op < 56 && !active_seqs.empty()) {
            // Release sequence (completion or Recompute preemption).
            const std::size_t idx = next_u64() % active_seqs.size();
            auto ts               = std::move(active_seqs[idx]);
            active_seqs[idx]      = std::move(active_seqs.back());
            active_seqs.pop_back();
            const auto f = next_fence();
            store.release_sequence(ts.id, f);
            for (auto& s : ts.tail_slots) shadow.release(StorageTier::Device, s, f);
            for (auto& s : ts.state_slots) {
                if (!s.empty()) shadow.release(StorageTier::Device, s, f);
            }
            if (!ts.warm_hint_slots.empty()) {
                shadow.release(StorageTier::Device, ts.warm_hint_slots, f);
            }
        } else if (op < 70) {
            // Evict on Device or Host.
            const StorageTier tier = (next_u64() & 1) ? StorageTier::Device : StorageTier::Host;
            const auto f           = next_fence();
            const std::size_t goal = (1 + (next_u64() % 4)) * kUnitBytes;
            (void)store.evict_to_free(tier, goal, f);
            sync_evicted(f);
        } else if (op < 82) {
            // Remote PD reader lease acquire / release / quarantine / release_quarantined.
            const auto sub = next_u64() % 4;
            if (sub == 0 && active_leases.size() < 6 && !known_nodes.empty()) {
                const StorageTier tier = (next_u64() & 1) ? StorageTier::Device : StorageTier::Host;
                const NodeId nid       = known_nodes[next_u64() % known_nodes.size()];
                if (store.node_block(nid, tier) != nullptr) {
                    const PeerId peer{1 + (next_u64() % 3), 1};
                    const std::array<NodeId, 1> arr{nid};
                    const auto lid = store.acquire_remote_reader(peer, tier, arr);
                    active_leases.push_back(TrackedLease{lid, peer, tier, false});
                }
            } else if (sub == 1 && !active_leases.empty()) {
                const std::size_t idx = next_u64() % active_leases.size();
                if (!active_leases[idx].quarantined) {
                    const auto lid     = active_leases[idx].id;
                    active_leases[idx] = active_leases.back();
                    active_leases.pop_back();
                    store.release_remote_reader(lid, next_fence());
                }
            } else if (sub == 2) {
                const PeerId peer{1 + (next_u64() % 3), 1};
                if (store.quarantine_peer(peer) > 0) {
                    for (auto& l : active_leases) {
                        if (l.peer == peer) l.quarantined = true;
                    }
                }
            } else {
                const PeerId peer{1 + (next_u64() % 3), 1};
                if (store.release_quarantined_peer(peer, next_fence()) > 0) {
                    std::erase_if(active_leases, [&](const TrackedLease& l) {
                        return l.peer == peer && l.quarantined;
                    });
                }
            }
        } else if (op < 92) {
            // Host migrations: begin / complete / abort.
            if (active_migs.size() < 4 && !known_nodes.empty() && (next_u64() & 1)) {
                const NodeId nid  = known_nodes[next_u64() % known_nodes.size()];
                const bool demote = (next_u64() & 1) != 0;
                const auto target = (next_u64() & 1) ? MigrationTarget::PagedBlock
                                                     : MigrationTarget::StateCheckpoint;
                if (store.node_block(nid, StorageTier::Device) != nullptr ||
                    store.node_block(nid, StorageTier::Host) != nullptr) {
                    auto plan = demote ? store.begin_demote_to_host(nid, target)
                                       : store.begin_promote_to_device(nid, target);
                    if (plan) {
                        const StorageTier dst_tier =
                            demote ? StorageTier::Host : StorageTier::Device;
                        std::vector<SlotRef> dst_slots;
                        dst_slots.reserve(plan->copies.size());
                        for (const auto& c : plan->copies) {
                            dst_slots.push_back(SlotRef{c.stream_id, 0, c.group_index, c.dst_offset,
                                                        schema.streams[c.stream_id].stride_bytes});
                        }
                        shadow.claim(dst_tier, dst_slots, next_owner_tag++, completed);
                        active_migs.push_back(TrackedMig{plan->id, nid, target, demote, dst_tier,
                                                         std::move(dst_slots)});
                    }
                }
            } else if (!active_migs.empty()) {
                const std::size_t idx = next_u64() % active_migs.size();
                auto m                = std::move(active_migs[idx]);
                active_migs[idx]      = std::move(active_migs.back());
                active_migs.pop_back();
                const bool do_abort = (next_u64() % 5) == 0;
                if (do_abort) {
                    if (m.demote)
                        store.abort_demote_to_host(m.id);
                    else
                        store.abort_promote_to_device(m.id);
                    shadow.release(m.dst_tier, m.dst_slots, RetirementFence{});
                } else {
                    const auto f = next_fence();
                    if (m.demote) {
                        const bool drop_dev = (next_u64() & 1) != 0;
                        store.complete_demote_to_host(m.id, f, drop_dev);
                        if (m.target == MigrationTarget::PagedBlock)
                            tracked_host_blk[m.node_id] = std::move(m.dst_slots);
                        else
                            tracked_host_ckpt[m.node_id] = std::move(m.dst_slots);
                        sync_evicted(f);
                    } else {
                        store.complete_promote_to_device(m.id, f);
                        if (m.target == MigrationTarget::PagedBlock)
                            tracked_dev_blk[m.node_id] = std::move(m.dst_slots);
                        else
                            tracked_dev_ckpt[m.node_id] = std::move(m.dst_slots);
                    }
                }
            }
        } else {
            // Advance local completed epochs (sometimes one axis at a time, sometimes all).
            const auto mode = next_u64() % 4;
            if (mode == 0)
                completed.compute_epoch = c_epoch;
            else if (mode == 1)
                completed.pipeline_epoch = p_epoch;
            else if (mode == 2)
                completed.transfer_epoch = t_epoch;
            else
                completed = CompletedEpochs{c_epoch, p_epoch, t_epoch};
            (void)store.advance_completed_epochs(completed);
        }

        if ((step % 20'000) == 0) { check_capacity_invariants(store); }
    }

    // Drain everything cleanly and assert 0-byte leak across Device and Host!
    for (auto& m : active_migs) {
        if (m.demote)
            store.abort_demote_to_host(m.id);
        else
            store.abort_promote_to_device(m.id);
        shadow.release(m.dst_tier, m.dst_slots, RetirementFence{});
    }
    active_migs.clear();

    const auto final_fence = next_fence();
    for (auto& ts : active_seqs) {
        store.release_sequence(ts.id, final_fence);
        for (auto& s : ts.tail_slots) shadow.release(StorageTier::Device, s, final_fence);
        for (auto& s : ts.state_slots) {
            if (!s.empty()) shadow.release(StorageTier::Device, s, final_fence);
        }
        if (!ts.warm_hint_slots.empty()) {
            shadow.release(StorageTier::Device, ts.warm_hint_slots, final_fence);
        }
    }
    active_seqs.clear();

    for (auto& l : active_leases) {
        if (!l.quarantined) store.release_remote_reader(l.id, final_fence);
    }
    for (std::uint64_t p = 1; p <= 3; ++p) {
        (void)store.release_quarantined_peer(PeerId{p, 1}, final_fence);
    }
    active_leases.clear();

    (void)store.evict_to_free(StorageTier::Device, std::numeric_limits<std::size_t>::max(),
                              final_fence);
    (void)store.evict_to_free(StorageTier::Host, std::numeric_limits<std::size_t>::max(),
                              final_fence);
    sync_evicted(final_fence);

    completed = CompletedEpochs{c_epoch + 1, p_epoch + 1, t_epoch + 1};
    (void)store.advance_completed_epochs(completed);

    CHECK(store.node_count() == 0);
    CHECK(store.sequence_count() == 0);
    const auto cap = store.capacity();
    CHECK(cap.device.free_chunk_bytes == cap.device.usable_bytes);
    CHECK(cap.device.live_bytes == 0);
    CHECK(cap.device.retiring_bytes == 0);
    CHECK(cap.device.quarantined_bytes == 0);
    CHECK(cap.host.free_chunk_bytes == cap.host.usable_bytes);
    CHECK(cap.host.live_bytes == 0);
    CHECK(cap.host.retiring_bytes == 0);
    CHECK(cap.host.quarantined_bytes == 0);

    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t u = 0; u < kUnits; ++u) { CHECK(shadow.active_owner[t][u] == 0); }
    }
}

} // namespace
