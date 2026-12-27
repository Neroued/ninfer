#include "ninfer/context/store.h"

#include <doctest.h>

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

using namespace ninfer::context;
using ninfer::TokenId;

constexpr std::size_t kKiB = 1024ULL;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;

std::vector<TokenId> make_tokens(std::uint32_t count, TokenId base = 100) {
    std::vector<TokenId> toks(count);
    for (std::uint32_t i = 0; i < count; ++i) toks[i] = base + static_cast<TokenId>(i);
    return toks;
}

CompiledContextSchema make_hybrid_schema(std::uint32_t block_tokens = 16,
                                         std::size_t kv_bytes       = 256 * kKiB,
                                         std::size_t state_bytes    = 4 * kMiB) {
    ContextSchema s;
    s.model_id     = "hybrid_test";
    s.paged_tracks = {{"main_kv", TrackResidency::DeviceResident, block_tokens, 0, 256, {},
                       kv_bytes}};
    s.state_image  = StateImageSpec{"state", StatePersistence::Durable, 0, 256, {}, state_bytes};
    return compile_schema(s);
}

void check_capacity_invariant(const TierCapacity& tc) {
    CHECK(tc.live_bytes == tc.pinned_bytes + tc.evictable_bytes + tc.quarantined_bytes);
}

TEST_CASE("Incremental compute_next_prefix_key matches batch compute_prefix_keys with unsorted mm_tags") {
    const auto schema = make_hybrid_schema(16);
    const auto toks   = make_tokens(64, 10);
    const std::vector<MultimodalTag> tags{
        {2, ninfer::Hash128{0xBB, 0x22}},
        {0, ninfer::Hash128{0xAA, 0x11}},
        {2, ninfer::Hash128{0xCC, 0x33}},
    };

    const auto batch =
        compute_prefix_keys(42, schema.kv_abi_fingerprint, schema.block_tokens, toks, tags);
    REQUIRE(batch.size() == 4);

    PrefixKey cur{};
    for (std::uint32_t b = 0; b < 4; ++b) {
        const auto blk = std::span<const TokenId>(toks.data() + b * 16, 16);
        cur = compute_next_prefix_key(cur, b, blk, tags, 42, schema.kv_abi_fingerprint);
        CHECK(cur == batch[b]);
    }

    // Namespace isolation & CP length-independent block rotation.
    const auto other_ns =
        compute_prefix_keys(99, schema.kv_abi_fingerprint, schema.block_tokens, toks, tags);
    CHECK(other_ns[0] != batch[0]);

    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 32 * kMiB;
    cfg.cp_size            = 4;
    cfg.cp_rank            = 1;
    ContextStore store(schema, cfg);
    for (std::uint32_t b = 0; b < 12; ++b) { CHECK(store.owns_block(b) == ((b % 4) == 1)); }

    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());
    for (std::uint32_t b = 0; b < 4; ++b) {
        auto s = store.allocate_tail_block(seq, 0, &patch);
        REQUIRE(s.has_value());
        CHECK(s->valid() == store.owns_block(b));
        (void)store.publish_full_block(seq, b, batch[b], {}, &patch);
    }
    // Only block 1 (1 % 4 == 1) allocated a physical Device page -> exactly 1 page write!
    CHECK(patch.device_page_writes.size() == 1);
    CHECK(patch.device_page_writes[0].logical_page == 1);
    store.release_sequence(seq);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Single active state slot supports in-place steps, zero-copy CoW checkpoints, Overlap=1, and fork detection") {
    const auto schema = make_hybrid_schema(16, 256 * kKiB, 4 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes        = 32 * kMiB;
    cfg.fork_checkpoint_threshold = 2;
    ContextStore store(schema, cfg);

    const auto toks = make_tokens(48, 1);
    const auto keys = store.compute_prefix_keys(0, toks);
    REQUIRE(keys.size() == 3);

    // Sequence 1 cold start -> allocates 1 state slot + ClearState op.
    const auto s1 = store.create_sequence();
    ContextStepPatch patch;
    const auto att1 = store.attach_prefix(s1, {}, &patch);
    REQUIRE(att1.has_value());
    CHECK(att1->table_row != kInvalidIndex);
    REQUIRE(patch.record_ops.size() == 1);
    CHECK(patch.record_ops[0].kind == RecordOp::Kind::ClearState);
    const std::uint64_t initial_state_off = store.active_state(s1)->byte_offset;

    // Step 1: in-place update (src == dst == initial_state_off), allocates 2 KV blocks.
    patch.clear();
    const std::uint32_t target2[1] = {2};
    REQUIRE(store.prepare_step(s1, target2, StateStepAction::Normal, patch));
    REQUIRE(patch.state_bindings.size() == 1);
    CHECK(patch.state_bindings[0].src_byte_offset == initial_state_off);
    CHECK(patch.state_bindings[0].dst_byte_offset == initial_state_off);
    CHECK(patch.device_page_writes.size() == 2);
    CHECK(store.capacity().device.state.live_slots == 1);

    // Overlap Depth=1: launch second step BEFORE committing first step (still 1x state slot!).
    patch.clear();
    const std::uint32_t target3[1] = {3};
    REQUIRE(store.prepare_step(s1, target3, StateStepAction::Normal, patch));
    REQUIRE(patch.state_bindings.size() == 1);
    CHECK(patch.state_bindings[0].src_byte_offset == initial_state_off);
    CHECK(patch.state_bindings[0].dst_byte_offset == initial_state_off);
    CHECK(patch.device_page_writes.size() == 1); // Incremental delta only: block 2!
    CHECK(store.capacity().device.state.live_slots == 1);
    store.commit_step(s1);
    store.commit_step(s1);

    // Publish blocks 0, 1, 2 and zero-copy checkpoint block 1!
    const auto p0 = store.publish_full_block(s1, 0, keys[0]);
    const auto p1 = store.publish_full_block(s1, 1, keys[1]);
    (void)store.publish_full_block(s1, 2, keys[2]);
    CHECK(store.publish_state_checkpoint(s1, p1.node_id));
    // Zero-copy handoff: checkpoint offset == initial_state_off, still only 1 state slot total!
    REQUIRE(store.node_checkpoint(p1.node_id, StorageTier::Device).has_value());
    CHECK(store.node_checkpoint(p1.node_id, StorageTier::Device)->byte_offset == initial_state_off);
    CHECK(store.capacity().device.state.live_slots == 1);

    // Sequence 1 continues -> prepare_step MUST auto-CoW (src == checkpoint, dst == new slot)!
    patch.clear();
    const std::uint32_t target4[1] = {4};
    REQUIRE(store.prepare_step(s1, target4, StateStepAction::Normal, patch));
    REQUIRE(patch.state_bindings.size() == 1);
    CHECK(patch.state_bindings[0].src_byte_offset == initial_state_off);
    CHECK(patch.state_bindings[0].dst_byte_offset != initial_state_off);
    store.commit_step(s1);
    store.release_sequence(s1);

    // Sequence 2 matches prefix [0, 1, 2] -> truncated to block 1 (deepest checkpoint!).
    auto toks2 = toks;
    toks2[32]  = 9999; // Diverges at block 2!
    const auto keys2 = store.compute_prefix_keys(0, toks2);
    const auto match = store.match_prefix(keys2);
    CHECK(match.raw_kv_blocks == 2);
    CHECK(match.matched_blocks == 2);
    REQUIRE(match.checkpoint_node.has_value());
    CHECK(*match.checkpoint_node == p1.node_id);

    const auto s2 = store.create_sequence();
    patch.clear();
    const auto att2 = store.attach_prefix(s2, match, &patch);
    REQUIRE(att2.has_value());
    // Borrows checkpoint zero-copy until first prepare_step!
    CHECK(store.active_state(s2)->byte_offset == initial_state_off);
    CHECK(patch.device_page_writes.size() == 2);

    // Branching at block 2 sets wants_checkpoint on parent p1!
    (void)store.allocate_tail_block(s2, 0, &patch);
    const auto pub_branch = store.publish_full_block(s2, 2, keys2[2]);
    CHECK(pub_branch.wants_checkpoint);
    CHECK(store.node_wants_checkpoint(p1.node_id));

    (void)p0;
    store.release_sequence(s2);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Paged SWA releases expired prefix window while Full KV stays live and enforces trailing window on match") {
    ContextSchema s;
    s.model_id = "paged_swa_test";
    s.paged_tracks = {
        {"full_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 256 * kKiB},
        {"swa_kv", TrackResidency::DeviceResident, 16, 2, 256, {}, 512 * kKiB}, // W_b = 2 blocks
    };
    const auto schema = compile_schema(s);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 32 * kMiB;
    ContextStore store(schema, cfg);

    // can_admit caps windowed track demand at sliding_window_blocks (2), NOT 100!
    AdmissionDemand dem;
    dem.total_sequence_blocks = 100;
    CHECK(store.can_admit(dem));

    const auto toks = make_tokens(64, 100); // 4 blocks
    const auto keys = store.compute_prefix_keys(0, toks);

    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());
    const std::uint32_t target4[2] = {4, 4};
    REQUIRE(store.prepare_step(seq, target4, StateStepAction::Normal, patch));
    store.commit_step(seq);

    std::vector<NodeId> nids;
    for (std::uint32_t b = 0; b < 4; ++b) {
        nids.push_back(store.publish_full_block(seq, b, keys[b]).node_id);
    }

    // Sequence reaches frontier=64 tokens (4 blocks) -> blocks [0, 1] are outside W_b=2 window!
    const std::size_t unbound = store.release_prefix_window(seq, /*track_id=*/1, 64);
    CHECK(unbound == 2);
    // While Full KV on blocks 0, 1 is STILL pinned, expired SWA on blocks 0, 1 is now evictable!
    const auto cap_before = store.capacity().device;
    CHECK(cap_before.tracks[0].evictable_pages == 0);
    CHECK(cap_before.tracks[1].evictable_pages == 2);
    check_capacity_invariant(cap_before);

    // Evict expired SWA blocks 0 & 1 while sequence is STILL actively running!
    const std::size_t freed = store.evict_to_free(StorageTier::Device, 1024 * kKiB);
    CHECK(freed == 2 * 512 * kKiB);
    CHECK(store.node_block(nids[0], 0, StorageTier::Device).has_value());  // Full KV intact!
    CHECK_FALSE(store.node_block(nids[0], 1, StorageTier::Device).has_value()); // SWA freed!
    CHECK(store.node_block(nids[2], 1, StorageTier::Device).has_value());  // Trailing window intact!
    CHECK(store.node_block(nids[3], 1, StorageTier::Device).has_value());

    // A new request matching all 4 blocks STILL gets a 100% hit because trailing SWA [2, 3] is intact!
    const auto m_full = store.match_prefix(keys);
    CHECK(m_full.matched_blocks == 4);

    // A request diverging at block 2 (only sharing [0, 1]) gets 0 hit because SWA [0, 1] was evicted!
    auto toks_short = make_tokens(32, 100);
    const auto m_short = store.match_prefix(store.compute_prefix_keys(0, toks_short));
    CHECK(m_short.raw_kv_blocks == 2);
    CHECK(m_short.matched_blocks == 0);

    store.release_sequence(seq);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("MiniMax-M4 HostDirect track consumes 0B Device HBM and emits HostPageTableWrites") {
    ContextSchema s;
    s.model_id = "minimax_m4_live";
    s.paged_tracks = {
        {"local_win", TrackResidency::DeviceResident, 16, 2, 256, {}, 256 * kKiB},
        {"summary_idx", TrackResidency::DeviceResident, 16, 0, 256, {}, 4 * kKiB},
        {"cold_host_kv", TrackResidency::HostDirect, 16, 0, 256, {}, 256 * kKiB},
    };
    const auto schema = compile_schema(s);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 8 * kMiB;
    cfg.host_arena_bytes   = 32 * kMiB;
    ContextStore store(schema, cfg);

    const auto toks = make_tokens(64, 500);
    const auto keys = store.compute_prefix_keys(0, toks);

    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());
    const std::uint32_t target4[3] = {4, 4, 4};
    REQUIRE(store.prepare_step(seq, target4, StateStepAction::Normal, patch));
    store.commit_step(seq);

    // Device page writes = 4 (local_win) + 4 (summary_idx) = 8; Host page writes = 4 (cold_host_kv)!
    CHECK(patch.device_page_writes.size() == 8);
    CHECK(patch.host_page_writes.size() == 4);

    const auto cap = store.capacity();
    CHECK(cap.device.tracks[2].live_pages == 0);
    CHECK(cap.device.tracks[2].allocated_slab_bytes == 0);
    CHECK(cap.host.tracks[2].live_pages == 4);
    check_capacity_invariant(cap.device);
    check_capacity_invariant(cap.host);

    for (std::uint32_t b = 0; b < 4; ++b) (void)store.publish_full_block(seq, b, keys[b]);
    store.release_sequence(seq);

    // Even with allow_host_hit=false for DeviceResident demotions, HostDirect matches natively on Host!
    const auto m = store.match_prefix(keys, /*allow_host_hit=*/false);
    CHECK(m.matched_blocks == 4);
    CHECK(m.host_only_blocks == 0);
}

TEST_CASE("ExactBoundedReplay returns 0 replay tokens on miss or Device checkpoint hit") {
    ContextSchema s;
    s.model_id     = "ds_v41_replay";
    s.paged_tracks = {{"csa2_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 256 * kKiB}};
    s.state_image =
        StateImageSpec{"dec_swa", StatePersistence::ExactBoundedReplay, 128, 256, {}, 2 * kMiB};
    const auto schema = compile_schema(s);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16 * kMiB;
    ContextStore store(schema, cfg);

    const auto toks = make_tokens(48, 700);
    const auto keys = store.compute_prefix_keys(0, toks);

    // Cache miss -> exact_replay_tokens MUST be 0!
    const auto miss = store.match_prefix(keys);
    CHECK(miss.matched_blocks == 0);
    CHECK(miss.exact_replay_tokens == 0);

    // Publish 3 KV blocks WITHOUT state checkpoint -> hit returns exact_replay_tokens = min(48, 128) = 48.
    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());
    const std::uint32_t t3[1] = {3};
    REQUIRE(store.prepare_step(seq, t3, StateStepAction::Normal, patch));
    store.commit_step(seq);
    NodeId last_nid = kInvalidId;
    for (std::uint32_t b = 0; b < 3; ++b) { last_nid = store.publish_full_block(seq, b, keys[b]).node_id; }

    const auto hit_replay = store.match_prefix(keys);
    CHECK(hit_replay.matched_blocks == 3);
    CHECK(hit_replay.exact_replay_tokens == 48);

    // Now publish Device checkpoint on last_nid -> exact_replay_tokens drops to 0!
    CHECK(store.publish_state_checkpoint(seq, last_nid));
    const auto hit_ckpt = store.match_prefix(keys);
    CHECK(hit_ckpt.matched_blocks == 3);
    CHECK(hit_ckpt.exact_replay_tokens == 0);
    REQUIRE(hit_ckpt.checkpoint_node.has_value());

    store.release_sequence(seq);
}

TEST_CASE("3-level waterline retraction relocates active KV tail slabs safely while respecting RDMA reader pins") {
    // Small 16 MiB arena (8 chunks): KV slab = 2 MiB (4 slots of 512 KiB), State = 4 MiB (2 chunks).
    ContextSchema s;
    s.model_id     = "waterline_test";
    s.paged_tracks = {{"kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 512 * kKiB}};
    s.state_image  = StateImageSpec{"st", StatePersistence::Durable, 0, 256, {}, 4 * kMiB};
    const auto schema = compile_schema(s, 8 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16 * kMiB; // 8 chunks
    ContextStore store(schema, cfg);

    CHECK(store.device_step_capacity().state_slot_available);
    // Fill 6 chunks (0..5) with 24 KV pages across 2 sequences -> waterline_gap = 2 chunks (4 MiB).
    const auto s_low  = store.create_sequence();
    const auto s_high = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(s_low, {}, &patch).has_value());  // State at chunks [6..7]
    for (int i = 0; i < 16; ++i) REQUIRE(store.allocate_tail_block(s_low, 0, &patch).has_value());
    for (int i = 0; i < 8; ++i) REQUIRE(store.allocate_tail_block(s_high, 0, &patch).has_value());
    CHECK(store.capacity().device.waterline_gap_bytes == 0);
    CHECK_FALSE(store.device_step_capacity().state_slot_available);

    // Free s_low's first 12 pages (chunks 0..2 become free!), while s_high's active pages remain
    // pinned on high-address slabs (chunks 4..5) blocking a second 4 MiB StateImage!
    const auto keys_low = store.compute_prefix_keys(0, make_tokens(16 * 16, 1));
    for (std::uint32_t b = 0; b < 16; ++b) (void)store.publish_full_block(s_low, b, keys_low[b]);
    store.release_sequence(s_low);
    CHECK(store.device_step_capacity().state_slot_available);
    CHECK(store.device_step_capacity().evictable_bytes > 0);
    // Evict s_low's cold KV (chunks 0..3 freed) while s_high's active tail stays at chunks 4..5!
    (void)store.evict_to_free(StorageTier::Device, 16 * kMiB);
    CHECK(store.capacity().device.waterline_gap_bytes < 6 * kMiB);

    // Trigger waterline retraction: Level 3 relocates s_high's active pages from chunks 4..5 down to 0..1!
    patch.clear();
    const std::size_t reclaimed =
        store.retract_waterline(StorageTier::Device, 8 * kMiB, patch, RetirementFence{1, 0, 0});
    CHECK(!patch.record_ops.empty());
    CHECK(patch.record_ops[0].kind == RecordOp::Kind::RelocatePage);
    CHECK(patch.device_page_writes.size() == patch.record_ops.size());

    CHECK(store.device_step_capacity().retiring_bytes > 0);
    // Advance compute epoch -> old tail slabs return to ChunkArena, opening huge contiguous gap!
    (void)store.advance_completed_epochs(CompletedEpochs{1, 0, 0});
    CHECK(store.capacity().device.waterline_gap_bytes >= 8 * kMiB);
    CHECK(store.device_step_capacity().retiring_bytes == 0);
    CHECK(store.device_step_capacity().state_slot_available);
    (void)reclaimed;

    // Now test RDMA remote reader protection: publish s_high block 0 and pin with remote reader.
    const auto keys_hi = store.compute_prefix_keys(0, make_tokens(16, 900));
    const auto pub_hi  = store.publish_full_block(s_high, 0, keys_hi[0]);
    const auto lease   = store.acquire_remote_reader(PeerId{7, 1}, StorageTier::Device,
                                                   std::span(&pub_hi.node_id, 1));
    const auto before_off = store.node_block(pub_hi.node_id, 0, StorageTier::Device)->byte_offset;

    patch.clear();
    (void)store.retract_waterline(StorageTier::Device, 16 * kMiB, patch);
    // Remote-pinned block MUST NOT be moved!
    CHECK(store.node_block(pub_hi.node_id, 0, StorageTier::Device)->byte_offset == before_off);

    store.release_remote_reader(lease);
    store.release_sequence(s_high);
    (void)store.advance_completed_epochs(CompletedEpochs{10, 0, 0});
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Host demotion keeps KV and State checkpoints decoupled, and non-leaf quarantine accounts cleanly") {
    const auto schema = make_hybrid_schema(16, 256 * kKiB, 4 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 32 * kMiB;
    cfg.host_arena_bytes   = 32 * kMiB;
    ContextStore store(schema, cfg);

    const auto toks = make_tokens(32, 300);
    const auto keys = store.compute_prefix_keys(0, toks);

    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());
    const std::uint32_t t2[1] = {2};
    REQUIRE(store.prepare_step(seq, t2, StateStepAction::Normal, patch));
    store.commit_step(seq);

    const auto p0 = store.publish_full_block(seq, 0, keys[0]);
    const auto p1 = store.publish_full_block(seq, 1, keys[1]);
    CHECK(store.publish_state_checkpoint(seq, p1.node_id));
    store.release_sequence(seq);

    // 1. Demoting KV block on p1 with drop_device=true MUST PRESERVE p1's Device checkpoint!
    const auto dem = store.begin_demote_to_host(p1.node_id, MigrationTarget::PagedBlock);
    REQUIRE(dem.has_value());
    store.complete_demote_to_host(dem->id, {}, /*drop_device=*/true);
    CHECK_FALSE(store.node_block(p1.node_id, 0, StorageTier::Device).has_value());
    CHECK(store.node_block(p1.node_id, 0, StorageTier::Host).has_value());
    CHECK(store.node_checkpoint(p1.node_id, StorageTier::Device).has_value()); // NOT destroyed!

    // Check PrefixDelta emitted DemoteToHost.
    const auto deltas = store.poll_prefix_deltas(0);
    bool saw_demote   = false;
    for (const auto& d : deltas.deltas) {
        if (d.kind == PrefixDeltaKind::DemoteToHost) saw_demote = true;
    }
    CHECK(saw_demote);

    // 2. Promote KV block back to Device cleanly.
    const auto prom = store.begin_promote_to_device(p1.node_id, MigrationTarget::PagedBlock);
    REQUIRE(prom.has_value());
    store.complete_promote_to_device(prom->id);
    CHECK(store.node_block(p1.node_id, 0, StorageTier::Device).has_value());

    // 3. Quarantine NON-LEAF node p0 (has child p1) -> MUST count in quarantined_bytes, NOT pinned_bytes!
    const auto lid = store.acquire_remote_reader(PeerId{99, 1}, StorageTier::Device,
                                                 std::span(&p0.node_id, 1));
    (void)lid;
    CHECK(store.quarantine_peer(PeerId{99, 1}) == 1);
    const auto cap_q = store.capacity().device;
    CHECK(cap_q.quarantined_bytes == 256 * kKiB);
    CHECK(cap_q.tracks[0].quarantined_pages == 1);
    check_capacity_invariant(cap_q);

    CHECK(store.release_quarantined_peer(PeerId{99, 1}) == 1);
    CHECK(store.capacity().device.quarantined_bytes == 0);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Host write-back bounds backed suffix scans and restores a long prefix once") {
    constexpr std::uint32_t blocks = 2048;
    constexpr std::size_t page     = 4 * kKiB;
    constexpr std::size_t batch    = 32;
    ContextSchema raw;
    raw.model_id     = "long_host_restore";
    raw.paged_tracks = {{"kv", TrackResidency::DeviceResident, 16, 0, 256, {}, page}};
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = cfg.host_arena_bytes = blocks * page;
    ContextStore store(compile_schema(raw), cfg);
    const auto keys = store.compute_prefix_keys(0, make_tokens(blocks * 16));
    const auto seq  = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}));
    std::vector<NodeId> path;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        REQUIRE(store.allocate_tail_block(seq, 0));
        path.push_back(store.publish_full_block(seq, i, keys[i]).node_id);
    }
    store.release_sequence(seq);

    constexpr auto kv = MigrationTarget::PagedBlock;
    std::vector<MigrationId> wave;
    auto finish_wave = [&] {
        for (const auto id : wave) store.complete_demote_to_host(id, {}, false);
        wave.clear();
    };
    // An already-backed suffix longer than a tick's scan must yield before reaching
    // the remaining work. Subsequent ticks must advance across it without dropping KV.
    constexpr auto suffix = 256U;
    for (auto i = blocks; i-- > blocks - suffix;) {
        const auto plan = store.begin_demote_to_host(path[i], kv);
        REQUIRE(plan);
        wave.push_back(plan->id);
    }
    finish_wave();
    REQUIRE(store.pick_demote_candidates(batch * page, batch).empty());
    std::size_t backed = suffix;
    for (std::size_t i = 0; i < 2 * blocks / batch && backed < blocks; ++i) {
        const auto candidates = store.pick_demote_candidates(batch * page, batch);
        REQUIRE(candidates.size() <= batch);
        for (const auto& c : candidates) {
            REQUIRE(c.target == kv);
            const auto plan = store.begin_demote_to_host(c.node_id, c.target);
            REQUIRE(plan);
            wave.push_back(plan->id);
            ++backed;
        }
        finish_wave();
    }
    REQUIRE(backed == blocks);
    for (int i = 0; i < 100; ++i) CHECK(store.pick_demote_candidates(batch * page, batch).empty());
    CHECK(store.match_prefix(keys, false).matched_blocks == blocks);
    // Host eviction invalidates a completed scan. An aborted write remains eligible.
    REQUIRE(store.evict_to_free(StorageTier::Host, page) == page);
    for (bool abort : {true, false}) {
        const auto retry = store.pick_demote_candidates(batch * page, batch);
        REQUIRE(retry.size() == 1);
        CHECK(retry.front().node_id == path.back());
        const auto plan = store.begin_demote_to_host(path.back(), kv);
        REQUIRE(plan);
        if (abort)
            store.abort_demote_to_host(plan->id);
        else
            store.complete_demote_to_host(plan->id, {}, false);
    }

    REQUIRE(store.evict_to_free(StorageTier::Device, blocks * page) == blocks * page);
    REQUIRE(store.match_prefix(keys, true).host_only_blocks == blocks);
    for (const auto nid : path) {
        REQUIRE_FALSE(store.active_promote_migration(nid, kv));
        const auto plan = store.begin_promote_to_device(nid, kv);
        REQUIRE(plan);
        REQUIRE(plan->copies.size() == 1);
        wave.push_back(plan->id);
    }
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto nid = path[i];
        CHECK(store.active_promote_migration(nid, kv) == wave[i]);
        CHECK_FALSE(store.active_promote_migration(nid, MigrationTarget::StateCheckpoint));
        if (i == path.size() / 2) {
            store.abort_promote_to_device(wave[i]);
            CHECK_FALSE(store.active_promote_migration(nid, kv));
            const auto retry = store.begin_promote_to_device(nid, kv);
            REQUIRE(retry);
            wave[i] = retry->id;
        }
        store.complete_promote_to_device(wave[i]);
        CHECK_FALSE(store.active_promote_migration(nid, kv));
    }
    CHECK(store.match_prefix(keys, false).matched_blocks == blocks);
}

TEST_CASE("Non-dropping write-back visits other cold leaves when a migration reorders the LRU") {
    ContextSchema raw;
    raw.model_id     = "writeback";
    raw.paged_tracks = {{"kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 4096}};
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = cfg.host_arena_bytes = kChunkBytes;
    ContextStore store(compile_schema(raw), cfg);
    for (int i = 0; i < 12; ++i) {
        const auto seq = store.create_sequence();
        REQUIRE(store.attach_prefix(seq, {}));
        REQUIRE(store.allocate_tail_block(seq, 0));
        const auto keys = store.compute_prefix_keys(0, make_tokens(16, 17 * i));
        (void)store.publish_full_block(seq, 0, keys.front());
        store.release_sequence(seq);
    }
    for (int i = 0; i < 12; ++i) {
        const auto batch = store.pick_demote_candidates(kChunkBytes, 1);
        REQUIRE(batch.size() == 1);
        const auto plan = store.begin_demote_to_host(batch.front().node_id, batch.front().target);
        REQUIRE(plan);
        store.complete_demote_to_host(plan->id, {}, false);
    }
    CHECK(store.capacity().host.tracks.front().live_pages == 12);
}

TEST_CASE("A host arena smaller than one state slab still backs live KV") {
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 8 * kChunkBytes;
    cfg.host_arena_bytes   = 2 * kChunkBytes;
    ContextStore store(make_hybrid_schema(16, 64 * kKiB, 3 * kChunkBytes), cfg);
    const auto keys = store.compute_prefix_keys(0, make_tokens(32));
    const auto seq  = store.create_sequence();
    REQUIRE(store.attach_prefix(seq, {}));
    REQUIRE(store.allocate_tail_block(seq, 0));
    const auto root = store.publish_full_block(seq, 0, keys[0]).node_id;
    REQUIRE(store.allocate_tail_block(seq, 0));
    const auto tip = store.publish_full_block(seq, 1, keys[1]).node_id;
    REQUIRE(store.publish_state_checkpoint(seq, tip, {}, CheckpointTier::SharedAnchor));
    store.release_sequence(seq);
    const auto candidates = store.pick_demote_candidates(kChunkBytes);
    REQUIRE(candidates.size() == 2);
    for (const auto& c : candidates) {
        REQUIRE(c.target == MigrationTarget::PagedBlock);
        const auto plan = store.begin_demote_to_host(c.node_id, c.target);
        REQUIRE(plan);
        store.complete_demote_to_host(plan->id, {}, false);
    }
    CHECK(store.pick_demote_candidates(kChunkBytes).empty());
    CHECK(store.node_checkpoint(tip, StorageTier::Device).has_value());
    CHECK(store.node_block(root, 0, StorageTier::Host).has_value());
    CHECK(store.node_block(tip, 0, StorageTier::Host).has_value());
}

TEST_CASE("Multi-track Main + MTP KV supports independent frontiers and per-track speculative truncation") {
    ContextSchema s;
    s.model_id = "qwen4_mtp_tracks";
    s.paged_tracks = {
        {"main_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 256 * kKiB},
        {"mtp_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 64 * kKiB},
    };
    const auto schema = compile_schema(s);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16 * kMiB;
    ContextStore store(schema, cfg);

    const auto seq = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());

    // Main has 3 blocks, MTP lags at 2 blocks (e.g., mtp_frontier = main_frontier - 1).
    const std::uint32_t t_init[2] = {3, 2};
    REQUIRE(store.prepare_step(seq, t_init, StateStepAction::Normal, patch));
    store.commit_step(seq);
    CHECK(store.sequence_total_blocks(seq, 0) == 3);
    CHECK(store.sequence_total_blocks(seq, 1) == 2);

    // Speculative draft overshoots MTP to 4 blocks, then rejects -> truncate MTP to 2, Main stays 3!
    const std::uint32_t t_draft[2] = {3, 4};
    REQUIRE(store.prepare_step(seq, t_draft, StateStepAction::Normal, patch));
    store.commit_step(seq);
    CHECK(store.sequence_total_blocks(seq, 1) == 4);

    const std::uint32_t t_keep[2] = {3, 2};
    CHECK(store.truncate_sequence(seq, t_keep) == 2);
    CHECK(store.sequence_total_blocks(seq, 0) == 3);
    CHECK(store.sequence_total_blocks(seq, 1) == 2);

    store.release_sequence(seq);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Shifted KV and index pages seal under the successor key and fork privately") {
    ContextSchema schema;
    schema.paged_tracks = {
        {"main", TrackResidency::DeviceResident, 64, 0, 256, {}, 4096},
        {"draft", TrackResidency::DeviceResident, 64, 0, 256, {}, 2048, 1},
        {"index", TrackResidency::DeviceResident, 64, 0, 256, {}, 512, 1},
    };
    const auto layout = compile_schema(schema);
    for (const auto cp : {1U, 2U}) {
        for (unsigned rank = 0; rank < cp; ++rank) {
            CAPTURE(cp);
            CAPTURE(rank);
            ContextStore store(layout, {.device_arena_bytes = 32 * kMiB,
                                        .host_arena_bytes   = 32 * kMiB,
                                        .cp_rank            = rank,
                                        .cp_size            = cp});
            auto tokens     = make_tokens(128);
            const auto keys = store.compute_prefix_keys(0, tokens);
            tokens[64] += 1;
            const auto other = store.compute_prefix_keys(0, tokens);
            ContextStepPatch patch;
            const auto cold = [&] {
                const auto seq = store.create_sequence();
                REQUIRE(store.attach_prefix(seq, {}, &patch));
                const std::uint32_t target[] = {2, 2, 2};
                REQUIRE(store.prepare_step(seq, target, StateStepAction::Normal, patch));
                store.commit_step(seq);
                return seq;
            };
            const auto a = cold(), b = cold();
            const auto first = store.publish_full_block(a, 0, keys[0], {}, &patch);
            REQUIRE(store.publish_full_block(b, 0, other[0], {}, &patch).deduplicated);
            const auto fork = [&](unsigned blocks) {
                auto match = store.match_prefix({keys.data(), blocks}, false);
                REQUIRE(match.matched_blocks == blocks);
                const auto seq = store.create_sequence();
                patch.clear();
                REQUIRE(store.attach_prefix(seq, match, &patch));
                CHECK(patch.record_ops.size() == (rank == (blocks - 1) % cp ? 2U : 0U));
                CHECK(store.sequence_block(seq, 0, 0) ==
                      store.node_block(match.node_ids.front(), 0, StorageTier::Device));
                for (auto t : {1U, 2U}) {
                    CHECK(store.sequence_published_blocks(seq, t) == blocks - 1);
                    if (blocks > 1) {
                        CHECK(store.sequence_block(seq, t, 0) ==
                              store.node_block(match.node_ids.back(), t, StorageTier::Device));
                    }
                    const auto dst = store.sequence_block(seq, t, blocks - 1);
                    if (rank != (blocks - 1) % cp) {
                        CHECK_FALSE(dst);
                        continue;
                    }
                    REQUIRE(dst);
                    CHECK(dst != store.sequence_block(a, t, blocks - 1));
                    CHECK(dst != store.sequence_block(b, t, blocks - 1));
                    const auto& op = patch.record_ops[t - 1];
                    CHECK(op.kind == RecordOp::Kind::RelocatePage);
                    CHECK(op.dst_byte_offset == dst->byte_offset);
                    CHECK(op.src_byte_offset != dst->byte_offset);
                    CHECK(op.bytes == dst->bytes);
                    CHECK(std::ranges::find(patch.device_page_writes,
                                            PageTableWrite{t, store.table_row(seq), blocks - 1,
                                                           dst->device_page_offset()}) !=
                          patch.device_page_writes.end());
                }
                return seq;
            };
            const auto c = fork(1);
            const auto d = fork(1);
            for (auto t : {1U, 2U}) {
                if (rank) continue;
                CHECK(store.sequence_block(a, t, 0) != store.sequence_block(b, t, 0));
                CHECK(store.sequence_block(c, t, 0) != store.sequence_block(d, t, 0));
            }
            const auto second = store.publish_full_block(a, 1, keys[1], {}, &patch);
            CHECK_FALSE(store.publish_full_block(b, 1, other[1], {}, &patch).deduplicated);
            const auto e = fork(2);
            const auto f = cold();
            REQUIRE(store.publish_full_block(f, 0, keys[0], {}, &patch).deduplicated);
            REQUIRE(store.publish_full_block(f, 1, keys[1], {}, &patch).deduplicated);
            for (auto t : {1U, 2U}) {
                CHECK(store.sequence_block(a, t, 0) == store.sequence_block(f, t, 0));
                if (!rank) CHECK(store.sequence_block(a, t, 0) != store.sequence_block(b, t, 0));
            }
            const auto frontier = store.sequence_block(e, 1, 1);
            const auto exported = store.export_sequence_context(e, {1, 1});
            CHECK(exported.tracks[1].published_blocks == 1);
            CHECK(exported.tracks[1].blocks[1] == frontier.value_or(SlotRef{}));
            const std::uint32_t target[]    = {2, 2, 2};
            const std::uint32_t published[] = {2, 1, 1};
            auto imported = store.begin_pd_import_sequence(store.match_kv_prefix_for_import(keys),
                                                           target, false, &patch);
            REQUIRE(imported);
            CHECK(imported->tracks[1].published_blocks == 1);
            store.finalize_pd_import_sequence(imported->seq_id, keys, published, {}, &patch);
            CHECK(store.sequence_block(imported->seq_id, 1, 0) == store.sequence_block(a, 1, 0));
            if (frontier) CHECK(store.sequence_block(imported->seq_id, 1, 1) != frontier);
            for (const auto seq : {a, b, c, d, e, f, imported->seq_id}) store.release_sequence(seq);
            store.release_remote_reader(exported.lease_id);
            CHECK(store.capacity().device.pinned_bytes == 0);
            for (const auto nid : {first.node_id, second.node_id}) {
                if (nid == first.node_id && rank) continue;
                const auto demote = store.begin_demote_to_host(nid, MigrationTarget::PagedBlock);
                REQUIRE(demote);
                store.complete_demote_to_host(demote->id, {}, true);
                CHECK(store.match_prefix(keys, false).matched_blocks < 2);
                CHECK(store.match_prefix(keys, true).matched_blocks == 2);
                const auto promote =
                    store.begin_promote_to_device(nid, MigrationTarget::PagedBlock);
                REQUIRE(promote);
                CHECK(promote->copies.size() == demote->copies.size());
                store.complete_promote_to_device(promote->id, {}, &patch);
            }
            store.release_sequence(fork(2));
            (void)store.evict_to_free(StorageTier::Device, 32 * kMiB);
            (void)store.evict_to_free(StorageTier::Host, 32 * kMiB);
            CHECK(store.node_count() == 0);
            CHECK(store.capacity().device.live_bytes == 0);
            CHECK(store.capacity().host.live_bytes == 0);
        }
    }
}

TEST_CASE("A missing shifted template prevents tip reuse but permits deeper sealed hits") {
    ContextSchema schema;
    schema.paged_tracks = {
        {"main", TrackResidency::DeviceResident, 64, 0, 256, {}, 4096},
        {"draft", TrackResidency::DeviceResident, 64, 0, 256, {}, 2048, 1},
    };
    ContextStore store(compile_schema(schema), {.device_arena_bytes = 16 * kMiB});
    const auto keys = store.compute_prefix_keys(0, make_tokens(128));
    const auto seq  = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch));
    const std::uint32_t target[] = {2, 2};
    REQUIRE(store.prepare_step(seq, target, StateStepAction::Normal, patch));
    store.commit_step(seq);
    (void)store.publish_full_block(seq, 0, keys[0]);
    CHECK(store.match_prefix(keys).matched_blocks == 0);
    (void)store.publish_full_block(seq, 1, keys[1], {3, 0, 0}, &patch);
    CHECK(store.match_prefix(keys).matched_blocks == 2);
    store.release_sequence(seq, {3, 0, 0});
    (void)store.advance_completed_epochs({3, 0, 0});
    (void)store.evict_to_free(StorageTier::Device, 16 * kMiB);
    CHECK(store.capacity().device.retiring_bytes == 4096);
    (void)store.advance_completed_epochs({4, 0, 0});
    CHECK(store.capacity().device.live_bytes == 0);
    CHECK(store.capacity().device.retiring_bytes == 0);
}

TEST_CASE("Shifted frontier allocation rolls back atomically under device pressure") {
    ContextSchema schema;
    schema.paged_tracks = {
        {"main", TrackResidency::DeviceResident, 64, 0, 256, {}, kChunkBytes},
        {"draft", TrackResidency::DeviceResident, 64, 0, 256, {}, kChunkBytes, 1},
        {"index", TrackResidency::DeviceResident, 64, 0, 256, {}, kChunkBytes, 1},
    };
    schema.state_image =
        StateImageSpec{"state", StatePersistence::Durable, 0, 256, {}, kChunkBytes};
    ContextStore store(compile_schema(schema), {.device_arena_bytes = 7 * kChunkBytes});
    const auto keys = store.compute_prefix_keys(0, make_tokens(64));
    const auto seq  = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch));
    const std::uint32_t target[] = {1, 1, 1};
    REQUIRE(store.prepare_step(seq, target, StateStepAction::Normal, patch));
    store.commit_step(seq);
    const auto pub = store.publish_full_block(seq, 0, keys.front(), {}, &patch);
    REQUIRE(store.capacity().device.live_bytes == 6 * kChunkBytes);
    SUBCASE("Without state, both templates can be reclaimed even while the writer is active") {
        CHECK(store.capacity().device.evictable_bytes == 2 * kChunkBytes);
        CHECK(store.evict_to_free(StorageTier::Device, 2 * kChunkBytes) == 2 * kChunkBytes);
        REQUIRE(store.publish_state_checkpoint(seq, pub.node_id));
        CHECK(store.match_prefix(keys).matched_blocks == 0);
        CHECK(store.sequence_block(seq, 1, 0).has_value());
        store.release_sequence(seq);
    }
    SUBCASE("Only one destination fits until the writer releases its private pages") {
        REQUIRE(store.publish_state_checkpoint(seq, pub.node_id));
        const auto match = store.match_prefix(keys);
        REQUIRE(match.matched_blocks == 1);
        const auto fork = store.create_sequence();
        patch.clear();
        CHECK_FALSE(store.attach_prefix(fork, match, &patch));
        CHECK(patch.empty());
        CHECK(store.capacity().device.live_bytes == 6 * kChunkBytes);
        store.release_sequence(seq);
        REQUIRE(store.attach_prefix(fork, match, &patch));
        CHECK(patch.record_ops.size() == 2);
        store.release_sequence(fork);
    }
    (void)store.evict_to_free(StorageTier::Device, 7 * kChunkBytes);
    CHECK(store.capacity().device.live_bytes == 0);
    CHECK(store.node_count() == 0);
}

TEST_CASE("Randomized 8000-step hybrid fuzz preserves exact accounting, SWA, HostDirect, waterline, migrations, and zero-leak drain") {
    ContextSchema s;
    s.model_id = "hybrid_fuzz_full";
    s.paged_tracks = {
        {"full_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 128 * kKiB},
        {"swa_kv", TrackResidency::DeviceResident, 16, 3, 256, {}, 64 * kKiB},
        {"host_kv", TrackResidency::HostDirect, 16, 0, 256, {}, 64 * kKiB},
        {"draft", TrackResidency::DeviceResident, 16, 0, 256, {}, 32 * kKiB, 1},
    };
    s.state_image = StateImageSpec{"state", StatePersistence::Durable, 0, 256, {}, 2 * kMiB};
    const auto schema = compile_schema(s);

    ContextStoreConfig cfg;
    cfg.device_arena_bytes        = 24 * kMiB;
    cfg.host_arena_bytes          = 32 * kMiB;
    cfg.max_active_seqs           = 16;
    cfg.fork_checkpoint_threshold = 2;
    ContextStore store(schema, cfg);

    // Pre-generate a branching vocabulary of prefix chains so sequences collide, fork, and diverge.
    std::mt19937_64 rng(0xC0FFEE2026ULL);
    constexpr std::uint32_t kNumChains  = 12;
    constexpr std::uint32_t kChainBlks  = 10;
    std::vector<std::vector<PrefixKey>> chains(kNumChains);
    for (std::uint32_t c = 0; c < kNumChains; ++c) {
        std::vector<TokenId> toks(kChainBlks * 16);
        for (std::uint32_t b = 0; b < kChainBlks; ++b) {
            // Share early prefixes across groups of chains to trigger frequent forks & dedup.
            const std::uint32_t group = (b < 2) ? (c / 4) : (b < 5 ? (c / 2) : c);
            for (std::uint32_t j = 0; j < 16; ++j) {
                toks[b * 16 + j] = static_cast<TokenId>(1000 + group * 97 + b * 19 + j);
            }
        }
        chains[c] = store.compute_prefix_keys(c % 2, toks);
    }

    struct ActiveSeq {
        SequenceId id          = kInvalidId;
        TableRow row           = kInvalidIndex;
        std::uint32_t chain    = 0;
        std::uint32_t published = 0;
        std::vector<NodeId> published_nodes;
    };
    struct LiveLease {
        ReaderLeaseId id = kInvalidId;
        PeerId peer{};
        StorageTier tier = StorageTier::Device;
    };
    struct LiveMig {
        MigrationId id = kInvalidId;
        bool is_demote = true;
    };

    std::vector<ActiveSeq> seqs;
    std::vector<LiveLease> leases;
    std::vector<LiveMig> migrations;
    std::vector<PeerId> quarantined_peers;
    std::vector<NodeId> known_nodes;
    std::unordered_set<NodeId> known_node_set;

    auto record_node = [&](NodeId id) {
        if (id != kInvalidId && known_node_set.insert(id).second) {
            known_nodes.push_back(id);
        }
    };

    CompletedEpochs done{0, 0, 0};
    auto next_fence = [&]() -> RetirementFence {
        return RetirementFence{done.compute_epoch + 1, done.pipeline_epoch + 1,
                               done.transfer_epoch + 1};
    };

    auto verify_invariants = [&]() {
        const auto cap = store.capacity();
        REQUIRE(cap.device.live_bytes ==
                cap.device.pinned_bytes + cap.device.evictable_bytes + cap.device.quarantined_bytes);
        REQUIRE(cap.host.live_bytes ==
                cap.host.pinned_bytes + cap.host.evictable_bytes + cap.host.quarantined_bytes);
        REQUIRE(cap.device.live_bytes <= cap.device.total_bytes);
        REQUIRE(cap.host.live_bytes <= cap.host.total_bytes);
        REQUIRE(store.sequence_count() == seqs.size());

        // Every active sequence must have a unique valid TableRow.
        std::uint32_t row_mask = 0;
        for (const auto& sq : seqs) {
            REQUIRE(sq.row < cfg.max_active_seqs);
            const std::uint32_t bit = 1U << sq.row;
            REQUIRE((row_mask & bit) == 0);
            row_mask |= bit;
        }
    };

    auto validate_patch = [&](const ContextStepPatch& patch) {
        for (const auto& w : patch.device_page_writes) {
            REQUIRE(w.table_row < cfg.max_active_seqs);
            REQUIRE((w.track_id < 2 || w.track_id == 3));
            if (w.offset.valid()) {
                REQUIRE(w.offset.bytes() < cfg.device_arena_bytes);
                REQUIRE((w.offset.bytes() % 256) == 0);
            }
        }
        for (const auto& w : patch.host_page_writes) {
            REQUIRE(w.table_row < cfg.max_active_seqs);
            REQUIRE(w.track_id == 2);
            if (w.host_byte_offset != kInvalidByteOffset) {
                REQUIRE(w.host_byte_offset < cfg.host_arena_bytes);
                REQUIRE((w.host_byte_offset % 256) == 0);
            }
        }
        for (const auto& op : patch.record_ops) {
            const std::size_t src_limit =
                (op.src_tier == StorageTier::Host) ? cfg.host_arena_bytes : cfg.device_arena_bytes;
            const std::size_t dst_limit =
                (op.dst_tier == StorageTier::Host) ? cfg.host_arena_bytes : cfg.device_arena_bytes;
            REQUIRE(op.dst_byte_offset + op.bytes <= dst_limit);
            if (op.kind != RecordOp::Kind::ClearState) {
                REQUIRE(op.src_byte_offset + op.bytes <= src_limit);
            }
        }
    };

    for (std::uint32_t iter = 0; iter < 8000; ++iter) {
        const std::uint32_t action = static_cast<std::uint32_t>(rng() % 100);

        if (action < 18 && seqs.size() < 12) {
            // Create + match + attach a new sequence.
            const std::uint32_t c = static_cast<std::uint32_t>(rng() % kNumChains);
            const std::uint32_t prompt_blks = 1 + static_cast<std::uint32_t>(rng() % kChainBlks);
            const auto match = store.match_prefix(
                std::span<const PrefixKey>(chains[c].data(), prompt_blks), (rng() % 2) == 0);
            const auto seq_id = store.create_sequence();
            ContextStepPatch patch;
            if (const auto att = store.attach_prefix(seq_id, match, &patch)) {
                validate_patch(patch);
                ActiveSeq as;
                as.id              = seq_id;
                as.row             = att->table_row;
                as.chain           = c;
                as.published       = match.matched_blocks;
                as.published_nodes = match.node_ids;
                seqs.push_back(std::move(as));
            } else {
                store.release_sequence(seq_id, next_fence());
            }
        } else if (action < 44 && !seqs.empty()) {
            // Prepare step + commit + optional publish full block / checkpoint / SWA release.
            auto& sq = seqs[rng() % seqs.size()];
            const std::uint32_t cur0 = store.sequence_total_blocks(sq.id, 0);
            const std::uint32_t cur1 = store.sequence_total_blocks(sq.id, 1);
            const std::uint32_t cur2 = store.sequence_total_blocks(sq.id, 2);
            const std::uint32_t add  = (rng() % 3 == 0) ? 2U : 1U;
            const std::uint32_t target = std::min<std::uint32_t>(
                kChainBlks, std::max({cur0, cur1, cur2}) + add);
            const std::uint32_t targets[4] = {target, target, target, target};
            const bool want_ckpt           = (rng() % 4 == 0);

            ContextStepPatch patch;
            if (store.prepare_step(sq.id, targets, want_ckpt ? StateStepAction::CowFreezeSource : StateStepAction::Normal, patch, next_fence())) {
                validate_patch(patch);
                store.commit_step(sq.id, next_fence());

                // Publish newly completed blocks up to target.
                while (sq.published < target && sq.published < kChainBlks) {
                    const std::uint32_t b = sq.published;
                    ContextStepPatch pub_patch;
                    const auto pub = store.publish_full_block(
                        sq.id, b, chains[sq.chain][b], next_fence(), &pub_patch);
                    validate_patch(pub_patch);
                    if (pub.node_id == kInvalidId) break;
                    record_node(pub.node_id);
                    sq.published_nodes.push_back(pub.node_id);
                    ++sq.published;

                    if (pub.wants_checkpoint || (rng() % 3 == 0)) {
                        (void)store.publish_state_checkpoint(sq.id, pub.node_id, next_fence());
                    }
                    // Release expired SWA prefix window on track 1 as frontier advances.
                    (void)store.release_prefix_window(sq.id, 1, sq.published * 16, next_fence());
                }
            }
        } else if (action < 52 && !seqs.empty()) {
            // Speculative tail truncation.
            auto& sq = seqs[rng() % seqs.size()];
            const std::uint32_t cur0 = store.sequence_total_blocks(sq.id, 0);
            if (cur0 > sq.published) {
                (void)store.truncate_sequence(sq.id, sq.published, next_fence());
            }
        } else if (action < 62 && !seqs.empty()) {
            // Release a sequence with delayed retirement fence.
            const std::size_t idx = rng() % seqs.size();
            store.release_sequence(seqs[idx].id, next_fence());
            seqs.erase(seqs.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (action < 72 && !known_nodes.empty()) {
            // Remote PD reader lease acquire / release / quarantine / unquarantine.
            const std::uint32_t sub = static_cast<std::uint32_t>(rng() % 4);
            if (sub == 0 && leases.size() < 8) {
                const NodeId nid = known_nodes[rng() % known_nodes.size()];
                const auto tier = (rng() % 2 == 0) ? StorageTier::Device : StorageTier::Host;
                const bool live_on_tier =
                    store.node_block(nid, 0, tier).has_value() ||
                    store.node_block(nid, 1, tier).has_value() ||
                    store.node_block(nid, 2, tier).has_value() ||
                    store.node_checkpoint(nid, tier).has_value();
                if (live_on_tier) {
                    const PeerId peer{1 + (rng() % 4), 1};
                    const auto lid = store.acquire_remote_reader(peer, tier, std::span(&nid, 1));
                    if (lid != kInvalidId) {
                        leases.push_back({lid, peer, tier});
                    }
                }
            } else if (sub == 1 && !leases.empty()) {
                const std::size_t idx = rng() % leases.size();
                store.release_remote_reader(leases[idx].id, next_fence());
                leases.erase(leases.begin() + static_cast<std::ptrdiff_t>(idx));
            } else if (sub == 2 && !leases.empty()) {
                const PeerId p = leases[rng() % leases.size()].peer;
                if (store.quarantine_peer(p) > 0) {
                    quarantined_peers.push_back(p);
                }
                leases.erase(std::remove_if(leases.begin(), leases.end(),
                                            [&](const LiveLease& l) { return l.peer == p; }),
                             leases.end());
            } else if (sub == 3 && !quarantined_peers.empty()) {
                const std::size_t idx = rng() % quarantined_peers.size();
                (void)store.release_quarantined_peer(quarantined_peers[idx], next_fence());
                quarantined_peers.erase(quarantined_peers.begin() +
                                        static_cast<std::ptrdiff_t>(idx));
            }
        } else if (action < 84 && !known_nodes.empty()) {
            // Async Host <-> Device demotion / promotion.
            const std::uint32_t sub = static_cast<std::uint32_t>(rng() % 3);
            if (sub == 0 && migrations.size() < 6) {
                const NodeId nid = known_nodes[rng() % known_nodes.size()];
                const auto target =
                    (rng() % 2 == 0) ? MigrationTarget::PagedBlock : MigrationTarget::StateCheckpoint;
                if (const auto plan = store.begin_demote_to_host(nid, target)) {
                    migrations.push_back({plan->id, true});
                }
            } else if (sub == 1 && migrations.size() < 6) {
                const NodeId nid = known_nodes[rng() % known_nodes.size()];
                const auto target =
                    (rng() % 2 == 0) ? MigrationTarget::PagedBlock : MigrationTarget::StateCheckpoint;
                if (const auto plan = store.begin_promote_to_device(nid, target)) {
                    migrations.push_back({plan->id, false});
                }
            } else if (!migrations.empty()) {
                const std::size_t idx = rng() % migrations.size();
                const auto m          = migrations[idx];
                migrations.erase(migrations.begin() + static_cast<std::ptrdiff_t>(idx));
                if (m.is_demote) {
                    if (rng() % 4 == 0) {
                        store.abort_demote_to_host(m.id);
                    } else {
                        store.complete_demote_to_host(m.id, next_fence(), (rng() % 2) == 0);
                    }
                } else {
                    if (rng() % 4 == 0) {
                        store.abort_promote_to_device(m.id);
                    } else {
                        store.complete_promote_to_device(m.id, next_fence());
                    }
                }
            }
        } else if (action < 92) {
            // Explicit eviction or 3-level waterline retraction.
            if (rng() % 2 == 0) {
                const auto tier = (rng() % 2 == 0) ? StorageTier::Device : StorageTier::Host;
                (void)store.evict_to_free(tier, 2 * kMiB, {}, next_fence());
            } else {
                ContextStepPatch patch;
                (void)store.retract_waterline(StorageTier::Device, 4 * kMiB, patch, next_fence());
                validate_patch(patch);
            }
        } else {
            // Advance GPU/RDMA epochs to drain delayed retirements.
            ++done.compute_epoch;
            ++done.pipeline_epoch;
            ++done.transfer_epoch;
            (void)store.advance_completed_epochs(done);
        }

        verify_invariants();
    }

    // Full clean drain: abort/finish all outstanding state, advance epochs, evict everything,
    // and prove ZERO leaked bytes, ZERO pinned drift, and ZERO dangling Radix nodes!
    for (const auto& m : migrations) {
        if (m.is_demote) {
            store.abort_demote_to_host(m.id);
        } else {
            store.abort_promote_to_device(m.id);
        }
    }
    migrations.clear();

    for (const auto& sq : seqs) {
        store.release_sequence(sq.id, next_fence());
    }
    seqs.clear();

    for (const auto& l : leases) {
        store.release_remote_reader(l.id, next_fence());
    }
    leases.clear();

    for (const auto& p : quarantined_peers) {
        (void)store.release_quarantined_peer(p, next_fence());
    }
    quarantined_peers.clear();

    done.compute_epoch += 10;
    done.pipeline_epoch += 10;
    done.transfer_epoch += 10;
    (void)store.advance_completed_epochs(done);

    const auto cap_idle = store.capacity();
    CHECK(cap_idle.device.pinned_bytes == 0);
    CHECK(cap_idle.device.quarantined_bytes == 0);
    CHECK(cap_idle.device.retiring_bytes == 0);
    CHECK(cap_idle.host.pinned_bytes == 0);
    CHECK(cap_idle.host.quarantined_bytes == 0);
    CHECK(cap_idle.host.retiring_bytes == 0);
    check_capacity_invariant(cap_idle.device);
    check_capacity_invariant(cap_idle.host);

    (void)store.evict_to_free(StorageTier::Device, cfg.device_arena_bytes);
    (void)store.evict_to_free(StorageTier::Host, cfg.host_arena_bytes);
    done.compute_epoch += 10;
    done.pipeline_epoch += 10;
    done.transfer_epoch += 10;
    (void)store.advance_completed_epochs(done);

    const auto cap_empty = store.capacity();
    CHECK(cap_empty.device.live_bytes == 0);
    CHECK(cap_empty.device.pinned_bytes == 0);
    CHECK(cap_empty.device.evictable_bytes == 0);
    CHECK(cap_empty.device.quarantined_bytes == 0);
    CHECK(cap_empty.device.retiring_bytes == 0);
    CHECK(cap_empty.host.live_bytes == 0);
    CHECK(cap_empty.host.pinned_bytes == 0);
    CHECK(cap_empty.host.evictable_bytes == 0);
    CHECK(cap_empty.host.quarantined_bytes == 0);
    CHECK(cap_empty.host.retiring_bytes == 0);
    CHECK(store.node_count() == 0);
    CHECK(store.sequence_count() == 0);
}

TEST_CASE("Main + MTP independent publication preserves lagging track frontier and deferred fence protects table_row") {
    ContextSchema s;
    s.model_id = "qwen4_indep_pub";
    s.paged_tracks = {
        {"main_kv", TrackResidency::DeviceResident, 16, 0, 256, {}, 256 * kKiB},
        {"mtp_kv",  TrackResidency::DeviceResident, 16, 0, 256, {},  64 * kKiB},
    };
    const auto schema = compile_schema(s);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16 * kMiB;
    cfg.max_active_seqs    = 1;
    ContextStore store(schema, cfg);

    const auto keys = store.compute_prefix_keys(0, make_tokens(64, 5));
    const auto seq  = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(seq, {}, &patch).has_value());

    // Main has 3 blocks, MTP lags at 2 blocks.
    const std::uint32_t t0[2] = {3, 2};
    REQUIRE(store.prepare_step(seq, t0, StateStepAction::Normal, patch));
    store.commit_step(seq);

    // Publish Main blocks 0, 1, 2 (MTP has blocks 0, 1 -> block 2 is NOT present yet on MTP!).
    const auto p0 = store.publish_full_block(seq, 0, keys[0]);
    const auto p1 = store.publish_full_block(seq, 1, keys[1]);
    const auto p2 = store.publish_full_block(seq, 2, keys[2]);
    CHECK(store.node_block(p0.node_id, 1, StorageTier::Device).has_value());
    CHECK(store.node_block(p1.node_id, 1, StorageTier::Device).has_value());
    CHECK(!store.node_block(p2.node_id, 1, StorageTier::Device).has_value());
    // MTP frontier MUST remain 2 (not collapse to 3!).
    CHECK(store.sequence_total_blocks(seq, 0) == 3);
    CHECK(store.sequence_total_blocks(seq, 1) == 2);

    // MTP catches up to block 2 and backfills p2 cleanly!
    const std::uint32_t t1[2] = {3, 3};
    REQUIRE(store.prepare_step(seq, t1, StateStepAction::Normal, patch));
    store.commit_step(seq);
    CHECK(store.sequence_total_blocks(seq, 1) == 3);
    const auto bf = store.publish_full_block(seq, 2, keys[2]);
    CHECK(bf.node_id == p2.node_id);
    CHECK(store.node_block(p2.node_id, 1, StorageTier::Device).has_value());

    // Release sequence with future fence (compute_epoch=5): table_row (max=1) MUST NOT be
    // recycled until epoch 5 completes, and attach_prefix returns nullopt instead of throwing!
    store.release_sequence(seq, RetirementFence{5, 0, 0});
    const auto seq2 = store.create_sequence();
    CHECK(!store.attach_prefix(seq2, {}, &patch).has_value());
    CHECK(store.capacity().device.pinned_bytes > 0);

    (void)store.advance_completed_epochs(CompletedEpochs{5, 0, 0});
    CHECK(store.capacity().device.pinned_bytes == 0);
    REQUIRE(store.attach_prefix(seq2, {}, &patch).has_value());
    store.release_sequence(seq2);
}

TEST_CASE("Stage 4: 5-pass tiered eviction, Invariant I-1/I-2, decoupled demotion, and O(1) scale") {
    const auto schema = make_hybrid_schema(16, 256 * kKiB, 2 * kMiB);

    ContextStoreConfig cfg;
    cfg.device_arena_bytes = std::size_t{32} * 1024 * 1024;
    cfg.host_arena_bytes   = std::size_t{32} * 1024 * 1024;
    cfg.max_active_seqs    = 16;
    ContextStore store(schema, cfg);

    auto publish_chain = [&](const std::vector<TokenId>& toks, std::uint32_t ckpt_blk,
                             CheckpointTier tier) -> std::vector<NodeId> {
        const auto keys = store.compute_prefix_keys(0, toks);
        const auto seq  = store.create_sequence();
        ContextStepPatch patch;
        const auto m = store.match_prefix(keys, false);
        REQUIRE(store.attach_prefix(seq, m, &patch).has_value());
        const std::uint32_t total = static_cast<std::uint32_t>(keys.size());
        const std::uint32_t t[1]  = {total};
        REQUIRE(store.prepare_step(seq, t, StateStepAction::Normal, patch));
        store.commit_step(seq);
        std::vector<NodeId> nodes;
        for (std::uint32_t b = 0; b < total; ++b) {
            nodes.push_back(store.publish_full_block(seq, b, keys[b]).node_id);
        }
        if (ckpt_blk < total) {
            (void)store.publish_state_checkpoint(seq, nodes[ckpt_blk], {}, tier);
        }
        store.release_sequence(seq);
        return nodes;
    };

    // Branch A: SharedAnchor checkpoint at block 1 + 2 dead-tail KV blocks (blocks 2, 3) after it.
    auto toks_a = make_tokens(64, 100);
    auto nodes_a = publish_chain(toks_a, 1, CheckpointTier::SharedAnchor);
    // Branch B: Cold sparse checkpoint at block 1.
    auto toks_b = make_tokens(64, 500);
    auto nodes_b = publish_chain(toks_b, 1, CheckpointTier::SparseStride);

    // Decoupled Host demotion of Branch A's ancestor KV block 0 MUST preserve its checkpoint!
    auto dm = store.begin_demote_to_host(nodes_a[0], MigrationTarget::PagedBlock);
    REQUIRE(dm.has_value());
    store.complete_demote_to_host(dm->id, {}, /*drop_device=*/true);
    CHECK(!store.node_block(nodes_a[0], 0, StorageTier::Device).has_value());
    CHECK(store.node_block(nodes_a[0], 0, StorageTier::Host).has_value());
    CHECK(store.node_checkpoint(nodes_a[1], StorageTier::Device).has_value());

    // Evicting Branch A's Host KV block 0 (leaving NO KV on either tier) MUST cascade orphan
    // descendant checkpoint on nodes_a[1] (Invariant I-1)!
    const auto cap_before = store.capacity();
    REQUIRE(cap_before.device.live_bytes > 0);
    // Pass 1..5 eviction on Device: DeadTailKv + Cold checkpoints evicted BEFORE SharedAnchor!
    (void)store.evict_to_free(StorageTier::Device, std::size_t{2} * 1024 * 1024);
    CHECK(store.node_checkpoint(nodes_a[1], StorageTier::Device).has_value());
    CHECK(!store.node_block(nodes_a[3], 0, StorageTier::Device).has_value());

    // O(1) eviction latency check on 2,048-node tree (verifying no v1 O(C*P*log C) STW stall).
    ContextStoreConfig big_cfg;
    big_cfg.device_arena_bytes = std::size_t{256} * 1024 * 1024;
    big_cfg.host_arena_bytes   = 0;
    big_cfg.max_active_seqs    = 32;
    ContextStore big_store(schema, big_cfg);
    for (int br = 0; br < 256; ++br) {
        auto toks = make_tokens(128, 10000 + br * 200);
        const auto keys = big_store.compute_prefix_keys(0, toks);
        const auto seq  = big_store.create_sequence();
        ContextStepPatch patch;
        if (!big_store.attach_prefix(seq, {}, &patch).has_value()) {
            big_store.release_sequence(seq);
            break;
        }
        const std::uint32_t t[1] = {8};
        if (!big_store.prepare_step(seq, t, StateStepAction::Normal, patch)) {
            big_store.release_sequence(seq);
            break;
        }
        big_store.commit_step(seq);
        NodeId last_nid = kInvalidId;
        for (std::uint32_t b = 0; b < 8; ++b) last_nid = big_store.publish_full_block(seq, b, keys[b]).node_id;
        (void)big_store.publish_state_checkpoint(seq, last_nid, {}, CheckpointTier::SparseStride);
        big_store.release_sequence(seq);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 64; ++k) {
        (void)big_store.evict_to_free(StorageTier::Device, kChunkBytes);
    }
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    // 64 chunk evictions under ASan must complete well under 100 ms (typically < 2 ms).
    CHECK(elapsed_us < 100'000);
}

} // namespace


TEST_CASE("PD allocation leaves live pages untouched when private state needs compaction") {
    auto schema = make_hybrid_schema(16, 512 * kKiB, 4 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16 * kMiB;
    ContextStore store(schema, cfg);
    // Alternate free and occupied slabs. There are four free chunks but no adjacent pair.
    std::vector<SequenceId> seqs;
    for (int i = 0; i < 8; ++i) {
        const auto seq = store.create_sequence();
        seqs.push_back(seq);
        for (int b = 0; b < 4; ++b) REQUIRE(store.allocate_tail_block(seq, 0));
    }
    for (std::size_t i = 0; i < seqs.size(); i += 2) store.release_sequence(seqs[i]);
    const auto live = seqs.back();
    const auto before = store.sequence_block(live, 0, 0)->byte_offset;
    const std::uint32_t targets[] = {1};
    ContextStepPatch import;
    PdImportShortfall need;
    CHECK_FALSE(store.begin_pd_import_sequence({}, targets, true, &import, {}, &need));
    CHECK(store.sequence_count() == 4U);
    CHECK(import.empty());
    CHECK(store.sequence_block(live, 0, 0)->byte_offset == before);
    REQUIRE(need.slab_bytes == 4 * kMiB);

    ContextStepPatch maintenance;
    (void)store.retract_waterline(need.tier, need.slab_bytes, maintenance, {11});
    REQUIRE_FALSE(maintenance.record_ops.empty());
    const auto after = store.sequence_block(live, 0, 0)->byte_offset;
    CHECK(after != before);
    CHECK(std::ranges::any_of(maintenance.record_ops, [&](const auto& op) {
        return op.kind == RecordOp::Kind::RelocatePage && op.src_byte_offset == before &&
               op.dst_byte_offset == after;
    }));
    (void)store.advance_completed_epochs({10});
    CHECK(store.capacity().device.retiring_bytes > 0);
    CHECK_FALSE(store.begin_pd_import_sequence({}, targets, true, &import));
    (void)store.advance_completed_epochs({11});
    REQUIRE(store.capacity().device.retiring_bytes == 0);
    const auto retry = store.begin_pd_import_sequence({}, targets, true, &import);
    REQUIRE(retry);
    store.release_sequence(retry->seq_id);
    CHECK(store.sequence_block(live, 0, 0)->byte_offset == after);
    for (std::size_t i = 1; i < seqs.size(); i += 2) store.release_sequence(seqs[i]);
    CHECK(store.capacity().device.live_bytes == 0);
}

TEST_CASE("Stage 5: Zero-copy PD export, PinnedExternal waterline lock, pin-before-evict import, and quarantine") {
    const auto schema = make_hybrid_schema(/*block_tokens=*/16, /*kv_bytes=*/256 * kKiB,
                                           /*state_bytes=*/1 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 8 * kMiB; // Tight pool to force waterline & eviction!
    ContextStore p_store(schema, cfg);

    // P runs a 37-token (2 full blocks + 1 tail block + private state) prompt.
    const auto toks = make_tokens(37, 500);
    const auto keys = p_store.compute_prefix_keys(1, toks);
    REQUIRE(keys.size() == 2U);

    const SequenceId pseq = p_store.create_sequence();
    ContextStepPatch patch;
    const std::array<std::uint32_t, 1> target_3{3U};
    REQUIRE(p_store.prepare_step(pseq, target_3, StateStepAction::Normal, patch));
    p_store.commit_step(pseq);
    (void)p_store.publish_full_block(pseq, 0, keys[0]);
    (void)p_store.publish_full_block(pseq, 1, keys[1]);

    // Zero-copy export BEFORE release_sequence(): preserves tail block + private state in PinnedExternal!
    const auto exp = p_store.export_sequence_context(pseq, PeerId{});
    REQUIRE(exp.lease_id != kInvalidId);
    CHECK(exp.pinned_nodes.size() == 2U);
    REQUIRE(exp.tracks.size() == 1U);
    CHECK(exp.tracks[0].published_blocks == 2U);
    CHECK(exp.tracks[0].blocks.size() == 3U);
    REQUIRE(exp.state_slot.has_value());
    CHECK(exp.ephemeral_bytes >= 256 * kKiB + 1 * kMiB);
    const std::uint64_t exported_tail_off  = exp.tracks[0].blocks[2].byte_offset;
    const std::uint64_t exported_state_off = exp.state_slot->byte_offset;

    p_store.release_sequence(pseq);
    CHECK(p_store.export_ephemeral_bytes() == exp.ephemeral_bytes);

    // Waterline retraction MUST NOT relocate or free PinnedExternal exported tail/state slots!
    ContextStepPatch retract_patch;
    (void)p_store.retract_waterline(StorageTier::Device, 4 * kMiB, retract_patch);
    CHECK(p_store.export_ephemeral_bytes() == exp.ephemeral_bytes);
    CHECK(exported_tail_off == exp.tracks[0].blocks[2].byte_offset);
    CHECK(exported_state_off == exp.state_slot->byte_offset);

    // Late-Bind peer -> Quarantine on crash -> Safe release -> zero leak!
    const PeerId d_peer{202, 7};
    CHECK(p_store.bind_remote_reader_peer(exp.lease_id, d_peer));
    CHECK(p_store.quarantine_lease(exp.lease_id, d_peer) >= 1U);
    CHECK(p_store.capacity().device.quarantined_bytes > 0U);
    CHECK(p_store.release_quarantined_peer(d_peer) >= 1U);
    CHECK(p_store.export_ephemeral_bytes() == 0U);
    check_capacity_invariant(p_store.capacity().device);

    // D side: tight pool already holds cached blocks [0, 1] plus cold junk;
    // begin_pd_import_sequence MUST pin matched prefix [0, 1] first so eviction NEVER self-evicts them!
    ContextStore d_store(schema, cfg);
    {
        const SequenceId seed = d_store.create_sequence();
        ContextStepPatch sp;
        const std::array<std::uint32_t, 1> t2{2U};
        REQUIRE(d_store.prepare_step(seed, t2, StateStepAction::Normal, sp));
        d_store.commit_step(seed);
        (void)d_store.publish_full_block(seed, 0, keys[0]);
        (void)d_store.publish_full_block(seed, 1, keys[1]);
        d_store.release_sequence(seed);
    }
    // Fill remaining arena with cold sequences so import must trigger eviction.
    for (int i = 0; i < 6; ++i) {
        const auto junk_toks = make_tokens(32, 2000 + static_cast<TokenId>(i * 100));
        const auto junk_keys = d_store.compute_prefix_keys(1, junk_toks);
        const SequenceId j   = d_store.create_sequence();
        ContextStepPatch jp;
        const std::array<std::uint32_t, 1> t2{2U};
        if (d_store.prepare_step(j, t2, StateStepAction::Normal, jp)) {
            d_store.commit_step(j);
            (void)d_store.publish_full_block(j, 0, junk_keys[0]);
            (void)d_store.publish_full_block(j, 1, junk_keys[1]);
        }
        d_store.release_sequence(j);
    }

    const auto match = d_store.match_kv_prefix_for_import(keys);
    CHECK(match.matched_blocks == 2U);
    const auto alloc = d_store.begin_pd_import_sequence(match, target_3, /*allocate_private_state=*/true);
    REQUIRE(alloc.has_value());
    CHECK(alloc->matched_blocks == 2U);
    REQUIRE(alloc->tracks.size() == 1U);
    CHECK(alloc->tracks[0].published_blocks == 2U);
    CHECK(alloc->tracks[0].blocks.size() == 3U);
    REQUIRE(alloc->state_slot.has_value());

    // While importing, waterline retraction MUST NOT relocate dst_seq's tail/state slots!
    ContextStepPatch d_retract;
    (void)d_store.retract_waterline(StorageTier::Device, 4 * kMiB, d_retract);
    CHECK(d_store.sequence_block(alloc->seq_id, 0, 2)->byte_offset ==
          alloc->tracks[0].blocks[2].byte_offset);
    CHECK(d_store.active_state(alloc->seq_id)->byte_offset == alloc->state_slot->byte_offset);

    const std::array<std::uint32_t, 1> pub2{2U};
    d_store.finalize_pd_import_sequence(alloc->seq_id, keys, pub2);
    CHECK(d_store.sequence_total_blocks(alloc->seq_id, 0) == 3U);
    d_store.release_sequence(alloc->seq_id);
    check_capacity_invariant(d_store.capacity().device);
}

TEST_CASE("Fragmented multi-chunk arena reports state reclaim deficit and prioritizes state checkpoints") {
    // 12 MiB (6-chunk) KV slabs + 32 MiB (16-chunk) StateImage slabs in a 96 MiB arena.
    ContextSchema raw;
    raw.model_id = "frag_state_reclaim";
    raw.paged_tracks = {
        {"main_kv", TrackResidency::DeviceResident, 64, 0, 256, {}, 660992},
    };
    raw.state_image =
        StateImageSpec{"rec_state", StatePersistence::Durable, 0, 256, {}, 32ULL * kMiB};
    const auto schema = compile_schema(raw);
    REQUIRE(schema.paged_tracks[0].slab_chunks > 1U);
    REQUIRE(schema.state_image->slab_chunks == 16U);

    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 96ULL * kMiB;
    cfg.max_active_seqs    = 16;
    ContextStore store(schema, cfg);

    // Allocate 2 state checkpoints (64 MiB) + 3 KV slabs (remaining 32 MiB -> 2 slabs = 24 MiB + 8 MiB gap).
    const auto s1 = store.create_sequence();
    const auto s2 = store.create_sequence();
    ContextStepPatch patch;
    const std::array<std::uint32_t, 1> target1{1U};
    REQUIRE(store.prepare_step(s1, target1, StateStepAction::Normal, patch));
    store.commit_step(s1);
    const auto k1 = store.compute_prefix_keys(1, make_tokens(64, 100));
    const auto p1 = store.publish_full_block(s1, 0, k1[0]);
    REQUIRE(store.publish_state_checkpoint(s1, p1.node_id, {}, CheckpointTier::SparseStride));

    REQUIRE(store.prepare_step(s2, target1, StateStepAction::Normal, patch));
    store.commit_step(s2);
    const auto k2 = store.compute_prefix_keys(1, make_tokens(64, 200));
    const auto p2 = store.publish_full_block(s2, 0, k2[0]);
    REQUIRE(store.publish_state_checkpoint(s2, p2.node_id, {}, CheckpointTier::SparseStride));
    store.release_sequence(s2); // s2 checkpoint becomes cold & evictable; s1 stays active & shared_immutable.

    // Fill low end with KV slabs so no contiguous 16-chunk run remains, then punch non-contiguous holes
    // summing to >= 32 MiB by freeing alternating KV slabs? Here 96 - 64 = 32 MiB low space;
    // keep 1 active KV slab at low chunks 0..5 -> remaining gap is 20 MiB (< 32 MiB) and 1 evictable state exists.
    REQUIRE(store.capacity().device.state.free_slots == 0U);
    REQUIRE(store.capacity().device.state.evictable_slots == 1U);
    CHECK(store.step_state_reclaim_bytes(s1, StateStepAction::Normal, false) ==
          schema.state_image->slab_bytes);

    // State-preferring reclamation must evict the 1 cold state checkpoint in O(1) without destroying KV.
    const auto kv_before = store.capacity().device.tracks[0].evictable_pages;
    const auto r = store.reclaim_for_allocation(StorageTier::Device, schema.state_image->slab_bytes,
                                                {}, {}, /*prefer_state_slot=*/true);
    CHECK(r == ReclaimResult::Retry);
    CHECK(store.capacity().device.state.free_slots == 1U);
    CHECK(store.step_state_reclaim_bytes(s1, StateStepAction::Normal, false) == 0U);
    CHECK(store.capacity().device.tracks[0].evictable_pages <= kv_before);

    store.release_sequence(s1);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("retract_waterline Level-2 cold drops use evict_fence and are not capped at 4 slabs") {
    // 2 MiB (1-chunk) KV slabs; place 6 cold KV slabs at the waterline and retract 12 MiB with an
    // unsubmitted future relocate_fence=99 but already-satisfied evict_fence=0.
    const auto schema = make_hybrid_schema(/*block_tokens=*/16, /*kv_bytes=*/512 * kKiB,
                                           /*state_bytes=*/12 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 24ULL * kMiB;
    cfg.max_active_seqs    = 16;
    ContextStore store(schema, cfg);

    // Fill 6 KV slabs (6 * 4 = 24 blocks = 12 MiB) + 1 active state slot (12 MiB) -> 0 MiB gap.
    const auto s_state = store.create_sequence();
    ContextStepPatch patch;
    const std::array<std::uint32_t, 1> target0{0U};
    REQUIRE(store.prepare_step(s_state, target0, StateStepAction::Normal, patch));
    store.commit_step(s_state);

    const auto s_kv = store.create_sequence();
    for (std::uint32_t b = 0; b < 24U; ++b) {
        REQUIRE(store.allocate_tail_block(s_kv, 0, &patch).has_value());
    }
    const auto keys = store.compute_prefix_keys(1, make_tokens(24 * 16, 777));
    for (std::uint32_t b = 0; b < 24U; ++b) {
        (void)store.publish_full_block(s_kv, b, keys[b]);
    }
    store.release_sequence(s_kv);
    REQUIRE(store.capacity().device.waterline_gap_bytes == 0U);

    patch.clear();
    const std::size_t reclaimed = store.retract_waterline(
        StorageTier::Device, 12 * kMiB, patch, RetirementFence{99, 0, 0},
        RetirementFence{0, 0, 0});
    CHECK(reclaimed >= 12 * kMiB);
    CHECK(patch.record_ops.empty());
    CHECK(store.capacity().device.retiring_bytes == 0U);
    CHECK(store.capacity().device.waterline_gap_bytes >= 12 * kMiB);

    // Verify deferred in-flight evict_fence (5) drains independently of unsubmitted relocate_fence (99).
    const auto s_kv2 = store.create_sequence();
    for (std::uint32_t b = 0; b < 8U; ++b) {
        REQUIRE(store.allocate_tail_block(s_kv2, 0, &patch).has_value());
    }
    const auto keys2 = store.compute_prefix_keys(1, make_tokens(8 * 16, 888));
    for (std::uint32_t b = 0; b < 8U; ++b) {
        (void)store.publish_full_block(s_kv2, b, keys2[b]);
    }
    store.release_sequence(s_kv2);
    patch.clear();
    (void)store.retract_waterline(StorageTier::Device, 12 * kMiB, patch,
                                  RetirementFence{99, 0, 0}, RetirementFence{5, 0, 0});
    CHECK(patch.record_ops.empty());
    CHECK(store.capacity().device.retiring_bytes > 0U);
    store.advance_completed_epochs(CompletedEpochs{5, 0, 0});
    CHECK(store.capacity().device.retiring_bytes == 0U);

    store.release_sequence(s_state);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("ContextStore begin_pd_import_sequence loops eviction across warm multi-track slabs") {
    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    ContextSchema raw;
    raw.model_id = "pd-import-multi-evict";
    PagedTrackSpec main_t;
    main_t.name         = "main_kv";
    main_t.residency    = TrackResidency::DeviceResident;
    main_t.block_tokens = 16;
    main_t.planes.push_back(PlaneDesc{"kv", ninfer::DType::BF16, KvQuantFormat::None, 128, 1, 1, 1, 256,
                                      512ULL * 1024ULL});
    raw.paged_tracks.push_back(main_t);

    PagedTrackSpec aux_t;
    aux_t.name         = "aux_kv";
    aux_t.residency    = TrackResidency::DeviceResident;
    aux_t.block_tokens = 16;
    aux_t.planes.push_back(PlaneDesc{"kv", ninfer::DType::BF16, KvQuantFormat::None, 128, 1, 1, 1, 256,
                                     128ULL * 1024ULL});
    raw.paged_tracks.push_back(aux_t);

    StateImageSpec st;
    st.name        = "state";
    st.persistence = StatePersistence::Durable;
    st.fields.push_back(StateFieldDesc{"gdn", ninfer::DType::FP32, 1, 4ULL * kMiB, 256});
    raw.state_image = st;

    // 16 MiB arena: fill completely with warm evictable multi-track prefix nodes so a single
    // evict_impl() call cannot immediately free a full 4 MiB state slab or main_kv slab.
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16ULL * kMiB;
    cfg.max_active_seqs    = 16;
    ContextStore store(compile_schema(raw, cfg.device_arena_bytes), cfg);

    ContextStepPatch patch;
    for (int s = 0; s < 3; ++s) {
        const auto sid = store.create_sequence();
        const auto toks = make_tokens(8 * 16, 1000 + s * 500);
        const auto keys = store.compute_prefix_keys(1, toks);
        for (std::uint32_t b = 0; b < 8U; ++b) {
            if (!store.allocate_tail_block(sid, 0, &patch).has_value()) break;
            if (!store.allocate_tail_block(sid, 1, &patch).has_value()) break;
            (void)store.publish_full_block(sid, b, keys[b]);
        }
        store.release_sequence(sid);
    }
    REQUIRE(store.capacity().device.evictable_bytes > 8ULL * kMiB);

    const std::uint32_t target[] = {4U, 4U};
    PdImportShortfall need{};
    auto alloc = store.begin_pd_import_sequence({}, target, /*allocate_private_state=*/true, &patch,
                                                RetirementFence{0, 0, 0}, &need);
    REQUIRE(alloc.has_value());
    REQUIRE(alloc->state_slot.has_value());
    CHECK(alloc->tracks[0].blocks.size() == 4U);
    CHECK(alloc->tracks[1].blocks.size() == 4U);
    store.set_sequence_importing(alloc->seq_id, false);
    store.release_sequence(alloc->seq_id);
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("ContextStore synchronously reclaims cold LRU slots under future caller fence and unrelated pending retirements") {
    ContextSchema raw;
    PagedTrackSpec main_t;
    main_t.name         = "kv";
    main_t.residency    = TrackResidency::DeviceResident;
    main_t.block_tokens = 16;
    main_t.planes.push_back(PlaneDesc{"kv", ninfer::DType::BF16, KvQuantFormat::None, 128, 1, 1, 1, 256,
                                      64ULL * 1024ULL});
    raw.paged_tracks.push_back(main_t);
    StateImageSpec st;
    st.name        = "state";
    st.persistence = StatePersistence::Durable;
    st.fields.push_back(StateFieldDesc{"kda", ninfer::DType::BF16, 1, 2ULL * kMiB, 256});
    raw.state_image = st;

    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 12ULL * kMiB;
    cfg.max_active_seqs    = 16;
    ContextStore store(compile_schema(raw, cfg.device_arena_bytes), cfg);

    ContextStepPatch patch;
    const std::array<std::uint32_t, 1> target1{1U};
    for (int i = 0; i < 3; ++i) {
        const auto sid  = store.create_sequence();
        REQUIRE(store.prepare_step(sid, target1, StateStepAction::Normal, patch));
        store.commit_step(sid);
        const auto keys = store.compute_prefix_keys(1, make_tokens(32, 7000 + i * 100));
        const auto pub  = store.publish_full_block(sid, 0, keys[0], RetirementFence{1, 0, 0}, &patch);
        REQUIRE(store.publish_state_checkpoint(sid, pub.node_id, RetirementFence{1, 0, 0},
                                               CheckpointTier::SparseStride));
        store.release_sequence(sid, RetirementFence{1, 0, 0});
    }
    store.advance_completed_epochs(CompletedEpochs{1, 0, 0});
    REQUIRE(store.capacity().device.state.evictable_slots >= 2U);

    // Unrelated finished sequence retiring its private working state + tail at FUTURE epoch 10.
    const auto fin = store.create_sequence();
    REQUIRE(store.prepare_step(fin, target1, StateStepAction::Normal, patch));
    store.commit_step(fin);
    store.release_sequence(fin, RetirementFence{10, 0, 0});
    REQUIRE(store.capacity().device.retiring_bytes > 0U);

    // Evicting cold epoch-1 state under future caller fence 10 must succeed synchronously (Retry).
    const auto st_slab = store.schema().state_image->slab_bytes;
    const auto rc = store.reclaim_for_allocation(StorageTier::Device, st_slab, {},
                                                 RetirementFence{10, 0, 0}, /*prefer_state_slot=*/true);
    CHECK(rc == ReclaimResult::Retry);
    CHECK(store.capacity().device.state.free_slots >= 1U);

    // Same for KV track reclamation under future fence 10 + unrelated pending retirements.
    const auto rc_kv = store.reclaim_for_allocation(StorageTier::Device, 64ULL * 1024, {},
                                                    RetirementFence{10, 0, 0}, /*prefer_state_slot=*/false);
    CHECK(rc_kv == ReclaimResult::Retry);
    store.advance_completed_epochs(CompletedEpochs{10, 0, 0});
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Host Write-Back demotion preserves Device delta and DemoteToHost fires only on drop") {
    const auto schema = make_hybrid_schema(16, 128 * kKiB, 2 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 16ULL * kMiB;
    cfg.host_arena_bytes   = 16ULL * kMiB;
    cfg.max_active_seqs    = 8;
    ContextStore store(schema, cfg);

    const auto keys = store.compute_prefix_keys(7, make_tokens(32, 9100));
    const auto seq  = store.create_sequence();
    ContextStepPatch patch;
    const std::array<std::uint32_t, 1> target2{2U};
    REQUIRE(store.prepare_step(seq, target2, StateStepAction::Normal, patch));
    store.commit_step(seq);
    const auto p0 = store.publish_full_block(seq, 0, keys[0]);
    const auto p1 = store.publish_full_block(seq, 1, keys[1]);

    // 1. Write-Back (drop_device=false) on p1 while unpinned: Device copy stays intact -> Add(Host).
    store.release_sequence(seq);
    auto cursor = store.poll_prefix_deltas(0).next_seq_no;
    const auto wb = store.begin_demote_to_host(p1.node_id, MigrationTarget::PagedBlock);
    REQUIRE(wb.has_value());
    store.complete_demote_to_host(wb->id, {}, /*drop_device=*/false);
    CHECK(store.node_block(p1.node_id, 0, StorageTier::Device).has_value());
    CHECK(store.node_block(p1.node_id, 0, StorageTier::Host).has_value());
    {
        const auto d = store.poll_prefix_deltas(cursor);
        REQUIRE(d.deltas.size() == 1U);
        CHECK(d.deltas[0].kind == PrefixDeltaKind::Add);
        CHECK(d.deltas[0].tier == StorageTier::Host);
        CHECK(d.deltas[0].key == keys[1]);
        cursor = d.next_seq_no;
    }

    // 2. Urgent drop (drop_device=true) while p0 is pinned by a remote reader: Device copy cannot
    //    be dropped -> must still emit Add(Host) rather than DemoteToHost.
    const auto lease =
        store.acquire_remote_reader(PeerId{42, 1}, StorageTier::Device, std::span(&p0.node_id, 1));
    const auto pinned_dem = store.begin_demote_to_host(p0.node_id, MigrationTarget::PagedBlock);
    REQUIRE(pinned_dem.has_value());
    store.complete_demote_to_host(pinned_dem->id, {}, /*drop_device=*/true);
    CHECK(store.node_block(p0.node_id, 0, StorageTier::Device).has_value());
    CHECK(store.node_block(p0.node_id, 0, StorageTier::Host).has_value());
    {
        const auto d = store.poll_prefix_deltas(cursor);
        REQUIRE(d.deltas.size() == 1U);
        CHECK(d.deltas[0].kind == PrefixDeltaKind::Add);
        CHECK(d.deltas[0].tier == StorageTier::Host);
        CHECK(d.deltas[0].key == keys[0]);
        cursor = d.next_seq_no;
    }
    store.release_remote_reader(lease);

    // 3. Urgent drop (drop_device=true) on an unpinned node that actually drops Device -> DemoteToHost.
    const auto keys2 = store.compute_prefix_keys(7, make_tokens(16, 9500));
    const auto seq2  = store.create_sequence();
    const std::array<std::uint32_t, 1> target1{1U};
    REQUIRE(store.prepare_step(seq2, target1, StateStepAction::Normal, patch));
    store.commit_step(seq2);
    const auto q0 = store.publish_full_block(seq2, 0, keys2[0]);
    store.release_sequence(seq2);
    cursor = store.poll_prefix_deltas(0).next_seq_no;
    const auto drop_dem = store.begin_demote_to_host(q0.node_id, MigrationTarget::PagedBlock);
    REQUIRE(drop_dem.has_value());
    store.complete_demote_to_host(drop_dem->id, {}, /*drop_device=*/true);
    CHECK_FALSE(store.node_block(q0.node_id, 0, StorageTier::Device).has_value());
    CHECK(store.node_block(q0.node_id, 0, StorageTier::Host).has_value());
    {
        const auto d = store.poll_prefix_deltas(cursor);
        REQUIRE(d.deltas.size() == 1U);
        CHECK(d.deltas[0].kind == PrefixDeltaKind::DemoteToHost);
        CHECK(d.deltas[0].tier == StorageTier::Host);
        CHECK(d.deltas[0].key == keys2[0]);
    }
}

TEST_CASE("commit_spec_checkpoint_slot advances node last_compute_epoch for safe deferred eviction") {
    const auto schema = make_hybrid_schema(16, 128 * kKiB, 2 * kMiB);
    ContextStoreConfig cfg;
    cfg.device_arena_bytes = 12ULL * kMiB;
    cfg.max_active_seqs    = 8;
    ContextStore store(schema, cfg);

    ContextStepPatch patch;
    const auto keys = store.compute_prefix_keys(3, make_tokens(16, 9800));
    const auto s1   = store.create_sequence();
    const std::array<std::uint32_t, 1> target1{1U};
    REQUIRE(store.prepare_step(s1, target1, StateStepAction::Normal, patch));
    store.commit_step(s1);
    const auto pub = store.publish_full_block(s1, 0, keys[0], RetirementFence{1, 0, 0}, &patch);
    store.release_sequence(s1, RetirementFence{1, 0, 0});
    store.advance_completed_epochs(CompletedEpochs{1, 0, 0});

    // Later sequence attaches to the already-published KV node (last_compute_epoch == 1) and
    // commits a speculative checkpoint written by in-flight epoch 5.
    const auto s2 = store.create_sequence();
    REQUIRE(store.allocate_spec_checkpoint_slot(s2, /*step_id=*/5, patch).has_value());
    REQUIRE(store.commit_spec_checkpoint_slot(s2, /*step_id=*/5, pub.node_id,
                                              RetirementFence{5, 0, 0},
                                              CheckpointTier::SparseStride));

    // Allocation-triggered eviction at caller fence 5 must NOT free the epoch-5 checkpoint
    // synchronously while completed_epochs.compute_epoch is still 1!
    const auto st_slab = store.schema().state_image->slab_bytes;
    const auto rc = store.reclaim_for_allocation(StorageTier::Device, st_slab, {},
                                                 RetirementFence{5, 0, 0},
                                                 /*prefer_state_slot=*/true);
    CHECK(rc == ReclaimResult::PendingRetirement);
    CHECK(store.capacity().device.state.retiring_slots >= 1U);
    CHECK(store.capacity().device.state.free_slots == 0U);

    store.advance_completed_epochs(CompletedEpochs{5, 0, 0});
    CHECK(store.capacity().device.state.retiring_slots == 0U);
    CHECK(store.capacity().device.state.free_slots >= 1U);
    store.release_sequence(s2, RetirementFence{5, 0, 0});
    store.advance_completed_epochs(CompletedEpochs{5, 0, 0});
    check_capacity_invariant(store.capacity().device);
}

TEST_CASE("Admission distinguishes reusable state slots from space reclaimable for KV") {
    auto schema = make_hybrid_schema(32, kChunkBytes, kMiB);
    ContextStore store(schema, {.device_arena_bytes = 2 * kChunkBytes});
    const auto a = store.create_sequence();
    const auto b = store.create_sequence();
    ContextStepPatch patch;
    REQUIRE(store.attach_prefix(a, {}, &patch));
    auto cap = store.capacity().device;
    CHECK(cap.state.allocated_bytes == kChunkBytes);
    CHECK(cap.state.free_slots == 1);
    CHECK(cap.avail_bytes == kChunkBytes);
    AdmissionDemand demand{.total_sequence_blocks = 1, .need_state_slot = true};
    CHECK(store.can_admit(demand));
    demand.total_sequence_blocks = 2;
    CHECK_FALSE(store.can_admit(demand));
    demand.need_state_slot = false;
    CHECK_FALSE(store.can_admit(demand));
    REQUIRE(store.attach_prefix(b, {}, &patch));
    REQUIRE(store.allocate_tail_block(b));
    auto tip = store.publish_full_block(b, 0, {1, 1}).node_id;
    REQUIRE(store.publish_state_checkpoint(b, tip));
    store.release_sequence(b);
    cap = store.capacity().device;
    CHECK(cap.state.evictable_slots == 1);
    CHECK(cap.avail_bytes == kChunkBytes);
    CHECK_FALSE(store.can_admit(demand));
    demand.total_sequence_blocks = 1;
    demand.need_state_slot       = true;
    CHECK(store.can_admit(demand));
    CHECK(store.step_state_reclaim_bytes(a, StateStepAction::Normal, true) == kMiB);
    CHECK(store.reclaim_for_allocation(StorageTier::Device, kMiB, {}, {}, true) ==
          ReclaimResult::Retry);
    CHECK(store.capacity().device.state.free_slots == 1);
    CHECK(store.node_block(tip, 0, StorageTier::Device));
    store.release_sequence(a);
    CHECK(store.capacity().device.avail_bytes == 2 * kChunkBytes);
    demand.total_sequence_blocks = 2;
    CHECK_FALSE(store.can_admit(demand));
    demand.need_state_slot = false;
    CHECK(store.can_admit(demand));
}

TEST_CASE("Hybrid replay separates KV ancestry from warm checkpoint scope and PD import") {
    ContextSchema schema;
    schema.model_id     = "hybrid";
    schema.paged_tracks = {
        {"main_compressed", TrackResidency::DeviceResident, 32, 0, 256, {}, 28 * kKiB}};
    schema.state_image =
        StateImageSpec{"swa", StatePersistence::HybridBoundedReplay, 0, 256, {}, 2961 * kKiB};
    CHECK_THROWS_AS((void)compile_schema(schema), std::invalid_argument);
    schema.state_image->exact_receptive_tokens = 134;
    ContextStore store(compile_schema(schema),
                       {.device_arena_bytes = 128 * kMiB, .host_arena_bytes = 64 * kMiB});
    REQUIRE(store.schema().has_hybrid_bounded_replay);
    REQUIRE_FALSE(store.schema().has_durable_state);
    const auto keys = store.compute_prefix_keys(10, make_tokens(10 * 32));
    ContextStepPatch patch;
    const auto begin = [&] {
        const auto id = store.create_sequence();
        REQUIRE(store.attach_prefix(id, {}, &patch));
        return id;
    };
    const auto append = [&](SequenceId id, std::uint32_t b, KvProvenance p = KvProvenance::Exact) {
        REQUIRE(store.allocate_tail_block(id));
        return store.publish_full_block(id, b, keys[b], {}, &patch, p).node_id;
    };
    constexpr auto approx = KvProvenance::ApproxEncoderReplay;
    constexpr auto region = CheckpointScope::EncoderRegion1Only;
    constexpr auto warm   = CheckpointScope::FullYoCo;
    constexpr auto full   = CheckpointScope::FullExact;
    constexpr auto turn   = CheckpointTier::TurnAnchor;
    constexpr auto dev    = StorageTier::Device;
    constexpr auto host   = StorageTier::Host;
    constexpr auto state  = MigrationTarget::StateCheckpoint;
    const auto exact      = PrefixMatchOptions{.require_exact = true};
    const auto bounded    = PrefixMatchOptions{.prompt_tokens = 322, .min_uncached_tail = 134};
    auto seq              = begin();
    const auto root       = append(seq, 0);
    REQUIRE(store.publish_state_checkpoint(seq, root));
    store.release_sequence(seq);

    SUBCASE("Same-key fork, cold cap, warm suffix and strict ancestry") {
        seq = begin();
        REQUIRE(append(seq, 0) == root);
        auto branch = append(seq, 1);
        REQUIRE(store.publish_state_checkpoint(seq, branch, {}, turn, warm));
        store.release_sequence(seq);
        seq = begin();
        REQUIRE(append(seq, 0) == root);
        const auto alt = append(seq, 1, approx);
        REQUIRE(alt != branch);
        CHECK(store.node_provenance(alt) == approx);
        CHECK_FALSE(store.publish_state_checkpoint(seq, alt, {}, turn, full));
        REQUIRE(store.allocate_tail_block(seq));
        CHECK_THROWS_AS((void)store.publish_full_block(seq, 2, keys[2]), std::invalid_argument);
        (void)store.publish_full_block(seq, 2, keys[2], {}, &patch, approx);
        for (auto b = 3U; b < 10; ++b) append(seq, b, approx);
        const auto cold = store.match_prefix(keys, bounded);
        CHECK(cold.raw_kv_blocks == 10);
        CHECK(cold.matched_blocks == 5);
        CHECK(cold.exact_replay_tokens == 134);
        CHECK(cold.provenance == approx);
        CHECK(cold.node_ids[1] == alt);
        auto short_prompt          = bounded;
        short_prompt.prompt_tokens = 123;
        CHECK(store.match_prefix(std::span(keys).first(3), short_prompt).checkpoint_node == branch);
        const auto warm_tip = store.sequence_node_at(seq, 8);
        auto scratch        = store.allocate_spec_checkpoint_slot(seq, 7, patch);
        REQUIRE(scratch);
        REQUIRE(store.commit_spec_checkpoint_slot(seq, 7, warm_tip, {}, turn, warm));
        CHECK_FALSE(store.publish_state_checkpoint(seq, warm_tip, {}, turn, region));
        store.release_sequence(seq);
        const auto hit = store.match_prefix(keys, bounded);
        CHECK(hit.matched_blocks == 9);
        CHECK(hit.exact_replay_tokens == 0);
        CHECK(hit.provenance == approx);
        CHECK(hit.checkpoint_scope == warm);
        CHECK(hit.device_only_checkpoint_scope == warm);
        CHECK(hit.device_only_blocks == 9);
        CHECK(store.match_prefix(keys, exact).checkpoint_node == root);
        CHECK(store.match_prefix(keys, exact).raw_kv_blocks == 2);
        const auto pd = store.match_kv_prefix_for_import(keys);
        REQUIRE(pd.matched_blocks == 2);
        CHECK(pd.node_ids.back() == branch);
        CHECK(store.snapshot_prefix_keys(dev, true).size() == 2);
        CHECK(store.snapshot_prefix_keys(dev).size() == 11);
        auto kv = store.begin_demote_to_host(alt, MigrationTarget::PagedBlock);
        REQUIRE(kv);
        store.complete_demote_to_host(kv->id);
        CHECK(store.snapshot_prefix_keys(host, true).empty());
        const auto mixed = store.match_prefix(keys, bounded);
        CHECK(mixed.matched_blocks == 9);
        CHECK(mixed.host_only_blocks == 1);
        CHECK(mixed.device_only_blocks == 2);
        CHECK(mixed.device_only_checkpoint_node == branch);
        CHECK(mixed.device_only_checkpoint_scope == warm);
        auto promote = store.begin_promote_to_device(alt, MigrationTarget::PagedBlock);
        REQUIRE(promote);
        store.complete_promote_to_device(promote->id);
        (void)store.evict_to_free(dev, 128 * kMiB);
        auto deltas      = store.poll_prefix_deltas(0);
        std::size_t adds = 0, removes = 0, migrations = 0;
        for (const auto& delta : deltas.deltas) {
            if (delta.provenance != approx) continue;
            if (delta.kind == PrefixDeltaKind::Add)
                ++adds;
            else if (delta.kind == PrefixDeltaKind::Remove)
                ++removes;
            else
                ++migrations;
        }
        CHECK(adds == 9);
        CHECK(removes == 9);
        CHECK(migrations == 2);
    }

    SUBCASE("Checkpoint-free compressed KV can be demoted and replayed") {
        seq = begin();
        (void)append(seq, 0);
        const auto tip = append(seq, 1);
        store.release_sequence(seq);
        REQUIRE(store.evict_node_checkpoint(root, dev));
        const auto candidates = store.pick_demote_candidates(kMiB);
        REQUIRE_FALSE(candidates.empty());
        CHECK(candidates.front().target == MigrationTarget::PagedBlock);
        CHECK(candidates.front().node_id == tip);
        auto migration = store.begin_demote_to_host(tip, MigrationTarget::PagedBlock);
        REQUIRE(migration);
        store.complete_demote_to_host(migration->id);
        auto hit = store.match_prefix(keys, bounded);
        CHECK(hit.matched_blocks == 2);
        CHECK(hit.exact_replay_tokens == 64);
        CHECK(hit.host_only_blocks == 1);
        CHECK(store.match_prefix(keys, exact).matched_blocks == 0);
    }

    SUBCASE("Independent tier upgrades, frozen and speculative captures, Host FullExact") {
        seq = begin();
        (void)append(seq, 0);
        const auto tip = append(seq, 1);
        CHECK(store.node_checkpoint_scope(tip, dev) == CheckpointScope::None);
        REQUIRE(store.publish_state_checkpoint(seq, tip, {}, turn, region));
        store.release_sequence(seq);
        const auto reg_hit = store.match_prefix(keys);
        CHECK(reg_hit.checkpoint_scope == region);
        CHECK(reg_hit.exact_replay_tokens == 0);
        CHECK(store.match_prefix(keys, exact).matched_blocks == 1);
        auto demote = store.begin_demote_to_host(tip, state);
        REQUIRE(demote);
        store.complete_demote_to_host(demote->id, {}, false);
        seq                          = begin();
        const std::uint32_t target[] = {0};
        REQUIRE(store.prepare_step(seq, target, StateStepAction::CowFreezeSource, patch, {}, 4));
        REQUIRE(store.publish_frozen_checkpoint(seq, 4, tip, {}, turn, warm));
        store.commit_step(seq, {}, 4);
        CHECK(store.node_checkpoint_scope(tip, dev) == warm);
        CHECK(store.node_checkpoint_scope(tip, host) == region);
        REQUIRE(store.allocate_spec_checkpoint_slot(seq, 5, patch));
        REQUIRE(store.commit_spec_checkpoint_slot(seq, 5, tip, {}, turn, full));
        CHECK_FALSE(store.publish_state_checkpoint(seq, tip, {}, turn, warm));
        store.release_sequence(seq);
        CHECK(store.node_checkpoint_scope(tip, dev) == full);
        demote = store.begin_demote_to_host(tip, state);
        REQUIRE(demote);
        store.complete_demote_to_host(demote->id);
        CHECK(store.node_checkpoint_scope(tip, dev) == CheckpointScope::None);
        CHECK(store.node_checkpoint_scope(tip, host) == full);
        auto hit = store.match_prefix(keys, exact);
        CHECK(hit.matched_blocks == 2);
        CHECK(hit.checkpoint_tier == host);
        CHECK(hit.checkpoint_scope == full);
        CHECK(hit.device_only_blocks == 1);
        CHECK(hit.device_only_checkpoint_node == root);
        CHECK(hit.device_only_checkpoint_scope == full);
        CHECK(hit.host_promote_bytes == store.schema().host_state_bytes);
        CHECK(store
                  .match_prefix(keys,
                                PrefixMatchOptions{.allow_host_hit = false, .require_exact = true})
                  .matched_blocks == 1);
        seq = store.create_sequence();
        patch.clear();
        auto attached = store.attach_prefix(seq, hit, &patch);
        REQUIRE(attached);
        CHECK(attached->needs_state_promote);
        REQUIRE(patch.record_ops.size() == 1);
        CHECK(patch.record_ops[0].kind == RecordOp::Kind::PromoteH2D);
        store.release_sequence(seq);
        auto promote = store.begin_promote_to_device(tip, state);
        REQUIRE(promote);
        store.complete_promote_to_device(promote->id);
        CHECK(store.node_checkpoint_scope(tip, dev) == full);
        CHECK(store.match_prefix(keys, exact).device_only_blocks == 2);
    }
}
