#include "ninfer/context/arena.h"
#include "ninfer/context/schema.h"

#include <doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::context;

// Real geometry profiles derived from the 4 mainline models.
// Note: conv streams (1.4-2.5 MiB total) and small metadata stay contiguous (slot_groups=1) so
// ReplayFold kernels keep a single layer_stride and transfers stay single-DMA/RDMA.
// Large 60-96 MiB recurrent/SWA states use coarse multi-layer groups (~12-16 MiB/group) or
// contiguous single-slot layouts depending on operator vs fragmentation trade-offs.
ContextSchema make_qwen4_schema() {
    ContextSchema s;
    s.streams = {
        {"qsa_kv_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 10ULL * 2 * 4 * 64 * 128 * 1, 256},
        {"qsa_kv_scale", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 10ULL * 2 * 4 * 64 * 1 * 1, 256},
        {"qsa_index", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 10ULL * 2 * 16 * 128 * 2, 256},
        // 30 GDN layers grouped into 5 coarse groups of 6 layers (12 MiB/group).
        {"gdn_recurrent", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 5, 6ULL * 32 * 128 * 128 * 4, 256},
        // All 30 GDN conv layers stay contiguous (1.41 MiB total).
        {"gdn_conv", StreamKind::FixedSlot, Residency::MustResident, Persistence::DurableCheckpoint,
         0, 1, 30ULL * 8192 * 3 * 2, 256},
        {"small_meta", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 1, 32ULL * 1024, 256},
        {"dflash2_cyclic", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable,
         0, 1, 4ULL * 2 * 8 * 256 * 128 * 2, 256},
    };
    return s;
}

ContextSchema make_glm5next_schema() {
    ContextSchema s;
    s.streams = {
        {"mla_latent_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 36ULL * 64 * 576 * 1, 256},
        {"mla_latent_scale", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 36ULL * 64 * 5 * 1, 256},
        {"mla_index_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 36ULL * 64 * 128 * 2, 256},
        // 36 KDA layers grouped into 6 coarse groups of 6 layers (12 MiB/group).
        {"kda_recurrent", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 6, 6ULL * 32 * 128 * 128 * 4, 256},
        // All 36 KDA conv layers stay contiguous (2.53 MiB total).
        {"kda_conv", StreamKind::FixedSlot, Residency::MustResident, Persistence::DurableCheckpoint,
         0, 1, 36ULL * 12288 * 3 * 2, 256},
        {"kpool_meta", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 1, 48ULL * 1024, 256},
    };
    return s;
}

ContextSchema make_qwen3_5_schema() {
    ContextSchema s;
    s.streams = {
        {"full_kv_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 16ULL * 2 * 4 * 64 * 256 * 2, 256},
        // 48 GDN layers grouped into 6 coarse groups of 8 layers (16 MiB/group).
        {"gdn_recurrent", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 6, 8ULL * 32 * 128 * 128 * 4, 256},
        // All 48 GDN conv layers stay contiguous (2.25 MiB total).
        {"gdn_conv", StreamKind::FixedSlot, Residency::MustResident, Persistence::DurableCheckpoint,
         0, 1, 48ULL * 8192 * 3 * 2, 256},
        {"continuation_meta", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 1, 16ULL * 1024, 256},
        {"dflash2_local", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable,
         0, 1, 4ULL * 2 * 4 * 256 * 256 * 2, 256},
    };
    return s;
}

ContextSchema make_inkling2_schema() {
    ContextSchema s;
    s.streams = {
        {"full_kv_data", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 64, 1, 8ULL * 2 * 8 * 64 * 128 * 2, 256},
        // 24 SWA layers grouped into 6 coarse groups of 4 layers (16 MiB/group).
        {"swa_cyclic_kv", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 6, 4ULL * 2 * 8 * 1024 * 128 * 2, 256},
        {"short_conv_meta", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::DurableCheckpoint, 0, 1, 64ULL * 1024, 256},
        {"dspark_hint", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable, 0,
         1, 2ULL * 2 * 8 * 512 * 128 * 2, 256},
    };
    return s;
}

TEST_CASE("ContextSchema achieves < 3% memory-weighted waste across all 4 mainline models") {
    const std::vector<std::pair<const char*, ContextSchema>> models{
        {"qwen4", make_qwen4_schema()},
        {"glm5next", make_glm5next_schema()},
        {"qwen3_5", make_qwen3_5_schema()},
        {"inkling2", make_inkling2_schema()},
    };

    // Representative serving footprint: 2,048 paged blocks (128K cached tokens) + 32 states.
    constexpr std::size_t kPagedBlocks = 2048;
    constexpr std::size_t kFixedStates = 32;
    constexpr std::size_t kWarmHints   = 8;

    for (const auto& [name, schema] : models) {
        CAPTURE(name);
        const auto compiled = compile_schema(schema);
        CHECK(compiled.block_tokens == 64);
        CHECK(compiled.has_durable_fixed_state);
        CHECK_FALSE(compiled.has_sparse_demand_paged);
        CHECK(compiled.kv_abi_fingerprint != ninfer::Hash128{});

        std::size_t total_payload_bytes = 0;
        std::size_t total_slab_bytes    = 0;

        for (const auto& stream : compiled.streams) {
            CAPTURE(stream.spec.name);
            CAPTURE(stream.stride_bytes);
            CAPTURE(stream.slab_chunks);
            CAPTURE(stream.slots_per_slab);
            CHECK(stream.slots_per_slab >= 1);
            CHECK(stream.slab_chunks >= 1);

            const std::size_t objects =
                stream.spec.kind == StreamKind::PagedHistory
                    ? kPagedBlocks
                    : (stream.spec.kind == StreamKind::FixedSlot ? kFixedStates : kWarmHints);
            const std::size_t needed_slots = objects * stream.spec.slot_groups;
            const std::size_t slabs =
                (needed_slots + stream.slots_per_slab - 1) / stream.slots_per_slab;
            total_payload_bytes += needed_slots * stream.stride_bytes;
            total_slab_bytes += slabs * stream.slab_bytes;

            // Dominant PagedHistory streams must individually pack cleanly (< 3% waste).
            if (stream.spec.kind == StreamKind::PagedHistory) {
                CHECK(stream.internal_waste_ratio < 0.03);
            }
        }

        const double weighted_waste = static_cast<double>(total_slab_bytes - total_payload_bytes) /
                                      static_cast<double>(total_slab_bytes);
        CAPTURE(weighted_waste);
        CHECK(weighted_waste < 0.03);
    }

    // Also verify whole-model contiguous recurrent state (slot_groups=1, >16 MiB fallback) packs
    // cleanly with 0% internal waste when operators prefer a single contiguous StateImage.
    ContextSchema single_blob           = make_qwen4_schema();
    single_blob.streams[3].slot_groups  = 1;
    single_blob.streams[3].record_bytes = 30ULL * 32 * 128 * 128 * 4; // 60 MiB contiguous
    const auto compiled_blob            = compile_schema(single_blob);
    CHECK(compiled_blob.streams[3].slab_chunks == 30);
    CHECK(compiled_blob.streams[3].slots_per_slab == 1);
    CHECK(compiled_blob.streams[3].internal_waste_ratio == doctest::Approx(0.0));
}

TEST_CASE(
    "ContextSchema supports Data/Scale split, layer sharing, SparseDemand, and ABI fingerprint") {
    ContextSchema custom;
    custom.streams = {
        {"kv_768k", StreamKind::PagedHistory, Residency::MustResident,
         Persistence::DurableCheckpoint, 32, 1, 768ULL * 1024, 256},
        {"sparse_cold_kv", StreamKind::PagedHistory, Residency::SparseDemand,
         Persistence::DurableCheckpoint, 32, 1, 256ULL * 1024, 256},
        {"bounded_swa", StreamKind::FixedSlot, Residency::MustResident,
         Persistence::ExactBoundedReplay, 0, 1, 512ULL * 1024, 256, 128},
    };
    custom.logical_layer_to_stream = {0, 0, 1, 0};

    const auto compiled = compile_schema(custom);
    CHECK(compiled.block_tokens == 32);
    CHECK(compiled.streams[0].slab_chunks == 3);
    CHECK(compiled.streams[0].slots_per_slab == 8);
    CHECK(compiled.streams[0].internal_waste_ratio == doctest::Approx(0.0));
    CHECK(compiled.has_sparse_demand_paged);
    CHECK_FALSE(compiled.has_durable_fixed_state);
    CHECK(compiled.max_exact_replay_tokens == 128);
    CHECK(compiled.device_paged_bytes_per_block == 768ULL * 1024);
    CHECK(compiled.host_paged_bytes_per_block == (768ULL + 256ULL) * 1024);
    CHECK(compiled.host_fixed_bytes_per_state == 0);

    auto altered = custom;
    altered.streams[0].record_bytes += 256;
    CHECK(compile_schema(altered).kv_abi_fingerprint != compiled.kv_abi_fingerprint);

    auto altered_map                       = custom;
    altered_map.logical_layer_to_stream[3] = 1;
    CHECK(compile_schema(altered_map).kv_abi_fingerprint != compiled.kv_abi_fingerprint);

    CHECK_THROWS_AS((void)compile_schema(ContextSchema{}), std::invalid_argument);

    ContextSchema bad_block_tokens           = custom;
    bad_block_tokens.streams[1].block_tokens = 64;
    CHECK_THROWS_AS((void)compile_schema(bad_block_tokens), std::invalid_argument);

    ContextSchema bad_replay                     = custom;
    bad_replay.streams[2].exact_receptive_tokens = 0;
    CHECK_THROWS_AS((void)compile_schema(bad_replay), std::invalid_argument);

    ContextSchema bad_layer = custom;
    bad_layer.logical_layer_to_stream.push_back(99);
    CHECK_THROWS_AS((void)compile_schema(bad_layer), std::invalid_argument);
}

TEST_CASE("ChunkArena bidirectional allocation crosses word boundaries and detects double free") {
    ChunkArena arena(135ULL * kChunkBytes);
    CHECK(arena.total_chunks() == 135);
    CHECK(arena.free_chunks() == 135);
    CHECK(arena.largest_contiguous_chunks() == 135);

    const auto low1 = arena.alloc_low(3);
    REQUIRE(low1.has_value());
    CHECK(low1->start == 0);
    CHECK(low1->count == 3);

    const auto high1 = arena.alloc_high(5);
    REQUIRE(high1.has_value());
    CHECK(high1->start == 130);
    CHECK(high1->count == 5);

    const auto low_cross = arena.alloc_low(65);
    REQUIRE(low_cross.has_value());
    CHECK(low_cross->start == 3);
    CHECK(low_cross->count == 65);

    const auto high_cross = arena.alloc_high(60);
    REQUIRE(high_cross.has_value());
    CHECK(high_cross->start == 70);
    CHECK(high_cross->count == 60);

    CHECK(arena.free_chunks() == 2);
    CHECK(arena.largest_contiguous_chunks() == 2);
    CHECK_FALSE(arena.alloc_low(3).has_value());
    const auto last = arena.alloc_high(2);
    REQUIRE(last.has_value());
    CHECK(last->start == 68);
    CHECK(arena.free_chunks() == 0);
    CHECK(arena.peak_used_chunks() == 135);

    arena.free(*low1);
    CHECK_THROWS_AS(arena.free(*low1), std::logic_error);
    arena.free(*low_cross);
    arena.free(*last);
    arena.free(*high_cross);
    arena.free(*high1);
    CHECK(arena.free_chunks() == 135);
    CHECK(arena.largest_contiguous_chunks() == 135);
}

TEST_CASE("SlabPool shares ChunkArena bidirectionally and returns empty slabs cleanly") {
    const auto schema = compile_schema(make_qwen4_schema());
    // 25 chunks = 50 MiB shared by PagedHistory (low, 5 chunks) and FixedSlot (high, 6
    // chunks/slot).
    ChunkArena arena(25ULL * kChunkBytes);
    SlabPool paged_pool(arena, schema.streams[0], false);
    SlabPool fixed_pool(arena, schema.streams[3], true);

    std::vector<SlotRef> paged_slots;
    std::vector<SlotRef> fixed_slots;

    for (std::uint32_t i = 0; i < schema.streams[0].slots_per_slab; ++i) {
        auto s = paged_pool.allocate();
        REQUIRE(s.has_value());
        paged_slots.push_back(*s);
    }
    CHECK(paged_pool.active_slabs() == 1);
    CHECK(paged_slots.front().byte_offset == 0);

    while (auto s = fixed_pool.allocate()) { fixed_slots.push_back(*s); }
    const std::uint32_t remaining = arena.total_chunks() - schema.streams[0].slab_chunks;
    CHECK(fixed_slots.size() == remaining / schema.streams[3].slab_chunks);
    CHECK(fixed_slots.front().byte_offset ==
          (arena.total_chunks() - schema.streams[3].slab_chunks) * kChunkBytes);

    const auto victim = fixed_slots.back();
    fixed_pool.free(victim);
    CHECK_THROWS_AS(fixed_pool.free(victim), std::logic_error);
    fixed_slots.pop_back();

    for (auto s : fixed_slots) fixed_pool.free(s);
    for (auto s : paged_slots) paged_pool.free(s);
    CHECK(paged_pool.active_slabs() == 0);
    CHECK(fixed_pool.active_slabs() == 0);
    CHECK(arena.free_chunks() == arena.total_chunks());
    CHECK(arena.largest_contiguous_chunks() == arena.total_chunks());
}

} // namespace
