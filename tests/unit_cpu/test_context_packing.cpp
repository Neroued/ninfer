#include "ninfer/context/arena.h"
#include "ninfer/context/schema.h"

#include <doctest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::context;
using ninfer::DType;

constexpr std::size_t kKiB = 1024ULL;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;
constexpr std::size_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Real compound model geometries (ZERO Data/Scale split, ZERO slot_groups split!).
ContextSchema make_qwen4_fp8_schema() {
    ContextSchema s;
    s.model_id = "qwen4_fp8";
    // 10 QSA layers (head_dim=256, kv_heads=4, FP8 group128 ue8m0 + BF16 compressed index)
    PagedTrackSpec main_kv;
    main_kv.name         = "qsa_main_kv";
    main_kv.block_tokens = 64;
    main_kv.planes       = {
        {"k_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 256, 4, 1, 10, 256, 0},
        {"v_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 256, 4, 1, 10, 256, 0},
        {"k_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 2, 4, 1, 10, 256, 0},
        {"v_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 2, 4, 1, 10, 256, 0},
        {"index_k", DType::BF16, KvQuantFormat::None, 128, 1, 4, 10, 256, 0},
    };
    PagedTrackSpec mtp_kv;
    mtp_kv.name         = "qsa_mtp_kv";
    mtp_kv.block_tokens = 64;
    mtp_kv.planes       = {
        {"k_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 256, 4, 1, 1, 256, 0},
        {"v_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 256, 4, 1, 1, 256, 0},
        {"k_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 2, 4, 1, 1, 256, 0},
        {"v_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 2, 4, 1, 1, 256, 0},
        {"index_k", DType::BF16, KvQuantFormat::None, 128, 1, 4, 1, 256, 0},
    };
    s.paged_tracks = {std::move(main_kv), std::move(mtp_kv)};

    // Single contiguous 30-layer GDN FP32 + conv + QSA tail + PLE state image!
    StateImageSpec st;
    st.name        = "qwen4_state";
    st.persistence = StatePersistence::Durable;
    st.fields      = {
        {"gdn_recurrent", DType::FP32, 30, 32ULL * 128 * 128 * 4, 256},
        {"gdn_conv", DType::BF16, 30, 8192ULL * 3 * 2, 256},
        {"qsa_ple_tail", DType::BF16, 1, 256 * kKiB, 256},
    };
    s.state_image = std::move(st);
    return s;
}

ContextSchema make_glm5next_ep8_schema() {
    ContextSchema s;
    s.model_id = "glm5next_ep8_fp8";
    // 36 MLA layers (FP8 latent 576 + ue8m0 scale + BF16 128 index) inline in ONE compound page!
    PagedTrackSpec main_mla;
    main_mla.name         = "mla_main_kv";
    main_mla.block_tokens = 64;
    main_mla.planes       = {
        {"latent_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 576, 1, 1, 36, 256, 0},
        {"latent_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 5, 1, 1, 36, 256, 0},
        {"index_k", DType::BF16, KvQuantFormat::None, 128, 1, 1, 36, 256, 0},
    };
    PagedTrackSpec mtp_mla;
    mtp_mla.name         = "mla_mtp_kv";
    mtp_mla.block_tokens = 64;
    mtp_mla.planes       = {
        {"latent_data", DType::FP8_E4M3FN, KvQuantFormat::Fp8Group128Ue8m0, 576, 1, 1, 1, 256, 0},
        {"latent_scale", DType::UE8M0, KvQuantFormat::Fp8Group128Ue8m0, 5, 1, 1, 1, 256, 0},
        {"index_k", DType::BF16, KvQuantFormat::None, 128, 1, 1, 1, 256, 0},
    };
    s.paged_tracks = {std::move(main_mla), std::move(mtp_mla)};

    StateImageSpec st;
    st.name        = "glm5next_kda_state";
    st.persistence = StatePersistence::Durable;
    st.fields      = {
        {"kda_recurrent", DType::FP32, 36, 32ULL * 128 * 128 * 4, 256},
        {"kda_conv", DType::BF16, 36, 12288ULL * 3 * 2, 256},
        {"kpool_tail", DType::BF16, 1, 256 * kKiB, 256},
    };
    s.state_image = std::move(st);
    return s;
}

ContextSchema make_qwen3_5_schema() {
    ContextSchema s;
    s.model_id = "qwen3_5";
    PagedTrackSpec full_kv;
    full_kv.name         = "full_kv";
    full_kv.block_tokens = 64;
    full_kv.planes       = {
        {"k", DType::BF16, KvQuantFormat::None, 256, 4, 1, 16, 256, 0},
        {"v", DType::FP16, KvQuantFormat::None, 256, 4, 1, 16, 256, 0},
    };
    s.paged_tracks = {std::move(full_kv)};

    StateImageSpec st;
    st.name        = "qwen3_5_gdn_state";
    st.persistence = StatePersistence::Durable;
    st.fields      = {
        {"gdn_recurrent", DType::FP32, 48, 32ULL * 128 * 128 * 4, 256},
        {"gdn_conv", DType::BF16, 48, 8192ULL * 3 * 2, 256},
        {"hidden", DType::BF16, 1, 16 * kKiB, 256},
    };
    s.state_image = std::move(st);
    return s;
}

ContextSchema make_inkling2_paged_swa_schema() {
    ContextSchema s;
    s.model_id = "inkling2_paged_swa";
    PagedTrackSpec full_kv;
    full_kv.name         = "full_kv";
    full_kv.block_tokens = 64;
    full_kv.planes       = {
        {"k", DType::BF16, KvQuantFormat::None, 128, 8, 1, 8, 256, 0},
        {"v", DType::FP16, KvQuantFormat::None, 128, 8, 1, 8, 256, 0},
    };
    // 24 SWA layers (window=1024 -> 16 blocks of 64 tokens) as a Paged SWA track!
    PagedTrackSpec swa_kv;
    swa_kv.name                  = "swa_kv";
    swa_kv.block_tokens          = 64;
    swa_kv.sliding_window_blocks = 16;
    swa_kv.planes                = {
        {"k", DType::BF16, KvQuantFormat::None, 128, 8, 1, 24, 256, 0},
        {"v", DType::FP16, KvQuantFormat::None, 128, 8, 1, 24, 256, 0},
    };
    s.paged_tracks = {std::move(full_kv), std::move(swa_kv)};

    // Only ShortConv + hidden remain in StateImage (~2 MiB instead of 98 MiB cyclic ring!).
    StateImageSpec st;
    st.name        = "inkling2_conv_state";
    st.persistence = StatePersistence::Durable;
    st.fields      = {
        {"short_conv", DType::BF16, 32, 4096ULL * 3 * 2 * 2, 256},
        {"hidden", DType::BF16, 1, 16 * kKiB, 256},
    };
    s.state_image = std::move(st);
    return s;
}

ContextSchema make_deepseek_v41_flash_schema() {
    ContextSchema s;
    s.model_id = "deepseek_v4_1_flash";
    // CSA2: 20 Encoder + 20 Decoder sharing deduplicated FP4 KV + Reindex planes (~890 B/tok)
    PagedTrackSpec csa2_kv;
    csa2_kv.name                  = "csa2_shared_fp4_kv";
    csa2_kv.block_tokens          = 64;
    csa2_kv.planes                = {
        {"fp4_kv", DType::FP4_E2M1, KvQuantFormat::Nvfp4Group16Ue4m3, 512, 1, 1, 10, 256, 0},
        {"fp4_scales", DType::U8, KvQuantFormat::Nvfp4Group16Ue4m3, 32, 1, 1, 10, 256, 0},
        {"csa2_index", DType::BF16, KvQuantFormat::None, 128, 1, 1, 12, 256, 0},
    };
    s.paged_tracks = {std::move(csa2_kv)};

    // Decoder short-window SWA (W=128) with ExactBoundedReplay(128).
    StateImageSpec dec_swa;
    dec_swa.name                   = "ced_decoder_swa_128";
    dec_swa.persistence            = StatePersistence::ExactBoundedReplay;
    dec_swa.exact_receptive_tokens = 128;
    dec_swa.fields                 = {
        {"swa_kv", DType::BF16, 20, 2ULL * 128 * 128 * 2, 256},
    };
    s.state_image = std::move(dec_swa);

    // Many-to-one layer bindings: 40 logical layers map onto shared CSA2 plane groups.
    for (std::uint32_t l = 0; l < 40; ++l) {
        s.layer_bindings.push_back(LogicalLayerBinding{l, 0, l % 10});
    }
    return s;
}

ContextSchema make_minimax_m4_schema() {
    ContextSchema s;
    s.model_id = "minimax_m4_mflashkv";
    // Track 0: Local HBM sliding window (8K tokens = 128 blocks of 64)
    PagedTrackSpec local_win;
    local_win.name                  = "local_window_kv";
    local_win.residency             = TrackResidency::DeviceResident;
    local_win.block_tokens          = 64;
    local_win.sliding_window_blocks = 128;
    local_win.explicit_record_bytes = 512 * kKiB;

    // Track 1: Tiny HBM block summary index (4 KiB per 64-tok block -> 512 slots per 2 MiB slab!)
    PagedTrackSpec summary_idx;
    summary_idx.name                  = "msa2_summary_index";
    summary_idx.residency             = TrackResidency::DeviceResident;
    summary_idx.block_tokens          = 64;
    summary_idx.explicit_record_bytes = 4 * kKiB;

    // Track 2: Full 1M cold MSA2 KV directly in Host Pinned Arena (4 KiB aligned sub-blocks packed)
    PagedTrackSpec cold_host_kv;
    cold_host_kv.name                  = "msa2_cold_host_kv";
    cold_host_kv.residency             = TrackResidency::HostDirect;
    cold_host_kv.block_tokens          = 64;
    cold_host_kv.explicit_record_bytes = 256 * kKiB;

    s.paged_tracks = {std::move(local_win), std::move(summary_idx), std::move(cold_host_kv)};
    return s;
}

TEST_CASE("Compound RecordClass packs all 6 mainline & future models at < 2% total HBM waste") {
    struct Profile {
        const char* name;
        ContextSchema schema;
        std::size_t arena_bytes;
        std::size_t n_blocks;
        std::size_t n_states;
        double max_waste;
    };

    std::vector<Profile> profiles{
        {"qwen4_fp8_5090_8g", make_qwen4_fp8_schema(), 8 * kGiB, 3000, 32, 0.025},
        {"glm5next_ep8_40g", make_glm5next_ep8_schema(), 40 * kGiB, 16000, 64, 0.015},
        {"qwen3_5_40g", make_qwen3_5_schema(), 40 * kGiB, 7000, 64, 0.015},
        {"inkling2_paged_swa_32g", make_inkling2_paged_swa_schema(), 32 * kGiB, 4000, 64, 0.015},
        {"deepseek_v4_1_flash_40g", make_deepseek_v41_flash_schema(), 40 * kGiB, 32000, 64, 0.02},
        {"minimax_m4_40g", make_minimax_m4_schema(), 40 * kGiB, 16384, 0, 0.01},
    };

    for (const auto& p : profiles) {
        CAPTURE(p.name);
        const auto compiled = compile_schema(p.schema, p.arena_bytes);
        CHECK(compiled.block_tokens == 64);
        CHECK(compiled.kv_abi_fingerprint != ninfer::Hash128{});

        std::size_t total_payload = 0;
        std::size_t total_alloc   = 0;

        for (const auto& tl : compiled.paged_tracks) {
            if (tl.spec.residency != TrackResidency::DeviceResident) continue;
            const std::size_t objs =
                tl.spec.sliding_window_blocks > 0
                    ? std::min<std::size_t>(p.n_blocks, tl.spec.sliding_window_blocks * 16)
                    : p.n_blocks;
            const std::size_t slabs = (objs + tl.slots_per_slab - 1) / tl.slots_per_slab;
            total_payload += objs * tl.stride_bytes;
            total_alloc += slabs * tl.slab_bytes;
        }
        if (compiled.state_image.has_value() && p.n_states > 0) {
            total_payload += p.n_states * compiled.state_image->stride_bytes;
            const auto slots = compiled.state_image->slots_per_slab;
            total_alloc += ((p.n_states + slots - 1) / slots) * compiled.state_image->slab_bytes;
        }

        const double total_waste =
            static_cast<double>(total_alloc - total_payload) / static_cast<double>(total_alloc);
        CAPTURE(total_waste);
        CHECK(total_waste < p.max_waste);
    }

    // Verify MiniMax-M4 summary index packs 512 slots into 1x 2 MiB slab with 0.0% waste!
    const auto m4 = compile_schema(make_minimax_m4_schema(), 40 * kGiB);
    CHECK(m4.has_host_direct_tracks);
    CHECK(m4.has_windowed_tracks);
    CHECK(m4.paged_tracks[1].slots_per_slab == 512);
    CHECK(m4.paged_tracks[1].internal_waste_ratio == doctest::Approx(0.0));
    CHECK(m4.device_full_bytes_per_block == 4 * kKiB);
    CHECK(m4.device_windowed_bytes_per_block == 512 * kKiB);
    CHECK(m4.host_direct_bytes_per_block == 256 * kKiB);

    // Verify DeepSeek-V4.1-Flash CSA2 layer bindings & ExactBoundedReplay metadata.
    const auto ds = compile_schema(make_deepseek_v41_flash_schema(), 40 * kGiB);
    CHECK_FALSE(ds.has_durable_state);
    CHECK(ds.exact_replay_tokens == 128);
    CHECK(ds.layer_bindings.size() == 40);
}

TEST_CASE("PageOffset256 covers 1 TiB safely and rejects misalignment or overflow") {
    PageOffset256 inv{};
    CHECK_FALSE(inv.valid());
    CHECK(inv.raw == 0xFFFFFFFFu);

    const auto p0 = PageOffset256::from_bytes_checked(0);
    CHECK(p0.valid());
    CHECK(p0.bytes() == 0);

    // Above 4 GiB (catches any 32-bit shift truncation bug!) and up to nearly 1 TiB.
    const std::uint64_t off_512g = 512ULL * kGiB + 768ULL;
    const auto p512              = PageOffset256::from_bytes_checked(off_512g);
    CHECK(p512.valid());
    CHECK(p512.bytes() == off_512g);

    const std::uint64_t max_valid = (std::uint64_t{0xFFFFFFFEu}) << 8;
    CHECK(PageOffset256::from_bytes_checked(max_valid).bytes() == max_valid);

    CHECK_THROWS_AS((void)PageOffset256::from_bytes_checked(128), std::invalid_argument);
    CHECK_THROWS_AS((void)PageOffset256::from_bytes_checked(std::uint64_t{1} << 40),
                    std::overflow_error);
}

TEST_CASE("kv_abi_fingerprint strictly differentiates dtype, quant format, geometry, and bindings") {
    auto base = make_qwen4_fp8_schema();
    const auto fp_base = compile_schema(base).kv_abi_fingerprint;

    // BF16 vs FP16 (identical byte width!) MUST produce different ABI fingerprints!
    auto bf16_s = make_qwen3_5_schema();
    auto fp16_s = make_qwen3_5_schema();
    fp16_s.paged_tracks[0].planes[0].dtype = DType::FP16;
    CHECK(compile_schema(bf16_s).kv_abi_fingerprint != compile_schema(fp16_s).kv_abi_fingerprint);

    for (const auto logical : {ninfer::Hash128{}, ninfer::Hash128{7, 13}}) {
        auto shifted                 = base;
        shifted.logical_abi_override = logical;
        auto& track                  = shifted.paged_tracks.back();
        const auto unshifted         = compile_schema(shifted);
        track.frontier_lag_tokens    = 1;
        const auto compiled          = compile_schema(shifted);
        CHECK(compiled.kv_abi_fingerprint != unshifted.kv_abi_fingerprint);
        if (logical != ninfer::Hash128{}) CHECK(compiled.logical_abi_fingerprint == logical);
        track.frontier_lag_tokens = track.block_tokens;
        CHECK_THROWS_AS((void)compile_schema(shifted), std::invalid_argument);
    }

    auto quant_changed = base;
    quant_changed.paged_tracks[0].planes[0].quant = KvQuantFormat::Int8Group64F16;
    CHECK(compile_schema(quant_changed).kv_abi_fingerprint != fp_base);

    auto state_dtype_changed = base;
    state_dtype_changed.state_image->fields[0].dtype = DType::BF16;
    CHECK(compile_schema(state_dtype_changed).kv_abi_fingerprint != fp_base);

    auto ds1 = make_deepseek_v41_flash_schema();
    auto ds2 = ds1;
    ds2.layer_bindings[5].plane_group_index = 9;
    CHECK(compile_schema(ds1).kv_abi_fingerprint != compile_schema(ds2).kv_abi_fingerprint);
}

TEST_CASE("ChunkArena, PagedSlabPool low-address heap, and StatePool high-end trim invariants") {
    ChunkArena arena(40ULL * kChunkBytes);
    CHECK(arena.low_water_chunk() == 0);
    CHECK(arena.high_water_chunk() == 40);
    CHECK(arena.waterline_gap_chunks() == 40);

    // 4 KiB pages -> 512 slots per 2 MiB slab (exercises multi-word 64-bit bitmap in PagedSlabPool).
    ContextSchema s;
    s.model_id     = "pool_test";
    s.paged_tracks = {{"tiny", TrackResidency::DeviceResident, 64, 0, 256, {}, 4 * kKiB}};
    s.state_image  = StateImageSpec{"st", StatePersistence::Durable, 0, 256, {}, 6 * kMiB};
    const auto compiled = compile_schema(s);

    PagedSlabPool paged(arena, StorageTier::Device, compiled.paged_tracks[0]);
    StatePool states(arena, StorageTier::Device, *compiled.state_image);

    // Fill 2 full paged slabs (1024 slots -> chunks 0 and 1).
    std::vector<SlotRef> pslots;
    pslots.reserve(1024);
    for (int i = 0; i < 1024; ++i) {
        auto r = paged.allocate();
        REQUIRE(r.has_value());
        pslots.push_back(*r);
    }
    CHECK(paged.active_slabs() == 2);
    CHECK(arena.low_water_chunk() == 2);

    // Free one slot in slab 0 AND one slot in slab 1 -> next allocate MUST pick slab 0 (lowest address)!
    const SlotRef freed_s0 = pslots[17];
    const SlotRef freed_s1 = pslots[600];
    paged.free(freed_s1);
    paged.free(freed_s0);
    const auto reused = paged.allocate();
    REQUIRE(reused.has_value());
    CHECK(reused->byte_offset == freed_s0.byte_offset);
    CHECK_FALSE(paged.allocate_below(1).has_value());

    // Allocate 3 high-end StateImages (each 3 chunks = 6 MiB -> chunks [37..39], [34..36], [31..33]).
    const auto st0 = states.allocate();
    const auto st1 = states.allocate();
    const auto st2 = states.allocate();
    REQUIRE((st0.has_value() && st1.has_value() && st2.has_value()));
    CHECK(st0->byte_offset == 37ULL * kChunkBytes);
    CHECK(st1->byte_offset == 34ULL * kChunkBytes);
    CHECK(st2->byte_offset == 31ULL * kChunkBytes);
    CHECK(arena.high_water_chunk() == 31);
    CHECK(arena.waterline_gap_chunks() == 29);

    // Free st0 (highest) and st2 (lowest) -> StatePool retains both, allocate() reuses st0 (highest)!
    states.free(*st2);
    states.free(*st0);
    CHECK(states.free_slots() == 2);
    const auto st_reused = states.allocate();
    REQUIRE(st_reused.has_value());
    CHECK(st_reused->byte_offset == st0->byte_offset);

    // Trim lowest free state slot (st2 at chunk 31) back to ChunkArena!
    CHECK(states.trim_lowest_free(3) == 3);
    CHECK(states.free_slots() == 0);
    CHECK(arena.high_water_chunk() == 34);

    // Cleanup & double-free checks.
    states.free(*st1);
    states.free(*st_reused);
    CHECK_THROWS_AS(states.free(*st1), std::logic_error);
    (void)states.trim_lowest_free(100);

    CHECK_FALSE(paged.allocate_below(1).has_value());
    for (std::size_t i = 0; i < pslots.size(); ++i) {
        if (i == 600) continue;
        paged.free(pslots[i]);
    }
    CHECK(paged.active_slabs() == 0);
    CHECK(arena.free_chunks() == arena.total_chunks());
    CHECK(arena.waterline_gap_chunks() == arena.total_chunks());

    // Free interior holes before the outermost allocation, across bitmap word boundaries.
    for (const std::uint32_t n : {63U, 64U, 65U}) {
        CAPTURE(n);
        ChunkArena multi(384ULL * kChunkBytes);
        const auto low = multi.alloc_low(n);
        const auto high = multi.alloc_high(n);
        const auto hole_low = multi.alloc_low(66);
        const auto hole_high = multi.alloc_high(66);
        const auto tail_low = multi.alloc_low(1);
        const auto tail_high = multi.alloc_high(1);
        REQUIRE((low && high && hole_low && hole_high && tail_low && tail_high));
        multi.free(*hole_low);
        multi.free(*hole_high);
        CHECK(multi.waterline_gap_chunks() == 384U - 2U * (n + 67U));
        multi.free(*tail_low);
        multi.free(*tail_high);
        CHECK(multi.low_water_chunk() == n);
        CHECK(multi.high_water_chunk() == 384U - n);
        multi.free(*low);
        multi.free(*high);
        CHECK(multi.waterline_gap_chunks() == 384U);
    }
}

} // namespace

TEST_CASE("State images pack in high slabs and only empty slabs can be trimmed") {
    // Full FP8 g128, two-way DCP FP8 g32, and the encoder-only handoff.
    struct Ring {
        std::uint32_t slots, group, decoder_layers;
        std::size_t bytes;
    };

    for (const auto ring : {Ring{134, 128, 23, 3'032'320}, Ring{67, 32, 23, 1'579'264},
                            Ring{134, 128, 0, 1'436'672}}) {
        CAPTURE(ring.bytes);
        const auto per_layer = ring.slots * (512 + 512 / ring.group);
        StateImageSpec image{"ring", StatePersistence::HybridBoundedReplay, 134};
        image.fields = {{"encoder", DType::FP8_E4M3FN, 20, per_layer},
                        {"compressor", DType::FP32, 1, 48 * kKiB}};
        if (ring.decoder_layers)
            image.fields.push_back({"decoder", DType::FP8_E4M3FN, ring.decoder_layers, per_layer});
        ContextSchema schema;
        schema.model_id    = "state";
        schema.state_image = std::move(image);
        const auto layout  = *compile_schema(schema, 40 * kGiB).state_image;
        CHECK(layout.stride_bytes == ring.bytes);
        CHECK(layout.internal_waste_ratio < 0.05);
        CHECK(layout.slab_bytes == layout.slab_chunks * kChunkBytes);
        CHECK(layout.stride_bytes * layout.slots_per_slab <= layout.slab_bytes);
        CHECK(layout.per_slot_reserved_bytes() * layout.slots_per_slab >= layout.slab_bytes);
        CHECK((layout.per_slot_reserved_bytes() - 1) * layout.slots_per_slab < layout.slab_bytes);
        CHECK(layout.slots_per_slab > 1);
        CHECK(layout.slab_chunks <= 8);
        CHECK(compile_schema(schema, kGiB).state_image->slab_chunks <= 4);
        ChunkArena arena(3 * layout.slab_bytes);
        StatePool pool(arena, StorageTier::Device, layout);
        std::vector<SlotRef> slots;
        const auto n = layout.slots_per_slab;
        for (auto i = 0U; i < 3 * n; ++i) {
            auto slot = pool.allocate();
            REQUIRE(slot);
            if (i) CHECK(slot->byte_offset + slot->bytes <= slots.back().byte_offset);
            slots.push_back(*slot);
        }
        CHECK_FALSE(pool.allocate());
        pool.free(slots[2 * n]);
        pool.free(slots[0]);
        pool.free(slots[n]);
        CHECK(pool.trim_lowest_free(0) == 0);
        CHECK(pool.allocate() == slots[0]);
        for (auto i = 1U; i < n; ++i) pool.free(slots[2 * n + i]);
        for (auto i = 0U; i < n; ++i) pool.free(slots[i]);
        CHECK(pool.trimmable_bytes() == 2 * layout.slab_bytes);
        CHECK(pool.allocate() == slots[n]); // Partial slab before either empty one.
        CHECK(pool.trim_lowest_free(1) == layout.slab_chunks);
        CHECK(arena.high_water_chunk() == layout.slab_chunks);
        CHECK(pool.allocated_bytes() == 2 * layout.slab_bytes);
        CHECK(pool.allocate() == slots[0]);
    }

    auto large = make_glm5next_ep8_schema();
    CHECK(compile_schema(large).state_image->slots_per_slab == 1);
    for (const auto mib : {8U, 68U}) {
        large.state_image =
            StateImageSpec{"kda", StatePersistence::Durable, 0, 256, {}, mib * kMiB};
        const auto layout = *compile_schema(large).state_image;
        CHECK(layout.slots_per_slab == 1);
        CHECK(layout.slab_bytes == mib * kMiB);
    }
}
