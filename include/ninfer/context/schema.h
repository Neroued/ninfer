#pragma once

#include "ninfer/context/types.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::context {

// One storage plane packed inline inside a PagedTrack physical page (256B aligned).
struct PlaneDesc {
    std::string name;
    DType dtype                  = DType::BF16;
    KvQuantFormat quant          = KvQuantFormat::None;
    std::uint32_t leading_extent = 0;
    std::uint32_t head_extent    = 1;
    std::uint32_t tokens_per_row = 1;
    std::uint32_t layers         = 1;
    std::size_t alignment        = 256;
    // Optional explicit byte size (overrides geometric derivation when > 0).
    std::size_t explicit_bytes   = 0;
};

// One compound paged KV track (e.g. Main KV, MTP KV, Paged SWA, HostDirect cold KV, Summary Index).
// All planes of a track share ONE physical page record and ONE page table entry.
struct PagedTrackSpec {
    std::string name;
    TrackResidency residency            = TrackResidency::DeviceResident;
    std::uint32_t block_tokens          = 64;
    std::uint32_t sliding_window_blocks = 0; // 0 = full history; > 0 = Paged SWA window in blocks
    std::size_t alignment               = 256;
    std::vector<PlaneDesc> planes{};
    // Convenience size when planes is omitted (still requires positive bytes).
    std::size_t explicit_record_bytes   = 0;
    // Number of trailing tokens by which this track's committed writes lag the main prompt frontier
    // (0 for normal KV/index tracks; 1 for MTP shifted-pair KV/index tracks where pos F-1 depends on token F).
    std::uint32_t frontier_lag_tokens   = 0;
};

// One field packed inside the single contiguous per-sequence StateImage.
struct StateFieldDesc {
    std::string name;
    DType dtype                 = DType::FP32;
    std::uint32_t layers        = 1;
    std::size_t per_layer_bytes = 0;
    std::size_t alignment       = 256;
};

// Single contiguous per-sequence fixed/recurrent StateImage (GDN/KDA/Conv/tail/short-window SWA).
struct StateImageSpec {
    std::string name;
    StatePersistence persistence         = StatePersistence::Durable;
    std::uint32_t exact_receptive_tokens = 0; // Required when persistence == ExactBoundedReplay
    std::size_t alignment                = 256;
    std::vector<StateFieldDesc> fields{};
    std::size_t explicit_image_bytes     = 0;
};

// Many-to-one logical layer -> (paged track, plane group) mapping (e.g. CSA2 Full/Reindex/Reuse).
struct LogicalLayerBinding {
    std::uint32_t logical_layer     = 0;
    std::uint32_t track_id          = 0;
    std::uint32_t plane_group_index = 0;

    friend constexpr bool operator==(LogicalLayerBinding, LogicalLayerBinding) noexcept = default;
};

struct ContextSchema {
    std::string model_id;
    std::uint32_t kv_abi_tag = 0;
    std::vector<PagedTrackSpec> paged_tracks;
    std::optional<StateImageSpec> state_image;
    std::vector<LogicalLayerBinding> layer_bindings;
    // Optional parallelism- & hardware-independent logical ABI hashes populated by L2 models.
    // When logical_abi_override is non-zero, compile_schema() uses it for logical_abi_fingerprint
    // and kv_abi_fingerprint so heterogeneous PP/TP/DP/CP instances share identical PrefixKeys.
    Hash128 logical_abi_override{};
    Hash128 draft_abi_fingerprint{};
};

struct CompiledPlaneLayout {
    PlaneDesc spec;
    std::size_t offset_bytes       = 0;
    std::size_t bytes              = 0;
    std::size_t layer_stride_bytes = 0;
};

struct CompiledPagedTrackLayout {
    std::uint32_t track_id = 0;
    PagedTrackSpec spec;
    std::vector<CompiledPlaneLayout> planes;
    std::size_t record_bytes     = 0;
    std::size_t stride_bytes     = 0;
    std::uint32_t slab_chunks    = 0;
    std::size_t slab_bytes       = 0;
    std::uint32_t slots_per_slab = 0;
    double internal_waste_ratio  = 0.0;
};

struct CompiledStateFieldLayout {
    StateFieldDesc spec;
    std::size_t offset_bytes       = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t total_bytes        = 0;
};

struct CompiledStateImageLayout {
    StateImageSpec spec;
    std::vector<CompiledStateFieldLayout> fields;
    std::size_t image_bytes      = 0;
    std::size_t stride_bytes     = 0;
    std::uint32_t slab_chunks    = 0;
    std::size_t slab_bytes       = 0;
    std::uint32_t slots_per_slab = 1;
    double internal_waste_ratio  = 0.0;

    // Amortized chunk-backed reservation per single StateImage slot (equals slab_bytes when 1 slot/slab).
    [[nodiscard]] constexpr std::size_t per_slot_reserved_bytes() const noexcept {
        return slots_per_slab > 1U ? ((slab_bytes + slots_per_slab - 1U) / slots_per_slab)
                                   : slab_bytes;
    }
};

struct CompiledContextSchema {
    std::string model_id;
    std::uint32_t kv_abi_tag   = 0;
    std::uint32_t block_tokens = 0;
    std::vector<CompiledPagedTrackLayout> paged_tracks;
    std::optional<CompiledStateImageLayout> state_image;
    std::vector<LogicalLayerBinding> layer_bindings;

    std::size_t device_full_bytes_per_block     = 0;
    std::size_t device_windowed_bytes_per_block = 0;
    std::size_t device_paged_bytes_per_block    = 0; // full + windowed
    std::size_t host_direct_bytes_per_block     = 0;
    std::size_t host_paged_bytes_per_block      = 0; // all paged tracks on Host
    std::size_t device_state_bytes              = 0;
    std::size_t host_state_bytes                = 0;

    bool has_durable_state            = false;
    bool has_hybrid_bounded_replay    = false;
    bool has_host_direct_tracks       = false;
    bool has_windowed_tracks          = false;
    std::uint32_t exact_replay_tokens = 0;
    Hash128 kv_abi_fingerprint{};
    Hash128 logical_abi_fingerprint{};
    Hash128 draft_abi_fingerprint{};

    [[nodiscard]] bool has_state_image() const noexcept { return state_image.has_value(); }

    [[nodiscard]] std::uint32_t track_count() const noexcept {
        return static_cast<std::uint32_t>(paged_tracks.size());
    }
};

// Computes adaptive max preferred slab chunks (4..16) scaled by arena capacity so small GPUs
// avoid oversized slabs while large HBM GPUs pack non-power-of-2 compound pages at < 1% waste.
[[nodiscard]] std::uint32_t max_slab_chunks_for_arena(std::size_t arena_bytes) noexcept;

// Validates and compiles a ContextSchema into deterministic compound layouts, slab choices,
// and a strict ABI fingerprint covering dtypes, quant formats, shapes, and layer bindings.
[[nodiscard]] CompiledContextSchema
compile_schema(const ContextSchema& schema,
               std::size_t reference_arena_bytes = std::size_t{32} << 30);

// Canonical prefix cache namespace combining caller namespace, model weight epoch, and
// KV-affecting LoRA adapter id. Shared across L3, L4 admission/publication, and PD export.
[[nodiscard]] constexpr std::uint64_t derive_prefix_namespace(std::uint64_t base_ns,
                                                              std::uint64_t weight_epoch,
                                                              std::uint64_t lora_id = 0) noexcept {
    std::uint64_t ns = base_ns;
    if (weight_epoch != 0) {
        const std::uint64_t mix = weight_epoch * 0x9e3779b97f4a7c15ULL;
        ns ^= (mix ^ (mix >> 30U));
    }
    if (lora_id != 0) {
        const std::uint64_t lmix = lora_id * 0xbf58476d1ce4e5b9ULL;
        ns ^= (lmix ^ (lmix >> 27U));
    }
    return ns;
}

} // namespace ninfer::context
