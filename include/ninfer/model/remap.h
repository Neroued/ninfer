#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/store.h"
#include "ninfer/model/topology.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::model {

enum class PdStateTransferMode : std::uint8_t { None, EncoderRegion1Only, FullState };
enum class PdHandoffMode : std::uint8_t { FullState, EncoderBridge };

using TailImageMask = std::array<std::uint8_t, 17>;

struct PdTransferOp {
    std::uint64_t src_offset = 0;
    std::uint64_t dst_offset = 0;
    std::size_t bytes        = 0; // Payload bytes per row
    std::size_t src_pitch    = 0; // 0 = tightly packed 1D
    std::size_t dst_pitch    = 0;
    std::size_t height       = 1;

    friend constexpr bool operator==(const PdTransferOp&, const PdTransferOp&) noexcept = default;
};

struct PlanePlacementDesc {
    std::string name;                          // e.g. "k_data", "v_data", "k_scale", "v_scale"
    std::vector<std::uint32_t> logical_layers; // Strictly increasing real global layers on this rank
    std::uint32_t global_heads     = 1;
    std::uint32_t head_begin       = 0;
    std::uint32_t head_end         = 1;
    bool head_replicated           = false;    // MLA / MQA / replicated GQA heads
    std::uint32_t tokens_per_row   = 1;
    std::size_t row_bytes          = 0;        // Bytes for 1 token/pool row of 1 head
    std::size_t head_stride_bytes  = 0;        // Bytes per head inside 1 layer of 1 page
    std::size_t layer_stride_bytes = 0;        // Bytes between consecutive local layers in 1 page
    std::size_t plane_offset_bytes = 0;        // Byte offset of this plane inside 1 page record
    DType dtype                    = DType::BF16;
    context::KvQuantFormat quant   = context::KvQuantFormat::None;
    bool hadamard                  = false;

    friend bool operator==(const PlanePlacementDesc&, const PlanePlacementDesc&) = default;
};

struct TrackPdPlacement {
    std::uint32_t track_id              = 0;
    std::string name;                          // Logical matching key across P and D
    bool optional_on_prefill            = false;
    context::TrackResidency residency   = context::TrackResidency::DeviceResident;
    std::uint32_t block_tokens          = 64;
    std::uint32_t sliding_window_blocks = 0;
    std::vector<PlanePlacementDesc> planes;

    friend bool operator==(const TrackPdPlacement&, const TrackPdPlacement&) = default;
};

struct StateSegmentDesc {
    std::string segment_name;                  // "default" or "q" / "k" / "v" for 3-seg gdn_conv
    std::size_t row_offset_bytes = 0;          // Offset within each row
    std::uint32_t global_heads   = 1;
    std::uint32_t head_begin     = 0;
    std::uint32_t head_end       = 1;
    bool head_replicated         = false;
    std::size_t bytes_per_head   = 0;          // Payload bytes per head within 1 row

    friend bool operator==(const StateSegmentDesc&, const StateSegmentDesc&) = default;
};

struct StateFieldPdPlacement {
    std::uint32_t field_idx        = 0;
    std::string name;                          // Logical matching key across P and D
    bool optional_on_prefill       = false;
    DType dtype                    = DType::FP32;
    std::vector<std::uint32_t> logical_layers; // Real global layers owned by this rank (empty if none)
    std::size_t field_offset_bytes = 0;
    std::size_t layer_stride_bytes = 0;
    std::uint32_t rows_per_layer   = 1;        // 1 for 1D state; conv_width-1 (=3) for 2D gdn_conv
    std::size_t row_pitch_bytes    = 0;        // Pitch between rows when rows_per_layer > 1
    std::vector<StateSegmentDesc> segments;

    friend bool operator==(const StateFieldPdPlacement&, const StateFieldPdPlacement&) = default;
};

struct PdEndpointLayout {
    std::string architecture;
    std::string model_id;
    Hash128 logical_abi_hash{};
    Hash128 draft_abi_hash{};
    std::uint32_t block_tokens                  = 64;
    context::StatePersistence state_persistence = context::StatePersistence::Durable;
    std::uint32_t exact_receptive_tokens        = 0;
    std::vector<TrackPdPlacement> tracks;
    std::vector<StateFieldPdPlacement> state_fields;

    friend bool operator==(const PdEndpointLayout&, const PdEndpointLayout&) = default;
};

struct PdInstanceLayout {
    ExecutionTopology topology;
    Hash128 logical_abi_hash{};
    Hash128 draft_abi_hash{};
    std::uint32_t block_tokens = 64;
    // Ordered by global rank [0..topology.world_size()).
    std::vector<PdEndpointLayout> rank_layouts;

    friend bool operator==(const PdInstanceLayout&, const PdInstanceLayout&) = default;
};

struct PdRemapOp {
    RankId src_rank               = 0;
    RankId dst_rank               = 0;
    std::uint32_t src_kv_cp_rank  = 0;
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::uint32_t src_track_id    = 0; // kStateTrackId for StateImage
    std::uint32_t dst_track_id    = 0;
    PdTransferOp op{};

    friend constexpr bool operator==(const PdRemapOp&, const PdRemapOp&) noexcept = default;
};

struct PdRemapCompileOptions {
    std::uint32_t src_replica_id = 0;
    std::uint32_t dst_replica_id = 0;
    bool include_draft           = false;
    PdStateTransferMode state_transfer_mode = PdStateTransferMode::FullState;
    std::size_t bridge_row_bytes            = 0;
};

struct PdRemapPlan {
    std::size_t bridge_row_bytes = 0;
    std::vector<RankId> bridge_sources;
    std::vector<std::uint32_t> dst_cp_ranks;
    std::uint32_t block_tokens   = 64;
    std::uint32_t src_kv_cp_size = 1;
    std::uint32_t dst_kv_cp_size = 1;
    std::uint32_t cp_period      = 1;
    bool includes_draft          = false;
    // Participating destination ranks belonging to dst_replica_id.
    std::vector<RankId> dst_ranks;
    // Indexed by [dst_rank_idx * cp_period + (logical_block % cp_period)].
    std::vector<std::vector<PdRemapOp>> paged_ops;
    // Indexed by [dst_rank_idx].
    std::vector<std::vector<PdRemapOp>> state_ops;

    [[nodiscard]] std::span<const PdRemapOp>
    paged_ops_for(std::size_t dst_rank_idx, std::uint32_t logical_block_index) const {
        const std::size_t idx = dst_rank_idx * cp_period + (logical_block_index % cp_period);
        return paged_ops.at(idx);
    }

    [[nodiscard]] std::span<const PdRemapOp> state_ops_for(std::size_t dst_rank_idx) const {
        return state_ops.at(dst_rank_idx);
    }
};

struct PdRankPeerTransfer {
    RankId dst_rank               = 0;
    RankId src_rank               = 0;
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::vector<PdTransferOp> ops;
};

// Compact per-request exported address manifest (RLE/delta encoded over the wire).
struct PdManifestTrackBlocks {
    std::uint32_t track_id         = 0;
    std::uint32_t published_blocks = 0;
    std::uint32_t total_blocks     = 0;
    // 4-byte PageOffset256 raw offsets for logical blocks [0..total_blocks); kInvalidRaw = absent.
    std::vector<std::uint32_t> page_offsets_256;
    // 0 = Device, 1 = Host (1 byte per block, empty => all Device).
    std::vector<std::uint8_t> tiers;
};

struct PdContextManifest {
    std::uint32_t prompt_tokens_covered = 0;
    std::uint32_t src_replica_id        = 0;
    std::uint32_t src_kv_cp_size        = 1;
    bool has_draft_context              = false;
    Hash128 logical_abi_hash{};
    Hash128 draft_abi_hash{};
    std::vector<PdManifestTrackBlocks> tracks;
    // Terminal StateImage byte offset per src kv_cp rank (kInvalidByteOffset if absent).
    std::vector<std::uint64_t> state_byte_offsets;
    PdHandoffMode pd_handoff_mode         = PdHandoffMode::FullState;
    std::uint64_t bridge_arena_offset     = context::kInvalidByteOffset;
    std::uint32_t bridge_tokens           = 0;
    std::uint32_t encoder_swa_valid_floor = 0;
    TailImageMask tail_image_mask{};
    bool decoder_truncated = false;
};

// Compiles a validated 1D/2D heterogeneous PD remap plan across arbitrary PP/TP/DP/CP.
[[nodiscard]] PdRemapPlan compile_pd_remap(const PdInstanceLayout& src,
                                           const PdInstanceLayout& dst,
                                           PdRemapCompileOptions opts = {});

// Materializes concrete per-(dst_rank, src_rank, tier) coalesced TransferOps for one request,
// skipping locally cached prefix blocks recorded in dst_tracks[t].published_blocks.
[[nodiscard]] std::vector<PdRankPeerTransfer>
materialize_pd_transfers(const PdRemapPlan& plan, const PdContextManifest& src_manifest,
                         std::span<const context::ExportedTrackBlocks> dst_tracks,
                         std::optional<context::SlotRef> dst_state_slot,
                         std::uint64_t dst_bridge_offset = context::kInvalidByteOffset,
                         std::span<const context::SlotRef> dst_cp_states = {});

// Compact binary codecs for PdInstanceLayout and PdContextManifest (little-endian, RLE offsets).
[[nodiscard]] std::vector<std::byte> encode_pd_endpoint_layout(const PdEndpointLayout& layout);
[[nodiscard]] PdEndpointLayout decode_pd_endpoint_layout(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> encode_pd_instance_layout(const PdInstanceLayout& layout);
[[nodiscard]] PdInstanceLayout decode_pd_instance_layout(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> encode_pd_context_manifest(const PdContextManifest& mf);
[[nodiscard]] PdContextManifest decode_pd_context_manifest(std::span<const std::byte> bytes);

} // namespace ninfer::model
