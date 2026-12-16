#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/store.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

// Storage axis ordering for multi-plane records (e.g., separate K/V planes or [Q][K][V] conv).
enum class RecordPlaneLayout : std::uint8_t {
    Interleaved,    // [layer, head, unit_bytes]
    PlaneMajor,     // [plane, layer, head, unit_bytes]
    LayerPlaneHead, // [layer, plane, head, unit_bytes]
};

// Describes how one PagedTrack or StateImage maps onto logical layers, planes, and TP heads.
// Used by TopologyRemapCompiler to precompile zero-overhead PD transfer slices across
// heterogeneous topologies (e.g., PP4 Prefill -> EP8 Decode, TP2 -> TP4, CP4 -> CP1, GQA fan-out).
struct TrackPlacementDesc {
    std::uint32_t track_id            = 0; // kStateTrackId for StateImage
    std::uint32_t logical_layer_begin = 0;
    std::uint32_t logical_layer_end   = 0; // Exclusive; 0..0 for model-wide metadata
    std::uint32_t global_kv_heads     = 1; // 1 for MLA / head-replicated records
    bool tp_sharded                   = false;
    // Optional explicit sorted logical layer ids for interleaved hybrid models (overrides begin/end).
    std::vector<std::uint32_t> logical_layers{};
    RecordPlaneLayout plane_layout = RecordPlaneLayout::Interleaved;
    std::uint32_t plane_count      = 1;
};

struct EndpointContextDesc {
    ExecutionTopology topology;
    context::CompiledContextSchema schema;
    // Ordered by track_id (must match schema.paged_tracks.size()).
    std::vector<TrackPlacementDesc> track_placements;
    // Required when schema.state_image is present.
    std::optional<TrackPlacementDesc> state_placement;
};

struct RemapCompileOptions {
    std::uint32_t src_replica_id                = 0;
    std::optional<std::uint32_t> dst_replica_id = std::nullopt; // nullopt = compile all dst ranks
    std::uint32_t fixed_src_cp_rank             = 0;
};

struct RemapSlice {
    RankId src_rank               = 0;
    RankId dst_rank               = 0;
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::uint32_t src_track       = 0; // kStateTrackId for StateImage
    std::uint32_t dst_track       = 0;
    std::uint64_t src_offset      = 0; // Byte offset relative to source record base
    std::uint64_t dst_offset      = 0; // Byte offset relative to destination record base
    std::size_t bytes             = 0;

    friend constexpr bool operator==(RemapSlice, RemapSlice) noexcept = default;
};

class TopologyRemapPlan {
public:
    [[nodiscard]] std::uint32_t block_tokens() const noexcept { return block_tokens_; }

    [[nodiscard]] std::uint32_t paged_cp_period() const noexcept { return paged_cp_period_; }

    [[nodiscard]] std::uint32_t dst_world_size() const noexcept {
        return static_cast<std::uint32_t>(fixed_slices_.size());
    }

    // O(1) lookup of precompiled paged KV slices for one destination rank and logical block index.
    [[nodiscard]] std::span<const RemapSlice> paged_slices(RankId dst_rank,
                                                           std::uint32_t logical_block_index) const;

    // O(1) lookup of precompiled durable StateImage slices for one destination rank.
    [[nodiscard]] std::span<const RemapSlice> fixed_slices(RankId dst_rank) const;

private:
    friend TopologyRemapPlan compile_topology_remap(const EndpointContextDesc&,
                                                    const EndpointContextDesc&,
                                                    RemapCompileOptions);

    std::uint32_t block_tokens_    = 0;
    std::uint32_t paged_cp_period_ = 1;
    // Indexed by [dst_rank * paged_cp_period_ + (block_index % paged_cp_period_)].
    std::vector<std::vector<RemapSlice>> paged_slices_;
    // Indexed by [dst_rank].
    std::vector<std::vector<RemapSlice>> fixed_slices_;
};

// Startup-time precompiler for heterogeneous PD topologies.
// Validates block_tokens, logical layer coverage, plane layout, head divisibility/replication,
// maps HostDirect tracks Host->Host, and skips ExactBoundedReplay StateImages.
[[nodiscard]] TopologyRemapPlan compile_topology_remap(const EndpointContextDesc& src,
                                                       const EndpointContextDesc& dst,
                                                       RemapCompileOptions options = {});

// Constant-stride 2D coalesced transfer run (merges contiguous or strided page copies for 1M PD).
struct CoalescedTransferRun {
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::uint32_t track_id        = 0; // kStateTrackId for StateImage
    std::uint64_t src_offset      = 0;
    std::uint64_t dst_offset      = 0;
    std::size_t row_bytes         = 0;
    std::int64_t src_stride       = 0;
    std::int64_t dst_stride       = 0;
    std::uint32_t count           = 0;

    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return row_bytes * count; }

    friend constexpr bool operator==(CoalescedTransferRun, CoalescedTransferRun) noexcept = default;
};

// Two-pass coalescer:
//   Pass 1: merges strictly contiguous 1D copies into maximal rows.
//   Pass 2: merges equal-width rows into positive, non-overlapping constant-stride 2D runs.
[[nodiscard]] std::vector<CoalescedTransferRun>
coalesce_transfer_runs(std::span<const context::TransferCopy> copies);


// =================================================================================================
// Declarative Polymorphic PD Layout & Generalized 1D/2D Remap Compiler (Stage 5)
// =================================================================================================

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
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::uint32_t src_track_id    = 0; // kStateTrackId for StateImage
    std::uint32_t dst_track_id    = 0;
    PdTransferOp op{};

    friend constexpr bool operator==(const PdRemapOp&, const PdRemapOp&) noexcept = default;
};

struct PdRemapCompileOptions {
    std::uint32_t src_replica_id = 0;
    std::uint32_t src_adp_lane   = 0;
    std::uint32_t dst_replica_id = 0;
    std::uint32_t dst_adp_lane   = 0;
    bool include_draft           = false;
};

struct PdRemapPlan {
    std::uint32_t block_tokens   = 64;
    std::uint32_t src_kv_cp_size = 1;
    std::uint32_t dst_kv_cp_size = 1;
    std::uint32_t cp_period      = 1;
    bool includes_draft          = false;
    // Participating destination ranks belonging to (dst_replica_id, dst_adp_lane).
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
    std::uint32_t src_adp_lane          = 0;
    std::uint32_t src_kv_cp_size        = 1;
    bool has_draft_context              = false;
    Hash128 logical_abi_hash{};
    Hash128 draft_abi_hash{};
    std::vector<PdManifestTrackBlocks> tracks;
    // Terminal StateImage byte offset per src kv_cp rank (kInvalidByteOffset if absent).
    std::vector<std::uint64_t> state_byte_offsets;
};

// Compiles a validated 1D/2D heterogeneous PD remap plan across arbitrary PP/TP/DP/CP/ADP.
[[nodiscard]] PdRemapPlan compile_pd_remap(const PdInstanceLayout& src,
                                           const PdInstanceLayout& dst,
                                           PdRemapCompileOptions opts = {});

// Materializes concrete per-(dst_rank, src_rank, tier) coalesced TransferOps for one request,
// skipping locally cached prefix blocks recorded in dst_tracks[t].published_blocks.
[[nodiscard]] std::vector<PdRankPeerTransfer>
materialize_pd_transfers(const PdRemapPlan& plan, const PdContextManifest& src_manifest,
                         std::span<const context::ExportedTrackBlocks> dst_tracks,
                         std::optional<context::SlotRef> dst_state_slot);

// Compact binary codecs for PdInstanceLayout and PdContextManifest (little-endian, RLE offsets).

// -------------------------------------------------------------------------------------------------
// L2/L4-visible PD Transport Configuration & Narrow Port Interface (zero comm dependency)
// -------------------------------------------------------------------------------------------------

enum class PdPoolRole : std::uint8_t { Bidirectional = 0, PrefillOnly = 1, DecodeOnly = 2 };

struct PdTransferConfig {
    bool enabled = false;
    PdPoolRole pool_role = PdPoolRole::Bidirectional;
    // Ordered backend preference when intra/inter not overridden. {"auto"} enables target defaults.
    std::vector<std::string> transfer_backends{"auto"};
    std::vector<std::string> intra_node_backends{};
    std::vector<std::string> inter_node_backends{};
    std::string data_bind_host{};
    std::string advertised_host{};
    std::vector<std::string> rdma_hcas{};
    int rdma_gid_index                   = -1;
    std::uint8_t rdma_traffic_class      = 0;
    std::uint8_t rdma_sl                 = 0;
    std::uint32_t rdma_qps_per_rail      = 2;
    std::uint32_t staging_ring_mb = 0; // Auto-size for the local memory architecture.
    std::uint32_t staging_chunk_kb = 2048;
    std::uint32_t max_concurrent_staged_lanes = 0;
    std::uint32_t rdma_ctrl_srq_slots = 0;
    std::uint32_t rdma_shared_cq_entries = 16384;
    std::uint32_t rdma_max_inflight_per_peer = 512;
    std::uint32_t max_inflight_ipc_transfers = 256;
    std::uint32_t transfer_timeout_ms    = 30000;
    std::uint32_t disconnect_deadline_ms = 3000;

    friend bool operator==(const PdTransferConfig&, const PdTransferConfig&) = default;
};

struct PdPeerHandle {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;
    std::uint32_t global_rank       = 0;

    auto operator<=>(const PdPeerHandle&) const = default;
};

struct PdHandshake {
    std::uint32_t local_rank{};
    PdPeerHandle local{}, remote{};
    context::StorageTier tier{};
    std::string backend_filter{};
    std::vector<std::byte> blob{};
};

struct PdRankTransferJob {
    std::uint32_t dst_rank            = 0;
    PdPeerHandle remote_peer{};
    context::StorageTier tier         = context::StorageTier::Device;
    std::vector<PdTransferOp> ops;
};

struct PdTransferResult {
    std::uint64_t transfer_id = 0;
    bool ok                   = true;
    bool remote_retired       = true;
    std::size_t bytes         = 0;
    double duration_ms        = 0.0;
    std::string backend;
    std::string error;
};

// Definitive inbound reader drain verdict returned when tearing down a disconnected remote peer.
enum class InboundDrainStatus : std::uint8_t {
    Drained,
    Pending,
};

// Pure-virtual port implemented by L1 comm::PdTransferHub and injected into GpuExecutionBackend.
class PdTransferPort {
public:
    virtual ~PdTransferPort() = default;
    [[nodiscard]] virtual std::vector<std::byte> export_transport_caps() const = 0;
    [[nodiscard]] virtual std::string select_preferred_backend(
        context::StorageTier tier, std::span<const std::byte> caps,
        std::span<const std::string> exclude = {}) const = 0;
    virtual void port_abort_pending_offer(const PdPeerHandle&, context::StorageTier) = 0;

    [[nodiscard]] virtual std::vector<std::byte>
    port_prepare_offer(const PdPeerHandle& local, const PdPeerHandle& remote,
                       context::StorageTier tier, std::string_view backend_filter = {}) = 0;

    [[nodiscard]] virtual std::vector<std::byte>
    port_accept_peer(const PdPeerHandle& local, const PdPeerHandle& remote,
                     context::StorageTier tier, std::span<const std::byte> client_offer) = 0;

    virtual std::string
    port_connect_peer(const PdPeerHandle& local, const PdPeerHandle& remote,
                      context::StorageTier tier, std::span<const std::byte> server_answer) = 0;

    [[nodiscard]] virtual bool port_is_peer_connected(const PdPeerHandle& remote,
                                                      context::StorageTier tier) const noexcept = 0;

    [[nodiscard]] virtual std::uint64_t
    port_submit_pull(const PdPeerHandle& remote, context::StorageTier tier,
                     std::span<const PdTransferOp> ops) = 0;

    virtual void port_poll_completions(std::vector<PdTransferResult>& out) = 0;

    virtual void port_disconnect_peer(const PdPeerHandle& remote,
                                      std::uint32_t deadline_ms) = 0;

    [[nodiscard]] virtual InboundDrainStatus
    port_disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch) = 0;
};

[[nodiscard]] std::vector<std::byte> encode_pd_endpoint_layout(const PdEndpointLayout& layout);
[[nodiscard]] PdEndpointLayout decode_pd_endpoint_layout(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> encode_pd_instance_layout(const PdInstanceLayout& layout);
[[nodiscard]] PdInstanceLayout decode_pd_instance_layout(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> encode_pd_context_manifest(const PdContextManifest& mf);
[[nodiscard]] PdContextManifest decode_pd_context_manifest(std::span<const std::byte> bytes);

} // namespace ninfer::model
