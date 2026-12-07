#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::model {

// Storage axis ordering for multi-plane streams (e.g., separate K/V planes or [Q][K][V] conv).
enum class StreamPlaneLayout : std::uint8_t {
    Interleaved,    // [layer, head, unit_bytes] (single logical plane or interleaved inside unit)
    PlaneMajor,     // [plane, layer, head, unit_bytes]
    LayerPlaneHead, // [layer, plane, head, unit_bytes]
};

// Describes how one CompiledContextSchema stream maps onto logical layers, planes, and TP heads.
// Used by TopologyRemapCompiler to precompile zero-overhead PD transfer slices across
// heterogeneous topologies (e.g., PP4 Prefill -> EP8 Decode, TP2 -> TP4, CP4 -> CP1, GQA fan-out).
struct StreamPlacementDesc {
    std::uint32_t stream_id           = 0;
    std::uint32_t logical_layer_begin = 0;
    std::uint32_t logical_layer_end   = 0; // Exclusive; 0..0 for model-wide metadata streams
    std::uint32_t global_kv_heads     = 1; // 1 for MLA / head-replicated streams
    bool tp_sharded                   = false;
    // Optional explicit sorted logical layer ids for interleaved hybrid models (overrides begin/end).
    std::vector<std::uint32_t> logical_layers{};
    StreamPlaneLayout plane_layout = StreamPlaneLayout::Interleaved;
    std::uint32_t plane_count      = 1;
};

struct EndpointContextDesc {
    ExecutionTopology topology;
    context::CompiledContextSchema schema;
    // Must match schema.streams.size() and be ordered by stream_id.
    std::vector<StreamPlacementDesc> placements;
};

struct RemapCompileOptions {
    std::uint32_t src_replica_id                 = 0;
    std::optional<std::uint32_t> dst_replica_id  = std::nullopt; // nullopt = compile all dst ranks
    std::uint32_t fixed_src_cp_rank              = 0;
};

struct RemapSlice {
    RankId src_rank          = 0;
    RankId dst_rank          = 0;
    std::uint32_t src_stream = 0;
    std::uint32_t dst_stream = 0;
    std::uint32_t src_group  = 0;
    std::uint32_t dst_group  = 0;
    std::uint64_t src_offset = 0; // Byte offset relative to source slot base
    std::uint64_t dst_offset = 0; // Byte offset relative to destination slot base
    std::size_t bytes        = 0;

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

    // O(1) lookup of precompiled durable FixedSlot slices for one destination rank.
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
// and skips WarmHint / ExactBoundedReplay streams. Throws std::invalid_argument on mismatch.
[[nodiscard]] TopologyRemapPlan compile_topology_remap(const EndpointContextDesc& src,
                                                       const EndpointContextDesc& dst,
                                                       RemapCompileOptions options = {});

// Constant-stride 2D coalesced transfer run (merges contiguous or strided page copies for 1M PD).
struct CoalescedTransferRun {
    context::StorageTier src_tier = context::StorageTier::Device;
    context::StorageTier dst_tier = context::StorageTier::Device;
    std::uint32_t stream_id       = 0;
    std::uint32_t group_index     = 0;
    std::uint64_t src_offset      = 0;
    std::uint64_t dst_offset      = 0;
    std::size_t row_bytes         = 0;
    std::int64_t src_stride       = 0;
    std::int64_t dst_stride       = 0;
    std::uint32_t count           = 1;

    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return row_bytes * count; }

    friend constexpr bool operator==(CoalescedTransferRun, CoalescedTransferRun) noexcept = default;
};

// Two-pass coalescer:
//   Pass 1: merges strictly contiguous 1D copies into maximal rows.
//   Pass 2: merges equal-width rows into positive, non-overlapping constant-stride 2D runs.
[[nodiscard]] std::vector<CoalescedTransferRun>
coalesce_transfer_runs(std::span<const context::TransferCopy> copies);

} // namespace ninfer::model
