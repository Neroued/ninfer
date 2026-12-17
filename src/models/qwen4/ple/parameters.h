#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/residual/ple.h"
#include "qwen4/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen4::ple {

inline constexpr std::uint32_t kHeads = ops::kPleNgramHeads; // 16
inline constexpr std::size_t kDefaultDiskCacheBytes = std::size_t{64} << 20; // 64 MiB
inline constexpr std::uint32_t kDefaultDiskIoDepth  = 64;
inline constexpr std::uint32_t kUploadSlotCount     = 2;

enum class ResolvedPlacement : std::uint8_t {
    Device = 1,
    Host   = 2,
    Disk   = 3,
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers{};
    std::array<std::int64_t, kHeads> vocab_sizes{};
    std::array<std::int64_t, kHeads> offsets{};

    [[nodiscard]] ops::NgramHashParameters to_ops() const noexcept;
};

struct TableShardMeta {
    artifact::ObjectHandle object{};
    WeightGeometry geometry{};
    std::uint32_t row_begin = 0;
    std::uint32_t rows      = 0;
    std::uint32_t row_end   = 0;
    float divisor           = 1.0F; // Positive finite for NF4_G16_E4M3FN; 1.0 otherwise
};

struct LookupParameters {
    HashControls hash{};
    std::vector<TableShardMeta> shards;
    QType format             = QType::NF4_G16_E4M3FN;
    QuantLayout layout       = QuantLayout::RowPagedG16_4K;
    std::uint32_t total_rows = 0;
    std::uint32_t row_width  = 0; // Per-head feature width W (H_ple = 16 * W)

    [[nodiscard]] std::size_t shard_index(std::uint32_t global_row) const;
    [[nodiscard]] std::uint32_t embedding_elements() const noexcept { return kHeads * row_width; }
    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return static_cast<std::size_t>(embedding_elements()) * sizeof(std::uint16_t);
    }
    [[nodiscard]] std::size_t total_table_bytes() const noexcept;
    [[nodiscard]] std::size_t range_table_bytes(std::uint32_t shard_begin,
                                                std::uint32_t shard_end) const noexcept;
    // Exact device backing capacity matching MaterializationPlan for [shard_begin, shard_end),
    // including per-shard alignment and >256B base alignment padding.
    [[nodiscard]] std::size_t aligned_range_table_bytes(std::uint32_t shard_begin,
                                                        std::uint32_t shard_end) const noexcept;
};

// Strictly validates a standalone NInferTableOverride companion artifact against the base model
// (target architecture/model_type, PLE layer/geometry/shard shape, single table binding, and
// byte-identical ple_hash_controls resource). Throws artifact::ArtifactError on any mismatch.
void validate_ngram_override_artifact(const artifact::Reader& base_reader,
                                      const artifact::Reader& override_reader,
                                      const TextConfig& text_cfg,
                                      std::span<const std::byte> base_controls);

// Parses PLE hash controls (280B resource) and shard metadata/divisors without reading table rows.
// Supports NF4_G16_E4M3FN/RowPagedG16_4K (real artifacts) as well as Q8_G32_FP16 and BF16 tables.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader& reader,
                                                      const TextConfig& text_cfg,
                                                      std::span<const std::byte> controls);

// Physical-storage-boundary grouping for Device PLE sharding on the PP stage owning `ple_layer`.
// Under ADP > 1: shards across attn_tp (each ADP lane has distinct batches).
// Under ADP == 1: shards across all ranks in this PP stage (replicated input tokens at ple_layer),
// dividing Device PLE HBM footprint across TP/EP/PCP with one group_all_reduce_sum.
struct PleDeviceShardAssignment {
    bool owns_ple_layer       = false;
    std::uint32_t group_rank  = 0;
    std::uint32_t group_size  = 1;
    std::uint32_t shard_begin = 0;
    std::uint32_t shard_end   = 0; // Exclusive
    std::vector<model::RankId> group_members;

    [[nodiscard]] std::uint32_t local_shard_count() const noexcept {
        return shard_end >= shard_begin ? shard_end - shard_begin : 0U;
    }
    [[nodiscard]] bool needs_all_reduce() const noexcept { return owns_ple_layer && group_size > 1U; }
};

[[nodiscard]] PleDeviceShardAssignment
compute_device_shard_assignment(const TextConfig& text_cfg, const model::ExecutionTopology& topo,
                                model::RankId rank, std::uint32_t total_shards);

// Node-local co-located rank info for Host PLE (shared read-only 1x table per OS node / tray).
struct PleNodeSharingInfo {
    bool owns_ple_layer                 = false;
    bool is_node_ple_loader             = false; // First rank on this node owning ple_layer
    std::uint32_t node_ple_ranks        = 0;     // Number of ranks on this node owning ple_layer
    std::uint32_t local_ple_rank_index  = 0;     // 0 .. node_ple_ranks - 1
    model::RankId loader_global_rank    = 0;
};

[[nodiscard]] PleNodeSharingInfo compute_node_sharing_info(const TextConfig& text_cfg,
                                                           const model::ExecutionTopology& topo,
                                                           model::RankId rank);

struct PlePlacementBudgetInput {
    model::NgramPlacement requested         = model::NgramPlacement::Auto;
    bool shared_physical_memory           = false;
    bool offload_moe_experts              = false;
    std::size_t device_available_for_ple  = 0; // Headroom above non-PLE weights + min_zone3 + KV floor
    std::size_t node_host_available_bytes = 0; // Node-wide host budget above OS reserve + non-PLE host
    std::size_t per_rank_host_staging_budget = 0;
    std::uint32_t max_step_tokens         = 0; // max(max_prefill_tokens, max_batch * max_verify_width)
    std::size_t disk_cache_bytes          = kDefaultDiskCacheBytes;
};

struct PlePlacementDecision {
    ResolvedPlacement placement          = ResolvedPlacement::Device;
    std::size_t device_weight_bytes      = 0; // Device PLE shards + LUTs (Zone1Weights)
    std::size_t device_staging_bytes     = 0; // UploadSlots device buffers (Zone2AuxAndMeta)
    std::size_t node_shared_host_bytes   = 0; // 1x shared read-only table on node (Zone1Weights)
    std::size_t per_rank_host_aux_bytes  = 0; // UploadSlots pinned + decoder/reader cache (Zone2AuxAndMeta)
};

// Pure hardware-truth placement admission (no platform macros, no world_size > 1 Host/Disk ban):
//   - UMA (shared_physical_memory): explicit Host fails fast; Auto = Device -> Disk.
//   - Discrete: Auto = Device (only if MoE resident & headroom fits) -> Host (1x node-shared) -> Disk.
//   - Explicit Device/Host/Disk validates against budgets and fails fast with actionable error.
[[nodiscard]] PlePlacementDecision
resolve_ple_placement(const LookupParameters& params,
                      const PleDeviceShardAssignment& device_shards,
                      const PleNodeSharingInfo& node_sharing,
                      const PlePlacementBudgetInput& budget);

// Multi-rank startup consensus for NgramPlacement::Auto across all ranks in the PLE PP stage:
// selects max(local_decision) ordered Device(1) < Host(2) < Disk(3) so every rank agrees cleanly.
[[nodiscard]] ResolvedPlacement
sync_ple_placement_across_stage(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                const model::ExecutionTopology& topo, model::RankId rank,
                                const TextConfig& text_cfg, ResolvedPlacement local_choice);

} // namespace ninfer::models::qwen4::ple
