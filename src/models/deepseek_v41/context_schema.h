#pragma once

#include "deepseek_v41/config.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/views.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

inline constexpr std::uint32_t kDefaultCsa2BlockTokens = 64U;
inline constexpr std::int32_t kDefaultCaRingSlots      = 4;
inline constexpr std::uint32_t kC2PlaneBase            = 0U;
inline constexpr std::uint32_t kC1PlaneBase            = 4U;

struct ContextBuildOptions {
    std::string model_id;
    model::KvQuantKind kv_quant = model::KvQuantKind::Fp8G128;
    std::optional<model::KvQuantKind> index_cache_quant{};
    std::uint32_t block_tokens            = kDefaultCsa2BlockTokens;
    std::size_t reference_arena_bytes     = std::size_t{32} << 30;
    ServingRole serving_role              = ServingRole::Unified;
    model::PdHandoffMode pd_handoff_mode  = model::PdHandoffMode::FullState;
    bool include_dspark_swa               = true;
};

struct DeepSeekV41ContextLayout {
    context::ContextSchema schema;
    context::CompiledContextSchema compiled;
    ops::Csa2KvFormat kv_format{};
    model::KvQuantKind resolved_kv_quant    = model::KvQuantKind::Fp8G128;
    model::KvQuantKind resolved_index_quant = model::KvQuantKind::Fp8G128;
    model::PdEndpointLayout pd_layout{};

    // Layer ranges owned by this PP stage.
    std::uint32_t stage_layer_begin     = 0;
    std::uint32_t stage_layer_end       = 0;
    std::uint32_t encoder_layer_begin   = 0;
    std::uint32_t encoder_layer_end     = 0;
    std::uint32_t decoder_layer_begin   = 0;
    std::uint32_t decoder_layer_end     = 0;
    bool encoder_only_prefill           = false;
    bool owns_l20_kv_bridge             = false;
    bool owns_dspark_swa                = false;

    // Paged track indices (sole track "main_compressed") and dynamic plane group bases.
    std::uint32_t main_compressed_track_idx = 0;
    std::uint32_t c2_plane_base             = kC2PlaneBase;
    std::uint32_t c1_plane_base             = kC1PlaneBase;

    // StateImage field indices (UINT32_MAX when absent on this stage/role).
    std::uint32_t encoder_swa_field_idx = UINT32_MAX;
    std::uint32_t ca_kv_field_idx       = UINT32_MAX;
    std::uint32_t ca_score_field_idx    = UINT32_MAX;
    std::uint32_t decoder_swa_field_idx = UINT32_MAX;
    std::uint32_t dspark_swa_field_idx  = UINT32_MAX;

    // Region byte spans inside one StateImage slot (Region 1 precedes Region 2).
    std::size_t region1_bytes = 0;
    std::size_t region2_bytes = 0;

    // Ring & bridge geometry.
    std::uint32_t swa_ring_slots       = 134;
    std::uint32_t local_swa_ring_slots = 134;
    std::uint32_t dcp_rank             = 0;
    std::uint32_t dcp_size             = 1;
    std::uint32_t kv_cp_rank           = 0;
    std::uint32_t kv_cp_size           = 1;
    std::int32_t ca_slots              = kDefaultCaRingSlots;
    std::size_t bridge_row_bytes       = 0;

    // Local layer lists for c2/c1 planes and ca_state.
    std::vector<std::uint32_t> local_c2_layers;
    std::vector<std::uint32_t> local_c1_layers;

    [[nodiscard]] ops::StateFieldSlice state_field(std::uint32_t field_idx) const;

    void recompile_for_arena(std::size_t arena_bytes) {
        compiled = context::compile_schema(schema, arena_bytes);
    }
};

struct DeepSeekV41ContextViews {
    const DeepSeekV41ContextLayout* layout = nullptr;
    ops::PagedKvTrackView main_compressed{};
    MemorySpan state_arena{};
    std::size_t state_image_bytes = 0;

    [[nodiscard]] ops::StateImageBatchView
    state(const Tensor& src_offsets, const Tensor& dst_offsets) const noexcept {
        return ops::StateImageBatchView{state_arena, src_offsets, dst_offsets,
                                        state_image_bytes, src_offsets.ne[0]};
    }

    [[nodiscard]] ops::Csa2CompressedTrackBinding
    compressed_binding(const DeepSeekV41Config& cfg, std::uint32_t global_layer) const;

    [[nodiscard]] ops::Csa2SwaRingStateView
    swa_view(const DeepSeekV41Config& cfg, std::uint32_t global_layer,
             const ops::StateImageBatchView& state_batch) const;

    [[nodiscard]] ops::Csa2SwaRingStateView
    dspark_swa_view(const DeepSeekV41Config& cfg, std::uint32_t draft_layer,
                    const ops::StateImageBatchView& state_batch) const;

    [[nodiscard]] ops::Csa2CaStateView
    ca_view(const DeepSeekV41Config& cfg, std::uint32_t global_layer,
            const ops::StateImageBatchView& state_batch) const;
};

[[nodiscard]] ops::Csa2KvFormat
resolve_csa2_kv_format(model::KvQuantKind kv_quant,
                       std::optional<model::KvQuantKind> index_cache_quant = std::nullopt,
                       std::uint32_t block_tokens = kDefaultCsa2BlockTokens);

[[nodiscard]] std::size_t compute_bridge_row_bytes(const TextConfig& text) noexcept;

[[nodiscard]] std::uint32_t compute_swa_ring_slots(const DeepSeekV41Config& cfg) noexcept;

[[nodiscard]] DeepSeekV41ContextLayout
build_context_layout(const DeepSeekV41Config& cfg, const model::ExecutionTopology& topo,
                     model::RankId rank, const ContextBuildOptions& opts = {});

[[nodiscard]] DeepSeekV41ContextViews
bind_context_views(const DeepSeekV41ContextLayout& layout, MemorySpan device_arena,
                   std::span<const Tensor> device_page_tables, std::uint32_t max_pages_per_seq,
                   std::uint32_t kv_cp_rank, std::uint32_t kv_cp_size);

[[nodiscard]] DeepSeekV41ContextViews
bind_context_views(const DeepSeekV41ContextLayout& layout, MemorySpan device_arena,
                   const FixedAuxPool& aux_pool, std::uint32_t kv_cp_rank);

[[nodiscard]] model::PdInstanceLayout
build_pd_instance_layout(const DeepSeekV41Config& cfg, const model::ExecutionTopology& topo,
                         const ContextBuildOptions& opts = {});

} // namespace ninfer::models::deepseek_v41
