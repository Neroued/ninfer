#pragma once

#include "glm5next/config.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/layout.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/kpool_mla.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace ninfer::models::glm5next {

struct ContextBuildOptions {
    std::string model_id = "glm5next";
    model::KvQuantKind kv_quant = model::KvQuantKind::Fp8G128; // Fp8G128 or Bf16 only
    std::optional<model::KvQuantKind> index_cache_quant{};     // nullopt => Fp8G128; Fp8G128 or Bf16
    std::uint32_t block_tokens        = 64;                    // Power of 2, multiple of index_kpool
    DType linear_state_dtype          = DType::FP32;           // FP32 or BF16
    bool enable_mtp                   = false;
    bool enable_dflash                = false;
    std::size_t reference_arena_bytes = std::size_t{8} << 30;
};

struct Glm5NextContextLayout {
    context::ContextSchema raw_schema;
    context::CompiledContextSchema compiled;
    model::PdEndpointLayout pd_layout{};

    void recompile_for_arena(std::size_t actual_arena_bytes) {
        compiled = context::compile_schema(raw_schema, actual_arena_bytes);
    }

    ops::KpoolMlaKvFormat kv_format{};
    model::KvQuantKind resolved_kv_quant    = model::KvQuantKind::Fp8G128;
    model::KvQuantKind resolved_index_quant = model::KvQuantKind::Fp8G128;

    // PagedTrack IDs (UINT32_MAX if absent)
    std::uint32_t main_latent_track_id = UINT32_MAX;
    std::uint32_t main_index_track_id  = UINT32_MAX;
    std::uint32_t mtp_latent_track_id  = UINT32_MAX;
    std::uint32_t mtp_index_track_id   = UINT32_MAX;

    // Local rank geometry (after PP stage slicing & TP head sharding)
    std::uint32_t local_mla_layers = 0;
    std::uint32_t local_kda_layers = 0;
    std::uint32_t local_kda_heads  = 0;
    std::uint32_t local_kda_width  = 0;
    std::uint32_t local_kda_conv_ch = 0;
    bool owns_lm_head              = false;

    // Durable StateImage field indices (UINT32_MAX if absent)
    std::uint32_t kda_recurrent_field_idx        = UINT32_MAX;
    std::uint32_t kda_conv_field_idx             = UINT32_MAX;
    std::uint32_t main_kpool_raw_keys_field_idx  = UINT32_MAX;
    std::uint32_t main_kpool_raw_gates_field_idx = UINT32_MAX;
    std::uint32_t sample_hidden_field_idx        = UINT32_MAX;
    std::uint32_t mtp_conditioning_field_idx     = UINT32_MAX;
    std::uint32_t mtp_kpool_raw_keys_field_idx   = UINT32_MAX;
    std::uint32_t mtp_kpool_raw_gates_field_idx  = UINT32_MAX;
    std::uint32_t dflash_swa_k_field_idx         = UINT32_MAX;
    std::uint32_t dflash_swa_v_field_idx         = UINT32_MAX;

    std::uint32_t dflash_swa_capacity   = 0;
    std::uint32_t dflash_swa_padded_cap = 0;
    std::uint32_t dflash_swa_layers     = 0;
    std::uint32_t dflash_local_kv_heads = 0;

    [[nodiscard]] ops::PagedKvTrackView bind_paged_track(std::uint32_t track_id,
                                                         MemorySpan arena_base,
                                                         const FixedAuxPool& aux_pool,
                                                         std::uint32_t cp_rank = 0,
                                                         std::uint32_t cp_size = 1) const;

    [[nodiscard]] ops::StateFieldSlice state_field(std::uint32_t field_idx) const;
};

[[nodiscard]] Glm5NextContextLayout build_context_layout(const Glm5NextConfig& cfg,
                                                         const model::ExecutionTopology& topo,
                                                         model::RankId rank,
                                                         const ContextBuildOptions& opts);

// Non-owning bound speculative verification replay record views (Zone 2).
struct Glm5NextReplayRecords {
    ops::LinearReplayRecordView kda;
    Tensor kpool_raw_keys;  // BF16 [index_dim, W, B, local_mla_layers]
    Tensor kpool_raw_gates; // BF16 [index_dim, W, B, local_mla_layers]
    Tensor base_positions;  // I32 [B]
    Tensor valid_columns;   // I32 [B]
    Tensor token_ids;       // I32 [W, B]
    Tensor offsets;         // I32 [B]

    [[nodiscard]] ops::KpoolRawRecordWriteView kpool_layer(std::uint32_t layer) const;
    [[nodiscard]] ops::KpoolRawRecordReadView kpool_read_view() const;
};

// Startup-planned byte layout for KDA + KPool speculative replay records.
struct Glm5NextReplayRecordLayout {
    ops::LinearReplayRecordLayout kda;
    LayoutRegion kda_storage;
    TensorRegion kpool_raw_keys;
    TensorRegion kpool_raw_gates;
    TensorRegion base_positions;
    TensorRegion valid_columns;
    TensorRegion token_ids;
    TensorRegion offsets;
    std::size_t total_bytes = 0;

    [[nodiscard]] Glm5NextReplayRecords bind(MemorySpan storage, int width, int batch) const;
};

[[nodiscard]] Glm5NextReplayRecordLayout
plan_glm5next_replay_records(const TextConfig& cfg, const Glm5NextContextLayout& ctx,
                             int max_width, int max_batch);

} // namespace ninfer::models::glm5next
