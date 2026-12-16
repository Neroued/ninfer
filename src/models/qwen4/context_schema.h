#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/views.h"
#include "qwen4/config.h"

#include <cstdint>
#include <string>

namespace ninfer::models::qwen4 {

struct ContextBuildOptions {
    std::string model_id              = "qwen4";
    model::KvQuantKind kv_quant       = model::KvQuantKind::Int8G64;
    std::uint32_t block_tokens        = 64; // Must be a multiple of QSA compression (4)
    DType linear_state_dtype             = DType::FP32;
    bool enable_mtp                   = false;
    bool enable_dflash                = false;
    std::size_t reference_arena_bytes = std::size_t{8} << 30;
};

struct Qwen4ContextLayout {
    context::ContextSchema raw_schema;
    context::CompiledContextSchema compiled;
    model::PdEndpointLayout pd_layout{};

    void recompile_for_arena(std::size_t actual_arena_bytes) {
        compiled = context::compile_schema(raw_schema, actual_arena_bytes);
    }

    ops::AttentionKvFormat main_kv_format{};
    ops::AttentionKvFormat mtp_kv_format{};

    // PagedTrack IDs (UINT32_MAX if absent)
    std::uint32_t main_kv_track_id        = UINT32_MAX; // Track 0: main QSA K/V
    std::uint32_t main_qsa_index_track_id = UINT32_MAX; // Track 1: main QSA compressed index K
    std::uint32_t mtp_kv_track_id         = UINT32_MAX; // Track 2: MTP QSA K/V
    std::uint32_t mtp_qsa_index_track_id  = UINT32_MAX; // Track 3: MTP QSA compressed index K

    // Local rank geometry (after PP stage slicing & head sharding)
    std::uint32_t local_qsa_layers      = 0;
    std::uint32_t local_gdn_layers      = 0;
    std::uint32_t local_qsa_kv_heads    = 0;
    std::uint32_t local_gdn_key_heads   = 0;
    std::uint32_t local_gdn_value_heads = 0;
    std::uint32_t local_gdn_conv_ch     = 0;
    bool local_owns_ple_layer           = false;

    // Durable 12-Field StateImage field indices (UINT32_MAX if absent)
    std::uint32_t gdn_recurrent_field_idx      = UINT32_MAX; // 1
    std::uint32_t gdn_conv_field_idx           = UINT32_MAX; // 2
    std::uint32_t main_qsa_raw_keys_field_idx  = UINT32_MAX; // 3
    std::uint32_t main_qsa_first_rope_field_idx = UINT32_MAX; // 4
    std::uint32_t ple_conv_history_field_idx   = UINT32_MAX; // 5
    std::uint32_t ple_raw_tail_field_idx       = UINT32_MAX; // 6
    std::uint32_t sample_hidden_field_idx      = UINT32_MAX; // 7
    std::uint32_t mtp_conditioning_field_idx   = UINT32_MAX; // 8 (global 4H pre-final HC residual)
    std::uint32_t mtp_qsa_raw_keys_field_idx   = UINT32_MAX; // 9
    std::uint32_t mtp_qsa_first_rope_field_idx = UINT32_MAX; // 10
    std::uint32_t dflash_swa_k_field_idx       = UINT32_MAX; // 11
    std::uint32_t dflash_swa_v_field_idx       = UINT32_MAX; // 12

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

[[nodiscard]] ops::AttentionKvFormat kv_format_for_kind(model::KvQuantKind kind,
                                                        std::uint32_t block_tokens);

[[nodiscard]] Qwen4ContextLayout build_context_layout(const Qwen4Config& cfg,
                                                      const model::ExecutionTopology& topo,
                                                      model::RankId rank,
                                                      const ContextBuildOptions& opts);

} // namespace ninfer::models::qwen4
