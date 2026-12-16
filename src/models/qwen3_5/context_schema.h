#pragma once

#include "qwen3_5/config.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/views.h"

#include <cstdint>
#include <optional>
#include <string>

namespace ninfer::models::qwen3_5 {

enum class KvQuantMode : std::uint8_t {
    Bf16     = 0,
    Int8G64  = 1,
    Fp8G128  = 2,
    Nvfp4G16 = 3,
    K8V4     = 4,
};

struct ContextBuildOptions {
    std::string model_id     = "qwen3_5";
    KvQuantMode kv_quant     = KvQuantMode::Int8G64;
    std::uint32_t block_tokens = 64; // 64 hits SM12x Tier-1 MMA fast path!
    DType linear_state_dtype    = DType::FP32;
    bool enable_mtp          = false;
    bool enable_dflash       = false;
    std::size_t reference_arena_bytes = std::size_t{8} << 30;
};

struct Qwen35ContextLayout {
    context::ContextSchema raw_schema;
    context::CompiledContextSchema compiled;
    model::PdEndpointLayout pd_layout{};

    void recompile_for_arena(std::size_t actual_arena_bytes) {
        compiled = context::compile_schema(raw_schema, actual_arena_bytes);
    }
    ops::AttentionKvFormat main_kv_format{};
    ops::AttentionKvFormat mtp_kv_format{};
    ops::AttentionKvFormat dflash_full_kv_format{};

    std::uint32_t main_kv_track_id        = UINT32_MAX;
    std::uint32_t mtp_kv_track_id         = UINT32_MAX;
    std::uint32_t dflash_full_kv_track_id = UINT32_MAX;

    // Local rank layer counts (after PP stage slicing)
    std::uint32_t local_full_attn_layers = 0;
    std::uint32_t local_gdn_layers       = 0;
    std::uint32_t local_attn_kv_heads    = 0;
    std::uint32_t local_gdn_key_heads    = 0;
    std::uint32_t local_gdn_value_heads  = 0;
    std::uint32_t local_gdn_conv_ch      = 0;

    // StateImage field indices (UINT32_MAX if absent)
    std::uint32_t gdn_recurrent_field_idx  = UINT32_MAX;
    std::uint32_t gdn_conv_field_idx       = UINT32_MAX;
    std::uint32_t continuation_field_idx   = UINT32_MAX;
    std::uint32_t dflash_swa_k_field_idx   = UINT32_MAX;
    std::uint32_t dflash_swa_v_field_idx   = UINT32_MAX;
    std::uint32_t dflash_swa_capacity      = 0;
    std::uint32_t dflash_swa_padded_cap    = 0;
    std::uint32_t dflash_swa_layers        = 0;
    std::uint32_t dflash_local_kv_heads    = 0;

    [[nodiscard]] ops::PagedKvTrackView bind_paged_track(std::uint32_t track_id,
                                                         MemorySpan arena_base,
                                                         const FixedAuxPool& aux_pool,
                                                         std::uint32_t cp_rank = 0,
                                                         std::uint32_t cp_size = 1) const;

    [[nodiscard]] ops::StateFieldSlice state_field(std::uint32_t field_idx) const;
};

[[nodiscard]] ops::AttentionKvFormat kv_format_for_mode(KvQuantMode mode,
                                                        std::uint32_t block_tokens);

[[nodiscard]] Qwen35ContextLayout build_context_layout(const Qwen35Config& cfg,
                                                       const model::ExecutionTopology& topo,
                                                       model::RankId rank,
                                                       const ContextBuildOptions& opts);

} // namespace ninfer::models::qwen3_5
