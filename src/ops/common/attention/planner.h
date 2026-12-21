#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "common/attention/operands.h"
#include "common/attention/partition.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::common {

// Per-target attention tuning policy (supplied by targets/<target>/attention/policy.h).
// Strictly separates empirical scheduling heuristics from pure chip physical specs.
struct AttentionTargetPolicy {
    // Persistent wave multipliers for Decode (W == 1) and Verify (2 <= W <= 16)
    std::int32_t decode_waves         = 2;
    std::int32_t verify_waves         = 2;
    std::int32_t max_splits_per_seq   = 64;
    std::int32_t min_tiles_per_split  = 2;
    // Context-query / Cyclic-SWA persistent wave budget & split cap
    std::int32_t swa_waves            = 2;
    std::int32_t swa_max_splits       = 32;
    std::int32_t swa_min_tiles        = 2;
    // Per-codec GroupedMMA -> TiledMMA width crossover (indexed by KvCodecKind 0..5)
    std::array<std::int32_t, 6> grouped_max_width{256, 256, 128, 80, 64, 80};
    // TiledMMA Prefill Split-KV cap (for long cached prefix + narrow prefill chunk)
    std::int32_t tiled_max_splits     = 16;
    // Vision uniform segment_length thresholds
    bool enable_vision_singleton64    = false;
    std::int32_t vision_d64_tile128_min_seg = 0; // 0 = disabled; e.g. 4096 on Spark
};

enum class CausalEngineKind : std::uint8_t {
    GroupedMma = 0,
    TiledMma   = 1,
    General    = 2,
};

struct CausalBatchedPlan {
    CausalEngineKind engine = CausalEngineKind::General;
    KvCodecKind codec       = KvCodecKind::Bf16F16;
    std::int32_t query_tile = 16;
    std::int32_t key_tile   = 32;
    std::int32_t query_tiles_per_head = 1;
    PersistentSplitConfig split{};
    std::size_t workspace_bytes = 0;
};

struct ContextSwaPlan {
    std::int32_t key_tile = 32;
    std::int32_t query_tiles_per_head = 1;
    PersistentSplitConfig split{};
    std::size_t workspace_bytes = 0;
};

inline constexpr std::size_t kAttentionWorkspaceAlign = 256;
inline constexpr std::int32_t kPackedDescriptorRows   = 64;

[[nodiscard]] inline constexpr bool is_mxfp8_kv_codec(KvCodecKind codec) noexcept {
    return codec == KvCodecKind::Fp8G128 || codec == KvCodecKind::K8V4;
}

[[nodiscard]] inline constexpr bool is_quantized_kv_codec(KvCodecKind codec) noexcept {
    return codec != KvCodecKind::Bf16F16 && codec != KvCodecKind::Bf16Bf16;
}

[[nodiscard]] inline std::size_t split_pool_bytes(int batch, int pool) {
    if (batch <= kWarpPoolRows) { return 0; }
    return align_up<256>(sizeof(SplitPoolHeader) + align_up<4>(batch) * sizeof(StatelessRowSplit) +
                         pool * sizeof(SplitPlanWorker));
}

[[nodiscard]] inline std::size_t
compute_partial_workspace_bytes(std::int32_t head_dim, std::int32_t query_heads, std::int32_t width,
                                std::int32_t pool_splits, bool uses_partials, int batch = 1) {
    if (!uses_partials || pool_splits <= 1) { return 0; }
    // Partial storage layout (independent of batch_size B when B <= pool_splits):
    //   - partial_acc: FP32 [D, Hq, W, pool_splits]
    //   - partial_m:   FP32 [Hq, W, pool_splits]
    //   - partial_l:   FP32 [Hq, W, pool_splits]
    const std::size_t rows = static_cast<std::size_t>(query_heads) *
                             static_cast<std::size_t>(width) *
                             static_cast<std::size_t>(pool_splits);
    LayoutBuilder lb;
    (void)lb.add(rows * static_cast<std::size_t>(head_dim) * sizeof(float),
                 kAttentionWorkspaceAlign, "attn_partial_acc");
    (void)lb.add(rows * sizeof(float), kAttentionWorkspaceAlign, "attn_partial_m");
    (void)lb.add(rows * sizeof(float), kAttentionWorkspaceAlign, "attn_partial_l");
    return lb.finish(kAttentionWorkspaceAlign, "attn_partials") +
           split_pool_bytes(batch, pool_splits);
}

[[nodiscard]] inline std::int32_t resolve_effective_sm_count(const ChipHardwareProfile& chip,
                                                             std::int32_t sm_count) {
    if (sm_count < 0) {
        throw std::invalid_argument("attention workspace: sm_count must be >= 0");
    }
    return sm_count > 0 ? sm_count : chip.sm_count;
}

// Unified Tier-1 GroupedMMA tile & split-KV schedule (shared by Batched AND Ragged short paths!).
[[nodiscard]] inline CausalBatchedPlan plan_causal_grouped_schedule(
    const AttentionTargetPolicy& policy, AttentionHeadGeometry geometry, KvCodecKind codec,
    std::int32_t batch_size, std::int32_t width, std::int32_t sms) {
    const std::int32_t grp      = geometry.group_size();
    const bool is_mxfp8         = is_mxfp8_kv_codec(codec);
    const bool is_nvfp4         = (codec == KvCodecKind::Nvfp4G16);
    const bool is_quant         = is_quantized_kv_codec(codec);
    const std::int32_t rows     = width * grp;

    CausalBatchedPlan plan{};
    plan.engine = CausalEngineKind::GroupedMma;
    plan.codec  = codec;

    if (is_quant) {
        const std::int32_t tok_cap  = std::min<std::int32_t>(8, std::max<std::int32_t>(1, 64 / grp));
        const std::int32_t tok_tile = (width <= tok_cap) ? width : tok_cap;
        const std::int32_t rtiles   = div_up(tok_tile * grp, 16);
        plan.query_tile             = rtiles * 16;
        if (is_mxfp8) {
            plan.key_tile = (width == 1) ? 32 : 64;
        } else if (is_nvfp4) {
            plan.key_tile = (rtiles <= 2) ? 32 : 64;
        } else { // INT8
            plan.key_tile = (grp == 8 && rtiles >= 3) ? 64 : 32;
        }
        plan.query_tiles_per_head = div_up(width, tok_tile);
    } else {
        plan.query_tile           = rows <= 16 ? 16 : 64;
        plan.key_tile             = 32;
        plan.query_tiles_per_head = div_up(rows, plan.query_tile);
    }

    const std::int32_t indep_tiles = batch_size * geometry.kv_heads * plan.query_tiles_per_head;
    const auto underfills_sms_90pct = [&](std::int32_t tiles) {
        if (tiles <= 0 || sms <= 0) { return false; }
        const std::int64_t filled = static_cast<std::int64_t>(sms / tiles) * tiles;
        return filled * 10 < static_cast<std::int64_t>(sms) * 9;
    };
    const std::int32_t waves =
        is_quant
            ? ((plan.key_tile == 32 || underfills_sms_90pct(indep_tiles)) ? policy.decode_waves : 1)
            : (width == 1 ? policy.decode_waves : policy.verify_waves);
    const std::int32_t min_t =
        is_quant ? std::max<std::int32_t>(4, policy.min_tiles_per_split) : policy.min_tiles_per_split;
    plan.split = compute_persistent_split_config(
        batch_size, geometry.kv_heads, plan.query_tiles_per_head, sms, waves,
        policy.max_splits_per_seq, min_t, plan.key_tile, width);
    plan.workspace_bytes = compute_partial_workspace_bytes(geometry.head_dim, geometry.query_heads,
                                                           width, plan.split.pool_splits,
                                                           plan.split.uses_partials, batch_size);
    return plan;
}

// Unified Tier-1 TiledMMA tile & Split-KV schedule (shared by Batched Prefill AND Ragged long paths!).
[[nodiscard]] inline CausalBatchedPlan plan_causal_tiled_schedule(
    const AttentionTargetPolicy& policy, AttentionHeadGeometry geometry, KvCodecKind codec,
    std::int32_t width, std::int32_t q_tiles_per_head, std::int32_t sms,
    bool allow_4wave_mxfp8 = false, std::int32_t min_tiles_override = 0) {
    const bool is_mxfp8 = is_mxfp8_kv_codec(codec);

    CausalBatchedPlan plan{};
    plan.engine               = CausalEngineKind::TiledMma;
    plan.codec                = codec;
    plan.query_tile           = is_mxfp8 ? 128 : 64;
    plan.key_tile             = 64;
    plan.query_tiles_per_head = q_tiles_per_head > 0 ? q_tiles_per_head : div_up(width, plan.query_tile);

    const std::int32_t q_ctas = geometry.query_heads * plan.query_tiles_per_head;
    const std::int32_t eff_cap =
        is_mxfp8 ? policy.tiled_max_splits
                 : ((q_ctas >= sms) ? std::min<std::int32_t>(policy.tiled_max_splits, 3)
                                    : policy.tiled_max_splits);
    const std::int32_t wave_limit = (is_mxfp8 && allow_4wave_mxfp8) ? (sms * 4) : (sms * 2);
    const std::int32_t tiled_splits =
        q_ctas < wave_limit ? select_tiled_makespan_splits(q_ctas, sms, eff_cap) : 1;
    const std::int32_t min_tiles =
        min_tiles_override > 0 ? min_tiles_override : (is_mxfp8 ? 8 : 16);

    plan.split = PersistentSplitConfig{
        .pool_splits         = tiled_splits,
        .max_splits_per_seq  = tiled_splits,
        .min_tiles_per_split = min_tiles,
        .key_tile            = plan.key_tile,
        .uses_partials       = tiled_splits > 1,
    };
    plan.workspace_bytes = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, width, plan.split.pool_splits,
        plan.split.uses_partials);
    return plan;
}

[[nodiscard]] inline CausalBatchedPlan
plan_causal_general_schedule(const AttentionTargetPolicy& policy, AttentionHeadGeometry geometry,
                             KvCodecKind codec, int batch_size, int width, int sms) {
    CausalBatchedPlan plan{};
    plan.engine               = CausalEngineKind::General;
    plan.codec                = codec;
    plan.query_tile           = 16;
    plan.key_tile             = 32;
    plan.query_tiles_per_head = div_up(width * geometry.group_size(), plan.query_tile);
    const std::int32_t waves  = width == 1 ? policy.decode_waves : policy.verify_waves;
    plan.split                = compute_persistent_split_config(
        batch_size, geometry.kv_heads, plan.query_tiles_per_head, sms, waves,
        policy.max_splits_per_seq, policy.min_tiles_per_split, plan.key_tile, width);
    plan.workspace_bytes = compute_partial_workspace_bytes(geometry.head_dim, geometry.query_heads,
                                                           width, plan.split.pool_splits,
                                                           plan.split.uses_partials, batch_size);
    return plan;
}

[[nodiscard]] inline CausalBatchedPlan plan_causal_batched(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, KvCodecKind codec, std::int32_t batch_size,
    std::int32_t width, bool use_tier1_mma = true, std::int32_t sm_count = 0) {
    if (!geometry.valid() || batch_size < 1 || width < 1) {
        throw std::invalid_argument("plan_causal_batched: invalid geometry, batch_size, or width");
    }
    const std::int32_t sms         = resolve_effective_sm_count(chip, sm_count);
    const std::size_t ci   = static_cast<std::size_t>(codec);
    const std::int32_t grouped_cap = policy.grouped_max_width[ci];

    if (!use_tier1_mma) {
        return plan_causal_general_schedule(policy, geometry, codec, batch_size, width, sms);
    }

    if (batch_size == 1 && width > grouped_cap) {
        return plan_causal_tiled_schedule(policy, geometry, codec, width, 0, sms,
                                          /*allow_4wave_mxfp8=*/true);
    }
    return plan_causal_grouped_schedule(policy, geometry, codec, batch_size, width, sms);
}

[[nodiscard]] inline std::size_t plan_causal_batched_workspace_bytes(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, bool has_tier1_mma = true,
    std::int32_t sm_count = 0) {
    const KvCodecKind codec = classify_kv_codec(kv_format, geometry,
                                                "causal_paged_attention_workspace");
    if (batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("causal_paged_attention_workspace: invalid batch/token range");
    }
    std::size_t peak = 0;
    // Check both General (Tier-2) and Tier-1 (if available) so optional softcap/sinks/CP never under-allocate.
    const std::int32_t sample_hi = std::min(max_tokens, 512);
    for (std::int32_t w = min_tokens; w <= sample_hi; ++w) {
        peak = std::max(
            peak,
            plan_causal_batched(chip, policy, geometry, codec, batch_size, w, false, sm_count)
                .workspace_bytes);
        if (has_tier1_mma) {
            peak = std::max(
                peak,
                plan_causal_batched(chip, policy, geometry, codec, batch_size, w, true, sm_count)
                    .workspace_bytes);
        }
    }
    if (max_tokens > sample_hi) {
        peak = std::max(
            peak,
            plan_causal_batched(chip, policy, geometry, codec, batch_size, max_tokens, false,
                                sm_count)
                .workspace_bytes);
        if (has_tier1_mma) {
            peak = std::max(
                peak,
                plan_causal_batched(chip, policy, geometry, codec, batch_size, max_tokens, true,
                                    sm_count)
                    .workspace_bytes);
        }
    }
    return peak;
}

// Short and long attention execute serially, so their partial buffers can overlap.
// Only split tiles need partials. Each consumes one extra slot or more, hence at most
// twice the extra budget of partial slots, independent of total query length.
inline constexpr int kRaggedShortCap    = 16;
inline constexpr int kRaggedGeneralRows = 8;

struct RaggedPoolLayout {
    int max_tiles;
    int extra;
    int work_slots;
    int partial_slots;
    std::size_t tile_offset;
    std::size_t work_offset;
    std::size_t partial_offset;
};

[[nodiscard]] inline RaggedPoolLayout ragged_pool_layout(int tokens, int segments, int br,
                                                         int heads, int sms, int cap) {
    const int tiles = br == kRaggedGeneralRows ? segments + (tokens - segments) / br
                                               : std::min(tokens / (kRaggedShortCap + 1),
                                                          segments + (tokens - segments) / br);
    // MXFP8 uses twice the query height. Keep the four-wave cutover of
    // its tiled schedule so partially populated waves can share the pool.
    const int waves        = br == 128 ? 4 : 2;
    const int extra        = std::min(tiles * (cap - 1), std::max(1, waves * sms / heads));
    const int work         = br == kRaggedGeneralRows ? 0 : tiles + extra;
    const auto tile_off    = align_up<256>(64U + segments * 16ULL);
    const auto work_off    = align_up<256>(tile_off + tiles * 32ULL);
    const auto partial_off = align_up<256>(work_off + work * 32ULL);
    return {tiles, extra, work, std::min(work, 2 * extra), tile_off, work_off, partial_off};
}

[[nodiscard]] inline std::size_t plan_causal_ragged_workspace_bytes(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    bool has_tier1_mma = true, std::int32_t sm_count = 0) {
    const KvCodecKind codec =
        classify_kv_codec(kv_format, geometry, "causal_paged_attention_ragged_workspace");
    if (min_tokens < 1 || max_tokens < min_tokens || min_segments < 1 ||
        max_segments < min_segments || min_segments > max_tokens) {
        throw std::invalid_argument(
            "causal_paged_attention_ragged_workspace: invalid token/segment range");
    }
    const std::int32_t sms         = resolve_effective_sm_count(chip, sm_count);
    const std::int32_t eff_max_seg = std::min(max_tokens, max_segments);
    const bool is_mxfp8            = is_mxfp8_kv_codec(codec);
    const auto general             = ragged_pool_layout(max_tokens, eff_max_seg, kRaggedGeneralRows,
                                                        geometry.query_heads, sms, 1);
    const auto long_pool = ragged_pool_layout(max_tokens, eff_max_seg, is_mxfp8 ? 128 : 64,
                                              geometry.query_heads, sms, policy.tiled_max_splits);
    const int raw = sms * std::max(policy.decode_waves, policy.verify_waves) / geometry.kv_heads;
    const int worst_short_splits = std::min(
        eff_max_seg * policy.max_splits_per_seq,
        std::max(raw, eff_max_seg + std::min(std::max(1, raw), policy.max_splits_per_seq)));
    const std::size_t short_partials = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, std::min(max_tokens, kRaggedShortCap),
        worst_short_splits, worst_short_splits > 1, eff_max_seg);
    const auto general_bytes = general.partial_offset + short_partials;
    if (!has_tier1_mma) { return general_bytes; }
    const std::size_t long_partials = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, is_mxfp8 ? 128 : 64, long_pool.partial_slots,
        long_pool.partial_slots > 1);
    std::size_t single_seq_grouped_partials = 0;
    {
        const std::int32_t gcap =
            std::min(max_tokens, policy.grouped_max_width[static_cast<std::size_t>(codec)]);
        for (std::int32_t w = 1; w <= gcap; ++w) {
            single_seq_grouped_partials = std::max(
                single_seq_grouped_partials,
                plan_causal_grouped_schedule(policy, geometry, codec, 1, w, sms).workspace_bytes);
        }
    }
    // Preserve the single-sequence fast path envelope. A split is possible only
    // below the wave limit. Bound width by that tile count, even for very large T.
    const int br = is_mxfp8 ? 128 : 64;
    const int hi = std::min(div_up(max_tokens, br), div_up(2 * sms, geometry.query_heads));
    std::size_t single_seq_tiled = 0;
    for (int t = 1; t <= hi; ++t) {
        const auto plan  = plan_causal_tiled_schedule(policy, geometry, codec,
                                                      std::min(max_tokens, t * br), t, sms);
        single_seq_tiled = std::max(single_seq_tiled, plan.workspace_bytes);
    }
    return std::max({general_bytes, single_seq_grouped_partials, single_seq_tiled,
                     long_pool.partial_offset + std::max(short_partials, long_partials)});
}

[[nodiscard]] inline ContextSwaPlan plan_context_or_swa(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, std::int32_t batch_size, std::int32_t tokens,
    std::uint32_t window_cap, bool use_tier1_mma = true, std::int32_t sm_count = 0) {
    if (!geometry.valid() || batch_size < 1 || tokens < 1) {
        throw std::invalid_argument("plan_context_or_swa: invalid geometry, batch_size, or tokens");
    }
    const std::int32_t sms      = resolve_effective_sm_count(chip, sm_count);
    const std::int32_t grp      = geometry.group_size();
    const std::int32_t key_tile = 32;
    const std::int32_t rows     = tokens * grp;
    const std::int32_t q_tile_h =
        use_tier1_mma ? (rows <= 16 ? 16 : (rows <= 32 ? 32 : (rows <= 48 ? 48 : 64))) : 16;
    const std::int32_t q_tiles = div_up(rows, q_tile_h);
    std::int32_t max_splits     = policy.swa_max_splits;
    if (window_cap > 0U) {
        const std::int32_t window_tiles =
            div_up(static_cast<std::int32_t>(window_cap), key_tile) + div_up(tokens, key_tile);
        const std::int32_t win_split_cap =
            std::max<std::int32_t>(1, div_up(window_tiles, policy.swa_min_tiles));
        max_splits = std::min(max_splits, win_split_cap);
    }
    auto split = compute_persistent_split_config(batch_size, geometry.kv_heads, q_tiles, sms,
                                                 policy.swa_waves, max_splits, policy.swa_min_tiles,
                                                 key_tile, tokens);
    const std::int64_t base_ctas =
        static_cast<std::int64_t>(batch_size) * geometry.kv_heads * q_tiles;
    if (sms > 0 && base_ctas >= sms) {
        split.pool_splits   = batch_size;
        split.uses_partials = false;
    } else if (batch_size > 1 && split.pool_splits > batch_size &&
               split.pool_splits < batch_size * 2 &&
               batch_size < sms * policy.swa_waves / (geometry.kv_heads * q_tiles)) {
        if (max_splits >= 2 && window_cap > 0U) {
            const std::int32_t target_per_seq = std::clamp<std::int32_t>(
                div_up(sms * 4, batch_size * geometry.kv_heads * q_tiles), 2, max_splits);
            split.pool_splits   = batch_size * target_per_seq;
            split.uses_partials = true;
        } else if (tokens > 16) {
            split.pool_splits   = batch_size;
            split.uses_partials = false;
        }
    }
    const std::size_t bytes =
        compute_partial_workspace_bytes(geometry.head_dim, geometry.query_heads, tokens,
                                        split.pool_splits, split.uses_partials, batch_size);
    return ContextSwaPlan{
        .key_tile             = key_tile,
        .query_tiles_per_head = q_tiles,
        .split                = split,
        .workspace_bytes      = bytes,
    };
}

[[nodiscard]] inline std::size_t plan_packed_attention_workspace_bytes(
    AttentionHeadGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments) {
    if (!geometry.valid() || geometry.head_dim < 16 || geometry.head_dim > 256 ||
        (geometry.head_dim % 8) != 0) {
        throw std::invalid_argument("packed_attention_workspace: invalid geometry");
    }
    if (min_tokens < 1 || max_tokens < min_tokens || min_segments < 1 ||
        max_segments < min_segments || min_segments > max_tokens) {
        throw std::invalid_argument("packed_attention_workspace: invalid token/segment envelope");
    }
    const std::int32_t eff_max_segs = std::min(max_tokens, max_segments);
    if (eff_max_segs == 1) { return 0; }
    // Worst-case tile descriptors across min tile height 16: at most S + (T - S)/16 tiles of int4.
    const std::int32_t max_tiles = eff_max_segs + (max_tokens - eff_max_segs) / 16;
    LayoutBuilder lb;
    (void)lb.add(static_cast<std::size_t>(max_tiles) * 4 * sizeof(std::int32_t),
                 kAttentionWorkspaceAlign, "packed_tile_descriptors");
    return lb.finish(kAttentionWorkspaceAlign, "packed_workspace");
}

// Padding-aware uniform tile selector for packed/stateless attention.
[[nodiscard]] inline std::int32_t select_packed_uniform_tile(const AttentionTargetPolicy& policy,
                                                             std::int32_t head_dim,
                                                             std::int32_t segment_length) noexcept {
    if (head_dim == 64) {
        if (policy.enable_vision_singleton64 && segment_length == 1) { return 1; }
        if (policy.vision_d64_tile128_min_seg > 0 &&
            segment_length >= policy.vision_d64_tile128_min_seg) {
            return 128;
        }
        if (segment_length <= 16) { return 16; }
        if (segment_length <= 32) { return 32; }
        return 64;
    }
    // Measured MMA issue rates approximately 3:6:8 for 16/32/64 tiles.
    constexpr std::int32_t kTiles[3] = {16, 32, 64};
    constexpr std::int32_t kRates[3] = {3, 6, 8};
    std::int32_t best_tile           = kTiles[0];
    std::int64_t best_padded         = round_up<std::int64_t>(segment_length, best_tile);
    std::int64_t best_area           = best_padded * best_padded;
    std::int32_t best_rate           = kRates[0];
    for (int i = 1; i < 3; ++i) {
        const std::int64_t padded = round_up<std::int64_t>(segment_length, kTiles[i]);
        const std::int64_t area   = padded * padded;
        if (area * best_rate < best_area * kRates[i]) {
            best_tile = kTiles[i];
            best_area = area;
            best_rate = kRates[i];
        }
    }
    return best_tile;
}

} // namespace ninfer::ops::common
