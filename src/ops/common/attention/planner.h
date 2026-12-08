#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "ops/common/attention/operands.h"
#include "ops/common/attention/partition.h"
#include "ops/common/numeric/math.h"
#include "ops/common/target_hardware.h"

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

[[nodiscard]] inline bool is_tier1_causal_geometry(AttentionHeadGeometry g,
                                                   KvCodecKind codec) noexcept {
    const std::int32_t grp = g.group_size();
    if (g.head_dim == 256 && (grp == 4 || grp == 6 || grp == 8)) { return true; }
    if (g.head_dim == 128 && (grp == 1 || grp == 2 || grp == 4 || grp == 8) &&
        (codec == KvCodecKind::Bf16F16 || codec == KvCodecKind::Bf16Bf16 ||
         codec == KvCodecKind::Fp8G128)) {
        return true;
    }
    return false;
}

[[nodiscard]] inline std::size_t compute_partial_workspace_bytes(std::int32_t head_dim,
                                                                 std::int32_t query_heads,
                                                                 std::int32_t width,
                                                                 std::int32_t pool_splits,
                                                                 bool uses_partials) {
    if (!uses_partials || pool_splits <= 1) { return 0; }
    // Partial storage layout (independent of batch_size B when B <= pool_splits!):
    //   - partial_acc: FP32 [D, G, W, Hkv, pool_splits] == D * Hq * W * pool_splits floats
    //     Wait: each (kv_head, query_tile) has `pool_splits` slots covering `G * W` query rows
    //     (upper bound = Hq * W * pool_splits rows across all kv_heads!).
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
    return lb.finish(kAttentionWorkspaceAlign, "attn_partials");
}

[[nodiscard]] inline std::int32_t resolve_effective_sm_count(const ChipHardwareProfile& chip,
                                                             std::int32_t sm_count) {
    if (sm_count < 0) {
        throw std::invalid_argument("attention workspace: sm_count must be >= 0");
    }
    return sm_count > 0 ? sm_count : chip.sm_count;
}

[[nodiscard]] inline CausalBatchedPlan plan_causal_batched(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, KvCodecKind codec, std::int32_t batch_size,
    std::int32_t width, std::int32_t sm_count = 0, bool force_general = false) {
    if (!geometry.valid() || batch_size < 1 || width < 1) {
        throw std::invalid_argument("plan_causal_batched: invalid geometry, batch_size, or width");
    }
    const std::int32_t sms = resolve_effective_sm_count(chip, sm_count);
    const std::int32_t grp = geometry.group_size();
    const std::size_t ci   = static_cast<std::size_t>(codec);
    const std::int32_t grouped_cap = policy.grouped_max_width[ci];

    CausalBatchedPlan plan{};
    plan.codec = codec;

    if (force_general || !is_tier1_causal_geometry(geometry, codec)) {
        plan.engine     = CausalEngineKind::General;
        plan.query_tile = 16;
        plan.key_tile   = 32;
        plan.query_tiles_per_head = div_up(width * grp, plan.query_tile);
        const std::int32_t waves = width == 1 ? policy.decode_waves : policy.verify_waves;
        plan.split = compute_persistent_split_config(
            batch_size, geometry.kv_heads, plan.query_tiles_per_head, sms, waves,
            policy.max_splits_per_seq, policy.min_tiles_per_split, plan.key_tile);
        plan.workspace_bytes = compute_partial_workspace_bytes(
            geometry.head_dim, geometry.query_heads, width, plan.split.pool_splits,
            plan.split.uses_partials);
        return plan;
    }

    if (batch_size == 1 && width > grouped_cap) {
        plan.engine     = CausalEngineKind::TiledMma;
        const bool is_mxfp8_d256 =
            geometry.head_dim == 256 &&
            (codec == KvCodecKind::Fp8G128 || codec == KvCodecKind::K8V4);
        plan.query_tile = is_mxfp8_d256 ? 128 : 64;
        plan.key_tile   = 64;
        plan.query_tiles_per_head = div_up(width, plan.query_tile);
        // Split-KV for TiledMma when a narrow prefill chunk attends a huge cached prefix (< 2 waves).
        const std::int32_t q_ctas = geometry.query_heads * plan.query_tiles_per_head;
        const std::int32_t tiled_splits =
            q_ctas < sms * 2 ? std::min(policy.tiled_max_splits, div_up(sms * 2, q_ctas)) : 1;
        plan.split = PersistentSplitConfig{
            .pool_splits         = tiled_splits,
            .max_splits_per_seq  = tiled_splits,
            .min_tiles_per_split = 4,
            .key_tile            = plan.key_tile,
            .uses_partials       = tiled_splits > 1,
        };
        plan.workspace_bytes = compute_partial_workspace_bytes(
            geometry.head_dim, geometry.query_heads, width, plan.split.pool_splits,
            plan.split.uses_partials);
        return plan;
    }

    // Tier 1 GroupedMMA (decode + verify + narrow single-seq prefill)
    plan.engine     = CausalEngineKind::GroupedMma;
    const std::int32_t rows = width * grp;
    plan.query_tile = rows <= 16 ? 16 : 64;
    plan.key_tile   = 32;
    plan.query_tiles_per_head = div_up(rows, plan.query_tile);
    const std::int32_t waves  = width == 1 ? policy.decode_waves : policy.verify_waves;
    plan.split                = compute_persistent_split_config(
        batch_size, geometry.kv_heads, plan.query_tiles_per_head, sms, waves,
        policy.max_splits_per_seq, policy.min_tiles_per_split, plan.key_tile);
    plan.workspace_bytes = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, width, plan.split.pool_splits,
        plan.split.uses_partials);
    return plan;
}

[[nodiscard]] inline std::size_t plan_causal_batched_workspace_bytes(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t sm_count = 0) {
    const KvCodecKind codec = classify_kv_codec(kv_format, geometry,
                                                "causal_paged_attention_workspace");
    if (batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("causal_paged_attention_workspace: invalid batch/token range");
    }
    std::size_t peak = 0;
    // Check both Tier-1 and Tier-2 (General) so optional softcap/sinks/gate never under-allocate.
    const std::int32_t sample_hi = std::min(max_tokens, 512);
    for (std::int32_t w = min_tokens; w <= sample_hi; ++w) {
        peak = std::max(
            peak, plan_causal_batched(chip, policy, geometry, codec, batch_size, w, sm_count, false)
                      .workspace_bytes);
        peak = std::max(
            peak, plan_causal_batched(chip, policy, geometry, codec, batch_size, w, sm_count, true)
                      .workspace_bytes);
    }
    if (max_tokens > sample_hi) {
        peak = std::max(
            peak,
            plan_causal_batched(chip, policy, geometry, codec, batch_size, max_tokens, sm_count,
                                false)
                .workspace_bytes);
        peak = std::max(
            peak,
            plan_causal_batched(chip, policy, geometry, codec, batch_size, max_tokens, sm_count,
                                true)
                .workspace_bytes);
    }
    return peak;
}

[[nodiscard]] inline std::size_t plan_causal_ragged_workspace_bytes(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count = 0) {
    (void)classify_kv_codec(kv_format, geometry, "causal_paged_attention_ragged_workspace");
    if (min_tokens < 1 || max_tokens < min_tokens || min_segments < 1 ||
        max_segments < min_segments || min_segments > max_tokens) {
        throw std::invalid_argument(
            "causal_paged_attention_ragged_workspace: invalid token/segment range");
    }
    const std::int32_t sms         = resolve_effective_sm_count(chip, sm_count);
    const std::int32_t eff_max_seg = std::min(max_tokens, max_segments);
    // Ragged workspace holds:
    //   1. token-to-segment / tile metadata (4 * int32 per max_tokens)
    //   2. worst-case Split-KV partials bounded by O(target_ctas) across active short/tiled rows
    const std::int32_t worst_splits = std::max(
        eff_max_seg,
        std::min(eff_max_seg * policy.max_splits_per_seq,
                 div_up(sms * std::max(policy.decode_waves, policy.verify_waves),
                        geometry.kv_heads)));
    const std::int32_t partial_rows_tokens = std::min(max_tokens, 64);
    const std::size_t partials = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, partial_rows_tokens, worst_splits,
        worst_splits > 1);
    LayoutBuilder lb;
    (void)lb.add((static_cast<std::size_t>(max_tokens) * 2 + 16) * 4 * sizeof(std::int32_t),
                 kAttentionWorkspaceAlign, "ragged_tile_meta");
    if (partials > 0) {
        (void)lb.add(partials, kAttentionWorkspaceAlign, "ragged_partials");
    }
    return lb.finish(kAttentionWorkspaceAlign, "causal_ragged_workspace");
}

[[nodiscard]] inline ContextSwaPlan plan_context_or_swa(
    const ChipHardwareProfile& chip, const AttentionTargetPolicy& policy,
    AttentionHeadGeometry geometry, std::int32_t batch_size, std::int32_t tokens,
    std::uint32_t window_cap, std::int32_t sm_count = 0) {
    if (!geometry.valid() || batch_size < 1 || tokens < 1) {
        throw std::invalid_argument("plan_context_or_swa: invalid geometry, batch_size, or tokens");
    }
    const std::int32_t sms = resolve_effective_sm_count(chip, sm_count);
    const std::int32_t grp = geometry.group_size();
    const std::int32_t key_tile = 32;
    const std::int32_t rows     = tokens * grp;
    const bool mma_fast =
        geometry.head_dim == 128 && (grp == 3 || grp == 4 || grp == 8);
    const std::int32_t q_tile_h =
        mma_fast ? (rows <= 16 ? 16 : (rows <= 32 ? 32 : (rows <= 48 ? 48 : 64))) : 16;
    const std::int32_t q_tiles = div_up(rows, q_tile_h);
    std::int32_t max_splits     = policy.swa_max_splits;
    if (window_cap > 0U) {
        const std::int32_t window_tiles = div_up(static_cast<std::int32_t>(window_cap), key_tile);
        const std::int32_t win_split_cap =
            std::max<std::int32_t>(1, div_up(window_tiles, policy.swa_min_tiles));
        max_splits = std::min(max_splits, win_split_cap);
    }
    const auto split = compute_persistent_split_config(
        batch_size, geometry.kv_heads, q_tiles, sms, policy.swa_waves, max_splits,
        policy.swa_min_tiles, key_tile);
    const std::size_t bytes = compute_partial_workspace_bytes(
        geometry.head_dim, geometry.query_heads, tokens, split.pool_splits, split.uses_partials);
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

// Padding-aware uniform tile selector for non-causal packed attention.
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
