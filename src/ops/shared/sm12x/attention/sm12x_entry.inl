#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "common/attention/operands.h"
#include "common/attention/planner.h"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/context_swa/launch.h"
#include "shared/sm12x/attention/packed/launch.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace {

sm12x_attn::ContextSwaPartialView
alloc_context_swa_partials(WorkspaceArena& workspace, AttentionHeadGeometry g, std::int32_t tokens,
                           const common::PersistentSplitConfig& split) {
    if (!split.uses_partials || split.pool_splits <= 1) { return {}; }
    const std::size_t rows = static_cast<std::size_t>(g.query_heads) *
                             static_cast<std::size_t>(tokens) *
                             static_cast<std::size_t>(split.pool_splits);
    auto acc = workspace.alloc_bytes(rows * static_cast<std::size_t>(g.head_dim) * sizeof(float),
                                     common::kAttentionWorkspaceAlign);
    auto m   = workspace.alloc_bytes(rows * sizeof(float), common::kAttentionWorkspaceAlign);
    auto l   = workspace.alloc_bytes(rows * sizeof(float), common::kAttentionWorkspaceAlign);
    return sm12x_attn::ContextSwaPartialView{
        .acc = reinterpret_cast<float*>(acc.data),
        .m   = reinterpret_cast<float*>(m.data),
        .l   = reinterpret_cast<float*>(l.data),
    };
}

} // namespace

// ============================================================================
// 1. Stateless Dense & Packed Attention
// ============================================================================
void dense_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                     AttentionHeadGeometry geometry, Tensor& out, const ExecutionView& exec,
                     AttentionMathOptions opts, bool causal) {
    const auto desc = common::validate_dense_attention(q, k, v, geometry, out, opts,
                                                       exec.device_id(), "dense_attention");
    const bool simple =
        opts.logit_softcap == 0.0F && opts.sinks == nullptr && opts.output_gate == nullptr;
    float* lse = opts.lse_out != nullptr ? static_cast<float*>(opts.lse_out->data) : nullptr;
    if (simple && (geometry.head_dim == 64 || geometry.head_dim == 72)) {
        const std::int32_t tile =
            common::select_packed_uniform_tile(target_attention::kPolicy, geometry.head_dim,
                                               desc.tokens);
        const std::int32_t qtiles = tile == 1 ? desc.tokens : common::div_up(desc.tokens, tile);
        if (geometry.head_dim == 64) {
            sm12x_attn::launch_noncausal_d64(q, k, v, desc, geometry, nullptr, qtiles, 0, tile,
                                             causal, lse, out, cuda_stream_of(exec));
        } else {
            sm12x_attn::launch_noncausal_d72(q, k, v, desc, geometry, nullptr, qtiles, 0, tile,
                                             causal, lse, out, cuda_stream_of(exec));
        }
        return;
    }
    const std::int32_t qtiles = common::div_up(desc.tokens, 16);
    sm12x_attn::launch_noncausal_general(q, k, v, desc, geometry, nullptr, qtiles, 0, causal, opts,
                                         out, cuda_stream_of(exec));
}

std::size_t packed_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens,
                                                      std::int32_t min_segments,
                                                      std::int32_t max_segments, bool) {
    return common::plan_packed_attention_workspace_bytes(geometry, min_tokens, max_tokens,
                                                         min_segments, max_segments);
}

void packed_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& cu_seqlens,
                      AttentionHeadGeometry geometry, WorkspaceArena& workspace, Tensor& out,
                      const ExecutionView& exec, AttentionMathOptions opts, bool causal) {
    std::int32_t segments = 0;
    const auto desc = common::validate_packed_varlen_attention(
        q, k, v, cu_seqlens, geometry, out, opts, exec.device_id(), segments);
    if (segments == 1) {
        dense_attention(q, k, v, geometry, out, exec, opts, causal);
        return;
    }
    const bool simple =
        opts.logit_softcap == 0.0F && opts.sinks == nullptr && opts.output_gate == nullptr;
    const bool use_mma64 = simple && (geometry.head_dim == 64 || geometry.head_dim == 72);
    const std::int32_t qrows     = use_mma64 ? 64 : 16;
    const std::int32_t max_tiles = segments + (desc.tokens - segments) / qrows;
    auto scope                   = workspace.scope();
    auto tile_span               = workspace.alloc_bytes(
        static_cast<std::size_t>(max_tiles) * sizeof(sm12x_attn::PackedAttentionTile),
        common::kAttentionWorkspaceAlign);
    auto* tiles = reinterpret_cast<sm12x_attn::PackedAttentionTile*>(tile_span.data);
    sm12x_attn::launch_prepare_packed_tiles(static_cast<const std::int32_t*>(cu_seqlens.data),
                                            segments, qrows, tiles, max_tiles, desc.tokens,
                                            cuda_stream_of(exec));
    float* lse = opts.lse_out != nullptr ? static_cast<float*>(opts.lse_out->data) : nullptr;
    if (use_mma64 && geometry.head_dim == 64) {
        sm12x_attn::launch_noncausal_d64(q, k, v, desc, geometry, tiles, max_tiles, 0, 64, causal,
                                         lse, out, cuda_stream_of(exec));
    } else if (use_mma64 && geometry.head_dim == 72) {
        sm12x_attn::launch_noncausal_d72(q, k, v, desc, geometry, tiles, max_tiles, 0, 64, causal,
                                         lse, out, cuda_stream_of(exec));
    } else {
        sm12x_attn::launch_noncausal_general(q, k, v, desc, geometry, tiles, max_tiles, 0, causal,
                                             opts, out, cuda_stream_of(exec));
    }
}

void packed_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                      std::int32_t segment_length, AttentionHeadGeometry geometry, Tensor& out,
                      const ExecutionView& exec, AttentionMathOptions opts, bool causal) {
    const auto desc = common::validate_packed_uniform_attention(
        q, k, v, segment_length, geometry, out, opts, exec.device_id());
    const std::int32_t segments = desc.tokens / segment_length;
    const bool simple =
        opts.logit_softcap == 0.0F && opts.sinks == nullptr && opts.output_gate == nullptr;
    float* lse = opts.lse_out != nullptr ? static_cast<float*>(opts.lse_out->data) : nullptr;
    if (simple && (geometry.head_dim == 64 || geometry.head_dim == 72)) {
        const std::int32_t tile = common::select_packed_uniform_tile(
            target_attention::kPolicy, geometry.head_dim, segment_length);
        const std::int32_t qtiles =
            tile == 1 ? desc.tokens : segments * common::div_up(segment_length, tile);
        if (geometry.head_dim == 64) {
            sm12x_attn::launch_noncausal_d64(q, k, v, desc, geometry, nullptr, qtiles,
                                             segment_length, tile, causal, lse, out, cuda_stream_of(exec));
        } else {
            sm12x_attn::launch_noncausal_d72(q, k, v, desc, geometry, nullptr, qtiles,
                                             segment_length, tile, causal, lse, out, cuda_stream_of(exec));
        }
        return;
    }
    const std::int32_t qtiles = segments * common::div_up(segment_length, 16);
    sm12x_attn::launch_noncausal_general(q, k, v, desc, geometry, nullptr, qtiles, segment_length,
                                         causal, opts, out, cuda_stream_of(exec));
}

// ============================================================================
// 2. Causal Paged-KV Attention
// ============================================================================
std::size_t causal_paged_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                            const AttentionKvFormat& kv_format,
                                                            std::int32_t batch_size,
                                                            std::int32_t min_tokens,
                                                            std::int32_t max_tokens,
                                                            std::int32_t sm_count) {
    const auto codec =
        common::classify_kv_codec(kv_format, geometry, "causal_paged_attention_workspace");
    const bool has_tier1 = sm12x_attn::sm12x_has_tier1_causal_mma(geometry, codec);
    return common::plan_causal_batched_workspace_bytes(target_hw::kChipProfile,
                                                       target_attention::kPolicy, geometry,
                                                       kv_format, batch_size, min_tokens,
                                                       max_tokens, has_tier1, sm_count);
}

std::size_t causal_paged_attention_ragged_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count) {
    const auto codec =
        common::classify_kv_codec(kv_format, geometry, "causal_paged_attention_ragged_workspace");
    const bool has_tier1 = sm12x_attn::sm12x_has_tier1_causal_mma(geometry, codec);
    return common::plan_causal_ragged_workspace_bytes(target_hw::kChipProfile,
                                                      target_attention::kPolicy, geometry,
                                                      kv_format, min_tokens, max_tokens,
                                                      min_segments, max_segments, has_tier1,
                                                      sm_count);
}

void causal_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, AttentionHeadGeometry geometry,
                            const PagedKvTrackView& track, std::uint32_t layer_idx,
                            WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                            AttentionMathOptions opts) {
    const auto val = common::validate_causal_paged_batched(
        q, k, v, positions, valid_columns, table_rows, geometry, track, layer_idx, out, opts,
        exec.device_id());
    // All SM12x Tier-1 causal kernels and merge kernels natively support output_gate & lse_out.
    // Only softcap, sinks, HostDirect, or CP striping require the Tier-2 general kernel.
    const bool tier1_math = (opts.logit_softcap == 0.0F && opts.sinks == nullptr);
    const bool use_tier1  = tier1_math && !val.kv.host_direct &&
                           (val.kv.cp_size <= 1U || val.kv.codec == common::KvCodecKind::Int8G64 ||
                            val.kv.codec == common::KvCodecKind::Fp8G128) &&
                           val.kv.block_tokens >= 64U &&
                           sm12x_attn::sm12x_has_tier1_causal_mma(geometry, val.kv.codec);
    const auto plan = common::plan_causal_batched(
        target_hw::kChipProfile, target_attention::kPolicy, geometry, val.kv.codec, val.batch,
        val.width, use_tier1, exec.multiprocessor_count());

    auto scope = workspace.scope();
    sm12x_attn::CausalPartialView partials{};
    if (plan.split.uses_partials && plan.split.pool_splits > 1) {
        const std::size_t rows = static_cast<std::size_t>(geometry.query_heads) *
                                 static_cast<std::size_t>(val.width) *
                                 static_cast<std::size_t>(plan.split.pool_splits);
        auto acc = workspace.alloc_bytes(
            rows * static_cast<std::size_t>(geometry.head_dim) * sizeof(float),
            common::kAttentionWorkspaceAlign);
        auto m = workspace.alloc_bytes(rows * sizeof(float), common::kAttentionWorkspaceAlign);
        auto l = workspace.alloc_bytes(rows * sizeof(float), common::kAttentionWorkspaceAlign);
        partials = {reinterpret_cast<float*>(acc.data), reinterpret_cast<float*>(m.data),
                    reinterpret_cast<float*>(l.data)};
    }

    const sm12x_attn::CausalBatchedLaunchArgs args{
        .q        = static_cast<const __nv_bfloat16*>(q.data),
        .k_in     = val.appends_kv ? static_cast<const __nv_bfloat16*>(k.data) : nullptr,
        .v_in     = val.appends_kv ? static_cast<const __nv_bfloat16*>(v.data) : nullptr,
        .pos      = static_cast<const std::int32_t*>(positions.data),
        .valid    = val.masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        .tbl_rows = static_cast<const std::int32_t*>(table_rows.data),
        .out      = static_cast<__nv_bfloat16*>(out.data),
        .geom     = geometry,
        .width    = val.width,
        .batch    = val.batch,
        .codec    = val.kv.codec,
        .split    = plan.split,
        .paged    = sm12x_attn::make_paged_kv_desc(track, val.kv),
        .partials = partials,
        .mod      = sm12x_attn::make_device_modifiers(opts, val.scale),
    };

    if (plan.engine == common::CausalEngineKind::General) {
        sm12x_attn::launch_causal_general_batched(args, cuda_stream_of(exec));
        return;
    }
    if (plan.engine == common::CausalEngineKind::TiledMma) {
        switch (val.kv.codec) {
        case common::KvCodecKind::Bf16F16:
        case common::KvCodecKind::Bf16Bf16: sm12x_attn::launch_causal_bf16_tiled(args, cuda_stream_of(exec)); return;
        case common::KvCodecKind::Int8G64: sm12x_attn::launch_causal_int8_tiled(args, cuda_stream_of(exec)); return;
        case common::KvCodecKind::Fp8G128: sm12x_attn::launch_causal_fp8_tiled(args, cuda_stream_of(exec)); return;
        case common::KvCodecKind::Nvfp4G16: sm12x_attn::launch_causal_nvfp4_tiled(args, cuda_stream_of(exec)); return;
        case common::KvCodecKind::K8V4: sm12x_attn::launch_causal_k8v4_tiled(args, cuda_stream_of(exec)); return;
        }
    }
    switch (val.kv.codec) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: sm12x_attn::launch_causal_bf16_grouped(args, cuda_stream_of(exec)); return;
    case common::KvCodecKind::Int8G64: sm12x_attn::launch_causal_int8_grouped(args, cuda_stream_of(exec)); return;
    case common::KvCodecKind::Fp8G128: sm12x_attn::launch_causal_fp8_grouped(args, cuda_stream_of(exec)); return;
    case common::KvCodecKind::Nvfp4G16: sm12x_attn::launch_causal_nvfp4_grouped(args, cuda_stream_of(exec)); return;
    case common::KvCodecKind::K8V4: sm12x_attn::launch_causal_k8v4_grouped(args, cuda_stream_of(exec)); return;
    }
}

void causal_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            const RaggedBatchView& batch, AttentionHeadGeometry geometry,
                            const PagedKvTrackView& track, std::uint32_t layer_idx,
                            WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                            AttentionMathOptions opts) {
    const auto val = common::validate_causal_paged_ragged(q, k, v, batch, geometry, track,
                                                          layer_idx, out, opts, exec.device_id());
    const auto kv_fmt = kv_format_from_track(track, opts.hadamard_k, opts.hadamard_v);
    const bool has_tier1 = sm12x_attn::sm12x_has_tier1_causal_mma(geometry, val.kv.codec);
    const std::size_t req_ws = common::plan_causal_ragged_workspace_bytes(
        target_hw::kChipProfile, target_attention::kPolicy, geometry, kv_fmt, batch.total_tokens,
        batch.total_tokens, batch.num_seqs, batch.num_seqs, has_tier1, exec.multiprocessor_count());
    auto scope   = workspace.scope();
    auto ws_span = workspace.alloc_bytes(req_ws, common::kAttentionWorkspaceAlign);
    sm12x_attn::launch_causal_ragged_attention(
        q, k, v, batch, geometry, val, sm12x_attn::make_paged_kv_desc(track, val.kv),
        sm12x_attn::make_device_modifiers(opts, val.scale), target_attention::kPolicy,
        exec.multiprocessor_count(), ws_span.data, ws_span.bytes, out, cuda_stream_of(exec));
}

// ============================================================================
// 3. Persistent Context-Query Attention
// ============================================================================
std::size_t context_query_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                             std::int32_t batch_size,
                                                             std::int32_t min_tokens,
                                                             std::int32_t max_tokens,
                                                             std::int32_t sm_count) {
    if (batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("context_query_attention_workspace: invalid batch/token range");
    }
    const bool has_tier1 = sm12x_attn::sm12x_has_tier1_context_swa_mma(geometry);
    std::size_t peak     = 0;
    for (std::int32_t t = min_tokens; t <= max_tokens; ++t) {
        peak = std::max(peak,
                        common::plan_context_or_swa(target_hw::kChipProfile,
                                                    target_attention::kPolicy, geometry, batch_size,
                                                    t, 0U, false, sm_count)
                            .workspace_bytes);
        if (has_tier1) {
            peak = std::max(peak,
                            common::plan_context_or_swa(target_hw::kChipProfile,
                                                        target_attention::kPolicy, geometry,
                                                        batch_size, t, 0U, true, sm_count)
                                .workspace_bytes);
        }
    }
    return peak;
}

void context_query_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                             const Tensor& context_lengths, const Tensor& valid_columns,
                             const Tensor& table_rows, AttentionHeadGeometry geometry,
                             const PagedKvTrackView& context, std::uint32_t layer_idx,
                             WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                             AttentionMathOptions opts, bool causal) {
    const auto v = common::validate_context_query_attention(
        q, query_k, query_v, context_lengths, valid_columns, table_rows, geometry, context,
        layer_idx, out, opts, exec.device_id());
    const bool simple_math =
        opts.logit_softcap == 0.0F && opts.sinks == nullptr && opts.output_gate == nullptr;
    const bool use_tier1 =
        simple_math && !v.kv.host_direct && sm12x_attn::sm12x_has_tier1_context_swa_mma(geometry);
    const auto plan = common::plan_context_or_swa(
        target_hw::kChipProfile, target_attention::kPolicy, geometry, v.batch, v.tokens, 0U,
        use_tier1, exec.multiprocessor_count());
    auto scope   = workspace.scope();
    auto partials = alloc_context_swa_partials(workspace, geometry, v.tokens, plan.split);
    const auto paged = sm12x_attn::make_paged_kv_desc(context, v.kv);
    const sm12x_attn::ContextSwaLaunchArgs args{
        .q                   = static_cast<const __nv_bfloat16*>(q.data),
        .query_k             = static_cast<const __nv_bfloat16*>(query_k.data),
        .query_v             = static_cast<const __nv_bfloat16*>(query_v.data),
        .anchor              = static_cast<const std::int32_t*>(context_lengths.data),
        .valid               = static_cast<const std::int32_t*>(valid_columns.data),
        .tbl_rows            = static_cast<const std::int32_t*>(table_rows.data),
        .out                 = static_cast<__nv_bfloat16*>(out.data),
        .geom                = geometry,
        .tokens              = v.tokens,
        .batch               = v.batch,
        .window              = 0U,
        .anchor_is_positions = false,
        .split               = plan.split,
        .partials            = partials,
        .mod                 = sm12x_attn::make_device_modifiers(opts, v.scale),
    };
    sm12x_attn::launch_context_paged_attention(args, paged, causal, cuda_stream_of(exec));
}

// ============================================================================
// 4. Persistent Cyclic-Ring Sliding Window Attention
// ============================================================================
std::size_t cyclic_sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window, CyclicWindowMode,
    std::int32_t batch_size, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t sm_count) {
    if (window < 1U || batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument(
            "cyclic_sliding_window_attention_workspace: invalid window/batch/token range");
    }
    const bool has_tier1 = sm12x_attn::sm12x_has_tier1_context_swa_mma(geometry);
    std::size_t peak     = 0;
    for (std::int32_t t = min_tokens; t <= max_tokens; ++t) {
        peak = std::max(peak,
                        common::plan_context_or_swa(target_hw::kChipProfile,
                                                    target_attention::kPolicy, geometry, batch_size,
                                                    t, window, false, sm_count)
                            .workspace_bytes);
        if (has_tier1) {
            peak = std::max(peak,
                            common::plan_context_or_swa(target_hw::kChipProfile,
                                                        target_attention::kPolicy, geometry,
                                                        batch_size, t, window, true, sm_count)
                                .workspace_bytes);
        }
    }
    return peak;
}

void cyclic_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const CyclicWindowAnchor& anchor, const Tensor& valid_columns,
                                     AttentionHeadGeometry geometry, std::uint32_t window,
                                     CyclicWindowMode mode, const CyclicKvRingView& context,
                                     WorkspaceArena& workspace, Tensor& out,
                                     const ExecutionView& exec, AttentionMathOptions opts) {
    const auto v = common::validate_cyclic_swa_attention(
        q, query_k, query_v, anchor, valid_columns, geometry, window, mode, context, out, opts,
        exec.device_id());
    const bool simple_math =
        opts.logit_softcap == 0.0F && opts.sinks == nullptr && opts.output_gate == nullptr;
    const bool use_tier1 = simple_math && sm12x_attn::sm12x_has_tier1_context_swa_mma(geometry);
    const auto plan = common::plan_context_or_swa(
        target_hw::kChipProfile, target_attention::kPolicy, geometry, v.batch, v.tokens, window,
        use_tier1, exec.multiprocessor_count());
    auto scope    = workspace.scope();
    auto partials = alloc_context_swa_partials(workspace, geometry, v.tokens, plan.split);
    const auto ring = sm12x_attn::make_cyclic_ring_desc(context, v);
    const sm12x_attn::ContextSwaLaunchArgs args{
        .q                   = static_cast<const __nv_bfloat16*>(q.data),
        .query_k             = static_cast<const __nv_bfloat16*>(query_k.data),
        .query_v             = static_cast<const __nv_bfloat16*>(query_v.data),
        .anchor              = static_cast<const std::int32_t*>(anchor.data.data),
        .valid               = static_cast<const std::int32_t*>(valid_columns.data),
        .tbl_rows            = nullptr,
        .out                 = static_cast<__nv_bfloat16*>(out.data),
        .geom                = geometry,
        .tokens              = v.tokens,
        .batch               = v.batch,
        .window              = window,
        .anchor_is_positions = (mode != CyclicWindowMode::BlockWide),
        .split               = plan.split,
        .partials            = partials,
        .mod                 = sm12x_attn::make_device_modifiers(opts, v.scale),
    };
    switch (mode) {
    case CyclicWindowMode::Symmetric:
        sm12x_attn::launch_cyclic_swa_symmetric(args, ring, cuda_stream_of(exec));
        return;
    case CyclicWindowMode::Causal:
        sm12x_attn::launch_cyclic_swa_causal(args, ring, cuda_stream_of(exec));
        return;
    case CyclicWindowMode::BlockWide:
        sm12x_attn::launch_cyclic_swa_blockwide(args, ring, cuda_stream_of(exec));
        return;
    }
    throw std::invalid_argument("cyclic_sliding_window_attention: unknown CyclicWindowMode");
}

} // namespace ninfer::ops
