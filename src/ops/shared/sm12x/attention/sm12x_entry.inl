#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"
#include "common/attention/indexer_operands.h"
#include "common/attention/qsa_operands.h"
#include "shared/sm12x/attention/indexer/launch.h"
#include "shared/sm12x/attention/qsa/launch.h"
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

common::SplitPoolHeader* alloc_split_pool(WorkspaceArena& workspace, int batch,
                                           const common::PersistentSplitConfig& split) {
    if (!split.uses_partials || batch <= common::kWarpPoolRows) { return nullptr; }
    return reinterpret_cast<common::SplitPoolHeader*>(workspace.alloc_bytes(
        common::split_pool_bytes(batch, split.pool_splits), common::kAttentionWorkspaceAlign).data);
}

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
        .device_id = q.device_id,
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
        .split_plan = alloc_split_pool(workspace, val.batch, plan.split),
    };
    if (args.split_plan) { sm12x_attn::launch_split_pool(args, cuda_stream_of(exec)); }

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
    const auto mod       = sm12x_attn::make_device_modifiers(opts, val.scale);
    const bool tier1_ok  = (mod.logit_softcap == 0.0F && mod.sinks == nullptr) &&
                          !val.kv.host_direct &&
                          (val.kv.cp_size <= 1U || val.kv.codec == common::KvCodecKind::Int8G64 ||
                           val.kv.codec == common::KvCodecKind::Fp8G128) &&
                          val.kv.block_tokens >= 64U && has_tier1;
    const std::int32_t sms = exec.multiprocessor_count();
    std::size_t req_ws     = 0;
    if (tier1_ok && batch.max_seqlen == 1 && batch.total_tokens == batch.num_seqs) {
        req_ws = common::plan_causal_grouped_schedule(target_attention::kPolicy, geometry,
                                                      val.kv.codec, batch.num_seqs, 1, sms)
                     .workspace_bytes;
    } else if (tier1_ok && batch.num_seqs == 1) {
        const std::int32_t gcap =
            target_attention::kPolicy.grouped_max_width[static_cast<std::size_t>(val.kv.codec)];
        if (batch.total_tokens <= gcap) {
            req_ws = common::plan_causal_grouped_schedule(target_attention::kPolicy, geometry,
                                                          val.kv.codec, 1, batch.total_tokens, sms)
                         .workspace_bytes;
        } else {
            req_ws = common::plan_causal_tiled_schedule(target_attention::kPolicy, geometry,
                                                        val.kv.codec, batch.total_tokens, 0, sms)
                         .workspace_bytes;
        }
    } else {
        req_ws = common::plan_causal_ragged_workspace_bytes(
            target_hw::kChipProfile, target_attention::kPolicy, geometry, kv_fmt, 1,
            batch.total_tokens, 1, batch.num_seqs, tier1_ok, sms);
    }
    auto scope   = workspace.scope();
    auto ws_span = workspace.alloc_bytes(req_ws, common::kAttentionWorkspaceAlign);
    sm12x_attn::launch_causal_ragged_attention(
        q, k, v, batch, geometry, val, sm12x_attn::make_paged_kv_desc(track, val.kv), mod,
        target_attention::kPolicy, sms, ws_span.data, ws_span.bytes, out, cuda_stream_of(exec));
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
        .split_plan = alloc_split_pool(workspace, v.batch, plan.split),
    };
    if (args.split_plan) { sm12x_attn::launch_split_pool(args, cuda_stream_of(exec)); }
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
        .split_plan = alloc_split_pool(workspace, v.batch, plan.split),
    };
    if (args.split_plan) { sm12x_attn::launch_split_pool(args, cuda_stream_of(exec)); }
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


// ============================================================================
// 5. Unified Cross-Model Sparse Block Indexer (QSA + KPool MLA)
// ============================================================================
namespace {

void run_sparse_block_indexer(const Tensor& index_query, const Tensor& head_weights,
                              const PagedKvTrackView& index_track, const Tensor* positions,
                              const Tensor* valid_columns, const Tensor* table_rows,
                              const RaggedBatchView* ragged, const common::ValidatedIndexerOperands& v,
                              WorkspaceArena& workspace, SparseBlockSelection& out,
                              const ExecutionView& exec) {
    const std::int32_t Q = v.is_ragged ? v.tokens : (v.tokens * v.batch);
    if (Q <= 0) { return; }

    // Strictly O(1) L-independent L2-resident score slab: cap at L2/3 so (keys + scores + cands)
    // remain 100% L2-resident with zero DRAM score spill on every GPU architecture!
    //   RTX 5090 (96 MiB L2) -> 32 MiB slab -> q_win up to 512 (512q x 64K in 1 single L2-resident window)
    //   DGX Spark (24 MiB L2) -> 8 MiB slab -> q_win up to 128 (128q x 64K windows, 0 DRAM score spill!)
    // Size slab_parts to cover the track's full capacity (up to 65536 blocks = 256K tokens) on
    // Tensor Cores before choosing q_win, so long-context prefill (L=128K..256K, T=512..2048) never
    // overflows into the scalar SIMT path, while strictly staying within the O(1) workspace budget!
    const std::size_t ws_max_floats =
        std::min<std::size_t>(static_cast<std::size_t>(Q) * 65536ULL, 8ULL << 20);
    const std::size_t hw_l2_floats = std::clamp<std::size_t>(
        (target_hw::kChipProfile.l2_bytes / 3U) / sizeof(float), 2ULL << 20, 8ULL << 20);
    const std::size_t max_track_blocks =
        static_cast<std::size_t>(v.max_pages) * static_cast<std::size_t>(v.blocks_per_page);
    const std::int32_t want_parts = static_cast<std::int32_t>(
        std::clamp<std::size_t>((max_track_blocks + 4095ULL) / 4096ULL, 1ULL, 16ULL));
    // For long-context (L > 64K) on smaller-L2 GPUs (e.g. Spark 24 MiB L2), allow up to 16 MiB
    // (half of the 32 MiB workspace) so QTile=64 Tensor Cores saturate cleanly across all 256K blocks!
    const std::size_t target_floats =
        (want_parts > 4) ? std::max<std::size_t>(hw_l2_floats, 4ULL << 20) : hw_l2_floats;
    const std::size_t budget_floats     = std::min<std::size_t>(ws_max_floats, target_floats);
    const std::size_t cand_budget_slots =
        std::min<std::size_t>(static_cast<std::size_t>(Q) * 16ULL, 2048ULL);

    const std::int32_t slab_parts = want_parts;
    const std::int32_t slab_cols  = slab_parts * 4096;
    const std::int32_t max_q_by_scores = static_cast<std::int32_t>(
        std::max<std::size_t>(1ULL, budget_floats / static_cast<std::size_t>(slab_cols)));
    const std::int32_t max_q_by_cands = static_cast<std::int32_t>(
        std::max<std::size_t>(1ULL, cand_budget_slots / static_cast<std::size_t>(slab_parts)));
    const std::int32_t q_win_cap = std::min<std::int32_t>({512, max_q_by_scores, max_q_by_cands});
    std::int32_t q_win           = std::min<std::int32_t>(Q, q_win_cap);
    if (Q > q_win) {
        if (q_win >= 128) {
            q_win = (q_win / 128) * 128;
        } else if (q_win >= 64) {
            q_win = 64;
        } else if (q_win >= 32) {
            q_win = 32;
        }
    }

    auto scope = workspace.scope();
    const std::size_t score_bytes =
        static_cast<std::size_t>(q_win) * static_cast<std::size_t>(slab_cols) * sizeof(float);
    const std::size_t cand_bytes = static_cast<std::size_t>(q_win) *
                                   static_cast<std::size_t>(slab_parts) *
                                   static_cast<std::size_t>(v.geometry.top_k) * sizeof(std::uint64_t);
    auto* ws_scores = reinterpret_cast<float*>(workspace.alloc_bytes(score_bytes, 256).data);
    auto* ws_cands  = reinterpret_cast<std::uint64_t*>(workspace.alloc_bytes(cand_bytes, 256).data);

    sm12x_attn::IndexerLaunchArgs args{
        .index_query      = index_query.data,
        .head_weights     = head_weights.data,
        .positions        = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->positions.data : positions->data),
        .valid_cols       = (!v.is_ragged && v.has_valid_columns)
                                ? static_cast<const std::int32_t*>(valid_columns->data)
                                : nullptr,
        .table_rows       = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->table_rows.data : table_rows->data),
        .cu_seqlens       = v.is_ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data)
                                        : nullptr,
        .out_block_ids    = static_cast<std::int32_t*>(out.block_ids.data),
        .out_block_counts = static_cast<std::int32_t*>(out.block_counts.data),
        .ws_scores        = ws_scores,
        .ws_cands         = ws_cands,
        .track            = sm12x_attn::IndexerTrackDeviceDesc{
                       .arena_base      = reinterpret_cast<const std::uint8_t*>(index_track.arena_base.data),
                       .page_table      = index_track.page_table.data,
                       .key_data_off    = v.key_data_off,
                       .key_scale_off   = v.key_scale_off,
                       .blocks_per_page = v.blocks_per_page,
                       .max_pages       = v.max_pages,
                       .host_direct     = v.host_direct,
                       .is_fp8          = (v.key_codec == common::IndexKeyCodec::Fp8G128),
        },
        .geom         = v.geometry,
        .tokens       = v.tokens,
        .batch        = v.batch,
        .num_seqs     = v.num_seqs,
        .q_offset     = 0,
        .q_win        = q_win,
        .slab_cols    = slab_cols,
        .slab_parts   = slab_parts,
        .is_ragged    = v.is_ragged,
        .weights_fp32 = v.weights_fp32,
    };

    const std::int32_t total_track_blocks =
        static_cast<std::int32_t>(std::max<std::size_t>(1ULL, max_track_blocks));
    for (std::int32_t q0 = 0; q0 < Q; q0 += q_win) {
        args.q_offset = q0;
        args.q_win    = std::min<std::int32_t>(q_win, Q - q0);
        for (std::int32_t c0 = 0; c0 < total_track_blocks; c0 += slab_cols) {
            args.col_offset = c0;
            sm12x_attn::launch_sparse_block_indexer_slab(args, target_hw::kChipProfile,
                                                         cuda_stream_of(exec));
        }
        args.col_offset = 0;
        sm12x_attn::launch_sparse_block_indexer_finish(args, target_hw::kChipProfile,
                                                       cuda_stream_of(exec));
    }
}

context::KvQuantFormat k_quant_of(common::KvCodecKind c) noexcept {
    switch (c) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: return context::KvQuantFormat::None;
    case common::KvCodecKind::Int8G64:  return context::KvQuantFormat::Int8Group64F16;
    case common::KvCodecKind::Fp8G128:
    case common::KvCodecKind::K8V4:     return context::KvQuantFormat::Fp8Group128Ue8m0;
    case common::KvCodecKind::Nvfp4G16: return context::KvQuantFormat::Nvfp4Group16Ue4m3;
    }
    return context::KvQuantFormat::None;
}

context::KvQuantFormat v_quant_of(common::KvCodecKind c) noexcept {
    switch (c) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: return context::KvQuantFormat::None;
    case common::KvCodecKind::Int8G64:  return context::KvQuantFormat::Int8Group64F16;
    case common::KvCodecKind::Fp8G128:  return context::KvQuantFormat::Fp8Group128Ue8m0;
    case common::KvCodecKind::Nvfp4G16:
    case common::KvCodecKind::K8V4:     return context::KvQuantFormat::Nvfp4Group16Ue4m3;
    }
    return context::KvQuantFormat::None;
}

sm12x_attn::QsaTailStateDeviceDesc make_tail_desc(const QsaTailStateView& sv) noexcept {
    return sm12x_attn::QsaTailStateDeviceDesc{
        .arena_base     = reinterpret_cast<std::uint8_t*>(sv.state.arena_base.data),
        .src_offsets    = static_cast<const std::int64_t*>(sv.state.src_offsets.data),
        .dst_offsets    = static_cast<const std::int64_t*>(sv.state.dst_offsets.data),
        .raw_keys_off   = sv.raw_keys_field.offset_bytes +
                          static_cast<std::size_t>(sv.layer_idx) * sv.raw_keys_field.layer_stride_bytes,
        .first_rope_off = sv.first_rope_field.offset_bytes +
                          static_cast<std::size_t>(sv.layer_idx) * sv.first_rope_field.layer_stride_bytes,
    };
}

void run_qsa_prepare(const Tensor* p_query, const Tensor& p_key, const Tensor& p_value,
                     const Tensor* p_index_query, const Tensor& p_index_key,
                     const QsaKvPrepareParameters& kv_params, const Tensor* query_norm,
                     const Tensor* index_query_norm, const Tensor* positions,
                     const Tensor* valid_columns, const Tensor* table_rows,
                     const RaggedBatchView* ragged, const Tensor& rope_positions,
                     const QsaTailStateView& before, const PagedKvTrackView& main_track,
                     const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                     const QsaRawRecordWriteView& records, Tensor* query_out,
                     Tensor* index_query_out, const ExecutionView& exec) {
    const auto v = common::validate_qsa_prepare(
        p_query, p_key, p_value, p_index_query, p_index_key, kv_params, query_norm,
        index_query_norm, positions, valid_columns, table_rows, ragged, rope_positions, before,
        main_track, index_track, layer_idx, records, query_out, index_query_out);
    const sm12x_attn::QsaPrepareLaunchArgs args{
        .proj_query       = p_query ? p_query->data : nullptr,
        .proj_key         = p_key.data,
        .proj_value       = p_value.data,
        .proj_index_query = p_index_query ? p_index_query->data : nullptr,
        .proj_index_key   = p_index_key.data,
        .query_norm       = query_norm ? query_norm->data : nullptr,
        .key_norm         = kv_params.key_norm.data,
        .index_query_norm = index_query_norm ? index_query_norm->data : nullptr,
        .index_key_norm   = kv_params.index_key_norm.data,
        .out_query        = query_out ? query_out->data : nullptr,
        .out_index_query  = index_query_out ? index_query_out->data : nullptr,
        .positions        = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->positions.data : positions->data),
        .valid_cols       = (!v.is_ragged && v.has_valid_columns)
                                ? static_cast<const std::int32_t*>(valid_columns->data)
                                : nullptr,
        .table_rows       = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->table_rows.data : table_rows->data),
        .cu_seqlens       = v.is_ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data)
                                        : nullptr,
        .rope_positions   = static_cast<const std::int32_t*>(rope_positions.data),
        .rec_raw_keys     = v.has_records ? records.raw_keys.data : nullptr,
        .rec_rope_positions = v.has_records
                                  ? static_cast<std::int32_t*>(records.rope_positions.data)
                                  : nullptr,
        .rec_offsets      = (v.has_records && !v.is_ragged && records.offsets.data != nullptr)
                                ? static_cast<const std::int32_t*>(records.offsets.data)
                                : nullptr,
        .before           = make_tail_desc(before),
        .main_desc        = sm12x_attn::make_paged_kv_desc(main_track, v.main_kv),
        .index_desc       = sm12x_attn::QsaIndexTrackWriteDesc{
                  .arena_base   = reinterpret_cast<std::uint8_t*>(index_track.arena_base.data),
                  .page_table   = index_track.page_table.data,
                  .key_data_off = v.index_key_off,
                  .max_pages    = v.index_max_pages,
                  .host_direct  = (index_track.residency == context::TrackResidency::HostDirect),
        },
        .main_codec  = v.main_kv.codec,
        .k_quant     = k_quant_of(v.main_kv.codec),
        .v_quant     = v_quant_of(v.main_kv.codec),
        .hadamard_k  = v.main_kv.hadamard_k,
        .hadamard_v  = v.main_kv.hadamard_v,
        .v_is_f16    = (v.main_kv.codec == common::KvCodecKind::Bf16F16),
        .rms_epsilon = kv_params.rms_epsilon,
        .rope_theta  = kv_params.rope_theta,
        .query_heads = v.query_heads,
        .kv_heads    = v.kv_heads,
        .tokens      = v.tokens,
        .batch       = v.batch,
        .num_seqs    = v.num_seqs,
        .rope_axes   = v.rope_axes,
        .record_cols = v.record_cols,
        .has_queries = v.has_queries,
        .has_records = v.has_records,
        .is_ragged   = v.is_ragged,
    };
    sm12x_attn::launch_qsa_prepare(args, cuda_stream_of(exec));
}

void run_qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                        const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                        const Tensor* positions, const Tensor* valid_columns,
                        const Tensor* table_rows, const RaggedBatchView* ragged,
                        const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                        WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec) {
    const auto v = common::validate_qsa_sparse_gqa(
        query, output_gate, main_track, layer_idx, positions, valid_columns, table_rows, ragged,
        selected, geometry, out);
    const std::int32_t Q = v.is_ragged ? v.tokens : (v.tokens * v.batch);
    const std::int32_t sms =
        exec.multiprocessor_count() > 0 ? exec.multiprocessor_count() : target_hw::kChipProfile.sm_count;
    const std::int32_t max_splits_q =
        common::compute_qsa_max_splits_per_query(geometry.kv_heads, Q, sms);

    auto scope         = workspace.scope();
    float* ws_acc      = nullptr;
    float* ws_ml       = nullptr;
    void* ws_union     = nullptr;
    const int ratio    = geometry.query_heads / geometry.kv_heads;
    const bool is_fast = (ratio == 4 || ratio == 6 || ratio == 8 || ratio == 12);
    const std::size_t n_tiles =
        v.is_ragged ? static_cast<std::size_t>(common::div_up(v.tokens, 8))
                    : static_cast<std::size_t>(v.batch) * static_cast<std::size_t>(common::div_up(v.tokens, 8));
    const bool use_union =
        (is_fast && v.tokens >= 8 &&
         n_tiles * static_cast<std::size_t>(geometry.kv_heads) >= 16U);
    if (use_union) {
        ws_union = workspace.alloc_bytes(n_tiles * common::kQsaUnionTileMaxBytes, 256).data;
    }
    if (is_fast && max_splits_q > 1) {
        const std::size_t slots =
            static_cast<std::size_t>(Q) * static_cast<std::size_t>(max_splits_q);
        ws_acc = reinterpret_cast<float*>(
            workspace.alloc_bytes(slots * static_cast<std::size_t>(geometry.query_heads) * kQsaHeadDim * sizeof(float), 256).data);
        ws_ml = reinterpret_cast<float*>(
            workspace.alloc_bytes(slots * static_cast<std::size_t>(geometry.query_heads) * 2U * sizeof(float), 256).data);
    }

    const sm12x_attn::QsaSparseGqaLaunchArgs args{
        .query          = query.data,
        .output_gate    = output_gate.data,
        .out            = out.data,
        .positions      = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->positions.data : positions->data),
        .valid_cols     = (!v.is_ragged && v.has_valid_columns)
                              ? static_cast<const std::int32_t*>(valid_columns->data)
                              : nullptr,
        .table_rows     = static_cast<const std::int32_t*>(
            v.is_ragged ? ragged->table_rows.data : table_rows->data),
        .cu_seqlens     = v.is_ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data)
                                      : nullptr,
        .block_ids      = static_cast<const std::int32_t*>(selected.block_ids.data),
        .block_counts   = static_cast<const std::int32_t*>(selected.block_counts.data),
        .ws_acc         = ws_acc,
        .ws_ml          = ws_ml,
        .ws_union_tiles = ws_union,
        .main_desc      = sm12x_attn::make_paged_kv_desc(main_track, v.main_kv),
        .geom           = geometry,
        .codec          = v.main_kv.codec,
        .k_quant        = k_quant_of(v.main_kv.codec),
        .v_quant        = v_quant_of(v.main_kv.codec),
        .hadamard_k     = v.main_kv.hadamard_k,
        .hadamard_v     = v.main_kv.hadamard_v,
        .tokens         = v.tokens,
        .batch          = v.batch,
        .num_seqs       = v.num_seqs,
        .top_k          = v.top_k,
        .max_splits_q   = max_splits_q,
        .is_ragged      = v.is_ragged,
    };
    sm12x_attn::launch_qsa_sparse_gqa(args, target_hw::kChipProfile, exec.device_id(), cuda_stream_of(exec));
}

} // namespace

std::size_t sparse_block_indexer_workspace_capacity_bytes(SparseBlockIndexerGeometry geometry,
                                                          std::int32_t batch_size,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens,
                                                          std::int32_t sm_count) {
    if (batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_block_indexer_workspace: invalid batch/token range");
    }
    const std::int32_t sms = sm_count > 0 ? sm_count : target_hw::kChipProfile.sm_count;
    return common::compute_sparse_block_indexer_workspace_bytes(geometry, batch_size * max_tokens,
                                                                sms);
}

std::size_t sparse_block_indexer_ragged_workspace_capacity_bytes(
    SparseBlockIndexerGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments, std::int32_t sm_count) {
    if (min_tokens < 1 || max_tokens < min_tokens || min_segments < 1 ||
        max_segments < min_segments) {
        throw std::invalid_argument(
            "sparse_block_indexer_ragged_workspace: invalid token/segment range");
    }
    const std::int32_t sms = sm_count > 0 ? sm_count : target_hw::kChipProfile.sm_count;
    return common::compute_sparse_block_indexer_workspace_bytes(geometry, max_tokens, sms);
}

void sparse_block_indexer(const Tensor& index_query, const Tensor& head_weights,
                          const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                          const Tensor& positions, const Tensor& valid_columns,
                          const Tensor& table_rows, SparseBlockIndexerGeometry geometry,
                          WorkspaceArena& workspace, SparseBlockSelection& out,
                          const ExecutionView& exec) {
    const auto v = common::validate_sparse_block_indexer_batched(
        index_query, head_weights, index_track, layer_idx, positions, valid_columns, table_rows,
        geometry, out);
    run_sparse_block_indexer(index_query, head_weights, index_track, &positions, &valid_columns,
                             &table_rows, nullptr, v, workspace, out, exec);
}

void sparse_block_indexer(const Tensor& index_query, const Tensor& head_weights,
                          const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                          const RaggedBatchView& batch, SparseBlockIndexerGeometry geometry,
                          WorkspaceArena& workspace, SparseBlockSelection& out,
                          const ExecutionView& exec) {
    const auto v = common::validate_sparse_block_indexer_ragged(
        index_query, head_weights, index_track, layer_idx, batch, geometry, out);
    run_sparse_block_indexer(index_query, head_weights, index_track, nullptr, nullptr, nullptr,
                             &batch, v, workspace, out, exec);
}

// ============================================================================
// 6. QSA (Query-Sparse Attention) Family
// ============================================================================
void qsa_prepare(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                 const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                 const Tensor& rope_positions, const QsaTailStateView& before,
                 const PagedKvTrackView& main_track, const PagedKvTrackView& index_track,
                 std::uint32_t layer_idx, QsaRawRecordWriteView records, Tensor& query,
                 Tensor& index_query, const ExecutionView& exec) {
    run_qsa_prepare(&projected.query, projected.key, projected.value, &projected.index_query,
                    projected.index_key, parameters.kv, &parameters.query_norm,
                    &parameters.index_query_norm, &positions, &valid_columns, &table_rows, nullptr,
                    rope_positions, before, main_track, index_track, layer_idx, records, &query,
                    &index_query, exec);
}

void qsa_prepare(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                 const RaggedBatchView& batch, const Tensor& rope_positions,
                 const QsaTailStateView& before, const PagedKvTrackView& main_track,
                 const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                 QsaRawRecordWriteView records, Tensor& query, Tensor& index_query,
                 const ExecutionView& exec) {
    run_qsa_prepare(&projected.query, projected.key, projected.value, &projected.index_query,
                    projected.index_key, parameters.kv, &parameters.query_norm,
                    &parameters.index_query_norm, nullptr, nullptr, nullptr, &batch, rope_positions,
                    before, main_track, index_track, layer_idx, records, &query, &index_query,
                    exec);
}

void qsa_prepare_kv(const QsaKvProjectionView& projected, const QsaKvPrepareParameters& parameters,
                    const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                    const Tensor& rope_positions, const QsaTailStateView& before,
                    const PagedKvTrackView& main_track, const PagedKvTrackView& index_track,
                    std::uint32_t layer_idx, QsaRawRecordWriteView records,
                    const ExecutionView& exec) {
    run_qsa_prepare(nullptr, projected.key, projected.value, nullptr, projected.index_key,
                    parameters, nullptr, nullptr, &positions, &valid_columns, &table_rows, nullptr,
                    rope_positions, before, main_track, index_track, layer_idx, records, nullptr,
                    nullptr, exec);
}

void qsa_prepare_kv(const QsaKvProjectionView& projected, const QsaKvPrepareParameters& parameters,
                    const RaggedBatchView& batch, const Tensor& rope_positions,
                    const QsaTailStateView& before, const PagedKvTrackView& main_track,
                    const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                    QsaRawRecordWriteView records, const ExecutionView& exec) {
    run_qsa_prepare(nullptr, projected.key, projected.value, nullptr, projected.index_key,
                    parameters, nullptr, nullptr, nullptr, nullptr, nullptr, &batch, rope_positions,
                    before, main_track, index_track, layer_idx, records, nullptr, nullptr, exec);
}

void qsa_tail_extract(const QsaTailStateView& before, const QsaRawRecordReadView& records,
                      const Tensor& accepted_columns, const QsaTailStateView& after,
                      const Tensor& live_rows, const ExecutionView& exec) {
    const auto v = common::validate_qsa_tail_extract(
        before, records.raw_keys, records.rope_positions, &records.base_positions,
        &records.valid_columns, &accepted_columns, nullptr, after, &live_rows);
    const sm12x_attn::QsaTailExtractLaunchArgs args{
        .before         = make_tail_desc(before),
        .after          = make_tail_desc(after),
        .rec_raw_keys   = records.raw_keys.data,
        .rec_rope_pos   = static_cast<const std::int32_t*>(records.rope_positions.data),
        .base_positions = static_cast<const std::int32_t*>(records.base_positions.data),
        .record_valid   = static_cast<const std::int32_t*>(records.valid_columns.data),
        .accepted_cols  = static_cast<const std::int32_t*>(accepted_columns.data),
        .live_rows      = v.has_live_rows ? static_cast<const std::int32_t*>(live_rows.data) : nullptr,
        .cu_seqlens     = nullptr,
        .positions      = nullptr,
        .num_seqs       = v.batch,
        .record_cols    = v.record_cols,
        .is_ragged      = false,
    };
    sm12x_attn::launch_qsa_tail_extract(args, cuda_stream_of(exec));
}

void qsa_tail_extract(const QsaTailStateView& before, const Tensor& raw_keys,
                      const Tensor& rope_positions, const RaggedBatchView& batch,
                      const QsaTailStateView& after, const ExecutionView& exec) {
    const auto v = common::validate_qsa_tail_extract(
        before, raw_keys, rope_positions, nullptr, nullptr, nullptr, &batch, after, nullptr);
    const sm12x_attn::QsaTailExtractLaunchArgs args{
        .before         = make_tail_desc(before),
        .after          = make_tail_desc(after),
        .rec_raw_keys   = raw_keys.data,
        .rec_rope_pos   = static_cast<const std::int32_t*>(rope_positions.data),
        .base_positions = nullptr,
        .record_valid   = nullptr,
        .accepted_cols  = nullptr,
        .live_rows      = nullptr,
        .cu_seqlens     = static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        .positions      = static_cast<const std::int32_t*>(batch.positions.data),
        .num_seqs       = v.batch,
        .record_cols    = v.record_cols,
        .is_ragged      = true,
    };
    sm12x_attn::launch_qsa_tail_extract(args, cuda_stream_of(exec));
}

std::size_t qsa_sparse_gqa_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                    const AttentionKvFormat& kv_format,
                                                    std::int32_t batch_size,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens,
                                                    std::int32_t sm_count) {
    if (batch_size < 1 || min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("qsa_sparse_gqa_workspace: invalid batch/token range");
    }
    const std::int32_t sms = sm_count > 0 ? sm_count : target_hw::kChipProfile.sm_count;
    std::size_t peak       = 0;
    const auto check_t     = [&](std::int32_t t) {
        if (t >= min_tokens && t <= max_tokens) {
            const std::int32_t q = batch_size * t;
            std::size_t bytes =
                common::compute_qsa_sparse_gqa_workspace_bytes(geometry, kv_format, q, sms);
            if (t >= 8) {
                const std::size_t q_tiles = static_cast<std::size_t>(common::div_up(q, 8));
                const std::size_t b_tiles = static_cast<std::size_t>(batch_size) *
                                            static_cast<std::size_t>(common::div_up(t, 8));
                if (b_tiles > q_tiles) {
                    bytes += common::align_up<256U>((b_tiles - q_tiles) *
                                                    common::kQsaUnionTileMaxBytes);
                }
            }
            peak = std::max(peak, bytes);
        }
    };
    check_t(min_tokens);
    check_t(max_tokens);
    for (std::int32_t bnd : {1, 2, 4, 7, 8, 16, 32, 64, 128, 256, 512}) { check_t(bnd); }
    for (std::int32_t s = 2; s <= 32; ++s) {
        const std::int64_t denom =
            static_cast<std::int64_t>(s - 1) * std::max<std::int64_t>(1, geometry.kv_heads);
        const std::int64_t q_peak = (static_cast<std::int64_t>(sms) * 2 - 1) / denom;
        if (q_peak >= 1) {
            const std::int32_t t_peak = static_cast<std::int32_t>(q_peak / batch_size);
            check_t(t_peak);
            check_t(t_peak + 1);
        }
    }
    for (std::int32_t su = 2; su <= 4; ++su) {
        const std::int64_t u_tiles =
            (static_cast<std::int64_t>(sms) * 2) /
            (static_cast<std::int64_t>(su) * std::max<std::int64_t>(1, geometry.kv_heads));
        if (u_tiles >= 1) {
            const std::int64_t q_u = u_tiles * 8;
            check_t(static_cast<std::int32_t>(q_u / batch_size));
            check_t(static_cast<std::int32_t>(q_u / batch_size) + 1);
        }
    }
    return peak;
}

std::size_t qsa_sparse_gqa_ragged_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count) {
    if (min_tokens < 1 || max_tokens < min_tokens || min_segments < 1 ||
        max_segments < min_segments) {
        throw std::invalid_argument("qsa_sparse_gqa_ragged_workspace: invalid token/segment range");
    }
    const std::int32_t sms = sm_count > 0 ? sm_count : target_hw::kChipProfile.sm_count;
    std::size_t peak       = 0;
    const auto check_t     = [&](std::int32_t t) {
        if (t >= min_tokens && t <= max_tokens) {
            peak = std::max(peak, common::compute_qsa_sparse_gqa_workspace_bytes(geometry, kv_format,
                                                                                 t, sms));
        }
    };
    check_t(min_tokens);
    check_t(max_tokens);
    for (std::int32_t bnd : {1, 2, 4, 7, 8, 16, 32, 64, 128, 256, 512}) { check_t(bnd); }
    for (std::int32_t s = 2; s <= 32; ++s) {
        const std::int64_t denom =
            static_cast<std::int64_t>(s - 1) * std::max<std::int64_t>(1, geometry.kv_heads);
        const std::int64_t q_peak = (static_cast<std::int64_t>(sms) * 2 - 1) / denom;
        if (q_peak >= 1) {
            check_t(static_cast<std::int32_t>(q_peak));
            check_t(static_cast<std::int32_t>(q_peak + 1));
        }
    }
    for (std::int32_t su = 2; su <= 4; ++su) {
        const std::int64_t u_tiles =
            (static_cast<std::int64_t>(sms) * 2) /
            (static_cast<std::int64_t>(su) * std::max<std::int64_t>(1, geometry.kv_heads));
        if (u_tiles >= 1) {
            check_t(static_cast<std::int32_t>(u_tiles * 8));
        }
    }
    return peak;
}

void qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                    const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                    const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                    const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                    WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec) {
    run_qsa_sparse_gqa(query, output_gate, main_track, layer_idx, &positions, &valid_columns,
                       &table_rows, nullptr, selected, geometry, workspace, out, exec);
}

void qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                    const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                    const RaggedBatchView& batch, const SparseBlockSelection& selected,
                    AttentionHeadGeometry geometry, WorkspaceArena& workspace, Tensor& out,
                    const ExecutionView& exec) {
    run_qsa_sparse_gqa(query, output_gate, main_track, layer_idx, nullptr, nullptr, nullptr, &batch,
                       selected, geometry, workspace, out, exec);
}

} // namespace ninfer::ops
