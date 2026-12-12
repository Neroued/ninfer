#include "qwen3_5/execution/dflash.h"

#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5 {

Qwen35DFlashExecutor::Qwen35DFlashExecutor(const Qwen35Config& cfg,
                                           const Qwen35ContextLayout& ctx_layout,
                                           const Qwen35Weights& weights,
                                           const model::ExecutionTopology& topo, model::RankId rank,
                                           ParallelCommBindings comm, std::int32_t /*max_tokens*/,
                                           std::int32_t /*max_batch*/)
    : cfg_(cfg), ctx_(ctx_layout), w_(weights), topo_(topo), rank_(rank), comm_(comm) {
    const auto& rid = topo.rank(rank);
    tp_size_        = rid.tp.size;
    vtp_size_       = rid.vocab_tp.size;
    if (cfg_.dflash.present) {
        local_hq_ = static_cast<std::int32_t>(cfg_.dflash.num_attention_heads / tp_size_);
        local_hk_ = static_cast<std::int32_t>(cfg_.dflash.num_key_value_heads / tp_size_);
    }
}

std::size_t Qwen35DFlashExecutor::workspace_bytes(std::int32_t max_tokens,
                                                  std::int32_t max_batch) const {
    if (!w_.dflash.loaded) { return 0; }
    const auto& df       = cfg_.dflash;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);
    const std::int32_t I = static_cast<std::int32_t>(df.intermediate_size / tp_size_);
    const std::int32_t max_blk_tok = std::max(max_tokens, max_batch * 16);

    SizingArena s;
    (void)s.alloc_tensor(DType::BF16, {H, max_blk_tok}); // residual / context
    (void)s.alloc_tensor(DType::BF16, {H, max_blk_tok}); // hnorm / prepared
    (void)s.alloc_tensor(DType::BF16, {local_hq_ * D, max_blk_tok});
    (void)s.alloc_tensor(DType::BF16, {local_hk_ * D, max_blk_tok});
    (void)s.alloc_tensor(DType::BF16, {local_hk_ * D, max_blk_tok});
    (void)s.alloc_tensor(DType::BF16, {local_hq_ * D, max_blk_tok});
    (void)s.alloc_tensor(DType::BF16, {I, max_blk_tok});
    if (df.is_v2) {
        const std::int32_t G = H / static_cast<std::int32_t>(df.conv_group_size);
        (void)s.alloc_tensor(DType::BF16, {4 * G, max_blk_tok});
        (void)s.alloc_tensor(DType::BF16, {H, max_blk_tok});
    }

    const ops::AttentionHeadGeometry geom{D, local_hq_, local_hk_};
    std::size_t aux = ops::cyclic_sliding_window_attention_workspace_capacity_bytes(
        geom, df.sliding_window, ops::CyclicWindowMode::Symmetric, max_batch, 1, 16);
    if (df.num_full_layers() > 0U) {
        aux = std::max(aux, ops::context_query_attention_workspace_capacity_bytes(geom, max_batch,
                                                                                  1, 16));
    }
    const ops::KvMaterializeSpec mspec{
        .hidden_size = H,
        .head_dim    = D,
        .kv_heads    = local_hk_,
        .epsilon     = df.rms_norm_eps,
        .rope        = ops::RopeSpec{.layout = ops::RopeLayout::SplitHalf,
                                     .rotary_dim = D,
                                     .theta = df.rope_theta},
        .unit_offset = false,
        .store_v_as_f16 = true,
    };
    aux = std::max(aux, ops::context_kv_materialize_workspace_capacity_bytes(mspec, max_tokens));
    aux = std::max(aux, ops::linear_workspace_capacity_bytes(
                            w_.dflash.feature_projection.weight.qtype,
                            w_.dflash.feature_projection.weight.layout,
                            w_.dflash.feature_projection.weight.n,
                            w_.dflash.feature_projection.weight.k,
                            w_.dflash.feature_projection.policy, 1, max_tokens));
    if (df.is_v2) {
        aux = std::max(aux, ops::candidate_selector_path_workspace_capacity_bytes(
                                ops::CandidateSelectorInput::GatheredKeys, 1, 16, 1, max_batch));
    }
    (void)s.alloc_bytes(std::max<std::size_t>(256, aux));
    return s.peak_bytes(256) + (std::size_t{4} << 20);
}

void Qwen35DFlashExecutor::materialize_ragged(const Tensor& captured_features,
                                              const ops::RaggedBatchView& batch,
                                              const ops::StateImageBatchView& state,
                                              const ops::PagedKvTrackView* full_kv,
                                              WorkspaceArena& workspace,
                                              const ExecutionView& exec) const {
    if (!w_.dflash.loaded || batch.total_tokens <= 0) { return; }
    const auto& df       = cfg_.dflash;
    const std::int32_t N = batch.total_tokens;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);

    auto scope = workspace.scope();
    Tensor ctx_raw = workspace.alloc_tensor(DType::BF16, {H, N});
    Tensor ctx_h   = workspace.alloc_tensor(DType::BF16, {H, N});
    ops::linear(captured_features, w_.dflash.feature_projection.weight, ctx_raw,
                w_.dflash.feature_projection.policy, workspace, exec);
    ops::rmsnorm(ctx_raw, w_.dflash.context_norm, ctx_h, exec,
                 ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});

    std::uint32_t swa_ord = 0, full_ord = 0;
    const auto k_field = ctx_.dflash_swa_k_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_k_field_idx)
                             : ops::StateFieldSlice{};
    const auto v_field = ctx_.dflash_swa_v_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_v_field_idx)
                             : ops::StateFieldSlice{};
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    // CoW-safe cyclic ring copy: when a sequence forks from a prefix checkpoint or CoW-freezes
    // its state slab (src_offsets[b] != dst_offsets[b]), copy the prior 2048-slot SWA K/V ring
    // before appending new tokens. Zero-work no-op on normal in-place decode steps (Graph-safe!).
    if (ctx_.dflash_swa_k_field_idx != UINT32_MAX && ctx_.dflash_swa_v_field_idx != UINT32_MAX &&
        state.src_offsets.data != nullptr) {
        const std::size_t k_bytes =
            static_cast<std::size_t>(k_field.layers) * k_field.layer_stride_bytes;
        const std::size_t v_bytes =
            static_cast<std::size_t>(v_field.layers) * v_field.layer_stride_bytes;
        if (v_field.offset_bytes >= k_field.offset_bytes &&
            v_field.offset_bytes + v_bytes <= state.image_bytes) {
            ops::copy_state_region_if_cow(
                state, k_field.offset_bytes,
                (v_field.offset_bytes - k_field.offset_bytes) + v_bytes, exec);
        } else {
            ops::copy_state_region_if_cow(state, k_field.offset_bytes, k_bytes, exec);
            ops::copy_state_region_if_cow(state, v_field.offset_bytes, v_bytes, exec);
        }
    }

    for (const auto& dl : w_.dflash.layers) {
        if (dl.kind == DraftLayerKind::SlidingAttention || full_kv != nullptr) {
            auto lsc = workspace.scope();
            Tensor k = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, N});
            Tensor v = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, N});
            ops::linear(ctx_h, dl.context_k, k, dl.qkv.policy, workspace, exec);
            ops::linear(ctx_h, dl.context_v, v, dl.qkv.policy, workspace, exec);
            Tensor k3 = k.view({D, local_hk_, N});
            Tensor v3 = v.view({D, local_hk_, N});
            ops::rmsnorm_rope(batch.positions, dl.key_norm, df.rms_norm_eps, rspec, k3, exec, false);
            if (dl.kind == DraftLayerKind::SlidingAttention) {
                ops::kv_cache_append_cyclic(k3, v3, batch, state, k_field, v_field, swa_ord++,
                                            ctx_.dflash_swa_capacity, ctx_.dflash_swa_padded_cap,
                                            exec, /*store_v_as_f16=*/true);
            } else {
                ops::kv_cache_append(k3, v3, *full_kv, full_ord++, batch, exec);
            }
        }
    }
}

void Qwen35DFlashExecutor::materialize_prefix(const Tensor& captured_features,
                                              const Tensor& positions, const Tensor& counts,
                                              const Tensor& table_rows, std::uint32_t min_count,
                                              std::uint32_t max_count,
                                              const ops::StateImageBatchView& state,
                                              const ops::PagedKvTrackView* full_kv,
                                              WorkspaceArena& workspace,
                                              const ExecutionView& exec) const {
    if (!w_.dflash.loaded || max_count == 0U) { return; }
    const auto& df       = cfg_.dflash;
    const std::int32_t C = positions.ne[0];
    const std::int32_t B = positions.ne[1];
    const std::int32_t T = C * B;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);

    auto scope     = workspace.scope();
    Tensor ctx_raw = workspace.alloc_tensor(DType::BF16, {H, T});
    Tensor ctx_h   = workspace.alloc_tensor(DType::BF16, {H, T});
    ops::linear(captured_features.view({captured_features.ne[0], T}),
                w_.dflash.feature_projection.weight, ctx_raw, w_.dflash.feature_projection.policy,
                workspace, exec);
    ops::rmsnorm(ctx_raw, w_.dflash.context_norm, ctx_h, exec,
                 ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});

    std::uint32_t swa_ord = 0, full_ord = 0;
    const auto k_field = ctx_.dflash_swa_k_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_k_field_idx)
                             : ops::StateFieldSlice{};
    const auto v_field = ctx_.dflash_swa_v_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_v_field_idx)
                             : ops::StateFieldSlice{};
    const ops::KvPrefixEnvelope env{min_count, max_count};
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    // CoW-safe cyclic ring copy: when a sequence forks from a prefix checkpoint or CoW-freezes
    // its state slab (src_offsets[b] != dst_offsets[b]), copy the prior 2048-slot SWA K/V ring
    // before appending new tokens. Zero-work no-op on normal in-place decode steps (Graph-safe!).
    if (ctx_.dflash_swa_k_field_idx != UINT32_MAX && ctx_.dflash_swa_v_field_idx != UINT32_MAX &&
        state.src_offsets.data != nullptr) {
        const std::size_t k_bytes =
            static_cast<std::size_t>(k_field.layers) * k_field.layer_stride_bytes;
        const std::size_t v_bytes =
            static_cast<std::size_t>(v_field.layers) * v_field.layer_stride_bytes;
        if (v_field.offset_bytes >= k_field.offset_bytes &&
            v_field.offset_bytes + v_bytes <= state.image_bytes) {
            ops::copy_state_region_if_cow(
                state, k_field.offset_bytes,
                (v_field.offset_bytes - k_field.offset_bytes) + v_bytes, exec);
        } else {
            ops::copy_state_region_if_cow(state, k_field.offset_bytes, k_bytes, exec);
            ops::copy_state_region_if_cow(state, v_field.offset_bytes, v_bytes, exec);
        }
    }

    for (const auto& dl : w_.dflash.layers) {
        if (dl.kind == DraftLayerKind::SlidingAttention || full_kv != nullptr) {
            auto lsc = workspace.scope();
            Tensor k = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
            Tensor v = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
            ops::linear(ctx_h, dl.context_k, k, dl.qkv.policy, workspace, exec);
            ops::linear(ctx_h, dl.context_v, v, dl.qkv.policy, workspace, exec);
            Tensor k4 = k.view({D, local_hk_, C, B});
            Tensor v4 = v.view({D, local_hk_, C, B});
            ops::rmsnorm_rope(positions, dl.key_norm, df.rms_norm_eps, rspec, k4, exec, false);
            if (dl.kind == DraftLayerKind::SlidingAttention) {
                ops::kv_cache_append_cyclic_prefix(k4, v4, positions, counts, env, state, k_field,
                                                   v_field, swa_ord++, ctx_.dflash_swa_capacity,
                                                   ctx_.dflash_swa_padded_cap, exec,
                                                   /*store_v_as_f16=*/true);
            } else {
                ops::kv_cache_append_prefix(k4, v4, positions, counts, table_rows, env, *full_kv,
                                            full_ord++, exec);
            }
        }
    }
}

void Qwen35DFlashExecutor::propose_block(const DFlashProposeInput& in,
                                         const common::CoupledVocabExecutor& vocab,
                                         DFlashProposeOutputs& out, WorkspaceArena& workspace,
                                         const ExecutionView& exec) const {
    if (!w_.dflash.loaded) { throw std::logic_error("DFlash weights not loaded"); }
    const auto& df       = cfg_.dflash;
    const std::int32_t W = in.block_width;
    const std::int32_t B = in.anchors.ne[0];
    const std::int32_t T = W * B;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);
    const std::int32_t I = static_cast<std::int32_t>(df.intermediate_size / tp_size_);
    const std::int32_t G = df.is_v2 ? (H / static_cast<std::int32_t>(df.conv_group_size)) : 0;

    auto outer     = workspace.scope();
    Tensor ids     = workspace.alloc_tensor(DType::I32, {W, B});
    Tensor pos     = workspace.alloc_tensor(DType::I32, {W, B});
    Tensor residual = workspace.alloc_tensor(DType::BF16, {H, T});

    ops::prepare_masked_block(in.anchors, in.frontiers, in.valid_columns, df.mask_token_id, ids,
                              pos, exec);
    ops::embedding(ids.view({T}), w_.mtp_token_embedding, residual, exec,
                   ops::EmbeddingOptions{.vocab_begin = w_.vocab_shard_begin});
    if (vtp_size_ > 1U && comm_.vtp_group != nullptr) {
        group_all_reduce_sum(comm_.vtp_group, residual, exec);
    }

    const ops::AttentionHeadGeometry geom{D, local_hq_, local_hk_};
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    const auto k_field = ctx_.dflash_swa_k_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_k_field_idx)
                             : ops::StateFieldSlice{};
    const auto v_field = ctx_.dflash_swa_v_field_idx != UINT32_MAX
                             ? ctx_.state_field(ctx_.dflash_swa_v_field_idx)
                             : ops::StateFieldSlice{};

    std::uint32_t swa_ord = 0, full_ord = 0;
    for (const auto& dl : w_.dflash.layers) {
        // 1. Attention sub-layer
        {
            auto asc       = workspace.scope();
            Tensor hnorm   = workspace.alloc_tensor(DType::BF16, {H, T});
            Tensor attn_in = hnorm;
            Tensor delta_a{};
            ops::rmsnorm(residual, dl.input_norm, hnorm, exec,
                         ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});
            if (df.is_v2) {
                delta_a        = workspace.alloc_tensor(DType::BF16, {4 * G, T});
                Tensor prepped = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(hnorm, dl.attn_conv_proj.weight, delta_a, dl.attn_conv_proj.policy,
                            workspace, exec);
                Tensor prepped3 = prepped.view({H, W, B});
                ops::dynamic_grouped_conv(
                    hnorm.view({H, W, B}), dl.attn_conv_base, delta_a.view({4 * G, W, B}),
                    prepped3, exec,
                    ops::DynamicGroupedConvOptions{
                        .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                        .side          = 0,
                        .valid_columns = &in.valid_columns,
                        .pdl_dependent = true,
                    });
                attn_in = prepped;
            }

            Tensor q = workspace.alloc_tensor(DType::BF16, {local_hq_ * D, T});
            Tensor k = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
            Tensor v = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
            {
                auto psc = workspace.scope();
                const std::array<ops::SplitOutputSlice, 3> outs{
                    {{q, 0, local_hq_ * D}, {k, 0, local_hk_ * D}, {v, 0, local_hk_ * D}}};
                ops::linear_split(attn_in, dl.qkv.weight, outs, dl.qkv.policy, workspace, exec);
            }
            Tensor q4 = q.view({D, local_hq_, W, B});
            Tensor k4 = k.view({D, local_hk_, W, B});
            Tensor v4 = v.view({D, local_hk_, W, B});
            ops::rmsnorm_rope(pos, dl.query_norm, dl.key_norm, df.rms_norm_eps, rspec, q4, k4, exec,
                              false);

            Tensor attended = workspace.alloc_tensor(DType::BF16, {D, local_hq_, W, B});
            if (dl.kind == DraftLayerKind::SlidingAttention) {
                const ops::CyclicKvRingView ring{
                    .state           = in.state,
                    .k_field         = k_field,
                    .v_field         = v_field,
                    .layer_idx       = swa_ord++,
                    .capacity        = ctx_.dflash_swa_capacity,
                    .padded_capacity = ctx_.dflash_swa_padded_cap,
                };
                auto swa_ws = workspace.scope();
                ops::cyclic_sliding_window_attention(
                    q4, k4, v4, ops::CyclicWindowAnchor::from_positions(pos),
                    in.valid_columns, geom, df.sliding_window, ops::CyclicWindowMode::Symmetric,
                    ring, workspace, attended, exec);
            } else {
                auto full_ws = workspace.scope();
                ops::context_query_attention(q4, k4, v4, in.frontiers, in.valid_columns,
                                             in.table_rows, geom, in.full_kv, full_ord++, workspace,
                                             attended, exec, ops::AttentionMathOptions{}, false);
            }

            if (df.is_v2) {
                Tensor z_proj = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(attended.view({local_hq_ * D, T}), dl.output.weight, z_proj,
                            dl.output.policy, workspace, exec);
                if (tp_size_ > 1U && comm_.tp_group != nullptr) {
                    group_all_reduce_sum(comm_.tp_group, z_proj, exec);
                }
                Tensor res3 = residual.view({H, W, B});
                ops::dynamic_grouped_conv(
                    z_proj.view({H, W, B}), dl.attn_conv_base, delta_a.view({4 * G, W, B}), res3,
                    exec,
                    ops::DynamicGroupedConvOptions{
                        .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                        .side          = 1,
                        .residual      = &res3,
                        .valid_columns = &in.valid_columns,
                        .pdl_dependent = true,
                    });
            } else if (tp_size_ == 1U) {
                ops::linear(attended.view({local_hq_ * D, T}), dl.output.weight, residual,
                            dl.output.policy, workspace, exec,
                            ops::LinearEpilogue{.residual = &residual});
            } else {
                Tensor proj_out = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(attended.view({local_hq_ * D, T}), dl.output.weight, proj_out,
                            dl.output.policy, workspace, exec);
                if (comm_.tp_group != nullptr) {
                    group_all_reduce_sum(comm_.tp_group, proj_out, exec);
                }
                ops::residual_add(proj_out, residual, exec);
            }
        }

        // 2. MLP sub-layer
        {
            auto msc      = workspace.scope();
            Tensor hnorm  = workspace.alloc_tensor(DType::BF16, {H, T});
            Tensor mlp_in = hnorm;
            Tensor delta_m{};
            ops::rmsnorm(residual, dl.post_attention_norm, hnorm, exec,
                         ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});
            if (df.is_v2) {
                delta_m        = workspace.alloc_tensor(DType::BF16, {4 * G, T});
                Tensor prepped = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(hnorm, dl.mlp_conv_proj.weight, delta_m, dl.mlp_conv_proj.policy,
                            workspace, exec);
                Tensor prepped3 = prepped.view({H, W, B});
                ops::dynamic_grouped_conv(
                    hnorm.view({H, W, B}), dl.mlp_conv_base, delta_m.view({4 * G, W, B}),
                    prepped3, exec,
                    ops::DynamicGroupedConvOptions{
                        .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                        .side          = 0,
                        .valid_columns = &in.valid_columns,
                        .pdl_dependent = true,
                    });
                mlp_in = prepped;
            }
            Tensor mid = workspace.alloc_tensor(DType::BF16, {I, T});
            ops::linear_swiglu(mlp_in, dl.mlp.gate_up.weight, mid, dl.mlp.gate_up.policy, workspace,
                               exec);
            if (df.is_v2) {
                Tensor z_proj = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(mid, dl.mlp.down.weight, z_proj, dl.mlp.down.policy, workspace, exec);
                if (tp_size_ > 1U && comm_.tp_group != nullptr) {
                    group_all_reduce_sum(comm_.tp_group, z_proj, exec);
                }
                Tensor res3 = residual.view({H, W, B});
                ops::dynamic_grouped_conv(
                    z_proj.view({H, W, B}), dl.mlp_conv_base, delta_m.view({4 * G, W, B}), res3,
                    exec,
                    ops::DynamicGroupedConvOptions{
                        .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                        .side          = 1,
                        .residual      = &res3,
                        .valid_columns = &in.valid_columns,
                        .pdl_dependent = true,
                    });
            } else if (tp_size_ == 1U) {
                ops::linear(mid, dl.mlp.down.weight, residual, dl.mlp.down.policy, workspace, exec,
                            ops::LinearEpilogue{.residual = &residual});
            } else {
                Tensor proj_out = workspace.alloc_tensor(DType::BF16, {H, T});
                ops::linear(mid, dl.mlp.down.weight, proj_out, dl.mlp.down.policy, workspace, exec);
                if (comm_.tp_group != nullptr) {
                    group_all_reduce_sum(comm_.tp_group, proj_out, exec);
                }
                ops::residual_add(proj_out, residual, exec);
            }
        }
    }

    // 3. Pack tail tokens i = 1..W-1 and normalize with final_norm (unit_offset=false)
    const std::int32_t g_tok = W - 1;
    Tensor tail_h            = workspace.alloc_tensor(DType::BF16, {H, g_tok * B});
    ops::rmsnorm_pack_tail(residual.view({H, W, B}), w_.dflash.final_norm, df.rms_norm_eps, tail_h,
                           exec, /*unit_offset=*/false);

    if (!df.is_v2) {
        // DFlash1: Greedy Top-1 proposal via Indexed Proposal Head or full output head
        if (in.use_indexed_proposal && w_.proposal.loaded) {
            const ops::CandidateSpec cspec{
                .kind              = ops::CandidateKind::Top1,
                .k                 = 1,
                .token_begin       = 0,
                .token_domain      = static_cast<std::int32_t>(cfg_.text.vocab_size),
                .row_to_global_ids = &w_.proposal.token_ids,
            };
            Tensor local_k = workspace.alloc_tensor(DType::I64, {1, g_tok * B});
            ops::linear_candidates(tail_h, w_.proposal.head.weight, local_k, cspec,
                                   w_.proposal.head.policy, workspace, exec);
            Tensor gathered_4d{};
            if (vtp_size_ > 1U && comm_.vtp_group != nullptr) {
                gathered_4d = workspace.alloc_tensor(
                    DType::I64, {1, 1, g_tok * B, static_cast<std::int32_t>(vtp_size_)});
                group_all_gather(comm_.vtp_group, local_k, gathered_4d, exec);
            } else {
                gathered_4d = local_k.reshape({1, 1, g_tok * B, 1});
            }
            Tensor out_flat = out.drafts.view({g_tok * B});
            ops::sample_vocabulary_candidates(gathered_4d, nullptr, Tensor{},
                                              ops::kSamplePurposeDecode, out_flat, Tensor{},
                                              Tensor{}, exec);
        } else {
            Tensor out_flat = out.drafts.view({g_tok * B});
            vocab.propose_top1(tail_h, w_.output_head.weight, Tensor{}, Tensor{}, out_flat,
                               workspace, exec);
        }
    } else {
        // DFlash2: Top-K (k=16) logits + candidate_selector_path (sparse candidates + proposal_q!)
        const std::int32_t K = static_cast<std::int32_t>(df.selector_top_k);
        const std::int32_t R = static_cast<std::int32_t>(df.selector_rank);
        const bool use_prop  = in.use_indexed_proposal && w_.proposal.loaded;
        const auto& head_p   = use_prop ? w_.proposal.head : w_.output_head;
        const ops::CandidateSpec cspec{
            .kind              = ops::CandidateKind::TopK,
            .k                 = K,
            .token_begin       = use_prop ? 0 : w_.vocab_shard_begin,
            .token_domain      = static_cast<std::int32_t>(cfg_.text.vocab_size),
            .row_to_global_ids = use_prop ? &w_.proposal.token_ids : nullptr,
        };
        Tensor local_keys = workspace.alloc_tensor(DType::I64, {K, g_tok * B});
        ops::linear_candidates(tail_h, head_p.weight, local_keys, cspec, head_p.policy, workspace,
                               exec);
        Tensor all_keys = local_keys;
        if (vtp_size_ > 1U && comm_.vtp_group != nullptr) {
            all_keys = workspace.alloc_tensor(
                DType::I64, {K, g_tok * B, static_cast<std::int32_t>(vtp_size_)});
            group_all_gather(comm_.vtp_group, local_keys, all_keys, exec);
        }
        Tensor proj_h = workspace.alloc_tensor(DType::BF16, {R, g_tok * B});
        ops::linear(tail_h, w_.dflash.selector_hidden_proj.weight, proj_h,
                    w_.dflash.selector_hidden_proj.policy, workspace, exec);
        ops::candidate_selector_path(
            all_keys.view({K, g_tok, B, static_cast<std::int32_t>(vtp_size_)}), proj_h.view({R, g_tok, B}), in.anchors,
            w_.dflash.selector_pred_codebook, w_.dflash.selector_succ_codebook,
            static_cast<std::int32_t>(cfg_.text.vocab_size), in.frontiers, in.sampling_configs,
            out.candidate_ids, out.drafts, out.proposal_q, out.confidence, in.live_rows, workspace,
            exec);
    }
}

} // namespace ninfer::models::qwen3_5
