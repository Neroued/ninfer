#include "common/dflash/executor.h"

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
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace ninfer::models::common::dflash {
namespace {

void all_reduce(comm::CollectiveGroup* group, Tensor& tensor, const ExecutionView& exec) {
    group->enqueue({comm::Collective::AllReduce, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, 0},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

void copy_swa_if_cow(const DFlashGeometry& geom, const ops::StateImageBatchView& state,
                     const ExecutionView& exec) {
    if (!geom.has_swa_fields || !state.src_offsets.data) { return; }
    const auto& k      = geom.swa_k_field;
    const auto& v      = geom.swa_v_field;
    const auto k_bytes = k.layers * k.layer_stride_bytes;
    const auto v_bytes = v.layers * v.layer_stride_bytes;
    // Only coalesce adjacent fields. An intervening field may already have been
    // updated by the target model in the destination image.
    if (v.offset_bytes == k.offset_bytes + k_bytes &&
        v.offset_bytes + v_bytes <= state.image_bytes) {
        ops::copy_state_region_if_cow(state, k.offset_bytes, k_bytes + v_bytes, exec);
    } else {
        ops::copy_state_region_if_cow(state, k.offset_bytes, k_bytes, exec);
        ops::copy_state_region_if_cow(state, v.offset_bytes, v_bytes, exec);
    }
}

ops::CandidateSpec candidate_spec(const DFlashConfig& df, const DFlashGeometry& geom,
                                  const ProposalHeadView& proposal, bool use_prop) {
    const bool indexed = use_prop && proposal.indexed;
    return {
        .kind              = df.is_v2 ? ops::CandidateKind::TopK : ops::CandidateKind::Top1,
        .k                 = df.is_v2 ? static_cast<std::int32_t>(df.selector_top_k) : 1,
        .token_begin       = indexed ? 0 : geom.vocab_shard_begin,
        .token_domain      = static_cast<std::int32_t>(geom.vocab_size),
        .row_to_global_ids = indexed ? &proposal.token_ids : nullptr,
    };
}

std::size_t linear_scratch(const Weight& weight, ops::ActivationPolicy policy, std::int32_t tokens,
                           bool residual = false) {
    return ops::linear_workspace_capacity_bytes(weight.qtype, weight.layout, weight.n, weight.k,
                                                policy, 1, tokens, false, residual);
}

} // namespace

DFlashExecutor::DFlashExecutor(const DFlashBindings& b)
    : cfg_(b.config), w_(b.weights), proposal_(b.proposal), token_embedding_(b.token_embedding),
      output_head_(b.output_head), geom_(b.geometry), tp_size_(b.tp_size), vtp_size_(b.vtp_size),
      tp_group_(b.tp_group), vtp_group_(b.vtp_group) {
    if (!w_.loaded) { return; }
    if (!tp_size_ || !vtp_size_ || (tp_size_ > 1 && !tp_group_) || (vtp_size_ > 1 && !vtp_group_)) {
        throw std::invalid_argument("DFlash: invalid TP or VTP collective bindings");
    }
    if (cfg_.num_attention_heads % tp_size_ || cfg_.num_key_value_heads % tp_size_ ||
        cfg_.intermediate_size % tp_size_) {
        throw std::invalid_argument("DFlash: TP must evenly shard query heads, KV heads and MLP");
    }
    if (cfg_.num_sliding_layers() && !geom_.has_swa_fields) {
        throw std::invalid_argument("DFlash: missing sliding attention state fields");
    }
    if (cfg_.is_v2 && (!cfg_.conv_group_size || geom_.hidden_size % cfg_.conv_group_size)) {
        throw std::invalid_argument("DFlash2: conv_group_size must divide hidden size");
    }
    local_hq_ = static_cast<std::int32_t>(cfg_.num_attention_heads / tp_size_);
    local_hk_ = static_cast<std::int32_t>(cfg_.num_key_value_heads / tp_size_);
}

std::size_t DFlashExecutor::workspace_bytes(std::int32_t max_tokens, std::int32_t max_batch,
                                            std::int32_t max_block_width) const {
    if (!w_.loaded) { return 0; }
    if (max_tokens < 1 || max_batch < 1 || max_block_width < 1) {
        throw std::invalid_argument("DFlash: invalid workspace dimensions");
    }
    const auto& df = cfg_;
    const auto H   = static_cast<std::int32_t>(geom_.hidden_size);
    const auto D   = static_cast<std::int32_t>(df.head_dim);
    const auto I   = static_cast<std::int32_t>(df.intermediate_size / tp_size_);
    const auto q   = local_hq_ * D;
    const auto kv  = local_hk_ * D;
    SizingArena s;

    // Prefill and committed prefixes share the same projected context and two KV temporaries.
    {
        auto scope = s.scope();
        (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
        {
            auto projection = s.scope();
            (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
            (void)s.alloc_bytes(linear_scratch(w_.feature_projection.weight,
                                               w_.feature_projection.policy, max_tokens));
        }
        std::size_t scratch = 0;
        for (const auto& l : w_.layers) {
            scratch = std::max({scratch, linear_scratch(l.context_k, l.qkv.policy, max_tokens),
                                linear_scratch(l.context_v, l.qkv.policy, max_tokens)});
        }
        (void)s.alloc_tensor(DType::BF16, {kv, max_tokens});
        (void)s.alloc_tensor(DType::BF16, {kv, max_tokens});
        (void)s.alloc_bytes(scratch);
    }
    if (max_block_width < 2 || max_tokens < 2) { return s.peak_bytes(); }

    // Attention capacity need not be monotone in B. Query all admissible batch sizes
    // without multiplying a prefill token bound by the full decode batch size.
    const auto window_mode =
        cfg_.is_causal ? ops::CyclicWindowMode::Causal : ops::CyclicWindowMode::Symmetric;
    const ops::AttentionHeadGeometry geom{D, local_hq_, local_hk_};
    const bool sliding    = df.num_sliding_layers() > 0;
    const bool full       = df.num_full_layers() > 0;
    std::size_t attention = 0, selector = 0;
    std::int32_t tokens = 0, tail = 0;
    for (std::int32_t b = 1; b <= std::min(max_batch, max_tokens / 2); ++b) {
        const auto width = std::min(max_block_width, max_tokens / b);
        tokens           = std::max(tokens, width * b);
        tail             = std::max(tail, (width - 1) * b);
        if (sliding) {
            attention =
                std::max(attention, ops::cyclic_sliding_window_attention_workspace_capacity_bytes(
                                        geom, df.sliding_window, window_mode, b, 2, width));
        }
        if (full) {
            attention =
                std::max(attention,
                         ops::context_query_attention_workspace_capacity_bytes(geom, b, 2, width));
        }
        if (df.is_v2) {
            selector = std::max(selector,
                                ops::candidate_selector_path_workspace_capacity_bytes(
                                    ops::CandidateSelectorInput::GatheredKeys, 1, width - 1, b, b));
        }
    }

    (void)s.alloc_tensor(DType::I32, {tokens});     // ids
    (void)s.alloc_tensor(DType::I32, {tokens});     // positions
    (void)s.alloc_tensor(DType::BF16, {H, tokens}); // residual
    const bool fuse_residual = !df.is_v2 && tp_size_ == 1U;
    std::size_t mlp          = 0;
    for (const auto& l : w_.layers) {
        const auto& qkv  = l.qkv.weight;
        const auto& gu   = l.mlp.gate_up.weight;
        const auto split = ops::linear_split_workspace_capacity_bytes(
            qkv.qtype, qkv.layout, std::array{q, kv, kv}, qkv.k, l.qkv.policy, 1, tokens);
        const auto swiglu = ops::linear_swiglu_workspace_capacity_bytes(
            gu.qtype, gu.layout, gu.n, gu.k, l.mlp.gate_up.policy, 1, tokens);
        const auto output = linear_scratch(l.output.weight, l.output.policy, tokens, fuse_residual);
        const auto down =
            linear_scratch(l.mlp.down.weight, l.mlp.down.policy, tokens, fuse_residual);
        attention = std::max({attention, split, output});
        mlp       = std::max({mlp, swiglu, down});
        if (df.is_v2) {
            attention = std::max(attention, linear_scratch(l.attn_conv_proj.weight,
                                                           l.attn_conv_proj.policy, tokens));
            mlp       = std::max(mlp,
                                 linear_scratch(l.mlp_conv_proj.weight, l.mlp_conv_proj.policy, tokens));
        }
    }
    {
        auto branch = s.scope();
        (void)s.alloc_tensor(DType::BF16, {H, tokens}); // norm
        if (df.is_v2) {
            const auto groups = H / static_cast<std::int32_t>(df.conv_group_size);
            (void)s.alloc_tensor(DType::BF16, {4 * groups, tokens});
            (void)s.alloc_tensor(DType::BF16, {H, tokens}); // prepared
        }
        if (!fuse_residual) { (void)s.alloc_tensor(DType::BF16, {H, tokens}); }
        {
            auto attn = s.scope();
            for (auto rows : {q, kv, kv, q}) { (void)s.alloc_tensor(DType::BF16, {rows, tokens}); }
            (void)s.alloc_bytes(attention);
        }
        (void)s.alloc_tensor(DType::BF16, {I, tokens});
        (void)s.alloc_bytes(mlp);
    }

    const auto head_scratch = [&](bool use_prop) {
        const auto& p = use_prop ? proposal_.head : output_head_;
        const auto& w = p.weight;
        return ops::linear_candidates_workspace_capacity_bytes(
            w.qtype, w.layout, w.n, w.k, candidate_spec(df, geom_, proposal_, use_prop), p.policy,
            1, tail);
    };
    const auto K = df.is_v2 ? static_cast<std::int32_t>(df.selector_top_k) : 1;
    (void)s.alloc_tensor(DType::BF16, {H, tail});
    (void)s.alloc_tensor(DType::I64, {K, tail});
    auto scratch = head_scratch(false);
    if (proposal_.loaded) { scratch = std::max(scratch, head_scratch(true)); }
    if (vtp_size_ > 1U) {
        (void)s.alloc_tensor(DType::I64, {K, tail, static_cast<std::int32_t>(vtp_size_)});
    }
    if (df.is_v2) {
        (void)s.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(df.selector_rank), tail});
        scratch = std::max(
            {scratch, selector,
             linear_scratch(w_.selector_hidden_proj.weight, w_.selector_hidden_proj.policy, tail)});
    }
    (void)s.alloc_bytes(scratch);
    return s.peak_bytes();
}

void DFlashExecutor::materialize_ragged(const Tensor& captured_features,
                                        const ops::RaggedBatchView& batch,
                                        const ops::StateImageBatchView& state,
                                        const ops::PagedKvTrackView* full_kv,
                                        WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    if (!w_.loaded || batch.total_tokens <= 0) { return; }
    materialize(captured_features, batch.positions, &batch, {}, {}, {}, state, full_kv, workspace,
                exec);
}

void DFlashExecutor::materialize_prefix(const Tensor& captured_features, const Tensor& positions,
                                        const Tensor& counts, const Tensor& table_rows,
                                        std::uint32_t min_count, std::uint32_t max_count,
                                        const ops::StateImageBatchView& state,
                                        const ops::PagedKvTrackView* full_kv,
                                        WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    if (!w_.loaded || max_count == 0U) { return; }
    materialize(captured_features, positions, nullptr, counts, table_rows, {min_count, max_count},
                state, full_kv, workspace, exec);
}

void DFlashExecutor::materialize(const Tensor& captured_features, const Tensor& positions,
                                 const ops::RaggedBatchView* ragged, const Tensor& counts,
                                 const Tensor& table_rows, ops::KvPrefixEnvelope env,
                                 const ops::StateImageBatchView& state,
                                 const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                                 const ExecutionView& exec) const {
    const auto& df       = cfg_;
    const auto C         = ragged ? ragged->total_tokens : positions.ne[0];
    const auto B         = ragged ? 1 : positions.ne[1];
    const auto T         = C * B;
    const std::int32_t H = static_cast<std::int32_t>(geom_.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);

    auto scope   = workspace.scope();
    Tensor ctx_h = workspace.alloc_tensor(DType::BF16, {H, T});
    {
        auto projection = workspace.scope();
        Tensor ctx_raw  = workspace.alloc_tensor(DType::BF16, {H, T});
        ops::linear(captured_features.view({captured_features.ne[0], T}),
                    w_.feature_projection.weight, ctx_raw, w_.feature_projection.policy, workspace,
                    exec);
        ops::rmsnorm(ctx_raw, w_.context_norm, ctx_h, exec,
                     ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});
    }

    std::uint32_t swa_ord = 0, full_ord = 0;
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    copy_swa_if_cow(geom_, state, exec);
    for (const auto& dl : w_.layers) {
        const bool sliding = dl.kind == DraftLayerKind::SlidingAttention;
        if (!sliding && !full_kv) { continue; }
        auto lsc = workspace.scope();
        Tensor k = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
        Tensor v = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
        ops::linear(ctx_h, dl.context_k, k, dl.qkv.policy, workspace, exec);
        ops::linear(ctx_h, dl.context_v, v, dl.qkv.policy, workspace, exec);
        Tensor keys   = k.view({D, local_hk_, C, B});
        Tensor values = v.view({D, local_hk_, C, B});
        ops::rmsnorm_rope(positions, dl.key_norm, df.rms_norm_eps, rspec, keys, exec, false);
        if (sliding) {
            if (ragged) {
                ops::kv_cache_append_cyclic(keys, values, *ragged, state, geom_.swa_k_field,
                                            geom_.swa_v_field, swa_ord, geom_.swa_capacity,
                                            geom_.swa_padded_cap, exec, true);
            } else {
                ops::kv_cache_append_cyclic_prefix(keys, values, positions, counts, env, state,
                                                   geom_.swa_k_field, geom_.swa_v_field, swa_ord,
                                                   geom_.swa_capacity, geom_.swa_padded_cap, exec,
                                                   true);
            }
            ++swa_ord;
        } else {
            if (ragged) {
                ops::kv_cache_append(keys, values, *full_kv, full_ord, *ragged, exec);
            } else {
                ops::kv_cache_append_prefix(keys, values, positions, counts, table_rows, env,
                                            *full_kv, full_ord, exec);
            }
            ++full_ord;
        }
    }
}

void DFlashExecutor::propose_block(const DFlashProposeInput& in,
                                   const common::CoupledVocabExecutor& vocab,
                                   DFlashProposeOutputs& out, WorkspaceArena& workspace,
                                   const ExecutionView& exec) const {
    if (!w_.loaded) { throw std::logic_error("DFlash weights not loaded"); }
    const auto& df       = cfg_;
    const std::int32_t W = in.block_width;
    const std::int32_t B = in.anchors.ne[0];
    if (W < 2 || B <= 0 || W > std::numeric_limits<std::int32_t>::max() / B) {
        throw std::invalid_argument("DFlash: invalid proposal block shape");
    }
    const std::int32_t T = W * B;
    const std::int32_t H = static_cast<std::int32_t>(geom_.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(df.head_dim);
    const std::int32_t I = static_cast<std::int32_t>(df.intermediate_size / tp_size_);
    const std::int32_t G = df.is_v2 ? (H / static_cast<std::int32_t>(df.conv_group_size)) : 0;

    auto outer      = workspace.scope();
    Tensor ids      = workspace.alloc_tensor(DType::I32, {W, B});
    Tensor pos      = workspace.alloc_tensor(DType::I32, {W, B});
    Tensor residual = workspace.alloc_tensor(DType::BF16, {H, T});

    ops::prepare_masked_block(in.anchors, in.frontiers, in.valid_columns, df.mask_token_id, ids,
                              pos, exec);
    ops::embedding(ids.view({T}), token_embedding_, residual, exec,
                   ops::EmbeddingOptions{.vocab_begin = geom_.vocab_shard_begin});
    if (vtp_size_ > 1U) { all_reduce(vtp_group_, residual, exec); }

    const ops::AttentionHeadGeometry geom{D, local_hq_, local_hk_};
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    const auto window_mode =
        cfg_.is_causal ? ops::CyclicWindowMode::Causal : ops::CyclicWindowMode::Symmetric;

    // Attention and MLP use the same pre/post convolution and TP residual protocol.
    const auto prepare = [&](const Tensor& norm, const Tensor& base, const ProjWeight& projection,
                             Tensor& delta) {
        Tensor hnorm = workspace.alloc_tensor(DType::BF16, {H, T});
        ops::rmsnorm(residual, norm, hnorm, exec,
                     ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});
        if (!df.is_v2) { return hnorm; }
        delta           = workspace.alloc_tensor(DType::BF16, {4 * G, T});
        Tensor prepared = workspace.alloc_tensor(DType::BF16, {H, W, B});
        ops::linear(hnorm, projection.weight, delta, projection.policy, workspace, exec);
        ops::dynamic_grouped_conv(hnorm.view({H, W, B}), base, delta.view({4 * G, W, B}), prepared,
                                  exec,
                                  ops::DynamicGroupedConvOptions{
                                      .group_size = static_cast<std::int32_t>(df.conv_group_size),
                                      .side       = 0,
                                      .valid_columns = &in.valid_columns,
                                      .pdl_dependent = true});
        return prepared.view({H, T});
    };
    const auto finish = [&](const Tensor& input, const ProjWeight& projection, const Tensor& base,
                            const Tensor& delta) {
        if (!df.is_v2 && tp_size_ == 1U) {
            ops::linear(input, projection.weight, residual, projection.policy, workspace, exec,
                        ops::LinearEpilogue{.residual = &residual});
            return;
        }
        Tensor projected = workspace.alloc_tensor(DType::BF16, {H, T});
        ops::linear(input, projection.weight, projected, projection.policy, workspace, exec);
        if (tp_size_ > 1U) { all_reduce(tp_group_, projected, exec); }
        if (!df.is_v2) {
            ops::residual_add(projected, residual, exec);
            return;
        }
        Tensor res3 = residual.view({H, W, B});
        ops::dynamic_grouped_conv(projected.view({H, W, B}), base, delta.view({4 * G, W, B}), res3,
                                  exec,
                                  ops::DynamicGroupedConvOptions{
                                      .group_size = static_cast<std::int32_t>(df.conv_group_size),
                                      .side       = 1,
                                      .residual   = &res3,
                                      .valid_columns = &in.valid_columns,
                                      .pdl_dependent = true});
    };
    std::uint32_t swa_ord = 0, full_ord = 0;
    for (const auto& dl : w_.layers) {
        {
            auto asc = workspace.scope();
            Tensor delta{};
            Tensor attn_in = prepare(dl.input_norm, dl.attn_conv_base, dl.attn_conv_proj, delta);
            Tensor q       = workspace.alloc_tensor(DType::BF16, {local_hq_ * D, T});
            Tensor k       = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
            Tensor v       = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, T});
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
                    .k_field         = geom_.swa_k_field,
                    .v_field         = geom_.swa_v_field,
                    .layer_idx       = swa_ord++,
                    .capacity        = geom_.swa_capacity,
                    .padded_capacity = geom_.swa_padded_cap,
                };
                auto swa_ws = workspace.scope();
                ops::cyclic_sliding_window_attention(
                    q4, k4, v4, ops::CyclicWindowAnchor::from_positions(pos), in.valid_columns,
                    geom, df.sliding_window, window_mode, ring, workspace, attended, exec);
            } else {
                auto full_ws = workspace.scope();
                ops::context_query_attention(q4, k4, v4, in.frontiers, in.valid_columns,
                                             in.table_rows, geom, in.full_kv, full_ord++, workspace,
                                             attended, exec, ops::AttentionMathOptions{},
                                             df.is_causal);
            }

            finish(attended.view({local_hq_ * D, T}), dl.output, dl.attn_conv_base, delta);
        }
        {
            auto msc = workspace.scope();
            Tensor delta{};
            Tensor mlp_in =
                prepare(dl.post_attention_norm, dl.mlp_conv_base, dl.mlp_conv_proj, delta);
            Tensor mid = workspace.alloc_tensor(DType::BF16, {I, T});
            ops::linear_swiglu(mlp_in, dl.mlp.gate_up.weight, mid, dl.mlp.gate_up.policy, workspace,
                               exec);
            finish(mid, dl.mlp.down, dl.mlp_conv_base, delta);
        }
    }

    // Pack tail tokens i = 1..W-1 and normalize with final_norm (unit_offset=false)
    const std::int32_t g_tok = W - 1;
    Tensor tail_h            = workspace.alloc_tensor(DType::BF16, {H, g_tok * B});
    ops::rmsnorm_pack_tail(residual.view({H, W, B}), w_.final_norm, df.rms_norm_eps, tail_h, exec,
                           /*unit_offset=*/false);

    const bool use_prop =
        in.proposal_head == model::ProposalHeadMode::Optimized && proposal_.loaded;
    if (!df.is_v2 && !use_prop) {
        Tensor out_flat = out.drafts.view({g_tok * B});
        vocab.propose_top1(tail_h, output_head_.weight, Tensor{}, Tensor{}, out_flat, workspace,
                           exec);
        return;
    }

    const auto& head_p = use_prop ? proposal_.head : output_head_;
    const auto cspec   = candidate_spec(df, geom_, proposal_, use_prop);
    const auto K       = cspec.k;
    const auto ranks   = static_cast<std::int32_t>(vtp_size_);
    Tensor local_keys  = workspace.alloc_tensor(DType::I64, {K, g_tok * B});
    ops::linear_candidates(tail_h, head_p.weight, local_keys, cspec, head_p.policy, workspace,
                           exec);
    Tensor all_keys = local_keys;
    if (vtp_size_ > 1U) {
        all_keys = workspace.alloc_tensor(DType::I64, {K, g_tok * B, ranks});
        vtp_group_->enqueue({comm::Collective::AllGather, DType::I64,
                             static_cast<std::size_t>(local_keys.numel()), comm::Reduction::Sum, 0},
                            local_keys.const_memory_span(), all_keys.memory_span(), &exec);
    }
    if (!df.is_v2) {
        Tensor out_flat = out.drafts.view({g_tok * B});
        ops::sample_vocabulary_candidates(all_keys.view({1, 1, g_tok * B, ranks}), nullptr, {},
                                          ops::kSamplePurposeDecode, out_flat, Tensor{}, {}, exec);
        return;
    }

    const auto R  = static_cast<std::int32_t>(df.selector_rank);
    Tensor proj_h = workspace.alloc_tensor(DType::BF16, {R, g_tok * B});
    ops::linear(tail_h, w_.selector_hidden_proj.weight, proj_h, w_.selector_hidden_proj.policy,
                workspace, exec);
    ops::candidate_selector_path(all_keys.view({K, g_tok, B, ranks}), proj_h.view({R, g_tok, B}),
                                 in.anchors, w_.selector_pred_codebook, w_.selector_succ_codebook,
                                 cspec.token_domain, in.frontiers, in.sampling_configs,
                                 out.candidate_ids, out.drafts, out.proposal_q, out.confidence,
                                 in.live_rows, workspace, exec);
}

} // namespace ninfer::models::common::dflash
