#include "common/dflash/executor.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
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
#include <stdexcept>

namespace ninfer::models::common::dflash {
namespace {

void all_reduce(comm::CollectiveGroup* group, Tensor& tensor, const ExecutionView& exec) {
    group->enqueue({comm::Collective::AllReduce, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, 0},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

void all_gather(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                const ExecutionView& exec) {
    group->enqueue({comm::Collective::AllGather, src.dtype, static_cast<std::size_t>(src.numel()),
                    comm::Reduction::Sum, 0},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

bool can_use_context_kv_materialize(const DFlashLayerWeights& dl,
                                    std::array<ops::ActivationPolicy, 2> policies,
                                    std::int32_t hidden_size, std::int32_t head_dim,
                                    std::int32_t local_hk) noexcept {
    if (dl.kind != DraftLayerKind::SlidingAttention) { return false; }
    if (hidden_size <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || local_hk <= 0) {
        return false;
    }
    if (policies[0] != ops::ActivationPolicy::A16Only ||
        policies[1] != ops::ActivationPolicy::A16Only) {
        return false;
    }
    const auto& wk     = dl.context_k;
    const auto& wv     = dl.context_v;
    const auto kv_rows = local_hk * head_dim;
    if (wk.qtype != wv.qtype || wk.n != kv_rows || wk.k != hidden_size || wv.n != kv_rows ||
        wv.k != hidden_size || !wk.qdata || !wv.qdata || wk.prepared.storage_tag != 0U ||
        wv.prepared.storage_tag != 0U) {
        return false;
    }
    const bool supported_weight =
        (wk.qtype == QType::BF16 && wk.layout == QuantLayout::Contiguous &&
         wv.layout == QuantLayout::Contiguous) ||
        (wk.qtype == QType::Q8_G32_FP16 && wk.layout == QuantLayout::RowSplit &&
         wv.layout == QuantLayout::RowSplit && wk.scales && wv.scales) ||
        (wk.qtype == QType::FP8_E4M3FN_ROW_BF16 && wk.layout == QuantLayout::RowScale &&
         wv.layout == QuantLayout::RowScale && wk.scales && wv.scales);
    if (!supported_weight) { return false; }
    return dl.key_norm.data != nullptr && dl.key_norm.is_contiguous() &&
           (dl.key_norm.dtype == DType::BF16 || dl.key_norm.dtype == DType::FP32) &&
           dl.key_norm.ne[0] == head_dim;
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

// A clipped window maps each destination column back to the same source
// column for both the absolute position and the captured features.
struct Window {
    Tensor indices;
    Tensor positions;
    Tensor counts;
    ops::RaggedBatchView ragged{};
    ops::KvPrefixEnvelope envelope{};
    int begin   = 0; // Single contiguous range when indices is empty.
    int columns = 0, batch = 1;

    Tensor select(const Tensor& source, int width, WorkspaceArena& ws,
                  const ExecutionView& exec) const {
        const int tokens = columns * batch;
        const auto flat  = source.view({width, static_cast<int>(source.numel() / width)});
        if (!indices.data) return flat.slice(1, begin, tokens);
        auto dst = ws.alloc_tensor(source.dtype, {width, 1, tokens});
        ops::gather_batch_rows(flat.view({width, 1, flat.ne[1]}), indices, dst, exec);
        return dst.view({width, tokens});
    }
};

Window ragged_window(const ops::RaggedBatchView& batch, int capacity, std::span<const int> cu,
                     WorkspaceArena& ws, const ExecutionView& exec) {
    Window out{};
    out.ragged      = batch;
    const auto rows = batch.num_seqs;
    std::vector<int> boundaries;
    if (rows == 1) {
        out.begin   = batch.total_tokens - capacity;
        out.columns = capacity;
    } else {
        // Device-only callers have no host lengths. Read just the boundaries
        // for oversized, multi-row prefill. Normal decode never enters here.
        if (cu.empty()) {
            boundaries.resize(rows + 1);
            copy_bytes({reinterpret_cast<std::byte*>(boundaries.data()),
                        boundaries.size() * sizeof(int), MemoryKind::Cpu},
                       batch.cu_seqlens.const_memory_span(), exec);
            cu = boundaries;
        }
        for (int b = 0; b < rows; ++b) out.columns += std::min(capacity, cu[b + 1] - cu[b]);
        out.indices = ws.alloc_tensor(DType::I32, {out.columns});
    }
    auto offsets = ws.alloc_tensor(DType::I32, {rows + 1});
    int cursor   = 0;
    for (int b = 0; b <= rows; ++b) {
        auto offset = offsets.slice(0, b, 1);
        ops::set_i32_scalar(offset, cursor, exec);
        if (b == rows) break;
        if (rows == 1) {
            cursor = capacity;
        } else {
            const int n = std::min(capacity, cu[b + 1] - cu[b]);
            if (!n) continue;
            auto range = out.indices.slice(0, cursor, n);
            ops::fill_i32_positions(range, cu[b + 1] - n, exec);
            cursor += n;
        }
    }
    out.positions           = out.select(batch.positions, 1, ws, exec).view({out.columns});
    out.ragged.cu_seqlens   = offsets;
    out.ragged.positions    = out.positions;
    out.ragged.total_tokens = out.columns;
    out.ragged.max_seqlen   = capacity;
    return out;
}

Window prefix_window(const Tensor& positions, const Tensor& counts, ops::KvPrefixEnvelope env,
                     int capacity, WorkspaceArena& ws, const ExecutionView& exec) {
    Window out{};
    const int width = positions.ne[0], rows = positions.ne[1];
    out.columns  = capacity;
    out.batch    = rows;
    out.envelope = {std::min(env.min_count, static_cast<unsigned>(capacity)),
                    static_cast<unsigned>(capacity)};
    out.counts   = ws.alloc_tensor(DType::I32, {rows});
    if (rows == 1 && env.min_count == env.max_count) {
        out.begin = static_cast<int>(env.max_count) - capacity;
        ops::set_i32_scalar(out.counts, capacity, exec);
    } else {
        // Counts change on graph replay. Build lookup tables on the stream
        // for start(n) = max(n - capacity, 0) and length(n) = min(n, capacity).
        out.indices  = ws.alloc_tensor(DType::I32, {capacity * rows});
        auto scratch = ws.scope();
        auto map     = ws.alloc_tensor(DType::I32, {width + 1});
        auto starts  = ws.alloc_tensor(DType::I32, {rows});
        auto low     = map.slice(0, 0, capacity + 1);
        auto high    = map.slice(0, capacity + 1, width - capacity);
        zero_device_bytes_kernel_async(low.memory_span(), exec);
        ops::fill_i32_positions(high, 1, exec);
        const auto lookup = [&](Tensor& result) {
            auto dst = result.view({1, 1, rows});
            ops::gather_batch_rows(map.view({1, 1, width + 1}), counts, dst, exec);
        };
        lookup(starts);
        ops::fill_i32_positions(low, 0, exec);
        zero_device_bytes_kernel_async(high.memory_span(), exec);
        ops::offset_i32_positions(high, low.slice(0, capacity, 1), high, exec);
        lookup(out.counts);
        for (int b = 0; b < rows; ++b) {
            auto range = out.indices.slice(0, b * capacity, capacity);
            ops::fill_i32_positions(range, b * width, exec);
            ops::offset_i32_positions(range, starts.slice(0, b, 1), range, exec);
        }
    }
    out.positions = out.select(positions, 1, ws, exec).view({capacity, rows});
    return out;
}

} // namespace

DFlashExecutor::DFlashExecutor(const DFlashBindings& b)
    : context_policies_(b.context_policies), proposal_mode_(b.proposal_mode), cfg_(b.config),
      w_(b.weights), proposal_(b.proposal), token_embedding_(b.token_embedding),
      output_head_(b.output_head), geom_(b.geometry), tp_size_(b.tp_size), vtp_size_(b.vtp_size),
      tp_group_(b.tp_group), vtp_group_(b.vtp_group) {
    if (!w_.loaded) { throw std::invalid_argument("DFlash weights not loaded"); }
    if (proposal_mode_ == model::ProposalHeadMode::Dedicated && !proposal_.loaded) {
        throw std::invalid_argument("DFlash: missing dedicated proposal head");
    }
    if (!context_policies_.empty() && context_policies_.size() != w_.layers.size()) {
        throw std::invalid_argument("DFlash: inconsistent context policy count");
    }
    if (!tp_size_ || !vtp_size_ || (tp_size_ > 1 && !tp_group_) || (vtp_size_ > 1 && !vtp_group_)) {
        throw std::invalid_argument("DFlash: invalid TP or VTP collective bindings");
    }
    if (cfg_.num_attention_heads % tp_size_ || cfg_.num_key_value_heads % tp_size_ ||
        cfg_.intermediate_size % tp_size_) {
        throw std::invalid_argument("DFlash: TP must evenly shard query heads, KV heads and MLP");
    }
    if (cfg_.num_sliding_layers() &&
        (!geom_.has_swa_fields || !geom_.swa_capacity || geom_.swa_capacity > INT32_MAX ||
         geom_.swa_padded_cap < geom_.swa_capacity)) {
        throw std::invalid_argument("DFlash: missing sliding attention state fields");
    }
    if (cfg_.is_v2 && (!cfg_.conv_group_size || geom_.hidden_size % cfg_.conv_group_size)) {
        throw std::invalid_argument("DFlash2: conv_group_size must divide hidden size");
    }
    local_hq_ = static_cast<std::int32_t>(cfg_.num_attention_heads / tp_size_);
    local_hk_ = static_cast<std::int32_t>(cfg_.num_key_value_heads / tp_size_);
    const auto H = static_cast<std::int32_t>(geom_.hidden_size);
    feature_proj_sharded_ =
        tp_size_ > 1U && (geom_.hidden_size % tp_size_) == 0U &&
        w_.feature_projection.weight.n == static_cast<std::int32_t>(geom_.hidden_size / tp_size_);
    if (w_.feature_projection.weight.n != H && !feature_proj_sharded_) {
        throw std::invalid_argument(
            "DFlash: feature_projection output rows must match hidden_size or hidden_size / tp_size");
    }
}

std::array<ops::ActivationPolicy, 2> DFlashExecutor::context_policies(std::size_t i) const {
    if (!context_policies_.empty()) return context_policies_[i];
    return {ops::ActivationPolicy::A16Only, ops::ActivationPolicy::A16Only};
}

std::size_t DFlashExecutor::workspace_bytes(std::int32_t max_tokens, std::int32_t max_batch,
                                            std::int32_t max_block_width) const {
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
        if (df.num_sliding_layers() && std::uint32_t(max_tokens) > geom_.swa_capacity) {
            const auto kept = static_cast<int>(
                std::min<std::int64_t>(max_tokens, std::int64_t{max_batch} * geom_.swa_capacity));
            (void)s.alloc_tensor(DType::I32, {max_batch + 1}); // offsets or counts
            (void)s.alloc_tensor(DType::I32, {kept});          // source columns
            {
                auto lookup = s.scope();
                (void)s.alloc_tensor(DType::I32, {max_tokens + 1});
                (void)s.alloc_tensor(DType::I32, {max_batch});
            }
            (void)s.alloc_tensor(DType::I32, {kept}); // positions
            (void)s.alloc_tensor(DType::BF16, {std::max(H, w_.feature_projection.weight.k), kept});
        }
        (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
        {
            auto projection = s.scope();
            if (feature_proj_sharded_) {
                const auto local_h = H / static_cast<std::int32_t>(tp_size_);
                (void)s.alloc_tensor(DType::BF16, {local_h, max_tokens});
                {
                    auto lws = s.scope();
                    (void)s.alloc_bytes(linear_scratch(w_.feature_projection.weight,
                                                       w_.feature_projection.policy, max_tokens));
                }
                (void)s.alloc_tensor(DType::BF16,
                                     {local_h, max_tokens, static_cast<std::int32_t>(tp_size_)});
            } else {
                (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
                (void)s.alloc_bytes(linear_scratch(w_.feature_projection.weight,
                                                   w_.feature_projection.policy, max_tokens));
            }
        }
        std::size_t fallback_scratch = 0;
        bool has_fallback_layer      = false;
        std::int32_t fused_swa_count = 0;
        for (std::size_t i = 0; i < w_.layers.size(); ++i) {
            const auto policies = context_policies(i);
            const auto& l       = w_.layers[i];
            if (can_use_context_kv_materialize(l, policies, H, D, local_hk_)) {
                ++fused_swa_count;
            } else {
                has_fallback_layer = true;
                fallback_scratch =
                    std::max({fallback_scratch, linear_scratch(l.context_k, policies[0], max_tokens),
                              linear_scratch(l.context_v, policies[1], max_tokens)});
            }
        }
        if (has_fallback_layer) {
            auto lsc = s.scope();
            (void)s.alloc_tensor(DType::BF16, {kv, max_tokens});
            (void)s.alloc_tensor(DType::BF16, {kv, max_tokens});
            (void)s.alloc_bytes(fallback_scratch);
        }
        if (fused_swa_count > 0) {
            auto lsc = s.scope();
            const ops::KvMaterializeSpec mat_spec{
                .hidden_size = H,
                .head_dim    = D,
                .kv_heads    = local_hk_,
                .epsilon     = df.rms_norm_eps,
                .rope        = ops::RopeSpec{.layout     = ops::RopeLayout::SplitHalf,
                                             .rotary_dim = D,
                                             .theta      = df.rope_theta},
                .unit_offset    = false,
                .store_v_as_f16 = true,
            };
            // Reserve an extra 256B cushion so unaligned arena cursors never reduce
            // remaining_bytes() below context_kv_materialize's 256B-aligned request.
            (void)s.alloc_bytes(
                ops::context_kv_materialize_workspace_capacity_bytes(mat_spec, max_tokens,
                                                                     fused_swa_count) +
                    256U,
                256U);
        }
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
    const auto ranks = static_cast<std::int32_t>(vtp_size_);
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

    const auto head_cols    = cross_replica() ? tail * ranks : tail;
    const auto head_scratch = [&](bool use_prop) {
        const auto& p = use_prop ? proposal_.head : output_head_;
        const auto& w = p.weight;
        return ops::linear_candidates_workspace_capacity_bytes(
            w.qtype, w.layout, w.n, w.k, candidate_spec(df, geom_, proposal_, use_prop), p.policy,
            1, head_cols);
    };
    const auto K = df.is_v2 ? static_cast<std::int32_t>(df.selector_top_k) : 1;
    (void)s.alloc_tensor(DType::BF16, {H, tail});
    (void)s.alloc_tensor(DType::I64, {K, tail, ranks});
    {
        auto head = s.scope();
        if (cross_replica()) { (void)s.alloc_tensor(DType::BF16, {H, head_cols}); }
        if (vtp_size_ > 1U) { (void)s.alloc_tensor(DType::I64, {K, head_cols}); }
        auto scratch = head_scratch(proposal_mode_ == model::ProposalHeadMode::Dedicated);
        if (!proposal_mode_ && proposal_.loaded) {
            scratch = std::max(scratch, head_scratch(true));
        }
        (void)s.alloc_bytes(scratch);
    }
    if (df.is_v2) {
        (void)s.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(df.selector_rank), tail});
        (void)s.alloc_bytes(
            std::max(selector, linear_scratch(w_.selector_hidden_proj.weight,
                                              w_.selector_hidden_proj.policy, tail)));
    }
    return s.peak_bytes();
}

void DFlashExecutor::materialize_ragged(const Tensor& captured_features,
                                        const ops::RaggedBatchView& batch,
                                        const ops::StateImageBatchView& state,
                                        const ops::PagedKvTrackView* full_kv,
                                        WorkspaceArena& workspace, const ExecutionView& exec,
                                        std::span<const std::int32_t> host_cu) const {
    if (batch.total_tokens == 0) { return; }
    materialize(captured_features, batch.positions, &batch, {}, {}, {}, state, full_kv, workspace,
                exec, host_cu);
}

void DFlashExecutor::materialize_prefix(const Tensor& captured_features, const Tensor& positions,
                                        const Tensor& counts, const Tensor& table_rows,
                                        std::uint32_t min_count, std::uint32_t max_count,
                                        const ops::StateImageBatchView& state,
                                        const ops::PagedKvTrackView* full_kv,
                                        WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    if (max_count == 0U) { return; }
    materialize(captured_features, positions, nullptr, counts, table_rows, {min_count, max_count},
                state, full_kv, workspace, exec);
}

void DFlashExecutor::materialize(const Tensor& captured_features, const Tensor& positions,
                                 const ops::RaggedBatchView* ragged, const Tensor& counts,
                                 const Tensor& table_rows, ops::KvPrefixEnvelope env,
                                 const ops::StateImageBatchView& state,
                                 const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                                 const ExecutionView& exec,
                                 std::span<const std::int32_t> host_cu) const {
    const auto& df     = cfg_;
    const int C        = ragged ? ragged->total_tokens : positions.ne[0];
    const int B        = ragged ? 1 : positions.ne[1];
    const int T        = C * B;
    const int H        = static_cast<int>(geom_.hidden_size);
    const int D        = static_cast<int>(df.head_dim);
    const int capacity = static_cast<int>(geom_.swa_capacity);
    auto scope         = workspace.scope();
    if (captured_features.numel() != std::int64_t{captured_features.ne[0]} * T) {
        throw std::invalid_argument("DFlash: captured features and positions differ in length");
    }
    const bool clip = df.num_sliding_layers() &&
                      (ragged ? C > capacity && (ragged->num_seqs == 1 || ragged->max_seqlen <= 0 ||
                                                 ragged->max_seqlen > capacity)
                              : env.max_count > geom_.swa_capacity);
    Window window{};
    if (clip) {
        window = ragged ? ragged_window(*ragged, capacity, host_cu, workspace, exec)
                        : prefix_window(positions, counts, env, capacity, workspace, exec);
    }
    // Paged layers still need every token. Share their feature projection
    // with sliding layers, then select the latter's tail before projecting KV.
    const bool need_full = full_kv && df.num_full_layers();
    const auto features =
        clip && !need_full
            ? window.select(captured_features, captured_features.ne[0], workspace, exec)
            : captured_features.view({captured_features.ne[0], T});
    Tensor ctx_h = workspace.alloc_tensor(DType::BF16, {H, features.ne[1]});
    {
        auto projection = workspace.scope();
        if (feature_proj_sharded_) {
            const int local_h = H / static_cast<int>(tp_size_);
            Tensor ctx_local  = workspace.alloc_tensor(DType::BF16, {local_h, features.ne[1]});
            {
                auto lws = workspace.scope();
                ops::linear(features, w_.feature_projection.weight, ctx_local,
                            w_.feature_projection.policy, workspace, exec);
            }
            Tensor gathered = workspace.alloc_tensor(
                DType::BF16, {local_h, features.ne[1], static_cast<int>(tp_size_)});
            all_gather(tp_group_, ctx_local, gathered, exec);
            ops::rmsnorm_gathered_features(gathered, w_.context_norm, df.rms_norm_eps, ctx_h, exec);
        } else {
            Tensor ctx_raw = workspace.alloc_tensor(DType::BF16, {H, features.ne[1]});
            ops::linear(features, w_.feature_projection.weight, ctx_raw,
                        w_.feature_projection.policy, workspace, exec);
            ops::rmsnorm(ctx_raw, w_.context_norm, ctx_h, exec,
                         ops::RmsNormOptions{.epsilon = df.rms_norm_eps, .unit_offset = false});
        }
    }
    const auto swa_ctx    = clip && need_full ? window.select(ctx_h, H, workspace, exec) : ctx_h;
    std::uint32_t swa_ord = 0, full_ord = 0;
    const ops::RopeSpec rspec{
        .layout     = ops::RopeLayout::SplitHalf,
        .rotary_dim = D,
        .theta      = df.rope_theta,
    };
    copy_swa_if_cow(geom_, state, exec);
    std::vector<ops::KvMaterializeLayer> fused_swa_layers;
    fused_swa_layers.reserve(df.num_sliding_layers());
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& dl     = w_.layers[i];
        const bool sliding = dl.kind == DraftLayerKind::SlidingAttention;
        if (!sliding && !full_kv) { continue; }
        const auto policies = context_policies(i);
        if (can_use_context_kv_materialize(dl, policies, H, D, local_hk_)) {
            fused_swa_layers.push_back(ops::KvMaterializeLayer{
                .key_weight      = dl.context_k,
                .value_weight    = dl.context_v,
                .key_norm_weight = dl.key_norm,
                .state           = state,
                .k_field         = geom_.swa_k_field,
                .v_field         = geom_.swa_v_field,
                .layer_idx       = swa_ord++,
                .capacity        = geom_.swa_capacity,
                .padded_capacity = geom_.swa_padded_cap,
            });
            continue;
        }
        const auto& ctx   = sliding ? swa_ctx : ctx_h;
        const auto& pos   = sliding && clip ? window.positions : positions;
        const int columns = sliding && clip ? window.columns : C;
        auto lsc          = workspace.scope();
        Tensor k          = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, ctx.ne[1]});
        Tensor v          = workspace.alloc_tensor(DType::BF16, {local_hk_ * D, ctx.ne[1]});
        ops::linear(ctx, dl.context_k, k, policies[0], workspace, exec);
        ops::linear(ctx, dl.context_v, v, policies[1], workspace, exec);
        Tensor keys   = k.view({D, local_hk_, columns, B});
        Tensor values = v.view({D, local_hk_, columns, B});
        ops::rmsnorm_rope(pos, dl.key_norm, df.rms_norm_eps, rspec, keys, exec, false);
        if (sliding) {
            if (ragged) {
                ops::kv_cache_append_cyclic(keys, values, clip ? window.ragged : *ragged, state,
                                            geom_.swa_k_field, geom_.swa_v_field, swa_ord,
                                            geom_.swa_capacity, geom_.swa_padded_cap, exec, true);
            } else {
                ops::kv_cache_append_cyclic_prefix(
                    keys, values, pos, clip ? window.counts : counts, clip ? window.envelope : env,
                    state, geom_.swa_k_field, geom_.swa_v_field, swa_ord, geom_.swa_capacity,
                    geom_.swa_padded_cap, exec, true);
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
    if (!fused_swa_layers.empty()) {
        auto lsc = workspace.scope();
        const ops::KvMaterializeSpec mat_spec{
            .hidden_size    = H,
            .head_dim       = D,
            .kv_heads       = local_hk_,
            .epsilon        = df.rms_norm_eps,
            .rope           = rspec,
            .unit_offset    = false,
            .store_v_as_f16 = true,
        };
        if (ragged) {
            ops::context_kv_materialize(swa_ctx, clip ? window.ragged : *ragged, fused_swa_layers,
                                        mat_spec, workspace, exec);
        } else {
            const int swa_cols = clip ? window.columns : C;
            ops::context_kv_materialize(swa_ctx.view({H, swa_cols, B}),
                                        clip ? window.positions : positions,
                                        clip ? window.counts : counts, clip ? window.envelope : env,
                                        fused_swa_layers, mat_spec, workspace, exec);
        }
    }
}

Tensor DFlashExecutor::head_keys(const Tensor& tail, bool dedicated, WorkspaceArena& workspace,
                                 const ExecutionView& exec) const {
    const auto& head = dedicated ? proposal_.head : output_head_;
    const auto spec  = candidate_spec(cfg_, geom_, proposal_, dedicated);
    const auto ranks = static_cast<std::int32_t>(vtp_size_);
    const auto cols  = tail.ne[1];
    Tensor keys      = workspace.alloc_tensor(DType::I64, {spec.k, cols, ranks});
    auto scope       = workspace.scope();
    Tensor input     = tail;
    if (cross_replica()) {
        input = workspace.alloc_tensor(DType::BF16, {tail.ne[0], cols * ranks});
        all_gather(vtp_group_, tail, input, exec);
    }
    Tensor local = ranks == 1 ? keys.view({spec.k, cols})
                              : workspace.alloc_tensor(DType::I64, {spec.k, input.ne[1]});
    ops::linear_candidates(input, head.weight, local, spec, head.policy, workspace, exec);
    if (ranks > 1) {
        const auto op = cross_replica() ? comm::Collective::AllToAll : comm::Collective::AllGather;
        vtp_group_->enqueue({op, DType::I64,
                             static_cast<std::size_t>(spec.k) * static_cast<std::size_t>(cols),
                             comm::Reduction::Sum, 0},
                            local.const_memory_span(), keys.memory_span(), &exec);
    }
    return keys;
}

void DFlashExecutor::propose_zero_source(std::int32_t batch, std::int32_t width,
                                         model::ProposalHeadMode mode, WorkspaceArena& workspace,
                                         const ExecutionView& exec) const {
    const auto H = static_cast<std::int32_t>(geom_.hidden_size);
    auto scope  = workspace.scope();
    Tensor tail = workspace.alloc_tensor(DType::BF16, {H, batch * (width - 1)});
    zero_device_bytes_kernel_async(tail.memory_span(), exec);
    (void)head_keys(tail, mode == model::ProposalHeadMode::Dedicated, workspace, exec);
}

void DFlashExecutor::propose_block(const DFlashProposeInput& in,
                                   const common::CoupledVocabExecutor& vocab,
                                   DFlashProposeOutputs& out, WorkspaceArena& workspace,
                                   const ExecutionView& exec) const {
    const bool use_prop = in.proposal_head == model::ProposalHeadMode::Dedicated;
    if ((proposal_mode_ && *proposal_mode_ != in.proposal_head) ||
        (use_prop && !proposal_.loaded)) {
        throw std::invalid_argument("DFlash: requested proposal head is not bound");
    }
    const auto& df       = cfg_;
    const std::int32_t W = in.block_width;
    const std::int32_t B = in.anchors.ne[0];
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
    ops::embedding(ids.view({T}), token_embedding_, residual, exec);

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
                                      .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                                      .side          = 0,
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
                                      .group_size    = static_cast<std::int32_t>(df.conv_group_size),
                                      .side          = 1,
                                      .residual      = &res3,
                                      .valid_columns = &in.valid_columns,
                                      .pdl_dependent = (tp_size_ == 1U)});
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

    if (!df.is_v2 && !use_prop) {
        Tensor out_flat = out.drafts.view({g_tok * B});
        auto cfg        = vocab.config();
        cfg.policy      = output_head_.policy;
        common::CoupledVocabExecutor(cfg).propose_top1(tail_h, output_head_.weight, Tensor{},
                                                       Tensor{}, out_flat, workspace, exec);
        return;
    }

    const auto ranks      = static_cast<std::int32_t>(vtp_size_);
    const Tensor all_keys = head_keys(tail_h, use_prop, workspace, exec);
    const auto K          = all_keys.ne[0];
    if (!df.is_v2) {
        Tensor out_flat = out.drafts.view({g_tok * B});
        ops::sample_vocabulary_candidates(all_keys.view({1, 1, g_tok * B, ranks}), nullptr, {},
                                          ops::SamplePurpose::Decode, out_flat, Tensor{}, {}, exec);
        return;
    }

    const auto R  = static_cast<std::int32_t>(df.selector_rank);
    Tensor proj_h = workspace.alloc_tensor(DType::BF16, {R, g_tok * B});
    ops::linear(tail_h, w_.selector_hidden_proj.weight, proj_h, w_.selector_hidden_proj.policy,
                workspace, exec);
    ops::candidate_selector_path(all_keys.view({K, g_tok, B, ranks}), proj_h.view({R, g_tok, B}),
                                 in.anchors, w_.selector_pred_codebook, w_.selector_succ_codebook,
                                 static_cast<std::int32_t>(geom_.vocab_size), in.frontiers,
                                 in.sampling_configs, out.candidate_ids, out.drafts, out.proposal_q,
                                 out.confidence, in.live_rows, workspace, exec);
}

DFlashRaggedRelayDeviceWindow
bind_dflash_ragged_relay_device_window(const DFlashRaggedRelayWindow& window,
                                       const ops::RaggedBatchView& batch, bool need_clipped_batch,
                                       WorkspaceArena& workspace, const ExecutionView& exec) {
    DFlashRaggedRelayDeviceWindow out{};
    out.clipped          = window.clipped;
    out.contiguous       = window.contiguous;
    out.contiguous_begin = window.contiguous_begin;
    out.total_tokens     = window.total_tokens;
    if (!window.clipped || window.total_tokens <= 0) { return out; }

    const std::int32_t rows = batch.num_seqs;
    if (static_cast<std::size_t>(rows + 1) != window.clipped_cu.size() ||
        static_cast<std::size_t>(rows) != window.src_starts.size()) {
        throw std::invalid_argument("DFlash PP relay: clipped window row count mismatch");
    }

    if (!window.contiguous) {
        out.keep_indices = workspace.alloc_tensor(DType::I32, {window.total_tokens});
        for (std::int32_t b = 0; b < rows; ++b) {
            const std::int32_t dst_beg = window.clipped_cu[static_cast<std::size_t>(b)];
            const std::int32_t n       = window.clipped_cu[static_cast<std::size_t>(b + 1)] - dst_beg;
            if (n <= 0) { continue; }
            auto range = out.keep_indices.slice(0, dst_beg, n);
            ops::fill_i32_positions(range, window.src_starts[static_cast<std::size_t>(b)], exec);
        }
    }

    if (need_clipped_batch) {
        Tensor offsets = workspace.alloc_tensor(DType::I32, {rows + 1});
        for (std::int32_t b = 0; b <= rows; ++b) {
            auto off_slot = offsets.slice(0, b, 1);
            ops::set_i32_scalar(off_slot, window.clipped_cu[static_cast<std::size_t>(b)], exec);
        }
        Tensor clipped_pos{};
        if (window.contiguous) {
            clipped_pos = batch.positions.slice(0, window.contiguous_begin, window.total_tokens);
        } else {
            clipped_pos = workspace.alloc_tensor(DType::I32, {window.total_tokens});
            auto dst_3d = clipped_pos.view({1, 1, window.total_tokens});
            ops::gather_batch_rows(batch.positions.view({1, 1, batch.total_tokens}),
                                   out.keep_indices, dst_3d, exec);
        }
        out.clipped_batch              = batch;
        out.clipped_batch.cu_seqlens   = offsets;
        out.clipped_batch.positions    = clipped_pos;
        out.clipped_batch.total_tokens = window.total_tokens;
        out.clipped_batch.max_seqlen   = window.max_seqlen;
    }
    return out;
}

void capture_dflash_relay_plane(const Tensor& src_h_n, Tensor& relay_buf, std::int32_t plane_idx,
                                const DFlashRaggedRelayDeviceWindow* window,
                                const ExecutionView& exec) {
    if (!relay_buf.data || plane_idx < 0) { return; }
    if (relay_buf.dtype != DType::BF16 || src_h_n.dtype != DType::BF16 || !relay_buf.is_contiguous() ||
        !src_h_n.is_contiguous()) {
        throw std::invalid_argument("DFlash PP relay: capture requires contiguous BF16 tensors");
    }
    const std::int32_t H     = relay_buf.ne[0];
    const std::int32_t T_eff = relay_buf.ne[1];
    const std::int32_t K_out = relay_buf.ne[2];
    if (plane_idx >= K_out || src_h_n.ne[0] != H || T_eff <= 0) {
        throw std::invalid_argument("DFlash PP relay: capture tensor geometry mismatch");
    }
    const std::size_t plane_bytes =
        static_cast<std::size_t>(H) * static_cast<std::size_t>(T_eff) * sizeof(std::uint16_t);
    const MemorySpan dst_span =
        relay_buf.memory_span().subspan(static_cast<std::size_t>(plane_idx) * plane_bytes, plane_bytes);

    if (window != nullptr && window->clipped) {
        if (window->total_tokens != T_eff) {
            throw std::invalid_argument("DFlash PP relay: clipped token count mismatch");
        }
        if (window->contiguous) {
            if (window->contiguous_begin < 0 || window->contiguous_begin + T_eff > src_h_n.ne[1]) {
                throw std::invalid_argument("DFlash PP relay: contiguous window out of range");
            }
            const std::size_t src_off = static_cast<std::size_t>(window->contiguous_begin) *
                                        static_cast<std::size_t>(H) * sizeof(std::uint16_t);
            copy_bytes_async(dst_span, src_h_n.const_memory_span().subspan(src_off, plane_bytes),
                             exec);
        } else {
            if (!window->keep_indices.data || window->keep_indices.ne[0] != T_eff) {
                throw std::invalid_argument("DFlash PP relay: missing keep_indices for gather");
            }
            Tensor src_3d = src_h_n.view({H, 1, src_h_n.ne[1]});
            Tensor dst_3d(dst_span, DType::BF16, {H, 1, T_eff});
            ops::gather_batch_rows(src_3d, window->keep_indices, dst_3d, exec);
        }
        return;
    }

    if (src_h_n.ne[1] < T_eff) {
        throw std::invalid_argument("DFlash PP relay: source columns fewer than relay buffer");
    }
    copy_bytes_async(dst_span, src_h_n.const_memory_span().subspan(0U, plane_bytes), exec);
}

void materialize_dflash_relay_features(const DFlashPpRelayPlan& plan, const Tensor& relay_buf,
                                       Tensor& dst_features, const ExecutionView& exec) {
    if (!plan.active || !relay_buf.data || !dst_features.data) { return; }
    if (!plan.is_last_stage) {
        throw std::invalid_argument("DFlash PP relay: materialize is only valid on last PP stage");
    }
    if (relay_buf.dtype != DType::BF16 || dst_features.dtype != DType::BF16 ||
        !relay_buf.is_contiguous() || !dst_features.is_contiguous()) {
        throw std::invalid_argument("DFlash PP relay: materialize requires contiguous BF16 tensors");
    }
    const std::int32_t H     = relay_buf.ne[0];
    const std::int32_t T_eff = relay_buf.ne[1];
    const std::int32_t K     = relay_buf.ne[2];
    if (K != static_cast<std::int32_t>(plan.total_targets) ||
        static_cast<std::size_t>(K) != plan.relay_plane_to_target_idx.size() ||
        dst_features.ne[0] != K * H || dst_features.ne[1] != T_eff) {
        throw std::invalid_argument("DFlash PP relay: materialize shape mismatch");
    }
    if (K == 0 || T_eff == 0) { return; }

    if (plan.relay_is_identity) {
        if (T_eff == 1) {
            copy_bytes_async(dst_features.memory_span(),
                             relay_buf.const_memory_span().subspan(0U, dst_features.bytes()), exec);
        } else {
            ops::concat_outer_to_inner(relay_buf, dst_features, exec);
        }
        return;
    }

    const std::size_t row_bytes   = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
    const std::size_t plane_bytes = row_bytes * static_cast<std::size_t>(T_eff);
    const std::size_t dst_pitch   = static_cast<std::size_t>(K) * row_bytes;
    for (std::int32_t p = 0; p < K; ++p) {
        const std::uint32_t target_idx = plan.relay_plane_to_target_idx[static_cast<std::size_t>(p)];
        const std::size_t dst_off      = static_cast<std::size_t>(target_idx) * row_bytes;
        copy_rows_async(dst_features.memory_span().subspan(dst_off, dst_features.bytes() - dst_off),
                        dst_pitch,
                        relay_buf.const_memory_span().subspan(static_cast<std::size_t>(p) * plane_bytes,
                                                              plane_bytes),
                        row_bytes, row_bytes, static_cast<std::size_t>(T_eff), exec);
    }
}

} // namespace ninfer::models::common::dflash
