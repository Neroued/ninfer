#include "models/qwen4/execution/dflash.h"

#include "core/layout.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_pack_tail.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::qwen4::execution {
namespace {
template <class Arena>
auto branch_buffers(Arena& arena, int h, int group, int width, int batch) {
    return std::array{arena.alloc(DType::BF16, {h, width, batch}),
                      arena.alloc(DType::BF16, {h / group, 2, width, batch})};
}

template <class Arena>
auto attention_buffers(Arena& arena, ops::AttentionHeadGeometry g, int w, int b) {
    return std::array{arena.alloc(DType::BF16, {g.head_dim, g.query_heads, w, b}),
                      arena.alloc(DType::BF16, {g.head_dim, g.kv_heads, w, b}),
                      arena.alloc(DType::BF16, {g.head_dim, g.kv_heads, w, b}),
                      arena.alloc(DType::BF16, {g.head_dim, g.query_heads, w, b})};
}

template <class Arena>
auto finish_buffers(Arena& arena, int h, int rank, int k, int steps, int batch) {
    return std::array{arena.alloc(DType::BF16, {h, steps * batch}),
                      arena.alloc(DType::FP32, {k, steps * batch}),
                      arena.alloc(DType::BF16, {rank, steps, batch})};
}

std::size_t attention_workspace(bool causal, ops::AttentionHeadGeometry geometry,
                                std::uint32_t window, ops::ContextBucketRange buckets, int batch,
                                int width) {
    const auto query = causal ? ops::causal_sliding_window_attention_workspace_capacity_bytes
                              : ops::sliding_window_attention_workspace_capacity_bytes;
    return query(geometry, window, buckets, batch, width, width);
}

std::size_t linear_workspace(const ops::LinearProfile& p, int lo, int hi) {
    return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, lo, hi);
}

void scratch(WorkspaceLayoutBuilder& arena, std::size_t bytes) {
    auto scope = arena.scope();
    if (bytes) (void)arena.alloc_bytes(bytes);
}

void prepare_branch(const Tensor& residual, const Tensor& norm, float epsilon,
                    const DynamicConvParameters& conv, Tensor& prepared, Tensor& delta,
                    MemoryArena& arena, CudaExecutionView cuda) {
    auto scope       = arena.scope();
    const auto width = residual.ne[1], batch = residual.ne[2];
    const auto bytes = ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
        residual.ne[0], width, width, batch, batch);
    MemoryArena scratch(bytes ? arena.alloc_bytes(bytes) : MemorySpan{nullptr, 0, cuda.device()});
    ops::rmsnorm_dynamic_grouped_conv_prepare(
        residual, norm, epsilon, conv.base, conv.projection.weight, prepared, delta, scratch, cuda);
}

void finish_branch(const Tensor& input, const Weight& projection, const DynamicConvParameters& conv,
                   const Tensor& delta, Tensor& residual, MemoryArena& arena,
                   CudaExecutionView cuda) {
    auto scope       = arena.scope();
    const auto width = residual.ne[1], batch = residual.ne[2];
    const auto bytes = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        residual.ne[0], input.ne[0], width, width, batch, batch);
    MemoryArena scratch(bytes ? arena.alloc_bytes(bytes) : MemorySpan{nullptr, 0, cuda.device()});
    ops::linear_dynamic_grouped_conv_add(input, projection, conv.base, delta, residual, scratch,
                                         cuda);
}

Tensor normalized_context(const Parameters& p, MemoryArena& arena, const Tensor& features,
                          int columns, CudaExecutionView cuda) {
    const auto& w   = *p.draft;
    const auto h    = w.feature_projection.weight.n;
    auto normalized = arena.alloc(DType::BF16, {h, columns});
    auto scope      = arena.scope();
    auto projected  = arena.alloc(DType::BF16, {h, columns});
    ops::linear(features.view({features.ne[0], columns}), w.feature_projection.weight, projected,
                w.feature_projection.policy, arena, cuda);
    ops::rmsnorm(projected, w.context_norm, p.profile->config.draft->rms_norm_eps, false,
                 normalized, cuda);
    return normalized;
}

auto context_layers(const Parameters& p, const StateViews& states, const Tensor& offsets) {
    std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeLayers> layers;
    if (p.draft->layers.size() != layers.size())
        throw std::invalid_argument("DFlash2 layer count differs from context materialization");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = p.draft->layers[i];
        layers[i]         = {layer.context_key, layer.context_value, layer.key_norm,
                             states.draft_layer(i, offsets)};
    }
    return layers;
}
} // namespace

ops::OpGraphProfile DraftReadout::profile(ops::ContextBucket bucket) const {
    const auto describe = causal ? ops::causal_sliding_window_attention_graph_profile
                                 : ops::sliding_window_attention_graph_profile;
    return describe(geometry, context.capacity, bucket, query.ne[3], query.ne[2]);
}

void DraftReadout::execute(ops::ContextBucket bucket, CudaExecutionView cuda) const {
    MemoryArena arena(scratch);
    auto out = output;
    const auto attention =
        causal ? ops::causal_sliding_window_attention : ops::sliding_window_attention;
    attention(query, key, value, positions, valid_columns, geometry, context.capacity,
              1.0f / std::sqrt(float(geometry.head_dim)), context, bucket, arena, out, cuda);
}

DFlashRun::DFlashRun(const Parameters& p, DraftExecution e, DraftInputs in, DraftOutputs out,
                     CudaExecutionView cuda)
    : parameters_(p), execution_(e), inputs_(in), outputs_(out), cuda_(cuda),
      scope_(e.workspace.scope()),
      residual_(e.workspace.alloc(
          DType::BF16, {dimension(p.profile->config.text.hidden), out.ids.ne[0], out.ids.ne[1]})) {}

void DFlashRun::stem() {
    const auto& c = *parameters_.profile->config.draft;
    ops::prepare_masked_block(inputs_.anchors, inputs_.frontiers, inputs_.valid_columns,
                              dimension(c.mask_token_id), outputs_.ids, outputs_.positions, cuda_);
    auto flat = residual_.view({residual_.ne[0], residual_.ne[1] * residual_.ne[2]});
    ops::embedding(outputs_.ids.view({dimension(outputs_.ids.numel())}),
                   parameters_.draft->embedding, flat, cuda_);
}

void DFlashRun::attention(std::uint32_t layer, const DraftSubmit& submit) {
    const auto& p = parameters_.draft->layers.at(layer);
    const auto& c = *parameters_.profile->config.draft;
    const auto g  = parameters_.profile->draft->attention;
    const int h = residual_.ne[0], w = residual_.ne[1], b = residual_.ne[2];
    auto& arena            = execution_.workspace;
    auto scope             = arena.scope();
    auto [prepared, delta] = branch_buffers(arena, h, c.dflash2->conv_group_size, w, b);
    const auto buffers     = attention_buffers(arena, g, w, b);
    auto [q, k, v, out]    = buffers;
    const auto& conv       = p.attention_conv;
    prepare_branch(residual_, p.input_norm, c.rms_norm_eps, conv, prepared, delta, arena, cuda_);
    const std::array outputs{q.view({g.head_dim * g.query_heads, w * b}),
                             k.view({g.head_dim * g.kv_heads, w * b}),
                             v.view({g.head_dim * g.kv_heads, w * b})};
    ops::linear_split(prepared.view({h, w * b}), p.query_key_value.weight, outputs, cuda_);
    ops::rmsnorm_rope(outputs_.positions, p.query_norm, p.key_norm, c.rms_norm_eps, c.rope_theta, q,
                      k, cuda_);
    {
        auto readout_scope = arena.scope();
        const auto call    = readout(layer, buffers);
        if (submit)
            submit(call);
        else
            call.execute(inputs_.bucket, cuda_);
    }
    finish_branch(out.view({g.head_dim * g.query_heads, w, b}), p.output.weight, conv, delta,
                  residual_, arena, cuda_);
}

DraftReadout DFlashRun::readout(std::uint32_t layer, const std::array<Tensor, 4>& buffers) const {
    const auto& c    = *parameters_.profile->config.draft;
    const auto g     = parameters_.profile->draft->attention;
    const auto bytes = attention_workspace(c.is_causal, g, c.sliding_window.value(), inputs_.bucket,
                                           residual_.ne[2], residual_.ne[1]);
    const auto& [q, k, v, out] = buffers;
    return {q,
            k,
            v,
            outputs_.positions,
            inputs_.valid_columns,
            out,
            execution_.states.draft_layer(layer, inputs_.state_offsets),
            g,
            bytes ? execution_.workspace.alloc_bytes(bytes)
                  : MemorySpan{nullptr, 0, cuda_.device()},
            c.is_causal};
}

DraftReadout DFlashRun::bind_attention(std::uint32_t layer) const {
    auto& arena       = execution_.workspace;
    auto scope        = arena.scope();
    const auto& draft = *parameters_.profile->config.draft;
    const auto width = residual_.ne[1], batch = residual_.ne[2];
    (void)branch_buffers(arena, residual_.ne[0], draft.dflash2->conv_group_size, width, batch);
    return readout(layer,
                   attention_buffers(arena, parameters_.profile->draft->attention, width, batch));
}

void DFlashRun::mlp(std::uint32_t layer) {
    const auto& p = parameters_.draft->layers.at(layer);
    const auto& c = *parameters_.profile->config.draft;
    const int h = residual_.ne[0], w = residual_.ne[1], b = residual_.ne[2];
    auto& arena            = execution_.workspace;
    auto scope             = arena.scope();
    auto [prepared, delta] = branch_buffers(arena, h, c.dflash2->conv_group_size, w, b);
    auto intermediate      = arena.alloc(DType::BF16, {p.down.weight.k, w, b});
    const auto& conv       = p.mlp_conv;
    prepare_branch(residual_, p.post_attention_norm, c.rms_norm_eps, conv, prepared, delta, arena,
                   cuda_);
    auto flat = intermediate.view({intermediate.ne[0], w * b});
    ops::linear_swiglu(prepared.view({h, w * b}), p.gate_up.weight, flat, p.gate_up.policy, arena,
                       cuda_);
    finish_branch(intermediate, p.down.weight, conv, delta, residual_, arena, cuda_);
}

void DFlashRun::finish() {
    const auto& p       = *parameters_.draft;
    const auto& profile = *parameters_.profile;
    const auto& c       = *profile.config.draft;
    const int steps = outputs_.drafts.ne[0], batch = outputs_.drafts.ne[1];
    auto& arena = execution_.workspace;
    auto scope  = arena.scope();
    const int k = dimension(c.dflash2->selector_top_k);
    auto [hidden, scores, projected] =
        finish_buffers(arena, residual_.ne[0], p.selector.weight.n, k, steps, batch);
    ops::rmsnorm_pack_tail(residual_, p.final_norm, c.rms_norm_eps, hidden, cuda_);
    auto ids = outputs_.candidate_ids.view({k, steps * batch});
    ops::linear_topk(hidden, p.head.weight, dimension(profile.public_tokens), ids, scores, arena,
                     cuda_);
    auto flat = projected.view({projected.ne[0], steps * batch});
    ops::linear(hidden, p.selector.weight, flat, p.selector.policy, arena, cuda_);
    ops::candidate_selector_path(outputs_.candidate_ids, scores.view({k, steps, batch}), projected,
                                 inputs_.anchors, p.predecessor_codebook, p.successor_codebook,
                                 profile.public_tokens, inputs_.frontiers, inputs_.sampling,
                                 outputs_.drafts, outputs_.proposal_q, outputs_.confidences,
                                 inputs_.live_rows, arena, cuda_);
}

void draft_append_context(const Parameters& p, DraftExecution e, const Tensor& features,
                          const Tensor& positions, const Tensor& counts, const Tensor& offsets,
                          ops::ContextKVMaterializeExecutionEnvelope envelope,
                          CudaExecutionView cuda) {
    auto scope      = e.workspace.scope();
    const int width = features.ne[1], batch = features.ne[2];
    const auto norm = normalized_context(p, e.workspace, features, width * batch, cuda);
    ops::context_kv_materialize(norm.view({norm.ne[0], width, batch}), positions, counts,
                                context_layers(p, e.states, offsets), p.profile->draft->context,
                                envelope, e.workspace, cuda);
}

void draft_append_context(const Parameters& p, DraftExecution e, const Tensor& features,
                          const Tensor& positions, const ops::RaggedSequenceView& ragged,
                          const Tensor& offsets, CudaExecutionView cuda) {
    auto scope      = e.workspace.scope();
    const auto norm = normalized_context(p, e.workspace, features, ragged.total_tokens(), cuda);
    ops::context_kv_materialize(norm, ragged, positions, context_layers(p, e.states, offsets),
                                p.profile->draft->context, e.workspace, cuda);
}

std::size_t draft_workspace_capacity(const ModelProfile& p, int width, int max_batch,
                                     std::uint32_t max_context) {
    WorkspaceLayoutBuilder arena;
    const auto& c      = *p.config.draft;
    const int h        = dimension(p.config.text.hidden);
    const auto buckets = ops::ContextBucketRange::through(max_context);
    const auto g       = p.draft->attention;
    const auto group   = dimension(c.dflash2->conv_group_size);
    for (int b = 1; b <= max_batch; ++b) {
        auto round = arena.scope();
        (void)arena.alloc(DType::BF16, {h, width, b});
        const auto prepare = ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
            h, width, width, b, b);
        for (const auto& layer : p.draft->layers) {
            {
                auto scope = arena.scope();
                (void)branch_buffers(arena, h, group, width, b);
                (void)attention_buffers(arena, g, width, b);
                scratch(arena, prepare);
                const std::array rows{g.query_heads * g.head_dim, g.kv_heads * g.head_dim,
                                      g.kv_heads * g.head_dim};
                auto qkv   = layer.query_key_value;
                qkv.policy = ops::LinearPolicy::A16Only;
                scratch(arena, ops::linear_split_workspace_capacity_bytes({qkv, {}}, rows,
                                                                          width * b, width * b));
                scratch(arena, attention_workspace(c.is_causal, g, c.sliding_window.value(),
                                                   buckets, b, width));
                scratch(arena, ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                   h, layer.output.k, width, width, b, b));
            }
            {
                auto scope = arena.scope();
                (void)branch_buffers(arena, h, group, width, b);
                (void)arena.alloc(DType::BF16, {layer.down.k, width, b});
                scratch(arena, prepare);
                const auto& gate = layer.gate_up;
                scratch(arena, ops::linear_swiglu_workspace_capacity_bytes(
                                   gate.qtype, gate.n, gate.k, gate.policy, width * b, width * b));
                scratch(arena, ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                   h, layer.down.k, width, width, b, b));
            }
        }
        for (int steps = 1; steps < width; ++steps) {
            auto scope = arena.scope();
            (void)finish_buffers(arena, h, p.draft->selector.n, c.dflash2->selector_top_k, steps,
                                 b);
            const auto& head  = p.draft->head;
            const int columns = steps * b;
            scratch(arena, ops::linear_topk_workspace_capacity_bytes(head.qtype, head.n, head.k,
                                                                     columns, columns));
            scratch(arena, linear_workspace(p.draft->selector, columns, columns));
            scratch(arena, ops::candidate_selector_path_workspace_capacity_bytes(
                               ops::CandidateSelectorInput::Candidates, steps, steps, b, b));
        }
    }
    return arena.peak_bytes();
}

std::size_t draft_context_workspace_capacity(const ModelProfile& p, const ExecutionShape& s) {
    WorkspaceLayoutBuilder arena;
    const auto& draft   = *p.draft;
    const auto allocate = [&](int columns) {
        (void)arena.alloc(DType::BF16, {draft.context.hidden_size, columns});
        auto scope = arena.scope();
        (void)arena.alloc(DType::BF16, {draft.context.hidden_size, columns});
        scratch(arena, linear_workspace(draft.feature_projection, 1, columns));
    };
    for (int b = 1; b <= dimension(s.max_concurrency); ++b) {
        auto scope = arena.scope();
        const int width =
            b == 1 ? std::max(std::min(s.prefill_chunk, draft.context.capacity), s.draft_tokens + 1)
                   : s.draft_tokens + 1;
        allocate(width * b);
        scratch(arena,
                ops::context_kv_materialize_workspace_capacity_bytes(draft.context, b, 1, width));
    }
    {
        auto scope         = arena.scope();
        const auto columns = dimension(std::min<std::uint64_t>(
            s.prefill_chunk, std::uint64_t(s.max_concurrency) * draft.context.capacity));
        if (s.prefill_chunk > draft.context.capacity) {
            (void)arena.alloc(DType::BF16, {draft.feature_projection.k, columns});
            (void)arena.alloc(DType::I32, {columns});
        }
        allocate(columns);
        scratch(arena,
                ops::context_kv_materialize_workspace_capacity_bytes(
                    draft.context, 1, columns, 1, std::min(columns, dimension(s.max_concurrency))));
    }
    return arena.peak_bytes();
}
} // namespace ninfer::models::qwen4::execution
