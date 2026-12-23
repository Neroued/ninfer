#include "common/qwen/vision/encoder.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::vision {
namespace {

ops::ActivationPolicy resolve_policy(const artifact::Reader& reader, std::string_view param,
                                     QType qtype) {
    for (const auto& [key, use] : reader.directory().uses) {
        if (key.first == param && use.activation_policy.has_value()) {
            switch (*use.activation_policy) {
            case artifact::ActivationPolicy::A16Only: return ops::ActivationPolicy::A16Only;
            case artifact::ActivationPolicy::AllowA8: return ops::ActivationPolicy::AllowA8;
            case artifact::ActivationPolicy::AllowA4: return ops::ActivationPolicy::AllowA4;
            }
        }
    }
    return qtype == QType::BF16 ? ops::ActivationPolicy::A16Only : ops::ActivationPolicy::A16Only;
}

std::string layer_prefix(std::uint32_t l) {
    return "vision/layers/" + std::to_string(l) + "/";
}

} // namespace

void register_vision_weight_specs(const artifact::Reader& reader, const VisionConfig& cfg,
                                  std::vector<model::WeightParamSpec>& out_specs,
                                  artifact::CompositeBindingMap& out_composites) {
    const auto H  = static_cast<std::uint64_t>(cfg.hidden_size);
    const auto I  = static_cast<std::uint64_t>(cfg.intermediate_size);
    const auto PW = cfg.patch_width();
    const auto MW = cfg.merger_width();
    const auto OH = static_cast<std::uint64_t>(cfg.output_hidden_size);
    const auto NPE = static_cast<std::uint64_t>(cfg.num_position_embeddings);

    auto add = [&](std::string name, std::vector<std::uint64_t> shape,
                   WeightUsage usage = WeightUsage::DirectTensor) {
        model::WeightParamSpec spec{};
        spec.param_id     = static_cast<std::uint32_t>(out_specs.size());
        spec.name         = std::move(name);
        spec.global_shape = std::move(shape);
        spec.rule = model::ShardingRule{.kind = model::ShardingKind::StageOwned, .inner_kind = model::ShardingKind::Replicated, .stage_role = model::StageRole::Vision};
        spec.usage = usage;
        out_specs.push_back(std::move(spec));
    };

    add("vision/patch_embedding", {H, PW}, WeightUsage::LinearMatrix);
    add("vision/patch_embedding_bias", {H});
    add("vision/position_embedding", {NPE, H});

    for (std::uint32_t l = 0; l < cfg.depth; ++l) {
        const std::string p = layer_prefix(l);
        add(p + "norm1_weight", {H});
        add(p + "norm1_bias", {H});
        add(p + "norm2_weight", {H});
        add(p + "norm2_bias", {H});

        const std::string qkv_name      = p + "attention/qkv";
        const std::string qkv_bias_name = p + "attention/qkv_bias";
        const std::string q_s = p + "attention/query", k_s = p + "attention/key",
                          v_s = p + "attention/value";
        const std::string qb_s = p + "attention/query_bias", kb_s = p + "attention/key_bias",
                          vb_s = p + "attention/value_bias";
        const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
        const std::array<std::string_view, 3> qkvb_parts{qb_s, kb_s, vb_s};
        out_composites.emplace(qkv_name, artifact::concat_bindings(reader, qkv_parts));
        out_composites.emplace(qkv_bias_name, artifact::concat_bindings(reader, qkvb_parts));
        add(qkv_name, {3 * H, H}, WeightUsage::LinearMatrix);
        add(qkv_bias_name, {3 * H});

        add(p + "attention/output", {H, H}, WeightUsage::LinearMatrix);
        add(p + "attention/output_bias", {H});
        add(p + "mlp/fc1", {I, H}, WeightUsage::LinearMatrix);
        add(p + "mlp/fc1_bias", {I});
        add(p + "mlp/fc2", {H, I}, WeightUsage::LinearMatrix);
        add(p + "mlp/fc2_bias", {H});
    }

    add("vision/merger/norm_weight", {H});
    add("vision/merger/norm_bias", {H});
    add("vision/merger/fc1", {MW, MW}, WeightUsage::LinearMatrix);
    add("vision/merger/fc1_bias", {MW});
    add("vision/merger/fc2", {OH, MW}, WeightUsage::LinearMatrix);
    add("vision/merger/fc2_bias", {OH});
}

VisionWeights bind_vision_weights(const artifact::Reader& reader,
                                  const common::ParallelWeightLoader& loader,
                                  const VisionConfig& cfg) {
    VisionWeights w{};
    w.patch_embedding      = loader.bind_weight("vision/patch_embedding");
    w.patch_embedding_bias = loader.bind_tensor("vision/patch_embedding_bias");
    w.position_embedding   = loader.bind_tensor("vision/position_embedding")
                               .reshape({static_cast<std::int32_t>(cfg.hidden_size),
                                         static_cast<std::int32_t>(cfg.num_position_embeddings)});
    w.patch_policy = resolve_policy(reader, "vision/patch_embedding", w.patch_embedding.qtype);

    w.layers.resize(cfg.depth);
    for (std::uint32_t l = 0; l < cfg.depth; ++l) {
        const std::string p = layer_prefix(l);
        auto& blk           = w.layers[l];
        blk.norm1_weight    = loader.bind_tensor(p + "norm1_weight");
        blk.norm1_bias      = loader.bind_tensor(p + "norm1_bias");
        blk.norm2_weight    = loader.bind_tensor(p + "norm2_weight");
        blk.norm2_bias      = loader.bind_tensor(p + "norm2_bias");
        blk.qkv             = loader.bind_weight(p + "attention/qkv");
        blk.qkv_bias        = loader.bind_tensor(p + "attention/qkv_bias");
        blk.output          = loader.bind_weight(p + "attention/output");
        blk.output_bias     = loader.bind_tensor(p + "attention/output_bias");
        blk.fc1             = loader.bind_weight(p + "mlp/fc1");
        blk.fc1_bias        = loader.bind_tensor(p + "mlp/fc1_bias");
        blk.fc2             = loader.bind_weight(p + "mlp/fc2");
        blk.fc2_bias        = loader.bind_tensor(p + "mlp/fc2_bias");

        blk.qkv_policy    = resolve_policy(reader, p + "attention/query", blk.qkv.qtype);
        blk.output_policy = resolve_policy(reader, p + "attention/output", blk.output.qtype);
        blk.fc1_policy    = resolve_policy(reader, p + "mlp/fc1", blk.fc1.qtype);
        blk.fc2_policy    = resolve_policy(reader, p + "mlp/fc2", blk.fc2.qtype);
    }

    w.merger_norm_weight = loader.bind_tensor("vision/merger/norm_weight");
    w.merger_norm_bias   = loader.bind_tensor("vision/merger/norm_bias");
    w.merger_fc1         = loader.bind_weight("vision/merger/fc1");
    w.merger_fc1_bias    = loader.bind_tensor("vision/merger/fc1_bias");
    w.merger_fc2         = loader.bind_weight("vision/merger/fc2");
    w.merger_fc2_bias    = loader.bind_tensor("vision/merger/fc2_bias");
    w.merger_fc1_policy  = resolve_policy(reader, "vision/merger/fc1", w.merger_fc1.qtype);
    w.merger_fc2_policy  = resolve_policy(reader, "vision/merger/fc2", w.merger_fc2.qtype);
    return w;
}

QwenVisionEncoder::QwenVisionEncoder(VisionConfig config, VisionWeights weights)
    : config_(config), weights_(std::move(weights)) {}

std::size_t QwenVisionEncoder::workspace_bytes(std::uint32_t max_features) const {
    if (max_features == 0) { return 0; }
    const std::int32_t m2      = static_cast<std::int32_t>(config_.spatial_merge_size * config_.spatial_merge_size);
    const std::int32_t tokens  = static_cast<std::int32_t>(max_features);
    const std::int32_t patches = tokens * m2;
    const std::int32_t H       = static_cast<std::int32_t>(config_.hidden_size);
    const std::int32_t I       = static_cast<std::int32_t>(config_.intermediate_size);
    const std::int32_t PW      = static_cast<std::int32_t>(config_.patch_width());
    const std::int32_t MW      = static_cast<std::int32_t>(config_.merger_width());

    auto lin_cap = [](const Weight& w, ops::ActivationPolicy pol, std::int32_t min_t,
                      std::int32_t max_t) {
        return ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, pol, min_t, max_t);
    };

    SizingArena sizing;
    (void)sizing.alloc_tensor(DType::BF16, {H, patches});       // x
    (void)sizing.alloc_tensor(DType::I32, {patches, 2});        // position_ids
    (void)sizing.alloc_tensor(DType::I32, {tokens + 1});        // cu_seqlens
    {
        auto stem = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {PW, patches});  // patch_bf16
        (void)sizing.alloc_tensor(DType::I32, {4, patches});    // pos_indices
        (void)sizing.alloc_tensor(DType::FP32, {4, patches});   // pos_weights
        (void)sizing.alloc_bytes(std::max<std::size_t>(
            256, lin_cap(weights_.patch_embedding, weights_.patch_policy, m2, patches)));
    }

    const ops::AttentionHeadGeometry geom{
        static_cast<std::int32_t>(config_.head_dim()),
        static_cast<std::int32_t>(config_.num_heads),
        static_cast<std::int32_t>(config_.num_heads),
    };
    const std::size_t attn_ws =
        ops::packed_attention_workspace_capacity_bytes(geom, m2, patches, 1, tokens, false);

    struct LinearShapeKey {
        QType qtype;
        QuantLayout layout;
        std::int32_t n;
        std::int32_t k;
        ops::ActivationPolicy pol;
        bool is_qkv;
        bool operator==(const LinearShapeKey&) const noexcept = default;
    };
    std::vector<LinearShapeKey> seen_keys;
    auto should_eval = [&](const Weight& w, ops::ActivationPolicy pol, bool is_qkv) {
        const LinearShapeKey key{w.qtype, w.layout, w.n, w.k, pol, is_qkv};
        if (std::ranges::find(seen_keys, key) != seen_keys.end()) { return false; }
        seen_keys.push_back(key);
        return true;
    };

    std::size_t max_qkv_ws = 0, max_out_ws = 0, max_fc1_ws = 0, max_fc2_ws = 0;
    const std::array<std::int32_t, 3> qkv_segs{H, H, H};
    for (const auto& blk : weights_.layers) {
        if (should_eval(blk.qkv, blk.qkv_policy, true)) {
            max_qkv_ws = std::max(
                max_qkv_ws,
                ops::linear_split_workspace_capacity_bytes(blk.qkv.qtype, blk.qkv.layout, qkv_segs,
                                                           blk.qkv.k, blk.qkv_policy, m2, patches, true));
        }
        if (should_eval(blk.output, blk.output_policy, false)) {
            max_out_ws = std::max(max_out_ws, lin_cap(blk.output, blk.output_policy, m2, patches));
        }
        if (should_eval(blk.fc1, blk.fc1_policy, false)) {
            max_fc1_ws = std::max(max_fc1_ws, lin_cap(blk.fc1, blk.fc1_policy, m2, patches));
        }
        if (should_eval(blk.fc2, blk.fc2_policy, false)) {
            max_fc2_ws = std::max(max_fc2_ws, lin_cap(blk.fc2, blk.fc2_policy, m2, patches));
        }
    }
    {
        auto attn_scope = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, patches});     // attended
        {
            auto qkv_scope = sizing.scope();
            (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // q
            (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // k
            (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // v
            (void)sizing.alloc_tensor(DType::BF16, {H, patches});     // h
            (void)sizing.alloc_bytes(std::max<std::size_t>(256, max_qkv_ws));
        }
        (void)sizing.alloc_bytes(std::max<std::size_t>(256, attn_ws));
        (void)sizing.alloc_tensor(DType::BF16, {H, patches});     // projected
        (void)sizing.alloc_bytes(std::max<std::size_t>(256, max_out_ws));
    }
    {
        auto mlp_scope = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {I, patches});     // up
        (void)sizing.alloc_tensor(DType::BF16, {H, patches});     // h / down
        (void)sizing.alloc_bytes(std::max<std::size_t>(256, std::max(max_fc1_ws, max_fc2_ws)));
    }
    {
        auto merger_scope = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, patches});     // normalized
        (void)sizing.alloc_tensor(DType::BF16, {MW, tokens});     // merger_hidden
        (void)sizing.alloc_bytes(std::max<std::size_t>(
            256, std::max(lin_cap(weights_.merger_fc1, weights_.merger_fc1_policy, 1, tokens),
                          lin_cap(weights_.merger_fc2, weights_.merger_fc2_policy, 1, tokens))));
    }
    return sizing.peak_bytes(256);
}

namespace {
std::size_t align_up_sz(std::size_t n, std::size_t a) noexcept { return (n + a - 1U) & ~(a - 1U); }
} // namespace

VisionStagingRing::VisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes)
    : slot_bytes_(slot_bytes) {
    if (slot_bytes == 0) { throw std::invalid_argument("Vision staging requires nonempty slots"); }
    for (std::size_t i = 0; i < kSlots; ++i) {
        slots_[i] = PinnedHostBuffer(slot_bytes);
        events_[i] = CompletionEvent(ctx);
    }
}

std::pair<std::size_t, MemorySpan> VisionStagingRing::acquire_slot() {
    const auto idx = next_slot_;
    next_slot_ ^= 1U;
    if (in_use_[idx]) {
        events_[idx].synchronize();
        in_use_[idx] = false;
    }
    return {idx, slots_[idx].span()};
}

void VisionStagingRing::mark_slot_recorded(std::size_t idx, const ExecutionView& exec) {
    events_[idx].record(exec);
    in_use_[idx] = true;
}

void VisionStagingRing::upload_bytes(MemorySpan dst_dev, const void* src, std::size_t bytes,
                                     const ExecutionView& exec) {
    const auto* data = static_cast<const std::byte*>(src);
    for (std::size_t offset = 0; offset < bytes;) {
        const auto [idx, slot] = acquire_slot();
        const auto n = std::min(slot_bytes_, bytes - offset);
        std::memcpy(slot.data, data + offset, n);
        copy_bytes_async(dst_dev.subspan(offset, n), slot.subspan(0, n), exec);
        mark_slot_recorded(idx, exec);
        offset += n;
    }
}

void VisionStagingRing::upload_spans(MemorySpan dst_dev, std::span<const ConstMemorySpan> spans,
                                     const ExecutionView& exec) {
    std::size_t offset = 0;
    for (const auto& span : spans) {
        upload_bytes(dst_dev.subspan(offset, span.bytes), span.data, span.bytes, exec);
        offset += span.bytes;
    }
}

std::size_t QwenVisionEncoder::staging_bytes(std::uint32_t max_patches,
                                             std::uint32_t max_segments) const noexcept {
    if (max_patches == 0U) { return 256U; }
    const std::size_t p  = static_cast<std::size_t>(max_patches);
    const std::size_t ns = static_cast<std::size_t>(std::max<std::uint32_t>(1U, max_segments));
    const std::size_t pw = static_cast<std::size_t>(config_.patch_width());
    std::size_t cur      = 0U;
    cur                  = align_up_sz(cur, 64U) + p * 2U * sizeof(std::int32_t);      // position_ids
    cur                  = align_up_sz(cur, 64U) + (ns + 1U) * sizeof(std::int32_t); // cu_seqlens
    cur                  = align_up_sz(cur, 64U) + p * pw * sizeof(std::uint16_t);   // patch_bf16
    cur                  = align_up_sz(cur, 64U) + p * 4U * sizeof(std::int32_t);    // pos_indices
    cur                  = align_up_sz(cur, 64U) + p * 4U * sizeof(float);           // pos_weights
    return align_up_sz(cur, 256U);
}

void QwenVisionEncoder::encode(const VisionEncoderBatch& batch, Tensor& output,
                               WorkspaceArena& workspace, VisionStagingRing& ring,
                               const ExecutionView& exec) const {
    if (batch.features == 0 || batch.patches == 0 || batch.cu_seqlens.size() < 2) {
        throw std::invalid_argument("QwenVisionEncoder::encode: empty batch");
    }
    const std::int32_t patches = static_cast<std::int32_t>(batch.patches);
    const std::int32_t tokens  = static_cast<std::int32_t>(batch.features);
    const std::int32_t H       = static_cast<std::int32_t>(config_.hidden_size);
    const std::int32_t I       = static_cast<std::int32_t>(config_.intermediate_size);
    const std::int32_t PW      = static_cast<std::int32_t>(config_.patch_width());
    const std::int32_t MW      = static_cast<std::int32_t>(config_.merger_width());
    const std::int32_t n_heads = static_cast<std::int32_t>(config_.num_heads);
    const std::int32_t d_head  = static_cast<std::int32_t>(config_.head_dim());
    const std::int32_t n_segs  = static_cast<std::int32_t>(batch.cu_seqlens.size()) - 1;

    if (output.dtype != DType::BF16 || output.ne[0] != static_cast<std::int32_t>(config_.output_hidden_size) ||
        output.ne[1] != tokens || !output.is_contiguous()) {
        throw std::invalid_argument("QwenVisionEncoder::encode: output must be contiguous BF16 [out_H, features]");
    }
    const std::size_t req_staging =
        staging_bytes(batch.patches, static_cast<std::uint32_t>(n_segs));
    const auto patch_bytes = static_cast<std::size_t>(patches) * PW * sizeof(std::uint16_t);
    std::size_t total_bytes = 0;
    for (const auto& sp : batch.patch_spans) { total_bytes += sp.bytes; }
    if (total_bytes != patch_bytes) {
        throw std::invalid_argument("Vision patch byte count mismatch");
    }

    const std::int32_t seg_len0 = batch.cu_seqlens[1] - batch.cu_seqlens[0];
    bool equal_segments         = true;
    for (std::size_t i = 2; i < batch.cu_seqlens.size(); ++i) {
        if (batch.cu_seqlens[i] - batch.cu_seqlens[i - 1] != seg_len0) {
            equal_segments = false;
            break;
        }
    }

    auto outer_scope = workspace.scope();
    Tensor x            = workspace.alloc_tensor(DType::BF16, {H, patches});
    Tensor position_ids = workspace.alloc_tensor(DType::I32, {patches, 2});
    Tensor cu_seqlens   = workspace.alloc_tensor(DType::I32, {n_segs + 1});

    // 1. Patch embedding + bias + 2D bilinear position embedding
    {
        auto stem_scope     = workspace.scope();
        Tensor patch_bf16   = workspace.alloc_tensor(DType::BF16, {PW, patches});
        Tensor pos_indices  = workspace.alloc_tensor(DType::I32, {4, patches});
        Tensor pos_weights  = workspace.alloc_tensor(DType::FP32, {4, patches});
        if (req_staging <= ring.slot_bytes()) {
            auto [idx, slot] = ring.acquire_slot();
            std::size_t cur = 0;
            auto pack = [&](std::size_t bytes) {
                const auto off = align_up_sz(cur, 64U);
                cur = off + bytes;
                return slot.subspan(off, bytes);
            };
            auto stage = [&](const void* src, std::size_t bytes) {
                auto span = pack(bytes);
                std::memcpy(span.data, src, bytes);
                return span;
            };
            const auto pos = stage(batch.positions.data(), position_ids.bytes());
            const auto cu = stage(batch.cu_seqlens.data(), cu_seqlens.bytes());
            const auto patch = pack(patch_bf16.bytes());
            auto* dst = patch.data;
            for (const auto& sp : batch.patch_spans) {
                if (sp.empty()) { continue; }
                std::memcpy(dst, sp.data, sp.bytes);
                dst += sp.bytes;
            }
            const auto indices = stage(batch.position_indices.data(), pos_indices.bytes());
            const auto weights = stage(batch.position_weights.data(), pos_weights.bytes());
            copy_bytes_async(position_ids.memory_span(), pos, exec);
            copy_bytes_async(cu_seqlens.memory_span(), cu, exec);
            copy_bytes_async(patch_bf16.memory_span(), patch, exec);
            copy_bytes_async(pos_indices.memory_span(), indices, exec);
            copy_bytes_async(pos_weights.memory_span(), weights, exec);
            ring.mark_slot_recorded(idx, exec);
        } else {
            ring.upload_bytes(position_ids.memory_span(), batch.positions.data(), position_ids.bytes(), exec);
            ring.upload_bytes(cu_seqlens.memory_span(), batch.cu_seqlens.data(), cu_seqlens.bytes(), exec);
            ring.upload_spans(patch_bf16.memory_span(), batch.patch_spans, exec);
            ring.upload_bytes(pos_indices.memory_span(), batch.position_indices.data(), pos_indices.bytes(), exec);
            ring.upload_bytes(pos_weights.memory_span(), batch.position_weights.data(), pos_weights.bytes(), exec);
        }

        const std::size_t ws_sz = std::max<std::size_t>(
            256, ops::linear_workspace_capacity_bytes(
                     weights_.patch_embedding.qtype, weights_.patch_embedding.layout,
                     weights_.patch_embedding.n, weights_.patch_embedding.k, weights_.patch_policy,
                     patches, patches));
        WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
        ops::linear(patch_bf16, weights_.patch_embedding, x, weights_.patch_policy, lin_ws, exec);
        ops::add_bias(weights_.patch_embedding_bias, x, exec);
        ops::embedding_interpolate_add(weights_.position_embedding, pos_indices, pos_weights, x, exec);
    }

    const ops::AttentionHeadGeometry geom{d_head, n_heads, n_heads};
    const ops::AttentionMathOptions attn_opts{.scale = 1.0F / std::sqrt(static_cast<float>(d_head))};
    const ops::RopeSpec rope_spec{
        .layout             = ops::RopeLayout::SplitHalf,
        .rotary_dim         = d_head,
        .theta              = 10'000.0F,
        .vision_2d_swap_axes = false,
    };

    // 2. 27-layer ViT backbone
    for (std::size_t l = 0; l < weights_.layers.size(); ++l) {
        const auto& blk = weights_.layers[l];
        {
            auto attn_scope = workspace.scope();
            Tensor attended = workspace.alloc_tensor(DType::BF16, {H, patches});
            {
                auto qkv_scope = workspace.scope();
                Tensor q_flat  = workspace.alloc_tensor(DType::BF16, {H, patches});
                Tensor k_flat  = workspace.alloc_tensor(DType::BF16, {H, patches});
                Tensor v_flat  = workspace.alloc_tensor(DType::BF16, {H, patches});
                {
                    auto norm_scope = workspace.scope();
                    Tensor h        = workspace.alloc_tensor(DType::BF16, {H, patches});
                    ops::layer_norm(x, blk.norm1_weight, &blk.norm1_bias, h, exec,
                                    ops::LayerNormOptions{.epsilon = 1.0e-6F});
                    const std::array<std::int32_t, 3> qkv_segs{H, H, H};
                    const std::size_t ws_sz = std::max<std::size_t>(
                        256, ops::linear_split_workspace_capacity_bytes(
                                 blk.qkv.qtype, blk.qkv.layout, qkv_segs, blk.qkv.k,
                                 blk.qkv_policy, patches, patches, true));
                    WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
                    const std::array<ops::SplitOutputSlice, 3> slices{{
                        {q_flat, 0, H},
                        {k_flat, 0, H},
                        {v_flat, 0, H},
                    }};
                    ops::linear_split(h, blk.qkv, slices, blk.qkv_policy, lin_ws, exec,
                                      &blk.qkv_bias);
                }
                Tensor q = q_flat.view({d_head, n_heads, patches});
                Tensor k = k_flat.view({d_head, n_heads, patches});
                Tensor v = v_flat.view({d_head, n_heads, patches});
                ops::rope(position_ids, rope_spec, q, k, exec);

                Tensor attended_heads = attended.view({d_head, n_heads, patches});
                if (equal_segments) {
                    ops::packed_attention(q, k, v, seg_len0, geom, attended_heads, exec, attn_opts,
                                          /*causal=*/false);
                } else {
                    const std::size_t aws = ops::packed_attention_workspace_capacity_bytes(
                        geom, patches, patches, n_segs, n_segs, false);
                    WorkspaceArena attn_ws = workspace.sub_arena(std::max<std::size_t>(256, aws));
                    ops::packed_attention(q, k, v, cu_seqlens, geom, attn_ws, attended_heads, exec,
                                          attn_opts, /*causal=*/false);
                }
            }
            Tensor projected = workspace.alloc_tensor(DType::BF16, {H, patches});
            const std::size_t ows = std::max<std::size_t>(
                256, ops::linear_workspace_capacity_bytes(blk.output.qtype, blk.output.layout,
                                                          blk.output.n, blk.output.k,
                                                          blk.output_policy, patches, patches));
            WorkspaceArena out_ws = workspace.sub_arena(ows);
            ops::linear(attended, blk.output, projected, blk.output_policy, out_ws, exec);
            ops::add_bias(blk.output_bias, projected, exec);
            ops::residual_add(projected, x, exec);
        }
        {
            auto mlp_scope = workspace.scope();
            Tensor up      = workspace.alloc_tensor(DType::BF16, {I, patches});
            Tensor h_down  = workspace.alloc_tensor(DType::BF16, {H, patches});
            ops::layer_norm(x, blk.norm2_weight, &blk.norm2_bias, h_down, exec,
                            ops::LayerNormOptions{.epsilon = 1.0e-6F});
            {
                auto fc1_scope = workspace.scope();
                const std::size_t w1 = std::max<std::size_t>(
                    256, ops::linear_workspace_capacity_bytes(blk.fc1.qtype, blk.fc1.layout,
                                                              blk.fc1.n, blk.fc1.k, blk.fc1_policy,
                                                              patches, patches));
                WorkspaceArena ws1 = workspace.sub_arena(w1);
                ops::linear(h_down, blk.fc1, up, blk.fc1_policy, ws1, exec);
            }
            ops::add_bias(blk.fc1_bias, up, exec);
            ops::gelu(up, up, ops::GeluMode::Tanh, exec);
            {
                auto fc2_scope = workspace.scope();
                const std::size_t w2 = std::max<std::size_t>(
                    256, ops::linear_workspace_capacity_bytes(blk.fc2.qtype, blk.fc2.layout,
                                                              blk.fc2.n, blk.fc2.k, blk.fc2_policy,
                                                              patches, patches));
                WorkspaceArena ws2 = workspace.sub_arena(w2);
                ops::linear(up, blk.fc2, h_down, blk.fc2_policy, ws2, exec);
            }
            ops::add_bias(blk.fc2_bias, h_down, exec);
            ops::residual_add(h_down, x, exec);
        }
    }

    // 3. Spatial Merger: LayerNorm -> reshape [H * merge^2, tokens] -> FC1 + bias + Exact GELU -> FC2 + bias
    {
        auto merger_scope = workspace.scope();
        Tensor normalized = workspace.alloc_tensor(DType::BF16, {H, patches});
        ops::layer_norm(x, weights_.merger_norm_weight, &weights_.merger_norm_bias, normalized,
                        exec, ops::LayerNormOptions{.epsilon = 1.0e-6F});
        Tensor merged        = normalized.reshape({MW, tokens});
        Tensor merger_hidden = workspace.alloc_tensor(DType::BF16, {MW, tokens});
        {
            auto m1_scope = workspace.scope();
            const std::size_t w1 = std::max<std::size_t>(
                256, ops::linear_workspace_capacity_bytes(
                         weights_.merger_fc1.qtype, weights_.merger_fc1.layout,
                         weights_.merger_fc1.n, weights_.merger_fc1.k, weights_.merger_fc1_policy,
                         tokens, tokens));
            WorkspaceArena ws1 = workspace.sub_arena(w1);
            ops::linear(merged, weights_.merger_fc1, merger_hidden, weights_.merger_fc1_policy, ws1,
                        exec);
        }
        ops::add_bias(weights_.merger_fc1_bias, merger_hidden, exec);
        ops::gelu(merger_hidden, merger_hidden, ops::GeluMode::Exact, exec);
        {
            auto m2_scope = workspace.scope();
            const std::size_t w2 = std::max<std::size_t>(
                256, ops::linear_workspace_capacity_bytes(
                         weights_.merger_fc2.qtype, weights_.merger_fc2.layout,
                         weights_.merger_fc2.n, weights_.merger_fc2.k, weights_.merger_fc2_policy,
                         tokens, tokens));
            WorkspaceArena ws2 = workspace.sub_arena(w2);
            ops::linear(merger_hidden, weights_.merger_fc2, output, weights_.merger_fc2_policy, ws2,
                        exec);
        }
        ops::add_bias(weights_.merger_fc2_bias, output, exec);
    }
}

} // namespace ninfer::models::qwen::vision
