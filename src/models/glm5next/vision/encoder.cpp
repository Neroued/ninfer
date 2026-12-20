#include "glm5next/vision/encoder.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::models::glm5next {
namespace {

[[nodiscard]] constexpr std::size_t align_up_sz(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

[[nodiscard]] std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0ULL || value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Glm5NextVisionEncoder: ") + label + " out of range");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

GlmVisionStagingRing::GlmVisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes)
    : slot_bytes_(slot_bytes) {
    if (slot_bytes == 0U) {
        throw std::invalid_argument("GlmVisionStagingRing requires non-empty slots");
    }
    for (std::size_t i = 0; i < kSlots; ++i) {
        slots_[i]  = PinnedHostBuffer(slot_bytes);
        events_[i] = CompletionEvent(ctx);
    }
}

std::pair<std::size_t, MemorySpan> GlmVisionStagingRing::acquire_slot() {
    const std::size_t idx = next_slot_;
    next_slot_            = (next_slot_ + 1U) % kSlots;
    if (in_use_[idx]) {
        events_[idx].synchronize();
        in_use_[idx] = false;
    }
    return {idx, slots_[idx].span()};
}

void GlmVisionStagingRing::mark_slot_recorded(std::size_t idx, const ExecutionView& exec) {
    if (idx >= kSlots) {
        throw std::out_of_range("GlmVisionStagingRing::mark_slot_recorded: invalid slot index");
    }
    events_[idx].record(exec);
    in_use_[idx] = true;
}

void GlmVisionStagingRing::upload_bytes(MemorySpan dst_dev, const void* src, std::size_t bytes,
                                        const ExecutionView& exec) {
    if (bytes == 0U) { return; }
    if (!src) {
        throw std::invalid_argument("GlmVisionStagingRing::upload_bytes: null source pointer");
    }
    if (dst_dev.bytes < bytes) {
        throw std::invalid_argument("GlmVisionStagingRing::upload_bytes: destination too small");
    }
    const auto* data = static_cast<const std::byte*>(src);
    for (std::size_t offset = 0; offset < bytes;) {
        const auto [idx, slot] = acquire_slot();
        const std::size_t n    = std::min(slot_bytes_, bytes - offset);
        std::memcpy(slot.data, data + offset, n);
        copy_bytes_async(dst_dev.subspan(offset, n), slot.subspan(0, n), exec);
        mark_slot_recorded(idx, exec);
        offset += n;
    }
}

void GlmVisionStagingRing::upload_spans(MemorySpan dst_dev, std::span<const ConstMemorySpan> spans,
                                        const ExecutionView& exec) {
    std::size_t offset = 0;
    for (const auto& span : spans) {
        if (span.empty()) { continue; }
        if (!span.data) {
            throw std::invalid_argument("GlmVisionStagingRing::upload_spans: null span data");
        }
        if (span.bytes > dst_dev.bytes - offset) {
            throw std::invalid_argument("GlmVisionStagingRing::upload_spans: spans exceed destination");
        }
        upload_bytes(dst_dev.subspan(offset, span.bytes), span.data, span.bytes, exec);
        offset += span.bytes;
    }
}

Glm5NextVisionEncoder::Glm5NextVisionEncoder(const VisionConfig& cfg,
                                             const Glm5NextVisionWeights& weights)
    : config_(cfg), weights_(weights) {
    if (config_.depth == 0U || config_.hidden == 0U || config_.heads == 0U ||
        (config_.hidden % config_.heads) != 0U || (config_.head_dim() % 4U) != 0U ||
        config_.intermediate == 0U || config_.merge_size == 0U || config_.output_hidden == 0U ||
        config_.merger_intermediate == 0U || !std::isfinite(config_.norm_epsilon) ||
        !(config_.norm_epsilon > 0.0F) || !std::isfinite(config_.swiglu_limit) ||
        config_.swiglu_limit < 0.0F) {
        throw std::invalid_argument("Glm5NextVisionEncoder: invalid VisionConfig");
    }
    if (weights_.layers.size() != config_.depth) {
        throw std::invalid_argument("Glm5NextVisionEncoder: layer weight count mismatches depth");
    }
    patch_width_ = checked_i32(config_.patch_width(), "patch_width");
    merge_width_ = checked_i32(config_.merge_width(), "merge_width");
}

std::size_t Glm5NextVisionEncoder::workspace_bytes(std::uint32_t max_unit_features) const {
    if (max_unit_features == 0U) { return 0U; }
    const std::uint64_t m2_u64 =
        static_cast<std::uint64_t>(config_.merge_size) * static_cast<std::uint64_t>(config_.merge_size);
    const std::int32_t m2      = checked_i32(m2_u64, "merge_area");
    const std::int32_t tokens  = checked_i32(max_unit_features, "max_unit_features");
    const std::int32_t patches = checked_i32(static_cast<std::uint64_t>(max_unit_features) * m2_u64,
                                             "max_patches");
    const std::int32_t H       = checked_i32(config_.hidden, "hidden");
    const std::int32_t I       = checked_i32(config_.intermediate, "intermediate");
    const std::int32_t OH      = checked_i32(config_.output_hidden, "output_hidden");
    const std::int32_t MI      = checked_i32(config_.merger_intermediate, "merger_intermediate");
    const std::int32_t n_heads = checked_i32(config_.heads, "heads");
    const std::int32_t d_head  = checked_i32(config_.head_dim(), "head_dim");

    auto lin_cap = [](const ProjWeight& pw, std::int32_t min_t, std::int32_t max_t, bool has_bias) {
        return ops::linear_workspace_capacity_bytes(pw.weight.qtype, pw.weight.layout, pw.weight.n,
                                                    pw.weight.k, pw.policy, min_t, max_t, has_bias);
    };

    const ops::AttentionHeadGeometry geom{d_head, n_heads, n_heads};
    const std::size_t attn_ws =
        ops::packed_attention_workspace_capacity_bytes(geom, m2, patches, 1, patches, false);

    enum class LayerOpKind : std::uint8_t {
        QkvSplitBias,
        OutputBias,
        GateUpSwiGluBias,
        DownBias,
    };
    struct LinearShapeKey {
        QType qtype;
        QuantLayout layout;
        std::int32_t n;
        std::int32_t k;
        ops::ActivationPolicy pol;
        LayerOpKind kind;
        bool operator==(const LinearShapeKey&) const noexcept = default;
    };
    std::vector<LinearShapeKey> seen_keys;
    auto should_eval = [&](const ProjWeight& pw, LayerOpKind kind) {
        const LinearShapeKey key{pw.weight.qtype, pw.weight.layout, pw.weight.n,
                                 pw.weight.k,     pw.policy,        kind};
        if (std::ranges::find(seen_keys, key) != seen_keys.end()) { return false; }
        seen_keys.push_back(key);
        return true;
    };

    std::size_t max_qkv_ws = 0U;
    std::size_t max_out_ws = 0U;
    std::size_t max_gu_ws  = 0U;
    std::size_t max_dn_ws  = 0U;
    const std::array<std::int32_t, 3> qkv_segs{H, H, H};
    for (const auto& layer : weights_.layers) {
        if (should_eval(layer.qkv, LayerOpKind::QkvSplitBias)) {
            max_qkv_ws = std::max(
                max_qkv_ws,
                ops::linear_split_workspace_capacity_bytes(
                    layer.qkv.weight.qtype, layer.qkv.weight.layout, qkv_segs, layer.qkv.weight.k,
                    layer.qkv.policy, m2, patches, /*has_bias=*/true));
        }
        if (should_eval(layer.output, LayerOpKind::OutputBias)) {
            max_out_ws = std::max(max_out_ws, lin_cap(layer.output, m2, patches, true));
        }
        if (should_eval(layer.mlp.gate_up, LayerOpKind::GateUpSwiGluBias)) {
            max_gu_ws = std::max(
                max_gu_ws,
                ops::linear_swiglu_workspace_capacity_bytes(
                    layer.mlp.gate_up.weight.qtype, layer.mlp.gate_up.weight.layout,
                    layer.mlp.gate_up.weight.n, layer.mlp.gate_up.weight.k,
                    layer.mlp.gate_up.policy, m2, patches, /*has_bias=*/true));
        }
        if (should_eval(layer.mlp.down, LayerOpKind::DownBias)) {
            max_dn_ws = std::max(max_dn_ws, lin_cap(layer.mlp.down, m2, patches, true));
        }
    }

    SizingArena sizing;
    (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // norm (retained into spatial merge)
    {
        auto backbone_scope = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // x
        (void)sizing.alloc_tensor(DType::I32, {patches, 2});  // position_ids
        (void)sizing.alloc_tensor(DType::I32, {patches + 1}); // cu_seqlens
        {
            auto stem_scope = sizing.scope();
            (void)sizing.alloc_tensor(DType::BF16, {patch_width_, patches}); // patch
            (void)sizing.alloc_bytes(
                std::max<std::size_t>(256U, lin_cap(weights_.patch_embedding, m2, patches, true)));
        }
        {
            auto layer_scope = sizing.scope();
            (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // y
            {
                auto qkv_scope = sizing.scope();
                (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // q_flat
                (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // k_flat
                (void)sizing.alloc_tensor(DType::BF16, {H, patches}); // v_flat
                {
                    auto qkv_ws_scope = sizing.scope();
                    (void)sizing.alloc_bytes(std::max<std::size_t>(256U, max_qkv_ws));
                }
                {
                    auto attn_ws_scope = sizing.scope();
                    (void)sizing.alloc_bytes(std::max<std::size_t>(256U, attn_ws));
                }
            }
            {
                auto out_ws_scope = sizing.scope();
                (void)sizing.alloc_bytes(std::max<std::size_t>(256U, max_out_ws));
            }
            {
                auto mlp_scope = sizing.scope();
                (void)sizing.alloc_tensor(DType::BF16, {I, patches}); // mid
                {
                    auto gu_ws_scope = sizing.scope();
                    (void)sizing.alloc_bytes(std::max<std::size_t>(256U, max_gu_ws));
                }
                {
                    auto dn_ws_scope = sizing.scope();
                    (void)sizing.alloc_bytes(std::max<std::size_t>(256U, max_dn_ws));
                }
            }
        }
    }
    {
        auto merger_scope = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {OH, tokens}); // first
        {
            auto ds_ws_scope = sizing.scope();
            (void)sizing.alloc_bytes(
                std::max<std::size_t>(256U, lin_cap(weights_.downsample, 1, tokens, true)));
        }
        {
            auto proj_scope = sizing.scope();
            (void)sizing.alloc_tensor(DType::BF16, {OH, tokens}); // second
            (void)sizing.alloc_bytes(
                std::max<std::size_t>(256U, lin_cap(weights_.merger_projection, 1, tokens, false)));
        }
        {
            auto mlp_scope = sizing.scope();
            (void)sizing.alloc_tensor(DType::BF16, {MI, tokens}); // mid
            {
                auto mgu_ws_scope = sizing.scope();
                (void)sizing.alloc_bytes(std::max<std::size_t>(
                    256U, ops::linear_swiglu_workspace_capacity_bytes(
                              weights_.merger.gate_up.weight.qtype,
                              weights_.merger.gate_up.weight.layout,
                              weights_.merger.gate_up.weight.n, weights_.merger.gate_up.weight.k,
                              weights_.merger.gate_up.policy, 1, tokens, /*has_bias=*/false)));
            }
            {
                auto mdn_ws_scope = sizing.scope();
                (void)sizing.alloc_bytes(
                    std::max<std::size_t>(256U, lin_cap(weights_.merger.down, 1, tokens, false)));
            }
        }
    }
    return sizing.peak_bytes(256U);
}

std::size_t Glm5NextVisionEncoder::staging_bytes(std::uint32_t max_patches,
                                                 std::uint32_t max_segments) const noexcept {
    if (max_patches == 0U) { return 256U; }
    const std::size_t p  = static_cast<std::size_t>(max_patches);
    const std::size_t ns = static_cast<std::size_t>(std::max<std::uint32_t>(1U, max_segments));
    const std::size_t pw = static_cast<std::size_t>(patch_width_);
    std::size_t cur      = 0U;
    cur                  = align_up_sz(cur, 64U) + p * 2U * sizeof(std::int32_t);      // positions
    cur                  = align_up_sz(cur, 64U) + (ns + 1U) * sizeof(std::int32_t);   // cu_seqlens
    cur                  = align_up_sz(cur, 64U) + p * pw * sizeof(std::uint16_t);     // patches
    return align_up_sz(cur, 256U);
}

void Glm5NextVisionEncoder::encode(const vision::GlmVisionEncoderBatch& batch, Tensor& output,
                                   WorkspaceArena& workspace, GlmVisionStagingRing& ring,
                                   const ExecutionView& exec) const {
    if (!exec.valid()) {
        throw std::invalid_argument("Glm5NextVisionEncoder::encode: invalid ExecutionView");
    }
    if (batch.features == 0U || batch.patches == 0U || batch.cu_seqlens.size() < 2U ||
        batch.cu_seqlens.front() != 0) {
        throw std::invalid_argument("Glm5NextVisionEncoder::encode: empty or malformed batch");
    }
    const std::uint64_t m2_u64 =
        static_cast<std::uint64_t>(config_.merge_size) * static_cast<std::uint64_t>(config_.merge_size);
    const std::uint64_t expected_patches = static_cast<std::uint64_t>(batch.features) * m2_u64;
    if (static_cast<std::uint64_t>(batch.patches) != expected_patches) {
        throw std::invalid_argument(
            "Glm5NextVisionEncoder::encode: patch count differs from features * merge_size^2");
    }
    const std::int32_t n      = checked_i32(expected_patches, "patches");
    const std::int32_t f      = checked_i32(batch.features, "features");
    const std::int32_t n_segs = checked_i32(batch.cu_seqlens.size() - 1U, "segments");
    if (batch.cu_seqlens.back() != n ||
        batch.positions.size() != static_cast<std::size_t>(n) * 2U) {
        throw std::invalid_argument(
            "Glm5NextVisionEncoder::encode: metadata does not cover patch count");
    }
    for (std::size_t i = 1; i < batch.cu_seqlens.size(); ++i) {
        if (batch.cu_seqlens[i] <= batch.cu_seqlens[i - 1U]) {
            throw std::invalid_argument(
                "Glm5NextVisionEncoder::encode: cu_seqlens must be strictly increasing");
        }
    }

    const std::int32_t H       = static_cast<std::int32_t>(config_.hidden);
    const std::int32_t I       = static_cast<std::int32_t>(config_.intermediate);
    const std::int32_t OH      = static_cast<std::int32_t>(config_.output_hidden);
    const std::int32_t MI      = static_cast<std::int32_t>(config_.merger_intermediate);
    const std::int32_t n_heads = static_cast<std::int32_t>(config_.heads);
    const std::int32_t d_head  = static_cast<std::int32_t>(config_.head_dim());

    if (!output.data || output.dtype != DType::BF16 || output.ne[0] != OH || output.ne[1] != f ||
        output.ne[2] != 1 || output.ne[3] != 1 || !output.is_contiguous() ||
        !is_device_memory(output.memory_kind) || output.device_id != exec.device_id()) {
        throw std::invalid_argument(
            "Glm5NextVisionEncoder::encode: output must be contiguous Device BF16 [output_hidden, features]");
    }
    if (workspace.backing().data != nullptr &&
        is_device_memory(workspace.backing().kind) &&
        workspace.backing().device_id == output.device_id) {
        const auto free_lo =
            reinterpret_cast<std::uintptr_t>(workspace.backing().data) + workspace.used_bytes();
        const auto free_hi =
            reinterpret_cast<std::uintptr_t>(workspace.backing().data) + workspace.capacity_bytes();
        const auto out_lo = reinterpret_cast<std::uintptr_t>(output.data);
        const auto out_hi = out_lo + output.bytes();
        if (out_lo < free_hi && free_lo < out_hi) {
            throw std::invalid_argument(
                "Glm5NextVisionEncoder::encode: output overlaps active workspace region");
        }
    }

    const std::size_t patch_bytes =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(patch_width_) * sizeof(std::uint16_t);
    std::size_t total_patch_bytes = 0U;
    for (const auto& sp : batch.patch_spans) {
        if (!sp.empty() && !sp.data) {
            throw std::invalid_argument("Glm5NextVisionEncoder::encode: null patch span pointer");
        }
        if (sp.bytes > patch_bytes - total_patch_bytes) {
            throw std::invalid_argument("Glm5NextVisionEncoder::encode: patch spans exceed batch");
        }
        total_patch_bytes += sp.bytes;
    }
    if (total_patch_bytes != patch_bytes) {
        throw std::invalid_argument("Glm5NextVisionEncoder::encode: patch byte count mismatch");
    }

    const std::int32_t seg_len0 = batch.cu_seqlens[1];
    bool equal_segments         = true;
    for (std::size_t i = 2; i < batch.cu_seqlens.size(); ++i) {
        if (batch.cu_seqlens[i] - batch.cu_seqlens[i - 1U] != seg_len0) {
            equal_segments = false;
            break;
        }
    }

    const std::size_t req_staging =
        staging_bytes(batch.patches, static_cast<std::uint32_t>(n_segs));

    auto outer_scope = workspace.scope();
    Tensor norm      = workspace.alloc_tensor(DType::BF16, {H, n});

    {
        auto backbone_scope = workspace.scope();
        Tensor x            = workspace.alloc_tensor(DType::BF16, {H, n});
        Tensor position_ids = workspace.alloc_tensor(DType::I32, {n, 2});
        Tensor cu_seqlens   = workspace.alloc_tensor(DType::I32, {n_segs + 1});

        // 1. Async H2D upload + patch embedding (+ bias)
        {
            auto stem_scope = workspace.scope();
            Tensor patch    = workspace.alloc_tensor(DType::BF16, {patch_width_, n});
            if (req_staging <= ring.slot_bytes()) {
                auto [idx, slot] = ring.acquire_slot();
                std::size_t cur  = 0U;
                auto pack        = [&](std::size_t bytes) {
                    const std::size_t off = align_up_sz(cur, 64U);
                    cur                   = off + bytes;
                    return slot.subspan(off, bytes);
                };
                auto stage = [&](const void* src, std::size_t bytes) {
                    auto span = pack(bytes);
                    std::memcpy(span.data, src, bytes);
                    return span;
                };
                const auto pos_span = stage(batch.positions.data(), position_ids.bytes());
                const auto cu_span  = stage(batch.cu_seqlens.data(), cu_seqlens.bytes());
                const auto p_span   = pack(patch.bytes());
                auto* dst           = p_span.data;
                for (const auto& sp : batch.patch_spans) {
                    if (sp.empty()) { continue; }
                    std::memcpy(dst, sp.data, sp.bytes);
                    dst += sp.bytes;
                }
                copy_bytes_async(position_ids.memory_span(), pos_span, exec);
                copy_bytes_async(cu_seqlens.memory_span(), cu_span, exec);
                copy_bytes_async(patch.memory_span(), p_span, exec);
                ring.mark_slot_recorded(idx, exec);
            } else {
                ring.upload_bytes(position_ids.memory_span(), batch.positions.data(),
                                  position_ids.bytes(), exec);
                ring.upload_bytes(cu_seqlens.memory_span(), batch.cu_seqlens.data(),
                                  cu_seqlens.bytes(), exec);
                ring.upload_spans(patch.memory_span(), batch.patch_spans, exec);
            }

            const std::size_t ws_sz = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          weights_.patch_embedding.weight.qtype,
                          weights_.patch_embedding.weight.layout,
                          weights_.patch_embedding.weight.n, weights_.patch_embedding.weight.k,
                          weights_.patch_embedding.policy, n, n, /*has_bias=*/true));
            WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
            ops::linear(patch, weights_.patch_embedding.weight, x, weights_.patch_embedding.policy,
                        lin_ws, exec, ops::LinearEpilogue{.bias = &weights_.patch_embedding_bias});
        }

        // 2. Initial RMSNorm before layer 0
        ops::rmsnorm(x, weights_.layers.front().input_norm, norm, exec,
                     ops::RmsNormOptions{.epsilon = config_.norm_epsilon, .unit_offset = false});

        const ops::AttentionHeadGeometry geom{d_head, n_heads, n_heads};
        const ops::AttentionMathOptions attn_opts{
            .scale = 1.0F / std::sqrt(static_cast<float>(d_head))};
        const ops::RopeSpec rope_spec{
            .layout             = ops::RopeLayout::SplitHalf,
            .rotary_dim         = d_head,
            .theta              = 10000.0F,
            .vision_2d_swap_axes = false,
        };
        const std::array<std::int32_t, 3> qkv_segs{H, H, H};

        // 3. ViT transformer layers
        for (std::size_t i = 0; i < weights_.layers.size(); ++i) {
            const auto& layer = weights_.layers[i];
            auto layer_scope  = workspace.scope();
            Tensor y          = workspace.alloc_tensor(DType::BF16, {H, n});

            // 3a. QKV split + fused QK RMSNorm & 2D Axial RoPE + packed attention
            {
                auto qkv_scope = workspace.scope();
                Tensor q_flat  = workspace.alloc_tensor(DType::BF16, {H, n});
                Tensor k_flat  = workspace.alloc_tensor(DType::BF16, {H, n});
                Tensor v_flat  = workspace.alloc_tensor(DType::BF16, {H, n});
                {
                    auto qkv_ws_scope = workspace.scope();
                    const std::size_t qkv_ws_sz = std::max<std::size_t>(
                        256U, ops::linear_split_workspace_capacity_bytes(
                                  layer.qkv.weight.qtype, layer.qkv.weight.layout, qkv_segs,
                                  layer.qkv.weight.k, layer.qkv.policy, n, n, /*has_bias=*/true));
                    WorkspaceArena qkv_ws = workspace.sub_arena(qkv_ws_sz);
                    const std::array<ops::SplitOutputSlice, 3> slices{{
                        {q_flat, 0, H},
                        {k_flat, 0, H},
                        {v_flat, 0, H},
                    }};
                    ops::linear_split(norm, layer.qkv.weight, slices, layer.qkv.policy, qkv_ws,
                                      exec, &layer.qkv_bias);
                }

                Tensor q = q_flat.view({d_head, n_heads, n});
                Tensor k = k_flat.view({d_head, n_heads, n});
                Tensor v = v_flat.view({d_head, n_heads, n});
                ops::rmsnorm_rope(position_ids, layer.query_norm, layer.key_norm,
                                  config_.norm_epsilon, rope_spec, q, k, exec,
                                  /*unit_offset=*/false);

                Tensor attended = y.view({d_head, n_heads, n});
                if (equal_segments) {
                    ops::packed_attention(q, k, v, seg_len0, geom, attended, exec, attn_opts,
                                          /*causal=*/false);
                } else {
                    auto attn_ws_scope    = workspace.scope();
                    const std::size_t aws = ops::packed_attention_workspace_capacity_bytes(
                        geom, n, n, n_segs, n_segs, /*causal=*/false);
                    WorkspaceArena attn_ws =
                        workspace.sub_arena(std::max<std::size_t>(256U, aws));
                    ops::packed_attention(q, k, v, cu_seqlens, geom, attn_ws, attended, exec,
                                          attn_opts, /*causal=*/false);
                }
            }

            // 3b. Attention output projection (+ bias) + fused residual_add & post_attention_norm
            {
                auto out_ws_scope     = workspace.scope();
                const std::size_t ows = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              layer.output.weight.qtype, layer.output.weight.layout,
                              layer.output.weight.n, layer.output.weight.k, layer.output.policy, n,
                              n, /*has_bias=*/true));
                WorkspaceArena out_ws = workspace.sub_arena(ows);
                ops::linear(y, layer.output.weight, norm, layer.output.policy, out_ws, exec,
                            ops::LinearEpilogue{.bias = &layer.output_bias});
            }
            ops::rmsnorm(x, layer.post_attention_norm, y, exec,
                         ops::RmsNormOptions{
                             .epsilon      = config_.norm_epsilon,
                             .unit_offset  = false,
                             .residual     = &norm,
                             .residual_out = &x,
                         });

            // 3c. SwiGLU MLP (+ biases, clamped) + fused residual_add & next input_norm / post_norm
            {
                auto mlp_scope = workspace.scope();
                Tensor mid     = workspace.alloc_tensor(DType::BF16, {I, n});
                {
                    auto gu_ws_scope = workspace.scope();
                    const std::size_t gu_ws_sz = std::max<std::size_t>(
                        256U, ops::linear_swiglu_workspace_capacity_bytes(
                                  layer.mlp.gate_up.weight.qtype, layer.mlp.gate_up.weight.layout,
                                  layer.mlp.gate_up.weight.n, layer.mlp.gate_up.weight.k,
                                  layer.mlp.gate_up.policy, n, n, /*has_bias=*/true));
                    WorkspaceArena gu_ws = workspace.sub_arena(gu_ws_sz);
                    ops::linear_swiglu(y, layer.mlp.gate_up.weight, mid, layer.mlp.gate_up.policy,
                                       gu_ws, exec, &layer.gate_up_bias, config_.swiglu_limit);
                }
                {
                    auto dn_ws_scope = workspace.scope();
                    const std::size_t dn_ws_sz = std::max<std::size_t>(
                        256U, ops::linear_workspace_capacity_bytes(
                                  layer.mlp.down.weight.qtype, layer.mlp.down.weight.layout,
                                  layer.mlp.down.weight.n, layer.mlp.down.weight.k,
                                  layer.mlp.down.policy, n, n, /*has_bias=*/true));
                    WorkspaceArena dn_ws = workspace.sub_arena(dn_ws_sz);
                    ops::linear(mid, layer.mlp.down.weight, y, layer.mlp.down.policy, dn_ws, exec,
                                ops::LinearEpilogue{.bias = &layer.down_bias});
                }
            }
            const Tensor& next_gamma = (i + 1U < weights_.layers.size())
                                           ? weights_.layers[i + 1U].input_norm
                                           : weights_.post_norm;
            ops::rmsnorm(x, next_gamma, norm, exec,
                         ops::RmsNormOptions{
                             .epsilon      = config_.norm_epsilon,
                             .unit_offset  = false,
                             .residual     = &y,
                             .residual_out = &x,
                         });
        }
    }

    // 4. Spatial Merge & Merger MLP
    {
        auto merger_scope = workspace.scope();
        Tensor merged     = norm.view({merge_width_, f});
        Tensor first      = workspace.alloc_tensor(DType::BF16, {OH, f});
        {
            auto ds_ws_scope = workspace.scope();
            const std::size_t sz = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          weights_.downsample.weight.qtype, weights_.downsample.weight.layout,
                          weights_.downsample.weight.n, weights_.downsample.weight.k,
                          weights_.downsample.policy, f, f, /*has_bias=*/true));
            WorkspaceArena lin_ws = workspace.sub_arena(sz);
            ops::linear(merged, weights_.downsample.weight, first, weights_.downsample.policy,
                        lin_ws, exec, ops::LinearEpilogue{.bias = &weights_.downsample_bias});
        }
        {
            auto proj_scope = workspace.scope();
            Tensor second   = workspace.alloc_tensor(DType::BF16, {OH, f});
            const std::size_t sz = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          weights_.merger_projection.weight.qtype,
                          weights_.merger_projection.weight.layout,
                          weights_.merger_projection.weight.n, weights_.merger_projection.weight.k,
                          weights_.merger_projection.policy, f, f, /*has_bias=*/false));
            WorkspaceArena lin_ws = workspace.sub_arena(sz);
            ops::linear(first, weights_.merger_projection.weight, second,
                        weights_.merger_projection.policy, lin_ws, exec);
            ops::layer_norm(second, weights_.merger_norm_weight, &weights_.merger_norm_bias, first,
                            exec, ops::LayerNormOptions{.epsilon = config_.norm_epsilon});
        }
        ops::gelu(first, first, ops::GeluMode::Exact, exec);
        {
            auto mlp_scope = workspace.scope();
            Tensor mid     = workspace.alloc_tensor(DType::BF16, {MI, f});
            {
                auto mgu_ws_scope = workspace.scope();
                const std::size_t sz = std::max<std::size_t>(
                    256U, ops::linear_swiglu_workspace_capacity_bytes(
                              weights_.merger.gate_up.weight.qtype,
                              weights_.merger.gate_up.weight.layout,
                              weights_.merger.gate_up.weight.n, weights_.merger.gate_up.weight.k,
                              weights_.merger.gate_up.policy, f, f, /*has_bias=*/false));
                WorkspaceArena lin_ws = workspace.sub_arena(sz);
                ops::linear_swiglu(first, weights_.merger.gate_up.weight, mid,
                                   weights_.merger.gate_up.policy, lin_ws, exec, nullptr,
                                   config_.swiglu_limit);
            }
            {
                auto mdn_ws_scope = workspace.scope();
                const std::size_t sz = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              weights_.merger.down.weight.qtype, weights_.merger.down.weight.layout,
                              weights_.merger.down.weight.n, weights_.merger.down.weight.k,
                              weights_.merger.down.policy, f, f, /*has_bias=*/false));
                WorkspaceArena lin_ws = workspace.sub_arena(sz);
                ops::linear(mid, weights_.merger.down.weight, output, weights_.merger.down.policy,
                            lin_ws, exec);
            }
        }
    }
}

} // namespace ninfer::models::glm5next
