#include "deepseek_v41/vision/encoder.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/indexing.h"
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

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr std::size_t align_up_sz(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0ULL ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("DeepSeekVisionEncoder: ") + label +
                                    " out of range");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

VisionStagingRing::VisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes)
    : slot_bytes_(slot_bytes) {
    if (slot_bytes == 0U) {
        throw std::invalid_argument("VisionStagingRing requires non-empty slots");
    }
    for (std::size_t i = 0; i < kSlots; ++i) {
        slots_[i]  = PinnedHostBuffer(slot_bytes);
        events_[i] = CompletionEvent(ctx);
    }
}

std::pair<std::size_t, MemorySpan> VisionStagingRing::acquire_slot() {
    const std::size_t idx = next_slot_;
    next_slot_            = (next_slot_ + 1U) % kSlots;
    if (in_use_[idx]) {
        events_[idx].synchronize();
        in_use_[idx] = false;
    }
    return {idx, slots_[idx].span()};
}

void VisionStagingRing::mark_slot_recorded(std::size_t idx, const ExecutionView& exec) {
    if (idx >= kSlots) {
        throw std::out_of_range("VisionStagingRing::mark_slot_recorded: invalid slot index");
    }
    events_[idx].record(exec);
    in_use_[idx] = true;
}

void VisionStagingRing::upload_bytes(MemorySpan dst_dev, const void* src, std::size_t bytes,
                                     const ExecutionView& exec) {
    if (bytes == 0U) { return; }
    if (!src) {
        throw std::invalid_argument("VisionStagingRing::upload_bytes: null source pointer");
    }
    if (dst_dev.bytes < bytes) {
        throw std::invalid_argument("VisionStagingRing::upload_bytes: destination too small");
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

DeepSeekVisionEncoder::DeepSeekVisionEncoder(const VisionConfig& cfg,
                                             const DeepSeekVisionWeights& weights)
    : config_(cfg), weights_(weights) {
    if (config_.num_hidden_layers == 0U || config_.hidden_size == 0U ||
        config_.num_attention_heads == 0U || (config_.hidden_size % config_.num_attention_heads) != 0U ||
        (config_.head_dim() % 4U) != 0U || config_.intermediate_size == 0U ||
        config_.downsample_ratio != 3U || config_.output_hidden == 0U ||
        !(config_.norm_epsilon > 0.0F) || !std::isfinite(config_.norm_epsilon)) {
        throw std::invalid_argument("DeepSeekVisionEncoder: invalid VisionConfig");
    }
    if (weights_.blocks.size() != config_.num_hidden_layers) {
        throw std::invalid_argument("DeepSeekVisionEncoder: block count mismatches depth");
    }
    patch_width_         = checked_i32(config_.patch_width(), "patch_width");
    aligner_input_width_ = checked_i32(config_.aligner_input_width(), "aligner_input_width");
}

std::size_t DeepSeekVisionEncoder::staging_bytes(std::uint32_t max_unit_features) const noexcept {
    const std::size_t max_patches = static_cast<std::size_t>(std::max<std::uint32_t>(1U, max_unit_features)) *
                                    static_cast<std::size_t>(config_.downsample_ratio) *
                                    static_cast<std::size_t>(config_.downsample_ratio);
    const std::size_t patch_bytes = max_patches * static_cast<std::size_t>(patch_width_) * 2U;
    const std::size_t meta_bytes  = max_patches * 2U * sizeof(std::int32_t) + 64U;
    return align_up_sz(std::max<std::size_t>(patch_bytes, meta_bytes), 256U);
}

std::size_t DeepSeekVisionEncoder::workspace_bytes(std::uint32_t max_unit_features) const {
    if (max_unit_features == 0U) { return 0U; }
    const std::uint64_t r2 =
        static_cast<std::uint64_t>(config_.downsample_ratio) * config_.downsample_ratio;
    const std::int32_t tokens  = checked_i32(max_unit_features, "max_unit_features");
    const std::int32_t patches = checked_i32(static_cast<std::uint64_t>(max_unit_features) * r2,
                                             "max_patches");
    const std::int32_t H       = checked_i32(config_.hidden_size, "hidden_size");
    const std::int32_t I       = checked_i32(config_.intermediate_size, "intermediate_size");
    const std::int32_t OH      = checked_i32(config_.output_hidden, "output_hidden");
    const std::int32_t n_heads = checked_i32(config_.num_attention_heads, "heads");
    const std::int32_t d_head  = checked_i32(config_.head_dim(), "head_dim");

    auto lin_cap = [](const ProjWeight& pw, std::int32_t min_t, std::int32_t max_t, bool has_bias) {
        return ops::linear_workspace_capacity_bytes(pw.weight.qtype, pw.weight.layout, pw.weight.n,
                                                    pw.weight.k, pw.policy, min_t, max_t, has_bias);
    };
    const ops::AttentionHeadGeometry geom{d_head, n_heads, n_heads};
    const std::size_t attn_ws =
        ops::packed_attention_workspace_capacity_bytes(geom, 1, patches, 1, 1, false);
    const std::array<std::int32_t, 3> qkv_segs{H, H, H};

    std::size_t max_qkv_ws = 0U, max_wo_ws = 0U, max_w1_ws = 0U, max_w2_ws = 0U;
    for (const auto& blk : weights_.blocks) {
        max_qkv_ws = std::max(
            max_qkv_ws,
            ops::linear_split_workspace_capacity_bytes(blk.wqkv.weight.qtype, blk.wqkv.weight.layout,
                                                       qkv_segs, blk.wqkv.weight.k, blk.wqkv.policy,
                                                       1, patches, true));
        max_wo_ws = std::max(max_wo_ws, lin_cap(blk.wo, 1, patches, true));
        max_w1_ws = std::max(
            max_w1_ws,
            ops::linear_swiglu_workspace_capacity_bytes(
                blk.mlp_w1.weight.qtype, blk.mlp_w1.weight.layout, blk.mlp_w1.weight.n,
                blk.mlp_w1.weight.k, blk.mlp_w1.policy, 1, patches, false));
        max_w2_ws = std::max(max_w2_ws, lin_cap(blk.mlp_w2, 1, patches, false));
    }

    SizingArena s;
    (void)s.alloc_tensor(DType::BF16, {H, patches}); // norm_out
    {
        auto bsc = s.scope();
        (void)s.alloc_tensor(DType::BF16, {H, patches}); // x
        (void)s.alloc_tensor(DType::I32, {patches, 2});  // pos_2d
        (void)s.alloc_tensor(DType::I32, {2});           // cu_seqlens
        {
            auto stem = s.scope();
            (void)s.alloc_tensor(DType::BF16, {patch_width_, patches});
            (void)s.alloc_bytes(
                std::max<std::size_t>(256U, lin_cap(weights_.patch_embed, 1, patches, true)));
        }
        {
            auto lsc = s.scope();
            (void)s.alloc_tensor(DType::BF16, {H, patches}); // y
            {
                auto qsc = s.scope();
                (void)s.alloc_tensor(DType::BF16, {H, patches});
                (void)s.alloc_tensor(DType::BF16, {H, patches});
                (void)s.alloc_tensor(DType::BF16, {H, patches});
                (void)s.alloc_bytes(std::max<std::size_t>({256U, max_qkv_ws, attn_ws}));
            }
            (void)s.alloc_bytes(std::max<std::size_t>(256U, max_wo_ws));
            {
                auto msc = s.scope();
                (void)s.alloc_tensor(DType::BF16, {I, patches});
                (void)s.alloc_bytes(std::max<std::size_t>({256U, max_w1_ws, max_w2_ws}));
            }
        }
    }
    {
        auto asc = s.scope();
        (void)s.alloc_tensor(DType::I32, {2, 1});                        // grid_hw
        (void)s.alloc_tensor(DType::BF16, {aligner_input_width_, tokens}); // unfolded
        (void)s.alloc_tensor(DType::BF16, {OH, tokens});                 // aligner hidden
        (void)s.alloc_bytes(std::max<std::size_t>(
            {256U, lin_cap(weights_.aligner_w1, 1, tokens, true),
             lin_cap(weights_.aligner_w2, 1, tokens, true)}));
    }
    return align_up_sz(s.peak_bytes(), 256U);
}

void DeepSeekVisionEncoder::encode(const vision::PreparedVisionItem& item, Tensor& output,
                                   WorkspaceArena& ws, VisionStagingRing& ring,
                                   const ExecutionView& exec) const {
    const std::int32_t vit_h      = item.grid.vit_h;
    const std::int32_t vit_w      = item.grid.vit_w;
    const std::int32_t patches    = vit_h * vit_w;
    const std::int32_t out_tokens = static_cast<std::int32_t>(item.grid.grid_h() * item.grid.grid_w());
    if (vit_h <= 0 || vit_w <= 0 || patches <= 0 || out_tokens <= 0) {
        throw std::invalid_argument("DeepSeekVisionEncoder::encode: empty vision grid");
    }
    if (item.patches_bf16.size() !=
        static_cast<std::size_t>(patches) * static_cast<std::size_t>(patch_width_)) {
        throw std::invalid_argument("DeepSeekVisionEncoder::encode: patch buffer size mismatch");
    }
    if (output.dtype != DType::BF16 || output.ne[0] != static_cast<std::int32_t>(config_.output_hidden) ||
        output.ne[1] != out_tokens) {
        throw std::invalid_argument("DeepSeekVisionEncoder::encode: output tensor shape mismatch");
    }

    const std::int32_t H       = static_cast<std::int32_t>(config_.hidden_size);
    const std::int32_t I       = static_cast<std::int32_t>(config_.intermediate_size);
    const std::int32_t OH      = static_cast<std::int32_t>(config_.output_hidden);
    const std::int32_t n_heads = static_cast<std::int32_t>(config_.num_attention_heads);
    const std::int32_t d_head  = static_cast<std::int32_t>(config_.head_dim());
    const float eps            = config_.norm_epsilon;

    auto top_scope = ws.scope();
    Tensor norm_out = ws.alloc_tensor(DType::BF16, {H, patches});

    {
        auto bsc         = ws.scope();
        Tensor x         = ws.alloc_tensor(DType::BF16, {H, patches});
        Tensor pos_2d    = ws.alloc_tensor(DType::I32, {patches, 2});
        Tensor cu_seq    = ws.alloc_tensor(DType::I32, {2});

        // Upload 2D positions [patches, 2]: axis 0 = hpos, axis 1 = wpos (matches vision.py & rope.cu)
        std::vector<std::int32_t> host_pos(static_cast<std::size_t>(patches) * 2U);
        for (std::int32_t r = 0; r < vit_h; ++r) {
            for (std::int32_t c = 0; c < vit_w; ++c) {
                const std::size_t idx                       = static_cast<std::size_t>(r * vit_w + c);
                host_pos[idx]                               = r;
                host_pos[static_cast<std::size_t>(patches) + idx] = c;
            }
        }
        ring.upload_bytes(pos_2d.memory_span(), host_pos.data(), host_pos.size() * sizeof(std::int32_t),
                          exec);
        const std::array<std::int32_t, 2> host_cu{0, patches};
        ring.upload_bytes(cu_seq.memory_span(), host_cu.data(), sizeof(host_cu), exec);

        // PatchEmbed: [3*p*p, patches] -> [H, patches] + bias
        {
            auto stem       = ws.scope();
            Tensor patch_in = ws.alloc_tensor(DType::BF16, {patch_width_, patches});
            ring.upload_bytes(patch_in.memory_span(), item.patches_bf16.data(),
                              item.patches_bf16.size() * sizeof(std::uint16_t), exec);
            ops::linear(patch_in, weights_.patch_embed.weight, x, weights_.patch_embed.policy, ws,
                        exec, ops::LinearEpilogue{.bias = &weights_.patch_embed_bias});
        }

        const ops::RopeSpec rope_spec{
            .layout              = ops::RopeLayout::SplitHalf,
            .rotary_dim          = d_head,
            .theta               = config_.rope_theta,
            .attention_scale     = 1.0F,
            .inv_freq            = nullptr,
            .vision_2d_swap_axes = false,
            .rotary_offset       = 0,
            .inverse             = false,
        };
        const ops::AttentionHeadGeometry attn_geom{d_head, n_heads, n_heads};

        // 32 ViT blocks
        for (const auto& blk : weights_.blocks) {
            auto lsc = ws.scope();
            Tensor y = ws.alloc_tensor(DType::BF16, {H, patches});

            // Pre-norm1 -> wqkv+bias -> Vision2D SplitHalf RoPE -> Bidirectional Packed Attention
            ops::rmsnorm(x, blk.norm1, norm_out, exec, {.epsilon = eps});
            {
                auto qsc     = ws.scope();
                Tensor q_2d  = ws.alloc_tensor(DType::BF16, {H, patches});
                Tensor k_2d  = ws.alloc_tensor(DType::BF16, {H, patches});
                Tensor v_2d  = ws.alloc_tensor(DType::BF16, {H, patches});
                const std::array<ops::SplitOutputSlice, 3> outs{{
                    {q_2d, 0, 0},
                    {k_2d, 0, 0},
                    {v_2d, 0, 0},
                }};
                ops::linear_split(norm_out, blk.wqkv.weight, outs, blk.wqkv.policy, ws, exec,
                                  &blk.wqkv_bias);
                Tensor q_3d = q_2d.view({d_head, n_heads, patches});
                Tensor k_3d = k_2d.view({d_head, n_heads, patches});
                Tensor v_3d = v_2d.view({d_head, n_heads, patches});
                ops::rope(pos_2d, rope_spec, q_3d, k_3d, exec);
                Tensor y_3d = y.view({d_head, n_heads, patches});
                ops::packed_attention(q_3d, k_3d, v_3d, cu_seq, attn_geom, ws, y_3d, exec, {},
                                      /*causal=*/false);
            }
            // wo + bias -> fused residual add + norm2
            ops::linear(y, blk.wo.weight, norm_out, blk.wo.policy, ws, exec,
                        ops::LinearEpilogue{.bias = &blk.wo_bias});
            ops::rmsnorm(norm_out, blk.norm2, y, exec,
                         {.epsilon = eps, .residual = &x, .residual_out = &x});
            // SwiGLU MLP (no clamp, no bias) -> residual add
            {
                auto msc   = ws.scope();
                Tensor mid = ws.alloc_tensor(DType::BF16, {I, patches});
                ops::linear_swiglu(y, blk.mlp_w1.weight, mid, blk.mlp_w1.policy, ws, exec, nullptr,
                                   /*clamp_limit=*/0.0F);
                ops::linear(mid, blk.mlp_w2.weight, norm_out, blk.mlp_w2.policy, ws, exec);
                ops::residual_add(norm_out, x, exec);
            }
        }

        // Final ViT RMSNorm
        ops::rmsnorm(x, weights_.norm, norm_out, exec, {.epsilon = eps});
    }

    // 3x3 spatial unfold ([C, kh=3, kw=3]) -> aligner.w1 + bias -> Exact GELU -> aligner.w2 + bias
    {
        auto asc        = ws.scope();
        Tensor grid_hw  = ws.alloc_tensor(DType::I32, {2, 1});
        const std::array<std::int32_t, 2> host_hw{vit_h, vit_w};
        ring.upload_bytes(grid_hw.memory_span(), host_hw.data(), sizeof(host_hw), exec);

        Tensor unfolded = ws.alloc_tensor(DType::BF16, {aligner_input_width_, out_tokens});
        ops::vision_unfold_3x3(norm_out, grid_hw, unfolded, exec);

        Tensor h1 = ws.alloc_tensor(DType::BF16, {OH, out_tokens});
        ops::linear(unfolded, weights_.aligner_w1.weight, h1, weights_.aligner_w1.policy, ws, exec,
                    ops::LinearEpilogue{.bias = &weights_.aligner_w1_bias});
        ops::gelu(h1, h1, ops::GeluMode::Exact, exec);
        ops::linear(h1, weights_.aligner_w2.weight, output, weights_.aligner_w2.policy, ws, exec,
                    ops::LinearEpilogue{.bias = &weights_.aligner_w2_bias});
    }
}

} // namespace ninfer::models::deepseek_v41
