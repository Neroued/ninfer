#include "common/qwen/audio/encoder.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::audio {
namespace {

ops::ActivationPolicy resolve_policy(const artifact::Reader& reader, std::string_view param) {
    for (const auto& [key, use] : reader.directory().uses) {
        if (key.first == param && use.activation_policy.has_value()) {
            switch (*use.activation_policy) {
            case artifact::ActivationPolicy::A16Only: return ops::ActivationPolicy::A16Only;
            case artifact::ActivationPolicy::AllowA8: return ops::ActivationPolicy::AllowA8;
            case artifact::ActivationPolicy::AllowA4: return ops::ActivationPolicy::AllowA4;
            }
        }
    }
    return ops::ActivationPolicy::A16Only;
}

} // namespace

WhisperAudioWeights bind_audio_weights(const artifact::Reader& reader,
                                       const common::ParallelWeightLoader& loader,
                                       const WhisperAudioConfig& cfg) {
    WhisperAudioWeights w{};
    w.conv1_weight       = loader.bind_tensor("audio/conv1/weight");
    w.conv1_bias         = loader.bind_tensor("audio/conv1/bias");
    w.conv2_weight       = loader.bind_tensor("audio/conv2/weight");
    w.conv2_bias         = loader.bind_tensor("audio/conv2/bias");
    w.position_embedding = loader.bind_tensor("audio/position_embedding");

    w.layers.resize(cfg.num_hidden_layers);
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p       = audio_layer_prefix(l);
        auto& blk                 = w.layers[l];
        blk.self_attn_norm_weight = loader.bind_tensor(p + "self_attn_norm_weight");
        blk.self_attn_norm_bias   = loader.bind_tensor(p + "self_attn_norm_bias");
        blk.final_norm_weight     = loader.bind_tensor(p + "final_norm_weight");
        blk.final_norm_bias       = loader.bind_tensor(p + "final_norm_bias");
        blk.qkv                   = loader.bind_weight(p + "attention/qkv");
        blk.qkv_bias              = loader.bind_tensor(p + "attention/qkv_bias");
        blk.output                = loader.bind_weight(p + "attention/output");
        blk.output_bias           = loader.bind_tensor(p + "attention/output_bias");
        blk.fc1                   = loader.bind_weight(p + "mlp/fc1");
        blk.fc1_bias              = loader.bind_tensor(p + "mlp/fc1_bias");
        blk.fc2                   = loader.bind_weight(p + "mlp/fc2");
        blk.fc2_bias              = loader.bind_tensor(p + "mlp/fc2_bias");

        blk.qkv_policy    = resolve_policy(reader, p + "attention/query");
        blk.output_policy = resolve_policy(reader, p + "attention/output");
        blk.fc1_policy    = resolve_policy(reader, p + "mlp/fc1");
        blk.fc2_policy    = resolve_policy(reader, p + "mlp/fc2");
    }

    w.post_norm_weight  = loader.bind_tensor("audio/post_norm_weight");
    w.post_norm_bias    = loader.bind_tensor("audio/post_norm_bias");
    w.proj_linear1      = loader.bind_weight("audio/projector/linear1");
    w.proj_linear1_bias = loader.bind_tensor("audio/projector/linear1_bias");
    w.proj_linear2      = loader.bind_weight("audio/projector/linear2");
    w.proj_linear2_bias = loader.bind_tensor("audio/projector/linear2_bias");
    w.proj1_policy      = resolve_policy(reader, "audio/projector/linear1");
    w.proj2_policy      = resolve_policy(reader, "audio/projector/linear2");
    return w;
}

WhisperAudioEncoder::WhisperAudioEncoder(WhisperAudioConfig config, WhisperAudioWeights weights)
    : config_(config), weights_(std::move(weights)) {}

std::size_t WhisperAudioEncoder::staging_bytes(std::int32_t max_mel_frames) const noexcept {
    if (max_mel_frames <= 0) { return 0; }
    const std::size_t raw = static_cast<std::size_t>(config_.num_mel_bins) *
                            static_cast<std::size_t>(max_mel_frames) * sizeof(std::uint16_t);
    return (raw + 255U) & ~std::size_t{255U};
}

std::size_t WhisperAudioEncoder::workspace_bytes(std::int32_t max_mel_frames) const {
    if (max_mel_frames <= 0) { return 0; }
    const std::int32_t M     = static_cast<std::int32_t>(config_.num_mel_bins);
    const std::int32_t H     = static_cast<std::int32_t>(config_.hidden_size);
    const std::int32_t I     = static_cast<std::int32_t>(config_.ffn_dim);
    const std::int32_t OH    = static_cast<std::int32_t>(config_.output_hidden_size);
    const std::int32_t T_mel = std::min<std::int32_t>(
        max_mel_frames, static_cast<std::int32_t>(config_.max_source_positions) * 2);
    const std::int32_t T_cnn = (T_mel - 1) / 2 + 1;

    auto lin_cap = [](const Weight& w, ops::ActivationPolicy pol, std::int32_t t) {
        return std::max<std::size_t>(
            256U, ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, pol, 1, t));
    };

    SizingArena sizing;
    (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // x (live throughout)

    // Stem peak: x_mel [M, T_mel] + conv1_out [H, T_mel]
    {
        auto s = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {M, T_mel});
        (void)sizing.alloc_tensor(DType::BF16, {H, T_mel});
    }

    // Layer attention peak: attended [H, T_cnn] + q/k/v [3 * H, T_cnn] + h [H, T_cnn] + linear_split ws
    const std::array<std::int32_t, 3> qkv_segs{H, H, H};
    std::size_t max_qkv_ws = 256U, max_out_ws = 256U, max_fc1_ws = 256U, max_fc2_ws = 256U;
    for (const auto& blk : weights_.layers) {
        max_qkv_ws = std::max(max_qkv_ws,
                              ops::linear_split_workspace_capacity_bytes(
                                  blk.qkv.qtype, blk.qkv.layout, qkv_segs, blk.qkv.k,
                                  blk.qkv_policy, 1, T_cnn, true));
        max_out_ws = std::max(max_out_ws, lin_cap(blk.output, blk.output_policy, T_cnn));
        max_fc1_ws = std::max(max_fc1_ws, lin_cap(blk.fc1, blk.fc1_policy, T_cnn));
        max_fc2_ws = std::max(max_fc2_ws, lin_cap(blk.fc2, blk.fc2_policy, T_cnn));
    }
    {
        auto s = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // attended
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // q
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // k
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // v
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // h
        (void)sizing.alloc_bytes(max_qkv_ws, 256U);
    }
    {
        auto s = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // attended
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn}); // proj_out
        (void)sizing.alloc_bytes(max_out_ws, 256U);
    }
    // Layer FFN peak: h [H, T_cnn] + mid [I, T_cnn] + linear ws
    {
        auto s = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn});
        (void)sizing.alloc_tensor(DType::BF16, {I, T_cnn});
        (void)sizing.alloc_bytes(std::max(max_fc1_ws, max_fc2_ws), 256U);
    }
    // Projector peak: normed [H, T_cnn] + proj_mid [OH, T_cnn] + proj_out [OH, T_cnn] + linear ws
    {
        auto s = sizing.scope();
        (void)sizing.alloc_tensor(DType::BF16, {H, T_cnn});
        (void)sizing.alloc_tensor(DType::BF16, {OH, T_cnn});
        (void)sizing.alloc_tensor(DType::BF16, {OH, T_cnn});
        (void)sizing.alloc_bytes(
            std::max(lin_cap(weights_.proj_linear1, weights_.proj1_policy, T_cnn),
                     lin_cap(weights_.proj_linear2, weights_.proj2_policy, T_cnn)),
            256U);
    }
    return sizing.peak_bytes() + 4096U;
}

void WhisperAudioEncoder::encode(std::span<const std::uint16_t> mel_bf16, std::int32_t mel_frames,
                                 Tensor& output, WorkspaceArena& workspace,
                                 vision::VisionStagingRing& ring, const ExecutionView& exec) const {
    const std::int32_t M     = static_cast<std::int32_t>(config_.num_mel_bins);
    const std::int32_t H     = static_cast<std::int32_t>(config_.hidden_size);
    const std::int32_t I     = static_cast<std::int32_t>(config_.ffn_dim);
    const std::int32_t OH    = static_cast<std::int32_t>(config_.output_hidden_size);
    const std::int32_t heads = static_cast<std::int32_t>(config_.num_attention_heads);
    const std::int32_t d_hd  = static_cast<std::int32_t>(config_.head_dim());
    const std::int32_t pool  = static_cast<std::int32_t>(config_.pool_step);

    if (mel_frames <= 0 ||
        mel_bf16.size() != static_cast<std::size_t>(M) * static_cast<std::size_t>(mel_frames)) {
        throw std::invalid_argument("WhisperAudioEncoder::encode: mel buffer size mismatch");
    }
    const std::int32_t T_cnn = (mel_frames - 1) / 2 + 1;
    if (T_cnn > static_cast<std::int32_t>(config_.max_source_positions)) {
        throw std::invalid_argument(
            "WhisperAudioEncoder::encode: audio segment exceeds max_source_positions");
    }
    const std::int32_t T_out = T_cnn / pool;
    if (T_out <= 0 || output.dtype != DType::BF16 || output.ne[0] != OH || output.ne[1] != T_out ||
        !output.is_contiguous()) {
        throw std::invalid_argument(
            "WhisperAudioEncoder::encode: output must be contiguous BF16 [out_H, out_tokens]");
    }

    auto outer_scope = workspace.scope();
    Tensor x         = workspace.alloc_tensor(DType::BF16, {H, T_cnn});

    // 1. Upload BF16 mel spectrogram -> conv1 (s=1, p=1) + Exact GELU -> conv2 (s=2, p=1) + Exact GELU
    {
        auto stem_scope = workspace.scope();
        Tensor x_mel    = workspace.alloc_tensor(DType::BF16, {M, mel_frames});
        Tensor h1       = workspace.alloc_tensor(DType::BF16, {H, mel_frames});
        ring.upload_bytes(x_mel.memory_span(), mel_bf16.data(), x_mel.bytes(), exec);

        ops::conv1d(x_mel, weights_.conv1_weight, weights_.conv1_bias, h1,
                    ops::Conv1dOptions{.stride = 1, .pad_left = 1, .pad_right = 1, .dilation = 1},
                    exec);
        ops::gelu(h1, h1, ops::GeluMode::Exact, exec);

        ops::conv1d(h1, weights_.conv2_weight, weights_.conv2_bias, x,
                    ops::Conv1dOptions{.stride = 2, .pad_left = 1, .pad_right = 1, .dilation = 1},
                    exec);
        ops::gelu(x, x, ops::GeluMode::Exact, exec);
    }

    // 2. Add Whisper learned positional embeddings [H, T_cnn]
    Tensor pos_slice = weights_.position_embedding.slice(1, 0, T_cnn);
    ops::residual_add(pos_slice, x, exec);

    // 3. 24-layer Whisper Transformer Encoder with block-causal chunk attention
    const ops::AttentionHeadGeometry geom{d_hd, heads, heads};
    const ops::AttentionMathOptions attn_opts{
        .scale             = 1.0F / std::sqrt(static_cast<float>(d_hd)),
        .causal_block_size = static_cast<std::int32_t>(config_.chunk_frames),
    };
    const std::array<std::int32_t, 3> qkv_segs{H, H, H};

    for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const auto& blk = weights_.layers[l];
        // Self-attention sub-layer
        {
            auto attn_scope = workspace.scope();
            Tensor attended = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
            {
                auto qkv_scope = workspace.scope();
                Tensor q_flat  = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
                Tensor k_flat  = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
                Tensor v_flat  = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
                {
                    auto norm_scope = workspace.scope();
                    Tensor h        = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
                    ops::layer_norm(x, blk.self_attn_norm_weight, &blk.self_attn_norm_bias, h, exec,
                                    ops::LayerNormOptions{.epsilon = config_.layer_norm_eps});
                    const std::size_t ws_sz = std::max<std::size_t>(
                        256U, ops::linear_split_workspace_capacity_bytes(
                                  blk.qkv.qtype, blk.qkv.layout, qkv_segs, blk.qkv.k,
                                  blk.qkv_policy, T_cnn, T_cnn, true));
                    WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
                    const std::array<ops::SplitOutputSlice, 3> slices{{
                        {q_flat, 0, H},
                        {k_flat, 0, H},
                        {v_flat, 0, H},
                    }};
                    ops::linear_split(h, blk.qkv, slices, blk.qkv_policy, lin_ws, exec,
                                      &blk.qkv_bias);
                }
                Tensor q              = q_flat.view({d_hd, heads, T_cnn});
                Tensor k              = k_flat.view({d_hd, heads, T_cnn});
                Tensor v              = v_flat.view({d_hd, heads, T_cnn});
                Tensor attended_heads = attended.view({d_hd, heads, T_cnn});
                ops::dense_attention(q, k, v, geom, attended_heads, exec, attn_opts,
                                     /*causal=*/false);
            }
            {
                auto proj_scope = workspace.scope();
                Tensor out_proj = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
                const std::size_t ws_sz = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(
                              blk.output.qtype, blk.output.layout, blk.output.n, blk.output.k,
                              blk.output_policy, T_cnn, T_cnn));
                WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
                ops::linear(attended, blk.output, out_proj, blk.output_policy, lin_ws, exec);
                ops::add_bias(blk.output_bias, out_proj, exec);
                ops::residual_add(out_proj, x, exec);
            }
        }
        // FFN sub-layer
        {
            auto ffn_scope = workspace.scope();
            Tensor h       = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
            Tensor mid     = workspace.alloc_tensor(DType::BF16, {I, T_cnn});
            ops::layer_norm(x, blk.final_norm_weight, &blk.final_norm_bias, h, exec,
                            ops::LayerNormOptions{.epsilon = config_.layer_norm_eps});
            {
                auto l1_scope = workspace.scope();
                const std::size_t ws_sz = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(blk.fc1.qtype, blk.fc1.layout,
                                                               blk.fc1.n, blk.fc1.k, blk.fc1_policy,
                                                               T_cnn, T_cnn));
                WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
                ops::linear(h, blk.fc1, mid, blk.fc1_policy, lin_ws, exec);
            }
            ops::add_bias(blk.fc1_bias, mid, exec);
            ops::gelu(mid, mid, ops::GeluMode::Exact, exec);
            {
                auto l2_scope = workspace.scope();
                const std::size_t ws_sz = std::max<std::size_t>(
                    256U, ops::linear_workspace_capacity_bytes(blk.fc2.qtype, blk.fc2.layout,
                                                               blk.fc2.n, blk.fc2.k, blk.fc2_policy,
                                                               T_cnn, T_cnn));
                WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
                ops::linear(mid, blk.fc2, h, blk.fc2_policy, lin_ws, exec);
            }
            ops::add_bias(blk.fc2_bias, h, exec);
            ops::residual_add(h, x, exec);
        }
    }

    // 4. Final Whisper LayerNorm -> MultiModalProjector (linear1 + ReLU + linear2) -> AvgPool1d(pool_step)
    {
        auto head_scope = workspace.scope();
        Tensor normed   = workspace.alloc_tensor(DType::BF16, {H, T_cnn});
        Tensor proj_mid = workspace.alloc_tensor(DType::BF16, {OH, T_cnn});
        Tensor proj_out = workspace.alloc_tensor(DType::BF16, {OH, T_cnn});
        ops::layer_norm(x, weights_.post_norm_weight, &weights_.post_norm_bias, normed, exec,
                        ops::LayerNormOptions{.epsilon = config_.layer_norm_eps});
        {
            auto l1_scope = workspace.scope();
            const std::size_t ws_sz = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          weights_.proj_linear1.qtype, weights_.proj_linear1.layout,
                          weights_.proj_linear1.n, weights_.proj_linear1.k, weights_.proj1_policy,
                          T_cnn, T_cnn));
            WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
            ops::linear(normed, weights_.proj_linear1, proj_mid, weights_.proj1_policy, lin_ws,
                        exec);
        }
        ops::add_bias(weights_.proj_linear1_bias, proj_mid, exec);
        ops::relu(proj_mid, proj_mid, exec);
        {
            auto l2_scope = workspace.scope();
            const std::size_t ws_sz = std::max<std::size_t>(
                256U, ops::linear_workspace_capacity_bytes(
                          weights_.proj_linear2.qtype, weights_.proj_linear2.layout,
                          weights_.proj_linear2.n, weights_.proj_linear2.k, weights_.proj2_policy,
                          T_cnn, T_cnn));
            WorkspaceArena lin_ws = workspace.sub_arena(ws_sz);
            ops::linear(proj_mid, weights_.proj_linear2, proj_out, weights_.proj2_policy, lin_ws,
                        exec);
        }
        ops::add_bias(weights_.proj_linear2_bias, proj_out, exec);

        ops::mean_pool_columns(proj_out, pool, output, exec);
    }
}

} // namespace ninfer::models::qwen::audio
