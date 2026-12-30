#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::audio {

struct WhisperAudioConfig {
    std::uint32_t num_mel_bins         = 80;
    std::uint32_t hidden_size          = 1024;
    std::uint32_t num_hidden_layers    = 24;
    std::uint32_t num_attention_heads  = 16;
    std::uint32_t ffn_dim              = 4096;
    std::uint32_t max_source_positions = 1500;
    std::uint32_t output_hidden_size   = 2048;
    std::uint32_t pool_step            = 5;
    std::uint32_t chunk_frames         = 50; // 1.0s at 50 Hz CNN frame rate (0 => full attention)
    float chunk_length_seconds         = 1.0F;
    bool stream_input                  = true;
    float layer_norm_eps               = 1.0e-5F;

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return num_attention_heads > 0 ? hidden_size / num_attention_heads : 0;
    }

    // Tokens per 1s audio chunk when stream_input == true (e.g. 10 for chunk_length=1.0, pool_step=5).
    [[nodiscard]] std::uint32_t tokens_per_chunk() const noexcept {
        if (chunk_frames == 0U || pool_step == 0U || chunk_frames < pool_step) { return 0U; }
        return (chunk_frames - pool_step) / pool_step + 1U;
    }

    // Maximum pooled audio tokens produced by a single max-length (30s) Whisper segment.
    [[nodiscard]] std::uint32_t max_segment_tokens() const noexcept {
        if (max_source_positions == 0U || pool_step == 0U || max_source_positions < pool_step) {
            return 0U;
        }
        return (max_source_positions - pool_step) / pool_step + 1U;
    }
};

[[nodiscard]] inline std::optional<WhisperAudioConfig>
parse_audio_config(const artifact::Reader& reader) {
    const auto& dir = reader.directory();
    auto it         = dir.components.find("audio");
    if (it == dir.components.end()) { return std::nullopt; }
    const json::Val ac = it->second.config;

    auto opt_u32 = [&](std::string_view key, std::uint32_t fallback) -> std::uint32_t {
        if (auto v = ac.find(key); v.valid() && v.is_uint()) {
            return static_cast<std::uint32_t>(v.as_u64());
        }
        return fallback;
    };
    auto opt_f32 = [&](std::string_view key, float fallback) -> float {
        if (auto v = ac.find(key); v.valid() && v.is_number()) {
            return static_cast<float>(v.as_f64());
        }
        return fallback;
    };
    auto opt_bool = [&](std::string_view key, bool fallback) -> bool {
        if (auto v = ac.find(key); v.valid() && v.is_bool()) { return v.as_bool(); }
        return fallback;
    };

    WhisperAudioConfig cfg{};
    cfg.num_mel_bins         = opt_u32("num_mel_bins", 80U);
    cfg.hidden_size          = opt_u32("d_model", opt_u32("hidden_size", 1024U));
    cfg.num_hidden_layers    = opt_u32("encoder_layers", opt_u32("num_hidden_layers", 24U));
    cfg.num_attention_heads  = opt_u32("encoder_attention_heads", opt_u32("num_attention_heads", 16U));
    cfg.ffn_dim              = opt_u32("encoder_ffn_dim", opt_u32("ffn_dim", 4096U));
    cfg.max_source_positions = opt_u32("max_source_positions", 1500U);
    cfg.output_hidden_size   = opt_u32("output_hidden_size", 2048U);
    cfg.pool_step            = opt_u32("audio_pool_step", opt_u32("pool_step", 5U));
    cfg.chunk_length_seconds = opt_f32("audio_chunk_length", 1.0F);
    cfg.chunk_frames         = opt_u32(
        "chunk_frames",
        cfg.chunk_length_seconds > 0.0F
            ? static_cast<std::uint32_t>(cfg.chunk_length_seconds * 50.0F + 0.5F)
            : 0U);
    cfg.stream_input   = opt_bool("stream_input", true);
    cfg.layer_norm_eps = opt_f32("layer_norm_eps", 1.0e-5F);

    if (cfg.num_mel_bins == 0U || cfg.hidden_size == 0U || cfg.num_hidden_layers == 0U ||
        cfg.num_attention_heads == 0U || (cfg.hidden_size % cfg.num_attention_heads) != 0U ||
        cfg.output_hidden_size == 0U || cfg.pool_step == 0U) {
        throw std::invalid_argument("audio: invalid WhisperAudioConfig dimensions");
    }
    return cfg;
}

} // namespace ninfer::models::qwen::audio
