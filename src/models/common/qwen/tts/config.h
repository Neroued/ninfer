#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/json/json.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen::tts {

struct MiniCpmTtsConfig {
    std::uint32_t hidden_size            = 768;
    std::uint32_t intermediate_size      = 3072;
    std::uint32_t num_hidden_layers      = 20;
    std::uint32_t num_attention_heads    = 12;
    std::uint32_t num_key_value_heads    = 12;
    std::uint32_t max_position_embeddings = 4096;
    float rms_norm_eps                   = 1.0e-6F;
    float rope_theta                     = 10000.0F;
    std::uint32_t llm_dim                = 2048;
    std::uint32_t num_text_tokens        = 248144;
    std::uint32_t num_audio_tokens       = 6562;
    std::uint32_t padded_audio_tokens    = 6592;
    TokenId audio_bos_token_id           = 248100;
    TokenId text_eos_token_id            = 248101;
    TokenId tts_bos_token_id             = 248100;
    TokenId tts_eos_token_id             = 248101;
    std::uint32_t sample_rate            = 24000;
    std::uint32_t flow_n_timesteps       = 10;
    float flow_cfg_rate                  = 0.7F;
    std::uint32_t flow_encoder_layers    = 6;
    std::uint32_t flow_up_encoder_layers = 4;
    std::uint32_t flow_dit_depth         = 16;
    std::vector<std::string> voices{};
    std::string default_voice{};

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return num_attention_heads > 0 ? hidden_size / num_attention_heads : 0;
    }

    [[nodiscard]] std::int32_t eos_audio_token() const noexcept {
        return static_cast<std::int32_t>(num_audio_tokens - 1U);
    }
};

[[nodiscard]] inline std::optional<MiniCpmTtsConfig>
parse_tts_config(const artifact::Reader& reader) {
    const auto& dir = reader.directory();
    auto it         = dir.components.find("tts");
    if (it == dir.components.end()) { return std::nullopt; }
    const json::Val tc = it->second.config;

    auto opt_u32 = [&](std::string_view key, std::uint32_t fallback) -> std::uint32_t {
        if (auto v = tc.find(key); v.valid() && v.is_uint()) {
            return static_cast<std::uint32_t>(v.as_u64());
        }
        return fallback;
    };
    auto opt_f32 = [&](std::string_view key, float fallback) -> float {
        if (auto v = tc.find(key); v.valid() && v.is_number()) {
            return static_cast<float>(v.as_f64());
        }
        return fallback;
    };

    MiniCpmTtsConfig cfg{};
    cfg.hidden_size             = opt_u32("hidden_size", 768U);
    cfg.intermediate_size       = opt_u32("intermediate_size", 3072U);
    cfg.num_hidden_layers       = opt_u32("num_hidden_layers", 20U);
    cfg.num_attention_heads     = opt_u32("num_attention_heads", 12U);
    cfg.num_key_value_heads     = opt_u32("num_key_value_heads", 12U);
    cfg.max_position_embeddings = opt_u32("max_position_embeddings", 4096U);
    cfg.rms_norm_eps            = opt_f32("rms_norm_eps", 1.0e-6F);
    cfg.rope_theta              = opt_f32("rope_theta", 10000.0F);
    cfg.llm_dim                 = opt_u32("llm_dim", 2048U);
    cfg.num_text_tokens         = opt_u32("num_text_tokens", 248144U);
    cfg.num_audio_tokens        = opt_u32("num_audio_tokens", 6562U);
    cfg.padded_audio_tokens     = opt_u32("padded_audio_tokens", 6592U);
    cfg.audio_bos_token_id      = static_cast<TokenId>(opt_u32("audio_bos_token_id", 248100U));
    cfg.text_eos_token_id       = static_cast<TokenId>(opt_u32("text_eos_token_id", 248101U));
    cfg.tts_bos_token_id        = static_cast<TokenId>(opt_u32("tts_bos_token_id", 248100U));
    cfg.tts_eos_token_id        = static_cast<TokenId>(opt_u32("tts_eos_token_id", 248101U));
    cfg.sample_rate             = opt_u32("sample_rate", 24000U);
    cfg.flow_n_timesteps        = opt_u32("flow_n_timesteps", 10U);
    cfg.flow_cfg_rate           = opt_f32("flow_cfg_rate", 0.7F);
    cfg.flow_encoder_layers     = opt_u32("flow_encoder_layers", 6U);
    cfg.flow_up_encoder_layers  = opt_u32("flow_up_encoder_layers", 4U);
    cfg.flow_dit_depth          = opt_u32("flow_dit_depth", 16U);

    if (auto vs = tc.find("voices"); vs.valid() && vs.is_array()) {
        for (const auto& entry : vs.array()) {
            if (entry.is_string() && !entry.as_string().empty()) {
                cfg.voices.emplace_back(entry.as_string());
            }
        }
    }
    if (auto dv = tc.find("default_voice"); dv.valid() && dv.is_string()) {
        cfg.default_voice = std::string(dv.as_string());
    }
    if (cfg.default_voice.empty() && !cfg.voices.empty()) { cfg.default_voice = cfg.voices.front(); }

    if (cfg.hidden_size == 0U || cfg.num_hidden_layers == 0U || cfg.num_attention_heads == 0U ||
        cfg.num_attention_heads != cfg.num_key_value_heads ||
        (cfg.hidden_size % cfg.num_attention_heads) != 0U || cfg.num_audio_tokens < 2U ||
        cfg.padded_audio_tokens < cfg.num_audio_tokens || cfg.voices.empty()) {
        throw std::invalid_argument("tts: invalid MiniCpmTtsConfig");
    }
    return cfg;
}

} // namespace ninfer::models::qwen::tts
