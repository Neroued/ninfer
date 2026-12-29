#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::model {

struct SpeechSynthesisRequest {
    std::span<const TokenId> text_tokens{};
    // Column-major BF16 [llm_hidden_size, text_tokens.size()] captured at each text token.
    std::span<const std::uint16_t> text_hidden_bf16{};
    std::string voice{};
    std::string format = "wav"; // "wav" | "pcm16"
    std::uint64_t seed = 0;
    float temperature        = 0.8F;
    float top_p              = 0.85F;
    float min_p              = 0.01F;
    std::int32_t top_k       = 25;
    float repetition_penalty = 1.05F;
    std::uint32_t max_speech_tokens = 1500;
};

struct SpeechSynthesisResult {
    std::vector<std::uint8_t> audio_bytes{};
    std::uint32_t sample_rate        = 24000;
    std::uint32_t speech_token_count = 0;
};

// Pure-L2 speech synthesis boundary (hides GPU TTS + Token2wav implementation from L4/L5/apps).
class AudioSynthesizer {
public:
    virtual ~AudioSynthesizer() = default;

    [[nodiscard]] virtual std::vector<std::string> available_voices() const = 0;
    [[nodiscard]] virtual std::string default_voice() const                 = 0;
    [[nodiscard]] virtual std::size_t device_weight_bytes() const noexcept  = 0;

    [[nodiscard]] virtual SpeechSynthesisResult
    synthesize(const SpeechSynthesisRequest& request) = 0;
};

} // namespace ninfer::model
