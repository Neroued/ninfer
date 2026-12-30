#pragma once

#include "common/qwen/tts/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/model/audio_synthesizer.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen::tts {

struct EmbeddedVoicePreset {
    std::string name;
    std::vector<std::int32_t> prompt_tokens;
    Tensor prompt_mels_dev{}; // FP32 [80, T_prompt_mel]
    Tensor spk_emb_dev{};     // FP32 [192]
};

// Native C++/CUDA MiniCPM-o 5.5 speech synthesizer:
//   Stage 1: 20-layer BF16 Llama speech code generator (emb_text + L2Norm(projector_semantic(hidden)))
//   Stage 2: FP32 Flow matching (UpsampleConformerEncoderV2 + 10-step CFG=0.7 16-layer DiT)
//   Stage 3: FP32 HiFT vocoder (ConvRNNF0Predictor + SineGen2 + ConvTranspose1d/Snake ResBlocks + iSTFT)
// Zero runtime ONNXRuntime / Python dependencies.
class MiniCpmSpeechSynthesizer final : public model::AudioSynthesizer {
public:
    MiniCpmSpeechSynthesizer(const artifact::Reader& reader, MiniCpmTtsConfig config,
                             std::int32_t device_id);
    ~MiniCpmSpeechSynthesizer() override;

    MiniCpmSpeechSynthesizer(const MiniCpmSpeechSynthesizer&)            = delete;
    MiniCpmSpeechSynthesizer& operator=(const MiniCpmSpeechSynthesizer&) = delete;

    [[nodiscard]] std::vector<std::string> available_voices() const override;
    [[nodiscard]] std::string default_voice() const override;
    [[nodiscard]] std::size_t device_weight_bytes() const noexcept override;

    [[nodiscard]] model::SpeechSynthesisResult
    synthesize(const model::SpeechSynthesisRequest& request) override;

    // Deterministic sub-stage hooks used by GPU numerical verification tests against PyTorch golden refs.
    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>>
    debug_tts_two_step_logits(std::span<const TokenId> text_tokens,
                              std::span<const std::uint16_t> text_hidden_bf16);

    [[nodiscard]] std::vector<float>
    debug_flow_mel(std::span<const std::int32_t> gen_tokens, const std::string& voice,
                   std::span<const float> fixed_noise_c_by_t);

    [[nodiscard]] std::vector<float>
    debug_hift_wav(std::span<const float> mel_80_by_t, std::int32_t t_mel,
                   std::span<const float> override_source_wav = {});

    [[nodiscard]] static std::vector<std::uint8_t>
    encode_wav_pcm16(std::span<const float> samples, std::uint32_t sample_rate);
    [[nodiscard]] static std::vector<std::uint8_t>
    encode_raw_pcm16(std::span<const float> samples);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::mutex mu_;
};

} // namespace ninfer::models::qwen::tts
