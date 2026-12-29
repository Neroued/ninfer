#pragma once

#include "ninfer/media/decode.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::media::audio {

inline constexpr std::uint32_t kWhisperSampleRate     = 16'000U;
inline constexpr std::int32_t kWhisperNumMels         = 80;
inline constexpr std::int32_t kWhisperFftSize         = 400;
inline constexpr std::int32_t kWhisperHopLength       = 160;
inline constexpr std::size_t kWhisperChunkMaxSamples  = 30U * kWhisperSampleRate; // 480,000 samples (30s)

struct DecodedAudio {
    std::vector<float> samples; // Mono float32 PCM normalized to [-1, 1]
    std::uint32_t sample_rate = kWhisperSampleRate;
};

// Column-major Whisper 80-bin Log-Mel spectrogram [num_mels, frames]:
// element (m, t) is stored at data[t * num_mels + m], matching NInfer's [C, T] tensor convention.
struct WhisperLogMel {
    std::vector<float> data;
    std::int32_t num_mels = kWhisperNumMels;
    std::int32_t frames   = 0;
};

// Decode compressed audio (WAV, MP3, FLAC, OGG, M4A, etc.) or an audio-bearing container
// into mono float32 PCM resampled to target_sample_rate (default 16 kHz).
// Throws media::decode::Error on empty/invalid audio, missing audio stream, or budget overflow.
[[nodiscard]] DecodedAudio decode_audio_pcm(std::span<const std::uint8_t> bytes,
                                            const decode::Policy& policy = {},
                                            std::uint32_t target_sample_rate = kWhisperSampleRate);

// Attempt to decode the audio track of a media container (e.g. MP4/MKV video).
// Returns std::nullopt when the container has no audio stream; throws Error on budget overflow
// or corrupt container/stream.
[[nodiscard]] std::optional<DecodedAudio>
try_decode_audio_track(std::span<const std::uint8_t> bytes, const decode::Policy& policy = {},
                       std::uint32_t target_sample_rate = kWhisperSampleRate);

// Compute Whisper-compatible 80-bin Slaney Log-Mel spectrogram for a <= 30s 16 kHz mono PCM clip.
// Matches transformers.WhisperFeatureExtractor(padding="max_length")[:, :ceil(N/160)] to < 1e-5.
[[nodiscard]] WhisperLogMel compute_whisper_log_mel_80(std::span<const float> pcm_16k);

// Compute Whisper mel frame count, post-conv2 CNN frame count, and post-pool audio token count
// for a single <= 30s audio segment of sample_count samples at 16 kHz.
[[nodiscard]] inline std::int32_t whisper_mel_frames(std::size_t sample_count) noexcept {
    if (sample_count == 0U) { return 0; }
    return static_cast<std::int32_t>((sample_count + kWhisperHopLength - 1U) / kWhisperHopLength);
}

[[nodiscard]] inline std::int32_t whisper_cnn_frames(std::int32_t mel_frames) noexcept {
    if (mel_frames <= 0) { return 0; }
    return (mel_frames - 1) / 2 + 1;
}

[[nodiscard]] inline std::int32_t whisper_audio_tokens(std::size_t sample_count,
                                                       std::int32_t pool_step = 5) noexcept {
    const std::int32_t cnn = whisper_cnn_frames(whisper_mel_frames(sample_count));
    if (pool_step <= 0 || cnn < pool_step) { return 0; }
    return (cnn - pool_step) / pool_step + 1;
}

} // namespace ninfer::media::audio
