#pragma once

#include "common/qwen/audio/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/model/sharding.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::qwen::audio {

[[nodiscard]] inline std::string audio_layer_prefix(std::uint32_t layer) {
    return "audio/layers/" + std::to_string(layer) + "/";
}

// Appends Whisper Audio Encoder parameter specs (StageOwned on Stage 0 Vision/Multimodal role)
// and composite QKV bindings.
void register_audio_weight_specs(const artifact::Reader& reader, const WhisperAudioConfig& cfg,
                                 std::vector<model::WeightParamSpec>& out_specs,
                                 artifact::CompositeBindingMap& out_composites);

} // namespace ninfer::models::qwen::audio
