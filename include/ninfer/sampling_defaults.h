#pragma once

#include <cstdint>

namespace ninfer {

struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;

    friend constexpr bool operator==(SamplingPreset, SamplingPreset) noexcept = default;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking{};
    SamplingPreset non_thinking{};
    bool has_presets = false;

    friend constexpr bool operator==(ModelSamplingDefaults,
                                     ModelSamplingDefaults) noexcept = default;
};

} // namespace ninfer
