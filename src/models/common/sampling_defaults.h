#pragma once

#include "ninfer/sampling_defaults.h"

#include <string_view>

namespace ninfer::models::common {

// Parses generation_config.json and tokenizer_config.json into authoritative thinking and
// non-thinking sampling presets matching the artifact and chat protocol contract.
[[nodiscard]] ModelSamplingDefaults
parse_qwen_sampling_defaults(std::string_view generation_config_json,
                             std::string_view tokenizer_config_json);

// Architecture-defined sampling presets for Qwen3.5 (matches baseline Qwen3.5 defaults).
[[nodiscard]] ModelSamplingDefaults qwen35_sampling_defaults(bool is_moe) noexcept;

} // namespace ninfer::models::common
