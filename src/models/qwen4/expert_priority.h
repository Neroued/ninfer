#pragma once

#include "qwen4/config.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::models::qwen4 {

// Returns the offline-calibrated logical expert priority ranking (highest to lowest)
// for MoE host-offload ExpertCache initialization when available (e.g. 512E Flash Next).
// Empty span indicates uniform default ordering [0..E-1].
[[nodiscard]] std::span<const std::uint32_t> default_expert_priority(const TextConfig& cfg,
                                                                     std::size_t layer) noexcept;

} // namespace ninfer::models::qwen4
