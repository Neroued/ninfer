#pragma once

#include "shared/sm12x/linear/core/registry.h"

#include <cstdint>

namespace ninfer::ops::sm12x::nvfp4 {

// Exact per-variant CUDA occupancy & shared-memory probes on real compiled symbols.
[[nodiscard]] sm12x::OccLadder probe_nvfp4_a16_small_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_nvfp4_a16_mma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_nvfp4_a4_mma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_nvfp4_a4_tma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_nvfp4_swiglu_occ(std::uint32_t id);

} // namespace ninfer::ops::sm12x::nvfp4
