#pragma once

#include "shared/sm12x/linear/core/registry.h"

#include <cstdint>

namespace ninfer::ops::sm12x::q6 {

// Exact per-variant CUDA occupancy & shared-memory probes on real compiled symbols.
[[nodiscard]] sm12x::OccLadder probe_q6_small_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q6_sliced_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q6_mma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q6_tma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q6_swiglu_occ(std::uint32_t id);

} // namespace ninfer::ops::sm12x::q6
