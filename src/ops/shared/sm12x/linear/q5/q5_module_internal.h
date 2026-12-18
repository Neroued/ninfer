#pragma once

#include "shared/sm12x/linear/core/registry.h"

#include <cstdint>

namespace ninfer::ops::sm12x::q5 {

// Exact per-variant CUDA occupancy & dynamic shared-memory probes on real compiled symbols.
[[nodiscard]] sm12x::OccLadder probe_q5_small_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q5_sliced_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q5_mma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q5_tma_occ(std::uint32_t id);
[[nodiscard]] sm12x::OccLadder probe_q5_swiglu_occ(std::uint32_t id);

} // namespace ninfer::ops::sm12x::q5
