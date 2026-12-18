#pragma once

#include "shared/sm12x/linear/core/module.h"

#include <cstdint>

namespace ninfer::ops::sm12x::mxfp8 {

sm12x::OccLadder probe_mxfp8_swiglu_occ(std::uint32_t id);
sm12x::OccLadder probe_mxfp8_tma_swiglu_occ(std::uint32_t id);

} // namespace ninfer::ops::sm12x::mxfp8
