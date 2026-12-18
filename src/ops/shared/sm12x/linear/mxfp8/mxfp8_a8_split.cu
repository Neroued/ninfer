#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

// Legacy SplitVectorBias path retired: all MXFP8 linear_split kernels bind
// single-segment outputs directly via SingleSegTileBind in the unified kernels.
bool dispatch_mxfp8_vector_split(std::uint32_t, const Mxfp8LaunchArgs&) { return false; }

} // namespace ninfer::ops::sm12x::mxfp8
