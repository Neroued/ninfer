#include "ops/linear/projection/q8/shapes.h"
#include "ops/linear/kernels/q8/q8_instance_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Q8N2048K10240;

template <int Capacity, int Warps, Q8ScaleAccess Access = Q8ScaleAccess::Shared>
using Sliced = Q8A16SlicedKMmaSchedule<Capacity, Warps, 1, 2, Access, Cache::ca, Cache::cg,
                                       Q8ActivationStage::RuntimeActive>;
} // namespace

Q8Launch select_q8_n2048_k10240(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, Sliced<8, 8, Q8ScaleAccess::Direct>>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, Sliced<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, Sliced<16, 8>>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, Sliced<24, 8>>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, Sliced<32, 4>>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, Sliced<40, 4>>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, Sliced<48, 4>>;
    if (tokens <= 256) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
