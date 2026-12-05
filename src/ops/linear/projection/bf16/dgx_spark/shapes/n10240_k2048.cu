#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"

namespace ninfer::ops::detail {
namespace {
template <class S>
using StaticK = Bf16ScheduleInstance<S, 2048>;
using Gemv =
    StaticK<Bf16A16GemvSchedule<8, 4, 1, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Tile8  = StaticK<Bf16A16SlicedKMmaSchedule<32, 8, 8, 64, 2>>;
using Tile16 = StaticK<Bf16A16SlicedKMmaSchedule<32, 16, 4, 128, 2>>;
using Tma32  = StaticK<Bf16A16TmaMmaSchedule<64, 32, 128, 32, 16, 3, 1>>;
using Tma64  = StaticK<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3, 1>>;
using Tma128 = StaticK<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>>;
} // namespace

Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) {
    using Routes = Bf16ContiguousRoutes;
    using Store  = Bf16MmaWarpStoreEpilogue;
    if (tokens == 1) return Routes::gemv<Gemv>();
    if (tokens <= 8) return Routes::sliced<Tile8>();
    if (tokens <= 16) return Routes::sliced<Tile16>();
    if (tokens <= 32) return Routes::tma<Tma32, Store>();
    if (tokens <= 64) return Routes::tma<Tma64, Store>();
    return Routes::tma<Tma128, Store>();
}
} // namespace ninfer::ops::detail
