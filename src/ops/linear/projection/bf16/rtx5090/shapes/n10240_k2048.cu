#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"

namespace ninfer::ops::detail {
namespace {
template <class S>
using StaticK = Bf16ScheduleInstance<S, 2048>;

using Gemv =
    StaticK<Bf16A16GemvSchedule<4, 1, 2, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Sliced16 = StaticK<Bf16A16SlicedKMmaSchedule<64, 16, 4, 64, 2>>;
using Tma16    = StaticK<Bf16A16TmaMmaSchedule<128, 16, 64, 16, 16, 4, 1, Bf16MmaRaster::RowFast>>;
using Tma32    = StaticK<Bf16A16TmaMmaSchedule<128, 32, 64, 16, 16, 4, 1, Bf16MmaRaster::RowFast>>;
using Tma48    = StaticK<Bf16A16TmaMmaSchedule<128, 48, 128, 32, 16, 2, 1>>;
using Tma64WideK = StaticK<Bf16A16TmaMmaSchedule<128, 64, 128, 32, 32, 2, 1>>;
using Tma80      = StaticK<Bf16A16TmaMmaSchedule<128, 80, 64, 32, 16, 2, 2>>;
using Tma96 = StaticK<Bf16A16TmaMmaSchedule<128, 96, 64, 32, 32, 3, 1, Bf16MmaRaster::Grouped, 8>>;
using Tma96SmallRows =
    StaticK<Bf16A16TmaMmaSchedule<64, 96, 64, 32, 24, 2, 2, Bf16MmaRaster::Grouped, 4>>;
using Tma64 = StaticK<Bf16A16TmaMmaSchedule<128, 64, 64, 64, 32, 2, 1, Bf16MmaRaster::Grouped, 4>>;
} // namespace

Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) {
    using Routes = Bf16ContiguousRoutes;
    using Store  = Bf16MmaWarpStoreEpilogue;
    if (tokens == 1) return Routes::gemv<Gemv>();
    if (tokens <= 16) return Routes::sliced<Sliced16>();
    if (tokens <= 32) return Routes::tma<Tma16, Store>();
    if (tokens <= 64) return Routes::tma<Tma32, Store>();
    if (tokens <= 96) return Routes::tma<Tma48, Store>();
    if (tokens <= 128) return Routes::tma<Tma64WideK, Store>();
    if (tokens <= 160) return Routes::tma<Tma80, Store>();
    if (tokens <= 192) return Routes::tma<Tma96, Store>();
    if (tokens > 256 && tokens <= 288) return Routes::tma<Tma96SmallRows, Store>();
    if (tokens > 288 && tokens <= 320) return Routes::tma<Tma80, Store>();
    return Routes::tma<Tma64, Store>();
}
} // namespace ninfer::ops::detail
