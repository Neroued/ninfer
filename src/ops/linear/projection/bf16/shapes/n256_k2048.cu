#include "core/platform.h"
#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 2048>;
} // namespace

Bf16Launch select_bf16_n256_k2048(std::int32_t tokens) {
    constexpr int kSmallLimit = NINFER_TARGET_SPARK ? 24 : 76;
    if (tokens <= kSmallLimit)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 8, 16>>>;
#if NINFER_TARGET_SPARK
    if (tokens <= 64)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 16, 8>>>;
    if (tokens <= 128)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 32, 4>>>;
#else
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 16, 8>>>;
    if (tokens <= 640) return launch_bf16_mma<StaticK<Bf16A16MmaR32T32K256S3>>;
    if (tokens <= 1024) return launch_bf16_mma<StaticK<Bf16A16MmaR32T32K128S3>>;
#endif
    if (tokens <= 1280) return launch_bf16_tma_mma<StaticK<Bf16A16TmaR64T32K64S3>>;
    return launch_bf16_tma_mma<StaticK<Bf16A16TmaR64T64K128S2>>;
}
} // namespace ninfer::ops::detail
