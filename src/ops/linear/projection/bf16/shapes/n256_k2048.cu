#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 2048>;
} // namespace

Bf16Launch select_bf16_n256_k2048(std::int32_t tokens) {
    if (tokens <= 76)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 8, 16>>>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 16, 8>>>;
    if (tokens <= 640) return launch_bf16_mma<StaticK<Bf16A16MmaR32T32K256S3>>;
    if (tokens <= 1024) return launch_bf16_mma<StaticK<Bf16A16MmaR32T32K128S3>>;
    if (tokens <= 1280) return launch_bf16_tma_mma<StaticK<Bf16A16TmaR64T32K64S3>>;
    return launch_bf16_tma_mma<StaticK<Bf16A16TmaR64T64K128S2>>;
}
} // namespace ninfer::ops::detail
