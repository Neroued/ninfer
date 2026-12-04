#include "ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/n12288_k2048.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace {

using Output     = LinearBf16SegmentedOutput<kChannels, kValueRows>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2, Fp8MmaRaster::RowFast>;
using Tma64x256  = Fp8A8TmaMmaSchedule<64, 256, 128, 2, 4, 2, 1, Fp8MmaRaster::RowFast>;
using Tma128x128 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Tma128x256 = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1, Fp8MmaRaster::RowFast>;

template <class Schedule>
void project(const Fp8A8Operands& operands, Output output, cudaStream_t stream) {
    using Instance = Fp8ScheduleInstance<Schedule, kInputRows>;
    if constexpr (Schedule::kTmaSwizzle)
        launch_fp8_a8_tma_mma<Instance>(operands, output, LinearIdentityEpilogue{}, stream);
    else
        launch_fp8_a8_mma<Instance>(operands, output, LinearIdentityEpilogue{}, stream);
}

using Launcher = void (*)(const Fp8A8Operands&, Output, cudaStream_t);

Launcher select_projection(int columns) {
    if (columns <= 31) return project<Fp8A8T32R128K128>;
    if (columns <= 48) return project<Fp8A8T16R128K128>;
    if (columns <= 128) return project<Tma64x128>;
    if (columns <= 192) return project<Tma64x256>;
    if (columns <= 640) return project<Tma128x128>;
    return project<Tma128x256>;
}
} // namespace

void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_fp8_a8_quantize(x, weight, workspace, stream);
    select_projection(x.ne[1])(
        fp8_a8_operands(weight, workspace, x.ne[1]),
        {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
