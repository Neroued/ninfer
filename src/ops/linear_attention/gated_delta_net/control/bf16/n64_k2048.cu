#include "ops/linear_attention/gated_delta_net/control/kernels/mma_launch.cuh"
#include "ops/linear_attention/gated_delta_net/control/kernels/gemv.cuh"
#include "core/platform.h"

namespace ninfer::ops::detail::gdn_control {
namespace {
template <int Columns, int Threads>
void launch_tiled_gemv(const Inputs& in, GdnControlOutputs out, cudaStream_t stream) {
    const int columns = in.x.ne[1];
    const dim3 grid(64, (columns + Columns - 1) / Columns);
    tiled_gemv_kernel<32, 2048, Columns, Threads><<<grid, Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in.x.data), static_cast<const __nv_bfloat16*>(in.a),
        static_cast<const __nv_bfloat16*>(in.b), static_cast<const float*>(in.a_log.data),
        static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
        static_cast<float*>(out.beta.data), columns);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_n64_k2048(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    if (plan.kernel == Kernel::TiledGemv) {
#if NINFER_TARGET_SPARK
        if (plan.tile_cols == 2) return launch_tiled_gemv<2, 128>(in, out, e.stream());
#endif
        return launch_tiled_gemv<1, 256>(in, out, e.stream());
    }
    using Geometry = MmaGeometry<32, 2048, 64>;
#if NINFER_TARGET_SPARK
    if (plan.tile_cols == 32) {
        if (!launch_mma<MmaGeometry<32, 2048, 32>, 16, 4>(in, out, scratch, e))
            (void)launch_mma<Geometry, 1>(in, out, {}, e);
        return;
    }
    if (plan.tile_cols == 128) {
        using Wide = MmaGeometry<32, 2048, 128>;
        if (plan.split_k == 1) {
            (void)launch_mma<Wide, 1>(in, out, {}, e);
        } else if (!launch_mma<Wide, 2>(in, out, scratch, e)) {
            (void)launch_mma<Wide, 1>(in, out, {}, e);
        }
        return;
    }
#endif
    bool launched = false;
    switch (plan.split_k) {
    case 16:
        launched = launch_mma<Geometry, 16>(in, out, scratch, e);
        break;
    case 8:
        launched = launch_mma<Geometry, 8>(in, out, scratch, e);
        break;
    case 4:
        launched = launch_mma<Geometry, 4>(in, out, scratch, e);
        break;
    case 2:
        launched = launch_mma<Geometry, 2>(in, out, scratch, e);
        break;
    case 1:
        launched = launch_mma<Geometry, 1>(in, out, {}, e);
        break;
    default:
        throw std::logic_error("gdn_control: invalid 64x2048 plan");
    }
    if (!launched) (void)launch_mma<Geometry, 1>(in, out, {}, e);
}

bool launch_norm_n64_k2048(const Inputs& in, const Norm& norm, GdnControlOutputs out, NormPlan plan,
                           Scratch scratch, CudaExecutionView e) {
    using Geometry = MmaGeometry<32, 2048, 64>;
    switch (plan.capacity) {
    case 6:
        return launch_mma<Geometry, 32, 8, true, 6>(in, out, scratch, e, &norm);
    case 8:
        return launch_mma<Geometry, 32, 8, true, 8>(in, out, scratch, e, &norm);
    case 12:
        return launch_mma<Geometry, 32, 8, true, 12>(in, out, scratch, e, &norm);
    case 16:
        return launch_mma<Geometry, 32, 8, true, 16>(in, out, scratch, e, &norm);
    }
    throw std::logic_error("gdn_control: invalid normalized column capacity");
}
} // namespace ninfer::ops::detail::gdn_control
