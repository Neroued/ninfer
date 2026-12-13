#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_mma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_a4_mma(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    if (sm12x::maybe_capture_occ(
            nvfp4_a4_mma_kernel<Schedule, true, Epilogue, Output, Nvfp4IdentityRows, false>,
            Schedule::kThreads, linear_mma_shared_bytes<Schedule, Epilogue>)) {
        return;
    }
    const bool use_pdl = !a.a4_prequantized;
    if (!a.a4_prequantized) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Nvfp4ScaleLayout::RowMajor,
                                 a.stream, use_pdl);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Nvfp4ScaleLayout::RowMajor};
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0 ||
        (p.k / Schedule::kBlockK) < Schedule::kStages) {
        throw std::invalid_argument("NVFP4 A4 MMA requires aligned rows, K, and >= Stages K tiles");
    }
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
        auto run = [&]<bool Full, bool Prog>() {
            constexpr auto kernel =
                nvfp4_a4_mma_kernel<Schedule, Full, Epilogue, Output, Nvfp4IdentityRows, Prog>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(a.device_id);
            if constexpr (Prog) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(Schedule::kThreads), static_cast<std::size_t>(bytes), a.stream},
                    kernel, p.x, p.x_scales, p.codes, p.scales, p.rows, p.k, p.alpha, output,
                    epilogue, Nvfp4IdentityRows{}, offset, count));
            } else {
                kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), a.stream>>>(
                    p.x, p.x_scales, p.codes, p.scales, p.rows, p.k, p.alpha, output, epilogue,
                    Nvfp4IdentityRows{}, offset, count);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        const bool full = (count % Schedule::kBlockTokens) == 0;
        if (full && use_pdl) run.template operator()<true, true>();
        else if (full) run.template operator()<true, false>();
        else if (use_pdl) run.template operator()<false, true>();
        else run.template operator()<false, false>();
    });
}

} // namespace

bool dispatch_nvfp4_a4_mma(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    auto go = [&]<class S>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_mma<S>(a, out, ep);
        });
        return true;
    };
    switch (id) {
    case kNvfp4A4Mma_T16_R128_K256:
        return go.template operator()<Nvfp4A4MmaSchedule<16, 128, 256, 1, 4, 2, 1>>();
    case kNvfp4A4Mma_T32_R128_K256:
        return go.template operator()<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>>();
    case kNvfp4A4Mma_T64_R128_K256:
        return go.template operator()<Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T128_R128_K256_S2:
        return go.template operator()<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T128_R128_K256_Res:
        return go.template operator()<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>();
    case kNvfp4A4Mma_T32_R128_K64:
        return go.template operator()<Nvfp4A4MmaSchedule<32, 128, 64, 2, 4, 2, 1>>();
    case kNvfp4A4Mma_T64_R128_K128:
        return go.template operator()<Nvfp4A4MmaSchedule<64, 128, 128, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T16_R64_K512:
        return go.template operator()<Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 2, 2>>();
    case kNvfp4A4Mma_T32_R64_K256:
        return go.template operator()<Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 3, 2>>();
    case kNvfp4A4Mma_T64_R64_K256:
        return go.template operator()<Nvfp4A4MmaSchedule<64, 64, 256, 2, 4, 3, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
