#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_tma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

struct Nvfp4A4PartialOutput {
    float* data;
    int tokens;
};

struct Nvfp4A4PartialStore {
    template <class S, bool FullTokens>
    __device__ __forceinline__ void
    finish_tile(Nvfp4A4PartialOutput output, void*,
                float (&accumulators)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                int token_begin, int rows, int tokens) const {
        const int thread = static_cast<int>(threadIdx.x) - S::kProducerThreads;
        const int lane = thread & 31, warp = thread >> 5;
        const int warp_m = warp / S::kWarpsRows, warp_n = warp % S::kWarpsRows;
        const auto plane = static_cast<std::size_t>(blockIdx.z) * rows * output.tokens;
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t0 = token_begin + warp_m * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int row = row_begin + warp_n * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                if (t0 < tokens) {
                    common::store_vec(
                        output.data + plane + static_cast<std::size_t>(t0) * rows + row,
                        make_float2(accumulators[mt][mr][0], accumulators[mt][mr][1]));
                }
                if (t1 < tokens) {
                    common::store_vec(
                        output.data + plane + static_cast<std::size_t>(t1) * rows + row,
                        make_float2(accumulators[mt][mr][2], accumulators[mt][mr][3]));
                }
            }
        }
    }
};

template <class Schedule, class Output, class Epilogue>
void launch_a4_tma_runtime_split(const Nvfp4LaunchArgs& a, int splits, Output output,
                                 Epilogue epilogue) {
    if (sm12x::maybe_capture_occ(
            nvfp4_a4_tma_kernel<Schedule, Nvfp4A4PartialStore, Nvfp4A4PartialOutput,
                                Nvfp4IdentityRows, Nvfp4A4TmaDescriptors, false, true>,
            Schedule::kThreads,
            static_cast<int>(sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Nvfp4A4PartialStore>)))) {
        return;
    }
    const bool use_pdl = !a.a4_prequantized;
    if (use_pdl) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, true);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    validate_nvfp4_operands<Schedule>(p);
    const int total_k256 = p.k / 256;
    const int eff_splits = std::min(splits, total_k256);
    if (eff_splits <= 1) {
        launch_nvfp4_a4_tma_mma<Schedule>(p, output, epilogue, a.device_id, a.stream,
                                          static_cast<int>(a.raster.order),
                                          std::max<int>(1, a.raster.group_size),
                                          Nvfp4IdentityRows{}, use_pdl);
        return;
    }
    const auto needed = nvfp4_a4_split_k_partial_bytes(p.rows, p.tokens, eff_splits);
    if (!a.a4_ws.partials || a.a4_ws.partial_bytes < needed) {
        throw std::invalid_argument("NVFP4 A4 TMA Split-K requires partials workspace");
    }
    const auto descriptors = make_nvfp4_a4_tma_descriptors<Schedule, Nvfp4IdentityRows>(p);
    constexpr int smem =
        sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Nvfp4A4PartialStore>);
    auto run = [&]<bool Pdl>() {
        constexpr auto kernel =
            nvfp4_a4_tma_kernel<Schedule, Nvfp4A4PartialStore, Nvfp4A4PartialOutput,
                                Nvfp4IdentityRows, Nvfp4A4TmaDescriptors, Pdl, true>;
        (void)common::prepare_shared<smem, kernel, true>(a.device_id);
        common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                            static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)),
                            static_cast<unsigned>(eff_splits));
            if constexpr (Pdl) {
                const pdl::LaunchConfig lcfg{grid, dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(smem), a.stream};
                CUDA_CHECK(pdl::launch_dependent(
                    lcfg, kernel, descriptors, p.alpha, Nvfp4A4PartialStore{},
                    Nvfp4A4PartialOutput{a.a4_ws.partials, p.tokens}, offset + count, p.rows, p.k,
                    offset, static_cast<int>(a.raster.order),
                    std::max<int>(1, a.raster.group_size)));
            } else {
                kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(smem), a.stream>>>(
                    descriptors, p.alpha, Nvfp4A4PartialStore{},
                    Nvfp4A4PartialOutput{a.a4_ws.partials, p.tokens}, offset + count, p.rows, p.k,
                    offset, static_cast<int>(a.raster.order),
                    std::max<int>(1, a.raster.group_size));
                CUDA_CHECK(cudaGetLastError());
            }
        });
    };
    if (use_pdl) run.template operator()<true>();
    else run.template operator()<false>();

    common::SplitKPlan sk{};
    sk.mode   = common::SplitKMode::Uniform;
    sk.splits = eff_splits;
    const auto sched = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                             Schedule::kBlockTokens, 256, a.raster, sk);
    launch_split_k_reduce(sched, a.a4_ws.partials, p.rows, p.tokens, Schedule::kBlockRows,
                          Schedule::kBlockTokens, output, epilogue, a.stream);
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_tma_direct(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    if (a.split_k.mode == common::SplitKMode::Uniform && a.split_k.splits > 1 &&
        a.a4_ws.partials != nullptr) {
        launch_a4_tma_runtime_split<Schedule>(a, a.split_k.splits, output, epilogue);
        return;
    }
    const bool use_pdl = !a.a4_prequantized;
    if (use_pdl) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, true);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    launch_nvfp4_a4_tma_mma<Schedule>(p, output, epilogue, a.device_id, a.stream,
                                      static_cast<int>(a.raster.order),
                                      std::max<int>(1, a.raster.group_size),
                                      Nvfp4IdentityRows{}, use_pdl);
}

} // namespace

bool dispatch_nvfp4_a4_tma(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    using Tma128 = Nvfp4A4TmaMmaSchedule<128, 4, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma256 = Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    switch (id) {
    case kNvfp4A4Tma_T128_R128_K256:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_direct<Tma128>(a, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T256_R128_K256:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_direct<Tma256>(a, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T128_R128_K256_SK2:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_runtime_split<Tma128>(a, 2, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T128_R128_K256_SK4:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_runtime_split<Tma128>(a, 4, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T256_R128_K256_SK2:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_runtime_split<Tma256>(a, 2, out, ep);
        });
        return true;
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
