#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

using Tma64x128  = Nvfp4A4TmaMmaSchedule<64, 128, 2, 4, 3, 2, Nvfp4ScaleLayout::RowMajor,
                                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma64x64   = Nvfp4A4TmaMmaSchedule<64, 64, 2, 2, 3, 3, Nvfp4ScaleLayout::RowMajor,
                                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma128x64  = Nvfp4A4TmaMmaSchedule<128, 64, 4, 2, 3, 2, Nvfp4ScaleLayout::Tiled256,
                                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma128x128     = Nvfp4A4TmaMmaSchedule<128, 128, 4, 2, 4, 1, Nvfp4ScaleLayout::Tiled128,
                                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma128x128T256 = Nvfp4A4TmaMmaSchedule<128, 128, 4, 2, 4, 1, Nvfp4ScaleLayout::Tiled256,
                                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma128x128RM   = Nvfp4A4TmaMmaSchedule<128, 128, 4, 2, 4, 1, Nvfp4ScaleLayout::RowMajor,
                                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using Tma256x128 = Nvfp4A4TmaMmaSchedule<256, 128, 4, 2, 3, 1, Nvfp4ScaleLayout::Tiled256,
                                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false>;
using Tma128x256 = Nvfp4A4TmaMmaSchedule<128, 256, 2, 4, 3, 1, Nvfp4ScaleLayout::Tiled256,
                                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 24> kTmaVariants = [] {
    std::array<sm12x::Variant, 24> out{};
    std::size_t idx = 0;
    for (bool full : {true, false}) {
        for (auto sk : {common::SplitKMode::None, common::SplitKMode::Uniform,
                        common::SplitKMode::TailWave}) {
            for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias,
                            common::EpilogueMask::Residual, common::EpilogueMask::SingleSegSplit}) {
                out[idx++] = {full, sk, ep, false, false};
            }
        }
    }
    return out;
}();

template <class S>
sm12x::OccLadder probe_tma_occ() {
    return sm12x::probe_occ_ladder(kTmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.split == common::SplitKMode::Uniform) {
            constexpr int smem = static_cast<int>(
                sizeof(Nvfp4A4TmaSharedStorage<S, Nvfp4IdentityRows, IdentityEpilogue>));
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(nvfp4_a4_tma_uniform_splitk_kernel<S, false>),
                S::kThreads, smem};
        }
        auto resolve_sched = [&]<bool Tail>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_tma_scheduled_kernel<S, ContiguousBf16Output, BiasEpilogue,
                                                          Tail, false>),
                        S::kThreads,
                        static_cast<int>(
                            sizeof(Nvfp4A4TmaSharedStorage<S, Nvfp4IdentityRows, BiasEpilogue>))};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_tma_scheduled_kernel<S, ContiguousBf16Output, ResidualEpilogue,
                                                          Tail, false>),
                        S::kThreads,
                        static_cast<int>(sizeof(
                            Nvfp4A4TmaSharedStorage<S, Nvfp4IdentityRows, ResidualEpilogue>))};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_tma_scheduled_kernel<S, SingleSegBf16Output, IdentityEpilogue,
                                                          Tail, false>),
                        S::kThreads,
                        static_cast<int>(sizeof(
                            Nvfp4A4TmaSharedStorage<S, Nvfp4IdentityRows, IdentityEpilogue>))};
            default:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_tma_scheduled_kernel<S, ContiguousBf16Output, IdentityEpilogue,
                                                          Tail, false>),
                        S::kThreads,
                        static_cast<int>(sizeof(
                            Nvfp4A4TmaSharedStorage<S, Nvfp4IdentityRows, IdentityEpilogue>))};
            }
        };
        return v.split == common::SplitKMode::TailWave
                   ? resolve_sched.template operator()<true>()
                   : resolve_sched.template operator()<false>();
    });
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_tma(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    common::SplitKPlan eff_sk = a.split_k;
    // Legacy launch_nvfp4_kernel_by_id in sm12x_launch.cpp only allocates partials for Uniform
    // Split-K; fall back cleanly to SplitKMode::None when TailWave arrives without partials
    // (unless probing occupancy, where the requested SplitKMode symbol must still be captured).
    if (!sm12x::occ_probe_active() && eff_sk.mode != common::SplitKMode::None &&
        a.a4_ws.partials == nullptr) {
        eff_sk = {};
    }
    const auto sched = make_runtime_schedule(a.m, a.n, a.k, Schedule::kBlockRows,
                                             Schedule::kBlockTokens, 256, a.raster, eff_sk);
    const bool use_pdl = !a.a4_prequantized;
    if (!sm12x::occ_probe_active() && use_pdl) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, true);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    launch_nvfp4_a4_tma_scheduled<Schedule>(p, sched, output, epilogue, a.device_id, a.stream,
                                            a.a4_ws.partials, a.a4_ws.partial_bytes, use_pdl);
}

} // namespace

bool dispatch_nvfp4_a4_tma(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    auto go = [&]<class S>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma<S>(a, out, ep);
        });
        return true;
    };
    switch (id) {
    case kNvfp4A4Tma_T64_R128_K256:       return go.template operator()<Tma64x128>();
    case kNvfp4A4Tma_T64_R64_K256:        return go.template operator()<Tma64x64>();
    case kNvfp4A4Tma_T128_R64_K256:       return go.template operator()<Tma128x64>();
    case kNvfp4A4Tma_T128_R128_K256:      return go.template operator()<Tma128x128>();
    case kNvfp4A4Tma_T128_R128_K256_T256: return go.template operator()<Tma128x128T256>();
    case kNvfp4A4Tma_T128_R128_K256_RM:   return go.template operator()<Tma128x128RM>();
    case kNvfp4A4Tma_T256_R128_K256:      return go.template operator()<Tma256x128>();
    case kNvfp4A4Tma_T128_R256_K256:      return go.template operator()<Tma128x256>();
    default: return false;
    }
}

sm12x::OccLadder probe_nvfp4_a4_tma_occ(std::uint32_t id) {
    switch (id) {
    case kNvfp4A4Tma_T64_R128_K256:       return probe_tma_occ<Tma64x128>();
    case kNvfp4A4Tma_T64_R64_K256:        return probe_tma_occ<Tma64x64>();
    case kNvfp4A4Tma_T128_R64_K256:       return probe_tma_occ<Tma128x64>();
    case kNvfp4A4Tma_T128_R128_K256:      return probe_tma_occ<Tma128x128>();
    case kNvfp4A4Tma_T128_R128_K256_T256: return probe_tma_occ<Tma128x128T256>();
    case kNvfp4A4Tma_T128_R128_K256_RM:   return probe_tma_occ<Tma128x128RM>();
    case kNvfp4A4Tma_T256_R128_K256:      return probe_tma_occ<Tma256x128>();
    case kNvfp4A4Tma_T128_R256_K256:      return probe_tma_occ<Tma128x256>();
    default:
        throw std::logic_error("nvfp4 a4_tma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
