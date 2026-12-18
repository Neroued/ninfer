#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

using A4MmaT32R128K256    = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using A4MmaT64R128K256    = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using A4MmaT128R128K256S2 = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using A4MmaT32R128K64     = Nvfp4A4MmaSchedule<32, 128, 64, 2, 4, 2, 1>;
using A4MmaT64R128K128   = Nvfp4A4MmaSchedule<64, 128, 128, 4, 2, 2, 1>;
using A4MmaT16R64K512    = Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 2, 2>;
using A4MmaT32R64K256    = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 3, 2>;
using A4MmaT64R64K256    = Nvfp4A4MmaSchedule<64, 64, 256, 2, 4, 3, 1>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kA4MmaVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S, class Ep>
constexpr int a4_mma_dyn_smem() noexcept {
    constexpr int b = linear_mma_shared_bytes<S, Ep>;
    return (b > 48 * 1024) ? b : 0;
}

template <class S>
sm12x::OccLadder probe_a4_mma_occ() {
    return sm12x::probe_occ_ladder(kA4MmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_mma_kernel<S, Full, BiasEpilogue, ContiguousBf16Output,
                                                Nvfp4IdentityRows, false>),
                        S::kThreads, a4_mma_dyn_smem<S, BiasEpilogue>()};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_mma_kernel<S, Full, ResidualEpilogue, ContiguousBf16Output,
                                                Nvfp4IdentityRows, false>),
                        S::kThreads, a4_mma_dyn_smem<S, ResidualEpilogue>()};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_mma_kernel<S, Full, IdentityEpilogue, SingleSegBf16Output,
                                                Nvfp4IdentityRows, false>),
                        S::kThreads, a4_mma_dyn_smem<S, IdentityEpilogue>()};
            default:
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_mma_kernel<S, Full, IdentityEpilogue, ContiguousBf16Output,
                                                Nvfp4IdentityRows, false>),
                        S::kThreads, a4_mma_dyn_smem<S, IdentityEpilogue>()};
            }
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_mma(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    constexpr int smem_bytes = linear_mma_shared_bytes<Schedule, Epilogue>;
    constexpr int dyn_bytes  = (smem_bytes > 48 * 1024) ? smem_bytes : 0;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        if ((a.n % Schedule::kBlockTokens) == 0) {
            (void)sm12x::maybe_capture_occ(
                nvfp4_a4_mma_kernel<Schedule, true, Epilogue, Output, Nvfp4IdentityRows, false>,
                Schedule::kThreads, dyn_bytes);
        } else {
            (void)sm12x::maybe_capture_occ(
                nvfp4_a4_mma_kernel<Schedule, false, Epilogue, Output, Nvfp4IdentityRows, false>,
                Schedule::kThreads, dyn_bytes);
        }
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
            const int bytes = common::prepare_shared<smem_bytes, kernel>(a.device_id);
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
    case kNvfp4A4Mma_T32_R128_K256:     return go.template operator()<A4MmaT32R128K256>();
    case kNvfp4A4Mma_T64_R128_K256:     return go.template operator()<A4MmaT64R128K256>();
    case kNvfp4A4Mma_T128_R128_K256_S2: return go.template operator()<A4MmaT128R128K256S2>();
    case kNvfp4A4Mma_T32_R128_K64:      return go.template operator()<A4MmaT32R128K64>();
    case kNvfp4A4Mma_T64_R128_K128:      return go.template operator()<A4MmaT64R128K128>();
    case kNvfp4A4Mma_T16_R64_K512:       return go.template operator()<A4MmaT16R64K512>();
    case kNvfp4A4Mma_T32_R64_K256:       return go.template operator()<A4MmaT32R64K256>();
    case kNvfp4A4Mma_T64_R64_K256:       return go.template operator()<A4MmaT64R64K256>();
    default: return false;
    }
}

sm12x::OccLadder probe_nvfp4_a4_mma_occ(std::uint32_t id) {
    switch (id) {
    case kNvfp4A4Mma_T32_R128_K256:     return probe_a4_mma_occ<A4MmaT32R128K256>();
    case kNvfp4A4Mma_T64_R128_K256:     return probe_a4_mma_occ<A4MmaT64R128K256>();
    case kNvfp4A4Mma_T128_R128_K256_S2: return probe_a4_mma_occ<A4MmaT128R128K256S2>();
    case kNvfp4A4Mma_T32_R128_K64:      return probe_a4_mma_occ<A4MmaT32R128K64>();
    case kNvfp4A4Mma_T64_R128_K128:      return probe_a4_mma_occ<A4MmaT64R128K128>();
    case kNvfp4A4Mma_T16_R64_K512:       return probe_a4_mma_occ<A4MmaT16R64K512>();
    case kNvfp4A4Mma_T32_R64_K256:       return probe_a4_mma_occ<A4MmaT32R64K256>();
    case kNvfp4A4Mma_T64_R64_K256:       return probe_a4_mma_occ<A4MmaT64R64K256>();
    default:
        throw std::logic_error("nvfp4 a4_mma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
