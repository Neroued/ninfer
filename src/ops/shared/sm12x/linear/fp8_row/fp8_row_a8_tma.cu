#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::fp8_row {

namespace {

using Tma256x96S2  = Fp8A8TmaMmaSchedule<256, 96, 128, 4, 3, 2, 1>;
using Tma256x32S2  = Fp8A8TmaMmaSchedule<256, 32, 128, 4, 1, 2, 1>;
using Tma256x64S2  = Fp8A8TmaMmaSchedule<256, 64, 128, 4, 2, 2, 1>;
using Tma128x32S2  = Fp8A8TmaMmaSchedule<128, 32, 128, 2, 1, 2, 2>;
using Tma128x64S2  = Fp8A8TmaMmaSchedule<128, 64, 128, 2, 2, 2, 2>;
using Tma32x32S3   = Fp8A8TmaMmaSchedule<32, 32, 128, 2, 2, 3, 2>;
using Tma64x64S3   = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
using Tma32x64S3   = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Tma64x128S2  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>;
using Tma64x128S3  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x128S3 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>;
using Tma128x256S2 = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;
using Tma192x128S2 = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
using Tma256x128S2 = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;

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
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.split == common::SplitKMode::Uniform) {
                return {reinterpret_cast<const void*>(
                            fp8_a8_tma_uniform_splitk_kernel<S, Full, false>),
                        S::kThreads, fp8_tma_storage_aligned_bytes<S> + S::kBarrierBytes};
            }
            auto resolve_sched = [&]<bool Tail>() -> std::tuple<const void*, int, int> {
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return {reinterpret_cast<const void*>(
                                fp8_a8_tma_scheduled_kernel<S, Full, ContiguousBf16Output,
                                                            BiasEpilogue, Tail, false>),
                            S::kThreads,
                            fp8_tma_scratch_bytes<S, BiasEpilogue> + S::kBarrierBytes};
                case common::EpilogueMask::Residual:
                    return {reinterpret_cast<const void*>(
                                fp8_a8_tma_scheduled_kernel<S, Full, ContiguousBf16Output,
                                                            ResidualEpilogue, Tail, false>),
                            S::kThreads,
                            fp8_tma_scratch_bytes<S, ResidualEpilogue> + S::kBarrierBytes};
                case common::EpilogueMask::SingleSegSplit:
                    return {reinterpret_cast<const void*>(
                                fp8_a8_tma_scheduled_kernel<S, Full, SingleSegBf16Output,
                                                            IdentityEpilogue, Tail, false>),
                            S::kThreads,
                            fp8_tma_scratch_bytes<S, IdentityEpilogue> + S::kBarrierBytes};
                default:
                    return {reinterpret_cast<const void*>(
                                fp8_a8_tma_scheduled_kernel<S, Full, ContiguousBf16Output,
                                                            IdentityEpilogue, Tail, false>),
                            S::kThreads,
                            fp8_tma_scratch_bytes<S, IdentityEpilogue> + S::kBarrierBytes};
                }
            };
            return v.split == common::SplitKMode::TailWave
                       ? resolve_sched.template operator()<true>()
                       : resolve_sched.template operator()<false>();
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_fp8_row_a8_tma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    auto go_sched = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a8_tma_mma_scheduled<S>(ops, a.sched, out, ep, a.device_id, a.stream,
                                               a.a8_ws.partials, join_pdl);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA8Tma_T256_R96_K128:    return go_sched.template operator()<Tma256x96S2>();
    case kFp8RowA8Tma_T256_R32_K128:    return go_sched.template operator()<Tma256x32S2>();
    case kFp8RowA8Tma_T256_R64_K128:    return go_sched.template operator()<Tma256x64S2>();
    case kFp8RowA8Tma_T128_R32_K128:    return go_sched.template operator()<Tma128x32S2>();
    case kFp8RowA8Tma_T128_R64_K128:    return go_sched.template operator()<Tma128x64S2>();
    case kFp8RowA8Tma_T32_R32_K128:     return go_sched.template operator()<Tma32x32S3>();
    case kFp8RowA8Tma_T64_R64_K128:     return go_sched.template operator()<Tma64x64S3>();
    case kFp8RowA8Tma_T32_R64_K128:     return go_sched.template operator()<Tma32x64S3>();
    case kFp8RowA8Tma_T64_R128_K128_S2: return go_sched.template operator()<Tma64x128S2>();
    case kFp8RowA8Tma_T64_R128_K128_S3: return go_sched.template operator()<Tma64x128S3>();
    case kFp8RowA8Tma_T128_R128_K128:   return go_sched.template operator()<Tma128x128S3>();
    case kFp8RowA8Tma_T128_R256_K128:   return go_sched.template operator()<Tma128x256S2>();
    case kFp8RowA8Tma_T192_R128_K128:   return go_sched.template operator()<Tma192x128S2>();
    case kFp8RowA8Tma_T256_R128_K128:   return go_sched.template operator()<Tma256x128S2>();
    default: return false;
    }
}

sm12x::OccLadder probe_fp8_row_a8_tma_occ(std::uint32_t id) {
    switch (id) {
    case kFp8RowA8Tma_T256_R96_K128:    return probe_tma_occ<Tma256x96S2>();
    case kFp8RowA8Tma_T256_R32_K128:    return probe_tma_occ<Tma256x32S2>();
    case kFp8RowA8Tma_T256_R64_K128:    return probe_tma_occ<Tma256x64S2>();
    case kFp8RowA8Tma_T128_R32_K128:    return probe_tma_occ<Tma128x32S2>();
    case kFp8RowA8Tma_T128_R64_K128:    return probe_tma_occ<Tma128x64S2>();
    case kFp8RowA8Tma_T32_R32_K128:     return probe_tma_occ<Tma32x32S3>();
    case kFp8RowA8Tma_T64_R64_K128:     return probe_tma_occ<Tma64x64S3>();
    case kFp8RowA8Tma_T32_R64_K128:     return probe_tma_occ<Tma32x64S3>();
    case kFp8RowA8Tma_T64_R128_K128_S2: return probe_tma_occ<Tma64x128S2>();
    case kFp8RowA8Tma_T64_R128_K128_S3: return probe_tma_occ<Tma64x128S3>();
    case kFp8RowA8Tma_T128_R128_K128:   return probe_tma_occ<Tma128x128S3>();
    case kFp8RowA8Tma_T128_R256_K128:   return probe_tma_occ<Tma128x256S2>();
    case kFp8RowA8Tma_T192_R128_K128:   return probe_tma_occ<Tma192x128S2>();
    case kFp8RowA8Tma_T256_R128_K128:   return probe_tma_occ<Tma256x128S2>();
    default:
        throw std::logic_error("fp8_row a8_tma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
