#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_tma.cuh"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

// Curated A4 SwiGLU schedules (PacketOutput
// instantiated exclusively on these 3 mid/large-T schedules to avoid template bloat):
//   2047: A4 MMA T64_R128_K128   (RowMajor, K % 128 == 0, mid-T + PacketOutput)
//   2051: A4 TMA T128_R128_K256  (Tiled128, K % 256 == 0, mid/large-T + PacketOutput)
//   2052: A4 TMA T256_R128_K256  (Tiled256, K % 256 == 0, large-T + PacketOutput)
// The narrower row panel uses the same packed row-major scales.
using SwigluA4Mma128 = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using SwigluA4Mma64 = Nvfp4A4MmaSchedule<64, 64, 256, 2, 4, 3, 1>;
using SwigluA4Mma = Nvfp4A4MmaSchedule<64, 128, 128, 4, 2, 2, 1>;
using SwigluTma128 = Nvfp4A4TmaMmaSchedule<128, 128, 4, 2, 4, 1, Nvfp4ScaleLayout::Tiled128,
                                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, true>;
using SwigluTma256 = Nvfp4A4TmaMmaSchedule<256, 128, 4, 2, 3, 1, Nvfp4ScaleLayout::Tiled256,
                                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSwigluA4Variants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

template <Nvfp4ScaleLayout Layout>
__global__ void nvfp4_swiglu_zero_pad_scales_kernel(std::uint8_t* __restrict__ scales, int tokens,
                                                    int padded_tokens, int groups_per_row) {
    const std::int64_t total =
        static_cast<std::int64_t>(padded_tokens - tokens) * static_cast<std::int64_t>(groups_per_row);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
             static_cast<std::int64_t>(threadIdx.x);
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x)) {
        const int tok = tokens + static_cast<int>(idx / groups_per_row);
        const int grp = static_cast<int>(idx % groups_per_row);
        scales[swiglu_nvfp4_scale_offset<Layout>(tok, grp, groups_per_row)] = 0;
    }
}

template <class Output>
void maybe_zero_nvfp4_swiglu_pad_scales(const Output& output, cudaStream_t stream) {
    if constexpr (IsNvfp4PacketOutput<Output>::value) {
        if constexpr (Output::kLayout != Nvfp4ScaleLayout::RowMajor) {
            if (output.padded_tokens > output.tokens) {
                const int groups_per_row = output.half_rows >> 4;
                const std::int64_t total =
                    static_cast<std::int64_t>(output.padded_tokens - output.tokens) * groups_per_row;
                const unsigned blocks =
                    static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
                nvfp4_swiglu_zero_pad_scales_kernel<Output::kLayout><<<blocks, 256, 0, stream>>>(
                    output.scales, output.tokens, output.padded_tokens, groups_per_row);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_mma_swiglu(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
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
        throw std::invalid_argument("NVFP4 A4 MMA SwiGLU requires aligned rows, K, >= Stages");
    }
    using Rows = SwiGluTokenMajorMmaRows<Schedule>;
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
        auto run = [&]<bool Full, bool Prog>() {
            constexpr auto kernel =
                nvfp4_a4_mma_kernel<Schedule, Full, Epilogue, Output, Rows, Prog>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(
                    a.device_id);
            if constexpr (Prog) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(Schedule::kThreads), static_cast<std::size_t>(bytes), a.stream},
                    kernel, p.x, p.x_scales, p.codes, p.scales, p.rows, p.k, p.alpha, output,
                    epilogue, Rows{}, offset, count));
            } else {
                kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), a.stream>>>(
                    p.x, p.x_scales, p.codes, p.scales, p.rows, p.k, p.alpha, output, epilogue,
                    Rows{}, offset, count);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        const bool full = (count % Schedule::kBlockTokens) == 0;
        if (full && use_pdl) run.template operator()<true, true>();
        else if (full) run.template operator()<true, false>();
        else if (use_pdl) run.template operator()<false, true>();
        else run.template operator()<false, false>();
    });
    maybe_zero_nvfp4_swiglu_pad_scales(output, a.stream);
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_tma_swiglu_direct(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    const bool use_pdl = !a.a4_prequantized;
    if (use_pdl) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, true);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    using Rows = SwiGluTokenMajorMmaRows<Schedule>;
    launch_nvfp4_a4_tma_paired<Schedule>(p, output, epilogue, a.device_id, a.stream, a.raster,
                                         Rows{}, use_pdl);
    maybe_zero_nvfp4_swiglu_pad_scales(output, a.stream);
}

template <class S>
sm12x::OccLadder probe_swiglu_a4_mma_occ() {
    using Rows = SwiGluTokenMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluA4Variants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep          = SwiGluTokenMajorMmaEpilogue<SwiGluGeneralProduct>;
                constexpr int b   = linear_mma_shared_bytes<S, Ep>;
                constexpr int dyn = (b > 48 * 1024) ? b : 0;
                return {reinterpret_cast<const void*>(
                            nvfp4_a4_mma_kernel<S, Full, Ep, ContiguousBf16Output, Rows, false>),
                        S::kThreads, dyn};
            }
            using Ep          = SwiGluTokenMajorMmaEpilogue<SwiGluPlainProduct>;
            constexpr int b   = linear_mma_shared_bytes<S, Ep>;
            constexpr int dyn = (b > 48 * 1024) ? b : 0;
            return {reinterpret_cast<const void*>(
                        nvfp4_a4_mma_kernel<S, Full, Ep, ContiguousBf16Output, Rows, false>),
                    S::kThreads, dyn};
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_a4_tma_occ() {
    using Rows = SwiGluTokenMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluA4Variants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.epilogue == common::EpilogueMask::Bias) {
            using Ep = SwiGluTokenMajorMmaEpilogue<SwiGluGeneralProduct>;
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    nvfp4_a4_tma_paired_kernel<S, Ep, ContiguousBf16Output, Rows, false>),
                S::kThreads,
                static_cast<int>(sizeof(Nvfp4A4TmaSharedStorage<S, Rows, Ep>))};
        }
        using Ep = SwiGluTokenMajorMmaEpilogue<SwiGluPlainProduct>;
        return std::tuple<const void*, int, int>{
            reinterpret_cast<const void*>(
                nvfp4_a4_tma_paired_kernel<S, Ep, ContiguousBf16Output, Rows, false>),
            S::kThreads,
            static_cast<int>(sizeof(Nvfp4A4TmaSharedStorage<S, Rows, Ep>))};
    });
}

} // namespace

bool dispatch_nvfp4_a4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                              const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;

    auto dispatch_packet_sink = [&]<class LaunchFn>(LaunchFn&& launch) -> bool {
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch(bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch(out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Mxfp8) {
            Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch(out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled128 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled128> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch(out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled256 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled256> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch(out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        return false;
    };

    auto go_a4_mma = [&]() -> bool {
        if ((a.k % SwigluA4Mma::kBlockK) != 0 ||
            (a.k / SwigluA4Mma::kBlockK) < SwigluA4Mma::kStages) {
            return false;
        }
        return dispatch_packet_sink(
            [&](auto out, auto ep) { launch_a4_mma_swiglu<SwigluA4Mma>(a, out, ep); });
    };
    auto go_a4_tma = [&]<class S>() -> bool {
        return dispatch_packet_sink(
            [&](auto out, auto ep) { launch_a4_tma_swiglu_direct<S>(a, out, ep); });
    };

    switch (id) {
    case kNvfp4A4Mma_T64_R128_K256:
        if (pkind != SwiGluPacketKind::None) return false;
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_a4_mma_swiglu<SwigluA4Mma128>(
                a, bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
        });
        return true;
    case kNvfp4A4Mma_T64_R64_K256:
        if (pkind != SwiGluPacketKind::None) return false;
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_a4_mma_swiglu<SwigluA4Mma64>(
                a, bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
        });
        return true;
    case kNvfp4A4Mma_T64_R128_K128: return go_a4_mma();
    case kNvfp4A4Tma_T128_R128_K256: return go_a4_tma.template operator()<SwigluTma128>();
    case kNvfp4A4Tma_T256_R128_K256: return go_a4_tma.template operator()<SwigluTma256>();
    default: return false;
    }
}

sm12x::OccLadder probe_nvfp4_a4_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kNvfp4A4Mma_T64_R128_K256: return probe_swiglu_a4_mma_occ<SwigluA4Mma128>();
    case kNvfp4A4Mma_T64_R64_K256:   return probe_swiglu_a4_mma_occ<SwigluA4Mma64>();
    case kNvfp4A4Mma_T64_R128_K128:  return probe_swiglu_a4_mma_occ<SwigluA4Mma>();
    case kNvfp4A4Tma_T128_R128_K256: return probe_swiglu_a4_tma_occ<SwigluTma128>();
    case kNvfp4A4Tma_T256_R128_K256: return probe_swiglu_a4_tma_occ<SwigluTma256>();
    default:
        throw std::logic_error("nvfp4 a4_swiglu occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
