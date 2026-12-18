#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q8/q8_a16_gemv.cuh"
#include "shared/sm12x/linear/q8/q8_a16_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_simt.cuh"
#include "shared/sm12x/linear/q8/q8_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma_k32.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma_prefetch.cuh"

namespace ninfer::ops::sm12x::q8 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_q8_gemv_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                           cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.tokens > Schedule::kBlockTokens || operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 GEMV SwiGLU requires tokens <= capacity and K % 8 == 0");
    }
    const int half_rows = operands.rows / 2;
    constexpr int kHalfR = Schedule::kBlockRows / 2;
    const auto launch = [&]<bool FullRows>() {
        q8_a16_gemv_kernel<Schedule, FullRows, Output, Epilogue, true>
            <<<common::div_up(half_rows, kHalfR), Schedule::kThreads, 0, stream>>>(operands, output,
                                                                                   epilogue);
        CUDA_CHECK(cudaGetLastError());
    };
    if ((half_rows % kHalfR) == 0) launch.template operator()<true>();
    else launch.template operator()<false>();
}

template <class Schedule, bool Full, bool FullK, class Output, class Epilogue>
void launch_q8_simt_swiglu_slice(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                                 int token_begin, int tokens, cudaStream_t stream) {
    constexpr int kHalfR = Schedule::kBlockRows / 2;
    const dim3 grid(common::div_up(operands.rows / 2, kHalfR),
                    common::div_up(tokens, Schedule::kBlockTokens));
    const auto* x = operands.x + static_cast<std::int64_t>(token_begin) * operands.k;
    q8_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, false, false, true>
        <<<grid, Schedule::kThreads, 0, stream>>>(x, operands.codes, operands.scales, output,
                                                  epilogue, operands.rows, operands.k, tokens,
                                                  operands.padded_k, token_begin);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_simt_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                           cudaStream_t stream) {
    validate_q8_operands(operands);
    constexpr int W      = Schedule::kWarpsPerRow;
    constexpr int kHalfR = Schedule::kBlockRows / 2;
    const int half_rows  = operands.rows / 2;
    const bool full_k    = !Schedule::kPredicated && operands.k % 64 == 0 &&
                           (operands.k / 64) % W == 0 &&
                           (operands.k / 32 / W) % Schedule::kGroupsPerWarpStage == 0;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const bool full = !Schedule::kPredicated && (half_rows % kHalfR) == 0 &&
                              (count % Schedule::kBlockTokens) == 0;
            if (full && full_k)
                launch_q8_simt_swiglu_slice<Schedule, true, true>(operands, output, epilogue,
                                                                  offset, count, stream);
            else if (full)
                launch_q8_simt_swiglu_slice<Schedule, true, false>(operands, output, epilogue,
                                                                   offset, count, stream);
            else if (full_k)
                launch_q8_simt_swiglu_slice<Schedule, false, true>(operands, output, epilogue,
                                                                   offset, count, stream);
            else
                launch_q8_simt_swiglu_slice<Schedule, false, false>(operands, output, epilogue,
                                                                    offset, count, stream);
        });
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_sliced_k_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                               int dev, cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 sliced-K SwiGLU requires K aligned to 8");
    }
    const SwiGluSlicedK8Rows row_policy{operands.rows / 2};
    common::for_each_token_slice(
        operands.tokens, Schedule::kTokenCapacity, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows / 2, 8),
                            common::div_up(count, Schedule::kTokenCapacity));
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_sliced_k_mma_kernel<Schedule, Full, Output, Epilogue, SwiGluSlicedK8Rows>;
                const int shared = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(
                    operands, output, epilogue, row_policy, offset);
                CUDA_CHECK(cudaGetLastError());
            };
            if ((operands.rows % 16) == 0 && operands.k == operands.padded_k &&
                (operands.k % Schedule::kBlockK) == 0) {
                launch.template operator()<true>();
            } else {
                launch.template operator()<false>();
            }
        });
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_mma_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                          int dev, cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q8 MMA SwiGLU requires K % 8 == 0 and padded_k % BlockK == 0");
    }
    using RowPolicy = SwiGluRowMajorMmaRows<Schedule>;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows / 2, RowPolicy::kOutputRowsPerCta),
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full, bool FullK>() {
                constexpr auto kernel =
                    q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>;
                const int shared =
                    common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel,
                                           true>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(
                    operands, output, epilogue, RowPolicy{}, offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (!Schedule::kPredicated && (operands.rows % Schedule::kBlockRows) == 0 &&
                (count % Schedule::kBlockTokens) == 0 && operands.k == operands.padded_k &&
                (operands.padded_k % 256) == 0) {
                launch.template operator()<true, true>();
            } else if (operands.k == operands.padded_k) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        });
}

} // namespace

bool dispatch_q8_swiglu(std::uint32_t id, const Q8LaunchArgs& a, float clamp_limit,
                        const SwiGluPacketDesc* pkt) {
    if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
    const std::int32_t half_rows = a.rows / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};

    auto go_gemv = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_gemv_swiglu<S>(ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                     a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_simt_swiglu<S>(ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                     a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<S>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id, a.stream);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_mma_swiglu<S>(ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                    a.device_id, a.stream);
        });
        return true;
    };
    auto go_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_a16_tma_mma<S, SwiGluRowMajorMmaRows<S>>(
                ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream, 0,
                static_cast<int>(a.raster.order), std::max<int>(1, a.raster.group_size));
        });
        return true;
    };
    auto go_k32 = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_a16_tma_k32<S, SwiGluRowMajorMmaRows<S>>(
                ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                S::kStaticK ? -1 : static_cast<int>(a.raster.order),
                std::max<int>(1, a.raster.group_size), nullptr, nullptr);
        });
        return true;
    };
    auto go_pref = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_a16_tma_prefetch<S, SwiGluRowMajorMmaRows<S>>(
                ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                static_cast<int>(a.raster.order), std::max<int>(1, a.raster.group_size), nullptr,
                nullptr);
        });
        return true;
    };

    switch (id) {
    case kQ8Gemv_R4_W1: return go_gemv.template operator()<Q8A16GemvSchedule<4, 1, 2, 0, 8>>();
    case kQ8Gemv_R4_W2: return go_gemv.template operator()<Q8A16GemvSchedule<4, 2, 2, 0, 4>>();
    case kQ8Gemv_R4_W4: return go_gemv.template operator()<Q8A16GemvSchedule<4, 4, 2, 0, 4>>();
    case kQ8Gemv_R8_W1: return go_gemv.template operator()<Q8A16GemvSchedule<8, 1, 2, 0, 8>>();
    case kQ8Gemv_R2_W8: return go_gemv.template operator()<Q8A16GemvSchedule<2, 8, 2, 0, 4>>();

    case kQ8Simt_R4_T2_W2:
        return go_simt.template operator()<Q8A16SimtSchedule<4, 2, 2, 16, 2, Cache::cg, 2>>();
    case kQ8Simt_R4_T4_W2:
        return go_simt.template operator()<Q8A16SimtSchedule<4, 4, 2, 16, 2, Cache::cg, 2>>();
    case kQ8Simt_R8_T4_W1:
        return go_simt.template operator()<Q8A16SimtSchedule<8, 4, 1, 32, 2, Cache::cg, 1>>();
    case kQ8Simt_R8_T8_W1:
        return go_simt.template operator()<Q8A16SimtSchedule<8, 8, 1, 32, 2, Cache::cg, 1>>();

    case kQ8Sliced_T8_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T8_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T8_KW16:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 16, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T16_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            16, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T16_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T24_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T24_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            24, 8, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T32_KW4:
        if (a.k == 4096) {
            return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
                32, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero, 4096>>();
        }
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T32_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            32, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::RuntimeActive>>();
    case kQ8Sliced_T40_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T48_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            48, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();

    case kQ8Mma_Fallback_Pred:
        return go_mma.template operator()<Q8A16MmaSchedule<
            32, 32, 64, 16, 16, 2, 2, Q8MmaFragmentPipeline::PingPong,
            Cache::cg, Cache::cg, Cache::ca, true>>();
    case kQ8Mma_32x32_K128:
        return go_mma.template operator()<Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>>();
    case kQ8Mma_32x64_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>();
    case kQ8Mma_48x64_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<48, 64, 64, 16, 32, 1, 2>>();
    case kQ8Mma_64x48_K128:
        return go_mma.template operator()<Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>>();
    case kQ8Mma_64x64_K128:
        return go_mma.template operator()<Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>();
    case kQ8Mma_64x96_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    case kQ8Mma_64x128_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<
            64, 128, 64, 64, 16, 2, 2, Q8MmaFragmentPipeline::PingPong,
            Cache::cg, Cache::cg, Cache::cg>>();
    case kQ8Mma_128x64_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>();
    case kQ8Mma_128x80_K64:
        return go_mma.template operator()<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>();

    case kQ8Tma_32x64_K128:
        if (a.k == 4096) {
            return go_tma.template operator()<Q8A16TmaMmaSchedule<
                32, 64, 32, 16, 1, 8, 4096, 128, true, true, true>>();
        }
        return go_tma.template operator()<Q8A16TmaMmaSchedule<32, 64, 16, 16, 2, 0, 0, 128>>();
    case kQ8Tma_64x32_K64:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 0, 64, true, true, true, true>>();
    case kQ8Tma_64x64_K64:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 0, 64, false, false, true>>();
    case kQ8Tma_64x64_K128:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 64, 32, 32, 1, 8, 0, 128, true, true, true>>();
    case kQ8Tma_64x96_K64:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 0, 64, false, false, true>>();
    case kQ8Tma_64x128_K64:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 0, 64, true, true, true>>();
    case kQ8Tma_64x128_K128:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<64, 128, 32, 32, 1, 8, 0, 128, true, true, true>>();
    case kQ8Tma_128x64_K64:
        return go_tma.template operator()<Q8A16TmaMmaSchedule<128, 64, 64, 16, 2, 8, 0, 64, true, true, true>>();

    case kQ8TmaK32_128x128_R8:
        return go_k32.template operator()<Q8A16TmaK32Schedule<8, 0, false>>();
    case kQ8TmaK32_128x128_R8_Bias: {
        // With a full group on both axes the fixed K32 pipeline can
        // traverse 16 adjacent weight stripes without dynamic raster math.
        using Wide = Q8A16TmaK32Schedule<16, 4096, true>;
        if (a.k == Wide::kStaticK && a.rows >= Wide::kRasterRows * Wide::kBlockRows &&
            a.tokens >= Wide::kRasterRows * Wide::kBlockTokens) {
            return go_k32.template operator()<Wide>();
        }
        return go_k32.template operator()<Q8A16TmaK32Schedule<8, 0, true>>();
    }
    case kQ8TmaK32Pref_128x128_R8:
        return go_k32.template operator()<Q8A16TmaK32PrefetchSchedule<8, 0, true, 4, 1, 4>>();
    case kQ8TmaPref_64x128_K64_G2:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 2, 8, 4>>();
    case kQ8TmaPref_32x64_K64:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<32, 64, 32, 16, 4, 0>>();
    case kQ8TmaPref_64x96_K64_G2:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 96, 64, 24, 1, 0, 2>>();
    case kQ8TmaPref_64x128_K64:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
