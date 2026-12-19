#include "shared/sm12x/linear/fp8_common/native_raster.h"
#include "shared/sm12x/linear/fp8_common/native_a16.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

using namespace ninfer::ops::sm12x::fp8_native;

namespace {

template <class S, class Operands, class Epilogue>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void
mxfp8_a16_simt_single_seg_kernel(Operands p, Mxfp8SingleSegOutput output, Epilogue epilogue) {
    const int row0 = static_cast<int>(blockIdx.x) * S::kBlockRows;
    const ContiguousBf16Output bound = output.bind(row0);
    const ShiftedContiguousBf16Output shifted{bound.data, bound.ld, -row0};
    native_fp8_a16_simt_body<S>(p, shifted, epilogue, Fp8IdentityRows{}, blockIdx.x,
                                blockIdx.y * S::kBlockTokens);
    pdl::trigger_dependents();
}

template <class S, class Input, class Scale, class Epilogue>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void
mxfp8_a16_sliced_k_single_seg_kernel(const Input* __restrict__ x,
                                     const std::uint8_t* __restrict__ codes,
                                     const Scale* __restrict__ scales, int n, int input_rows,
                                     int tokens, Mxfp8SingleSegOutput output, Epilogue epilogue) {
    using Storage         = NativeFp8SlicedKStorage<S, Input, Scale>;
    const int token_tiles = (tokens + S::kBlockTokens - 1) / S::kBlockTokens;
    const int row_tile    = static_cast<int>(blockIdx.x) / token_tiles;
    const int row0        = row_tile * S::kBlockRows;
    const ContiguousBf16Output bound = output.bind(row0);
    const ShiftedContiguousBf16Output shifted{bound.data, bound.ld, -row0};
    native_fp8_a16_sliced_k_body<S>(
        x, codes, scales, n, input_rows, tokens, shifted, epilogue, Fp8IdentityRows{}, row_tile,
        (static_cast<int>(blockIdx.x) % token_tiles) * S::kBlockTokens,
        common::shared_storage<Storage::kBytes>(), false);
    pdl::trigger_dependents();
}

template <class BaseEp>
struct Mxfp8SingleSegMmaEpilogue : BaseEp {
    template <class S, bool Full>
    __device__ __forceinline__ void finish_tile(
        Mxfp8SingleSegOutput output, unsigned char* scratch,
        float (&acc)[S::kMmaRows][S::kMmaTokens][4], int row_begin, int token_begin, int rows,
        int tokens) const {
        const ContiguousBf16Output bound = output.bind(row_begin);
        const ShiftedContiguousBf16Output shifted{bound.data, bound.ld, -row_begin};
        const WarpFragmentStoreAdapter<BaseEp, false, true> adapter(
            static_cast<const BaseEp&>(*this));
        native_fp8_finish<S, Full>(shifted, adapter, scratch, acc, row_begin, token_begin, rows,
                                   tokens);
    }
};

template <class S, class Operands, class Output, class Epilogue>
void launch_mxfp8_a16_simt(const Operands& p, Output output, Epilogue epilogue,
                           cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
        if (sm12x::maybe_capture_occ(mxfp8_a16_simt_single_seg_kernel<S, Operands, Epilogue>,
                                     S::kThreads, 0)) {
            return;
        }
        validate_native_fp8<S>(p);
        const dim3 grid(common::div_up(p.rows, S::kBlockRows),
                        common::div_up(p.tokens, S::kBlockTokens));
        mxfp8_a16_simt_single_seg_kernel<S><<<grid, S::kThreads, 0, stream>>>(p, output, epilogue);
        CUDA_CHECK(cudaGetLastError());
    } else {
        launch_native_fp8_a16_simt<S>(p, output, epilogue, stream);
    }
}

template <class S, class Operands, class Output, class Epilogue>
void launch_mxfp8_a16_sliced_k(const Operands& p, Output output, Epilogue epilogue, int dev,
                               cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
        using Input = typename Operands::InputType;
        using Scale = typename Operands::ScaleType;
        constexpr auto kernel = mxfp8_a16_sliced_k_single_seg_kernel<S, Input, Scale, Epilogue>;
        constexpr int bytes     = NativeFp8SlicedKStorage<S, Input, Scale>::kBytes;
        constexpr int dyn_bytes = (bytes > 48 * 1024) ? bytes : 0;
        if (sm12x::maybe_capture_occ(kernel, S::kThreads, dyn_bytes)) { return; }
        validate_native_fp8<S>(p);
        const auto blocks = common::div_up(p.rows, S::kBlockRows) *
                            common::div_up(p.tokens, S::kBlockTokens);
        const auto shared = common::prepare_shared<bytes, kernel>(dev);
        kernel<<<static_cast<unsigned>(blocks), S::kThreads, shared, stream>>>(
            p.x, p.codes, p.scales, p.rows, p.k, p.tokens, output, epilogue);
        CUDA_CHECK(cudaGetLastError());
    } else {
        launch_native_fp8_a16_sliced_k<S>(p, output, epilogue, dev, stream);
    }
}

template <class S, class Operands, class Output, class Epilogue>
void launch_mxfp8_a16_mma(const Operands& p, Output output, Epilogue epilogue, int dev,
                          cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
        const Mxfp8SingleSegMmaEpilogue<Epilogue> wrapped{epilogue};
        launch_native_fp8_a16_mma<S>(p, output, wrapped, dev, stream);
    } else {
        launch_native_fp8_a16_mma<S>(p, output, epilogue, dev, stream);
    }
}

} // namespace

bool dispatch_mxfp8_a16(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    const Mxfp8A16Operands<> ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go_simt = [&]<class S>() {
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mxfp8_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            if constexpr (std::is_same_v<decltype(out), ContiguousBf16Output> &&
                          std::is_same_v<decltype(ep), IdentityEpilogue>) {
                using Fixed = NativeFp8ScheduleInstance<S, 4096>;
                if (a.k == Fixed::kStaticK) {
                    return launch_mxfp8_a16_sliced_k<Fixed>(ops, out, ep, a.device_id, a.stream);
                }
            }
            launch_mxfp8_a16_sliced_k<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        static_assert(S::kRasterGroupRows == row_group(
            QType::MXFP8, S::kBlockRows, S::kBlockTokens, false));
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mxfp8_a16_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kMxfp8A16Simt_T1_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<1, 8, 1, 16, 4, 1, true>>();
    case kMxfp8A16Simt_T4_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<4, 8, 1, 16, 4, 1, true>>();
    case kMxfp8A16Sliced_8x1_KW16:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 1, 16, 128, 2>>();
    case kMxfp8A16Sliced_8x2_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 2, 8, 128, 2>>();
    case kMxfp8A16Sliced_8x2_KW8_K256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 2, 8, 256, 1>>();
    case kMxfp8A16Sliced_8x4_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 128, 2>>();
    case kMxfp8A16Sliced_8x4_KW8_K256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 256, 2>>();
    case kMxfp8A16Sliced_8x4_KW8_K256_S1:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 256, 1>>();
    case kMxfp8A16Sliced_8x8_KW8_K256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 8, 8, 256, 1>>();
    case kMxfp8A16Sliced_8x8_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 8, 8, 128, 1>>();
    case kMxfp8A16Sliced_16x8_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>>();
    case kMxfp8A16Sliced_16x8_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>>();
    case kMxfp8A16Sliced_16x16_KW2:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 16, 2, 128, 2>>();
    case kMxfp8A16Sliced_16x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>>();
    case kMxfp8A16Sliced_32x8_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 8, 4, 128, 2>>();
    case kMxfp8A16Sliced_32x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 16, 4, 128, 1>>();
    case kMxfp8A16Sliced_32x32_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 32, 4, 128, 1>>();
    case kMxfp8A16Mma_32x8_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 8, 128, 16, 8, 2>>();
    case kMxfp8A16Mma_32x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>>();
    case kMxfp8A16Mma_64x16_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 16, 128, 32, 8, 3>>();
    case kMxfp8A16Mma_64x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x128_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
