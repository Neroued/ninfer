#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/convert.cuh"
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

template <int Partitions, class Output, class Epilogue>
__global__ void nvfp4_a4_split_reduce_kernel(const float* __restrict__ partials, Output output,
                                             Epilogue epilogue, std::int32_t rows,
                                             std::int32_t tokens) {
    const std::int64_t plane = static_cast<std::int64_t>(rows) * tokens;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= plane) { return; }
    const int tok = static_cast<int>(idx / rows);
    const int row = static_cast<int>(idx - static_cast<std::int64_t>(tok) * rows);
    float sum     = partials[idx];
#pragma unroll
    for (int part = 1; part < Partitions; ++part) {
        sum += partials[static_cast<std::int64_t>(part) * plane + idx];
    }
    output.store(row, tok, epilogue.apply(row, tok, sum));
}

template <class Schedule, class Output, class Epilogue>
void launch_a4_tma_direct(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    if (!a.a4_prequantized) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, false);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    launch_nvfp4_a4_tma_mma<Schedule>(p, output, epilogue, a.stream,
                                      static_cast<int>(a.raster.order),
                                      std::max<int>(1, a.raster.group_size));
}

template <class Schedule, int Parts, class Output, class Epilogue>
void launch_a4_tma_split(const Nvfp4LaunchArgs& a, Output output, Epilogue epilogue) {
    if (!a.a4_prequantized) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, false);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % (Parts * 256)) != 0) {
        throw std::invalid_argument("NVFP4 A4 TMA Split-K requires aligned rows and K%(Parts*256)");
    }
    const auto needed = nvfp4_a4_split_k_partial_bytes(p.rows, p.tokens, Parts);
    if (!a.a4_ws.partials || a.a4_ws.partial_bytes < needed) {
        throw std::invalid_argument("NVFP4 A4 TMA Split-K requires partials workspace");
    }
    using Descriptors = Nvfp4A4TmaDescriptorSet<Parts>;
    Descriptors desc{};
    const int k_part = p.k / Parts;
    for (int i = 0; i < Parts; ++i) {
        desc.partitions[i] =
            make_nvfp4_a4_tma_descriptors<Schedule, Nvfp4IdentityRows>(p, i * k_part, k_part);
    }
    constexpr auto kernel = nvfp4_a4_tma_kernel<Schedule, Nvfp4A4PartialStore, Nvfp4A4PartialOutput,
                                                Nvfp4IdentityRows, Descriptors>;
    constexpr int smem =
        sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Nvfp4A4PartialStore>);
    (void)common::prepare_shared<smem, kernel, true>();
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)),
                        static_cast<unsigned>(Parts));
        kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(smem), a.stream>>>(
            desc, p.alpha, Nvfp4A4PartialStore{}, Nvfp4A4PartialOutput{a.a4_ws.partials, p.tokens},
            offset + count, p.rows, p.k, offset, static_cast<int>(a.raster.order),
            std::max<int>(1, a.raster.group_size));
        CUDA_CHECK(cudaGetLastError());
    });
    const std::int64_t total = static_cast<std::int64_t>(p.rows) * p.tokens;
    const unsigned rblocks   = static_cast<unsigned>((total + 255) / 256);
    nvfp4_a4_split_reduce_kernel<Parts, Output, Epilogue>
        <<<rblocks, 256, 0, a.stream>>>(a.a4_ws.partials, output, epilogue, p.rows, p.tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool dispatch_nvfp4_a4_tma(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    using Tma128   = Nvfp4A4TmaMmaSchedule<128, 4, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma256   = Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma128S2 = Nvfp4A4TmaSplitKSchedule<Tma128, 2>;
    using Tma128S4 = Nvfp4A4TmaSplitKSchedule<Tma128, 4>;
    using Tma256S2 = Nvfp4A4TmaSplitKSchedule<Tma256, 2>;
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
            launch_a4_tma_split<Tma128S2, 2>(a, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T128_R128_K256_SK4:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_split<Tma128S4, 4>(a, out, ep);
        });
        return true;
    case kNvfp4A4Tma_T256_R128_K256_SK2:
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a4_tma_split<Tma256S2, 2>(a, out, ep);
        });
        return true;
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
