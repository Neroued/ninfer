#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a4_tma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

struct Nvfp4SwiGluPartialOutput {
    float* data;
    int tokens;
};

struct Nvfp4SwiGluPartialStore {
    template <class S, bool FullTokens>
    __device__ __forceinline__ void
    finish_tile(Nvfp4SwiGluPartialOutput output, void*,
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
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(a.device_id);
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
    if (!a.a4_prequantized) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, false);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    using Rows = SwiGluTokenMajorMmaRows<Schedule>;
    launch_nvfp4_a4_tma_mma<Schedule>(p, output, epilogue, a.device_id, a.stream,
                                      static_cast<int>(a.raster.order),
                                      std::max<int>(1, a.raster.group_size), Rows{});
    maybe_zero_nvfp4_swiglu_pad_scales(output, a.stream);
}

template <class Schedule, int Parts, class Product>
void launch_a4_tma_swiglu_split(const Nvfp4LaunchArgs& a, Product product) {
    if (!a.a4_prequantized) {
        launch_nvfp4_a4_quantize(a.x, a.n, a.k, a.input_scale, a.a4_ws, Schedule::kScaleLayout,
                                 a.stream, false);
    }
    const Nvfp4A4Operands p{a.a4_ws.codes, a.a4_ws.scales, a.codes, a.scales,
                            a.m,           a.k,            a.n,     a.alpha,
                            Schedule::kScaleLayout};
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % (Parts * 256)) != 0) {
        throw std::invalid_argument("NVFP4 A4 TMA Split-K SwiGLU requires aligned rows & K");
    }
    const auto needed = nvfp4_a4_split_k_partial_bytes(p.rows, p.tokens, Parts);
    if (!a.a4_ws.partials || a.a4_ws.partial_bytes < needed) {
        throw std::invalid_argument("NVFP4 A4 TMA Split-K SwiGLU requires partials workspace");
    }
    using Descriptors = Nvfp4A4TmaDescriptorSet<Parts>;
    Descriptors desc{};
    const int k_part = p.k / Parts;
    for (int i = 0; i < Parts; ++i) {
        desc.partitions[i] =
            make_nvfp4_a4_tma_descriptors<Schedule, Nvfp4IdentityRows>(p, i * k_part, k_part);
    }
    constexpr auto kernel =
        nvfp4_a4_tma_kernel<Schedule, Nvfp4SwiGluPartialStore, Nvfp4SwiGluPartialOutput,
                            Nvfp4IdentityRows, Descriptors>;
    constexpr int smem =
        sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Nvfp4SwiGluPartialStore>);
    (void)common::prepare_shared<smem, kernel, true>(a.device_id);
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)),
                        static_cast<unsigned>(Parts));
        kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(smem), a.stream>>>(
            desc, p.alpha, Nvfp4SwiGluPartialStore{},
            Nvfp4SwiGluPartialOutput{a.a4_ws.partials, p.tokens}, offset + count, p.rows, p.k,
            offset, static_cast<int>(a.raster.order), std::max<int>(1, a.raster.group_size));
        CUDA_CHECK(cudaGetLastError());
    });
    launch_uniform_split_k_swiglu_reduce(a.a4_ws.partials, a.out, product, p.rows / 2, p.tokens,
                                         Parts, a.stream);
}

} // namespace

bool dispatch_nvfp4_a4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                              const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;

    auto go_a4_mma = [&]<class S>() -> bool {
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_mma_swiglu<S>(a, bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_mma_swiglu<S>(a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Mxfp8) {
            Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_mma_swiglu<S>(a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled128 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled128> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_mma_swiglu<S>(a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled256 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled256> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_mma_swiglu<S>(a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        return false;
    };

    auto go_a4_tma = [&]<class S>() -> bool {
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_tma_swiglu_direct<S>(a, bf16_out,
                                               SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_tma_swiglu_direct<S>(a, out,
                                               SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Mxfp8) {
            Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_tma_swiglu_direct<S>(a, out,
                                               SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled128 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled128> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_tma_swiglu_direct<S>(
                    a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4Tiled256 && (half_rows % 256) == 0) {
            Nvfp4PacketOutput<Nvfp4ScaleLayout::Tiled256> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_a4_tma_swiglu_direct<S>(
                    a, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod});
            });
            return true;
        }
        return false;
    };

    auto go_a4_tma_split = [&]<class S, int Parts>() -> bool {
        if (pkind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_a4_tma_swiglu_split<S, Parts>(a, prod);
        });
        return true;
    };

    using Tma128   = Nvfp4A4TmaMmaSchedule<128, 4, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma256   = Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma128S2 = Nvfp4A4TmaSplitKSchedule<Tma128, 2>;
    using Tma128S4 = Nvfp4A4TmaSplitKSchedule<Tma128, 4>;
    using Tma256S2 = Nvfp4A4TmaSplitKSchedule<Tma256, 2>;

    switch (id) {
    case kNvfp4A4Mma_T16_R128_K256:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<16, 128, 256, 1, 4, 2, 1>>();
    case kNvfp4A4Mma_T32_R128_K256:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>>();
    case kNvfp4A4Mma_T64_R128_K256:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T128_R128_K256_S2:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T128_R128_K256_Res:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>>();
    case kNvfp4A4Mma_T32_R128_K64:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<32, 128, 64, 2, 4, 2, 1>>();
    case kNvfp4A4Mma_T64_R128_K128:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<64, 128, 128, 4, 2, 2, 1>>();
    case kNvfp4A4Mma_T16_R64_K512:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 2, 2>>();
    case kNvfp4A4Mma_T32_R64_K256:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 3, 2>>();
    case kNvfp4A4Mma_T64_R64_K256:
        return go_a4_mma.template operator()<Nvfp4A4MmaSchedule<64, 64, 256, 2, 4, 3, 1>>();

    case kNvfp4A4Tma_T128_R128_K256: return go_a4_tma.template operator()<Tma128>();
    case kNvfp4A4Tma_T256_R128_K256: return go_a4_tma.template operator()<Tma256>();
    case kNvfp4A4Tma_T128_R128_K256_SK2: return go_a4_tma_split.template operator()<Tma128S2, 2>();
    case kNvfp4A4Tma_T128_R128_K256_SK4: return go_a4_tma_split.template operator()<Tma128S4, 4>();
    case kNvfp4A4Tma_T256_R128_K256_SK2: return go_a4_tma_split.template operator()<Tma256S2, 2>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
