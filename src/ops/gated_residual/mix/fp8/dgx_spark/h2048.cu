#include "ops/gated_residual/mix/fp8/dgx_spark/down_a16.cuh"
#include "ops/gated_residual/mix/fp8/kernel/a16_down.cuh"
#include "ops/gated_residual/mix/fp8/kernel/encoded_down.cuh"
#include "ops/gated_residual/mix/fp8/kernel/fused_input.cuh"
#include "ops/gated_residual/mix/fp8/kernel/input.cuh"
#include "ops/gated_residual/mix/fp8/kernel/small.cuh"
#include "ops/gated_residual/mix/fp8/kernel/small_mix.cuh"
#include "ops/gated_residual/mix/fp8/kernel/tma_up.cuh"
#include "ops/gated_residual/operands.h"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

struct Shape : Hc2048 {
    static constexpr int kUpGroup = kRank;
};

using G = Shape;

struct StreamSegments : G {
    static constexpr int kSegmentPartitions = kStreams, kSegmentK = kWidth;
    static constexpr int kSmallRows           = 32;
    static constexpr bool kTokenMajorPartials = true;
};

constexpr int kSegmentTile        = 32;
constexpr int kDecode             = 1;
constexpr int kGroupedUpColumns   = 32;
constexpr int kA8Columns          = 64;
constexpr int kFusedA8Columns     = 48;
constexpr int kSegmentColumns     = 128;
constexpr int kPrefillTileColumns = 192;
constexpr int kA8L2Slab           = 384;
constexpr int kA16Split           = 128;
constexpr int kShortStagedA16     = 96;
constexpr int kThinA16            = 64;
constexpr int kMaxColumns         = common::kCudaGridYLimit;

int slab_limit(LinearPolicy down, LinearPolicy up) {
    return allows_a8(down) && allows_a8(up) ? kA8L2Slab : kMaxColumns;
}

struct Plan {
    bool down_a8, up_a8, split_down, segmented, staged_combine;
    int split_parts;
};

template <bool Combine>
Plan select(LinearPolicy down, LinearPolicy up, int columns) {
    constexpr int crossover = Combine ? kFusedA8Columns : kA8Columns;
    const bool down_a8      = allows_a8(down) && columns >= crossover;
    const bool split_down   = !down_a8 && (Combine || columns <= kA16Split);
    const bool staged       = Combine && !down_a8 && columns > kDecode && columns <= kShortStagedA16;
    const int split_parts   = split_down ? (columns <= kThinA16 ? 8 : 4) : 0;
    const bool grouped_up   = allows_a8(up) && columns > kDecode && columns <= kGroupedUpColumns;
    return {down_a8,
            grouped_up || (allows_a8(up) && columns >= crossover),
            split_down,
            Combine && down_a8 && columns <= kSegmentColumns,
            staged,
            split_parts};
}

struct Storage {
    Bf *latent{}, *normalized{};
    float *inverses{}, *partials{};
    Fp8A8Workspace down{}, up{};
};

template <bool Combine, class Arena>
Storage allocate(Arena& arena, Plan p, int columns, bool inject) {
    Storage s;
    const auto bytes = [&](int values, std::size_t element) {
        return arena.alloc_bytes(std::size_t(columns) * values * element).data;
    };
    if constexpr (Combine) {
        if (p.staged_combine)
            s.normalized = static_cast<Bf*>(bytes(G::kTotal, sizeof(Bf)));
        else
            s.inverses = static_cast<float*>(bytes(G::kStreams, sizeof(float)));
    }
    if (columns <= kDecode) {
        s.partials =
            static_cast<float*>(bytes(G::kStreams * (G::kRank + G::kStreams), sizeof(float)));
        return s;
    }
    if (p.split_down) {
        s.partials =
            static_cast<float*>(bytes(p.split_parts * (G::kRank + G::kStreams), sizeof(float)));
    }
    if (p.segmented) {
        using S       = StreamSegments;
        s.down.codes  = static_cast<std::uint8_t*>(bytes(G::kTotal, 1));
        s.down.scales = static_cast<float*>(
            arena
                .alloc_bytes(std::size_t(down_control_elements<S>(columns, inject)) * sizeof(float))
                .data);
        const auto partial_bytes = common::div_up(columns, kSegmentTile) *
                                   SmallDownSchedule<S, kSegmentTile>::kPartialBytes;
        s.down.partials = static_cast<float*>(arena.alloc_bytes(partial_bytes).data);
    } else if (p.down_a8)
        s.down = allocate_fp8_a8_workspace(arena, columns, G::kTotal);
    if (p.up_a8) s.up = allocate_fp8_a8_workspace(arena, columns, G::kRank);
    if (!p.up_a8 || (!p.down_a8 && !p.split_down))
        s.latent = static_cast<Bf*>(bytes(G::kRank, sizeof(Bf)));
    return s;
}

template <bool Combine>
std::size_t capacity(LinearPolicy down, LinearPolicy up, bool inject, int first, int last) {
    const auto bytes = [&](int columns) {
        WorkspaceLayoutBuilder layout;
        allocate<Combine>(layout, select<Combine>(down, up, columns), columns, inject);
        return layout.peak_bytes(1);
    };
    const int limit = slab_limit(down, up);
    auto required   = bytes(std::min(last, limit));
    // A call larger than the slice limit can end with any shorter remainder slice.
    if (last > limit) first = 1;
    const int hi = std::min(last, limit);
    for (const int boundary : {kDecode, 8, 16, kGroupedUpColumns, kThinA16, kShortStagedA16,
                               kA16Split, kA8Columns - 1, kFusedA8Columns - 1, kSegmentColumns})
        if (first <= boundary && boundary < hi) required = std::max(required, bytes(boundary));
    return required;
}

// Register-vectorized up projection for T=1 on GB10: each warp owns one feature's
// four streams (8 lanes x two coalesced 128B FP8 cache-line loads = K=256), preloading
// W_up into registers before waiting on the down projection via PDL.
template <bool Normalize, int Columns>
__global__ __launch_bounds__(256, 6) void up_stream_vec(const float* partials,
                                                        const Bf* down_scales, VectorWeights w,
                                                        UpOutput out, Bf* updated, float* next,
                                                        const Bf* block, const float* previous) {
    constexpr int H = Hc2048::kWidth, R = Hc2048::kRank, Stride = R + 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int stream  = lane >> 3, chunk = lane & 7;
    const int feature = blockIdx.x * 8 + warp;
    const int idx     = stream * H + feature;
    const auto* row_w = w.codes + std::int64_t(idx) * R + chunk * 16;
    const uint4 c0    = common::load_ldg<uint4>(row_w);
    const uint4 c1    = common::load_ldg<uint4>(row_w + 128);

    __shared__ __align__(16) float latent[Columns][R];
    pdl::wait_for_dependencies();
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float* partial = partials + t * 4 * Stride + tid;
        const float a = partial[0] + partial[Stride] + partial[2 * Stride] + partial[3 * Stride];
        latent[t][tid] = __bfloat162float(
            __float2bfloat16_rn(common::silu(a * __bfloat162float(down_scales[tid]) * .25F)));
        if (next && blockIdx.x == 0 && tid < 4) {
            const float* b = partial + R;
            next[t * 4 + tid] =
                2.F * common::sigmoid((b[0] + b[Stride] + b[2 * Stride] + b[3 * Stride]) * .25F);
        }
    }
    __syncthreads();

    const unsigned w0[4]{c0.x, c0.y, c0.z, c0.w};
    const unsigned w1[4]{c1.x, c1.y, c1.z, c1.w};
    const float w_scale = chunk == 0 ? __bfloat162float(w.scales[idx]) : 0.F;
    const float gain_v  = (Normalize && chunk == 0) ? 1.F + __bfloat162float(out.gain[idx]) : 0.F;

#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float* lat0 = &latent[t][chunk * 16];
        const float* lat1 = &latent[t][128 + chunk * 16];
        float acc0 = 0.F, acc1 = 0.F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 wf0 = common::fp8_code2_to_float2(
                static_cast<std::uint16_t>(w0[i >> 1] >> ((i & 1) * 16)));
            const float2 u0 = common::load_vec<float2>(lat0 + i * 2);
            acc0            = fmaf(wf0.x, u0.x, acc0);
            acc1            = fmaf(wf0.y, u0.y, acc1);
            const float2 wf1 = common::fp8_code2_to_float2(
                static_cast<std::uint16_t>(w1[i >> 1] >> ((i & 1) * 16)));
            const float2 u1 = common::load_vec<float2>(lat1 + i * 2);
            acc0            = fmaf(wf1.x, u1.x, acc0);
            acc1            = fmaf(wf1.y, u1.y, acc1);
        }
        float a = acc0 + acc1;
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        float y = 0.F;
        if (chunk == 0) {
            Bf value = out.z[t * H * 4 + idx];
            if constexpr (Normalize) {
                if (block) {
                    const auto rhs = block[t * H + feature];
                    const auto va  = __halves2bfloat162(value, value);
                    const auto vb  = __halves2bfloat162(rhs, rhs);
                    value          = __low2bfloat16(
                        previous ? hc::update<Form::CombineNorm>(va, vb, previous[t * 4 + stream])
                                 : hc::update<Form::AddNorm>(va, vb, 1.F));
                    updated[t * H * 4 + idx] = value;
                }
            }
            float z = __bfloat162float(value);
            if constexpr (Normalize) {
                z = __bfloat162float(
                    __float2bfloat16_rn(z * out.inverses[t * 4 + stream] * gain_v));
            }
            y = common::sigmoid(a * w_scale) * z;
        }
        y += __shfl_down_sync(0xffffffffu, y, 16);
        y += __shfl_down_sync(0xffffffffu, y, 8);
        if (lane == 0) out.x[t * H + feature] = __float2bfloat16_rn(y * .25F);
    }
}

template <bool Combine>
void launch_decode_vec(Weights w, hc::Operands o, float* partials, UpOutput out, float* next,
                       cudaStream_t stream, float* inverses) {
    VectorWeights d{static_cast<const std::uint8_t*>(w.down.weight.qdata),
                    static_cast<const Bf*>(w.down.weight.scales),
                    w.injection ? static_cast<const Bf*>(w.injection->qdata) : nullptr};
    VectorWeights up{static_cast<const std::uint8_t*>(w.up.weight.qdata),
                     static_cast<const Bf*>(w.up.weight.scales), nullptr};
    constexpr int UpBlocks = Hc2048::kWidth / 8;
    if constexpr (Combine) {
        constexpr int Blocks = 144;
        auto kernel = o.injection ? combine_stream_down<Blocks, 1, false, true>
                                  : combine_stream_down<Blocks, 1, true, true>;
        auto* updated           = static_cast<Bf*>(o.residual);
        const bool defer_update = o.input == o.residual;
        kernel<<<Blocks, 256, 0, stream>>>(o, d, defer_update ? nullptr : updated, partials,
                                           inverses);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(pdl::launch_dependent({dim3(UpBlocks), dim3(256), 0, stream},
                                         up_stream_vec<true, 1>, partials, d.scales, up, out,
                                         updated, next,
                                         defer_update ? static_cast<const Bf*>(o.block) : nullptr,
                                         o.injection));
    } else {
        stream_down<<<dim3(common::div_up(Hc2048::kRank + (w.injection ? 4 : 0), 8) * 4, 1), 256, 0,
                      stream>>>(static_cast<const Bf*>(o.input), d, partials);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(pdl::launch_dependent({dim3(UpBlocks), dim3(256), 0, stream},
                                         up_stream_vec<false, 1>, partials, d.scales, up, out,
                                         static_cast<Bf*>(nullptr), next,
                                         static_cast<const Bf*>(nullptr),
                                         static_cast<const float*>(nullptr)));
    }
}

const Bf* injection_weight(Weights w) {
    return w.injection ? static_cast<const Bf*>(w.injection->qdata) : nullptr;
}

// A stream owns its residual update and publishes only the RMS needed to
// reconstruct the normalized BF16 input in the two projections.
template <bool Unit, bool Streaming, bool PdlTrigger = false>
__global__ __launch_bounds__(128) void combine_stream_stats(hc::Operands o, float* inverses) {
    if constexpr (PdlTrigger)
        if (threadIdx.x == 0) pdl::trigger_dependents();
    const auto row          = std::int64_t(blockIdx.x);
    const auto token        = row / G::kStreams;
    const float coefficient = Unit ? 1.F : o.injection[row];
    constexpr int Threads   = 128;
    float sum               = 0;
#pragma unroll
    for (int d = threadIdx.x * 8; d < G::kWidth; d += Threads * 8)
        (void)combine_pack<Unit, Streaming>(o, token, row, d, coefficient, sum);
    __shared__ float sums[Threads / 32];
    const float total = common::block_reduce_sum<Threads>(sum, sums);
    if (threadIdx.x == 0) inverses[row] = rsqrtf(total * (1.F / G::kWidth) + o.epsilon);
}

template <bool PdlTrigger = false>
void prepare_a16(hc::Operands o, float* inverses, cudaStream_t stream) {
    const auto submit = [&]<bool Unit>() {
        constexpr int Threads = 128;
        const int blocks      = o.columns * G::kStreams;
        if (o.columns >= 1024)
            combine_stream_stats<Unit, true, PdlTrigger><<<blocks, Threads, 0, stream>>>(o,
                                                                                         inverses);
        else
            combine_stream_stats<Unit, false, PdlTrigger><<<blocks, Threads, 0, stream>>>(o,
                                                                                          inverses);
    };
    if (o.injection)
        submit.template operator()<false>();
    else
        submit.template operator()<true>();
    CUDA_CHECK(cudaGetLastError());
}

template <bool Combine>
void prepare_a8(Weights w, hc::Operands o, Storage s, float* next, cudaStream_t stream) {
    const auto* iw = injection_weight(w);
    if constexpr (Combine) {
        const auto submit = [&]<bool Unit, bool Inject, bool Alias>() {
            combine_norm_encode<Unit, Inject, 256, Alias><<<o.columns, 256, 0, stream>>>(
                o, iw, s.down.codes, s.down.scales, s.inverses, next);
        };
        const auto alias = [&]<bool Unit, bool Inject>() {
            // Preserve the updated words in L2 for the up projection at intermediate sizes.
            if (o.input == o.residual && o.columns > 1024)
                submit.template operator()<Unit, Inject, true>();
            else
                submit.template operator()<Unit, Inject, false>();
        };
        const auto inject = [&]<bool Unit>() {
            if (next)
                alias.template operator()<Unit, true>();
            else
                alias.template operator()<Unit, false>();
        };
        if (o.injection)
            inject.template operator()<false>();
        else
            inject.template operator()<true>();
    } else {
        const auto* z = static_cast<const Bf*>(o.input);
        if (next)
            encode_injection_vector<G, 256, true>
                <<<o.columns, 256, 0, stream>>>(z, iw, s.down.codes, s.down.scales, next);
        else {
            Tensor input(const_cast<Bf*>(z), w.down.weight.device, DType::BF16,
                         {G::kTotal, o.columns});
            launch_fp8_a8_quantize(input, w.down.weight, s.down, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// A stream owns its activation scale. The down reduction applies each scale
// to the corresponding K partition and finishes the original-BF16 injection.
void down_a8_segmented(Weights w, hc::Operands o, Storage s, float* next, bool encode,
                       cudaStream_t stream) {
    using S           = StreamSegments;
    const auto submit = [&]<bool Inject, bool Encode>() {
        const auto prep = [&]<bool Unit>() {
            combine_stream_encode<S, Unit, Inject><<<o.columns * G::kStreams, 256, 0, stream>>>(
                o, injection_weight(w), s.down.codes, s.down.scales, s.inverses);
        };
        if (o.injection)
            prep.template operator()<false>();
        else
            prep.template operator()<true>();
        CUDA_CHECK(cudaGetLastError());
        launch_encoded_segments<S, kSegmentTile, Encode, Inject>(w.down.weight, o.columns, next,
                                                                 s.down, s.latent, s.up, stream);
    };
    if (next) {
        if (encode)
            submit.template operator()<true, true>();
        else
            submit.template operator()<true, false>();
    } else if (encode) {
        submit.template operator()<false, true>();
    } else
        submit.template operator()<false, false>();
}

template <bool Normalize>
void down_a16_split(Weights w, Fp8A16Operands input, UpOutput source, Storage s, int split_parts,
                    float* next, bool encode, cudaStream_t stream) {
    const auto submit = [&]<int Parts, int Tokens>() {
        if constexpr (Normalize || Tokens <= 16) {
            constexpr int Rows = Tokens <= 16 ? 16 : 32;
            const auto grid =
                dim3(G::kRank / Rows + (next ? 1 : 0), common::div_up(input.tokens, Tokens), Parts);
            stage_down_a16<G, Rows, Tokens, Parts, Normalize><<<grid, 128, 0, stream>>>(
                input, injection_weight(w), s.partials, source.gain, source.inverses);
        } else {
            const auto grid =
                dim3(G::kRank / 16 + (next ? 1 : 0), common::div_up(input.tokens, Tokens), Parts);
            down_a16_partition<G, Parts, Tokens>
                <<<grid, 128, 0, stream>>>(input, injection_weight(w), s.partials);
        }
        CUDA_CHECK(cudaGetLastError());
        const auto reduce = [&]<bool Encoded, bool Inject>() {
            CUDA_CHECK(
                pdl::launch_dependent({dim3(1, input.tokens), dim3(G::kRank), 0, stream},
                                      finish_small_down<G, false, Encoded, Inject, Tokens, Parts>,
                                      s.partials, input.scales, static_cast<const float*>(nullptr),
                                      s.latent, s.up.codes, s.up.scales, next, input.tokens));
        };
        if (encode) {
            if (next)
                reduce.template operator()<true, true>();
            else
                reduce.template operator()<true, false>();
        } else if (next)
            reduce.template operator()<false, true>();
        else
            reduce.template operator()<false, false>();
    };
    if (split_parts == 8) {
        if (input.tokens <= 8) return submit.template operator()<8, 8>();
        return submit.template operator()<8, 16>();
    }
    return submit.template operator()<4, 32>();
}

void down_a8(Weights w, int columns, Storage s, bool encode, cudaStream_t stream) {
    using Thin        = Fp8A8TmaMmaSchedule<32, 64, 128, 2, 4, 3, 1, Fp8MmaRaster::RowFast>;
    using Wide        = Fp8A8TmaMmaSchedule<32, 64, 128, 2, 4, 4, 1, Fp8MmaRaster::RowFast>;
    const auto input  = fp8_a8_operands(w.down.weight, s.down, columns);
    const auto submit = [&]<class S>() {
        if (encode)
            launch_cluster_down<S>(input, EncodeDownOutput{s.up.codes, s.up.scales}, stream);
        else
            launch_fp8_a8_tma_mma<S>(input, LinearBf16Output{s.latent, G::kRank}, DownEpilogue{},
                                     stream, nullptr);
    };
    if (columns <= kPrefillTileColumns) return submit.template operator()<Thin>();
    return submit.template operator()<Wide>();
}

template <bool Normalize>
void up_a16(Weights w, const Storage& s, UpOutput output, cudaStream_t stream) {
    using Thin8 = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 8, 64, 16, 8, 2, 3>, G::kRank>;
    using Thin  = Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 16, 64, 16, 8, 2, 2>, G::kRank>;
    using Wide  = Fp8ScheduleInstance<Fp8A16MmaSchedule<128, 32, 64, 32, 16, 2, 2>, G::kRank>;
    using Bulk  = Fp8ScheduleInstance<Fp8A16MmaSchedule<128, 64, 64, 32, 16, 2, 2>, G::kRank>;
    const Tensor latent(s.latent, w.up.weight.device, DType::BF16, {G::kRank, output.columns});
    const auto input  = fp8_a16_operands(latent, w.up.weight);
    const auto submit = [&]<class S>() {
        launch_fp8_a16_mma<S>(input, output, A16UpEpilogue<G, true, Normalize>{}, stream,
                              StreamRows<G, S::kBlockRows / G::kStreams>{});
    };
    if (output.columns <= 8) return submit.template operator()<Thin8>();
    if (output.columns <= 16) return submit.template operator()<Thin>();
    if (output.columns <= 128) return submit.template operator()<Wide>();
    return submit.template operator()<Bulk>();
}

template <bool Normalize>
void up_a8(Weights w, const Storage& s, UpOutput output, cudaStream_t stream) {
    if (output.columns <= kGroupedUpColumns) {
        const auto submit = [&]<int Tokens>() {
            using S               = GroupedUpSchedule<G, Tokens>;
            constexpr auto kernel = grouped_up_kernel<G, Tokens, Normalize>;
            const int bytes       = common::prepare_shared<S::kSharedBytes, kernel>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(G::kTotal / S::kBlockRows), dim3(S::kThreads), std::size_t(bytes), stream},
                kernel, s.up.codes, s.up.scales,
                static_cast<const std::uint8_t*>(w.up.weight.qdata),
                static_cast<const Bf*>(w.up.weight.scales), output));
        };
        if (output.columns <= 16) return submit.template operator()<16>();
        return submit.template operator()<32>();
    }
    using Thin       = TmaUpSchedule<Fp8ScheduleInstance<
              Fp8A8MmaSchedule<32, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::ca,
                               Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::RowFast>,
              G::kRank>>;
    using Wide       = TmaUpSchedule<Fp8ScheduleInstance<
              Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::ca,
                               Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::Grouped, 4>,
              G::kRank>>;
    const auto input = fp8_a8_operands(w.up.weight, s.up, output.columns);
    using Epilogue   = A8UpEpilogue<G, true, Normalize>;
    if (output.columns <= kPrefillTileColumns)
        return launch_tma_up<G, Thin, Epilogue>(input, output, stream);
    return launch_tma_up<G, Wide, Epilogue>(input, output, stream);
}

template <bool Combine>
void launch_slice(Weights w, hc::Operands o, Bf* x, float* next, Plan plan, Storage s,
                  CudaExecutionView execution) {
    const auto stream = execution.stream();
    if (o.columns <= kDecode) {
        const Bf* z = static_cast<const Bf*>(o.input);
        if constexpr (Combine) z = static_cast<const Bf*>(o.residual);
        const UpOutput output{z, x, o.columns, static_cast<const Bf*>(o.weight), s.inverses};
        return launch_decode_vec<Combine>(w, o, s.partials, output, next, stream, s.inverses);
    }
    if constexpr (Combine) {
        if (plan.staged_combine) {
            auto norm_o       = o;
            norm_o.normalized = s.normalized;
            hc::launch_norm_combine(o.injection ? Form::CombineNorm : Form::AddNorm, norm_o,
                                    execution);
            UpOutput output{s.normalized, x, o.columns};
            const Tensor input(s.normalized, w.down.weight.device, DType::BF16,
                               {G::kTotal, o.columns});
            const auto a = fp8_a16_operands(input, w.down.weight);
            down_a16_split<false>(w, a, output, s, plan.split_parts, next, plan.up_a8, stream);
            if (plan.up_a8)
                up_a8<false>(w, s, output, stream);
            else
                up_a16<false>(w, s, output, stream);
            return;
        }
    }
    const auto* z    = static_cast<const Bf*>(Combine ? o.residual : o.input);
    const auto* gain = static_cast<const Bf*>(o.weight);
    UpOutput output{z, x, o.columns, gain, s.inverses};
    if (plan.down_a8) {
        if (plan.segmented)
            down_a8_segmented(w, o, s, next, plan.up_a8, stream);
        else {
            prepare_a8<Combine>(w, o, s, next, stream);
            down_a8(w, o.columns, s, plan.up_a8, stream);
        }
    } else {
        if constexpr (Combine) prepare_a16(o, s.inverses, stream);
        const Tensor input(const_cast<Bf*>(z), w.down.weight.device, DType::BF16,
                           {G::kTotal, o.columns});
        const auto a = fp8_a16_operands(input, w.down.weight);
        if (plan.split_down)
            down_a16_split<Combine>(w, a, output, s, plan.split_parts, next, plan.up_a8, stream);
        else {
            if (next)
                encode_injection_vector<G, 256, false>
                    <<<o.columns, 256, 0, stream>>>(z, injection_weight(w), nullptr, nullptr, next);
            using Wide =
                Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 2, 2>, G::kTotal>;
            launch_fp8_a16_mma<Wide>(a, LinearBf16Output{s.latent, G::kRank}, DownEpilogue{},
                                     stream);
            if (plan.up_a8)
                encode_up<G, 32>
                    <<<o.columns, 32, 0, stream>>>(s.latent, s.up.codes, s.up.scales, o.columns);
        }
    }
    if (plan.up_a8)
        up_a8<Combine>(w, s, output, stream);
    else
        up_a16<Combine>(w, s, output, stream);
}

template <bool Combine>
void launch(Weights w, hc::Operands o, Tensor& out, Tensor* j, Workspace workspace,
            CudaExecutionView execution) {
    auto* x         = static_cast<Bf*>(out.data);
    auto* next      = j ? static_cast<float*>(j->data) : nullptr;
    const int limit = slab_limit(w.down.policy, w.up.policy);
    for (int offset = 0; offset < o.columns; offset += limit) {
        const int count  = std::min(limit, o.columns - offset);
        const auto scope = workspace.arena.scope();
        const auto plan  = select<Combine>(w.down.policy, w.up.policy, count);
        const auto bytes =
            capacity<Combine>(w.down.policy, w.up.policy, j != nullptr, count, count);
        MemoryArena local(workspace.reserve(bytes));
        auto slice       = o;
        slice.columns    = count;
        const auto first = std::int64_t(offset);
        slice.input      = static_cast<const Bf*>(o.input) + first * G::kTotal;
        if constexpr (Combine) {
            slice.residual = static_cast<Bf*>(o.residual) + first * G::kTotal;
            slice.block    = static_cast<const Bf*>(o.block) + first * G::kWidth;
            if (o.injection) slice.injection += first * G::kStreams;
        }
        launch_slice<Combine>(
            w, slice, x + first * G::kWidth, next ? next + first * G::kStreams : nullptr, plan,
            allocate<Combine>(local, plan, count, j != nullptr), execution);
    }
}

void launch_mix(Weights w, const Tensor& z, Tensor& x, Tensor* j, Workspace workspace,
                CudaExecutionView execution) {
    hc::Operands o{};
    o.columns = z.ne[2];
    o.input   = z.data;
    launch<false>(w, o, x, j, workspace, execution);
}

void launch_fused(Weights w, hc::Operands o, Tensor& x, Tensor* j, MemorySpan storage,
                  CudaExecutionView execution) {
    MemoryArena arena(storage);
    launch<true>(w, o, x, j, {arena, {}}, execution);
}

constexpr FusedImplementation fused{capacity<true>, launch_fused};
constexpr Implementation mixer{G::kWidth, G::kRank, capacity<false>, launch_mix, &fused};

} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    if (down.n == G::kRank && down.k == G::kTotal && up.n == G::kTotal && up.k == G::kRank)
        return mixer;
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}

} // namespace ninfer::ops::detail::hc::mix::fp8
