#pragma once

#include "core/pdl.cuh"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8 {

template <class G, int Columns>
struct SmallDownSchedule
    : Fp8A8TmaMmaSchedule<Columns, G::kSmallRows, 128, Columns / 16, G::kSmallRows / 16, 2, 1> {
    static constexpr std::size_t kPartialBytes =
        std::size_t(G::kRank) * G::kSegmentPartitions * Columns * sizeof(float);
};

// Every CTA owns one fixed row/K partition and publishes raw FP32 partials.
// Partition scaling and nonlinearities belong to finish_small_down.
template <class G, int Columns>
__global__ __launch_bounds__(SmallDownSchedule<G, Columns>::kThreads,
                             1) void down_small(
#if defined(_MSC_VER)
    // MSVC rejects the over-aligned (alignas(128)) descriptors as a by-value kernel
    // parameter (C2719), so they travel as a device pointer on Windows.
    const Fp8TmaDescriptors* maps,
#else
    const __grid_constant__ Fp8TmaDescriptors maps,
#endif
    float* partials) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
#if defined(_MSC_VER)
    const Fp8TmaDescriptors& descriptors = *maps;
#else
    const Fp8TmaDescriptors& descriptors = maps;
#endif
    using S            = SmallDownSchedule<G, Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Stages = S::kStages;
    constexpr int Steps = G::kSegmentK / K;
    static_assert(G::kSegmentK % K == 0 && G::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x           = storage;
    auto* w           = x + Stages * Columns * K;
    auto* full        = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty       = full + Stages;
    const int row     = blockIdx.x / G::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % G::kSegmentPartitions * Steps;
    const int token0  = G::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                common::tma_load_2d(x + stage * Columns * K, &descriptors.activation,
                                    (first_k + kt) * K, token0, full + stage);
                common::tma_load_2d(w + stage * Rows * K, &descriptors.weight, (first_k + kt) * K,
                                    row, full + stage);
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        common::cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
        fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride =
                G::kTokenMajorPartials ? G::kSegmentPartitions * G::kRank : Rows;
            const int part                  = blockIdx.x % G::kSegmentPartitions;
            auto* out                       = G::kTokenMajorPartials
                                                  ? partials +
                                  ((token0 + token) * G::kSegmentPartitions + part) * G::kRank +
                                  row + r
                                                  : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            *reinterpret_cast<float2*>(out + 8 * TokenStride) =
                make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}

template <class G>
inline int down_control_elements(int columns, bool injection) {
    return columns * G::kSegmentPartitions * (injection ? G::kStreams + 1 : 1);
}

// Each K partition owns its activation scale and four original-BF16 injection dots.
// Those scales are applied to the corresponding raw MMA partials before K reduction.
template <class G, bool Injection>
__global__ __launch_bounds__(G::kSegmentThreads) void encode_segments(const __nv_bfloat16* input,
                                                                      const __nv_bfloat16* weight,
                                                                      std::uint8_t* codes,
                                                                      float* control, int columns) {
    constexpr int Slots = G::kSegmentK / (2 * G::kSegmentThreads);
    constexpr int Warps = G::kSegmentThreads / common::kWarpSize;
    static_assert(G::kSegmentK % (2 * G::kSegmentThreads) == 0);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int token = blockIdx.x, part = blockIdx.y;
    __nv_bfloat162 values[Slots];
    float dots[4]{}, maximum = 0;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const int k = part * G::kSegmentK + 2 * (tid + i * G::kSegmentThreads);
        values[i] =
            *reinterpret_cast<const __nv_bfloat162*>(input + std::int64_t(token) * G::kTotal + k);
        const auto value = __bfloat1622float2(values[i]);
        maximum          = fmaxf(maximum, fmaxf(fabsf(value.x), fabsf(value.y)));
        if constexpr (Injection) {
#pragma unroll
            for (int stream = 0; stream < G::kStreams; ++stream) {
                const auto w = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(weight + stream * G::kTotal + k));
                dots[stream] = fmaf(value.x, w.x, dots[stream]);
                dots[stream] = fmaf(value.y, w.y, dots[stream]);
            }
        }
    }
    if constexpr (Warps == 1) {
        maximum = common::warp_max(maximum);
        if constexpr (Injection) {
#pragma unroll
            for (int stream = 0; stream < G::kStreams; ++stream) {
                const float sum = common::warp_sum(dots[stream]);
                if (tid == stream)
                    control[columns * G::kSegmentPartitions +
                            (token * G::kSegmentPartitions + part) * G::kStreams + stream] = sum;
            }
        }
    } else {
        __shared__ float reductions[1 + (Injection ? G::kStreams : 0)][Warps];
        maximum = common::warp_max(maximum);
        if (lane == 0) reductions[0][warp] = maximum;
        if constexpr (Injection) {
#pragma unroll
            for (int stream = 0; stream < G::kStreams; ++stream) {
                const float value = common::warp_sum(dots[stream]);
                if (lane == 0) reductions[1 + stream][warp] = value;
            }
        }
        __syncthreads();
        maximum = reductions[0][0];
#pragma unroll
        for (int i = 1; i < Warps; ++i) maximum = fmaxf(maximum, reductions[0][i]);
        if constexpr (Injection) {
            if (tid < G::kStreams) {
                float sum = reductions[1 + tid][0];
#pragma unroll
                for (int i = 1; i < Warps; ++i) sum += reductions[1 + tid][i];
                control[columns * G::kSegmentPartitions +
                        (token * G::kSegmentPartitions + part) * G::kStreams + tid] = sum;
            }
        }
    }
    const float scale   = maximum > 0 ? maximum / 448.F : 0.F;
    const float inverse = scale > 0 ? 1.F / scale : 0.F;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const int k      = part * G::kSegmentK + 2 * (tid + i * G::kSegmentThreads);
        const auto value = __bfloat1622float2(values[i]);
        *reinterpret_cast<std::uint16_t*>(codes + std::int64_t(token) * G::kTotal + k) =
            __nv_cvt_float2_to_fp8x2(make_float2(value.x * inverse, value.y * inverse),
                                     __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) control[token * G::kSegmentPartitions + part] = scale;
}

// The compact TMA route puts every rank row of a token/partition together.
// The legacy TMA route uses [row tile, partition, token, row], and vector/A16
// producers use [partition, token, row].
template <class G, bool Segmented, bool EncodeUp, bool Injection, int PartialColumns = 32,
          int Partitions = G::kSegmentPartitions>
__global__ __launch_bounds__(G::kUpGroup) void finish_small_down(
    const float* partial, const __nv_bfloat16* weights, const float* control, __nv_bfloat16* u,
    std::uint8_t* codes, float* scales, float* injection, int columns) {
    if constexpr (Segmented) static_assert(Partitions == G::kSegmentPartitions);
    if (threadIdx.x == 0) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x, token = blockIdx.y, group = blockIdx.x;
    const int row = group * G::kUpGroup + tid;
    float sum     = 0;
#pragma unroll
    for (int part = 0; part < Partitions; ++part) {
        if constexpr (Segmented) {
            constexpr int Rows   = SmallDownSchedule<G, PartialColumns>::kBlockRows;
            constexpr int Tokens = PartialColumns;
            const int index      = G::kTokenMajorPartials
                                       ? (token * G::kSegmentPartitions + part) * G::kRank + row
                                       : ((row / Rows) * G::kSegmentPartitions + part) * Tokens * Rows +
                                        token * Rows + row % Rows;
            const float value    = partial[index];
            sum                  = fmaf(value, control[token * G::kSegmentPartitions + part], sum);
        } else {
            sum += partial[(std::int64_t(part) * columns + token) * (G::kRank + G::kStreams) + row];
        }
    }
    const float value = common::silu(sum * __bfloat162float(weights[row]) * .25F);
    if constexpr (EncodeUp) {
        const float maximum = common::block_max_broadcast<G::kUpGroup>(fabsf(value));
        const float scale   = maximum > 0 ? maximum / 448.F : 0.F;
        const float inverse = scale > 0 ? 1.F / scale : 0.F;
        codes[token * G::kRank + row] =
            __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
        if (tid == 0) scales[token * (G::kRank / G::kUpGroup) + group] = scale;
    } else {
        u[token * G::kRank + row] = __float2bfloat16_rn(value);
    }
    if constexpr (Injection) {
        if (group == 0 && tid < G::kStreams) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < Partitions; ++part) {
                if constexpr (Segmented)
                    dot += control[columns * G::kSegmentPartitions +
                                   (token * G::kSegmentPartitions + part) * G::kStreams + tid];
                else
                    dot +=
                        partial[(std::int64_t(part) * columns + token) * (G::kRank + G::kStreams) +
                                G::kRank + tid];
            }
            injection[token * G::kStreams + tid] = 2.F * common::sigmoid(dot * .25F);
        }
    }
}

template <class G, int Tokens>
struct GroupedUpSchedule
    : Fp8A8MmaSchedule<Tokens, 32, G::kUpGroup, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg,
                       Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages            = G::kRank == G::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset       = kStages * (Tokens + 32) * G::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (G::kRank / G::kUpGroup) * 4;
    static constexpr int kNormalizedOffset  = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes       = kNormalizedOffset + Tokens * 32 * 2;
};

// Scales and normalized values enter shared memory with the first K group.
// Their consumers then stay off the global-memory dependency path.
template <class G, int Tokens, bool Normalize = false>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const std::uint8_t* input,
                                                            const float* input_scales,
                                                            const std::uint8_t* weights,
                                                            const __nv_bfloat16* weight_scales,
                                                            UpOutput output) {
    using S            = GroupedUpSchedule<G, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = G::kUpGroup, Groups = G::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(G::kRank % Group == 0);
    static_assert(A8UpEpilogue<G>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared     = common::shared_storage<S::kSharedBytes>();
    auto* x          = shared;
    auto* w          = x + S::kStages * Tokens * Group;
    auto* scales     = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<__nv_bfloat16*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<__nv_bfloat16*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin     = blockIdx.x * Rows;
    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row    = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k      = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * G::kWidth + row_begin / 4 + row % (Rows / 4);
            common::cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group +
                                                fp8_mma_shared_byte<S>(row, k),
                                            weights + parent * G::kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
            const int row    = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k      = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            common::cp_async_zfill<16, Cache::ca>(
                x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                input + (valid ? row : 0) * G::kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0) {
            if (tid < Tokens * Groups / 4) {
                const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
                common::cp_async_zfill<16, Cache::ca>(scales + tid * 4,
                                                      input_scales + (bytes ? tid * 4 : 0), bytes);
            }
            if (tid < G::kStreams)
                common::cp_async<16, Cache::ca>(row_scales + tid * (Rows / G::kStreams),
                                                weight_scales + tid * G::kWidth +
                                                    row_begin / G::kStreams);
            if (tid < Tokens * G::kStreams) {
                const int token = tid / G::kStreams, stream = tid % G::kStreams;
                const bool valid = token < output.columns;
                common::cp_async_zfill<16, Cache::ca>(
                    normalized +
                        A8UpEpilogue<G>::template at<Tokens>(stream * (Rows / G::kStreams), token),
                    output.z + std::int64_t(valid ? token : 0) * G::kTotal + stream * G::kWidth +
                        row_begin / G::kStreams,
                    valid ? 16 : 0);
            }
        }
    };
    const auto stage = [&](int slot, int group) {
        stage_weight(slot, group);
        stage_input(slot, group);
        common::cp_commit();
    };
    // Weight reads are independent of the preceding down projection.
    stage_weight(0, 0);
    if constexpr (Groups > 1) stage_weight(1, 1);
    pdl::wait_for_dependencies();
    stage_input(0, 0);
    common::cp_commit();
    if constexpr (Groups > 1) {
        stage_input(1, 1);
        common::cp_commit();
    }
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % S::kStages;
        if (group + 2 <= Groups)
            common::cp_wait<1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp,
                                 lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0  = scales[token * Groups + group];
            const float s1  = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
        if (group + 2 < Groups) stage(slot, group + 2);
    }
    const auto load = [&](int row, int token, int) {
        auto z =
            common::load_vec<Pair>(normalized + A8UpEpilogue<G>::template at<Tokens>(row, token));
        if constexpr (Normalize) {
            const int stream = row / (Rows / 4), d = row_begin / 4 + row % (Rows / 4);
            z = normalize_pair(z, common::load_vec<Pair>(output.gain + stream * G::kWidth + d),
                               output.inverses[token * 4 + stream]);
        }
        return typename A8UpEpilogue<G>::GateInput{
            __bfloat1622float2(z),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_scales + row))};
    };
    A8UpEpilogue<G>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}
template <class G, int Columns, bool Encode, bool Injection>
void launch_encoded_segments(const Weight& weight, int m, float* j, Fp8A8Workspace down,
                             __nv_bfloat16* u, Fp8A8Workspace up, cudaStream_t stream) {
    using D = SmallDownSchedule<G, Columns>;
    const Fp8TmaDescriptors maps{fp8_tma_map(down.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(static_cast<const std::uint8_t*>(weight.qdata),
                                             G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    constexpr auto kernel = down_small<G, Columns>;
    const int bytes       = common::prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * G::kSegmentPartitions,
                    G::kTokenMajorPartials ? common::div_up(m, Columns) : 1);
#if defined(_MSC_VER)
    // MSVC rejects the over-aligned descriptor struct by value (C2719) and cudafe
    // cannot launch through the constexpr pointer captured by this function; stage
    // the maps in device memory and reference the kernel template directly.
    Fp8TmaDescriptors* device_maps = nullptr;
    CUDA_CHECK(cudaMallocAsync(&device_maps, sizeof(Fp8TmaDescriptors), stream));
    CUDA_CHECK(cudaMemcpyAsync(device_maps, &maps, sizeof(Fp8TmaDescriptors),
                               cudaMemcpyHostToDevice, stream));
    down_small<G, Columns>
        <<<grid, D::kThreads, bytes, stream>>>(device_maps, down.partials);
    CUDA_CHECK(cudaFreeAsync(device_maps, stream));
#else
    kernel<<<grid, D::kThreads, bytes, stream>>>(maps, down.partials);
#endif
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(
        pdl::launch_dependent({dim3(G::kRank / G::kUpGroup, m), dim3(G::kUpGroup), 0, stream},
                              finish_small_down<G, true, Encode, Injection, Columns>, down.partials,
                              static_cast<const __nv_bfloat16*>(weight.scales), down.scales, u,
                              up.codes, up.scales, j, m));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::hc::mix::fp8
