#pragma once
#include "core/pdl.cuh"
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/dispatch.h"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
struct VectorWeights {
    const std::uint8_t* codes;
    const Bf* scales;
    const Bf* injection;
};

// Standalone mix starts from caller-provided normalized BF16.
__global__ __launch_bounds__(256) void stream_down(const Bf* src, VectorWeights w,
                                                   float* partials) {
    constexpr int H = Hc2048::kWidth, K = Hc2048::kTotal, R = Hc2048::kRank, Stride = R + 4;
    const int tid = threadIdx.x, lane = tid % 32, s = blockIdx.x % 4, t = blockIdx.y;
    const int row = blockIdx.x / 4 * 8 + tid / 32;
    if (tid == 0) pdl::trigger_dependents();
    __shared__ __align__(16) Bf z[H];
    common::store_vec(z + tid * 8, common::load_vec<uint4>(src + (t * 4 + s) * H + tid * 8));
    __syncthreads();
    if (row >= Stride) return;
    float acc[4]{};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k = (it * 32 + lane) * 16;
        uint4 c{};
        if (row < R) c = common::load_ldg<uint4>(w.codes + row * K + s * H + k);
        const unsigned words[]{c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto y = row < R ? common::fp8_code2_to_float2(
                                         static_cast<std::uint16_t>(words[i / 2] >> ((i % 2) * 16)))
                                   : __bfloat1622float2(reinterpret_cast<const Pair*>(
                                         w.injection + (row - R) * K + s * H + k)[i]);
            auto x       = __bfloat1622float2(reinterpret_cast<const Pair*>(z + k)[i]);
            acc[i % 4]   = fmaf(y.x, x.x, acc[i % 4]);
            acc[i % 4]   = fmaf(y.y, x.y, acc[i % 4]);
        }
    }
    auto value = common::warp_reduce_sum((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if (lane == 0) partials[(t * 4 + s) * Stride + row] = value;
}

// Eight warps own eight features. They reuse up weights across all columns,
// folding the four stream contributions into SiLU in shared memory.
__global__ __launch_bounds__(256) void up_stream_mma(const float* partials, const Bf* down_scales,
                                                     VectorWeights w, UpOutput out,
                                                     const Bf* staged, Bf* updated, float* next) {
    constexpr int H = Hc2048::kWidth, R = Hc2048::kRank, Stride = R + 4;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, tile = warp / 4, part = warp % 4;
    const int feature   = blockIdx.x * 8;
    const int local_row = tile * 16 + lane / 2;
    const int parent    = (local_row / 8) * H + feature + local_row % 8;
    __shared__ __align__(16) Bf weights[8][16][72], latent[8][R];
    __shared__ __align__(8) float dots[4][32][8];
    // Stage the independent up weights before waiting on the stream projections.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int k      = it * 32 + (lane % 2) * 16;
        auto bytes = common::load_ldg<uint4>(w.codes + parent * R + part * 64 + k);
        const unsigned words[]{bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
            reinterpret_cast<unsigned*>(&weights[warp][lane / 2][k])[i] =
                common::fp8_e4m3x2_to_bf16x2_bits(words[i / 2] >> ((i % 2) * 16));
    }
    pdl::wait_for_dependencies();
    for (int t = 0; t < out.columns; ++t) {
        const float* partial = partials + t * 4 * Stride + tid;
        float a = partial[0] + partial[Stride] + partial[2 * Stride] + partial[3 * Stride];
        latent[t][tid] =
            __float2bfloat16_rn(common::silu(a * __bfloat162float(down_scales[tid]) * .25F));
        if (next && blockIdx.x == 0 && tid < 4) {
            const float* b = partial + R;
            next[t * 4 + tid] =
                2.F * common::sigmoid((b[0] + b[Stride] + b[2 * Stride] + b[3 * Stride]) * .25F);
        }
    }
    __syncthreads();
    float acc[4]{};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
        const int r = lane / 4, j = 2 * (lane % 4);
        auto load   = [](const Bf* v) { return *reinterpret_cast<const unsigned*>(v); };
        unsigned b0 = 0, b1 = 0;
        if (r < out.columns) {
            b0 = load(&latent[r][part * 64 + k + j]);
            b1 = load(&latent[r][part * 64 + k + j + 8]);
        }
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], load(&weights[warp][r][k + j]),
                         load(&weights[warp][r + 8][k + j]), load(&weights[warp][r][k + j + 8]),
                         load(&weights[warp][r + 8][k + j + 8]), b0, b1);
    }
    const int d = lane / 4 + tile * 16, t0 = 2 * (lane % 4);
    common::store_vec(&dots[part][d][t0], make_float2(acc[0], acc[1]));
    common::store_vec(&dots[part][d + 8][t0], make_float2(acc[2], acc[3]));
    __syncthreads();
    const int t = tid / 32, r = tid % 32;
    if (t < out.columns) {
        int idx       = (r / 8) * H + feature + r % 8;
        const float a = dots[0][r][t] + dots[1][r][t] + dots[2][r][t] + dots[3][r][t];
        float y       = common::sigmoid(a * __bfloat162float(w.scales[idx])) *
                  __bfloat162float(out.z[t * H * 4 + idx]);
        if (staged) updated[t * H * 4 + idx] = staged[t * H * 4 + idx];
        y += __shfl_down_sync(0xffffffff, y, 16);
        y += __shfl_down_sync(0xffffffff, y, 8);
        if (r < 8) out.x[t * H + feature + r] = __float2bfloat16_rn(y * .25F);
    }
}

// Split the grid across columns and streams. Each warp owns one down or injection
// row and fetches its independent weights before the CTA reduces the RMS.
template <int Blocks, int Columns, bool Unit>
__global__ __launch_bounds__(Columns <= 2 ? 256 : 512) void combine_stream_down(hc::Operands o,
                                                                                VectorWeights w,
                                                                                Bf* updated,
                                                                                float* partials) {
    constexpr int H = Hc2048::kWidth, R = Hc2048::kRank, K = Hc2048::kTotal, Stride = R + 4;
    constexpr int Threads = Columns <= 2 ? 256 : 512, Streams = Columns * 4;
    constexpr Form Kind = Unit ? Form::AddNorm : Form::CombineNorm;
    const int stream = blockIdx.x % Streams, s = stream % 4, t = stream / 4;
    const int group = blockIdx.x / Streams, groups = (Blocks + Streams - 1 - stream) / Streams;
    const int rows = w.injection ? Stride : R;
    static_assert((Stride + Blocks / Streams - 1) / (Blocks / Streams) <= Threads / 32);
    const int first = group * rows / groups, end = (group + 1) * rows / groups;
    const int tid = threadIdx.x, lane = tid % 32, row = first + tid / 32;
    if (tid == 0) pdl::trigger_dependents();
    uint4 codes[4]{};
    if (row < end && row < R) {
#pragma unroll
        for (int it = 0; it < 4; ++it)
            codes[it] = common::load_ldg<uint4>(w.codes + row * K + s * H + (it * 32 + lane) * 16);
    }
    __shared__ __align__(16) Bf z[H];
    __shared__ float sums[Threads / 32], inverse;
    common::Bf16x8Pack v;
    const int base = stream * H + tid * 8;
    float sum      = 0.F;
    if (tid < H / 8) {
        v = common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.input) + base);
        const auto b =
            common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.block) + t * H + tid * 8);
        const float coefficient = Unit ? 1.F : o.injection[stream];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            v.pair[p]    = hc::update<Kind>(v.pair[p], b.pair[p], coefficient);
            const auto x = __bfloat1622float2(v.pair[p]);
            sum += x.x * x.x + x.y * x.y;
        }
        if (group == 0) common::store_vec(updated + base, common::load_vec<uint4>(&v));
    }
    sum = common::block_reduce_sum<Threads>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    if (tid < H / 8) {
        const auto gain = common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.weight) +
                                                               s * H + tid * 8);
#pragma unroll
        for (int p = 0; p < 4; ++p) v.pair[p] = normalize_pair(v.pair[p], gain.pair[p], inverse);
        common::store_vec(z + tid * 8, common::load_vec<uint4>(&v));
        if (group == 0)
            common::store_vec(static_cast<Bf*>(o.normalized) + base, common::load_vec<uint4>(&v));
    }
    __syncthreads();
    if (row >= end) return;
    float2 acc[2]{};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k  = (it * 32 + lane) * 16;
        const auto c = codes[it];
        const unsigned words[]{c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto y =
                row < R ? common::fp8_code2_to_float2(std::uint16_t(words[i / 2] >> (16 * (i % 2))))
                        : __bfloat1622float2(common::load_vec<Pair>(w.injection + (row - R) * K +
                                                                    s * H + k + i * 2));
            const auto x = __bfloat1622float2(common::load_vec<Pair>(z + k + i * 2));
            auto& a      = acc[i % 2];
            a.x          = fmaf(x.x, y.x, a.x);
            a.y          = fmaf(x.y, y.y, a.y);
        }
    }
    const float dot = common::warp_reduce_sum((acc[0].x + acc[0].y) + (acc[1].x + acc[1].y));
    if (lane == 0) partials[stream * Stride + row] = dot;
}

template <bool Combine>
void launch_stream(Weights w, hc::Operands o, float* partials, Bf* saved, UpOutput out, float* next,
                   cudaStream_t stream) {
    VectorWeights d{static_cast<const std::uint8_t*>(w.down.weight.qdata),
                    static_cast<const Bf*>(w.down.weight.scales),
                    w.injection ? static_cast<const Bf*>(w.injection->qdata) : nullptr};
    VectorWeights up{static_cast<const std::uint8_t*>(w.up.weight.qdata),
                     static_cast<const Bf*>(w.up.weight.scales), nullptr};
    if constexpr (Combine) {
        const auto submit = [&]<int Columns>() {
            constexpr int Blocks  = Columns == 1 ? 170 : 340;
            constexpr int Threads = Columns <= 2 ? 256 : 512;
            auto kernel           = o.injection ? combine_stream_down<Blocks, Columns, false>
                                                : combine_stream_down<Blocks, Columns, true>;
            kernel<<<Blocks, Threads, 0, stream>>>(
                o, d, saved ? saved : static_cast<Bf*>(o.residual), partials);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(pdl::launch_dependent({dim3(256), dim3(256), 0, stream}, up_stream_mma,
                                             partials, d.scales, up, out, saved,
                                             static_cast<Bf*>(o.residual), next));
        };
        switch (o.columns) {
        case 1:
            return submit.template operator()<1>();
        case 2:
            return submit.template operator()<2>();
        case 3:
            return submit.template operator()<3>();
        case 4:
            return submit.template operator()<4>();
        }
        throw std::logic_error("invalid fused HC vector extent");
    } else {
        stream_down<<<dim3(4 * (32 + (next ? 1 : 0)), o.columns), 256, 0, stream>>>(
            static_cast<const Bf*>(o.input), d, partials);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(pdl::launch_dependent({dim3(256), dim3(256), 0, stream}, up_stream_mma, partials,
                                         d.scales, up, out, static_cast<const Bf*>(nullptr),
                                         static_cast<Bf*>(nullptr), next));
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8
